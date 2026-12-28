"""LangChain v1 ``create_agent`` analyst with hybrid RAG, Excel, image & calculator tools."""

from __future__ import annotations

import ast
import operator
from datetime import date
from pathlib import Path
from typing import Any

import openpyxl
from langchain.agents import create_agent
from langchain_core.tools import tool

from src.pipeline import EnterpriseRAGPipeline
from src.schemas import RetrievalFilter, RetrievalResult

_ALLOWED_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

ANALYST_SYSTEM_PROMPT = (
    "You are a senior enterprise financial analyst assistant backed by a multimodal corporate "
    "RAG knowledge base containing SEC 10-K Excel workbooks (.xlsx), earnings slide decks (.pptx), "
    "press releases and transcripts (.docx), consolidated financial PDFs and shareholder letters "
    "(.pdf), Outlook email messages with attachments (.msg), and macroeconomic chart images (.png).\n\n"
    "Rules:\n"
    "1. ALWAYS verify facts using the provided tools before answering. Start by calling "
    "`search_financial_documents` (and `list_indexed_documents` when unsure what files/dates exist).\n"
    "2. For exact balance sheet/income statement numbers or multi-year tables in Excel workbooks, "
    "use `inspect_excel_sheet` to confirm the exact row and column values.\n"
    "3. For charts, diagrams, or embedded slide/email visuals, use `inspect_document_images`.\n"
    "4. Use `financial_calculator` for ALL arithmetic (YoY %, margins, differences, ratios).\n"
    "5. Cite every factual claim inline using the exact bracket format returned by the tools, e.g. "
    "`[msft_fy26_q4_press_release.docx | FY26 Q4]`.\n"
    "6. If two sources conflict (e.g., GAAP vs Non-GAAP or FY24 vs FY26), explicitly reconcile both "
    "with citations. Never fabricate numbers that are not in the retrieved evidence."
)


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return float(_ALLOWED_BINOPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return float(_ALLOWED_UNARYOPS[type(node.op)](_eval_ast_node(node.operand)))
    raise ValueError(f"Unsupported expression syntax: {ast.dump(node)}")


def safe_calculate(expression: str) -> str:
    """Safely evaluate simple arithmetic expressions via Python AST (never ``eval``)."""
    cleaned = expression.strip().replace(",", "").replace("$", "")
    # Support percentage literals like "18%" -> "(18/100)"
    cleaned = cleaned.replace("%", "/100")
    try:
        tree = ast.parse(cleaned, mode="eval")
        val = _eval_ast_node(tree.body)
        return f"{val:,.6f}".rstrip("0").rstrip(".")
    except Exception as exc:
        return f"Calculation error for '{expression}': {exc}"


def _format_citation(hit: RetrievalResult) -> str:
    meta = hit.metadata
    fname = Path(meta.source_path).name
    parts = [fname]
    if meta.fiscal_period:
        parts.append(meta.fiscal_period)
    if meta.sheet_name:
        parts.append(f"Sheet: {meta.sheet_name}")
    elif meta.slide_num is not None:
        parts.append(f"Slide {meta.slide_num}")
    elif meta.page_num is not None:
        parts.append(f"Page {meta.page_num}")
    elif meta.section:
        parts.append(meta.section[:50])
    return "[" + " | ".join(parts) + "]"


def build_rag_agent(pipeline: EnterpriseRAGPipeline) -> Any:
    """Construct a LangChain v1 ``create_agent`` graph wired to multimodal RAG tools."""
    cfg = pipeline.config.agent

    @tool
    def search_financial_documents(
        query: str,
        doc_type: str | None = None,
        file_format: str | None = None,
        company: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        top_k: int = cfg.default_top_k,
    ) -> str:
        """Hybrid dense+BM25 RRF + reranked search with Parent Chunk hydration and pre-filters.

        Args:
            query: Natural-language or keyword financial query.
            doc_type: Optional filter (e.g. '10k_financials', 'earnings_presentation', 'earnings_press_release', 'earnings_transcript', 'shareholder_letter', 'email_memo', 'macro_chart').
            file_format: Optional format filter ('pdf', 'xlsx', 'pptx', 'docx', 'msg', 'png').
            company: Optional exact company filter ('Microsoft', 'Apple', 'Berkshire Hathaway', 'World Bank').
            date_from: Optional ISO lower bound YYYY-MM-DD.
            date_to: Optional ISO upper bound YYYY-MM-DD.
            top_k: Number of hydrated parent contexts to return (1-12).
        """
        flt = RetrievalFilter(
            doc_types=[doc_type] if doc_type else None,
            file_formats=[file_format.lower()] if file_format else None,
            companies=[company] if company else None,
            date_from=date.fromisoformat(date_from) if date_from else None,
            date_to=date.fromisoformat(date_to) if date_to else None,
        )
        hits, _trace = pipeline.retrieve(
            query=query,
            filters=None if flt.is_empty() else flt,
            mode="hybrid_rerank",
            top_k=max(1, min(12, top_k)),
        )
        if not hits:
            return "No matching passages found in the indexed corpus for those query/filters."
        blocks: list[str] = []
        for idx, h in enumerate(hits, start=1):
            cite = _format_citation(h)
            blocks.append(
                f"### Result {idx} {cite} (score={h.score:.4f}, source={h.source})\n"
                f"{h.parent_text[:2800]}"
            )
        return "\n\n---\n\n".join(blocks)

    @tool
    def list_indexed_documents(
        file_format: str | None = None,
        company: str | None = None,
        query: str | None = None,
    ) -> str:
        """List or FTS5-search indexed documents with format, company, date & image counts."""
        if query and query.strip():
            docs = pipeline.parent_store.search_documents_fts(query.strip(), limit=25)
            if file_format:
                fmt_l = file_format.strip().lower()
                docs = [d for d in docs if str(d.get("file_format", "")).lower() == fmt_l]
            if company:
                aliases = set(
                    pipeline.entity_registry.aliases_for(company)
                    if hasattr(pipeline, "entity_registry")
                    else [company.strip().lower()]
                )
                comp_l = company.strip().lower()
                docs = [
                    d
                    for d in docs
                    if (c_val := str(d.get("company") or "").lower()) in aliases or comp_l in c_val
                ]
        else:
            docs = pipeline.parent_store.list_documents(file_format=file_format, company=company)
        if not docs:
            return "No indexed documents matched the criteria."
        lines = [
            f"- `{d['doc_id']}` | format={d['file_format']} | company={d['company'] or 'N/A'} | "
            f"type={d['doc_type'] or 'N/A'} | date={d['doc_date'] or 'N/A'} | "
            f"period={d['fiscal_period'] or 'N/A'} | tables={bool(d['has_tables'])} | "
            f"images={d['image_count']} | attachments={d['attachment_count']}"
            for d in docs
        ]
        return "\n".join(lines)

    tools: list[Any] = [search_financial_documents, list_indexed_documents]

    if cfg.enable_excel_tool:

        @tool
        def inspect_excel_sheet(
            doc_id_or_name: str,
            sheet_name: str = "",
            max_rows: int = 45,
        ) -> str:
            """List sheet names or read exact tabular rows directly from an indexed .xlsx workbook."""
            docs = pipeline.parent_store.list_documents(file_format="xlsx")
            needle = doc_id_or_name.lower()
            match = next(
                (
                    d
                    for d in docs
                    if needle in str(d["doc_id"]).lower()
                    or needle in str(d["source_path"]).lower()
                    or needle in str(d["title"]).lower()
                ),
                None,
            )
            if match is None:
                return f"No indexed Excel workbook matched '{doc_id_or_name}'."
            wb_path = Path(str(match["source_path"]))
            if not wb_path.exists():
                return f"Workbook file missing on disk: {wb_path}"
            wb = openpyxl.load_workbook(str(wb_path), data_only=True, read_only=True)
            try:
                if not sheet_name:
                    return (
                        f"Workbook `{wb_path.name}` sheets ({len(wb.sheetnames)}):\n"
                        + "\n".join(f"- {s}" for s in wb.sheetnames[:80])
                    )
                target = next(
                    (s for s in wb.sheetnames if s.lower() == sheet_name.lower()),
                    None,
                ) or next(
                    (s for s in wb.sheetnames if sheet_name.lower() in s.lower()),
                    None,
                )
                if target is None:
                    return (
                        f"Sheet '{sheet_name}' not found in `{wb_path.name}`. "
                        f"Available: {', '.join(wb.sheetnames[:25])}"
                    )
                ws = wb[target]
                lines: list[str] = [f"### [{wb_path.name} | Sheet: {target}]"]
                row_count = 0
                for row in ws.iter_rows(values_only=True):
                    vals = ["" if v is None else str(v).strip() for v in row[:16]]
                    if any(vals):
                        lines.append("| " + " | ".join(vals) + " |")
                        row_count += 1
                        if row_count >= max(1, min(120, max_rows)):
                            break
                return "\n".join(lines)
            finally:
                wb.close()

        tools.append(inspect_excel_sheet)

    if cfg.enable_image_tool:

        @tool
        def inspect_document_images(doc_id_or_name: str) -> str:
            """Retrieve Vision-LLM/OCR transcripts and metadata for images/charts in a document."""
            assets = pipeline.parent_store.get_document_images(doc_id_or_name)
            if not assets:
                return f"No extracted images found for '{doc_id_or_name}'."
            blocks = []
            for a in assets:
                desc = a.description or a.ocr_text or "(no Vision/OCR description stored yet)"
                blocks.append(
                    f"- **{a.image_id}** (loc={a.source_location}, {a.width}x{a.height}px, "
                    f"table_detected={a.table_detected}, file=`{Path(a.image_path).name}`):\n"
                    f"  {desc[:1000]}"
                )
            return "\n\n".join(blocks)

        tools.append(inspect_document_images)

    if cfg.enable_calculator_tool:

        @tool
        def financial_calculator(expression: str) -> str:
            """Evaluate an arithmetic expression accurately (e.g. '(90.0 - 76.3) / 76.3 * 100')."""
            return safe_calculate(expression)

        tools.append(financial_calculator)

    if pipeline.chat_llm is None:
        raise RuntimeError("build_rag_agent requires enable_llm_components=True on pipeline.")

    return create_agent(
        model=pipeline.chat_llm,
        tools=tools,
        system_prompt=ANALYST_SYSTEM_PROMPT,
    )
