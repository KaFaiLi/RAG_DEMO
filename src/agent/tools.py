"""ACL-safe, progressive-disclosure LangChain v1 tools backed by EvidenceLedger."""

from __future__ import annotations

import ast
import base64
import logging
import operator
import time
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

import openpyxl
from langchain_core.messages import HumanMessage
from langchain_core.tools import StructuredTool, tool

from src.agent.evidence import (
    EvidenceLedger,
    allowed_doc_ids_for_filter,
    format_citation,
    merge_security_filter,
)
from src.indexing.entity_registry import company_aliases_for, normalize_filter_value
from src.indexing.vector_store import normalize_fiscal_period_key
from src.schemas import EntityType, RetrievalFilter, RetrievalResult, ToolCallTrace

if TYPE_CHECKING:
    from src.pipeline import EnterpriseRAGPipeline

logger = logging.getLogger(__name__)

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


def _parse_iso_date(raw: str | None) -> date | None:
    if not raw or not raw.strip():
        return None
    return date.fromisoformat(raw.strip())


def _mime_for_image(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if ext == ".webp":
        return "image/webp"
    if ext in {".tif", ".tiff"}:
        return "image/tiff"
    return "image/png"


def build_rag_tools(
    pipeline: EnterpriseRAGPipeline,
    *,
    security_filter: RetrievalFilter | None = None,
    ledger: EvidenceLedger | None = None,
    trace_sink: list[ToolCallTrace] | None = None,
) -> list[Any]:
    """Construct ACL-safe progressive-disclosure LangChain v1 tools wired to ``EvidenceLedger``."""
    cfg = pipeline.config.agent
    active_ledger = ledger if ledger is not None else EvidenceLedger()
    allowed_docs = allowed_doc_ids_for_filter(pipeline, security_filter)
    step_counter = {"n": 0}

    def _record_trace(
        tool_name: str,
        args: dict[str, Any],
        t0: float,
        output: str,
        eids: list[str] | None = None,
    ) -> None:
        if trace_sink is None:
            return
        step_counter["n"] += 1
        trace_sink.append(
            ToolCallTrace(
                step=step_counter["n"],
                tool_name=tool_name,
                args={k: v for k, v in args.items() if v is not None},
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                result_chars=len(output),
                evidence_ids=list(eids) if eids else [],
            )
        )

    def _is_doc_allowed(doc_id: str) -> bool:
        return allowed_docs is None or doc_id in allowed_docs

    def _build_zero_hit_diagnostic(requested: RetrievalFilter) -> str:
        """Build an actionable hint when filters return 0 hits so the agent can self-correct."""
        docs = pipeline.parent_store.list_documents()
        if allowed_docs is not None:
            docs = [d for d in docs if str(d["doc_id"]) in allowed_docs]
        if not docs:
            return "No matching passages found: 0 documents exist within your current access scope."
        hints: list[str] = []
        if requested.companies:
            available_companies = sorted({str(d["company"]) for d in docs if d.get("company")})
            req_c = requested.companies[0]
            comp_docs = [
                d
                for d in docs
                if set(
                    company_aliases_for(
                        str(d.get("company") or ""), registry=pipeline.entity_registry
                    )
                )
                & set(company_aliases_for(req_c, registry=pipeline.entity_registry))
            ]
            if not comp_docs and available_companies:
                hints.append(
                    f"No indexed documents matched company='{req_c}'. "
                    f"Available companies include: {', '.join(available_companies[:12])}."
                )
            elif comp_docs and requested.fiscal_periods:
                meta_map = pipeline.parent_store.get_document_metadata(
                    [str(d["doc_id"]) for d in comp_docs]
                )
                avail_set: set[str] = set()
                for d in comp_docs:
                    if d.get("fiscal_period"):
                        avail_set.add(str(d["fiscal_period"]))
                    doc_meta = meta_map.get(str(d["doc_id"]))
                    if doc_meta is not None:
                        avail_set.update(doc_meta.fiscal_periods)
                avail_periods = sorted(avail_set)
                hints.append(
                    f"Found {len(comp_docs)} doc(s) for '{req_c}' with fiscal periods "
                    f"[{', '.join(avail_periods[:10]) or 'unspecified'}], "
                    f"none matching fiscal_period='{requested.fiscal_periods[0]}'."
                )
        if requested.doc_types:
            avail_types = sorted({str(d["doc_type"]) for d in docs if d.get("doc_type")})
            if avail_types:
                hints.append(f"Available doc_types: {', '.join(avail_types[:12])}.")
        if not hints:
            hints.append(
                "Try relaxing optional filters, rephrasing with financial synonyms, "
                "or calling `list_indexed_documents` to inspect available files."
            )
        return "No matching passages found. " + " ".join(hints)

    def _format_search_hits(hits: list[RetrievalResult]) -> tuple[str, list[str]]:
        parent_ids = [h.parent_id for h in hits if h.parent_id]
        parent_map = pipeline.parent_store.get_parents(parent_ids) if parent_ids else {}
        preview_limit = max(250, cfg.preview_chars)
        blocks: list[str] = []
        eids: list[str] = []

        for idx, h in enumerate(hits, start=1):
            pchunk = parent_map.get(h.parent_id) if h.parent_id else None
            p_idx = pchunk.parent_index if pchunk is not None else None
            item, is_dup = active_ledger.register_retrieval_hit(
                h,
                source_tool="search_financial_documents",
                parent_index=p_idx,
            )
            eids.append(item.eid)
            loc_meta = f"doc_id=`{h.doc_id}`"
            if h.parent_id:
                loc_meta += f" | parent_id=`{h.parent_id}`"
            if p_idx is not None:
                loc_meta += f" | parent_index={p_idx}"

            if is_dup:
                blocks.append(
                    f"### Result {idx} [{item.eid}] {item.citation} "
                    f"(score={h.score:.4f}, {loc_meta})\n"
                    f"Already retrieved above as [{item.eid}]. "
                    f"Call `read_chunk_context(parent_id='{h.parent_id}')` if you need full or adjacent chunks."
                )
                continue

            full_text = h.parent_text
            if len(full_text) > preview_limit:
                remaining = len(full_text) - preview_limit
                snippet = (
                    f"{full_text[:preview_limit].rstrip()}...\n"
                    f"[Truncated: {remaining} chars omitted — call "
                    f"`read_chunk_context(parent_id='{h.parent_id}', window=1)` for full text & neighbors]"
                )
            else:
                snippet = full_text

            blocks.append(
                f"### Result {idx} [{item.eid}] {item.citation} "
                f"(score={h.score:.4f}, source={h.source} | {loc_meta})\n"
                f"{snippet}"
            )
        return "\n\n---\n\n".join(blocks), eids

    def _prepare_search_request(
        query: str,
        doc_type: str | None = None,
        file_format: str | None = None,
        company: str | None = None,
        fiscal_period: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        doc_ids: list[str] | None = None,
        has_tables: bool | None = None,
        has_images: bool | None = None,
        use_graph: bool = True,
        top_k: int = cfg.default_top_k,
    ) -> tuple[RetrievalFilter | None, RetrievalFilter, str, int, bool]:
        requested = RetrievalFilter(
            doc_types=[doc_type] if doc_type else None,
            file_formats=[file_format.lower()] if file_format else None,
            companies=[company] if company else None,
            fiscal_periods=[fiscal_period] if fiscal_period else None,
            date_from=_parse_iso_date(date_from),
            date_to=_parse_iso_date(date_to),
            doc_ids=doc_ids if doc_ids else None,
            has_tables=has_tables,
            has_images=has_images,
        )
        effective_filter, impossible = merge_security_filter(
            security_filter,
            requested,
            entity_registry=pipeline.entity_registry,
        )
        search_mode = (
            "hybrid_graph_rerank"
            if (use_graph and pipeline.config.graph.enabled)
            else "hybrid_rerank"
        )
        bounded_k = max(1, min(12, top_k))
        return effective_filter, requested, search_mode, bounded_k, impossible

    def _search_financial_documents_sync(
        query: str,
        doc_type: str | None = None,
        file_format: str | None = None,
        company: str | None = None,
        fiscal_period: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        doc_ids: list[str] | None = None,
        has_tables: bool | None = None,
        has_images: bool | None = None,
        use_graph: bool = True,
        top_k: int = cfg.default_top_k,
    ) -> str:
        t0 = time.perf_counter()
        args = {
            "query": query,
            "doc_type": doc_type,
            "file_format": file_format,
            "company": company,
            "fiscal_period": fiscal_period,
            "date_from": date_from,
            "date_to": date_to,
            "doc_ids": doc_ids,
            "has_tables": has_tables,
            "has_images": has_images,
            "use_graph": use_graph,
            "top_k": top_k,
        }
        try:
            eff_flt, requested, search_mode, bounded_k, impossible = _prepare_search_request(
                query=query,
                doc_type=doc_type,
                file_format=file_format,
                company=company,
                fiscal_period=fiscal_period,
                date_from=date_from,
                date_to=date_to,
                doc_ids=doc_ids,
                has_tables=has_tables,
                has_images=has_images,
                use_graph=use_graph,
                top_k=top_k,
            )
        except ValueError as exc:
            out = f"Invalid filter parameter: {exc}"
            _record_trace("search_financial_documents", args, t0, out)
            return out

        if impossible:
            out = (
                "No matching passages found: requested filters fall outside the active "
                "security/scope constraints."
            )
            _record_trace("search_financial_documents", args, t0, out)
            return out

        hits, _trace = pipeline.retrieve(
            query=query,
            filters=eff_flt,
            mode=search_mode,
            use_query_optimizer=cfg.use_query_optimizer_in_agent,
            top_k=bounded_k,
        )
        if not hits:
            out = _build_zero_hit_diagnostic(requested)
            _record_trace("search_financial_documents", args, t0, out)
            return out

        out, eids = _format_search_hits(hits)
        _record_trace("search_financial_documents", args, t0, out, eids=eids)
        return out

    async def _search_financial_documents_async(
        query: str,
        doc_type: str | None = None,
        file_format: str | None = None,
        company: str | None = None,
        fiscal_period: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        doc_ids: list[str] | None = None,
        has_tables: bool | None = None,
        has_images: bool | None = None,
        use_graph: bool = True,
        top_k: int = cfg.default_top_k,
    ) -> str:
        t0 = time.perf_counter()
        args = {
            "query": query,
            "doc_type": doc_type,
            "file_format": file_format,
            "company": company,
            "fiscal_period": fiscal_period,
            "date_from": date_from,
            "date_to": date_to,
            "doc_ids": doc_ids,
            "has_tables": has_tables,
            "has_images": has_images,
            "use_graph": use_graph,
            "top_k": top_k,
        }
        try:
            eff_flt, requested, search_mode, bounded_k, impossible = _prepare_search_request(
                query=query,
                doc_type=doc_type,
                file_format=file_format,
                company=company,
                fiscal_period=fiscal_period,
                date_from=date_from,
                date_to=date_to,
                doc_ids=doc_ids,
                has_tables=has_tables,
                has_images=has_images,
                use_graph=use_graph,
                top_k=top_k,
            )
        except ValueError as exc:
            out = f"Invalid filter parameter: {exc}"
            _record_trace("search_financial_documents", args, t0, out)
            return out

        if impossible:
            out = (
                "No matching passages found: requested filters fall outside the active "
                "security/scope constraints."
            )
            _record_trace("search_financial_documents", args, t0, out)
            return out

        hits, _trace = await pipeline.aretrieve(
            query=query,
            filters=eff_flt,
            mode=search_mode,
            use_query_optimizer=cfg.use_query_optimizer_in_agent,
            top_k=bounded_k,
        )
        if not hits:
            out = _build_zero_hit_diagnostic(requested)
            _record_trace("search_financial_documents", args, t0, out)
            return out

        out, eids = _format_search_hits(hits)
        _record_trace("search_financial_documents", args, t0, out, eids=eids)
        return out

    search_financial_documents = StructuredTool.from_function(
        func=_search_financial_documents_sync,
        coroutine=_search_financial_documents_async,
        name="search_financial_documents",
        description=(
            "Hybrid dense+BM25(+Graph) RRF + reranked search returning compact, evidence-ID-tagged "
            "previews ([E#]) with doc_id, parent_id, and parent_index. Supports pre-filtering by "
            "doc_type, file_format, company (any canonical name or alias), fiscal_period, "
            "date_from/date_to (YYYY-MM-DD), doc_ids, has_tables, and has_images. Use "
            "`read_chunk_context(parent_id)` whenever a preview is truncated or spans a table/footnote."
        ),
    )

    @tool
    def read_chunk_context(parent_id: str, window: int = 1) -> str:
        """Read the full untruncated ParentChunk and optional +/-N adjacent neighbor chunks."""
        t0 = time.perf_counter()
        args = {"parent_id": parent_id, "window": window}
        parent_map = pipeline.parent_store.get_parents([parent_id])
        pchunk = parent_map.get(parent_id)
        if pchunk is None or not _is_doc_allowed(pchunk.doc_id):
            out = f"Chunk `{parent_id}` was not found within your accessible corpus."
            _record_trace("read_chunk_context", args, t0, out)
            return out

        w = max(0, min(2, window))
        neighbors = pipeline.parent_store.get_neighbor_parents(
            pchunk.doc_id, pchunk.parent_index, window=w
        )
        chunks_to_show = neighbors or [pchunk]
        merged_text = "\n\n".join(
            f"[Chunk {c.parent_index} | parent_id=`{c.parent_id}`]\n{c.text}"
            for c in chunks_to_show
        )
        cite = format_citation(pchunk.metadata)
        item, _dup = active_ledger.register_custom(
            doc_id=pchunk.doc_id,
            citation=cite,
            excerpt=merged_text,
            source_tool="read_chunk_context",
            parent_id=pchunk.parent_id,
            parent_index=pchunk.parent_index,
            metadata={"window": w, "neighbor_count": len(chunks_to_show)},
            dedup_key=f"context:{pchunk.parent_id}:w={w}",
        )
        out = (
            f"### [{item.eid}] {item.citation} "
            f"(doc_id=`{pchunk.doc_id}`, parent_index={pchunk.parent_index}, window=±{w})\n"
            f"{merged_text}"
        )
        _record_trace("read_chunk_context", args, t0, out, eids=[item.eid])
        return out

    @tool
    def list_indexed_documents(
        file_format: str | None = None,
        company: str | None = None,
        doc_type: str | None = None,
        fiscal_period: str | None = None,
        query: str | None = None,
    ) -> str:
        """List or FTS5-search accessible indexed documents with format, company, date & image counts."""
        t0 = time.perf_counter()
        args = {
            "file_format": file_format,
            "company": company,
            "doc_type": doc_type,
            "fiscal_period": fiscal_period,
            "query": query,
        }
        if query and query.strip():
            docs = pipeline.parent_store.search_documents_fts(query.strip(), limit=40)
            if file_format:
                fmt_l = file_format.strip().lower()
                docs = [d for d in docs if str(d.get("file_format", "")).lower() == fmt_l]
            if company:
                aliases = set(company_aliases_for(company, registry=pipeline.entity_registry))
                comp_l = company.strip().lower()
                docs = [
                    d
                    for d in docs
                    if (c_val := str(d.get("company") or "").lower()) in aliases or comp_l in c_val
                ]
        else:
            docs = pipeline.parent_store.list_documents(file_format=file_format, company=company)

        if allowed_docs is not None:
            docs = [d for d in docs if str(d["doc_id"]) in allowed_docs]
        if doc_type:
            want_dt = normalize_filter_value(doc_type)
            docs = [
                d for d in docs if normalize_filter_value(str(d.get("doc_type") or "")) == want_dt
            ]
        if fiscal_period:
            want_fp = normalize_fiscal_period_key(fiscal_period)
            meta_map = pipeline.parent_store.get_document_metadata([str(d["doc_id"]) for d in docs])

            def _doc_matches_period(doc_row: dict[str, object]) -> bool:
                if normalize_fiscal_period_key(str(doc_row.get("fiscal_period") or "")) == want_fp:
                    return True
                doc_meta = meta_map.get(str(doc_row["doc_id"]))
                if doc_meta is None:
                    return False
                return any(
                    normalize_fiscal_period_key(fp) == want_fp
                    for fp in (doc_meta.fiscal_period, *doc_meta.fiscal_periods)
                )

            docs = [d for d in docs if _doc_matches_period(d)]

        if not docs:
            out = "No accessible indexed documents matched the criteria."
            _record_trace("list_indexed_documents", args, t0, out)
            return out

        lines = [
            f"- `{d['doc_id']}` | format={d['file_format']} | company={d['company'] or 'N/A'} | "
            f"type={d['doc_type'] or 'N/A'} | date={d['doc_date'] or 'N/A'} | "
            f"period={d['fiscal_period'] or 'N/A'} | tables={bool(d['has_tables'])} | "
            f"images={d['image_count']} | attachments={d['attachment_count']}"
            for d in docs[:60]
        ]
        if len(docs) > 60:
            lines.append(f"... ({len(docs) - 60} more documents; narrow filters to inspect)")
        out = "\n".join(lines)
        _record_trace("list_indexed_documents", args, t0, out)
        return out

    @tool
    def get_related_documents(doc_id: str) -> str:
        """Discover linked email attachments, parent emails, and peer filings for a ``doc_id``."""
        t0 = time.perf_counter()
        args = {"doc_id": doc_id}
        if not _is_doc_allowed(doc_id):
            out = f"Document `{doc_id}` was not found within your accessible corpus."
            _record_trace("get_related_documents", args, t0, out)
            return out

        meta_map = pipeline.parent_store.get_document_metadata()
        target = meta_map.get(doc_id)
        if target is None:
            out = f"Document `{doc_id}` does not exist in the catalog."
            _record_trace("get_related_documents", args, t0, out)
            return out

        sections: list[str] = [f"### Related Documents for `{doc_id}` ({target.title})"]
        if target.parent_email_doc_id and _is_doc_allowed(target.parent_email_doc_id):
            parent_meta = meta_map.get(target.parent_email_doc_id)
            if parent_meta:
                sections.append(
                    f"- **Parent Email**: `{parent_meta.doc_id}` | subject={parent_meta.email_subject or parent_meta.title}"
                )

        attachments = [
            m
            for did, m in meta_map.items()
            if did != doc_id and m.parent_email_doc_id == doc_id and _is_doc_allowed(did)
        ]
        if attachments:
            sections.append("**Nested Attachments:**")
            for att in attachments:
                sections.append(f"- `{att.doc_id}` | format={att.file_format} | title={att.title}")

        if target.company:
            target_aliases = set(
                company_aliases_for(target.company, registry=pipeline.entity_registry)
            )
            peers = [
                m
                for did, m in meta_map.items()
                if did != doc_id
                and _is_doc_allowed(did)
                and m.company
                and (
                    set(company_aliases_for(m.company, registry=pipeline.entity_registry))
                    & target_aliases
                )
            ]
            if peers:
                sections.append(f"**Same-Company Filings ({target.company}):**")
                for peer in sorted(
                    peers,
                    key=lambda m: (str(m.doc_date or ""), m.doc_id),
                    reverse=True,
                )[:15]:
                    sections.append(
                        f"- `{peer.doc_id}` | format={peer.file_format} | "
                        f"type={peer.doc_type or 'N/A'} | period={peer.fiscal_period or 'N/A'} | "
                        f"date={peer.doc_date or 'N/A'}"
                    )

        if len(sections) == 1:
            sections.append("No linked emails, attachments, or same-company filings found.")
        out = "\n".join(sections)
        _record_trace("get_related_documents", args, t0, out)
        return out

    tools: list[Any] = [
        search_financial_documents,
        read_chunk_context,
        list_indexed_documents,
        get_related_documents,
    ]

    if cfg.enable_excel_tool:

        @tool
        def inspect_excel_sheet(
            doc_id_or_name: str,
            sheet_name: str = "",
            row_query: str = "",
            row_offset: int = 0,
            col_start: int = 0,
            max_rows: int = 45,
            max_cols: int = 16,
        ) -> str:
            """List sheets or read/search exact tabular rows and column windows in an .xlsx workbook."""
            t0 = time.perf_counter()
            args = {
                "doc_id_or_name": doc_id_or_name,
                "sheet_name": sheet_name,
                "row_query": row_query,
                "row_offset": row_offset,
                "col_start": col_start,
                "max_rows": max_rows,
                "max_cols": max_cols,
            }
            docs = pipeline.parent_store.list_documents(file_format="xlsx")
            if allowed_docs is not None:
                docs = [d for d in docs if str(d["doc_id"]) in allowed_docs]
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
                out = f"No accessible Excel workbook matched '{doc_id_or_name}'."
                _record_trace("inspect_excel_sheet", args, t0, out)
                return out

            wb_path = Path(str(match["source_path"]))
            if not wb_path.is_absolute():
                wb_path = pipeline.config.resolve_path(wb_path)
            doc_id = str(match["doc_id"])
            if not wb_path.exists():
                out = f"Workbook file missing on disk: {wb_path}"
                _record_trace("inspect_excel_sheet", args, t0, out)
                return out

            wb = openpyxl.load_workbook(str(wb_path), data_only=True, read_only=True)
            try:
                if not sheet_name:
                    out = (
                        f"Workbook `{wb_path.name}` (doc_id=`{doc_id}`) sheets ({len(wb.sheetnames)}):\n"
                        + "\n".join(f"- {s}" for s in wb.sheetnames[:80])
                    )
                    _record_trace("inspect_excel_sheet", args, t0, out)
                    return out

                target = next(
                    (s for s in wb.sheetnames if s.lower() == sheet_name.lower()),
                    None,
                ) or next(
                    (s for s in wb.sheetnames if sheet_name.lower() in s.lower()),
                    None,
                )
                if target is None:
                    out = (
                        f"Sheet '{sheet_name}' not found in `{wb_path.name}`. "
                        f"Available: {', '.join(wb.sheetnames[:25])}"
                    )
                    _record_trace("inspect_excel_sheet", args, t0, out)
                    return out

                ws = wb[target]
                c_start = max(0, col_start)
                c_limit = max(1, min(32, max_cols))
                r_offset = max(0, row_offset)
                r_limit = max(1, min(120, max_rows))
                query_terms = [t.lower() for t in row_query.split() if t.strip()]

                non_empty_rows: list[tuple[int, list[str]]] = []
                max_seen_cols = 0
                for row_num, raw_row in enumerate(ws.iter_rows(values_only=True), start=1):
                    vals = ["" if v is None else str(v).strip() for v in raw_row]
                    if any(vals):
                        max_seen_cols = max(max_seen_cols, len(vals))
                        non_empty_rows.append((row_num, vals))

                total_rows = len(non_empty_rows)
                if query_terms:
                    header_rows = non_empty_rows[:2]
                    matched = [
                        (rnum, vals)
                        for rnum, vals in non_empty_rows[2:]
                        if any(term in " ".join(vals).lower() for term in query_terms)
                    ]
                    selected = header_rows + matched[r_offset : r_offset + r_limit]
                else:
                    selected = non_empty_rows[r_offset : r_offset + r_limit]

                cite = f"[{wb_path.name} | Sheet: {target}]"
                table_lines: list[str] = []
                for rnum, vals in selected:
                    window_vals = vals[c_start : c_start + c_limit]
                    if c_start > 0 and vals:
                        # Freeze column 0 (row label) so sliced financial rows stay identifiable
                        window_vals = [vals[0], *window_vals]
                    table_lines.append(f"| R{rnum} | " + " | ".join(window_vals) + " |")

                body = "\n".join(table_lines) if table_lines else "(no matching rows)"
                item, _dup = active_ledger.register_custom(
                    doc_id=doc_id,
                    citation=cite,
                    excerpt=body,
                    source_tool="inspect_excel_sheet",
                    metadata={
                        "sheet_name": target,
                        "row_query": row_query,
                        "row_offset": r_offset,
                        "col_start": c_start,
                    },
                    dedup_key=f"xlsx:{doc_id}:{target}:{row_query}:{r_offset}:{c_start}:{r_limit}:{c_limit}",
                )
                footer = (
                    f"\n(Showing {len(selected)}/{total_rows} non-empty rows, "
                    f"cols {c_start + 1}..{min(max_seen_cols, c_start + c_limit)} of {max_seen_cols})"
                )
                out = f"### [{item.eid}] {cite} (doc_id=`{doc_id}`)\n{body}{footer}"
                _record_trace("inspect_excel_sheet", args, t0, out, eids=[item.eid])
                return out
            finally:
                wb.close()

        tools.append(inspect_excel_sheet)

    if cfg.enable_image_tool:

        @tool
        def inspect_document_images(doc_id_or_name: str) -> str:
            """Retrieve cached Vision-LLM/OCR transcripts and metadata for images/charts in a document."""
            t0 = time.perf_counter()
            args = {"doc_id_or_name": doc_id_or_name}
            assets = [
                a
                for a in pipeline.parent_store.get_document_images(doc_id_or_name)
                if _is_doc_allowed(a.parent_doc_id)
            ]
            if not assets:
                out = f"No accessible extracted images found for '{doc_id_or_name}'."
                _record_trace("inspect_document_images", args, t0, out)
                return out

            blocks: list[str] = []
            eids: list[str] = []
            for a in assets:
                desc = a.description or a.ocr_text or "(no Vision/OCR description stored yet)"
                cite = f"[{Path(a.image_path).name} | {a.source_location or a.parent_doc_id}]"
                item, _dup = active_ledger.register_custom(
                    doc_id=a.parent_doc_id,
                    citation=cite,
                    excerpt=desc[:1200],
                    source_tool="inspect_document_images",
                    metadata={"image_id": a.image_id, "source_location": a.source_location},
                    dedup_key=f"img_desc:{a.image_id}",
                )
                eids.append(item.eid)
                blocks.append(
                    f"- [{item.eid}] **{a.image_id}** (doc_id=`{a.parent_doc_id}`, "
                    f"loc={a.source_location}, {a.width}x{a.height}px, "
                    f"table_detected={a.table_detected}, file=`{Path(a.image_path).name}`):\n"
                    f"  {desc[:1200]}"
                )
            if cfg.enable_vision_zoom_tool:
                blocks.append(
                    "Tip: Call `ask_document_image(image_id, question)` to inspect exact chart "
                    "values or visual details on demand."
                )
            out = "\n\n".join(blocks)
            _record_trace("inspect_document_images", args, t0, out, eids=eids)
            return out

        tools.append(inspect_document_images)

    if cfg.enable_image_tool and cfg.enable_vision_zoom_tool:

        @tool
        def ask_document_image(image_id: str, question: str) -> str:
            """Ask a targeted visual question about a specific extracted chart/slide image on demand."""
            t0 = time.perf_counter()
            args = {"image_id": image_id, "question": question}
            asset = pipeline.parent_store.get_image_by_id(image_id)
            if asset is None or not _is_doc_allowed(asset.parent_doc_id):
                out = f"Image `{image_id}` was not found within your accessible corpus."
                _record_trace("ask_document_image", args, t0, out)
                return out

            img_path = Path(asset.image_path)
            if not img_path.is_absolute():
                img_path = pipeline.config.resolve_path(img_path)

            answer_text: str
            if (
                pipeline.vision_llm is not None
                and pipeline.config.llm.provider != "mock"
                and img_path.exists()
            ):
                try:
                    raw_b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
                    mime = _mime_for_image(img_path)
                    msg = HumanMessage(
                        content=[
                            {
                                "type": "text",
                                "text": (
                                    "You are inspecting a financial/regulatory chart or document image. "
                                    "Answer the question precisely using only visible labels, axis values, "
                                    "numbers, and text. State explicitly if a value cannot be read.\n\n"
                                    f"Question: {question}"
                                ),
                            },
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:{mime};base64,{raw_b64}"},
                            },
                        ]
                    )
                    resp = pipeline.vision_llm.invoke([msg])
                    answer_text = (
                        resp.content if isinstance(resp.content, str) else str(resp.content)
                    ).strip()
                except Exception as exc:
                    logger.warning("On-demand Vision inspection failed for %s: %s", image_id, exc)
                    fallback = asset.description or asset.ocr_text or "(no cached transcript)"
                    answer_text = f"(Vision call unavailable; cached transcript): {fallback}"
            else:
                cached = asset.description or asset.ocr_text or "(no cached Vision/OCR transcript)"
                answer_text = f"(Cached Vision/OCR transcript for `{image_id}`): {cached}"

            cite = f"[{img_path.name} | {asset.source_location or asset.parent_doc_id}]"
            item, _dup = active_ledger.register_custom(
                doc_id=asset.parent_doc_id,
                citation=cite,
                excerpt=answer_text,
                source_tool="ask_document_image",
                metadata={"image_id": image_id, "question": question},
                dedup_key=f"img_qa:{image_id}:{question.strip().lower()}",
            )
            out = f"### [{item.eid}] {cite} (image_id=`{image_id}`)\n{answer_text}"
            _record_trace("ask_document_image", args, t0, out, eids=[item.eid])
            return out

        tools.append(ask_document_image)

    if cfg.enable_calculator_tool:

        @tool
        def financial_calculator(expression: str, label: str = "") -> str:
            """Evaluate an arithmetic expression via AST (e.g. '(90.0 - 76.3) / 76.3 * 100')."""
            t0 = time.perf_counter()
            args = {"expression": expression, "label": label}
            res = safe_calculate(expression)
            if res.startswith("Calculation error"):
                _record_trace("financial_calculator", args, t0, res)
                return res
            rec = active_ledger.register_calculation(
                expression=expression,
                result=res,
                label=label.strip(),
            )
            prefix = f"[{rec.calc_id}]"
            out = (
                f"{prefix} {rec.label}: {expression} = {res}"
                if rec.label
                else f"{prefix} {expression} = {res}"
            )
            _record_trace("financial_calculator", args, t0, out, eids=[rec.calc_id])
            return out

        tools.append(financial_calculator)

    if cfg.enable_graph_tools and pipeline.config.graph.enabled:

        def _filter_doc_ids(doc_ids: list[str]) -> list[str]:
            if allowed_docs is None:
                return doc_ids
            return [d for d in doc_ids if d in allowed_docs]

        def _entity_allowed_docs(entity_ids: list[str]) -> dict[str, set[str]]:
            if not entity_ids:
                return {}
            prov = pipeline.graph_store.get_provenance_for_entities(
                entity_ids,
                allowed_doc_ids=allowed_docs,
            )
            mapping: dict[str, set[str]] = {}
            for eid, did, _pid, _conf in prov:
                if _is_doc_allowed(did):
                    mapping.setdefault(eid, set()).add(did)
            return mapping

        def _resolve_single_entity_id(entity_id_or_name: str) -> str | None:
            if allowed_docs is not None and not allowed_docs:
                return None
            if pipeline.graph_store.get_entity(entity_id_or_name) is not None:
                if allowed_docs is None:
                    return entity_id_or_name
                prov = pipeline.graph_store.get_provenance_for_entities(
                    [entity_id_or_name],
                    allowed_doc_ids=allowed_docs,
                )
                return (
                    entity_id_or_name
                    if any(_is_doc_allowed(did) for _eid, did, _pid, _conf in prov)
                    else None
                )

            canon = pipeline.graph_canonicalizer.canonicalize(entity_id_or_name)
            if pipeline.graph_store.get_entity(canon.entity_id) is not None:
                if allowed_docs is None:
                    return canon.entity_id
                prov = pipeline.graph_store.get_provenance_for_entities(
                    [canon.entity_id],
                    allowed_doc_ids=allowed_docs,
                )
                return (
                    canon.entity_id
                    if any(_is_doc_allowed(did) for _eid, did, _pid, _conf in prov)
                    else None
                )

            q_vec = (
                pipeline.embedder.embed_query(entity_id_or_name)
                if pipeline.config.graph.enable_entity_embeddings
                else None
            )
            matches = pipeline.graph_store.resolve_entities(
                entity_id_or_name,
                query_vector=q_vec,
                top_k=5,
                allowed_doc_ids=allowed_docs,
            )
            if not matches:
                return None
            if allowed_docs is None:
                return matches[0][0].entity_id
            ent_docs = _entity_allowed_docs([e.entity_id for e, _ in matches])
            for ent, _ in matches:
                if ent_docs.get(ent.entity_id):
                    return ent.entity_id
            return None

        @tool
        def resolve_graph_entity(
            query: str,
            entity_type: str | None = None,
            top_k: int = 8,
        ) -> str:
            """Resolve an organization, regulator, regulation, risk, or metric to canonical graph entity IDs."""
            t0 = time.perf_counter()
            args = {"query": query, "entity_type": entity_type, "top_k": top_k}
            if allowed_docs is not None and not allowed_docs:
                out = f"No accessible knowledge graph entities matched '{query}'."
                _record_trace("resolve_graph_entity", args, t0, out)
                return out
            q_vec = (
                pipeline.embedder.embed_query(query)
                if pipeline.config.graph.enable_entity_embeddings
                else None
            )
            etype: EntityType | None = None
            if entity_type and entity_type.strip():
                etype = entity_type.strip().upper()  # type: ignore[assignment]
            raw_matches = pipeline.graph_store.resolve_entities(
                query=query,
                entity_type=etype,
                query_vector=q_vec,
                top_k=max(1, min(20, top_k * 2 if allowed_docs is not None else top_k)),
                allowed_doc_ids=allowed_docs,
            )
            if allowed_docs is not None:
                ent_docs = _entity_allowed_docs([e.entity_id for e, _ in raw_matches])
                matches = [
                    (ent, sc, len(ent_docs[ent.entity_id]))
                    for ent, sc in raw_matches
                    if ent_docs.get(ent.entity_id)
                ][: max(1, min(15, top_k))]
            else:
                matches = [(ent, sc, ent.doc_count) for ent, sc in raw_matches][
                    : max(1, min(15, top_k))
                ]

            if not matches:
                out = f"No accessible knowledge graph entities matched '{query}'."
                _record_trace("resolve_graph_entity", args, t0, out)
                return out

            lines = [
                f"- `{ent.entity_id}` | **{ent.name}** ({ent.entity_type}) | "
                f"score={sc:.3f} | docs={doc_cnt} | degree={ent.degree} | "
                f"aliases={', '.join(ent.aliases[:5]) or 'none'}"
                + (f"\n  {ent.description[:200]}" if ent.description else "")
                for ent, sc, doc_cnt in matches
            ]
            out = "\n".join(lines)
            _record_trace("resolve_graph_entity", args, t0, out)
            return out

        @tool
        def explore_entity_graph(
            entity_id_or_name: str,
            relation_types: list[str] | None = None,
            hops: int = 1,
            max_edges: int = 25,
        ) -> str:
            """Traverse 1-2 hops from a canonical entity to inspect typed relationships and exact doc_id provenance."""
            t0 = time.perf_counter()
            args = {
                "entity_id_or_name": entity_id_or_name,
                "relation_types": relation_types,
                "hops": hops,
                "max_edges": max_edges,
            }
            seed_id = _resolve_single_entity_id(entity_id_or_name)
            if seed_id is None:
                out = f"Could not resolve accessible entity '{entity_id_or_name}' in the knowledge graph."
                _record_trace("explore_entity_graph", args, t0, out)
                return out

            ents, rels = pipeline.graph_store.get_neighbors(
                [seed_id],
                relation_types=relation_types,
                hops=max(1, min(2, hops)),
                max_edges=max(1, min(50, max_edges)),
                allowed_doc_ids=allowed_docs,
            )
            ent_lookup = {e.entity_id: e for e in ents}
            seed = ent_lookup.get(seed_id)

            edge_lines: list[str] = []
            all_docs: set[str] = set()
            visible_nodes: set[str] = {seed_id}
            for r in rels:
                allowed_edge_docs = _filter_doc_ids(r.doc_ids)
                if allowed_docs is not None and not allowed_edge_docs:
                    continue
                src_name = (
                    ent_lookup[r.source_id].name if r.source_id in ent_lookup else r.source_id
                )
                dst_name = (
                    ent_lookup[r.target_id].name if r.target_id in ent_lookup else r.target_id
                )
                visible_nodes.update([r.source_id, r.target_id])
                all_docs.update(allowed_edge_docs)
                docs_str = ", ".join(allowed_edge_docs[:5])
                edge_lines.append(
                    f"- **{src_name}** (`{r.source_id}`) -[{r.relation_type} | w={r.weight:.2f}]-> "
                    f"**{dst_name}** (`{r.target_id}`) | docs=[{docs_str}]"
                )

            header = (
                f"### Knowledge Graph Subgraph for `{seed_id}` ({seed.name if seed else seed_id})\n"
                f"Nodes: {len(visible_nodes)} | Edges: {len(edge_lines)}"
            )
            if not edge_lines:
                out = header + "\nNo accessible connected relationships matched the filter."
                _record_trace("explore_entity_graph", args, t0, out)
                return out

            footer = f"\nReferenced doc_ids ({len(all_docs)}): {', '.join(sorted(all_docs)[:20])}"
            out = header + "\n" + "\n".join(edge_lines) + footer
            _record_trace("explore_entity_graph", args, t0, out)
            return out

        @tool
        def find_entity_path(
            source_entity: str,
            target_entity: str,
            max_hops: int = 3,
        ) -> str:
            """Find the shortest multi-hop knowledge graph path linking two entities across documents."""
            t0 = time.perf_counter()
            args = {
                "source_entity": source_entity,
                "target_entity": target_entity,
                "max_hops": max_hops,
            }
            src_id = _resolve_single_entity_id(source_entity)
            dst_id = _resolve_single_entity_id(target_entity)
            if src_id is None:
                out = f"Could not resolve accessible source entity '{source_entity}'."
                _record_trace("find_entity_path", args, t0, out)
                return out
            if dst_id is None:
                out = f"Could not resolve accessible target entity '{target_entity}'."
                _record_trace("find_entity_path", args, t0, out)
                return out

            path_ents, path_rels = pipeline.graph_store.find_shortest_path(
                src_id,
                dst_id,
                max_hops=max(1, min(4, max_hops)),
                allowed_doc_ids=allowed_docs,
            )
            if not path_ents:
                out = f"No path found within {max_hops} hops between `{src_id}` and `{dst_id}`."
                _record_trace("find_entity_path", args, t0, out)
                return out
            if not path_rels:
                out = f"Both names resolve to the same entity: `{path_ents[0].entity_id}` ({path_ents[0].name})."
                _record_trace("find_entity_path", args, t0, out)
                return out

            ent_map = {e.entity_id: e for e in path_ents}
            steps: list[str] = [f"### Shortest Path ({len(path_rels)} hop(s))"]
            cited_docs: set[str] = set()
            for idx, rel in enumerate(path_rels, start=1):
                allowed_edge_docs = _filter_doc_ids(rel.doc_ids)
                if allowed_docs is not None and not allowed_edge_docs:
                    out = (
                        f"No accessible path found within {max_hops} hops between "
                        f"`{src_id}` and `{dst_id}`."
                    )
                    _record_trace("find_entity_path", args, t0, out)
                    return out
                s_name = ent_map[rel.source_id].name if rel.source_id in ent_map else rel.source_id
                t_name = ent_map[rel.target_id].name if rel.target_id in ent_map else rel.target_id
                cited_docs.update(allowed_edge_docs)
                steps.append(
                    f"{idx}. **{s_name}** (`{rel.source_id}`) -[{rel.relation_type}]-> "
                    f"**{t_name}** (`{rel.target_id}`) | docs=[{', '.join(allowed_edge_docs[:5])}]"
                )
            steps.append(f"Supporting doc_ids: {', '.join(sorted(cited_docs))}")
            out = "\n".join(steps)
            _record_trace("find_entity_path", args, t0, out)
            return out

        @tool
        def search_graph_communities(
            topic: str,
            level: int = 0,
            top_k: int = 5,
        ) -> str:
            """Search corpus-wide Louvain community summaries for macro/thematic cross-document questions."""
            t0 = time.perf_counter()
            args = {"topic": topic, "level": level, "top_k": top_k}
            if allowed_docs is not None and not allowed_docs:
                out = f"No accessible knowledge graph communities found for '{topic}'."
                _record_trace("search_graph_communities", args, t0, out)
                return out
            q_vec = (
                pipeline.embedder.embed_query(topic)
                if pipeline.config.graph.enable_entity_embeddings
                else None
            )
            hits = pipeline.graph_store.search_communities(
                query=topic,
                level=level,
                query_vector=q_vec,
                top_k=max(1, min(15, top_k * 2 if allowed_docs is not None else top_k)),
                allowed_doc_ids=allowed_docs,
                require_subset=True,
            )
            blocks: list[str] = []
            eids: list[str] = []
            for comm, sc in hits:
                allowed_comm_docs = _filter_doc_ids(comm.doc_ids)
                if allowed_docs is not None and (
                    not allowed_comm_docs or len(allowed_comm_docs) < len(comm.doc_ids)
                ):
                    continue
                primary_doc = allowed_comm_docs[0] if allowed_comm_docs else comm.community_id
                cite = f"[Graph Community: {comm.title} | L{comm.level}]"
                item, _dup = active_ledger.register_custom(
                    doc_id=primary_doc,
                    citation=cite,
                    excerpt=comm.summary,
                    source_tool="search_graph_communities",
                    score=round(sc, 4),
                    metadata={
                        "community_id": comm.community_id,
                        "doc_ids": allowed_comm_docs[:15],
                    },
                    dedup_key=f"community:{comm.community_id}",
                )
                eids.append(item.eid)
                blocks.append(
                    f"### [{item.eid}] Community {len(blocks) + 1}: {comm.title} "
                    f"(id=`{comm.community_id}`, level={comm.level}, size={comm.size}, score={sc:.3f})\n"
                    f"{comm.summary}\n"
                    f"Top entities: {', '.join(comm.top_entities[:8])}\n"
                    f"Supporting doc_ids ({len(allowed_comm_docs)}): {', '.join(allowed_comm_docs[:15])}"
                )
                if len(blocks) >= max(1, min(10, top_k)):
                    break

            if not blocks:
                out = f"No accessible knowledge graph communities found for '{topic}'."
                _record_trace("search_graph_communities", args, t0, out)
                return out

            out = "\n\n---\n\n".join(blocks)
            _record_trace("search_graph_communities", args, t0, out, eids=eids)
            return out

        tools.extend(
            [
                resolve_graph_entity,
                explore_entity_graph,
                find_entity_path,
                search_graph_communities,
            ]
        )

    return tools
