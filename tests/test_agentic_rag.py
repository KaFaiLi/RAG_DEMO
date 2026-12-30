"""100% offline tests for Agentic RAG generation: ACLs, progressive disclosure, routing, verifier & evals."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import openpyxl
import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import PrivateAttr
from src.agent import (
    AgenticRAGOrchestrator,
    EvidenceLedger,
    IterationBudgetMiddleware,
    QueryComplexityRouter,
    build_analyst_system_prompt,
    build_rag_tools,
    merge_security_filter,
    verify_response,
)
from src.config import AppConfig, load_config
from src.evaluation.agent_metrics import (
    compute_agent_eval_report,
    extract_parsed_numbers,
    match_expected_number,
    save_agent_eval_report,
    score_agent_item,
)
from src.pipeline import EnterpriseRAGPipeline
from src.schemas import (
    AgentTrace,
    AnalystResponse,
    DocumentMetadata,
    EvidenceItem,
    ExpectedNumber,
    GoldenQuery,
    ImageAsset,
    ParentChunk,
    RawDocument,
    RetrievalFilter,
    ToolCallTrace,
)


class _ScriptedToolChatModel(BaseChatModel):
    """Deterministic tool-calling BaseChatModel for offline agent trajectory tests."""

    model_name: str = "scripted-test-chat"
    _script: list[AIMessage] = PrivateAttr(default_factory=list)
    _bound_tools: list[Any] = PrivateAttr(default_factory=list)
    _seen_tool_counts: list[int] = PrivateAttr(default_factory=list)
    _seen_message_counts: list[int] = PrivateAttr(default_factory=list)
    _idx: int = PrivateAttr(default=0)

    def __init__(self, script: list[AIMessage], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._script = list(script)
        self._bound_tools = []
        self._seen_tool_counts = []
        self._seen_message_counts = []
        self._idx = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-tool-chat"

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Any | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[Any, AIMessage]:
        clone = _ScriptedToolChatModel(script=self._script, model_name=self.model_name)
        clone._script = self._script
        clone._seen_tool_counts = self._seen_tool_counts
        clone._seen_message_counts = self._seen_message_counts
        clone._bound_tools = list(tools)
        # Share index via list-box on parent? Simpler: bind returns a thin runnable delegating to self
        parent = self

        class _BoundModel(BaseChatModel):
            model_name: str = "scripted-bound"
            _parent: _ScriptedToolChatModel = PrivateAttr()
            _tools: list[Any] = PrivateAttr()

            def __init__(self, p: _ScriptedToolChatModel, t: list[Any]) -> None:
                super().__init__()
                self._parent = p
                self._tools = t

            @property
            def _llm_type(self) -> str:
                return "scripted-bound"

            def _generate(
                self,
                messages: list[BaseMessage],
                stop: list[str] | None = None,
                run_manager: CallbackManagerForLLMRun | None = None,
                **gen_kwargs: Any,
            ) -> ChatResult:
                self._parent._seen_tool_counts.append(len(self._tools))
                self._parent._seen_message_counts.append(len(messages))
                if not self._tools:
                    # Budget-exhausted final turn: emit a grounded non-tool response
                    return ChatResult(
                        generations=[
                            ChatGeneration(
                                message=AIMessage(
                                    content="Synthesized final answer after tool budget exhausted [E1]."
                                )
                            )
                        ]
                    )
                if self._parent._idx < len(self._parent._script):
                    msg = self._parent._script[self._parent._idx]
                    self._parent._idx += 1
                else:
                    msg = AIMessage(content="Final grounded response [E1].")
                return ChatResult(generations=[ChatGeneration(message=msg)])

        return _BoundModel(parent, list(tools))

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._seen_tool_counts.append(len(self._bound_tools))
        self._seen_message_counts.append(len(messages))
        if any(
            isinstance(m.content, str) and "TOOL BUDGET EXHAUSTED" in m.content for m in messages
        ):
            return ChatResult(
                generations=[
                    ChatGeneration(
                        message=AIMessage(
                            content="Synthesized final answer after tool budget exhausted [E1]."
                        )
                    )
                ]
            )
        if self._idx < len(self._script):
            msg = self._script[self._idx]
            self._idx += 1
        else:
            msg = AIMessage(content="Fallback grounded response [E1].")
        return ChatResult(generations=[ChatGeneration(message=msg)])


def _make_agent_test_config(tmp_path: Path, **agent_overrides: Any) -> AppConfig:
    agent_cfg: dict[str, Any] = {
        "max_iterations": 6,
        "default_top_k": 5,
        "preview_chars": 260,
        "use_query_optimizer_in_agent": False,
        "routing_mode": "auto",
        "enable_verifier": True,
        "enable_llm_faithfulness_check": False,
        "max_repair_attempts": 1,
        "enable_memory": True,
        **agent_overrides,
    }
    return load_config(
        overrides={
            "project": {
                "raw_data_dir": str(tmp_path / "raw"),
                "processed_dir": str(tmp_path / "processed"),
                "images_dir": str(tmp_path / "processed" / "images"),
                "parent_store_path": str(tmp_path / "parent_store.db"),
                "bm25_stats_path": str(tmp_path / "processed" / "bm25_stats.json"),
                "parsed_docs_path": str(tmp_path / "processed" / "parsed_docs.jsonl"),
                "dedup_report_path": str(tmp_path / "processed" / "dedup_report.json"),
                "ingest_lock_path": str(tmp_path / "processed" / ".ingest.lock"),
            },
            "preprocessing": {
                "enable_vision_descriptions": False,
                "ocr_engine": "none",
                "vision_cache_path": str(tmp_path / "vision_cache.db"),
                "qa_sample_path": str(tmp_path / "processed" / "qa_sample.jsonl"),
            },
            "embedding": {
                "provider": "mock",
                "mode": "sync",
                "cache_path": str(tmp_path / "embedding_cache.db"),
            },
            "llm": {"provider": "mock"},
            "vector_store": {
                "storage_path": str(tmp_path / "qdrant_storage"),
                "collection_name": "test_agentic_rag",
                "use_native_hybrid": False,
            },
            "reranker": {"enabled": True, "provider": "lexical"},
            "graph": {
                "enabled": True,
                "storage_path": str(tmp_path / "graph_store.db"),
                "enable_deterministic_extraction": True,
                "enable_llm_extraction": False,
                "enable_communities": True,
                "enable_community_llm_summaries": False,
                "community_min_size": 2,
            },
            "agent": agent_cfg,
        }
    )


def _create_wide_excel(path: Path) -> Path:
    wb = openpyxl.Workbook()
    ws = wb.active
    assert ws is not None
    ws.title = "Income Statement"
    headers = ["Line Item"] + [f"Col_{i}" for i in range(1, 21)]
    ws.append(headers)
    ws.append(["Units: $B"] + ["FY"] * 20)
    for idx in range(1, 70):
        label = "Total Cloud Revenue" if idx == 62 else f"Operating Metric {idx}"
        vals = [label] + [f"{idx}.{c}" for c in range(1, 21)]
        ws.append(vals)
    wb.save(path)
    wb.close()
    return path


def _seed_multitenant_pipeline(tmp_path: Path, **agent_overrides: Any) -> EnterpriseRAGPipeline:
    cfg = _make_agent_test_config(tmp_path, **agent_overrides)
    pipeline = EnterpriseRAGPipeline(cfg, enable_llm_components=True)

    # Create real Excel and PNG assets on disk
    xlsx_alpha = _create_wide_excel(tmp_path / "msft_alpha_10k.xlsx")
    xlsx_beta = _create_wide_excel(tmp_path / "secret_beta_10k.xlsx")
    img_alpha = tmp_path / "msft_chart.png"
    img_alpha.write_bytes(b"\x89PNG\r\n\x1a\nfake-alpha-png")
    img_beta = tmp_path / "beta_chart.png"
    img_beta.write_bytes(b"\x89PNG\r\n\x1a\nfake-beta-png")

    long_tail = " Detailed segment breakdown and footnote reconciliation text." * 12

    doc_alpha_pub = RawDocument(
        doc_id="msft_fy26_q4_press",
        content=(
            "Microsoft FY26 Q4 revenue reached $90.0 billion, up from $76.3 billion in FY25 Q4. "
            "Microsoft Cloud grew strongly under Basel III liquidity monitoring." + long_tail
        ),
        metadata=DocumentMetadata(
            doc_id="msft_fy26_q4_press",
            title="Microsoft FY26 Q4 Press Release",
            source_path=str(tmp_path / "msft_fy26_q4_press.docx"),
            file_format="docx",
            company="Microsoft",
            doc_type="earnings_press_release",
            fiscal_period="FY26 Q4",
            doc_date=date(2026, 7, 29),
            has_images=True,
            image_count=1,
            tenant_id="tenant_alpha",
            acl_groups=["public"],
            sensitivity="public",
        ),
        images=[
            ImageAsset(
                image_id="img_alpha_001",
                parent_doc_id="msft_fy26_q4_press",
                image_path=str(img_alpha),
                source_location="slide_2",
                width=800,
                height=450,
                description="Microsoft Cloud revenue bar chart showing $90.0B in FY26 Q4.",
            )
        ],
    )
    doc_alpha_xlsx = RawDocument(
        doc_id="msft_alpha_10k_xlsx",
        content="Microsoft FY24 10-K Excel workbook containing Total Cloud Revenue line items.",
        metadata=DocumentMetadata(
            doc_id="msft_alpha_10k_xlsx",
            title="Microsoft FY24 10-K Workbook",
            source_path=str(xlsx_alpha),
            file_format="xlsx",
            company="Microsoft",
            doc_type="10k_financials",
            fiscal_period="FY24",
            doc_date=date(2024, 7, 30),
            has_tables=True,
            tenant_id="tenant_alpha",
            acl_groups=["public"],
            sensitivity="public",
        ),
    )
    doc_alpha_email = RawDocument(
        doc_id="treasury_email_01",
        content="Treasury committee email forwarding HKMA Basel III Liquidity Coverage Ratio memo.",
        metadata=DocumentMetadata(
            doc_id="treasury_email_01",
            title="Treasury Risk Memo",
            source_path=str(tmp_path / "treasury_email_01.msg"),
            file_format="msg",
            company="HKMA",
            doc_type="email_memo",
            fiscal_period="FY26 Q4",
            doc_date=date(2026, 8, 1),
            email_subject="HKMA Basel III Liquidity Review",
            attachment_count=1,
            tenant_id="tenant_alpha",
            acl_groups=["public"],
            sensitivity="public",
        ),
    )
    doc_alpha_attach = RawDocument(
        doc_id="hkma_lcr_attachment",
        content=(
            "HKMA SPM LM-2 Liquidity Coverage Ratio (LCR) requires banks to maintain HQLA "
            "above 100% under Basel III liquidity rules."
        ),
        metadata=DocumentMetadata(
            doc_id="hkma_lcr_attachment",
            title="HKMA LCR Attachment PDF",
            source_path=str(tmp_path / "hkma_lcr_attachment.pdf"),
            file_format="pdf",
            company="HKMA",
            doc_type="regulatory_policy",
            fiscal_period="FY26 Q4",
            doc_date=date(2026, 8, 1),
            parent_email_doc_id="treasury_email_01",
            tenant_id="tenant_alpha",
            acl_groups=["public"],
            sensitivity="public",
        ),
    )
    doc_beta_secret = RawDocument(
        doc_id="beta_secret_merger",
        content=(
            "Confidential Tenant Beta Apple secret acquisition reserve of $999.9 billion "
            "and Basel III private waiver."
        ),
        metadata=DocumentMetadata(
            doc_id="beta_secret_merger",
            title="Beta Secret Merger Workbook",
            source_path=str(xlsx_beta),
            file_format="xlsx",
            company="Apple",
            doc_type="10k_financials",
            fiscal_period="FY26 Q4",
            doc_date=date(2026, 8, 2),
            has_tables=True,
            has_images=True,
            image_count=1,
            tenant_id="tenant_beta",
            acl_groups=["restricted"],
            sensitivity="confidential",
        ),
        images=[
            ImageAsset(
                image_id="img_beta_secret",
                parent_doc_id="beta_secret_merger",
                image_path=str(img_beta),
                source_location="page_1",
                width=640,
                height=400,
                description="Secret Beta acquisition valuation $999.9B.",
            )
        ],
    )

    docs = [
        doc_alpha_pub,
        doc_alpha_xlsx,
        doc_alpha_email,
        doc_alpha_attach,
        doc_beta_secret,
    ]
    chunker = pipeline._build_chunker()
    parents: list[ParentChunk] = []
    # Create explicit multi-parent sequence for doc_alpha_pub so neighbor expansion is testable
    p0 = ParentChunk(
        parent_id="msft_fy26_q4_press::p0",
        doc_id=doc_alpha_pub.doc_id,
        parent_index=0,
        text=doc_alpha_pub.content,
        token_count=180,
        metadata=doc_alpha_pub.metadata,
    )
    p1 = ParentChunk(
        parent_id="msft_fy26_q4_press::p1",
        doc_id=doc_alpha_pub.doc_id,
        parent_index=1,
        text="Footnote 14: Non-GAAP Intelligent Cloud operating margin was 45.2% in FY26 Q4.",
        token_count=30,
        metadata=doc_alpha_pub.metadata,
    )
    parents.extend([p0, p1])
    other_parents, other_children = chunker.chunk_documents(docs[1:])
    parents.extend(other_parents)

    # Build children from all parents
    _, alpha_children = chunker.chunk_documents([doc_alpha_pub])
    for c in alpha_children:
        c.parent_id = p0.parent_id
    children = alpha_children + other_children

    chunk_counts: dict[str, int] = {}
    for ch in children:
        chunk_counts[ch.doc_id] = chunk_counts.get(ch.doc_id, 0) + 1

    vecs, _ = pipeline.embedder.embed_texts([c.text for c in children])
    pipeline.bm25.fit([c.text for c in children])
    for ch, vec in zip(children, vecs, strict=True):
        ch.dense_vector = vec
        ch.sparse_vector = pipeline.bm25.encode_document(ch.text)

    pipeline.vector_store.ensure_collection(recreate=True)
    pipeline.vector_store.upsert_chunks(children)
    pipeline.parent_store.replace_all(docs, parents, chunk_counts=chunk_counts)
    pipeline._update_graph_index(
        docs=docs,
        parents=parents,
        stale_doc_ids=[],
        reset=True,
        skip_graph=False,
    )
    return pipeline


def test_merge_security_filter_prevents_widening_and_detects_disjoint() -> None:
    locked = RetrievalFilter(
        tenant_id="tenant_alpha",
        acl_groups=["public"],
        sensitivities=["public"],
        companies=["Microsoft"],
        date_from=date(2025, 1, 1),
        date_to=date(2026, 12, 31),
    )
    # LLM attempts to override tenant_id and widen date_from -> locked wins
    requested = RetrievalFilter(
        tenant_id="tenant_beta",
        acl_groups=["restricted"],
        companies=["MSFT"],
        date_from=date(2020, 1, 1),
        date_to=date(2026, 6, 30),
    )
    merged, impossible = merge_security_filter(locked, requested)
    assert not impossible
    assert merged is not None
    assert merged.tenant_id == "tenant_alpha"
    assert merged.acl_groups == ["public"]
    assert merged.sensitivities == ["public"]
    assert merged.date_from == date(2025, 1, 1)
    assert merged.date_to == date(2026, 6, 30)

    # Disjoint company returns impossible=True
    disjoint = RetrievalFilter(companies=["Apple"])
    merged2, impossible2 = merge_security_filter(locked, disjoint)
    assert impossible2
    assert merged2 is None


def test_acl_isolation_across_all_agent_tools(tmp_path: Path) -> None:
    pipeline = _seed_multitenant_pipeline(tmp_path)
    try:
        alpha_scope = RetrievalFilter(
            tenant_id="tenant_alpha",
            acl_groups=["public"],
            sensitivities=["public"],
        )
        ledger = EvidenceLedger()
        tools = {
            t.name: t for t in build_rag_tools(pipeline, security_filter=alpha_scope, ledger=ledger)
        }

        # 1. Search cannot retrieve tenant_beta secret doc
        s_out = tools["search_financial_documents"].invoke(
            {"query": "secret acquisition reserve 999.9 billion Apple"}
        )
        assert "beta_secret_merger" not in s_out
        assert "999.9" not in s_out

        # 2. Catalog hides tenant_beta doc
        cat_out = tools["list_indexed_documents"].invoke({})
        assert "msft_fy26_q4_press" in cat_out
        assert "beta_secret_merger" not in cat_out

        # 3. Excel tool refuses tenant_beta workbook
        xl_out = tools["inspect_excel_sheet"].invoke({"doc_id_or_name": "beta_secret_merger"})
        assert "No accessible Excel workbook" in xl_out

        # 4. Image tools refuse tenant_beta images
        img_out = tools["inspect_document_images"].invoke({"doc_id_or_name": "beta_secret_merger"})
        assert "No accessible extracted images" in img_out
        zoom_out = tools["ask_document_image"].invoke(
            {"image_id": "img_beta_secret", "question": "What is the valuation?"}
        )
        assert "not found within your accessible corpus" in zoom_out

        # 5. Related docs refuses tenant_beta doc
        rel_out = tools["get_related_documents"].invoke({"doc_id": "beta_secret_merger"})
        assert "not found within your accessible corpus" in rel_out

        # 6. Graph tools hide tenant_beta entity (Apple) and provenance
        ent_out = tools["resolve_graph_entity"].invoke({"query": "Apple"})
        assert "organization:apple" not in ent_out
        comm_out = tools["search_graph_communities"].invoke({"topic": "Basel III"})
        assert "beta_secret_merger" not in comm_out
    finally:
        pipeline.close()


def test_progressive_disclosure_tools_and_evidence_ledger_dedup(tmp_path: Path) -> None:
    pipeline = _seed_multitenant_pipeline(tmp_path)
    try:
        ledger = EvidenceLedger()
        traces: list[ToolCallTrace] = []
        tools = {t.name: t for t in build_rag_tools(pipeline, ledger=ledger, trace_sink=traces)}

        # Compact preview + truncation hint + doc_id/parent_id metadata
        first = tools["search_financial_documents"].invoke(
            {"query": "Microsoft FY26 Q4 revenue", "company": "Microsoft", "top_k": 3}
        )
        assert "[E1]" in first
        assert "msft_fy26_q4_press::p0" in first
        assert "read_chunk_context" in first

        # Duplicate search deduplicates already-seen parent_id
        second = tools["search_financial_documents"].invoke(
            {"query": "Microsoft FY26 Q4 revenue", "company": "Microsoft", "top_k": 3}
        )
        assert "Already retrieved above as [E1]" in second

        # Async search works natively via ainvoke
        async_out = asyncio.run(
            tools["search_financial_documents"].ainvoke(
                {"query": "HKMA Liquidity Coverage Ratio", "top_k": 2}
            )
        )
        assert "hkma_lcr_attachment" in async_out

        # Drill-down into adjacent neighbor chunk (Footnote 14 at parent_index=1)
        ctx = tools["read_chunk_context"].invoke(
            {"parent_id": "msft_fy26_q4_press::p0", "window": 1}
        )
        assert "Footnote 14" in ctx
        assert "45.2%" in ctx

        # Excel row_query + col_start finds row 64 and columns beyond col 16
        xl = tools["inspect_excel_sheet"].invoke(
            {
                "doc_id_or_name": "msft_alpha_10k_xlsx",
                "sheet_name": "Income Statement",
                "row_query": "Total Cloud Revenue",
                "col_start": 15,
                "max_cols": 8,
            }
        )
        assert "Total Cloud Revenue" in xl
        assert "62.18" in xl
        assert "cols 16.." in xl

        # Image metadata + on-demand ask_document_image (mock falls back to cached transcript)
        imgs = tools["inspect_document_images"].invoke({"doc_id_or_name": "msft_fy26_q4_press"})
        assert "img_alpha_001" in imgs
        zoom = tools["ask_document_image"].invoke(
            {"image_id": "img_alpha_001", "question": "What is FY26 Q4 Cloud revenue?"}
        )
        assert "$90.0B" in zoom

        # Related docs discovers email <-> attachment and same-company filings
        rel = tools["get_related_documents"].invoke({"doc_id": "treasury_email_01"})
        assert "hkma_lcr_attachment" in rel

        # Actionable zero-hit hint when querying nonexistent company
        zero = tools["search_financial_documents"].invoke(
            {"query": "revenue", "company": "NonExistentCorp"}
        )
        assert "Available companies include" in zero

        # Calculator records [C1] in ledger
        calc = tools["financial_calculator"].invoke(
            {"expression": "(90.0 - 76.3) / 76.3 * 100", "label": "YoY Growth %"}
        )
        assert "[C1]" in calc
        assert "17.955439" in calc
        assert len(ledger.calculations()) == 1
        assert len(traces) >= 8
    finally:
        pipeline.close()


def test_iteration_budget_middleware_graceful_wrapup(tmp_path: Path) -> None:
    pipeline = _seed_multitenant_pipeline(tmp_path, max_iterations=3)
    try:
        # Scripted model tries to call tools on every turn; middleware must strip tools on turn 3
        script = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_financial_documents",
                        "args": {"query": "Microsoft FY26 Q4 revenue"},
                        "id": "call_1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_indexed_documents",
                        "args": {"company": "Microsoft"},
                        "id": "call_2",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "list_indexed_documents",
                        "args": {},
                        "id": "call_3",
                    }
                ],
            ),
        ]
        scripted_llm = _ScriptedToolChatModel(script=script)
        pipeline.chat_llm = scripted_llm
        orchestrator = AgenticRAGOrchestrator(pipeline)
        resp = orchestrator.run(
            "Compare Microsoft FY26 Q4 revenue vs FY25", mode_override="agentic"
        )

        assert resp.trace.budget_exhausted is True
        assert resp.trace.iterations == 3
        assert scripted_llm._seen_tool_counts[-1] == 0
        assert "Synthesized final answer" in resp.answer
        assert len(resp.trace.tool_calls) == 2
        assert IterationBudgetMiddleware(max_iterations=4).max_iterations == 4
    finally:
        pipeline.close()


def test_query_complexity_router(tmp_path: Path) -> None:
    cfg = _make_agent_test_config(tmp_path)
    pipeline = EnterpriseRAGPipeline(cfg, enable_llm_components=False)
    try:
        router = QueryComplexityRouter(cfg, entity_registry=pipeline.entity_registry, is_mock=True)
        assert router.route("What was Microsoft FY26 Q4 revenue?").route == "fast_rag"
        assert (
            router.route(
                "Compare Microsoft FY24 revenue vs FY26 Q4 run-rate and compute growth %"
            ).route
            == "agentic"
        )
        assert router.route("Inspect the Excel sheet for Microsoft revenue").route == "agentic"
        assert (
            router.route("What are the overall themes across all regulatory documents?").route
            == "global_map_reduce"
        )
        assert router.route("Simple question", mode_override="agentic").route == "agentic"
    finally:
        pipeline.close()


def test_verifier_citations_numbers_and_repair_loop(tmp_path: Path) -> None:
    ledger = EvidenceLedger()
    ledger.register_custom(
        doc_id="msft_fy26_q4_press",
        citation="[msft_fy26_q4_press.docx | FY26 Q4]",
        excerpt="Microsoft FY26 Q4 revenue was $90.0 billion compared to $76.3 billion.",
        source_tool="search_financial_documents",
    )
    ledger.register_calculation(
        expression="(90.0 - 76.3) / 76.3 * 100",
        result="17.955439",
        label="YoY growth",
    )

    good = verify_response(
        "Microsoft FY26 Q4 revenue reached $90.0 billion [E1], up 17.96% YoY [C1].",
        ledger,
    )
    assert good.passed is True
    assert good.cited_eids == ["E1"]
    assert not good.invalid_eids
    assert not good.unverified_numbers

    bad = verify_response(
        "Microsoft revenue was $142.5 billion [E99].",
        ledger,
    )
    assert bad.passed is False
    assert "E99" in bad.invalid_eids
    assert "$142.5 billion" in bad.unverified_numbers

    # Regression: unanchored substring match must not pass ($125.4 in evidence vs $25.4 in answer)
    sub_ledger = EvidenceLedger()
    sub_ledger.register_custom(
        doc_id="msft_fy26_q4_press",
        citation="[msft_fy26_q4_press.docx | FY26 Q4]",
        excerpt="Total operating income reached $125.4 billion in FY26.",
        source_tool="search_financial_documents",
    )
    exact_ok = verify_response("Operating income was $125.4 billion [E1].", sub_ledger)
    assert exact_ok.passed is True
    assert not exact_ok.unverified_numbers

    sub_bad = verify_response("Operating income was $25.4 billion (25.4%) [E1].", sub_ledger)
    assert sub_bad.passed is False
    assert "$25.4 billion" in sub_bad.unverified_numbers
    assert "25.4%" in sub_bad.unverified_numbers

    # End-to-end repair loop via orchestrator with scripted non-mock chat LLM
    pipeline = _seed_multitenant_pipeline(tmp_path, max_repair_attempts=1)
    try:
        script = [
            # Turn 1 (agent): calls search
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_financial_documents",
                        "args": {"query": "Microsoft FY26 Q4 revenue"},
                        "id": "call_1",
                    }
                ],
            ),
            # Turn 2 (agent): emits unverified citation [E99] & wrong number $142.5
            AIMessage(content="Microsoft FY26 Q4 revenue was $142.5 billion [E99]."),
            # Turn 3 (repair pass): fixes citation and number
            AIMessage(content="Microsoft FY26 Q4 revenue was $90.0 billion [E1]."),
        ]
        pipeline.chat_llm = _ScriptedToolChatModel(script=script)
        orchestrator = AgenticRAGOrchestrator(pipeline)
        orchestrator.is_mock = False

        resp = orchestrator.run("Verify Microsoft FY26 Q4 revenue", mode_override="agentic")
        assert resp.trace.repair_attempts == 1
        assert resp.verification.passed is True
        assert resp.confidence == "high"
        assert "$90.0" in resp.answer
        assert [c.eid for c in resp.citations] == ["E1"]
    finally:
        pipeline.close()


def test_orchestrator_routes_async_stream_and_memory(tmp_path: Path) -> None:
    pipeline = _seed_multitenant_pipeline(tmp_path)
    try:
        prompt = build_analyst_system_prompt(pipeline)
        assert pipeline.config.query_optimizer.reference_date in prompt
        assert "Microsoft" in prompt

        orchestrator = AgenticRAGOrchestrator(pipeline)

        # Fast RAG route (sync + async)
        fast_resp = orchestrator.run(
            "What was Microsoft FY26 Q4 revenue?",
            security_filter=RetrievalFilter(tenant_id="tenant_alpha"),
            mode_override="fast_rag",
        )
        assert fast_resp.trace.route == "fast_rag"
        assert fast_resp.verification.passed is True
        assert fast_resp.citations
        assert all(c.doc_id != "beta_secret_merger" for c in fast_resp.citations)

        async_resp = asyncio.run(
            orchestrator.arun(
                "What are the overall themes across all documents?",
                security_filter=RetrievalFilter(tenant_id="tenant_alpha"),
                mode_override="global_map_reduce",
            )
        )
        assert async_resp.trace.route == "global_map_reduce"
        assert async_resp.trace.evidence_count >= 1

        # Streaming + multi-turn memory with scripted model
        script = [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_financial_documents",
                        "args": {"query": "Microsoft FY26 Q4 revenue"},
                        "id": "call_s1",
                    }
                ],
            ),
            AIMessage(content="Microsoft FY26 Q4 revenue was $90.0 billion [E1]."),
            AIMessage(content="Follow-up confirmed using prior turn context [E1]."),
        ]
        scripted_llm = _ScriptedToolChatModel(script=script)
        pipeline.chat_llm = scripted_llm
        orchestrator2 = AgenticRAGOrchestrator(pipeline)

        events = list(
            orchestrator2.stream(
                "Compare Microsoft FY26 Q4 revenue",
                mode_override="agentic",
                thread_id="session-42",
            )
        )
        etypes = [e["type"] for e in events]
        assert "route" in etypes
        assert "tool" in etypes
        assert "verification" in etypes
        assert etypes[-1] == "final"

        # Turn 2 on same thread_id receives accumulated message history from InMemorySaver
        # and verifies [E1] from Turn 1 without re-searching!
        prior_msg_count = scripted_llm._seen_message_counts[-1]
        turn2 = orchestrator2.run(
            "And what about its growth?",
            mode_override="agentic",
            thread_id="session-42",
        )
        assert scripted_llm._seen_message_counts[-1] > prior_msg_count
        assert turn2.verification.passed is True
        assert turn2.confidence == "high"
        assert [c.eid for c in turn2.citations] == ["E1"]
        assert turn2.citations[0].doc_id == "msft_fy26_q4_press"
    finally:
        pipeline.close()


def test_multiturn_thread_ledger_persistence_no_id_collision_and_scope_isolation(
    tmp_path: Path,
) -> None:
    """Verify multi-turn thread_id retains [E1], avoids ID reuse on Turn 3, and isolates scopes."""
    pipeline = _seed_multitenant_pipeline(tmp_path)
    try:
        alpha_scope = RetrievalFilter(tenant_id="tenant_alpha", acl_groups=["public"])
        narrow_scope = RetrievalFilter(
            tenant_id="tenant_alpha", acl_groups=["public"], companies=["HKMA"]
        )
        script = [
            # Turn 1: searches Microsoft press release -> registers [E1]
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_financial_documents",
                        "args": {"query": "Microsoft FY26 Q4 revenue", "top_k": 1},
                        "id": "call_t1",
                    }
                ],
            ),
            AIMessage(content="Microsoft FY26 Q4 revenue was $90.0 billion [E1]."),
            # Turn 2: follow-up citing [E1] without re-searching
            AIMessage(content="As noted in [E1], Microsoft FY26 Q4 revenue was $90.0 billion."),
            # Turn 3: retrieves HKMA LCR attachment -> must get [E2] (never collide with [E1])
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "search_financial_documents",
                        "args": {"query": "HKMA Liquidity Coverage Ratio HQLA", "top_k": 1},
                        "id": "call_t3",
                    }
                ],
            ),
            AIMessage(
                content=(
                    "Microsoft revenue was $90.0 billion [E1] while HKMA requires HQLA "
                    "above 100% [E2]."
                )
            ),
            # Turn 4 (different security_filter on same thread_id): isolated empty ledger
            AIMessage(content="Reusing prior scope citation [E1] without retrieval."),
        ]
        pipeline.chat_llm = _ScriptedToolChatModel(script=script)
        orchestrator = AgenticRAGOrchestrator(pipeline)

        r1 = orchestrator.run(
            "What was Microsoft FY26 Q4 revenue?",
            security_filter=alpha_scope,
            mode_override="agentic",
            thread_id="multi-turn-1",
        )
        assert r1.verification.passed is True
        assert [c.eid for c in r1.citations] == ["E1"]
        assert r1.citations[0].doc_id == "msft_fy26_q4_press"

        r2 = orchestrator.run(
            "Confirm that revenue number.",
            security_filter=alpha_scope,
            mode_override="agentic",
            thread_id="multi-turn-1",
        )
        assert r2.verification.passed is True
        assert r2.confidence == "high"
        assert [c.eid for c in r2.citations] == ["E1"]
        assert r2.citations[0].doc_id == "msft_fy26_q4_press"

        r3 = orchestrator.run(
            "Now check HKMA LCR requirements too.",
            security_filter=alpha_scope,
            mode_override="agentic",
            thread_id="multi-turn-1",
        )
        assert r3.verification.passed is True
        assert [c.eid for c in r3.citations] == ["E1", "E2"]
        assert r3.citations[0].doc_id == "msft_fy26_q4_press"
        assert r3.citations[1].doc_id == "hkma_lcr_attachment"

        # Different security_filter on same thread_id must NOT inherit alpha_scope's ledger
        r4 = orchestrator.run(
            "Repeat Microsoft citation under narrow HKMA scope.",
            security_filter=narrow_scope,
            mode_override="agentic",
            thread_id="multi-turn-1",
        )
        assert r4.verification.passed is False
        assert "E1" in r4.verification.invalid_eids
    finally:
        pipeline.close()


def test_agent_eval_metrics_and_abstention(tmp_path: Path) -> None:
    pipeline = _seed_multitenant_pipeline(tmp_path)
    try:
        orchestrator = AgenticRAGOrchestrator(pipeline)
        queries = [
            GoldenQuery(
                query_id="q1",
                query="What was Microsoft FY26 Q4 revenue?",
                expected_doc_ids=["msft_fy26_q4_press"],
                expected_answer_facts=["Microsoft", "90.0"],
                expected_numbers=[90.0],
            ),
            GoldenQuery(
                query_id="q2",
                query="What is Mars Colony GDP?",
                expected_doc_ids=[],
                filters=RetrievalFilter(companies=["NonExistentCorp"]),
                unanswerable=True,
            ),
        ]
        responses = [
            orchestrator.run(gq.query, security_filter=gq.filters, mode_override="fast_rag")
            for gq in queries
        ]
        report = compute_agent_eval_report("fast_rag_mock", queries, responses)
        assert report.total_queries == 2
        assert report.avg_citation_recall == 1.0
        assert report.invalid_citation_rate == 0.0
        assert report.avg_numeric_accuracy == 1.0
        assert report.abstention_accuracy == 1.0

        out_path = tmp_path / "agent_eval.json"
        save_agent_eval_report(report, out_path)
        assert out_path.exists()
    finally:
        pipeline.close()


def test_scale_and_unit_aware_numeric_accuracy() -> None:
    # $59.3 million must NOT match expected 59.3 billion (in any form)
    parsed_million = extract_parsed_numbers("Microsoft Cloud revenue was $59.3 million in FY26 Q4.")
    assert match_expected_number("$59.3B", parsed_million) is False
    assert (
        match_expected_number(
            ExpectedNumber(value=59.3, scale="billion", unit="currency"),
            parsed_million,
        )
        is False
    )
    assert match_expected_number(59_300_000_000.0, parsed_million) is False

    # Equivalent representations of $59.3B MUST match
    for expr in (
        "Revenue reached $59.3 billion.",
        "Revenue reached US$59.3bn.",
        "Revenue reached $59.3B.",
        "Revenue reached $59,300 million.",
        "Revenue reached $59,300,000,000.",
    ):
        parsed = extract_parsed_numbers(expr)
        assert match_expected_number("$59.3B", parsed) is True, expr
        assert match_expected_number(59_300_000_000.0, parsed) is True, expr
        assert (
            match_expected_number(
                ExpectedNumber(value=59.3, scale="billion", unit="currency"),
                parsed,
            )
            is True
        ), expr

    # Unscaled bare 59.3 or 59.3% must NOT match $59.3B
    assert match_expected_number("$59.3B", extract_parsed_numbers("Margin was 59.3%.")) is False
    assert match_expected_number("$59.3B", extract_parsed_numbers("Value was 59.3.")) is False

    # Basis points <-> percent conversion and currency/scale rejection
    assert match_expected_number("2.5%", extract_parsed_numbers("Spread widened 250 bps.")) is True
    assert (
        match_expected_number("250 bps", extract_parsed_numbers("Spread widened 2.5 percent."))
        is True
    )
    assert (
        match_expected_number("2.5%", extract_parsed_numbers("Assets totaled $2.5 billion."))
        is False
    )

    # Thousands, accounting negatives, and tight sub-1% tolerance
    assert match_expected_number("$250k", extract_parsed_numbers("Fee was $250,000.")) is True
    assert (
        match_expected_number("-$12.4B", extract_parsed_numbers("Net loss was ($12.4 billion)."))
        is True
    )
    assert (
        match_expected_number("0.12%", extract_parsed_numbers("Delinquency stood at 0.16%."))
        is False
    )
    assert (
        match_expected_number("0.12%", extract_parsed_numbers("Delinquency stood at 0.12%."))
        is True
    )

    # CJK ten-thousand (萬/万 = 1e4) & hundred-million (億/亿 = 1e8) exact roundtrip & cross-scale
    assert match_expected_number("593億", extract_parsed_numbers("營收達 593億")) is True
    assert match_expected_number("593億", extract_parsed_numbers("Revenue reached 59.3B")) is True
    assert match_expected_number("593萬", extract_parsed_numbers("593億")) is False
    assert match_expected_number("$59.3B", extract_parsed_numbers("營收達 $593億")) is True

    # Legacy bare-float golden schema still matches displayed mantissa
    assert match_expected_number(90.0, extract_parsed_numbers("Revenue was $90.0 billion.")) is True

    # End-to-end score_agent_item rejects wrong scale ($59.3M vs expected $59.3B)
    gq = GoldenQuery(
        query_id="q_scale",
        query="What was Microsoft Cloud revenue?",
        expected_doc_ids=["msft_q4"],
        expected_numbers=["$59.3B", "27%"],
    )
    ev = EvidenceItem(
        eid="E1",
        doc_id="msft_q4",
        citation="[msft_q4]",
        excerpt="Microsoft Cloud revenue was $59.3 billion, up 27%.",
        source_tool="search_financial_documents",
    )
    bad_resp = AnalystResponse(
        answer="Microsoft Cloud revenue was $59.3 million, up 27% [E1].",
        citations=[ev],
        trace=AgentTrace(route="fast_rag"),
    )
    good_resp = AnalystResponse(
        answer="Microsoft Cloud revenue was $59,300 million, up 2700 bps [E1].",
        citations=[ev],
        trace=AgentTrace(route="fast_rag"),
    )
    assert score_agent_item(gq, bad_resp).numeric_accuracy == pytest.approx(0.5)
    assert score_agent_item(gq, good_resp).numeric_accuracy == pytest.approx(1.0)
