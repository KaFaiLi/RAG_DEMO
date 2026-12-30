"""Offline unit & integration tests for P2b:
- Row-group hierarchical Markdown table splitting
- Multi-valued fiscal_periods canonicalization, extraction & pre-filtering
- Multi-container ParentChunk span tracking, GraphRAG window attribution & EvidenceLedger citations
"""

from __future__ import annotations

from pathlib import Path

from src.agent.evidence import EvidenceLedger, format_citation
from src.agent.tools import build_rag_tools
from src.chunking.parent_child import ParentChildChunker, TokenCounter
from src.chunking.table_splitter import classify_table_row, segment_blocks, split_table_block
from src.config import AppConfig, GraphConfig, VectorStoreConfig
from src.graph.canonicalizer import EntityCanonicalizer
from src.graph.store import SQLiteGraphStore
from src.indexing.bm25 import BM25SparseEncoder
from src.indexing.parent_store import ParentStore
from src.indexing.vector_store import QdrantHybridStore, normalize_fiscal_period_key
from src.pipeline import EnterpriseRAGPipeline
from src.preprocessing.metadata_extractor import enrich_metadata, extract_fiscal_periods
from src.retrieval.graph_search import (
    GraphSearcher,
    matches_retrieval_filter,
    select_focused_passage_window_with_span,
)
from src.schemas import (
    DocumentMetadata,
    GraphEntity,
    GraphMention,
    ParentChunk,
    RawDocument,
    RetrievalFilter,
    RetrievalResult,
)

# ==============================================================================
# 1. Row-Group Hierarchical Table Splitting
# ==============================================================================


def test_row_group_headers_1level_income_statement_and_summary_closing() -> None:
    header = "| Line Item | FY24 ($M) | FY25 ($M) |"
    sep = "| --- | --- | --- |"
    rows = [
        "| Operating expenses: |  |  |",
        *[
            f"| Operating line item {i:02d} | {1000 + i * 10} | {1100 + i * 12} |"
            for i in range(1, 16)
        ],
        "| Other | 1,420 | 1,610 |",
        "| Total operating expenses | 18,900 | 21,300 |",
        "| Other income (expense): |  |  |",
        *[f"| Non-operating item {i:02d} | {50 + i} | {60 + i} |" for i in range(1, 12)],
        "| Total other income | 650 | 780 |",
    ]
    md = "## Sheet: Income Statement\n\n" + "\n".join([header, sep, *rows])
    doc = RawDocument(
        doc_id="inc_stmt",
        content=md,
        metadata=DocumentMetadata(
            doc_id="inc_stmt",
            title="Consolidated Income Statement",
            source_path="inc_stmt.xlsx",
            file_format="xlsx",
        ),
    )

    chunker = ParentChildChunker(
        parent_token_size=420,
        parent_max_token_size=500,
        child_token_size=140,
        child_overlap_ratio=0.1,
        table_aware=True,
        preserve_table_row_groups=True,
    )
    parents, children = chunker.chunk_document(doc)
    assert len(children) >= 4

    other_children = [c for c in children if "| Other | 1,420 | 1,610 |" in c.text]
    assert len(other_children) == 1
    assert header in other_children[0].text
    assert "| Operating expenses: |  |  |" in other_children[0].text

    total_opex_children = [c for c in children if "| Total operating expenses |" in c.text]
    assert len(total_opex_children) == 1
    assert "| Operating expenses: |  |  |" in total_opex_children[0].text

    # After Total operating expenses closes the group, downstream non-operating chunks
    # must carry "Other income (expense):" and must NOT leak "Operating expenses:".
    late_nonop = [c for c in children if "| Non-operating item 11 |" in c.text]
    assert len(late_nonop) == 1
    assert "| Other income (expense): |  |  |" in late_nonop[0].text
    assert "| Operating expenses: |  |  |" not in late_nonop[0].text

    # Token bounds strictly respected on every emitted parent and child.
    counter = TokenCounter()
    for p in parents:
        assert p.token_count == counter.count(p.text)
        assert p.token_count <= 500
    for c in children:
        assert c.token_count <= chunker.embedding_max_tokens


def test_row_group_headers_2level_balance_sheet_hierarchy() -> None:
    header = "| Balance Sheet Item | FY24 | FY25 |"
    sep = "| --- | --- | --- |"
    rows = [
        "| Assets |  |  |",
        "| Current assets: |  |  |",
        *[f"| Current asset line {i:02d} | {100 + i} | {120 + i} |" for i in range(1, 14)],
        "| Total current assets | 50,000 | 55,000 |",
        "| Non-current assets: |  |  |",
        *[f"| Non-current asset line {i:02d} | {300 + i} | {340 + i} |" for i in range(1, 14)],
        "| Total assets | 200,000 | 220,000 |",
        "| Liabilities and stockholders' equity |  |  |",
        "| Current liabilities: |  |  |",
        *[f"| Current liability line {i:02d} | {80 + i} | {90 + i} |" for i in range(1, 12)],
        "| Total current liabilities | 25,000 | 28,000 |",
    ]
    md = "\n".join([header, sep, *rows])
    blocks = segment_blocks(md)
    assert len(blocks) == 1
    counter = TokenCounter()
    pieces = split_table_block(
        blocks[0],
        budget=130,
        count=counter.count,
        truncate=counter.truncate,
        split_text=lambda t, sz: [t],
        preserve_row_groups=True,
    )
    assert len(pieces) >= 4
    assert all(counter.count(p) <= 130 for p in pieces)

    # Late current-asset row gets BOTH "Assets" and "Current assets:".
    ca_piece = next(p for p in pieces if "| Current asset line 13 |" in p)
    assert "| Assets |  |  |" in ca_piece
    assert "| Current assets: |  |  |" in ca_piece

    # Late non-current-asset row gets "Assets" and "Non-current assets:" (NOT "Current assets:").
    nca_piece = next(p for p in pieces if "| Non-current asset line 13 |" in p)
    assert "| Assets |  |  |" in nca_piece
    assert "| Non-current assets: |  |  |" in nca_piece
    assert "| Current assets: |  |  |" not in nca_piece

    # Late current-liability row gets "Liabilities..." and "Current liabilities:" (NOT "Assets").
    cl_piece = next(p for p in pieces if "| Current liability line 11 |" in p)
    assert "| Liabilities and stockholders' equity |  |  |" in cl_piece
    assert "| Current liabilities: |  |  |" in cl_piece
    assert "| Assets |  |  |" not in cl_piece


def test_row_group_classification_excel_merge_dash_vs_zero_line_item() -> None:
    # Empty trailing cells -> group_header
    assert classify_table_row("| Operating expenses: |  |  |")[0] == "group_header"
    assert classify_table_row("| **Current assets** |  |  |")[:2] == ("group_header", 2)
    # Excel horizontal merge propagation -> group_header
    assert (
        classify_table_row("| Operating expenses: | Operating expenses: | Operating expenses: |")[0]
        == "group_header"
    )
    # Dash-placeholder section header -> group_header
    assert (
        classify_table_row("| Cash flows from investing activities | — | — |")[0] == "group_header"
    )
    # GAAP zero-value line item with dashes must stay "data" (never clobber active group!)
    assert classify_table_row("| Restructuring charges | — | — |")[0] == "data"
    # Summary rows excluded from group headers
    assert classify_table_row("| Total |  |  |")[0] == "summary"
    assert classify_table_row("| Subtotal | 100 | 120 |")[0] == "summary"
    assert classify_table_row("| 流动资产合计 | 500 | 600 |")[0] == "summary"
    # Escaped pipes inside a label cell handled safely
    assert classify_table_row(r"| Research \| Development: |  |  |")[0] == "group_header"

    # End-to-end check: Restructuring charges | — | — | does NOT replace Operating expenses:
    md = "\n".join(
        [
            "| Line Item | FY24 | FY25 |",
            "| --- | --- | --- |",
            "| Operating expenses: |  |  |",
            *[f"| R&D program {i:02d} | {100 + i} | {110 + i} |" for i in range(1, 8)],
            "| Restructuring charges | — | — |",
            *[f"| SG&A expense {i:02d} | {200 + i} | {220 + i} |" for i in range(1, 8)],
            "| Other | 1,420 | 1,610 |",
        ]
    )
    counter = TokenCounter()
    pieces = split_table_block(
        segment_blocks(md)[0],
        budget=100,
        count=counter.count,
        truncate=counter.truncate,
        split_text=lambda t, sz: [t],
        preserve_row_groups=True,
    )
    other_piece = next(p for p in pieces if "| Other | 1,420 | 1,610 |" in p)
    assert "| Operating expenses: |  |  |" in other_piece
    assert "| Restructuring charges | — | — |" not in other_piece.splitlines()[:4]


def test_row_group_budget_cap_and_disable_toggle() -> None:
    md = "\n".join(
        [
            "| Line Item | FY24 | FY25 |",
            "| --- | --- | --- |",
            "| Consolidated Operating Expenses and Corporate Overhead Section: |  |  |",
            *[f"| Item {i:02d} | {100 + i} | {200 + i} |" for i in range(1, 16)],
        ]
    )
    counter = TokenCounter()
    block = segment_blocks(md)[0]

    # Tight budget must still strictly satisfy count(piece) <= budget.
    tight_pieces = split_table_block(
        block,
        budget=50,
        count=counter.count,
        truncate=counter.truncate,
        split_text=lambda t, sz: [t[: sz * 2]],
        preserve_row_groups=True,
    )
    assert len(tight_pieces) >= 2
    assert all(counter.count(p) <= 50 for p in tight_pieces)

    # Toggle preserve_row_groups=False omits row-group breadcrumbs on continuation pieces.
    off_pieces = split_table_block(
        block,
        budget=110,
        count=counter.count,
        truncate=counter.truncate,
        split_text=lambda t, sz: [t],
        preserve_row_groups=False,
    )
    assert len(off_pieces) >= 2
    assert "Consolidated Operating Expenses" not in off_pieces[-1]


# ==============================================================================
# 2. Multi-Valued fiscal_periods Canonicalization, Extraction & Pre-Filtering
# ==============================================================================


def test_normalize_fiscal_period_key_canonical_equivalences() -> None:
    # Fiscal year equivalences
    for raw in ("FY24", "FY2024", "FY 2024", "FY-24", "FY'24", "Fiscal Year 2024", "Fiscal 2024"):
        assert normalize_fiscal_period_key(raw) == "fy24", raw

    # Fiscal quarter equivalences
    for raw in ("Q4 FY26", "FY26 Q4", "Q4 FY2026", "FY2026 Q4", "FY26-Q4", "4Q FY26"):
        assert normalize_fiscal_period_key(raw) == "fy26 q4", raw

    # Calendar quarter equivalences (distinct from fiscal quarter)
    for raw in ("Q3 2026", "2026 Q3", "Q3-2026", "2026-Q3", "3Q26", "3Q 2026", "Q3'26"):
        assert normalize_fiscal_period_key(raw) == "2026 q3", raw
    assert normalize_fiscal_period_key("Q3 2026") != normalize_fiscal_period_key("FY26 Q3")

    # Calendar half-year equivalences
    for raw in ("1H26", "H1 2026", "1H 2026", "2026 H1", "H1 26", "H1'26"):
        assert normalize_fiscal_period_key(raw) == "2026 h1", raw

    # Fiscal half-year equivalences
    for raw in ("FY26 H1", "H1 FY26", "1H FY2026", "FY2026 1H"):
        assert normalize_fiscal_period_key(raw) == "fy26 h1", raw


def test_metadata_sync_and_comparative_10k_period_extraction() -> None:
    # DocumentMetadata syncs primary fiscal_period first & deduplicates normalized aliases.
    meta = DocumentMetadata(
        doc_id="d1",
        title="Filing",
        source_path="filing.pdf",
        fiscal_period="FY25",
        fiscal_periods=["FY2025", "FY2024", "FY24", "FY23"],
    )
    assert meta.fiscal_periods == ["FY25", "FY2024", "FY23"]

    content = (
        "# Microsoft FY25 Form 10-K\n\n"
        "## Income Statement\n\n"
        "| Line Item ($M) | 2025 | 2024 | 2023 |\n"
        "| --- | --- | --- | --- |\n"
        "| Total revenue | 281,700 | 245,122 | 211,915 |\n"
        "| Operating income | 128,500 | 109,433 | 88,523 |\n\n"
        "## Risk Factors\n\n"
        + ("Macroeconomic and cloud competition risks remain elevated across global markets. " * 25)
        + "\n\n## Debt Maturities\n\n"
        + ("Long-term senior notes mature in FY29 and FY30 under fixed-rate indentures. " * 15)
    )
    doc = RawDocument(
        doc_id="msft_fy25_10k",
        content=content,
        metadata=DocumentMetadata(
            doc_id="msft_fy25_10k",
            title="",
            source_path="msft_fy25_10k.pdf",
            file_format="pdf",
            has_tables=True,
        ),
    )
    enrich_metadata(doc)
    assert doc.metadata.fiscal_period == "FY25"
    doc_norm = {normalize_fiscal_period_key(p) for p in doc.metadata.fiscal_periods}
    assert {"fy25", "fy24", "fy23", "fy29", "fy30"} <= doc_norm

    # Chunk-level granularity: comparative table covers FY25/FY24/FY23,
    # while isolated Risk Factors chunk covers only primary FY25 (no FY29 leakage!).
    chunker = ParentChildChunker(parent_token_size=220, child_token_size=140, min_chunk_tokens=10)
    _parents, children = chunker.chunk_document(doc)
    tbl_children = [c for c in children if "245,122" in c.text]
    assert tbl_children
    tbl_keys = {normalize_fiscal_period_key(p) for p in tbl_children[0].metadata.fiscal_periods}
    assert {"fy25", "fy24", "fy23"} <= tbl_keys

    risk_children = [c for c in children if "Macroeconomic and cloud competition" in c.text]
    assert risk_children
    risk_keys = {normalize_fiscal_period_key(p) for p in risk_children[0].metadata.fiscal_periods}
    assert risk_keys == {"fy25"}
    assert "fy29" not in risk_keys

    # Bare prose years (e.g. founding year) are NOT falsely extracted as fiscal periods.
    assert extract_fiscal_periods("Founded in 1975 and expanded globally in 2010.") == []


def test_qdrant_graph_and_tools_multi_period_prefiltering(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    (raw_dir / "msft_fy25_10k.md").write_text(
        "# Microsoft FY25 Form 10-K\n\n"
        "## Consolidated Statements of Income\n\n"
        "| Line Item ($M) | FY2025 | FY2024 | FY2023 |\n"
        "| --- | --- | --- | --- |\n"
        "| Total revenue | 281,700 | 245,122 | 211,915 |\n"
        "| Operating income | 128,500 | 109,433 | 88,523 |\n",
        encoding="utf-8",
    )
    (raw_dir / "msft_fy26_q4_earnings.md").write_text(
        "# Microsoft FY26 Q4 Earnings Release\n\n"
        "## Financial Highlights\n\n"
        "| Metric ($B) | FY26 Q4 | FY25 Q4 |\n"
        "| --- | --- | --- |\n"
        "| Revenue | 76.4 | 66.4 |\n",
        encoding="utf-8",
    )

    cfg = AppConfig(root_dir=tmp_path)
    cfg.embedding.provider = "mock"
    cfg.llm.provider = "mock"
    cfg.reranker.provider = "lexical"
    cfg.project.raw_data_dir = str(raw_dir)
    cfg.project.processed_dir = str(tmp_path / "processed")
    cfg.project.images_dir = str(tmp_path / "processed" / "images")
    cfg.project.parent_store_path = str(tmp_path / "parent_store.db")
    cfg.project.bm25_stats_path = str(tmp_path / "bm25_stats.json")
    cfg.project.parsed_docs_path = str(tmp_path / "parsed_docs.jsonl")
    cfg.project.dedup_report_path = str(tmp_path / "dedup_report.json")
    cfg.project.ingest_lock_path = str(tmp_path / ".ingest.lock")
    cfg.preprocessing.qa_sample_path = str(tmp_path / "qa_sample.jsonl")
    cfg.preprocessing.vision_cache_path = str(tmp_path / "vision_cache.db")
    cfg.embedding.cache_path = str(tmp_path / "emb_cache.db")
    cfg.vector_store.storage_path = str(tmp_path / "qdrant")
    cfg.graph.storage_path = str(tmp_path / "graph.db")

    assert "fiscal_periods_norm" in QdrantHybridStore._remote_payload_index_schemas()

    pipeline = EnterpriseRAGPipeline(cfg, enable_llm_components=False)
    try:
        pipeline.ingest(raw_dir=raw_dir, skip_vision=True, reset=True)

        # Filter with FY24 AND FY2024 must both pre-filter to msft_fy25_10k comparative table!
        for period_query in ("FY24", "FY2024"):
            hits, _ = pipeline.retrieve(
                "Microsoft total revenue operating income",
                filters=RetrievalFilter(fiscal_periods=[period_query]),
                mode="hybrid",
                use_query_optimizer=False,
                top_k=5,
            )
            assert hits, f"Expected comparative hit for {period_query}"
            assert {h.doc_id for h in hits} == {"msft_fy25_10k"}
            assert matches_retrieval_filter(
                hits[0].metadata, RetrievalFilter(fiscal_periods=[period_query])
            )

        # Filter with Q4 FY25 must hit msft_fy26_q4_earnings comparative table!
        q4_hits, _ = pipeline.retrieve(
            "Microsoft revenue",
            filters=RetrievalFilter(fiscal_periods=["Q4 FY25"]),
            mode="hybrid",
            use_query_optimizer=False,
            top_k=5,
        )
        assert q4_hits
        assert {h.doc_id for h in q4_hits} == {"msft_fy26_q4_earnings"}

        # list_indexed_documents also matches comparative periods
        tools = build_rag_tools(pipeline)
        list_tool = next(t for t in tools if t.name == "list_indexed_documents")
        listed = list_tool.invoke({"fiscal_period": "FY2024"})
        assert "msft_fy25_10k" in listed
        assert "msft_fy26_q4_earnings" not in listed
    finally:
        pipeline.close()


# ==============================================================================
# 3. Multi-Container ParentChunk Spans, GraphRAG Attribution & Citation Fidelity
# ==============================================================================


def test_packed_parent_spans_and_format_citation() -> None:
    slides = [
        f"## Slide {i}: Topic {i}\n\n"
        f"Slide {i} covers quarterly business metrics and margin commentary for segment {i}."
        for i in range(1, 7)
    ]
    deck = RawDocument(
        doc_id="deck_6",
        content="\n\n".join(slides),
        metadata=DocumentMetadata(
            doc_id="deck_6",
            title="Earnings Deck",
            source_path="q4_deck.pptx",
            file_format="pptx",
            fiscal_period="FY26 Q4",
        ),
    )
    chunker = ParentChildChunker(parent_token_size=1024, child_token_size=128, min_chunk_tokens=10)
    parents, children = chunker.chunk_document(deck)
    assert len(parents) == 1
    p_meta = parents[0].metadata
    assert p_meta.slide_num == 1
    assert p_meta.extra["slides"] == [1, 2, 3, 4, 5, 6]
    assert p_meta.extra["slide_range"] == [1, 6]
    assert format_citation(p_meta) == "[q4_deck.pptx | FY26 Q4 | Slides 1–6]"

    # Children remain strictly single-container with exact slide citations.
    assert [c.metadata.slide_num for c in children] == [1, 2, 3, 4, 5, 6]
    for c in children:
        assert "slides" not in c.metadata.extra
        assert (
            format_citation(c.metadata)
            == f"[q4_deck.pptx | FY26 Q4 | Slide {c.metadata.slide_num}]"
        )

    # Multi-page and multi-sheet citation formatting
    pdf_meta = DocumentMetadata(
        doc_id="p1",
        title="Filing",
        source_path="filing.pdf",
        page_num=2,
        extra={"pages": [2, 3, 4], "page_range": [2, 4]},
    )
    assert format_citation(pdf_meta) == "[filing.pdf | Pages 2–4]"

    xlsx_meta = DocumentMetadata(
        doc_id="x1",
        title="Workbook",
        source_path="model.xlsx",
        sheet_name="Summary",
        extra={"sheets": ["Summary", "Income", "Notes"]},
    )
    assert format_citation(xlsx_meta) == "[model.xlsx | Sheets: Summary, Income, Notes]"


def test_graph_search_local_attributes_winning_slide_and_split_table_window(
    tmp_path: Path,
) -> None:
    # Build a 6-slide deck packed into 1 ParentChunk where Slide 6 holds a long table with row groups.
    slide_blocks = [
        f"## Slide {i}: Overview {i}\n\n"
        f"Routine operational update for slide {i} discussing general market conditions and outlook."
        for i in range(1, 6)
    ]
    slide6_table = "\n".join(
        [
            "## Slide 6: Capital Allocation",
            "",
            "| Allocation Category | FY25 ($B) | FY26 ($B) |",
            "| --- | --- | --- |",
            "| Infrastructure investments: |  |  |",
            *[
                f"| Regional datacenter buildout {i:02d} | {1.0 + i} | {1.5 + i} |"
                for i in range(1, 10)
            ],
            "| Azure AI GPU clusters | 14.2 | 21.8 |",
        ]
    )
    deck = RawDocument(
        doc_id="msft_deck",
        content="\n\n".join([*slide_blocks, slide6_table]),
        metadata=DocumentMetadata(
            doc_id="msft_deck",
            title="Microsoft Q4 Deck",
            source_path="msft_q4_deck.pptx",
            file_format="pptx",
            company="Microsoft",
            fiscal_period="FY26 Q4",
        ),
    )
    chunker = ParentChildChunker(parent_token_size=1200, child_token_size=140, min_chunk_tokens=10)
    parents, _ = chunker.chunk_document(deck)
    assert len(parents) == 1
    parent: ParentChunk = parents[0]
    assert parent.metadata.extra["slides"] == [1, 2, 3, 4, 5, 6]

    # Direct span tracking on synthesized table window (header + row-group + bottom row)
    focused, w_start, w_end = select_focused_passage_window_with_span(
        parent.text,
        "Azure AI GPU clusters 21.8",
        max_chars=320,
    )
    assert "| Allocation Category | FY25 ($B) | FY26 ($B) |" in focused
    assert "| Infrastructure investments: |  |  |" in focused
    assert "| Azure AI GPU clusters | 14.2 | 21.8 |" in focused
    slide6_offset = parent.text.index("## Slide 6:")
    assert w_start >= slide6_offset
    assert w_end <= len(parent.text)

    # Full GraphSearcher.search_local attribution -> metadata must resolve to Slide 6 (not Slide 1!)
    pstore = ParentStore(tmp_path / "parents.db")
    gstore = SQLiteGraphStore(tmp_path / "graph.db")
    try:
        pstore.upsert_documents([deck])
        pstore.upsert_parents([parent])
        canon = EntityCanonicalizer()
        ent: GraphEntity = canon.canonicalize("Microsoft")
        gstore.upsert_document_graph(
            doc_id=deck.doc_id,
            entities=[ent],
            relations=[],
            mentions=[
                GraphMention(
                    entity_id=ent.entity_id,
                    doc_id=deck.doc_id,
                    parent_id=parent.parent_id,
                    surface_form="Microsoft",
                    confidence=1.0,
                )
            ],
        )
        searcher = GraphSearcher(
            config=GraphConfig(
                enabled=True,
                enable_entity_embeddings=False,
                local_window_chars=320,
            ),
            graph_store=gstore,
            parent_store=pstore,
            canonicalizer=canon,
        )
        cands, _ctx, _trace = searcher.search_local("Microsoft Azure AI GPU clusters 21.8")
        assert len(cands) == 1
        hit_meta: DocumentMetadata = cands[0]["metadata"]
        assert hit_meta.slide_num == 6
        assert "slides" not in hit_meta.extra
        assert "slide_range" not in hit_meta.extra
        assert format_citation(hit_meta) == "[msft_q4_deck.pptx | FY26 Q4 | Slide 6]"
    finally:
        gstore.close()
        pstore.close()


def test_evidence_ledger_merges_containers_on_duplicate_parent_id() -> None:
    ledger = EvidenceLedger()
    parent_text = "## Slide 4\nRevenue...\n\n## Slide 5\nMargins...\n\n## Slide 6\nCapex..."

    def _make_hit(slide: int, child_id: str, periods: list[str]) -> RetrievalResult:
        return RetrievalResult(
            child_id=child_id,
            parent_id="deck_p_0000",
            doc_id="deck",
            child_text=f"Slide {slide} excerpt",
            parent_text=parent_text,
            score=0.9,
            source="reranked",
            metadata=DocumentMetadata(
                doc_id="deck",
                title="Earnings Deck",
                source_path="deck.pptx",
                file_format="pptx",
                fiscal_period="FY26 Q4",
                fiscal_periods=periods,
                slide_num=slide,
            ),
        )

    item1, dup1 = ledger.register_retrieval_hit(_make_hit(4, "c_4", ["FY26 Q4"]))
    assert not dup1
    assert item1.eid == "E1"
    assert item1.citation == "[deck.pptx | FY26 Q4 | Slide 4]"

    # Second hit from Slide 6 sharing the same packed parent upgrades [E1] to Slides 4, 6
    item2, dup2 = ledger.register_retrieval_hit(_make_hit(6, "c_6", ["FY26 Q4", "FY25 Q4"]))
    assert dup2
    assert item2.eid == "E1"
    assert item2.citation == "[deck.pptx | FY26 Q4 | Slides 4, 6]"
    assert ledger.get("E1") is not None
    assert ledger.get("E1").citation == "[deck.pptx | FY26 Q4 | Slides 4, 6]"  # type: ignore[union-attr]
    assert ledger.items()[0].citation == "[deck.pptx | FY26 Q4 | Slides 4, 6]"
    assert ledger.items()[0].metadata["slides"] == [4, 6]
    assert set(ledger.items()[0].metadata["fiscal_periods"]) == {"FY26 Q4", "FY25 Q4"}

    # Third hit from Slide 5 makes the span contiguous -> Slides 4–6
    item3, dup3 = ledger.register_retrieval_hit(_make_hit(5, "c_5", ["FY26 Q4"]))
    assert dup3
    assert item3.eid == "E1"
    assert item3.citation == "[deck.pptx | FY26 Q4 | Slides 4–6]"
    assert len(ledger.items()) == 1


def test_vector_store_bm25_smoke_with_explicit_fiscal_periods(tmp_path: Path) -> None:
    """Direct ChildChunk upsert with explicit fiscal_periods matches pre-filter without chunker."""
    bm25 = BM25SparseEncoder()
    store = QdrantHybridStore(
        config=VectorStoreConfig(storage_path=str(tmp_path / "qdrant")),
        vector_dim=4,
        bm25_encoder=bm25,
        storage_path=tmp_path / "qdrant",
    )
    try:
        from src.schemas import ChildChunk

        chunks = [
            ChildChunk(
                child_id="c1",
                parent_id="p1",
                doc_id="d1",
                text="Comparative revenue FY2024 vs FY2025",
                dense_vector=[1.0, 0.0, 0.0, 0.0],
                metadata=DocumentMetadata(
                    doc_id="d1",
                    title="FY25 10-K",
                    source_path="10k.pdf",
                    fiscal_period="FY25",
                    fiscal_periods=["FY25", "FY24", "FY23"],
                ),
            ),
            ChildChunk(
                child_id="c2",
                parent_id="p2",
                doc_id="d2",
                text="Half-year 1H26 liquidity review",
                dense_vector=[1.0, 0.0, 0.0, 0.0],
                metadata=DocumentMetadata(
                    doc_id="d2",
                    title="1H26 Liquidity",
                    source_path="liq.pdf",
                    fiscal_period="2026 H1",
                    fiscal_periods=["1H26"],
                ),
            ),
        ]
        bm25.fit([c.text for c in chunks])
        store.ensure_collection(recreate=True)
        store.upsert_chunks(chunks)

        hits_fy24 = store.search_dense(
            [1.0, 0.0, 0.0, 0.0],
            top_k=5,
            filters=RetrievalFilter(fiscal_periods=["FY2024"]),
        )
        assert [h["doc_id"] for h in hits_fy24] == ["d1"]

        hits_h1 = store.search_dense(
            [1.0, 0.0, 0.0, 0.0],
            top_k=5,
            filters=RetrievalFilter(fiscal_periods=["H1 2026"]),
        )
        assert [h["doc_id"] for h in hits_h1] == ["d2"]
    finally:
        store.close()
