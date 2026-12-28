"""Tests for SQLite caching, CachedBatchEmbedder, and LangChain Parent-Child chunking."""

from __future__ import annotations

from pathlib import Path

from langchain_core.embeddings import Embeddings
from src.cache import EmbeddingCache, VisionDescriptionCache, make_text_cache_key
from src.chunking.parent_child import ParentChildChunker
from src.embedding.embedder import CachedBatchEmbedder
from src.schemas import DocumentMetadata, RawDocument


class _CountingEmbeddings(Embeddings):
    def __init__(self) -> None:
        self.calls: int = 0
        self.embedded_texts: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        self.embedded_texts.extend(texts)
        return [[float(len(t)), 1.0, 0.5] for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        return [float(len(text)), 1.0, 0.5]


def test_embedding_cache_version_isolation_and_normalization(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "emb.db")
    try:
        k1 = make_text_cache_key("Revenue  was\n$90B", "model-v1")
        k2 = make_text_cache_key("Revenue was $90B", "model-v1")
        k3 = make_text_cache_key("Revenue was $90B", "model-v2")
        assert k1 == k2
        assert k1 != k3

        cache.set_many({k1: [0.1, 0.2]}, "model-v1")
        hits = cache.get_many([k2, k3])
        assert hits == {k1: [0.1, 0.2]}
        assert cache.count() == 1
    finally:
        cache.close()


def test_vision_cache_roundtrip(tmp_path: Path) -> None:
    vcache = VisionDescriptionCache(tmp_path / "vision.db")
    try:
        vcache.set("abc:gpt-4o", "Bar chart showing revenue growth", "gpt-4o")
        assert vcache.get("abc:gpt-4o") == "Bar chart showing revenue growth"
        assert vcache.get("missing") is None
    finally:
        vcache.close()


def test_cached_batch_embedder_skips_hits_and_dedupes(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "emb.db")
    inner = _CountingEmbeddings()
    embedder = CachedBatchEmbedder(
        embeddings=inner,
        cache=cache,
        model_version="azure:test:3d",
        batch_size=2,
        max_concurrency=1,
    )
    try:
        vecs1, stats1 = embedder.embed_texts(["Alpha", "Beta", "Alpha", "Gamma"])
        assert len(vecs1) == 4
        assert stats1["cache_hits"] == 0
        assert stats1["cache_misses"] == 3  # "Alpha" deduplicated
        assert stats1["api_batches"] == 2
        assert inner.calls == 2

        # Second call should be 100% cache hit with zero API calls
        vecs2, stats2 = embedder.embed_texts(["Alpha", "Beta", "Gamma"])
        assert vecs2 == [*vecs1[:2], vecs1[3]]
        assert stats2["cache_hits"] == 3
        assert stats2["cache_misses"] == 0
        assert inner.calls == 2
    finally:
        cache.close()


def test_parent_child_chunker_bounds_fk_and_cjk_separators() -> None:
    paragraphs = [
        f"## Section {i}\n\n"
        + (
            "Microsoft Azure cloud revenue accelerated strongly in fiscal year 2026 quarter four. "
            * 25
        )
        + "本季度企业云业务同比增长27%。营业利润率保持稳健。"
        for i in range(1, 5)
    ]
    doc = RawDocument(
        doc_id="msft_test",
        content="\n\n".join(paragraphs),
        metadata=DocumentMetadata(
            doc_id="msft_test",
            title="MSFT Test Report",
            source_path="msft_test.md",
            company="Microsoft",
            fiscal_period="FY26 Q4",
        ),
    )

    chunker = ParentChildChunker(
        parent_token_size=512,
        parent_max_token_size=700,
        child_token_size=128,
        child_overlap_ratio=0.15,
        embedding_max_tokens=256,
    )
    parents, children = chunker.chunk_document(doc)
    assert len(parents) >= 3
    assert len(children) > len(parents)

    parent_ids = {p.parent_id for p in parents}
    assert [p.parent_index for p in parents] == list(range(len(parents)))
    for p in parents:
        assert p.token_count <= 700
    for c in children:
        assert c.parent_id in parent_ids
        assert c.token_count <= 256
        assert "[MSFT Test Report" in c.text

    lc_docs = chunker.to_langchain_documents(children[:2])
    assert len(lc_docs) == 2
    assert lc_docs[0].metadata["doc_id"] == "msft_test"


def test_table_aware_chunking_repeats_header_in_every_child_and_parent() -> None:
    header = "| Metric | FY2020 | FY2021 | FY2022 | FY2023 | FY2024 | FY2025 | Notes |"
    sep = "| --- | --- | --- | --- | --- | --- | --- | --- |"
    rows = [
        f"| Line item {i:03d} | {100 + i} | {110 + i} | {120 + i} | {130 + i} | {140 + i} | {150 + i} | Stable growth |"
        for i in range(1, 201)
    ]
    md = "## Sheet: Income Statement [structured_dataset]\n\n" + "\n".join([header, sep, *rows])
    doc = RawDocument(
        doc_id="wide_table_doc",
        content=md,
        metadata=DocumentMetadata(
            doc_id="wide_table_doc",
            title="Annual Financials",
            source_path="annual.xlsx",
            file_format="xlsx",
        ),
    )

    chunker = ParentChildChunker(
        parent_token_size=512,
        parent_max_token_size=600,
        child_token_size=180,
        child_overlap_ratio=0.15,
        table_aware=True,
        table_row_overlap=0,
    )
    parents, children = chunker.chunk_document(doc)
    assert len(parents) > 2
    assert len(children) > len(parents)

    for p in parents:
        assert header in p.text
        assert "| --- |" in p.text or "|---|" in p.text
    for c in children:
        assert header in c.text
        assert "| --- |" in c.text or "|---|" in c.text
        assert c.metadata.sheet_name == "Income Statement"


def test_exact_slide_and_page_location_metadata_and_tiny_merge() -> None:
    slides = [
        f"## Slide {i}: Topic {i}\n\n"
        + f"Key performance indicators for quarter {i} showed resilient margin expansion across core segments."
        for i in range(1, 7)
    ]
    deck = RawDocument(
        doc_id="deck_6",
        content="\n\n".join(slides),
        metadata=DocumentMetadata(
            doc_id="deck_6", title="Earnings Deck", source_path="deck.pptx", file_format="pptx"
        ),
    )
    chunker = ParentChildChunker(
        parent_token_size=1024,
        child_token_size=128,
        min_chunk_tokens=10,
    )
    parents, children = chunker.chunk_document(deck)
    # Small deck packs into 1 parent, but every child gets its exact slide_num.
    assert len(parents) == 1
    seen_slides = [c.metadata.slide_num for c in children]
    assert seen_slides == [1, 2, 3, 4, 5, 6]
    for c in children:
        assert f"Slide {c.metadata.slide_num}]" in c.text

    # PDF pages with a tiny orphan page heading should merge cleanly without tiny parents.
    pdf_content = (
        "## Page 1\n\n"
        + ("First page narrative discussing capital allocation and liquidity ratios. " * 20)
        + "\n\n## Page 2\n\n"
        + "## Page 3\n\n"
        + "### Risk Factors\n\n"
        + ("Third page narrative detailing macroeconomic and regulatory risk factors. " * 20)
    )
    pdf_doc = RawDocument(
        doc_id="pdf_pages",
        content=pdf_content,
        metadata=DocumentMetadata(
            doc_id="pdf_pages", title="Annual Filing", source_path="filing.pdf", file_format="pdf"
        ),
    )
    p_parents, p_children = ParentChildChunker(
        parent_token_size=400, child_token_size=128, min_chunk_tokens=24
    ).chunk_document(pdf_doc)
    assert all(p.token_count >= 24 for p in p_parents)
    assert any(c.metadata.page_num == 1 for c in p_children)
    assert any(
        c.metadata.page_num == 3 and c.metadata.section == "Risk Factors" for c in p_children
    )


def test_no_silent_truncation_on_unpunctuated_cjk_and_oversized_row_and_header() -> None:
    # 1) Long unpunctuated CJK string must be re-split, never silently truncated.
    tokens_str = "".join(f"财报指标第{i:04d}项增长稳健" for i in range(120))
    doc_cjk = RawDocument(
        doc_id="cjk_run",
        content=f"## 财务摘要\n\n{tokens_str}",
        metadata=DocumentMetadata(doc_id="cjk_run", title="中文年报", source_path="cn.txt"),
    )
    chunker = ParentChildChunker(
        parent_token_size=512, child_token_size=128, child_overlap_ratio=0.1
    )
    _, children = chunker.chunk_document(doc_cjk)
    joined = "".join(c.text for c in children)
    for marker in ("财报指标第0000项", "财报指标第0050项", "财报指标第0119项"):
        assert marker in joined

    # 2) Oversized single table row and oversized header must both stay within child budget.
    wide_cols = [f"VeryLongFinancialColumnHeaderName_{i:02d}" for i in range(40)]
    wide_hdr = "| " + " | ".join(wide_cols) + " |"
    wide_sep = "| " + " | ".join("---" for _ in wide_cols) + " |"
    huge_row = "| " + " | ".join(f"Val{i}_{'x' * 15}" for i in range(40)) + " |"
    doc_wide = RawDocument(
        doc_id="wide_hdr",
        content=f"## Sheet: Wide\n\n{wide_hdr}\n{wide_sep}\n{huge_row}",
        metadata=DocumentMetadata(doc_id="wide_hdr", title="Wide", source_path="wide.xlsx"),
    )
    _, wide_children = ParentChildChunker(
        parent_token_size=600, child_token_size=120, embedding_max_tokens=256
    ).chunk_document(doc_wide)
    assert len(wide_children) >= 2
    assert all(c.token_count <= 256 for c in wide_children)
    # Deterministic IDs across identical runs
    _, wide_children_2 = ParentChildChunker(
        parent_token_size=600, child_token_size=120, embedding_max_tokens=256
    ).chunk_document(doc_wide)
    assert [c.child_id for c in wide_children] == [c.child_id for c in wide_children_2]


def test_table_row_overlap_trims_to_respect_row_budget() -> None:
    header = "| Item | Value |"
    sep = "| --- | --- |"
    short_rows = [f"| R{i} | {i * 10} |" for i in range(1, 5)]
    # A long row that fits inside row_budget alone, but NOT together with 2 carried overlap rows.
    long_row = "| LongDetail | " + ("quarterly capital allocation benchmark " * 8).strip() + " |"
    md = "## Sheet: OverlapTest\n\n" + "\n".join([header, sep, *short_rows, long_row])
    doc = RawDocument(
        doc_id="overlap_tbl",
        content=md,
        metadata=DocumentMetadata(doc_id="overlap_tbl", title="Overlap", source_path="o.xlsx"),
    )

    chunker = ParentChildChunker(
        parent_token_size=512,
        child_token_size=80,
        table_aware=True,
        table_row_overlap=2,
    )
    _, children = chunker.chunk_document(doc)
    assert len(children) >= 2
    # Every child keeps the full header and does not shatter long_row across pieces.
    for c in children:
        assert header in c.text
    assert any(long_row in c.text for c in children)
