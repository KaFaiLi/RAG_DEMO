"""Tests for SQLite caching, CachedBatchEmbedder, and LangChain Parent-Child chunking."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx2
import openai
import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from src.cache import (
    EMBEDDING_CACHE_SCHEMA_VERSION,
    EmbeddingCache,
    VisionDescriptionCache,
    make_text_cache_key,
)
from src.chunking.parent_child import ParentChildChunker
from src.config import AppConfig
from src.embedding.azure_batch import (
    AZURE_BATCH_EMBEDDINGS_ENDPOINT,
    AzureBatchEmbedder,
    BatchPendingError,
)
from src.embedding.contextual import ContextualEnricher
from src.embedding.embedder import CachedBatchEmbedder
from src.llm_factory import (
    AzureConfigError,
    build_embedding_model_version,
    create_async_azure_v1_batch_client,
    create_azure_v1_batch_client,
    create_embeddings,
)
from src.schemas import ChildChunk, DocumentMetadata, ParentChunk, RawDocument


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
        assert set(hits.keys()) == {k1}
        assert hits[k1] == pytest.approx([0.1, 0.2], rel=1e-6)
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
        assert c.metadata.sheet_name == "Income Statement"
        if not c.is_synopsis:
            assert header in c.text
            assert "| --- |" in c.text or "|---|" in c.text
    assert any(c.is_synopsis for c in children)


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
    # Every non-synopsis child keeps the full header and does not shatter long_row across pieces.
    row_children = [c for c in children if not c.is_synopsis]
    assert len(row_children) >= 2
    for c in row_children:
        assert header in c.text
    assert any(long_row in c.text for c in row_children)


# ==============================================================================
# EmbeddingCache v2 (float32 BLOB) tests
# ==============================================================================


def test_embedding_cache_v2_roles_dim_guard_nan_prune_lru_and_stats(tmp_path: Path) -> None:
    db_path = tmp_path / "emb_v2.db"
    cache = EmbeddingCache(db_path)
    try:
        k_doc = make_text_cache_key("Revenue growth", "m1", role="doc")
        k_qry = make_text_cache_key("Revenue growth", "m1", role="query")
        assert k_doc.startswith("doc:")
        assert k_qry.startswith("query:")
        assert k_doc != k_qry

        # Reject empty, NaN, and Inf vectors
        with pytest.raises(ValueError, match="empty"):
            cache.set_many({"bad_empty": []}, "m1")
        with pytest.raises(ValueError, match="non-finite"):
            cache.set_many({"bad_nan": [float("nan"), 1.0]}, "m1")
        with pytest.raises(ValueError, match="non-finite"):
            cache.set_many({"bad_inf": [float("inf"), 1.0]}, "m1")

        k1 = make_text_cache_key("chunk one", "m1", role="doc")
        k2 = make_text_cache_key("chunk two", "m1", role="doc")
        k3 = make_text_cache_key("chunk three", "m2", role="doc")
        cache.set_many({k1: [1.0, 2.0, 3.0], k2: [4.0, 5.0, 6.0]}, "m1")
        cache.set_many({k3: [0.5, 0.25]}, "m2")

        # expected_dims skips mismatched vectors instead of returning them
        hits_3d = cache.get_many([k1, k3], expected_dims=3)
        assert list(hits_3d.keys()) == [k1]
        assert hits_3d[k1] == pytest.approx([1.0, 2.0, 3.0], rel=1e-6)

        # Accessing k1 bumps its last_accessed_at ahead of k2 & k3
        stats = cache.stats()
        assert stats["schema_version"] == EMBEDDING_CACHE_SCHEMA_VERSION
        assert stats["total_entries"] == 3
        assert stats["by_model_version"] == {"m1": 2, "m2": 1}
        assert stats["total_blob_bytes"] == (3 + 3 + 2) * 4  # float32 = 4 bytes/elem
        assert stats["db_size_bytes"] > 0

        # Touch k1 again so k2 is now the oldest accessed among m1/m2
        _ = cache.get_many([k1])
        evicted = cache.evict_lru(max_entries=2)
        assert evicted == 1
        remaining = cache.get_many([k1, k2, k3])
        assert k1 in remaining
        assert k2 not in remaining
        assert k3 in remaining

        # Prune m2 leaves only m1 entries
        pruned = cache.prune_model("m2")
        assert pruned == 1
        assert cache.count() == 1
        assert cache.get_many([k1, k3]) == {k1: pytest.approx([1.0, 2.0, 3.0], rel=1e-6)}
    finally:
        cache.close()


def test_embedding_cache_rejects_legacy_v1_schema(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_v1.db"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            CREATE TABLE embeddings (
                cache_key TEXT PRIMARY KEY,
                model_version TEXT NOT NULL,
                dims INTEGER NOT NULL,
                vector_json TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()
    finally:
        conn.close()

    with pytest.raises(RuntimeError, match="Legacy v1 EmbeddingCache schema"):
        EmbeddingCache(db_path)


# ==============================================================================
# CachedBatchEmbedder (Async & Sync) tests
# ==============================================================================


def _make_httpx2_response(
    status_code: int,
    headers: dict[str, str] | None = None,
) -> httpx2.Response:
    req = httpx2.Request("POST", "https://example.openai.azure.com/openai/v1/embeddings")
    return httpx2.Response(status_code=status_code, headers=headers or {}, request=req)


class _AsyncStubEmbeddings(Embeddings):
    """Configurable stub recording concurrency, batch shapes, and simulated OpenAI errors."""

    def __init__(
        self,
        *,
        delay_s: float = 0.0,
        dim: int = 4,
        poison_substr: str | None = None,
        fail_times: int = 0,
        fail_error_factory: Any = None,
        return_bad_dim: bool = False,
        return_nan: bool = False,
    ) -> None:
        self.delay_s = delay_s
        self.dim = dim
        self.poison_substr = poison_substr
        self.fail_times = fail_times
        self.fail_error_factory = fail_error_factory
        self.return_bad_dim = return_bad_dim
        self.return_nan = return_nan

        self.sync_doc_calls: list[list[str]] = []
        self.async_doc_calls: list[list[str]] = []
        self.sync_query_calls: list[str] = []
        self.async_query_calls: list[str] = []
        self.call_timestamps: list[float] = []
        self.active_async: int = 0
        self.peak_async: int = 0
        self._attempt_counter: int = 0

    def _make_vec(self, text: str) -> list[float]:
        if self.return_nan:
            return [float("nan")] * self.dim
        d = self.dim + 1 if self.return_bad_dim else self.dim
        return [float(len(text)), 1.0, 0.5, *[0.25] * (d - 3)][:d]

    def _maybe_fail(self, texts: list[str]) -> None:
        self._attempt_counter += 1
        self.call_timestamps.append(time.monotonic())
        if self.fail_error_factory is not None and self._attempt_counter <= self.fail_times:
            raise self.fail_error_factory()
        if self.poison_substr and any(self.poison_substr in t for t in texts):
            raise openai.BadRequestError(
                "Invalid token in input",
                response=_make_httpx2_response(400),
                body={"error": {"message": "poison"}},
            )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.sync_doc_calls.append(list(texts))
        if self.delay_s:
            time.sleep(self.delay_s)
        self._maybe_fail(texts)
        return [self._make_vec(t) for t in texts]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        self.async_doc_calls.append(list(texts))
        self.active_async += 1
        self.peak_async = max(self.peak_async, self.active_async)
        try:
            if self.delay_s:
                await asyncio.sleep(self.delay_s)
            self._maybe_fail(texts)
            return [self._make_vec(t) for t in texts]
        finally:
            self.active_async -= 1

    def embed_query(self, text: str) -> list[float]:
        self.sync_query_calls.append(text)
        self._maybe_fail([text])
        return self._make_vec(text)

    async def aembed_query(self, text: str) -> list[float]:
        self.async_query_calls.append(text)
        if self.delay_s:
            await asyncio.sleep(self.delay_s)
        self._maybe_fail([text])
        return self._make_vec(text)


@pytest.mark.asyncio
async def test_aembed_texts_concurrency_dedup_cache_and_role_isolation(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "emb_async.db")
    stub = _AsyncStubEmbeddings(delay_s=0.03, dim=4)
    embedder = CachedBatchEmbedder(
        embeddings=stub,
        cache=cache,
        model_version="azure:text-embedding-3-large:4",
        batch_size=2,
        max_concurrency=2,
        expected_dims=4,
    )
    try:
        texts = [f"item-{i}" for i in range(6)] + ["item-0", "item-1"]
        vecs, stats = await embedder.aembed_texts(texts)
        assert len(vecs) == 8
        assert vecs[0] == vecs[6]
        assert stats["cache_hits"] == 0
        assert stats["cache_misses"] == 6
        assert stats["api_batches"] == 3
        assert stub.peak_async == 2  # Bounded by asyncio.Semaphore(2)
        assert len(stub.async_doc_calls) == 3

        # Repeat call is 100% cache hit
        vecs2, stats2 = await embedder.aembed_texts(texts)
        assert vecs2 == vecs
        assert stats2["cache_hits"] == 8
        assert stats2["cache_misses"] == 0
        assert len(stub.async_doc_calls) == 3

        # Query role is namespaced separately from doc role
        q_vec = await embedder.aembed_query("item-0")
        assert len(q_vec) == 4
        assert len(stub.async_query_calls) == 1
        # Repeat query hits query cache
        q_vec2 = await embedder.aembed_query("item-0")
        assert q_vec2 == q_vec
        assert len(stub.async_query_calls) == 1

        # Batched aembed_queries embeds remaining misses in one batch call
        q_vecs = await embedder.aembed_queries(["item-0", "query-a", "query-b", "query-a"])
        assert len(q_vecs) == 4
        assert q_vecs[1] == q_vecs[3]
        assert len(stub.async_doc_calls) == 4
        assert sorted(stub.async_doc_calls[-1]) == ["query-a", "query-b"]
    finally:
        cache.close()


def test_embedder_token_budget_batching_and_input_guards(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "emb_budget.db")
    stub = _AsyncStubEmbeddings(dim=4)
    embedder = CachedBatchEmbedder(
        embeddings=stub,
        cache=cache,
        model_version="azure:test:4",
        batch_size=10,
        max_tokens_per_batch=12,
        max_tokens=8,
        expected_dims=4,
        document_instruction="DOC:",
        query_instruction="QRY:",
        max_concurrency=1,
    )
    try:
        # Blank input -> "[empty]" (prefixed with DOC:), oversized input truncated to 8 tokens
        long_text = " ".join(f"word{i}" for i in range(40))
        vecs, stats = embedder.embed_texts(["   ", long_text, "short text a", "short text b"])
        assert len(vecs) == 4
        assert stats["api_batches"] >= 2  # Split by max_tokens_per_batch despite batch_size=10
        sent = [t for batch in stub.sync_doc_calls for t in batch]
        assert any("[empty]" in s and s.startswith("DOC:\n") for s in sent)
        for s in sent:
            assert len(embedder._encoding.encode(s, disallowed_special=())) <= 8

        q_vec = embedder.embed_query("   ")
        assert len(q_vec) == 4
        assert stub.sync_query_calls == ["QRY:\n[empty]"]
    finally:
        cache.close()


@pytest.mark.asyncio
async def test_embedder_bisect_on_bad_request_persists_valid_items(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "emb_bisect.db")
    stub = _AsyncStubEmbeddings(dim=4, poison_substr="POISON")
    embedder = CachedBatchEmbedder(
        embeddings=stub,
        cache=cache,
        model_version="azure:test:4",
        batch_size=4,
        max_concurrency=1,
        max_retries=3,
        expected_dims=4,
    )
    try:
        with pytest.raises(openai.BadRequestError):
            await embedder.aembed_texts(["good-1", "good-2", "POISON-item", "good-3"])

        # All 3 valid sibling items must have been persisted to SQLite despite the poison item!
        good_keys = [
            make_text_cache_key(t, "azure:test:4", role="doc")
            for t in ("good-1", "good-2", "good-3")
        ]
        poison_key = make_text_cache_key("POISON-item", "azure:test:4", role="doc")
        persisted = cache.get_many([*good_keys, poison_key])
        assert set(persisted.keys()) == set(good_keys)
        assert poison_key not in persisted

        # Sync bisect also persists valid siblings and fast-fails single poison item in 1 attempt
        sync_stub = _AsyncStubEmbeddings(dim=4, poison_substr="POISON")
        sync_emb = CachedBatchEmbedder(
            embeddings=sync_stub,
            cache=cache,
            model_version="azure:test-sync-bisect:4",
            batch_size=3,
            max_concurrency=1,
            max_retries=3,
            expected_dims=4,
        )
        with pytest.raises(openai.BadRequestError):
            sync_emb.embed_texts(["sync-ok-1", "POISON-sync", "sync-ok-2"])
        sync_ok_keys = [
            make_text_cache_key(t, "azure:test-sync-bisect:4", role="doc")
            for t in ("sync-ok-1", "sync-ok-2")
        ]
        assert set(cache.get_many(sync_ok_keys).keys()) == set(sync_ok_keys)
        # Single poison item attempted once (fast-fail, zero retries)
        single_poison_calls = [c for c in sync_stub.sync_doc_calls if c == ["POISON-sync"]]
        assert len(single_poison_calls) == 1
    finally:
        cache.close()


@pytest.mark.asyncio
async def test_embedder_transient_retry_cooldown_gate_and_4xx_fast_fail(tmp_path: Path) -> None:
    # 1) 4xx AuthenticationError must fast-fail in strictly 1 attempt (0 retries)
    cache = EmbeddingCache(tmp_path / "emb_retry.db")
    auth_stub = _AsyncStubEmbeddings(
        dim=4,
        fail_times=5,
        fail_error_factory=lambda: openai.AuthenticationError(
            "Invalid key", response=_make_httpx2_response(401), body=None
        ),
    )
    auth_embedder = CachedBatchEmbedder(
        embeddings=auth_stub,
        cache=cache,
        model_version="azure:test:4",
        max_retries=3,
        retry_base_seconds=0.01,
        expected_dims=4,
    )
    try:
        with pytest.raises(openai.AuthenticationError):
            await auth_embedder.aembed_texts(["alpha"])
        assert len(auth_stub.async_doc_calls) == 1

        # 2) RateLimitError triggers shared cooldown gate and retries cleanly
        rl_stub = _AsyncStubEmbeddings(
            dim=4,
            fail_times=1,
            fail_error_factory=lambda: openai.RateLimitError(
                "429",
                response=_make_httpx2_response(429, headers={"Retry-After": "0.08"}),
                body=None,
            ),
        )
        rl_embedder = CachedBatchEmbedder(
            embeddings=rl_stub,
            cache=cache,
            model_version="azure:test-rl:4",
            batch_size=1,
            max_concurrency=2,
            max_retries=2,
            retry_base_seconds=0.01,
            rate_limit_cooldown_seconds=0.08,
            expected_dims=4,
        )
        t0 = time.monotonic()
        vecs, _ = await rl_embedder.aembed_texts(["b1", "b2", "b3"])
        elapsed = time.monotonic() - t0
        assert len(vecs) == 3
        assert len(rl_stub.async_doc_calls) == 4  # 1 failed + 3 succeeded
        assert elapsed >= 0.07  # Cooldown honored

        # 3) APITimeoutError retries and succeeds (sync path too)
        req = httpx2.Request("POST", "https://example.openai.azure.com/openai/v1/embeddings")
        timeout_stub = _AsyncStubEmbeddings(
            dim=4,
            fail_times=2,
            fail_error_factory=lambda: openai.APITimeoutError(request=req),
        )
        to_embedder = CachedBatchEmbedder(
            embeddings=timeout_stub,
            cache=cache,
            model_version="azure:test-to:4",
            max_retries=2,
            retry_base_seconds=0.005,
            expected_dims=4,
        )
        vecs_sync, _ = to_embedder.embed_texts(["t1"])
        assert len(vecs_sync) == 1
        assert len(timeout_stub.sync_doc_calls) == 3

        # 4) Invalid vector dim / NaN rejected & never cached
        bad_dim_stub = _AsyncStubEmbeddings(dim=4, return_bad_dim=True)
        bad_dim_embedder = CachedBatchEmbedder(
            embeddings=bad_dim_stub,
            cache=cache,
            model_version="azure:bad-dim:4",
            expected_dims=4,
        )
        with pytest.raises(ValueError, match="dim mismatch"):
            bad_dim_embedder.embed_texts(["check-dim"])
        assert cache.get_many([make_text_cache_key("check-dim", "azure:bad-dim:4")]) == {}
    finally:
        cache.close()


# ==============================================================================
# Azure OpenAI v1 Batch API Embedder & Factory tests
# ==============================================================================


class _FakeBatchClient:
    """In-memory fake mimicking OpenAI/AsyncOpenAI v1 ``files`` & ``batches`` resources."""

    def __init__(
        self,
        *,
        dim: int = 4,
        poll_statuses: list[str] | None = None,
        fail_custom_ids: set[str] | None = None,
        bad_dim_custom_ids: set[str] | None = None,
        async_mode: bool = False,
    ) -> None:
        self.dim = dim
        self.poll_statuses = list(poll_statuses or ["validating", "in_progress", "completed"])
        self.fail_custom_ids = set(fail_custom_ids or set())
        self.bad_dim_custom_ids = set(bad_dim_custom_ids or set())
        self.async_mode = async_mode

        self.uploaded_files: dict[str, bytes] = {}
        self.uploaded_purposes: list[str] = []
        self.created_batches: list[dict[str, Any]] = []
        self._batch_poll_idx: dict[str, int] = {}
        self._batch_inputs: dict[str, str] = {}
        self._file_outputs: dict[str, str] = {}
        self.retrieve_calls: int = 0

        self.files = SimpleNamespace(
            create=self._acreate_file if async_mode else self._create_file,
            content=self._acontent_file if async_mode else self._content_file,
        )
        self.batches = SimpleNamespace(
            create=self._acreate_batch if async_mode else self._create_batch,
            retrieve=self._aretrieve_batch if async_mode else self._retrieve_batch,
        )

    def _create_file(self, *, file: Any, purpose: str) -> Any:
        data = file.read()
        fid = f"file_{len(self.uploaded_files) + 1:03d}"
        self.uploaded_files[fid] = data if isinstance(data, bytes) else data.encode("utf-8")
        self.uploaded_purposes.append(purpose)
        return SimpleNamespace(id=fid)

    async def _acreate_file(self, *, file: Any, purpose: str) -> Any:
        return self._create_file(file=file, purpose=purpose)

    def _create_batch(
        self,
        *,
        input_file_id: str,
        endpoint: str,
        completion_window: str,
    ) -> Any:
        bid = f"batch_{len(self.created_batches) + 1:03d}"
        self.created_batches.append(
            {
                "id": bid,
                "input_file_id": input_file_id,
                "endpoint": endpoint,
                "completion_window": completion_window,
            }
        )
        self._batch_poll_idx[bid] = 0
        self._batch_inputs[bid] = input_file_id
        return SimpleNamespace(id=bid, status="validating")

    async def _acreate_batch(
        self,
        *,
        input_file_id: str,
        endpoint: str,
        completion_window: str,
    ) -> Any:
        return self._create_batch(
            input_file_id=input_file_id,
            endpoint=endpoint,
            completion_window=completion_window,
        )

    def _build_outputs_for_batch(self, bid: str) -> tuple[str | None, str | None]:
        raw_in = self.uploaded_files[self._batch_inputs[bid]].decode("utf-8")
        out_lines: list[str] = []
        err_lines: list[str] = []
        for line in raw_in.splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            cid = rec["custom_id"]
            if cid in self.fail_custom_ids:
                err_lines.append(
                    json.dumps(
                        {
                            "custom_id": cid,
                            "response": {
                                "status_code": 400,
                                "body": {"error": {"message": f"bad input {cid}"}},
                            },
                        }
                    )
                )
            else:
                vec_len = self.dim + 1 if cid in self.bad_dim_custom_ids else self.dim
                text = rec["body"]["input"]
                vec = [float(len(text)), *[0.5] * (vec_len - 1)]
                out_lines.append(
                    json.dumps(
                        {
                            "custom_id": cid,
                            "response": {
                                "status_code": 200,
                                "body": {"data": [{"index": 0, "embedding": vec}]},
                            },
                            "error": None,
                        }
                    )
                )
        out_fid: str | None = None
        err_fid: str | None = None
        if out_lines:
            out_fid = f"out_{bid}"
            self._file_outputs[out_fid] = "\n".join(out_lines) + "\n"
        if err_lines:
            err_fid = f"err_{bid}"
            self._file_outputs[err_fid] = "\n".join(err_lines) + "\n"
        return out_fid, err_fid

    def _retrieve_batch(self, batch_id: str) -> Any:
        self.retrieve_calls += 1
        idx = self._batch_poll_idx[batch_id]
        status = self.poll_statuses[min(idx, len(self.poll_statuses) - 1)]
        self._batch_poll_idx[batch_id] = idx + 1
        out_fid: str | None = None
        err_fid: str | None = None
        if status == "completed":
            out_fid, err_fid = self._build_outputs_for_batch(batch_id)
        return SimpleNamespace(
            id=batch_id,
            status=status,
            output_file_id=out_fid,
            error_file_id=err_fid,
            errors=None,
        )

    async def _aretrieve_batch(self, batch_id: str) -> Any:
        return self._retrieve_batch(batch_id)

    def _content_file(self, file_id: str) -> Any:
        return SimpleNamespace(text=self._file_outputs[file_id])

    async def _acontent_file(self, file_id: str) -> Any:
        return self._content_file(file_id)


def test_azure_batch_sharding_v1_format_dedup_cache_and_fallback(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "batch_emb.db")
    state_path = tmp_path / "batch_state.json"
    fake_client = _FakeBatchClient(dim=4, poll_statuses=["in_progress", "completed"])
    rt_stub = _AsyncStubEmbeddings(dim=4)
    fallback = CachedBatchEmbedder(
        embeddings=rt_stub,
        cache=cache,
        model_version="azure:text-embedding-3-large:4",
        expected_dims=4,
    )
    batch_embedder = AzureBatchEmbedder(
        sync_client=fake_client,
        deployment="text-embedding-3-large-batch",
        model_name="text-embedding-3-large",
        model_version="azure:text-embedding-3-large:4",
        expected_dims=4,
        cache=cache,
        state_path=state_path,
        fallback_embedder=fallback,
        poll_interval_seconds=0.01,
        timeout_seconds=10.0,
        min_misses=3,
        max_inputs_per_file=2,
        sleep_fn=lambda _: None,
    )
    try:
        # 1) Small miss count (< min_misses=3) falls back to real-time embedder
        small_vecs, small_stats = batch_embedder.embed_texts(["small-1", "small-2"])
        assert len(small_vecs) == 2
        assert small_stats["cache_misses"] == 2
        assert len(rt_stub.sync_doc_calls) == 1
        assert len(fake_client.created_batches) == 0

        # 2) Larger batch with duplicates + already-cached items -> sharded strictly at /v1/embeddings
        inputs = ["small-1", "doc-a", "doc-b", "doc-c", "doc-d", "doc-e", "doc-a"]
        vecs, stats = batch_embedder.embed_texts(inputs)
        assert len(vecs) == 7
        assert vecs[1] == vecs[6]  # Deduped
        assert stats["cache_hits"] == 1  # small-1 came from cache
        assert stats["cache_misses"] == 5  # 5 unique new docs
        assert stats["api_batches"] == 3  # max_inputs_per_file=2 -> 2 + 2 + 1 shards
        assert len(fake_client.created_batches) == 3
        for created in fake_client.created_batches:
            assert created["endpoint"] == AZURE_BATCH_EMBEDDINGS_ENDPOINT
            assert created["completion_window"] == "24h"
        assert all(p == "batch" for p in fake_client.uploaded_purposes)

        # Verify JSONL schema on every uploaded shard
        all_records = [
            json.loads(line)
            for payload in fake_client.uploaded_files.values()
            for line in payload.decode("utf-8").splitlines()
            if line.strip()
        ]
        assert len(all_records) == 5
        for rec in all_records:
            assert rec["method"] == "POST"
            assert rec["url"] == "/v1/embeddings"
            assert rec["body"]["model"] == "text-embedding-3-large-batch"
            assert rec["body"]["dimensions"] == 4
            assert rec["body"]["encoding_format"] == "float"

        # 3) Re-running same inputs is 100% cache hit -> 0 new Batch API calls
        vecs2, stats2 = batch_embedder.embed_texts(inputs)
        assert vecs2 == vecs
        assert stats2["cache_hits"] == 7
        assert stats2["api_batches"] == 0
        assert len(fake_client.created_batches) == 3
    finally:
        cache.close()


@pytest.mark.asyncio
async def test_azure_batch_timeout_resume_and_partial_errors(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "batch_resume.db")
    state_path = tmp_path / "batch_resume_state.json"

    # 1) Polling times out -> BatchPendingError persisted -> resume completes without resubmission
    pending_client = _FakeBatchClient(
        dim=4,
        poll_statuses=["validating", "in_progress", "in_progress", "completed"],
        async_mode=True,
    )

    async def _noop_sleep(_s: float) -> None:
        return None

    embedder = AzureBatchEmbedder(
        async_client=pending_client,
        deployment="text-embedding-3-large-batch",
        model_name="text-embedding-3-large",
        model_version="azure:text-embedding-3-large:4",
        expected_dims=4,
        cache=cache,
        state_path=state_path,
        poll_interval_seconds=1.0,
        timeout_seconds=1.5,
        min_misses=1,
        async_sleep_fn=_noop_sleep,
    )
    texts = ["resume-doc-1", "resume-doc-2", "resume-doc-3"]
    try:
        with pytest.raises(BatchPendingError) as exc_info:
            await embedder.aembed_texts(texts)

        assert exc_info.value.batch_ids == ["batch_001"]
        assert exc_info.value.state_path == state_path
        assert state_path.exists()
        assert len(pending_client.created_batches) == 1

        # Resume must NOT upload or create a new batch
        embedder.timeout_seconds = 10.0
        vecs, stats = await embedder.aembed_texts(texts, resume_batch_id="batch_001")
        assert len(vecs) == 3
        assert len(pending_client.created_batches) == 1
        assert stats["batch_ids"] == ["batch_001"]

        # 2) Partial failure via error_file_id: valid vectors MUST persist before raising
        err_client = _FakeBatchClient(
            dim=4,
            poll_statuses=["completed"],
            fail_custom_ids={"emb_000001"},
            async_mode=True,
        )
        err_embedder = AzureBatchEmbedder(
            async_client=err_client,
            deployment="text-embedding-3-large-batch",
            model_name="text-embedding-3-large",
            model_version="azure:text-embedding-3-large:4",
            expected_dims=4,
            cache=cache,
            state_path=tmp_path / "err_state.json",
            poll_interval_seconds=0.1,
            timeout_seconds=5.0,
            min_misses=1,
            async_sleep_fn=_noop_sleep,
        )
        with pytest.raises(RuntimeError, match="bad input emb_000001"):
            await err_embedder.aembed_texts(["ok-doc-a", "bad-doc-b", "ok-doc-c"])

        # Valid outputs from the same job were persisted immediately!
        ok_a = make_text_cache_key("ok-doc-a", "azure:text-embedding-3-large:4")
        bad_b = make_text_cache_key("bad-doc-b", "azure:text-embedding-3-large:4")
        ok_c = make_text_cache_key("ok-doc-c", "azure:text-embedding-3-large:4")
        cached = cache.get_many([ok_a, bad_b, ok_c])
        assert set(cached.keys()) == {ok_a, ok_c}
        assert bad_b not in cached

        # 3) Bad vector dimension in output is rejected and not cached
        bad_dim_client = _FakeBatchClient(
            dim=4,
            poll_statuses=["completed"],
            bad_dim_custom_ids={"emb_000000"},
            async_mode=True,
        )
        dim_embedder = AzureBatchEmbedder(
            async_client=bad_dim_client,
            deployment="text-embedding-3-large-batch",
            model_name="text-embedding-3-large",
            model_version="azure:text-embedding-3-large:4",
            expected_dims=4,
            cache=cache,
            state_path=tmp_path / "dim_state.json",
            min_misses=1,
            async_sleep_fn=_noop_sleep,
        )
        with pytest.raises(RuntimeError, match="invalid embedding dim"):
            await dim_embedder.aembed_texts(["dim-bad-doc"])
        assert (
            cache.get_many([make_text_cache_key("dim-bad-doc", "azure:text-embedding-3-large:4")])
            == {}
        )
    finally:
        cache.close()


@pytest.mark.asyncio
async def test_azure_v1_factory_config_guard_canonical_version_and_batch_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in (
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_USE_ENTRA_ID",
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
        "AZURE_OPENAI_EMBEDDING_BATCH_DEPLOYMENT",
        "AZURE_OPENAI_EMBEDDING_DIMENSIONS",
    ):
        monkeypatch.delenv(var, raising=False)

    cfg = AppConfig()
    with pytest.raises(AzureConfigError):
        create_embeddings(cfg)
    with pytest.raises(AzureConfigError):
        create_azure_v1_batch_client(cfg)

    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://finance-rag.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-secret-key")
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "emb-realtime-dep")
    monkeypatch.setenv("AZURE_OPENAI_EMBEDDING_BATCH_DEPLOYMENT", "emb-global-batch-dep")

    rt_emb, rt_mv = create_embeddings(cfg)
    assert getattr(rt_emb, "max_retries", None) == 0

    sync_client, sync_dep, sync_mv = create_azure_v1_batch_client(cfg)
    async_client, async_dep, async_mv = create_async_azure_v1_batch_client(cfg)
    try:
        assert sync_dep == "emb-global-batch-dep"
        assert async_dep == "emb-global-batch-dep"
        assert str(sync_client.base_url) == "https://finance-rag.openai.azure.com/openai/v1/"
        assert str(async_client.base_url) == "https://finance-rag.openai.azure.com/openai/v1/"
        # Shared canonical model_version across real-time & batch deployments
        assert rt_mv == sync_mv == async_mv == "azure:text-embedding-3-large:3072"

        # Endpoint already ending in /openai/v1 normalizes cleanly without doubling
        monkeypatch.setenv(
            "AZURE_OPENAI_ENDPOINT", "https://finance-rag.openai.azure.com/openai/v1"
        )
        norm_client, _, _ = create_azure_v1_batch_client(cfg)
        try:
            assert str(norm_client.base_url) == "https://finance-rag.openai.azure.com/openai/v1/"
        finally:
            norm_client.close()

        # Instruction changes canonical model_version deterministically
        cfg_instr = AppConfig.model_validate(
            {"embedding": {"query_instruction": "Represent financial query:"}}
        )
        assert build_embedding_model_version(cfg_instr).startswith(
            "azure:text-embedding-3-large:3072:instr-"
        )

        # Fallback to AZURE_OPENAI_EMBEDDING_DEPLOYMENT when batch deployment is unset
        monkeypatch.delenv("AZURE_OPENAI_EMBEDDING_BATCH_DEPLOYMENT")
        sync_fb, fb_dep, _ = create_azure_v1_batch_client(cfg)
        try:
            assert fb_dep == "emb-realtime-dep"
        finally:
            sync_fb.close()
    finally:
        sync_client.close()
        await async_client.close()


class _CountingAsyncChatModel(BaseChatModel):
    calls: int = 0

    @property
    def _llm_type(self) -> str:
        return "counting-test-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls += 1
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="Context: FY26 Q4 cloud."))]
        )


@pytest.mark.asyncio
async def test_contextual_enricher_noop_when_disabled_and_cached_when_enabled(
    tmp_path: Path,
) -> None:
    meta = DocumentMetadata(doc_id="d1", title="MSFT Q4", source_path="msft.md")
    parent = ParentChunk(
        parent_id="p1", doc_id="d1", text="Microsoft Cloud grew 27%.", metadata=meta
    )
    child = ChildChunk(
        child_id="c1", parent_id="p1", doc_id="d1", text="Revenue reached $59.3B.", metadata=meta
    )

    llm = _CountingAsyncChatModel()
    cfg_off = AppConfig.model_validate({"embedding": {"enable_contextual_enrichment": False}})
    noop = ContextualEnricher(cfg_off, llm=llm, is_mock=False)
    try:
        out_off = await noop.aenrich_chunks([child], [parent])
        assert out_off[0].text == child.text
        assert llm.calls == 0
    finally:
        noop.close()

    cfg_on = AppConfig.model_validate({"embedding": {"enable_contextual_enrichment": True}})
    enricher = ContextualEnricher(
        cfg_on,
        llm=llm,
        is_mock=False,
        cache_path=tmp_path / "ctx_cache.db",
    )
    try:
        out1 = await enricher.aenrich_chunks([child], [parent])
        assert out1[0].text == child.text
        assert out1[0].contextual_header == "Context: FY26 Q4 cloud."
        assert "Context: FY26 Q4 cloud." in out1[0].embedding_text
        assert llm.calls == 1
        # Repeat hits cache without invoking LLM again
        out2 = await enricher.aenrich_chunks([child], [parent])
        assert out2[0].contextual_header == out1[0].contextual_header
        assert llm.calls == 1
    finally:
        enricher.close()
