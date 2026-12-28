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
    for p in parents:
        assert p.token_count <= 700
    for c in children:
        assert c.parent_id in parent_ids
        assert c.token_count <= 256
        assert "[MSFT Test Report" in c.text

    lc_docs = chunker.to_langchain_documents(children[:2])
    assert len(lc_docs) == 2
    assert lc_docs[0].metadata["doc_id"] == "msft_test"
