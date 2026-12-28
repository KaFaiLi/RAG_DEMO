"""Tests for BM25, Qdrant hybrid store, RRF, reranker, AST calculator, retriever & eval metrics."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from src.agent.rag_agent import safe_calculate
from src.cache import EmbeddingCache
from src.config import RerankerConfig, VectorStoreConfig, load_config
from src.embedding.embedder import CachedBatchEmbedder
from src.evaluation.metrics import (
    compute_eval_report,
    hit_rate_at_k,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
)
from src.indexing.bm25 import BM25SparseEncoder, tokenize_for_bm25
from src.indexing.parent_store import ParentStore
from src.indexing.vector_store import QdrantHybridStore
from src.llm_factory import DeterministicMockEmbeddings
from src.pipeline import EnterpriseRAGPipeline
from src.retrieval.hybrid_search import HybridSearcher, reciprocal_rank_fusion
from src.retrieval.reranker import RerankerPipeline
from src.schemas import (
    ChildChunk,
    DocumentMetadata,
    GoldenQuery,
    ParentChunk,
    RetrievalFilter,
    SearchTrace,
)


def test_bm25_english_financial_and_cjk_roundtrip(tmp_path: Path) -> None:
    tokens = tokenize_for_bm25("MSFT FY26 Q4 revenue reached $90.0B 云业务增长27%")
    assert "msft" in tokens
    assert "fy26" in tokens
    assert "$90.0" in tokens or "90.0" in tokens
    assert "云业" in tokens

    enc = BM25SparseEncoder().fit(
        [
            "Microsoft Azure revenue grew 27% in FY26 Q4",
            "Apple iPhone net sales increased in Q4 FY25",
            "Berkshire Hathaway insurance float overview",
        ]
    )
    vec = enc.encode_query("Azure FY26 revenue")
    assert len(vec) > 0

    save_path = tmp_path / "bm25.json"
    enc.save(save_path)
    loaded = BM25SparseEncoder.load(save_path)
    assert loaded.encode_query("Azure FY26 revenue") == vec


def test_qdrant_hybrid_prefilter_idempotent_and_dim_guard(tmp_path: Path) -> None:
    embedder = DeterministicMockEmbeddings(dimensions=64)
    texts = [
        "Microsoft Azure cloud revenue reached 59.3 billion in FY26 Q4.",
        "Apple consolidated balance sheet cash and marketable securities FY25.",
    ]
    bm25 = BM25SparseEncoder().fit(texts)
    cfg = VectorStoreConfig(collection_name="test_col", storage_path=str(tmp_path / "qdrant"))
    store = QdrantHybridStore(
        cfg, vector_dim=64, bm25_encoder=bm25, storage_path=tmp_path / "qdrant"
    )

    try:
        chunks = [
            ChildChunk(
                child_id="c1",
                parent_id="p1",
                doc_id="msft_doc",
                text=texts[0],
                dense_vector=embedder.embed_query(texts[0]),
                metadata=DocumentMetadata(
                    doc_id="msft_doc",
                    title="MSFT FY26 Q4",
                    source_path="msft.docx",
                    file_format="docx",
                    company="Microsoft",
                    doc_type="earnings_press_release",
                    doc_date=date(2026, 7, 29),
                ),
            ),
            ChildChunk(
                child_id="c2",
                parent_id="p2",
                doc_id="aapl_doc",
                text=texts[1],
                dense_vector=embedder.embed_query(texts[1]),
                metadata=DocumentMetadata(
                    doc_id="aapl_doc",
                    title="AAPL FY25",
                    source_path="aapl.pdf",
                    file_format="pdf",
                    company="Apple",
                    doc_type="financial_statement_pdf",
                    doc_date=date(2025, 10, 30),
                ),
            ),
        ]
        assert store.upsert_chunks(chunks) == 2
        # Re-upserting the same doc_id must remain idempotent
        assert store.upsert_chunks(chunks) == 2
        assert store.count() == 2

        # Pre-filter by company + date
        flt = RetrievalFilter(companies=["Apple"], date_to=date(2025, 12, 31))
        d_hits = store.search_dense(
            embedder.embed_query("revenue cloud balance"), top_k=5, filters=flt
        )
        assert [h["doc_id"] for h in d_hits] == ["aapl_doc"]

        s_hits = store.search_sparse("Apple cash", top_k=5, filters=flt)
        assert [h["doc_id"] for h in s_hits] == ["aapl_doc"]

        # Dimension mismatch must fail loudly instead of corrupting the index
        bad_store = QdrantHybridStore(
            cfg, vector_dim=128, bm25_encoder=bm25, storage_path=tmp_path / "qdrant_bad"
        )
        bad_store.client.close()
        store.vector_dim = 128
        with pytest.raises(ValueError, match="dense dim 64"):
            store.ensure_collection(recreate=False)
    finally:
        store.close()


def test_rrf_and_reranker_parent_hydration_and_grouping(tmp_path: Path) -> None:
    dense = [
        {
            "child_id": "a",
            "parent_id": "pa",
            "doc_id": "d1",
            "child_text": "azure cloud",
            "score": 0.9,
            "metadata": DocumentMetadata(doc_id="d1", title="D1", source_path="d1"),
        },
        {
            "child_id": "b",
            "parent_id": "pa",
            "doc_id": "d1",
            "child_text": "azure cloud dup parent",
            "score": 0.85,
            "metadata": DocumentMetadata(doc_id="d1", title="D1", source_path="d1"),
        },
        {
            "child_id": "c",
            "parent_id": "pb",
            "doc_id": "d2",
            "child_text": "apple cash",
            "score": 0.8,
            "metadata": DocumentMetadata(doc_id="d2", title="D2", source_path="d2"),
        },
    ]
    sparse = [
        {
            "child_id": "c",
            "parent_id": "pb",
            "doc_id": "d2",
            "child_text": "apple cash",
            "score": 5.0,
            "metadata": DocumentMetadata(doc_id="d2", title="D2", source_path="d2"),
        },
        {
            "child_id": "a",
            "parent_id": "pa",
            "doc_id": "d1",
            "child_text": "azure cloud",
            "score": 3.0,
            "metadata": DocumentMetadata(doc_id="d1", title="D1", source_path="d1"),
        },
    ]
    merged = reciprocal_rank_fusion([("dense", dense), ("sparse", sparse)], rrf_k=60, top_n=10)
    # "a" and "c" both rank 1 & 2 across the two lists -> strictly ahead of "b"
    assert {merged[0]["child_id"], merged[1]["child_id"]} == {"a", "c"}

    pstore = ParentStore(tmp_path / "parents.db")
    try:
        pstore.upsert_parents(
            [
                ParentChunk(
                    parent_id="pa",
                    doc_id="d1",
                    text="FULL PARENT TEXT FOR D1",
                    metadata=dense[0]["metadata"],
                ),
                ParentChunk(
                    parent_id="pb",
                    doc_id="d2",
                    text="FULL PARENT TEXT FOR D2",
                    metadata=dense[2]["metadata"],
                ),
            ]
        )
        reranker = RerankerPipeline(
            RerankerConfig(enabled=True, provider="lexical", final_top_k=5, max_chunks_per_doc=1),
            parent_store=pstore,
        )
        results, _ms = reranker.rerank_and_hydrate("apple cash", merged)
        assert len(results) == 2
        assert results[0].doc_id == "d2"
        assert results[0].parent_text == "FULL PARENT TEXT FOR D2"
    finally:
        pstore.close()


def test_safe_calculator_blocks_code_execution() -> None:
    assert safe_calculate("(90.0 - 76.3) / 76.3 * 100") == "17.955439"
    assert safe_calculate("$100 * 18%") == "18"
    assert "error" in safe_calculate("__import__('os').system('echo hi')").lower()


def test_evaluation_metrics_and_bad_case_attribution() -> None:
    ranked = ["wrong1", "d_hit", "d_hit", "wrong2", "d_second"]
    expected = {"d_hit", "d_second"}
    assert recall_at_k(ranked, expected, 2) == 0.5
    assert recall_at_k(ranked, expected, 5) == 1.0
    assert hit_rate_at_k(ranked, expected, 1) == 0.0
    assert hit_rate_at_k(ranked, expected, 2) == 1.0
    assert reciprocal_rank(ranked, expected) == 0.5
    assert 0.0 < ndcg_at_k(ranked, expected, {"d_hit": 2, "d_second": 1}, k=10) <= 1.0

    gq = GoldenQuery(query_id="q1", query="missing query", expected_doc_ids=["d_target"])
    trace = SearchTrace(
        raw_query="missing query",
        dense_top10=["d_target"],
        sparse_top10=["x"],
        rrf_top10=["x"],
        rerank_top10=["x"],
    )
    report, bad_cases = compute_eval_report(
        mode="hybrid_rerank",
        queries=[gq],
        ranked_lists=[["x"]],
        traces=[trace],
    )
    assert report.bad_case_count == 1
    assert bad_cases[0].failure_stage == "rrf_fusion_drop"


def test_end_to_end_mock_pipeline_and_langchain_retriever(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "msft_q4.md").write_text(
        "# Microsoft FY26 Q4\n\nMicrosoft Cloud revenue reached $59.3 billion, up 27% YoY.",
        encoding="utf-8",
    )
    (raw / "aapl_q4.md").write_text(
        "# Apple FY25 Q4\n\nApple Services revenue grew strongly with high gross margin.",
        encoding="utf-8",
    )

    cfg = load_config(
        overrides={
            "project": {
                "raw_data_dir": str(raw),
                "processed_dir": str(tmp_path / "processed"),
                "images_dir": str(tmp_path / "processed" / "images"),
                "parent_store_path": str(tmp_path / "parents.db"),
                "bm25_stats_path": str(tmp_path / "processed" / "bm25.json"),
                "parsed_docs_path": str(tmp_path / "processed" / "parsed.jsonl"),
                "dedup_report_path": str(tmp_path / "processed" / "dedup.json"),
            },
            "preprocessing": {
                "enable_vision_descriptions": False,
                "qa_sample_path": str(tmp_path / "processed" / "qa.jsonl"),
                "vision_cache_path": str(tmp_path / "vision.db"),
            },
            "embedding": {"provider": "mock", "cache_path": str(tmp_path / "emb.db")},
            "llm": {"provider": "mock"},
            "reranker": {"provider": "lexical"},
            "vector_store": {"storage_path": str(tmp_path / "qdrant"), "collection_name": "e2e"},
        }
    )

    pipe = EnterpriseRAGPipeline(cfg)
    try:
        summary = pipe.ingest(raw_dir=raw, reset=True, skip_vision=True)
        assert summary["parsed_documents"] == 2
        assert summary["child_chunks_indexed"] >= 2

        retriever = pipe.as_langchain_retriever(top_k=2)
        docs = retriever.invoke("Microsoft Cloud revenue 59.3 billion")
        assert len(docs) >= 1
        assert docs[0].metadata["doc_id"] == "msft_q4"

        # Explicitly verify hybrid_rerank mode returns populated ranked hits
        rr_hits, rr_trace = pipe.retrieve(
            "Microsoft Cloud revenue 59.3 billion",
            mode="hybrid_rerank",
            top_k=2,
        )
        assert len(rr_hits) >= 1
        assert rr_hits[0].source == "reranked"
        assert rr_trace.rerank_top10[0] == "msft_q4"
        assert summary["embedding_mode"] == "async"

        # Sync mode also runs cleanly and hits the v2 embedding cache
        sync_summary = pipe.ingest(
            raw_dir=raw, reset=False, skip_vision=True, embedding_mode="sync"
        )
        assert sync_summary["embedding_mode"] == "sync"
        assert sync_summary["embedding_stats"]["cache_misses"] == 0

        # azure_batch with mock provider fails clearly
        with pytest.raises(ValueError, match=r"requires embedding\.provider='azure'"):
            pipe.ingest(raw_dir=raw, reset=False, skip_vision=True, embedding_mode="azure_batch")
    finally:
        pipe.close()


class _SpyEmbeddings(DeterministicMockEmbeddings):
    def __init__(self, dimensions: int = 64) -> None:
        super().__init__(dimensions=dimensions)
        self.doc_batch_calls: list[list[str]] = []
        self.async_doc_batch_calls: list[list[str]] = []
        self.query_calls: list[str] = []
        self.async_query_calls: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.doc_batch_calls.append(list(texts))
        return super().embed_documents(texts)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        self.async_doc_batch_calls.append(list(texts))
        return super().embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        self.query_calls.append(text)
        return super().embed_query(text)

    async def aembed_query(self, text: str) -> list[float]:
        self.async_query_calls.append(text)
        return super().embed_query(text)


@pytest.mark.asyncio
async def test_search_multi_and_asearch_multi_batch_all_subqueries_into_one_call(
    tmp_path: Path,
) -> None:
    spy = _SpyEmbeddings(dimensions=64)
    cache = EmbeddingCache(tmp_path / "spy_emb.db")
    embedder = CachedBatchEmbedder(
        embeddings=spy,
        cache=cache,
        model_version="spy-64d",
        expected_dims=64,
    )
    texts = [
        "Microsoft Azure cloud revenue reached $59.3 billion in FY26 Q4.",
        "Apple Services gross margin expanded in Q4 FY25.",
    ]
    bm25 = BM25SparseEncoder().fit(texts)
    cfg = VectorStoreConfig(collection_name="multi_q", storage_path=str(tmp_path / "qdrant"))
    store = QdrantHybridStore(
        cfg, vector_dim=64, bm25_encoder=bm25, storage_path=tmp_path / "qdrant"
    )
    try:
        vecs, _ = embedder.embed_texts(texts)
        chunks = [
            ChildChunk(
                child_id="c1",
                parent_id="p1",
                doc_id="msft",
                text=texts[0],
                dense_vector=vecs[0],
                metadata=DocumentMetadata(doc_id="msft", title="MSFT", source_path="msft.md"),
            ),
            ChildChunk(
                child_id="c2",
                parent_id="p2",
                doc_id="aapl",
                text=texts[1],
                dense_vector=vecs[1],
                metadata=DocumentMetadata(doc_id="aapl", title="AAPL", source_path="aapl.md"),
            ),
        ]
        store.upsert_chunks(chunks)
        spy.doc_batch_calls.clear()
        spy.async_doc_batch_calls.clear()

        searcher = HybridSearcher(vector_store=store, embedder=embedder)

        # Sync search_multi with 3 sub-queries + HyDE batches into 1 embed_documents call
        hits_sync, tr_sync = searcher.search_multi(
            queries=["Microsoft revenue", "Azure cloud growth", "FY26 Q4 results"],
            hyde_document="Hypothetical Microsoft FY26 Q4 cloud revenue passage.",
            mode="hybrid",
        )
        assert len(hits_sync) >= 1
        assert len(tr_sync.sub_queries) == 3
        assert len(spy.doc_batch_calls) == 1
        assert len(spy.doc_batch_calls[0]) == 3
        assert len(spy.query_calls) == 0

        # Async asearch_multi with fresh queries batches into 1 aembed_documents call
        hits_async, tr_async = await searcher.asearch_multi(
            queries=["Apple services", "Apple margin", "Q4 FY25 services"],
            hyde_document="Hypothetical Apple FY25 services passage.",
            mode="hybrid",
        )
        assert len(hits_async) >= 1
        assert len(tr_async.sub_queries) == 3
        assert len(spy.async_doc_batch_calls) == 1
        assert len(spy.async_doc_batch_calls[0]) == 3
        assert len(spy.async_query_calls) == 0
    finally:
        store.close()
        cache.close()


@pytest.mark.asyncio
async def test_async_pipeline_aingest_aretrieve_and_retriever_ainvoke(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "msft_q4.md").write_text(
        "# Microsoft FY26 Q4\n\nMicrosoft Cloud revenue reached $59.3 billion, up 27% YoY.",
        encoding="utf-8",
    )
    (raw / "aapl_q4.md").write_text(
        "# Apple FY25 Q4\n\nApple Services revenue grew strongly with high gross margin.",
        encoding="utf-8",
    )

    cfg = load_config(
        overrides={
            "project": {
                "raw_data_dir": str(raw),
                "processed_dir": str(tmp_path / "processed"),
                "images_dir": str(tmp_path / "processed" / "images"),
                "parent_store_path": str(tmp_path / "parents.db"),
                "bm25_stats_path": str(tmp_path / "processed" / "bm25.json"),
                "parsed_docs_path": str(tmp_path / "processed" / "parsed.jsonl"),
                "dedup_report_path": str(tmp_path / "processed" / "dedup.json"),
                "embedding_batch_state_path": str(tmp_path / "processed" / "batch_state.json"),
            },
            "preprocessing": {
                "enable_vision_descriptions": False,
                "qa_sample_path": str(tmp_path / "processed" / "qa.jsonl"),
                "vision_cache_path": str(tmp_path / "vision.db"),
            },
            "embedding": {
                "provider": "mock",
                "mode": "async",
                "cache_path": str(tmp_path / "emb.db"),
            },
            "llm": {"provider": "mock"},
            "reranker": {"provider": "lexical"},
            "vector_store": {
                "storage_path": str(tmp_path / "qdrant"),
                "collection_name": "e2e_async",
            },
        }
    )

    pipe = EnterpriseRAGPipeline(cfg)
    try:
        summary = await pipe.aingest(raw_dir=raw, reset=True, skip_vision=True)
        assert summary["parsed_documents"] == 2
        assert summary["embedding_mode"] == "async"

        hits, trace = await pipe.aretrieve(
            "Microsoft Cloud revenue 59.3 billion",
            mode="hybrid_rerank",
            top_k=2,
        )
        assert len(hits) >= 1
        assert hits[0].doc_id == "msft_q4"
        assert hits[0].source == "reranked"
        assert trace.rerank_top10[0] == "msft_q4"

        retriever = pipe.as_langchain_retriever(top_k=2)
        docs = await retriever.ainvoke("Microsoft Cloud revenue 59.3 billion")
        assert len(docs) >= 1
        assert docs[0].metadata["doc_id"] == "msft_q4"
    finally:
        await pipe.aclose()
