"""Tests for BM25, Qdrant hybrid store, ParentStore v2, RRF, reranker, delta sync & eval."""

from __future__ import annotations

import json
import math
import sqlite3
import warnings
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from langchain_core.runnables import RunnableLambda
from src.agent.rag_agent import safe_calculate
from src.cache import EmbeddingCache
from src.config import QueryOptimizerConfig, RerankerConfig, VectorStoreConfig, load_config
from src.embedding.embedder import CachedBatchEmbedder
from src.evaluation.metrics import (
    attribute_failure_stage,
    compute_eval_report,
    compute_stage_ranks,
    hit_rate_at_k,
    ndcg_at_k,
    paired_bootstrap_ci,
    passage_hit_rate_at_k,
    passage_matches,
    passage_recall_at_k,
    passage_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
)
from src.indexing.bm25 import (
    BM25SparseEncoder,
    hash_term,
    tokenize_for_bm25,
    tokenize_for_bm25_typed,
)
from src.indexing.parent_store import ParentStore
from src.indexing.protocol import HybridVectorStore
from src.indexing.vector_store import QdrantHybridStore
from src.llm_factory import DeterministicMockEmbeddings
from src.pipeline import EnterpriseRAGPipeline
from src.retrieval.hybrid_search import (
    HybridSearcher,
    distribution_based_score_fusion,
    fuse_hybrid_and_graph,
    fuse_three_way,
    reciprocal_rank_fusion,
)
from src.retrieval.query_optimizer import QueryOptimizer
from src.retrieval.reranker import RerankerPipeline
from src.schemas import (
    ChildChunk,
    DocumentMetadata,
    ExpectedPassage,
    GoldenQuery,
    ParentChunk,
    RawDocument,
    RetrievalFilter,
    RetrievalResult,
    SearchTrace,
)


def _make_raw_doc(
    doc_id: str,
    title: str,
    content: str = "body",
    *,
    company: str | None = None,
    doc_type: str | None = None,
    file_format: str = "md",
    source_path: str | None = None,
    doc_hash: str | None = None,
) -> RawDocument:
    return RawDocument(
        doc_id=doc_id,
        content=content,
        metadata=DocumentMetadata(
            doc_id=doc_id,
            title=title,
            source_path=source_path or f"{doc_id}.{file_format}",
            file_format=file_format,
            company=company,
            doc_type=doc_type,
            doc_hash=doc_hash,
        ),
    )


def test_bm25_english_financial_and_cjk_roundtrip(tmp_path: Path) -> None:
    tokens = tokenize_for_bm25("MSFT FY26 Q4 revenue reached $90.0B 云业务增长27%")
    assert "msft" in tokens
    assert "fy26" in tokens
    assert "$90.0b" in tokens
    assert "90.0b" in tokens
    assert "$90.0" in tokens
    assert "90.0" in tokens
    assert "27%" in tokens
    assert "27" in tokens
    assert "云" in tokens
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

    enc.update_doc_stats("d1", ["Microsoft Azure revenue grew 27% in FY26 Q4"])
    save_path = tmp_path / "bm25.json"
    enc.save(save_path)
    loaded = BM25SparseEncoder.load(save_path)
    assert loaded.encode_query("Azure FY26 revenue") == vec
    assert loaded.doc_token_stats == enc.doc_token_stats
    assert loaded.num_docs == enc.num_docs
    assert loaded.avg_doc_len == pytest.approx(enc.avg_doc_len)

    # Legacy v1 bm25_stats.json (without version=2) must fail loudly
    legacy_path = tmp_path / "bm25_v1.json"
    legacy_path.write_text(
        json.dumps(
            {
                "k1": 1.5,
                "b": 0.75,
                "num_docs": 3,
                "avg_doc_len": 12.0,
                "vocab": {"azure": 0},
                "doc_freq": {"azure": 1},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="Legacy BM25 stats schema"):
        BM25SparseEncoder.load(legacy_path)


def test_bm25_financial_tokenizer_special_cases_and_title_boost() -> None:
    # Currency & comma / scale normalization
    cur_tokens = tokenize_for_bm25("Cloud revenue hit $59.3B vs $90.0m and $1,250 per seat ($90.0)")
    assert {"$59.3b", "59.3b", "$59.3", "59.3"}.issubset(cur_tokens)
    assert {"$90.0m", "90.0m", "$90.0", "90.0"}.issubset(cur_tokens)
    assert {"$1250", "1250"}.issubset(cur_tokens)

    # Percentages
    pct_tokens = tokenize_for_bm25("Margin expanded 27% while CET1 stood at 14.5%")
    assert {"27%", "27", "14.5%", "14.5"}.issubset(pct_tokens)

    # Compound financial/regulatory numeric phrases distinguish Tier 1 vs Tier 2
    t1 = tokenize_for_bm25("Common Equity Tier 1 ratio under Basel 3 Pillar 2 Note 14 Scope 1/2/3")
    t2 = tokenize_for_bm25("Subordinated Tier 2 capital instruments")
    assert {"tier_1", "tier1", "basel_3", "pillar_2", "note_14", "scope_1", "scope_3"}.issubset(t1)
    assert "tier_2" in t2
    assert "tier_1" not in t2

    # Ampersand & slash acronyms + B2B/B2C
    acr = tokenize_for_bm25("R&D M&A S&P P&L Q&A P/E D/E EV/EBITDA B2B B2C")
    assert {"r&d", "m&a", "s&p", "p&l", "q&a", "p/e", "d/e", "ev/ebitda", "b2b", "b2c"}.issubset(
        acr
    )

    # Hyphenated regulatory / filing codes
    codes = tokenize_for_bm25("HKMA SPM CA-G-5 OR-2 LM-2 CG-1 SEC Form 10-K and 10-Q")
    assert {"ca-g-5", "cag5", "ca", "g5", "or-2", "or2", "lm-2", "lm2", "cg-1", "cg1"}.issubset(
        codes
    )
    assert {"10-k", "10k", "10-q", "10q"}.issubset(codes)

    # Light English stemmer keeps surface tokens + shared stems
    stems = tokenize_for_bm25("revenues mortgages companies company operating acquired regulations")
    assert {"revenues", "revenue", "mortgages", "mortgage"}.issubset(stems)
    assert {"companies", "company", "compani"}.issubset(stems)
    assert {"operating", "operat", "acquired", "acquir", "regulations", "regulation"}.issubset(
        stems
    )

    # Traditional -> Simplified CJK + unigrams AND bigrams
    trad_tokens = tokenize_for_bm25("香港銀行業監管與壓力測試")
    simp_tokens = tokenize_for_bm25("香港银行业监管与压力测试")
    assert trad_tokens == simp_tokens
    assert "银" in trad_tokens  # 1-char unigram
    assert "银行" in trad_tokens  # bigram
    assert "压力" in trad_tokens

    # BM25F saturated title boost increases title term weight without distorting body dl,
    # strips redundant leading [citation] headers, and stays strictly bounded < k1 + 1.
    enc = BM25SparseEncoder(k1=1.5, b=0.75)
    body = "Quarterly operating margin improved across enterprise cloud workloads."
    plain_vec = enc.encode_document(body)
    boosted_vec = enc.encode_document(body, title_boost_text="Microsoft Azure", title_boost=1.5)
    body_term_id = hash_term("workloads")
    title_term_id = hash_term("azure")
    assert boosted_vec[body_term_id] == pytest.approx(plain_vec[body_term_id])
    expected_saturated = (1.5 * (1.5 + 1.0)) / (1.5 + 1.5)
    assert boosted_vec[title_term_id] == pytest.approx(expected_saturated, rel=1e-4)
    # Overlap between body + title saturates cleanly below k1 + 1 (= 2.5)
    overlap_vec = enc.encode_document(
        "[Microsoft Azure | FY26]\n" + body + " Azure Azure Azure",
        title_boost_text="Microsoft Azure",
        title_boost=1.5,
    )
    assert overlap_vec[title_term_id] < (enc.k1 + 1.0)


def test_incremental_bm25_and_qdrant_modifier_idf_exact_scoring(tmp_path: Path) -> None:
    """Verify stateless hashing survives reset=False AND Qdrant applies exact single IDF (not IDF^2)."""
    embedder = DeterministicMockEmbeddings(dimensions=32)
    bm25 = BM25SparseEncoder(k1=1.5, b=0.75)
    cfg = VectorStoreConfig(collection_name="idf_col", storage_path=str(tmp_path / "qdrant"))
    store = QdrantHybridStore(
        cfg, vector_dim=32, bm25_encoder=bm25, storage_path=tmp_path / "qdrant"
    )
    assert isinstance(store, HybridVectorStore)

    def _chunk(cid: str, doc_id: str, text: str) -> ChildChunk:
        return ChildChunk(
            child_id=cid,
            parent_id=f"p_{cid}",
            doc_id=doc_id,
            text=text,
            dense_vector=embedder.embed_query(text),
            sparse_vector=bm25.encode_document(text),
            metadata=DocumentMetadata(doc_id=doc_id, title=doc_id, source_path=f"{doc_id}.md"),
        )

    try:
        # Phase 1: ingest doc A (reset=True)
        assert store.collection_exists() is False
        txt_a = "sharedterm uniquetermalpha"
        bm25.update_doc_stats("doc_a", [txt_a])
        store.ensure_collection(recreate=True)
        assert store.collection_exists() is True
        store.upsert_chunks([_chunk("ca", "doc_a", txt_a)])

        # Phase 2: incrementally add doc B & doc C without reset=True
        txt_b = "sharedterm uniquetermbeta"
        txt_c = "sharedterm uniquetermgamma"
        bm25.update_doc_stats("doc_b", [txt_b])
        bm25.update_doc_stats("doc_c", [txt_c])
        store.upsert_chunks([_chunk("cb", "doc_b", txt_b), _chunk("cc", "doc_c", txt_c)])

        # Both old doc A and new doc B remain cleanly retrievable via sparse search
        hits_a = store.search_sparse("uniquetermalpha", top_k=5)
        hits_b = store.search_sparse("uniquetermbeta", top_k=5)
        assert [h["doc_id"] for h in hits_a] == ["doc_a"]
        assert [h["doc_id"] for h in hits_b] == ["doc_b"]

        # Verify single-IDF scoring (NOT IDF^2!):
        # All 3 chunks have equal length & tf=1, so ratio of rare (df=1/3) to common (df=3/3)
        # must match exact BM25 IDF ratio ln((3-1+0.5)/(1+0.5)+1) / ln((3-3+0.5)/(3+0.5)+1).
        hits_common = store.search_sparse("sharedterm", top_k=5)
        assert len(hits_common) == 3
        doc_a_common_score = next(h["score"] for h in hits_common if h["doc_id"] == "doc_a")
        doc_a_rare_score = hits_a[0]["score"]
        expected_idf_ratio = math.log((3 - 1 + 0.5) / (1 + 0.5) + 1.0) / math.log(
            (3 - 3 + 0.5) / (3 + 0.5) + 1.0
        )
        observed_ratio = doc_a_rare_score / doc_a_common_score
        assert observed_ratio == pytest.approx(expected_idf_ratio, rel=0.05)
    finally:
        store.close()


def test_qdrant_hybrid_prefilter_aliases_fusion_grouping_quantization_and_streaming(
    tmp_path: Path,
) -> None:
    embedder = DeterministicMockEmbeddings(dimensions=64)
    texts = [
        "Microsoft Azure cloud revenue reached $59.3B in FY26 Q4.",
        "Microsoft Intelligent Cloud operating income expanded in FY26 Q4.",
        "Microsoft Productivity and Business Processes margin overview FY26 Q4.",
        "Apple consolidated balance sheet cash and marketable securities FY25.",
        "Apple Services gross margin expansion in FY25.",
    ]
    bm25 = BM25SparseEncoder().fit(texts)
    cfg = VectorStoreConfig(
        collection_name="test_col",
        storage_path=str(tmp_path / "qdrant"),
        quantization="scalar_int8",
        quantization_rescore=True,
        quantization_oversampling=2.0,
        fusion_mode="rrf",
        dense_weight=1.2,
        sparse_weight=0.8,
    )
    store = QdrantHybridStore(
        cfg, vector_dim=64, bm25_encoder=bm25, storage_path=tmp_path / "qdrant"
    )

    try:
        chunks = [
            ChildChunk(
                child_id=f"msft_{i}",
                parent_id=f"p_msft_{i}",
                doc_id="msft_doc",
                text=texts[i],
                dense_vector=embedder.embed_query(texts[i]),
                metadata=DocumentMetadata(
                    doc_id="msft_doc",
                    title="MSFT FY26 Q4",
                    source_path="msft.docx",
                    file_format="docx",
                    company="Microsoft",
                    doc_type="10k_financials",
                    fiscal_period="FY26 Q4",
                    doc_date=date(2026, 7, 29),
                ),
            )
            for i in range(3)
        ] + [
            ChildChunk(
                child_id=f"aapl_{i}",
                parent_id=f"p_aapl_{i}",
                doc_id="aapl_doc",
                text=texts[3 + i],
                dense_vector=embedder.embed_query(texts[3 + i]),
                metadata=DocumentMetadata(
                    doc_id="aapl_doc",
                    title="AAPL FY25",
                    source_path="aapl.pdf",
                    file_format="pdf",
                    company="Apple",
                    doc_type="financial_statement_pdf",
                    fiscal_period="FY25 Q4",
                    doc_date=date(2025, 10, 30),
                ),
            )
            for i in range(2)
        ]

        # Streaming upsert with tiny batch_size=2 + idempotent re-upsert
        assert store.upsert_chunks(chunks, batch_size=2) == 5
        assert store.upsert_chunks(chunks, batch_size=2) == 5
        assert store.count() == 5

        # Local mode returns None for _dense_search_params() (zero Qdrant UserWarnings);
        # remote mode (url set) populates hnsw_ef and QuantizationSearchParams.
        assert store._dense_search_params() is None
        store.config.url = "http://localhost:6333"
        try:
            sp = store._dense_search_params()
            assert sp is not None
            assert sp.hnsw_ef == store.config.hnsw_ef
            assert sp.quantization is not None
            assert sp.quantization.rescore is True
            assert sp.quantization.oversampling == 2.0
        finally:
            store.config.url = None

        # Verify quantized local dense + hybrid searches emit zero UserWarnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            _ = store.search_dense(embedder.embed_query("cloud revenue"), top_k=3)
            _ = store.search_hybrid(embedder.embed_query("cloud revenue"), "cloud revenue", top_k=3)
        assert not [w for w in caught if "search_params" in str(w.message)]

        # Case-insensitive & company-alias pre-filtering ("microsoft", "MSFT", "Microsoft")
        for alias in ("microsoft", "MSFT", "Microsoft"):
            flt = RetrievalFilter(
                companies=[alias],
                doc_types=["10K_FINANCIALS"],
                fiscal_periods=["q4 fy26"],
            )
            hits = store.search_hybrid(
                embedder.embed_query("cloud revenue 59.3"),
                "cloud revenue 59.3",
                top_k=5,
                filters=flt,
            )
            assert len(hits) >= 1
            assert all(h["doc_id"] == "msft_doc" for h in hits)

        # Native hybrid search with DBSF fusion mode + empty-sparse fallback
        store.config.fusion_mode = "dbsf"
        dbsf_hits = store.search_hybrid(
            embedder.embed_query("Microsoft Azure cloud"),
            "Microsoft Azure cloud",
            top_k=5,
        )
        assert len(dbsf_hits) >= 1
        assert dbsf_hits[0]["doc_id"] == "msft_doc"
        fallback_hits = store.search_hybrid(
            embedder.embed_query("Apple cash"),
            "the and for",  # stopwords -> empty sparse vector -> falls back cleanly to dense
            top_k=3,
        )
        assert len(fallback_hits) == 3

        # Grouped search caps each doc_id to group_size=1
        store.config.fusion_mode = "rrf"
        grouped = store.search_grouped(
            embedder.embed_query("revenue margin"),
            "revenue margin",
            mode="hybrid",
            group_size=1,
            limit=5,
        )
        doc_ids = [h["doc_id"] for h in grouped]
        assert len(doc_ids) == len(set(doc_ids)) == 2

        # Chunked delete_by_doc_ids
        store.delete_by_doc_ids(["aapl_doc"], batch_size=1)
        assert store.count() == 3

        # Dimension mismatch must fail loudly instead of corrupting the index
        store.vector_dim = 128
        with pytest.raises(ValueError, match="dense dim 64"):
            store.ensure_collection(recreate=False)
    finally:
        store.close()


def test_qdrant_binary_quantization_and_zero_downtime_alias_swap(tmp_path: Path) -> None:
    embedder = DeterministicMockEmbeddings(dimensions=32)
    bm25 = BM25SparseEncoder()
    cfg = VectorStoreConfig(
        collection_name="live_col",
        storage_path=str(tmp_path / "qdrant"),
        quantization="binary",
        use_collection_aliases=True,
    )
    store = QdrantHybridStore(
        cfg, vector_dim=32, bm25_encoder=bm25, storage_path=tmp_path / "qdrant"
    )
    try:
        # Start with an unaliased physical collection to test seamless migration -> alias
        store.ensure_collection(recreate=True)
        c_old = ChildChunk(
            child_id="c_old",
            parent_id="p_old",
            doc_id="old_doc",
            text="Legacy physical collection document",
            dense_vector=embedder.embed_query("Legacy physical collection document"),
            metadata=DocumentMetadata(doc_id="old_doc", title="Old", source_path="old.md"),
        )
        store.upsert_chunks([c_old])
        assert store.count() == 1

        # Stage v1 and promote -> replaces physical collection with alias live_col -> staging_v1
        staging_v1 = store.begin_staged_collection()
        c_v1 = ChildChunk(
            child_id="c_v1",
            parent_id="p_v1",
            doc_id="v1_doc",
            text="Staged generation one revenue report",
            dense_vector=embedder.embed_query("Staged generation one revenue report"),
            metadata=DocumentMetadata(doc_id="v1_doc", title="V1", source_path="v1.md"),
        )
        store.upsert_chunks([c_v1], collection_name_override=staging_v1)
        store.promote_staged_collection(staging_v1)
        assert store.count() == 1
        assert store._resolve_alias_target("live_col") == staging_v1

        # Stage v2 and promote -> atomically swaps alias and drops staging_v1
        staging_v2 = store.begin_staged_collection()
        c_v2 = ChildChunk(
            child_id="c_v2",
            parent_id="p_v2",
            doc_id="v2_doc",
            text="Staged generation two balance sheet",
            dense_vector=embedder.embed_query("Staged generation two balance sheet"),
            metadata=DocumentMetadata(doc_id="v2_doc", title="V2", source_path="v2.md"),
        )
        store.upsert_chunks([c_v2], collection_name_override=staging_v2)
        store.promote_staged_collection(staging_v2)

        assert store._resolve_alias_target("live_col") == staging_v2
        physical_names = {c.name for c in store.client.get_collections().collections}
        assert physical_names == {staging_v2}
        hits = store.search_sparse("balance sheet", top_k=3)
        assert [h["doc_id"] for h in hits] == ["v2_doc"]
    finally:
        store.close()


def test_parent_store_v2_fk_fts5_neighbors_and_legacy_guard(tmp_path: Path) -> None:
    db_path = tmp_path / "parents_v2.db"
    pstore = ParentStore(db_path)
    try:
        doc1 = _make_raw_doc(
            "msft_10k",
            "Microsoft FY26 Form 10-K Annual Report",
            company="Microsoft",
            doc_type="10k_financials",
            doc_hash="hash_v1",
        )
        doc2 = _make_raw_doc(
            "hkma_cag5",
            "HKMA SPM CA-G-5 Supervisory Review Process",
            company="HKMA",
            doc_type="hkma_spm_module",
            doc_hash="hash_hkma",
        )
        pstore.upsert_documents([doc1, doc2], chunk_counts={"msft_10k": 3, "hkma_cag5": 1})
        pstore.upsert_parents(
            [
                ParentChunk(
                    parent_id="m_p0",
                    doc_id="msft_10k",
                    parent_index=0,
                    text="Section 0: Executive Summary",
                    token_count=10,
                    metadata=doc1.metadata,
                ),
                ParentChunk(
                    parent_id="m_p1",
                    doc_id="msft_10k",
                    parent_index=1,
                    text="Section 1: Azure Cloud Growth",
                    token_count=10,
                    metadata=doc1.metadata,
                ),
                ParentChunk(
                    parent_id="m_p2",
                    doc_id="msft_10k",
                    parent_index=2,
                    text="Section 2: Operating Margins",
                    token_count=10,
                    metadata=doc1.metadata,
                ),
                ParentChunk(
                    parent_id="h_p0",
                    doc_id="hkma_cag5",
                    parent_index=0,
                    text="HKMA Pillar 2 capital buffer requirements",
                    token_count=10,
                    metadata=doc2.metadata,
                ),
            ]
        )

        # Re-upserting document metadata via ON CONFLICT DO UPDATE must NOT cascade-delete parents!
        pstore.upsert_documents(
            [doc1], doc_hashes={"msft_10k": "hash_v2"}, chunk_counts={"msft_10k": 3}
        )
        assert pstore.get_doc_hashes() == {"msft_10k": "hash_v2", "hkma_cag5": "hash_hkma"}
        assert set(pstore.get_parents(["m_p0", "m_p1", "m_p2"]).keys()) == {"m_p0", "m_p1", "m_p2"}

        # Neighbor window (+/-1 around index 1) returns [0, 1, 2] ordered ASC
        neighbors = pstore.get_neighbor_parents("msft_10k", parent_index=1, window=1)
        assert [n.parent_index for n in neighbors] == [0, 1, 2]

        # FTS5 catalog search: exact, prefix, and punctuation safety
        fts_hits = pstore.search_documents_fts("Microsoft Annual")
        assert [h["doc_id"] for h in fts_hits] == ["msft_10k"]
        fts_prefix = pstore.search_documents_fts("micro annu")
        assert [h["doc_id"] for h in fts_prefix] == ["msft_10k"]
        fts_punct = pstore.search_documents_fts("HKMA CA-G-5: (Supervis)")
        assert [h["doc_id"] for h in fts_punct] == ["hkma_cag5"]

        # delete_documents cascades to parents AND cleans FTS5
        assert pstore.delete_documents(["hkma_cag5"]) == 1
        assert pstore.get_parents(["h_p0"]) == {}
        assert pstore.search_documents_fts("HKMA") == []
        assert "hkma_cag5" not in pstore.get_doc_hashes()
    finally:
        pstore.close()

    # Legacy v1 schema guard must fail loudly and release the file lock cleanly
    legacy_db = tmp_path / "legacy_v1.db"
    conn = sqlite3.connect(str(legacy_db))
    conn.execute("CREATE TABLE parents (parent_id TEXT PRIMARY KEY, doc_id TEXT, text TEXT)")
    conn.execute("CREATE TABLE documents (doc_id TEXT PRIMARY KEY, title TEXT)")
    conn.commit()
    conn.close()
    with pytest.raises(RuntimeError, match="Legacy ParentStore schema"):
        ParentStore(legacy_db)


def test_rrf_and_reranker_parent_hydration_and_grouping(tmp_path: Path) -> None:
    d1_meta = DocumentMetadata(doc_id="d1", title="D1", source_path="d1")
    d2_meta = DocumentMetadata(doc_id="d2", title="D2", source_path="d2")
    dense = [
        {
            "child_id": "a",
            "parent_id": "pa",
            "doc_id": "d1",
            "child_text": "azure cloud",
            "score": 0.9,
            "metadata": d1_meta,
        },
        {
            "child_id": "b",
            "parent_id": "pa",
            "doc_id": "d1",
            "child_text": "azure cloud dup parent",
            "score": 0.85,
            "metadata": d1_meta,
        },
        {
            "child_id": "c",
            "parent_id": "pb",
            "doc_id": "d2",
            "child_text": "apple cash",
            "score": 0.8,
            "metadata": d2_meta,
        },
    ]
    sparse = [
        {
            "child_id": "c",
            "parent_id": "pb",
            "doc_id": "d2",
            "child_text": "apple cash",
            "score": 5.0,
            "metadata": d2_meta,
        },
        {
            "child_id": "a",
            "parent_id": "pa",
            "doc_id": "d1",
            "child_text": "azure cloud",
            "score": 3.0,
            "metadata": d1_meta,
        },
    ]
    merged = reciprocal_rank_fusion([("dense", dense), ("sparse", sparse)], rrf_k=60, top_n=10)
    # "a" and "c" both rank 1 & 2 across the two lists -> strictly ahead of "b"
    assert {merged[0]["child_id"], merged[1]["child_id"]} == {"a", "c"}

    # Weighted RRF favors the heavily weighted list
    weighted = reciprocal_rank_fusion(
        [("dense", dense), ("sparse", sparse)], rrf_k=60, top_n=10, weights=[0.2, 2.0]
    )
    assert weighted[0]["child_id"] == "c"

    pstore = ParentStore(tmp_path / "parents.db")
    try:
        pstore.upsert_documents(
            [
                RawDocument(doc_id="d1", content="d1", metadata=d1_meta),
                RawDocument(doc_id="d2", content="d2", metadata=d2_meta),
            ]
        )
        pstore.upsert_parents(
            [
                ParentChunk(
                    parent_id="pa",
                    doc_id="d1",
                    parent_index=0,
                    text="FULL PARENT TEXT FOR D1",
                    metadata=d1_meta,
                ),
                ParentChunk(
                    parent_id="pb",
                    doc_id="d2",
                    parent_index=0,
                    text="FULL PARENT TEXT FOR D2",
                    metadata=d2_meta,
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


def test_reranker_pre_rerank_doc_cap_and_neighbor_window(tmp_path: Path) -> None:
    d1_meta = DocumentMetadata(doc_id="doc_noisy", title="Noisy", source_path="noisy.md")
    d2_meta = DocumentMetadata(doc_id="doc_target", title="Target", source_path="target.md")
    pstore = ParentStore(tmp_path / "parents.db")
    try:
        pstore.upsert_documents(
            [
                RawDocument(doc_id="doc_noisy", content="n", metadata=d1_meta),
                RawDocument(doc_id="doc_target", content="t", metadata=d2_meta),
            ]
        )
        pstore.upsert_parents(
            [
                ParentChunk(
                    parent_id=f"pn_{i}",
                    doc_id="doc_noisy",
                    parent_index=i,
                    text=f"Noisy chunk {i}",
                    metadata=d1_meta,
                )
                for i in range(6)
            ]
            + [
                ParentChunk(
                    parent_id="pt_0",
                    doc_id="doc_target",
                    parent_index=0,
                    text="TARGET_PREV_CONTEXT",
                    metadata=d2_meta,
                ),
                ParentChunk(
                    parent_id="pt_1",
                    doc_id="doc_target",
                    parent_index=1,
                    text="TARGET_CORE_ANSWER",
                    metadata=d2_meta,
                ),
                ParentChunk(
                    parent_id="pt_2",
                    doc_id="doc_target",
                    parent_index=2,
                    text="TARGET_NEXT_CONTEXT",
                    metadata=d2_meta,
                ),
            ]
        )

        # 6 noisy chunks from doc_noisy come before doc_target in coarse candidates
        candidates: list[dict[str, Any]] = [
            {
                "child_id": f"cn_{i}",
                "parent_id": f"pn_{i}",
                "doc_id": "doc_noisy",
                "child_text": f"noisy passage {i}",
                "score": 0.9 - i * 0.01,
                "metadata": d1_meta,
            }
            for i in range(6)
        ] + [
            {
                "child_id": "ct_1",
                "parent_id": "pt_1",
                "doc_id": "doc_target",
                "child_text": "exact target answer",
                "score": 0.5,
                "metadata": d2_meta,
            }
        ]

        class _StubCrossEncoder:
            def __init__(self) -> None:
                self.seen_passages: list[str] = []

            def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
                self.seen_passages = [p for _, p in pairs]
                return [10.0 if "exact target" in p else 1.0 for _, p in pairs]

        reranker = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="cross_encoder",
                candidate_limit=3,
                pre_rerank_max_chunks_per_doc=2,
                final_top_k=2,
                max_chunks_per_doc=1,
                neighbor_window=1,
            ),
            parent_store=pstore,
        )
        stub = _StubCrossEncoder()
        reranker._cross_encoder = stub

        results, _ = reranker.rerank_and_hydrate("exact target", candidates)
        # pre_rerank_max_chunks_per_doc=2 prevented doc_noisy from crowding out doc_target!
        assert len(stub.seen_passages) == 3
        assert any("exact target" in p for p in stub.seen_passages)
        assert results[0].doc_id == "doc_target"
        # neighbor_window=1 hydrated pt_0 + pt_1 + pt_2 in ascending parent_index order
        assert results[0].parent_text == (
            "TARGET_PREV_CONTEXT\n\nTARGET_CORE_ANSWER\n\nTARGET_NEXT_CONTEXT"
        )

        # Lexical reranker also enforces pre_rerank_max_chunks_per_doc before candidate_limit:
        # with realistic RRF scores, uncapped candidate_limit=3 leaves doc_target in overflow,
        # whereas pre_rerank_max_chunks_per_doc=2 admits doc_target into subset and promotes it #1.
        rrf_like_candidates = [
            {**c, "score": 0.030 - idx * 0.001 if c["doc_id"] == "doc_noisy" else 0.015}
            for idx, c in enumerate(candidates)
        ]
        uncapped_lex = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="lexical",
                candidate_limit=3,
                pre_rerank_max_chunks_per_doc=0,
                final_top_k=2,
                max_chunks_per_doc=1,
            ),
            parent_store=pstore,
        )
        uncapped_res, _ = uncapped_lex.rerank_and_hydrate(
            "exact target answer", rrf_like_candidates
        )
        assert uncapped_res[0].doc_id == "doc_noisy"

        capped_lex = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="lexical",
                candidate_limit=3,
                pre_rerank_max_chunks_per_doc=2,
                final_top_k=2,
                max_chunks_per_doc=1,
            ),
            parent_store=pstore,
        )
        capped_res, _ = capped_lex.rerank_and_hydrate("exact target answer", rrf_like_candidates)
        assert capped_res[0].doc_id == "doc_target"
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


def test_passage_metrics_separate_chunk_hits_from_doc_only_hits() -> None:
    wrong_sec = RetrievalResult(
        child_id="c0",
        parent_id="p0",
        doc_id="msft_10k",
        child_text="Overview of Microsoft business operations.",
        parent_text="Overview of Microsoft business operations.",
        score=0.95,
        source="reranked",
        metadata=DocumentMetadata(
            doc_id="msft_10k",
            title="MSFT 10-K",
            source_path="msft_10k.xlsx",
            section="Overview",
            sheet_name="Cover Page",
            page_num=1,
        ),
    )
    right_sec = RetrievalResult(
        child_id="c1",
        parent_id="p1",
        doc_id="msft_10k",
        child_text="Intelligent Cloud revenue reached $112.4 billion in FY25.",
        parent_text="Intelligent Cloud revenue reached $112.4 billion in FY25.",
        score=0.88,
        source="reranked",
        metadata=DocumentMetadata(
            doc_id="msft_10k",
            title="MSFT 10-K",
            source_path="msft_10k.xlsx",
            section="Segment Performance",
            sheet_name="Segments",
            page_num=14,
        ),
    )
    second_doc = RetrievalResult(
        child_id="c2",
        parent_id="p2",
        doc_id="memo_alco",
        child_text="ALCO flagged Microsoft Cloud capex at $21.8B.",
        parent_text="ALCO flagged Microsoft Cloud capex at $21.8B.",
        score=0.80,
        source="reranked",
        metadata=DocumentMetadata(
            doc_id="memo_alco",
            title="ALCO Memo",
            source_path="memo.eml",
            slide_num=3,
        ),
    )

    t1 = ExpectedPassage(
        doc_id="msft_10k",
        section="Segment Performance",
        sheet_name="Segments",
        page_num=14,
        must_contain=["112.4"],
    )
    t2 = ExpectedPassage(doc_id="memo_alco", slide_num=3, must_contain=["21.8B"])

    assert passage_matches(wrong_sec, t1) is False
    assert passage_matches(right_sec, t1) is True
    assert passage_matches(second_doc, t2) is True

    ranked_hits = [wrong_sec, right_sec, second_doc]
    ranked_doc_ids = [h.doc_id for h in ranked_hits]

    # Doc-level HR@1 is 1.0 (msft_10k is at rank 1), yet passage-level PHR@1 is 0.0!
    assert hit_rate_at_k(ranked_doc_ids, {"msft_10k"}, 1) == 1.0
    assert passage_hit_rate_at_k(ranked_hits, [t1], 1) == 0.0
    assert passage_hit_rate_at_k(ranked_hits, [t1], 2) == 1.0
    assert passage_reciprocal_rank(ranked_hits, [t1]) == pytest.approx(0.5)

    # Multi-passage query: at k=2, PHR@2 == 1.0 while PR@2 == 0.5; at k=3, PR@3 == 1.0
    assert passage_hit_rate_at_k(ranked_hits, [t1, t2], 2) == 1.0
    assert passage_recall_at_k(ranked_hits, [t1, t2], 2) == pytest.approx(0.5)
    assert passage_recall_at_k(ranked_hits, [t1, t2], 3) == pytest.approx(1.0)

    gq = GoldenQuery(
        query_id="q_p1",
        query="Compare MSFT segments and ALCO capex",
        expected_doc_ids=["msft_10k", "memo_alco"],
        expected_passages=[t1, t2],
        tags=["multi_hop", "microsoft"],
    )
    report, bad_cases = compute_eval_report(
        mode="hybrid_rerank",
        queries=[gq],
        ranked_lists=[ranked_doc_ids],
        traces=[SearchTrace(raw_query=gq.query)],
        ranked_results=[ranked_hits],
    )
    assert not bad_cases
    assert report.passage_query_count == 1
    assert report.passage_hit_rate_at_k["PHR@1"] == 0.0
    assert report.passage_hit_rate_at_k["PHR@5"] == 1.0
    assert report.passage_recall_at_k["PR@5"] == 1.0
    assert report.passage_mrr == pytest.approx(0.5)
    assert "multi_hop" in report.slice_metrics
    assert report.slice_metrics["multi_hop"].passage_recall_at_5 == 1.0
    assert len(report.per_query_metrics) == 1
    assert report.per_query_metrics[0].passage_mrr == pytest.approx(0.5)


def test_full_window_failure_stage_attribution_and_stage_ranks() -> None:
    expected = {"d_target"}

    # 1. Absent from full 100-doc coarse windows -> coarse_retrieval_miss
    t_coarse = SearchTrace(
        raw_query="q",
        dense_top10=[f"d{i}" for i in range(10)],
        dense_doc_ids=[f"d{i}" for i in range(40)],
        sparse_doc_ids=[f"s{i}" for i in range(40)],
        rrf_doc_ids=[f"d{i}" for i in range(40)],
        pre_rerank_doc_ids=[f"d{i}" for i in range(20)],
        rerank_doc_ids=[f"d{i}" for i in range(5)],
        rerank_applied=True,
    )
    assert attribute_failure_stage(t_coarse, expected) == "coarse_retrieval_miss"
    assert compute_stage_ranks(t_coarse, expected)["dense"] is None

    # 2. Found at rank #25 in dense_doc_ids (NOT in top10!), dropped by RRF -> rrf_fusion_drop
    dense_40 = [f"d{i}" for i in range(24)] + ["d_target"] + [f"d{i}" for i in range(25, 40)]
    t_rrf = SearchTrace(
        raw_query="q",
        dense_top10=dense_40[:10],
        dense_doc_ids=dense_40,
        sparse_doc_ids=[f"s{i}" for i in range(40)],
        rrf_doc_ids=[f"d{i}" for i in range(20)],
        pre_rerank_doc_ids=[f"d{i}" for i in range(10)],
        rerank_doc_ids=[f"d{i}" for i in range(5)],
        rerank_applied=True,
    )
    assert attribute_failure_stage(t_rrf, expected) == "rrf_fusion_drop"
    ranks_rrf = compute_stage_ranks(t_rrf, expected)
    assert ranks_rrf["dense"] == 25
    assert ranks_rrf["rrf"] is None

    # 3. Survived RRF at rank #22, cut off by candidate_limit/pre_rerank cap -> pre_rerank_cap_drop
    rrf_30 = [f"d{i}" for i in range(21)] + ["d_target"] + [f"d{i}" for i in range(22, 30)]
    t_cap = SearchTrace(
        raw_query="q",
        dense_top10=dense_40[:10],
        dense_doc_ids=dense_40,
        sparse_doc_ids=[f"s{i}" for i in range(40)],
        rrf_top10=rrf_30[:10],
        rrf_doc_ids=rrf_30,
        pre_rerank_doc_ids=rrf_30[:20],
        rerank_doc_ids=rrf_30[:10],
        rerank_applied=True,
    )
    assert attribute_failure_stage(t_cap, expected) == "pre_rerank_cap_drop"
    ranks_cap = compute_stage_ranks(t_cap, expected)
    assert ranks_cap["rrf"] == 22
    assert ranks_cap["pre_rerank"] is None

    # 4. Entered pre_rerank shortlist at #12, demoted by reranker to #7 -> reranker_demotion
    t_demote = SearchTrace(
        raw_query="q",
        dense_doc_ids=dense_40,
        sparse_doc_ids=[f"s{i}" for i in range(40)],
        rrf_doc_ids=rrf_30,
        pre_rerank_doc_ids=[f"d{i}" for i in range(11)] + ["d_target"],
        rerank_doc_ids=[f"d{i}" for i in range(6)] + ["d_target"],
        rerank_applied=True,
    )
    assert attribute_failure_stage(t_demote, expected) == "reranker_demotion"
    assert compute_stage_ranks(t_demote, expected)["pre_rerank"] == 12
    assert compute_stage_ranks(t_demote, expected)["rerank"] == 7

    # 5. Native hybrid (empty channel traces, present in rrf_doc_ids, cut by pre_rerank) -> pre_rerank_cap_drop
    t_native = SearchTrace(
        raw_query="q",
        rrf_doc_ids=rrf_30,
        pre_rerank_doc_ids=rrf_30[:15],
        rerank_doc_ids=rrf_30[:5],
        rerank_applied=True,
    )
    assert attribute_failure_stage(t_native, expected) == "pre_rerank_cap_drop"

    # 6. Non-reranked single-channel dense (ranked #8, outside top-5) -> coarse_retrieval_miss
    t_dense_only = SearchTrace(
        raw_query="q",
        dense_doc_ids=[f"d{i}" for i in range(7)] + ["d_target"],
        rrf_doc_ids=[f"d{i}" for i in range(7)] + ["d_target"],
        rerank_doc_ids=[f"d{i}" for i in range(7)] + ["d_target"],
        rerank_applied=False,
    )
    assert attribute_failure_stage(t_dense_only, expected) == "coarse_retrieval_miss"


def test_paired_bootstrap_ci_determinism_and_edge_cases() -> None:
    cur = [1.0, 1.0, 0.8, 0.9, 1.0, 0.7, 1.0, 0.8, 1.0, 0.9]
    base = [0.5, 0.4, 0.5, 0.6, 0.5, 0.5, 0.4, 0.5, 0.6, 0.5]
    ci_a = paired_bootstrap_ci(cur, base, n_boot=1000, seed=42)
    ci_b = paired_bootstrap_ci(cur, base, n_boot=1000, seed=42)
    assert ci_a == ci_b
    assert ci_a.mean_delta == pytest.approx(0.41, abs=1e-4)
    assert ci_a.ci_low > 0.0
    assert ci_a.ci_low <= ci_a.mean_delta <= ci_a.ci_high
    assert ci_a.significant is True
    assert ci_a.p_value < 0.05

    # Zero delta -> non-significant
    ci_zero = paired_bootstrap_ci(base, base, n_boot=500, seed=42)
    assert ci_zero.mean_delta == 0.0
    assert ci_zero.ci_low == 0.0
    assert ci_zero.ci_high == 0.0
    assert ci_zero.p_value == 1.0
    assert ci_zero.significant is False

    # Uniform non-zero improvement on N >= 2 -> significant
    ci_const = paired_bootstrap_ci([1.0, 1.0, 1.0], [0.5, 0.5, 0.5], n_boot=200, seed=42)
    assert ci_const.mean_delta == 0.5
    assert ci_const.significant is True

    # Empty & singleton edge cases
    ci_empty = paired_bootstrap_ci([], [])
    assert ci_empty.n_queries == 0
    assert ci_empty.significant is False

    ci_single = paired_bootstrap_ci([1.0], [0.0])
    assert ci_single.n_queries == 1
    assert ci_single.significant is False

    with pytest.raises(ValueError, match="equal lengths"):
        paired_bootstrap_ci([1.0, 0.5], [1.0])


def test_end_to_end_mock_pipeline_delta_tombstone_and_traces(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    msft_path = raw / "msft_q4.md"
    aapl_path = raw / "aapl_q4.md"
    msft_path.write_text(
        "# Microsoft FY26 Q4\n\nMicrosoft Cloud revenue reached $59.3 billion, up 27% YoY.",
        encoding="utf-8",
    )
    aapl_path.write_text(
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
            "vector_store": {
                "storage_path": str(tmp_path / "qdrant"),
                "collection_name": "e2e",
                "use_native_hybrid": True,
            },
        }
    )

    pipe = EnterpriseRAGPipeline(cfg)
    try:
        # 1. Initial reset ingest
        s1 = pipe.ingest(raw_dir=raw, reset=True, skip_vision=True)
        assert s1["parsed_documents"] == 2
        assert s1["indexed_documents"] == 2
        assert s1["skipped_unchanged_documents"] == 0
        assert s1["pruned_stale_documents"] == 0
        assert s1["child_chunks_indexed"] >= 2
        assert s1["empty_sparse_chunks"] == 0
        assert s1["bm25_avg_doc_len"] > 0

        # Native hybrid retrieval + LangChain retriever + company alias filter
        retriever = pipe.as_langchain_retriever(top_k=2)
        docs = retriever.invoke("Microsoft Cloud revenue 59.3 billion")
        assert len(docs) >= 1
        assert docs[0].metadata["doc_id"] == "msft_q4"

        alias_hits, _ = pipe.retrieve(
            "Cloud revenue 59.3",
            filters=RetrievalFilter(companies=["msft"]),
            mode="hybrid",
            top_k=2,
        )
        assert [h.doc_id for h in alias_hits] == ["msft_q4"]

        # record_stage_traces=True populates dense_top10 and sparse_top10 via parallel path
        rr_hits, rr_trace = pipe.retrieve(
            "Microsoft Cloud revenue 59.3 billion",
            mode="hybrid_rerank",
            top_k=2,
            record_stage_traces=True,
        )
        assert len(rr_hits) >= 1
        assert rr_hits[0].source == "reranked"
        assert rr_trace.rerank_top10[0] == "msft_q4"
        assert len(rr_trace.dense_top10) >= 1
        assert len(rr_trace.sparse_top10) >= 1
        assert "msft_q4" in rr_trace.dense_doc_ids
        assert "msft_q4" in rr_trace.sparse_doc_ids
        assert "msft_q4" in rr_trace.rrf_doc_ids
        assert "msft_q4" in rr_trace.pre_rerank_doc_ids
        assert "msft_q4" in rr_trace.rerank_doc_ids
        assert rr_trace.rerank_applied is True
        assert s1["embedding_mode"] == "async"

        # 2. Second ingest with no changes -> 100% delta skip (works in async, sync & azure_batch)
        s2 = pipe.ingest(raw_dir=raw, reset=False, skip_vision=True)
        assert s2["indexed_documents"] == 0
        assert s2["skipped_unchanged_documents"] == 2
        assert s2["pruned_stale_documents"] == 0
        assert s2["child_chunks_indexed"] == 0
        assert s2["embedding_stats"]["total"] == 0

        # 3. Edit msft_q4.md -> only msft_q4 re-indexed; aapl_q4 skipped
        msft_path.write_text(
            "# Microsoft FY26 Q4\n\nMicrosoft Azure AI Foundry revenue accelerated to $71.4 billion.",
            encoding="utf-8",
        )
        s3 = pipe.ingest(raw_dir=raw, reset=False, skip_vision=True)
        assert s3["indexed_documents"] == 1
        assert s3["skipped_unchanged_documents"] == 1
        assert s3["pruned_stale_documents"] == 0
        edited_hits, _ = pipe.retrieve("Azure AI Foundry 71.4", mode="sparse", top_k=2)
        assert [h.doc_id for h in edited_hits] == ["msft_q4"]

        # 4. Delete aapl_q4.md -> pruned from Qdrant, ParentStore, FTS5, and BM25 stats
        aapl_path.unlink()
        s4 = pipe.ingest(raw_dir=raw, reset=False, skip_vision=True)
        assert s4["pruned_stale_documents"] == 1
        assert s4["skipped_unchanged_documents"] == 1
        assert "aapl_q4" not in pipe.parent_store.get_doc_hashes()
        assert pipe.parent_store.search_documents_fts("Apple") == []
        assert "aapl_q4" not in pipe.bm25.doc_token_stats
        gone_hits, _ = pipe.retrieve("Apple Services gross margin", mode="sparse", top_k=5)
        assert all(h.doc_id != "aapl_q4" for h in gone_hits)

        # 5. force_reindex=True with sync mode re-indexes unchanged docs and hits v2 embedding cache
        s5 = pipe.ingest(
            raw_dir=raw,
            reset=False,
            skip_vision=True,
            force_reindex=True,
            embedding_mode="sync",
        )
        assert s5["indexed_documents"] == 1
        assert s5["skipped_unchanged_documents"] == 0
        assert s5["embedding_mode"] == "sync"
        assert s5["embedding_stats"]["cache_misses"] == 0
        assert isinstance(pipe.searcher, HybridSearcher)

        # 6. azure_batch with mock provider fails clearly when there are chunks to embed
        with pytest.raises(ValueError, match=r"requires embedding\.provider='azure'"):
            pipe.ingest(
                raw_dir=raw,
                reset=False,
                skip_vision=True,
                force_reindex=True,
                embedding_mode="azure_batch",
            )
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


def test_parent_store_upsert_documents_deduplicates_duplicate_doc_ids(tmp_path: Path) -> None:
    pstore = ParentStore(tmp_path / "dedup_docs.db")
    try:
        doc_v1 = _make_raw_doc("dup_id", "Initial Title V1", company="Microsoft", doc_hash="h1")
        doc_v2 = _make_raw_doc("dup_id", "Final Title V2", company="Microsoft", doc_hash="h2")
        pstore.upsert_documents([doc_v1, doc_v2])

        docs = pstore.list_documents()
        assert len(docs) == 1
        assert docs[0]["title"] == "Final Title V2"
        assert pstore.get_doc_hashes() == {"dup_id": "h2"}

        # Exactly 1 row in documents_fts matching last-write-wins title
        fts_new = pstore.search_documents_fts("Final Title")
        assert len(fts_new) == 1
        assert fts_new[0]["doc_id"] == "dup_id"
        assert pstore.search_documents_fts("Initial") == []
    finally:
        pstore.close()


@pytest.mark.asyncio
async def test_async_delta_contextual_toggle_empty_shortcircuit_and_aretrieve_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    msft_path = raw / "msft_q4.md"
    aapl_path = raw / "aapl_q4.md"
    msft_path.write_text(
        "# Microsoft FY26 Q4\n\nMicrosoft Cloud revenue reached $59.3 billion, up 27% YoY.",
        encoding="utf-8",
    )
    aapl_path.write_text(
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
                "enable_contextual_enrichment": False,
                "cache_path": str(tmp_path / "emb.db"),
            },
            "llm": {"provider": "mock"},
            "reranker": {"provider": "lexical"},
            "vector_store": {
                "storage_path": str(tmp_path / "qdrant"),
                "collection_name": "async_delta",
                "use_native_hybrid": True,
            },
        }
    )

    pipe = EnterpriseRAGPipeline(cfg)
    try:
        # 1. Initial async ingest
        s1 = await pipe.aingest(raw_dir=raw, reset=True, skip_vision=True)
        assert s1["indexed_documents"] == 2
        assert s1["skipped_unchanged_documents"] == 0

        # 2. aretrieve with native hybrid (default) vs record_stage_traces=True
        native_hits, native_trace = await pipe.aretrieve(
            "Microsoft Cloud revenue 59.3",
            mode="hybrid",
            top_k=2,
            record_stage_traces=False,
        )
        assert [h.doc_id for h in native_hits[:1]] == ["msft_q4"]
        assert "native_hybrid_ms" in native_trace.timings_ms
        assert native_trace.dense_top10 == []

        traced_hits, traced_trace = await pipe.aretrieve(
            "Microsoft Cloud revenue 59.3",
            mode="hybrid",
            top_k=2,
            record_stage_traces=True,
        )
        assert [h.doc_id for h in traced_hits[:1]] == ["msft_q4"]
        assert len(traced_trace.dense_top10) >= 1
        assert len(traced_trace.sparse_top10) >= 1

        # 3. Empty child_texts (100% delta skip) short-circuits across async, sync & azure_batch
        batch_calls = 0

        def _forbid_batch_embedder(*_args: Any, **_kwargs: Any) -> Any:
            nonlocal batch_calls
            batch_calls += 1
            raise AssertionError("_get_batch_embedder must not be called when child_texts is empty")

        monkeypatch.setattr(pipe, "_get_batch_embedder", _forbid_batch_embedder)
        for mode_name in ("async", "sync", "azure_batch"):
            s_skip = await pipe.aingest(
                raw_dir=raw, reset=False, skip_vision=True, embedding_mode=mode_name
            )
            assert s_skip["skipped_unchanged_documents"] == 2
            assert s_skip["indexed_documents"] == 0
            assert s_skip["embedding_stats"]["total"] == 0
        s_sync_skip = pipe.ingest(
            raw_dir=raw, reset=False, skip_vision=True, embedding_mode="azure_batch"
        )
        assert s_sync_skip["skipped_unchanged_documents"] == 2
        assert s_sync_skip["embedding_stats"]["total"] == 0
        assert batch_calls == 0

        # 4. Toggling enable_contextual_enrichment invalidates delta signatures -> re-indexes all
        pipe.config.embedding.enable_contextual_enrichment = True
        s_ctx = await pipe.aingest(raw_dir=raw, reset=False, skip_vision=True)
        assert s_ctx["indexed_documents"] == 2
        assert s_ctx["skipped_unchanged_documents"] == 0

        # 5. Async tombstone pruning removes deleted files cleanly
        aapl_path.unlink()
        s_prune = await pipe.aingest(raw_dir=raw, reset=False, skip_vision=True)
        assert s_prune["pruned_stale_documents"] == 1
        assert s_prune["skipped_unchanged_documents"] == 1
        assert "aapl_q4" not in pipe.parent_store.get_doc_hashes()
        assert "aapl_q4" not in pipe.bm25.doc_token_stats
    finally:
        await pipe.aclose()


def test_failed_staged_alias_rebuild_preserves_live_bm25_and_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "msft_q4.md").write_text(
        "# Microsoft FY26 Q4\n\nMicrosoft Cloud revenue reached $59.3 billion, up 27% YoY.",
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
                "mode": "sync",
                "cache_path": str(tmp_path / "emb.db"),
            },
            "llm": {"provider": "mock"},
            "reranker": {"provider": "lexical"},
            "vector_store": {
                "storage_path": str(tmp_path / "qdrant"),
                "collection_name": "staged_live",
                "use_collection_aliases": True,
            },
        }
    )

    pipe = EnterpriseRAGPipeline(cfg)
    try:
        s1 = pipe.ingest(raw_dir=raw, reset=True, skip_vision=True)
        assert s1["indexed_documents"] == 1
        live_bm25 = pipe.bm25
        live_stats = dict(live_bm25.doc_token_stats)
        assert isinstance(pipe.vector_store, QdrantHybridStore)
        live_backing = pipe.vector_store._resolve_alias_target("staged_live")
        assert live_backing is not None

        # Add a second file and simulate a failure during staged promotion
        (raw / "aapl_q4.md").write_text(
            "# Apple FY25 Q4\n\nApple Services margin expanded.",
            encoding="utf-8",
        )

        def _boom(_staging_name: str, **_kwargs: Any) -> str | None:
            raise RuntimeError("Simulated alias promotion failure")

        monkeypatch.setattr(pipe.vector_store, "promote_staged_collection", _boom)

        with pytest.raises(RuntimeError, match="Simulated alias promotion failure"):
            pipe.ingest(raw_dir=raw, reset=True, skip_vision=True)

        # In-memory BM25, vector_store.bm25, live alias, and ParentStore remain untouched!
        assert pipe.bm25 is live_bm25
        assert pipe.vector_store.bm25 is live_bm25
        assert pipe.bm25.doc_token_stats == live_stats
        assert pipe.vector_store._resolve_alias_target("staged_live") == live_backing
        assert set(pipe.parent_store.get_doc_hashes().keys()) == {"msft_q4"}
        hits, _ = pipe.retrieve("Microsoft Cloud 59.3", mode="sparse", top_k=2)
        assert [h.doc_id for h in hits] == ["msft_q4"]
    finally:
        pipe.close()


def _make_hit(
    cid: str,
    pid: str,
    did: str,
    score: float,
    *,
    stage_scores: dict[str, float] | None = None,
    fusion_source: str | None = None,
) -> dict[str, Any]:
    hit: dict[str, Any] = {
        "child_id": cid,
        "parent_id": pid,
        "doc_id": did,
        "child_text": f"text for {cid}",
        "score": score,
        "metadata": DocumentMetadata(doc_id=did, title=did, source_path=f"{did}.md"),
    }
    if stage_scores is not None:
        hit["stage_scores"] = dict(stage_scores)
    if fusion_source is not None:
        hit["fusion_source"] = fusion_source
    return hit


def test_three_way_fusion_preserves_consensus_margin_and_single_best_child_boost() -> None:
    # 1. Client-side 3-way fusion preserves strong dense+sparse consensus margin without double-RRF
    dense_hits = [
        _make_hit("c_a", "p_a", "doc_a", 0.95),
        _make_hit("c_b", "p_b", "doc_b", 0.90),
        _make_hit("c_c", "p_c", "doc_c", 0.85),
    ]
    # Sparse: doc_a #1, filler ranks #2..#94, doc_b #95
    sparse_hits = (
        [_make_hit("c_a", "p_a", "doc_a", 9.0)]
        + [
            _make_hit(f"c_fill_{i}", f"p_fill_{i}", f"doc_fill_{i}", 8.0 - i * 0.01)
            for i in range(2, 95)
        ]
        + [_make_hit("c_b", "p_b", "doc_b", 1.0)]
    )
    graph_hits = [
        _make_hit("graph::p_c", "p_c", "doc_c", 4.0),
        _make_hit("graph::p_bridge", "p_bridge", "doc_bridge", 2.0),
    ]

    fused = fuse_three_way(
        dense_hits,
        sparse_hits,
        graph_hits,
        rrf_k=60,
        dense_weight=1.0,
        sparse_weight=1.0,
        graph_weight=0.6,
        fusion_mode="rrf",
        top_n=10,
    )
    by_cid = {h["child_id"]: h for h in fused}
    assert fused[0]["child_id"] == "c_a"
    assert fused[1]["child_id"] == "c_c"
    assert fused[2]["child_id"] == "c_b"
    assert by_cid["c_a"]["score"] == pytest.approx(2.0 / 61.0, abs=1e-5)
    assert by_cid["c_b"]["score"] == pytest.approx(1.0 / 62.0 + 1.0 / 155.0, abs=1e-5)
    assert by_cid["c_c"]["score"] == pytest.approx(1.0 / 63.0 + 0.6 / 61.0, abs=1e-5)
    # Consensus margin is ~0.0102 (>40%), not double-RRF compressed 1/61 - 1/62 (~0.00026)
    assert (by_cid["c_a"]["score"] - by_cid["c_b"]["score"]) > 0.009
    assert by_cid["c_c"]["stage_scores"]["graph_rank"] == 1.0
    assert by_cid["c_c"]["stage_scores"]["graph_contrib"] == pytest.approx(0.6 / 61.0, abs=1e-5)
    assert by_cid["c_c"]["stage_scores"]["fused_score"] == by_cid["c_c"]["score"]

    # 2. Native Qdrant RRF preserves exact consensus margin via alpha ceiling alignment
    native_hybrid = [
        _make_hit(
            "c_a",
            "p_a",
            "doc_a",
            2.0 / 60.0,
            stage_scores={"native_hybrid_score": 2.0 / 60.0},
            fusion_source="native_rrf",
        ),
        _make_hit(
            "c_b",
            "p_b",
            "doc_b",
            1.0 / 61.0 + 1.0 / 154.0,
            stage_scores={"native_hybrid_score": 1.0 / 61.0 + 1.0 / 154.0},
            fusion_source="native_rrf",
        ),
    ]
    native_fused = fuse_hybrid_and_graph(
        native_hybrid,
        [_make_hit("graph::p_bridge", "p_bridge", "doc_bridge", 3.0)],
        rrf_k=60,
        dense_weight=1.0,
        sparse_weight=1.0,
        graph_weight=0.6,
        fusion_mode="rrf",
    )
    assert native_fused[0]["child_id"] == "c_a"
    assert native_fused[0]["score"] == pytest.approx(2.0 / 61.0, abs=1e-5)
    assert (native_fused[0]["score"] - native_fused[1]["score"]) > 0.009

    # 3. Single-best-child parent boost prevents sibling crowding of other parents
    sibling_hybrid = [
        _make_hit("p1_c1", "p1", "d1", 0.025, stage_scores={"rrf_score": 0.025}),
        _make_hit("p2_c1", "p2", "d2", 0.022, stage_scores={"rrf_score": 0.022}),
        _make_hit("p1_c2", "p1", "d1", 0.020, stage_scores={"rrf_score": 0.020}),
    ]
    sib_fused = fuse_hybrid_and_graph(
        sibling_hybrid,
        [_make_hit("graph::p1", "p1", "d1", 5.0)],
        rrf_k=60,
        graph_weight=0.6,
    )
    assert [h["child_id"] for h in sib_fused] == ["p1_c1", "p2_c1", "p1_c2"]
    assert "graph_rank" in sib_fused[0]["stage_scores"]
    assert "graph_rank" not in sib_fused[2]["stage_scores"]
    assert sib_fused[2]["score"] == pytest.approx(0.020, abs=1e-6)

    # 4. Empty-sparse dense_fallback converts cosine scores to RRF scale so graph isn't drowned out
    fallback_hybrid = [
        _make_hit(
            "c_fb1",
            "p_fb1",
            "d_fb1",
            0.95,
            stage_scores={"native_hybrid_score": 0.95},
            fusion_source="dense_fallback",
        ),
        _make_hit(
            "c_fb2",
            "p_fb2",
            "d_fb2",
            0.85,
            stage_scores={"native_hybrid_score": 0.85},
            fusion_source="dense_fallback",
        ),
    ]
    fb_fused = fuse_hybrid_and_graph(
        fallback_hybrid,
        [_make_hit("graph::p_fb2", "p_fb2", "d_fb2", 4.0)],
        rrf_k=60,
        dense_weight=1.0,
        sparse_weight=1.0,
        graph_weight=0.6,
        fusion_mode="rrf",
    )
    # Graph #1 promotes c_fb2 ahead of c_fb1 instead of losing to raw cosine 0.95!
    assert fb_fused[0]["child_id"] == "c_fb2"
    assert fb_fused[0]["score"] == pytest.approx(1.0 / 62.0 + 0.6 / 61.0, abs=1e-5)
    assert fb_fused[1]["score"] == pytest.approx(1.0 / 61.0, abs=1e-5)

    # 5. DBSF 3-way fusion normalizes dense, sparse, and graph channels via 3-sigma DBSF
    dbsf_hybrid = distribution_based_score_fusion(
        [("dense", dense_hits), ("sparse", sparse_hits[:3])],
        top_n=10,
        weights=[1.0, 1.0],
    )
    assert dbsf_hybrid[0]["child_id"] == "c_a"
    assert "dbsf_score" in dbsf_hybrid[0]["stage_scores"]
    dbsf_fused = fuse_hybrid_and_graph(
        dbsf_hybrid,
        graph_hits,
        dense_weight=1.0,
        sparse_weight=1.0,
        graph_weight=0.6,
        fusion_mode="dbsf",
    )
    assert dbsf_fused[0]["child_id"] == "c_a"
    assert "dbsf_score" in dbsf_fused[0]["stage_scores"]
    assert "fused_score" in dbsf_fused[0]["stage_scores"]


def test_bm25_asymmetric_query_stem_weighting_and_union_encoding(tmp_path: Path) -> None:
    typed = tokenize_for_bm25_typed("CET1 operating revenues")
    assert ("cet1", False) in typed
    assert ("operating", False) in typed
    assert ("operat", True) in typed
    assert ("revenues", False) in typed
    assert ("revenue", True) in typed

    enc = BM25SparseEncoder(k1=1.5, b=0.75, query_stem_weight=0.35)
    q_vec = enc.encode_query("CET1 operating revenues")
    assert q_vec[hash_term("cet1")] == pytest.approx(1.0)
    assert q_vec[hash_term("operating")] == pytest.approx(1.0)
    assert q_vec[hash_term("operat")] == pytest.approx(0.35)
    assert q_vec[hash_term("revenues")] == pytest.approx(1.0)
    assert q_vec[hash_term("revenue")] == pytest.approx(0.35)

    # Surface + stem collision ("revenue revenues") keeps full surface weight without double-counting
    overlap_vec = enc.encode_query("revenue revenues")
    assert overlap_vec[hash_term("revenue")] == pytest.approx(1.0)
    assert overlap_vec[hash_term("revenues")] == pytest.approx(1.0)

    # stem_weight=0.0 disables stem-only query expansions cleanly
    no_stem_vec = enc.encode_query("CET1 operating", stem_weight=0.0)
    assert hash_term("operating") in no_stem_vec
    assert hash_term("operat") not in no_stem_vec

    # encode_document is unaffected by query_stem_weight
    enc_full = BM25SparseEncoder(k1=1.5, b=0.75, query_stem_weight=1.0)
    assert enc.encode_document("CET1 operating revenues") == enc_full.encode_document(
        "CET1 operating revenues"
    )

    # Persistence round-trips query_stem_weight; v2 dict without key defaults to 0.55
    enc_custom = BM25SparseEncoder(k1=1.5, b=0.75, query_stem_weight=0.2)
    save_path = tmp_path / "bm25_stem.json"
    enc_custom.save(save_path)
    loaded = BM25SparseEncoder.load(save_path)
    assert loaded.query_stem_weight == pytest.approx(0.2)
    legacy_v2 = enc_custom.to_dict()
    legacy_v2.pop("query_stem_weight")
    assert BM25SparseEncoder.from_dict(legacy_v2).query_stem_weight == pytest.approx(0.55)

    # Elementwise-max union preserves raw codes and surface weights without double-counting
    union_vec = enc.encode_query_texts(["Microsoft FY26 revenues", "MSFT FY26 revenue CA-G-5"])
    assert union_vec[hash_term("fy26")] == pytest.approx(1.0)
    assert union_vec[hash_term("revenue")] == pytest.approx(1.0)
    assert union_vec[hash_term("ca-g-5")] == pytest.approx(1.0)

    # End-to-end Qdrant Modifier.IDF check: inflected word no longer gets 2x weight over CET1
    embedder = DeterministicMockEmbeddings(dimensions=16)
    bm25_low = BM25SparseEncoder(k1=1.5, b=0.75, query_stem_weight=0.35)
    bm25_eq = BM25SparseEncoder(k1=1.5, b=0.75, query_stem_weight=1.0)
    texts = ["cet1 alpha beta theta", "operating gamma delta", "neutral epsilon zeta eta"]
    bm25_low.fit(texts)
    bm25_eq.fit(texts)
    store = QdrantHybridStore(
        VectorStoreConfig(collection_name="stem_ratio", storage_path=str(tmp_path / "q_stem")),
        vector_dim=16,
        bm25_encoder=bm25_low,
        storage_path=tmp_path / "q_stem",
    )
    try:
        chunks = [
            ChildChunk(
                child_id=f"c_{i}",
                parent_id=f"p_{i}",
                doc_id=f"d_{i}",
                text=texts[i],
                dense_vector=embedder.embed_query(texts[i]),
                sparse_vector=bm25_low.encode_document(texts[i]),
                metadata=DocumentMetadata(doc_id=f"d_{i}", title=f"D{i}", source_path=f"d{i}.md"),
            )
            for i in range(len(texts))
        ]
        store.upsert_chunks(chunks)

        hits_low = {h["doc_id"]: h["score"] for h in store.search_sparse("CET1 operating", top_k=5)}
        store.bm25 = bm25_eq
        hits_eq = {h["doc_id"]: h["score"] for h in store.search_sparse("CET1 operating", top_k=5)}
        ratio_low = hits_low["d_1"] / hits_low["d_0"]
        ratio_eq = hits_eq["d_1"] / hits_eq["d_0"]
        assert ratio_eq == pytest.approx(2.0, rel=0.05)
        assert ratio_low == pytest.approx(1.35, rel=0.05)
    finally:
        store.close()


def test_query_optimizer_single_call_combined_and_mock_behavior() -> None:
    class _SpyStructuredLLM:
        def __init__(
            self,
            *,
            rewritten: str,
            sub_queries: list[str],
            hyde: str | None = None,
            fail: bool = False,
        ) -> None:
            self.rewritten = rewritten
            self.sub_queries = sub_queries
            self.hyde = hyde
            self.fail = fail
            self.calls = 0

        def with_structured_output(self, schema: type[Any]) -> RunnableLambda[Any, Any]:
            def _invoke(_prompt_val: Any) -> Any:
                self.calls += 1
                if self.fail:
                    raise RuntimeError("Simulated structured LLM timeout")
                return schema(
                    rewritten_query=self.rewritten,
                    sub_queries=self.sub_queries,
                    hyde_passage=self.hyde,
                )

            return RunnableLambda(_invoke)

    # 1. enable_rewriting + enable_multi_query -> exactly 1 structured LLM call + dedup
    spy = _SpyStructuredLLM(
        rewritten="Microsoft FY26 Q4 Cloud revenue",
        sub_queries=[
            "microsoft fy26 q4 cloud revenue",  # duplicate of rewritten -> deduped
            "Microsoft Intelligent Cloud segment revenue FY26 Q4",
            "Microsoft Azure growth rate Q4 2026",
            "Microsoft Intelligent Cloud segment revenue FY26 Q4",  # duplicate -> deduped
            "Extra query beyond cap",
        ],
        hyde="Should be ignored when enable_hyde=False",
    )
    opt = QueryOptimizer(
        QueryOptimizerConfig(
            enable_rewriting=True,
            multi_query_mode="always",
            enable_hyde=False,
            multi_query_count=2,
        ),
        llm=spy,  # type: ignore[arg-type]
        is_mock=False,
    )
    rew, subs, hyde = opt.optimize("MSFT last quarter cloud revenue")
    assert spy.calls == 1
    assert rew == "Microsoft FY26 Q4 Cloud revenue"
    assert subs == [
        "Microsoft FY26 Q4 Cloud revenue",
        "Microsoft Intelligent Cloud segment revenue FY26 Q4",
        "Microsoft Azure growth rate Q4 2026",
    ]
    assert hyde is None

    # 2. All 3 enabled (rewrite + multi_query + hyde) -> still exactly 1 call!
    spy_all = _SpyStructuredLLM(
        rewritten="HKMA CA-G-5 Pillar 2 capital buffer 2025",
        sub_queries=["HKMA supervisory review process CET1 add-on"],
        hyde="Under HKMA SPM CA-G-5, authorized institutions maintain Pillar 2 CET1 buffers.",
    )
    opt_all = QueryOptimizer(
        QueryOptimizerConfig(enable_rewriting=True, multi_query_mode="always", enable_hyde=True),
        llm=spy_all,  # type: ignore[arg-type]
        is_mock=False,
    )
    rew2, subs2, hyde2 = opt_all.optimize("HKMA CA-G-5 last year")
    assert spy_all.calls == 1
    assert rew2 == "HKMA CA-G-5 Pillar 2 capital buffer 2025"
    assert len(subs2) == 2
    assert hyde2 is not None
    assert "CA-G-5" in hyde2

    # 3. Error fallback returns original query cleanly without raising
    spy_err = _SpyStructuredLLM(rewritten="", sub_queries=[], fail=True)
    opt_err = QueryOptimizer(
        QueryOptimizerConfig(enable_rewriting=True, multi_query_mode="always"),
        llm=spy_err,  # type: ignore[arg-type]
        is_mock=False,
    )
    assert opt_err.optimize("CET1 ratio") == ("CET1 ratio", ["CET1 ratio"], None)
    assert spy_err.calls == 1

    # 4. Mock mode makes 0 LLM calls
    spy_mock = _SpyStructuredLLM(rewritten="ignored", sub_queries=["ignored"])
    opt_mock = QueryOptimizer(
        QueryOptimizerConfig(enable_rewriting=True, multi_query_mode="always", enable_hyde=True),
        llm=spy_mock,  # type: ignore[arg-type]
        is_mock=True,
    )
    assert opt_mock.optimize("CET1 ratio") == ("CET1 ratio", ["CET1 ratio"], None)
    assert spy_mock.calls == 0


@pytest.mark.asyncio
async def test_raw_lexical_query_preservation_and_search_multi_dedup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "hkma_cag5.md").write_text(
        "# HKMA Module CA-G-5\n\nRegulatory code CA-G-5 governs supervisory add-ons.",
        encoding="utf-8",
    )
    (raw / "generic_capital.md").write_text(
        "# Capital Note\n\nHong Kong capital adequacy guidelines overview.",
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
                "ingest_lock_path": str(tmp_path / "processed" / ".ingest.lock"),
            },
            "preprocessing": {
                "enable_vision_descriptions": False,
                "qa_sample_path": str(tmp_path / "processed" / "qa.jsonl"),
                "vision_cache_path": str(tmp_path / "vision.db"),
            },
            "embedding": {
                "provider": "mock",
                "mode": "sync",
                "cache_path": str(tmp_path / "emb.db"),
            },
            "llm": {"provider": "mock"},
            "reranker": {"provider": "lexical"},
            "query_optimizer": {"enable_rewriting": True, "preserve_raw_query": True},
            "vector_store": {
                "storage_path": str(tmp_path / "qdrant"),
                "collection_name": "raw_preserve_test",
                "use_native_hybrid": True,
            },
        }
    )

    pipe = EnterpriseRAGPipeline(cfg)
    try:
        pipe.ingest(raw_dir=raw, reset=True, skip_vision=True)

        # Wrap embedder with a spy to count dense query embedding calls
        spy = _SpyEmbeddings(dimensions=cfg.embedding.active_dimensions)
        pipe.embedder.embeddings = spy

        # Simulate an LLM rewrite that dropped exact filing code "CA-G-5"
        def _lossy_rewrite(_q: str, chat_history: str = "") -> tuple[str, list[str], str | None]:
            rew = "Hong Kong capital adequacy guidelines"
            return rew, [rew], None

        monkeypatch.setattr(pipe.query_optimizer, "optimize", _lossy_rewrite)

        # With preserve_raw_query=True: sparse & native/client hybrid rescue CA-G-5 with 1 dense embed
        hits_sparse, _ = pipe.retrieve("CA-G-5", mode="sparse", top_k=2)
        assert "hkma_cag5" in [h.doc_id for h in hits_sparse]

        spy.query_calls.clear()
        spy.doc_batch_calls.clear()
        hits_native, _ = pipe.retrieve("CA-G-5", mode="hybrid", top_k=2, record_stage_traces=False)
        assert "hkma_cag5" in [h.doc_id for h in hits_native]
        assert len(spy.query_calls) == 1
        assert len(spy.doc_batch_calls) == 0

        hits_client, _ = await pipe.aretrieve(
            "CA-G-5", mode="hybrid", top_k=2, record_stage_traces=True
        )
        assert "hkma_cag5" in [h.doc_id for h in hits_client]

        # With preserve_raw_query=False: lossy rewrite completely misses CA-G-5 in sparse search
        pipe.config.query_optimizer.preserve_raw_query = False
        hits_no_preserve, _ = pipe.retrieve("CA-G-5", mode="sparse", top_k=2)
        assert [h.doc_id for h in hits_no_preserve] == ["generic_capital"]

        # search_multi deduplicates equivalent sub-queries -> embeds only unique dense texts
        spy.doc_batch_calls.clear()
        spy.async_doc_batch_calls.clear()
        multi_hits, multi_trace = pipe.searcher.search_multi(
            queries=["CA-G-5 review", "  ca-g-5   review ", "capital adequacy framework"],
            mode="hybrid",
        )
        assert len(multi_hits) >= 1
        assert len(multi_trace.sub_queries) == 2
        assert len(spy.doc_batch_calls) == 1
        assert len(spy.doc_batch_calls[0]) == 2
    finally:
        await pipe.aclose()
