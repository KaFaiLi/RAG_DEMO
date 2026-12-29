"""Offline unit & integration tests for P1 & P2 indexing upgrades."""

from __future__ import annotations

import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from qdrant_client import models
from qdrant_client.http.exceptions import UnexpectedResponse
from src.cache import EmbeddingCache
from src.config import AppConfig, VectorStoreConfig, load_config
from src.embedding.embedder import CachedBatchEmbedder
from src.indexing.bm25 import BM25SparseEncoder, tokenize_for_bm25
from src.indexing.entity_registry import CompanyEntityRegistry
from src.indexing.ingest_lock import IngestionLock, IngestionLockError
from src.indexing.parent_store import ParentStore
from src.indexing.protocol import ParentStoreProtocol
from src.indexing.vector_store import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME, QdrantHybridStore
from src.llm_factory import DeterministicMockEmbeddings
from src.pipeline import EnterpriseRAGPipeline
from src.preprocessing import router as preprocessing_router
from src.preprocessing.metadata_extractor import enrich_metadata
from src.retrieval.hybrid_search import HybridSearcher
from src.schemas import (
    ChildChunk,
    DocumentMetadata,
    ParentChunk,
    RawDocument,
    RetrievalFilter,
)


def _mock_pipeline_config(
    tmp_path: Path,
    raw_dir: Path,
    *,
    extra_overrides: dict[str, Any] | None = None,
) -> AppConfig:
    overrides: dict[str, Any] = {
        "project": {
            "raw_data_dir": str(raw_dir),
            "processed_dir": str(tmp_path / "processed"),
            "images_dir": str(tmp_path / "processed" / "images"),
            "parent_store_path": str(tmp_path / "parents.db"),
            "bm25_stats_path": str(tmp_path / "processed" / "bm25.json"),
            "parsed_docs_path": str(tmp_path / "processed" / "parsed.jsonl"),
            "dedup_report_path": str(tmp_path / "processed" / "dedup.json"),
            "embedding_batch_state_path": str(tmp_path / "processed" / "batch_state.json"),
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
        "vector_store": {
            "storage_path": str(tmp_path / "qdrant"),
            "collection_name": "p1_p2_test",
        },
    }
    if extra_overrides:
        for k, v in extra_overrides.items():
            if isinstance(v, dict) and isinstance(overrides.get(k), dict):
                overrides[k] = {**overrides[k], **v}
            else:
                overrides[k] = v
    return load_config(overrides=overrides)


def test_pre_parse_delta_skip_avoids_reparsing_and_protects_failed_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    msft = raw / "msft_q4.md"
    aapl = raw / "aapl_q4.md"
    msft.write_text(
        "# Microsoft FY26 Q4\n\nMicrosoft Cloud revenue reached $59.3B.", encoding="utf-8"
    )
    aapl.write_text(
        "# Apple FY25 Q4\n\nApple Services gross margin expanded strongly.", encoding="utf-8"
    )

    cfg = _mock_pipeline_config(tmp_path, raw)
    pipe = EnterpriseRAGPipeline(cfg)
    try:
        s1 = pipe.ingest(raw_dir=raw, reset=True, skip_vision=True)
        assert s1["parsed_documents"] == 2
        assert s1["skipped_pre_parse_files"] == 0
        assert s1["index_health"]["healthy"] is True

        parse_calls: list[str] = []
        orig_parse_single = preprocessing_router.parse_single_file

        def _counting_parse(path: Path, *args: Any, **kwargs: Any) -> list[RawDocument]:
            parse_calls.append(path.name)
            return orig_parse_single(path, *args, **kwargs)

        monkeypatch.setattr(preprocessing_router, "parse_single_file", _counting_parse)

        # 1. Zero-change incremental run skips parsing completely (0 parse_single_file calls)
        s2 = pipe.ingest(raw_dir=raw, reset=False, skip_vision=True)
        assert s2["skipped_pre_parse_files"] == 2
        assert s2["skipped_unchanged_documents"] == 2
        assert s2["parsed_documents"] == 0
        assert parse_calls == []

        # 2. Editing 1 file parses ONLY that 1 file
        msft.write_text(
            "# Microsoft FY26 Q4\n\nMicrosoft Azure AI Foundry revenue accelerated to $71.4B.",
            encoding="utf-8",
        )
        s3 = pipe.ingest(raw_dir=raw, reset=False, skip_vision=True)
        assert s3["skipped_pre_parse_files"] == 1
        assert s3["indexed_documents"] == 1
        assert parse_calls == ["msft_q4.md"]

        # 3. Changing bm25_k1 invalidates pipeline_sig AND propagates new k1 to live BM25
        parse_calls.clear()
        pipe.config.vector_store.bm25_k1 = 1.8
        s4 = pipe.ingest(raw_dir=raw, reset=False, skip_vision=True)
        assert s4["skipped_pre_parse_files"] == 0
        assert s4["indexed_documents"] == 2
        assert pipe.bm25.k1 == pytest.approx(1.8)
        assert sorted(parse_calls) == ["aapl_q4.md", "msft_q4.md"]

        # 4. Transient parse failure on an edited file must NOT tombstone the live indexed doc
        aapl.write_text("# Apple FY25 Q4\n\nUpdated Services note.", encoding="utf-8")

        def _failing_aapl(path: Path, *args: Any, **kwargs: Any) -> list[RawDocument]:
            if path.name == "aapl_q4.md":
                raise OSError("Simulated transient file lock")
            return orig_parse_single(path, *args, **kwargs)

        monkeypatch.setattr(preprocessing_router, "parse_single_file", _failing_aapl)
        s5 = pipe.ingest(raw_dir=raw, reset=False, skip_vision=True)
        assert s5["failed_files"] == 1
        assert s5["pruned_stale_documents"] == 0
        assert "aapl_q4" in pipe.parent_store.get_doc_hashes()
        hits, _ = pipe.retrieve("Apple Services gross margin", mode="sparse", top_k=3)
        assert any(h.doc_id == "aapl_q4" for h in hits)
    finally:
        pipe.close()


def test_qdrant_remote_retries_drift_validation_bulk_load_and_orphan_gc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = DeterministicMockEmbeddings(dimensions=32)
    bm25 = BM25SparseEncoder()
    cfg = VectorStoreConfig(
        collection_name="hardened_col",
        storage_path=str(tmp_path / "qdrant"),
        max_retries=2,
        retry_base_seconds=0.0,
        retry_max_seconds=0.0,
        bulk_defer_indexing=True,
    )
    store = QdrantHybridStore(
        cfg, vector_dim=32, bm25_encoder=bm25, storage_path=tmp_path / "qdrant"
    )
    try:
        store.ensure_collection(recreate=True)

        # 1. Transient retry backoff works on remote mode and tracks retry_count
        store.config.url = "http://localhost:6333"
        try:
            attempts = {"n": 0}

            def _flaky_op() -> str:
                attempts["n"] += 1
                if attempts["n"] == 1:
                    raise ConnectionError("transient network reset")
                if attempts["n"] == 2:
                    raise UnexpectedResponse(
                        status_code=503,
                        reason_phrase="Service Unavailable",
                        content=b"busy",
                        headers=httpx.Headers(),
                    )
                return "ok"

            assert store._run_with_retry("test_op", _flaky_op) == "ok"
            assert store.retry_count == 2

            # Non-transient error fails immediately without incrementing retry_count
            with pytest.raises(ValueError, match="bad payload"):
                store._run_with_retry(
                    "bad_op", lambda: (_ for _ in ()).throw(ValueError("bad payload"))
                )
            assert store.retry_count == 2

            # 2. begin_bulk_load / end_bulk_load toggle indexing_threshold on remote Qdrant
            update_calls: list[int | None] = []

            def _stub_update(
                collection_name: str, optimizers_config: Any = None, **_kw: Any
            ) -> bool:
                assert collection_name == "hardened_col"
                update_calls.append(optimizers_config.indexing_threshold)
                return True

            monkeypatch.setattr(store.client, "update_collection", _stub_update)
            store.begin_bulk_load()
            store.end_bulk_load()
            assert update_calls == [0, 20_000]

            # 3. Remote payload index schema includes is_tenant=True on tenant_id and repairs missing
            created_indexes: list[tuple[str, Any]] = []

            def _stub_create_idx(
                collection_name: str, field_name: str, field_schema: Any, **_kw: Any
            ) -> None:
                assert collection_name == "hardened_col"
                created_indexes.append((field_name, field_schema))

            monkeypatch.setattr(store.client, "create_payload_index", _stub_create_idx)
            repaired = store._create_remote_payload_indexes(
                "hardened_col", existing_fields={"doc_id", "parent_id"}
            )
            assert "doc_id" not in repaired
            assert "tenant_id" in repaired
            assert "acl_groups" in repaired
            assert "sensitivity_norm" in repaired
            tenant_schema = dict(created_indexes)["tenant_id"]
            assert isinstance(tenant_schema, models.KeywordIndexParams)
            assert tenant_schema.is_tenant is True
        finally:
            store.config.url = None

        # 4. Collection drift validation catches distance mismatch & missing Modifier.IDF
        store.config.distance = "dot"
        with pytest.raises(ValueError, match="uses distance"):
            store.ensure_collection(recreate=False)
        store.config.distance = "cosine"

        fake_info = SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors={
                        DENSE_VECTOR_NAME: SimpleNamespace(size=32, distance=models.Distance.COSINE)
                    },
                    sparse_vectors={
                        SPARSE_VECTOR_NAME: SimpleNamespace(modifier=models.Modifier.NONE)
                    },
                ),
                quantization_config=None,
            ),
            payload_schema={},
        )
        orig_get_col = store.client.get_collection
        monkeypatch.setattr(store.client, "get_collection", lambda _name: fake_info)
        with pytest.raises(ValueError, match=r"Modifier\.IDF"):
            store.ensure_collection(recreate=False)
        monkeypatch.setattr(store.client, "get_collection", orig_get_col)

        # 5. Orphaned staging collections are detected and cleaned up without touching live alias
        staging_live = store.begin_staged_collection()
        chunk = ChildChunk(
            child_id="c1",
            parent_id="p1",
            doc_id="d1",
            text="Enterprise cloud margin",
            dense_vector=embedder.embed_query("Enterprise cloud margin"),
            metadata=DocumentMetadata(doc_id="d1", title="D1", source_path="d1.md"),
        )
        store.upsert_chunks(
            [chunk],
            collection_name_override=staging_live,
            skip_delete_existing=True,
        )
        store.promote_staged_collection(staging_live)

        orphan_1 = store.begin_staged_collection()
        orphan_2 = store.begin_staged_collection()
        assert store.list_orphaned_staging_collections() == sorted([orphan_1, orphan_2])
        removed = store.cleanup_orphaned_staging_collections()
        assert removed == sorted([orphan_1, orphan_2])
        assert store.list_orphaned_staging_collections() == []
        assert store.count() == 1
    finally:
        store.close()


@pytest.mark.asyncio
async def test_streaming_ingestion_sync_async_and_staged_alias(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    for idx in range(5):
        (raw / f"company_{idx}_report.md").write_text(
            f"# Company {idx} Annual Filing\n\n"
            f"Operating income for division {idx} reached ${(idx + 1) * 12}.5B in FY26 Q4.",
            encoding="utf-8",
        )

    cfg = _mock_pipeline_config(
        tmp_path,
        raw,
        extra_overrides={
            "project": {"ingest_doc_batch_size": 2},
            "vector_store": {"use_collection_aliases": True},
        },
    )
    pipe = EnterpriseRAGPipeline(cfg)
    try:
        # Sync streaming across 3 batches (2 + 2 + 1) with staged alias promotion
        s_sync = pipe.ingest(raw_dir=raw, reset=True, skip_vision=True, embedding_mode="sync")
        assert s_sync["indexed_documents"] == 5
        assert s_sync["streaming_batches"] == 3
        assert s_sync["index_health"]["healthy"] is True
        assert pipe.reconcile_index().healthy is True

        # Async streaming across 3 batches with staged alias promotion
        s_async = await pipe.aingest(
            raw_dir=raw, reset=True, skip_vision=True, embedding_mode="async"
        )
        assert s_async["indexed_documents"] == 5
        assert s_async["streaming_batches"] == 3
        assert s_async["index_health"]["healthy"] is True
        assert pipe.vector_store.list_orphaned_staging_collections() == []
        hits, _ = await pipe.aretrieve("division 4 operating income 60.5B", mode="hybrid", top_k=2)
        assert hits[0].doc_id == "company_4_report"
    finally:
        await pipe.aclose()


def test_parent_store_concurrent_wal_reads_kv_and_maintenance(tmp_path: Path) -> None:
    pstore = ParentStore(tmp_path / "concurrent_parents.db")
    assert isinstance(pstore, ParentStoreProtocol)
    try:
        docs = [
            RawDocument(
                doc_id=f"msft_{i}",
                content=f"Microsoft report {i}",
                metadata=DocumentMetadata(
                    doc_id=f"msft_{i}",
                    title=f"Microsoft Filing Token{i}",
                    source_path=f"msft_{i}.md",
                    company="Microsoft",
                    doc_type="10k_financials",
                    doc_hash=f"h_{i}",
                ),
            )
            for i in range(6)
        ]
        parents = [
            ParentChunk(
                parent_id=f"p_{i}",
                doc_id=f"msft_{i}",
                parent_index=0,
                text=f"Parent body {i}",
                token_count=10,
                metadata=docs[i].metadata,
            )
            for i in range(6)
        ]
        pstore.upsert_documents(docs, chunk_counts={d.doc_id: 2 for d in docs})
        pstore.upsert_parents(parents)
        pstore.set_kv("bm25_stats", {"version": 2, "k1": 1.5, "b": 0.75})

        # Concurrent multi-threaded reads via thread-local WAL connections
        def _reader(idx: int) -> tuple[int, int, int]:
            got = pstore.get_parents([f"p_{idx}"])
            fts = pstore.search_documents_fts(f"Token{idx}")
            # Alias-aware list_documents("msft") matches "Microsoft"
            by_alias = pstore.list_documents(company="msft")
            return len(got), len(fts), len(by_alias)

        with ThreadPoolExecutor(max_workers=6) as pool:
            results = list(pool.map(_reader, range(6)))
        assert all(r == (1, 1, 6) for r in results)
        assert pstore.get_kv("bm25_stats") == {"version": 2, "k1": 1.5, "b": 0.75}
        assert pstore.get_stats() == {
            "documents": 6,
            "parents": 6,
            "expected_chunks": 12,
            "source_files": 0,
        }

        # Maintenance + clear(vacuum=True) succeed cleanly even after multi-threaded reads
        pstore.maintenance(vacuum=True)
        pstore.clear(vacuum=True)
        assert pstore.get_stats()["documents"] == 0
    finally:
        pstore.close()


def test_multi_tenant_acl_and_sensitivity_prefiltering(tmp_path: Path) -> None:
    embedder = DeterministicMockEmbeddings(dimensions=32)
    bm25 = BM25SparseEncoder()
    cfg = VectorStoreConfig(collection_name="tenant_acl", storage_path=str(tmp_path / "qdrant"))
    store = QdrantHybridStore(
        cfg, vector_dim=32, bm25_encoder=bm25, storage_path=tmp_path / "qdrant"
    )
    try:
        chunks = [
            ChildChunk(
                child_id="t_a_exec",
                parent_id="p_a_exec",
                doc_id="doc_a_exec",
                text="Confidential Q4 M&A valuation forecast $90.0B",
                dense_vector=embedder.embed_query("Confidential Q4 M&A valuation forecast $90.0B"),
                metadata=DocumentMetadata(
                    doc_id="doc_a_exec",
                    title="Board M&A Memo",
                    source_path="board_ma.docx",
                    tenant_id="Tenant_Alpha",
                    acl_groups=["Finance-Exec", "Board"],
                    sensitivity="Confidential",
                ),
            ),
            ChildChunk(
                child_id="t_a_pub",
                parent_id="p_a_pub",
                doc_id="doc_a_pub",
                text="Public Q4 M&A press overview $90.0B",
                dense_vector=embedder.embed_query("Public Q4 M&A press overview $90.0B"),
                metadata=DocumentMetadata(
                    doc_id="doc_a_pub",
                    title="Press Release",
                    source_path="press.docx",
                    tenant_id="Tenant_Alpha",
                    acl_groups=["All-Staff"],
                    sensitivity="Public",
                ),
            ),
            ChildChunk(
                child_id="t_b_exec",
                parent_id="p_b_exec",
                doc_id="doc_b_exec",
                text="Confidential Q4 M&A valuation forecast $90.0B for Tenant Beta",
                dense_vector=embedder.embed_query(
                    "Confidential Q4 M&A valuation forecast $90.0B for Tenant Beta"
                ),
                metadata=DocumentMetadata(
                    doc_id="doc_b_exec",
                    title="Beta Board Memo",
                    source_path="beta_ma.docx",
                    tenant_id="Tenant_Beta",
                    acl_groups=["Finance-Exec"],
                    sensitivity="Confidential",
                ),
            ),
        ]
        bm25.fit([c.text for c in chunks])
        store.upsert_chunks(chunks)

        flt = RetrievalFilter(
            tenant_id="tenant_alpha",
            acl_groups=["finance-exec"],
            sensitivities=["confidential"],
        )
        q_vec = embedder.embed_query("Confidential Q4 M&A valuation forecast $90.0B")
        for hits in (
            store.search_dense(q_vec, top_k=5, filters=flt),
            store.search_sparse("M&A valuation 90.0B", top_k=5, filters=flt),
            store.search_hybrid(q_vec, "M&A valuation 90.0B", top_k=5, filters=flt),
            store.search_grouped(q_vec, "M&A valuation 90.0B", mode="hybrid", limit=5, filters=flt),
        ):
            assert [h["doc_id"] for h in hits] == ["doc_a_exec"]

        # Unauthorized group returns zero hits
        denied = RetrievalFilter(tenant_id="tenant_alpha", acl_groups=["external-auditor"])
        assert store.search_hybrid(q_vec, "M&A valuation", top_k=5, filters=denied) == []
    finally:
        store.close()


def test_entity_registry_shared_across_metadata_qdrant_and_parent_store(tmp_path: Path) -> None:
    reg_path = tmp_path / "custom_aliases.yaml"
    reg_path.write_text(
        """
companies:
  - canonical: "Acme Financial"
    aliases: ["acme financial", "acmf", "acme"]
    match_keywords: ["acmf_", "acme financial"]
""",
        encoding="utf-8",
    )
    registry = CompanyEntityRegistry.from_yaml(reg_path)
    raw_doc = RawDocument(
        doc_id="acmf_2026_10k",
        content="# Acme Financial FY26 Annual Report\n\nRevenue reached $12.3B.",
        metadata=DocumentMetadata(
            doc_id="acmf_2026_10k",
            title="Annual Report",
            source_path="acmf_2026_10k.pdf",
            file_format="pdf",
        ),
    )
    enrich_metadata(raw_doc, entity_registry=registry)
    assert raw_doc.metadata.company == "Acme Financial"

    pstore = ParentStore(tmp_path / "p.db", entity_registry=registry)
    bm25 = BM25SparseEncoder().fit([raw_doc.content])
    embedder = DeterministicMockEmbeddings(dimensions=32)
    qstore = QdrantHybridStore(
        VectorStoreConfig(collection_name="reg_col", storage_path=str(tmp_path / "q")),
        vector_dim=32,
        bm25_encoder=bm25,
        storage_path=tmp_path / "q",
        entity_registry=registry,
    )
    try:
        pstore.upsert_documents([raw_doc])
        assert [d["doc_id"] for d in pstore.list_documents(company="acmf")] == ["acmf_2026_10k"]

        qstore.upsert_chunks(
            [
                ChildChunk(
                    child_id="c_acme",
                    parent_id="p_acme",
                    doc_id=raw_doc.doc_id,
                    text=raw_doc.content,
                    dense_vector=embedder.embed_query(raw_doc.content),
                    metadata=raw_doc.metadata,
                )
            ]
        )
        hits = qstore.search_hybrid(
            embedder.embed_query("Revenue 12.3B"),
            "Revenue 12.3B",
            top_k=3,
            filters=RetrievalFilter(companies=["acmf"]),
        )
        assert [h["doc_id"] for h in hits] == ["acmf_2026_10k"]
    finally:
        qstore.close()
        pstore.close()


def test_bm25f_extended_cjk_drift_and_parent_store_kv_recovery(tmp_path: Path) -> None:
    # Extended Traditional -> Simplified CJK financial normalization
    trad = tokenize_for_bm25("虧損償還資本適足率槓桿比率永續綠色轉型")
    simp = tokenize_for_bm25("亏损偿还资本适足率杠杆比率永续绿色转型")
    assert trad == simp

    # Incremental avg_doc_len drift ratio triggers reconciliation flag when > threshold
    enc = BM25SparseEncoder()
    enc.update_doc_stats("short_doc", ["revenue profit margin"])
    enc.record_baseline()
    assert enc.avg_doc_len_drift_ratio() == 0.0
    enc.update_doc_stats("long_doc", [" ".join(f"metric{i}" for i in range(60))])
    assert enc.avg_doc_len_drift_ratio() > 0.25

    # Deleting local bm25_stats.json recovers BM25 seamlessly from ParentStore KV on reboot
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "msft.md").write_text(
        "# Microsoft FY26\n\nAzure cloud revenue $59.3B.", encoding="utf-8"
    )
    cfg = _mock_pipeline_config(tmp_path, raw)
    pipe1 = EnterpriseRAGPipeline(cfg)
    try:
        pipe1.ingest(raw_dir=raw, reset=True, skip_vision=True)
        expected_num_docs = pipe1.bm25.num_docs
        bm25_json = cfg.resolve_path(cfg.project.bm25_stats_path)
        assert bm25_json.exists()
    finally:
        pipe1.close()

    bm25_json.unlink()
    pipe2 = EnterpriseRAGPipeline(cfg)
    try:
        assert pipe2.bm25.num_docs == expected_num_docs
        assert pipe2.reconcile_index().healthy is True
    finally:
        pipe2.close()


@pytest.mark.asyncio
async def test_grouped_search_wiring_and_reconcile_index_health(tmp_path: Path) -> None:
    embedder_raw = DeterministicMockEmbeddings(dimensions=32)
    cache = EmbeddingCache(tmp_path / "emb.db")
    embedder = CachedBatchEmbedder(
        embeddings=embedder_raw,
        cache=cache,
        model_version="mock-32",
        expected_dims=32,
    )
    texts = [
        "Microsoft Azure revenue reached $59.3B",
        "Microsoft Azure operating margin expanded",
        "Microsoft Azure AI capital expenditure",
        "Apple Services gross margin record",
    ]
    bm25 = BM25SparseEncoder().fit(texts)
    store = QdrantHybridStore(
        VectorStoreConfig(collection_name="grp_wire", storage_path=str(tmp_path / "q")),
        vector_dim=32,
        bm25_encoder=bm25,
        storage_path=tmp_path / "q",
    )
    try:
        vecs, _ = embedder.embed_texts(texts)
        chunks = [
            ChildChunk(
                child_id=f"c_{i}",
                parent_id=f"p_{i}",
                doc_id="msft" if i < 3 else "aapl",
                text=texts[i],
                dense_vector=vecs[i],
                metadata=DocumentMetadata(
                    doc_id="msft" if i < 3 else "aapl",
                    title="Doc",
                    source_path="doc.md",
                ),
            )
            for i in range(4)
        ]
        store.upsert_chunks(chunks)

        searcher = HybridSearcher(
            vector_store=store,
            embedder=embedder,
            coarse_top_k=10,
            use_grouped_search=True,
            grouped_search_group_size=1,
        )
        hits_sync, tr_sync = searcher.search_single("Azure revenue margin", mode="hybrid")
        assert "grouped_ms" in tr_sync.timings_ms
        assert len([h for h in hits_sync if h["doc_id"] == "msft"]) == 1

        hits_async, tr_async = await searcher.asearch_single("Azure revenue margin", mode="hybrid")
        assert "grouped_ms" in tr_async.timings_ms
        assert len([h for h in hits_async if h["doc_id"] == "msft"]) == 1
    finally:
        store.close()
        cache.close()

    # Verify reconcile_index catches Qdrant/ParentStore mismatch
    raw = tmp_path / "raw_recon"
    raw.mkdir()
    (raw / "doc1.md").write_text("# Doc 1\n\nFinancial liquidity buffer.", encoding="utf-8")
    cfg = _mock_pipeline_config(tmp_path / "recon", raw)
    pipe = EnterpriseRAGPipeline(cfg)
    try:
        pipe.ingest(raw_dir=raw, reset=True, skip_vision=True)
        assert pipe.reconcile_index().healthy is True

        # Delete Qdrant points directly without updating ParentStore -> reconcile flags drift
        pipe.vector_store.delete_by_doc_ids(["doc1"])
        report = pipe.reconcile_index()
        assert report.healthy is False
        assert any("qdrant_points" in issue for issue in report.issues)
    finally:
        pipe.close()


def test_p0_staged_alias_rolls_back_qdrant_when_parent_store_replace_all_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "msft_q4.md").write_text(
        "# Microsoft FY26 Q4\n\nMicrosoft Cloud revenue reached $59.3B.",
        encoding="utf-8",
    )
    cfg = _mock_pipeline_config(
        tmp_path,
        raw,
        extra_overrides={"vector_store": {"use_collection_aliases": True}},
    )
    pipe = EnterpriseRAGPipeline(cfg)
    try:
        pipe.ingest(raw_dir=raw, reset=True, skip_vision=True)
        assert isinstance(pipe.vector_store, QdrantHybridStore)
        live_backing = pipe.vector_store._resolve_alias_target("p1_p2_test")
        assert live_backing is not None

        (raw / "aapl_q4.md").write_text(
            "# Apple FY25 Q4\n\nApple Services margin expanded.",
            encoding="utf-8",
        )

        def _boom(*_args: Any, **_kwargs: Any) -> None:
            raise RuntimeError("Simulated SQLite disk full")

        monkeypatch.setattr(pipe.parent_store, "replace_all", _boom)

        with pytest.raises(RuntimeError, match="Simulated SQLite disk full"):
            pipe.ingest(raw_dir=raw, reset=True, skip_vision=True)

        # Two-phase alias rollback restored previous Qdrant backing & dropped failed staging!
        assert pipe.vector_store._resolve_alias_target("p1_p2_test") == live_backing
        assert pipe.vector_store.list_orphaned_staging_collections() == []
        assert set(pipe.parent_store.get_doc_hashes().keys()) == {"msft_q4"}
        assert set(pipe.bm25.doc_token_stats.keys()) == {"msft_q4"}
        hits, _ = pipe.retrieve("Microsoft Cloud 59.3", mode="sparse", top_k=3)
        assert [h.doc_id for h in hits] == ["msft_q4"]
        assert pipe.reconcile_index().healthy is True
    finally:
        pipe.close()


def test_p0_parent_store_replace_all_atomic_rollback_on_error(tmp_path: Path) -> None:
    pstore = ParentStore(tmp_path / "atomic_parents.db")
    try:
        doc1 = RawDocument(
            doc_id="doc1",
            content="Original content",
            metadata=DocumentMetadata(
                doc_id="doc1", title="Original Title", source_path="doc1.md", doc_hash="h1"
            ),
        )
        p1 = ParentChunk(
            parent_id="p1",
            doc_id="doc1",
            parent_index=0,
            text="Original parent text",
            token_count=5,
            metadata=doc1.metadata,
        )
        pstore.replace_all(
            [doc1],
            [p1],
            doc_hashes={"doc1": "h1"},
            chunk_counts={"doc1": 1},
            kv_items={"bm25_stats": {"version": 2, "k1": 1.5, "b": 0.75}},
        )

        # Violate FK constraint inside replace_all -> full transaction rollback preserves doc1 & p1
        bad_parent = ParentChunk(
            parent_id="p_orphan",
            doc_id="nonexistent_doc",
            parent_index=0,
            text="Orphan parent",
            token_count=3,
            metadata=DocumentMetadata(doc_id="nonexistent_doc", title="Bad", source_path="bad.md"),
        )
        with pytest.raises(sqlite3.IntegrityError):
            pstore.replace_all([doc1], [bad_parent])

        assert pstore.get_doc_hashes() == {"doc1": "h1"}
        assert set(pstore.get_parents(["p1"]).keys()) == {"p1"}
        assert pstore.search_documents_fts("Original")[0]["doc_id"] == "doc1"
        assert pstore.get_kv("bm25_stats") == {"version": 2, "k1": 1.5, "b": 0.75}
    finally:
        pstore.close()


def test_p0_qdrant_upsert_then_prune_preserves_live_docs_on_mid_batch_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedder = DeterministicMockEmbeddings(dimensions=32)
    bm25 = BM25SparseEncoder()
    store = QdrantHybridStore(
        VectorStoreConfig(collection_name="upsert_prune", storage_path=str(tmp_path / "q")),
        vector_dim=32,
        bm25_encoder=bm25,
        storage_path=tmp_path / "q",
    )

    def _mk(cid: str, doc_id: str, text: str) -> ChildChunk:
        return ChildChunk(
            child_id=cid,
            parent_id=f"p_{cid}",
            doc_id=doc_id,
            text=text,
            dense_vector=embedder.embed_query(text),
            metadata=DocumentMetadata(doc_id=doc_id, title=doc_id, source_path=f"{doc_id}.md"),
        )

    try:
        old_a = _mk("old_a", "doc_a", "Legacy alpha revenue report")
        old_b = _mk("old_b", "doc_b", "Legacy beta liquidity report")
        bm25.fit([old_a.text, old_b.text])
        store.upsert_chunks([old_a, old_b])
        assert store.count() == 2

        new_a = _mk("new_a", "doc_a", "Updated alpha AI cloud revenue")
        new_b = _mk("new_b", "doc_b", "Updated beta capital adequacy")
        orig_upsert = store.client.upsert
        calls = {"n": 0}

        def _fail_second_batch(*args: Any, **kwargs: Any) -> Any:
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("Simulated mid-batch network failure")
            return orig_upsert(*args, **kwargs)

        monkeypatch.setattr(store.client, "upsert", _fail_second_batch)
        with pytest.raises(RuntimeError, match="Simulated mid-batch network failure"):
            store.upsert_chunks([new_a, new_b], batch_size=1)

        # Because upsert happens BEFORE stale-generation prune, old_b is still live!
        beta_hits = store.search_sparse("liquidity", top_k=5)
        assert [h["child_id"] for h in beta_hits] == ["old_b"]

        # Retry succeeds and prunes obsolete old_a / old_b cleanly
        monkeypatch.setattr(store.client, "upsert", orig_upsert)
        store.upsert_chunks([new_a, new_b], batch_size=1)
        assert store.count() == 2
        assert store.search_sparse("liquidity", top_k=5) == []
        assert [h["child_id"] for h in store.search_sparse("capital adequacy", top_k=5)] == [
            "new_b"
        ]
    finally:
        store.close()


def test_p0_empty_dir_and_mass_prune_safety_guards(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    files: list[Path] = []
    for i in range(5):
        p = raw / f"filing_{i}.md"
        p.write_text(
            f"# Filing {i}\n\nUnique financial revenue figure {i * 17 + 11}.5B.", encoding="utf-8"
        )
        files.append(p)

    cfg = _mock_pipeline_config(tmp_path, raw)
    pipe = EnterpriseRAGPipeline(cfg)
    try:
        pipe.ingest(raw_dir=raw, reset=True, skip_vision=True)
        assert len(pipe.parent_store.get_doc_hashes()) == 5

        # 1. Empty / unmounted raw_dir refuses to wipe live index
        for p in files:
            p.unlink()
        with pytest.raises(RuntimeError, match="Refusing to prune all 5 indexed documents"):
            pipe.ingest(raw_dir=raw, reset=False, skip_vision=True)
        assert len(pipe.parent_store.get_doc_hashes()) == 5

        # 2. Removing 4/5 (80% > 50% max_stale_prune_ratio) refuses without allow_mass_prune=True
        files[0].write_text(
            "# Filing 0\n\nUnique financial revenue figure 11.5B.", encoding="utf-8"
        )
        with pytest.raises(RuntimeError, match="Refusing to prune 4/5 indexed documents"):
            pipe.ingest(raw_dir=raw, reset=False, skip_vision=True)
        assert len(pipe.parent_store.get_doc_hashes()) == 5

        # 3. Explicit allow_mass_prune=True proceeds and leaves a healthy 1-doc index
        summary = pipe.ingest(raw_dir=raw, reset=False, skip_vision=True, allow_mass_prune=True)
        assert summary["pruned_stale_documents"] == 4
        assert summary["index_health"]["healthy"] is True
        assert set(pipe.parent_store.get_doc_hashes().keys()) == {"filing_0"}
    finally:
        pipe.close()


def test_p0_ingestion_lock_blocks_overlapping_runs(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "doc1.md").write_text("# Doc 1\n\nRevenue $10.0B.", encoding="utf-8")
    cfg = _mock_pipeline_config(tmp_path, raw)
    lock_path = cfg.resolve_path(cfg.project.ingest_lock_path)

    pipe = EnterpriseRAGPipeline(cfg)
    try:
        with (
            IngestionLock(lock_path, timeout_seconds=0.0),
            pytest.raises(IngestionLockError, match="holds the index lock"),
        ):
            pipe.ingest(raw_dir=raw, reset=True, skip_vision=True)

        # Once released, ingestion proceeds normally
        summary = pipe.ingest(raw_dir=raw, reset=True, skip_vision=True)
        assert summary["indexed_documents"] == 1
        assert summary["index_health"]["healthy"] is True
    finally:
        pipe.close()


def test_p0_doc_id_collision_disambiguation_across_subdirs_and_extensions(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    (raw / "2025").mkdir(parents=True)
    (raw / "2026").mkdir(parents=True)
    (raw / "2025" / "report.md").write_text(
        "# Annual Report 2025\n\nFY25 consolidated revenue reached $41.2B.",
        encoding="utf-8",
    )
    (raw / "2026" / "report.md").write_text(
        "# Annual Report 2026\n\nFY26 consolidated revenue accelerated to $55.8B.",
        encoding="utf-8",
    )
    (raw / "unique_msft.md").write_text(
        "# Microsoft Cloud\n\nMicrosoft Azure backlog expanded.",
        encoding="utf-8",
    )

    cfg = _mock_pipeline_config(tmp_path, raw)
    pipe = EnterpriseRAGPipeline(cfg)
    try:
        s1 = pipe.ingest(raw_dir=raw, reset=True, skip_vision=True)
        assert s1["indexed_documents"] == 3
        assert s1["index_health"]["healthy"] is True

        doc_ids = set(pipe.parent_store.get_doc_hashes().keys())
        # Non-colliding file keeps exact make_doc_id() slug; colliding files disambiguated cleanly
        assert "unique_msft" in doc_ids
        report_ids = [d for d in doc_ids if d.startswith("report__")]
        assert len(report_ids) == 2
        assert len(set(report_ids)) == 2

        # Pre-parse delta skip works seamlessly for disambiguated files on subsequent runs
        s2 = pipe.ingest(raw_dir=raw, reset=False, skip_vision=True)
        assert s2["skipped_pre_parse_files"] == 3
        assert s2["indexed_documents"] == 0
    finally:
        pipe.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_streaming_incremental_mid_run_failure_and_retry_keeps_bm25_healthy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    work = tmp_path / f"stream_{mode}"
    raw = work / "raw"
    raw.mkdir(parents=True)
    stale_file = raw / "stale_doc.md"
    stale_file.write_text(
        "# Stale Legacy Filing\n\nLegacy obsolete revenue $1.0B.",
        encoding="utf-8",
    )

    cfg = _mock_pipeline_config(
        work,
        raw,
        extra_overrides={"project": {"ingest_doc_batch_size": 2}},
    )
    pipe = EnterpriseRAGPipeline(cfg)
    try:
        # 1. Seed initial 1-doc index
        if mode == "sync":
            s0 = pipe.ingest(raw_dir=raw, reset=True, skip_vision=True, embedding_mode="sync")
        else:
            s0 = await pipe.aingest(
                raw_dir=raw, reset=True, skip_vision=True, embedding_mode="async"
            )
        assert s0["index_health"]["healthy"] is True

        # 2. Remove stale_doc and add 4 new docs (2 streaming batches of 2)
        stale_file.unlink()
        for idx in range(4):
            (raw / f"new_doc_{idx}.md").write_text(
                f"# New Filing {idx}\n\nDivision {idx} operating profit ${(idx + 2) * 10}.5B.",
                encoding="utf-8",
            )

        # Fail on batch 2 of embedding after stale_doc prune & batch 1 commit
        calls = {"n": 0}
        orig_sync_embed = pipe.embedder.embed_texts
        orig_async_embed = pipe.embedder.aembed_texts

        def _flaky_sync(texts: list[str]) -> tuple[list[list[float]], dict[str, Any]]:
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("Simulated mid-stream batch 2 failure")
            return orig_sync_embed(texts)

        async def _flaky_async(texts: list[str]) -> tuple[list[list[float]], dict[str, Any]]:
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("Simulated mid-stream batch 2 failure")
            return await orig_async_embed(texts)

        if mode == "sync":
            monkeypatch.setattr(pipe.embedder, "embed_texts", _flaky_sync)
            with pytest.raises(RuntimeError, match="Simulated mid-stream batch 2 failure"):
                pipe.ingest(
                    raw_dir=raw,
                    reset=False,
                    skip_vision=True,
                    embedding_mode="sync",
                    allow_mass_prune=True,
                )
        else:
            monkeypatch.setattr(pipe.embedder, "aembed_texts", _flaky_async)
            with pytest.raises(RuntimeError, match="Simulated mid-stream batch 2 failure"):
                await pipe.aingest(
                    raw_dir=raw,
                    reset=False,
                    skip_vision=True,
                    embedding_mode="async",
                    allow_mass_prune=True,
                )

        # Mid-failure checkpoint: stale_doc already removed & batch 1 committed cleanly
        assert "stale_doc" not in pipe.bm25.doc_token_stats
        assert len(pipe.bm25.doc_token_stats) == 2
        assert pipe.reconcile_index().healthy is True

        # 3. Retry cleanly -> batch 1 skipped pre-parse, batch 2 indexed, full health == True
        monkeypatch.setattr(pipe.embedder, "embed_texts", orig_sync_embed)
        monkeypatch.setattr(pipe.embedder, "aembed_texts", orig_async_embed)
        if mode == "sync":
            s_retry = pipe.ingest(
                raw_dir=raw,
                reset=False,
                skip_vision=True,
                embedding_mode="sync",
                allow_mass_prune=True,
            )
        else:
            s_retry = await pipe.aingest(
                raw_dir=raw,
                reset=False,
                skip_vision=True,
                embedding_mode="async",
                allow_mass_prune=True,
            )
        assert s_retry["skipped_pre_parse_files"] == 2
        assert s_retry["indexed_documents"] == 2
        assert s_retry["index_health"]["healthy"] is True
        report = pipe.reconcile_index()
        assert report.healthy is True
        assert report.parent_store_documents == 4
        assert report.bm25_num_chunks == report.parent_store_expected_chunks == report.qdrant_points
    finally:
        await pipe.aclose()


def test_parent_store_failed_single_table_write_rolls_back_cleanly(tmp_path: Path) -> None:
    pstore = ParentStore(tmp_path / "tx_rollback.db")
    try:
        doc1 = RawDocument(
            doc_id="doc1",
            content="Original doc1",
            metadata=DocumentMetadata(
                doc_id="doc1", title="Original Doc 1", source_path="doc1.md", doc_hash="h1"
            ),
        )
        p1 = ParentChunk(
            parent_id="p1",
            doc_id="doc1",
            parent_index=0,
            text="Original parent 1",
            token_count=5,
            metadata=doc1.metadata,
        )
        pstore.upsert_documents([doc1], doc_hashes={"doc1": "h1"}, chunk_counts={"doc1": 1})
        pstore.upsert_parents([p1])

        # Trigger FK violation AFTER DELETE FROM parents inside upsert_parents()
        bad_parent = ParentChunk(
            parent_id="p_bad",
            doc_id="missing_doc",
            parent_index=0,
            text="Orphan",
            token_count=2,
            metadata=DocumentMetadata(doc_id="missing_doc", title="Missing", source_path="m.md"),
        )
        p1_updated = ParentChunk(
            parent_id="p1_new",
            doc_id="doc1",
            parent_index=0,
            text="Should be rolled back",
            token_count=4,
            metadata=doc1.metadata,
        )
        with pytest.raises(sqlite3.IntegrityError):
            pstore.upsert_parents([p1_updated, bad_parent])

        # Transaction must be cleanly rolled back: original p1 intact & connection not wedged!
        assert pstore._conn.in_transaction is False
        assert set(pstore.get_parents(["p1"]).keys()) == {"p1"}

        # Subsequent BEGIN IMMEDIATE transactions (upsert_document_batch & replace_all) succeed
        pstore.upsert_document_batch(
            [doc1],
            [p1_updated],
            doc_hashes={"doc1": "h2"},
            chunk_counts={"doc1": 1},
        )
        assert set(pstore.get_parents(["p1_new"]).keys()) == {"p1_new"}

        pstore.replace_all([doc1], [p1], doc_hashes={"doc1": "h3"}, chunk_counts={"doc1": 1})
        assert set(pstore.get_parents(["p1"]).keys()) == {"p1"}
    finally:
        pstore.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_bulk_load_waits_on_final_batch_and_restores_indexing_threshold_on_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
) -> None:
    if mode == "sync":
        # 1. Non-streaming reset=True passes wait=True and always calls end_bulk_load() on failure
        raw_ns = tmp_path / "ns_raw"
        raw_ns.mkdir()
        (raw_ns / "d1.md").write_text("# Doc 1\n\nRevenue $10.0B.", encoding="utf-8")
        cfg_ns = _mock_pipeline_config(
            tmp_path / "ns",
            raw_ns,
            extra_overrides={
                "vector_store": {
                    "use_collection_aliases": False,
                    "bulk_defer_indexing": True,
                }
            },
        )
        pipe_ns = EnterpriseRAGPipeline(cfg_ns)
        try:
            wait_flags: list[bool] = []
            bulk_events: list[str] = []
            orig_upsert = pipe_ns.vector_store.upsert_chunks

            def _spy_upsert(*args: Any, **kwargs: Any) -> int:
                wait_flags.append(bool(kwargs.get("wait", True)))
                return orig_upsert(*args, **kwargs)

            monkeypatch.setattr(pipe_ns.vector_store, "upsert_chunks", _spy_upsert)
            monkeypatch.setattr(
                pipe_ns.vector_store,
                "begin_bulk_load",
                lambda *_a, **_k: bulk_events.append("begin"),
            )
            monkeypatch.setattr(
                pipe_ns.vector_store,
                "end_bulk_load",
                lambda *_a, **_k: bulk_events.append("end"),
            )
            pipe_ns.ingest(raw_dir=raw_ns, reset=True, skip_vision=True, embedding_mode="sync")
            assert wait_flags == [True]
            assert bulk_events == ["begin", "end"]

            # Simulate failure inside upsert_chunks -> end_bulk_load() STILL runs in finally
            bulk_events.clear()

            def _fail_upsert(*_args: Any, **_kwargs: Any) -> int:
                raise RuntimeError("Simulated Qdrant upsert failure")

            monkeypatch.setattr(pipe_ns.vector_store, "upsert_chunks", _fail_upsert)
            with pytest.raises(RuntimeError, match="Simulated Qdrant upsert failure"):
                pipe_ns.ingest(raw_dir=raw_ns, reset=True, skip_vision=True, embedding_mode="sync")
            assert bulk_events == ["begin", "end"]
        finally:
            pipe_ns.close()

    # 2. Streaming sync & async reset=True call end_bulk_load() on mid-stream failure
    work = tmp_path / f"bulk_stream_{mode}"
    raw = work / "raw"
    raw.mkdir(parents=True)
    for idx in range(4):
        (raw / f"doc_{idx}.md").write_text(
            f"# Doc {idx}\n\nFinancial liquidity ${idx + 5}.0B.",
            encoding="utf-8",
        )
    cfg = _mock_pipeline_config(
        work,
        raw,
        extra_overrides={
            "project": {"ingest_doc_batch_size": 2},
            "vector_store": {
                "use_collection_aliases": False,
                "bulk_defer_indexing": True,
            },
        },
    )
    pipe = EnterpriseRAGPipeline(cfg)
    try:
        events: list[str] = []
        seen_waits: list[bool] = []
        orig_up = pipe.vector_store.upsert_chunks
        calls = {"n": 0}

        def _fail_second(*args: Any, **kwargs: Any) -> int:
            calls["n"] += 1
            seen_waits.append(bool(kwargs.get("wait", True)))
            if calls["n"] == 2:
                raise RuntimeError("Simulated batch 2 Qdrant error")
            return orig_up(*args, **kwargs)

        monkeypatch.setattr(
            pipe.vector_store, "begin_bulk_load", lambda *_a, **_k: events.append("begin")
        )
        monkeypatch.setattr(
            pipe.vector_store, "end_bulk_load", lambda *_a, **_k: events.append("end")
        )
        monkeypatch.setattr(pipe.vector_store, "upsert_chunks", _fail_second)

        if mode == "sync":
            with pytest.raises(RuntimeError, match="Simulated batch 2 Qdrant error"):
                pipe.ingest(raw_dir=raw, reset=True, skip_vision=True, embedding_mode="sync")
        else:
            with pytest.raises(RuntimeError, match="Simulated batch 2 Qdrant error"):
                await pipe.aingest(
                    raw_dir=raw, reset=True, skip_vision=True, embedding_mode="async"
                )
        assert seen_waits == [True, True]
        assert events == ["begin", "end"]
    finally:
        await pipe.aclose()


def test_rollback_alias_cleans_up_initial_alias_when_previous_target_is_none(
    tmp_path: Path,
) -> None:
    bm25 = BM25SparseEncoder()
    store = QdrantHybridStore(
        VectorStoreConfig(
            collection_name="initial_alias_col",
            storage_path=str(tmp_path / "q"),
            use_collection_aliases=True,
        ),
        vector_dim=16,
        bm25_encoder=bm25,
        storage_path=tmp_path / "q",
    )
    try:
        staging = store.begin_staged_collection()
        old_backing = store.promote_staged_collection(staging, drop_old=False)
        assert old_backing is None
        assert store._resolve_alias_target("initial_alias_col") == staging

        store.rollback_alias(old_backing, staging)
        assert store._resolve_alias_target("initial_alias_col") is None
        assert store.list_orphaned_staging_collections() == []
        assert store.collection_exists() is False
    finally:
        store.close()


def test_bm25_query_stem_weight_does_not_invalidate_pipeline_sig(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "msft_q4.md").write_text(
        "# Microsoft FY26 Q4\n\nMicrosoft Cloud operating revenues reached $59.3B.",
        encoding="utf-8",
    )
    cfg = _mock_pipeline_config(tmp_path, raw)
    pipe = EnterpriseRAGPipeline(cfg)
    try:
        s1 = pipe.ingest(raw_dir=raw, reset=True, skip_vision=True)
        assert s1["indexed_documents"] == 1
        assert pipe.bm25.query_stem_weight == pytest.approx(0.35)

        parse_calls: list[str] = []
        orig_parse = preprocessing_router.parse_single_file

        def _counting_parse(path: Path, *args: Any, **kwargs: Any) -> list[RawDocument]:
            parse_calls.append(path.name)
            return orig_parse(path, *args, **kwargs)

        monkeypatch.setattr(preprocessing_router, "parse_single_file", _counting_parse)

        # Tuning query-time bm25_query_stem_weight must NOT force re-parsing or re-indexing
        pipe.config.vector_store.bm25_query_stem_weight = 0.20
        s2 = pipe.ingest(raw_dir=raw, reset=False, skip_vision=True)
        assert s2["skipped_pre_parse_files"] == 1
        assert s2["indexed_documents"] == 0
        assert parse_calls == []
        assert pipe.bm25.query_stem_weight == pytest.approx(0.20)
    finally:
        pipe.close()
