"""Offline tests for GraphRAG: canonicalizer, SQLiteGraphStore, extractor, communities, search & agent tools."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from langchain_core.runnables import RunnableLambda
from src.agent.rag_agent import build_rag_tools
from src.cache import EmbeddingCache
from src.config import AppConfig, GraphConfig, RerankerConfig, load_config
from src.embedding.embedder import CachedBatchEmbedder
from src.evaluation.metrics import attribute_failure_stage
from src.graph.canonicalizer import EntityCanonicalizer, make_entity_id, make_relation_id
from src.graph.communities import CommunityBuilder
from src.graph.extractor import (
    HybridGraphExtractor,
    _LLMEntityItem,
    _LLMGraphExtraction,
    _LLMRelationItem,
)
from src.graph.protocol import GraphStore
from src.graph.store import SQLiteGraphStore
from src.indexing.parent_store import ParentStore
from src.llm_factory import DeterministicMockEmbeddings
from src.pipeline import EnterpriseRAGPipeline
from src.retrieval.graph_search import GraphSearcher, select_focused_passage_window
from src.retrieval.hybrid_search import fuse_hybrid_and_graph
from src.retrieval.reranker import RerankerPipeline
from src.schemas import (
    DocumentMetadata,
    GraphEntity,
    GraphMention,
    GraphRelation,
    ParentChunk,
    RawDocument,
    RetrievalFilter,
    SearchTrace,
)


def _make_doc(
    doc_id: str,
    title: str,
    content: str,
    *,
    company: str | None = None,
    doc_type: str | None = "regulatory_report",
    fiscal_period: str | None = None,
    doc_date: date | None = None,
    email_from: str | None = None,
    email_to: str | None = None,
    parent_email_doc_id: str | None = None,
    tenant_id: str | None = None,
    acl_groups: list[str] | None = None,
    sensitivity: str | None = None,
) -> RawDocument:
    return RawDocument(
        doc_id=doc_id,
        content=content,
        metadata=DocumentMetadata(
            doc_id=doc_id,
            title=title,
            source_path=f"{doc_id}.md",
            file_format="md",
            company=company,
            doc_type=doc_type,
            fiscal_period=fiscal_period,
            doc_date=doc_date,
            email_from=email_from,
            email_to=email_to,
            parent_email_doc_id=parent_email_doc_id,
            tenant_id=tenant_id,
            acl_groups=acl_groups or [],
            sensitivity=sensitivity,
        ),
    )


def _make_parent(doc: RawDocument, idx: int, text: str) -> ParentChunk:
    return ParentChunk(
        parent_id=f"{doc.doc_id}_p_{idx:04d}",
        doc_id=doc.doc_id,
        parent_index=idx,
        text=text,
        token_count=len(text.split()),
        metadata=doc.metadata,
    )


class _StubStructuredLLM:
    """Offline fake LLM exposing ``with_structured_output`` for cached extraction tests."""

    def __init__(self, output: _LLMGraphExtraction) -> None:
        self.output = output
        self.calls = 0

    def with_structured_output(self, _schema: Any) -> RunnableLambda[Any, _LLMGraphExtraction]:
        def _invoke(_inp: Any) -> _LLMGraphExtraction:
            self.calls += 1
            return self.output

        return RunnableLambda(_invoke)


def test_canonicalizer_aliases_and_catalog_mentions() -> None:
    canon = EntityCanonicalizer()

    msft = canon.canonicalize("MSFT")
    msft_full = canon.canonicalize("Microsoft")
    assert msft.entity_id == msft_full.entity_id == "organization:microsoft"
    assert msft.entity_type == "ORGANIZATION"

    basel3 = canon.canonicalize("Basel 3")
    basel_iii = canon.canonicalize("Basel III")
    assert basel3.entity_id == basel_iii.entity_id == "regulation:basel_iii"
    assert basel3.entity_type == "REGULATION"

    spm = canon.canonicalize("CA-G-5")
    assert spm.entity_id == "regulation:hkma_spm_ca_g_5"

    fp = canon.canonicalize("Q4 FY26", entity_type="FISCAL_PERIOD")
    assert fp.entity_id == "fiscal_period:fy26_q4"
    assert fp.name == "FY26 Q4"

    mentions = canon.extract_catalog_mentions(
        "HKMA Supervisory Policy Manual CA-G-5 aligns with Basel III Pillar 2 CET1 and 流动性风险 in FY26 Q4."
    )
    ids = {e.entity_id for e, _ in mentions}
    assert "regulator:hkma" in ids
    assert "regulation:hkma_spm_ca_g_5" in ids
    assert "regulation:basel_iii" in ids
    assert "regulation:pillar_2" in ids
    assert "financial_metric:cet1_capital_ratio" in ids
    assert "risk_factor:liquidity_risk" in ids
    assert "fiscal_period:fy26_q4" in ids


def test_sqlite_graph_store_crud_traversal_and_tombstone_pruning(tmp_path: Path) -> None:
    store = SQLiteGraphStore(tmp_path / "graph.db")
    try:
        assert isinstance(store, GraphStore)

        hkma = GraphEntity(
            entity_id="regulator:hkma",
            name="HKMA",
            entity_type="REGULATOR",
            description="Hong Kong Monetary Authority.",
            aliases=["hkma", "hong kong monetary authority"],
        )
        basel = GraphEntity(
            entity_id="regulation:basel_iii",
            name="Basel III",
            entity_type="REGULATION",
            description="International bank capital standard.",
            aliases=["basel iii", "basel 3"],
        )
        msft = GraphEntity(
            entity_id="organization:microsoft",
            name="Microsoft",
            entity_type="ORGANIZATION",
            description="Enterprise cloud and software leader.",
            aliases=["microsoft", "msft"],
        )

        rel1 = GraphRelation(
            relation_id=make_relation_id(hkma.entity_id, "ISSUED_GUIDANCE_ON", basel.entity_id),
            source_id=hkma.entity_id,
            target_id=basel.entity_id,
            relation_type="ISSUED_GUIDANCE_ON",
            description="HKMA issued Basel III capital guidance.",
            weight=1.5,
            doc_ids=["doc1"],
            parent_ids=["doc1_p_0000"],
        )
        rel2 = GraphRelation(
            relation_id=make_relation_id(msft.entity_id, "REFERENCES", basel.entity_id),
            source_id=msft.entity_id,
            target_id=basel.entity_id,
            relation_type="REFERENCES",
            description="Microsoft treasury references Basel III rules.",
            weight=1.0,
            doc_ids=["doc2"],
            parent_ids=["doc2_p_0000"],
        )

        store.upsert_document_graph(
            "doc1",
            [hkma, basel],
            [
                GraphMention(entity_id=hkma.entity_id, doc_id="doc1", parent_id="doc1_p_0000"),
                GraphMention(entity_id=basel.entity_id, doc_id="doc1", parent_id="doc1_p_0000"),
            ],
            [rel1],
        )
        store.upsert_document_graph(
            "doc2",
            [msft, basel],
            [
                GraphMention(entity_id=msft.entity_id, doc_id="doc2", parent_id="doc2_p_0000"),
                GraphMention(entity_id=basel.entity_id, doc_id="doc2", parent_id="doc2_p_0000"),
            ],
            [rel2],
        )

        # Store embeddings of dim 4 and confirm mismatched dim query (dim 8) does not crash
        store.update_entity_embeddings(
            {
                hkma.entity_id: [1.0, 0.0, 0.0, 0.0],
                basel.entity_id: [0.0, 1.0, 0.0, 0.0],
                msft.entity_id: [0.0, 0.0, 1.0, 0.0],
            },
            model_version="test_v1",
        )
        resolved = store.resolve_entities("msft", query_vector=[0.1] * 8, top_k=3)
        assert resolved
        assert resolved[0][0].entity_id == msft.entity_id

        # 2-hop cross-document shortest path: HKMA -> Basel III -> Microsoft
        path_ents, path_rels = store.find_shortest_path(hkma.entity_id, msft.entity_id, max_hops=3)
        assert [e.entity_id for e in path_ents] == [hkma.entity_id, basel.entity_id, msft.entity_id]
        assert len(path_rels) == 2

        # Delete doc2 -> Microsoft and rel2 pruned, shared Basel III & HKMA remain
        pruned = store.delete_documents(["doc2"])
        assert pruned == 1
        assert store.get_entity(msft.entity_id) is None
        assert store.get_entity(basel.entity_id) is not None
        assert store.get_entity(hkma.entity_id) is not None
        stats = store.get_graph_stats()
        assert stats["entities"] == 2
        assert stats["relations"] == 1
    finally:
        store.close()


@pytest.mark.asyncio
async def test_hybrid_extractor_deterministic_and_cached_llm(tmp_path: Path) -> None:
    store = SQLiteGraphStore(tmp_path / "graph.db")
    try:
        doc = _make_doc(
            "email_basel_memo",
            "Basel III Liquidity Memo",
            "HKMA SPM LM-2 outlines Liquidity Risk and Liquidity Coverage Ratio expectations.",
            company="HKMA",
            doc_type="email_memo",
            fiscal_period="FY26 Q2",
            email_from="treasury@bank.example",
            email_to="risk@bank.example",
            parent_email_doc_id="parent_email_001",
        )
        parent = _make_parent(doc, 0, doc.content)

        stub_output = _LLMGraphExtraction(
            entities=[
                _LLMEntityItem(name="HKMA", entity_type="REGULATOR", description="Central bank"),
                _LLMEntityItem(
                    name="Apex Clearing Corp",
                    entity_type="ORGANIZATION",
                    description="Settlement counterparty",
                ),
            ],
            relations=[
                _LLMRelationItem(
                    source="HKMA",
                    target="Apex Clearing Corp",
                    relation_type="REGULATES",
                    description="Supervises liquidity controls",
                )
            ],
        )
        stub_llm = _StubStructuredLLM(stub_output)
        extractor = HybridGraphExtractor(
            config=GraphConfig(enabled=True, enable_llm_extraction=True),
            llm=stub_llm,  # type: ignore[arg-type]
            model_version="stub-gpt",
            is_mock=False,
            graph_store=store,
        )

        payloads1, stats1 = await extractor.aextract_documents([doc], [parent])
        assert len(payloads1) == 1
        assert stats1.llm_cache_misses == 1
        assert stats1.llm_cache_hits == 0
        assert stub_llm.calls == 1

        ent_ids = {e.entity_id for e in payloads1[0].entities}
        assert "regulator:hkma" in ent_ids
        assert "organization:apex_clearing_corp" in ent_ids
        assert "regulation:hkma_spm_lm_2" in ent_ids
        assert "person:treasury_bank_example" in ent_ids

        rel_types = {r.relation_type for r in payloads1[0].relations}
        assert "REGULATES" in rel_types
        assert "ATTACHED_TO" in rel_types
        assert "SENT_EMAIL" in rel_types

        # Second extraction on identical parent hits SQLite cache with zero extra LLM calls
        _payloads2, stats2 = await extractor.aextract_documents([doc], [parent])
        assert stats2.llm_cache_hits == 1
        assert stats2.llm_cache_misses == 0
        assert stub_llm.calls == 1
    finally:
        store.close()


def test_community_builder_and_global_search(tmp_path: Path) -> None:
    graph_store = SQLiteGraphStore(tmp_path / "graph.db")
    parent_store = ParentStore(tmp_path / "parents.db")
    embed_cache = EmbeddingCache(tmp_path / "emb.db")
    try:
        embedder = CachedBatchEmbedder(
            embeddings=DeterministicMockEmbeddings(dimensions=64),
            cache=embed_cache,
            model_version="mock:64",
            expected_dims=64,
        )
        cfg = GraphConfig(enabled=True, community_min_size=3, community_resolutions=[1.0])
        canon = EntityCanonicalizer()
        extractor = HybridGraphExtractor(config=cfg, canonicalizer=canon, is_mock=True)

        docs = [
            _make_doc(
                "doc_reg_1",
                "HKMA CA-G-5 & Basel III",
                "HKMA SPM CA-G-5 implements Basel III Pillar 2 CET1 Capital Ratio and Liquidity Risk controls.",
                company="HKMA",
            ),
            _make_doc(
                "doc_reg_2",
                "HKMA LM-2 Liquidity",
                "HKMA SPM LM-2 governs Liquidity Coverage Ratio and Net Stable Funding Ratio for Liquidity Risk.",
                company="HKMA",
            ),
            _make_doc(
                "doc_msft_1",
                "Microsoft FY26 Q4 Earnings",
                "Satya Nadella and Amy Hood reported Microsoft Cloud growth, Operating Income and Diluted EPS.",
                company="Microsoft",
            ),
            _make_doc(
                "doc_msft_2",
                "Microsoft Form 10-K",
                "Microsoft Form 10-K details Microsoft Cloud segment revenue, Operating Income and Diluted EPS.",
                company="Microsoft",
            ),
        ]
        parents = [_make_parent(d, 0, d.content) for d in docs]
        parent_store.upsert_documents(docs)
        parent_store.upsert_parents(parents)

        payloads, _ = extractor.extract_documents(docs, parents)
        for p in payloads:
            graph_store.upsert_document_graph(p.doc_id, p.entities, p.mentions, p.relations)

        builder = CommunityBuilder(
            config=cfg,
            graph_store=graph_store,
            embedder=embedder,
            is_mock=True,
        )
        info = builder.rebuild()
        assert info["communities"] >= 2
        assert info["embedded_entities"] > 0
        assert info["embedded_communities"] >= 2

        searcher = GraphSearcher(
            config=cfg,
            graph_store=graph_store,
            parent_store=parent_store,
            embedder=embedder,
            canonicalizer=canon,
        )
        cands, gctx, trace = searcher.search_global("Microsoft Cloud Operating Income Diluted EPS")
        assert cands
        assert gctx.communities
        assert any("Microsoft" in c.title or "Microsoft" in c.summary for c in gctx.communities)
        assert trace.graph_top10
    finally:
        graph_store.close()
        parent_store.close()
        embed_cache.close()


def test_multi_hop_bridge_retrieval_and_hybrid_graph_fusion(tmp_path: Path) -> None:
    graph_store = SQLiteGraphStore(tmp_path / "graph.db")
    parent_store = ParentStore(tmp_path / "parents.db")
    try:
        # Doc A connects Apex Holdings -> HKMA SPM LM-2
        doc_a = _make_doc(
            "doc_apex_filing",
            "Apex Holdings Risk Disclosure",
            "Apex Holdings maintains compliance with HKMA SPM LM-2.",
            company="Apex Holdings",
            doc_date=date(2026, 3, 1),
        )
        # Doc B discusses HKMA SPM LM-2 -> Liquidity Coverage Ratio (does NOT mention Apex Holdings!)
        doc_b = _make_doc(
            "doc_lm2_buffer_rule",
            "LM-2 Buffer Technical Annex",
            "HKMA SPM LM-2 requires a minimum 100% Liquidity Coverage Ratio HQLA buffer.",
            company="HKMA",
            doc_date=date(2026, 4, 1),
        )
        p_a = _make_parent(doc_a, 0, doc_a.content)
        p_b = _make_parent(doc_b, 0, doc_b.content)
        parent_store.upsert_documents([doc_a, doc_b])
        parent_store.upsert_parents([p_a, p_b])

        apex = GraphEntity(
            entity_id=make_entity_id("ORGANIZATION", "Apex Holdings"),
            name="Apex Holdings",
            entity_type="ORGANIZATION",
            aliases=["apex holdings"],
        )
        lm2 = GraphEntity(
            entity_id="regulation:hkma_spm_lm_2",
            name="HKMA SPM LM-2",
            entity_type="REGULATION",
            aliases=["hkma spm lm-2", "lm-2"],
        )
        lcr = GraphEntity(
            entity_id="financial_metric:liquidity_coverage_ratio",
            name="Liquidity Coverage Ratio",
            entity_type="FINANCIAL_METRIC",
            aliases=["liquidity coverage ratio", "lcr"],
        )
        graph_store.upsert_document_graph(
            doc_a.doc_id,
            [apex, lm2],
            [
                GraphMention(
                    entity_id=apex.entity_id, doc_id=doc_a.doc_id, parent_id=p_a.parent_id
                ),
                GraphMention(entity_id=lm2.entity_id, doc_id=doc_a.doc_id, parent_id=p_a.parent_id),
            ],
            [
                GraphRelation(
                    relation_id=make_relation_id(apex.entity_id, "REFERENCES", lm2.entity_id),
                    source_id=apex.entity_id,
                    target_id=lm2.entity_id,
                    relation_type="REFERENCES",
                    weight=1.5,
                    doc_ids=[doc_a.doc_id],
                    parent_ids=[p_a.parent_id],
                )
            ],
        )
        graph_store.upsert_document_graph(
            doc_b.doc_id,
            [lm2, lcr],
            [
                GraphMention(entity_id=lm2.entity_id, doc_id=doc_b.doc_id, parent_id=p_b.parent_id),
                GraphMention(entity_id=lcr.entity_id, doc_id=doc_b.doc_id, parent_id=p_b.parent_id),
            ],
            [
                GraphRelation(
                    relation_id=make_relation_id(lm2.entity_id, "GOVERNS", lcr.entity_id),
                    source_id=lm2.entity_id,
                    target_id=lcr.entity_id,
                    relation_type="GOVERNS",
                    weight=1.5,
                    doc_ids=[doc_b.doc_id],
                    parent_ids=[p_b.parent_id],
                )
            ],
        )

        searcher = GraphSearcher(
            config=GraphConfig(enabled=True, enable_entity_embeddings=False, max_hops=2),
            graph_store=graph_store,
            parent_store=parent_store,
        )
        # Query only mentions Apex Holdings, yet 2-hop PPR surfaces doc_b through LM-2!
        graph_cands, gctx, trace = searcher.search_local("Apex Holdings")
        found_docs = [c["doc_id"] for c in graph_cands]
        assert doc_a.doc_id in found_docs
        assert doc_b.doc_id in found_docs
        assert gctx.anchor_entities
        assert gctx.anchor_entities[0].entity_id == apex.entity_id
        assert trace.graph_top10

        # Strict pre-filter enforcement: restricting to company="HKMA" never traverses out-of-scope
        # doc_a (where Apex Holdings lives), while in-scope anchor "LM-2" returns doc_b.
        filtered_out_of_scope, _, _ = searcher.search_local(
            "Apex Holdings",
            filters=RetrievalFilter(companies=["HKMA"]),
        )
        assert filtered_out_of_scope == []

        filtered_in_scope, _, _ = searcher.search_local(
            "LM-2",
            filters=RetrievalFilter(companies=["HKMA"]),
        )
        assert [c["doc_id"] for c in filtered_in_scope] == [doc_b.doc_id]

        # 3-way parent-aware RRF fusion boosts overlapping parents and preserves bridge parents
        hybrid_cands = [
            {
                "child_id": "c_a",
                "parent_id": p_a.parent_id,
                "doc_id": doc_a.doc_id,
                "child_text": doc_a.content,
                "score": 0.9,
                "source": "hybrid_rrf",
                "metadata": doc_a.metadata,
                "stage_scores": {"rrf_score": 0.03},
            }
        ]
        fused = fuse_hybrid_and_graph(hybrid_cands, graph_cands, rrf_k=60, graph_weight=0.6)
        fused_docs = [c["doc_id"] for c in fused]
        assert doc_a.doc_id in fused_docs
        assert doc_b.doc_id in fused_docs
        assert fused[0]["doc_id"] == doc_a.doc_id
        assert "graph_rank" in fused[0]["stage_scores"]
    finally:
        graph_store.close()
        parent_store.close()


def _make_tmp_pipeline_config(
    tmp_path: Path,
    *,
    ingest_doc_batch_size: int = 32,
) -> AppConfig:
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
                "manifest_path": str(tmp_path / "raw" / "manifest.json"),
                "ingest_lock_path": str(tmp_path / "ingest.lock"),
                "ingest_doc_batch_size": ingest_doc_batch_size,
            },
            "preprocessing": {
                "enable_vision_descriptions": False,
                "qa_sample_path": str(tmp_path / "processed" / "qa_sample.jsonl"),
                "vision_cache_path": str(tmp_path / "vision_cache.db"),
            },
            "embedding": {
                "provider": "mock",
                "mode": "sync",
                "mock_dimensions": 64,
                "cache_path": str(tmp_path / "embedding_cache.db"),
            },
            "llm": {"provider": "mock"},
            "vector_store": {
                "storage_path": str(tmp_path / "qdrant"),
                "collection_name": "test_graph_rag_col",
            },
            "reranker": {"provider": "lexical"},
            "graph": {
                "enabled": True,
                "storage_path": str(tmp_path / "graph_store.db"),
                "enable_llm_extraction": False,
                "community_min_size": 3,
                "community_resolutions": [1.0],
            },
        }
    )


@pytest.mark.asyncio
async def test_pipeline_e2e_graph_ingest_delta_modes_and_agent_tools(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    doc1_path = raw_dir / "hkma_spm_ca_g5_supervisory_review.md"
    doc2_path = raw_dir / "hkma_spm_lm2_liquidity_controls.md"
    doc3_path = raw_dir / "msft_fy26_q4_press_release.md"

    doc1_path.write_text(
        "# HKMA SPM CA-G-5 Supervisory Review Process\n\n"
        "HKMA implements Basel III Pillar 2 capital adequacy and CET1 Capital Ratio buffers.\n",
        encoding="utf-8",
    )
    doc2_path.write_text(
        "# HKMA SPM LM-2 Liquidity Risk Management\n\n"
        "HKMA supervises Liquidity Risk via Liquidity Coverage Ratio and Basel III funding standards.\n",
        encoding="utf-8",
    )
    doc3_path.write_text(
        "# Microsoft FY26 Q4 Press Release\n\n"
        "Satya Nadella and Amy Hood reported Microsoft Cloud revenue, Operating Income and Diluted EPS.\n",
        encoding="utf-8",
    )

    cfg = _make_tmp_pipeline_config(tmp_path)
    pipeline = EnterpriseRAGPipeline(cfg, enable_llm_components=True)
    try:
        summary1 = pipeline.ingest(raw_dir=raw_dir, reset=True, skip_vision=True)
        assert summary1["indexed_documents"] == 3
        assert summary1["graph"]["enabled"] is True
        assert summary1["graph"]["stats"]["entities"] >= 6
        assert summary1["graph"]["stats"]["relations"] >= 4

        # Sync & async retrieval across all graph modes
        for mode in ("graph_local", "graph_global", "hybrid_graph", "hybrid_graph_rerank"):
            hits, trace = pipeline.retrieve(
                "HKMA CA-G-5 Basel III Pillar 2 CET1",
                mode=mode,
                use_query_optimizer=False,
                top_k=3,
            )
            assert hits, f"Expected hits for mode={mode}"
            assert "graph_ms" in trace.timings_ms

        ahits, atrace = await pipeline.aretrieve(
            "Microsoft Cloud Operating Income Satya Nadella",
            mode="hybrid_graph_rerank",
            use_query_optimizer=False,
            top_k=3,
        )
        assert ahits
        assert ahits[0].doc_id == "msft_fy26_q4_press_release"
        assert atrace.graph_entities

        # Test all 4 GraphRAG agent tools + doc_ids-scoped search
        tools_by_name = {t.name: t for t in build_rag_tools(pipeline)}
        assert "resolve_graph_entity" in tools_by_name
        assert "explore_entity_graph" in tools_by_name
        assert "find_entity_path" in tools_by_name
        assert "search_graph_communities" in tools_by_name

        res_ent = tools_by_name["resolve_graph_entity"].invoke({"query": "Basel 3"})
        assert "regulation:basel_iii" in res_ent

        subg_txt = tools_by_name["explore_entity_graph"].invoke(
            {"entity_id_or_name": "HKMA", "hops": 1}
        )
        assert "hkma_spm_ca_g5_supervisory_review" in subg_txt

        path_txt = tools_by_name["find_entity_path"].invoke(
            {"source_entity": "HKMA SPM CA-G-5", "target_entity": "Liquidity Coverage Ratio"}
        )
        assert "Shortest Path" in path_txt

        comm_txt = tools_by_name["search_graph_communities"].invoke({"topic": "HKMA Basel III"})
        assert "Community" in comm_txt

        scoped_txt = tools_by_name["search_financial_documents"].invoke(
            {
                "query": "Basel III",
                "doc_ids": ["hkma_spm_ca_g5_supervisory_review"],
                "top_k": 3,
            }
        )
        assert "hkma_spm_ca_g5_supervisory_review.md" in scoped_txt
        assert "hkma_spm_lm2_liquidity_controls.md" not in scoped_txt

        # Incremental tombstone test: delete doc3 and verify Microsoft is pruned from graph
        doc3_path.unlink()
        summary2 = pipeline.ingest(raw_dir=raw_dir, reset=False, skip_vision=True)
        assert summary2["skipped_unchanged_documents"] == 2
        assert summary2["pruned_stale_documents"] == 1
        assert pipeline.graph_store.get_entity("organization:microsoft") is None
        assert pipeline.graph_store.get_entity("regulator:hkma") is not None
    finally:
        pipeline.close()


def test_attribute_failure_stage_accounts_for_graph_channel() -> None:
    trace = SearchTrace(
        raw_query="multi-hop query",
        dense_top10=["d_other"],
        sparse_top10=["d_other"],
        graph_top10=["d_bridge"],
        rrf_top10=["d_other"],
        rerank_top10=["d_other"],
    )
    assert attribute_failure_stage(trace, {"d_bridge"}) == "rrf_fusion_drop"


def test_graph_search_enforces_multitenancy_acl_and_sensitivity(tmp_path: Path) -> None:
    """Verify tenant_id, acl_groups, and sensitivities isolate GraphSearcher and hybrid_graph."""
    cfg = _make_tmp_pipeline_config(tmp_path)
    pipeline = EnterpriseRAGPipeline(cfg, enable_llm_components=False)
    try:
        doc_alpha_pub = _make_doc(
            "doc_alpha_pub",
            "Alpha Basel III Public Note",
            "HKMA Basel III Liquidity Coverage Ratio public guidance for Alpha.",
            company="HKMA",
            tenant_id="tenant_alpha",
            acl_groups=["public", "risk_team"],
            sensitivity="public",
        )
        doc_alpha_secret = _make_doc(
            "doc_alpha_secret",
            "Alpha Basel III Board Restricted",
            "HKMA Basel III Liquidity Coverage Ratio restricted board audit for Alpha.",
            company="HKMA",
            tenant_id="tenant_alpha",
            acl_groups=["board_only"],
            sensitivity="confidential",
        )
        doc_beta = _make_doc(
            "doc_beta",
            "Beta Basel III Internal",
            "HKMA Basel III Liquidity Coverage Ratio internal report for Beta.",
            company="HKMA",
            tenant_id="tenant_beta",
            acl_groups=["public", "risk_team"],
            sensitivity="public",
        )
        docs = [doc_alpha_pub, doc_alpha_secret, doc_beta]
        parents = [_make_parent(d, 0, d.content) for d in docs]
        pipeline.parent_store.upsert_documents(docs)
        pipeline.parent_store.upsert_parents(parents)

        # Index into Qdrant + GraphStore so both GraphSearcher and hybrid_graph run end-to-end
        chunker = pipeline._build_chunker()
        _p, children = chunker.chunk_documents(docs)
        vecs, _ = pipeline.embedder.embed_texts([c.text for c in children])
        for ch, vec in zip(children, vecs, strict=True):
            ch.dense_vector = vec
            ch.sparse_vector = pipeline.bm25.encode_document(ch.text)
        pipeline.vector_store.ensure_collection(recreate=True)
        pipeline.vector_store.upsert_chunks(children)

        payloads, _ = pipeline.graph_extractor.extract_documents(docs, parents)
        for p in payloads:
            pipeline.graph_store.upsert_document_graph(
                p.doc_id, p.entities, p.mentions, p.relations
            )
        pipeline.community_builder.rebuild()

        # Tenant isolation: tenant_beta must never see tenant_alpha docs
        beta_flt = RetrievalFilter(tenant_id="TENANT_BETA")
        local_beta, _, _ = pipeline.graph_searcher.search_local("HKMA Basel III", filters=beta_flt)
        assert [c["doc_id"] for c in local_beta] == ["doc_beta"]

        global_beta, _, _ = pipeline.graph_searcher.search_global(
            "HKMA Basel III", filters=beta_flt
        )
        assert all(c["doc_id"] == "doc_beta" for c in global_beta)

        # ACL + sensitivity isolation inside tenant_alpha
        alpha_risk_flt = RetrievalFilter(
            tenant_id="tenant_alpha",
            acl_groups=["risk_team"],
            sensitivities=["public"],
        )
        local_alpha, _, _ = pipeline.graph_searcher.search_local(
            "HKMA Basel III", filters=alpha_risk_flt
        )
        assert [c["doc_id"] for c in local_alpha] == ["doc_alpha_pub"]

        # Full hybrid_graph mode must enforce the same tenant/ACL/sensitivity boundary
        hits, _trace = pipeline.retrieve(
            "HKMA Basel III Liquidity Coverage Ratio",
            filters=alpha_risk_flt,
            mode="hybrid_graph",
            use_query_optimizer=False,
            top_k=5,
        )
        assert hits
        assert {h.doc_id for h in hits} == {"doc_alpha_pub"}
    finally:
        pipeline.close()


@pytest.mark.asyncio
async def test_streaming_ingest_and_skip_graph_delta_invalidation(tmp_path: Path) -> None:
    """Verify streaming batches populate graph + skip_graph invalidates pre-parse delta."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True)
    files = {
        "hkma_ca_g5.md": "# HKMA CA-G-5\nHKMA Basel III Pillar 2 CET1 Capital Ratio review.\n",
        "hkma_lm2.md": "# HKMA LM-2\nHKMA Liquidity Risk and Liquidity Coverage Ratio controls.\n",
        "hkma_or2.md": "# HKMA OR-2\nHKMA Operational Resilience tolerance for disruption.\n",
        "msft_q4.md": "# Microsoft FY26 Q4\nSatya Nadella Microsoft Cloud Operating Income.\n",
        "fed_dfast.md": "# Federal Reserve DFAST\nFederal Reserve DFAST Pre-Provision Net Revenue.\n",
    }
    for name, body in files.items():
        (raw_dir / name).write_text(body, encoding="utf-8")

    cfg = _make_tmp_pipeline_config(tmp_path, ingest_doc_batch_size=2)
    pipeline = EnterpriseRAGPipeline(cfg, enable_llm_components=False)
    try:
        # 1. Streaming reset with skip_graph=True -> graph stays empty
        s1 = await pipeline.aingest(raw_dir=raw_dir, reset=True, skip_vision=True, skip_graph=True)
        assert s1["streaming_batches"] == 3
        assert s1["graph"]["enabled"] is False
        assert pipeline.graph_store.get_graph_stats()["entities"] == 0

        # 2. Incremental re-ingest with skip_graph=False -> pre-parse pipeline_sig invalidates!
        s2 = await pipeline.aingest(
            raw_dir=raw_dir, reset=False, skip_vision=True, skip_graph=False
        )
        assert s2["skipped_pre_parse_files"] == 0
        assert s2["streaming_batches"] == 3
        assert s2["graph"]["enabled"] is True
        assert s2["graph"]["stats"]["entities"] >= 8
        assert s2["graph"]["stats"]["communities"] >= 1
        assert pipeline.graph_store.get_entity("organization:microsoft") is not None

        # 3. Incremental run with no changes -> 100% pre-parse skipped, graph preserved
        s3 = await pipeline.aingest(
            raw_dir=raw_dir, reset=False, skip_vision=True, skip_graph=False
        )
        assert s3["skipped_pre_parse_files"] == 5
        assert s3["indexed_documents"] == 0
        assert pipeline.graph_store.get_entity("organization:microsoft") is not None

        # 4. Delete one file and stream-ingest incrementally -> Microsoft pruned from graph
        (raw_dir / "msft_q4.md").unlink()
        # Add 3 new files so incremental run also exercises streaming batch loop (>2 docs)
        for idx in range(3):
            (raw_dir / f"extra_reg_{idx}.md").write_text(
                f"# Basel III Note {idx}\nHKMA Basel III Tier 1 Capital note {idx}.\n",
                encoding="utf-8",
            )
        s4 = pipeline.ingest(
            raw_dir=raw_dir, reset=False, skip_vision=True, skip_graph=False, embedding_mode="sync"
        )
        assert s4["pruned_stale_documents"] == 1
        assert s4["streaming_batches"] == 2
        assert pipeline.graph_store.get_entity("organization:microsoft") is None
        assert pipeline.graph_store.get_entity("regulator:hkma") is not None
    finally:
        pipeline.close()


def test_sqlite_graph_store_tx_rollback_and_large_frontier_chunking(tmp_path: Path) -> None:
    """Verify _write_tx rolls back cleanly and get_neighbors chunks >500 seed IDs safely."""
    store = SQLiteGraphStore(tmp_path / "graph_tx.db")
    try:
        hub = GraphEntity(
            entity_id="regulation:basel_iii",
            name="Basel III",
            entity_type="REGULATION",
            aliases=["basel iii"],
        )
        spokes = [
            GraphEntity(
                entity_id=f"organization:bank_{i:04d}",
                name=f"Bank {i:04d}",
                entity_type="ORGANIZATION",
                aliases=[f"bank {i:04d}"],
            )
            for i in range(550)
        ]
        mentions = [
            GraphMention(entity_id=hub.entity_id, doc_id="doc_big", parent_id="p0"),
            *(
                GraphMention(entity_id=s.entity_id, doc_id="doc_big", parent_id="p0")
                for s in spokes
            ),
        ]
        relations = [
            GraphRelation(
                relation_id=make_relation_id(s.entity_id, "REFERENCES", hub.entity_id),
                source_id=s.entity_id,
                target_id=hub.entity_id,
                relation_type="REFERENCES",
                weight=1.0,
                doc_ids=["doc_big"],
                parent_ids=["p0"],
            )
            for s in spokes
        ]
        store.upsert_document_graph("doc_big", [hub, *spokes], mentions, relations)

        # >500 seed IDs bound twice in get_neighbors must chunk cleanly without SQLite param overflow
        ents, rels = store.get_neighbors([s.entity_id for s in spokes], hops=1, max_edges=50)
        assert len(rels) == 50
        assert any(e.entity_id == hub.entity_id for e in ents)

        # _write_tx rollback verification: failing transaction leaves existing rows intact
        before_stats = store.get_graph_stats()

        def _failing_delete() -> None:
            with store._write_tx() as conn:
                conn.execute("DELETE FROM relations")
                raise RuntimeError("boom")

        with pytest.raises(RuntimeError, match="boom"):
            _failing_delete()
        assert store.get_graph_stats() == before_stats
    finally:
        store.close()


def test_select_focused_passage_window_prose_table_citation_and_length_cap() -> None:
    """Verify focused windowing preserves citations & table headers while eliminating parent length bias."""
    # 1. Short text returns unchanged
    short = "Concise parent chunk under budget."
    assert select_focused_passage_window(short, "concise", max_chars=200) == short

    # 2. Late-parent paragraph hit preserves leading [citation] header and fits <= max_chars
    filler_paras = [
        f"Background governance paragraph {i}: routine administrative disclosure covering "
        "standard internal control procedures across regional treasury branches."
        for i in range(14)
    ]
    late_parent = (
        "[Microsoft FY26 Q4 | Page 7]\n"
        + "\n\n".join(filler_paras)
        + "\n\n### Azure AI Foundry Update\n\n"
        "Microsoft Azure AI Foundry revenue accelerated to $71.4B in FY26 Q4 with 39% YoY growth."
    )
    assert len(late_parent) > 2200
    focused_prose = select_focused_passage_window(
        late_parent,
        query="Azure AI Foundry revenue FY26 Q4",
        anchor_terms=["Microsoft"],
        max_chars=900,
    )
    assert len(focused_prose) <= 900
    assert focused_prose.startswith("[Microsoft FY26 Q4 | Page 7]\n")
    assert "$71.4B" in focused_prose

    # 3. Bottom-of-table row hit keeps Markdown header + separator + target row within max_chars
    rows = [
        f"| Regional Branch Division {i:02d} | ${1_200 + i * 37:,} | ${1_350 + i * 41:,} |"
        for i in range(42)
    ]
    big_table = (
        "| Segment | FY25 ($M) | FY26 ($M) |\n"
        "|---|---|---|\n"
        + "\n".join(rows)
        + "\n| Total Consolidated Net Revenue | $245,122 | $281,724 |"
    )
    assert len(big_table) > 2000
    focused_table = select_focused_passage_window(
        big_table,
        query="Total Consolidated Net Revenue FY26",
        max_chars=800,
    )
    assert len(focused_table) <= 800
    assert "| Segment | FY25 ($M) | FY26 ($M) |" in focused_table
    assert "|---|---|---|" in focused_table
    assert "$281,724" in focused_table

    # 4. Anchor-only bridge match (query lacks bridge term, anchor_terms supplies it)
    bridge_parent = (
        "\n\n".join(filler_paras)
        + "\n\nHKMA SPM LM-2 mandates a 100% minimum Liquidity Coverage Ratio HQLA buffer."
    )
    focused_bridge = select_focused_passage_window(
        bridge_parent,
        query="Apex Holdings counterparty profile",
        anchor_terms=["HKMA SPM LM-2", "Liquidity Coverage Ratio"],
        max_chars=800,
    )
    assert len(focused_bridge) <= 800
    assert "Liquidity Coverage Ratio" in focused_bridge


def test_graph_search_local_length_alignment_and_full_parent_hydration(tmp_path: Path) -> None:
    """Verify GraphSearcher emits ~child-sized focused windows while ParentStore hydrates full parents."""
    graph_store = SQLiteGraphStore(tmp_path / "graph_align.db")
    parent_store = ParentStore(tmp_path / "parents_align.db")
    try:
        filler = "\n\n".join(
            f"Section {i}: Historical regulatory preamble summarizing general committee charters "
            "and periodic filing calendars without specific liquidity thresholds."
            for i in range(16)
        )
        full_text = (
            "[HKMA SPM LM-2 | Section 4]\n"
            + filler
            + "\n\nHKMA SPM LM-2 enforces a strict 100% Liquidity Coverage Ratio HQLA buffer "
            "verified daily under stressed cash-outflow scenarios."
        )
        assert len(full_text) > 2400

        doc = _make_doc(
            "doc_lm2_long",
            "HKMA SPM LM-2 Full Guidance",
            full_text,
            company="HKMA",
        )
        pchunk = _make_parent(doc, 0, full_text)
        parent_store.upsert_documents([doc])
        parent_store.upsert_parents([pchunk])

        lm2 = GraphEntity(
            entity_id="regulation:hkma_spm_lm_2",
            name="HKMA SPM LM-2",
            entity_type="REGULATION",
            aliases=["hkma spm lm-2", "lm-2"],
        )
        lcr = GraphEntity(
            entity_id="financial_metric:liquidity_coverage_ratio",
            name="Liquidity Coverage Ratio",
            entity_type="FINANCIAL_METRIC",
            aliases=["liquidity coverage ratio", "lcr"],
        )
        graph_store.upsert_document_graph(
            doc.doc_id,
            [lm2, lcr],
            [
                GraphMention(
                    entity_id=lm2.entity_id, doc_id=doc.doc_id, parent_id=pchunk.parent_id
                ),
                GraphMention(
                    entity_id=lcr.entity_id, doc_id=doc.doc_id, parent_id=pchunk.parent_id
                ),
            ],
            [
                GraphRelation(
                    relation_id=make_relation_id(lm2.entity_id, "GOVERNS", lcr.entity_id),
                    source_id=lm2.entity_id,
                    target_id=lcr.entity_id,
                    relation_type="GOVERNS",
                    weight=1.5,
                    doc_ids=[doc.doc_id],
                    parent_ids=[pchunk.parent_id],
                )
            ],
        )

        searcher = GraphSearcher(
            config=GraphConfig(
                enabled=True,
                enable_entity_embeddings=False,
                local_window_chars=900,
            ),
            graph_store=graph_store,
            parent_store=parent_store,
        )
        cands, _, _ = searcher.search_local("HKMA SPM LM-2 Liquidity Coverage Ratio HQLA buffer")
        assert len(cands) == 1
        # child_text is aligned to <= local_window_chars AND captures the late-parent target fact
        assert len(cands[0]["child_text"]) <= 900
        assert "100% Liquidity Coverage Ratio HQLA buffer" in cands[0]["child_text"]
        assert cands[0]["child_text"].startswith("[HKMA SPM LM-2 | Section 4]\n")

        # Downstream reranker still hydrates the complete ~2,400+ char ParentChunk from ParentStore!
        reranker = RerankerPipeline(
            RerankerConfig(enabled=True, provider="lexical", final_top_k=3),
            parent_store=parent_store,
        )
        hydrated, _ = reranker.rerank_and_hydrate("HKMA SPM LM-2 Liquidity Coverage Ratio", cands)
        assert len(hydrated) == 1
        assert hydrated[0].parent_text == full_text
    finally:
        graph_store.close()
        parent_store.close()
