"""Offline Data Science & Security tests for P3 GraphRAG pre-filtered PPR, ACL tools, IDF & scoped extraction."""

from __future__ import annotations

from pathlib import Path

import pytest
from src.agent.tools import build_rag_tools
from src.config import AppConfig, GraphConfig, load_config
from src.graph.canonicalizer import EntityCanonicalizer, make_relation_id
from src.graph.extractor import HybridGraphExtractor
from src.graph.store import SQLiteGraphStore
from src.indexing.parent_store import ParentStore
from src.pipeline import EnterpriseRAGPipeline
from src.retrieval.graph_search import GraphSearcher
from src.schemas import (
    DocumentMetadata,
    GraphCommunity,
    GraphEntity,
    GraphMention,
    GraphRelation,
    ParentChunk,
    RawDocument,
    RetrievalFilter,
)


def _make_doc(
    doc_id: str,
    title: str,
    content: str,
    *,
    company: str | None = None,
    doc_type: str | None = "regulatory_report",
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


def _make_tmp_pipeline_config(tmp_path: Path) -> AppConfig:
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
                "collection_name": "test_p3_graph_ppr_col",
            },
            "reranker": {"provider": "lexical"},
            "graph": {
                "enabled": True,
                "storage_path": str(tmp_path / "graph_store.db"),
                "enable_llm_extraction": False,
                "enable_entity_embeddings": False,
                "community_min_size": 2,
                "community_resolutions": [1.0],
            },
        }
    )


def test_prefiltered_ppr_blocks_cross_tenant_hub_starvation_and_context_leakage(
    tmp_path: Path,
) -> None:
    """Pre-filtered PPR prevents 130 cross-tenant hub docs from starving tenant_a or leaking edges."""
    parent_store = ParentStore(tmp_path / "parents.db")
    graph_store = SQLiteGraphStore(tmp_path / "graph.db")
    try:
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
        hqla = GraphEntity(
            entity_id="financial_metric:high_quality_liquid_assets",
            name="High Quality Liquid Assets",
            entity_type="FINANCIAL_METRIC",
            aliases=["high quality liquid assets", "hqla"],
        )
        secret_project = GraphEntity(
            entity_id="product_segment:secret_project",
            name="Secret_Project",
            entity_type="PRODUCT_SEGMENT",
            aliases=["secret_project", "secret project"],
        )

        docs: list[RawDocument] = []
        parents: list[ParentChunk] = []

        # 130 high-weight tenant_b hub documents linking LM-2 -> LCR (exceeds top-120 slice cap)
        for i in range(130):
            doc_id = f"doc_b_{i}"
            body = f"Tenant B hub filing {i}: HKMA SPM LM-2 governs Liquidity Coverage Ratio (LCR)."
            if i == 0:
                body += " Confidential Secret_Project liquidity desk."
            doc = _make_doc(doc_id, f"Tenant B LM-2 Filing {i}", body, tenant_id="tenant_b")
            parent = _make_parent(doc, 0, body)
            docs.append(doc)
            parents.append(parent)

        # 1 tenant_a document linking LM-2 -> HQLA
        doc_a = _make_doc(
            "doc_a_0",
            "Tenant A LM-2 HQLA Policy",
            "Tenant A policy: HKMA SPM LM-2 governs High Quality Liquid Assets (HQLA) buffers.",
            tenant_id="tenant_a",
        )
        parent_a = _make_parent(doc_a, 0, doc_a.content)
        docs.append(doc_a)
        parents.append(parent_a)

        parent_store.upsert_documents(docs)
        parent_store.upsert_parents(parents)

        # Populate graph store per document
        for i in range(130):
            doc_id = f"doc_b_{i}"
            pid = f"{doc_id}_p_0000"
            doc_entities = [lm2, lcr]
            doc_mentions = [
                GraphMention(entity_id=lm2.entity_id, doc_id=doc_id, parent_id=pid),
                GraphMention(entity_id=lcr.entity_id, doc_id=doc_id, parent_id=pid),
            ]
            doc_relations = [
                GraphRelation(
                    relation_id=make_relation_id(lm2.entity_id, "GOVERNS", lcr.entity_id),
                    source_id=lm2.entity_id,
                    target_id=lcr.entity_id,
                    relation_type="GOVERNS",
                    weight=5.0,
                    doc_ids=[doc_id],
                    parent_ids=[pid],
                )
            ]
            if i == 0:
                doc_entities.append(secret_project)
                doc_mentions.append(
                    GraphMention(entity_id=secret_project.entity_id, doc_id=doc_id, parent_id=pid)
                )
                doc_relations.append(
                    GraphRelation(
                        relation_id=make_relation_id(
                            lm2.entity_id, "REFERENCES", secret_project.entity_id
                        ),
                        source_id=lm2.entity_id,
                        target_id=secret_project.entity_id,
                        relation_type="REFERENCES",
                        weight=4.0,
                        doc_ids=[doc_id],
                        parent_ids=[pid],
                    )
                )
            graph_store.upsert_document_graph(doc_id, doc_entities, doc_mentions, doc_relations)

        graph_store.upsert_document_graph(
            doc_a.doc_id,
            [lm2, hqla],
            [
                GraphMention(
                    entity_id=lm2.entity_id, doc_id=doc_a.doc_id, parent_id=parent_a.parent_id
                ),
                GraphMention(
                    entity_id=hqla.entity_id, doc_id=doc_a.doc_id, parent_id=parent_a.parent_id
                ),
            ],
            [
                GraphRelation(
                    relation_id=make_relation_id(lm2.entity_id, "GOVERNS", hqla.entity_id),
                    source_id=lm2.entity_id,
                    target_id=hqla.entity_id,
                    relation_type="GOVERNS",
                    weight=1.0,
                    doc_ids=[doc_a.doc_id],
                    parent_ids=[parent_a.parent_id],
                )
            ],
        )

        searcher = GraphSearcher(
            config=GraphConfig(enabled=True, enable_entity_embeddings=False),
            graph_store=graph_store,
            parent_store=parent_store,
        )

        candidates, graph_ctx, _trace = searcher.search_local(
            "HKMA SPM LM-2",
            filters=RetrievalFilter(tenant_id="tenant_a"),
            top_k=5,
        )

        # Tenant A document must rank #1 and never be starved by the 130 tenant_b hub documents
        assert len(candidates) == 1
        assert candidates[0]["doc_id"] == "doc_a_0"

        # GraphContext must never leak tenant_b-only entities or doc_ids
        sub_entity_ids = {e.entity_id for e in graph_ctx.subgraph_entities}
        sub_entity_names = {e.name for e in graph_ctx.subgraph_entities}
        assert secret_project.entity_id not in sub_entity_ids
        assert "Secret_Project" not in sub_entity_names
        assert lcr.entity_id not in sub_entity_ids
        assert lm2.entity_id in sub_entity_ids
        assert hqla.entity_id in sub_entity_ids

        assert graph_ctx.relations
        for rel in graph_ctx.relations:
            assert rel.source_id != secret_project.entity_id
            assert rel.target_id != secret_project.entity_id
            assert rel.source_id != lcr.entity_id
            assert rel.target_id != lcr.entity_id
            assert rel.doc_ids == ["doc_a_0"]

        # Impossible tenant filter must short-circuit cleanly with empty results and context
        empty_cands, empty_ctx, _ = searcher.search_local(
            "HKMA SPM LM-2",
            filters=RetrievalFilter(tenant_id="tenant_empty"),
            top_k=5,
        )
        assert empty_cands == []
        assert empty_ctx.anchor_entities == []
        assert empty_ctx.subgraph_entities == []
        assert empty_ctx.relations == []
        assert empty_ctx.communities == []
    finally:
        graph_store.close()
        parent_store.close()


def test_agent_graph_tools_enforce_acl_and_bypass_unauthorized_shortcut(tmp_path: Path) -> None:
    """Graph tools enforce ACL boundaries and find authorized 2-hop paths past secret shortcuts."""
    cfg = _make_tmp_pipeline_config(tmp_path)
    pipeline = EnterpriseRAGPipeline(cfg, enable_llm_components=False)
    try:
        ent_a = GraphEntity(
            entity_id="organization:entitya",
            name="EntityA",
            entity_type="ORGANIZATION",
            aliases=["entitya"],
        )
        ent_b = GraphEntity(
            entity_id="organization:entityb",
            name="EntityB",
            entity_type="ORGANIZATION",
            aliases=["entityb"],
        )
        ent_c = GraphEntity(
            entity_id="organization:entityc",
            name="EntityC",
            entity_type="ORGANIZATION",
            aliases=["entityc"],
        )
        ent_secret = GraphEntity(
            entity_id="organization:secretvault",
            name="SecretVault",
            entity_type="ORGANIZATION",
            aliases=["secretvault"],
        )

        doc_secret = _make_doc(
            "doc_secret",
            "Tenant B Secret Shortcut",
            "EntityA directly references EntityC and SecretVault in confidential tenant_b memo.",
            tenant_id="tenant_b",
            acl_groups=["executive"],
        )
        doc_a1 = _make_doc(
            "doc_a1",
            "Tenant A Hop 1",
            "EntityA references EntityB in approved analyst briefing.",
            tenant_id="tenant_a",
            acl_groups=["analyst"],
        )
        doc_a2 = _make_doc(
            "doc_a2",
            "Tenant A Hop 2",
            "EntityB governs EntityC under approved analyst oversight.",
            tenant_id="tenant_a",
            acl_groups=["analyst"],
        )

        docs = [doc_secret, doc_a1, doc_a2]
        parents = [_make_parent(d, 0, d.content) for d in docs]
        pipeline.parent_store.upsert_documents(docs)
        pipeline.parent_store.upsert_parents(parents)

        # Unauthorized 1-hop shortcut EntityA -> EntityC + secret-only neighbor EntityA -> SecretVault
        pipeline.graph_store.upsert_document_graph(
            doc_secret.doc_id,
            [ent_a, ent_c, ent_secret],
            [
                GraphMention(
                    entity_id=ent_a.entity_id,
                    doc_id=doc_secret.doc_id,
                    parent_id=parents[0].parent_id,
                ),
                GraphMention(
                    entity_id=ent_c.entity_id,
                    doc_id=doc_secret.doc_id,
                    parent_id=parents[0].parent_id,
                ),
                GraphMention(
                    entity_id=ent_secret.entity_id,
                    doc_id=doc_secret.doc_id,
                    parent_id=parents[0].parent_id,
                ),
            ],
            [
                GraphRelation(
                    relation_id=make_relation_id(ent_a.entity_id, "REFERENCES", ent_c.entity_id),
                    source_id=ent_a.entity_id,
                    target_id=ent_c.entity_id,
                    relation_type="REFERENCES",
                    weight=2.0,
                    doc_ids=[doc_secret.doc_id],
                    parent_ids=[parents[0].parent_id],
                ),
                GraphRelation(
                    relation_id=make_relation_id(
                        ent_a.entity_id, "REFERENCES", ent_secret.entity_id
                    ),
                    source_id=ent_a.entity_id,
                    target_id=ent_secret.entity_id,
                    relation_type="REFERENCES",
                    weight=2.0,
                    doc_ids=[doc_secret.doc_id],
                    parent_ids=[parents[0].parent_id],
                ),
            ],
        )

        # Authorized 2-hop path: EntityA -> EntityB (doc_a1) -> EntityC (doc_a2)
        pipeline.graph_store.upsert_document_graph(
            doc_a1.doc_id,
            [ent_a, ent_b],
            [
                GraphMention(
                    entity_id=ent_a.entity_id,
                    doc_id=doc_a1.doc_id,
                    parent_id=parents[1].parent_id,
                ),
                GraphMention(
                    entity_id=ent_b.entity_id,
                    doc_id=doc_a1.doc_id,
                    parent_id=parents[1].parent_id,
                ),
            ],
            [
                GraphRelation(
                    relation_id=make_relation_id(ent_a.entity_id, "REFERENCES", ent_b.entity_id),
                    source_id=ent_a.entity_id,
                    target_id=ent_b.entity_id,
                    relation_type="REFERENCES",
                    weight=1.0,
                    doc_ids=[doc_a1.doc_id],
                    parent_ids=[parents[1].parent_id],
                )
            ],
        )
        pipeline.graph_store.upsert_document_graph(
            doc_a2.doc_id,
            [ent_b, ent_c],
            [
                GraphMention(
                    entity_id=ent_b.entity_id,
                    doc_id=doc_a2.doc_id,
                    parent_id=parents[2].parent_id,
                ),
                GraphMention(
                    entity_id=ent_c.entity_id,
                    doc_id=doc_a2.doc_id,
                    parent_id=parents[2].parent_id,
                ),
            ],
            [
                GraphRelation(
                    relation_id=make_relation_id(ent_b.entity_id, "GOVERNS", ent_c.entity_id),
                    source_id=ent_b.entity_id,
                    target_id=ent_c.entity_id,
                    relation_type="GOVERNS",
                    weight=1.0,
                    doc_ids=[doc_a2.doc_id],
                    parent_ids=[parents[2].parent_id],
                )
            ],
        )

        security_filter = RetrievalFilter(tenant_id="tenant_a", acl_groups=["analyst"])
        tools_by_name = {
            t.name: t for t in build_rag_tools(pipeline, security_filter=security_filter)
        }

        # find_entity_path must bypass unauthorized 1-hop shortcut and discover 2-hop authorized path
        path_out = tools_by_name["find_entity_path"].invoke(
            {"source_entity": "EntityA", "target_entity": "EntityC", "max_hops": 3}
        )
        assert "Shortest Path (2 hop(s))" in path_out
        assert "EntityA" in path_out
        assert "EntityB" in path_out
        assert "EntityC" in path_out
        assert "doc_a1" in path_out
        assert "doc_a2" in path_out
        assert "doc_secret" not in path_out

        # explore_entity_graph must hide doc_secret and secret-only neighbors
        explore_out = tools_by_name["explore_entity_graph"].invoke(
            {"entity_id_or_name": "EntityA", "hops": 2}
        )
        assert "EntityB" in explore_out
        assert "doc_a1" in explore_out
        assert "doc_secret" not in explore_out
        assert "SecretVault" not in explore_out
        assert ent_secret.entity_id not in explore_out

        # resolve_graph_entity must hide secret-only entities and scope doc counts
        resolve_secret = tools_by_name["resolve_graph_entity"].invoke({"query": "SecretVault"})
        assert "No accessible knowledge graph entities" in resolve_secret
        assert ent_secret.entity_id not in resolve_secret

        resolve_a = tools_by_name["resolve_graph_entity"].invoke({"query": "EntityA"})
        assert ent_a.entity_id in resolve_a
        assert "docs=1" in resolve_a
        assert "doc_secret" not in resolve_a
    finally:
        pipeline.close()


def test_search_global_sanitizes_mixed_tenant_communities(tmp_path: Path) -> None:
    """Global search sanitizes mixed-tenant community summaries, titles, entities, and doc_ids."""
    parent_store = ParentStore(tmp_path / "parents.db")
    graph_store = SQLiteGraphStore(tmp_path / "graph.db")
    try:
        doc_a = _make_doc(
            "doc_a",
            "PublicBeta Liquidity Cluster",
            "PublicBeta liquidity cluster framework and treasury controls for tenant A.",
            tenant_id="tenant_a",
        )
        doc_secret = _make_doc(
            "doc_secret",
            "SecretAlpha Confidential Cluster",
            "SecretAlpha confidential liquidity cluster reserve memo for tenant B.",
            tenant_id="tenant_b",
        )
        parent_a = _make_parent(doc_a, 0, doc_a.content)
        parent_secret = _make_parent(doc_secret, 0, doc_secret.content)
        parent_store.upsert_documents([doc_a, doc_secret])
        parent_store.upsert_parents([parent_a, parent_secret])

        pub_beta = GraphEntity(
            entity_id="organization:publicbeta",
            name="PublicBeta",
            entity_type="ORGANIZATION",
            aliases=["publicbeta"],
        )
        sec_alpha = GraphEntity(
            entity_id="organization:secretalpha",
            name="SecretAlpha",
            entity_type="ORGANIZATION",
            aliases=["secretalpha"],
        )

        graph_store.upsert_document_graph(
            doc_a.doc_id,
            [pub_beta],
            [
                GraphMention(
                    entity_id=pub_beta.entity_id,
                    doc_id=doc_a.doc_id,
                    parent_id=parent_a.parent_id,
                )
            ],
            [],
        )
        graph_store.upsert_document_graph(
            doc_secret.doc_id,
            [sec_alpha],
            [
                GraphMention(
                    entity_id=sec_alpha.entity_id,
                    doc_id=doc_secret.doc_id,
                    parent_id=parent_secret.parent_id,
                )
            ],
            [],
        )

        mixed_comm = GraphCommunity(
            community_id="comm_l0_mixed",
            level=0,
            title="Liquidity Cluster: SecretAlpha and PublicBeta",
            summary="Contains SecretAlpha and PublicBeta liquidity cluster benchmarks.",
            entity_ids=[sec_alpha.entity_id, pub_beta.entity_id],
            top_entities=["SecretAlpha", "PublicBeta"],
            doc_ids=["doc_a", "doc_secret"],
            size=2,
            rank_score=1.0,
        )
        graph_store.replace_communities([mixed_comm])

        searcher = GraphSearcher(
            config=GraphConfig(
                enabled=True,
                enable_communities=True,
                enable_entity_embeddings=False,
            ),
            graph_store=graph_store,
            parent_store=parent_store,
        )

        candidates, graph_ctx, _trace = searcher.search_global(
            "liquidity cluster",
            filters=RetrievalFilter(tenant_id="tenant_a"),
        )

        assert len(candidates) == 1
        assert candidates[0]["doc_id"] == "doc_a"
        assert len(graph_ctx.communities) == 1

        sanitized = graph_ctx.communities[0]
        assert sanitized.doc_ids == ["doc_a"]
        assert "SecretAlpha" not in sanitized.summary
        assert "SecretAlpha" not in sanitized.title
        assert "SecretAlpha" not in sanitized.top_entities
        assert "SecretAlpha" not in str(candidates[0]["child_text"])
        assert "PublicBeta" in sanitized.top_entities
        assert sanitized.entity_ids == [pub_beta.entity_id]
    finally:
        graph_store.close()
        parent_store.close()


def test_entity_idf_single_doc_floor_and_specific_bridge_outranks_ubiquitous_hub(
    tmp_path: Path,
) -> None:
    """Verify IDF floor=1.0 on N=1 corpus and rare typed bridge outranking ubiquitous hub on N=12."""
    # Part 1: Single-document corpus (N=1, df=1) must keep strictly positive score (IDF floor=1.0)
    single_dir = tmp_path / "single"
    single_dir.mkdir(parents=True)
    single_parents = ParentStore(single_dir / "parents.db")
    single_graph = SQLiteGraphStore(single_dir / "graph.db")
    try:
        doc_only = _make_doc(
            "doc_only",
            "HKMA CA-G-5 Standalone",
            "HKMA issued CA-G-5 supervisory review guidance on capital adequacy.",
        )
        p_only = _make_parent(doc_only, 0, doc_only.content)
        single_parents.upsert_documents([doc_only])
        single_parents.upsert_parents([p_only])

        hkma = GraphEntity(
            entity_id="regulator:hkma",
            name="HKMA",
            entity_type="REGULATOR",
            aliases=["hkma"],
        )
        cag5 = GraphEntity(
            entity_id="regulation:hkma_spm_ca_g_5",
            name="HKMA SPM CA-G-5",
            entity_type="REGULATION",
            aliases=["hkma spm ca-g-5", "ca-g-5"],
        )
        single_graph.upsert_document_graph(
            doc_only.doc_id,
            [hkma, cag5],
            [
                GraphMention(
                    entity_id=hkma.entity_id, doc_id=doc_only.doc_id, parent_id=p_only.parent_id
                ),
                GraphMention(
                    entity_id=cag5.entity_id, doc_id=doc_only.doc_id, parent_id=p_only.parent_id
                ),
            ],
            [
                GraphRelation(
                    relation_id=make_relation_id(
                        hkma.entity_id, "ISSUED_GUIDANCE_ON", cag5.entity_id
                    ),
                    source_id=hkma.entity_id,
                    target_id=cag5.entity_id,
                    relation_type="ISSUED_GUIDANCE_ON",
                    weight=1.2,
                    doc_ids=[doc_only.doc_id],
                    parent_ids=[p_only.parent_id],
                )
            ],
        )

        single_searcher = GraphSearcher(
            config=GraphConfig(enabled=True, enable_entity_embeddings=False),
            graph_store=single_graph,
            parent_store=single_parents,
        )
        single_cands, _, _ = single_searcher.search_local("HKMA CA-G-5", top_k=3)
        assert len(single_cands) == 1
        assert single_cands[0]["doc_id"] == "doc_only"
        assert float(single_cands[0]["score"]) > 0.0
    finally:
        single_graph.close()
        single_parents.close()

    # Part 2: Multi-document corpus (N=12) — rare CA-G-5 bridge outranks ubiquitous Microsoft hub
    multi_dir = tmp_path / "multi"
    multi_dir.mkdir(parents=True)
    multi_parents = ParentStore(multi_dir / "parents.db")
    multi_graph = SQLiteGraphStore(multi_dir / "graph.db")
    try:
        msft = GraphEntity(
            entity_id="organization:microsoft",
            name="Microsoft",
            entity_type="ORGANIZATION",
            aliases=["microsoft", "msft"],
        )
        hkma = GraphEntity(
            entity_id="regulator:hkma",
            name="HKMA",
            entity_type="REGULATOR",
            aliases=["hkma"],
        )
        cag5 = GraphEntity(
            entity_id="regulation:hkma_spm_ca_g_5",
            name="HKMA SPM CA-G-5",
            entity_type="REGULATION",
            aliases=["hkma spm ca-g-5", "ca-g-5"],
        )

        docs: list[RawDocument] = []
        parents: list[ParentChunk] = []

        # 10 generic Microsoft documents linked only via CO_MENTIONED_WITH generic metrics
        generic_metrics: list[GraphEntity] = []
        for i in range(10):
            metric = GraphEntity(
                entity_id=f"financial_metric:generic_metric_{i}",
                name=f"Generic Metric {i}",
                entity_type="FINANCIAL_METRIC",
                aliases=[f"generic metric {i}"],
            )
            generic_metrics.append(metric)
            doc = _make_doc(
                f"doc_msft_{i}",
                f"Microsoft Generic Update {i}",
                f"Microsoft quarterly filing {i} mentioning Generic Metric {i}.",
                company="Microsoft",
            )
            docs.append(doc)
            parents.append(_make_parent(doc, 0, doc.content))

        # 2 CA-G-5 documents: 1 Microsoft+CA-G-5 bridge doc and 1 HKMA+CA-G-5 regulatory doc
        doc_bridge = _make_doc(
            "doc_bridge_cag5",
            "Microsoft CA-G-5 Cloud Compliance Review",
            "Microsoft references HKMA SPM CA-G-5 supervisory review guidance issued by HKMA.",
            company="Microsoft",
        )
        doc_cag5_reg = _make_doc(
            "doc_reg_cag5",
            "HKMA CA-G-5 Circular",
            "HKMA issued HKMA SPM CA-G-5 Pillar 2 capital adequacy guidance.",
            company="HKMA",
        )
        docs.extend([doc_bridge, doc_cag5_reg])
        parents.extend(
            [
                _make_parent(doc_bridge, 0, doc_bridge.content),
                _make_parent(doc_cag5_reg, 0, doc_cag5_reg.content),
            ]
        )
        assert len(docs) == 12

        multi_parents.upsert_documents(docs)
        multi_parents.upsert_parents(parents)

        for i in range(10):
            doc_id = f"doc_msft_{i}"
            pid = f"{doc_id}_p_0000"
            metric = generic_metrics[i]
            multi_graph.upsert_document_graph(
                doc_id,
                [msft, metric],
                [
                    GraphMention(entity_id=msft.entity_id, doc_id=doc_id, parent_id=pid),
                    GraphMention(entity_id=metric.entity_id, doc_id=doc_id, parent_id=pid),
                ],
                [
                    GraphRelation(
                        relation_id=make_relation_id(
                            metric.entity_id, "CO_MENTIONED_WITH", msft.entity_id
                        ),
                        source_id=metric.entity_id,
                        target_id=msft.entity_id,
                        relation_type="CO_MENTIONED_WITH",
                        weight=1.0,
                        doc_ids=[doc_id],
                        parent_ids=[pid],
                    )
                ],
            )

        bridge_pid = f"{doc_bridge.doc_id}_p_0000"
        multi_graph.upsert_document_graph(
            doc_bridge.doc_id,
            [msft, hkma, cag5],
            [
                GraphMention(
                    entity_id=msft.entity_id, doc_id=doc_bridge.doc_id, parent_id=bridge_pid
                ),
                GraphMention(
                    entity_id=hkma.entity_id, doc_id=doc_bridge.doc_id, parent_id=bridge_pid
                ),
                GraphMention(
                    entity_id=cag5.entity_id, doc_id=doc_bridge.doc_id, parent_id=bridge_pid
                ),
            ],
            [
                GraphRelation(
                    relation_id=make_relation_id(msft.entity_id, "REFERENCES", cag5.entity_id),
                    source_id=msft.entity_id,
                    target_id=cag5.entity_id,
                    relation_type="REFERENCES",
                    weight=1.0,
                    doc_ids=[doc_bridge.doc_id],
                    parent_ids=[bridge_pid],
                ),
                GraphRelation(
                    relation_id=make_relation_id(
                        hkma.entity_id, "ISSUED_GUIDANCE_ON", cag5.entity_id
                    ),
                    source_id=hkma.entity_id,
                    target_id=cag5.entity_id,
                    relation_type="ISSUED_GUIDANCE_ON",
                    weight=1.2,
                    doc_ids=[doc_bridge.doc_id],
                    parent_ids=[bridge_pid],
                ),
            ],
        )

        reg_pid = f"{doc_cag5_reg.doc_id}_p_0000"
        multi_graph.upsert_document_graph(
            doc_cag5_reg.doc_id,
            [hkma, cag5],
            [
                GraphMention(
                    entity_id=hkma.entity_id, doc_id=doc_cag5_reg.doc_id, parent_id=reg_pid
                ),
                GraphMention(
                    entity_id=cag5.entity_id, doc_id=doc_cag5_reg.doc_id, parent_id=reg_pid
                ),
            ],
            [
                GraphRelation(
                    relation_id=make_relation_id(
                        hkma.entity_id, "ISSUED_GUIDANCE_ON", cag5.entity_id
                    ),
                    source_id=hkma.entity_id,
                    target_id=cag5.entity_id,
                    relation_type="ISSUED_GUIDANCE_ON",
                    weight=1.2,
                    doc_ids=[doc_cag5_reg.doc_id],
                    parent_ids=[reg_pid],
                )
            ],
        )

        multi_searcher = GraphSearcher(
            config=GraphConfig(enabled=True, enable_entity_embeddings=False),
            graph_store=multi_graph,
            parent_store=multi_parents,
        )
        cands, _, _ = multi_searcher.search_local("Microsoft CA-G-5", top_k=5)
        assert cands
        assert cands[0]["doc_id"] == "doc_bridge_cag5"
        assert float(cands[0]["score"]) > float(cands[-1]["score"])
    finally:
        multi_graph.close()
        multi_parents.close()


def test_subsection_and_list_scoped_deterministic_extraction_prevents_cross_slide_cliques() -> None:
    """Subsection & list-scoped extraction blocks cross-slide cliques and calibrates primary_org."""
    content = (
        "## Slide 2\n\n"
        "HKMA issued CA-G-5 guidance on Pillar 2 capital.\n\n"
        "## Slide 5\n\n"
        "1. JPMorgan Chase bilateral repo line facility review under stress testing.\n"
        "2. BlackRock Aladdin technology fee integration.\n\n"
        "## Slide 6\n\n"
        "Operating income and Cloud revenue expanded:\n\n"
        "| Metric | FY25 ($B) | FY26 ($B) |\n"
        "|---|---:|---:|\n"
        "| Operating Income | 109.4 | 128.5 |\n"
    )
    cover_text = "## Slide 1\n\nExecutive summary overview."
    doc = _make_doc(
        "msft_packed_slides",
        "Microsoft Executive Deck",
        f"{cover_text}\n\n{content}",
        company="Microsoft",
        doc_type="presentation",
    )
    cover_parent = _make_parent(doc, 0, cover_text)
    parent = _make_parent(doc, 1, content)

    canon = EntityCanonicalizer()
    extractor = HybridGraphExtractor(GraphConfig(), canonicalizer=canon)
    payload = extractor.extract_deterministic(doc, [cover_parent, parent])

    hkma_id = canon.canonicalize("HKMA").entity_id
    cag5_id = canon.canonicalize("CA-G-5").entity_id
    jpm_id = canon.canonicalize("JPMorgan Chase").entity_id
    blk_id = canon.canonicalize("BlackRock").entity_id
    msft_id = canon.canonicalize("Microsoft").entity_id
    op_inc_id = canon.canonicalize("Operating Income").entity_id

    rel_pairs = {(r.source_id, r.target_id) for r in payload.relations}
    undirected_pairs = {frozenset({r.source_id, r.target_id}) for r in payload.relations}

    # Slide 2: HKMA links to CA-G-5
    assert (hkma_id, cag5_id) in rel_pairs
    assert any(
        r.source_id == hkma_id
        and r.target_id == cag5_id
        and r.relation_type == "ISSUED_GUIDANCE_ON"
        for r in payload.relations
    )

    # Cross-slide isolation: CA-G-5 (Slide 2) has ZERO relation to JPMorgan Chase or BlackRock (Slide 5)
    assert frozenset({cag5_id, jpm_id}) not in undirected_pairs
    assert frozenset({cag5_id, blk_id}) not in undirected_pairs

    # List-item isolation: item 1 (JPMorgan Chase) has ZERO relation to item 2 (BlackRock)
    assert frozenset({jpm_id, blk_id}) not in undirected_pairs

    # Explicit subject on Slide 2 (HKMA) must NOT falsely attach primary_org (Microsoft) to CA-G-5
    assert frozenset({msft_id, cag5_id}) not in undirected_pairs

    # Subjectless Slide 6 anchors primary_org (Microsoft) to Operating Income with calibrated confidence 0.55
    assert any(
        r.source_id == msft_id and r.target_id == op_inc_id and r.relation_type == "REPORTED_METRIC"
        for r in payload.relations
    )
    msft_mentions = [
        m for m in payload.mentions if m.entity_id == msft_id and m.parent_id == parent.parent_id
    ]
    assert len(msft_mentions) == 1
    assert msft_mentions[0].confidence == pytest.approx(0.55)

    # Zero CO_MENTIONED_WITH spam anywhere in the extracted relations
    assert not any(r.relation_type == "CO_MENTIONED_WITH" for r in payload.relations)
