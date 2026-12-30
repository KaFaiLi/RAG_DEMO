"""Unit tests for WS4: financial synonyms, auto-filter, adaptive fusion, selective multi-query & temporal PPR."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from src.config import GraphConfig, QueryOptimizerConfig
from src.graph.canonicalizer import EntityCanonicalizer
from src.graph.store import SQLiteGraphStore
from src.indexing.bm25 import BM25SparseEncoder, hash_term
from src.indexing.entity_registry import get_default_registry
from src.indexing.parent_store import ParentStore
from src.indexing.synonym_registry import get_default_synonym_registry
from src.retrieval.graph_search import GraphSearcher
from src.retrieval.query_analyzer import (
    analyze_query,
    apply_soft_metadata_boost,
    build_hard_auto_filter,
    compute_adaptive_channel_weights,
)
from src.retrieval.query_optimizer import QueryOptimizer, _MultiQueryOutput
from src.schemas import (
    DocumentMetadata,
    GraphEntity,
    GraphMention,
    GraphRelation,
    ParentChunk,
    RawDocument,
)


def test_financial_synonym_expansion_query_only_and_downweighted() -> None:
    reg = get_default_synonym_registry()
    expansions = reg.expand_phrases("What was the LTV and AUM ratio?")
    assert "loan to value" in expansions
    assert "assets under management" in expansions

    enc = BM25SparseEncoder(query_synonym_weight=0.45, synonym_registry=reg)
    qvec = enc.encode_query("LTV ratio")
    assert qvec[hash_term("ltv")] == pytest.approx(1.0)
    assert qvec[hash_term("loan")] == pytest.approx(0.45)
    assert qvec[hash_term("value")] == pytest.approx(0.45)

    # Document vectors must NOT include synonym expansions
    dvec = enc.encode_document("Average LTV ratio was 60.8%")
    assert hash_term("loan") not in dvec

    # Serialization round-trips query_synonym_weight alongside query_bigram_weight
    restored = BM25SparseEncoder.from_dict(enc.to_dict())
    assert restored.query_synonym_weight == pytest.approx(0.45)


def test_query_analyzer_soft_boost_hard_filter_and_adaptive_weights() -> None:
    reg = get_default_registry()

    p_code = analyze_query("Under HKMA CA-G-5 Pillar 2 rules what is CET1 minimum?", reg)
    assert p_code.intent == "identifier_exact"
    assert "HKMA" in p_code.companies
    dw, sw, gw = compute_adaptive_channel_weights(
        p_code,
        base_dense=1.0,
        base_sparse=1.0,
        base_graph=0.6,
        top_anchor_score=1.5,
        min_anchor_confidence=0.35,
    )
    assert sw > dw
    assert gw == pytest.approx(0.6)

    # Low anchor score gates graph weight to 0.0
    _, _, gw_low = compute_adaptive_channel_weights(
        p_code,
        base_dense=1.0,
        base_sparse=1.0,
        base_graph=0.6,
        top_anchor_score=0.20,
        min_anchor_confidence=0.35,
    )
    assert gw_low == 0.0

    # Temporal single-entity query: soft boost promotes FY25 Q4 over FY26 Q4
    p_temp = analyze_query("What was Microsoft FY25 Q4 revenue?", reg)
    assert p_temp.intent == "temporal_entity"
    assert "fy25 q4" in p_temp.fiscal_periods
    cands = [
        {
            "child_id": "c26",
            "parent_id": "p26",
            "doc_id": "msft_fy26",
            "score": 0.030,
            "metadata": DocumentMetadata(
                doc_id="msft_fy26",
                title="MSFT FY26 Q4",
                company="Microsoft",
                fiscal_period="FY26 Q4",
                source_path="msft26.md",
            ),
        },
        {
            "child_id": "c25",
            "parent_id": "p25",
            "doc_id": "msft_fy25",
            "score": 0.028,
            "metadata": DocumentMetadata(
                doc_id="msft_fy25",
                title="MSFT FY25 Q4",
                company="Microsoft",
                fiscal_period="FY25 Q4",
                source_path="msft25.md",
            ),
        },
    ]
    boosted = apply_soft_metadata_boost(
        cands, p_temp, entity_registry=reg, company_weight=0.12, period_weight=0.15
    )
    assert boosted[0]["doc_id"] == "msft_fy25"
    assert boosted[0]["stage_scores"]["soft_boost_factor"] > 1.0
    assert boosted[1]["stage_scores"]["soft_boost_factor"] < 1.12

    hard_flt, applied = build_hard_auto_filter(p_temp, None, include_period=True)
    assert hard_flt is not None
    assert hard_flt.companies == ["Microsoft"]
    assert "fy25 q4" in (hard_flt.fiscal_periods or [])
    assert "companies" in applied


@pytest.mark.asyncio
async def test_selective_multi_query_and_async_optimizer() -> None:
    calls: list[str] = []

    class _StubOptLLM:
        def invoke(self, prompt_val: Any) -> AIMessage:
            calls.append("invoke")
            return AIMessage(content="Rewritten query")

        async def ainvoke(self, prompt_val: Any) -> AIMessage:
            calls.append("ainvoke")
            return AIMessage(content="Rewritten async query")

        def with_structured_output(self, _schema: Any) -> RunnableLambda[Any, Any]:
            def _run(_val: Any) -> _MultiQueryOutput:
                calls.append("structured")
                return _MultiQueryOutput(queries=["sub q1", "sub q2"])

            return RunnableLambda(_run)

    reg = get_default_registry()
    opt = QueryOptimizer(
        QueryOptimizerConfig(enable_rewriting=False, multi_query_mode="selective"),
        llm=_StubOptLLM(),  # type: ignore[arg-type]
        is_mock=False,
    )
    simple = analyze_query("What was Microsoft FY26 Q4 revenue?", reg)
    _, qs_simple, _ = await opt.aoptimize(
        "What was Microsoft FY26 Q4 revenue?", query_profile=simple
    )
    assert qs_simple == ["What was Microsoft FY26 Q4 revenue?"]
    assert calls == []

    comp = analyze_query("Compare Microsoft FY25 vs FY26 Q4 cloud revenue", reg)
    _, qs_comp, _ = await opt.aoptimize(
        "Compare Microsoft FY25 vs FY26 Q4 cloud revenue", query_profile=comp
    )
    assert len(qs_comp) == 3
    assert calls == ["structured"]


def test_temporal_edge_weighting_in_graph_ppr(tmp_path: Path) -> None:
    gstore = SQLiteGraphStore(tmp_path / "graph.db")
    pstore = ParentStore(tmp_path / "parents.db")
    try:
        # Two target entities linked to Microsoft via edges tagged with FY25 vs FY26
        msft = GraphEntity(entity_id="org:microsoft", name="Microsoft", entity_type="ORGANIZATION")
        seg25 = GraphEntity(
            entity_id="seg:legacy_cloud", name="Legacy Cloud", entity_type="PRODUCT_SEGMENT"
        )
        seg26 = GraphEntity(
            entity_id="seg:ai_foundry", name="AI Foundry", entity_type="PRODUCT_SEGMENT"
        )

        doc25 = RawDocument(
            doc_id="msft_fy25",
            content="Microsoft Legacy Cloud performance in FY25.",
            metadata=DocumentMetadata(
                doc_id="msft_fy25",
                title="MSFT FY25",
                company="Microsoft",
                fiscal_period="FY25",
                source_path="msft_fy25.md",
            ),
        )
        doc26 = RawDocument(
            doc_id="msft_fy26",
            content="Microsoft AI Foundry performance in FY26.",
            metadata=DocumentMetadata(
                doc_id="msft_fy26",
                title="MSFT FY26",
                company="Microsoft",
                fiscal_period="FY26",
                source_path="msft_fy26.md",
            ),
        )
        pstore.upsert_documents([doc25, doc26])
        pstore.upsert_parents(
            [
                ParentChunk(
                    parent_id="p25",
                    doc_id="msft_fy25",
                    parent_index=0,
                    text=doc25.content,
                    metadata=doc25.metadata,
                ),
                ParentChunk(
                    parent_id="p26",
                    doc_id="msft_fy26",
                    parent_index=0,
                    text=doc26.content,
                    metadata=doc26.metadata,
                ),
            ]
        )

        gstore.upsert_document_graph(
            doc_id="msft_fy25",
            entities=[msft, seg25],
            mentions=[
                GraphMention(entity_id="org:microsoft", doc_id="msft_fy25", parent_id="p25"),
                GraphMention(entity_id="seg:legacy_cloud", doc_id="msft_fy25", parent_id="p25"),
            ],
            relations=[
                GraphRelation(
                    relation_id="rel_fy25",
                    source_id="org:microsoft",
                    target_id="seg:legacy_cloud",
                    relation_type="REPORTS_METRIC",
                    weight=1.0,
                    doc_ids=["msft_fy25"],
                    parent_ids=["p25"],
                    fiscal_period="FY25",
                )
            ],
        )
        gstore.upsert_document_graph(
            doc_id="msft_fy26",
            entities=[msft, seg26],
            mentions=[
                GraphMention(entity_id="org:microsoft", doc_id="msft_fy26", parent_id="p26"),
                GraphMention(entity_id="seg:ai_foundry", doc_id="msft_fy26", parent_id="p26"),
            ],
            relations=[
                GraphRelation(
                    relation_id="rel_fy26",
                    source_id="org:microsoft",
                    target_id="seg:ai_foundry",
                    relation_type="REPORTS_METRIC",
                    weight=1.0,
                    doc_ids=["msft_fy26"],
                    parent_ids=["p26"],
                    fiscal_period="FY26",
                )
            ],
        )

        searcher = GraphSearcher(
            config=GraphConfig(
                enabled=True,
                enable_entity_embeddings=False,
                temporal_edge_boost=1.5,
                temporal_edge_decay=0.5,
            ),
            graph_store=gstore,
            parent_store=pstore,
            canonicalizer=EntityCanonicalizer(entity_registry=get_default_registry()),
            entity_registry=get_default_registry(),
        )
        hits_25, _, tr_25 = searcher.search_local("Microsoft FY25 segment performance")
        hits_26, _, tr_26 = searcher.search_local("Microsoft FY26 segment performance")
        assert hits_25[0]["doc_id"] == "msft_fy25"
        assert hits_26[0]["doc_id"] == "msft_fy26"
        assert tr_25.effective_weights["graph_anchor_score"] > 0.0
        assert tr_26.effective_weights["graph_anchor_score"] > 0.0
    finally:
        gstore.close()
        pstore.close()
