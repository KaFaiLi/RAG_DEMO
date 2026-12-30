"""Unit tests for dual-cut cutoff evaluation, typed bad cases, and channel diagnostics."""

from __future__ import annotations

from pathlib import Path

import pytest
from scripts.eval_diff import compare_eval_reports, format_eval_diff_markdown
from src.config import RerankerConfig
from src.evaluation.metrics import (
    compute_channel_diagnostics,
    compute_eval_report,
    context_precision_at_k,
)
from src.indexing.parent_store import ParentStore
from src.retrieval.reranker import RerankerPipeline
from src.schemas import (
    DocumentMetadata,
    ExpectedPassage,
    GoldenQuery,
    RetrievalResult,
    SearchTrace,
)


def _hit(
    doc_id: str,
    *,
    parent_id: str = "p1",
    child_text: str = "sample",
    parent_text: str = "sample",
    section: str | None = None,
    score: float = 0.8,
    calibrated: float | None = None,
) -> RetrievalResult:
    stage_scores: dict[str, float] = {}
    if calibrated is not None:
        stage_scores["rerank_calibrated_score"] = calibrated
    return RetrievalResult(
        child_id=f"{doc_id}_{parent_id}_c",
        parent_id=parent_id,
        doc_id=doc_id,
        child_text=child_text,
        parent_text=parent_text,
        score=score,
        source="reranked" if calibrated is not None else "hybrid_rrf",
        metadata=DocumentMetadata(
            doc_id=doc_id,
            title=doc_id,
            source_path=f"{doc_id}.md",
            section=section,
        ),
        stage_scores=stage_scores,
    )


def test_apply_serving_cutoff_and_dual_cut_metrics(tmp_path: Path) -> None:
    pstore = ParentStore(tmp_path / "pstore.db")
    try:
        reranker = RerankerPipeline(
            RerankerConfig(
                enabled=True,
                provider="lexical",
                final_top_k=5,
                min_relevance_score=0.25,
                score_drop_ratio=0.60,
                min_keep_top_k=1,
            ),
            parent_store=pstore,
        )
        hits = [
            _hit("doc_a", parent_id="pa", calibrated=0.90),
            _hit("doc_b", parent_id="pb", calibrated=0.50),
            _hit("doc_c", parent_id="pc", calibrated=0.20),
            _hit("doc_d", parent_id="pd", calibrated=0.10),
        ]
        serving = reranker.apply_serving_cutoff(hits, top_k=5)
        assert [h.doc_id for h in serving] == ["doc_a", "doc_b"]

        # Hard abstention when min_keep_top_k=0 and all calibrated scores < floor
        low_hits = [
            _hit("doc_x", parent_id="px", calibrated=0.12),
            _hit("doc_y", parent_id="py", calibrated=0.05),
        ]
        assert reranker.apply_serving_cutoff(low_hits, top_k=5, min_keep_top_k=0) == []
    finally:
        pstore.close()


def test_compute_eval_report_four_bad_case_types_and_unanswerable_isolation() -> None:
    queries = [
        # q1: doc_miss
        GoldenQuery(
            query_id="q_doc_miss",
            query="Missing document query",
            expected_doc_ids=["d_missing"],
            tags=["alpha"],
        ),
        # q2: passage_miss (right doc in top-5, wrong section; matching passage at rank 6)
        GoldenQuery(
            query_id="q_passage_miss",
            query="Specific section lookup",
            expected_doc_ids=["d_pass"],
            expected_passages=[
                ExpectedPassage(doc_id="d_pass", section="Capital Allocation", must_contain=["9.4"])
            ],
            tags=["alpha"],
        ),
        # q3: multi_doc_incomplete (1 of 2 expected docs in top-5)
        GoldenQuery(
            query_id="q_multi",
            query="Multi-hop query",
            expected_doc_ids=["d_m1", "d_m2"],
            tags=["multi_hop"],
        ),
        # q4: unanswerable rejected (max calibrated score < min_relevance_score)
        GoldenQuery(
            query_id="q_unans_ok",
            query="Microsoft FY29 Q4 revenue",
            expected_doc_ids=[],
            unanswerable=True,
            tags=["unanswerable"],
        ),
        # q5: unanswerable false positive (returned high-confidence distractor)
        GoldenQuery(
            query_id="q_unans_fp",
            query="Tesla Q4 2026 earnings",
            expected_doc_ids=[],
            unanswerable=True,
            tags=["unanswerable"],
        ),
    ]

    ranked_results = [
        [_hit("d_other", calibrated=0.5)],
        [
            _hit("d_pass", parent_id="p_wrong1", section="Overview", calibrated=0.8),
            _hit("d_o1", parent_id="po1", calibrated=0.7),
            _hit("d_o2", parent_id="po2", calibrated=0.6),
            _hit("d_o3", parent_id="po3", calibrated=0.5),
            _hit("d_o4", parent_id="po4", calibrated=0.4),
            _hit(
                "d_pass",
                parent_id="p_right",
                section="Capital Allocation",
                parent_text="Share repurchases $9.4B",
                calibrated=0.35,
            ),
        ],
        [_hit("d_m1", calibrated=0.9), _hit("d_noise", calibrated=0.5)],
        [_hit("d_noise", calibrated=0.10)],
        [_hit("d_noise", calibrated=0.75)],
    ]
    ranked_lists = [[h.doc_id for h in res] for res in ranked_results]
    serving_results = [res[:5] for res in ranked_results]
    traces = [
        SearchTrace(
            raw_query="q1",
            dense_doc_ids=["d_other"],
            sparse_doc_ids=["d_other"],
            rrf_doc_ids=["d_other"],
            rerank_doc_ids=["d_other"],
            rerank_applied=True,
        ),
        SearchTrace(
            raw_query="q2",
            dense_doc_ids=["d_pass"],
            sparse_doc_ids=["d_pass"],
            rrf_doc_ids=["d_pass"],
            pre_rerank_doc_ids=["d_pass"],
            rerank_doc_ids=["d_pass", "d_o1"],
            rerank_applied=True,
        ),
        SearchTrace(
            raw_query="q3",
            dense_doc_ids=["d_m1"],
            sparse_doc_ids=["d_m2"],
            rrf_doc_ids=["d_m1", "d_noise"],
            pre_rerank_doc_ids=["d_m1", "d_noise"],
            rerank_doc_ids=["d_m1", "d_noise"],
            rerank_applied=True,
        ),
        SearchTrace(raw_query="q4", rerank_applied=True),
        SearchTrace(raw_query="q5", rerank_applied=True),
    ]

    report, bad_cases = compute_eval_report(
        mode="hybrid_rerank",
        queries=queries,
        ranked_lists=ranked_lists,
        traces=traces,
        ranked_results=ranked_results,
        serving_results=serving_results,
        serving_top_k=5,
        min_relevance_score=0.25,
    )

    assert report.total_queries == 5
    assert report.answerable_queries == 3
    # Denominators use only the 3 answerable queries: HR@5 = 2/3
    assert report.hit_rate_at_k["HR@5"] == pytest.approx(2.0 / 3.0, abs=1e-4)
    assert report.bad_case_count == 1
    assert report.passage_bad_case_count == 1
    assert report.multi_doc_incomplete_count == 1
    assert report.unanswerable_false_positive_count == 1

    by_id = {bc.query_id: bc for bc in bad_cases}
    assert by_id["q_doc_miss"].failure_type == "doc_miss"
    assert by_id["q_passage_miss"].failure_type == "passage_miss"
    assert by_id["q_passage_miss"].passage_stage_attribution == "passage_reranker_demotion"
    assert by_id["q_multi"].failure_type == "multi_doc_incomplete"
    assert by_id["q_multi"].missing_doc_ids == ["d_m2"]
    assert by_id["q_unans_fp"].failure_type == "unanswerable_false_positive"
    assert "q_unans_ok" not in by_id

    assert report.cutoff_summary is not None
    assert report.cutoff_summary.unanswerable_count == 2
    assert report.cutoff_summary.unanswerable_rejection_rate == pytest.approx(0.5)
    assert report.slice_metrics["unanswerable"].unanswerable_rejection_rate == pytest.approx(0.5)


def test_channel_diagnostics_oracle_unique_and_regret() -> None:
    queries = [
        GoldenQuery(query_id="q1", query="dense only", expected_doc_ids=["d1"]),
        GoldenQuery(query_id="q2", query="sparse only", expected_doc_ids=["d2"]),
        GoldenQuery(query_id="q3", query="graph only", expected_doc_ids=["d3"]),
    ]
    traces = [
        SearchTrace(
            raw_query="q1",
            dense_doc_ids=["d1", "x"],
            sparse_doc_ids=["x"],
            graph_doc_ids=["x"],
            rrf_doc_ids=["d1", "x"],
            pre_rerank_doc_ids=["d1", "x"],
            rerank_doc_ids=["d1", "x"],
            rerank_applied=True,
        ),
        SearchTrace(
            raw_query="q2",
            dense_doc_ids=["x"],
            sparse_doc_ids=["d2", "x"],
            graph_doc_ids=["x"],
            rrf_doc_ids=["x", "x2", "x3", "x4", "x5", "d2"],  # fusion regret (outside top-5)
            pre_rerank_doc_ids=["x", "d2"],
            rerank_doc_ids=["x", "x2", "x3", "x4", "x5", "d2"],  # reranker regret
            rerank_applied=True,
        ),
        SearchTrace(
            raw_query="q3",
            dense_doc_ids=["x"],
            sparse_doc_ids=["x"],
            graph_doc_ids=["d3"],
            rrf_doc_ids=["d3", "x"],
            pre_rerank_doc_ids=["x"],  # pre_rerank cap regret
            rerank_doc_ids=["x"],
            rerank_applied=True,
        ),
    ]
    diag = compute_channel_diagnostics(queries, traces)
    assert diag.oracle_hr_at_5 == pytest.approx(1.0)
    assert diag.unique_hits_top10 == {"dense_only": 1, "sparse_only": 1, "graph_only": 1}
    assert diag.fusion_regret_count == 1
    assert diag.reranker_regret_count == 1
    assert diag.pre_rerank_cap_regret_count == 1


def test_context_precision_and_eval_diff_pbad_regression() -> None:
    hits = [_hit("d1"), _hit("d_noise"), _hit("d1"), _hit("d_noise2")]
    assert context_precision_at_k(
        hits, [h.doc_id for h in hits], {"d1"}, None, k=4
    ) == pytest.approx(0.5)

    base = {
        "hybrid_rerank": {
            "hit_rate_at_k": {"HR@1": 0.9, "HR@5": 1.0},
            "recall_at_k": {"R@5": 1.0},
            "mrr": 0.95,
            "ndcg_at_10": 0.95,
            "context_precision_at_5": 0.6,
            "bad_case_count": 0,
            "passage_bad_case_count": 0,
            "channel_diagnostics": {
                "oracle_hr_at_5": 1.0,
                "oracle_recall_at_5": 1.0,
                "oracle_recall_at_100": 1.0,
                "unique_hits_top10": {"dense_only": 0, "sparse_only": 1, "graph_only": 0},
                "fusion_regret_count": 0,
                "pre_rerank_cap_regret_count": 0,
                "reranker_regret_count": 0,
            },
        }
    }
    cur = {
        "hybrid_rerank": {
            **base["hybrid_rerank"],
            "passage_bad_case_count": 2,
        }
    }
    diff = compare_eval_reports(cur, base, tolerance=0.02)
    assert diff.passed is False
    assert any("PBad@5 increased" in r for r in diff.regressions)
    md = format_eval_diff_markdown(diff)
    assert "Channel Complementarity & Regret" in md
    assert "PBad@5" in md
