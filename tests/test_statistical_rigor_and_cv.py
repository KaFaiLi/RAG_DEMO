"""Offline tests for BH-FDR rigor, MDE power diagnostics, calibration eval & nested CV tuning."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path
from typing import Any

import pytest
from scripts.eval_diff import (
    compare_agent_eval_reports,
    compare_eval_reports,
    format_agent_eval_diff_markdown,
    format_eval_diff_markdown,
)
from scripts.tune_retrieval import (
    NestedCVSummary,
    _run_cv_or_holdout,
    _SplitEval,
    iterative_stratified_kfold,
    tune_calibrate,
    tune_cutoff,
    tune_fusion,
)
from scripts.tune_retrieval import main as tune_main
from src.evaluation.metrics import (
    benjamini_hochberg_adjust,
    compute_eval_report,
    estimate_min_detectable_effect,
    paired_bootstrap_ci,
)
from src.retrieval.calibration import PlattCalibrator, load_calibrator_for_provider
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
    parent_id: str = "p0",
    section: str | None = None,
    text: str = "sample text",
    calibrated: float | None = None,
) -> RetrievalResult:
    stage_scores: dict[str, float] = {}
    if calibrated is not None:
        stage_scores["rerank_calibrated_score"] = calibrated
    return RetrievalResult(
        child_id=f"{doc_id}_{parent_id}_c",
        parent_id=parent_id,
        doc_id=doc_id,
        child_text=text,
        parent_text=text,
        score=calibrated if calibrated is not None else 0.5,
        source="reranked" if calibrated is not None else "hybrid_rrf",
        metadata=DocumentMetadata(
            doc_id=doc_id,
            title=doc_id,
            source_path=f"{doc_id}.md",
            section=section,
        ),
        stage_scores=stage_scores,
    )


def _make_tiny_corpus(tmp_path: Path) -> tuple[Path, list[GoldenQuery]]:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir(parents=True, exist_ok=True)
    docs = {
        "alpha_fy26_q4.md": (
            "# Alpha Financial Highlights\n\n"
            "Alpha Corp FY26 Q4 cloud revenue reached $48.5 billion with operating margin 42.1%.\n"
        ),
        "beta_liquidity_2026.md": (
            "# Beta Bank Liquidity Ratio\n\n"
            "Beta Bank reported Basel III LCR of 168.0% and NSFR of 135.4% in Q3 2026.\n"
        ),
        "gamma_capital_plan.md": (
            "# Gamma Capital Allocation\n\n"
            "Gamma Holdings completed $6.2 billion in share repurchases and $1.8 billion in dividends.\n"
        ),
        "delta_risk_memo.md": (
            "# Delta Credit Risk Committee\n\n"
            "Delta Treasury set bilateral repo counterparty limits under CET1 stress ratio 13.4%.\n"
        ),
    }
    for fname, body in docs.items():
        (corpus_dir / fname).write_text(body, encoding="utf-8")

    queries = [
        GoldenQuery(
            query_id="tq1",
            query="Alpha Corp FY26 Q4 cloud revenue and operating margin",
            expected_doc_ids=["alpha_fy26_q4"],
            tags=["alpha", "financials"],
        ),
        GoldenQuery(
            query_id="tq2",
            query="Beta Bank Basel III LCR and NSFR liquidity ratio",
            expected_doc_ids=["beta_liquidity_2026"],
            tags=["beta", "regulatory"],
        ),
        GoldenQuery(
            query_id="tq3",
            query="Gamma Holdings share repurchases and dividends capital allocation",
            expected_doc_ids=["gamma_capital_plan"],
            tags=["gamma", "financials"],
        ),
        GoldenQuery(
            query_id="tq4",
            query="Delta Treasury bilateral repo counterparty CET1 stress ratio",
            expected_doc_ids=["delta_risk_memo"],
            tags=["delta", "regulatory"],
        ),
        GoldenQuery(
            query_id="tq5",
            query="SpaceX Mars propellant depot lunar landing fee schedule 2031",
            expected_doc_ids=[],
            unanswerable=True,
            tags=["unanswerable"],
        ),
        GoldenQuery(
            query_id="tq6",
            query="Nintendo Switch 4 OLED factory yield in Osaka Q4 2030",
            expected_doc_ids=[],
            unanswerable=True,
            tags=["unanswerable"],
        ),
    ]
    return corpus_dir, queries


# ---------------------------------------------------------------------------
# 1. Benjamini-Hochberg FDR & Minimum Detectable Effect (MDE)
# ---------------------------------------------------------------------------


def test_benjamini_hochberg_adjust_exact_values_and_edge_cases() -> None:
    assert benjamini_hochberg_adjust([]) == []
    assert benjamini_hochberg_adjust([0.0]) == [0.0]
    assert benjamini_hochberg_adjust([1.0]) == [1.0]

    # Strictly increasing raw values: [0.001*4/1, 0.01*4/2, 0.04*4/3, 0.20*4/4]
    q_inc = benjamini_hochberg_adjust([0.001, 0.01, 0.04, 0.20])
    assert q_inc == pytest.approx([0.004, 0.02, 0.16 / 3.0, 0.20])

    # Unsorted with right-to-left step-up monotonicity clamping:
    # sorted: (0.005, r=1 -> 0.02), (0.01, r=2 -> 0.02), (0.03, r=3 -> 0.04), (0.04, r=4 -> 0.04)
    q_unsorted = benjamini_hochberg_adjust([0.01, 0.04, 0.03, 0.005])
    assert q_unsorted == pytest.approx([0.02, 0.04, 0.04, 0.02])

    # Ties: [0.02, 0.02, 0.05] -> raw [0.06, 0.03, 0.05] -> monotonic [0.03, 0.03, 0.05]
    q_ties = benjamini_hochberg_adjust([0.02, 0.02, 0.05])
    assert q_ties == pytest.approx([0.03, 0.03, 0.05])

    # Upper clamping at 1.0 & monotonicity preservation
    raw = [0.60, 0.01, 0.80, 0.04, 0.02]
    adj = benjamini_hochberg_adjust(raw)
    assert all(0.0 <= q <= 1.0 for q in adj)
    for i, pi in enumerate(raw):
        for j, pj in enumerate(raw):
            if pi <= pj:
                assert adj[i] <= adj[j] + 1e-12


def test_estimate_mde_and_paired_bootstrap_underpowered_flags() -> None:
    assert estimate_min_detectable_effect([]) is None
    assert estimate_min_detectable_effect([0.2]) is None
    assert estimate_min_detectable_effect([0.25, 0.25, 0.25]) == 0.0

    deltas = [0.1, 0.2, 0.0, 0.3, 0.1, 0.2, 0.0, 0.1, 0.2, 0.3]
    mean_d = sum(deltas) / len(deltas)
    s_d = math.sqrt(sum((d - mean_d) ** 2 for d in deltas) / (len(deltas) - 1))
    norm = statistics.NormalDist()
    expected_mde = round(
        (norm.inv_cdf(0.975) + norm.inv_cdf(0.80)) * s_d / math.sqrt(len(deltas)), 4
    )
    assert estimate_min_detectable_effect(deltas) == pytest.approx(expected_mde)

    with pytest.raises(ValueError, match="alpha"):
        estimate_min_detectable_effect(deltas, alpha=1.5)
    with pytest.raises(ValueError, match="power"):
        estimate_min_detectable_effect(deltas, power=0.0)

    # Underpowered when n < 15
    ci_small = paired_bootstrap_ci([0.8 + d for d in deltas], [0.8] * 10, n_boot=300, seed=42)
    assert ci_small.underpowered is True
    assert ci_small.mde_80 == pytest.approx(expected_mde)

    # Empty & singleton
    ci_empty = paired_bootstrap_ci([], [])
    assert ci_empty.underpowered is True
    assert ci_empty.mde_80 is None
    ci_one = paired_bootstrap_ci([1.0], [0.5])
    assert ci_one.underpowered is True
    assert ci_one.mde_80 is None

    # Adequately powered when n >= 15
    cur_16 = [0.9 if i % 2 == 0 else 0.7 for i in range(16)]
    base_16 = [0.5] * 16
    ci_large = paired_bootstrap_ci(cur_16, base_16, n_boot=300, seed=42)
    assert ci_large.underpowered is False
    assert ci_large.mde_80 is not None
    assert ci_large.mde_80 > 0.0


# ---------------------------------------------------------------------------
# 2. Calibration Metrics, Abstention Floor & Low-Power Slices in EvalReport
# ---------------------------------------------------------------------------


def test_compute_eval_report_populates_calibration_abstention_floor_and_low_power() -> None:
    # 16 queries with tag "big_slice" (low_power=False) and 3 with "small_slice" (low_power=True)
    # including 2 unanswerable queries to exercise answerability AUROC & abstention_score_floor.
    queries: list[GoldenQuery] = []
    ranked_results: list[list[RetrievalResult]] = []
    traces: list[SearchTrace] = []

    for i in range(14):
        tags = ["big_slice"] + (["small_slice"] if i < 2 else [])
        if i == 0:
            queries.append(
                GoldenQuery(
                    query_id=f"qa_{i}",
                    query=f"Answerable passage query {i}",
                    expected_doc_ids=[f"d_{i}"],
                    expected_passages=[
                        ExpectedPassage(doc_id=f"d_{i}", section="Highlights", must_contain=["ok"])
                    ],
                    tags=tags,
                )
            )
            ranked_results.append(
                [
                    _hit(
                        f"d_{i}",
                        parent_id="p_hit",
                        section="Highlights",
                        text="ok",
                        calibrated=0.88,
                    ),
                    _hit(
                        f"d_{i}",
                        parent_id="p_wrong",
                        section="Footer",
                        text="nope",
                        calibrated=0.22,
                    ),
                ]
            )
        else:
            queries.append(
                GoldenQuery(
                    query_id=f"qa_{i}",
                    query=f"Answerable query {i}",
                    expected_doc_ids=[f"d_{i}"],
                    tags=tags,
                )
            )
            ranked_results.append(
                [
                    _hit(f"d_{i}", parent_id="p1", calibrated=0.85),
                    _hit(f"noise_{i}", parent_id="p2", calibrated=0.15),
                ]
            )
        traces.append(SearchTrace(raw_query=f"q_{i}", rerank_applied=True))

    # 2 unanswerable queries: one low score (rejected via abstention_score_floor), one empty hits
    queries.append(
        GoldenQuery(
            query_id="qu_1",
            query="Unanswerable 1",
            expected_doc_ids=[],
            unanswerable=True,
            tags=["big_slice", "small_slice"],
        )
    )
    ranked_results.append([_hit("noise_u1", parent_id="pu1", calibrated=0.18)])
    traces.append(SearchTrace(raw_query="qu_1", rerank_applied=True))

    queries.append(
        GoldenQuery(
            query_id="qu_2",
            query="Unanswerable 2",
            expected_doc_ids=[],
            unanswerable=True,
            tags=["big_slice"],
        )
    )
    ranked_results.append([])
    traces.append(SearchTrace(raw_query="qu_2", rerank_applied=True))

    ranked_lists = [[h.doc_id for h in res] for res in ranked_results]
    report, bad_cases = compute_eval_report(
        mode="hybrid_rerank",
        queries=queries,
        ranked_lists=ranked_lists,
        traces=traces,
        ranked_results=ranked_results,
        serving_results=ranked_results,
        serving_top_k=5,
        min_relevance_score=0.0,
        abstention_score_floor=0.25,
    )

    assert bad_cases == []
    assert report.cutoff_summary is not None
    assert report.cutoff_summary.unanswerable_rejection_rate == pytest.approx(1.0)

    # Slice power checks
    assert report.slice_metrics["big_slice"].query_count == 16
    assert report.slice_metrics["big_slice"].low_power is False
    assert report.slice_metrics["small_slice"].query_count == 3
    assert report.slice_metrics["small_slice"].low_power is True

    # Calibration diagnostics
    assert report.calibration is not None
    cal = report.calibration
    # 14 answerable queries * 2 scored hits + 1 scored hit from qu_1 = 29 scored hits
    assert cal.n_scored_hits == 29
    assert 0.0 <= cal.ece <= 1.0
    assert 0.0 <= cal.brier_score <= 1.0
    assert cal.hit_auroc == pytest.approx(1.0)
    assert cal.hit_pr_auc == pytest.approx(1.0)
    assert cal.answerability_auroc == pytest.approx(1.0)
    assert cal.optimal_abstention_threshold is not None
    assert 0.18 < cal.optimal_abstention_threshold < 0.85
    assert len(cal.risk_coverage_curve) == 11


# ---------------------------------------------------------------------------
# 3. BH-FDR, Low-N Slices & Calibration Table in eval_diff
# ---------------------------------------------------------------------------


def _pq_row(qid: str, hr5: float, r5: float, mrr: float, ndcg: float) -> dict[str, Any]:
    return {
        "query_id": qid,
        "hr_at_1": hr5,
        "hr_at_5": hr5,
        "recall_at_5": r5,
        "mrr": mrr,
        "ndcg_at_10": ndcg,
        "context_precision_at_5": hr5,
        "unanswerable": False,
        "tags": ["alpha"],
    }


def test_eval_diff_bh_fdr_multi_mode_and_calibration_markdown() -> None:
    # 16 queries so underpowered=False on CIs; create:
    # - mode_strong: uniform +0.4 improvement on HR@5/R@5/MRR/NDCG@10 (p=0.0 -> survives BH-FDR -> **)
    # - mode_borderline: noisy small improvement on MRR only (unadjusted p ~ 0.03-0.04, fails BH-FDR across 10+ tests -> *)
    n = 16
    base_pq = [_pq_row(f"q{i}", 0.5, 0.5, 0.5, 0.5) for i in range(n)]
    strong_pq = [_pq_row(f"q{i}", 0.9, 0.9, 0.9, 0.9) for i in range(n)]

    # Craft deltas on MRR so unadjusted bootstrap p is ~0.034 (significant=True) while other
    # metrics have identical 0 deltas (p=1.0) -> BH-FDR over 15 tests inflates q > 0.05!
    border_mrr_deltas = [0.20, 0.15, -0.10, 0.10, 0.05, -0.05, 0.15, -0.05] * 2
    border_pq = [
        _pq_row(f"q{i}", 0.5, 0.5, round(0.5 + border_mrr_deltas[i], 4), 0.5) for i in range(n)
    ]

    base_report = {
        "hit_rate_at_k": {"HR@1": 0.5, "HR@5": 0.5},
        "recall_at_k": {"R@5": 0.5},
        "mrr": 0.5,
        "ndcg_at_10": 0.5,
        "context_precision_at_5": 0.5,
        "bad_case_count": 0,
        "avg_latency_ms": 1.0,
        "per_query_metrics": base_pq,
    }
    cur_strong = {
        **base_report,
        "hit_rate_at_k": {"HR@1": 0.9, "HR@5": 0.9},
        "recall_at_k": {"R@5": 0.9},
        "mrr": 0.9,
        "ndcg_at_10": 0.9,
        "context_precision_at_5": 0.9,
        "per_query_metrics": strong_pq,
    }
    cur_border = {
        **base_report,
        "mrr": round(sum(r["mrr"] for r in border_pq) / n, 4),
        "per_query_metrics": border_pq,
        "calibration": {
            "ece": 0.042,
            "brier_score": 0.081,
            "hit_auroc": 0.912,
            "hit_pr_auc": 0.875,
            "answerability_auroc": 0.950,
            "optimal_abstention_threshold": 0.310,
            "n_scored_hits": 48,
        },
        "slice_metrics": {
            "big_slice": {
                "tag": "big_slice",
                "query_count": 16,
                "hit_rate_at_5": 0.9,
                "recall_at_5": 0.9,
                "mrr": 0.85,
                "ndcg_at_10": 0.88,
                "low_power": False,
            },
            "tiny_slice": {
                "tag": "tiny_slice",
                "query_count": 4,
                "hit_rate_at_5": 0.5,
                "recall_at_5": 0.5,
                "mrr": 0.5,
                "ndcg_at_10": 0.5,
                "low_power": True,
            },
        },
    }

    diff = compare_eval_reports(
        {"dense": cur_strong, "hybrid_rerank": cur_border},
        {"dense": base_report, "hybrid_rerank": base_report},
        tolerance=0.05,
        n_boot=1000,
        seed=42,
    )
    dense_ci_hr5 = diff.mode_diffs[0].bootstrap_cis["HR@5"]
    assert dense_ci_hr5.p_value == 0.0
    assert dense_ci_hr5.p_value_fdr == 0.0
    assert dense_ci_hr5.significant is True
    assert dense_ci_hr5.significant_fdr is True

    border_ci_mrr = diff.mode_diffs[1].bootstrap_cis["MRR"]
    assert border_ci_mrr.p_value_fdr is not None
    assert border_ci_mrr.p_value_fdr >= border_ci_mrr.p_value

    # Explicitly confirm a single-star vs double-star transition by testing a pure borderline family
    border_only_diff = compare_eval_reports(
        {"m1": cur_border, "m2": base_report, "m3": base_report},
        {"m1": base_report, "m2": base_report, "m3": base_report},
        tolerance=0.05,
        n_boot=1000,
        seed=42,
    )
    m1_mrr_ci = border_only_diff.mode_diffs[0].bootstrap_cis["MRR"]
    assert m1_mrr_ci.p_value_fdr is not None
    assert m1_mrr_ci.significant is True
    # Across 15 hypotheses (3 modes x 5 metrics), p ~ 0.02 gets scaled by 15 -> q > 0.05
    assert m1_mrr_ci.significant_fdr is False

    md = format_eval_diff_markdown(diff)
    assert "**" in md
    assert "BH-FDR q < 0.05" in md
    assert "Calibration & Abstention Diagnostics" in md
    assert (
        "| ECE | Brier | Hit AUROC | Hit PR-AUC | Answerability AUROC | Optimal τ | Scored Hits |"
        in md
    )
    assert "0.042" in md
    assert "0.950" in md
    assert "0.310" in md
    assert "| `tiny_slice` | 4 (low-N) |" in md
    assert "| `big_slice` | 16 |" in md

    md_border = format_eval_diff_markdown(border_only_diff)
    # Single asterisk appears (unadjusted sig only), double asterisk does NOT appear in cells
    assert "* |" in md_border
    assert "** |" not in md_border


def test_compare_agent_eval_reports_applies_bh_fdr() -> None:
    base_items = [
        {
            "query_id": f"aq{i}",
            "citation_precision": 0.5,
            "citation_recall": 0.5,
            "verification_passed": True,
            "route_correct": True,
            "abstention_correct": True,
        }
        for i in range(16)
    ]
    cur_items = [
        {
            "query_id": f"aq{i}",
            "citation_precision": 0.9,
            "citation_recall": 0.5,
            "verification_passed": True,
            "route_correct": True,
            "abstention_correct": True,
        }
        for i in range(16)
    ]
    base_rep = {
        "avg_citation_precision": 0.5,
        "avg_citation_recall": 0.5,
        "verification_pass_rate": 1.0,
        "invalid_citation_rate": 0.0,
        "route_accuracy": 1.0,
        "abstention_accuracy": 1.0,
        "items": base_items,
    }
    cur_rep = {
        **base_rep,
        "avg_citation_precision": 0.9,
        "items": cur_items,
    }
    diff = compare_agent_eval_reports(cur_rep, base_rep, tolerance=0.02, n_boot=300, seed=42)
    assert diff.passed is True
    assert diff.bootstrap_cis["CitePrec"].p_value_fdr == 0.0
    assert diff.bootstrap_cis["CitePrec"].significant_fdr is True
    assert diff.bootstrap_cis["CiteRec"].p_value_fdr == 1.0
    assert diff.bootstrap_cis["CiteRec"].significant_fdr is False

    md = format_agent_eval_diff_markdown(diff)
    assert "BH-FDR q < 0.05" in md
    assert "**" in md


# ---------------------------------------------------------------------------
# 4. Multi-Label Iterative Stratified K-Fold & Nested-CV / Calibration Tuner
# ---------------------------------------------------------------------------


def test_iterative_stratified_kfold_complete_partition_balance_and_determinism() -> None:
    queries: list[GoldenQuery] = []
    # 20 queries: 5 unanswerable + 15 answerable with overlapping multi-label tags
    for i in range(15):
        tags = ["microsoft" if i % 3 == 0 else ("hkma" if i % 3 == 1 else "fed")]
        if i % 2 == 0:
            tags.append("multi_hop")
        queries.append(
            GoldenQuery(
                query_id=f"q_{i}",
                query=f"Query {i}",
                expected_doc_ids=[f"d_{i}"],
                tags=tags,
            )
        )
    for i in range(5):
        queries.append(
            GoldenQuery(
                query_id=f"u_{i}",
                query=f"Unanswerable {i}",
                expected_doc_ids=[],
                unanswerable=True,
                tags=["unanswerable"],
            )
        )

    splits_a = iterative_stratified_kfold(queries, n_splits=5, seed=42)
    splits_b = iterative_stratified_kfold(queries, n_splits=5, seed=42)
    assert len(splits_a) == 5

    # Deterministic given seed
    assert [[q.query_id for q in va] for _, va in splits_a] == [
        [q.query_id for q in va] for _, va in splits_b
    ]

    # Disjoint complete partition across validation folds
    seen_val_ids: list[str] = []
    unans_per_fold: list[int] = []
    msft_per_fold: list[int] = []
    for tr, va in splits_a:
        tr_ids = {q.query_id for q in tr}
        va_ids = {q.query_id for q in va}
        assert tr_ids.isdisjoint(va_ids)
        assert len(tr_ids) + len(va_ids) == len(queries)
        assert len(va_ids) == 4  # 20 / 5 exact
        seen_val_ids.extend(va_ids)
        unans_per_fold.append(sum(1 for q in va if q.unanswerable))
        msft_per_fold.append(sum(1 for q in va if "microsoft" in q.tags))

    assert len(seen_val_ids) == len(queries)
    assert set(seen_val_ids) == {q.query_id for q in queries}
    # Every fold receives exactly 1 unanswerable and exactly 1 microsoft query!
    assert unans_per_fold == [1, 1, 1, 1, 1]
    assert msft_per_fold == [1, 1, 1, 1, 1]

    # Clamping & small-N edge cases
    assert iterative_stratified_kfold([], n_splits=5) == []
    one_split = iterative_stratified_kfold(queries[:1], n_splits=5)
    assert len(one_split) == 1
    assert len(one_split[0][1]) == 1

    clamped = iterative_stratified_kfold(queries[:3], n_splits=10, seed=7)
    assert len(clamped) == 3
    assert {q.query_id for _, va in clamped for q in va} == {q.query_id for q in queries[:3]}


def test_l1_shrinkage_prefers_default_on_tied_candidates() -> None:
    queries = [
        GoldenQuery(query_id=f"q{i}", query=f"Q{i}", expected_doc_ids=[f"d{i}"], tags=["t"])
        for i in range(6)
    ]
    combos = [
        {"a": 1.0, "b": 0.5},  # default
        {"a": 1.5, "b": 0.5},  # tied candidate far from default
        {"a": 1.0, "b": 0.9},  # tied candidate far from default
    ]

    def _tied_eval(subset: list[GoldenQuery], _c_idx: int) -> _SplitEval:
        return _SplitEval(
            objective=0.80,
            ndcg10=0.80,
            pr5=0.80,
            ctx_p5=0.80,
            unans_rej=None,
            cutoff_loss=0.0,
            per_query_scores=[0.80 for _ in subset],
        )

    outcome = _run_cv_or_holdout(
        queries,
        combos,
        _tied_eval,
        n_splits=3,
        nested_cv=True,
        reg_lambda=0.01,
        seed=42,
    )
    ranked, default_trial = outcome
    assert ranked[0].params == default_trial.params
    assert outcome.nested_cv is not None
    assert all(p == default_trial.params for p in outcome.nested_cv.selected_params_per_fold)
    assert outcome.nested_cv.bootstrap_ci.mean_delta == 0.0


def test_tune_calibrate_and_nested_cv_fusion_cutoff_on_synthetic_corpus(tmp_path: Path) -> None:
    corpus_dir, queries = _make_tiny_corpus(tmp_path)
    cal_path = tmp_path / "artifacts" / "platt_lexical.json"

    # 1. tune_calibrate OOF Platt CV + JSON persistence
    cal_res = tune_calibrate(
        corpus_dir,
        queries,
        n_splits=2,
        seed=42,
        out_calibration=cal_path,
    )
    assert cal_res["provider"] == "lexical"
    assert cal_res["n_splits"] == 2
    assert cal_res["n_scored_hits"] > 0
    assert 0.0 <= cal_res["ece_before"] <= 1.0
    assert 0.0 <= cal_res["ece_after"] <= 1.0
    assert 0.0 <= cal_res["brier_before"] <= 1.0
    assert 0.0 <= cal_res["brier_after"] <= 1.0
    assert cal_res["hit_auroc"] is not None
    assert cal_res["answerability_auroc"] is not None
    assert cal_res["optimal_abstention_threshold"] is not None
    assert len(cal_res["fold_calibrators"]) == 2
    assert cal_path.exists()

    loaded_cal = PlattCalibrator.load(cal_path)
    assert loaded_cal.provider == "lexical"
    assert loaded_cal.fitted_on_n == cal_res["n_scored_hits"]
    assert load_calibrator_for_provider(cal_path, "lexical") == loaded_cal

    # 2. tune_fusion with 3-fold nested CV (and 2-tuple backward compatibility)
    fusion_out = tune_fusion(
        corpus_dir,
        queries,
        seed=42,
        n_splits=3,
        nested_cv=True,
        reg_lambda=0.01,
    )
    ranked_f, default_f = fusion_out
    assert len(ranked_f) >= 2
    assert default_f.val_ndcg10 >= 0.0
    assert isinstance(fusion_out.nested_cv, NestedCVSummary)
    assert len(fusion_out.nested_cv.selected_params_per_fold) == 3
    assert fusion_out.nested_cv.bootstrap_ci.n_queries == 4  # 4 answerable queries OOF
    assert fusion_out.nested_cv.bootstrap_ci.underpowered is True

    # 3. tune_cutoff with 3-fold nested CV including abstention_score_floor grid
    cutoff_out = tune_cutoff(
        corpus_dir,
        queries,
        seed=42,
        n_splits=3,
        nested_cv=True,
        reg_lambda=0.01,
    )
    ranked_c, default_c = cutoff_out
    assert len(ranked_c) >= 10
    assert "abstention_score_floor" in default_c.params
    assert isinstance(cutoff_out.nested_cv, NestedCVSummary)
    assert len(cutoff_out.nested_cv.selected_params_per_fold) == 3
    assert cutoff_out.nested_cv.bootstrap_ci.n_queries == len(queries)  # all 6 queries OOF

    # Single-split fallback when nested_cv=False
    holdout_c = tune_cutoff(corpus_dir, queries, seed=42, nested_cv=False)
    assert holdout_c.nested_cv is None

    # 4. CLI smoke for --stage calibrate --out-calibration --json-out
    golden_path = tmp_path / "golden.jsonl"
    golden_path.write_text("\n".join(q.model_dump_json() for q in queries) + "\n", encoding="utf-8")
    cli_cal_path = tmp_path / "cli_cal.json"
    cli_json_path = tmp_path / "cli_cal_report.json"
    rc = tune_main(
        [
            "--stage",
            "calibrate",
            "--corpus-dir",
            str(corpus_dir),
            "--golden",
            str(golden_path),
            "--folds",
            "2",
            "--out-calibration",
            str(cli_cal_path),
            "--json-out",
            str(cli_json_path),
        ]
    )
    assert rc == 0
    assert cli_cal_path.exists()
    assert cli_json_path.exists()
    saved_report = json.loads(cli_json_path.read_text(encoding="utf-8"))
    assert saved_report["out_calibration"] == str(cli_cal_path)
