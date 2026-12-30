"""Tests for multimodal CI fixtures, offline agentic CI gate, verifier audit & tuning."""

from __future__ import annotations

from pathlib import Path

from scripts.ci_agent_eval_gate import run_ci_agent_eval
from scripts.eval_diff import compare_agent_eval_reports, format_agent_eval_diff_markdown
from scripts.generate_ci_multimodal_fixtures import generate_all
from scripts.tune_retrieval import stratified_train_val_split, tune_cutoff, tune_fusion
from src.config import PROJECT_ROOT
from src.evaluation.agent_metrics import evaluate_verifier_suite, load_verifier_cases
from src.evaluation.metrics import load_golden_dataset


def test_generate_ci_multimodal_fixtures(tmp_path: Path) -> None:
    paths = generate_all(tmp_path)
    assert len(paths) == 3
    for p in paths:
        assert p.exists()
        assert 1000 < p.stat().st_size < 45_000


def test_verifier_audit_suite_achieves_perfect_precision_and_recall() -> None:
    cases = load_verifier_cases(PROJECT_ROOT / "data" / "eval" / "ci_verifier_cases.jsonl")
    assert len(cases) >= 20
    metrics = evaluate_verifier_suite(cases)
    assert metrics.total_cases == len(cases)
    assert metrics.failed_case_ids == []
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.f1 == 1.0


def test_ci_agent_eval_gate_and_agent_diff() -> None:
    cur = run_ci_agent_eval(
        corpus_dir=PROJECT_ROOT / "data" / "eval" / "ci_corpus",
        golden_path=PROJECT_ROOT / "data" / "eval" / "ci_golden.jsonl",
        verifier_cases_path=PROJECT_ROOT / "data" / "eval" / "ci_verifier_cases.jsonl",
    )
    assert cur["total_queries"] >= 30
    assert cur["invalid_citation_rate"] == 0.0
    assert cur["verifier_audit"]["f1"] >= 0.95
    assert cur["route_accuracy"] is not None
    assert cur["route_accuracy"] >= 0.85

    # Compare against itself -> PASS
    ok_diff = compare_agent_eval_reports(cur, cur, tolerance=0.02, n_boot=200, seed=42)
    assert ok_diff.passed is True
    md = format_agent_eval_diff_markdown(ok_diff)
    assert "Route Confusion Matrix" in md
    assert "Root-Cause Breakdown" in md

    # Simulated regression -> FAIL
    regressed = {**cur, "avg_citation_precision": max(0.0, cur["avg_citation_precision"] - 0.10)}
    bad_diff = compare_agent_eval_reports(regressed, cur, tolerance=0.02, n_boot=200, seed=42)
    assert bad_diff.passed is False
    assert any("CitePrec regressed" in r for r in bad_diff.regressions)


def test_tune_retrieval_fusion_and_cutoff() -> None:
    queries = load_golden_dataset(PROJECT_ROOT / "data" / "eval" / "ci_golden.jsonl")
    tr, va = stratified_train_val_split(queries, val_ratio=0.35, seed=42)
    assert len(tr) > 0
    assert len(va) > 0
    assert any(q.unanswerable for q in va)

    # Quick smoke on small subset
    subset = queries[:8] + [q for q in queries if q.unanswerable][:2]
    ranked_f, default_f = tune_fusion(
        PROJECT_ROOT / "data" / "eval" / "ci_corpus", subset, seed=42, val_ratio=0.3
    )
    assert len(ranked_f) >= 2
    assert default_f.val_ndcg10 >= 0.0

    ranked_c, _default_c = tune_cutoff(
        PROJECT_ROOT / "data" / "eval" / "ci_corpus", subset, seed=42, val_ratio=0.3
    )
    assert len(ranked_c) >= 2
