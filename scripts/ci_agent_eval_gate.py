"""Deterministic 100% offline Agentic & Verifier CI evaluation gate for RAG_DEMO.

Evaluates three offline dimensions on ``data/eval/ci_corpus/`` (<5s):
1. ``QueryComplexityRouter`` accuracy against ``expected_route`` labels in ``ci_golden.jsonl``.
2. ``AgenticRAGOrchestrator`` (deterministic ``fast_rag`` synthesis + verifier) citation precision,
   recall, invalid citation rate, verification pass rate, and ``unanswerable`` abstention accuracy.
3. ``verify_response`` precision/recall/F1 over ``data/eval/ci_verifier_cases.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
from pathlib import Path
from typing import Any

from scripts.eval_diff import compare_agent_eval_reports, format_agent_eval_diff_markdown
from src.agent.rag_agent import AgenticRAGOrchestrator
from src.config import PROJECT_ROOT, load_config
from src.evaluation.agent_metrics import (
    compute_agent_eval_report,
    evaluate_verifier_suite,
    load_verifier_cases,
)
from src.evaluation.metrics import load_golden_dataset
from src.pipeline import EnterpriseRAGPipeline
from src.schemas import AnalystResponse


def run_ci_agent_eval(
    *,
    corpus_dir: Path,
    golden_path: Path,
    verifier_cases_path: Path,
) -> dict[str, Any]:
    """Run offline router, deterministic synthesis, abstention & verifier audit."""
    queries = load_golden_dataset(golden_path)
    verifier_cases = load_verifier_cases(verifier_cases_path)
    verifier_audit = evaluate_verifier_suite(verifier_cases)

    with tempfile.TemporaryDirectory(prefix="rag_ci_agent_eval_") as tmp:
        tmp_path = Path(tmp)
        overrides: dict[str, Any] = {
            "project": {
                "raw_data_dir": str(corpus_dir),
                "processed_dir": str(tmp_path / "processed"),
                "images_dir": str(tmp_path / "processed" / "images"),
                "parent_store_path": str(tmp_path / "parent_store.db"),
                "bm25_stats_path": str(tmp_path / "processed" / "bm25_stats.json"),
                "parsed_docs_path": str(tmp_path / "processed" / "parsed_docs.jsonl"),
                "dedup_report_path": str(tmp_path / "processed" / "dedup_report.json"),
                "ingest_lock_path": str(tmp_path / "processed" / ".ingest.lock"),
            },
            "preprocessing": {
                "ocr_engine": "none",
                "enable_vision_descriptions": False,
                "vision_cache_path": str(tmp_path / "vision_cache.db"),
                "qa_sample_path": str(tmp_path / "processed" / "qa_sample.jsonl"),
            },
            "embedding": {
                "provider": "mock",
                "mode": "sync",
                "cache_path": str(tmp_path / "embedding_cache.db"),
            },
            "llm": {"provider": "mock"},
            "vector_store": {
                "storage_path": str(tmp_path / "qdrant_storage"),
                "collection_name": "ci_agent_eval_gate",
                "url": None,
            },
            "reranker": {
                "provider": "lexical",
                "abstention_score_floor": 0.36,
                "min_relevance_score": 0.36,
                "score_drop_ratio": 0.65,
                "min_keep_top_k": 1,
            },
            "graph": {
                "enabled": True,
                "storage_path": str(tmp_path / "graph_store.db"),
                "enable_llm_extraction": False,
                "enable_community_llm_summaries": False,
            },
        }
        config = load_config(overrides=overrides)
        pipeline = EnterpriseRAGPipeline(config, enable_llm_components=True)
        responses: list[AnalystResponse] = []
        try:
            pipeline.ingest(raw_dir=corpus_dir, reset=True, skip_vision=True)
            orchestrator = AgenticRAGOrchestrator(pipeline)
            for gq in queries:
                decision = orchestrator.router.route(gq.query)
                resp = orchestrator.run(
                    gq.query,
                    security_filter=gq.filters,
                    mode_override="fast_rag",
                )
                # Preserve auto-routed decision on trace so route_accuracy & confusion matrix score it
                resp = resp.model_copy(
                    update={
                        "trace": resp.trace.model_copy(
                            update={
                                "route": decision.route,
                                "route_reason": decision.reason,
                            }
                        )
                    }
                )
                responses.append(resp)
        finally:
            pipeline.close()

    report = compute_agent_eval_report(
        mode="ci_offline_agent",
        queries=queries,
        responses=responses,
        verifier_audit=verifier_audit,
    )
    return report.model_dump(mode="json")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run offline Agentic & Verifier CI eval gate.")
    parser.add_argument(
        "--corpus-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "eval" / "ci_corpus",
    )
    parser.add_argument(
        "--golden",
        type=Path,
        default=PROJECT_ROOT / "data" / "eval" / "ci_golden.jsonl",
    )
    parser.add_argument(
        "--verifier-cases",
        type=Path,
        default=PROJECT_ROOT / "data" / "eval" / "ci_verifier_cases.jsonl",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=PROJECT_ROOT / "data" / "eval" / "ci_agent_baseline.json",
    )
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument("--min-verifier-f1", type=float, default=0.95)
    parser.add_argument("--check", action="store_true", help="Fail on regression or verifier drop")
    parser.add_argument("--update-baseline", action="store_true")
    parser.add_argument("--markdown-out", type=Path, default=None)
    parser.add_argument("--log-level", default="ERROR")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.ERROR))

    current = run_ci_agent_eval(
        corpus_dir=args.corpus_dir,
        golden_path=args.golden,
        verifier_cases_path=args.verifier_cases,
    )

    if args.update_baseline:
        clean = dict(current)
        clean["avg_latency_ms"] = 0.0
        clean["items"] = [{**it, "latency_ms": 0.0} for it in current.get("items", [])]
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(clean, indent=2) + "\n", encoding="utf-8")
        print(f"Updated agent baseline at {args.baseline}")

    baseline: dict[str, Any] = {}
    if args.baseline.exists():
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))

    eval_cfg = load_config().evaluation
    diff = compare_agent_eval_reports(
        current,
        baseline,
        tolerance=args.tolerance,
        min_verifier_f1=args.min_verifier_f1,
        n_boot=eval_cfg.bootstrap_resamples,
        seed=eval_cfg.bootstrap_seed,
    )
    md = format_agent_eval_diff_markdown(diff)
    print(md)
    if args.markdown_out:
        args.markdown_out.write_text(md, encoding="utf-8")

    if args.check and not diff.passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
