"""Deterministic 100% offline CI evaluation & regression gate for RAG_DEMO.

Ingests the small tracked synthetic finance corpus (``data/eval/ci_corpus/``) into
a temporary workspace using ``EnterpriseRAGPipeline`` (``provider="mock"``,
``reranker="lexical"``, deterministic GraphRAG enabled), evaluates
``data/eval/ci_golden.jsonl`` across all 5 retrieval modes, and compares metrics
against ``data/eval/ci_baseline.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
import tempfile
import time
from pathlib import Path
from typing import Any

from scripts.eval_diff import compare_eval_reports, format_eval_diff_markdown
from src.config import PROJECT_ROOT, load_config
from src.evaluation.metrics import compute_eval_report, load_golden_dataset
from src.pipeline import EnterpriseRAGPipeline
from src.schemas import RetrievalResult

DEFAULT_MODES = ["dense", "sparse", "hybrid", "hybrid_rerank", "hybrid_graph_rerank"]


def run_ci_eval(
    *,
    corpus_dir: Path,
    golden_path: Path,
    modes: list[str] | None = None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Run full ingest + multi-mode retrieval eval in an isolated temporary directory."""
    eval_modes = modes or list(DEFAULT_MODES)
    queries = load_golden_dataset(golden_path)

    with tempfile.TemporaryDirectory(prefix="rag_ci_eval_") as tmp:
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
                "collection_name": "ci_eval_gate",
                "url": None,
            },
            "reranker": {"provider": "lexical"},
            "graph": {
                "enabled": True,
                "storage_path": str(tmp_path / "graph_store.db"),
                "enable_llm_extraction": False,
                "enable_community_llm_summaries": False,
            },
        }

        config = load_config(overrides=overrides)
        pipeline = EnterpriseRAGPipeline(config, enable_llm_components=True)
        reports: dict[str, dict[str, Any]] = {}
        final_bad_cases: list[dict[str, Any]] = []
        try:
            pipeline.ingest(raw_dir=corpus_dir, reset=True, skip_vision=True)

            for mode in eval_modes:
                ranked_lists: list[list[str]] = []
                results_lists: list[list[RetrievalResult]] = []
                serving_lists: list[list[RetrievalResult]] = []
                traces = []
                latencies: list[float] = []
                for gq in queries:
                    t0 = time.perf_counter()
                    hits, trace = pipeline.retrieve(
                        query=gq.query,
                        filters=gq.filters,
                        mode=mode,
                        use_query_optimizer=(mode in {"hybrid_rerank", "hybrid_graph_rerank"}),
                        apply_rerank=(mode in {"hybrid_rerank", "hybrid_graph_rerank"}),
                        top_k=max(config.evaluation.recall_ks),
                        record_stage_traces=True,
                    )
                    latencies.append((time.perf_counter() - t0) * 1000)
                    ranked_lists.append([h.doc_id for h in hits])
                    results_lists.append(hits)
                    serving_lists.append(
                        pipeline.reranker.apply_serving_cutoff(
                            hits,
                            top_k=config.reranker.final_top_k,
                            abstention_score_floor=config.reranker.abstention_score_floor,
                        )
                    )
                    traces.append(trace)

                report, bad_cases = compute_eval_report(
                    mode=mode,
                    queries=queries,
                    ranked_lists=ranked_lists,
                    traces=traces,
                    recall_ks=config.evaluation.recall_ks,
                    hit_rate_ks=config.evaluation.hit_rate_ks,
                    ndcg_k=config.evaluation.ndcg_k,
                    latencies_ms=latencies,
                    ranked_results=results_lists,
                    serving_results=serving_lists,
                    serving_top_k=config.reranker.final_top_k,
                    min_relevance_score=config.reranker.min_relevance_score,
                    abstention_score_floor=config.reranker.abstention_score_floor,
                )
                reports[mode] = report.model_dump(mode="json")
                if mode == eval_modes[-1]:
                    final_bad_cases = [bc.model_dump(mode="json") for bc in bad_cases]
        finally:
            pipeline.close()

    return reports, final_bad_cases


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run offline synthetic RAG eval-diff gate.")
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
        "--baseline",
        type=Path,
        default=PROJECT_ROOT / "data" / "eval" / "ci_baseline.json",
    )
    parser.add_argument("--tolerance", type=float, default=0.02)
    parser.add_argument("--check", action="store_true", help="Fail if metrics regress vs baseline")
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Write current metrics to --baseline (without latency jitter)",
    )
    parser.add_argument("--markdown-out", type=Path, default=None)
    parser.add_argument("--log-level", default="ERROR")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.ERROR))

    current, bad_cases = run_ci_eval(corpus_dir=args.corpus_dir, golden_path=args.golden)

    if args.update_baseline:
        # Strip runtime-dependent avg_latency_ms before committing deterministic baseline
        clean_baseline: dict[str, dict[str, Any]] = {}
        for mode, rep in current.items():
            copied = dict(rep)
            copied["avg_latency_ms"] = 0.0
            clean_baseline[mode] = copied
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(clean_baseline, indent=2) + "\n", encoding="utf-8")
        print(f"Updated baseline at {args.baseline}")

    baseline: dict[str, dict[str, Any]] = {}
    if args.baseline.exists():
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))

    eval_cfg = load_config().evaluation
    diff = compare_eval_reports(
        current,
        baseline,
        tolerance=args.tolerance,
        bad_case_details=bad_cases,
        n_boot=eval_cfg.bootstrap_resamples,
        seed=eval_cfg.bootstrap_seed,
    )
    md = format_eval_diff_markdown(diff, title="RAG Offline CI Eval-Diff Gate (Synthetic Corpus)")
    print(md)
    if args.markdown_out:
        args.markdown_out.write_text(md, encoding="utf-8")

    if args.check and not diff.passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
