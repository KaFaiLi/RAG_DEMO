"""Offline evaluation CLI running golden QA dataset across dense/sparse/hybrid/rerank modes."""

from __future__ import annotations

import argparse
import logging
import time
from typing import Any

from rich.console import Console
from rich.table import Table
from src.config import load_config
from src.evaluation.metrics import (
    compute_eval_report,
    load_golden_dataset,
    save_eval_report,
    write_bad_cases,
)
from src.pipeline import EnterpriseRAGPipeline
from src.schemas import EvalReport, RetrievalResult


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Enterprise Finance RAG pipeline.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--golden", type=str, default=None, help="Path to golden.jsonl")
    parser.add_argument("--provider", choices=["azure", "mock"], default=None)
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["dense", "sparse", "hybrid", "hybrid_rerank", "hybrid_graph_rerank"],
        choices=[
            "dense",
            "sparse",
            "hybrid",
            "hybrid_rerank",
            "graph_local",
            "hybrid_graph",
            "hybrid_graph_rerank",
        ],
    )
    parser.add_argument("--log-level", type=str, default="WARNING")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.WARNING))

    overrides: dict[str, Any] = {}
    if args.provider:
        overrides["embedding"] = {"provider": args.provider}
        overrides["llm"] = {"provider": args.provider}
        if args.provider == "mock":
            overrides["reranker"] = {"provider": "lexical"}

    config = load_config(config_path=args.config, overrides=overrides or None)
    console = Console(width=140)
    golden_path = config.resolve_path(args.golden or config.evaluation.golden_dataset_path)
    queries = load_golden_dataset(golden_path)
    console.print(f"[bold cyan]Loaded {len(queries)} golden queries[/bold cyan] from {golden_path}")

    pipeline = EnterpriseRAGPipeline(config, enable_llm_components=True)
    reports_dir = config.resolve_path(config.evaluation.reports_dir)
    bad_cases_path = config.resolve_path(config.evaluation.bad_cases_path)

    has_passages = any(bool(q.expected_passages) for q in queries)
    table = Table(title=f"RAG Retrieval Benchmark (provider={config.embedding.provider})")
    table.add_column("Mode", style="bold")
    for k in config.evaluation.hit_rate_ks:
        table.add_column(f"HR@{k}")
    for k in config.evaluation.recall_ks:
        table.add_column(f"R@{k}")
    table.add_column("MRR")
    table.add_column(f"NDCG@{config.evaluation.ndcg_k}")
    table.add_column("CtxP@5")
    if has_passages:
        table.add_column("PHR@5")
        table.add_column("PR@5")
        table.add_column("P-MRR")
    table.add_column("Bad@5")
    table.add_column("PBad@5")
    table.add_column("Latency(ms)")

    final_report: EvalReport | None = None
    try:
        for mode in args.modes:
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
            save_eval_report(report, reports_dir / f"eval_{mode}_{config.embedding.provider}.json")
            if mode == args.modes[-1]:
                write_bad_cases(bad_cases, bad_cases_path)
                final_report = report

            row = [mode]
            row.extend(
                f"{report.hit_rate_at_k[f'HR@{k}']:.3f}" for k in config.evaluation.hit_rate_ks
            )
            row.extend(f"{report.recall_at_k[f'R@{k}']:.3f}" for k in config.evaluation.recall_ks)
            row.extend(
                [
                    f"{report.mrr:.3f}",
                    f"{report.ndcg_at_10:.3f}",
                    f"{report.context_precision_at_5:.3f}",
                ]
            )
            if has_passages:
                phr5 = report.passage_hit_rate_at_k.get("PHR@5")
                pr5 = report.passage_recall_at_k.get("PR@5")
                row.extend(
                    [
                        f"{phr5:.3f}" if phr5 is not None else "—",
                        f"{pr5:.3f}" if pr5 is not None else "—",
                        f"{report.passage_mrr:.3f}" if report.passage_mrr is not None else "—",
                    ]
                )
            row.extend(
                [
                    str(report.bad_case_count),
                    str(report.passage_bad_case_count),
                    f"{report.avg_latency_ms:.1f}",
                ]
            )
            table.add_row(*row)
    finally:
        pipeline.close()

    console.print(table)
    if final_report is not None and final_report.channel_diagnostics is not None:
        cd = final_report.channel_diagnostics
        cs = final_report.cutoff_summary
        diag_table = Table(
            title=f"Channel Complementarity, Regret & Cutoff Summary ({final_report.mode})"
        )
        diag_table.add_column("Metric", style="bold")
        diag_table.add_column("Value")
        diag_table.add_row(
            "Oracle HR@5 / R@5 / R@100",
            f"{cd.oracle_hr_at_5:.3f} / {cd.oracle_recall_at_5:.3f} / {cd.oracle_recall_at_100:.3f}",
        )
        diag_table.add_row(
            "Unique Top-10 Hits (D / S / G)",
            f"{cd.unique_hits_top10.get('dense_only', 0)} / {cd.unique_hits_top10.get('sparse_only', 0)} / {cd.unique_hits_top10.get('graph_only', 0)}",
        )
        diag_table.add_row(
            "Regret (Fusion / PreCap / Rerank / DocCap)",
            f"{cd.fusion_regret_count} / {cd.pre_rerank_cap_regret_count} / {cd.reranker_regret_count} / {cd.per_doc_cap_regret_count}",
        )
        if cs is not None:
            p_loss = (
                f"{cs.cutoff_passage_recall_loss:.3f}"
                if cs.cutoff_passage_recall_loss is not None
                else "—"
            )
            u_rej = (
                f"{cs.unanswerable_rejection_rate:.3f} (n={cs.unanswerable_count})"
                if cs.unanswerable_rejection_rate is not None
                else "—"
            )
            diag_table.add_row(
                "Cutoff Recall Loss (Doc / Passage)", f"{cs.cutoff_doc_recall_loss:.3f} / {p_loss}"
            )
            diag_table.add_row(
                "Avg Returned After Cutoff / Unans Rej",
                f"{cs.avg_returned_after_cutoff:.2f} / {u_rej}",
            )
        cal = final_report.calibration
        if cal is not None:
            hit_auroc_s = f"{cal.hit_auroc:.3f}" if cal.hit_auroc is not None else "—"
            ans_auroc_s = (
                f"{cal.answerability_auroc:.3f}" if cal.answerability_auroc is not None else "—"
            )
            opt_tau_s = (
                f"{cal.optimal_abstention_threshold:.3f}"
                if cal.optimal_abstention_threshold is not None
                else "—"
            )
            diag_table.add_row(
                "Calibration (ECE / Brier / Hit AUROC)",
                f"{cal.ece:.3f} / {cal.brier_score:.3f} / {hit_auroc_s}",
            )
            diag_table.add_row(
                "Answerability (Ans-AUROC / Opt τ / Hits)",
                f"{ans_auroc_s} / {opt_tau_s} / {cal.n_scored_hits}",
            )
        console.print(diag_table)
    if final_report is not None and final_report.slice_metrics:
        slice_table = Table(title=f"Slice Breakdown ({final_report.mode})")
        slice_table.add_column("Slice", style="bold")
        slice_table.add_column("N")
        slice_table.add_column("HR@5")
        slice_table.add_column("R@5")
        slice_table.add_column("MRR")
        slice_table.add_column("NDCG@10")
        if has_passages:
            slice_table.add_column("PHR@5")
            slice_table.add_column("PR@5")
            slice_table.add_column("P-MRR")
        for tag, sl in final_report.slice_metrics.items():
            srow = [
                tag,
                str(sl.query_count),
                f"{sl.hit_rate_at_5:.3f}",
                f"{sl.recall_at_5:.3f}",
                f"{sl.mrr:.3f}",
                f"{sl.ndcg_at_10:.3f}",
            ]
            if has_passages:
                srow.extend(
                    [
                        f"{sl.passage_hit_rate_at_5:.3f}"
                        if sl.passage_hit_rate_at_5 is not None
                        else "—",
                        f"{sl.passage_recall_at_5:.3f}"
                        if sl.passage_recall_at_5 is not None
                        else "—",
                        f"{sl.passage_mrr:.3f}" if sl.passage_mrr is not None else "—",
                    ]
                )
            slice_table.add_row(*srow)
        console.print(slice_table)
    console.print(f"Reports saved to {reports_dir}; bad cases written to {bad_cases_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
