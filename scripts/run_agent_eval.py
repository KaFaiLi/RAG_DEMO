"""Offline & online generation / Agentic RAG evaluation CLI."""

from __future__ import annotations

import argparse
import logging
from typing import Any

from rich.console import Console
from rich.table import Table
from src.agent.rag_agent import AgenticRAGOrchestrator
from src.config import load_config
from src.evaluation.agent_metrics import compute_agent_eval_report, save_agent_eval_report
from src.evaluation.metrics import load_golden_dataset
from src.pipeline import EnterpriseRAGPipeline
from src.schemas import AnalystResponse, GenerationRoute


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate Enterprise Finance Agentic RAG generation."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument("--golden", type=str, default=None, help="Path to golden.jsonl")
    parser.add_argument("--provider", choices=["azure", "mock"], default=None)
    parser.add_argument(
        "--mode",
        choices=["auto", "fast_rag", "agentic", "global_map_reduce"],
        default="auto",
        help="Routing mode override for evaluation.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Evaluate first N golden queries")
    parser.add_argument("--output", type=str, default=None, help="Custom output JSON report path")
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
    golden_path = args.golden or config.resolve_path(config.evaluation.golden_dataset_path)
    queries = load_golden_dataset(golden_path)
    if args.limit is not None:
        queries = queries[: max(1, args.limit)]

    mode_override: GenerationRoute | None = None if args.mode == "auto" else args.mode
    console = Console()

    pipeline = EnterpriseRAGPipeline(config, enable_llm_components=True)
    try:
        orchestrator = AgenticRAGOrchestrator(pipeline)
        responses: list[AnalystResponse] = []
        for gq in queries:
            resp = orchestrator.run(
                gq.query,
                security_filter=gq.filters,
                mode_override=mode_override,
            )
            responses.append(resp)

        report = compute_agent_eval_report(
            mode=f"{args.mode}_{config.llm.provider}",
            queries=queries,
            responses=responses,
        )
        out_path = (
            args.output
            if args.output
            else config.resolve_path(config.evaluation.reports_dir)
            / f"agent_eval_{args.mode}_{config.llm.provider}.json"
        )
        save_agent_eval_report(report, out_path)

        table = Table(title=f"Agentic RAG Evaluation ({report.mode}, N={report.total_queries})")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_row("Citation Precision", f"{report.avg_citation_precision:.4f}")
        table.add_row("Citation Recall", f"{report.avg_citation_recall:.4f}")
        table.add_row("Invalid Citation Rate", f"{report.invalid_citation_rate:.4f}")
        table.add_row("Verification Pass Rate", f"{report.verification_pass_rate:.4f}")
        if report.avg_numeric_accuracy is not None:
            table.add_row("Numeric Accuracy", f"{report.avg_numeric_accuracy:.4f}")
        if report.avg_fact_coverage is not None:
            table.add_row("Fact Coverage", f"{report.avg_fact_coverage:.4f}")
        if report.avg_tool_hit_rate is not None:
            table.add_row("Tool Hit Rate", f"{report.avg_tool_hit_rate:.4f}")
        if report.abstention_accuracy is not None:
            table.add_row("Abstention Accuracy", f"{report.abstention_accuracy:.4f}")
        table.add_row("Avg Tool Calls", f"{report.avg_tool_calls:.2f}")
        table.add_row("Avg Latency (ms)", f"{report.avg_latency_ms:.1f}")
        table.add_row("Route Distribution", str(report.route_distribution))
        console.print(table)
        console.print(f"[green]Saved report to {out_path}[/green]")
    finally:
        pipeline.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
