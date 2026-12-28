"""Offline ingestion CLI: raw docs -> parse -> QA sample -> dedup -> chunk -> embed -> index."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table
from src.config import load_config
from src.embedding.azure_batch import BatchPendingError
from src.pipeline import EnterpriseRAGPipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Enterprise Finance RAG ingestion pipeline.")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument(
        "--raw-dir", type=str, default=None, help="Override raw input documents directory"
    )
    parser.add_argument(
        "--provider",
        choices=["azure", "mock"],
        default=None,
        help="Override LLM & embedding provider ('azure' or 'mock' for offline testing)",
    )
    parser.add_argument(
        "--embedding-mode",
        choices=["async", "sync", "azure_batch"],
        default=None,
        help="Override offline embedding execution mode (defaults to config.yaml embedding.mode)",
    )
    parser.add_argument(
        "--resume-batch",
        type=str,
        default=None,
        help="Resume polling & indexing for a pending Azure OpenAI v1 Batch job ID",
    )
    parser.add_argument(
        "--skip-vision",
        action="store_true",
        help="Skip Vision LLM / OCR calls for embedded & standalone images",
    )
    parser.add_argument(
        "--skip-graph",
        action="store_true",
        help="Skip knowledge graph extraction and community building",
    )
    parser.add_argument(
        "--graph-llm",
        action="store_true",
        help="Enable async LLM structured entity/relation extraction over ParentChunks",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Recreate Qdrant collection and clear parent/document SQLite tables before indexing",
    )
    parser.add_argument(
        "--force-reindex",
        action="store_true",
        help="Bypass delta hash skipping and re-chunk/re-index all parsed documents",
    )
    parser.add_argument(
        "--allow-mass-prune",
        action="store_true",
        help="Allow incremental runs to prune > max_stale_prune_ratio or all docs on empty raw_dir",
    )
    parser.add_argument("--limit", type=int, default=None, help="Limit number of files to parse")
    parser.add_argument("--log-level", type=str, default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    overrides: dict[str, Any] = {}
    if args.provider:
        overrides.setdefault("embedding", {})["provider"] = args.provider
        overrides["llm"] = {"provider": args.provider}
        if args.provider == "mock":
            overrides["reranker"] = {"provider": "lexical"}
    if args.embedding_mode:
        overrides.setdefault("embedding", {})["mode"] = args.embedding_mode
    if args.graph_llm:
        overrides.setdefault("graph", {})["enable_llm_extraction"] = True

    config = load_config(config_path=args.config, overrides=overrides or None)
    if (
        config.embedding.provider == "mock"
        and args.embedding_mode is None
        and config.embedding.mode == "azure_batch"
    ):
        config.embedding.mode = "async"
    console = Console()
    console.print(
        f"[bold cyan]Starting ingestion[/bold cyan] "
        f"(provider={config.embedding.provider}, mode={config.embedding.mode}, "
        f"dims={config.embedding.active_dimensions}, reset={args.reset}, "
        f"force_reindex={args.force_reindex}, skip_vision={args.skip_vision})"
    )

    pipeline = EnterpriseRAGPipeline(config, enable_llm_components=True)
    try:
        summary = pipeline.ingest(
            raw_dir=Path(args.raw_dir) if args.raw_dir else None,
            reset=args.reset,
            skip_vision=args.skip_vision,
            skip_graph=args.skip_graph,
            limit=args.limit,
            force_reindex=args.force_reindex,
            embedding_mode=args.embedding_mode,
            resume_batch_id=args.resume_batch,
            allow_mass_prune=args.allow_mass_prune,
        )
    except BatchPendingError as exc:
        primary_batch = exc.batch_ids[0] if exc.batch_ids else "<batch_id>"
        console.print(
            "[bold yellow]Azure OpenAI Batch embedding job is still in progress.[/bold yellow]\n"
            f"  Tracked batch_ids : {', '.join(exc.batch_ids)}\n"
            f"  State persisted   : {exc.state_path}\n"
            "  Resume once completed with:\n"
            f"    uv run python scripts/run_ingest.py --embedding-mode azure_batch "
            f"--resume-batch {primary_batch}"
            + (" --reset" if args.reset else "")
            + (" --force-reindex" if args.force_reindex else "")
            + (" --skip-vision" if args.skip_vision else "")
            + (f" --raw-dir {args.raw_dir}" if args.raw_dir else "")
        )
        return 2
    finally:
        pipeline.close()

    table = Table(title="Ingestion Summary")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    for k, v in summary.items():
        rendered = json.dumps(v) if isinstance(v, dict) else str(v)
        table.add_row(k, rendered)
    console.print(table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
