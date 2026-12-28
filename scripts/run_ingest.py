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
        "--skip-vision",
        action="store_true",
        help="Skip Vision LLM / OCR calls for embedded & standalone images",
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
    parser.add_argument("--limit", type=int, default=None, help="Limit number of files to parse")
    parser.add_argument("--log-level", type=str, default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )

    overrides: dict[str, Any] = {}
    if args.provider:
        overrides["embedding"] = {"provider": args.provider}
        overrides["llm"] = {"provider": args.provider}
        if args.provider == "mock":
            overrides["reranker"] = {"provider": "lexical"}

    config = load_config(config_path=args.config, overrides=overrides or None)
    console = Console()
    console.print(
        f"[bold cyan]Starting ingestion[/bold cyan] "
        f"(provider={config.embedding.provider}, dims={config.embedding.active_dimensions}, "
        f"reset={args.reset}, force_reindex={args.force_reindex}, skip_vision={args.skip_vision})"
    )

    pipeline = EnterpriseRAGPipeline(config, enable_llm_components=True)
    try:
        summary = pipeline.ingest(
            raw_dir=Path(args.raw_dir) if args.raw_dir else None,
            reset=args.reset,
            skip_vision=args.skip_vision,
            limit=args.limit,
            force_reindex=args.force_reindex,
        )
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
