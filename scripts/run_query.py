"""Online query CLI supporting both direct hybrid retrieval and LangChain Agentic RAG."""

from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from src.agent.rag_agent import build_rag_agent
from src.config import load_config
from src.pipeline import EnterpriseRAGPipeline
from src.schemas import RetrievalFilter


def main() -> int:
    parser = argparse.ArgumentParser(description="Query Enterprise Finance RAG pipeline.")
    parser.add_argument("query", type=str, help="User financial/business question")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument(
        "--mode",
        choices=["retrieve", "agent"],
        default="retrieve",
        help="'retrieve' shows ranked hydrated chunks; 'agent' runs LangChain create_agent",
    )
    parser.add_argument(
        "--search-mode",
        choices=[
            "dense",
            "sparse",
            "hybrid",
            "hybrid_rerank",
            "graph_local",
            "graph_global",
            "hybrid_graph",
            "hybrid_graph_rerank",
        ],
        default="hybrid_rerank",
    )
    parser.add_argument("--provider", choices=["azure", "mock"], default=None)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--doc-type", type=str, default=None)
    parser.add_argument("--file-format", type=str, default=None)
    parser.add_argument("--company", type=str, default=None)
    parser.add_argument("--date-from", type=str, default=None)
    parser.add_argument("--date-to", type=str, default=None)
    parser.add_argument("--no-optimizer", action="store_true")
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
    console = Console()

    flt = RetrievalFilter(
        doc_types=[args.doc_type] if args.doc_type else None,
        file_formats=[args.file_format.lower()] if args.file_format else None,
        companies=[args.company] if args.company else None,
        date_from=date.fromisoformat(args.date_from) if args.date_from else None,
        date_to=date.fromisoformat(args.date_to) if args.date_to else None,
    )

    pipeline = EnterpriseRAGPipeline(config, enable_llm_components=True)
    try:
        if args.mode == "agent":
            if config.llm.provider == "mock":
                console.print(
                    "[yellow]Warning: --provider mock returns a placeholder LLM reply. "
                    "Fill .env and run with default Azure OpenAI for real agent answers.[/yellow]"
                )
            agent = build_rag_agent(pipeline)
            result = agent.invoke({"messages": [{"role": "user", "content": args.query}]})
            messages = result.get("messages", [])
            final_msg = messages[-1].content if messages else "(no response)"
            console.print(Panel(str(final_msg), title="Financial Analyst Agent Answer"))
            return 0

        hits, trace = pipeline.retrieve(
            query=args.query,
            filters=None if flt.is_empty() else flt,
            mode=args.search_mode,
            use_query_optimizer=not args.no_optimizer,
            top_k=args.top_k,
        )
        graph_line = (
            f"[bold]Graph Entities:[/bold] {', '.join(trace.graph_entities)}\n"
            if trace.graph_entities
            else ""
        )
        console.print(
            f"[bold]Query:[/bold] {trace.raw_query}\n"
            f"[bold]Rewritten:[/bold] {trace.rewritten_query}\n"
            f"{graph_line}"
            f"[bold]Timings (ms):[/bold] {trace.timings_ms}\n"
        )
        table = Table(title=f"Top {len(hits)} Results ({args.search_mode})")
        table.add_column("#", width=3)
        table.add_column("Doc / Format", width=36)
        table.add_column("Location", width=22)
        table.add_column("Score", width=10)
        table.add_column("Excerpt", width=70)
        for idx, h in enumerate(hits, start=1):
            loc = (
                f"Sheet: {h.metadata.sheet_name}"
                if h.metadata.sheet_name
                else f"Slide {h.metadata.slide_num}"
                if h.metadata.slide_num is not None
                else f"Page {h.metadata.page_num}"
                if h.metadata.page_num is not None
                else (h.metadata.section or "-")[:20]
            )
            doc_label = f"{Path(h.metadata.source_path).name}\n[{h.metadata.file_format}]"
            excerpt = " ".join(h.parent_text.split())[:220] + "..."
            table.add_row(str(idx), doc_label, loc, f"{h.score:.4f}", excerpt)
        console.print(table)
    finally:
        pipeline.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
