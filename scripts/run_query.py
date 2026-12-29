"""Online query CLI supporting retrieval, Fast Cited RAG, adaptive & interactive Agentic RAG."""

from __future__ import annotations

import argparse
import logging
from datetime import date
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.table import Table
from src.agent.rag_agent import AgenticRAGOrchestrator
from src.config import load_config
from src.pipeline import EnterpriseRAGPipeline
from src.schemas import AnalystResponse, GenerationRoute, RetrievalFilter


def _render_analyst_response(console: Console, resp: AnalystResponse) -> None:
    status_badge = (
        "[green]VERIFIED[/green]" if resp.verification.passed else "[yellow]UNVERIFIED[/yellow]"
    )
    subtitle = (
        f"route={resp.trace.route} | confidence={resp.confidence} | "
        f"evidence={resp.trace.evidence_count} | tools={len(resp.trace.tool_calls)} | "
        f"{resp.trace.timings_ms.get('total_ms', 0.0):.0f}ms"
    )
    console.print(
        Panel(
            rich_escape(resp.answer),
            title=f"Financial Analyst Answer ({status_badge})",
            subtitle=subtitle,
        )
    )

    if resp.citations:
        cite_tbl = Table(title="Verified Citations")
        cite_tbl.add_column("ID", width=5)
        cite_tbl.add_column("Source", width=44)
        cite_tbl.add_column("Doc ID", width=32)
        cite_tbl.add_column("Tool", width=26)
        for item in resp.citations:
            cite_tbl.add_row(
                rich_escape(item.eid),
                rich_escape(item.citation),
                rich_escape(item.doc_id),
                rich_escape(item.source_tool),
            )
        console.print(cite_tbl)

    if resp.calculations:
        calc_lines = [
            f"- {rich_escape(f'[{c.calc_id}]')} "
            f"{rich_escape(c.label) + ': ' if c.label else ''}"
            f"{rich_escape(c.expression)} = [bold]{rich_escape(c.result)}[/bold]"
            for c in resp.calculations
        ]
        console.print(Panel("\n".join(calc_lines), title="Deterministic Calculations"))

    if resp.conflicts_or_gaps:
        gap_lines = "\n".join(f"- {rich_escape(g)}" for g in resp.conflicts_or_gaps)
        console.print(Panel(gap_lines, title="Verification Notes / Gaps", border_style="yellow"))


def _run_generation_turn(
    console: Console,
    orchestrator: AgenticRAGOrchestrator,
    query: str,
    *,
    security_filter: RetrievalFilter | None,
    mode_override: GenerationRoute | None,
    thread_id: str | None,
    stream: bool,
) -> AnalystResponse:
    if not stream:
        resp = orchestrator.run(
            query,
            security_filter=security_filter,
            mode_override=mode_override,
            thread_id=thread_id,
        )
        _render_analyst_response(console, resp)
        return resp

    final_resp: AnalystResponse | None = None
    for event in orchestrator.stream(
        query,
        security_filter=security_filter,
        mode_override=mode_override,
        thread_id=thread_id,
    ):
        etype = event.get("type")
        if etype == "route":
            console.print(f"[cyan]Route:[/cyan] {event['route']} ({event.get('reason', '')})")
        elif etype == "tool":
            tr = event["trace"]
            console.print(
                f"  [dim]Step {tr.step}: {tr.tool_name}({tr.args}) -> "
                f"{tr.result_chars} chars ({tr.latency_ms:.0f}ms)[/dim]"
            )
        elif etype == "verification":
            ver = event["verification"]
            console.print(
                f"[cyan]Verification:[/cyan] passed={ver.passed} "
                f"(cited={len(ver.cited_eids)}, repairs={event.get('repair_attempts', 0)})"
            )
        elif etype == "final":
            final_resp = event["response"]
            _render_analyst_response(console, final_resp)

    assert final_resp is not None
    return final_resp


def main() -> int:
    parser = argparse.ArgumentParser(description="Query Enterprise Finance RAG pipeline.")
    parser.add_argument("query", type=str, nargs="?", default=None, help="User financial question")
    parser.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    parser.add_argument(
        "--mode",
        choices=["retrieve", "answer", "agent", "auto", "global"],
        default="retrieve",
        help=(
            "'retrieve' shows ranked chunks; 'answer' runs fast cited RAG; "
            "'agent' runs full Agentic RAG; 'global' runs Louvain map-reduce; "
            "'auto' adaptively routes based on query complexity"
        ),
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
    parser.add_argument("--fiscal-period", type=str, default=None)
    parser.add_argument("--date-from", type=str, default=None)
    parser.add_argument("--date-to", type=str, default=None)
    parser.add_argument("--tenant-id", type=str, default=None)
    parser.add_argument("--acl-group", action="append", default=None)
    parser.add_argument("--sensitivity", action="append", default=None)
    parser.add_argument("--no-optimizer", action="store_true")
    parser.add_argument("--stream", action="store_true", help="Stream routing & tool step progress")
    parser.add_argument("--thread-id", type=str, default=None, help="Session thread ID for memory")
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Start a multi-turn interactive session (forces generation mode)",
    )
    parser.add_argument("--log-level", type=str, default="WARNING")
    args = parser.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.WARNING))

    if not args.interactive and not args.query:
        parser.error("Provide a query string or pass --interactive.")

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
        fiscal_periods=[args.fiscal_period] if args.fiscal_period else None,
        date_from=date.fromisoformat(args.date_from) if args.date_from else None,
        date_to=date.fromisoformat(args.date_to) if args.date_to else None,
        tenant_id=args.tenant_id,
        acl_groups=args.acl_group,
        sensitivities=args.sensitivity,
    )
    active_filter = None if flt.is_empty() else flt

    route_map: dict[str, GenerationRoute | None] = {
        "answer": "fast_rag",
        "agent": "agentic",
        "global": "global_map_reduce",
        "auto": None,
    }

    pipeline = EnterpriseRAGPipeline(config, enable_llm_components=True)
    try:
        if args.interactive or args.mode in route_map:
            if config.llm.provider == "mock":
                console.print(
                    "[yellow]Note: --provider mock runs offline deterministic synthesis / mock "
                    "chat. Configure .env for Azure OpenAI production generation.[/yellow]"
                )
            orchestrator = AgenticRAGOrchestrator(pipeline)
            mode_override = route_map.get(args.mode)

            if args.interactive:
                thread_id = args.thread_id or "interactive-session"
                console.print(
                    f"[bold cyan]Interactive Agentic RAG session (thread={thread_id}). "
                    "Type 'exit' or 'quit' to stop.[/bold cyan]"
                )
                if args.query:
                    _run_generation_turn(
                        console,
                        orchestrator,
                        args.query,
                        security_filter=active_filter,
                        mode_override=mode_override,
                        thread_id=thread_id,
                        stream=args.stream,
                    )
                while True:
                    try:
                        user_q = input("\nQuery> ").strip()
                    except (EOFError, KeyboardInterrupt):
                        break
                    if not user_q or user_q.lower() in {"exit", "quit", ":q"}:
                        break
                    _run_generation_turn(
                        console,
                        orchestrator,
                        user_q,
                        security_filter=active_filter,
                        mode_override=mode_override,
                        thread_id=thread_id,
                        stream=args.stream,
                    )
                return 0

            assert args.query is not None
            _run_generation_turn(
                console,
                orchestrator,
                args.query,
                security_filter=active_filter,
                mode_override=mode_override,
                thread_id=args.thread_id,
                stream=args.stream,
            )
            return 0

        assert args.query is not None
        hits, trace = pipeline.retrieve(
            query=args.query,
            filters=active_filter,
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
