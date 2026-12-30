"""OpenAI-compatible FastAPI backend for Open WebUI and standard chat clients."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import re
import threading
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from src.agent.evidence import allowed_doc_ids_for_filter, merge_security_filter
from src.agent.rag_agent import AgenticRAGOrchestrator
from src.config import APIConfig, AppConfig, load_config
from src.pipeline import EnterpriseRAGPipeline
from src.schemas import AnalystResponse, GenerationRoute, RetrievalFilter, ToolCallTrace

logger = logging.getLogger(__name__)

RAG_MODELS: dict[str, tuple[GenerationRoute | None, str]] = {
    "enterprise-rag-auto": (
        None,
        "Adaptive financial analyst (routes between fast cited RAG, agentic tools, and global GraphRAG)",
    ),
    "enterprise-rag-fast": (
        "fast_rag",
        "Fast cited hybrid + graph RAG synthesis",
    ),
    "enterprise-rag-agentic": (
        "agentic",
        "Full LangChain v1 multi-step financial analyst with Excel, Vision, Graph, and AST calculator tools",
    ),
    "enterprise-rag-global": (
        "global_map_reduce",
        "Louvain community map-reduce synthesis for corpus-wide thematic questions",
    ),
}

_AUX_TASK_PATTERN = re.compile(r"(?im)^\s*###\s*Task\s*:")


class ChatMessage(BaseModel):
    """OpenAI Chat Completions message supporting string or multimodal content parts."""

    role: str
    content: str | list[dict[str, Any]] | None = None

    model_config = ConfigDict(extra="allow")


class ChatCompletionRequest(BaseModel):
    """Subset of OpenAI /v1/chat/completions payload plus optional RAG filter override."""

    model: str = "enterprise-rag-auto"
    messages: list[ChatMessage] = Field(min_length=1)
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None
    user: str | None = None
    rag_filter: RetrievalFilter | None = None

    model_config = ConfigDict(extra="allow")


def _extract_message_text(content: str | list[dict[str, Any]] | None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for item in content:
        if isinstance(item, dict) and item.get("type") == "text":
            text = item.get("text")
            if isinstance(text, str):
                parts.append(text)
    return "\n".join(parts)


def _extract_latest_user_query(messages: list[ChatMessage]) -> str:
    for msg in reversed(messages):
        if msg.role == "user":
            text = _extract_message_text(msg.content).strip()
            if text:
                return text
    return ""


def _is_open_webui_aux_task(messages: list[ChatMessage]) -> bool:
    """Detect Open WebUI auxiliary prompts (chat title, tags, follow-up suggestions)."""
    if not messages:
        return False
    latest = _extract_message_text(messages[-1].content)
    return bool(_AUX_TASK_PATTERN.search(latest))


def _mock_aux_task_reply(messages: list[ChatMessage]) -> str:
    prompt = _extract_message_text(messages[-1].content)
    lower = prompt.lower()
    if "follow-up" in lower or "follow_ups" in lower or "follow up" in lower:
        return json.dumps(
            {
                "follow_ups": [
                    "Show the underlying table and source citations",
                    "Break down the key financial calculations",
                    "Compare these metrics across fiscal periods",
                ]
            }
        )
    if "broad tags" in lower or '"tags"' in lower:
        return json.dumps({"tags": ["Finance", "Enterprise RAG"]})
    if "title" in lower:
        # Derive a short fallback title from chat history snippet if present
        match = re.search(r"(?i)user:\s*(.+)", prompt)
        raw_topic = match.group(1).strip() if match else "Financial RAG Chat"
        words = [w for w in re.split(r"\s+", raw_topic) if w][:5]
        title = " ".join(words).strip(" .,:;?!\"'") or "Financial RAG Chat"
        return json.dumps({"title": title})
    return json.dumps({"status": "ok"})


async def _run_aux_task(
    pipeline: EnterpriseRAGPipeline,
    messages: list[ChatMessage],
) -> str:
    """Serve Open WebUI title/tag/follow-up tasks without running RAG retrieval."""
    if pipeline.config.llm.provider == "mock":
        return _mock_aux_task_reply(messages)

    llm = pipeline.fast_llm or pipeline.chat_llm
    if llm is None:
        return _mock_aux_task_reply(messages)

    lc_messages: list[BaseMessage] = []
    for msg in messages:
        text = _extract_message_text(msg.content)
        if msg.role == "system":
            lc_messages.append(SystemMessage(content=text))
        elif msg.role == "assistant":
            lc_messages.append(AIMessage(content=text))
        else:
            lc_messages.append(HumanMessage(content=text))

    result = await llm.ainvoke(lc_messages)
    content = getattr(result, "content", "")
    return content if isinstance(content, str) else str(content)


def _split_csv_header(raw: str | None, *, lower: bool = False) -> list[str] | None:
    if not raw:
        return None
    values = [part.strip() for part in raw.split(",") if part.strip()]
    if not values:
        return None
    return [v.lower() for v in values] if lower else values


def _parse_iso_date_header(raw: str | None, header_name: str) -> date | None:
    if not raw or not raw.strip():
        return None
    try:
        return date.fromisoformat(raw.strip())
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid ISO date for header {header_name}: {raw!r} (expected YYYY-MM-DD)",
        ) from exc


def _extract_filter_from_headers(request: Request) -> RetrievalFilter | None:
    headers = request.headers
    flt = RetrievalFilter(
        companies=_split_csv_header(headers.get("x-rag-company")),
        doc_types=_split_csv_header(headers.get("x-rag-doc-type")),
        file_formats=_split_csv_header(headers.get("x-rag-file-format"), lower=True),
        fiscal_periods=_split_csv_header(headers.get("x-rag-fiscal-period")),
        date_from=_parse_iso_date_header(headers.get("x-rag-date-from"), "X-RAG-Date-From"),
        date_to=_parse_iso_date_header(headers.get("x-rag-date-to"), "X-RAG-Date-To"),
        tenant_id=headers.get("x-rag-tenant-id") or None,
        acl_groups=_split_csv_header(headers.get("x-rag-acl-groups")),
        sensitivities=_split_csv_header(headers.get("x-rag-sensitivities")),
    )
    return None if flt.is_empty() else flt


def _resolve_thread_id(request: Request, body: ChatCompletionRequest) -> str | None:
    for hdr in ("x-openwebui-chat-id", "x-rag-thread-id"):
        val = request.headers.get(hdr)
        if val and val.strip():
            return val.strip()
    extra = body.model_extra or {}
    meta = extra.get("metadata")
    if isinstance(meta, dict):
        chat_id = meta.get("chat_id")
        if isinstance(chat_id, str) and chat_id.strip():
            return chat_id.strip()
    if body.user and body.user.strip():
        return body.user.strip()
    return None


def _escape_md_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ").strip()


def _format_tool_trace_line(trace: ToolCallTrace) -> str:
    args_str = json.dumps(trace.args, ensure_ascii=False, sort_keys=True)
    if len(args_str) > 160:
        args_str = args_str[:157] + "..."
    return (
        f"Step {trace.step}: `{trace.tool_name}({args_str})` -> "
        f"{trace.result_chars} chars ({trace.latency_ms:.0f}ms)\n"
    )


def _format_reasoning_event(event: dict[str, Any]) -> str | None:
    etype = event.get("type")
    if etype == "route":
        reason = event.get("reason", "")
        suffix = f" ({reason})" if reason else ""
        return f"Route selected: `{event.get('route', 'agentic')}`{suffix}\n"
    if etype == "status":
        msg = str(event.get("message", "")).strip()
        return f"{msg}\n" if msg else None
    if etype == "tool":
        trace = event.get("trace")
        if isinstance(trace, ToolCallTrace):
            return _format_tool_trace_line(trace)
    if etype == "verification":
        ver = event.get("verification")
        if ver is not None:
            badge = "PASSED" if ver.passed else "UNVERIFIED"
            repairs = event.get("repair_attempts", 0)
            return f"Verification: {badge} (cited={len(ver.cited_eids)}, repairs={repairs})\n"
    return None


def _format_reasoning_summary(resp: AnalystResponse) -> str:
    lines: list[str] = []
    reason = f" ({resp.trace.route_reason})" if resp.trace.route_reason else ""
    lines.append(f"Route selected: `{resp.trace.route}`{reason}")
    for tr in resp.trace.tool_calls:
        lines.append(_format_tool_trace_line(tr).rstrip("\n"))
    badge = "PASSED" if resp.verification.passed else "UNVERIFIED"
    lines.append(
        f"Verification: {badge} "
        f"(cited={len(resp.verification.cited_eids)}, repairs={resp.trace.repair_attempts})"
    )
    return "\n".join(lines)


def _format_analyst_appendix(resp: AnalystResponse, api_cfg: APIConfig) -> str:
    """Format citations table, calculations, verification notes, and footer appended after answer."""
    sections: list[str] = []

    if api_cfg.include_citations_section and resp.citations:
        rows = [
            "### Verified Citations",
            "| ID | Source | Doc ID | Tool |",
            "| :--- | :--- | :--- | :--- |",
        ]
        for item in resp.citations:
            rows.append(
                f"| `{_escape_md_cell(item.eid)}` | {_escape_md_cell(item.citation)} | "
                f"`{_escape_md_cell(item.doc_id)}` | `{_escape_md_cell(item.source_tool)}` |"
            )
        sections.append("\n".join(rows))

    if api_cfg.include_calculations_section and resp.calculations:
        calc_lines = ["### Deterministic Calculations"]
        for calc in resp.calculations:
            label = f"{calc.label}: " if calc.label else ""
            calc_lines.append(
                f"- **`[{calc.calc_id}]`** {label}`{calc.expression}` = **{calc.result}**"
            )
        sections.append("\n".join(calc_lines))

    if resp.conflicts_or_gaps:
        gap_lines = ["> **Verification Notes / Gaps**"]
        for gap in resp.conflicts_or_gaps:
            gap_lines.append(f"> - {gap}")
        sections.append("\n".join(gap_lines))

    if api_cfg.include_verification_footer:
        badge = "VERIFIED" if resp.verification.passed else "UNVERIFIED"
        total_ms = resp.trace.timings_ms.get("total_ms", 0.0)
        footer = (
            "---\n"
            f"*Status: **{badge}** | Route: `{resp.trace.route}` | "
            f"Confidence: `{resp.confidence}` | Evidence: `{resp.trace.evidence_count}` | "
            f"Tools: `{len(resp.trace.tool_calls)}` | Latency: `{total_ms:.0f}ms`*"
        )
        sections.append(footer)

    return "\n\n".join(part for part in sections if part)


def _format_analyst_markdown(resp: AnalystResponse, api_cfg: APIConfig) -> str:
    answer = resp.answer.strip()
    appendix = _format_analyst_appendix(resp, api_cfg)
    if answer and appendix:
        return f"{answer}\n\n{appendix}"
    return answer or appendix


def _chunk_text(text: str, chunk_size: int = 160) -> list[str]:
    if not text:
        return []
    return [text[i : i + chunk_size] for i in range(0, len(text), chunk_size)]


def _sse_chunk(
    *,
    completion_id: str,
    created: int,
    model: str,
    delta: dict[str, Any],
    finish_reason: str | None = None,
) -> str:
    payload = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": finish_reason,
            }
        ],
    }
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _openai_completion_payload(
    *,
    completion_id: str,
    created: int,
    model: str,
    content: str,
    reasoning_content: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "assistant",
        "content": content,
    }
    if reasoning_content:
        message["reasoning_content"] = reasoning_content

    payload: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }
    if extra_metadata is not None:
        payload["rag_metadata"] = extra_metadata
    return payload


def create_app(
    config: AppConfig | None = None,
    *,
    pipeline: EnterpriseRAGPipeline | None = None,
    orchestrator: AgenticRAGOrchestrator | None = None,
) -> FastAPI:
    """Create the OpenAI-compatible FastAPI application backed by ``AgenticRAGOrchestrator``."""
    cfg = config or load_config()
    started_at = int(time.time())

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        owned_pipeline: EnterpriseRAGPipeline | None = None
        if pipeline is not None:
            active_pipeline = pipeline
        else:
            owned_pipeline = EnterpriseRAGPipeline(cfg, enable_llm_components=True)
            active_pipeline = owned_pipeline

        active_orchestrator = orchestrator or AgenticRAGOrchestrator(active_pipeline)
        app.state.config = cfg
        app.state.pipeline = active_pipeline
        app.state.orchestrator = active_orchestrator
        logger.info(
            "Enterprise Finance RAG API ready (provider=%s, models=%s)",
            cfg.llm.provider,
            ", ".join(RAG_MODELS),
        )
        try:
            yield
        finally:
            if owned_pipeline is not None:
                owned_pipeline.close()
                logger.info("Closed EnterpriseRAGPipeline handles cleanly.")

    app = FastAPI(
        title="Enterprise Finance RAG API (OpenAI-Compatible)",
        version="0.1.0",
        description=(
            "OpenAI-compatible Chat Completions server wrapping EnterpriseRAGPipeline and "
            "AgenticRAGOrchestrator for Open WebUI and standard OpenAI SDK clients."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _require_auth(authorization: str | None = Header(default=None)) -> None:
        expected = cfg.api.api_key
        if not expected:
            return
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing or invalid Bearer API key.",
                headers={"WWW-Authenticate": "Bearer"},
            )
        token = authorization[7:].strip()
        if not hmac.compare_digest(token, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid API key.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.get("/health")
    async def health(request: Request) -> dict[str, Any]:
        active_pipeline: EnterpriseRAGPipeline = request.app.state.pipeline
        docs = active_pipeline.parent_store.list_documents()
        return {
            "status": "ok",
            "provider": cfg.llm.provider,
            "embedding_provider": cfg.embedding.provider,
            "indexed_documents": len(docs),
            "models": list(RAG_MODELS),
        }

    @app.get("/v1/models", dependencies=[Depends(_require_auth)])
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": model_id,
                    "object": "model",
                    "created": started_at,
                    "owned_by": "enterprise-finance-rag",
                    "description": description,
                }
                for model_id, (_route, description) in RAG_MODELS.items()
            ],
        }

    @app.get("/v1/documents", dependencies=[Depends(_require_auth)])
    async def list_documents(
        request: Request,
        company: str | None = Query(default=None),
        doc_type: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        active_pipeline: EnterpriseRAGPipeline = request.app.state.pipeline
        header_filter = _extract_filter_from_headers(request)
        query_filter = RetrievalFilter(
            companies=[company] if company else None,
            doc_types=[doc_type] if doc_type else None,
        )
        effective_filter, impossible = merge_security_filter(
            header_filter,
            None if query_filter.is_empty() else query_filter,
            entity_registry=active_pipeline.entity_registry,
        )
        if impossible:
            return {"total": 0, "documents": []}
        allowed_ids = allowed_doc_ids_for_filter(active_pipeline, effective_filter)
        docs = active_pipeline.parent_store.list_documents()
        if allowed_ids is not None:
            docs = [d for d in docs if str(d["doc_id"]) in allowed_ids]
        return {
            "total": len(docs),
            "documents": docs[:limit],
        }

    @app.post("/v1/chat/completions", dependencies=[Depends(_require_auth)])
    async def chat_completions(request: Request, body: ChatCompletionRequest) -> Any:
        if body.model not in RAG_MODELS:
            return JSONResponse(
                status_code=status.HTTP_400_BAD_REQUEST,
                content={
                    "error": {
                        "message": (
                            f"Unknown model {body.model!r}. "
                            f"Available models: {', '.join(RAG_MODELS)}."
                        ),
                        "type": "invalid_request_error",
                        "param": "model",
                        "code": "model_not_found",
                    }
                },
            )

        active_pipeline: EnterpriseRAGPipeline = request.app.state.pipeline
        active_orchestrator: AgenticRAGOrchestrator = request.app.state.orchestrator
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        # Handle Open WebUI internal title / tag / follow-up generation tasks cleanly
        if _is_open_webui_aux_task(body.messages):
            aux_reply = await _run_aux_task(active_pipeline, body.messages)
            if body.stream:

                async def _aux_stream() -> AsyncIterator[str]:
                    yield _sse_chunk(
                        completion_id=completion_id,
                        created=created,
                        model=body.model,
                        delta={"role": "assistant", "content": aux_reply},
                    )
                    yield _sse_chunk(
                        completion_id=completion_id,
                        created=created,
                        model=body.model,
                        delta={},
                        finish_reason="stop",
                    )
                    yield "data: [DONE]\n\n"

                return StreamingResponse(_aux_stream(), media_type="text/event-stream")

            return _openai_completion_payload(
                completion_id=completion_id,
                created=created,
                model=body.model,
                content=aux_reply,
            )

        query = _extract_latest_user_query(body.messages)
        if not query:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Request messages must contain at least one non-empty user message.",
            )

        mode_override, _desc = RAG_MODELS[body.model]
        header_filter = _extract_filter_from_headers(request)
        effective_filter, impossible = merge_security_filter(
            header_filter,
            body.rag_filter,
            entity_registry=active_pipeline.entity_registry,
        )
        if impossible:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Requested rag_filter is disjoint from authorized header scope.",
            )
        thread_id = _resolve_thread_id(request, body)

        if not body.stream:
            resp = await active_orchestrator.arun(
                query,
                security_filter=effective_filter,
                mode_override=mode_override,
                thread_id=thread_id,
            )
            markdown = _format_analyst_markdown(resp, cfg.api)
            reasoning = _format_reasoning_summary(resp) if cfg.api.include_reasoning_trace else None
            return _openai_completion_payload(
                completion_id=completion_id,
                created=created,
                model=body.model,
                content=markdown,
                reasoning_content=reasoning,
                extra_metadata={
                    "route": resp.trace.route,
                    "confidence": resp.confidence,
                    "verification_passed": resp.verification.passed,
                    "citations": [c.model_dump() for c in resp.citations],
                    "calculations": [c.model_dump() for c in resp.calculations],
                    "timings_ms": resp.trace.timings_ms,
                },
            )

        async def _rag_event_stream() -> AsyncIterator[str]:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

            def _worker() -> None:
                try:
                    for event in active_orchestrator.stream(
                        query,
                        security_filter=effective_filter,
                        mode_override=mode_override,
                        thread_id=thread_id,
                        stream_tokens=cfg.api.stream_tokens,
                    ):
                        loop.call_soon_threadsafe(queue.put_nowait, ("event", event))
                except Exception as exc:
                    logger.exception("Error during streaming RAG execution")
                    loop.call_soon_threadsafe(queue.put_nowait, ("error", str(exc)))
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

            worker = threading.Thread(target=_worker, daemon=True)
            worker.start()

            yield _sse_chunk(
                completion_id=completion_id,
                created=created,
                model=body.model,
                delta={"role": "assistant"},
            )

            streamed_any_token = False
            while True:
                kind, payload = await queue.get()
                if kind == "done":
                    break
                if kind == "error":
                    yield _sse_chunk(
                        completion_id=completion_id,
                        created=created,
                        model=body.model,
                        delta={"content": f"\n\n**Error:** {payload}"},
                    )
                    break

                event: dict[str, Any] = payload
                etype = event.get("type")
                if etype == "token":
                    token_text = str(event.get("text", ""))
                    if token_text:
                        streamed_any_token = True
                        yield _sse_chunk(
                            completion_id=completion_id,
                            created=created,
                            model=body.model,
                            delta={"content": token_text},
                        )
                elif etype == "final":
                    resp: AnalystResponse = event["response"]
                    if event.get("tokens_streamed") or streamed_any_token:
                        appendix = _format_analyst_appendix(resp, cfg.api)
                        if appendix:
                            for part in _chunk_text(f"\n\n{appendix}"):
                                yield _sse_chunk(
                                    completion_id=completion_id,
                                    created=created,
                                    model=body.model,
                                    delta={"content": part},
                                )
                    else:
                        markdown = _format_analyst_markdown(resp, cfg.api)
                        for part in _chunk_text(markdown):
                            yield _sse_chunk(
                                completion_id=completion_id,
                                created=created,
                                model=body.model,
                                delta={"content": part},
                            )
                elif cfg.api.include_reasoning_trace and not streamed_any_token:
                    note = _format_reasoning_event(event)
                    if note:
                        yield _sse_chunk(
                            completion_id=completion_id,
                            created=created,
                            model=body.model,
                            delta={"reasoning_content": note},
                        )

            yield _sse_chunk(
                completion_id=completion_id,
                created=created,
                model=body.model,
                delta={},
                finish_reason="stop",
            )
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _rag_event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return app
