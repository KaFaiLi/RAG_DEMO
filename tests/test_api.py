"""100% offline tests for the OpenAI-compatible FastAPI server (Open WebUI integration)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from src.api.server import RAG_MODELS, create_app
from src.config import AppConfig, load_config
from src.pipeline import EnterpriseRAGPipeline
from src.schemas import (
    AgentTrace,
    AnalystResponse,
    CalculationRecord,
    EvidenceItem,
    GenerationRoute,
    RetrievalFilter,
    ToolCallTrace,
    VerificationReport,
)


def _make_mock_config(tmp_path: Path, *, api_key: str | None = None) -> AppConfig:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "msft_fy26_q4.md").write_text(
        "# Microsoft FY26 Q4 Earnings Release\n\n"
        "Microsoft reported FY26 Q4 revenue of $76.4 billion, up 18% year-over-year. "
        "Microsoft Cloud revenue reached $46.7 billion.\n",
        encoding="utf-8",
    )
    (raw_dir / "hkma_ca_g_5.md").write_text(
        "# HKMA Supervisory Policy Manual CA-G-5\n\n"
        "Authorized institutions must maintain adequate Common Equity Tier 1 capital "
        "buffers under Basel III liquidity and capital standards.\n",
        encoding="utf-8",
    )
    return load_config(
        overrides={
            "project": {
                "raw_data_dir": str(raw_dir),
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
                "cache_path": str(tmp_path / "embedding_cache.db"),
            },
            "llm": {"provider": "mock"},
            "reranker": {"provider": "lexical"},
            "vector_store": {
                "storage_path": str(tmp_path / "qdrant_storage"),
                "collection_name": "test_api_collection",
                "url": None,
            },
            "graph": {
                "enabled": True,
                "storage_path": str(tmp_path / "graph_store.db"),
                "enable_llm_extraction": False,
                "enable_community_llm_summaries": False,
            },
            "api": {
                "api_key": api_key,
            },
        }
    )


class _RecordingOrchestrator:
    """Lightweight deterministic orchestrator stub for verifying API contract & SSE framing."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def _build_response(self, query: str, route: GenerationRoute) -> AnalystResponse:
        return AnalystResponse(
            answer=f"Microsoft FY26 Q4 revenue was $76.4 billion [E1], up 18% YoY [C1] ({query}).",
            citations=[
                EvidenceItem(
                    eid="E1",
                    doc_id="msft_fy26_q4",
                    parent_id="msft_fy26_q4::p0",
                    citation="Microsoft FY26 Q4 Earnings | Section 1",
                    excerpt="Revenue was $76.4 billion.",
                    source_tool="search_financial_documents",
                )
            ],
            calculations=[
                CalculationRecord(
                    calc_id="C1",
                    expression="(76.4 - 64.7) / 64.7 * 100",
                    result="18.08%",
                    label="YoY Revenue Growth",
                )
            ],
            conflicts_or_gaps=[],
            confidence="high",
            verification=VerificationReport(passed=True, cited_eids=["E1"]),
            trace=AgentTrace(
                route=route,
                route_reason="stub-test",
                iterations=1,
                tool_calls=[
                    ToolCallTrace(
                        step=1,
                        tool_name="search_financial_documents",
                        args={"query": query},
                        latency_ms=12.5,
                        result_chars=320,
                        evidence_ids=["E1"],
                    )
                ],
                doc_ids_consulted=["msft_fy26_q4"],
                evidence_count=1,
                timings_ms={"total_ms": 25.0},
            ),
        )

    async def arun(
        self,
        query: str,
        *,
        security_filter: RetrievalFilter | None = None,
        mode_override: GenerationRoute | str | None = None,
        thread_id: str | None = None,
    ) -> AnalystResponse:
        route: GenerationRoute = (
            mode_override
            if mode_override in ("fast_rag", "agentic", "global_map_reduce")
            else "agentic"
        )
        self.calls.append(
            {
                "method": "arun",
                "query": query,
                "security_filter": security_filter,
                "mode_override": mode_override,
                "thread_id": thread_id,
            }
        )
        return self._build_response(query, route)

    def stream(
        self,
        query: str,
        *,
        security_filter: RetrievalFilter | None = None,
        mode_override: GenerationRoute | str | None = None,
        thread_id: str | None = None,
        stream_tokens: bool = False,
    ) -> Iterator[dict[str, Any]]:
        route: GenerationRoute = (
            mode_override
            if mode_override in ("fast_rag", "agentic", "global_map_reduce")
            else "agentic"
        )
        self.calls.append(
            {
                "method": "stream",
                "query": query,
                "security_filter": security_filter,
                "mode_override": mode_override,
                "thread_id": thread_id,
                "stream_tokens": stream_tokens,
            }
        )
        resp = self._build_response(query, route)
        yield {"type": "route", "route": route, "reason": "stub-test", "confidence": 0.95}
        yield {"type": "status", "message": "Running agentic financial analyst tools..."}
        yield {"type": "tool", "trace": resp.trace.tool_calls[0]}
        if stream_tokens:
            mid = len(resp.answer) // 2
            yield {"type": "token", "text": resp.answer[:mid]}
            yield {"type": "token", "text": resp.answer[mid:]}
        yield {"type": "verification", "verification": resp.verification, "repair_attempts": 0}
        yield {"type": "final", "response": resp, "tokens_streamed": stream_tokens}


@pytest.fixture
def indexed_mock_pipeline(tmp_path: Path) -> Iterator[tuple[AppConfig, EnterpriseRAGPipeline]]:
    cfg = _make_mock_config(tmp_path)
    pipeline = EnterpriseRAGPipeline(cfg, enable_llm_components=True)
    try:
        pipeline.ingest(reset=True)
        yield cfg, pipeline
    finally:
        pipeline.close()


def test_health_models_and_documents_endpoints(
    indexed_mock_pipeline: tuple[AppConfig, EnterpriseRAGPipeline],
) -> None:
    cfg, pipeline = indexed_mock_pipeline
    app = create_app(cfg, pipeline=pipeline)

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "ok"
        assert hdata["provider"] == "mock"
        assert hdata["indexed_documents"] >= 2

        models = client.get("/v1/models")
        assert models.status_code == 200
        mdata = models.json()
        assert mdata["object"] == "list"
        returned_ids = {item["id"] for item in mdata["data"]}
        assert returned_ids == set(RAG_MODELS)

        docs = client.get("/v1/documents")
        assert docs.status_code == 200
        assert docs.json()["total"] >= 2


def test_chat_completions_non_streaming_and_streaming_with_real_mock_pipeline(
    indexed_mock_pipeline: tuple[AppConfig, EnterpriseRAGPipeline],
) -> None:
    cfg, pipeline = indexed_mock_pipeline
    app = create_app(cfg, pipeline=pipeline)

    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "enterprise-rag-fast",
                "messages": [{"role": "user", "content": "Microsoft FY26 Q4 revenue"}],
                "stream": False,
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "chat.completion"
        assert body["model"] == "enterprise-rag-fast"
        msg = body["choices"][0]["message"]
        assert msg["role"] == "assistant"
        assert len(msg["content"]) > 20
        assert "Route selected: `fast_rag`" in msg["reasoning_content"]
        assert body["rag_metadata"]["route"] == "fast_rag"

        # Streaming SSE path
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={
                "model": "enterprise-rag-fast",
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": "Microsoft FY26 Q4 revenue"}],
                    }
                ],
                "stream": True,
            },
        ) as stream_resp:
            assert stream_resp.status_code == 200
            assert stream_resp.headers["content-type"].startswith("text/event-stream")
            raw_lines = [line for line in stream_resp.iter_lines() if line.startswith("data: ")]

        assert raw_lines[-1] == "data: [DONE]"
        chunks = [json.loads(line[6:]) for line in raw_lines[:-1]]
        reasoning_text = "".join(
            c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks
        )
        content_chunks = [
            c["choices"][0]["delta"]["content"]
            for c in chunks
            if c["choices"][0]["delta"].get("content")
        ]
        content_text = "".join(content_chunks)
        assert "Route selected: `fast_rag`" in reasoning_text
        assert "Retrieving and reranking" in reasoning_text
        assert len(content_chunks) >= 2
        assert len(content_text) > 20
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

        # Ensure no reasoning_content is emitted after the first answer token starts streaming
        first_content_idx = next(
            i for i, c in enumerate(chunks) if c["choices"][0]["delta"].get("content")
        )
        late_reasoning = [
            c
            for c in chunks[first_content_idx:]
            if c["choices"][0]["delta"].get("reasoning_content")
        ]
        assert late_reasoning == []


def test_streaming_reasoning_markdown_headers_and_thread_id(
    indexed_mock_pipeline: tuple[AppConfig, EnterpriseRAGPipeline],
) -> None:
    cfg, pipeline = indexed_mock_pipeline
    stub = _RecordingOrchestrator()
    app = create_app(cfg, pipeline=pipeline, orchestrator=stub)  # type: ignore[arg-type]

    with TestClient(app) as client:
        with client.stream(
            "POST",
            "/v1/chat/completions",
            headers={
                "X-OpenWebUI-Chat-Id": "owui-chat-99",
                "X-RAG-Company": "Microsoft",
                "X-RAG-Tenant-Id": "tenant-alpha",
                "X-RAG-ACL-Groups": "finance,exec",
                "X-RAG-Date-From": "2026-01-01",
            },
            json={
                "model": "enterprise-rag-agentic",
                "messages": [{"role": "user", "content": "What was Microsoft FY26 Q4 revenue?"}],
                "stream": True,
            },
        ) as stream_resp:
            assert stream_resp.status_code == 200
            raw_lines = [line for line in stream_resp.iter_lines() if line.startswith("data: ")]

        assert raw_lines[-1] == "data: [DONE]"
        chunks = [json.loads(line[6:]) for line in raw_lines[:-1]]
        reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks)
        content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)

        assert "search_financial_documents" in reasoning
        assert "Running agentic financial analyst tools" in reasoning
        # Live tokens streamed without duplicating the answer body
        assert content.count("Microsoft FY26 Q4 revenue was $76.4 billion") == 1
        assert "### Verified Citations" in content
        assert "`E1`" in content
        assert "### Deterministic Calculations" in content
        assert "**`[C1]`**" in content
        assert "Status: **VERIFIED**" in content

        # Verify no reasoning_content arrives after answer tokens start
        first_content_idx = next(
            i for i, c in enumerate(chunks) if c["choices"][0]["delta"].get("content")
        )
        assert not any(
            c["choices"][0]["delta"].get("reasoning_content") for c in chunks[first_content_idx:]
        )

        assert len(stub.calls) == 1
        recorded = stub.calls[0]
        assert recorded["mode_override"] == "agentic"
        assert recorded["stream_tokens"] is True
        assert recorded["thread_id"] == "owui-chat-99"
        flt: RetrievalFilter = recorded["security_filter"]
        assert flt.companies == ["Microsoft"]
        assert flt.tenant_id == "tenant-alpha"
        assert flt.acl_groups == ["finance", "exec"]
        assert flt.date_from == date(2026, 1, 1)


def test_open_webui_aux_tasks_bypass_orchestrator(
    indexed_mock_pipeline: tuple[AppConfig, EnterpriseRAGPipeline],
) -> None:
    cfg, pipeline = indexed_mock_pipeline
    stub = _RecordingOrchestrator()
    app = create_app(cfg, pipeline=pipeline, orchestrator=stub)  # type: ignore[arg-type]

    with TestClient(app) as client:
        title_resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "enterprise-rag-auto",
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "### Task:\nGenerate a concise, 3-5 word title.\n"
                            "User: Compare Microsoft FY26 Q4 cloud revenue"
                        ),
                    }
                ],
                "stream": False,
            },
        )
        assert title_resp.status_code == 200
        title_json = json.loads(title_resp.json()["choices"][0]["message"]["content"])
        assert "title" in title_json
        assert "Microsoft" in title_json["title"]

        follow_resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "enterprise-rag-auto",
                "messages": [
                    {
                        "role": "user",
                        "content": "### Task:\nSuggest 3-5 relevant follow-up questions.",
                    }
                ],
                "stream": False,
            },
        )
        assert follow_resp.status_code == 200
        follow_json = json.loads(follow_resp.json()["choices"][0]["message"]["content"])
        assert len(follow_json["follow_ups"]) >= 1

        # Orchestrator was never invoked for auxiliary UI tasks
        assert stub.calls == []


def test_bearer_auth_and_error_handling(tmp_path: Path) -> None:
    cfg = _make_mock_config(tmp_path, api_key="secret-rag-token")
    pipeline = EnterpriseRAGPipeline(cfg, enable_llm_components=True)
    try:
        pipeline.ingest(reset=True)
        app = create_app(cfg, pipeline=pipeline)
        with TestClient(app) as client:
            # Missing auth -> 401
            assert client.get("/v1/models").status_code == 401
            # Wrong token -> 401
            assert (
                client.get("/v1/models", headers={"Authorization": "Bearer wrong"}).status_code
                == 401
            )
            # Valid token -> 200
            valid_headers = {"Authorization": "Bearer secret-rag-token"}
            assert client.get("/v1/models", headers=valid_headers).status_code == 200

            # Unknown model -> 400 OpenAI error shape
            bad_model = client.post(
                "/v1/chat/completions",
                headers=valid_headers,
                json={
                    "model": "gpt-does-not-exist",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
            assert bad_model.status_code == 400
            assert bad_model.json()["error"]["code"] == "model_not_found"

            # Invalid date header -> 400
            bad_date = client.post(
                "/v1/chat/completions",
                headers={**valid_headers, "X-RAG-Date-From": "not-a-date"},
                json={
                    "model": "enterprise-rag-auto",
                    "messages": [{"role": "user", "content": "Hello"}],
                },
            )
            assert bad_date.status_code == 400
    finally:
        pipeline.close()


def test_agentic_stream_ignores_nested_tool_llm_chunks(
    indexed_mock_pipeline: tuple[AppConfig, EnterpriseRAGPipeline],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nested LLM calls inside LangGraph 'tools' nodes (e.g. reranker JSON) must not leak."""
    from langchain_core.messages import AIMessage, AIMessageChunk
    from src.agent.rag_agent import AgenticRAGOrchestrator

    _cfg, pipeline = indexed_mock_pipeline
    orch = AgenticRAGOrchestrator(pipeline)

    class _FakeAgent:
        def stream(self, _inp: Any, **_kwargs: Any) -> Iterator[tuple[str, Any]]:
            # Simulated inner reranker JSON emitted from the 'tools' node (must be filtered out)
            yield (
                "messages",
                (
                    AIMessageChunk(content='{"scores":[{"index":0,"score":9.5}]}'),
                    {"langgraph_node": "tools"},
                ),
            )
            # Final answer tokens emitted from the main 'model' node (must stream live)
            yield (
                "messages",
                (AIMessageChunk(content="Microsoft revenue "), {"langgraph_node": "model"}),
            )
            yield ("messages", (AIMessageChunk(content="was $90.0B."), {"langgraph_node": "model"}))
            yield ("values", {"messages": [AIMessage(content="Microsoft revenue was $90.0B.")]})

    monkeypatch.setattr("src.agent.rag_agent.build_rag_agent", lambda *_a, **_kw: _FakeAgent())

    events = list(orch.stream("Microsoft revenue", mode_override="agentic", stream_tokens=True))
    tokens = [e["text"] for e in events if e.get("type") == "token"]
    assert tokens == ["Microsoft revenue ", "was $90.0B."]
    assert not any("scores" in t for t in tokens)
    final_events = [e for e in events if e.get("type") == "final"]
    assert len(final_events) == 1
    assert final_events[0]["tokens_streamed"] is True
    assert final_events[0]["response"].answer == "Microsoft revenue was $90.0B."
