"""LangChain v1 ``create_agent`` analyst, budget middleware & AgenticRAGOrchestrator."""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from collections.abc import Awaitable, Callable, Iterator
from typing import Any, Literal

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse, hook_config
from langchain_core.messages import AIMessage, AIMessageChunk, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import AzureChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from src.agent.evidence import EvidenceLedger, allowed_doc_ids_for_filter
from src.agent.router import QueryComplexityRouter
from src.agent.synthesizer import FastCitedSynthesizer, GlobalMapReduceSynthesizer
from src.agent.tools import build_rag_tools, safe_calculate
from src.agent.verifier import (
    extract_cited_eids,
    is_abstention_answer,
    verify_response,
)
from src.pipeline import EnterpriseRAGPipeline
from src.schemas import (
    AgentTrace,
    AnalystResponse,
    EvidenceItem,
    GenerationRoute,
    RetrievalFilter,
    ToolCallTrace,
    VerificationReport,
)

logger = logging.getLogger(__name__)

_BUDGET_WRAPUP_DIRECTIVE = (
    "\n\n[FINAL STEP — TOOL BUDGET EXHAUSTED]\n"
    "Do NOT attempt to call any further tools. Synthesize the best possible grounded answer "
    "now using ONLY the [E#] evidence items and [C#] calculations already gathered above. "
    "Cite every claim with its exact [E#] or [C#] ID, and explicitly list any unresolved gaps."
)


def build_analyst_system_prompt(
    pipeline: EnterpriseRAGPipeline,
    *,
    security_filter: RetrievalFilter | None = None,
) -> str:
    """Build a dynamic analyst prompt anchored to reference_date and accessible corpus metadata."""
    ref_date = pipeline.config.query_optimizer.reference_date
    allowed_docs = allowed_doc_ids_for_filter(pipeline, security_filter)
    docs = pipeline.parent_store.list_documents()
    if allowed_docs is not None:
        docs = [d for d in docs if str(d["doc_id"]) in allowed_docs]

    companies = sorted({str(d["company"]) for d in docs if d.get("company")})
    doc_types = sorted({str(d["doc_type"]) for d in docs if d.get("doc_type")})

    catalog_lines: list[str] = [f"Reference date (today): {ref_date}."]
    if companies:
        shown = ", ".join(companies[:20])
        suffix = f" (+{len(companies) - 20} more)" if len(companies) > 20 else ""
        catalog_lines.append(f"Indexed companies/regulators in scope: {shown}{suffix}.")
    if doc_types:
        catalog_lines.append(f"Indexed doc_types in scope: {', '.join(doc_types[:16])}.")
    catalog_context = "\n".join(catalog_lines)

    return (
        "You are a senior enterprise financial analyst assistant backed by a multimodal corporate "
        "and regulatory RAG knowledge base (SEC 10-K Excel workbooks, HKMA/Fed/BoE regulatory "
        "PDFs & statistical sheets, earnings slide decks, press releases, transcripts, Outlook "
        "emails with nested attachments, and macroeconomic charts).\n\n"
        f"{catalog_context}\n\n"
        "Progressive-Disclosure Workflow:\n"
        "1. SCOUT FIRST: Start with `search_financial_documents` (and `list_indexed_documents` "
        "when unsure which files, companies, or fiscal periods exist). Search results return "
        "compact previews tagged with evidence IDs `[E#]`, `doc_id`, `parent_id`, and `parent_index`.\n"
        "2. DRILL DOWN SELECTIVELY:\n"
        "   - When a preview is truncated or spans a multi-part table/footnote, call "
        "`read_chunk_context(parent_id, window=1)` to inspect the full text and adjacent chunks.\n"
        "   - For exact balance sheet, income statement, or statistical workbook rows/columns, call "
        "`inspect_excel_sheet` (use `row_query`, `row_offset`, and `col_start` on large sheets).\n"
        "   - For charts, diagrams, or embedded slide/email visuals, inspect metadata with "
        "`inspect_document_images` and zoom in on specific visual questions with `ask_document_image`.\n"
        "   - Use `get_related_documents(doc_id)` to traverse email ↔ nested attachments or peer filings.\n"
        "3. MULTI-HOP & THEMATIC GRAPH REASONING:\n"
        "   - For multi-hop entity/regulatory linkage, use `resolve_graph_entity`, "
        "`explore_entity_graph`, and `find_entity_path` to find exact connected `doc_id`s, then "
        "verify verbatim passages via `search_financial_documents(doc_ids=[...])`.\n"
        "   - For corpus-wide thematic questions, use `search_graph_communities`.\n"
        "4. SELF-CORRECT ON ZERO HITS: If a filtered search returns 0 matches, read the diagnostic "
        "hint, relax over-specific filters, or pivot via `list_indexed_documents` / graph tools.\n"
        "5. COMPUTE DETERMINISTICALLY: Use `financial_calculator` for ALL arithmetic (YoY %, "
        "margins, ratios, differences, run-rates). Cite calculation IDs `[C#]` alongside `[E#]`.\n"
        "6. CITE & RECONCILE STRICTLY: Cite every factual claim inline using the exact bracket ID "
        "returned by tools, e.g. `[E1]` (optionally with its source label). If sources conflict "
        "(e.g., GAAP vs Non-GAAP or different fiscal periods), reconcile both explicitly. "
        "If retrieved evidence is insufficient to answer, state clearly what is missing rather "
        "than fabricating numbers."
    )


class IterationBudgetMiddleware(AgentMiddleware[Any, Any]):
    """Enforce ``max_iterations`` gracefully by stripping tools on the final allowed turn."""

    def __init__(self, max_iterations: int = 8) -> None:
        super().__init__()
        self.max_iterations = max(1, max_iterations)
        self.calls = 0
        self.budget_exhausted = False

    def reset(self) -> None:
        self.calls = 0
        self.budget_exhausted = False

    def before_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        self.reset()
        return None

    async def abefore_agent(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        self.reset()
        return None

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        if self.calls >= self.max_iterations:
            self.budget_exhausted = True
            return {
                "jump_to": "end",
                "messages": [
                    AIMessage(
                        content=(
                            "Tool iteration budget reached before completion. "
                            "Please refine the query or inspect the collected evidence."
                        )
                    )
                ],
            }
        return None

    @hook_config(can_jump_to=["end"])
    async def abefore_model(self, state: Any, runtime: Any) -> dict[str, Any] | None:
        return self.before_model(state, runtime)

    def _apply_budget(self, request: ModelRequest[Any]) -> ModelRequest[Any]:
        self.calls += 1
        if self.calls >= self.max_iterations:
            self.budget_exhausted = True
            existing_sys = request.system_message
            base_text = (
                existing_sys.content
                if (existing_sys is not None and isinstance(existing_sys.content, str))
                else ""
            )
            return request.override(
                tools=[],
                system_message=SystemMessage(content=base_text + _BUDGET_WRAPUP_DIRECTIVE),
            )
        return request

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any] | AIMessage:
        return handler(self._apply_budget(request))

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any] | AIMessage:
        return await handler(self._apply_budget(request))


def build_rag_agent(
    pipeline: EnterpriseRAGPipeline,
    *,
    security_filter: RetrievalFilter | None = None,
    ledger: EvidenceLedger | None = None,
    trace_sink: list[ToolCallTrace] | None = None,
    checkpointer: Any | None = None,
    budget_middleware: IterationBudgetMiddleware | None = None,
) -> Any:
    """Construct a LangChain v1 ``create_agent`` graph wired to ACL-safe multimodal RAG tools."""
    if pipeline.chat_llm is None:
        raise RuntimeError("build_rag_agent requires enable_llm_components=True on pipeline.")

    mw = budget_middleware or IterationBudgetMiddleware(
        max_iterations=pipeline.config.agent.max_iterations
    )
    tools = build_rag_tools(
        pipeline,
        security_filter=security_filter,
        ledger=ledger,
        trace_sink=trace_sink,
    )
    system_prompt = build_analyst_system_prompt(pipeline, security_filter=security_filter)
    agent_model: Any = pipeline.chat_llm
    if (
        isinstance(agent_model, AzureChatOpenAI)
        and agent_model.reasoning_effort is None
        and not agent_model.use_responses_api
        and (agent_model.deployment_name or "").lower().startswith("gpt-6")
    ):
        # GPT-6 Chat Completions rejects function tools unless reasoning_effort='none' or Responses API is used.
        agent_model = agent_model.model_copy(update={"reasoning_effort": "none"})
    return create_agent(
        model=agent_model,
        tools=tools,
        system_prompt=system_prompt,
        middleware=[mw],
        checkpointer=checkpointer,
    )


def _extract_chunk_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""


def _extract_last_ai_text(messages: list[Any]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            content = msg.content
            return content if isinstance(content, str) else str(content)
    if messages:
        content = getattr(messages[-1], "content", str(messages[-1]))
        return content if isinstance(content, str) else str(content)
    return ""


def _resolve_citations(answer: str, ledger: EvidenceLedger) -> list[EvidenceItem]:
    cited_eids = extract_cited_eids(answer)
    resolved: list[EvidenceItem] = []
    for eid in cited_eids:
        item = ledger.get(eid)
        if item is not None:
            resolved.append(item)
    return resolved


def _infer_confidence(
    answer: str,
    ledger: EvidenceLedger,
    verification: VerificationReport,
) -> Literal["high", "medium", "insufficient_evidence"]:
    if is_abstention_answer(answer) or not ledger.items():
        return "insufficient_evidence"
    if verification.passed and verification.cited_eids:
        return "high"
    return "medium"


def _security_filter_key(security_filter: RetrievalFilter | None) -> str:
    """Stable hash key isolating thread ledgers and checkpoints per security scope."""
    if security_filter is None or security_filter.is_empty():
        return ""
    return hashlib.sha256(security_filter.model_dump_json().encode("utf-8")).hexdigest()[:16]


class AgenticRAGOrchestrator:
    """Unified generation orchestrator: adaptive routing, ReAct agent, verification & memory."""

    def __init__(
        self,
        pipeline: EnterpriseRAGPipeline,
        *,
        checkpointer: Any | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.config = pipeline.config
        self.is_mock = pipeline.config.llm.provider == "mock"
        self.router = QueryComplexityRouter(
            config=pipeline.config,
            entity_registry=pipeline.entity_registry,
            llm=pipeline.fast_llm,
            is_mock=self.is_mock,
        )
        self.fast_synthesizer = FastCitedSynthesizer(pipeline)
        self.global_synthesizer = GlobalMapReduceSynthesizer(
            pipeline, fallback_synthesizer=self.fast_synthesizer
        )
        self.checkpointer = (
            checkpointer
            if checkpointer is not None
            else (InMemorySaver() if pipeline.config.agent.enable_memory else None)
        )
        self._thread_ledgers_lock = threading.Lock()
        self._thread_ledgers: dict[tuple[str, str], EvidenceLedger] = {}

    def _resolve_session_state(
        self,
        thread_id: str | None,
        security_filter: RetrievalFilter | None,
    ) -> tuple[EvidenceLedger, str | None]:
        """Return a thread-scoped ``EvidenceLedger`` + scoped checkpointer thread ID when stateful."""
        if not thread_id or self.checkpointer is None:
            return EvidenceLedger(), None
        flt_sig = _security_filter_key(security_filter)
        key = (thread_id, flt_sig)
        with self._thread_ledgers_lock:
            ledger = self._thread_ledgers.get(key)
            if ledger is None:
                ledger = EvidenceLedger()
                self._thread_ledgers[key] = ledger
        scoped_tid = f"{thread_id}::{flt_sig}" if flt_sig else thread_id
        return ledger, scoped_tid

    @staticmethod
    def _build_repair_prompt() -> ChatPromptTemplate:
        return ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are repairing a draft financial answer that failed citation or grounding "
                    "verification. Rewrite the answer using ONLY the valid [E#] evidence items "
                    "and [C#] calculations below. Fix every listed issue; never invent IDs or "
                    "numbers. If evidence is insufficient for any part, state the gap explicitly.",
                ),
                (
                    "human",
                    "Question: {query}\n\nVerification Issues:\n{issues}\n\n"
                    "Valid Evidence:\n{evidence}\n\nValid Calculations:\n{calcs}\n\n"
                    "Previous Draft:\n{draft}",
                ),
            ]
        )

    @staticmethod
    def _repair_payload(
        query: str,
        draft_answer: str,
        verification: VerificationReport,
        ledger: EvidenceLedger,
    ) -> dict[str, str]:
        valid_evidence = "\n\n".join(
            f"[{it.eid}] {it.citation}\n{it.excerpt[:1400]}" for it in ledger.items()[:12]
        )
        valid_calcs = (
            "\n".join(
                f"[{c.calc_id}] {c.label or 'calc'}: {c.expression} = {c.result}"
                for c in ledger.calculations()
            )
            or "(none)"
        )
        return {
            "query": query,
            "issues": "\n".join(f"- {iss}" for iss in verification.issues),
            "evidence": valid_evidence or "(none)",
            "calcs": valid_calcs,
            "draft": draft_answer,
        }

    def _repair_sync(
        self,
        query: str,
        draft_answer: str,
        verification: VerificationReport,
        ledger: EvidenceLedger,
    ) -> str:
        if self.pipeline.chat_llm is None or self.is_mock:
            return draft_answer
        prompt = self._build_repair_prompt()
        resp = (prompt | self.pipeline.chat_llm).invoke(
            self._repair_payload(query, draft_answer, verification, ledger)
        )
        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        return text.strip() or draft_answer

    async def _repair_async(
        self,
        query: str,
        draft_answer: str,
        verification: VerificationReport,
        ledger: EvidenceLedger,
    ) -> str:
        if self.pipeline.chat_llm is None or self.is_mock:
            return draft_answer
        prompt = self._build_repair_prompt()
        resp = await (prompt | self.pipeline.chat_llm).ainvoke(
            self._repair_payload(query, draft_answer, verification, ledger)
        )
        text = resp.content if isinstance(resp.content, str) else str(resp.content)
        return text.strip() or draft_answer

    def _run_verification_sync(
        self,
        query: str,
        answer: str,
        ledger: EvidenceLedger,
        *,
        allow_repair: bool = True,
    ) -> tuple[str, VerificationReport, int]:
        cfg = self.config.agent
        if not cfg.enable_verifier:
            return answer, VerificationReport(passed=True), 0

        report = verify_response(
            answer,
            ledger,
            llm=self.pipeline.fast_llm,
            is_mock=self.is_mock,
            enable_llm_check=cfg.enable_llm_faithfulness_check,
        )
        repairs = 0
        current = answer
        while (
            allow_repair
            and not report.passed
            and repairs < cfg.max_repair_attempts
            and self.pipeline.chat_llm is not None
            and not self.is_mock
            and ledger.items()
        ):
            repairs += 1
            current = self._repair_sync(query, current, report, ledger)
            report = verify_response(
                current,
                ledger,
                llm=self.pipeline.fast_llm,
                is_mock=self.is_mock,
                enable_llm_check=cfg.enable_llm_faithfulness_check,
            )
        return current, report, repairs

    async def _run_verification_async(
        self,
        query: str,
        answer: str,
        ledger: EvidenceLedger,
    ) -> tuple[str, VerificationReport, int]:
        cfg = self.config.agent
        if not cfg.enable_verifier:
            return answer, VerificationReport(passed=True), 0

        report = verify_response(
            answer,
            ledger,
            llm=self.pipeline.fast_llm,
            is_mock=self.is_mock,
            enable_llm_check=cfg.enable_llm_faithfulness_check,
        )
        repairs = 0
        current = answer
        while (
            not report.passed
            and repairs < cfg.max_repair_attempts
            and self.pipeline.chat_llm is not None
            and not self.is_mock
            and ledger.items()
        ):
            repairs += 1
            current = await self._repair_async(query, current, report, ledger)
            report = verify_response(
                current,
                ledger,
                llm=self.pipeline.fast_llm,
                is_mock=self.is_mock,
                enable_llm_check=cfg.enable_llm_faithfulness_check,
            )
        return current, report, repairs

    def _assemble_response(
        self,
        *,
        answer: str,
        route: GenerationRoute,
        route_reason: str,
        iterations: int,
        budget_exhausted: bool,
        ledger: EvidenceLedger,
        tool_traces: list[ToolCallTrace],
        verification: VerificationReport,
        repair_attempts: int,
        timings_ms: dict[str, float],
    ) -> AnalystResponse:
        citations = _resolve_citations(answer, ledger)
        conflicts_or_gaps = list(verification.issues) if not verification.passed else []
        if is_abstention_answer(answer) and not conflicts_or_gaps:
            conflicts_or_gaps.append("Insufficient evidence found in the accessible corpus.")

        return AnalystResponse(
            answer=answer,
            citations=citations,
            calculations=ledger.calculations(),
            conflicts_or_gaps=conflicts_or_gaps,
            confidence=_infer_confidence(answer, ledger, verification),
            verification=verification,
            trace=AgentTrace(
                route=route,
                route_reason=route_reason,
                iterations=iterations,
                tool_calls=tool_traces,
                doc_ids_consulted=ledger.doc_ids_consulted(),
                evidence_count=len(ledger.items()),
                repair_attempts=repair_attempts,
                budget_exhausted=budget_exhausted,
                timings_ms=timings_ms,
            ),
        )

    def run(
        self,
        query: str,
        *,
        security_filter: RetrievalFilter | None = None,
        mode_override: GenerationRoute | str | None = None,
        thread_id: str | None = None,
    ) -> AnalystResponse:
        """Execute routing, retrieval/agent loop, verification, and return ``AnalystResponse``."""
        t0 = time.perf_counter()
        t_route = time.perf_counter()
        decision = self.router.route(query, mode_override=mode_override)
        route_ms = round((time.perf_counter() - t_route) * 1000, 2)

        ledger, scoped_tid = self._resolve_session_state(thread_id, security_filter)
        tool_traces: list[ToolCallTrace] = []
        iterations = 1
        budget_exhausted = False

        t_gen = time.perf_counter()
        if decision.route == "fast_rag":
            answer = self.fast_synthesizer.run(
                query, ledger=ledger, security_filter=security_filter
            )
        elif decision.route == "global_map_reduce":
            answer = self.global_synthesizer.run(
                query, ledger=ledger, security_filter=security_filter
            )
        else:
            budget_mw = IterationBudgetMiddleware(max_iterations=self.config.agent.max_iterations)
            active_cp = self.checkpointer if scoped_tid else None
            agent = build_rag_agent(
                self.pipeline,
                security_filter=security_filter,
                ledger=ledger,
                trace_sink=tool_traces,
                checkpointer=active_cp,
                budget_middleware=budget_mw,
            )
            invoke_cfg: dict[str, Any] = {
                "recursion_limit": max(8, self.config.agent.max_iterations * 3 + 4)
            }
            if scoped_tid:
                invoke_cfg["configurable"] = {"thread_id": scoped_tid}
            result = agent.invoke(
                {"messages": [{"role": "user", "content": query}]},
                config=invoke_cfg,
            )
            answer = _extract_last_ai_text(result.get("messages", []))
            iterations = max(1, budget_mw.calls)
            budget_exhausted = budget_mw.budget_exhausted

        gen_ms = round((time.perf_counter() - t_gen) * 1000, 2)

        t_ver = time.perf_counter()
        final_answer, verification, repairs = self._run_verification_sync(query, answer, ledger)
        verify_ms = round((time.perf_counter() - t_ver) * 1000, 2)
        total_ms = round((time.perf_counter() - t0) * 1000, 2)

        return self._assemble_response(
            answer=final_answer,
            route=decision.route,
            route_reason=decision.reason,
            iterations=iterations,
            budget_exhausted=budget_exhausted,
            ledger=ledger,
            tool_traces=tool_traces,
            verification=verification,
            repair_attempts=repairs,
            timings_ms={
                "route_ms": route_ms,
                "generation_ms": gen_ms,
                "verify_ms": verify_ms,
                "total_ms": total_ms,
            },
        )

    async def arun(
        self,
        query: str,
        *,
        security_filter: RetrievalFilter | None = None,
        mode_override: GenerationRoute | str | None = None,
        thread_id: str | None = None,
    ) -> AnalystResponse:
        """Async execution supporting concurrent tool calls and async retrieval."""
        t0 = time.perf_counter()
        t_route = time.perf_counter()
        decision = self.router.route(query, mode_override=mode_override)
        route_ms = round((time.perf_counter() - t_route) * 1000, 2)

        ledger, scoped_tid = self._resolve_session_state(thread_id, security_filter)
        tool_traces: list[ToolCallTrace] = []
        iterations = 1
        budget_exhausted = False

        t_gen = time.perf_counter()
        if decision.route == "fast_rag":
            answer = await self.fast_synthesizer.arun(
                query, ledger=ledger, security_filter=security_filter
            )
        elif decision.route == "global_map_reduce":
            answer = await self.global_synthesizer.arun(
                query, ledger=ledger, security_filter=security_filter
            )
        else:
            budget_mw = IterationBudgetMiddleware(max_iterations=self.config.agent.max_iterations)
            active_cp = self.checkpointer if scoped_tid else None
            agent = build_rag_agent(
                self.pipeline,
                security_filter=security_filter,
                ledger=ledger,
                trace_sink=tool_traces,
                checkpointer=active_cp,
                budget_middleware=budget_mw,
            )
            invoke_cfg: dict[str, Any] = {
                "recursion_limit": max(8, self.config.agent.max_iterations * 3 + 4)
            }
            if scoped_tid:
                invoke_cfg["configurable"] = {"thread_id": scoped_tid}
            result = await agent.ainvoke(
                {"messages": [{"role": "user", "content": query}]},
                config=invoke_cfg,
            )
            answer = _extract_last_ai_text(result.get("messages", []))
            iterations = max(1, budget_mw.calls)
            budget_exhausted = budget_mw.budget_exhausted

        gen_ms = round((time.perf_counter() - t_gen) * 1000, 2)

        t_ver = time.perf_counter()
        final_answer, verification, repairs = await self._run_verification_async(
            query, answer, ledger
        )
        verify_ms = round((time.perf_counter() - t_ver) * 1000, 2)
        total_ms = round((time.perf_counter() - t0) * 1000, 2)

        return self._assemble_response(
            answer=final_answer,
            route=decision.route,
            route_reason=decision.reason,
            iterations=iterations,
            budget_exhausted=budget_exhausted,
            ledger=ledger,
            tool_traces=tool_traces,
            verification=verification,
            repair_attempts=repairs,
            timings_ms={
                "route_ms": route_ms,
                "generation_ms": gen_ms,
                "verify_ms": verify_ms,
                "total_ms": total_ms,
            },
        )

    def stream(
        self,
        query: str,
        *,
        security_filter: RetrievalFilter | None = None,
        mode_override: GenerationRoute | str | None = None,
        thread_id: str | None = None,
        stream_tokens: bool = False,
    ) -> Iterator[dict[str, Any]]:
        """Yield structured progress events (route, status, tool calls, tokens, verification, final)."""
        t0 = time.perf_counter()
        t_route = time.perf_counter()
        decision = self.router.route(query, mode_override=mode_override)
        route_ms = round((time.perf_counter() - t_route) * 1000, 2)
        yield {
            "type": "route",
            "route": decision.route,
            "reason": decision.reason,
            "confidence": decision.confidence,
        }

        ledger, scoped_tid = self._resolve_session_state(thread_id, security_filter)
        tool_traces: list[ToolCallTrace] = []
        iterations = 1
        budget_exhausted = False
        tokens_streamed = False

        t_gen = time.perf_counter()
        if decision.route == "fast_rag":
            yield {"type": "status", "message": "Retrieving and reranking financial documents..."}
            if stream_tokens:
                parts: list[str] = []
                for token in self.fast_synthesizer.stream(
                    query, ledger=ledger, security_filter=security_filter
                ):
                    parts.append(token)
                    tokens_streamed = True
                    yield {"type": "token", "text": token}
                answer = "".join(parts).strip()
            else:
                answer = self.fast_synthesizer.run(
                    query, ledger=ledger, security_filter=security_filter
                )
        elif decision.route == "global_map_reduce":
            yield {"type": "status", "message": "Mapping graph communities across corpus..."}
            if stream_tokens:
                parts = []
                for token in self.global_synthesizer.stream(
                    query, ledger=ledger, security_filter=security_filter
                ):
                    parts.append(token)
                    tokens_streamed = True
                    yield {"type": "token", "text": token}
                answer = "".join(parts).strip()
            else:
                answer = self.global_synthesizer.run(
                    query, ledger=ledger, security_filter=security_filter
                )
        else:
            yield {"type": "status", "message": "Running agentic financial analyst tools..."}
            budget_mw = IterationBudgetMiddleware(max_iterations=self.config.agent.max_iterations)
            active_cp = self.checkpointer if scoped_tid else None
            agent = build_rag_agent(
                self.pipeline,
                security_filter=security_filter,
                ledger=ledger,
                trace_sink=tool_traces,
                checkpointer=active_cp,
                budget_middleware=budget_mw,
            )
            invoke_cfg: dict[str, Any] = {
                "recursion_limit": max(8, self.config.agent.max_iterations * 3 + 4)
            }
            if scoped_tid:
                invoke_cfg["configurable"] = {"thread_id": scoped_tid}

            emitted_traces = 0
            last_messages: list[Any] = []
            if stream_tokens:
                for mode, payload in agent.stream(
                    {"messages": [{"role": "user", "content": query}]},
                    config=invoke_cfg,
                    stream_mode=["messages", "values"],
                ):
                    if mode == "values":
                        if isinstance(payload, dict) and "messages" in payload:
                            last_messages = list(payload["messages"])
                        while emitted_traces < len(tool_traces):
                            tr = tool_traces[emitted_traces]
                            emitted_traces += 1
                            yield {"type": "tool", "trace": tr}
                    elif mode == "messages" and isinstance(payload, tuple) and payload:
                        msg_chunk = payload[0]
                        msg_meta = (
                            payload[1] if len(payload) > 1 and isinstance(payload[1], dict) else {}
                        )
                        node_name = msg_meta.get("langgraph_node")
                        if (
                            node_name in (None, "model", "agent")
                            and isinstance(msg_chunk, (AIMessageChunk, AIMessage))
                            and not getattr(msg_chunk, "tool_call_chunks", None)
                            and not getattr(msg_chunk, "tool_calls", None)
                        ):
                            delta_text = _extract_chunk_text(msg_chunk.content)
                            if delta_text:
                                tokens_streamed = True
                                yield {"type": "token", "text": delta_text}
            else:
                for event in agent.stream(
                    {"messages": [{"role": "user", "content": query}]},
                    config=invoke_cfg,
                    stream_mode="values",
                ):
                    if isinstance(event, dict) and "messages" in event:
                        last_messages = list(event["messages"])
                    while emitted_traces < len(tool_traces):
                        tr = tool_traces[emitted_traces]
                        emitted_traces += 1
                        yield {"type": "tool", "trace": tr}

            answer = _extract_last_ai_text(last_messages)
            iterations = max(1, budget_mw.calls)
            budget_exhausted = budget_mw.budget_exhausted

        gen_ms = round((time.perf_counter() - t_gen) * 1000, 2)

        t_ver = time.perf_counter()
        final_answer, verification, repairs = self._run_verification_sync(
            query,
            answer,
            ledger,
            allow_repair=not tokens_streamed,
        )
        verify_ms = round((time.perf_counter() - t_ver) * 1000, 2)
        total_ms = round((time.perf_counter() - t0) * 1000, 2)
        yield {"type": "verification", "verification": verification, "repair_attempts": repairs}

        response = self._assemble_response(
            answer=final_answer,
            route=decision.route,
            route_reason=decision.reason,
            iterations=iterations,
            budget_exhausted=budget_exhausted,
            ledger=ledger,
            tool_traces=tool_traces,
            verification=verification,
            repair_attempts=repairs,
            timings_ms={
                "route_ms": route_ms,
                "generation_ms": gen_ms,
                "verify_ms": verify_ms,
                "total_ms": total_ms,
            },
        )
        yield {"type": "final", "response": response, "tokens_streamed": tokens_streamed}


__all__ = [
    "AgenticRAGOrchestrator",
    "IterationBudgetMiddleware",
    "build_analyst_system_prompt",
    "build_rag_agent",
    "build_rag_tools",
    "safe_calculate",
]
