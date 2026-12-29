"""End-to-end generation & Agentic RAG evaluation metrics (citations, numbers, trajectory)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from src.agent.verifier import is_abstention_answer
from src.schemas import (
    AgentEvalItemResult,
    AgentEvalReport,
    AnalystResponse,
    GoldenQuery,
)

_NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(?:\$|US\$|HK\$|£|€)?-?\d{1,3}(?:,\d{3})*(?:\.\d+)?%?")


def _extract_answer_floats(text: str) -> list[float]:
    out: list[float] = []
    for match in _NUM_RE.finditer(text or ""):
        cleaned = (
            match.group(0)
            .replace(",", "")
            .replace("$", "")
            .replace("US", "")
            .replace("HK", "")
            .replace("£", "")
            .replace("€", "")
            .replace("%", "")
            .strip()
        )
        try:
            out.append(float(cleaned))
        except ValueError:
            continue
    return out


def score_agent_item(
    golden: GoldenQuery,
    response: AnalystResponse,
) -> AgentEvalItemResult:
    """Compute per-query citation, numeric, fact, trajectory, and abstention scores."""
    expected_docs = set(golden.expected_doc_ids)
    cited_docs = {c.doc_id for c in response.citations if c.doc_id}

    if golden.unanswerable:
        cite_prec = 1.0 if not cited_docs else 0.0
        cite_rec = 1.0
    else:
        cite_prec = (len(cited_docs & expected_docs) / len(cited_docs)) if cited_docs else 0.0
        cite_rec = (len(cited_docs & expected_docs) / len(expected_docs)) if expected_docs else 1.0

    numeric_acc: float | None = None
    if golden.expected_numbers:
        found_vals = _extract_answer_floats(response.answer)
        matched_nums = 0
        for target in golden.expected_numbers:
            tol = max(0.05, abs(target) * 0.005)
            if any(abs(v - target) <= tol for v in found_vals):
                matched_nums += 1
        numeric_acc = matched_nums / len(golden.expected_numbers)

    fact_cov: float | None = None
    if golden.expected_answer_facts:
        ans_lower = response.answer.lower()
        hits = sum(1 for f in golden.expected_answer_facts if f.lower() in ans_lower)
        fact_cov = hits / len(golden.expected_answer_facts)

    tool_hit: float | None = None
    if golden.expected_tools:
        used_tools = {tc.tool_name for tc in response.trace.tool_calls}
        hits = sum(1 for t in golden.expected_tools if t in used_tools)
        tool_hit = hits / len(golden.expected_tools)

    abstention_ok: bool | None = None
    if golden.unanswerable:
        abstention_ok = response.confidence == "insufficient_evidence" or is_abstention_answer(
            response.answer
        )

    return AgentEvalItemResult(
        query_id=golden.query_id,
        query=golden.query,
        route=response.trace.route,
        citation_precision=round(cite_prec, 4),
        citation_recall=round(cite_rec, 4),
        invalid_citation_count=len(response.verification.invalid_eids),
        numeric_accuracy=round(numeric_acc, 4) if numeric_acc is not None else None,
        fact_coverage=round(fact_cov, 4) if fact_cov is not None else None,
        tool_hit_rate=round(tool_hit, 4) if tool_hit is not None else None,
        abstention_correct=abstention_ok,
        verification_passed=response.verification.passed,
        confidence=response.confidence,
        tool_call_count=len(response.trace.tool_calls),
        latency_ms=round(response.trace.timings_ms.get("total_ms", 0.0), 2),
    )


def compute_agent_eval_report(
    mode: str,
    queries: list[GoldenQuery],
    responses: list[AnalystResponse],
) -> AgentEvalReport:
    """Aggregate generation & agentic metrics across all golden queries."""
    if not queries:
        return AgentEvalReport(mode=mode, total_queries=0)

    items = [score_agent_item(q, r) for q, r in zip(queries, responses, strict=True)]
    n = len(items)

    def _avg_opt(vals: list[float | None]) -> float | None:
        present = [v for v in vals if v is not None]
        return round(sum(present) / len(present), 4) if present else None

    abst_vals = [it.abstention_correct for it in items if it.abstention_correct is not None]
    abst_acc = round(sum(1.0 for ok in abst_vals if ok) / len(abst_vals), 4) if abst_vals else None

    route_dist: dict[str, int] = {}
    for it in items:
        route_dist[it.route] = route_dist.get(it.route, 0) + 1

    return AgentEvalReport(
        mode=mode,
        total_queries=n,
        avg_citation_precision=round(sum(it.citation_precision for it in items) / n, 4),
        avg_citation_recall=round(sum(it.citation_recall for it in items) / n, 4),
        invalid_citation_rate=round(
            sum(1.0 for it in items if it.invalid_citation_count > 0) / n, 4
        ),
        avg_numeric_accuracy=_avg_opt([it.numeric_accuracy for it in items]),
        avg_fact_coverage=_avg_opt([it.fact_coverage for it in items]),
        avg_tool_hit_rate=_avg_opt([it.tool_hit_rate for it in items]),
        abstention_accuracy=abst_acc,
        verification_pass_rate=round(sum(1.0 for it in items if it.verification_passed) / n, 4),
        avg_tool_calls=round(sum(it.tool_call_count for it in items) / n, 2),
        avg_latency_ms=round(sum(it.latency_ms for it in items) / n, 2),
        route_distribution=route_dist,
        items=items,
    )


def save_agent_eval_report(report: AgentEvalReport, path: str | Path) -> None:
    """Persist ``AgentEvalReport`` as formatted JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")
