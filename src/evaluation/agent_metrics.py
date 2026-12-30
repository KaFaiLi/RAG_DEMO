"""End-to-end generation & Agentic RAG evaluation metrics (citations, numbers, trajectory)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from src.agent.verifier import is_abstention_answer
from src.schemas import (
    AgentEvalItemResult,
    AgentEvalReport,
    AnalystResponse,
    ExpectedNumber,
    GoldenQuery,
    NumberScale,
    NumberUnit,
)

SCALE_MULTIPLIERS: dict[NumberScale, float] = {
    "raw": 1.0,
    "thousand": 1e3,
    "ten_thousand": 1e4,
    "million": 1e6,
    "hundred_million": 1e8,
    "billion": 1e9,
    "trillion": 1e12,
}

_CURRENCY_PREFIX_PATTERN = (
    r"(?:US\$|HK\$|S\$|C\$|A\$|NT\$|"
    r"(?:USD|HKD|EUR|GBP|CNY|RMB)\s+|"
    r"\$|£|€|¥)"
)
_NUMBER_BODY_PATTERN = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
_ATTACHED_SUFFIX_PATTERN = (
    r"(?:%|bps|bp|bn|bln|bil|mn|mln|mil|tn|tril|MM|mm|"
    r"萬億|万亿|萬|万|億|亿|兆|[bBmMtTkKx])(?![A-Za-z0-9_])"
)
_SPACED_SUFFIX_PATTERN = (
    r"\s+(?:percentage\s+points?|basis\s+points?|percent|pct|pp|bps|bp|"
    r"trillions?|billions?|millions?|thousands?|bn|bln|bil|mn|mln|mil|tn|tril|MM|"
    r"萬億|万亿|萬|万|億|亿|兆|[BMTK])(?![A-Za-z0-9_])"
)

_PARSED_NUM_RE = re.compile(
    rf"(?P<acct>\(\s*(?P<acur>{_CURRENCY_PREFIX_PATTERN})\s*(?P<anum>{_NUMBER_BODY_PATTERN})"
    rf"(?P<asuf>{_ATTACHED_SUFFIX_PATTERN}|{_SPACED_SUFFIX_PATTERN})?\s*\))"
    rf"|"
    rf"(?<![A-Za-z0-9_])"
    rf"(?P<sign1>[-−])?\s*(?P<cur>{_CURRENCY_PREFIX_PATTERN})?(?P<sign2>[-−])?"
    rf"(?P<num>{_NUMBER_BODY_PATTERN})"
    rf"(?P<suf>{_ATTACHED_SUFFIX_PATTERN}|{_SPACED_SUFFIX_PATTERN})?"
    rf"(?![A-Za-z0-9_])"
)


@dataclass(frozen=True)
class ParsedNumber:
    """Scale- and unit-aware numeric token extracted from financial text."""

    raw_text: str
    raw_value: float
    scale: NumberScale
    multiplier: float
    normalized_value: float
    unit: NumberUnit
    has_explicit_scale: bool


def _classify_suffix(suffix: str | None) -> tuple[NumberScale, float, NumberUnit | None]:
    if not suffix:
        return "raw", 1.0, None
    s = suffix.strip()
    low = s.lower()

    if low in {"%", "percent", "pct", "pp", "percentage point", "percentage points"}:
        return "raw", 1.0, "percent"
    if low in {"bps", "bp", "basis point", "basis points"}:
        return "raw", 1.0, "bps"
    if low == "x":
        return "raw", 1.0, "ratio"
    if low in {"k", "thousand", "thousands"}:
        return "thousand", 1e3, None
    if low in {"m", "mm", "mn", "mln", "mil", "million", "millions"}:
        return "million", 1e6, None
    if low in {"b", "bn", "bln", "bil", "billion", "billions"}:
        return "billion", 1e9, None
    if low in {"t", "tn", "tril", "trillion", "trillions"} or s in {"兆", "萬億", "万亿"}:
        return "trillion", 1e12, None
    if s in {"萬", "万"}:
        return "ten_thousand", 1e4, None
    if s in {"億", "亿"}:
        return "hundred_million", 1e8, None
    return "raw", 1.0, None


def extract_parsed_numbers(text: str) -> list[ParsedNumber]:
    """Extract numbers along with currency, percent/bps unit, and K/M/B/T/CJK scale."""
    out: list[ParsedNumber] = []
    for match in _PARSED_NUM_RE.finditer(text or ""):
        if match.group("acct") is not None:
            raw_num = match.group("anum")
            cur = match.group("acur")
            suf = match.group("asuf")
            is_negative = True
        else:
            raw_num = match.group("num")
            cur = match.group("cur")
            suf = match.group("suf")
            is_negative = bool(match.group("sign1") or match.group("sign2"))

        try:
            val = float(raw_num.replace(",", ""))
        except ValueError:
            continue
        if is_negative:
            val = -abs(val)

        scale, mult, suf_unit = _classify_suffix(suf)
        if suf_unit is not None:
            unit: NumberUnit = suf_unit
        elif cur:
            unit = "currency"
        else:
            unit = "none"

        out.append(
            ParsedNumber(
                raw_text=match.group(0),
                raw_value=val,
                scale=scale,
                multiplier=mult,
                normalized_value=val * mult,
                unit=unit,
                has_explicit_scale=(mult != 1.0),
            )
        )
    return out


def parse_expected_number(spec: float | str | ExpectedNumber) -> ExpectedNumber:
    """Parse a float, numeric string (e.g. ``'$59.3B'``, ``'250 bps'``), or ``ExpectedNumber``."""
    if isinstance(spec, ExpectedNumber):
        return spec
    if isinstance(spec, (int, float)):
        return ExpectedNumber(value=float(spec))
    parsed = extract_parsed_numbers(spec)
    if len(parsed) != 1:
        raise ValueError(f"Expected exactly one numeric value in {spec!r}, found {len(parsed)}")
    tok = parsed[0]
    return ExpectedNumber(
        value=tok.raw_value,
        scale=tok.scale if tok.has_explicit_scale else None,
        unit=tok.unit if tok.unit != "none" else None,
    )


def match_expected_number(
    target: float | str | ExpectedNumber,
    candidates: list[ParsedNumber],
) -> bool:
    """Return True if any parsed answer number matches ``target`` with scale & unit consistency."""
    if not candidates:
        return False

    # Bare float: supports both base-unit matching (59_300_000_000.0 vs "$59.3B")
    # and legacy unitless mantissa matching (90.0 vs "$90.0 billion") when < 1e5.
    if isinstance(target, (int, float)) and not isinstance(target, bool):
        t_val = float(target)
        base_abs_tol = 0.005 if abs(t_val) < 1.0 else 0.05
        tol = max(base_abs_tol, abs(t_val) * 0.005)
        for cand in candidates:
            if abs(cand.normalized_value - t_val) <= tol:
                return True
            if (
                abs(t_val) < 1e5
                and cand.has_explicit_scale
                and cand.unit != "bps"
                and abs(cand.raw_value - t_val) <= tol
            ):
                return True
        return False

    exp = parse_expected_number(target)
    scale_mult = SCALE_MULTIPLIERS[exp.scale or "raw"]
    target_norm = exp.value * scale_mult
    base_abs_tol = 0.005 if abs(exp.value) < 1.0 else exp.abs_tol
    tol = max(base_abs_tol * scale_mult, abs(target_norm) * exp.rel_tol)

    for cand in candidates:
        if exp.unit == "percent":
            if cand.unit == "bps":
                if abs((cand.raw_value / 100.0) - exp.value) <= tol:
                    return True
                continue
            if cand.unit not in {"percent", "none"} or cand.has_explicit_scale:
                continue
        elif exp.unit == "bps":
            if cand.unit == "percent":
                if abs((cand.raw_value * 100.0) - exp.value) <= tol:
                    return True
                continue
            if cand.unit not in {"bps", "none"} or cand.has_explicit_scale:
                continue
        elif exp.unit == "currency":
            if cand.unit in {"percent", "bps", "ratio"}:
                continue
        elif exp.unit == "ratio" and (
            cand.unit not in {"ratio", "none"} or cand.has_explicit_scale
        ):
            continue

        if abs(cand.normalized_value - target_norm) <= tol:
            return True
    return False


def score_agent_item(
    golden: GoldenQuery,
    response: AnalystResponse,
) -> AgentEvalItemResult:
    """Compute per-query citation, scale-aware numeric, fact, trajectory, and abstention scores."""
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
        parsed_vals = extract_parsed_numbers(response.answer)
        matched_nums = sum(
            1 for target in golden.expected_numbers if match_expected_number(target, parsed_vals)
        )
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
