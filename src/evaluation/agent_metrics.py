"""End-to-end generation & Agentic RAG evaluation metrics (citations, numbers, trajectory)."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from src.agent.evidence import EvidenceLedger
from src.agent.verifier import is_abstention_answer, verify_response
from src.numeric import (
    SCALE_MULTIPLIERS,
    ParsedNumber,
    currencies_compatible,
    detect_negative_polarity,
    detect_table_currencies,
    extract_parsed_numbers,
    normalize_currency_code,
)
from src.schemas import (
    AgentEvalItemResult,
    AgentEvalReport,
    AgentRootCause,
    AgentSliceMetrics,
    AnalystResponse,
    ExpectedNumber,
    GoldenQuery,
    VerifierAuditMetrics,
)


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
        currency_code=tok.currency_code,
    )


def _signed_value(val: float, is_neg_ctx: bool) -> float:
    return -abs(val) if is_neg_ctx else val


def match_expected_number(
    target: float | str | ExpectedNumber,
    candidates: list[ParsedNumber],
    *,
    answer_text: str | None = None,
) -> bool:
    """Return True if any parsed answer number matches ``target`` with scale, currency & sign consistency."""
    if not candidates:
        return False

    ans_table_currencies = detect_table_currencies(answer_text) if answer_text else []

    # Bare float: supports both base-unit matching (59_300_000_000.0 vs "$59.3B")
    # and legacy unitless mantissa matching (90.0 vs "$90.0 billion") when < 1e5.
    if isinstance(target, (int, float)) and not isinstance(target, bool):
        t_val = float(target)
        base_abs_tol = 0.005 if abs(t_val) < 1.0 else 0.05
        tol = max(base_abs_tol, abs(t_val) * 0.005)
        for cand in candidates:
            neg_ctx = (
                detect_negative_polarity(answer_text, cand.start, cand.end)
                if answer_text
                else False
            )
            cand_norm = _signed_value(cand.normalized_value, neg_ctx)
            cand_raw = _signed_value(cand.raw_value, neg_ctx)
            if abs(cand_norm - t_val) <= tol:
                return True
            if (
                abs(t_val) < 1e5
                and cand.has_explicit_scale
                and cand.unit != "bps"
                and abs(cand_raw - t_val) <= tol
            ):
                return True
        return False

    exp = parse_expected_number(target)
    exp_ccy = normalize_currency_code(exp.currency_code)
    scale_mult = SCALE_MULTIPLIERS[exp.scale or "raw"]
    target_norm = exp.value * scale_mult
    base_abs_tol = 0.005 if abs(exp.value) < 1.0 else exp.abs_tol
    tol = max(base_abs_tol * scale_mult, abs(target_norm) * exp.rel_tol)

    for cand in candidates:
        neg_ctx = (
            detect_negative_polarity(answer_text, cand.start, cand.end) if answer_text else False
        )
        cand_raw = _signed_value(cand.raw_value, neg_ctx)
        cand_norm = _signed_value(cand.normalized_value, neg_ctx)

        if exp.unit == "percent":
            if cand.unit == "bps":
                if abs((cand_raw / 100.0) - exp.value) <= tol:
                    return True
                continue
            if cand.unit not in {"percent", "none"} or cand.has_explicit_scale:
                continue
        elif exp.unit == "bps":
            if cand.unit == "percent":
                if abs((cand_raw * 100.0) - exp.value) <= tol:
                    return True
                continue
            if cand.unit not in {"bps", "none"} or cand.has_explicit_scale:
                continue
        elif exp.unit == "currency" or exp_ccy is not None:
            if cand.unit in {"percent", "bps", "ratio"}:
                continue
            if exp_ccy is not None and not currencies_compatible(
                cand.currency_code,
                exp_ccy,
                claim_table_currencies=ans_table_currencies,
            ):
                continue
        elif exp.unit == "ratio" and (
            cand.unit not in {"ratio", "none"} or cand.has_explicit_scale
        ):
            continue

        if abs(cand_norm - target_norm) <= tol:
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
            1
            for target in golden.expected_numbers
            if match_expected_number(target, parsed_vals, answer_text=response.answer)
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

    route_correct: bool | None = None
    if golden.expected_route is not None:
        route_correct = response.trace.route == golden.expected_route

    consulted_docs = set(response.trace.doc_ids_consulted)
    root_cause: AgentRootCause = "ok"
    if golden.unanswerable and abstention_ok is False:
        root_cause = "abstention_error"
    elif route_correct is False:
        root_cause = "route_miss"
    elif not golden.unanswerable and expected_docs and not (consulted_docs & expected_docs):
        root_cause = "retrieval_miss"
    elif tool_hit is not None and tool_hit < 1.0:
        root_cause = "tool_miss"
    elif (
        len(response.verification.invalid_eids) > 0
        or (not golden.unanswerable and expected_docs and cite_rec == 0.0)
        or not response.verification.passed
    ):
        root_cause = "citation_error"
    elif numeric_acc is not None and numeric_acc < 1.0:
        root_cause = "numeric_error"

    return AgentEvalItemResult(
        query_id=golden.query_id,
        query=golden.query,
        route=response.trace.route,
        expected_route=golden.expected_route,
        route_correct=route_correct,
        citation_precision=round(cite_prec, 4),
        citation_recall=round(cite_rec, 4),
        invalid_citation_count=len(response.verification.invalid_eids),
        numeric_accuracy=round(numeric_acc, 4) if numeric_acc is not None else None,
        fact_coverage=round(fact_cov, 4) if fact_cov is not None else None,
        tool_hit_rate=round(tool_hit, 4) if tool_hit is not None else None,
        abstention_correct=abstention_ok,
        verification_passed=response.verification.passed,
        confidence=response.confidence,
        root_cause=root_cause,
        tool_call_count=len(response.trace.tool_calls),
        latency_ms=round(response.trace.timings_ms.get("total_ms", 0.0), 2),
        tags=list(golden.tags),
    )


class VerifierTestCase(BaseModel):
    """Curated deterministic test case for auditing ``verify_response`` precision/recall."""

    case_id: str
    category: str = "general"
    expected_passed: bool
    answer: str
    evidence: list[dict[str, str]] = Field(default_factory=list)
    calculations: list[dict[str, str]] = Field(default_factory=list)


def load_verifier_cases(path: str | Path) -> list[VerifierTestCase]:
    """Load curated verifier audit cases from a JSONL file."""
    cases: list[VerifierTestCase] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            cases.append(VerifierTestCase.model_validate_json(s))
    return cases


def evaluate_verifier_suite(cases: list[VerifierTestCase]) -> VerifierAuditMetrics:
    """Measure deterministic precision/recall/F1 of ``verify_response`` on catching bad drafts.

    Positive class = invalid/ungrounded draft (``expected_passed=False`` -> verifier should fail).
    """
    tp = tn = fp = fn = 0
    failed_ids: list[str] = []

    for case in cases:
        ledger = EvidenceLedger()
        for ev in case.evidence:
            ledger.register_custom(
                doc_id=ev.get("doc_id", "doc"),
                citation=ev.get("citation", "[doc]"),
                excerpt=ev.get("excerpt", ""),
                source_tool="verifier_audit",
            )
        for calc in case.calculations:
            ledger.register_calculation(
                expression=calc.get("expression", "0"),
                result=calc.get("result", "0"),
                label=calc.get("label", ""),
            )
        report = verify_response(case.answer, ledger, is_mock=True, enable_llm_check=False)
        pred_bad = not report.passed
        actual_bad = not case.expected_passed
        if actual_bad and pred_bad:
            tp += 1
        elif not actual_bad and not pred_bad:
            tn += 1
        elif not actual_bad and pred_bad:
            fp += 1
            failed_ids.append(case.case_id)
        else:
            fn += 1
            failed_ids.append(case.case_id)

    prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return VerifierAuditMetrics(
        total_cases=len(cases),
        true_positives=tp,
        true_negatives=tn,
        false_positives=fp,
        false_negatives=fn,
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1, 4),
        failed_case_ids=failed_ids,
    )


def compute_agent_eval_report(
    mode: str,
    queries: list[GoldenQuery],
    responses: list[AnalystResponse],
    *,
    verifier_audit: VerifierAuditMetrics | None = None,
) -> AgentEvalReport:
    """Aggregate generation, routing, slice, root-cause & verifier metrics across golden queries."""
    if not queries:
        return AgentEvalReport(mode=mode, total_queries=0, verifier_audit=verifier_audit)

    items = [score_agent_item(q, r) for q, r in zip(queries, responses, strict=True)]
    n = len(items)

    def _avg_opt(vals: list[float | None]) -> float | None:
        present = [v for v in vals if v is not None]
        return round(sum(present) / len(present), 4) if present else None

    def _avg_bool_opt(vals: list[bool | None]) -> float | None:
        present = [v for v in vals if v is not None]
        return round(sum(1.0 for ok in present if ok) / len(present), 4) if present else None

    abst_acc = _avg_bool_opt([it.abstention_correct for it in items])
    route_acc = _avg_bool_opt([it.route_correct for it in items])

    route_dist: dict[str, int] = {}
    route_conf: dict[str, dict[str, int]] = {}
    root_counts: dict[str, int] = {}
    tag_buckets: dict[str, list[AgentEvalItemResult]] = {}

    for it in items:
        route_dist[it.route] = route_dist.get(it.route, 0) + 1
        root_counts[it.root_cause] = root_counts.get(it.root_cause, 0) + 1
        if it.expected_route is not None:
            row = route_conf.setdefault(it.expected_route, {})
            row[it.route] = row.get(it.route, 0) + 1
        for tag in it.tags:
            tag_buckets.setdefault(tag, []).append(it)

    slice_metrics: dict[str, AgentSliceMetrics] = {}
    for tag in sorted(tag_buckets):
        bucket = tag_buckets[tag]
        cnt = len(bucket)
        slice_metrics[tag] = AgentSliceMetrics(
            tag=tag,
            query_count=cnt,
            avg_citation_precision=round(sum(b.citation_precision for b in bucket) / cnt, 4),
            avg_citation_recall=round(sum(b.citation_recall for b in bucket) / cnt, 4),
            verification_pass_rate=round(
                sum(1.0 for b in bucket if b.verification_passed) / cnt, 4
            ),
            route_accuracy=_avg_bool_opt([b.route_correct for b in bucket]),
            avg_numeric_accuracy=_avg_opt([b.numeric_accuracy for b in bucket]),
            abstention_accuracy=_avg_bool_opt([b.abstention_correct for b in bucket]),
        )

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
        route_accuracy=route_acc,
        route_confusion=route_conf,
        root_cause_counts=root_counts,
        verification_pass_rate=round(sum(1.0 for it in items if it.verification_passed) / n, 4),
        avg_tool_calls=round(sum(it.tool_call_count for it in items) / n, 2),
        avg_latency_ms=round(sum(it.latency_ms for it in items) / n, 2),
        route_distribution=route_dist,
        slice_metrics=slice_metrics,
        verifier_audit=verifier_audit,
        items=items,
    )


def save_agent_eval_report(report: AgentEvalReport, path: str | Path) -> None:
    """Persist ``AgentEvalReport`` as formatted JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")
