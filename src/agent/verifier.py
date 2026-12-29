"""Deterministic citation/numeric grounding verifier + optional LLM faithfulness audit."""

from __future__ import annotations

import logging
import re

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from src.agent.evidence import EvidenceLedger
from src.schemas import VerificationReport

logger = logging.getLogger(__name__)

_BRACKET_GROUP_RE = re.compile(r"\[([^\]]+)\]")
_EID_RE = re.compile(r"\bE(\d+)\b")
_CID_RE = re.compile(r"\bC(\d+)\b")
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:\$|US\$|HK\$|£|€)?\d{1,3}(?:,\d{3})*(?:\.\d+)?%?(?![A-Za-z0-9_])"
)
_ABSTENTION_RE = re.compile(
    r"\b("
    r"insufficient evidence|not found in the indexed|no matching passages|"
    r"cannot determine|unable to verify|no accessible|does not contain|"
    r"not available in the retrieved|not reported in"
    r")\b",
    re.IGNORECASE,
)


class _FaithfulnessJudgment(BaseModel):
    faithful: bool = Field(
        description="True only if every factual and numeric claim is supported by the evidence."
    )
    issues: list[str] = Field(
        default_factory=list,
        description="Specific unsupported claims, wrong numbers, or unreconciled conflicts.",
    )


def is_abstention_answer(answer: str) -> bool:
    """Return True if ``answer`` explicitly states evidence is missing or insufficient."""
    return bool(_ABSTENTION_RE.search(answer or ""))


def extract_cited_eids(answer: str) -> list[str]:
    """Extract ordered unique ``E#`` citation markers from bracket groups in ``answer``."""
    found: list[str] = []
    for grp in _BRACKET_GROUP_RE.findall(answer or ""):
        for num in _EID_RE.findall(grp):
            eid = f"E{num}"
            if eid not in found:
                found.append(eid)
    return found


def extract_cited_calc_ids(answer: str) -> list[str]:
    """Extract ordered unique ``C#`` calculation markers from bracket groups in ``answer``."""
    found: list[str] = []
    for grp in _BRACKET_GROUP_RE.findall(answer or ""):
        for num in _CID_RE.findall(grp):
            cid = f"C{num}"
            if cid not in found:
                found.append(cid)
    return found


def _parse_numeric_value(raw: str) -> float | None:
    cleaned = raw.replace(",", "").replace("$", "").replace("US", "").replace("HK", "")
    cleaned = cleaned.replace("£", "").replace("€", "").replace("%", "").strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def extract_key_numbers(text: str) -> list[str]:
    """Extract substantive financial/percentage numbers while ignoring years and list ordinals."""
    cleaned = _BRACKET_GROUP_RE.sub(" ", text or "")
    # Remove markdown list ordinals like "1. " at line starts
    cleaned = re.sub(r"(?m)^\s*\d+\.\s+", " ", cleaned)
    candidates: list[str] = []
    for match in _NUMBER_TOKEN_RE.finditer(cleaned):
        tok = match.group(0)
        has_financial_marker = any(ch in tok for ch in ("$", "%", ".", ",", "£", "€"))
        val = _parse_numeric_value(tok)
        if val is None:
            continue
        # Ignore plain calendar years (1990..2035) and tiny plain integers (0..9) without markers
        if not has_financial_marker:
            if 1990.0 <= val <= 2035.0:
                continue
            if abs(val) < 10.0:
                continue
        if tok not in candidates:
            candidates.append(tok)
    return candidates


def _extract_grounding_numbers(corpus_text: str) -> set[float]:
    values: set[float] = set()
    for match in _NUMBER_TOKEN_RE.finditer(corpus_text):
        val = _parse_numeric_value(match.group(0))
        if val is not None:
            values.add(round(val, 4))
    return values


def _is_number_grounded(tok: str, corpus_text: str, grounded_values: set[float]) -> bool:
    if tok in corpus_text:
        return True
    stripped = tok.replace(",", "").replace("$", "").replace("%", "").strip()
    if stripped and stripped in corpus_text:
        return True
    val = _parse_numeric_value(tok)
    if val is None:
        return True
    rounded = round(val, 4)
    if rounded in grounded_values:
        return True
    # Allow minor rounding tolerance (e.g. 17.955 -> 18.0 or 17.96)
    tol = max(0.05, abs(val) * 0.002)
    return any(abs(g - val) <= tol for g in grounded_values)


def verify_response(
    answer: str,
    ledger: EvidenceLedger,
    *,
    llm: BaseChatModel | None = None,
    is_mock: bool = False,
    enable_llm_check: bool = False,
) -> VerificationReport:
    """Audit ``answer`` against the session ``EvidenceLedger`` for citations & numeric grounding."""
    cited_eids = extract_cited_eids(answer)
    cited_cids = extract_cited_calc_ids(answer)
    valid_eids = ledger.valid_eids()
    valid_cids = ledger.valid_calc_ids()

    invalid_eids = [e for e in cited_eids if e not in valid_eids]
    invalid_cids = [c for c in cited_cids if c not in valid_cids]
    all_invalid = invalid_eids + invalid_cids

    issues: list[str] = []
    if invalid_eids:
        issues.append(f"Cited unknown evidence ID(s): {', '.join(invalid_eids)}.")
    if invalid_cids:
        issues.append(f"Cited unknown calculation ID(s): {', '.join(invalid_cids)}.")

    evidence_items = ledger.items()
    calc_records = ledger.calculations()
    abstaining = is_abstention_answer(answer)

    if evidence_items and not cited_eids and not abstaining:
        issues.append("Answer contains no [E#] evidence citations despite retrieved evidence.")

    # Check numerical grounding against ledger excerpts + calculation inputs/outputs
    corpus_parts = [item.excerpt for item in evidence_items] + [
        f"{c.expression} = {c.result}" for c in calc_records
    ]
    corpus_text = "\n".join(corpus_parts)
    grounded_values = _extract_grounding_numbers(corpus_text) if corpus_text else set()

    unverified_numbers: list[str] = []
    if not abstaining and (evidence_items or calc_records):
        for tok in extract_key_numbers(answer):
            if not _is_number_grounded(tok, corpus_text, grounded_values):
                unverified_numbers.append(tok)
    elif not abstaining and not evidence_items and not calc_records:
        # No evidence was retrieved at all yet numeric claims appear
        unverified_numbers = extract_key_numbers(answer)

    if unverified_numbers:
        issues.append(
            "Numeric value(s) not directly grounded in retrieved evidence or calculator outputs: "
            + ", ".join(unverified_numbers[:8])
            + "."
        )

    llm_faithful: bool | None = None
    if enable_llm_check and llm is not None and not is_mock and evidence_items and not abstaining:
        evidence_block = "\n\n".join(
            f"[{item.eid}] {item.citation}\n{item.excerpt[:1200]}" for item in evidence_items[:12]
        )
        calc_block = (
            "\n".join(
                f"[{c.calc_id}] {c.label or 'calc'}: {c.expression} = {c.result}"
                for c in calc_records
            )
            or "(none)"
        )
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a strict financial compliance auditor. Verify whether the draft "
                    "answer is fully supported by the provided Evidence and Calculations. "
                    "Flag any hallucinated number, unsupported causal claim, or silent conflict.",
                ),
                (
                    "human",
                    "Evidence:\n{evidence}\n\nCalculations:\n{calcs}\n\nDraft Answer:\n{answer}",
                ),
            ]
        )
        try:
            structured = llm.with_structured_output(_FaithfulnessJudgment)
            judgment = (prompt | structured).invoke(
                {"evidence": evidence_block, "calcs": calc_block, "answer": answer}
            )
            if isinstance(judgment, _FaithfulnessJudgment):
                llm_faithful = judgment.faithful
                if not judgment.faithful:
                    issues.extend(judgment.issues or ["LLM faithfulness audit flagged issues."])
        except Exception as exc:
            logger.warning("LLM faithfulness audit failed; using deterministic check only: %s", exc)

    passed = (not all_invalid) and (not issues) and (llm_faithful is not False)
    return VerificationReport(
        passed=passed,
        cited_eids=cited_eids,
        invalid_eids=all_invalid,
        unverified_numbers=unverified_numbers,
        llm_faithfulness_passed=llm_faithful,
        issues=issues,
    )
