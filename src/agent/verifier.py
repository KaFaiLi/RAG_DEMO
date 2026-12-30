"""Deterministic citation/numeric grounding verifier + optional LLM faithfulness audit."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from src.agent.evidence import EvidenceLedger
from src.numeric import (
    ParsedNumber,
    currencies_compatible,
    detect_label_unit_and_scale,
    detect_negative_polarity,
    detect_table_currencies,
    detect_table_unit_scales,
    extract_parsed_numbers,
    is_substantive_financial_number,
    merge_table_currencies,
    numbers_match,
    signs_compatible,
)
from src.schemas import NumberScale, NumberUnit, VerificationReport

logger = logging.getLogger(__name__)

_BRACKET_GROUP_RE = re.compile(r"\[([^\]]+)\]")
_EID_RE = re.compile(r"\bE(\d+)\b")
_CID_RE = re.compile(r"\bC(\d+)\b")
_ABSTENTION_RE = re.compile(
    r"\b("
    r"insufficient evidence|not found in the indexed|no matching passages|"
    r"cannot determine|unable to verify|no accessible|does not contain|"
    r"not available in the retrieved|not reported in"
    r")\b",
    re.IGNORECASE,
)

# Financial-safe sentence segmentation helpers
_ABBREV_WORDS: frozenset[str] = frozenset(
    {
        "vs",
        "v",
        "inc",
        "corp",
        "ltd",
        "llc",
        "plc",
        "co",
        "cos",
        "dept",
        "div",
        "gov",
        "no",
        "nos",
        "fig",
        "figs",
        "sec",
        "art",
        "ch",
        "par",
        "pp",
        "p",
        "vol",
        "est",
        "approx",
        "avg",
        "max",
        "min",
        "etc",
        "cf",
        "al",
        "dr",
        "mr",
        "mrs",
        "ms",
        "st",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
        "mil",
        "bil",
        "bn",
        "mn",
    }
)
_BULLET_START_RE = re.compile(r"^\s*(?:[-*•]|\d+\.)\s+")
_TABLE_SEP_ROW_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_LEAD_IN_CITE_RE = re.compile(
    r"(?:\b(?:per|in|from|see|under|according\s+to|noted\s+in|reported\s+in|"
    r"shown\s+in|cited\s+in|source|exhibit|table)\s+)$",
    re.IGNORECASE,
)
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:;\s*|,\s+(?:while|whereas|compared\s+to|versus|vs\.?|and)\s+"
    r"|\s+(?:while|whereas|versus|vs\.?)\s+|\s+and\s+)",
    re.IGNORECASE,
)
_TRAILING_CITE_AFTER_PUNCT_RE = re.compile(r"^\s*(\[[^\]]+\])")


class _FaithfulnessJudgment(BaseModel):
    faithful: bool = Field(
        description="True only if every factual and numeric claim is supported by the evidence."
    )
    issues: list[str] = Field(
        default_factory=list,
        description="Specific unsupported claims, wrong numbers, or unreconciled conflicts.",
    )


@dataclass(frozen=True)
class _CitationCluster:
    start: int
    end: int
    eids: tuple[str, ...]
    cids: tuple[str, ...]


@dataclass(frozen=True)
class _AnswerClause:
    text: str
    cited_eids: tuple[str, ...]
    cited_cids: tuple[str, ...]
    table_scales: tuple[tuple[NumberScale, float], ...] = ()
    table_currencies: tuple[str, ...] = ()


@dataclass(frozen=True)
class _EvidenceNumericEntry:
    eid: str
    text: str
    numbers: tuple[ParsedNumber, ...]
    table_scales: tuple[tuple[NumberScale, float], ...]
    table_currencies: tuple[str, ...] = ()


@dataclass(frozen=True)
class _CalcNumericEntry:
    calc_id: str
    result_num: ParsedNumber | None
    expr_nums: tuple[ParsedNumber, ...]
    label_scale: NumberScale | None
    label_mult: float | None
    label_unit: NumberUnit | None
    label: str
    label_currencies: tuple[str, ...] = ()
    label_neg_ctx: bool = False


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


def _clean_for_numeric_extraction(text: str) -> str:
    """Mask bracket citations and leading list ordinals with equal-length spaces to preserve offsets."""
    cleaned = _BRACKET_GROUP_RE.sub(lambda m: " " * len(m.group(0)), text or "")
    return re.sub(r"(?m)^\s*\d+\.\s+", lambda m: " " * len(m.group(0)), cleaned)


def _extract_substantive_numbers_with_text(text: str) -> tuple[str, list[ParsedNumber]]:
    """Extract substantive financial ``ParsedNumber`` claims alongside the offset-aligned cleaned text."""
    cleaned = _clean_for_numeric_extraction(text)
    claims: list[ParsedNumber] = []
    for parsed in extract_parsed_numbers(cleaned):
        if is_substantive_financial_number(parsed, cleaned):
            claims.append(parsed)
    return cleaned, claims


def _extract_substantive_numbers(text: str) -> list[ParsedNumber]:
    """Extract substantive financial ``ParsedNumber`` claims, skipping citations & ordinals."""
    return _extract_substantive_numbers_with_text(text)[1]


def extract_key_numbers(text: str) -> list[str]:
    """Extract unique substantive scale/unit-preserving financial numbers from ``text``."""
    out: list[str] = []
    for parsed in _extract_substantive_numbers(text):
        if parsed.raw_text not in out:
            out.append(parsed.raw_text)
    return out


def _is_abbreviation_period(text: str, dot_idx: int) -> bool:
    """Return True if the period at ``dot_idx`` belongs to a decimal, initialism, or abbrev."""
    if (
        dot_idx > 0
        and dot_idx + 1 < len(text)
        and text[dot_idx - 1].isdigit()
        and text[dot_idx + 1].isdigit()
    ):
        return True

    prefix = text[:dot_idx]
    # Dotted initialisms such as U.S., U.K., e.g., i.e., S.E.C.
    if re.search(r"(?:^|[\s(\[\"'/])(?:[A-Za-z]\.)*[A-Za-z]$", prefix):
        return True

    word_match = re.search(r"([A-Za-z]+)$", prefix)
    return bool(word_match and word_match.group(1).lower() in _ABBREV_WORDS)


def _split_financial_sentences(text: str) -> list[str]:
    """Split prose into sentences without breaking decimals, abbreviations, or ``[E#]`` tags."""
    s = text.strip()
    if not s:
        return []

    sentences: list[str] = []
    start = 0
    bracket_depth = 0
    n = len(s)
    i = 0

    while i < n:
        ch = s[i]
        if ch == "[":
            bracket_depth += 1
            i += 1
            continue
        if ch == "]":
            bracket_depth = max(0, bracket_depth - 1)
            i += 1
            continue
        if bracket_depth > 0:
            i += 1
            continue

        is_cjk_end = ch in "。！？"
        is_ascii_end = ch in ".!?"
        if not (is_cjk_end or is_ascii_end):
            i += 1
            continue

        if ch == "." and _is_abbreviation_period(s, i):
            i += 1
            continue

        end = i + 1
        # Consume closing quotes/parentheses right after punctuation
        while end < n and s[end] in "\"'”’)）":
            end += 1

        if is_ascii_end and end < n and not s[end].isspace():
            i += 1
            continue

        # Keep trailing citation brackets placed immediately after a period attached to this sentence
        # (e.g. "Revenue was $90.0B. [E1] Operating income was $40.0B. [E2]")
        while end < n:
            m = _TRAILING_CITE_AFTER_PUNCT_RE.match(s[end:])
            if m is None:
                break
            grp_text = m.group(1)
            if not (_EID_RE.search(grp_text) or _CID_RE.search(grp_text)):
                break
            after_cite = s[end + m.end() :]
            # Do not steal a citation that begins the next sentence with a comma (e.g. "[E1], revenue...")
            if after_cite.lstrip().startswith(","):
                break
            end += m.end()

        seg = s[start:end].strip()
        if seg:
            sentences.append(seg)
        start = end
        i = end

    tail = s[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def _extract_citation_clusters(sentence: str) -> list[_CitationCluster]:
    """Find citation bracket clusters in ``sentence``, merging adjacent brackets without numbers."""
    raw_groups: list[_CitationCluster] = []
    for m in _BRACKET_GROUP_RE.finditer(sentence):
        inner = m.group(1)
        eids = tuple(dict.fromkeys(f"E{num}" for num in _EID_RE.findall(inner)))
        cids = tuple(dict.fromkeys(f"C{num}" for num in _CID_RE.findall(inner)))
        if eids or cids:
            raw_groups.append(_CitationCluster(m.start(), m.end(), eids, cids))

    if len(raw_groups) <= 1:
        return raw_groups

    merged: list[_CitationCluster] = [raw_groups[0]]
    for grp in raw_groups[1:]:
        prev = merged[-1]
        between = sentence[prev.end : grp.start]
        if not _extract_substantive_numbers(between) and not _CLAUSE_SPLIT_RE.search(between):
            merged[-1] = _CitationCluster(
                start=prev.start,
                end=grp.end,
                eids=tuple(dict.fromkeys((*prev.eids, *grp.eids))),
                cids=tuple(dict.fromkeys((*prev.cids, *grp.cids))),
            )
        else:
            merged.append(grp)
    return merged


def _segment_sentence_clauses(
    sentence: str,
    *,
    block_eids: tuple[str, ...],
    block_cids: tuple[str, ...],
    table_scales: tuple[tuple[NumberScale, float], ...] = (),
    table_currencies: tuple[str, ...] = (),
) -> list[_AnswerClause]:
    """Attribute a sentence (or its sub-clauses) to their scoped ``[E#]`` / ``[C#]`` citations."""
    clusters = _extract_citation_clusters(sentence)
    if not clusters:
        return [_AnswerClause(sentence, block_eids, block_cids, table_scales, table_currencies)]

    if len(clusters) == 1:
        c0 = clusters[0]
        return [_AnswerClause(sentence, c0.eids, c0.cids, table_scales, table_currencies)]

    has_lead_in = False
    for idx, cl in enumerate(clusters):
        prefix = sentence[: cl.start]
        if _LEAD_IN_CITE_RE.search(prefix):
            has_lead_in = True
            break
        if idx == 0 and not _extract_substantive_numbers(prefix):
            has_lead_in = True
            break

    if not has_lead_in:
        # Trailing/inline citation style: each citation cluster governs its preceding span.
        clauses: list[_AnswerClause] = []
        cursor = 0
        for idx, cl in enumerate(clusters):
            span_end = cl.end
            if idx == len(clusters) - 1:
                span_end = len(sentence)
            seg = sentence[cursor:span_end].strip()
            if seg:
                clauses.append(_AnswerClause(seg, cl.eids, cl.cids, table_scales, table_currencies))
            cursor = cl.end
        return clauses

    # Lead-in (or mixed) citation style: split on explicit clause boundaries if every numeric
    # sub-clause carries its own citation.
    parts = [p.strip() for p in _CLAUSE_SPLIT_RE.split(sentence) if p.strip()]
    if len(parts) >= 2:
        part_clauses: list[_AnswerClause] = []
        split_valid = True
        for part in parts:
            peids = tuple(extract_cited_eids(part))
            pcids = tuple(extract_cited_calc_ids(part))
            if _extract_substantive_numbers(part) and not (peids or pcids):
                split_valid = False
                break
            part_clauses.append(_AnswerClause(part, peids, pcids, table_scales, table_currencies))
        if split_valid:
            return part_clauses

    all_eids = tuple(dict.fromkeys(e for cl in clusters for e in cl.eids))
    all_cids = tuple(dict.fromkeys(c for cl in clusters for c in cl.cids))
    return [_AnswerClause(sentence, all_eids, all_cids, table_scales, table_currencies)]


def _segment_answer_clauses(answer: str) -> list[_AnswerClause]:
    """Segment ``answer`` into citation-scoped clauses across paragraphs, bullets, and tables."""
    lines = (answer or "").splitlines()
    clauses: list[_AnswerClause] = []
    n = len(lines)
    i = 0

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        # 1. Markdown table block
        if stripped.startswith("|"):
            table_lines: list[str] = []
            while i < n and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            table_scales_list: list[tuple[NumberScale, float]] = []
            table_currencies_list: list[str] = []
            for row_idx, row in enumerate(table_lines):
                if _TABLE_SEP_ROW_RE.match(row):
                    continue
                if row_idx == 0:
                    table_scales_list = detect_table_unit_scales(row)
                    table_currencies_list = detect_table_currencies(row)
                row_eids = tuple(extract_cited_eids(row))
                row_cids = tuple(extract_cited_calc_ids(row))
                row_scales = tuple(table_scales_list)
                row_currencies = merge_table_currencies(
                    table_currencies_list,
                    detect_table_currencies(row),
                )
                cells = [c.strip() for c in row.strip("|").split("|")]
                cited_cells = [
                    c for c in cells if (extract_cited_eids(c) or extract_cited_calc_ids(c))
                ]
                if len(cited_cells) >= 2:
                    for cell in cells:
                        if not cell:
                            continue
                        ceids = tuple(extract_cited_eids(cell)) or row_eids
                        ccids = tuple(extract_cited_calc_ids(cell)) or row_cids
                        clauses.append(
                            _AnswerClause(cell, ceids, ccids, row_scales, row_currencies)
                        )
                else:
                    clauses.append(
                        _AnswerClause(row, row_eids, row_cids, row_scales, row_currencies)
                    )
            continue

        # 2. Bullet item block (each bullet gets its own citation inheritance scope)
        if _BULLET_START_RE.match(line):
            bullet_lines = [stripped]
            i += 1
            while (
                i < n
                and lines[i].strip()
                and not lines[i].strip().startswith("|")
                and not _BULLET_START_RE.match(lines[i])
            ):
                bullet_lines.append(lines[i].strip())
                i += 1
            block_text = " ".join(bullet_lines)
            block_eids = tuple(extract_cited_eids(block_text))
            block_cids = tuple(extract_cited_calc_ids(block_text))
            for sent in _split_financial_sentences(block_text):
                clauses.extend(
                    _segment_sentence_clauses(
                        sent,
                        block_eids=block_eids,
                        block_cids=block_cids,
                    )
                )
            continue

        # 3. Prose paragraph block
        para_lines = [stripped]
        i += 1
        while (
            i < n
            and lines[i].strip()
            and not lines[i].strip().startswith("|")
            and not _BULLET_START_RE.match(lines[i])
        ):
            para_lines.append(lines[i].strip())
            i += 1
        block_text = " ".join(para_lines)
        block_eids = tuple(extract_cited_eids(block_text))
        block_cids = tuple(extract_cited_calc_ids(block_text))
        for sent in _split_financial_sentences(block_text):
            clauses.extend(
                _segment_sentence_clauses(
                    sent,
                    block_eids=block_eids,
                    block_cids=block_cids,
                )
            )

    return clauses


def _build_evidence_index(ledger: EvidenceLedger) -> dict[str, _EvidenceNumericEntry]:
    index: dict[str, _EvidenceNumericEntry] = {}
    for item in ledger.items():
        nums = tuple(extract_parsed_numbers(item.excerpt))
        # Check both excerpt and citation (e.g. sheet title "Income Statement ($M)") for table units
        scales = list(detect_table_unit_scales(item.excerpt))
        seen_scales = {s for s, _ in scales}
        for s, m in detect_table_unit_scales(item.citation):
            if s not in seen_scales:
                seen_scales.add(s)
                scales.append((s, m))

        currencies = merge_table_currencies(
            detect_table_currencies(item.excerpt),
            detect_table_currencies(item.citation),
        )
        index[item.eid] = _EvidenceNumericEntry(
            eid=item.eid,
            text=item.excerpt,
            numbers=nums,
            table_scales=tuple(scales),
            table_currencies=currencies,
        )
    return index


def _build_calc_index(ledger: EvidenceLedger) -> dict[str, _CalcNumericEntry]:
    index: dict[str, _CalcNumericEntry] = {}
    for rec in ledger.calculations():
        res_nums = extract_parsed_numbers(rec.result)
        res_num = res_nums[0] if res_nums else None
        expr_nums = tuple(extract_parsed_numbers(rec.expression))
        label_scale, label_mult, label_unit = detect_label_unit_and_scale(rec.label)
        label_currencies = tuple(detect_table_currencies(rec.label))
        label_neg_ctx = detect_negative_polarity(
            rec.label,
            len(rec.label),
            len(rec.label),
            window=max(48, len(rec.label)),
        )
        index[rec.calc_id] = _CalcNumericEntry(
            calc_id=rec.calc_id,
            result_num=res_num,
            expr_nums=expr_nums,
            label_scale=label_scale,
            label_mult=label_mult,
            label_unit=label_unit,
            label=rec.label,
            label_currencies=label_currencies,
            label_neg_ctx=label_neg_ctx,
        )
    return index


def _matches_evidence_entry(
    claim: ParsedNumber,
    entry: _EvidenceNumericEntry,
    *,
    claim_table_scales: Sequence[tuple[NumberScale, float]] = (),
    claim_table_currencies: Sequence[str] = (),
    claim_neg_ctx: bool = False,
    check_sign: bool = True,
    check_currency: bool = True,
) -> bool:
    return any(
        numbers_match(
            claim,
            ev_num,
            evidence_table_scales=entry.table_scales,
            claim_table_scales=claim_table_scales,
            evidence_table_currencies=entry.table_currencies,
            claim_table_currencies=claim_table_currencies,
            claim_neg_ctx=claim_neg_ctx,
            evidence_neg_ctx=detect_negative_polarity(entry.text, ev_num.start, ev_num.end),
            check_sign=check_sign,
            check_currency=check_currency,
        )
        for ev_num in entry.numbers
    )


def _matches_calc_entry(
    claim: ParsedNumber,
    calc: _CalcNumericEntry,
    *,
    claim_table_scales: Sequence[tuple[NumberScale, float]] = (),
    claim_table_currencies: Sequence[str] = (),
    claim_neg_ctx: bool = False,
    check_sign: bool = True,
    check_currency: bool = True,
) -> bool:
    c_raw = abs(claim.raw_value)
    base_abs = 0.005 if c_raw < 1.0 else 0.05

    if calc.result_num is not None:
        sign_ok = (not check_sign) or signs_compatible(
            claim,
            calc.result_num,
            claim_neg_ctx=claim_neg_ctx,
            evidence_neg_ctx=calc.label_neg_ctx,
        )
        ccy_ok = (
            (not check_currency)
            or claim.unit in {"percent", "bps", "ratio"}
            or currencies_compatible(
                claim.currency_code,
                calc.result_num.currency_code,
                claim_table_currencies=claim_table_currencies,
                evidence_table_currencies=calc.label_currencies,
            )
        )
        if sign_ok and ccy_ok:
            r = abs(calc.result_num.raw_value)

            # Label explicitly declares basis points
            if calc.label_unit == "bps":
                if claim.unit == "bps" and abs(r - c_raw) <= max(0.5, c_raw * 0.002):
                    return True
                if claim.unit == "percent" and abs((r / 100.0) - c_raw) <= max(
                    base_abs, c_raw * 0.002
                ):
                    return True
                if (
                    claim.unit == "none"
                    and not claim.has_explicit_scale
                    and abs(r - c_raw) <= max(0.5, c_raw * 0.002)
                ):
                    return True

            # Label explicitly declares percentage / percentage points
            elif calc.label_unit == "percent":
                if claim.unit == "percent":
                    tol = max(base_abs, c_raw * 0.002)
                    if abs(r - c_raw) <= tol or (
                        0.0 < r <= 1.0 and abs((r * 100.0) - c_raw) <= tol
                    ):
                        return True
                elif (
                    claim.unit == "bps" and abs((r * 100.0) - c_raw) <= max(0.5, c_raw * 0.002)
                ) or (
                    claim.unit == "none"
                    and not claim.has_explicit_scale
                    and abs(r - c_raw) <= max(base_abs, c_raw * 0.002)
                ):
                    return True

            # Label explicitly declares currency/scale (e.g., "Revenue ($B)", "Delta in millions")
            elif calc.label_scale is not None and calc.label_mult is not None:
                label_ccy = calc.label_currencies[0] if len(calc.label_currencies) == 1 else None
                scaled_res = ParsedNumber(
                    raw_text=calc.result_num.raw_text,
                    raw_value=calc.result_num.raw_value,
                    scale=calc.label_scale,
                    multiplier=calc.label_mult,
                    normalized_value=calc.result_num.raw_value * calc.label_mult,
                    unit="currency",
                    has_explicit_scale=True,
                    currency_code=label_ccy,
                )
                if numbers_match(
                    claim,
                    scaled_res,
                    claim_table_scales=claim_table_scales,
                    claim_table_currencies=claim_table_currencies,
                    evidence_table_currencies=calc.label_currencies,
                    claim_neg_ctx=claim_neg_ctx,
                    evidence_neg_ctx=calc.label_neg_ctx,
                    check_sign=check_sign,
                    check_currency=check_currency,
                ):
                    return True
                if (
                    claim.unit == "none"
                    and not claim.has_explicit_scale
                    and abs(r - c_raw) <= max(base_abs, c_raw * 0.002)
                ):
                    return True

            # Generic/unitless label (safe_calculate returns unitless floats)
            else:
                if claim.unit == "percent":
                    tol = max(base_abs, c_raw * 0.002)
                    if abs(r - c_raw) <= tol or (
                        0.0 < r <= 1.0 and abs((r * 100.0) - c_raw) <= tol
                    ):
                        return True
                elif claim.unit == "bps":
                    tol = max(0.5, c_raw * 0.002)
                    if abs(r - c_raw) <= tol or (
                        0.0 < r <= 50.0 and abs((r * 100.0) - c_raw) <= tol
                    ):
                        return True
                elif claim.unit == "ratio":
                    if abs(r - c_raw) <= max(base_abs, c_raw * 0.002):
                        return True
                else:
                    # Match either normalized magnitude (e.g. 59300*1e6 == $59.3B) or raw mantissa
                    if numbers_match(
                        claim,
                        calc.result_num,
                        claim_table_scales=claim_table_scales,
                        claim_table_currencies=claim_table_currencies,
                        evidence_table_currencies=calc.label_currencies,
                        claim_neg_ctx=claim_neg_ctx,
                        evidence_neg_ctx=calc.label_neg_ctx,
                        check_sign=check_sign,
                        check_currency=check_currency,
                    ):
                        return True
                    if abs(r - c_raw) <= max(base_abs, c_raw * 0.002):
                        return True

    # Secondary: allow restating operands from c.expression when citing [C#]
    for expr_num in calc.expr_nums:
        if numbers_match(
            claim,
            expr_num,
            claim_table_scales=claim_table_scales,
            claim_table_currencies=claim_table_currencies,
            evidence_table_currencies=calc.label_currencies,
            claim_neg_ctx=claim_neg_ctx,
            check_sign=check_sign,
            check_currency=check_currency,
        ):
            return True
        if (
            calc.label_scale is None
            and calc.label_unit is None
            and claim.unit in {"currency", "none", "percent", "bps", "ratio"}
            and ((not check_sign) or signs_compatible(claim, expr_num, claim_neg_ctx=claim_neg_ctx))
            and (
                (not check_currency)
                or claim.unit in {"percent", "bps", "ratio"}
                or currencies_compatible(
                    claim.currency_code,
                    expr_num.currency_code,
                    claim_table_currencies=claim_table_currencies,
                    evidence_table_currencies=calc.label_currencies,
                )
            )
            and abs(abs(expr_num.raw_value) - c_raw) <= max(base_abs, c_raw * 0.002)
        ):
            return True

    return False


def _format_evidence_conflict_token(
    ev_num: ParsedNumber,
    entry: _EvidenceNumericEntry,
    *,
    include_neg_polarity: bool = False,
) -> str:
    hints: list[str] = []
    if entry.table_scales and not ev_num.has_explicit_scale:
        hints.append("table unit: " + "/".join(s for s, _ in entry.table_scales))
    if entry.table_currencies and ev_num.currency_code is None:
        hints.append("table currency: " + "/".join(entry.table_currencies))
    if include_neg_polarity and ev_num.raw_value > 0:
        hints.append("negative polarity")
    if hints:
        return f"{ev_num.raw_text} ({'; '.join(hints)})"
    return ev_num.raw_text


def _find_numeric_mismatch_reason(
    claim: ParsedNumber,
    cited_ev_entries: Sequence[_EvidenceNumericEntry],
    cited_calc_entries: Sequence[_CalcNumericEntry],
    *,
    claim_table_scales: Sequence[tuple[NumberScale, float]] = (),
    claim_table_currencies: Sequence[str] = (),
    claim_neg_ctx: bool = False,
) -> tuple[Literal["currency", "sign", "scale_or_unit"], str, str] | None:
    """Classify why a failed ``claim`` conflicts with cited evidence/calculations."""
    # 1. Currency-only mismatch (magnitude, scale, unit, and sign all agree)
    for entry in cited_ev_entries:
        for ev_num in entry.numbers:
            ev_neg_ctx = detect_negative_polarity(entry.text, ev_num.start, ev_num.end)
            if numbers_match(
                claim,
                ev_num,
                evidence_table_scales=entry.table_scales,
                claim_table_scales=claim_table_scales,
                evidence_table_currencies=entry.table_currencies,
                claim_table_currencies=claim_table_currencies,
                claim_neg_ctx=claim_neg_ctx,
                evidence_neg_ctx=ev_neg_ctx,
                check_sign=True,
                check_currency=False,
            ):
                return "currency", entry.eid, _format_evidence_conflict_token(ev_num, entry)

    for calc in cited_calc_entries:
        if calc.result_num is not None and _matches_calc_entry(
            claim,
            calc,
            claim_table_scales=claim_table_scales,
            claim_table_currencies=claim_table_currencies,
            claim_neg_ctx=claim_neg_ctx,
            check_sign=True,
            check_currency=False,
        ):
            desc = (
                f"{calc.result_num.raw_text} ({calc.label})"
                if calc.label
                else calc.result_num.raw_text
            )
            return "currency", calc.calc_id, desc

    # 2. Sign-only mismatch (magnitude, scale, unit, and currency all agree)
    for entry in cited_ev_entries:
        for ev_num in entry.numbers:
            ev_neg_ctx = detect_negative_polarity(entry.text, ev_num.start, ev_num.end)
            if numbers_match(
                claim,
                ev_num,
                evidence_table_scales=entry.table_scales,
                claim_table_scales=claim_table_scales,
                evidence_table_currencies=entry.table_currencies,
                claim_table_currencies=claim_table_currencies,
                claim_neg_ctx=claim_neg_ctx,
                evidence_neg_ctx=ev_neg_ctx,
                check_sign=False,
                check_currency=True,
            ):
                return (
                    "sign",
                    entry.eid,
                    _format_evidence_conflict_token(
                        ev_num,
                        entry,
                        include_neg_polarity=ev_neg_ctx,
                    ),
                )

    for calc in cited_calc_entries:
        if calc.result_num is not None and _matches_calc_entry(
            claim,
            calc,
            claim_table_scales=claim_table_scales,
            claim_table_currencies=claim_table_currencies,
            claim_neg_ctx=claim_neg_ctx,
            check_sign=False,
            check_currency=True,
        ):
            desc = (
                f"{calc.result_num.raw_text} ({calc.label})"
                if calc.label
                else calc.result_num.raw_text
            )
            return "sign", calc.calc_id, desc

    # 3. Combined currency + sign mismatch (magnitude/scale/unit agree)
    for entry in cited_ev_entries:
        for ev_num in entry.numbers:
            if numbers_match(
                claim,
                ev_num,
                evidence_table_scales=entry.table_scales,
                claim_table_scales=claim_table_scales,
                evidence_table_currencies=entry.table_currencies,
                claim_table_currencies=claim_table_currencies,
                check_sign=False,
                check_currency=False,
            ):
                return "currency", entry.eid, _format_evidence_conflict_token(ev_num, entry)

    # 4. Scale or unit mismatch (same mantissa)
    c_raw = abs(claim.raw_value)
    tol = max(0.005 if c_raw < 1.0 else 0.05, c_raw * 0.002)

    for entry in cited_ev_entries:
        for ev_num in entry.numbers:
            if abs(abs(ev_num.raw_value) - c_raw) <= tol:
                return "scale_or_unit", entry.eid, _format_evidence_conflict_token(ev_num, entry)

    for calc in cited_calc_entries:
        if calc.result_num is not None and abs(abs(calc.result_num.raw_value) - c_raw) <= tol:
            desc = (
                f"{calc.result_num.raw_text} ({calc.label})"
                if calc.label
                else calc.result_num.raw_text
            )
            return "scale_or_unit", calc.calc_id, desc

    return None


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

    ev_index = _build_evidence_index(ledger)
    calc_index = _build_calc_index(ledger)
    all_ev_entries = list(ev_index.values())
    all_calc_entries = list(calc_index.values())

    unverified_numbers: list[str] = []
    numeric_issues: list[str] = []

    if not abstaining and (evidence_items or calc_records):
        for clause in _segment_answer_clauses(answer):
            cleaned_clause, claims = _extract_substantive_numbers_with_text(clause.text)
            if not claims:
                continue

            clause_valid_eids = [e for e in clause.cited_eids if e in ev_index]
            clause_valid_cids = [c for c in clause.cited_cids if c in calc_index]
            has_scoped_citations = bool(clause_valid_eids or clause_valid_cids)

            if has_scoped_citations:
                scoped_ev = [ev_index[e] for e in clause_valid_eids]
                scoped_calc = [calc_index[c] for c in clause_valid_cids]
                cited_label = ", ".join([*clause_valid_eids, *clause_valid_cids])
                cited_ev_set = set(clause_valid_eids)
                cited_calc_set = set(clause_valid_cids)
            else:
                # Uncited block (or clause citing only invalid IDs): verify scale/unit against full ledger
                scoped_ev = all_ev_entries
                scoped_calc = all_calc_entries
                cited_label = ""
                cited_ev_set = set()
                cited_calc_set = set()

            clause_unverified: list[str] = []
            for claim in claims:
                claim_neg_ctx = detect_negative_polarity(cleaned_clause, claim.start, claim.end)
                grounded = any(
                    _matches_evidence_entry(
                        claim,
                        entry,
                        claim_table_scales=clause.table_scales,
                        claim_table_currencies=clause.table_currencies,
                        claim_neg_ctx=claim_neg_ctx,
                    )
                    for entry in scoped_ev
                ) or any(
                    _matches_calc_entry(
                        claim,
                        calc,
                        claim_table_scales=clause.table_scales,
                        claim_table_currencies=clause.table_currencies,
                        claim_neg_ctx=claim_neg_ctx,
                    )
                    for calc in scoped_calc
                )
                if grounded:
                    continue

                if claim.raw_text not in unverified_numbers:
                    unverified_numbers.append(claim.raw_text)

                if has_scoped_citations:
                    # 1. Check whether claim actually belongs to an uncited [E#]/[C#] item
                    other_sources = [
                        e.eid
                        for e in all_ev_entries
                        if e.eid not in cited_ev_set
                        and _matches_evidence_entry(
                            claim,
                            e,
                            claim_table_scales=clause.table_scales,
                            claim_table_currencies=clause.table_currencies,
                            claim_neg_ctx=claim_neg_ctx,
                        )
                    ] + [
                        c.calc_id
                        for c in all_calc_entries
                        if c.calc_id not in cited_calc_set
                        and _matches_calc_entry(
                            claim,
                            c,
                            claim_table_scales=clause.table_scales,
                            claim_table_currencies=clause.table_currencies,
                            claim_neg_ctx=claim_neg_ctx,
                        )
                    ]
                    if other_sources:
                        msg = (
                            f"Citation misattribution in clause citing [{cited_label}]: "
                            f"'{claim.raw_text}' is not grounded in [{cited_label}] "
                            f"(found in [{', '.join(other_sources[:3])}] instead)."
                        )
                        if msg not in numeric_issues:
                            numeric_issues.append(msg)
                        continue

                    # 2. Check whether claim conflicts in currency, sign, or scale/unit with a cited item
                    conflict = _find_numeric_mismatch_reason(
                        claim,
                        scoped_ev,
                        scoped_calc,
                        claim_table_scales=clause.table_scales,
                        claim_table_currencies=clause.table_currencies,
                        claim_neg_ctx=claim_neg_ctx,
                    )
                    if conflict is not None:
                        conflict_kind, conflict_id, conflict_tok = conflict
                        if conflict_kind == "currency":
                            prefix = "Currency mismatch"
                        elif conflict_kind == "sign":
                            prefix = "Sign mismatch"
                        else:
                            prefix = "Scale/unit mismatch"
                        msg = (
                            f"{prefix} in clause citing [{cited_label}]: "
                            f"'{claim.raw_text}' conflicts with [{conflict_id}] "
                            f"(found '{conflict_tok}')."
                        )
                        if msg not in numeric_issues:
                            numeric_issues.append(msg)
                        continue

                if claim.raw_text not in clause_unverified:
                    clause_unverified.append(claim.raw_text)

            if clause_unverified:
                if has_scoped_citations:
                    msg = (
                        f"Unverified numeric value(s) in clause citing [{cited_label}]: "
                        + ", ".join(clause_unverified[:6])
                        + "."
                    )
                else:
                    msg = (
                        "Numeric value(s) not directly grounded in retrieved evidence or "
                        "calculator outputs: " + ", ".join(clause_unverified[:8]) + "."
                    )
                if msg not in numeric_issues:
                    numeric_issues.append(msg)

    elif not abstaining and not evidence_items and not calc_records:
        # No evidence was retrieved at all yet numeric claims appear
        unverified_numbers = extract_key_numbers(answer)
        if unverified_numbers:
            numeric_issues.append(
                "Numeric value(s) not directly grounded in retrieved evidence or "
                "calculator outputs: " + ", ".join(unverified_numbers[:8]) + "."
            )

    issues.extend(numeric_issues[:8])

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
