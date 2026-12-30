"""Shared scale- and unit-aware financial numeric parsing, table-unit detection, and matching."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from src.schemas import NumberScale, NumberUnit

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
    rf"(?:(?P<sign1>[-−])\s*)?(?P<cur>{_CURRENCY_PREFIX_PATTERN})?(?P<sign2>[-−])?"
    rf"(?P<num>{_NUMBER_BODY_PATTERN})"
    rf"(?P<suf>{_ATTACHED_SUFFIX_PATTERN}|{_SPACED_SUFFIX_PATTERN})?"
    rf"(?![A-Za-z0-9_])"
)

# Non-substantive context guards for bare numbers in prose
_LEADING_IDENTIFIER_RE = re.compile(
    r"(?:\b(?:note|footnote|item|section|part|slide|page|table|chart|figure|exhibit|"
    r"appendix|pillar|tier|module|rule|chapter|schedule|form|basel|no\.?)\s+)$",
    re.IGNORECASE,
)
_HYPHEN_CODE_BEFORE_RE = re.compile(r"[A-Za-z]-$")
_HYPHEN_CODE_AFTER_RE = re.compile(r"^-[A-Za-z]")
_MONTH_NAMES = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
_MONTH_BEFORE_RE = re.compile(rf"\b(?:{_MONTH_NAMES})\.?\s+$", re.IGNORECASE)
_MONTH_AFTER_RE = re.compile(rf"^\s+(?:{_MONTH_NAMES})\b", re.IGNORECASE)

# Table unit-header detection patterns
_PAREN_SEGMENT_RE = re.compile(r"[(\（]([^()\（\）\n]{2,80})[)\）]")
_THOUSANDS_APOSTROPHE_RE = re.compile(r"(?:['’]|(?:\$|£|€|¥)\s*)000s?\b", re.IGNORECASE)
_ANY_DIGIT_RE = re.compile(r"\d")
_NON_CURRENCY_OF_RE = re.compile(
    r"\b(?:thousands?|millions?|billions?|trillions?)\s+of\s+"
    r"(?!(?:us\s+|hk\s+)?dollars?\b|pounds?\b|euros?\b|yen\b|yuan\b|rmb\b|shares?\b)[a-z]",
    re.IGNORECASE,
)
_PAREN_CURRENCY_SHORT_RE = re.compile(
    r"(?:(?:us|hk|s|c|a|nt)?\$|\b(?:usd|hkd|eur|gbp|cny|rmb)\b|[£€¥])\s*"
    r"(?P<tok>'000|’000|000s?|trillions?|billions?|millions?|thousands?|"
    r"tn|tril|bn|bln|bil|mn|mln|mil|mm|[kmbt])\b",
    re.IGNORECASE,
)
_PAREN_WORD_SCALE_RE = re.compile(
    r"(?:\b(?:in|units?|amounts?|figures?|values?|expressed\s+in)\b[^()\n]{0,24})?"
    r"\b(?P<tok>trillions?|billions?|millions?|thousands?)\b",
    re.IGNORECASE,
)
_PAREN_ONLY_SCALE_RE = re.compile(
    r"^\s*(?:in\s+)?(?:(?:us|hk|s|c|a|nt)?\$|(?:usd|hkd|eur|gbp|cny|rmb)|[£€¥])?\s*"
    r"(?:in\s+)?(?P<tok>'000|’000|000s?|trillions?|billions?|millions?|thousands?|"
    r"tn|tril|bn|bln|bil|mn|mln|mil|mm|[kmbt])"
    r"(?:\s*(?:,|;|except\b|of\s+(?:us\s+|hk\s+)?(?:dollars?|pounds?|euros?|yen|yuan|rmb)).*)?$",
    re.IGNORECASE,
)
_EXPLICIT_UNIT_DECL_RE = re.compile(
    r"\b(?:units?|amounts?|figures?|values?|stated|expressed|reported)\s*"
    r"(?::|\bin\b|\bare\s+in\b)\s*"
    r"(?:(?:us|hk|s|c|a|nt)?\$|(?:usd|hkd|eur|gbp|cny|rmb)\s*|[£€¥])?\s*"
    r"(?P<tok>'000|’000|000s?|trillions?|billions?|millions?|thousands?|"
    r"tn|tril|bn|bln|bil|mn|mln|mil|mm|[kmbt])\b",
    re.IGNORECASE,
)
_IN_SCALE_CURRENCY_RE = re.compile(
    r"\b(?:all\s+)?(?:dollar\s+|monetary\s+)?(?:amounts?\s+)?in\s+"
    r"(?:(?:us|hk|s|c|a|nt)?\$\s*)?"
    r"(?P<tok>trillions?|billions?|millions?|thousands?)\b"
    r"(?:\s+of\s+(?:us\s+|hk\s+)?(?:dollars?|pounds?|euros?|yen|yuan|rmb))?"
    r"(?=\s*[,;.)\n|]|$)",
    re.IGNORECASE,
)
_CJK_UNIT_DECL_RE = re.compile(
    r"(?:單位|单位)\s*[：:]\s*[^\n)）|]{0,10}?(?P<cjk>萬億|万亿|十億|十亿|百萬|百万|千|萬|万|億|亿|兆)"
)
_CJK_PAREN_UNIT_RE = re.compile(
    r"[(\（][^()\（\）\n]{0,14}?(?P<cjk>萬億|万亿|十億|十亿|百萬|百万|千元|萬元|万元|億元|亿元|兆元)[^()\（\）\n]{0,10}[)\）]"
)

# Calculator label scale/unit hints
_LABEL_BPS_RE = re.compile(r"\b(?:bps|bp|basis\s+points?)\b", re.IGNORECASE)
_LABEL_PCT_RE = re.compile(
    r"(?:%|\b(?:percent(?:age)?|pct|percentage\s+points?|pp)\b)",
    re.IGNORECASE,
)
_LABEL_SCALE_RE = re.compile(
    r"(?:(?:us|hk|s|c|a|nt)?\$|\b(?:usd|hkd|eur|gbp|cny|rmb)\b|[£€¥])\s*"
    r"(?P<tok>trillions?|billions?|millions?|thousands?|tn|tril|bn|bln|bil|mn|mln|mil|mm|[kmbt])\b"
    r"|\b(?P<word>trillions?|billions?|millions?|thousands?)\b",
    re.IGNORECASE,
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
    start: int = 0
    end: int = 0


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
    if low in {"k", "thousand", "thousands", "'000", "’000", "000", "000s"} or s in {"千", "千元"}:
        return "thousand", 1e3, None
    if low in {"m", "mm", "mn", "mln", "mil", "million", "millions"} or s in {"百萬", "百万"}:
        return "million", 1e6, None
    if low in {"b", "bn", "bln", "bil", "billion", "billions"} or s in {"十億", "十亿"}:
        return "billion", 1e9, None
    if low in {"t", "tn", "tril", "trillion", "trillions"} or s in {"兆", "兆元", "萬億", "万亿"}:
        return "trillion", 1e12, None
    if s in {"萬", "万", "萬元", "万元"}:
        return "ten_thousand", 1e4, None
    if s in {"億", "亿", "億元", "亿元"}:
        return "hundred_million", 1e8, None
    return "raw", 1.0, None


def extract_parsed_numbers(text: str) -> list[ParsedNumber]:
    """Extract numbers along with currency, percent/bps/ratio unit, and K/M/B/T/CJK scale."""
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
                start=match.start(),
                end=match.end(),
            )
        )
    return out


def detect_table_unit_scales(text: str) -> list[tuple[NumberScale, float]]:
    """Detect explicit table/excerpt unit-scale headers such as ``(In millions)`` or ``Units: $B``.

    Designed for high precision so ordinary prose like ``"$59.3 billion"`` or
    ``"in millions of users"`` never triggers a false table scale.
    """
    if not text:
        return []
    found: list[tuple[NumberScale, float]] = []
    seen: set[NumberScale] = set()

    def _add_token(tok: str | None) -> None:
        if not tok:
            return
        scale, mult, _unit = _classify_suffix(tok)
        if mult != 1.0 and scale not in seen:
            seen.add(scale)
            found.append((scale, mult))

    # 1. Parenthetical unit declarations (excluding parenthetical dollar/numeric values)
    for m in _PAREN_SEGMENT_RE.finditer(text):
        inner = m.group(1)
        if _NON_CURRENCY_OF_RE.search(inner):
            continue
        stripped_000 = _THOUSANDS_APOSTROPHE_RE.sub("", inner)
        if _ANY_DIGIT_RE.search(stripped_000):
            # Parenthetical contains an actual numeric figure like "($12.4 billion)" -> skip
            continue
        if _THOUSANDS_APOSTROPHE_RE.search(inner):
            _add_token("'000")
            continue
        if cm := _PAREN_CURRENCY_SHORT_RE.search(inner):
            _add_token(cm.group("tok"))
            continue
        if om := _PAREN_ONLY_SCALE_RE.match(inner):
            _add_token(om.group("tok"))
            continue
        if re.search(
            r"\b(?:in|units?|amounts?|figures?|values?|dollars?|hkd|usd|eur|gbp|rmb|cny)\b",
            inner,
            re.IGNORECASE,
        ) and (wm := _PAREN_WORD_SCALE_RE.search(inner)):
            _add_token(wm.group("tok"))

    # 2. Explicit non-parenthetical unit declarations ("Units: $B", "Amounts in millions")
    for m in _EXPLICIT_UNIT_DECL_RE.finditer(text):
        _add_token(m.group("tok"))

    for m in _IN_SCALE_CURRENCY_RE.finditer(text):
        _add_token(m.group("tok"))

    # 3. CJK unit declarations ("單位：百萬港元", "(億元)")
    for m in _CJK_UNIT_DECL_RE.finditer(text):
        _add_token(m.group("cjk"))
    for m in _CJK_PAREN_UNIT_RE.finditer(text):
        _add_token(m.group("cjk"))

    return found


def detect_label_unit_and_scale(
    label: str,
) -> tuple[NumberScale | None, float | None, NumberUnit | None]:
    """Infer explicit scale and/or unit constraints from a ``CalculationRecord.label``."""
    if not label:
        return None, None, None
    if _LABEL_BPS_RE.search(label):
        return None, None, "bps"
    if _LABEL_PCT_RE.search(label):
        return None, None, "percent"

    table_scales = detect_table_unit_scales(label)
    if table_scales:
        scale, mult = table_scales[0]
        return scale, mult, "currency"

    if m := _LABEL_SCALE_RE.search(label):
        tok = m.group("tok") or m.group("word")
        scale, mult, _u = _classify_suffix(tok)
        if mult != 1.0:
            return scale, mult, "currency"

    return None, None, None


def is_substantive_financial_number(parsed: ParsedNumber, text: str) -> bool:
    """Return True if ``parsed`` is a substantive financial claim rather than a year/code/ordinal."""
    if parsed.unit != "none" or parsed.has_explicit_scale:
        return True

    raw = parsed.raw_text
    has_sep = "." in raw or "," in raw
    val = parsed.raw_value
    abs_val = abs(val)

    if not has_sep:
        # Plain calendar years (1990..2035) and tiny plain integers (< 10)
        if 1990.0 <= val <= 2035.0:
            return False
        if abs_val < 10.0:
            return False

        before = text[: parsed.start]
        after = text[parsed.end :]

        # Regulatory/form/hyphenated codes (e.g., 10-K, 20-F, OR-2, ISO-20022)
        if _HYPHEN_CODE_BEFORE_RE.search(before) or _HYPHEN_CODE_AFTER_RE.search(after):
            return False

        # Section/Note/Slide/Page/Pillar/Tier identifiers (e.g., "Note 14", "Item 7")
        if _LEADING_IDENTIFIER_RE.search(before):
            return False

        # Calendar day-of-month adjacent to a month name (e.g., "July 29, 2026")
        if 1.0 <= val <= 31.0 and (
            _MONTH_BEFORE_RE.search(before) or _MONTH_AFTER_RE.search(after)
        ):
            return False

    return True


def _base_abs_tol(raw_value: float, abs_tol: float) -> float:
    return 0.005 if abs(raw_value) < 1.0 else abs_tol


def numbers_match(
    claim: ParsedNumber,
    evidence: ParsedNumber,
    *,
    evidence_table_scales: Sequence[tuple[NumberScale, float]] = (),
    claim_table_scales: Sequence[tuple[NumberScale, float]] = (),
    rel_tol: float = 0.002,
    abs_tol: float = 0.05,
) -> bool:
    """Return True if ``claim`` is mathematically grounded by ``evidence`` with scale/unit fidelity."""
    c_raw = abs(claim.raw_value)
    e_raw = abs(evidence.raw_value)
    base_abs = _base_abs_tol(c_raw, abs_tol)

    # 1. Percent claims
    if claim.unit == "percent":
        tol = max(base_abs, c_raw * rel_tol)
        if evidence.unit == "bps":
            return abs((e_raw / 100.0) - c_raw) <= tol
        if evidence.unit in {"percent", "none"} and not evidence.has_explicit_scale:
            return abs(e_raw - c_raw) <= tol
        return False

    # 2. Basis-point claims
    if claim.unit == "bps":
        tol = max(0.5, c_raw * rel_tol)
        if evidence.unit == "percent":
            return abs((e_raw * 100.0) - c_raw) <= tol
        if evidence.unit in {"bps", "none"} and not evidence.has_explicit_scale:
            return abs(e_raw - c_raw) <= tol
        return False

    # 3. Ratio / multiple claims (e.g., 12.5x)
    if claim.unit == "ratio":
        tol = max(base_abs, c_raw * rel_tol)
        if evidence.unit in {"ratio", "none"} and not evidence.has_explicit_scale:
            return abs(e_raw - c_raw) <= tol
        return False

    # 4. Currency and plain numeric claims cannot match percent / bps / ratio
    if evidence.unit in {"percent", "bps", "ratio"}:
        return False

    # Build candidate (magnitude, effective_multiplier) pairs for claim and evidence
    claim_candidates: list[tuple[float, float]] = [(abs(claim.normalized_value), claim.multiplier)]
    if not claim.has_explicit_scale and claim_table_scales:
        for _scale, mult in claim_table_scales:
            claim_candidates.append((c_raw * mult, mult))

    evidence_candidates: list[float] = [abs(evidence.normalized_value)]
    if not evidence.has_explicit_scale and evidence_table_scales:
        for _scale, mult in evidence_table_scales:
            evidence_candidates.append(e_raw * mult)

    for c_val, c_mult in claim_candidates:
        for e_val in evidence_candidates:
            tol = max(base_abs * c_mult, max(c_val, e_val) * rel_tol)
            if abs(c_val - e_val) <= tol:
                return True
    return False
