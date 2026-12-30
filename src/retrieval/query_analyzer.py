"""Deterministic zero-LLM query analyzer for auto-filtering, soft boosts & adaptive fusion."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from src.indexing.entity_registry import (
    CompanyEntityRegistry,
    company_aliases_for,
)
from src.schemas import DocumentMetadata, RetrievalFilter, normalize_fiscal_period_key

QueryIntent = Literal["identifier_exact", "temporal_entity", "multi_hop", "conceptual"]

_MONTH_TO_NUM: dict[str, int] = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}
_MONTH_PATTERN = (
    r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
)
_PERIOD_TOKEN_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9_])(?P<split_fy>(?:FY\s*'?)?(?P<split_y1>20[0-3]\d|\d{2})/(?P<split_y2>\d{2}))(?![A-Za-z0-9_])"
    r"|"
    r"(?<![A-Za-z0-9_])(?:FY\s*'?(?P<fy_y1>199\d|20[0-3]\d|\d{2})|(?P<cal_y1>20[0-3]\d)年?)"
    r"\s*[-]?\s*(?P<sub1>Q[1-4]|H[12])(?![A-Za-z0-9_])"
    r"|"
    r"(?<![A-Za-z0-9_])(?P<sub2>Q[1-4]|H[12])\s*[-]?\s*"
    r"(?:FY\s*'?(?P<fy_y2>199\d|20[0-3]\d|\d{2})|(?P<cal_y2>20[0-3]\d))(?![A-Za-z0-9_])"
    r"|"
    rf"\b(?P<mon>{_MONTH_PATTERN})\.?\s+(?P<mon_y>20[0-3]\d)\b"
    r"|"
    r"(?<![A-Za-z0-9_])(?:FY\s*'?|fiscal\s+year\s+)(?P<only_fy>199\d|20[0-3]\d|\d{2})(?![A-Za-z0-9_])"
    r"|"
    r"(?<!\d)(?P<only_cal>20[0-3]\d)(?!\d)"
    r"|"
    r"(?<![A-Za-z0-9_])(?P<only_sub>Q[1-4]|H[12])(?![A-Za-z0-9_])"
    r")",
    re.IGNORECASE,
)
_FULL_YEAR_CUE_RE = re.compile(r"\b(?:full[- ]year|annual)\b", re.IGNORECASE)


def _normalize_year(raw: str) -> str:
    if len(raw) == 4:
        return raw
    val = int(raw)
    return f"19{val:02d}" if val >= 90 else f"20{val:02d}"


def extract_distinct_fiscal_periods(query: str) -> set[str]:
    """Extract canonical distinct fiscal/temporal periods referenced in ``query``."""
    periods: set[str] = set()
    bare_years: set[str] = set()
    sub_period_years: set[str] = set()

    for m in _PERIOD_TOKEN_RE.finditer(query or ""):
        if m.group("split_fy"):
            y1 = _normalize_year(m.group("split_y1"))
            y2 = m.group("split_y2")
            periods.add(f"{y1}/{y2}")
        elif m.group("sub1"):
            yr = _normalize_year(m.group("fy_y1") or m.group("cal_y1"))
            sub = m.group("sub1").upper()
            periods.add(f"{yr}-{sub}")
            sub_period_years.add(yr)
        elif m.group("sub2"):
            yr = _normalize_year(m.group("fy_y2") or m.group("cal_y2"))
            sub = m.group("sub2").upper()
            periods.add(f"{yr}-{sub}")
            sub_period_years.add(yr)
        elif m.group("mon"):
            mon_num = _MONTH_TO_NUM[m.group("mon").lower()]
            yr = m.group("mon_y")
            periods.add(f"{yr}-{mon_num:02d}")
            sub_period_years.add(yr)
        elif m.group("only_fy"):
            yr = _normalize_year(m.group("only_fy"))
            bare_years.add(yr)
            periods.add(yr)
        elif m.group("only_cal"):
            yr = m.group("only_cal")
            bare_years.add(yr)
            periods.add(yr)
        elif m.group("only_sub"):
            periods.add(m.group("only_sub").upper())

    if not _FULL_YEAR_CUE_RE.search(query or ""):
        for yr in bare_years & sub_period_years:
            periods.discard(yr)

    return periods


_REG_CODE_RE = re.compile(
    r"\b(?:CA-G-\d+|CG-\d+|GS-\d+|OR-\d+|LM-\d+|AML-\d+|SPM\s+[A-Z]{2,3}-?\d+|"
    r"T\d{4,6}|10-[KQ]|Form\s+10-[KQ]|Basel\s*(?:III|II|3|2)|CET1|AT1|HQLA|LCR|NSFR|DFAST|CCyB)\b",
    re.IGNORECASE,
)
_NUMERIC_LITERAL_RE = re.compile(
    r"[$€£¥]\d[\d,]*(?:\.\d+)?[kmbt]?|\b\d+(?:\.\d+)?\s*(?:%|bps|basis\s+points)\b",
    re.IGNORECASE,
)
_COMPARATIVE_RE = re.compile(
    r"\b(?:compare|comparison|versus|vs\.?|difference\s+between|relative\s+to|"
    r"reconcile|contrast|across\s+all|across\s+documents|benchmark)\b|对比|比较|差异",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class QueryProfile:
    """Structured deterministic profile of a user query."""

    companies: tuple[str, ...]
    fiscal_periods: tuple[str, ...]  # canonical normalized keys (e.g. "fy26 q4", "2026 q4")
    distinct_period_count: int
    has_regulatory_codes: bool
    has_numeric_literals: bool
    is_comparative: bool
    intent: QueryIntent

    @property
    def is_multi_hop_like(self) -> bool:
        return (
            self.is_comparative
            or len(self.companies) >= 2
            or self.distinct_period_count >= 2
            or self.intent == "multi_hop"
        )


def _extract_companies(
    query: str,
    entity_registry: CompanyEntityRegistry | None,
) -> tuple[str, ...]:
    if entity_registry is None or not query:
        return ()
    q_lower = query.lower()
    found: list[str] = []
    seen: set[str] = set()
    for rule in entity_registry.rules:
        if rule.canonical in seen:
            continue
        for alias in rule.aliases:
            if not alias:
                continue
            if len(alias) <= 3 and alias.isascii():
                if re.search(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", q_lower):
                    found.append(rule.canonical)
                    seen.add(rule.canonical)
                    break
            elif alias in q_lower:
                found.append(rule.canonical)
                seen.add(rule.canonical)
                break
    return tuple(found)


def _canonicalize_extracted_periods(raw_periods: set[str]) -> tuple[str, ...]:
    """Map ``extract_distinct_fiscal_periods`` tokens to ``normalize_fiscal_period_key`` values."""
    keys: list[str] = []
    seen: set[str] = set()
    for raw in sorted(raw_periods):
        # Convert router format "2026-Q4" -> "fy26 q4" / "2026 q4" if possible, else normalize
        m_q = re.match(r"^20(\d{2})-(Q[1-4]|H[12])$", raw, re.IGNORECASE)
        if m_q:
            yy, sub = m_q.group(1), m_q.group(2).lower()
            for cand in (f"fy{yy} {sub}", f"20{yy} {sub}"):
                k = normalize_fiscal_period_key(cand)
                if k and k not in seen:
                    seen.add(k)
                    keys.append(k)
            continue
        m_yr = re.match(r"^20(\d{2})$", raw)
        if m_yr:
            yy = m_yr.group(1)
            for cand in (f"fy{yy}", f"20{yy}"):
                k = normalize_fiscal_period_key(cand)
                if k and k not in seen:
                    seen.add(k)
                    keys.append(k)
            continue
        k = normalize_fiscal_period_key(raw)
        if k and k not in seen:
            seen.add(k)
            keys.append(k)
    return tuple(keys)


def _distinct_period_families(raw_periods: set[str]) -> int:
    return len(raw_periods)


def analyze_query(
    query: str,
    entity_registry: CompanyEntityRegistry | None = None,
) -> QueryProfile:
    """Deterministically analyze a financial query for entities, periods, and retrieval intent."""
    companies = _extract_companies(query, entity_registry)
    raw_periods = extract_distinct_fiscal_periods(query)
    fiscal_periods = _canonicalize_extracted_periods(raw_periods)
    has_reg = bool(_REG_CODE_RE.search(query or ""))
    has_num = bool(_NUMERIC_LITERAL_RE.search(query or ""))
    is_comp = bool(_COMPARATIVE_RE.search(query or ""))

    if is_comp or len(companies) >= 2 or _distinct_period_families(raw_periods) >= 2:
        intent: QueryIntent = "multi_hop"
    elif has_reg or has_num:
        intent = "identifier_exact"
    elif companies and fiscal_periods:
        intent = "temporal_entity"
    else:
        intent = "conceptual"

    return QueryProfile(
        companies=companies,
        fiscal_periods=fiscal_periods,
        distinct_period_count=len(raw_periods),
        has_regulatory_codes=has_reg,
        has_numeric_literals=has_num,
        is_comparative=is_comp,
        intent=intent,
    )


def compute_adaptive_channel_weights(
    profile: QueryProfile,
    *,
    base_dense: float,
    base_sparse: float,
    base_graph: float,
    top_anchor_score: float | None = None,
    min_anchor_confidence: float = 0.35,
    enable_adaptive: bool = True,
) -> tuple[float, float, float]:
    """Compute query-adaptive ``(dense_w, sparse_w, graph_w)`` with graph anchor gating."""
    w_d = base_dense
    w_s = base_sparse
    w_g = base_graph

    if enable_adaptive:
        if profile.intent == "identifier_exact":
            w_d = round(base_dense * 0.85, 4)
            w_s = round(base_sparse * 1.35, 4)
        elif profile.intent == "conceptual":
            w_d = round(base_dense * 1.25, 4)
            w_s = round(base_sparse * 0.85, 4)
        elif profile.intent == "multi_hop":
            w_g = round(base_graph * 1.25, 4)

    if top_anchor_score is not None:
        if top_anchor_score < min_anchor_confidence:
            w_g = 0.0
        else:
            scale = min(1.0, max(0.0, top_anchor_score / 1.5))
            w_g = round(w_g * scale, 4)

    return w_d, w_s, w_g


def build_hard_auto_filter(
    profile: QueryProfile,
    base_filter: RetrievalFilter | None,
    *,
    include_period: bool = True,
) -> tuple[RetrievalFilter | None, dict[str, Any]]:
    """Build a conservative hard pre-filter from ``profile`` without overriding caller filters."""
    if profile.is_comparative or len(profile.companies) != 1:
        return base_filter, {}

    applied: dict[str, Any] = {}
    updates: dict[str, Any] = {}
    if base_filter is None or not base_filter.companies:
        updates["companies"] = [profile.companies[0]]
        applied["companies"] = [profile.companies[0]]

    if (
        include_period
        and profile.fiscal_periods
        and len(profile.fiscal_periods) <= 2
        and (base_filter is None or not base_filter.fiscal_periods)
    ):
        updates["fiscal_periods"] = list(profile.fiscal_periods)
        applied["fiscal_periods"] = list(profile.fiscal_periods)

    if not updates:
        return base_filter, {}
    if base_filter is None:
        return RetrievalFilter(**updates), applied
    return base_filter.model_copy(update=updates), applied


def _candidate_period_keys(meta: DocumentMetadata) -> set[str]:
    keys: set[str] = set()
    for raw in (meta.fiscal_period, *meta.fiscal_periods):
        k = normalize_fiscal_period_key(raw)
        if k is not None:
            keys.add(k)
    return keys


def apply_soft_metadata_boost(
    candidates: list[dict[str, Any]],
    profile: QueryProfile,
    *,
    entity_registry: CompanyEntityRegistry | None = None,
    company_weight: float = 0.12,
    period_weight: float = 0.15,
    period_mismatch_penalty: float = 0.90,
) -> list[dict[str, Any]]:
    """Apply zero-recall-loss soft company/period score boosts and single-period conflict damping."""
    if not candidates or (not profile.companies and not profile.fiscal_periods):
        return candidates

    target_company_aliases: set[str] = set()
    for comp in profile.companies:
        target_company_aliases.update(company_aliases_for(comp, registry=entity_registry))
    target_periods = set(profile.fiscal_periods)
    is_single_period = (
        bool(target_periods) and not profile.is_comparative and profile.distinct_period_count == 1
    )

    boosted: list[dict[str, Any]] = []
    for cand in candidates:
        meta = cand.get("metadata")
        if not isinstance(meta, DocumentMetadata):
            boosted.append(cand)
            continue

        factor = 1.0
        if target_company_aliases and meta.company:
            c_aliases = set(company_aliases_for(meta.company, registry=entity_registry))
            if c_aliases & target_company_aliases:
                factor *= 1.0 + company_weight

        if target_periods:
            cand_periods = _candidate_period_keys(meta)
            if cand_periods:
                if cand_periods & target_periods:
                    factor *= 1.0 + period_weight
                elif is_single_period:
                    factor *= period_mismatch_penalty

        if factor == 1.0:
            boosted.append(cand)
        else:
            new_score = round(float(cand["score"]) * factor, 6)
            stage_scores = {
                **dict(cand.get("stage_scores", {})),
                "soft_boost_factor": round(factor, 4),
            }
            boosted.append({**cand, "score": new_score, "stage_scores": stage_scores})

    boosted.sort(key=lambda item: float(item["score"]), reverse=True)
    return boosted
