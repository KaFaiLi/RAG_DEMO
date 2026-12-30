"""Adaptive query complexity router selecting Fast Cited RAG, Agentic RAG, or Global Map-Reduce."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from src.schemas import GenerationRoute, RouteDecision

if TYPE_CHECKING:
    from src.config import AppConfig
    from src.indexing.entity_registry import CompanyEntityRegistry

logger = logging.getLogger(__name__)

_GLOBAL_PATTERNS = re.compile(
    r"\b("
    r"across all|across documents|across the corpus|corpus[- ]wide|macro trends?|"
    r"overall themes?|common themes?|systemic risks? across|summarize all|"
    r"key themes? across|broad trends? across|landscape across"
    r")\b|跨文档|总体趋势|主要风险主题|整体主题",
    re.IGNORECASE,
)

_AGENTIC_COMPARE_RE = re.compile(
    r"\b("
    r"compare|comparison|versus|vs\.?|difference between|relative to|reconcile|"
    r"outperform|rank|contrast|benchmark against"
    r")\b|对比|比较|差异",
    re.IGNORECASE,
)

_AGENTIC_CALC_RE = re.compile(
    r"\b("
    r"calculate|compute|growth\s*%|yoy|qoq|cagr|run[- ]rate|annualized|"
    r"percentage change|percent change|basis points|bps|"
    r"margin\s+(?:expansion|compression|contraction|change|delta|improvement|deterioration)|"
    r"ratio\s+(?:of|between)|how much (?:more|less|higher|lower)|"
    r"(?:what|which)\s+(?:share|percentage|percent|proportion|portion|fraction)\s+of|"
    r"(?:share|percentage|percent|proportion|portion|fraction)\s+of\s+"
    r"(?!repurchases?\b|buybacks?\b|prices?\b|counts?\b|capital\b|issuances?\b|holders?\b)[a-z]|"
    r"contribution\s+of\b.+\bto|percent(?:age)?\s+contribution|"
    r"(?:revenue|sales|segment|product)\s+mix|"
    r"spread\s+between|(?:yield|credit|rate)\s+spread|"
    r"delta|"
    r"(?:change|increase|decrease|decline|drop|jump|shift|swing|variance|gap)\s+"
    r"(?:from\b.+\bto\b|between\b)|"
    r"(?:valuation|revenue|ebitda|earnings|p/e|ev/ebitda|price[- ]to[- ](?:earnings|book|sales))\s+multiple|"
    r"multiple\s+of|"
    r"(?:revenue|income|ebitda|fcf|free\s+cash\s+flow|cash\s+flow|book\s+value|sales|"
    r"assets|equity|value|dividend|impact)\s+per[- ]share|"
    r"per-share\s+(?:impact|value|revenue|cash\s+flow|fcf|contribution|delta|change|dilution)|"
    r"how\s+many\s+times|weighted\s+average|"
    r"combined\s+(?:revenue|income|assets|value)"
    r")\b|增长率|同比|环比|计算|占比|比重|份额|份額|比例|利差|息差|倍数|倍數|增幅|降幅|变化|變化|变动|變動",
    re.IGNORECASE,
)

_AGENTIC_DEEP_INSPECT_RE = re.compile(
    r"\b("
    r"excel|workbook|spreadsheet|sheet|chart|diagram|graph|figure|slide|image|"
    r"attachment|email|footnote|note\s+\d+|multi[- ]hop|path between|linked to|"
    r"connected to|relationship between|impact of .* on"
    r")\b",
    re.IGNORECASE,
)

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

# Atomic temporal/fiscal period extraction (ordered from most specific composite to standalone)
_PERIOD_TOKEN_RE = re.compile(
    r"(?:"
    # 1. Split fiscal year (single period, e.g. FY25/26, 2025/26)
    r"(?<![A-Za-z0-9_])(?P<split_fy>(?:FY\s*'?)?(?P<split_y1>20[0-3]\d|\d{2})/(?P<split_y2>\d{2}))(?![A-Za-z0-9_])"
    r"|"
    # 2. Composite Year/FY + Quarter/Half (e.g. FY26 Q4, FY2026-Q4, 2026 Q4, 2025年Q4)
    r"(?<![A-Za-z0-9_])(?:FY\s*'?(?P<fy_y1>199\d|20[0-3]\d|\d{2})|(?P<cal_y1>20[0-3]\d)年?)"
    r"\s*[-]?\s*(?P<sub1>Q[1-4]|H[12])(?![A-Za-z0-9_])"
    r"|"
    # 3. Composite Quarter/Half + Year/FY (e.g. Q4 FY26, Q4 2026, H1 2025)
    r"(?<![A-Za-z0-9_])(?P<sub2>Q[1-4]|H[12])\s*[-]?\s*"
    r"(?:FY\s*'?(?P<fy_y2>199\d|20[0-3]\d|\d{2})|(?P<cal_y2>20[0-3]\d))(?![A-Za-z0-9_])"
    r"|"
    # 4. Composite Month + Year (e.g. June 2026)
    rf"\b(?P<mon>{_MONTH_PATTERN})\.?\s+(?P<mon_y>20[0-3]\d)\b"
    r"|"
    # 5. Standalone explicit FY (supports FY199x, FY20xx, FY25, fiscal year 2025)
    r"(?<![A-Za-z0-9_])(?:FY\s*'?|fiscal\s+year\s+)(?P<only_fy>199\d|20[0-3]\d|\d{2})(?![A-Za-z0-9_])"
    r"|"
    # 6. Standalone bare 4-digit year restricted to 2000..2039 (CJK-safe, skips statute years like 1995)
    r"(?<!\d)(?P<only_cal>20[0-3]\d)(?!\d)"
    r"|"
    # 7. Standalone Quarter/Half (e.g. "Q3 and Q4 FY26" -> Q3 + 2026-Q4)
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
    """Extract canonical distinct fiscal/temporal periods referenced in ``query``.

    Composite phrases like ``FY26 Q4``, ``Q4 FY2026``, ``June 2026``, and ``FY25/26`` are
    normalized atomically into a single period to avoid false multi-period triggers.
    Bare 4-digit years without ``FY``/``fiscal`` are restricted to ``2000..2039`` so historical
    statute years (e.g. ``Banking Ordinance 1995``) do not trigger multi-period routing.
    """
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

    # Collapse redundant bare year when a sub-period of the same year is also mentioned
    # (e.g. "In 2026, what was FY26 Q4 revenue?"), unless contrasting full-year vs quarter.
    if not _FULL_YEAR_CUE_RE.search(query or ""):
        for yr in bare_years & sub_period_years:
            periods.discard(yr)

    return periods


class QueryComplexityRouter:
    """Route incoming questions to ``fast_rag``, ``agentic``, or ``global_map_reduce``."""

    def __init__(
        self,
        config: AppConfig,
        *,
        entity_registry: CompanyEntityRegistry | None = None,
        llm: BaseChatModel | None = None,
        is_mock: bool = False,
    ) -> None:
        self.config = config
        self.entity_registry = entity_registry
        self.llm = llm
        self.is_mock = is_mock

    def _count_distinct_companies(self, query: str) -> int:
        if self.entity_registry is None:
            return 0
        q_lower = query.lower()
        found: set[str] = set()
        for rule in self.entity_registry.rules:
            for alias in rule.aliases:
                if len(alias) <= 2:
                    if re.search(rf"\b{re.escape(alias)}\b", q_lower):
                        found.add(rule.canonical)
                        break
                elif alias in q_lower:
                    found.add(rule.canonical)
                    break
        return len(found)

    def _heuristic_route(self, query: str) -> RouteDecision | None:
        if (
            self.config.graph.enabled
            and self.config.graph.enable_communities
            and _GLOBAL_PATTERNS.search(query)
        ):
            return RouteDecision(
                route="global_map_reduce",
                reason="Corpus-wide thematic/macro aggregation cue detected.",
                confidence=0.92,
            )

        reasons: list[str] = []
        if _AGENTIC_COMPARE_RE.search(query):
            reasons.append("comparative/reconciliation phrasing")
        if _AGENTIC_CALC_RE.search(query):
            reasons.append("quantitative calculation/growth phrasing")
        if _AGENTIC_DEEP_INSPECT_RE.search(query):
            reasons.append("multimodal/deep-inspection or multi-hop linkage phrasing")
        if self._count_distinct_companies(query) >= 2:
            reasons.append("multiple distinct entities/companies referenced")
        if len(extract_distinct_fiscal_periods(query)) >= 2:
            reasons.append("multiple distinct fiscal/temporal periods referenced")

        if reasons:
            return RouteDecision(
                route="agentic",
                reason="Agentic reasoning selected due to " + "; ".join(reasons) + ".",
                confidence=0.9,
            )

        word_count = len(query.split())
        if word_count <= 14 and query.count("?") <= 1 and ";" not in query:
            return RouteDecision(
                route="fast_rag",
                reason="Focused single-hop factual lookup.",
                confidence=0.85,
            )

        return None

    def route(
        self,
        query: str,
        *,
        mode_override: GenerationRoute | str | None = None,
    ) -> RouteDecision:
        """Select the generation strategy for ``query``."""
        selected = mode_override or self.config.agent.routing_mode
        if selected in {"fast_rag", "agentic", "global_map_reduce"}:
            route_val: GenerationRoute = selected  # type: ignore[assignment]
            if route_val == "global_map_reduce" and not (
                self.config.graph.enabled and self.config.graph.enable_communities
            ):
                return RouteDecision(
                    route="agentic",
                    reason="Global map-reduce requested but graph communities are disabled; using agentic.",
                    confidence=1.0,
                )
            return RouteDecision(
                route=route_val,
                reason=f"Explicit routing mode '{route_val}'.",
                confidence=1.0,
            )

        heuristic = self._heuristic_route(query)
        if heuristic is not None:
            return heuristic

        if self.llm is not None and not self.is_mock:
            prompt = ChatPromptTemplate.from_messages(
                [
                    (
                        "system",
                        "Classify the financial question into one generation route:\n"
                        "- 'fast_rag': single-hop factual lookup answerable from top retrieved passages.\n"
                        "- 'agentic': multi-hop, comparative, quantitative/arithmetic, Excel/chart "
                        "inspection, or cross-document verification.\n"
                        "- 'global_map_reduce': corpus-wide thematic or macro aggregation across many docs.\n"
                        "Return structured route, concise reason, and confidence.",
                    ),
                    ("human", "{query}"),
                ]
            )
            try:
                structured = self.llm.with_structured_output(RouteDecision)
                decision = (prompt | structured).invoke({"query": query})
                if isinstance(decision, RouteDecision):
                    if decision.route == "global_map_reduce" and not (
                        self.config.graph.enabled and self.config.graph.enable_communities
                    ):
                        return RouteDecision(
                            route="agentic",
                            reason=f"{decision.reason} (graph communities disabled -> agentic)",
                            confidence=decision.confidence,
                        )
                    return decision
            except Exception as exc:
                logger.warning("LLM route classification failed; defaulting to agentic: %s", exc)

        return RouteDecision(
            route="agentic",
            reason="Multi-clause or ambiguous query routed to agentic loop.",
            confidence=0.7,
        )
