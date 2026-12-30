"""Adaptive query complexity router selecting Fast Cited RAG, Agentic RAG, or Global Map-Reduce."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate

from src.retrieval.query_analyzer import extract_distinct_fiscal_periods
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
