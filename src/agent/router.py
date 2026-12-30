"""Adaptive query complexity router selecting Fast Cited RAG, Agentic RAG, or Global Map-Reduce."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from numpy.typing import NDArray
from pydantic import BaseModel, Field, model_validator

from src.retrieval.query_analyzer import extract_distinct_fiscal_periods
from src.schemas import GenerationRoute, RouteDecision

if TYPE_CHECKING:
    from src.config import AppConfig
    from src.indexing.entity_registry import CompanyEntityRegistry

logger = logging.getLogger(__name__)

ROUTE_CLASSES: tuple[GenerationRoute, GenerationRoute, GenerationRoute] = (
    "fast_rag",
    "agentic",
    "global_map_reduce",
)
ROUTE_FEATURE_NAMES: tuple[str, ...] = (
    "has_global",
    "has_compare",
    "has_calc",
    "has_active_tool",
    "has_multi_hop",
    "multi_company",
    "multi_period",
    "multi_clause_or_q",
    "long_query_excess",
)

# Default calibrated (3, 9) weight matrix & (3,) bias vector for
# classes=("fast_rag", "agentic", "global_map_reduce").
_DEFAULT_WEIGHTS: tuple[tuple[float, ...], ...] = (
    # glob   comp   calc   tool   mhop   mcomp  mper   mcl    long
    (-2.20, -1.60, -1.60, -1.50, -1.50, -1.60, -1.60, -0.95, -1.20),  # fast_rag
    (0.50, 2.10, 2.10, 1.90, 1.90, 2.10, 2.10, 1.30, 1.50),  # agentic
    (5.50, -0.30, -0.30, -0.20, -0.20, -0.30, -0.30, -0.10, 0.20),  # global_map_reduce
)
_DEFAULT_BIAS: tuple[float, float, float] = (1.45, -0.45, -2.50)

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
    r"compar(?:e|ed|ing|ison)|versus|vs\.?|difference between|relative to|reconcile|"
    r"outperform|rank|contrast|benchmark against"
    r")\b|对比|比较|差异",
    re.IGNORECASE,
)

_AGENTIC_CALC_RE = re.compile(
    r"\b("
    r"calculate|"
    r"(?<!\bai\s)(?<!\bcloud\s)(?<!\binfrastructure\s)(?<!\baccelerator\s)(?<!\bgpu\s)compute"
    r"(?!\s+(?:revenue|revenues|capacity|infrastructure|cloud|services|segment|pricing|demand|"
    r"platform|cluster|units|spend|costs?)\b)|"
    r"growth\s*%|yoy|qoq|cagr|run[- ]rate|annualized|"
    r"percentage change|percent change|basis points|bps|"
    r"margin\s+(?:expansion|compression|contraction|change|delta|improvement|deterioration)|"
    r"ratio\s+(?:of|between)|how much (?:more|less|higher|lower)|"
    r"how\s+much\b.+\b(?:through|via|from|across)\b.+\band\b|"
    r"(?:what|which)\s+(?:share|percentage|percent|proportion|portion|fraction)\s+of|"
    r"(?:share|percentage|percent|proportion|portion|fraction)\s+of\s+"
    r"(?!repurchases?\b|buybacks?\b|prices?\b|counts?\b|capital\b|issuances?\b|holders?\b)[a-z]|"
    r"contribution\s+of\b.+\bto|percent(?:age)?\s+contribution|"
    r"(?:revenue|sales|segment|product)\s+mix|"
    r"spread\s+between|(?:yield|credit|rate)\s+spread|"
    r"delta|"
    r"(?:change|increase|decrease|decline|drop|jump|shift|swing|variance|gap|trend|progression)\s+"
    r"(?:from\b.+\bto\b|between\b|across\b)|"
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

# Active analytical / multimodal tool inspection cues (deliberately excludes passive source
# mentions like "in the treasury email", "slide 2", "according to the note", "balance sheet").
_AGENTIC_ACTIVE_TOOL_RE = re.compile(
    r"\b("
    r"excel|spreadsheet|"
    r"(?:inspect|query|extract|analyze|read|pull|check)\s+(?:the\s+)?(?:excel\s+)?"
    r"(?:sheet|workbook|spreadsheet|image|chart|figure|diagram)|"
    r"(?:form\s+)?10-k\s+(?:workbook|consolidated\s+(?:income|balance|statements?)|"
    r"balance\s+sheet|income\s+statement|cash\s+flows?)|"
    r"(?:form\s+)?10-k\b(?=.*?\b(?:workbook|consolidated|statements?|sheet)\b)|"
    r"(?:net\s+revenue|net\s+sales|operating\s+(?:income|expenses?)|research\s+and\s+development|"
    r"balance\s+sheet|earnings\s+statements?).+?\b(?:form\s+)?10-k\b|"
    r"diagram|flowchart|stack\s+diagram|"
    r"what\s+(?:does|trend\s+is\s+illustrated\s+in)\s+the\s+.+?(?:chart|diagram|table\s+diagram)|"
    r"chart\s+(?:progression|trend|analysis|breakdown)"
    r")\b",
    re.IGNORECASE,
)

# Explicit multi-hop, causal, or cross-reference graph linkage cues.
_AGENTIC_MULTI_HOP_RE = re.compile(
    r"\b("
    r"multi[- ]hop|path\s+between|linked\s+to|connected\s+to|relationship\s+between|"
    r"impact\s+of\b.+\bon\b|trace\s+across|"
    r"how\s+(?:did|does|do|would)\b.+\b(?:support|affect|impact|drive|influence|inform|justify)\b"
    r")\b",
    re.IGNORECASE,
)
_ACROSS_SYSTEMS_RE = re.compile(r"\bacross\s+[A-Z][A-Z0-9-]{1,}\s+and\s+[A-Z][A-Z0-9-]{1,}\b")
_NUMBERED_REF_RE = re.compile(
    r"\b(?:note|footnote|table|annex|exhibit|schedule)\s+(?:\d+(?:\.\d+)*|[ivxlcdm]+)\b",
    re.IGNORECASE,
)
_MULTI_CLAUSE_RE = re.compile(
    r"(?:,\s*and\s+(?:what|how|which|why|explain|describe|compare|calculate|compute|list|summarize)\b|"
    r"\band\s+(?:explain\s+how|summarize\s+how|assess\s+how)\b)",
    re.IGNORECASE,
)
_MONTH_RANGE_RE = re.compile(
    r"\bfrom\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+"
    r"to\s+(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b",
    re.IGNORECASE,
)

_FEATURE_REASON_LABELS: tuple[tuple[int, str], ...] = (
    (1, "comparative/reconciliation phrasing"),
    (2, "quantitative calculation/growth phrasing"),
    (3, "active workbook/chart/diagram inspection cue"),
    (4, "multi-hop or cross-reference linkage cue"),
    (5, "multiple distinct entities/companies referenced"),
    (6, "multiple distinct fiscal/temporal periods referenced"),
    (7, "multi-clause or compound question structure"),
    (8, "extended query complexity"),
)


class RouterWeights(BaseModel):
    """Auditable linear softmax weight matrix and bias for the complexity router."""

    classes: tuple[GenerationRoute, GenerationRoute, GenerationRoute] = ROUTE_CLASSES
    feature_names: tuple[str, ...] = ROUTE_FEATURE_NAMES
    weights: list[list[float]] = Field(
        default_factory=lambda: [list(row) for row in _DEFAULT_WEIGHTS]
    )
    bias: list[float] = Field(default_factory=lambda: list(_DEFAULT_BIAS))

    @model_validator(mode="after")
    def _validate_shapes(self) -> RouterWeights:
        n_classes = len(self.classes)
        n_features = len(self.feature_names)
        if len(self.bias) != n_classes:
            msg = f"Expected bias length {n_classes}, got {len(self.bias)}"
            raise ValueError(msg)
        if len(self.weights) != n_classes or any(len(row) != n_features for row in self.weights):
            msg = f"Expected weights shape ({n_classes}, {n_features})"
            raise ValueError(msg)
        return self

    def as_arrays(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(weights, bias)`` as float64 NumPy arrays of shapes ``(3, F)`` and ``(3,)``."""
        return (
            np.asarray(self.weights, dtype=np.float64),
            np.asarray(self.bias, dtype=np.float64),
        )


def _count_distinct_companies(
    query: str,
    entity_registry: CompanyEntityRegistry | None,
) -> int:
    """Count distinct canonical companies via greedy longest non-overlapping alias matches."""
    if entity_registry is None or not query:
        return 0
    q_lower = query.lower()
    candidates: list[tuple[int, str, str]] = []
    for rule in entity_registry.rules:
        for alias in rule.aliases:
            if alias:
                candidates.append((len(alias), alias, rule.canonical))
    candidates.sort(key=lambda item: item[0], reverse=True)

    occupied: list[tuple[int, int]] = []
    found: set[str] = set()
    for _alias_len, alias, canonical in candidates:
        if canonical in found:
            continue
        spans: list[tuple[int, int]] = []
        if alias.isascii():
            for match in re.finditer(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", q_lower):
                spans.append((match.start(), match.end()))
        else:
            idx = q_lower.find(alias)
            if idx != -1:
                spans.append((idx, idx + len(alias)))
        for start, end in spans:
            if any(not (end <= occ_start or start >= occ_end) for occ_start, occ_end in occupied):
                continue
            occupied.append((start, end))
            found.add(canonical)
            break
    return len(found)


def extract_route_features(
    query: str,
    entity_registry: CompanyEntityRegistry | None = None,
) -> NDArray[np.float64]:
    """Extract deterministic 9-dim float64 feature vector for calibrated complexity routing.

    Feature order matches ``ROUTE_FEATURE_NAMES``:
    ``[has_global, has_compare, has_calc, has_active_tool, has_multi_hop,
    multi_company, multi_period, multi_clause_or_q, long_query_excess]``.
    """
    text = query or ""
    has_global = 1.0 if _GLOBAL_PATTERNS.search(text) else 0.0
    has_compare = 1.0 if _AGENTIC_COMPARE_RE.search(text) else 0.0
    has_calc = 1.0 if _AGENTIC_CALC_RE.search(text) else 0.0
    has_active_tool = 1.0 if _AGENTIC_ACTIVE_TOOL_RE.search(text) else 0.0

    numbered_refs = {m.group(0).lower() for m in _NUMBERED_REF_RE.finditer(text)}
    has_multi_hop = (
        1.0
        if (
            _AGENTIC_MULTI_HOP_RE.search(text)
            or _ACROSS_SYSTEMS_RE.search(text)
            or len(numbered_refs) >= 2
        )
        else 0.0
    )
    multi_company = 1.0 if _count_distinct_companies(text, entity_registry) >= 2 else 0.0
    periods = extract_distinct_fiscal_periods(text)
    multi_period = 1.0 if (len(periods) >= 2 or _MONTH_RANGE_RE.search(text)) else 0.0
    multi_clause_or_q = (
        1.0 if (text.count("?") >= 2 or ";" in text or _MULTI_CLAUSE_RE.search(text)) else 0.0
    )
    word_count = len(text.split())
    long_query_excess = max(0.0, (word_count - 18) / 20.0)

    return np.array(
        [
            has_global,
            has_compare,
            has_calc,
            has_active_tool,
            has_multi_hop,
            multi_company,
            multi_period,
            multi_clause_or_q,
            long_query_excess,
        ],
        dtype=np.float64,
    )


def _stable_softmax(logits: NDArray[np.float64]) -> NDArray[np.float64]:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def fit_router_weights(
    labeled_queries: Sequence[tuple[str, GenerationRoute]],
    *,
    entity_registry: CompanyEntityRegistry | None = None,
    l2: float = 0.5,
    lr: float = 0.25,
    max_iter: int = 300,
) -> RouterWeights:
    """Fit L2-regularized multinomial logistic regression weights deterministically in NumPy."""
    if not labeled_queries:
        msg = "labeled_queries must be non-empty"
        raise ValueError(msg)
    if l2 < 0.0 or lr <= 0.0 or max_iter <= 0:
        msg = "Expected l2 >= 0.0, lr > 0.0, and max_iter > 0"
        raise ValueError(msg)

    class_to_idx: dict[GenerationRoute, int] = {cls: i for i, cls in enumerate(ROUTE_CLASSES)}
    n_samples = len(labeled_queries)
    n_features = len(ROUTE_FEATURE_NAMES)
    n_classes = len(ROUTE_CLASSES)

    x_mat = np.zeros((n_samples, n_features), dtype=np.float64)
    y_one_hot = np.zeros((n_samples, n_classes), dtype=np.float64)
    for idx, (query, label) in enumerate(labeled_queries):
        if label not in class_to_idx:
            msg = f"Unknown route label: {label!r}"
            raise ValueError(msg)
        x_mat[idx] = extract_route_features(query, entity_registry=entity_registry)
        y_one_hot[idx, class_to_idx[label]] = 1.0

    w = np.zeros((n_classes, n_features), dtype=np.float64)
    b = np.zeros((n_classes,), dtype=np.float64)
    inv_n = 1.0 / float(n_samples)

    for _ in range(max_iter):
        logits = x_mat @ w.T + b
        probs = _stable_softmax(logits)
        diff = probs - y_one_hot  # (N, C)
        grad_w = (diff.T @ x_mat + l2 * w) * inv_n
        grad_b = np.sum(diff, axis=0) * inv_n
        w -= lr * grad_w
        b -= lr * grad_b
        if float(np.max(np.abs(grad_w))) < 1e-7 and float(np.max(np.abs(grad_b))) < 1e-7:
            break

    return RouterWeights(
        weights=[[round(float(v), 6) for v in row] for row in w],
        bias=[round(float(v), 6) for v in b],
    )


class QueryComplexityRouter:
    """Calibrated softmax linear router selecting ``fast_rag``, ``agentic``, or ``global_map_reduce``."""

    def __init__(
        self,
        config: AppConfig,
        *,
        entity_registry: CompanyEntityRegistry | None = None,
        llm: BaseChatModel | None = None,
        is_mock: bool = False,
        weights: RouterWeights | None = None,
    ) -> None:
        self.config = config
        self.entity_registry = entity_registry
        self.llm = llm
        self.is_mock = is_mock
        self.weights = weights or RouterWeights()
        self._w_mat, self._b_vec = self.weights.as_arrays()

    def _count_distinct_companies(self, query: str) -> int:
        return _count_distinct_companies(query, self.entity_registry)

    @property
    def _global_enabled(self) -> bool:
        return bool(self.config.graph.enabled and self.config.graph.enable_communities)

    def _score_route_probabilities(
        self,
        features: NDArray[np.float64],
    ) -> dict[GenerationRoute, float]:
        """Compute calibrated class probabilities summing to 1.0 (masking global if disabled)."""
        logits = self._w_mat @ features + self._b_vec
        if self._global_enabled:
            probs = _stable_softmax(logits)
            return {
                "fast_rag": float(probs[0]),
                "agentic": float(probs[1]),
                "global_map_reduce": float(probs[2]),
            }
        active_probs = _stable_softmax(logits[:2])
        return {
            "fast_rag": float(active_probs[0]),
            "agentic": float(active_probs[1]),
            "global_map_reduce": 0.0,
        }

    @staticmethod
    def _format_probabilities(probs: dict[GenerationRoute, float]) -> dict[str, float]:
        rounded: dict[str, float] = {str(cls): round(probs[cls], 4) for cls in ROUTE_CLASSES}
        # Adjust the largest positive entry by at most +-0.0002 so rounded probabilities sum to 1.0.
        total = sum(rounded.values())
        residual = round(1.0 - total, 4)
        if residual != 0.0:
            top_cls = max(rounded, key=lambda c: rounded[c])
            rounded[top_cls] = round(max(0.0, min(1.0, rounded[top_cls] + residual)), 4)
        return rounded

    def _build_reason(
        self,
        chosen_route: GenerationRoute,
        features: NDArray[np.float64],
        probs: dict[GenerationRoute, float],
    ) -> str:
        if chosen_route == "global_map_reduce":
            return (
                "Corpus-wide thematic/macro aggregation cue detected "
                f"(P(global_map_reduce)={probs['global_map_reduce']:.2f})."
            )
        if chosen_route == "agentic":
            reasons = [label for idx, label in _FEATURE_REASON_LABELS if float(features[idx]) > 0.0]
            if float(features[0]) > 0.0 and not self._global_enabled:
                reasons.insert(0, "corpus-wide query with graph communities disabled")
            if reasons:
                return (
                    f"Agentic reasoning selected (P(agentic)={probs['agentic']:.2f}) due to "
                    + "; ".join(reasons)
                    + "."
                )
            return (
                f"Agentic reasoning selected (P(agentic)={probs['agentic']:.2f} >= "
                f"threshold {self.config.agent.router_agentic_threshold:.2f})."
            )
        return f"Focused single-hop factual lookup (P(fast_rag)={probs['fast_rag']:.2f})."

    def route(
        self,
        query: str,
        *,
        mode_override: GenerationRoute | str | None = None,
    ) -> RouteDecision:
        """Select the generation strategy for ``query`` using calibrated probabilities."""
        selected = mode_override or self.config.agent.routing_mode
        if selected in {"fast_rag", "agentic", "global_map_reduce"}:
            route_val: GenerationRoute = selected  # type: ignore[assignment]
            if route_val == "global_map_reduce" and not self._global_enabled:
                return RouteDecision(
                    route="agentic",
                    reason=(
                        "Global map-reduce requested but graph communities are disabled; "
                        "using agentic."
                    ),
                    confidence=1.0,
                    probabilities={
                        "fast_rag": 0.0,
                        "agentic": 1.0,
                        "global_map_reduce": 0.0,
                    },
                )
            return RouteDecision(
                route=route_val,
                reason=f"Explicit routing mode '{route_val}'.",
                confidence=1.0,
                probabilities={cls: (1.0 if cls == route_val else 0.0) for cls in ROUTE_CLASSES},
            )

        features = extract_route_features(query, entity_registry=self.entity_registry)
        probs = self._score_route_probabilities(features)
        rounded_probs = self._format_probabilities(probs)

        if (
            self._global_enabled
            and probs["global_map_reduce"] >= 0.50
            and probs["global_map_reduce"] >= probs["fast_rag"]
            and probs["global_map_reduce"] >= probs["agentic"]
        ):
            chosen_route: GenerationRoute = "global_map_reduce"
        elif probs["agentic"] >= self.config.agent.router_agentic_threshold:
            chosen_route = "agentic"
        else:
            chosen_route = "fast_rag"

        active_classes: tuple[GenerationRoute, ...] = (
            ROUTE_CLASSES if self._global_enabled else ("fast_rag", "agentic")
        )
        sorted_probs = sorted((probs[cls] for cls in active_classes), reverse=True)
        margin = sorted_probs[0] - sorted_probs[1]

        if (
            self.llm is not None
            and not self.is_mock
            and margin < self.config.agent.router_llm_uncertainty_margin
        ):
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
                    if decision.route == "global_map_reduce" and not self._global_enabled:
                        return RouteDecision(
                            route="agentic",
                            reason=f"{decision.reason} (graph communities disabled -> agentic)",
                            confidence=decision.confidence,
                            probabilities=rounded_probs,
                        )
                    if not decision.probabilities:
                        return decision.model_copy(update={"probabilities": rounded_probs})
                    return decision
            except Exception as exc:
                logger.warning(
                    "LLM route tie-breaker failed; falling back to calibrated linear route: %s",
                    exc,
                )

        return RouteDecision(
            route=chosen_route,
            reason=self._build_reason(chosen_route, features, probs),
            confidence=rounded_probs[chosen_route],
            probabilities=rounded_probs,
        )
