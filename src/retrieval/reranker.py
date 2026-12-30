"""Two-stage reranking (Azure LLM / Cross-Encoder / Lexical) with Parent & Neighbor hydration."""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from src.config import RerankerConfig
from src.indexing.bm25 import strip_citation_prefix, tokenize_for_bm25
from src.indexing.protocol import ParentStoreProtocol
from src.retrieval.calibration import PlattCalibrator, load_calibrator_for_provider
from src.schemas import DocumentMetadata, ParentChunk, RetrievalResult

logger = logging.getLogger(__name__)

_WS_RE = re.compile(r"\s+")
_BOUNDARY_REF_RE = re.compile(
    r"\b(?:continued(?:\s+on|\s+from)?|see\s+note\s+\d+|table\s+(?:below|above)|"
    r"as\s+shown\s+(?:below|above))\b",
    re.IGNORECASE,
)
_TABLE_SEP_ROW_RE = re.compile(r"^\|\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?$")

_SourceLabel = Literal[
    "dense",
    "sparse",
    "hybrid_rrf",
    "graph_local",
    "graph_global",
    "hybrid_graph_rrf",
    "reranked",
]


class _ScoredItem(BaseModel):
    index: int = Field(description="0-based index of the candidate passage")
    score: float = Field(
        ge=0.0, le=10.0, description="Relevance score 0 (irrelevant) to 10 (exact answer)"
    )


class _RerankBatchResponse(BaseModel):
    scores: list[_ScoredItem] = Field(description="Relevance score for every candidate passage")


@dataclass(slots=True)
class _ScoredCandidate:
    """Internal reranker candidate pairing raw score with provider-calibrated [0, 1] relevance."""

    score: float
    calibrated_score: float
    candidate: dict[str, Any]
    is_overflow: bool = False
    raw_score: float | None = None


def _sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid mapping cross-encoder logits to (0, 1)."""
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def _calibrate_score(
    raw_score: float,
    provider: str,
    *,
    lexical_norm: float | None = None,
    calibrator: PlattCalibrator | None = None,
) -> float:
    """Map provider-specific reranker scores onto a unified [0.0, 1.0] relevance scale."""
    if provider == "azure_llm":
        base = max(0.0, min(1.0, raw_score / 10.0))
    elif provider == "cross_encoder":
        base = _sigmoid(raw_score)
    elif provider == "lexical":
        val = lexical_norm if lexical_norm is not None else raw_score
        base = max(0.0, min(1.0, val))
    else:
        return 0.0
    if calibrator is not None and calibrator.provider in {provider, "generic"}:
        return calibrator.predict_one(base)
    return base


def _compute_lexical_signals(
    q_tokens: AbstractSet[str],
    q_lower: str,
    text: str,
) -> tuple[float, bool]:
    """Compute token overlap in [0, 1] and normalized exact-phrase containment."""
    t_tokens = set(tokenize_for_bm25(text))
    overlap = (len(q_tokens & t_tokens) / max(1, len(q_tokens))) if q_tokens else 0.0
    exact_match = bool(q_lower and q_lower in _WS_RE.sub(" ", text.lower()))
    return overlap, exact_match


def _interpolate_missing_llm_score(
    index: int,
    score_by_idx: dict[int, float],
    overlap: float,
    exact_match: bool,
) -> float:
    """Estimate a calibrated [0.0, 10.0] score when the LLM omits a candidate index."""
    left_idx = max((idx for idx in score_by_idx if idx < index), default=None)
    right_idx = min((idx for idx in score_by_idx if idx > index), default=None)

    if left_idx is not None and right_idx is not None:
        ratio = (index - left_idx) / (right_idx - left_idx)
        anchor = score_by_idx[left_idx] * (1.0 - ratio) + score_by_idx[right_idx] * ratio
    elif left_idx is not None:
        anchor = score_by_idx[left_idx]
    else:
        assert right_idx is not None
        anchor = score_by_idx[right_idx]

    lex_score_10 = min(10.0, overlap * 8.0 + (2.0 if exact_match else 0.0))
    return max(0.0, min(10.0, 0.5 * anchor + 0.5 * lex_score_10))


def _build_overflow_tail(
    scored: list[_ScoredCandidate],
    overflow: list[dict[str, Any]],
) -> list[_ScoredCandidate]:
    """Place un-reranked overflow candidates strictly below all scored items in coarse order."""
    if not overflow:
        return []
    min_scored = min((item.score for item in scored), default=0.0)
    max_overflow = max(float(c["score"]) for c in overflow)
    tail_offset = min(0.0, min_scored) - max(100.0, max_overflow + 1.0)
    return [
        _ScoredCandidate(
            score=float(c["score"]) + tail_offset,
            calibrated_score=0.0,
            candidate=c,
            is_overflow=True,
        )
        for c in overflow
    ]


def _format_rerank_passage(
    cand: dict[str, Any],
    *,
    max_chars: int,
    enrich_metadata: bool = True,
) -> str:
    """Format a candidate passage with compact structured metadata & optional contextual header."""
    raw_text = str(cand.get("child_text", ""))
    if not enrich_metadata:
        return raw_text[:max_chars]

    meta_obj = cand.get("metadata")
    meta = meta_obj if isinstance(meta_obj, DocumentMetadata) else None
    header_parts: list[str] = []
    if meta is not None:
        if meta.company:
            header_parts.append(f"Company={meta.company}")
        if meta.doc_type:
            header_parts.append(f"Type={meta.doc_type}")
        periods: list[str] = []
        if meta.fiscal_period:
            periods.append(meta.fiscal_period)
        for fp in meta.fiscal_periods:
            if fp and fp not in periods:
                periods.append(fp)
        if periods:
            header_parts.append(f"Periods={', '.join(periods[:4])}")

        loc_parts: list[str] = []
        if meta.sheet_name:
            loc_parts.append(f"Sheet {meta.sheet_name}")
        if meta.slide_num is not None:
            loc_parts.append(f"Slide {meta.slide_num}")
        if meta.page_num is not None:
            loc_parts.append(f"Page {meta.page_num}")
        if meta.section:
            loc_parts.append(meta.section[:80])
        if loc_parts:
            header_parts.append(f"Location={' / '.join(loc_parts)}")
        elif meta.title:
            header_parts.append(f"Title={meta.title[:80]}")

        if meta.has_tables:
            header_parts.append("Tables=yes")

    if cand.get("is_synopsis"):
        header_parts.append("Synopsis=yes")

    prefix_lines: list[str] = []
    if header_parts:
        prefix_lines.append(f"[Metadata: {' | '.join(header_parts)}]")

    ctx_header = cand.get("contextual_header")
    if isinstance(ctx_header, str) and ctx_header.strip():
        prefix_lines.append(f"Context: {ctx_header.strip()[:260]}")

    if not prefix_lines:
        return raw_text[:max_chars]

    prefix = "\n".join(prefix_lines)
    if len(prefix) + 1 >= max_chars:
        return prefix[:max_chars]
    remaining = max_chars - len(prefix) - 1
    return f"{prefix}\n{raw_text[:remaining]}"


def _apply_coarse_score_blend(
    scored: list[_ScoredCandidate],
    blend_weight: float,
) -> None:
    """Optionally blend calibrated reranker score with min-max normalized coarse score.

    Aligns ``item.score`` with the blended calibrated rank score (preserving the pre-blend
    score in ``item.raw_score``) so ``RetrievalResult.score`` stays strictly monotonic with rank.
    """
    if blend_weight <= 0.0 or not scored:
        return
    coarse_vals = [float(item.candidate["score"]) for item in scored]
    lo = min(coarse_vals)
    hi = max(coarse_vals)
    span = hi - lo
    for item in scored:
        c_val = float(item.candidate["score"])
        c_norm = (c_val - lo) / span if span > 1e-12 else 1.0
        blended_cal = max(
            0.0, min(1.0, (1.0 - blend_weight) * item.calibrated_score + blend_weight * c_norm)
        )
        item.raw_score = item.score
        item.calibrated_score = blended_cal
        item.score = blended_cal


def _needs_adaptive_neighbor_window(parent_chunk: ParentChunk) -> bool:
    """Detect split tables or boundary cross-references that benefit from +/-1 neighbor context."""
    extra = parent_chunk.metadata.extra
    if bool(extra.get("is_table_continuation")):
        return True

    body = strip_citation_prefix(parent_chunk.text).strip()
    if not body:
        return False

    non_empty_lines = [line.strip() for line in body.splitlines() if line.strip()]
    if non_empty_lines and non_empty_lines[0].startswith("|"):
        # Table continuation starting directly with a data row (not a fresh header + separator)
        has_header_sep = len(non_empty_lines) >= 2 and bool(
            _TABLE_SEP_ROW_RE.match(non_empty_lines[1])
        )
        if not has_header_sep:
            return True

    return bool(_BOUNDARY_REF_RE.search(body))


def _join_bounded_neighbors(
    target: ParentChunk,
    neighbors: list[ParentChunk],
    max_chars: int,
) -> str:
    """Join neighbor parents around ``target`` while strictly preserving ``target.text``."""
    if not neighbors:
        return target.text
    full = "\n\n".join(n.text for n in neighbors)
    if len(full) <= max_chars:
        return full

    target_text = target.text
    if len(target_text) >= max_chars:
        return target_text

    before = [n.text for n in neighbors if n.parent_index < target.parent_index]
    after = [n.text for n in neighbors if n.parent_index > target.parent_index]
    budget = max(0, max_chars - len(target_text) - 4)
    half = budget // 2

    parts: list[str] = []
    if before and half > 0:
        before_joined = "\n\n".join(before)
        if len(before_joined) > half:
            before_joined = "..." + before_joined[-(half - 3) :] if half > 3 else ""
        if before_joined:
            parts.append(before_joined)
    parts.append(target_text)
    if after and half > 0:
        after_joined = "\n\n".join(after)
        if len(after_joined) > half:
            after_joined = after_joined[: half - 3] + "..." if half > 3 else ""
        if after_joined:
            parts.append(after_joined)
    return "\n\n".join(parts)


def _build_azure_rerank_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are an expert financial information retrieval reranker. "
                "Score EVERY passage from 0.0 to 10.0 on how directly and completely it "
                "helps answer the user's question (10 = contains the exact answer/table/metric, "
                "7-9 = highly relevant supporting evidence, 3-6 = partially related, 0-2 = irrelevant). "
                "Inspect the [Metadata: ...] header and Context line carefully: verify company/entity "
                "alignment, exact fiscal period alignment (penalize wrong fiscal year or quarter when "
                "the query asks for a specific period), section/sheet/slide location, and metric units.",
            ),
            (
                "human",
                "Query: {query}\n\nPassages:\n{passages}",
            ),
        ]
    )


def _resolve_coarse_source_label(candidates: list[dict[str, Any]]) -> _SourceLabel:
    raw_source = str(candidates[0].get("source", "hybrid_rrf"))
    if raw_source == "dense":
        return "dense"
    if raw_source == "sparse":
        return "sparse"
    if raw_source == "graph_local":
        return "graph_local"
    if raw_source == "graph_global":
        return "graph_global"
    if raw_source == "hybrid_graph_rrf":
        return "hybrid_graph_rrf"
    return "hybrid_rrf"


class RerankerPipeline:
    """Rerank coarse candidates, enforce per-doc caps, prune distractors, and hydrate Parents."""

    def __init__(
        self,
        config: RerankerConfig,
        parent_store: ParentStoreProtocol,
        llm: BaseChatModel | None = None,
        is_mock_llm: bool = False,
        calibrator: PlattCalibrator | None = None,
    ) -> None:
        self.config = config
        self.parent_store = parent_store
        self.llm = llm
        self.is_mock_llm = is_mock_llm
        self._cross_encoder: Any = None
        self._calibrator: PlattCalibrator | None = calibrator
        if self._calibrator is None and self.config.calibration_path:
            effective_provider = (
                "lexical"
                if (self.config.provider == "azure_llm" and (self.llm is None or self.is_mock_llm))
                else self.config.provider
            )
            loaded = load_calibrator_for_provider(self.config.calibration_path, effective_provider)
            if loaded is None:
                logger.warning(
                    "Reranker calibration file '%s' missing or has no entry for provider '%s'; "
                    "using default provider calibration.",
                    self.config.calibration_path,
                    effective_provider,
                )
            else:
                self._calibrator = loaded

    def _calibrate_provider_score(
        self,
        raw_score: float,
        provider: str,
        *,
        lexical_norm: float | None = None,
    ) -> float:
        return _calibrate_score(
            raw_score,
            provider,
            lexical_norm=lexical_norm,
            calibrator=self._calibrator,
        )

    def _get_cross_encoder(self) -> Any:
        if self._cross_encoder is None:
            from sentence_transformers import CrossEncoder  # type: ignore[import-not-found]

            self._cross_encoder = CrossEncoder(self.config.model_name)
        return self._cross_encoder

    def _select_rerank_candidates(
        self, candidates: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Apply ``pre_rerank_max_chunks_per_doc`` diversity cap before slicing ``candidate_limit``."""
        cap = self.config.pre_rerank_max_chunks_per_doc
        limit = self.config.candidate_limit
        shortlist: list[dict[str, Any]] = []
        overflow: list[dict[str, Any]] = []
        doc_counts: dict[str, int] = {}

        for cand in candidates:
            did = str(cand["doc_id"])
            if len(shortlist) < limit and (cap <= 0 or doc_counts.get(did, 0) < cap):
                shortlist.append(cand)
                doc_counts[did] = doc_counts.get(did, 0) + 1
            else:
                overflow.append(cand)
        return shortlist, overflow

    def _format_candidate_text(self, cand: dict[str, Any]) -> str:
        return _format_rerank_passage(
            cand,
            max_chars=self.config.max_passage_chars,
            enrich_metadata=self.config.enrich_passage_metadata,
        )

    def _finalize_scored(
        self,
        scored: list[_ScoredCandidate],
        overflow: list[dict[str, Any]],
    ) -> list[_ScoredCandidate]:
        blend_w = self.config.coarse_score_blend_weight
        if blend_w > 0.0:
            _apply_coarse_score_blend(scored, blend_w)
            scored.sort(
                key=lambda item: (
                    item.score,
                    item.raw_score if item.raw_score is not None else item.score,
                    float(item.candidate["score"]),
                ),
                reverse=True,
            )
        else:
            scored.sort(
                key=lambda item: (item.score, float(item.candidate["score"])),
                reverse=True,
            )
        return scored + _build_overflow_tail(scored, overflow)

    def _score_cross_encoder(
        self, query: str, candidates: list[dict[str, Any]]
    ) -> tuple[list[_ScoredCandidate], str]:
        subset, overflow = self._select_rerank_candidates(candidates)
        if not subset:
            return (
                [_ScoredCandidate(float(c["score"]), 0.0, c) for c in candidates],
                "none",
            )
        model = self._get_cross_encoder()
        pairs = [(query, self._format_candidate_text(c)) for c in subset]
        scores = model.predict(pairs)
        scored = [
            _ScoredCandidate(
                score=float(s),
                calibrated_score=self._calibrate_provider_score(float(s), "cross_encoder"),
                candidate=cand,
            )
            for s, cand in zip(scores, subset, strict=True)
        ]
        return self._finalize_scored(scored, overflow), "cross_encoder"

    def _build_llm_scored_list(
        self,
        query: str,
        subset: list[dict[str, Any]],
        overflow: list[dict[str, Any]],
        candidates: list[dict[str, Any]],
        formatted_texts: list[str],
        resp: Any,
    ) -> tuple[list[_ScoredCandidate], str]:
        score_by_idx: dict[int, float] = {}
        if isinstance(resp, _RerankBatchResponse):
            for item in resp.scores:
                if 0 <= item.index < len(subset):
                    score_by_idx[item.index] = max(0.0, min(10.0, float(item.score)))

        if not score_by_idx:
            logger.warning(
                "Azure LLM reranker returned 0 valid scores for %d candidates; "
                "falling back to lexical reranker.",
                len(subset),
            )
            return self._score_lexical(query, candidates)

        missing_count = len(subset) - len(score_by_idx)
        q_tokens: frozenset[str] = frozenset()
        q_lower = ""
        if missing_count > 0:
            logger.warning(
                "Azure LLM reranker omitted %d/%d candidate indices; "
                "applying calibrated [0-10] fallback.",
                missing_count,
                len(subset),
            )
            q_tokens = frozenset(tokenize_for_bm25(query))
            q_lower = _WS_RE.sub(" ", query.lower()).strip()

        scored: list[_ScoredCandidate] = []
        for i, cand in enumerate(subset):
            if i in score_by_idx:
                raw_s = score_by_idx[i]
            else:
                overlap, exact_match = _compute_lexical_signals(
                    q_tokens, q_lower, formatted_texts[i]
                )
                raw_s = _interpolate_missing_llm_score(i, score_by_idx, overlap, exact_match)
            scored.append(
                _ScoredCandidate(
                    score=raw_s,
                    calibrated_score=self._calibrate_provider_score(raw_s, "azure_llm"),
                    candidate=cand,
                )
            )
        return self._finalize_scored(scored, overflow), "azure_llm"

    def _score_azure_llm(
        self, query: str, candidates: list[dict[str, Any]]
    ) -> tuple[list[_ScoredCandidate], str]:
        if self.llm is None or self.is_mock_llm:
            return self._score_lexical(query, candidates)

        subset, overflow = self._select_rerank_candidates(candidates)
        if not subset:
            return (
                [_ScoredCandidate(float(c["score"]), 0.0, c) for c in candidates],
                "none",
            )

        formatted_texts = [self._format_candidate_text(c) for c in subset]
        passages_txt = "\n\n".join(f"[{i}] {txt}" for i, txt in enumerate(formatted_texts))
        prompt = _build_azure_rerank_prompt()
        try:
            structured = self.llm.with_structured_output(_RerankBatchResponse)
            resp = (prompt | structured).invoke({"query": query, "passages": passages_txt})
            return self._build_llm_scored_list(
                query, subset, overflow, candidates, formatted_texts, resp
            )
        except Exception as exc:
            logger.warning("Azure LLM reranker failed; falling back to coarse order: %s", exc)
            return (
                [_ScoredCandidate(float(c["score"]), 0.0, c) for c in candidates],
                "none",
            )

    async def _ascore_azure_llm(
        self, query: str, candidates: list[dict[str, Any]]
    ) -> tuple[list[_ScoredCandidate], str]:
        """Native async Azure LLM batch reranker using ``ainvoke``."""
        if self.llm is None or self.is_mock_llm:
            return self._score_lexical(query, candidates)

        subset, overflow = self._select_rerank_candidates(candidates)
        if not subset:
            return (
                [_ScoredCandidate(float(c["score"]), 0.0, c) for c in candidates],
                "none",
            )

        formatted_texts = [self._format_candidate_text(c) for c in subset]
        passages_txt = "\n\n".join(f"[{i}] {txt}" for i, txt in enumerate(formatted_texts))
        prompt = _build_azure_rerank_prompt()
        try:
            structured = self.llm.with_structured_output(_RerankBatchResponse)
            resp = await (prompt | structured).ainvoke({"query": query, "passages": passages_txt})
            return self._build_llm_scored_list(
                query, subset, overflow, candidates, formatted_texts, resp
            )
        except Exception as exc:
            logger.warning("Async Azure LLM reranker failed; falling back to coarse order: %s", exc)
            return (
                [_ScoredCandidate(float(c["score"]), 0.0, c) for c in candidates],
                "none",
            )

    def _score_lexical(
        self, query: str, candidates: list[dict[str, Any]]
    ) -> tuple[list[_ScoredCandidate], str]:
        """Fast deterministic lexical+phrase+RRF blend used for offline testing/ablation."""
        subset, overflow = self._select_rerank_candidates(candidates)
        if not subset:
            return (
                [_ScoredCandidate(float(c["score"]), 0.0, c) for c in candidates],
                "none",
            )
        q_tokens = frozenset(tokenize_for_bm25(query))
        q_lower = _WS_RE.sub(" ", query.lower()).strip()
        scored: list[_ScoredCandidate] = []
        for cand in subset:
            text = self._format_candidate_text(cand)
            overlap, exact_match = _compute_lexical_signals(q_tokens, q_lower, text)
            coarse_score = float(cand["score"])
            exact_bonus = 0.25 if exact_match else 0.0
            blended = coarse_score * 10.0 + overlap * 0.8 + exact_bonus
            coarse_term = min(0.20, max(0.0, coarse_score) * 4.0) * (
                0.25 + 0.75 * min(1.0, overlap * 2.0)
            )
            lex_norm = coarse_term + overlap * 0.70 + (0.15 if exact_match else 0.0)
            scored.append(
                _ScoredCandidate(
                    score=blended,
                    calibrated_score=self._calibrate_provider_score(
                        blended, "lexical", lexical_norm=lex_norm
                    ),
                    candidate=cand,
                )
            )
        return self._finalize_scored(scored, overflow), "lexical"

    def _apply_relevance_cutoff(
        self,
        selected: list[_ScoredCandidate],
    ) -> list[_ScoredCandidate]:
        """Prune low-relevance hits via decoupled abstention floor + calibrated floor/elbow."""
        if not selected:
            return selected
        abstention_floor = self.config.abstention_score_floor
        abs_floor = self.config.min_relevance_score
        drop_ratio = self.config.score_drop_ratio
        min_keep = self.config.min_keep_top_k
        if abstention_floor <= 0.0 and abs_floor <= 0.0 and drop_ratio <= 0.0:
            return selected

        top1_norm = max(
            (item.calibrated_score for item in selected if not item.is_overflow), default=0.0
        )
        if abstention_floor > 0.0 and top1_norm < abstention_floor:
            return []
        if abs_floor <= 0.0 and drop_ratio <= 0.0:
            return selected

        rel_floor = (
            top1_norm * (1.0 - drop_ratio) if (drop_ratio > 0.0 and top1_norm > 0.0) else 0.0
        )

        kept: list[_ScoredCandidate] = []
        for item in selected:
            if len(kept) < min_keep:
                kept.append(item)
                continue
            if item.is_overflow:
                break
            if abs_floor > 0.0 and item.calibrated_score < abs_floor:
                continue
            if rel_floor > 0.0 and item.calibrated_score < rel_floor:
                continue
            kept.append(item)
        return kept

    def apply_serving_cutoff(
        self,
        results: list[RetrievalResult],
        *,
        top_k: int | None = None,
        abstention_score_floor: float | None = None,
        min_relevance_score: float | None = None,
        score_drop_ratio: float | None = None,
        min_keep_top_k: int | None = None,
    ) -> list[RetrievalResult]:
        """Apply production serving ``top_k`` + abstention floor + calibrated floor/elbow cutoff.

        Enables dual-cut evaluation (measuring coarse Recall@100 and serving-cut precision /
        cutoff recall loss / unanswerable rejection) without double-invoking the reranker.
        """
        final_k = top_k if top_k is not None else self.config.final_top_k
        sliced = list(results[: max(0, final_k)])
        if not sliced:
            return []

        abstention_floor = (
            self.config.abstention_score_floor
            if abstention_score_floor is None
            else abstention_score_floor
        )
        abs_floor = (
            self.config.min_relevance_score if min_relevance_score is None else min_relevance_score
        )
        drop_ratio = self.config.score_drop_ratio if score_drop_ratio is None else score_drop_ratio
        min_keep = self.config.min_keep_top_k if min_keep_top_k is None else min_keep_top_k
        if abstention_floor <= 0.0 and abs_floor <= 0.0 and drop_ratio <= 0.0:
            return sliced

        calibrated_vals = [
            float(r.stage_scores["rerank_calibrated_score"])
            for r in sliced
            if "rerank_calibrated_score" in r.stage_scores
        ]
        if not calibrated_vals:
            return sliced

        top1_norm = max(calibrated_vals, default=0.0)
        if abstention_floor > 0.0 and top1_norm < abstention_floor:
            return []
        if abs_floor <= 0.0 and drop_ratio <= 0.0:
            return sliced

        rel_floor = (
            top1_norm * (1.0 - drop_ratio) if (drop_ratio > 0.0 and top1_norm > 0.0) else 0.0
        )

        kept: list[RetrievalResult] = []
        for hit in sliced:
            if len(kept) < min_keep:
                kept.append(hit)
                continue
            cal = hit.stage_scores.get("rerank_calibrated_score")
            if cal is None:
                break
            cal_f = float(cal)
            if abs_floor > 0.0 and cal_f < abs_floor:
                continue
            if rel_floor > 0.0 and cal_f < rel_floor:
                continue
            kept.append(hit)
        return kept

    def _select_and_hydrate(
        self,
        *,
        scored: list[_ScoredCandidate],
        effective_provider: str,
        source_label: _SourceLabel,
        final_k: int,
        per_doc_cap: int,
        apply_relevance_cutoff: bool | None,
        per_doc_cap_dropped_sink: list[str] | None,
    ) -> list[RetrievalResult]:
        # Deduplicate identical parent_ids AND enforce max_chunks_per_doc grouping cap.
        selected: list[_ScoredCandidate] = []
        seen_parents: set[str] = set()
        doc_counts: dict[str, int] = {}

        for item in scored:
            cand = item.candidate
            pid = str(cand["parent_id"])
            did = str(cand["doc_id"])
            if pid and pid in seen_parents:
                continue
            if per_doc_cap > 0 and doc_counts.get(did, 0) >= per_doc_cap:
                if per_doc_cap_dropped_sink is not None and did not in per_doc_cap_dropped_sink:
                    per_doc_cap_dropped_sink.append(did)
                continue
            if pid:
                seen_parents.add(pid)
            doc_counts[did] = doc_counts.get(did, 0) + 1
            selected.append(item)
            if len(selected) >= final_k:
                break

        # Apply calibrated abstention + floor/elbow cutoff only when a reranker scored candidates.
        # Auto mode skips cutoff when final_k > candidate_limit (e.g., top_k=100 recall evals).
        has_cutoff_knobs = (
            self.config.abstention_score_floor > 0.0
            or self.config.min_relevance_score > 0.0
            or self.config.score_drop_ratio > 0.0
        )
        do_cutoff = (
            (
                effective_provider != "none"
                and has_cutoff_knobs
                and final_k <= self.config.candidate_limit
            )
            if apply_relevance_cutoff is None
            else (apply_relevance_cutoff and effective_provider != "none")
        )
        if do_cutoff:
            selected = self._apply_relevance_cutoff(selected)

        # Hydrate parent texts (+ optional fixed or adaptive +/-N neighbor window) from SQLite.
        parent_ids = [
            str(item.candidate["parent_id"]) for item in selected if item.candidate.get("parent_id")
        ]
        parent_map = self.parent_store.get_parents(parent_ids)

        results: list[RetrievalResult] = []
        for item in selected:
            cand = item.candidate
            pid = str(cand["parent_id"])
            parent_chunk = parent_map.get(pid)
            adaptive_expanded = False
            if parent_chunk is not None:
                window = self.config.neighbor_window
                if (
                    window == 0
                    and self.config.adaptive_neighbor_window
                    and _needs_adaptive_neighbor_window(parent_chunk)
                ):
                    window = 1
                    adaptive_expanded = True

                if window > 0:
                    neighbors = self.parent_store.get_neighbor_parents(
                        parent_chunk.doc_id,
                        parent_chunk.parent_index,
                        window=window,
                    )
                    if adaptive_expanded:
                        parent_text = _join_bounded_neighbors(
                            parent_chunk, neighbors, self.config.max_hydrated_chars
                        )
                    else:
                        parent_text = (
                            "\n\n".join(n.text for n in neighbors)
                            if neighbors
                            else parent_chunk.text
                        )
                else:
                    parent_text = parent_chunk.text
            else:
                parent_text = str(cand["child_text"])

            stage_scores = dict(cand.get("stage_scores", {}))
            if source_label == "reranked":
                stage_scores["rerank_score"] = round(item.score, 5)
                if item.raw_score is not None:
                    stage_scores["rerank_raw_score"] = round(item.raw_score, 5)
                if effective_provider != "none" and not item.is_overflow:
                    stage_scores["rerank_calibrated_score"] = round(item.calibrated_score, 5)
            if adaptive_expanded:
                stage_scores["adaptive_neighbor_expanded"] = 1.0
            results.append(
                RetrievalResult(
                    child_id=str(cand["child_id"]),
                    parent_id=pid,
                    doc_id=str(cand["doc_id"]),
                    child_text=str(cand["child_text"]),
                    parent_text=parent_text,
                    score=round(item.score, 6),
                    source=source_label,
                    metadata=cand["metadata"],
                    stage_scores=stage_scores,
                )
            )
        return results

    def rerank_and_hydrate(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int | None = None,
        max_chunks_per_doc: int | None = None,
        apply_rerank: bool | None = None,
        apply_relevance_cutoff: bool | None = None,
        per_doc_cap_dropped_sink: list[str] | None = None,
    ) -> tuple[list[RetrievalResult], float]:
        """Rerank coarse hits, enforce per-doc caps, prune distractors, and hydrate parent text."""
        t0 = time.perf_counter()
        final_k = top_k if top_k is not None else self.config.final_top_k
        per_doc_cap = (
            max_chunks_per_doc if max_chunks_per_doc is not None else self.config.max_chunks_per_doc
        )
        use_rerank = self.config.enabled if apply_rerank is None else apply_rerank

        if not candidates:
            return [], 0.0

        provider = self.config.provider if use_rerank else "none"
        source_label: _SourceLabel
        if provider == "cross_encoder":
            scored, effective_provider = self._score_cross_encoder(query, candidates)
            source_label = "reranked"
        elif provider == "azure_llm":
            scored, effective_provider = self._score_azure_llm(query, candidates)
            source_label = "reranked"
        elif provider == "lexical":
            scored, effective_provider = self._score_lexical(query, candidates)
            source_label = "reranked"
        else:
            scored = [_ScoredCandidate(float(c["score"]), 0.0, c) for c in candidates]
            effective_provider = "none"
            source_label = _resolve_coarse_source_label(candidates)

        results = self._select_and_hydrate(
            scored=scored,
            effective_provider=effective_provider,
            source_label=source_label,
            final_k=final_k,
            per_doc_cap=per_doc_cap,
            apply_relevance_cutoff=apply_relevance_cutoff,
            per_doc_cap_dropped_sink=per_doc_cap_dropped_sink,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return results, elapsed_ms

    async def arerank_and_hydrate(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int | None = None,
        max_chunks_per_doc: int | None = None,
        apply_rerank: bool | None = None,
        apply_relevance_cutoff: bool | None = None,
        per_doc_cap_dropped_sink: list[str] | None = None,
    ) -> tuple[list[RetrievalResult], float]:
        """Native async rerank + hydration (uses ``ainvoke`` for Azure LLM reranking)."""
        t0 = time.perf_counter()
        final_k = top_k if top_k is not None else self.config.final_top_k
        per_doc_cap = (
            max_chunks_per_doc if max_chunks_per_doc is not None else self.config.max_chunks_per_doc
        )
        use_rerank = self.config.enabled if apply_rerank is None else apply_rerank

        if not candidates:
            return [], 0.0

        provider = self.config.provider if use_rerank else "none"
        source_label: _SourceLabel
        if provider == "cross_encoder":
            scored, effective_provider = await asyncio.to_thread(
                self._score_cross_encoder, query, candidates
            )
            source_label = "reranked"
        elif provider == "azure_llm":
            scored, effective_provider = await self._ascore_azure_llm(query, candidates)
            source_label = "reranked"
        elif provider == "lexical":
            scored, effective_provider = self._score_lexical(query, candidates)
            source_label = "reranked"
        else:
            scored = [_ScoredCandidate(float(c["score"]), 0.0, c) for c in candidates]
            effective_provider = "none"
            source_label = _resolve_coarse_source_label(candidates)

        results = await asyncio.to_thread(
            self._select_and_hydrate,
            scored=scored,
            effective_provider=effective_provider,
            source_label=source_label,
            final_k=final_k,
            per_doc_cap=per_doc_cap,
            apply_relevance_cutoff=apply_relevance_cutoff,
            per_doc_cap_dropped_sink=per_doc_cap_dropped_sink,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return results, elapsed_ms
