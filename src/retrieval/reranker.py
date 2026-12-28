"""Two-stage reranking (Azure LLM / Cross-Encoder / Lexical) with Parent & Neighbor hydration."""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from src.config import RerankerConfig
from src.indexing.bm25 import tokenize_for_bm25
from src.indexing.protocol import ParentStoreProtocol
from src.schemas import RetrievalResult

logger = logging.getLogger(__name__)


class _ScoredItem(BaseModel):
    index: int = Field(description="0-based index of the candidate passage")
    score: float = Field(
        ge=0.0, le=10.0, description="Relevance score 0 (irrelevant) to 10 (exact answer)"
    )


class _RerankBatchResponse(BaseModel):
    scores: list[_ScoredItem] = Field(description="Relevance score for every candidate passage")


class RerankerPipeline:
    """Rerank coarse candidates, enforce per-doc caps, and hydrate ParentChunks (+ neighbors)."""

    def __init__(
        self,
        config: RerankerConfig,
        parent_store: ParentStoreProtocol,
        llm: BaseChatModel | None = None,
        is_mock_llm: bool = False,
    ) -> None:
        self.config = config
        self.parent_store = parent_store
        self.llm = llm
        self.is_mock_llm = is_mock_llm
        self._cross_encoder: Any = None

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

    def _score_cross_encoder(
        self, query: str, candidates: list[dict[str, Any]]
    ) -> list[tuple[float, dict[str, Any]]]:
        subset, overflow = self._select_rerank_candidates(candidates)
        if not subset:
            return [(float(c["score"]), c) for c in candidates]
        model = self._get_cross_encoder()
        pairs = [(query, str(c["child_text"])) for c in subset]
        scores = model.predict(pairs)
        scored = [(float(s), cand) for s, cand in zip(scores, subset, strict=True)]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        tail = [(float(c["score"]) - 100.0, c) for c in overflow]
        return scored + tail

    def _score_azure_llm(
        self, query: str, candidates: list[dict[str, Any]]
    ) -> list[tuple[float, dict[str, Any]]]:
        if self.llm is None or self.is_mock_llm:
            return self._score_lexical(query, candidates)

        subset, overflow = self._select_rerank_candidates(candidates)
        if not subset:
            return [(float(c["score"]), c) for c in candidates]

        passages_txt = "\n\n".join(
            f"[{i}] {str(c['child_text'])[:900]}" for i, c in enumerate(subset)
        )
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an expert financial information retrieval reranker. "
                    "Score EVERY passage from 0.0 to 10.0 on how directly and completely it "
                    "helps answer the user's question (10 = contains the exact answer/table/metric, "
                    "7-9 = highly relevant supporting evidence, 3-6 = partially related, 0-2 = irrelevant).",
                ),
                (
                    "human",
                    "Query: {query}\n\nPassages:\n{passages}",
                ),
            ]
        )
        try:
            structured = self.llm.with_structured_output(_RerankBatchResponse)
            resp = (prompt | structured).invoke({"query": query, "passages": passages_txt})
            score_by_idx: dict[int, float] = {}
            if isinstance(resp, _RerankBatchResponse):
                for item in resp.scores:
                    score_by_idx[item.index] = float(item.score)

            scored = [
                (
                    score_by_idx.get(i, float(c["score"])),
                    c,
                )
                for i, c in enumerate(subset)
            ]
            scored.sort(key=lambda pair: pair[0], reverse=True)
            # Append un-scored tail preserving RRF order below the scored set
            tail = [(float(c["score"]) - 100.0, c) for c in overflow]
            return scored + tail
        except Exception as exc:
            logger.warning("Azure LLM reranker failed; falling back to RRF order: %s", exc)
            return [(float(c["score"]), c) for c in candidates]

    def _score_lexical(
        self, query: str, candidates: list[dict[str, Any]]
    ) -> list[tuple[float, dict[str, Any]]]:
        """Fast deterministic lexical+phrase+RRF blend used for offline testing/ablation."""
        subset, overflow = self._select_rerank_candidates(candidates)
        if not subset:
            return [(float(c["score"]), c) for c in candidates]
        q_tokens = set(tokenize_for_bm25(query))
        q_lower = re.sub(r"\s+", " ", query.lower()).strip()
        scored: list[tuple[float, dict[str, Any]]] = []
        for c in subset:
            text = str(c["child_text"])
            t_tokens = set(tokenize_for_bm25(text))
            overlap = (len(q_tokens & t_tokens) / max(1, len(q_tokens))) if q_tokens else 0.0
            exact_bonus = 0.25 if q_lower and q_lower in text.lower() else 0.0
            blended = float(c["score"]) * 10.0 + overlap * 0.8 + exact_bonus
            scored.append((blended, c))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        tail = [(float(c["score"]) - 100.0, c) for c in overflow]
        return scored + tail

    def rerank_and_hydrate(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int | None = None,
        max_chunks_per_doc: int | None = None,
        apply_rerank: bool | None = None,
    ) -> tuple[list[RetrievalResult], float]:
        """Rerank coarse hits, enforce per-doc grouping, dedup ``parent_id``, hydrate parent text."""
        t0 = time.perf_counter()
        final_k = top_k if top_k is not None else self.config.final_top_k
        per_doc_cap = (
            max_chunks_per_doc if max_chunks_per_doc is not None else self.config.max_chunks_per_doc
        )
        use_rerank = self.config.enabled if apply_rerank is None else apply_rerank

        if not candidates:
            return [], 0.0

        provider = self.config.provider if use_rerank else "none"
        source_label: Literal[
            "dense",
            "sparse",
            "hybrid_rrf",
            "graph_local",
            "graph_global",
            "hybrid_graph_rrf",
            "reranked",
        ]
        if provider == "cross_encoder":
            scored = self._score_cross_encoder(query, candidates)
            source_label = "reranked"
        elif provider == "azure_llm":
            scored = self._score_azure_llm(query, candidates)
            source_label = "reranked"
        elif provider == "lexical":
            scored = self._score_lexical(query, candidates)
            source_label = "reranked"
        else:
            scored = [(float(c["score"]), c) for c in candidates]
            raw_source = str(candidates[0].get("source", "hybrid_rrf"))
            if raw_source == "dense":
                source_label = "dense"
            elif raw_source == "sparse":
                source_label = "sparse"
            elif raw_source == "graph_local":
                source_label = "graph_local"
            elif raw_source == "graph_global":
                source_label = "graph_global"
            elif raw_source == "hybrid_graph_rrf":
                source_label = "hybrid_graph_rrf"
            else:
                source_label = "hybrid_rrf"

        # Deduplicate identical parent_ids AND enforce max_chunks_per_doc grouping cap.
        selected: list[tuple[float, dict[str, Any]]] = []
        seen_parents: set[str] = set()
        doc_counts: dict[str, int] = {}

        for s, cand in scored:
            pid = str(cand["parent_id"])
            did = str(cand["doc_id"])
            if pid and pid in seen_parents:
                continue
            if per_doc_cap > 0 and doc_counts.get(did, 0) >= per_doc_cap:
                continue
            if pid:
                seen_parents.add(pid)
            doc_counts[did] = doc_counts.get(did, 0) + 1
            selected.append((s, cand))
            if len(selected) >= final_k:
                break

        # Hydrate parent texts (+ optional +/-N neighbor window) from SQLite KV store.
        parent_ids = [str(c["parent_id"]) for _, c in selected if c.get("parent_id")]
        parent_map = self.parent_store.get_parents(parent_ids)

        results: list[RetrievalResult] = []
        for s, cand in selected:
            pid = str(cand["parent_id"])
            parent_chunk = parent_map.get(pid)
            if parent_chunk is not None:
                if self.config.neighbor_window > 0:
                    neighbors = self.parent_store.get_neighbor_parents(
                        parent_chunk.doc_id,
                        parent_chunk.parent_index,
                        window=self.config.neighbor_window,
                    )
                    parent_text = (
                        "\n\n".join(n.text for n in neighbors) if neighbors else parent_chunk.text
                    )
                else:
                    parent_text = parent_chunk.text
            else:
                parent_text = str(cand["child_text"])

            stage_scores = dict(cand.get("stage_scores", {}))
            if source_label == "reranked":
                stage_scores["rerank_score"] = round(s, 5)
            results.append(
                RetrievalResult(
                    child_id=str(cand["child_id"]),
                    parent_id=pid,
                    doc_id=str(cand["doc_id"]),
                    child_text=str(cand["child_text"]),
                    parent_text=parent_text,
                    score=round(s, 6),
                    source=source_label,
                    metadata=cand["metadata"],
                    stage_scores=stage_scores,
                )
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return results, elapsed_ms
