"""Hybrid Dense + Sparse (BM25) + GraphRAG retrieval with single-stage normalized fusion."""

from __future__ import annotations

import asyncio
import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

from src.embedding.embedder import CachedBatchEmbedder
from src.indexing.protocol import HybridVectorStore
from src.retrieval.query_optimizer import normalize_query_key
from src.schemas import RetrievalFilter, SearchTrace

FusionMode = Literal["rrf", "dbsf"]


def _dbsf_normalize_scores(scores: list[float]) -> list[float]:
    """Normalize raw scores into ``[0.0, 1.0]`` via 3-sigma Distribution-Based Score Fusion."""
    n = len(scores)
    if n == 0:
        return []
    if n == 1:
        return [0.5]
    mean = sum(scores) / n
    variance = sum((s - mean) ** 2 for s in scores) / (n - 1)
    if variance <= 1e-12:
        return [0.5] * n
    std = math.sqrt(variance)
    low = mean - 3.0 * std
    span = 6.0 * std
    return [min(1.0, max(0.0, (s - low) / span)) for s in scores]


def _native_rrf_scale_factor(
    rrf_k: int,
    dense_weight: float,
    sparse_weight: float,
) -> float:
    """Align Qdrant native ``RrfQuery`` ceiling to standard client-side weighted RRF ceiling.

    Qdrant computes ``1 / ((pos + 1) / w + k - 1) = w / (rank + w * (k - 1))`` whereas standard
    weighted RRF computes ``w / (k + rank)``. Scaling native scores by the exact rank-1 ceiling
    ratio preserves full dense+sparse consensus margin while matching ``graph_weight / (k + r)``.
    """
    standard_ceil = (max(0.0, dense_weight) + max(0.0, sparse_weight)) / (rrf_k + 1.0)
    native_ceil = 0.0
    if dense_weight > 0.0:
        native_ceil += dense_weight / (1.0 + dense_weight * (rrf_k - 1.0))
    if sparse_weight > 0.0:
        native_ceil += sparse_weight / (1.0 + sparse_weight * (rrf_k - 1.0))
    if standard_ceil <= 0.0 or native_ceil <= 0.0:
        return 1.0
    return standard_ceil / native_ceil


def reciprocal_rank_fusion(
    ranked_lists: list[tuple[str, list[dict[str, Any]]]],
    rrf_k: int = 60,
    top_n: int = 100,
    weights: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Merge ranked hit lists using optional weighted Reciprocal Rank Fusion.

    .. math::
        \\text{RRF}(d) = \\sum_{r} \\frac{w_r}{k + \\text{rank}_r(d)}
    """
    if weights is not None and len(weights) != len(ranked_lists):
        raise ValueError(
            f"weights length ({len(weights)}) must match ranked_lists length ({len(ranked_lists)})"
        )

    scores: dict[str, float] = {}
    items: dict[str, dict[str, Any]] = {}
    stage_scores: dict[str, dict[str, float]] = {}

    for idx, (source_name, hits) in enumerate(ranked_lists):
        weight = float(weights[idx]) if weights is not None else 1.0
        for rank, hit in enumerate(hits, start=1):
            cid = str(hit["child_id"])
            rrf_contrib = weight / (rrf_k + rank)
            scores[cid] = scores.get(cid, 0.0) + rrf_contrib
            stage_scores.setdefault(cid, {})[f"{source_name}_score"] = float(hit["score"])
            stage_scores[cid][f"{source_name}_rank"] = float(rank)
            if cid not in items:
                items[cid] = dict(hit)

    ordered_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_n]
    merged: list[dict[str, Any]] = []
    for cid in ordered_ids:
        entry = dict(items[cid])
        entry["score"] = round(scores[cid], 6)
        entry["source"] = "hybrid_rrf"
        entry["fusion_source"] = "client_rrf"
        entry["stage_scores"] = {**stage_scores[cid], "rrf_score": round(scores[cid], 6)}
        merged.append(entry)
    return merged


def distribution_based_score_fusion(
    ranked_lists: list[tuple[str, list[dict[str, Any]]]],
    top_n: int = 100,
    weights: list[float] | None = None,
) -> list[dict[str, Any]]:
    """Merge ranked hit lists using weighted 3-sigma Distribution-Based Score Fusion (DBSF)."""
    if weights is not None and len(weights) != len(ranked_lists):
        raise ValueError(
            f"weights length ({len(weights)}) must match ranked_lists length ({len(ranked_lists)})"
        )

    scores: dict[str, float] = {}
    items: dict[str, dict[str, Any]] = {}
    stage_scores: dict[str, dict[str, float]] = {}

    for idx, (source_name, hits) in enumerate(ranked_lists):
        if not hits:
            continue
        weight = float(weights[idx]) if weights is not None else 1.0
        norm_scores = _dbsf_normalize_scores([float(h["score"]) for h in hits])
        for rank, (hit, norm_s) in enumerate(zip(hits, norm_scores, strict=True), start=1):
            cid = str(hit["child_id"])
            scores[cid] = scores.get(cid, 0.0) + weight * norm_s
            stage_scores.setdefault(cid, {})[f"{source_name}_score"] = float(hit["score"])
            stage_scores[cid][f"{source_name}_rank"] = float(rank)
            if cid not in items:
                items[cid] = dict(hit)

    ordered_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_n]
    merged: list[dict[str, Any]] = []
    for cid in ordered_ids:
        entry = dict(items[cid])
        entry["score"] = round(scores[cid], 6)
        entry["source"] = "hybrid_rrf"
        entry["fusion_source"] = "client_dbsf"
        entry["stage_scores"] = {**stage_scores[cid], "dbsf_score": round(scores[cid], 6)}
        merged.append(entry)
    return merged


def _extract_hybrid_base_scores(
    hybrid_candidates: list[dict[str, Any]],
    *,
    rrf_k: int,
    dense_weight: float,
    sparse_weight: float,
    fusion_mode: FusionMode,
) -> list[float]:
    """Compute scale-aligned dense+sparse base scores without re-compressing ranks."""
    if not hybrid_candidates:
        return []

    raw_scores = [float(h.get("score", 0.0)) for h in hybrid_candidates]
    dbsf_fallback_norms = _dbsf_normalize_scores(raw_scores) if fusion_mode == "dbsf" else []
    native_rrf_alpha = _native_rrf_scale_factor(rrf_k, dense_weight, sparse_weight)
    avg_channel_weight = (dense_weight + sparse_weight) / 2.0

    base_scores: list[float] = []
    for h_rank, h in enumerate(hybrid_candidates, start=1):
        ss = h.get("stage_scores", {})
        fsrc = str(h.get("fusion_source", ""))

        if fusion_mode == "dbsf":
            if fsrc == "dense_fallback":
                base = dense_weight * dbsf_fallback_norms[h_rank - 1]
            elif "dbsf_score" in ss:
                base = float(ss["dbsf_score"])
            elif fsrc == "native_dbsf" or "native_hybrid_score" in ss:
                raw_native = float(ss.get("native_hybrid_score", h.get("score", 0.0)))
                base = raw_native * avg_channel_weight
            else:
                base = dbsf_fallback_norms[h_rank - 1] * avg_channel_weight
        else:
            if fsrc == "dense_fallback":
                base = dense_weight / (rrf_k + h_rank)
            elif "dense_rank" in ss or "sparse_rank" in ss:
                base = 0.0
                if "dense_rank" in ss:
                    base += dense_weight / (rrf_k + float(ss["dense_rank"]))
                if "sparse_rank" in ss:
                    base += sparse_weight / (rrf_k + float(ss["sparse_rank"]))
            elif "rrf_score" in ss:
                base = float(ss["rrf_score"])
            elif fsrc == "native_rrf" or "native_hybrid_score" in ss:
                raw_native = float(ss.get("native_hybrid_score", h.get("score", 0.0)))
                base = native_rrf_alpha * raw_native
            else:
                base = avg_channel_weight / (rrf_k + h_rank)

        base_scores.append(base)
    return base_scores


def fuse_hybrid_and_graph(
    hybrid_candidates: list[dict[str, Any]],
    graph_candidates: list[dict[str, Any]],
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    graph_weight: float = 0.6,
    fusion_mode: FusionMode = "rrf",
    top_n: int = 100,
) -> list[dict[str, Any]]:
    """Single-stage parent-aware 3-way fusion across dense, sparse, and GraphRAG channels.

    - Preserves dense+sparse consensus scores (either exact ``dense_rank``/``sparse_rank`` RRF,
      scale-aligned Qdrant native RRF, or 3-sigma DBSF) rather than collapsing hybrid ranks into
      a second RRF pass.
    - Guards empty-sparse ``dense_fallback`` hits so raw cosine scores never drown out graph RRF.
    - Boosts only the single highest-scoring child per graph-matched ``parent_id`` so sibling
      children of one parent cannot crowd out other parents in downstream reranker shortlists.
    - Admits graph-only bridge parents cleanly into the fused pool.
    """
    if not graph_candidates:
        return hybrid_candidates[:top_n]

    score_key = "dbsf_score" if fusion_mode == "dbsf" else "rrf_score"
    if fusion_mode == "dbsf":
        g_norms = _dbsf_normalize_scores([float(g.get("score", 0.0)) for g in graph_candidates])
        graph_contribs = [graph_weight * z for z in g_norms]
    else:
        graph_contribs = [
            graph_weight / (rrf_k + rank) for rank in range(1, len(graph_candidates) + 1)
        ]

    if not hybrid_candidates:
        only_graph: list[dict[str, Any]] = []
        for g_rank, (g, g_contrib) in enumerate(
            zip(graph_candidates[:top_n], graph_contribs[:top_n], strict=True), start=1
        ):
            rounded = round(g_contrib, 6)
            only_graph.append(
                {
                    **g,
                    "score": rounded,
                    "source": "hybrid_graph_rrf",
                    "stage_scores": {
                        **dict(g.get("stage_scores", {})),
                        "graph_rank": float(g_rank),
                        "graph_score": float(g.get("score", 0.0)),
                        "graph_contrib": rounded,
                        score_key: rounded,
                        "fused_score": rounded,
                    },
                }
            )
        return only_graph

    base_scores = _extract_hybrid_base_scores(
        hybrid_candidates,
        rrf_k=rrf_k,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        fusion_mode=fusion_mode,
    )

    # Map parent_id -> (best 1-based graph rank, graph hit, graph contribution)
    graph_by_parent: dict[str, tuple[int, dict[str, Any], float]] = {}
    for g_rank, (g, g_contrib) in enumerate(
        zip(graph_candidates, graph_contribs, strict=True), start=1
    ):
        pid = str(g.get("parent_id", ""))
        if pid and pid not in graph_by_parent:
            graph_by_parent[pid] = (g_rank, g, g_contrib)

    # Pre-compute single highest-scoring child index per parent_id for parent-level graph boost
    best_child_idx_by_parent: dict[str, int] = {}
    for idx, (h, base) in enumerate(zip(hybrid_candidates, base_scores, strict=True)):
        pid = str(h.get("parent_id", ""))
        if not pid:
            continue
        prev_idx = best_child_idx_by_parent.get(pid)
        if prev_idx is None or base > base_scores[prev_idx]:
            best_child_idx_by_parent[pid] = idx

    fused: list[dict[str, Any]] = []
    seen_graph_parents: set[str] = set()

    for idx, (h, base) in enumerate(zip(hybrid_candidates, base_scores, strict=True)):
        pid = str(h.get("parent_id", ""))
        score = base
        stage_scores = {
            **dict(h.get("stage_scores", {})),
            "hybrid_base_score": round(base, 6),
        }
        if pid and pid in graph_by_parent and best_child_idx_by_parent.get(pid) == idx:
            g_rank, g_hit, g_contrib = graph_by_parent[pid]
            seen_graph_parents.add(pid)
            score += g_contrib
            stage_scores["graph_rank"] = float(g_rank)
            stage_scores["graph_score"] = float(g_hit.get("score", 0.0))
            stage_scores["graph_contrib"] = round(g_contrib, 6)

        rounded_score = round(score, 6)
        stage_scores[score_key] = rounded_score
        stage_scores["fused_score"] = rounded_score
        fused.append(
            {
                **h,
                "score": rounded_score,
                "source": "hybrid_graph_rrf",
                "stage_scores": stage_scores,
            }
        )

    for g_rank, (g, g_contrib) in enumerate(
        zip(graph_candidates, graph_contribs, strict=True), start=1
    ):
        pid = str(g.get("parent_id", ""))
        if pid and pid in seen_graph_parents:
            continue
        rounded = round(g_contrib, 6)
        stage_scores = {
            **dict(g.get("stage_scores", {})),
            "graph_rank": float(g_rank),
            "graph_score": float(g.get("score", 0.0)),
            "graph_contrib": rounded,
            score_key: rounded,
            "fused_score": rounded,
        }
        fused.append(
            {
                **g,
                "score": rounded,
                "source": "hybrid_graph_rrf",
                "stage_scores": stage_scores,
            }
        )

    fused.sort(key=lambda item: float(item["score"]), reverse=True)
    return fused[:top_n]


def fuse_three_way(
    dense_hits: list[dict[str, Any]],
    sparse_hits: list[dict[str, Any]],
    graph_hits: list[dict[str, Any]],
    *,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    graph_weight: float = 0.6,
    fusion_mode: FusionMode = "rrf",
    top_n: int = 100,
) -> list[dict[str, Any]]:
    """Direct single-stage 3-way fusion from separate dense, sparse, and graph hit lists."""
    pool_n = max(top_n, len(dense_hits) + len(sparse_hits))
    if fusion_mode == "dbsf":
        hybrid_cands = distribution_based_score_fusion(
            [("dense", dense_hits), ("sparse", sparse_hits)],
            top_n=pool_n,
            weights=[dense_weight, sparse_weight],
        )
    else:
        hybrid_cands = reciprocal_rank_fusion(
            [("dense", dense_hits), ("sparse", sparse_hits)],
            rrf_k=rrf_k,
            top_n=pool_n,
            weights=[dense_weight, sparse_weight],
        )
    return fuse_hybrid_and_graph(
        hybrid_candidates=hybrid_cands,
        graph_candidates=graph_hits,
        rrf_k=rrf_k,
        dense_weight=dense_weight,
        sparse_weight=sparse_weight,
        graph_weight=graph_weight,
        fusion_mode=fusion_mode,
        top_n=top_n,
    )


def _combine_multi_query_hybrid_hits(
    per_query_hits: list[list[dict[str, Any]]],
    *,
    rrf_k: int,
    dense_weight: float,
    sparse_weight: float,
    fusion_mode: FusionMode,
    top_n: int,
) -> list[dict[str, Any]]:
    """Convex score combination across sub-query hybrid lists without double-RRF compression."""
    if not per_query_hits:
        return []
    omega = 1.0 / len(per_query_hits)
    score_key = "dbsf_score" if fusion_mode == "dbsf" else "rrf_score"

    scores: dict[str, float] = {}
    items: dict[str, dict[str, Any]] = {}
    stage_scores: dict[str, dict[str, float]] = {}

    for q_idx, hits in enumerate(per_query_hits):
        base_scores = _extract_hybrid_base_scores(
            hits,
            rrf_k=rrf_k,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
            fusion_mode=fusion_mode,
        )
        for rank, (hit, base) in enumerate(zip(hits, base_scores, strict=True), start=1):
            cid = str(hit["child_id"])
            scores[cid] = scores.get(cid, 0.0) + omega * base
            stage_scores.setdefault(cid, {})[f"q{q_idx}_score"] = round(base, 6)
            stage_scores[cid][f"q{q_idx}_rank"] = float(rank)
            if cid not in items:
                items[cid] = dict(hit)

    ordered_ids = sorted(scores.keys(), key=lambda cid: scores[cid], reverse=True)[:top_n]
    merged: list[dict[str, Any]] = []
    for cid in ordered_ids:
        entry = dict(items[cid])
        rounded = round(scores[cid], 6)
        entry["score"] = rounded
        entry["source"] = "hybrid_rrf"
        entry["fusion_source"] = f"multi_{fusion_mode}"
        entry["stage_scores"] = {**stage_scores[cid], score_key: rounded}
        merged.append(entry)
    return merged


def _dedupe_preserve_order(queries: list[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for q in queries:
        cleaned = q.strip()
        if not cleaned:
            continue
        key = normalize_query_key(cleaned)
        if key not in seen:
            seen.add(key)
            unique.append(cleaned)
    return unique


class HybridSearcher:
    """Coarse-stage searcher supporting native Qdrant fusion or parallel dense+sparse fusion."""

    @staticmethod
    def _dedupe_doc_ids(hits: list[dict[str, Any]]) -> list[str]:
        return list(dict.fromkeys(str(h["doc_id"]) for h in hits))

    def __init__(
        self,
        vector_store: HybridVectorStore,
        embedder: CachedBatchEmbedder,
        rrf_k: int = 60,
        coarse_top_k: int = 100,
        dense_weight: float = 1.0,
        sparse_weight: float = 1.0,
        fusion_mode: FusionMode = "rrf",
        use_native_hybrid: bool = True,
        use_grouped_search: bool = False,
        grouped_search_group_size: int = 2,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.coarse_top_k = coarse_top_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.fusion_mode: FusionMode = fusion_mode
        self.use_native_hybrid = use_native_hybrid
        self.use_grouped_search = use_grouped_search
        self.grouped_search_group_size = max(1, grouped_search_group_size)

    @staticmethod
    def _normalize_mode(mode: str) -> str:
        effective_mode = (
            "hybrid" if mode in {"hybrid_rerank", "hybrid_graph", "hybrid_graph_rerank"} else mode
        )
        if effective_mode not in {"dense", "sparse", "hybrid"}:
            raise ValueError(f"Unsupported search mode: {mode}")
        return effective_mode

    def _merge_ranked_lists(
        self,
        ranked_lists: list[tuple[str, list[dict[str, Any]]]],
        weights: list[float] | None = None,
    ) -> list[dict[str, Any]]:
        if self.fusion_mode == "dbsf":
            return distribution_based_score_fusion(
                ranked_lists,
                top_n=self.coarse_top_k,
                weights=weights,
            )
        return reciprocal_rank_fusion(
            ranked_lists,
            rrf_k=self.rrf_k,
            top_n=self.coarse_top_k,
            weights=weights,
        )

    def _merge_single_results(
        self,
        effective_mode: str,
        dense_hits: list[dict[str, Any]],
        sparse_hits: list[dict[str, Any]],
        *,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
    ) -> list[dict[str, Any]]:
        if effective_mode == "dense":
            return [
                {**h, "source": "dense", "stage_scores": {"dense_score": float(h["score"])}}
                for h in dense_hits
            ]
        if effective_mode == "sparse":
            return [
                {**h, "source": "sparse", "stage_scores": {"sparse_score": float(h["score"])}}
                for h in sparse_hits
            ]
        dw = self.dense_weight if dense_weight is None else float(dense_weight)
        sw = self.sparse_weight if sparse_weight is None else float(sparse_weight)
        return self._merge_ranked_lists(
            [("dense", dense_hits), ("sparse", sparse_hits)],
            weights=[dw, sw],
        )

    def _tag_native_hybrid(self, hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        default_src = f"native_{self.fusion_mode}"
        return [
            {
                **h,
                "source": "hybrid_rrf",
                "fusion_source": str(h.get("fusion_source", default_src)),
                "stage_scores": {"native_hybrid_score": float(h["score"])},
            }
            for h in hits
        ]

    def _embed_unique_dense_texts(self, dense_texts: list[str]) -> list[list[float]]:
        unique_texts: list[str] = []
        seen: dict[str, int] = {}
        index_map: list[int] = []
        for text in dense_texts:
            idx = seen.get(text)
            if idx is None:
                idx = len(unique_texts)
                seen[text] = idx
                unique_texts.append(text)
            index_map.append(idx)
        unique_vecs = self.embedder.embed_queries(unique_texts)
        return [unique_vecs[idx] for idx in index_map]

    async def _aembed_unique_dense_texts(self, dense_texts: list[str]) -> list[list[float]]:
        unique_texts: list[str] = []
        seen: dict[str, int] = {}
        index_map: list[int] = []
        for text in dense_texts:
            idx = seen.get(text)
            if idx is None:
                idx = len(unique_texts)
                seen[text] = idx
                unique_texts.append(text)
            index_map.append(idx)
        unique_vecs = await self.embedder.aembed_queries(unique_texts)
        return [unique_vecs[idx] for idx in index_map]

    def search_single(
        self,
        query: str,
        dense_query_text: str | None = None,
        filters: RetrievalFilter | None = None,
        mode: str = "hybrid",
        precomputed_dense_vector: list[float] | None = None,
        record_stage_traces: bool = False,
        raw_lexical_query: str | None = None,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
    ) -> tuple[list[dict[str, Any]], SearchTrace]:
        """Run ``mode in {'dense', 'sparse', 'hybrid', 'hybrid_rerank'}`` and return candidates + trace."""
        t0 = time.perf_counter()
        trace = SearchTrace(raw_query=query)
        effective_mode = self._normalize_mode(mode)

        if self.use_grouped_search and not record_stage_traces:
            t_g = time.perf_counter()
            q_vec_grouped: list[float] | None = None
            if effective_mode in {"dense", "hybrid"}:
                q_vec_grouped = (
                    precomputed_dense_vector
                    if precomputed_dense_vector is not None
                    else self.embedder.embed_query(dense_query_text or query)
                )
            group_limit = max(1, self.coarse_top_k // self.grouped_search_group_size)
            grouped_hits = self.vector_store.search_grouped(
                query_vector=q_vec_grouped,
                query_text=query,
                mode=effective_mode,
                group_size=self.grouped_search_group_size,
                limit=group_limit,
                filters=filters,
                extra_sparse_query=raw_lexical_query,
            )
            trace.timings_ms["grouped_ms"] = round((time.perf_counter() - t_g) * 1000, 2)
            if effective_mode == "dense":
                candidates = self._merge_single_results("dense", grouped_hits, [])
            elif effective_mode == "sparse":
                candidates = self._merge_single_results("sparse", [], grouped_hits)
            else:
                candidates = self._tag_native_hybrid(grouped_hits)
        elif effective_mode == "dense":
            t_d = time.perf_counter()
            q_vec = (
                precomputed_dense_vector
                if precomputed_dense_vector is not None
                else self.embedder.embed_query(dense_query_text or query)
            )
            dense_hits = self.vector_store.search_dense(
                q_vec, top_k=self.coarse_top_k, filters=filters
            )
            trace.timings_ms["dense_ms"] = round((time.perf_counter() - t_d) * 1000, 2)
            trace.dense_top10 = [str(h["doc_id"]) for h in dense_hits[:10]]
            trace.dense_doc_ids = self._dedupe_doc_ids(dense_hits)
            candidates = self._merge_single_results("dense", dense_hits, [])
        elif effective_mode == "sparse":
            t_s = time.perf_counter()
            sparse_hits = self.vector_store.search_sparse(
                query,
                top_k=self.coarse_top_k,
                filters=filters,
                extra_sparse_query=raw_lexical_query,
            )
            trace.timings_ms["sparse_ms"] = round((time.perf_counter() - t_s) * 1000, 2)
            trace.sparse_top10 = [str(h["doc_id"]) for h in sparse_hits[:10]]
            trace.sparse_doc_ids = self._dedupe_doc_ids(sparse_hits)
            candidates = self._merge_single_results("sparse", [], sparse_hits)
        elif self.use_native_hybrid and not record_stage_traces:
            t_h = time.perf_counter()
            q_vec = (
                precomputed_dense_vector
                if precomputed_dense_vector is not None
                else self.embedder.embed_query(dense_query_text or query)
            )
            hybrid_hits = self.vector_store.search_hybrid(
                q_vec,
                query,
                top_k=self.coarse_top_k,
                filters=filters,
                extra_sparse_query=raw_lexical_query,
                dense_weight=dense_weight,
                sparse_weight=sparse_weight,
            )
            trace.timings_ms["native_hybrid_ms"] = round((time.perf_counter() - t_h) * 1000, 2)
            candidates = self._tag_native_hybrid(hybrid_hits)
        else:
            # Parallel dense + sparse search with weighted client-side fusion (also used for eval traces)
            def _run_dense() -> tuple[list[dict[str, Any]], float]:
                t_d = time.perf_counter()
                q_vec = (
                    precomputed_dense_vector
                    if precomputed_dense_vector is not None
                    else self.embedder.embed_query(dense_query_text or query)
                )
                hits = self.vector_store.search_dense(
                    q_vec, top_k=self.coarse_top_k, filters=filters
                )
                return hits, round((time.perf_counter() - t_d) * 1000, 2)

            def _run_sparse() -> tuple[list[dict[str, Any]], float]:
                t_s = time.perf_counter()
                hits = self.vector_store.search_sparse(
                    query,
                    top_k=self.coarse_top_k,
                    filters=filters,
                    extra_sparse_query=raw_lexical_query,
                )
                return hits, round((time.perf_counter() - t_s) * 1000, 2)

            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_d = pool.submit(_run_dense)
                fut_s = pool.submit(_run_sparse)
                dense_hits, dense_ms = fut_d.result()
                sparse_hits, sparse_ms = fut_s.result()

            trace.timings_ms["dense_ms"] = dense_ms
            trace.timings_ms["sparse_ms"] = sparse_ms
            trace.dense_top10 = [str(h["doc_id"]) for h in dense_hits[:10]]
            trace.sparse_top10 = [str(h["doc_id"]) for h in sparse_hits[:10]]
            trace.dense_doc_ids = self._dedupe_doc_ids(dense_hits)
            trace.sparse_doc_ids = self._dedupe_doc_ids(sparse_hits)
            candidates = self._merge_single_results(
                "hybrid",
                dense_hits,
                sparse_hits,
                dense_weight=dense_weight,
                sparse_weight=sparse_weight,
            )

        trace.rrf_top10 = [str(h["doc_id"]) for h in candidates[:10]]
        trace.rrf_doc_ids = self._dedupe_doc_ids(candidates)
        trace.timings_ms["coarse_total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return candidates, trace

    async def asearch_single(
        self,
        query: str,
        dense_query_text: str | None = None,
        filters: RetrievalFilter | None = None,
        mode: str = "hybrid",
        precomputed_dense_vector: list[float] | None = None,
        record_stage_traces: bool = False,
        raw_lexical_query: str | None = None,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
    ) -> tuple[list[dict[str, Any]], SearchTrace]:
        """Async coarse retrieval supporting native Qdrant fusion or concurrent dense+sparse fusion."""
        t0 = time.perf_counter()
        trace = SearchTrace(raw_query=query)
        effective_mode = self._normalize_mode(mode)

        async def _run_dense() -> tuple[list[dict[str, Any]], float]:
            t_d = time.perf_counter()
            q_vec = (
                precomputed_dense_vector
                if precomputed_dense_vector is not None
                else await self.embedder.aembed_query(dense_query_text or query)
            )
            hits = await asyncio.to_thread(
                self.vector_store.search_dense,
                q_vec,
                self.coarse_top_k,
                filters,
            )
            return hits, round((time.perf_counter() - t_d) * 1000, 2)

        async def _run_sparse() -> tuple[list[dict[str, Any]], float]:
            t_s = time.perf_counter()
            hits = await asyncio.to_thread(
                self.vector_store.search_sparse,
                query,
                self.coarse_top_k,
                filters,
                raw_lexical_query,
            )
            return hits, round((time.perf_counter() - t_s) * 1000, 2)

        if self.use_grouped_search and not record_stage_traces:
            t_g = time.perf_counter()
            q_vec_grouped: list[float] | None = None
            if effective_mode in {"dense", "hybrid"}:
                q_vec_grouped = (
                    precomputed_dense_vector
                    if precomputed_dense_vector is not None
                    else await self.embedder.aembed_query(dense_query_text or query)
                )
            group_limit = max(1, self.coarse_top_k // self.grouped_search_group_size)
            grouped_hits = await asyncio.to_thread(
                self.vector_store.search_grouped,
                q_vec_grouped,
                query,
                effective_mode,
                self.grouped_search_group_size,
                group_limit,
                filters,
                raw_lexical_query,
            )
            trace.timings_ms["grouped_ms"] = round((time.perf_counter() - t_g) * 1000, 2)
            if effective_mode == "dense":
                candidates = self._merge_single_results("dense", grouped_hits, [])
            elif effective_mode == "sparse":
                candidates = self._merge_single_results("sparse", [], grouped_hits)
            else:
                candidates = self._tag_native_hybrid(grouped_hits)
        elif effective_mode == "dense":
            dense_hits, dense_ms = await _run_dense()
            trace.timings_ms["dense_ms"] = dense_ms
            trace.dense_top10 = [str(h["doc_id"]) for h in dense_hits[:10]]
            trace.dense_doc_ids = self._dedupe_doc_ids(dense_hits)
            candidates = self._merge_single_results("dense", dense_hits, [])
        elif effective_mode == "sparse":
            sparse_hits, sparse_ms = await _run_sparse()
            trace.timings_ms["sparse_ms"] = sparse_ms
            trace.sparse_top10 = [str(h["doc_id"]) for h in sparse_hits[:10]]
            trace.sparse_doc_ids = self._dedupe_doc_ids(sparse_hits)
            candidates = self._merge_single_results("sparse", [], sparse_hits)
        elif self.use_native_hybrid and not record_stage_traces:
            t_h = time.perf_counter()
            q_vec = (
                precomputed_dense_vector
                if precomputed_dense_vector is not None
                else await self.embedder.aembed_query(dense_query_text or query)
            )
            hybrid_hits = await asyncio.to_thread(
                self.vector_store.search_hybrid,
                q_vec,
                query,
                self.coarse_top_k,
                filters,
                raw_lexical_query,
                dense_weight,
                sparse_weight,
            )
            trace.timings_ms["native_hybrid_ms"] = round((time.perf_counter() - t_h) * 1000, 2)
            candidates = self._tag_native_hybrid(hybrid_hits)
        else:
            (dense_hits, dense_ms), (sparse_hits, sparse_ms) = await asyncio.gather(
                _run_dense(), _run_sparse()
            )
            trace.timings_ms["dense_ms"] = dense_ms
            trace.dense_top10 = [str(h["doc_id"]) for h in dense_hits[:10]]
            trace.dense_doc_ids = self._dedupe_doc_ids(dense_hits)
            trace.timings_ms["sparse_ms"] = sparse_ms
            trace.sparse_top10 = [str(h["doc_id"]) for h in sparse_hits[:10]]
            trace.sparse_doc_ids = self._dedupe_doc_ids(sparse_hits)
            candidates = self._merge_single_results(
                "hybrid",
                dense_hits,
                sparse_hits,
                dense_weight=dense_weight,
                sparse_weight=sparse_weight,
            )

        trace.rrf_top10 = [str(h["doc_id"]) for h in candidates[:10]]
        trace.rrf_doc_ids = self._dedupe_doc_ids(candidates)
        trace.timings_ms["coarse_total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return candidates, trace

    def search_multi(
        self,
        queries: list[str],
        hyde_document: str | None = None,
        filters: RetrievalFilter | None = None,
        mode: str = "hybrid",
        record_stage_traces: bool = False,
        raw_lexical_query: str | None = None,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
    ) -> tuple[list[dict[str, Any]], SearchTrace]:
        """Run single-stage search across expanded sub-queries with batched dense embeddings."""
        dw = self.dense_weight if dense_weight is None else float(dense_weight)
        sw = self.sparse_weight if sparse_weight is None else float(sparse_weight)
        deduped = _dedupe_preserve_order(queries)
        if len(deduped) <= 1:
            primary = deduped[0] if deduped else ""
            return self.search_single(
                query=primary,
                dense_query_text=hyde_document or primary,
                filters=filters,
                mode=mode,
                record_stage_traces=record_stage_traces,
                raw_lexical_query=raw_lexical_query,
                dense_weight=dw,
                sparse_weight=sw,
            )

        t0 = time.perf_counter()
        effective_mode = self._normalize_mode(mode)
        dense_texts = [
            hyde_document if (idx == 0 and hyde_document) else q for idx, q in enumerate(deduped)
        ]
        dense_vectors: list[list[float]] | None = None
        if effective_mode in {"dense", "hybrid"}:
            dense_vectors = self._embed_unique_dense_texts(dense_texts)

        omega = 1.0 / len(deduped)
        use_flat_client_hybrid = (
            effective_mode == "hybrid"
            and not self.use_grouped_search
            and (not self.use_native_hybrid or record_stage_traces)
        )

        if use_flat_client_hybrid:
            assert dense_vectors is not None

            def _run_pair(
                idx: int, q: str, vec: list[float]
            ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
                extra_sparse = raw_lexical_query if idx == 0 else None
                d_hits = self.vector_store.search_dense(
                    vec, top_k=self.coarse_top_k, filters=filters
                )
                s_hits = self.vector_store.search_sparse(
                    q,
                    top_k=self.coarse_top_k,
                    filters=filters,
                    extra_sparse_query=extra_sparse,
                )
                return d_hits, s_hits

            with ThreadPoolExecutor(max_workers=min(4, len(deduped))) as pool:
                futs = [
                    pool.submit(_run_pair, idx, q, dense_vectors[idx])
                    for idx, q in enumerate(deduped)
                ]
                pairs = [fut.result() for fut in futs]

            ranked_lists: list[tuple[str, list[dict[str, Any]]]] = []
            weights: list[float] = []
            all_dense_docs: list[str] = []
            all_sparse_docs: list[str] = []
            for idx, (d_hits, s_hits) in enumerate(pairs):
                ranked_lists.append((f"dense_q{idx}", d_hits))
                weights.append(dw * omega)
                ranked_lists.append((f"sparse_q{idx}", s_hits))
                weights.append(sw * omega)
                all_dense_docs.extend(self._dedupe_doc_ids(d_hits))
                all_sparse_docs.extend(self._dedupe_doc_ids(s_hits))

            merged = self._merge_ranked_lists(ranked_lists, weights=weights)
            trace = SearchTrace(
                raw_query=deduped[0],
                sub_queries=deduped,
                hyde_document=hyde_document,
                dense_top10=[str(h["doc_id"]) for h in pairs[0][0][:10]],
                sparse_top10=[str(h["doc_id"]) for h in pairs[0][1][:10]],
                dense_doc_ids=list(dict.fromkeys(all_dense_docs)),
                sparse_doc_ids=list(dict.fromkeys(all_sparse_docs)),
            )
        else:
            per_query_hits: list[list[dict[str, Any]]] = []
            base_trace: SearchTrace | None = None
            all_dense_docs = []
            all_sparse_docs = []
            with ThreadPoolExecutor(max_workers=min(4, len(deduped))) as pool:
                futures = [
                    pool.submit(
                        self.search_single,
                        q,
                        dense_texts[idx],
                        filters,
                        mode,
                        dense_vectors[idx] if dense_vectors is not None else None,
                        record_stage_traces,
                        raw_lexical_query if idx == 0 else None,
                        dw,
                        sw,
                    )
                    for idx, q in enumerate(deduped)
                ]
                for idx, fut in enumerate(futures):
                    hits, tr = fut.result()
                    per_query_hits.append(hits)
                    all_dense_docs.extend(tr.dense_doc_ids)
                    all_sparse_docs.extend(tr.sparse_doc_ids)
                    if idx == 0:
                        base_trace = tr

            if effective_mode == "hybrid":
                merged = _combine_multi_query_hybrid_hits(
                    per_query_hits,
                    rrf_k=self.rrf_k,
                    dense_weight=dw,
                    sparse_weight=sw,
                    fusion_mode=self.fusion_mode,
                    top_n=self.coarse_top_k,
                )
            else:
                merged = self._merge_ranked_lists(
                    [(f"q{idx}", hits) for idx, hits in enumerate(per_query_hits)],
                    weights=[omega] * len(per_query_hits),
                )
            trace = base_trace or SearchTrace(raw_query=deduped[0])
            trace.sub_queries = deduped
            trace.hyde_document = hyde_document
            trace.dense_doc_ids = list(dict.fromkeys(all_dense_docs))
            trace.sparse_doc_ids = list(dict.fromkeys(all_sparse_docs))
        trace.rrf_top10 = [str(h["doc_id"]) for h in merged[:10]]
        trace.rrf_doc_ids = self._dedupe_doc_ids(merged)
        trace.timings_ms["coarse_total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return merged, trace

    async def asearch_multi(
        self,
        queries: list[str],
        hyde_document: str | None = None,
        filters: RetrievalFilter | None = None,
        mode: str = "hybrid",
        record_stage_traces: bool = False,
        raw_lexical_query: str | None = None,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
    ) -> tuple[list[dict[str, Any]], SearchTrace]:
        """Async single-stage search across sub-queries with batched async embeddings."""
        dw = self.dense_weight if dense_weight is None else float(dense_weight)
        sw = self.sparse_weight if sparse_weight is None else float(sparse_weight)
        deduped = _dedupe_preserve_order(queries)
        if len(deduped) <= 1:
            primary = deduped[0] if deduped else ""
            return await self.asearch_single(
                query=primary,
                dense_query_text=hyde_document or primary,
                filters=filters,
                mode=mode,
                record_stage_traces=record_stage_traces,
                raw_lexical_query=raw_lexical_query,
                dense_weight=dw,
                sparse_weight=sw,
            )

        t0 = time.perf_counter()
        effective_mode = self._normalize_mode(mode)
        dense_texts = [
            hyde_document if (idx == 0 and hyde_document) else q for idx, q in enumerate(deduped)
        ]
        dense_vectors: list[list[float]] | None = None
        if effective_mode in {"dense", "hybrid"}:
            dense_vectors = await self._aembed_unique_dense_texts(dense_texts)

        omega = 1.0 / len(deduped)
        use_flat_client_hybrid = (
            effective_mode == "hybrid"
            and not self.use_grouped_search
            and (not self.use_native_hybrid or record_stage_traces)
        )

        if use_flat_client_hybrid:
            assert dense_vectors is not None

            async def _arun_pair(
                idx: int, q: str, vec: list[float]
            ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
                extra_sparse = raw_lexical_query if idx == 0 else None
                d_hits, s_hits = await asyncio.gather(
                    asyncio.to_thread(
                        self.vector_store.search_dense,
                        vec,
                        self.coarse_top_k,
                        filters,
                    ),
                    asyncio.to_thread(
                        self.vector_store.search_sparse,
                        q,
                        self.coarse_top_k,
                        filters,
                        extra_sparse,
                    ),
                )
                return d_hits, s_hits

            pairs = await asyncio.gather(
                *(_arun_pair(idx, q, dense_vectors[idx]) for idx, q in enumerate(deduped))
            )

            ranked_lists: list[tuple[str, list[dict[str, Any]]]] = []
            weights: list[float] = []
            all_dense_docs: list[str] = []
            all_sparse_docs: list[str] = []
            for idx, (d_hits, s_hits) in enumerate(pairs):
                ranked_lists.append((f"dense_q{idx}", d_hits))
                weights.append(dw * omega)
                ranked_lists.append((f"sparse_q{idx}", s_hits))
                weights.append(sw * omega)
                all_dense_docs.extend(self._dedupe_doc_ids(d_hits))
                all_sparse_docs.extend(self._dedupe_doc_ids(s_hits))

            merged = self._merge_ranked_lists(ranked_lists, weights=weights)
            trace = SearchTrace(
                raw_query=deduped[0],
                sub_queries=deduped,
                hyde_document=hyde_document,
                dense_top10=[str(h["doc_id"]) for h in pairs[0][0][:10]],
                sparse_top10=[str(h["doc_id"]) for h in pairs[0][1][:10]],
                dense_doc_ids=list(dict.fromkeys(all_dense_docs)),
                sparse_doc_ids=list(dict.fromkeys(all_sparse_docs)),
            )
        else:
            per_query = await asyncio.gather(
                *(
                    self.asearch_single(
                        query=q,
                        dense_query_text=dense_texts[idx],
                        filters=filters,
                        mode=mode,
                        precomputed_dense_vector=(
                            dense_vectors[idx] if dense_vectors is not None else None
                        ),
                        record_stage_traces=record_stage_traces,
                        raw_lexical_query=raw_lexical_query if idx == 0 else None,
                        dense_weight=dw,
                        sparse_weight=sw,
                    )
                    for idx, q in enumerate(deduped)
                )
            )
            per_query_hits = [hits for hits, _ in per_query]
            base_trace = per_query[0][1] if per_query else None
            all_dense_docs = []
            all_sparse_docs = []
            for _hits, tr in per_query:
                all_dense_docs.extend(tr.dense_doc_ids)
                all_sparse_docs.extend(tr.sparse_doc_ids)
            if effective_mode == "hybrid":
                merged = _combine_multi_query_hybrid_hits(
                    per_query_hits,
                    rrf_k=self.rrf_k,
                    dense_weight=dw,
                    sparse_weight=sw,
                    fusion_mode=self.fusion_mode,
                    top_n=self.coarse_top_k,
                )
            else:
                merged = self._merge_ranked_lists(
                    [(f"q{idx}", hits) for idx, hits in enumerate(per_query_hits)],
                    weights=[omega] * len(per_query_hits),
                )
            trace = base_trace or SearchTrace(raw_query=deduped[0])
            trace.sub_queries = deduped
            trace.hyde_document = hyde_document
            trace.dense_doc_ids = list(dict.fromkeys(all_dense_docs))
            trace.sparse_doc_ids = list(dict.fromkeys(all_sparse_docs))
        trace.rrf_top10 = [str(h["doc_id"]) for h in merged[:10]]
        trace.rrf_doc_ids = self._dedupe_doc_ids(merged)
        trace.timings_ms["coarse_total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return merged, trace
