"""Hybrid Dense + Sparse (BM25) retrieval with Reciprocal Rank Fusion (RRF)."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from src.embedding.embedder import CachedBatchEmbedder
from src.indexing.vector_store import QdrantHybridStore
from src.schemas import RetrievalFilter, SearchTrace


def reciprocal_rank_fusion(
    ranked_lists: list[tuple[str, list[dict[str, Any]]]],
    rrf_k: int = 60,
    top_n: int = 100,
) -> list[dict[str, Any]]:
    """Merge ranked hit lists using Reciprocal Rank Fusion.

    .. math::
        \\text{RRF}(d) = \\sum_{r} \\frac{1}{k + \\text{rank}_r(d)}
    """
    scores: dict[str, float] = {}
    items: dict[str, dict[str, Any]] = {}
    stage_scores: dict[str, dict[str, float]] = {}

    for source_name, hits in ranked_lists:
        for rank, hit in enumerate(hits, start=1):
            cid = str(hit["child_id"])
            rrf_contrib = 1.0 / (rrf_k + rank)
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
        entry["stage_scores"] = {**stage_scores[cid], "rrf_score": round(scores[cid], 6)}
        merged.append(entry)
    return merged


class HybridSearcher:
    """Coarse-stage searcher running Dense + Sparse/BM25 retrieval and RRF fusion."""

    def __init__(
        self,
        vector_store: QdrantHybridStore,
        embedder: CachedBatchEmbedder,
        rrf_k: int = 60,
        coarse_top_k: int = 100,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.rrf_k = rrf_k
        self.coarse_top_k = coarse_top_k

    def search_single(
        self,
        query: str,
        dense_query_text: str | None = None,
        filters: RetrievalFilter | None = None,
        mode: str = "hybrid",
    ) -> tuple[list[dict[str, Any]], SearchTrace]:
        """Run ``mode in {'dense', 'sparse', 'hybrid', 'hybrid_rerank'}`` and return candidates + trace."""
        t0 = time.perf_counter()
        trace = SearchTrace(raw_query=query)
        effective_mode = "hybrid" if mode == "hybrid_rerank" else mode
        if effective_mode not in {"dense", "sparse", "hybrid"}:
            raise ValueError(f"Unsupported search mode: {mode}")

        dense_hits: list[dict[str, Any]] = []
        sparse_hits: list[dict[str, Any]] = []

        if effective_mode in {"dense", "hybrid"}:
            t_d = time.perf_counter()
            q_vec = self.embedder.embed_query(dense_query_text or query)
            dense_hits = self.vector_store.search_dense(
                q_vec, top_k=self.coarse_top_k, filters=filters
            )
            trace.timings_ms["dense_ms"] = round((time.perf_counter() - t_d) * 1000, 2)
            trace.dense_top10 = [str(h["doc_id"]) for h in dense_hits[:10]]

        if effective_mode in {"sparse", "hybrid"}:
            t_s = time.perf_counter()
            sparse_hits = self.vector_store.search_sparse(
                query, top_k=self.coarse_top_k, filters=filters
            )
            trace.timings_ms["sparse_ms"] = round((time.perf_counter() - t_s) * 1000, 2)
            trace.sparse_top10 = [str(h["doc_id"]) for h in sparse_hits[:10]]

        if effective_mode == "dense":
            candidates = [
                {**h, "source": "dense", "stage_scores": {"dense_score": float(h["score"])}}
                for h in dense_hits
            ]
        elif effective_mode == "sparse":
            candidates = [
                {**h, "source": "sparse", "stage_scores": {"sparse_score": float(h["score"])}}
                for h in sparse_hits
            ]
        else:
            candidates = reciprocal_rank_fusion(
                [("dense", dense_hits), ("sparse", sparse_hits)],
                rrf_k=self.rrf_k,
                top_n=self.coarse_top_k,
            )

        trace.rrf_top10 = [str(h["doc_id"]) for h in candidates[:10]]
        trace.timings_ms["coarse_total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return candidates, trace

    def search_multi(
        self,
        queries: list[str],
        hyde_document: str | None = None,
        filters: RetrievalFilter | None = None,
        mode: str = "hybrid",
    ) -> tuple[list[dict[str, Any]], SearchTrace]:
        """Run hybrid search across expanded sub-queries in parallel and merge via RRF."""
        if len(queries) <= 1:
            primary = queries[0] if queries else ""
            return self.search_single(
                query=primary,
                dense_query_text=hyde_document or primary,
                filters=filters,
                mode=mode,
            )

        t0 = time.perf_counter()
        ranked_lists: list[tuple[str, list[dict[str, Any]]]] = []
        base_trace: SearchTrace | None = None

        with ThreadPoolExecutor(max_workers=min(4, len(queries))) as pool:
            futures = [
                pool.submit(
                    self.search_single,
                    q,
                    hyde_document if idx == 0 else q,
                    filters,
                    mode,
                )
                for idx, q in enumerate(queries)
            ]
            for idx, fut in enumerate(futures):
                hits, tr = fut.result()
                ranked_lists.append((f"q{idx}", hits))
                if idx == 0:
                    base_trace = tr

        merged = reciprocal_rank_fusion(ranked_lists, rrf_k=self.rrf_k, top_n=self.coarse_top_k)
        trace = base_trace or SearchTrace(raw_query=queries[0])
        trace.sub_queries = queries
        trace.hyde_document = hyde_document
        trace.rrf_top10 = [str(h["doc_id"]) for h in merged[:10]]
        trace.timings_ms["coarse_total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return merged, trace
