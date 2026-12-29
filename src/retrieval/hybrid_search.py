"""Hybrid Dense + Sparse (BM25) retrieval with native Qdrant fusion or parallel weighted RRF."""

from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from src.embedding.embedder import CachedBatchEmbedder
from src.indexing.protocol import HybridVectorStore
from src.schemas import RetrievalFilter, SearchTrace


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
        entry["stage_scores"] = {**stage_scores[cid], "rrf_score": round(scores[cid], 6)}
        merged.append(entry)
    return merged


def fuse_hybrid_and_graph(
    hybrid_candidates: list[dict[str, Any]],
    graph_candidates: list[dict[str, Any]],
    rrf_k: int = 60,
    hybrid_weight: float = 1.0,
    graph_weight: float = 0.6,
    top_n: int = 100,
) -> list[dict[str, Any]]:
    """Parent-aware weighted RRF fusing Qdrant hybrid candidates with GraphRAG candidates.

    - Candidates sharing a ``parent_id`` across both channels receive an additive graph RRF boost
      while keeping the fine-grained Qdrant ``child_text`` and stage scores.
    - Bridge parents discovered exclusively via multi-hop graph traversal enter the fused pool
      cleanly so downstream reranking and ParentStore hydration score them uniformly.
    """
    if not graph_candidates:
        return hybrid_candidates[:top_n]
    if not hybrid_candidates:
        return [
            {
                **g,
                "score": round(graph_weight / (rrf_k + rank), 6),
                "source": "hybrid_graph_rrf",
                "stage_scores": {
                    **dict(g.get("stage_scores", {})),
                    "rrf_score": round(graph_weight / (rrf_k + rank), 6),
                },
            }
            for rank, g in enumerate(graph_candidates[:top_n], start=1)
        ]

    # Map parent_id -> (best graph rank, graph candidate)
    graph_by_parent: dict[str, tuple[int, dict[str, Any]]] = {}
    for rank, g in enumerate(graph_candidates, start=1):
        pid = str(g.get("parent_id", ""))
        if pid and pid not in graph_by_parent:
            graph_by_parent[pid] = (rank, g)

    fused: list[dict[str, Any]] = []
    seen_graph_parents: set[str] = set()

    for h_rank, h in enumerate(hybrid_candidates, start=1):
        pid = str(h.get("parent_id", ""))
        score = hybrid_weight / (rrf_k + h_rank)
        stage_scores = {
            **dict(h.get("stage_scores", {})),
            "hybrid_rank": float(h_rank),
        }
        if pid and pid in graph_by_parent:
            g_rank, g_hit = graph_by_parent[pid]
            seen_graph_parents.add(pid)
            score += graph_weight / (rrf_k + g_rank)
            stage_scores["graph_rank"] = float(g_rank)
            stage_scores["graph_score"] = float(g_hit.get("score", 0.0))
        stage_scores["rrf_score"] = round(score, 6)
        fused.append(
            {
                **h,
                "score": round(score, 6),
                "source": "hybrid_graph_rrf",
                "stage_scores": stage_scores,
            }
        )

    for g_rank, g in enumerate(graph_candidates, start=1):
        pid = str(g.get("parent_id", ""))
        if pid and pid in seen_graph_parents:
            continue
        score = graph_weight / (rrf_k + g_rank)
        stage_scores = {
            **dict(g.get("stage_scores", {})),
            "graph_rank": float(g_rank),
            "rrf_score": round(score, 6),
        }
        fused.append(
            {
                **g,
                "score": round(score, 6),
                "source": "hybrid_graph_rrf",
                "stage_scores": stage_scores,
            }
        )

    fused.sort(key=lambda item: float(item["score"]), reverse=True)
    return fused[:top_n]


class HybridSearcher:
    """Coarse-stage searcher supporting native Qdrant fusion or parallel dense+sparse RRF."""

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

    def _merge_single_results(
        self,
        effective_mode: str,
        dense_hits: list[dict[str, Any]],
        sparse_hits: list[dict[str, Any]],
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
        return reciprocal_rank_fusion(
            [("dense", dense_hits), ("sparse", sparse_hits)],
            rrf_k=self.rrf_k,
            top_n=self.coarse_top_k,
            weights=[self.dense_weight, self.sparse_weight],
        )

    @staticmethod
    def _tag_native_hybrid(hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {
                **h,
                "source": "hybrid_rrf",
                "stage_scores": {"native_hybrid_score": float(h["score"])},
            }
            for h in hits
        ]

    def search_single(
        self,
        query: str,
        dense_query_text: str | None = None,
        filters: RetrievalFilter | None = None,
        mode: str = "hybrid",
        precomputed_dense_vector: list[float] | None = None,
        record_stage_traces: bool = False,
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
                query, top_k=self.coarse_top_k, filters=filters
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
                q_vec, query, top_k=self.coarse_top_k, filters=filters
            )
            trace.timings_ms["native_hybrid_ms"] = round((time.perf_counter() - t_h) * 1000, 2)
            candidates = self._tag_native_hybrid(hybrid_hits)
        else:
            # Parallel dense + sparse search with weighted client-side RRF (also used for eval traces)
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
                    query, top_k=self.coarse_top_k, filters=filters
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
            candidates = self._merge_single_results("hybrid", dense_hits, sparse_hits)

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
    ) -> tuple[list[dict[str, Any]], SearchTrace]:
        """Async coarse retrieval supporting native Qdrant fusion or concurrent dense+sparse RRF."""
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
            candidates = self._merge_single_results("hybrid", dense_hits, sparse_hits)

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
    ) -> tuple[list[dict[str, Any]], SearchTrace]:
        """Run hybrid search across expanded sub-queries using a single batched query embedding call."""
        if len(queries) <= 1:
            primary = queries[0] if queries else ""
            return self.search_single(
                query=primary,
                dense_query_text=hyde_document or primary,
                filters=filters,
                mode=mode,
                record_stage_traces=record_stage_traces,
            )

        t0 = time.perf_counter()
        effective_mode = self._normalize_mode(mode)
        dense_texts = [
            hyde_document if (idx == 0 and hyde_document) else q for idx, q in enumerate(queries)
        ]
        dense_vectors: list[list[float]] | None = None
        if effective_mode in {"dense", "hybrid"}:
            dense_vectors = self.embedder.embed_queries(dense_texts)

        ranked_lists: list[tuple[str, list[dict[str, Any]]]] = []
        base_trace: SearchTrace | None = None
        all_dense_docs: list[str] = []
        all_sparse_docs: list[str] = []

        with ThreadPoolExecutor(max_workers=min(4, len(queries))) as pool:
            futures = [
                pool.submit(
                    self.search_single,
                    q,
                    dense_texts[idx],
                    filters,
                    mode,
                    dense_vectors[idx] if dense_vectors is not None else None,
                    record_stage_traces,
                )
                for idx, q in enumerate(queries)
            ]
            for idx, fut in enumerate(futures):
                hits, tr = fut.result()
                ranked_lists.append((f"q{idx}", hits))
                all_dense_docs.extend(tr.dense_doc_ids)
                all_sparse_docs.extend(tr.sparse_doc_ids)
                if idx == 0:
                    base_trace = tr

        merged = reciprocal_rank_fusion(ranked_lists, rrf_k=self.rrf_k, top_n=self.coarse_top_k)
        trace = base_trace or SearchTrace(raw_query=queries[0])
        trace.sub_queries = queries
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
    ) -> tuple[list[dict[str, Any]], SearchTrace]:
        """Async hybrid search across sub-queries using a single batched async embedding call."""
        if len(queries) <= 1:
            primary = queries[0] if queries else ""
            return await self.asearch_single(
                query=primary,
                dense_query_text=hyde_document or primary,
                filters=filters,
                mode=mode,
                record_stage_traces=record_stage_traces,
            )

        t0 = time.perf_counter()
        effective_mode = self._normalize_mode(mode)
        dense_texts = [
            hyde_document if (idx == 0 and hyde_document) else q for idx, q in enumerate(queries)
        ]
        dense_vectors: list[list[float]] | None = None
        if effective_mode in {"dense", "hybrid"}:
            dense_vectors = await self.embedder.aembed_queries(dense_texts)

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
                )
                for idx, q in enumerate(queries)
            )
        )

        ranked_lists: list[tuple[str, list[dict[str, Any]]]] = []
        base_trace: SearchTrace | None = None
        all_dense_docs: list[str] = []
        all_sparse_docs: list[str] = []
        for idx, (hits, tr) in enumerate(per_query):
            ranked_lists.append((f"q{idx}", hits))
            all_dense_docs.extend(tr.dense_doc_ids)
            all_sparse_docs.extend(tr.sparse_doc_ids)
            if idx == 0:
                base_trace = tr

        merged = reciprocal_rank_fusion(ranked_lists, rrf_k=self.rrf_k, top_n=self.coarse_top_k)
        trace = base_trace or SearchTrace(raw_query=queries[0])
        trace.sub_queries = queries
        trace.hyde_document = hyde_document
        trace.dense_doc_ids = list(dict.fromkeys(all_dense_docs))
        trace.sparse_doc_ids = list(dict.fromkeys(all_sparse_docs))
        trace.rrf_top10 = [str(h["doc_id"]) for h in merged[:10]]
        trace.rrf_doc_ids = self._dedupe_doc_ids(merged)
        trace.timings_ms["coarse_total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return merged, trace
