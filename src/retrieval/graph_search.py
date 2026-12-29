"""Local (PPR multi-hop subgraph) & Global (Louvain community) GraphRAG retrieval."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import networkx as nx

from src.config import GraphConfig
from src.embedding.embedder import CachedBatchEmbedder
from src.graph.canonicalizer import EntityCanonicalizer
from src.graph.protocol import GraphStore
from src.indexing.entity_registry import (
    CompanyEntityRegistry,
    company_aliases_for,
    normalize_filter_value,
)
from src.indexing.protocol import ParentStoreProtocol
from src.indexing.vector_store import normalize_fiscal_period_key
from src.schemas import (
    DocumentMetadata,
    GraphContext,
    RetrievalFilter,
    SearchTrace,
)


def matches_retrieval_filter(
    meta: DocumentMetadata,
    flt: RetrievalFilter | None,
    *,
    entity_registry: CompanyEntityRegistry | None = None,
) -> bool:
    """Evaluate ``RetrievalFilter`` against ``DocumentMetadata`` identically to Qdrant pre-filters."""
    if flt is None or flt.is_empty():
        return True
    if flt.tenant_id is not None:
        want_tenant = normalize_filter_value(flt.tenant_id)
        if want_tenant is not None and normalize_filter_value(meta.tenant_id) != want_tenant:
            return False
    if flt.acl_groups:
        want_acls = {v for g in flt.acl_groups if (v := normalize_filter_value(g)) is not None}
        doc_acls = {v for g in meta.acl_groups if (v := normalize_filter_value(g)) is not None}
        if want_acls and not (want_acls & doc_acls):
            return False
    if flt.sensitivities:
        want_sens = {v for s in flt.sensitivities if (v := normalize_filter_value(s)) is not None}
        if want_sens and normalize_filter_value(meta.sensitivity) not in want_sens:
            return False
    if flt.doc_types:
        want_types = {v for dt in flt.doc_types if (v := normalize_filter_value(dt)) is not None}
        if want_types and normalize_filter_value(meta.doc_type) not in want_types:
            return False
    if flt.file_formats:
        want_fmts = {f.strip().lower() for f in flt.file_formats if f.strip()}
        if want_fmts and meta.file_format.strip().lower() not in want_fmts:
            return False
    if flt.companies:
        want_comps = {v for c in flt.companies if (v := normalize_filter_value(c)) is not None}
        doc_aliases = set(company_aliases_for(meta.company, registry=entity_registry))
        if want_comps and not (want_comps & doc_aliases):
            return False
    if flt.fiscal_periods:
        want_fps = {
            v for fp in flt.fiscal_periods if (v := normalize_fiscal_period_key(fp)) is not None
        }
        if want_fps and normalize_fiscal_period_key(meta.fiscal_period) not in want_fps:
            return False
    if flt.doc_ids and meta.doc_id not in set(flt.doc_ids):
        return False
    if flt.has_tables is not None and meta.has_tables != flt.has_tables:
        return False
    if flt.has_images is not None and meta.has_images != flt.has_images:
        return False
    if flt.date_from is not None and (meta.doc_date is None or meta.doc_date < flt.date_from):
        return False
    return not (flt.date_to is not None and (meta.doc_date is None or meta.doc_date > flt.date_to))


class GraphSearcher:
    """Local PPR subgraph retriever & Global community retriever grounded in ParentStore."""

    def __init__(
        self,
        config: GraphConfig,
        graph_store: GraphStore,
        parent_store: ParentStoreProtocol,
        embedder: CachedBatchEmbedder | None = None,
        canonicalizer: EntityCanonicalizer | None = None,
        entity_registry: CompanyEntityRegistry | None = None,
    ) -> None:
        self.config = config
        self.graph_store = graph_store
        self.parent_store = parent_store
        self.embedder = embedder
        self.entity_registry = entity_registry
        self.canonicalizer = canonicalizer or EntityCanonicalizer(entity_registry=entity_registry)
        self._cached_rev: int = -1
        self._cached_nx: nx.Graph | None = None

    def _get_nx_graph(self) -> nx.Graph:
        rev = self.graph_store.revision
        if self._cached_nx is None or self._cached_rev != rev:
            # Exclude FISCAL_PERIOD from multi-hop traversal so shared years don't form noisy hubs
            self._cached_nx = self.graph_store.export_networkx(exclude_types={"FISCAL_PERIOD"})
            self._cached_rev = rev
        return self._cached_nx

    def _resolve_anchors(
        self,
        query: str,
        query_vector: list[float] | None,
    ) -> list[tuple[str, float]]:
        anchor_scores: dict[str, float] = {}

        # 1. Exact deterministic gazetteer mentions in query
        for ent, _surface in self.canonicalizer.extract_catalog_mentions(query):
            if ent.entity_type == "FISCAL_PERIOD":
                continue
            if self.graph_store.get_entity(ent.entity_id) is not None:
                anchor_scores[ent.entity_id] = max(anchor_scores.get(ent.entity_id, 0.0), 1.5)

        # 2. Hybrid FTS5 + dense entity resolution in SQLiteGraphStore
        resolved = self.graph_store.resolve_entities(
            query=query,
            query_vector=query_vector,
            top_k=self.config.max_anchor_entities,
        )
        for ent, sc in resolved:
            if ent.entity_type == "FISCAL_PERIOD":
                continue
            anchor_scores[ent.entity_id] = anchor_scores.get(ent.entity_id, 0.0) + sc

        return sorted(anchor_scores.items(), key=lambda kv: kv[1], reverse=True)[
            : self.config.max_anchor_entities
        ]

    def search_local(
        self,
        query: str,
        filters: RetrievalFilter | None = None,
        top_k: int | None = None,
        precomputed_query_vector: list[float] | None = None,
    ) -> tuple[list[dict[str, Any]], GraphContext, SearchTrace]:
        """Run local multi-hop PPR graph retrieval and project hits onto provenance ParentChunks."""
        t0 = time.perf_counter()
        trace = SearchTrace(raw_query=query)
        limit = top_k if top_k is not None else self.config.graph_coarse_top_k

        if not self.config.enabled:
            trace.timings_ms["graph_ms"] = 0.0
            return [], GraphContext(), trace

        q_vec = precomputed_query_vector
        if q_vec is None and self.config.enable_entity_embeddings and self.embedder is not None:
            q_vec = self.embedder.embed_query(query)

        anchors = self._resolve_anchors(query, q_vec)
        if not anchors:
            trace.timings_ms["graph_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return [], GraphContext(), trace

        anchor_ids = [eid for eid, _ in anchors]
        trace.graph_entities = anchor_ids

        # Build bounded ego-subgraph around anchors & run Personalized PageRank
        full_g = self._get_nx_graph()
        ego_nodes: set[str] = set()
        hop_fallback_scores: dict[str, float] = {}
        for aid, asc in anchors:
            if aid in full_g:
                lengths = nx.single_source_shortest_path_length(
                    full_g, aid, cutoff=max(1, self.config.max_hops)
                )
                for n, dist in lengths.items():
                    nid = str(n)
                    ego_nodes.add(nid)
                    hop_fallback_scores[nid] = hop_fallback_scores.get(nid, 0.0) + asc * (
                        0.5 ** int(dist)
                    )
            else:
                ego_nodes.add(aid)
                hop_fallback_scores[aid] = hop_fallback_scores.get(aid, 0.0) + asc

        node_scores: dict[str, float] = {}
        subg = full_g.subgraph(ego_nodes)
        if subg.number_of_nodes() > 0 and subg.number_of_edges() > 0:
            total_anchor_w = sum(sc for eid, sc in anchors if eid in subg)
            if total_anchor_w > 0.0:
                pers = {eid: (sc / total_anchor_w) for eid, sc in anchors if eid in subg}
                try:
                    ppr = nx.pagerank(
                        subg,
                        alpha=self.config.ppr_alpha,
                        personalization=pers,
                        weight="weight",
                        max_iter=200,
                        tol=1e-4,
                    )
                    for nid, ppr_val in ppr.items():
                        node_scores[str(nid)] = float(ppr_val)
                except Exception:
                    node_scores.update(hop_fallback_scores)
            else:
                node_scores.update(hop_fallback_scores)
        else:
            node_scores.update(hop_fallback_scores)

        # Ensure anchors stay prioritized even in disconnected components
        for eid, sc in anchors:
            node_scores[eid] = node_scores.get(eid, 0.0) + 0.15 * sc

        ranked_node_ids = [
            eid
            for eid, _ in sorted(node_scores.items(), key=lambda kv: kv[1], reverse=True)[
                : self.config.max_subgraph_entities
            ]
        ]

        sub_ents, sub_rels = self.graph_store.get_neighbors(
            anchor_ids,
            hops=self.config.max_hops,
            max_edges=self.config.max_subgraph_edges,
        )
        ranked_ent_map = self.graph_store.get_entities(ranked_node_ids)
        anchor_ents = [ranked_ent_map[eid] for eid in anchor_ids if eid in ranked_ent_map]
        all_sub_ents = list(
            {e.entity_id: e for e in [*ranked_ent_map.values(), *sub_ents]}.values()
        )
        graph_ctx = GraphContext(
            anchor_entities=anchor_ents,
            subgraph_entities=all_sub_ents[: self.config.max_subgraph_entities],
            relations=sub_rels,
        )

        # Project entity PPR scores + connecting edge evidence onto provenance (doc_id, parent_id)
        parent_scores: dict[str, float] = {}
        parent_entity_hits: dict[str, set[str]] = {}
        provenance_rows = self.graph_store.get_provenance_for_entities(ranked_node_ids)
        for eid, _did, pid, conf in provenance_rows:
            if pid.endswith("::doc"):
                continue
            contribution = node_scores.get(eid, 0.0) * conf
            parent_scores[pid] = parent_scores.get(pid, 0.0) + contribution
            parent_entity_hits.setdefault(pid, set()).add(eid)

        # Boost parents that directly witness traversed edges between subgraph entities
        ranked_set = set(ranked_node_ids)
        for rel in sub_rels:
            if rel.source_id in ranked_set and rel.target_id in ranked_set:
                edge_bonus = (
                    0.5
                    * (node_scores.get(rel.source_id, 0.0) + node_scores.get(rel.target_id, 0.0))
                    * min(3.0, rel.weight)
                )
                for pid in rel.parent_ids:
                    if pid.endswith("::doc"):
                        continue
                    parent_scores[pid] = parent_scores.get(pid, 0.0) + edge_bonus
                    parent_entity_hits.setdefault(pid, set()).update([rel.source_id, rel.target_id])

        # Multi-entity co-occurrence bonus rewards bridge parents connecting multiple subgraph nodes
        for pid, hit_set in parent_entity_hits.items():
            if len(hit_set) >= 2:
                parent_scores[pid] *= 1.0 + 0.15 * min(5, len(hit_set) - 1)

        if not parent_scores:
            trace.timings_ms["graph_ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return [], graph_ctx, trace

        # Hydrate candidates from ParentStore & apply RetrievalFilter
        ordered_pids = [
            pid
            for pid, _ in sorted(parent_scores.items(), key=lambda kv: kv[1], reverse=True)[
                : max(limit * 3, 120)
            ]
        ]
        parent_map = self.parent_store.get_parents(ordered_pids)

        candidates: list[dict[str, Any]] = []
        for pid in ordered_pids:
            pchunk = parent_map.get(pid)
            if pchunk is None:
                continue
            if not matches_retrieval_filter(
                pchunk.metadata, filters, entity_registry=self.entity_registry
            ):
                continue
            sc = round(parent_scores[pid], 6)
            candidates.append(
                {
                    "child_id": f"graph::{pid}",
                    "parent_id": pid,
                    "doc_id": pchunk.doc_id,
                    "child_text": pchunk.text[:1400],
                    "score": sc,
                    "source": "graph_local",
                    "metadata": pchunk.metadata,
                    "stage_scores": {
                        "graph_score": sc,
                        "graph_matched_entities": float(len(parent_entity_hits.get(pid, set()))),
                    },
                }
            )
            if len(candidates) >= limit:
                break

        trace.graph_top10 = [str(c["doc_id"]) for c in candidates[:10]]
        trace.graph_doc_ids = list(dict.fromkeys(str(c["doc_id"]) for c in candidates))
        trace.timings_ms["graph_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return candidates, graph_ctx, trace

    async def asearch_local(
        self,
        query: str,
        filters: RetrievalFilter | None = None,
        top_k: int | None = None,
        precomputed_query_vector: list[float] | None = None,
    ) -> tuple[list[dict[str, Any]], GraphContext, SearchTrace]:
        """Async wrapper embedding query off the event loop before running local graph search."""
        q_vec = precomputed_query_vector
        if q_vec is None and self.config.enable_entity_embeddings and self.embedder is not None:
            q_vec = await self.embedder.aembed_query(query)
        return await asyncio.to_thread(
            self.search_local,
            query,
            filters,
            top_k,
            q_vec,
        )

    def search_global(
        self,
        query: str,
        filters: RetrievalFilter | None = None,
        level: int | None = 0,
        top_k: int | None = None,
        precomputed_query_vector: list[float] | None = None,
    ) -> tuple[list[dict[str, Any]], GraphContext, SearchTrace]:
        """Search hierarchical Louvain community summaries for corpus-wide thematic queries."""
        t0 = time.perf_counter()
        trace = SearchTrace(raw_query=query)
        limit = top_k if top_k is not None else self.config.global_top_communities

        if not self.config.enabled or not self.config.enable_communities:
            trace.timings_ms["graph_ms"] = 0.0
            return [], GraphContext(), trace

        q_vec = precomputed_query_vector
        if q_vec is None and self.config.enable_entity_embeddings and self.embedder is not None:
            q_vec = self.embedder.embed_query(query)

        comm_hits = self.graph_store.search_communities(
            query=query,
            level=level,
            query_vector=q_vec,
            top_k=max(limit * 2, 10),
        )
        if not comm_hits and level is not None:
            comm_hits = self.graph_store.search_communities(
                query=query,
                level=None,
                query_vector=q_vec,
                top_k=max(limit * 2, 10),
            )

        matched_comms = [c for c, _ in comm_hits[:limit]]
        graph_ctx = GraphContext(communities=matched_comms)

        # Resolve representative provenance ParentChunks for each matched community
        candidates: list[dict[str, Any]] = []
        seen_parents: set[str] = set()
        for comm, score in comm_hits:
            prov = self.graph_store.get_provenance_for_entities(comm.entity_ids)
            parent_counts: dict[str, float] = {}
            for _eid, _did, pid, conf in prov:
                if pid.endswith("::doc"):
                    continue
                parent_counts[pid] = parent_counts.get(pid, 0.0) + conf

            ranked_pids = [
                pid for pid, _ in sorted(parent_counts.items(), key=lambda kv: kv[1], reverse=True)
            ]
            parent_map = self.parent_store.get_parents(ranked_pids[:12])
            chosen_parent = None
            for pid in ranked_pids[:12]:
                pchunk = parent_map.get(pid)
                if pchunk is None or pid in seen_parents:
                    continue
                if not matches_retrieval_filter(
                    pchunk.metadata, filters, entity_registry=self.entity_registry
                ):
                    continue
                chosen_parent = pchunk
                break

            if chosen_parent is not None:
                seen_parents.add(chosen_parent.parent_id)
                prefix = f"[Graph Community: {comm.title}] {comm.summary}\n\n"
                candidates.append(
                    {
                        "child_id": f"community::{comm.community_id}",
                        "parent_id": chosen_parent.parent_id,
                        "doc_id": chosen_parent.doc_id,
                        "child_text": (prefix + chosen_parent.text)[:1600],
                        "score": round(score, 6),
                        "source": "graph_global",
                        "metadata": chosen_parent.metadata,
                        "stage_scores": {"community_score": round(score, 6)},
                    }
                )
            elif filters is None or filters.is_empty():
                # Synthetic community-level candidate when no parent matched
                doc_id = comm.doc_ids[0] if comm.doc_ids else comm.community_id
                candidates.append(
                    {
                        "child_id": f"community::{comm.community_id}",
                        "parent_id": "",
                        "doc_id": doc_id,
                        "child_text": f"[Graph Community: {comm.title}] {comm.summary}",
                        "score": round(score, 6),
                        "source": "graph_global",
                        "metadata": DocumentMetadata(
                            doc_id=doc_id,
                            title=comm.title,
                            source_path=f"graph://{comm.community_id}",
                            file_format="graph_community",
                        ),
                        "stage_scores": {"community_score": round(score, 6)},
                    }
                )
            if len(candidates) >= limit:
                break

        trace.graph_top10 = [str(c["doc_id"]) for c in candidates[:10]]
        trace.graph_doc_ids = list(dict.fromkeys(str(c["doc_id"]) for c in candidates))
        trace.timings_ms["graph_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return candidates, graph_ctx, trace

    async def asearch_global(
        self,
        query: str,
        filters: RetrievalFilter | None = None,
        level: int | None = 0,
        top_k: int | None = None,
        precomputed_query_vector: list[float] | None = None,
    ) -> tuple[list[dict[str, Any]], GraphContext, SearchTrace]:
        q_vec = precomputed_query_vector
        if q_vec is None and self.config.enable_entity_embeddings and self.embedder is not None:
            q_vec = await self.embedder.aembed_query(query)
        return await asyncio.to_thread(
            self.search_global,
            query,
            filters,
            level,
            top_k,
            q_vec,
        )
