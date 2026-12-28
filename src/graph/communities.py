"""Hierarchical Louvain community detection, summarization & graph embedding indexer."""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections import Counter

import networkx as nx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from src.config import GraphConfig
from src.embedding.embedder import CachedBatchEmbedder
from src.graph.protocol import GraphStore
from src.schemas import GraphCommunity, GraphEntity, GraphRelation

logger = logging.getLogger(__name__)


class _CommunitySummaryOutput(BaseModel):
    title: str = Field(description="Concise 4-10 word thematic title for this entity community")
    summary: str = Field(
        description="Factual 2-4 sentence synthesis of the key entities, relationships, and themes"
    )


def _deterministic_community_summary(
    entities: list[GraphEntity],
    relations: list[GraphRelation],
    doc_ids: list[str],
) -> tuple[str, str]:
    """Generate an informative, deterministic community title & summary without LLM calls."""
    ordered = sorted(
        entities,
        key=lambda e: (-e.degree, -e.doc_count, -e.mention_count, e.name),
    )
    top_names = [e.name for e in ordered[:4]]
    title = f"Cluster: {', '.join(top_names[:3])}" if top_names else "Entity Cluster"

    by_type: dict[str, list[str]] = {}
    for ent in ordered:
        by_type.setdefault(ent.entity_type, []).append(ent.name)

    rel_counts = Counter(r.relation_type for r in relations)
    top_rels = ", ".join(f"{rt} ({cnt})" for rt, cnt in rel_counts.most_common(4))

    parts: list[str] = [
        f"Thematic cluster of {len(entities)} entities spanning {len(doc_ids)} document(s), "
        f"anchored on {', '.join(top_names)}."
    ]
    for label, etype in (
        ("Regulators", "REGULATOR"),
        ("Organizations", "ORGANIZATION"),
        ("Regulations", "REGULATION"),
        ("Risk factors", "RISK_FACTOR"),
        ("Financial metrics", "FINANCIAL_METRIC"),
        ("Segments/infrastructure", "PRODUCT_SEGMENT"),
    ):
        names = by_type.get(etype, [])[:5]
        if names:
            parts.append(f"{label}: {', '.join(names)}.")
    if top_rels:
        parts.append(f"Primary relationship types: {top_rels}.")
    return title, " ".join(parts)


class CommunityBuilder:
    """Detects hierarchical Louvain communities, builds summaries & embeds graph nodes."""

    def __init__(
        self,
        config: GraphConfig,
        graph_store: GraphStore,
        embedder: CachedBatchEmbedder | None = None,
        llm: BaseChatModel | None = None,
        model_version: str = "",
        is_mock: bool = False,
    ) -> None:
        self.config = config
        self.graph_store = graph_store
        self.embedder = embedder
        self.llm = llm
        self.model_version = model_version or "fast_llm"
        self.is_mock = is_mock

    @property
    def _use_llm_summaries(self) -> bool:
        return (
            self.config.enable_community_llm_summaries and self.llm is not None and not self.is_mock
        )

    async def _asummarize_community(
        self,
        member_digest: str,
        entities: list[GraphEntity],
        relations: list[GraphRelation],
        doc_ids: list[str],
        sem: asyncio.Semaphore,
    ) -> tuple[str, str]:
        if not self._use_llm_summaries or self.llm is None:
            return _deterministic_community_summary(entities, relations, doc_ids)

        cache_key = f"comm:{member_digest}:{self.model_version}"
        cached = self.graph_store.get_cached_extraction(cache_key)
        if cached is not None:
            try:
                parsed = _CommunitySummaryOutput.model_validate_json(cached)
                return parsed.title, parsed.summary
            except Exception:
                pass

        ent_lines = "\n".join(
            f"- {e.name} ({e.entity_type}, docs={e.doc_count}): {e.description[:140]}"
            for e in entities[:15]
        )
        rel_lines = "\n".join(
            f"- {r.source_id} -[{r.relation_type}]-> {r.target_id} (w={r.weight}): {r.description[:120]}"
            for r in relations[:20]
        )
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You summarize a thematic community in an enterprise finance & regulatory "
                    "knowledge graph for global retrieval. Stay strictly factual.",
                ),
                (
                    "human",
                    "Entities:\n{entities}\n\nRelationships:\n{relations}\n\n"
                    "Document count: {doc_count}",
                ),
            ]
        )
        async with sem:
            try:
                structured = self.llm.with_structured_output(_CommunitySummaryOutput)
                out = await (prompt | structured).ainvoke(
                    {
                        "entities": ent_lines,
                        "relations": rel_lines or "(co-occurring cluster)",
                        "doc_count": len(doc_ids),
                    }
                )
                if isinstance(out, _CommunitySummaryOutput):
                    self.graph_store.set_cached_extraction(
                        cache_key, self.model_version, out.model_dump_json()
                    )
                    return out.title.strip(), out.summary.strip()
            except Exception as exc:
                logger.warning(
                    "LLM community summary failed; using deterministic fallback: %s", exc
                )
        return _deterministic_community_summary(entities, relations, doc_ids)

    def _summarize_community_sync(
        self,
        member_digest: str,
        entities: list[GraphEntity],
        relations: list[GraphRelation],
        doc_ids: list[str],
    ) -> tuple[str, str]:
        if not self._use_llm_summaries or self.llm is None:
            return _deterministic_community_summary(entities, relations, doc_ids)

        cache_key = f"comm:{member_digest}:{self.model_version}"
        cached = self.graph_store.get_cached_extraction(cache_key)
        if cached is not None:
            try:
                parsed = _CommunitySummaryOutput.model_validate_json(cached)
                return parsed.title, parsed.summary
            except Exception:
                pass

        ent_lines = "\n".join(
            f"- {e.name} ({e.entity_type}, docs={e.doc_count}): {e.description[:140]}"
            for e in entities[:15]
        )
        rel_lines = "\n".join(
            f"- {r.source_id} -[{r.relation_type}]-> {r.target_id} (w={r.weight}): {r.description[:120]}"
            for r in relations[:20]
        )
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You summarize a thematic community in an enterprise finance & regulatory "
                    "knowledge graph for global retrieval. Stay strictly factual.",
                ),
                (
                    "human",
                    "Entities:\n{entities}\n\nRelationships:\n{relations}\n\n"
                    "Document count: {doc_count}",
                ),
            ]
        )
        try:
            structured = self.llm.with_structured_output(_CommunitySummaryOutput)
            out = (prompt | structured).invoke(
                {
                    "entities": ent_lines,
                    "relations": rel_lines or "(co-occurring cluster)",
                    "doc_count": len(doc_ids),
                }
            )
            if isinstance(out, _CommunitySummaryOutput):
                self.graph_store.set_cached_extraction(
                    cache_key, self.model_version, out.model_dump_json()
                )
                return out.title.strip(), out.summary.strip()
        except Exception as exc:
            logger.warning("LLM community summary failed; using deterministic fallback: %s", exc)
        return _deterministic_community_summary(entities, relations, doc_ids)

    def _collect_community_specs(
        self,
    ) -> list[
        tuple[
            str,
            int,
            list[str],
            list[GraphEntity],
            list[GraphRelation],
            list[str],
            float,
            str,
        ]
    ]:
        g = self.graph_store.export_networkx(exclude_types={"FISCAL_PERIOD", "DOCUMENT"})
        if g.number_of_nodes() < self.config.community_min_size or g.number_of_edges() == 0:
            return []

        pending_specs: list[
            tuple[
                str,
                int,
                list[str],
                list[GraphEntity],
                list[GraphRelation],
                list[str],
                float,
                str,
            ]
        ] = []
        seen_digests: set[tuple[int, str]] = set()
        for level, resolution in enumerate(self.config.community_resolutions):
            raw_comms = nx.community.louvain_communities(
                g,
                weight="weight",
                resolution=float(resolution),
                seed=42,
            )
            sorted_comms = sorted(
                (sorted(str(n) for n in c) for c in raw_comms),
                key=lambda members: (-len(members), members[0] if members else ""),
            )
            for idx, member_ids in enumerate(sorted_comms):
                if len(member_ids) < self.config.community_min_size:
                    continue
                member_set = set(member_ids)
                ent_map = self.graph_store.get_entities(member_ids)
                ents = sorted(
                    ent_map.values(),
                    key=lambda e: (-e.degree, -e.doc_count, e.entity_id),
                )
                _, rels = self.graph_store.get_neighbors(member_ids, hops=1, max_edges=120)
                internal_rels = [
                    r for r in rels if r.source_id in member_set and r.target_id in member_set
                ]
                provenance = self.graph_store.get_provenance_for_entities(member_ids)
                doc_ids = sorted({did for _, did, _, _ in provenance})
                digest_src = (
                    "|".join(member_ids)
                    + "||"
                    + "|".join(sorted(r.relation_id for r in internal_rels))
                )
                member_digest = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:16]
                if (level, member_digest) in seen_digests:
                    continue
                seen_digests.add((level, member_digest))
                total_weight = sum(r.weight for r in internal_rels) + float(len(doc_ids))
                comm_id = f"comm_l{level}_{idx:03d}_{member_digest[:8]}"
                pending_specs.append(
                    (
                        comm_id,
                        level,
                        member_ids,
                        ents,
                        internal_rels,
                        doc_ids,
                        round(total_weight, 4),
                        member_digest,
                    )
                )
        return pending_specs

    async def arebuild(self) -> dict[str, int]:
        """Rebuild Louvain communities, summaries, and entity/community dense embeddings."""
        if not self.config.enabled:
            return {"communities": 0, "embedded_entities": 0, "embedded_communities": 0}

        embedded_entities = 0
        embedded_communities = 0
        communities: list[GraphCommunity] = []

        if self.config.enable_entity_embeddings and self.embedder is not None:
            all_entities = self.graph_store.list_entities()
            if all_entities:
                ent_texts = [
                    f"{e.name} ({e.entity_type}): {e.description or e.name}" for e in all_entities
                ]
                vecs, _ = await self.embedder.aembed_texts(ent_texts)
                emb_map = {
                    e.entity_id: vec for e, vec in zip(all_entities, vecs, strict=True) if vec
                }
                self.graph_store.update_entity_embeddings(emb_map, self.embedder.model_version)
                embedded_entities = len(emb_map)

        if self.config.enable_communities:
            pending_specs = await asyncio.to_thread(self._collect_community_specs)
            sem = asyncio.Semaphore(max(1, self.config.max_concurrency))
            summaries = await asyncio.gather(
                *(
                    self._asummarize_community(digest, ents, rels, doc_ids, sem)
                    for _, _, _, ents, rels, doc_ids, _, digest in pending_specs
                )
            )
            for (
                comm_id,
                lvl,
                member_ids,
                ents,
                _rels,
                doc_ids,
                rk_score,
                digest,
            ), (title, summary) in zip(pending_specs, summaries, strict=True):
                communities.append(
                    GraphCommunity(
                        community_id=comm_id,
                        level=lvl,
                        title=title,
                        summary=summary,
                        entity_ids=member_ids,
                        top_entities=[e.name for e in ents[:8]],
                        doc_ids=doc_ids,
                        size=len(member_ids),
                        rank_score=rk_score,
                        member_digest=digest,
                    )
                )

            comm_emb_map: dict[str, list[float]] = {}
            if communities and self.config.enable_entity_embeddings and self.embedder is not None:
                comm_texts = [f"{c.title}: {c.summary}" for c in communities]
                c_vecs, _ = await self.embedder.aembed_texts(comm_texts)
                comm_emb_map = {
                    c.community_id: vec for c, vec in zip(communities, c_vecs, strict=True) if vec
                }
                embedded_communities = len(comm_emb_map)

            self.graph_store.replace_communities(
                communities,
                embeddings=comm_emb_map,
                model_version=self.embedder.model_version if self.embedder is not None else "",
            )

        return {
            "communities": len(communities),
            "embedded_entities": embedded_entities,
            "embedded_communities": embedded_communities,
        }

    def rebuild(self) -> dict[str, int]:
        """Synchronous community + embedding rebuild (safe even inside running event loops)."""
        if not self.config.enabled:
            return {"communities": 0, "embedded_entities": 0, "embedded_communities": 0}

        embedded_entities = 0
        embedded_communities = 0
        communities: list[GraphCommunity] = []

        if self.config.enable_entity_embeddings and self.embedder is not None:
            all_entities = self.graph_store.list_entities()
            if all_entities:
                ent_texts = [
                    f"{e.name} ({e.entity_type}): {e.description or e.name}" for e in all_entities
                ]
                vecs, _ = self.embedder.embed_texts(ent_texts)
                emb_map = {
                    e.entity_id: vec for e, vec in zip(all_entities, vecs, strict=True) if vec
                }
                self.graph_store.update_entity_embeddings(emb_map, self.embedder.model_version)
                embedded_entities = len(emb_map)

        if self.config.enable_communities:
            pending_specs = self._collect_community_specs()
            for (
                comm_id,
                lvl,
                member_ids,
                ents,
                rels,
                doc_ids,
                rk_score,
                digest,
            ) in pending_specs:
                title, summary = self._summarize_community_sync(digest, ents, rels, doc_ids)
                communities.append(
                    GraphCommunity(
                        community_id=comm_id,
                        level=lvl,
                        title=title,
                        summary=summary,
                        entity_ids=member_ids,
                        top_entities=[e.name for e in ents[:8]],
                        doc_ids=doc_ids,
                        size=len(member_ids),
                        rank_score=rk_score,
                        member_digest=digest,
                    )
                )

            comm_emb_map: dict[str, list[float]] = {}
            if communities and self.config.enable_entity_embeddings and self.embedder is not None:
                comm_texts = [f"{c.title}: {c.summary}" for c in communities]
                c_vecs, _ = self.embedder.embed_texts(comm_texts)
                comm_emb_map = {
                    c.community_id: vec for c, vec in zip(communities, c_vecs, strict=True) if vec
                }
                embedded_communities = len(comm_emb_map)

            self.graph_store.replace_communities(
                communities,
                embeddings=comm_emb_map,
                model_version=self.embedder.model_version if self.embedder is not None else "",
            )

        return {
            "communities": len(communities),
            "embedded_entities": embedded_entities,
            "embedded_communities": embedded_communities,
        }
