"""Hybrid knowledge graph extractor: deterministic domain/structural rules + async cached LLM."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from dataclasses import dataclass

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from src.config import GraphConfig
from src.graph.canonicalizer import (
    EntityCanonicalizer,
    make_entity_id,
    make_relation_id,
    normalize_relation_type,
)
from src.graph.protocol import GraphStore
from src.schemas import (
    GraphEntity,
    GraphMention,
    GraphRelation,
    ParentChunk,
    RawDocument,
)

logger = logging.getLogger(__name__)

_EMAIL_ADDR_RE = re.compile(r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})")


class _LLMEntityItem(BaseModel):
    name: str = Field(description="Concise canonical name of the entity")
    entity_type: str = Field(
        description=(
            "One of: ORGANIZATION, REGULATOR, PERSON, REGULATION, FINANCIAL_METRIC, "
            "RISK_FACTOR, PRODUCT_SEGMENT, LOCATION, FISCAL_PERIOD, EVENT"
        )
    )
    description: str = Field(default="", description="1-sentence factual description from text")


class _LLMRelationItem(BaseModel):
    source: str = Field(description="Exact name of the source entity")
    target: str = Field(description="Exact name of the target entity")
    relation_type: str = Field(
        description=(
            "UPPER_SNAKE_CASE relation, e.g. REGULATES, ISSUED_GUIDANCE_ON, REFERENCES, "
            "SUBSIDIARY_OF, OWNED_BY, EXECUTIVE_OF, REPORTED_METRIC, EXPOSED_TO_RISK, "
            "IMPACTS, COMPETES_WITH, OPERATES_IN, ACQUIRED, PARTNERED_WITH, COVERS_PERIOD"
        )
    )
    description: str = Field(default="", description="Short factual description of the link")


class _LLMGraphExtraction(BaseModel):
    entities: list[_LLMEntityItem] = Field(default_factory=list)
    relations: list[_LLMRelationItem] = Field(default_factory=list)


@dataclass
class DocGraphPayload:
    """Extracted canonical entities, mentions, and relations for a single document."""

    doc_id: str
    entities: list[GraphEntity]
    mentions: list[GraphMention]
    relations: list[GraphRelation]


@dataclass
class ExtractionStats:
    docs_processed: int = 0
    llm_parents_processed: int = 0
    llm_cache_hits: int = 0
    llm_cache_misses: int = 0
    llm_failures: int = 0


def _infer_deterministic_relation(
    a: GraphEntity,
    b: GraphEntity,
) -> tuple[str, str, str, float] | None:
    """Infer a typed directed relation between two entities co-occurring in the same ParentChunk."""
    ta, tb = a.entity_type, b.entity_type
    if ta == "FISCAL_PERIOD" or tb == "FISCAL_PERIOD":
        return None
    if ta == "REGULATOR" and tb == "REGULATION":
        return (a.entity_id, "ISSUED_GUIDANCE_ON", b.entity_id, 1.2)
    if tb == "REGULATOR" and ta == "REGULATION":
        return (b.entity_id, "ISSUED_GUIDANCE_ON", a.entity_id, 1.2)
    if ta == "REGULATOR" and tb == "RISK_FACTOR":
        return (a.entity_id, "SUPERVISES_RISK", b.entity_id, 1.0)
    if tb == "REGULATOR" and ta == "RISK_FACTOR":
        return (b.entity_id, "SUPERVISES_RISK", a.entity_id, 1.0)
    if ta == "REGULATION" and tb in {"RISK_FACTOR", "FINANCIAL_METRIC"}:
        return (a.entity_id, "GOVERNS", b.entity_id, 1.1)
    if tb == "REGULATION" and ta in {"RISK_FACTOR", "FINANCIAL_METRIC"}:
        return (b.entity_id, "GOVERNS", a.entity_id, 1.1)
    if ta == "ORGANIZATION" and tb == "REGULATION":
        return (a.entity_id, "REFERENCES", b.entity_id, 1.0)
    if tb == "ORGANIZATION" and ta == "REGULATION":
        return (b.entity_id, "REFERENCES", a.entity_id, 1.0)
    if ta == "ORGANIZATION" and tb == "FINANCIAL_METRIC":
        return (a.entity_id, "REPORTED_METRIC", b.entity_id, 1.0)
    if tb == "ORGANIZATION" and ta == "FINANCIAL_METRIC":
        return (b.entity_id, "REPORTED_METRIC", a.entity_id, 1.0)
    if ta == "ORGANIZATION" and tb == "RISK_FACTOR":
        return (a.entity_id, "EXPOSED_TO_RISK", b.entity_id, 1.0)
    if tb == "ORGANIZATION" and ta == "RISK_FACTOR":
        return (b.entity_id, "EXPOSED_TO_RISK", a.entity_id, 1.0)
    if ta == "ORGANIZATION" and tb == "PRODUCT_SEGMENT":
        return (a.entity_id, "OPERATES_SEGMENT", b.entity_id, 1.0)
    if tb == "ORGANIZATION" and ta == "PRODUCT_SEGMENT":
        return (b.entity_id, "OPERATES_SEGMENT", a.entity_id, 1.0)
    if ta == "PERSON" and tb in {"ORGANIZATION", "REGULATOR"}:
        return (a.entity_id, "AFFILIATED_WITH", b.entity_id, 1.0)
    if tb == "PERSON" and ta in {"ORGANIZATION", "REGULATOR"}:
        return (b.entity_id, "AFFILIATED_WITH", a.entity_id, 1.0)
    if ta == "REGULATOR" and tb == "PRODUCT_SEGMENT":
        return (a.entity_id, "OPERATES_INFRASTRUCTURE", b.entity_id, 1.0)
    if tb == "REGULATOR" and ta == "PRODUCT_SEGMENT":
        return (b.entity_id, "OPERATES_INFRASTRUCTURE", a.entity_id, 1.0)
    if ta == "REGULATOR" and tb == "FINANCIAL_METRIC":
        return (a.entity_id, "MONITORS_METRIC", b.entity_id, 0.9)
    if tb == "REGULATOR" and ta == "FINANCIAL_METRIC":
        return (b.entity_id, "MONITORS_METRIC", a.entity_id, 0.9)
    if ta == "REGULATION" and tb == "REGULATION":
        s, t = sorted([a.entity_id, b.entity_id])
        return (s, "CROSS_REFERENCES", t, 0.9)

    s, t = sorted([a.entity_id, b.entity_id])
    return (s, "CO_MENTIONED_WITH", t, 0.5)


class HybridGraphExtractor:
    """Extracts canonical entities, mentions, and relations from documents & ParentChunks."""

    def __init__(
        self,
        config: GraphConfig,
        canonicalizer: EntityCanonicalizer | None = None,
        llm: BaseChatModel | None = None,
        model_version: str = "",
        is_mock: bool = False,
        graph_store: GraphStore | None = None,
    ) -> None:
        self.config = config
        self.canonicalizer = canonicalizer or EntityCanonicalizer()
        self.llm = llm
        self.model_version = model_version or "fast_llm"
        self.is_mock = is_mock
        self.graph_store = graph_store

    @property
    def llm_enabled(self) -> bool:
        return (
            self.config.enabled
            and self.config.enable_llm_extraction
            and self.llm is not None
            and not self.is_mock
        )

    def _merge_entity(self, bucket: dict[str, GraphEntity], entity: GraphEntity) -> GraphEntity:
        existing = bucket.get(entity.entity_id)
        if existing is None:
            bucket[entity.entity_id] = entity
            return entity
        merged_aliases = sorted(set(existing.aliases) | set(entity.aliases))
        best_desc = (
            entity.description
            if len(entity.description) > len(existing.description)
            else existing.description
        )
        updated = existing.model_copy(update={"aliases": merged_aliases, "description": best_desc})
        bucket[entity.entity_id] = updated
        return updated

    def _add_relation(
        self,
        rel_bucket: dict[str, GraphRelation],
        *,
        source_id: str,
        relation_type: str,
        target_id: str,
        doc_id: str,
        parent_id: str,
        description: str = "",
        weight: float = 1.0,
        fiscal_period: str | None = None,
    ) -> None:
        if source_id == target_id:
            return
        norm_type = normalize_relation_type(relation_type)
        rid = make_relation_id(source_id, norm_type, target_id)
        existing = rel_bucket.get(rid)
        if existing is None:
            rel_bucket[rid] = GraphRelation(
                relation_id=rid,
                source_id=source_id,
                target_id=target_id,
                relation_type=norm_type,
                description=description,
                weight=weight,
                doc_ids=[doc_id],
                parent_ids=[parent_id],
                fiscal_period=fiscal_period,
            )
            return
        new_parents = sorted(set(existing.parent_ids) | {parent_id})
        new_docs = sorted(set(existing.doc_ids) | {doc_id})
        best_desc = (
            description if len(description) > len(existing.description) else existing.description
        )
        rel_bucket[rid] = existing.model_copy(
            update={
                "description": best_desc,
                "weight": max(existing.weight, weight),
                "doc_ids": new_docs,
                "parent_ids": new_parents,
                "fiscal_period": existing.fiscal_period or fiscal_period,
            }
        )

    def extract_deterministic(
        self,
        doc: RawDocument,
        parents: list[ParentChunk],
    ) -> DocGraphPayload:
        """Fast, 100% deterministic structural + domain gazetteer graph extraction."""
        entities: dict[str, GraphEntity] = {}
        mentions: dict[tuple[str, str], GraphMention] = {}
        relations: dict[str, GraphRelation] = {}

        first_parent_id = parents[0].parent_id if parents else f"{doc.doc_id}::doc"
        meta = doc.metadata

        # 1. Document-level metadata entities (company, fiscal period, email lineage)
        primary_org: GraphEntity | None = None
        if meta.company:
            primary_org = self._merge_entity(
                entities, self.canonicalizer.canonicalize(meta.company)
            )
            mentions[(primary_org.entity_id, first_parent_id)] = GraphMention(
                entity_id=primary_org.entity_id,
                doc_id=doc.doc_id,
                parent_id=first_parent_id,
                surface_form=meta.company,
                confidence=1.0,
            )

        if meta.fiscal_period:
            fp_ent = self._merge_entity(
                entities,
                self.canonicalizer.canonicalize(meta.fiscal_period, entity_type="FISCAL_PERIOD"),
            )
            mentions[(fp_ent.entity_id, first_parent_id)] = GraphMention(
                entity_id=fp_ent.entity_id,
                doc_id=doc.doc_id,
                parent_id=first_parent_id,
                surface_form=meta.fiscal_period,
                confidence=1.0,
            )

        # Email sender / recipient / attachment lineage
        if meta.email_from or meta.email_to or meta.parent_email_doc_id:
            doc_node = self._merge_entity(
                entities,
                GraphEntity(
                    entity_id=make_entity_id("DOCUMENT", doc.doc_id),
                    name=meta.title or doc.doc_id,
                    entity_type="DOCUMENT",
                    description=f"{meta.doc_type or meta.file_format} document ({doc.doc_id}).",
                    aliases=[doc.doc_id.lower()],
                ),
            )
            mentions[(doc_node.entity_id, first_parent_id)] = GraphMention(
                entity_id=doc_node.entity_id,
                doc_id=doc.doc_id,
                parent_id=first_parent_id,
                surface_form=meta.title or doc.doc_id,
                confidence=1.0,
            )
            if meta.parent_email_doc_id:
                parent_email_node = self._merge_entity(
                    entities,
                    GraphEntity(
                        entity_id=make_entity_id("DOCUMENT", meta.parent_email_doc_id),
                        name=meta.parent_email_doc_id,
                        entity_type="DOCUMENT",
                        description="Parent email document.",
                        aliases=[meta.parent_email_doc_id.lower()],
                    ),
                )
                self._add_relation(
                    relations,
                    source_id=doc_node.entity_id,
                    relation_type="ATTACHED_TO",
                    target_id=parent_email_node.entity_id,
                    doc_id=doc.doc_id,
                    parent_id=first_parent_id,
                    description="Email attachment lineage.",
                    weight=1.2,
                )
            for addr in _EMAIL_ADDR_RE.findall(meta.email_from or ""):
                sender = self._merge_entity(
                    entities,
                    self.canonicalizer.canonicalize(addr, entity_type="PERSON"),
                )
                mentions[(sender.entity_id, first_parent_id)] = GraphMention(
                    entity_id=sender.entity_id,
                    doc_id=doc.doc_id,
                    parent_id=first_parent_id,
                    surface_form=addr,
                    confidence=1.0,
                )
                self._add_relation(
                    relations,
                    source_id=sender.entity_id,
                    relation_type="SENT_EMAIL",
                    target_id=doc_node.entity_id,
                    doc_id=doc.doc_id,
                    parent_id=first_parent_id,
                    description=f"Sent email {meta.email_subject or doc.doc_id}.",
                    weight=1.0,
                )
            for addr in _EMAIL_ADDR_RE.findall(meta.email_to or ""):
                recip = self._merge_entity(
                    entities,
                    self.canonicalizer.canonicalize(addr, entity_type="PERSON"),
                )
                mentions[(recip.entity_id, first_parent_id)] = GraphMention(
                    entity_id=recip.entity_id,
                    doc_id=doc.doc_id,
                    parent_id=first_parent_id,
                    surface_form=addr,
                    confidence=1.0,
                )
                self._add_relation(
                    relations,
                    source_id=doc_node.entity_id,
                    relation_type="SENT_TO",
                    target_id=recip.entity_id,
                    doc_id=doc.doc_id,
                    parent_id=first_parent_id,
                    description=f"Email addressed to {addr}.",
                    weight=0.9,
                )

        # 2. ParentChunk domain gazetteer scan + typed intra-parent relations
        title_mentions = self.canonicalizer.extract_catalog_mentions(meta.title)
        for ent, surface in title_mentions:
            merged = self._merge_entity(entities, ent)
            mentions[(merged.entity_id, first_parent_id)] = GraphMention(
                entity_id=merged.entity_id,
                doc_id=doc.doc_id,
                parent_id=first_parent_id,
                surface_form=surface,
                confidence=1.0,
            )

        for parent in parents:
            parent_hits = self.canonicalizer.extract_catalog_mentions(parent.text)
            parent_ents: list[GraphEntity] = []
            for ent, surface in parent_hits:
                merged = self._merge_entity(entities, ent)
                parent_ents.append(merged)
                mentions[(merged.entity_id, parent.parent_id)] = GraphMention(
                    entity_id=merged.entity_id,
                    doc_id=doc.doc_id,
                    parent_id=parent.parent_id,
                    surface_form=surface,
                    confidence=1.0,
                )

            # Anchor primary organization/regulator into every parent that mentions regulations/metrics/risks
            if (
                primary_org is not None
                and all(e.entity_id != primary_org.entity_id for e in parent_ents)
                and any(
                    e.entity_type
                    in {"REGULATION", "FINANCIAL_METRIC", "RISK_FACTOR", "PRODUCT_SEGMENT"}
                    for e in parent_ents
                )
            ):
                parent_ents.append(primary_org)
                mentions.setdefault(
                    (primary_org.entity_id, parent.parent_id),
                    GraphMention(
                        entity_id=primary_org.entity_id,
                        doc_id=doc.doc_id,
                        parent_id=parent.parent_id,
                        surface_form=primary_org.name,
                        confidence=0.8,
                    ),
                )

            # Emit bounded pairwise typed relations within this ParentChunk
            non_period = [e for e in parent_ents if e.entity_type != "FISCAL_PERIOD"][:12]
            for i in range(len(non_period)):
                for j in range(i + 1, len(non_period)):
                    inferred = _infer_deterministic_relation(non_period[i], non_period[j])
                    if inferred is None:
                        continue
                    src_id, rel_type, dst_id, weight = inferred
                    self._add_relation(
                        relations,
                        source_id=src_id,
                        relation_type=rel_type,
                        target_id=dst_id,
                        doc_id=doc.doc_id,
                        parent_id=parent.parent_id,
                        description=f"{non_period[i].name} - {rel_type.lower().replace('_', ' ')} - {non_period[j].name}",
                        weight=weight,
                        fiscal_period=meta.fiscal_period,
                    )

        return DocGraphPayload(
            doc_id=doc.doc_id,
            entities=list(entities.values()),
            mentions=list(mentions.values()),
            relations=list(relations.values()),
        )

    def _make_llm_cache_key(self, parent_text: str) -> str:
        digest = hashlib.sha256(" ".join(parent_text.split()).encode("utf-8")).hexdigest()
        return f"graph:{self.config.ontology_version}:{digest}:{self.model_version}"

    async def _aextract_parent_llm(
        self,
        parent: ParentChunk,
        sem: asyncio.Semaphore,
        stats: ExtractionStats,
    ) -> _LLMGraphExtraction | None:
        assert self.llm is not None
        cache_key = self._make_llm_cache_key(parent.text)
        if self.graph_store is not None:
            cached = self.graph_store.get_cached_extraction(cache_key)
            if cached is not None:
                stats.llm_cache_hits += 1
                try:
                    return _LLMGraphExtraction.model_validate_json(cached)
                except Exception:
                    pass

        stats.llm_cache_misses += 1
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You extract high-precision enterprise finance and regulatory knowledge graph "
                    "entities and directed relationships from a document passage.\n"
                    "Extract ONLY explicitly stated facts (max 10 entities, max 12 relations). "
                    "Use standard canonical names for organizations, regulators, regulations, "
                    "financial metrics, and risk factors.",
                ),
                (
                    "human",
                    "Document title: {title}\nCompany/Issuer: {company}\nFiscal period: {period}\n\n"
                    "Passage:\n{passage}",
                ),
            ]
        )
        async with sem:
            try:
                structured = self.llm.with_structured_output(_LLMGraphExtraction)
                chain = prompt | structured
                out = await chain.ainvoke(
                    {
                        "title": parent.metadata.title,
                        "company": parent.metadata.company or "Unknown",
                        "period": parent.metadata.fiscal_period or "Unknown",
                        "passage": parent.text[:3500],
                    }
                )
                if isinstance(out, _LLMGraphExtraction):
                    if self.graph_store is not None:
                        self.graph_store.set_cached_extraction(
                            cache_key,
                            self.model_version,
                            out.model_dump_json(),
                        )
                    return out
            except Exception as exc:
                stats.llm_failures += 1
                logger.warning("LLM graph extraction failed for %s: %s", parent.parent_id, exc)
        return None

    async def aextract_documents(
        self,
        docs: list[RawDocument],
        parents: list[ParentChunk],
    ) -> tuple[list[DocGraphPayload], ExtractionStats]:
        """Extract hybrid deterministic + optional async LLM graphs for all ``docs``."""
        stats = ExtractionStats()
        if not self.config.enabled or not docs:
            return [], stats

        parents_by_doc: dict[str, list[ParentChunk]] = {}
        for p in parents:
            parents_by_doc.setdefault(p.doc_id, []).append(p)

        sem = asyncio.Semaphore(max(1, self.config.max_concurrency))
        payloads: list[DocGraphPayload] = []

        for doc in docs:
            doc_parents = sorted(
                parents_by_doc.get(doc.doc_id, []),
                key=lambda p: p.parent_index,
            )
            if self.config.enable_deterministic_extraction:
                base = self.extract_deterministic(doc, doc_parents)
            else:
                base = DocGraphPayload(doc_id=doc.doc_id, entities=[], mentions=[], relations=[])

            entities_map: dict[str, GraphEntity] = {e.entity_id: e for e in base.entities}
            mentions_map: dict[tuple[str, str], GraphMention] = {
                (m.entity_id, m.parent_id): m for m in base.mentions
            }
            relations_map: dict[str, GraphRelation] = {r.relation_id: r for r in base.relations}

            if self.llm_enabled and doc_parents:
                selected_parents = doc_parents[: self.config.max_parents_for_llm_per_doc]
                llm_outputs = await asyncio.gather(
                    *(self._aextract_parent_llm(p, sem, stats) for p in selected_parents)
                )
                for parent, extracted in zip(selected_parents, llm_outputs, strict=True):
                    if extracted is None:
                        continue
                    stats.llm_parents_processed += 1
                    local_name_to_id: dict[str, str] = {}
                    for item in extracted.entities:
                        if not item.name.strip():
                            continue
                        canon = self.canonicalizer.canonicalize(
                            item.name,
                            entity_type=item.entity_type,
                            description=item.description,
                        )
                        merged = self._merge_entity(entities_map, canon)
                        local_name_to_id[item.name.strip().lower()] = merged.entity_id
                        mentions_map[(merged.entity_id, parent.parent_id)] = GraphMention(
                            entity_id=merged.entity_id,
                            doc_id=doc.doc_id,
                            parent_id=parent.parent_id,
                            surface_form=item.name.strip(),
                            confidence=0.95,
                        )

                    for rel in extracted.relations:
                        src_key = rel.source.strip().lower()
                        dst_key = rel.target.strip().lower()
                        src_id = local_name_to_id.get(src_key)
                        dst_id = local_name_to_id.get(dst_key)
                        if not src_id and rel.source.strip():
                            src_ent = self._merge_entity(
                                entities_map, self.canonicalizer.canonicalize(rel.source)
                            )
                            src_id = src_ent.entity_id
                        if not dst_id and rel.target.strip():
                            dst_ent = self._merge_entity(
                                entities_map, self.canonicalizer.canonicalize(rel.target)
                            )
                            dst_id = dst_ent.entity_id
                        if src_id and dst_id:
                            self._add_relation(
                                relations_map,
                                source_id=src_id,
                                relation_type=rel.relation_type,
                                target_id=dst_id,
                                doc_id=doc.doc_id,
                                parent_id=parent.parent_id,
                                description=rel.description,
                                weight=1.25,
                                fiscal_period=doc.metadata.fiscal_period,
                            )

            stats.docs_processed += 1
            payloads.append(
                DocGraphPayload(
                    doc_id=doc.doc_id,
                    entities=list(entities_map.values()),
                    mentions=list(mentions_map.values()),
                    relations=list(relations_map.values()),
                )
            )
        return payloads, stats

    def extract_documents(
        self,
        docs: list[RawDocument],
        parents: list[ParentChunk],
    ) -> tuple[list[DocGraphPayload], ExtractionStats]:
        """Synchronous wrapper for deterministic + optional LLM extraction."""
        if not self.llm_enabled:
            stats = ExtractionStats()
            if not self.config.enabled or not docs:
                return [], stats
            parents_by_doc: dict[str, list[ParentChunk]] = {}
            for p in parents:
                parents_by_doc.setdefault(p.doc_id, []).append(p)
            payloads: list[DocGraphPayload] = []
            for doc in docs:
                doc_parents = sorted(
                    parents_by_doc.get(doc.doc_id, []),
                    key=lambda p: p.parent_index,
                )
                payloads.append(
                    self.extract_deterministic(doc, doc_parents)
                    if self.config.enable_deterministic_extraction
                    else DocGraphPayload(doc_id=doc.doc_id, entities=[], mentions=[], relations=[])
                )
                stats.docs_processed += 1
            return payloads, stats

        return asyncio.run(self.aextract_documents(docs, parents))
