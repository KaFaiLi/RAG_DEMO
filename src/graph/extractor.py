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
_CITATION_HEADER_RE = re.compile(r"^\[[^\n]{1,200}\]\n")
_HEADING_LINE_RE = re.compile(r"^#{1,3}\s+\S")
_LIST_ITEM_RE = re.compile(r"^\s*(?:\d+[.)]|[-*•])\s+")
_SUBJECT_ENTITY_TYPES: frozenset[str] = frozenset({"ORGANIZATION", "REGULATOR", "PERSON"})
_TOPIC_ENTITY_TYPES: frozenset[str] = frozenset(
    {"REGULATION", "FINANCIAL_METRIC", "RISK_FACTOR", "PRODUCT_SEGMENT"}
)


@dataclass(frozen=True)
class _TextScope:
    """Structural sub-unit of a ParentChunk with optional active heading context."""

    heading_text: str
    body_text: str


def _is_markdown_table_line(line: str) -> bool:
    stripped = line.strip()
    return len(stripped) >= 2 and stripped.startswith("|") and stripped.endswith("|")


def _split_prose_block(heading: str, lines: list[str]) -> list[_TextScope]:
    """Split a prose block into item scopes when it is a substantial multi-item list."""
    block_text = "\n".join(lines).strip()
    if not block_text:
        return []

    intro_lines: list[str] = []
    items: list[list[str]] = []
    for line in lines:
        if _LIST_ITEM_RE.match(line):
            items.append([line])
        elif items:
            items[-1].append(line)
        else:
            intro_lines.append(line)

    item_texts = ["\n".join(item).strip() for item in items]
    if len(item_texts) >= 2 and sum(1 for item in item_texts if len(item) >= 40) >= 2:
        intro = "\n".join(intro_lines).strip()
        scopes: list[_TextScope] = []
        if intro and len(intro) <= 240:
            for item_text in item_texts:
                scopes.append(_TextScope(heading_text=heading, body_text=f"{intro}\n{item_text}"))
            return scopes
        if intro:
            scopes.append(_TextScope(heading_text=heading, body_text=intro))
        for item_text in item_texts:
            scopes.append(_TextScope(heading_text=heading, body_text=item_text))
        return scopes

    return [_TextScope(heading_text=heading, body_text=block_text)]


def _partition_parent_scopes(text: str) -> list[_TextScope]:
    """Deterministically partition a ParentChunk into structural co-occurrence scopes."""
    cleaned = text.replace("\r\n", "\n").lstrip("\n")
    cleaned = _CITATION_HEADER_RE.sub("", cleaned, count=1)
    if not cleaned.strip():
        return []

    sections: list[tuple[str, list[str]]] = []
    current_heading = ""
    current_lines: list[str] = []
    for line in cleaned.split("\n"):
        if _HEADING_LINE_RE.match(line):
            if current_heading or any(ln.strip() for ln in current_lines):
                sections.append((current_heading, current_lines))
            current_heading = line.lstrip("#").strip()
            current_lines = []
        else:
            current_lines.append(line)
    if current_heading or any(ln.strip() for ln in current_lines):
        sections.append((current_heading, current_lines))

    scopes: list[_TextScope] = []
    for heading, body_lines in sections:
        if not any(ln.strip() for ln in body_lines):
            if heading:
                scopes.append(_TextScope(heading_text="", body_text=heading))
            continue

        blocks: list[tuple[str, list[str]]] = []
        block_kind: str | None = None
        block_lines: list[str] = []
        for line in body_lines:
            if not line.strip():
                if block_kind is not None and block_lines:
                    blocks.append((block_kind, block_lines))
                    block_kind = None
                    block_lines = []
                continue
            line_kind = "table" if _is_markdown_table_line(line) else "prose"
            if block_kind is not None and block_kind != line_kind:
                blocks.append((block_kind, block_lines))
                block_lines = []
            block_kind = line_kind
            block_lines.append(line)
        if block_kind is not None and block_lines:
            blocks.append((block_kind, block_lines))

        idx = 0
        while idx < len(blocks):
            kind, lines = blocks[idx]
            if kind == "prose" and idx + 1 < len(blocks) and blocks[idx + 1][0] == "table":
                caption = "\n".join(lines).strip()
                if len(caption) <= 240 and caption.endswith((":", "：")):
                    table_text = "\n".join(blocks[idx + 1][1]).strip()
                    scopes.append(
                        _TextScope(heading_text=heading, body_text=f"{caption}\n{table_text}")
                    )
                    idx += 2
                    continue
            if kind == "table":
                table_text = "\n".join(lines).strip()
                if table_text:
                    scopes.append(_TextScope(heading_text=heading, body_text=table_text))
            else:
                scopes.extend(_split_prose_block(heading, lines))
            idx += 1

    return scopes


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
            scopes = _partition_parent_scopes(parent.text)
            for scope in scopes:
                heading_hits = (
                    self.canonicalizer.extract_catalog_mentions(scope.heading_text)
                    if scope.heading_text
                    else []
                )
                body_hits = self.canonicalizer.extract_catalog_mentions(scope.body_text)

                body_ents: list[GraphEntity] = []
                body_seen: set[str] = set()
                for ent, surface in body_hits:
                    merged = self._merge_entity(entities, ent)
                    mentions[(merged.entity_id, parent.parent_id)] = GraphMention(
                        entity_id=merged.entity_id,
                        doc_id=doc.doc_id,
                        parent_id=parent.parent_id,
                        surface_form=surface,
                        confidence=1.0,
                    )
                    if merged.entity_type != "FISCAL_PERIOD" and merged.entity_id not in body_seen:
                        body_seen.add(merged.entity_id)
                        body_ents.append(merged)
                body_ents = body_ents[: self.config.max_entities_per_scope]

                heading_ents: list[GraphEntity] = []
                heading_seen: set[str] = set()
                for ent, surface in heading_hits:
                    merged = self._merge_entity(entities, ent)
                    mentions[(merged.entity_id, parent.parent_id)] = GraphMention(
                        entity_id=merged.entity_id,
                        doc_id=doc.doc_id,
                        parent_id=parent.parent_id,
                        surface_form=surface,
                        confidence=1.0,
                    )
                    if (
                        merged.entity_type != "FISCAL_PERIOD"
                        and merged.entity_id not in body_seen
                        and merged.entity_id not in heading_seen
                    ):
                        heading_seen.add(merged.entity_id)
                        heading_ents.append(merged)
                heading_ents = heading_ents[:4]

                # Emit bounded pairwise typed relations within this structural scope body
                for i in range(len(body_ents)):
                    for j in range(i + 1, len(body_ents)):
                        inferred = _infer_deterministic_relation(body_ents[i], body_ents[j])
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
                            description=(
                                f"{body_ents[i].name} - "
                                f"{rel_type.lower().replace('_', ' ')} - "
                                f"{body_ents[j].name}"
                            ),
                            weight=weight,
                            fiscal_period=meta.fiscal_period,
                        )

                # Emit typed relations from section heading entities to body entities
                for h_ent in heading_ents:
                    for b_ent in body_ents:
                        inferred = _infer_deterministic_relation(h_ent, b_ent)
                        if inferred is None:
                            continue
                        src_id, rel_type, dst_id, weight = inferred
                        if rel_type == "CO_MENTIONED_WITH":
                            continue
                        self._add_relation(
                            relations,
                            source_id=src_id,
                            relation_type=rel_type,
                            target_id=dst_id,
                            doc_id=doc.doc_id,
                            parent_id=parent.parent_id,
                            description=(
                                f"{h_ent.name} - "
                                f"{rel_type.lower().replace('_', ' ')} - "
                                f"{b_ent.name}"
                            ),
                            weight=round(weight * 0.85, 4),
                            fiscal_period=meta.fiscal_period,
                        )

                # Calibrated subjectless primary_org anchoring
                has_explicit_subject = any(
                    e.entity_type in _SUBJECT_ENTITY_TYPES for e in (*body_ents, *heading_ents)
                )
                has_topic_entity = any(e.entity_type in _TOPIC_ENTITY_TYPES for e in body_ents)
                if primary_org is not None and not has_explicit_subject and has_topic_entity:
                    mentions.setdefault(
                        (primary_org.entity_id, parent.parent_id),
                        GraphMention(
                            entity_id=primary_org.entity_id,
                            doc_id=doc.doc_id,
                            parent_id=parent.parent_id,
                            surface_form=primary_org.name,
                            confidence=self.config.primary_org_anchor_confidence,
                        ),
                    )
                    for b_ent in body_ents:
                        inferred = _infer_deterministic_relation(primary_org, b_ent)
                        if inferred is None:
                            continue
                        src_id, rel_type, dst_id, weight = inferred
                        if rel_type == "CO_MENTIONED_WITH":
                            continue
                        self._add_relation(
                            relations,
                            source_id=src_id,
                            relation_type=rel_type,
                            target_id=dst_id,
                            doc_id=doc.doc_id,
                            parent_id=parent.parent_id,
                            description=(
                                f"{primary_org.name} - "
                                f"{rel_type.lower().replace('_', ' ')} - "
                                f"{b_ent.name}"
                            ),
                            weight=round(
                                weight * self.config.primary_org_anchor_edge_weight_scale,
                                4,
                            ),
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
