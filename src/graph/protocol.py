"""Typed Protocol contract for knowledge graph storage backends (SQLite default, Neo4j-ready)."""

from __future__ import annotations

from collections.abc import Set as AbstractSet
from typing import Protocol, runtime_checkable

import networkx as nx

from src.schemas import (
    EntityType,
    GraphCommunity,
    GraphEntity,
    GraphMention,
    GraphRelation,
)


@runtime_checkable
class GraphStore(Protocol):
    """Backend-agnostic protocol for entity/relation storage, traversal, communities & provenance."""

    @property
    def revision(self) -> int: ...

    def clear(self) -> None: ...

    def upsert_document_graph(
        self,
        doc_id: str,
        entities: list[GraphEntity],
        mentions: list[GraphMention],
        relations: list[GraphRelation],
    ) -> None: ...

    def delete_documents(self, doc_ids: list[str]) -> int: ...

    def get_entity(self, entity_id: str) -> GraphEntity | None: ...

    def get_entities(
        self,
        entity_ids: list[str],
        allowed_doc_ids: AbstractSet[str] | None = None,
    ) -> dict[str, GraphEntity]: ...

    def list_entities(self, entity_type: EntityType | None = None) -> list[GraphEntity]: ...

    def resolve_entities(
        self,
        query: str,
        entity_type: EntityType | None = None,
        query_vector: list[float] | None = None,
        top_k: int = 8,
        allowed_doc_ids: AbstractSet[str] | None = None,
    ) -> list[tuple[GraphEntity, float]]: ...

    def get_neighbors(
        self,
        entity_ids: list[str],
        relation_types: list[str] | None = None,
        hops: int = 1,
        max_edges: int = 40,
        allowed_doc_ids: AbstractSet[str] | None = None,
    ) -> tuple[list[GraphEntity], list[GraphRelation]]: ...

    def find_shortest_path(
        self,
        source_id: str,
        target_id: str,
        max_hops: int = 3,
        allowed_doc_ids: AbstractSet[str] | None = None,
    ) -> tuple[list[GraphEntity], list[GraphRelation]]: ...

    def get_provenance_for_entities(
        self,
        entity_ids: list[str],
        allowed_doc_ids: AbstractSet[str] | None = None,
    ) -> list[tuple[str, str, str, float]]: ...

    def update_entity_embeddings(
        self,
        embeddings: dict[str, list[float]],
        model_version: str,
    ) -> None: ...

    def replace_communities(
        self,
        communities: list[GraphCommunity],
        embeddings: dict[str, list[float]] | None = None,
        model_version: str = "",
    ) -> None: ...

    def search_communities(
        self,
        query: str,
        level: int | None = None,
        query_vector: list[float] | None = None,
        top_k: int = 6,
        allowed_doc_ids: AbstractSet[str] | None = None,
        require_subset: bool = False,
    ) -> list[tuple[GraphCommunity, float]]: ...

    def get_cached_extraction(self, cache_key: str) -> str | None: ...

    def set_cached_extraction(
        self, cache_key: str, model_version: str, payload_json: str
    ) -> None: ...

    def export_networkx(self, exclude_types: set[str] | None = None) -> nx.Graph: ...

    def get_graph_stats(self) -> dict[str, int]: ...

    def close(self) -> None: ...
