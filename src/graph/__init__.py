"""Enterprise Finance Knowledge Graph package (storage, canonicalization, extraction, communities)."""

from __future__ import annotations

from src.graph.canonicalizer import EntityCanonicalizer, make_entity_id, make_relation_id
from src.graph.communities import CommunityBuilder
from src.graph.extractor import HybridGraphExtractor
from src.graph.protocol import GraphStore
from src.graph.store import SQLiteGraphStore

__all__ = [
    "CommunityBuilder",
    "EntityCanonicalizer",
    "GraphStore",
    "HybridGraphExtractor",
    "SQLiteGraphStore",
    "make_entity_id",
    "make_relation_id",
]
