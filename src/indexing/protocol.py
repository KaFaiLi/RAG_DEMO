"""Typed Protocol contract for hybrid dense+sparse vector store backends."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from src.schemas import ChildChunk, RetrievalFilter


@runtime_checkable
class HybridVectorStore(Protocol):
    """Backend-agnostic protocol for hybrid dense+sparse retrieval & lifecycle operations."""

    def ensure_collection(
        self,
        recreate: bool = False,
        collection_name_override: str | None = None,
    ) -> None: ...

    def upsert_chunks(
        self,
        chunks: list[ChildChunk],
        batch_size: int = 128,
        collection_name_override: str | None = None,
    ) -> int: ...

    def delete_by_doc_ids(
        self,
        doc_ids: list[str],
        batch_size: int = 200,
        collection_name_override: str | None = None,
    ) -> None: ...

    def search_dense(
        self,
        query_vector: list[float],
        top_k: int = 100,
        filters: RetrievalFilter | None = None,
    ) -> list[dict[str, Any]]: ...

    def search_sparse(
        self,
        query_text: str,
        top_k: int = 100,
        filters: RetrievalFilter | None = None,
    ) -> list[dict[str, Any]]: ...

    def search_hybrid(
        self,
        query_vector: list[float],
        query_text: str,
        top_k: int = 100,
        filters: RetrievalFilter | None = None,
    ) -> list[dict[str, Any]]: ...

    def search_grouped(
        self,
        query_vector: list[float] | None,
        query_text: str,
        mode: str = "hybrid",
        group_size: int = 2,
        limit: int = 20,
        filters: RetrievalFilter | None = None,
    ) -> list[dict[str, Any]]: ...

    def begin_staged_collection(self) -> str: ...

    def promote_staged_collection(self, staging_name: str) -> None: ...

    def abort_staged_collection(self, staging_name: str) -> None: ...

    def collection_exists(self) -> bool: ...

    def count(self) -> int: ...

    def close(self) -> None: ...
