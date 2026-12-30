"""Typed Protocol contracts for hybrid vector stores and parent/document KV stores."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from src.indexing.bm25 import BM25SparseEncoder
from src.schemas import (
    ChildChunk,
    DocumentMetadata,
    ImageAsset,
    ParentChunk,
    RawDocument,
    RetrievalFilter,
)


@runtime_checkable
class HybridVectorStore(Protocol):
    """Backend-agnostic protocol for hybrid dense+sparse retrieval & lifecycle operations."""

    bm25: BM25SparseEncoder

    def ensure_collection(
        self,
        recreate: bool = False,
        collection_name_override: str | None = None,
    ) -> None: ...

    def upsert_chunks(
        self,
        chunks: list[ChildChunk],
        batch_size: int | None = None,
        collection_name_override: str | None = None,
        *,
        wait: bool = True,
        skip_delete_existing: bool = False,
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
        extra_sparse_query: str | None = None,
    ) -> list[dict[str, Any]]: ...

    def search_hybrid(
        self,
        query_vector: list[float],
        query_text: str,
        top_k: int = 100,
        filters: RetrievalFilter | None = None,
        extra_sparse_query: str | None = None,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
    ) -> list[dict[str, Any]]: ...

    def search_grouped(
        self,
        query_vector: list[float] | None,
        query_text: str,
        mode: str = "hybrid",
        group_size: int = 2,
        limit: int = 20,
        filters: RetrievalFilter | None = None,
        extra_sparse_query: str | None = None,
    ) -> list[dict[str, Any]]: ...

    def begin_staged_collection(self) -> str: ...

    def promote_staged_collection(
        self,
        staging_name: str,
        *,
        drop_old: bool = True,
    ) -> str | None: ...

    def rollback_alias(self, previous_target: str | None, failed_staging: str) -> None: ...

    def drop_collection(self, collection_name: str) -> None: ...

    def abort_staged_collection(self, staging_name: str) -> None: ...

    def begin_bulk_load(self, collection_name_override: str | None = None) -> None: ...

    def end_bulk_load(self, collection_name_override: str | None = None) -> None: ...

    def list_orphaned_staging_collections(self) -> list[str]: ...

    def cleanup_orphaned_staging_collections(self, keep: set[str] | None = None) -> list[str]: ...

    def collection_exists(self) -> bool: ...

    def count(self) -> int: ...

    def close(self) -> None: ...


@runtime_checkable
class ParentStoreProtocol(Protocol):
    """Backend-agnostic protocol for parent chunk hydration, catalog FTS, delta state & KV."""

    def clear(self, *, vacuum: bool = False) -> None: ...

    def replace_all(
        self,
        docs: list[RawDocument],
        parents: list[ParentChunk],
        *,
        doc_hashes: dict[str, str] | None = None,
        chunk_counts: dict[str, int] | None = None,
        source_records: dict[str, tuple[str, str, list[str]]] | None = None,
        kv_items: dict[str, dict[str, Any]] | None = None,
        vacuum: bool = False,
    ) -> None: ...

    def upsert_document_batch(
        self,
        docs: list[RawDocument],
        parents: list[ParentChunk],
        *,
        doc_hashes: dict[str, str] | None = None,
        chunk_counts: dict[str, int] | None = None,
        empty_doc_ids: list[str] | None = None,
        source_records: dict[str, tuple[str, str, list[str]]] | None = None,
    ) -> None: ...

    def upsert_documents(
        self,
        docs: list[RawDocument],
        doc_hashes: dict[str, str] | None = None,
        chunk_counts: dict[str, int] | None = None,
    ) -> None: ...

    def upsert_parents(self, parents: list[ParentChunk]) -> None: ...

    def delete_parents_for_docs(self, doc_ids: list[str]) -> None: ...

    def get_doc_hashes(self) -> dict[str, str | None]: ...

    def delete_documents(self, doc_ids: list[str]) -> int: ...

    def get_parents(self, parent_ids: list[str]) -> dict[str, ParentChunk]: ...

    def get_neighbor_parents(
        self,
        doc_id: str,
        parent_index: int,
        window: int = 1,
    ) -> list[ParentChunk]: ...

    def search_documents_fts(self, query: str, limit: int = 20) -> list[dict[str, object]]: ...

    def list_documents(
        self,
        file_format: str | None = None,
        company: str | None = None,
    ) -> list[dict[str, object]]: ...

    def get_document_images(self, doc_id_or_name: str) -> list[ImageAsset]: ...

    def get_document_metadata(
        self,
        doc_ids: list[str] | None = None,
    ) -> dict[str, DocumentMetadata]: ...

    def get_image_by_id(self, image_id: str) -> ImageAsset | None: ...

    def get_source_file_records(self) -> dict[str, tuple[str, str, list[str]]]: ...

    def upsert_source_file_records(
        self,
        records: dict[str, tuple[str, str, list[str]]],
    ) -> None: ...

    def delete_source_file_records(self, source_paths: list[str]) -> int: ...

    def get_kv(self, key: str) -> dict[str, Any] | None: ...

    def set_kv(self, key: str, value: dict[str, Any]) -> None: ...

    def get_stats(self) -> dict[str, int]: ...

    def maintenance(self, *, vacuum: bool = False) -> None: ...

    def close(self) -> None: ...
