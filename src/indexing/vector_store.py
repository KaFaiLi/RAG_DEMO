"""Qdrant dual-index vector store (Dense HNSW + Sparse BM25 + pre-filtering + grouping)."""

from __future__ import annotations

import logging
import os
import uuid
from datetime import date
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from src.config import VectorStoreConfig
from src.indexing.bm25 import BM25SparseEncoder
from src.schemas import ChildChunk, DocumentMetadata, RetrievalFilter

logger = logging.getLogger(__name__)

_NAMESPACE = uuid.UUID("6f7a0b6c-8c1d-4d9f-a4c9-2c7b1e3f5a90")
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"


def child_id_to_uuid(child_id: str) -> str:
    """Deterministic UUID5 so re-indexing the same chunk is strictly idempotent."""
    return str(uuid.uuid5(_NAMESPACE, child_id))


def _date_to_ordinal(d: date | None) -> int | None:
    return d.toordinal() if d is not None else None


def _distance_from_name(name: str) -> models.Distance:
    mapping = {
        "cosine": models.Distance.COSINE,
        "dot": models.Distance.DOT,
        "euclid": models.Distance.EUCLID,
    }
    return mapping.get(name.lower(), models.Distance.COSINE)


def build_qdrant_filter(flt: RetrievalFilter | None) -> models.Filter | None:
    """Translate ``RetrievalFilter`` into Qdrant pre-filter conditions executed before ANN."""
    if flt is None or flt.is_empty():
        return None

    must: list[models.Condition] = []
    if flt.doc_types:
        must.append(models.FieldCondition(key="doc_type", match=models.MatchAny(any=flt.doc_types)))
    if flt.file_formats:
        must.append(
            models.FieldCondition(
                key="file_format",
                match=models.MatchAny(any=[f.lower() for f in flt.file_formats]),
            )
        )
    if flt.companies:
        must.append(models.FieldCondition(key="company", match=models.MatchAny(any=flt.companies)))
    if flt.fiscal_periods:
        must.append(
            models.FieldCondition(
                key="fiscal_period", match=models.MatchAny(any=flt.fiscal_periods)
            )
        )
    if flt.doc_ids:
        must.append(models.FieldCondition(key="doc_id", match=models.MatchAny(any=flt.doc_ids)))
    if flt.has_tables is not None:
        must.append(
            models.FieldCondition(key="has_tables", match=models.MatchValue(value=flt.has_tables))
        )
    if flt.has_images is not None:
        must.append(
            models.FieldCondition(key="has_images", match=models.MatchValue(value=flt.has_images))
        )
    if flt.date_from is not None or flt.date_to is not None:
        must.append(
            models.FieldCondition(
                key="doc_date_ordinal",
                range=models.Range(
                    gte=_date_to_ordinal(flt.date_from),
                    lte=_date_to_ordinal(flt.date_to),
                ),
            )
        )
    return models.Filter(must=must) if must else None


class QdrantHybridStore:
    """Hybrid Dense + Sparse (BM25) store backed by local-disk or remote Qdrant."""

    def __init__(
        self,
        config: VectorStoreConfig,
        vector_dim: int,
        bm25_encoder: BM25SparseEncoder,
        storage_path: Path | None = None,
    ) -> None:
        self.config = config
        self.collection_name = config.collection_name
        self.vector_dim = vector_dim
        self.bm25 = bm25_encoder

        if config.url:
            self.client = QdrantClient(
                url=config.url,
                api_key=os.getenv("QDRANT_API_KEY") or None,
            )
        else:
            path = storage_path or Path(config.storage_path)
            path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(path))

    def ensure_collection(self, recreate: bool = False) -> None:
        exists = self.client.collection_exists(self.collection_name)
        if exists and recreate:
            self.client.delete_collection(self.collection_name)
            exists = False

        if exists:
            # Verify vector dimension matches current embedding model; raise clearly if mismatched.
            info = self.client.get_collection(self.collection_name)
            dense_cfg = info.config.params.vectors
            if isinstance(dense_cfg, dict) and DENSE_VECTOR_NAME in dense_cfg:
                existing_dim = dense_cfg[DENSE_VECTOR_NAME].size
                if existing_dim != self.vector_dim:
                    raise ValueError(
                        f"Existing Qdrant collection '{self.collection_name}' has dense dim "
                        f"{existing_dim}, but current embedder produces {self.vector_dim}. "
                        "Re-run ingestion with --reset or use a different collection_name."
                    )
            return

        hnsw_config = models.HnswConfigDiff(
            m=self.config.hnsw_m,
            ef_construct=self.config.hnsw_ef_construction,
        )
        quantization_config = None
        if self.config.index_type == "ivf_pq":
            # For >10M vectors on remote Qdrant/Milvus, apply product quantization compression.
            quantization_config = models.ProductQuantization(
                product=models.ProductQuantizationConfig(
                    compression=models.CompressionRatio.X16,
                    always_ram=False,
                )
            )

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=self.vector_dim,
                    distance=_distance_from_name(self.config.distance),
                    hnsw_config=hnsw_config,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(),
            },
            quantization_config=quantization_config,
        )
        logger.info(
            "Created Qdrant collection '%s' (dim=%d, index_type=%s, hnsw_m=%d, ef_construct=%d)",
            self.collection_name,
            self.vector_dim,
            self.config.index_type,
            self.config.hnsw_m,
            self.config.hnsw_ef_construction,
        )

    def delete_by_doc_ids(self, doc_ids: list[str]) -> None:
        if not doc_ids or not self.client.collection_exists(self.collection_name):
            return
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id",
                            match=models.MatchAny(any=doc_ids),
                        )
                    ]
                )
            ),
        )

    def upsert_chunks(self, chunks: list[ChildChunk], batch_size: int = 128) -> int:
        """Idempotently upsert ``ChildChunk`` points (dense + sparse BM25 + payload)."""
        if not chunks:
            return 0
        self.ensure_collection(recreate=False)
        # Clean previous chunks belonging to the same doc_ids so deleted sections don't linger.
        doc_ids = sorted({c.doc_id for c in chunks})
        self.delete_by_doc_ids(doc_ids)

        points: list[models.PointStruct] = []
        for ch in chunks:
            if ch.dense_vector is None:
                raise ValueError(f"Chunk {ch.child_id} is missing dense_vector")
            sparse_map = ch.sparse_vector
            if sparse_map is None:
                sparse_map = self.bm25.encode_document(ch.text)

            indices = list(sparse_map.keys())
            values = [float(sparse_map[i]) for i in indices]

            meta_payload = ch.metadata.model_dump(mode="json")
            payload: dict[str, Any] = {
                **meta_payload,
                "child_id": ch.child_id,
                "parent_id": ch.parent_id,
                "doc_id": ch.doc_id,
                "text": ch.text,
                "token_count": ch.token_count,
                "doc_date_ordinal": _date_to_ordinal(ch.metadata.doc_date),
            }

            points.append(
                models.PointStruct(
                    id=child_id_to_uuid(ch.child_id),
                    vector={
                        DENSE_VECTOR_NAME: ch.dense_vector,
                        SPARSE_VECTOR_NAME: models.SparseVector(
                            indices=indices,
                            values=values,
                        ),
                    },
                    payload=payload,
                )
            )

        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[i : i + batch_size],
                wait=True,
            )
        return len(points)

    @staticmethod
    def _point_to_hit(point: models.ScoredPoint) -> dict[str, Any]:
        payload = dict(point.payload or {})
        meta_keys = set(DocumentMetadata.model_fields.keys())
        meta_dict = {k: payload[k] for k in meta_keys if k in payload}
        metadata = DocumentMetadata.model_validate(meta_dict)
        return {
            "child_id": str(payload.get("child_id", point.id)),
            "parent_id": str(payload.get("parent_id", "")),
            "doc_id": str(payload.get("doc_id", metadata.doc_id)),
            "child_text": str(payload.get("text", "")),
            "score": float(point.score),
            "metadata": metadata,
        }

    def search_dense(
        self,
        query_vector: list[float],
        top_k: int = 100,
        filters: RetrievalFilter | None = None,
    ) -> list[dict[str, Any]]:
        q_filter = build_qdrant_filter(filters)
        search_params = (
            models.SearchParams(hnsw_ef=self.config.hnsw_ef) if self.config.url else None
        )
        resp = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            using=DENSE_VECTOR_NAME,
            query_filter=q_filter,
            search_params=search_params,
            limit=top_k,
            with_payload=True,
        )
        return [self._point_to_hit(pt) for pt in resp.points]

    def search_sparse(
        self,
        query_text: str,
        top_k: int = 100,
        filters: RetrievalFilter | None = None,
    ) -> list[dict[str, Any]]:
        sparse_map = self.bm25.encode_query(query_text)
        if not sparse_map:
            return []
        q_filter = build_qdrant_filter(filters)
        indices = list(sparse_map.keys())
        values = [float(sparse_map[i]) for i in indices]
        resp = self.client.query_points(
            collection_name=self.collection_name,
            query=models.SparseVector(indices=indices, values=values),
            using=SPARSE_VECTOR_NAME,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        return [self._point_to_hit(pt) for pt in resp.points]

    def count(self) -> int:
        if not self.client.collection_exists(self.collection_name):
            return 0
        return int(self.client.count(self.collection_name, exact=True).count)

    def close(self) -> None:
        self.client.close()
