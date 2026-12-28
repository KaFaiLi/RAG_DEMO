"""Qdrant dual-index vector store (Dense HNSW + Sparse Modifier.IDF BM25, fusion, grouping & aliases)."""

from __future__ import annotations

import logging
import os
import re
import uuid
from datetime import UTC, date, datetime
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

# Canonical company name -> normalized aliases (aligned with metadata_extractor._COMPANY_RULES)
_COMPANY_CANONICAL_ALIASES: dict[str, tuple[str, ...]] = {
    "Microsoft": ("microsoft", "msft"),
    "Apple": ("apple", "aapl"),
    "Berkshire Hathaway": ("berkshire hathaway", "brk", "berkshire"),
    "BlackRock": ("blackrock", "blk"),
    "Visa": ("visa", "v"),
    "Mastercard": ("mastercard", "ma"),
    "American Express": ("american express", "axp", "amex"),
    "Charles Schwab": ("charles schwab", "schw", "schwab"),
    "S&P Global": ("s&p global", "spgi", "s&p"),
    "Moody's": ("moody's", "mco", "moodys", "moody"),
    "NVIDIA": ("nvidia", "nvda"),
    "Alphabet": ("alphabet", "googl", "goog", "google"),
    "Federal Reserve": ("federal reserve", "fed", "frb"),
    "FDIC": ("fdic",),
    "HKMA": ("hkma", "hong kong monetary authority"),
    "Bank of England PRA": ("bank of england pra", "boe", "pra", "bank of england"),
    "European Banking Authority": ("european banking authority", "eba"),
    "UK FCA": ("uk fca", "fca", "financial conduct authority"),
    "U.S. Treasury FSOC": ("u.s. treasury fsoc", "fsoc"),
    "UK Dept for Business & Trade": ("uk dept for business & trade", "dbt"),
    "UK Insolvency Service": ("uk insolvency service", "insolvency service"),
    "HM Treasury OFSI": ("hm treasury ofsi", "ofsi"),
    "HM Treasury": ("hm treasury", "hmt"),
    "BIS Basel Committee": ("bis basel committee", "bis", "bcbs", "basel committee"),
    "U.S. SEC": ("u.s. sec", "sec", "securities and exchange commission"),
    "World Bank": ("world bank", "worldbank", "owid"),
}

_ALIAS_TO_GROUP: dict[str, list[str]] = {}
for _canonical, _aliases in _COMPANY_CANONICAL_ALIASES.items():
    _group = list(dict.fromkeys([_canonical.lower(), *_aliases]))
    for _alias in _group:
        _ALIAS_TO_GROUP[_alias] = _group

_Q_FY_RE = re.compile(r"^(q[1-4])\s*(fy\d{2,4})$", re.IGNORECASE)


def child_id_to_uuid(child_id: str) -> str:
    """Deterministic UUID5 so re-indexing the same chunk is strictly idempotent."""
    return str(uuid.uuid5(_NAMESPACE, child_id))


def _date_to_ordinal(d: date | None) -> int | None:
    return d.toordinal() if d is not None else None


def normalize_filter_value(value: str | None) -> str | None:
    """Lowercase and collapse whitespace for case-insensitive payload pre-filtering."""
    if value is None:
        return None
    cleaned = " ".join(value.strip().lower().split())
    return cleaned or None


def normalize_fiscal_period_key(value: str | None) -> str | None:
    """Normalize fiscal period labels (e.g. ``'Q4 FY26'`` -> ``'fy26 q4'``)."""
    norm = normalize_filter_value(value)
    if norm is None:
        return None
    norm = re.sub(r"[\s_]+", " ", norm)
    if m := _Q_FY_RE.match(norm):
        return f"{m.group(2)} {m.group(1)}"
    return norm


def company_aliases_for(company: str | None) -> list[str]:
    """Return normalized canonical + ticker/short aliases for ``company``."""
    norm = normalize_filter_value(company)
    if norm is None:
        return []
    return list(_ALIAS_TO_GROUP.get(norm, [norm]))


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
        norm_types = [v for dt in flt.doc_types if (v := normalize_filter_value(dt)) is not None]
        if norm_types:
            must.append(
                models.FieldCondition(key="doc_type_norm", match=models.MatchAny(any=norm_types))
            )
    if flt.file_formats:
        norm_fmts = [f.strip().lower() for f in flt.file_formats if f.strip()]
        if norm_fmts:
            must.append(
                models.FieldCondition(
                    key="file_format",
                    match=models.MatchAny(any=norm_fmts),
                )
            )
    if flt.companies:
        norm_companies = [
            v for comp in flt.companies if (v := normalize_filter_value(comp)) is not None
        ]
        if norm_companies:
            must.append(
                models.FieldCondition(
                    key="company_aliases",
                    match=models.MatchAny(any=norm_companies),
                )
            )
    if flt.fiscal_periods:
        norm_periods = [
            v for fp in flt.fiscal_periods if (v := normalize_fiscal_period_key(fp)) is not None
        ]
        if norm_periods:
            must.append(
                models.FieldCondition(
                    key="fiscal_period_norm",
                    match=models.MatchAny(any=norm_periods),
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
    """Hybrid Dense + Sparse (Modifier.IDF BM25) store backed by local-disk or remote Qdrant."""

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

    # ------------------------------------------------------------------ internal helpers
    def _delete_collection_clean(self, name: str) -> None:
        """Close local collection handle before deleting so Windows releases storage.sqlite."""
        local = getattr(self.client, "_client", None)
        collections = getattr(local, "collections", None)
        if isinstance(collections, dict) and name in collections and collections[name] is not None:
            close_fn = getattr(collections[name], "close", None)
            if callable(close_fn):
                close_fn()
        self.client.delete_collection(name)

    def _resolve_alias_target(self, alias_name: str) -> str | None:
        for desc in self.client.get_aliases().aliases:
            if desc.alias_name == alias_name:
                return desc.collection_name
        return None

    def _build_quantization_config(
        self,
    ) -> models.ScalarQuantization | models.BinaryQuantization | models.ProductQuantization | None:
        q = self.config.quantization
        if q == "scalar_int8":
            return models.ScalarQuantization(
                scalar=models.ScalarQuantizationConfig(
                    type=models.ScalarType.INT8,
                    always_ram=self.config.quantization_always_ram,
                )
            )
        if q == "binary":
            return models.BinaryQuantization(
                binary=models.BinaryQuantizationConfig(
                    always_ram=self.config.quantization_always_ram,
                )
            )
        if q == "product":
            return models.ProductQuantization(
                product=models.ProductQuantizationConfig(
                    compression=models.CompressionRatio.X16,
                    always_ram=self.config.quantization_always_ram,
                )
            )
        return None

    def _dense_search_params(self) -> models.SearchParams | None:
        hnsw_ef = self.config.hnsw_ef if self.config.url else None
        quant_params = (
            models.QuantizationSearchParams(
                rescore=self.config.quantization_rescore,
                oversampling=self.config.quantization_oversampling,
            )
            if self.config.quantization != "none"
            else None
        )
        if hnsw_ef is None and quant_params is None:
            return None
        return models.SearchParams(hnsw_ef=hnsw_ef, quantization=quant_params)

    def _build_fusion_query(self) -> models.RrfQuery | models.FusionQuery:
        if self.config.fusion_mode == "dbsf":
            return models.FusionQuery(fusion=models.Fusion.DBSF)
        return models.RrfQuery(
            rrf=models.Rrf(
                k=self.config.rrf_k,
                weights=[self.config.dense_weight, self.config.sparse_weight],
            )
        )

    def _create_remote_payload_indexes(self, collection_name: str) -> None:
        """Create Qdrant payload indexes on remote servers (skipped in local mode to avoid warnings)."""
        if not self.config.url:
            return
        schema_map: dict[str, models.PayloadSchemaType] = {
            "doc_id": models.PayloadSchemaType.KEYWORD,
            "parent_id": models.PayloadSchemaType.KEYWORD,
            "file_format": models.PayloadSchemaType.KEYWORD,
            "doc_type_norm": models.PayloadSchemaType.KEYWORD,
            "company_norm": models.PayloadSchemaType.KEYWORD,
            "company_aliases": models.PayloadSchemaType.KEYWORD,
            "fiscal_period_norm": models.PayloadSchemaType.KEYWORD,
            "has_tables": models.PayloadSchemaType.BOOL,
            "has_images": models.PayloadSchemaType.BOOL,
            "doc_date_ordinal": models.PayloadSchemaType.INTEGER,
        }
        for field_name, field_schema in schema_map.items():
            self.client.create_payload_index(
                collection_name=collection_name,
                field_name=field_name,
                field_schema=field_schema,
            )

    def _chunk_to_point(self, ch: ChildChunk) -> models.PointStruct:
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
            "company_norm": normalize_filter_value(ch.metadata.company),
            "company_aliases": company_aliases_for(ch.metadata.company),
            "doc_type_norm": normalize_filter_value(ch.metadata.doc_type),
            "fiscal_period_norm": normalize_fiscal_period_key(ch.metadata.fiscal_period),
        }
        return models.PointStruct(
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

    # ------------------------------------------------------------------ collection lifecycle
    def ensure_collection(
        self,
        recreate: bool = False,
        collection_name_override: str | None = None,
    ) -> None:
        target = collection_name_override or self.collection_name
        exists = self.client.collection_exists(target)
        if exists and recreate:
            alias_target = self._resolve_alias_target(target)
            if alias_target is not None:
                self.client.update_collection_aliases(
                    change_aliases_operations=[
                        models.DeleteAliasOperation(
                            delete_alias=models.DeleteAlias(alias_name=target)
                        )
                    ]
                )
                self._delete_collection_clean(alias_target)
            else:
                self._delete_collection_clean(target)
            exists = False

        if exists:
            # Verify vector dimension matches current embedding model; raise clearly if mismatched.
            info = self.client.get_collection(target)
            dense_cfg = info.config.params.vectors
            if isinstance(dense_cfg, dict) and DENSE_VECTOR_NAME in dense_cfg:
                existing_dim = dense_cfg[DENSE_VECTOR_NAME].size
                if existing_dim != self.vector_dim:
                    raise ValueError(
                        f"Existing Qdrant collection '{target}' has dense dim "
                        f"{existing_dim}, but current embedder produces {self.vector_dim}. "
                        "Re-run ingestion with --reset or use a different collection_name."
                    )
            return

        hnsw_config = models.HnswConfigDiff(
            m=self.config.hnsw_m,
            ef_construct=self.config.hnsw_ef_construction,
        )
        quantization_config = self._build_quantization_config()

        self.client.create_collection(
            collection_name=target,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=self.vector_dim,
                    distance=_distance_from_name(self.config.distance),
                    hnsw_config=hnsw_config,
                    on_disk=self.config.on_disk_vectors,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    index=models.SparseIndexParams(on_disk=self.config.sparse_on_disk),
                    modifier=models.Modifier.IDF,
                ),
            },
            quantization_config=quantization_config,
        )
        self._create_remote_payload_indexes(target)
        logger.info(
            "Created Qdrant collection '%s' (dim=%d, quantization=%s, on_disk=%s, hnsw_m=%d, ef_construct=%d)",
            target,
            self.vector_dim,
            self.config.quantization,
            self.config.on_disk_vectors,
            self.config.hnsw_m,
            self.config.hnsw_ef_construction,
        )

    def begin_staged_collection(self) -> str:
        """Create an isolated staging collection for zero-downtime rebuilds."""
        stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
        short_id = uuid.uuid4().hex[:8]
        staging_name = f"{self.collection_name}_v{stamp}_{short_id}"
        self.ensure_collection(recreate=True, collection_name_override=staging_name)
        return staging_name

    def promote_staged_collection(self, staging_name: str) -> None:
        """Atomically point alias ``self.collection_name`` to ``staging_name`` and drop old backing."""
        old_backing = self._resolve_alias_target(self.collection_name)
        physical_names = {c.name for c in self.client.get_collections().collections}

        if old_backing is not None:
            ops: list[models.AliasOperations] = [
                models.DeleteAliasOperation(
                    delete_alias=models.DeleteAlias(alias_name=self.collection_name)
                ),
                models.CreateAliasOperation(
                    create_alias=models.CreateAlias(
                        collection_name=staging_name,
                        alias_name=self.collection_name,
                    )
                ),
            ]
            self.client.update_collection_aliases(change_aliases_operations=ops)
            if old_backing != staging_name and old_backing in physical_names:
                self._delete_collection_clean(old_backing)
        else:
            # Transition cleanly if an unaliased physical collection already occupies the base name.
            if self.collection_name in physical_names:
                self._delete_collection_clean(self.collection_name)
            self.client.update_collection_aliases(
                change_aliases_operations=[
                    models.CreateAliasOperation(
                        create_alias=models.CreateAlias(
                            collection_name=staging_name,
                            alias_name=self.collection_name,
                        )
                    )
                ]
            )
        logger.info(
            "Promoted staged Qdrant collection '%s' under alias '%s'",
            staging_name,
            self.collection_name,
        )

    def abort_staged_collection(self, staging_name: str) -> None:
        """Drop an abandoned staging collection without affecting the live collection/alias."""
        if self.client.collection_exists(staging_name):
            self._delete_collection_clean(staging_name)

    # ------------------------------------------------------------------ mutations
    def delete_by_doc_ids(
        self,
        doc_ids: list[str],
        batch_size: int = 200,
        collection_name_override: str | None = None,
    ) -> None:
        target = collection_name_override or self.collection_name
        if not doc_ids or not self.client.collection_exists(target):
            return
        unique_ids = list(dict.fromkeys(doc_ids))
        for i in range(0, len(unique_ids), batch_size):
            batch = unique_ids[i : i + batch_size]
            self.client.delete(
                collection_name=target,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="doc_id",
                                match=models.MatchAny(any=batch),
                            )
                        ]
                    )
                ),
            )

    def upsert_chunks(
        self,
        chunks: list[ChildChunk],
        batch_size: int = 128,
        collection_name_override: str | None = None,
    ) -> int:
        """Idempotently stream-upsert ``ChildChunk`` points (dense + sparse BM25 + payload)."""
        if not chunks:
            return 0
        target = collection_name_override or self.collection_name
        self.ensure_collection(recreate=False, collection_name_override=target)
        # Clean previous chunks belonging to the same doc_ids so deleted sections don't linger.
        doc_ids = sorted({c.doc_id for c in chunks})
        self.delete_by_doc_ids(doc_ids, collection_name_override=target)

        total_upserted = 0
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            points = [self._chunk_to_point(ch) for ch in batch]
            self.client.upsert(
                collection_name=target,
                points=points,
                wait=True,
            )
            total_upserted += len(points)
        return total_upserted

    # ------------------------------------------------------------------ search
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
        resp = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            using=DENSE_VECTOR_NAME,
            query_filter=q_filter,
            search_params=self._dense_search_params(),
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

    def search_hybrid(
        self,
        query_vector: list[float],
        query_text: str,
        top_k: int = 100,
        filters: RetrievalFilter | None = None,
    ) -> list[dict[str, Any]]:
        """Single-request Qdrant Query API hybrid search (prefetch dense + sparse -> RRF/DBSF)."""
        sparse_map = self.bm25.encode_query(query_text)
        if not sparse_map:
            return self.search_dense(query_vector=query_vector, top_k=top_k, filters=filters)

        q_filter = build_qdrant_filter(filters)
        indices = list(sparse_map.keys())
        values = [float(sparse_map[i]) for i in indices]
        prefetch_limit = max(top_k, self.config.coarse_top_k)

        prefetches = [
            models.Prefetch(
                query=query_vector,
                using=DENSE_VECTOR_NAME,
                filter=q_filter,
                params=self._dense_search_params(),
                limit=prefetch_limit,
            ),
            models.Prefetch(
                query=models.SparseVector(indices=indices, values=values),
                using=SPARSE_VECTOR_NAME,
                filter=q_filter,
                limit=prefetch_limit,
            ),
        ]
        resp = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=prefetches,
            query=self._build_fusion_query(),
            limit=top_k,
            with_payload=True,
        )
        return [self._point_to_hit(pt) for pt in resp.points]

    def search_grouped(
        self,
        query_vector: list[float] | None,
        query_text: str,
        mode: str = "hybrid",
        group_size: int = 2,
        limit: int = 20,
        filters: RetrievalFilter | None = None,
    ) -> list[dict[str, Any]]:
        """Run server/native grouped search capped at ``group_size`` chunks per ``doc_id``."""
        effective_mode = "hybrid" if mode == "hybrid_rerank" else mode
        if effective_mode not in {"dense", "sparse", "hybrid"}:
            raise ValueError(f"Unsupported grouped search mode: {mode}")

        q_filter = build_qdrant_filter(filters)

        if effective_mode == "sparse":
            sparse_map = self.bm25.encode_query(query_text)
            if not sparse_map:
                return []
            indices = list(sparse_map.keys())
            values = [float(sparse_map[i]) for i in indices]
            resp = self.client.query_points_groups(
                collection_name=self.collection_name,
                group_by="doc_id",
                query=models.SparseVector(indices=indices, values=values),
                using=SPARSE_VECTOR_NAME,
                query_filter=q_filter,
                group_size=group_size,
                limit=limit,
                with_payload=True,
            )
        elif effective_mode == "dense":
            if query_vector is None:
                raise ValueError("query_vector is required for dense grouped search")
            resp = self.client.query_points_groups(
                collection_name=self.collection_name,
                group_by="doc_id",
                query=query_vector,
                using=DENSE_VECTOR_NAME,
                query_filter=q_filter,
                search_params=self._dense_search_params(),
                group_size=group_size,
                limit=limit,
                with_payload=True,
            )
        else:
            if query_vector is None:
                raise ValueError("query_vector is required for hybrid grouped search")
            sparse_map = self.bm25.encode_query(query_text)
            if not sparse_map:
                return self.search_grouped(
                    query_vector=query_vector,
                    query_text=query_text,
                    mode="dense",
                    group_size=group_size,
                    limit=limit,
                    filters=filters,
                )
            indices = list(sparse_map.keys())
            values = [float(sparse_map[i]) for i in indices]
            prefetch_limit = max(limit * group_size * 2, self.config.coarse_top_k)
            prefetches = [
                models.Prefetch(
                    query=query_vector,
                    using=DENSE_VECTOR_NAME,
                    filter=q_filter,
                    params=self._dense_search_params(),
                    limit=prefetch_limit,
                ),
                models.Prefetch(
                    query=models.SparseVector(indices=indices, values=values),
                    using=SPARSE_VECTOR_NAME,
                    filter=q_filter,
                    limit=prefetch_limit,
                ),
            ]
            resp = self.client.query_points_groups(
                collection_name=self.collection_name,
                group_by="doc_id",
                prefetch=prefetches,
                query=self._build_fusion_query(),
                group_size=group_size,
                limit=limit,
                with_payload=True,
            )

        hits: list[dict[str, Any]] = []
        for group in resp.groups:
            for pt in group.hits:
                hits.append(self._point_to_hit(pt))
        return hits

    def collection_exists(self) -> bool:
        return bool(self.client.collection_exists(self.collection_name))

    def count(self) -> int:
        if not self.collection_exists():
            return 0
        return int(self.client.count(self.collection_name, exact=True).count)

    def close(self) -> None:
        self.client.close()
