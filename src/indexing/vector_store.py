"""Qdrant dual-index vector store (Dense HNSW + Sparse Modifier.IDF BM25, fusion, grouping & aliases)."""

from __future__ import annotations

import logging
import os
import re
import time
import uuid
from collections.abc import Callable
from datetime import UTC, date, datetime
from functools import partial
from pathlib import Path
from typing import Any, TypeVar

import httpx
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from src.config import VectorStoreConfig
from src.indexing.bm25 import BM25SparseEncoder
from src.indexing.entity_registry import (
    CompanyEntityRegistry,
    company_aliases_for,
    normalize_filter_value,
)
from src.schemas import (
    ChildChunk,
    DocumentMetadata,
    RetrievalFilter,
    normalize_fiscal_period_key,
)

logger = logging.getLogger(__name__)

_NAMESPACE = uuid.UUID("6f7a0b6c-8c1d-4d9f-a4c9-2c7b1e3f5a90")
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
_DEFAULT_INDEXING_THRESHOLD = 20_000

_TRANSIENT_HTTP_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
_TRANSIENT_GRPC_NAMES = frozenset(
    {"UNAVAILABLE", "DEADLINE_EXCEEDED", "RESOURCE_EXHAUSTED", "INTERNAL", "ABORTED"}
)

_T = TypeVar("_T")


def child_id_to_uuid(child_id: str) -> str:
    """Deterministic UUID5 so re-indexing the same chunk is strictly idempotent."""
    return str(uuid.uuid5(_NAMESPACE, child_id))


def _date_to_ordinal(d: date | None) -> int | None:
    return d.toordinal() if d is not None else None


def _normalized_fiscal_periods(meta: DocumentMetadata) -> list[str]:
    """Collect deduplicated normalized fiscal period keys across primary and multi-period fields."""
    out: list[str] = []
    seen: set[str] = set()
    for raw in (meta.fiscal_period, *meta.fiscal_periods):
        key = normalize_fiscal_period_key(raw)
        if key is not None and key not in seen:
            seen.add(key)
            out.append(key)
    return out


def _distance_from_name(name: str) -> models.Distance:
    mapping = {
        "cosine": models.Distance.COSINE,
        "dot": models.Distance.DOT,
        "euclid": models.Distance.EUCLID,
    }
    return mapping.get(name.lower(), models.Distance.COSINE)


def _is_transient_qdrant_error(exc: Exception) -> bool:
    """Return True for transient network/timeout/5xx/gRPC errors safe to retry."""
    if isinstance(
        exc,
        (
            TimeoutError,
            ConnectionError,
            httpx.TimeoutException,
            httpx.ConnectError,
            httpx.RemoteProtocolError,
            httpx.NetworkError,
        ),
    ):
        return True
    if isinstance(exc, UnexpectedResponse):
        return exc.status_code in _TRANSIENT_HTTP_STATUSES
    code_fn = getattr(exc, "code", None)
    if callable(code_fn):
        code_obj = code_fn()
        code_name = getattr(code_obj, "name", str(code_obj)).upper()
        if any(name in code_name for name in _TRANSIENT_GRPC_NAMES):
            return True
    return False


def _quantization_kind_from_config(q_cfg: Any) -> str:
    if q_cfg is None:
        return "none"
    if isinstance(q_cfg, models.ScalarQuantization) or getattr(q_cfg, "scalar", None) is not None:
        return "scalar_int8"
    if isinstance(q_cfg, models.BinaryQuantization) or getattr(q_cfg, "binary", None) is not None:
        return "binary"
    if isinstance(q_cfg, models.ProductQuantization) or getattr(q_cfg, "product", None) is not None:
        return "product"
    return type(q_cfg).__name__.lower()


def build_qdrant_filter(flt: RetrievalFilter | None) -> models.Filter | None:
    """Translate ``RetrievalFilter`` into Qdrant pre-filter conditions executed before ANN."""
    if flt is None or flt.is_empty():
        return None

    must: list[models.Condition] = []
    if flt.tenant_id is not None:
        norm_tenant = normalize_filter_value(flt.tenant_id)
        if norm_tenant is not None:
            must.append(
                models.FieldCondition(key="tenant_id", match=models.MatchValue(value=norm_tenant))
            )
    if flt.acl_groups:
        norm_acls = [v for g in flt.acl_groups if (v := normalize_filter_value(g)) is not None]
        if norm_acls:
            must.append(
                models.FieldCondition(key="acl_groups", match=models.MatchAny(any=norm_acls))
            )
    if flt.sensitivities:
        norm_sens = [v for s in flt.sensitivities if (v := normalize_filter_value(s)) is not None]
        if norm_sens:
            must.append(
                models.FieldCondition(key="sensitivity_norm", match=models.MatchAny(any=norm_sens))
            )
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
                    key="fiscal_periods_norm",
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
        entity_registry: CompanyEntityRegistry | None = None,
    ) -> None:
        self.config = config
        self.collection_name = config.collection_name
        self.vector_dim = vector_dim
        self.bm25 = bm25_encoder
        self.entity_registry = entity_registry
        self.retry_count: int = 0
        self._staging_re = re.compile(
            rf"^{re.escape(self.collection_name)}_v\d{{8}}_\d{{6}}_[0-9a-f]{{8}}$"
        )

        if config.url:
            self.client = QdrantClient(
                url=config.url,
                api_key=os.getenv("QDRANT_API_KEY") or None,
                prefer_grpc=config.prefer_grpc,
                timeout=config.timeout_seconds,
            )
        else:
            path = storage_path or Path(config.storage_path)
            path.mkdir(parents=True, exist_ok=True)
            self.client = QdrantClient(path=str(path))

    # ------------------------------------------------------------------ internal helpers
    def _run_with_retry(self, op_name: str, fn: Callable[[], _T]) -> _T:
        """Execute a Qdrant operation with exponential backoff on transient failures."""
        max_retries = max(0, self.config.max_retries) if self.config.url else 0
        attempt = 0
        while True:
            try:
                return fn()
            except Exception as exc:
                if attempt >= max_retries or not _is_transient_qdrant_error(exc):
                    raise
                delay = min(
                    self.config.retry_max_seconds,
                    self.config.retry_base_seconds * (2**attempt),
                )
                attempt += 1
                self.retry_count += 1
                logger.warning(
                    "Qdrant %s failed transiently (attempt %d/%d, retrying in %.2fs): %s",
                    op_name,
                    attempt,
                    max_retries,
                    delay,
                    exc,
                )
                time.sleep(delay)

    def _delete_collection_clean(self, name: str) -> None:
        """Close local collection handle before deleting so Windows releases storage.sqlite."""
        local = getattr(self.client, "_client", None)
        collections = getattr(local, "collections", None)
        if isinstance(collections, dict) and name in collections and collections[name] is not None:
            close_fn = getattr(collections[name], "close", None)
            if callable(close_fn):
                close_fn()
        self._run_with_retry("delete_collection", lambda: self.client.delete_collection(name))

    def _resolve_alias_target(self, alias_name: str) -> str | None:
        aliases = self._run_with_retry("get_aliases", self.client.get_aliases).aliases
        for desc in aliases:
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
        if not self.config.url:
            return None
        quant_params = (
            models.QuantizationSearchParams(
                rescore=self.config.quantization_rescore,
                oversampling=self.config.quantization_oversampling,
            )
            if self.config.quantization != "none"
            else None
        )
        return models.SearchParams(hnsw_ef=self.config.hnsw_ef, quantization=quant_params)

    def _build_fusion_query(
        self,
        *,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
    ) -> models.RrfQuery | models.FusionQuery:
        if self.config.fusion_mode == "dbsf":
            return models.FusionQuery(fusion=models.Fusion.DBSF)
        dw = self.config.dense_weight if dense_weight is None else float(dense_weight)
        sw = self.config.sparse_weight if sparse_weight is None else float(sparse_weight)
        return models.RrfQuery(
            rrf=models.Rrf(
                k=self.config.rrf_k,
                weights=[dw, sw],
            )
        )

    @staticmethod
    def _remote_payload_index_schemas() -> dict[str, Any]:
        return {
            "tenant_id": models.KeywordIndexParams(
                type=models.KeywordIndexType.KEYWORD,
                is_tenant=True,
            ),
            "acl_groups": models.PayloadSchemaType.KEYWORD,
            "sensitivity_norm": models.PayloadSchemaType.KEYWORD,
            "doc_id": models.PayloadSchemaType.KEYWORD,
            "parent_id": models.PayloadSchemaType.KEYWORD,
            "ingest_generation": models.PayloadSchemaType.KEYWORD,
            "file_format": models.PayloadSchemaType.KEYWORD,
            "doc_type_norm": models.PayloadSchemaType.KEYWORD,
            "company_norm": models.PayloadSchemaType.KEYWORD,
            "company_aliases": models.PayloadSchemaType.KEYWORD,
            "fiscal_period_norm": models.PayloadSchemaType.KEYWORD,
            "fiscal_periods_norm": models.PayloadSchemaType.KEYWORD,
            "has_tables": models.PayloadSchemaType.BOOL,
            "has_images": models.PayloadSchemaType.BOOL,
            "doc_date_ordinal": models.PayloadSchemaType.INTEGER,
        }

    def _create_remote_payload_indexes(
        self,
        collection_name: str,
        existing_fields: set[str] | None = None,
    ) -> list[str]:
        """Create Qdrant payload indexes on remote servers (skipped in local mode)."""
        if not self.config.url:
            return []
        created: list[str] = []
        for field_name, field_schema in self._remote_payload_index_schemas().items():
            if existing_fields is not None and field_name in existing_fields:
                continue
            self._run_with_retry(
                f"create_payload_index({field_name})",
                partial(
                    self.client.create_payload_index,
                    collection_name=collection_name,
                    field_name=field_name,
                    field_schema=field_schema,
                ),
            )
            created.append(field_name)
        return created

    def _chunk_to_point(
        self,
        ch: ChildChunk,
        *,
        ingest_generation: str | None = None,
    ) -> models.PointStruct:
        if ch.dense_vector is None:
            raise ValueError(f"Chunk {ch.child_id} is missing dense_vector")
        sparse_map = ch.sparse_vector
        if sparse_map is None:
            sparse_map = self.bm25.encode_document(ch.text)

        indices = list(sparse_map.keys())
        values = [float(sparse_map[i]) for i in indices]

        meta_payload = ch.metadata.model_dump(mode="json")
        acl_groups_norm = [
            v for g in ch.metadata.acl_groups if (v := normalize_filter_value(g)) is not None
        ]
        payload: dict[str, Any] = {
            **meta_payload,
            "child_id": ch.child_id,
            "parent_id": ch.parent_id,
            "doc_id": ch.doc_id,
            "text": ch.text,
            "contextual_header": ch.contextual_header,
            "is_synopsis": ch.is_synopsis,
            "token_count": ch.token_count,
            "doc_date_ordinal": _date_to_ordinal(ch.metadata.doc_date),
            "company_norm": normalize_filter_value(ch.metadata.company),
            "company_aliases": company_aliases_for(
                ch.metadata.company, registry=self.entity_registry
            ),
            "doc_type_norm": normalize_filter_value(ch.metadata.doc_type),
            "fiscal_period_norm": normalize_fiscal_period_key(ch.metadata.fiscal_period),
            "fiscal_periods_norm": _normalized_fiscal_periods(ch.metadata),
            "tenant_id": normalize_filter_value(ch.metadata.tenant_id),
            "acl_groups": acl_groups_norm,
            "sensitivity_norm": normalize_filter_value(ch.metadata.sensitivity),
        }
        if ingest_generation is not None:
            payload["ingest_generation"] = ingest_generation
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

    def _validate_existing_collection(self, target: str) -> None:
        """Validate dense dims, distance, sparse Modifier.IDF, quantization & payload indexes."""
        info = self._run_with_retry("get_collection", lambda: self.client.get_collection(target))
        dense_cfg = info.config.params.vectors
        expected_distance = _distance_from_name(self.config.distance)
        if isinstance(dense_cfg, dict) and DENSE_VECTOR_NAME in dense_cfg:
            dense_params = dense_cfg[DENSE_VECTOR_NAME]
            existing_dim = dense_params.size
            if existing_dim != self.vector_dim:
                raise ValueError(
                    f"Existing Qdrant collection '{target}' has dense dim "
                    f"{existing_dim}, but current embedder produces {self.vector_dim}. "
                    "Re-run ingestion with --reset or use a different collection_name."
                )
            if dense_params.distance != expected_distance:
                raise ValueError(
                    f"Existing Qdrant collection '{target}' uses distance "
                    f"'{dense_params.distance}', but config specifies '{expected_distance}'. "
                    "Re-run ingestion with --reset or align vector_store.distance."
                )

        sparse_cfg = info.config.params.sparse_vectors
        if not isinstance(sparse_cfg, dict) or SPARSE_VECTOR_NAME not in sparse_cfg:
            raise ValueError(
                f"Existing Qdrant collection '{target}' is missing sparse vector "
                f"'{SPARSE_VECTOR_NAME}'. Re-run ingestion with --reset."
            )
        sparse_params = sparse_cfg[SPARSE_VECTOR_NAME]
        if sparse_params.modifier != models.Modifier.IDF:
            raise ValueError(
                f"Existing Qdrant collection '{target}' sparse vector '{SPARSE_VECTOR_NAME}' "
                f"has modifier={sparse_params.modifier!r} (expected Modifier.IDF). "
                "Re-run ingestion with --reset."
            )

        existing_quant = _quantization_kind_from_config(info.config.quantization_config)
        if existing_quant != self.config.quantization:
            logger.warning(
                "Qdrant collection '%s' quantization drift detected: existing=%s vs config=%s. "
                "Re-run ingestion with --reset to apply new quantization settings.",
                target,
                existing_quant,
                self.config.quantization,
            )

        if self.config.url:
            existing_schema = set((info.payload_schema or {}).keys())
            repaired = self._create_remote_payload_indexes(target, existing_fields=existing_schema)
            if repaired:
                logger.info(
                    "Created missing remote payload indexes on '%s': %s",
                    target,
                    ", ".join(repaired),
                )

    # ------------------------------------------------------------------ collection lifecycle
    def ensure_collection(
        self,
        recreate: bool = False,
        collection_name_override: str | None = None,
    ) -> None:
        target = collection_name_override or self.collection_name
        exists = bool(
            self._run_with_retry("collection_exists", lambda: self.client.collection_exists(target))
        )
        if exists and recreate:
            alias_target = self._resolve_alias_target(target)
            if alias_target is not None:
                self._run_with_retry(
                    "delete_alias",
                    lambda: self.client.update_collection_aliases(
                        change_aliases_operations=[
                            models.DeleteAliasOperation(
                                delete_alias=models.DeleteAlias(alias_name=target)
                            )
                        ]
                    ),
                )
                self._delete_collection_clean(alias_target)
            else:
                self._delete_collection_clean(target)
            exists = False

        if exists:
            self._validate_existing_collection(target)
            return

        hnsw_config = models.HnswConfigDiff(
            m=self.config.hnsw_m,
            ef_construct=self.config.hnsw_ef_construction,
        )
        quantization_config = self._build_quantization_config()

        self._run_with_retry(
            "create_collection",
            lambda: self.client.create_collection(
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
            ),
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

    def promote_staged_collection(
        self,
        staging_name: str,
        *,
        drop_old: bool = True,
    ) -> str | None:
        """Atomically point alias ``self.collection_name`` to ``staging_name``.

        Returns the previous backing collection name (if an alias previously existed).
        When ``drop_old=False``, callers preserve the previous backing collection so
        ``rollback_alias(...)`` can restore it if downstream commits fail, then call
        ``drop_collection(old_backing)`` once all stores succeed.
        """
        old_backing = self._resolve_alias_target(self.collection_name)
        physical_names = {
            c.name
            for c in self._run_with_retry(
                "get_collections", self.client.get_collections
            ).collections
        }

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
            self._run_with_retry(
                "promote_alias",
                lambda: self.client.update_collection_aliases(change_aliases_operations=ops),
            )
            if drop_old and old_backing != staging_name and old_backing in physical_names:
                self._delete_collection_clean(old_backing)
        else:
            # Transition cleanly if an unaliased physical collection already occupies the base name.
            if self.collection_name in physical_names:
                self._delete_collection_clean(self.collection_name)
            self._run_with_retry(
                "create_alias",
                lambda: self.client.update_collection_aliases(
                    change_aliases_operations=[
                        models.CreateAliasOperation(
                            create_alias=models.CreateAlias(
                                collection_name=staging_name,
                                alias_name=self.collection_name,
                            )
                        )
                    ]
                ),
            )
        logger.info(
            "Promoted staged Qdrant collection '%s' under alias '%s'",
            staging_name,
            self.collection_name,
        )
        return old_backing

    def rollback_alias(self, previous_target: str | None, failed_staging: str) -> None:
        """Restore alias ``self.collection_name`` to ``previous_target`` and drop ``failed_staging``."""
        if (
            previous_target
            and previous_target != failed_staging
            and self._run_with_retry(
                "collection_exists", lambda: self.client.collection_exists(previous_target)
            )
        ):
            ops: list[models.AliasOperations] = [
                models.DeleteAliasOperation(
                    delete_alias=models.DeleteAlias(alias_name=self.collection_name)
                ),
                models.CreateAliasOperation(
                    create_alias=models.CreateAlias(
                        collection_name=previous_target,
                        alias_name=self.collection_name,
                    )
                ),
            ]
            self._run_with_retry(
                "rollback_alias",
                lambda: self.client.update_collection_aliases(change_aliases_operations=ops),
            )
            logger.warning(
                "Rolled back Qdrant alias '%s' to previous collection '%s'",
                self.collection_name,
                previous_target,
            )
        elif self._resolve_alias_target(self.collection_name) == failed_staging:
            self._run_with_retry(
                "delete_failed_alias",
                lambda: self.client.update_collection_aliases(
                    change_aliases_operations=[
                        models.DeleteAliasOperation(
                            delete_alias=models.DeleteAlias(alias_name=self.collection_name)
                        )
                    ]
                ),
            )
            logger.warning(
                "Removed newly created Qdrant alias '%s' after failed promotion of '%s'",
                self.collection_name,
                failed_staging,
            )
        self.abort_staged_collection(failed_staging)

    def drop_collection(self, collection_name: str) -> None:
        """Delete a physical collection cleanly if it still exists."""
        if self._run_with_retry(
            "collection_exists", lambda: self.client.collection_exists(collection_name)
        ):
            self._delete_collection_clean(collection_name)

    def abort_staged_collection(self, staging_name: str) -> None:
        """Drop an abandoned staging collection without affecting the live collection/alias."""
        if self._run_with_retry(
            "collection_exists", lambda: self.client.collection_exists(staging_name)
        ):
            self._delete_collection_clean(staging_name)

    def begin_bulk_load(self, collection_name_override: str | None = None) -> None:
        """Defer remote HNSW indexing during full/staged bulk uploads for faster throughput."""
        if not self.config.url or not self.config.bulk_defer_indexing:
            return
        target = collection_name_override or self.collection_name
        self._run_with_retry(
            "begin_bulk_load",
            lambda: self.client.update_collection(
                collection_name=target,
                optimizers_config=models.OptimizersConfigDiff(indexing_threshold=0),
            ),
        )
        logger.info("Deferred remote HNSW indexing during bulk load on '%s'", target)

    def end_bulk_load(self, collection_name_override: str | None = None) -> None:
        """Re-enable remote HNSW indexing after bulk upload completes."""
        if not self.config.url or not self.config.bulk_defer_indexing:
            return
        target = collection_name_override or self.collection_name
        self._run_with_retry(
            "end_bulk_load",
            lambda: self.client.update_collection(
                collection_name=target,
                optimizers_config=models.OptimizersConfigDiff(
                    indexing_threshold=_DEFAULT_INDEXING_THRESHOLD
                ),
            ),
        )
        logger.info("Re-enabled remote HNSW indexing on '%s'", target)

    def list_orphaned_staging_collections(self) -> list[str]:
        """Return physical staging collections not referenced by the live alias."""
        active_target = self._resolve_alias_target(self.collection_name)
        physical = [
            c.name
            for c in self._run_with_retry(
                "get_collections", self.client.get_collections
            ).collections
        ]
        return sorted(
            name for name in physical if self._staging_re.match(name) and name != active_target
        )

    def cleanup_orphaned_staging_collections(
        self,
        keep: set[str] | None = None,
    ) -> list[str]:
        """Delete orphaned staging collections left behind by crashed/killed rebuilds."""
        protected = keep or set()
        removed: list[str] = []
        for name in self.list_orphaned_staging_collections():
            if name in protected:
                continue
            self._delete_collection_clean(name)
            removed.append(name)
        if removed:
            logger.info("Cleaned up orphaned staging collections: %s", ", ".join(removed))
        return removed

    # ------------------------------------------------------------------ mutations
    def delete_by_doc_ids(
        self,
        doc_ids: list[str],
        batch_size: int = 200,
        collection_name_override: str | None = None,
    ) -> None:
        target = collection_name_override or self.collection_name
        if not doc_ids or not self._run_with_retry(
            "collection_exists", lambda: self.client.collection_exists(target)
        ):
            return
        unique_ids = list(dict.fromkeys(doc_ids))
        for i in range(0, len(unique_ids), batch_size):
            batch = unique_ids[i : i + batch_size]
            selector = models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id",
                            match=models.MatchAny(any=batch),
                        )
                    ]
                )
            )
            self._run_with_retry(
                "delete_by_doc_ids",
                partial(
                    self.client.delete,
                    collection_name=target,
                    points_selector=selector,
                ),
            )

    def _delete_stale_generations(
        self,
        doc_ids: list[str],
        keep_generation: str,
        *,
        batch_size: int = 200,
        collection_name_override: str | None = None,
    ) -> None:
        """Prune points for ``doc_ids`` whose ``ingest_generation`` != ``keep_generation``."""
        target = collection_name_override or self.collection_name
        if not doc_ids or not self._run_with_retry(
            "collection_exists", lambda: self.client.collection_exists(target)
        ):
            return
        unique_ids = list(dict.fromkeys(doc_ids))
        for i in range(0, len(unique_ids), batch_size):
            batch = unique_ids[i : i + batch_size]
            selector = models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id",
                            match=models.MatchAny(any=batch),
                        )
                    ],
                    must_not=[
                        models.FieldCondition(
                            key="ingest_generation",
                            match=models.MatchValue(value=keep_generation),
                        )
                    ],
                )
            )
            self._run_with_retry(
                "delete_stale_generations",
                partial(
                    self.client.delete,
                    collection_name=target,
                    points_selector=selector,
                ),
            )

    def upsert_chunks(
        self,
        chunks: list[ChildChunk],
        batch_size: int | None = None,
        collection_name_override: str | None = None,
        *,
        wait: bool = True,
        skip_delete_existing: bool = False,
    ) -> int:
        """Upsert ``ChildChunk`` points first, then prune obsolete chunks for updated docs.

        Using an ``ingest_generation`` marker prevents delete-before-insert outages if a
        batch fails mid-upsert during incremental runs.
        """
        if not chunks:
            return 0
        target = collection_name_override or self.collection_name
        eff_batch_size = max(
            1, batch_size if batch_size is not None else self.config.upsert_batch_size
        )
        self.ensure_collection(recreate=False, collection_name_override=target)
        generation = uuid.uuid4().hex

        total_upserted = 0
        total_chunks = len(chunks)
        for i in range(0, total_chunks, eff_batch_size):
            batch = chunks[i : i + eff_batch_size]
            points = [self._chunk_to_point(ch, ingest_generation=generation) for ch in batch]
            is_last_batch = (i + eff_batch_size) >= total_chunks
            batch_wait = wait if (not self.config.url or is_last_batch) else False
            self._run_with_retry(
                "upsert",
                partial(
                    self.client.upsert,
                    collection_name=target,
                    points=points,
                    wait=batch_wait,
                ),
            )
            total_upserted += len(points)

        if not skip_delete_existing:
            # Prune previous chunks for these doc_ids only AFTER every new batch succeeded.
            doc_ids = sorted({c.doc_id for c in chunks})
            self._delete_stale_generations(
                doc_ids,
                keep_generation=generation,
                collection_name_override=target,
            )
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
            "contextual_header": payload.get("contextual_header"),
            "is_synopsis": bool(payload.get("is_synopsis", False)),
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
        resp = self._run_with_retry(
            "search_dense",
            lambda: self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                using=DENSE_VECTOR_NAME,
                query_filter=q_filter,
                search_params=self._dense_search_params(),
                limit=top_k,
                with_payload=True,
            ),
        )
        return [self._point_to_hit(pt) for pt in resp.points]

    def _encode_sparse_query(
        self,
        query_text: str,
        extra_sparse_query: str | None = None,
    ) -> dict[int, float]:
        if extra_sparse_query and extra_sparse_query.strip():
            return self.bm25.encode_query_texts([query_text, extra_sparse_query])
        return self.bm25.encode_query(query_text)

    def search_sparse(
        self,
        query_text: str,
        top_k: int = 100,
        filters: RetrievalFilter | None = None,
        extra_sparse_query: str | None = None,
    ) -> list[dict[str, Any]]:
        sparse_map = self._encode_sparse_query(query_text, extra_sparse_query=extra_sparse_query)
        if not sparse_map:
            return []
        q_filter = build_qdrant_filter(filters)
        indices = list(sparse_map.keys())
        values = [float(sparse_map[i]) for i in indices]
        resp = self._run_with_retry(
            "search_sparse",
            lambda: self.client.query_points(
                collection_name=self.collection_name,
                query=models.SparseVector(indices=indices, values=values),
                using=SPARSE_VECTOR_NAME,
                query_filter=q_filter,
                limit=top_k,
                with_payload=True,
            ),
        )
        return [self._point_to_hit(pt) for pt in resp.points]

    def search_hybrid(
        self,
        query_vector: list[float],
        query_text: str,
        top_k: int = 100,
        filters: RetrievalFilter | None = None,
        extra_sparse_query: str | None = None,
        dense_weight: float | None = None,
        sparse_weight: float | None = None,
    ) -> list[dict[str, Any]]:
        """Single-request Qdrant Query API hybrid search (prefetch dense + sparse -> RRF/DBSF)."""
        sparse_map = self._encode_sparse_query(query_text, extra_sparse_query=extra_sparse_query)
        if not sparse_map:
            dense_hits = self.search_dense(query_vector=query_vector, top_k=top_k, filters=filters)
            return [{**h, "fusion_source": "dense_fallback"} for h in dense_hits]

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
        fusion_query = self._build_fusion_query(
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
        )
        resp = self._run_with_retry(
            "search_hybrid",
            lambda: self.client.query_points(
                collection_name=self.collection_name,
                prefetch=prefetches,
                query=fusion_query,
                limit=top_k,
                with_payload=True,
            ),
        )
        fusion_tag = f"native_{self.config.fusion_mode}"
        return [{**self._point_to_hit(pt), "fusion_source": fusion_tag} for pt in resp.points]

    def search_grouped(
        self,
        query_vector: list[float] | None,
        query_text: str,
        mode: str = "hybrid",
        group_size: int = 2,
        limit: int = 20,
        filters: RetrievalFilter | None = None,
        extra_sparse_query: str | None = None,
    ) -> list[dict[str, Any]]:
        """Run server/native grouped search capped at ``group_size`` chunks per ``doc_id``."""
        effective_mode = "hybrid" if mode == "hybrid_rerank" else mode
        if effective_mode not in {"dense", "sparse", "hybrid"}:
            raise ValueError(f"Unsupported grouped search mode: {mode}")

        q_filter = build_qdrant_filter(filters)
        fusion_tag: str | None = None

        if effective_mode == "sparse":
            sparse_map = self._encode_sparse_query(
                query_text, extra_sparse_query=extra_sparse_query
            )
            if not sparse_map:
                return []
            indices = list(sparse_map.keys())
            values = [float(sparse_map[i]) for i in indices]
            resp = self._run_with_retry(
                "search_grouped_sparse",
                lambda: self.client.query_points_groups(
                    collection_name=self.collection_name,
                    group_by="doc_id",
                    query=models.SparseVector(indices=indices, values=values),
                    using=SPARSE_VECTOR_NAME,
                    query_filter=q_filter,
                    group_size=group_size,
                    limit=limit,
                    with_payload=True,
                ),
            )
        elif effective_mode == "dense":
            if query_vector is None:
                raise ValueError("query_vector is required for dense grouped search")
            resp = self._run_with_retry(
                "search_grouped_dense",
                lambda: self.client.query_points_groups(
                    collection_name=self.collection_name,
                    group_by="doc_id",
                    query=query_vector,
                    using=DENSE_VECTOR_NAME,
                    query_filter=q_filter,
                    search_params=self._dense_search_params(),
                    group_size=group_size,
                    limit=limit,
                    with_payload=True,
                ),
            )
        else:
            if query_vector is None:
                raise ValueError("query_vector is required for hybrid grouped search")
            sparse_map = self._encode_sparse_query(
                query_text, extra_sparse_query=extra_sparse_query
            )
            if not sparse_map:
                dense_hits = self.search_grouped(
                    query_vector=query_vector,
                    query_text=query_text,
                    mode="dense",
                    group_size=group_size,
                    limit=limit,
                    filters=filters,
                )
                return [{**h, "fusion_source": "dense_fallback"} for h in dense_hits]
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
            resp = self._run_with_retry(
                "search_grouped_hybrid",
                lambda: self.client.query_points_groups(
                    collection_name=self.collection_name,
                    group_by="doc_id",
                    prefetch=prefetches,
                    query=self._build_fusion_query(),
                    group_size=group_size,
                    limit=limit,
                    with_payload=True,
                ),
            )
            fusion_tag = f"native_{self.config.fusion_mode}"

        hits: list[dict[str, Any]] = []
        for group in resp.groups:
            for pt in group.hits:
                hit = self._point_to_hit(pt)
                if fusion_tag is not None:
                    hit["fusion_source"] = fusion_tag
                hits.append(hit)
        return hits

    def collection_exists(self) -> bool:
        return bool(
            self._run_with_retry(
                "collection_exists", lambda: self.client.collection_exists(self.collection_name)
            )
        )

    def count(self) -> int:
        if not self.collection_exists():
            return 0
        return int(
            self._run_with_retry(
                "count", lambda: self.client.count(self.collection_name, exact=True)
            ).count
        )

    def close(self) -> None:
        self.client.close()
