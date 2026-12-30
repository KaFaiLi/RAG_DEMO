"""End-to-end orchestration facade for streaming/batch ingestion, delta sync & retrieval."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.decisions import BaseDecisionModel
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from src.cache import EmbeddingCache, VisionDescriptionCache
from src.chunking.parent_child import ParentChildChunker
from src.config import AppConfig
from src.embedding.azure_batch import AzureBatchEmbedder
from src.embedding.contextual import ContextualEnricher
from src.embedding.embedder import CachedBatchEmbedder
from src.graph.canonicalizer import EntityCanonicalizer
from src.graph.communities import CommunityBuilder
from src.graph.extractor import DocGraphPayload, ExtractionStats, HybridGraphExtractor
from src.graph.protocol import GraphStore
from src.graph.store import SQLiteGraphStore
from src.indexing.bm25 import BM25SparseEncoder
from src.indexing.entity_registry import (
    CompanyEntityRegistry,
    get_default_registry,
    load_entity_registry,
)
from src.indexing.ingest_lock import IngestionLock
from src.indexing.parent_store import ParentStore
from src.indexing.protocol import HybridVectorStore, ParentStoreProtocol
from src.indexing.synonym_registry import (
    FinancialSynonymRegistry,
    get_default_synonym_registry,
    load_synonym_registry,
)
from src.indexing.vector_store import QdrantHybridStore
from src.llm_factory import (
    create_async_azure_v1_batch_client,
    create_azure_v1_batch_client,
    create_chat_llm,
    create_decision_model,
    create_embeddings,
)
from src.preprocessing.deduplicator import MinHashDeduplicator
from src.preprocessing.image_processor import ImageAnalyzer
from src.preprocessing.metadata_extractor import enrich_metadata
from src.preprocessing.ocr_backends import OCRBackend, create_ocr_backend
from src.preprocessing.ocr_router import create_route_decider
from src.preprocessing.qa_sampler import export_qa_sample
from src.preprocessing.router import (
    compute_file_sha256,
    discover_files,
    parse_files,
    resolve_doc_ids_for_files,
)
from src.retrieval.graph_search import GraphSearcher
from src.retrieval.hybrid_search import HybridSearcher, fuse_hybrid_and_graph
from src.retrieval.query_analyzer import (
    QueryProfile,
    analyze_query,
    apply_soft_metadata_boost,
    build_hard_auto_filter,
    compute_adaptive_channel_weights,
)
from src.retrieval.query_optimizer import QueryOptimizer, queries_equivalent
from src.retrieval.reranker import RerankerPipeline
from src.schemas import (
    ChildChunk,
    DedupReport,
    IndexHealthReport,
    ParentChunk,
    RawDocument,
    RetrievalFilter,
    RetrievalResult,
    SearchTrace,
)

logger = logging.getLogger(__name__)

_VALID_EMBEDDING_MODES = {"async", "sync", "azure_batch"}
_BM25_KV_KEY = "bm25_stats"


@dataclass
class _IngestPrepResult:
    raw_docs: list[RawDocument]
    docs_to_chunk: list[RawDocument]
    docs_to_index: list[RawDocument]
    doc_signatures: dict[str, str]
    source_records_to_upsert: dict[str, tuple[str, str, list[str]]]
    stale_source_paths: list[str]
    skipped_pre_parse_files: int
    skipped_unchanged_docs: int
    stale_doc_ids: list[str]
    failed_files: list[str]
    qa_records: list[dict[str, Any]]
    dedup_report: DedupReport
    parents: list[ParentChunk]
    children: list[ChildChunk]
    chunking_deferred: bool
    ocr_engine: str
    ocr_backend: OCRBackend | None
    analyzer: ImageAnalyzer


def _load_manifest_dates(manifest_path: Path) -> dict[str, str]:
    if not manifest_path.exists():
        return {}
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        mapping: dict[str, str] = {}
        for e in data.get("files", []):
            if e.get("doc_date"):
                if e.get("relative_path"):
                    mapping[str(e["relative_path"]).replace("\\", "/")] = str(e["doc_date"])
                if e.get("filename"):
                    mapping[str(e["filename"])] = str(e["doc_date"])
        return mapping
    except Exception:
        return {}


def _file_sha256_or_empty(path: Path) -> str:
    if not path.exists():
        return ""
    try:
        return compute_file_sha256(path)
    except OSError:
        return ""


def _compute_doc_signature(doc: RawDocument, pipeline_sig: str) -> str:
    """Composite content + pipeline config signature for delta skipping during incremental runs."""
    base_hash = doc.metadata.doc_hash or hashlib.sha256(doc.content.encode("utf-8")).hexdigest()
    raw = f"{base_hash}|{pipeline_sig}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _build_title_boost_text(chunk: ChildChunk) -> str | None:
    parts = [
        p
        for p in (
            chunk.metadata.title,
            chunk.metadata.company,
            chunk.metadata.section,
            chunk.metadata.sheet_name,
        )
        if p
    ]
    return " ".join(parts) if parts else None


def _hits_to_documents(hits: list[RetrievalResult]) -> list[Document]:
    return [
        Document(
            page_content=h.parent_text,
            metadata={
                "child_id": h.child_id,
                "parent_id": h.parent_id,
                "doc_id": h.doc_id,
                "score": h.score,
                "source": h.source,
                **h.metadata.model_dump(mode="json"),
            },
        )
        for h in hits
    ]


def _merge_embed_stats(accum: dict[str, Any], delta: dict[str, Any]) -> None:
    for key in ("total", "cache_hits", "cache_misses", "api_batches"):
        accum[key] = int(accum.get(key, 0)) + int(delta.get(key, 0))


def _merge_extraction_stats(accum: ExtractionStats, delta: ExtractionStats) -> None:
    accum.docs_processed += delta.docs_processed
    accum.llm_parents_processed += delta.llm_parents_processed
    accum.llm_cache_hits += delta.llm_cache_hits
    accum.llm_cache_misses += delta.llm_cache_misses
    accum.llm_failures += delta.llm_failures


class EnterpriseRAGPipeline:
    """Unified runtime owning caches, vector store, parent store, optimizer & reranker."""

    def __init__(
        self,
        config: AppConfig,
        enable_llm_components: bool = True,
        *,
        parent_store: ParentStoreProtocol | None = None,
        vector_store: HybridVectorStore | None = None,
        graph_store: GraphStore | None = None,
        entity_registry: CompanyEntityRegistry | None = None,
    ) -> None:
        self.config = config
        if entity_registry is not None:
            self.entity_registry = entity_registry
        else:
            aliases_path = config.resolve_path(config.project.company_aliases_path)
            self.entity_registry = (
                load_entity_registry(aliases_path)
                if aliases_path.exists()
                else get_default_registry()
            )

        synonyms_path = config.resolve_path(config.project.financial_synonyms_path)
        self.synonym_registry: FinancialSynonymRegistry = (
            load_synonym_registry(synonyms_path)
            if synonyms_path.exists()
            else get_default_synonym_registry()
        )

        self.embed_cache = EmbeddingCache(config.resolve_path(config.embedding.cache_path))
        self.vision_cache = VisionDescriptionCache(
            config.resolve_path(config.preprocessing.vision_cache_path)
        )
        self.parent_store: ParentStoreProtocol = (
            parent_store
            if parent_store is not None
            else ParentStore(
                config.resolve_path(config.project.parent_store_path),
                entity_registry=self.entity_registry,
            )
        )
        self.graph_canonicalizer = EntityCanonicalizer(entity_registry=self.entity_registry)
        self.graph_store: GraphStore = (
            graph_store
            if graph_store is not None
            else SQLiteGraphStore(config.resolve_path(config.graph.storage_path))
        )

        embeddings, self.embed_model_version = create_embeddings(config)
        self.embedder = CachedBatchEmbedder(
            embeddings=embeddings,
            cache=self.embed_cache,
            model_version=self.embed_model_version,
            batch_size=config.embedding.batch_size,
            max_tokens_per_batch=config.embedding.max_tokens_per_batch,
            max_concurrency=config.embedding.max_concurrency,
            max_tokens=config.embedding.max_tokens,
            expected_dims=config.embedding.active_dimensions,
            max_retries=config.embedding.max_retries,
            retry_base_seconds=config.embedding.retry_base_seconds,
            retry_max_seconds=config.embedding.retry_max_seconds,
            rate_limit_cooldown_seconds=config.embedding.rate_limit_cooldown_seconds,
            query_instruction=config.embedding.query_instruction,
            document_instruction=config.embedding.document_instruction,
            tiktoken_encoding=config.chunking.tiktoken_encoding,
        )
        self._batch_embedder: AzureBatchEmbedder | None = None

        self.bm25_path = config.resolve_path(config.project.bm25_stats_path)
        if self.bm25_path.exists():
            self.bm25 = BM25SparseEncoder.load(self.bm25_path)
        elif (
            config.vector_store.store_bm25_in_parent_store
            and (kv_bm25 := self.parent_store.get_kv(_BM25_KV_KEY)) is not None
        ):
            self.bm25 = BM25SparseEncoder.from_dict(kv_bm25, source="parent_store:bm25_stats")
        else:
            self.bm25 = BM25SparseEncoder(
                k1=config.vector_store.bm25_k1,
                b=config.vector_store.bm25_b,
                query_stem_weight=config.vector_store.bm25_query_stem_weight,
                query_bigram_weight=config.vector_store.bm25_query_bigram_weight,
                query_synonym_weight=config.vector_store.bm25_query_synonym_weight,
                synonym_registry=self.synonym_registry,
            )
        self.bm25.sync_hyperparams(
            config.vector_store.bm25_k1,
            config.vector_store.bm25_b,
            config.vector_store.bm25_query_stem_weight,
            config.vector_store.bm25_query_bigram_weight,
            config.vector_store.bm25_query_synonym_weight,
            synonym_registry=self.synonym_registry,
        )

        self.vector_store: HybridVectorStore = (
            vector_store
            if vector_store is not None
            else QdrantHybridStore(
                config=config.vector_store,
                vector_dim=config.embedding.active_dimensions,
                bm25_encoder=self.bm25,
                storage_path=config.resolve_path(config.vector_store.storage_path),
                entity_registry=self.entity_registry,
            )
        )

        is_mock_llm = config.llm.provider == "mock"
        self.fast_llm = create_chat_llm(config, role="fast") if enable_llm_components else None
        self.chat_llm = create_chat_llm(config, role="chat") if enable_llm_components else None
        self.vision_llm = (
            create_chat_llm(config, role="vision")
            if (enable_llm_components and config.preprocessing.enable_vision_descriptions)
            else None
        )
        self.decision_model: BaseDecisionModel | None = None
        self.decision_model_version: str = ""

        self.contextual_enricher = ContextualEnricher(
            config=config,
            llm=self.fast_llm,
            is_mock=is_mock_llm,
        )
        self.query_optimizer = QueryOptimizer(
            config=config.query_optimizer,
            llm=self.fast_llm,
            is_mock=is_mock_llm,
        )
        self.searcher = HybridSearcher(
            vector_store=self.vector_store,
            embedder=self.embedder,
            rrf_k=config.vector_store.rrf_k,
            coarse_top_k=config.vector_store.coarse_top_k,
            dense_weight=config.vector_store.dense_weight,
            sparse_weight=config.vector_store.sparse_weight,
            fusion_mode=config.vector_store.fusion_mode,
            use_native_hybrid=config.vector_store.use_native_hybrid,
            use_grouped_search=config.vector_store.use_grouped_search,
            grouped_search_group_size=config.vector_store.grouped_search_group_size,
        )
        self.reranker = RerankerPipeline(
            config=config.reranker,
            parent_store=self.parent_store,
            llm=self.fast_llm,
            is_mock_llm=is_mock_llm,
        )
        self.graph_extractor = HybridGraphExtractor(
            config=config.graph,
            canonicalizer=self.graph_canonicalizer,
            llm=self.fast_llm,
            model_version=config.llm.fast_model_name,
            is_mock=is_mock_llm,
            graph_store=self.graph_store,
        )
        self.community_builder = CommunityBuilder(
            config=config.graph,
            graph_store=self.graph_store,
            embedder=self.embedder,
            llm=self.fast_llm,
            model_version=config.llm.fast_model_name,
            is_mock=is_mock_llm,
        )
        self.graph_searcher = GraphSearcher(
            config=config.graph,
            graph_store=self.graph_store,
            parent_store=self.parent_store,
            embedder=self.embedder,
            canonicalizer=self.graph_canonicalizer,
            entity_registry=self.entity_registry,
        )

    def _build_chunker(self) -> ParentChildChunker:
        return ParentChildChunker(
            parent_token_size=self.config.chunking.parent_token_size,
            parent_max_token_size=self.config.chunking.parent_max_token_size,
            child_token_size=self.config.chunking.child_token_size,
            child_overlap_ratio=self.config.chunking.child_overlap_ratio,
            embedding_max_tokens=self.config.embedding.max_tokens,
            tiktoken_encoding=self.config.chunking.tiktoken_encoding,
            separators=self.config.chunking.separators,
            min_chunk_tokens=self.config.chunking.min_chunk_tokens,
            table_aware=self.config.chunking.table_aware,
            table_row_overlap=self.config.chunking.table_row_overlap,
            preserve_table_row_groups=self.config.chunking.preserve_table_row_groups,
            enable_structural_context=self.config.chunking.enable_structural_context,
            emit_table_synopses=self.config.chunking.emit_table_synopses,
        )

    def _compute_pipeline_config_sig(
        self,
        ocr_engine: str,
        ocr_backend_version: str | None,
        *,
        skip_graph: bool = False,
    ) -> str:
        """Canonical hash of all parser, chunking, BM25, embedding & graph knobs."""
        prep = self.config.preprocessing
        manifest_sha = _file_sha256_or_empty(
            self.config.resolve_path(self.config.project.manifest_path)
        )
        graph_enabled = self.config.graph.enabled and not skip_graph
        payload = {
            "index_schema_version": 3,
            "ocr_engine": ocr_engine,
            "ocr_backend": ocr_backend_version,
            "vision_model": self.config.llm.vision_model_name if ocr_engine != "none" else None,
            "max_images_per_doc": prep.max_images_per_doc,
            "max_xlsx_rows": prep.max_xlsx_rows_per_chunk_block,
            "max_xlsx_sheets": prep.max_xlsx_sheets_per_workbook,
            "max_xlsx_columns": prep.max_xlsx_columns,
            "max_csv_rows": prep.max_csv_rows,
            "excel_priority_sheets_first": prep.excel_priority_sheets_first,
            "pdf": prep.pdf.model_dump(mode="json"),
            "chunking": self.config.chunking.model_dump(mode="json"),
            "bm25_k1": self.config.vector_store.bm25_k1,
            "bm25_b": self.config.vector_store.bm25_b,
            "bm25_title_boost": self.config.vector_store.bm25_title_boost,
            "bm25_context_boost": self.config.vector_store.bm25_context_boost,
            "ctx_enabled": self.config.embedding.enable_contextual_enrichment,
            "ctx_model": (
                self.config.llm.fast_model_name
                if self.config.embedding.enable_contextual_enrichment
                else None
            ),
            "graph_enabled": graph_enabled,
            "graph_ontology_version": (
                self.config.graph.ontology_version if graph_enabled else None
            ),
            "graph_deterministic": (
                self.config.graph.enable_deterministic_extraction if graph_enabled else False
            ),
            "graph_extraction_schema": (
                "v2_subsection"
                if (graph_enabled and self.config.graph.enable_deterministic_extraction)
                else None
            ),
            "graph_max_entities_per_scope": (
                self.config.graph.max_entities_per_scope
                if (graph_enabled and self.config.graph.enable_deterministic_extraction)
                else None
            ),
            "graph_primary_org_conf": (
                self.config.graph.primary_org_anchor_confidence
                if (graph_enabled and self.config.graph.enable_deterministic_extraction)
                else None
            ),
            "graph_primary_org_edge_scale": (
                self.config.graph.primary_org_anchor_edge_weight_scale
                if (graph_enabled and self.config.graph.enable_deterministic_extraction)
                else None
            ),
            "graph_llm_enabled": (
                self.config.graph.enable_llm_extraction if graph_enabled else False
            ),
            "graph_llm_model": (
                self.config.llm.fast_model_name
                if (graph_enabled and self.config.graph.enable_llm_extraction)
                else None
            ),
            "embed_model_version": self.embed_model_version,
            "document_instruction": self.config.embedding.document_instruction,
            "manifest_sha256": manifest_sha,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _resolve_embedding_mode(
        self,
        embedding_mode: str | None,
        resume_batch_id: str | None,
    ) -> str:
        effective_mode = embedding_mode or self.config.embedding.mode
        if effective_mode not in _VALID_EMBEDDING_MODES:
            raise ValueError(
                f"Unsupported embedding_mode='{effective_mode}'. "
                f"Expected one of {sorted(_VALID_EMBEDDING_MODES)}."
            )
        if resume_batch_id is not None and effective_mode != "azure_batch":
            raise ValueError(
                "resume_batch_id is only supported when embedding_mode='azure_batch' "
                f"(got '{effective_mode}')."
            )
        return effective_mode

    def _get_batch_embedder(self, *, need_async: bool) -> AzureBatchEmbedder:
        if self.config.embedding.provider != "azure":
            raise ValueError(
                "embedding_mode='azure_batch' requires embedding.provider='azure' "
                f"(got '{self.config.embedding.provider}'). "
                "Use embedding_mode='async' or 'sync' with provider='mock'."
            )
        if self._batch_embedder is None:
            sync_client: Any = None
            async_client: Any = None
            if need_async:
                async_client, deployment, model_version = create_async_azure_v1_batch_client(
                    self.config
                )
            else:
                sync_client, deployment, model_version = create_azure_v1_batch_client(self.config)
            self._batch_embedder = AzureBatchEmbedder(
                sync_client=sync_client,
                async_client=async_client,
                deployment=deployment,
                model_name=self.config.embedding.model_name,
                model_version=model_version,
                expected_dims=self.config.embedding.active_dimensions,
                cache=self.embed_cache,
                state_path=self.config.resolve_path(self.config.project.embedding_batch_state_path),
                fallback_embedder=self.embedder,
                poll_interval_seconds=self.config.embedding.batch_api_poll_interval_seconds,
                timeout_seconds=self.config.embedding.batch_api_timeout_seconds,
                min_misses=self.config.embedding.batch_api_min_misses,
                max_inputs_per_file=self.config.embedding.batch_api_max_inputs_per_file,
                max_tokens=self.config.embedding.max_tokens,
                document_instruction=self.config.embedding.document_instruction,
                tiktoken_encoding=self.config.chunking.tiktoken_encoding,
            )
        elif need_async and self._batch_embedder._async_client is None:
            async_client, _, _ = create_async_azure_v1_batch_client(self.config)
            self._batch_embedder._async_client = async_client
        elif not need_async and self._batch_embedder._sync_client is None:
            sync_client, _, _ = create_azure_v1_batch_client(self.config)
            self._batch_embedder._sync_client = sync_client
        return self._batch_embedder

    def _prepare_chunks_for_ingestion(
        self,
        raw_dir: Path | None,
        skip_vision: bool,
        limit: int | None,
        reset: bool,
        force_reindex: bool,
        effective_mode: str,
        allow_mass_prune: bool = False,
        skip_graph: bool = False,
    ) -> _IngestPrepResult:
        """Discover, pre-parse delta filter, parse changed files, dedup & optionally chunk."""
        target_dir = raw_dir or self.config.resolve_path(self.config.project.raw_data_dir)
        prep = self.config.preprocessing

        ocr_engine = (
            "none" if (skip_vision or not prep.enable_vision_descriptions) else prep.ocr_engine
        )
        if ocr_engine in {"azure_vision", "hybrid"} and self.config.llm.provider == "mock":
            # Never pretend mock chat produces vision captions
            ocr_engine = "none"

        if (
            ocr_engine == "hybrid"
            and prep.routing_decider != "heuristic"
            and self.decision_model is None
        ):
            self.decision_model, self.decision_model_version = create_decision_model(self.config)

        ocr_backend = (
            create_ocr_backend(self.config) if ocr_engine in {"hybrid", "paddleocr"} else None
        )
        route_decider = (
            create_route_decider(
                self.config,
                decision_model=self.decision_model,
                decider_version=self.decision_model_version,
            )
            if ocr_engine == "hybrid"
            else None
        )

        analyzer = ImageAnalyzer(
            ocr_engine=ocr_engine,
            vision_llm=self.vision_llm if ocr_engine in {"azure_vision", "hybrid"} else None,
            vision_model_version=self.config.llm.vision_model_name,
            cache=self.vision_cache,
            enhance_for_ocr=prep.enhance_images_for_ocr,
            ocr_backend=ocr_backend,
            route_decider=route_decider,
        )

        pipeline_sig = self._compute_pipeline_config_sig(
            ocr_engine=ocr_engine,
            ocr_backend_version=ocr_backend.version if ocr_backend is not None else None,
            skip_graph=skip_graph,
        )

        # Stage 0: Pre-parse file discovery & SHA-256 delta skip (avoids re-parsing unchanged files)
        discovered_files = discover_files(target_dir, limit=limit)
        file_shas: dict[str, str] = {}
        rel_paths_for_files: list[tuple[Path, str]] = []
        for path in discovered_files:
            try:
                rel_key = path.relative_to(target_dir).as_posix()
            except ValueError:
                rel_key = path.name
            rel_paths_for_files.append((path, rel_key))
            file_shas[rel_key] = compute_file_sha256(path)

        stored_hashes: dict[str, str | None] = {}
        source_records: dict[str, tuple[str, str, list[str]]] = {}
        collection_exists = False
        if not reset:
            stored_hashes = self.parent_store.get_doc_hashes()
            source_records = self.parent_store.get_source_file_records()
            collection_exists = self.vector_store.collection_exists()

        # Guard against unmounted/empty raw_dir wiping the entire live index on incremental runs.
        if (
            not reset
            and limit is None
            and not allow_mass_prune
            and len(discovered_files) == 0
            and len(stored_hashes) > 0
        ):
            raise RuntimeError(
                f"Refusing to prune all {len(stored_hashes)} indexed documents because "
                f"raw_dir '{target_dir}' contains 0 supported files. "
                "Verify the directory is mounted, or pass allow_mass_prune=True / "
                "--allow-mass-prune to confirm deletion."
            )

        existing_owners: dict[str, str] = {}
        for rec_rel, (_sha, _sig, rec_dids) in source_records.items():
            for rec_did in rec_dids:
                existing_owners[rec_did] = rec_rel
        doc_id_overrides = resolve_doc_ids_for_files(
            discovered_files, target_dir, existing_owners=existing_owners
        )

        files_to_parse: list[Path] = []
        skipped_pre_parse_files = 0
        skipped_pre_parse_doc_ids: set[str] = set()

        can_pre_parse_skip = (not reset) and (not force_reindex) and collection_exists
        for path, rel_key in rel_paths_for_files:
            if can_pre_parse_skip and rel_key in source_records:
                rec_sha, rec_sig, rec_doc_ids = source_records[rel_key]
                expected_primary_id = doc_id_overrides.get(rel_key)
                if (
                    rec_sha == file_shas[rel_key]
                    and rec_sig == pipeline_sig
                    and rec_doc_ids
                    and (expected_primary_id is None or rec_doc_ids[0] == expected_primary_id)
                    and all(did in stored_hashes for did in rec_doc_ids)
                ):
                    skipped_pre_parse_files += 1
                    skipped_pre_parse_doc_ids.update(rec_doc_ids)
                    continue
            files_to_parse.append(path)

        # Stage 1: Parse only new/changed multimodal files
        raw_docs, parsed_source_map, failed_rel_paths = parse_files(
            files_to_parse,
            target_dir,
            config=self.config,
            analyzer=analyzer,
            doc_id_overrides=doc_id_overrides,
        )
        manifest_dates = _load_manifest_dates(
            self.config.resolve_path(self.config.project.manifest_path)
        )
        for doc in raw_docs:
            fname = Path(doc.metadata.source_path).name
            enrich_metadata(
                doc,
                manifest_date=manifest_dates.get(fname),
                llm=self.fast_llm if prep.use_llm_metadata_fallback else None,
                use_llm_fallback=(
                    prep.use_llm_metadata_fallback and self.config.llm.provider != "mock"
                ),
                entity_registry=self.entity_registry,
            )

        # Persist cleaned parsed documents JSONL (preserve previous output on 100%-skipped runs)
        parsed_path = self.config.resolve_path(self.config.project.parsed_docs_path)
        if reset or raw_docs:
            parsed_path.parent.mkdir(parents=True, exist_ok=True)
            with parsed_path.open("w", encoding="utf-8") as f:
                for d in raw_docs:
                    f.write(d.model_dump_json() + "\n")

        # Export 5% QA sample prioritizing tables & images
        qa_records = (
            export_qa_sample(
                raw_docs,
                output_path=self.config.resolve_path(prep.qa_sample_path),
                sample_ratio=prep.qa_sample_ratio,
            )
            if (reset or raw_docs)
            else []
        )

        # Stage 1b: MinHash + LSH near-duplicate detection
        deduplicator = MinHashDeduplicator(
            jaccard_threshold=prep.dedup_jaccard_threshold,
            num_perm=prep.dedup_num_perm,
            finance_aware=prep.dedup_finance_aware,
            numeric_min_jaccard=prep.dedup_numeric_min_jaccard,
        )
        dedup_report_path = self.config.resolve_path(self.config.project.dedup_report_path)
        dedup_report_path.parent.mkdir(parents=True, exist_ok=True)

        docs_to_chunk: list[RawDocument] = raw_docs
        dedup_report = DedupReport(
            total_input=len(raw_docs),
            total_kept=len(raw_docs),
            total_dropped=0,
            jaccard_threshold=prep.dedup_jaccard_threshold,
        )
        if prep.dedup_scope == "document" and raw_docs:
            docs_to_chunk, dedup_report = deduplicator.deduplicate_documents(raw_docs)
            dedup_report_path.write_text(dedup_report.model_dump_json(indent=2), encoding="utf-8")

        kept_doc_ids = {d.doc_id for d in docs_to_chunk}
        source_records_to_upsert: dict[str, tuple[str, str, list[str]]] = {}
        for rel_key, produced_ids in parsed_source_map.items():
            kept_for_file = [did for did in produced_ids if did in kept_doc_ids]
            source_records_to_upsert[rel_key] = (file_shas[rel_key], pipeline_sig, kept_for_file)

        # Stage 1c: Post-parse delta verification & stale tombstone identification
        doc_signatures = {d.doc_id: _compute_doc_signature(d, pipeline_sig) for d in docs_to_chunk}

        stale_doc_ids: list[str] = []
        stale_source_paths: list[str] = []
        skipped_unchanged_docs = len(skipped_pre_parse_doc_ids)

        if reset:
            docs_to_index = docs_to_chunk
        else:
            if not collection_exists or force_reindex:
                docs_to_index = docs_to_chunk
            else:
                docs_to_index = [
                    d
                    for d in docs_to_chunk
                    if stored_hashes.get(d.doc_id) != doc_signatures[d.doc_id]
                ]
                skipped_unchanged_docs += len(docs_to_chunk) - len(docs_to_index)

            if limit is None:
                # Never tombstone previously indexed docs whose source file had a transient parse failure.
                failed_doc_ids: set[str] = set()
                for failed_rel in failed_rel_paths:
                    if failed_rel in source_records:
                        failed_doc_ids.update(source_records[failed_rel][2])
                current_ids = skipped_pre_parse_doc_ids | kept_doc_ids | failed_doc_ids
                stale_doc_ids = sorted(set(stored_hashes.keys()) - current_ids)
                discovered_rel_set = {rel for _, rel in rel_paths_for_files}
                stale_source_paths = sorted(
                    set(source_records.keys()) - discovered_rel_set - set(failed_rel_paths)
                )
                max_ratio = self.config.project.max_stale_prune_ratio
                if (
                    not allow_mass_prune
                    and len(stored_hashes) >= 4
                    and stale_doc_ids
                    and (len(stale_doc_ids) / len(stored_hashes)) > max_ratio
                ):
                    raise RuntimeError(
                        f"Refusing to prune {len(stale_doc_ids)}/{len(stored_hashes)} indexed "
                        f"documents ({len(stale_doc_ids) / len(stored_hashes):.0%} > "
                        f"max_stale_prune_ratio={max_ratio:.0%}). Verify '{target_dir}' is intact "
                        "or pass allow_mass_prune=True / --allow-mass-prune to confirm."
                    )

        # Stage 2: Chunk either eagerly (batch API / small corpus / chunk-dedup) or defer for streaming
        batch_cap = self.config.project.ingest_doc_batch_size
        should_stream = (
            effective_mode in {"async", "sync"}
            and batch_cap > 0
            and len(docs_to_index) > batch_cap
            and prep.dedup_scope != "chunk"
        )
        if should_stream:
            parents: list[ParentChunk] = []
            children: list[ChildChunk] = []
        else:
            chunker = self._build_chunker()
            parents, children = chunker.chunk_documents(docs_to_index)
            if prep.dedup_scope == "chunk" and children:
                children, dedup_report = deduplicator.deduplicate_chunks(children)
                dedup_report_path.write_text(
                    dedup_report.model_dump_json(indent=2), encoding="utf-8"
                )

        return _IngestPrepResult(
            raw_docs=raw_docs,
            docs_to_chunk=docs_to_chunk,
            docs_to_index=docs_to_index,
            doc_signatures=doc_signatures,
            source_records_to_upsert=source_records_to_upsert,
            stale_source_paths=stale_source_paths,
            skipped_pre_parse_files=skipped_pre_parse_files,
            skipped_unchanged_docs=skipped_unchanged_docs,
            stale_doc_ids=stale_doc_ids,
            failed_files=failed_rel_paths,
            qa_records=qa_records,
            dedup_report=dedup_report,
            parents=parents,
            children=children,
            chunking_deferred=should_stream,
            ocr_engine=ocr_engine,
            ocr_backend=ocr_backend,
            analyzer=analyzer,
        )

    def _init_next_bm25(self, reset: bool, stale_doc_ids: list[str]) -> BM25SparseEncoder:
        if reset:
            return BM25SparseEncoder(
                k1=self.config.vector_store.bm25_k1,
                b=self.config.vector_store.bm25_b,
                query_stem_weight=self.config.vector_store.bm25_query_stem_weight,
                query_bigram_weight=self.config.vector_store.bm25_query_bigram_weight,
                query_synonym_weight=self.config.vector_store.bm25_query_synonym_weight,
                synonym_registry=self.synonym_registry,
            )
        next_bm25 = self.bm25.clone()
        next_bm25.sync_hyperparams(
            self.config.vector_store.bm25_k1,
            self.config.vector_store.bm25_b,
            self.config.vector_store.bm25_query_stem_weight,
            self.config.vector_store.bm25_query_bigram_weight,
            self.config.vector_store.bm25_query_synonym_weight,
            synonym_registry=self.synonym_registry,
        )
        for stale_id in stale_doc_ids:
            next_bm25.remove_doc_stats(stale_id)
        return next_bm25

    def _commit_bm25_and_summarize(
        self,
        *,
        next_bm25: BM25SparseEncoder,
        prep_res: _IngestPrepResult,
        total_parents: int,
        indexed_count: int,
        empty_sparse_chunks: int,
        embed_stats: dict[str, Any],
        effective_mode: str,
        reset: bool,
        streaming_batches: int,
        index_timings_ms: dict[str, float],
        t0: float,
    ) -> dict[str, Any]:
        if reset:
            next_bm25.record_baseline()

        self.bm25 = next_bm25
        if hasattr(self.vector_store, "bm25"):
            self.vector_store.bm25 = next_bm25
        self.searcher.vector_store = self.vector_store

        should_persist_bm25 = bool(
            reset or prep_res.docs_to_index or prep_res.stale_doc_ids or not self.bm25_path.exists()
        )
        if should_persist_bm25:
            self.bm25.save(self.bm25_path)
            if self.config.vector_store.store_bm25_in_parent_store:
                self.parent_store.set_kv(_BM25_KV_KEY, self.bm25.to_dict())

        drift_ratio = round(self.bm25.avg_doc_len_drift_ratio(), 4)
        drift_threshold = self.config.vector_store.bm25_avg_doc_len_drift_threshold
        if drift_ratio > drift_threshold:
            logger.warning(
                "BM25 avg_doc_len drifted by %.1f%% (baseline=%.2f, current=%.2f, threshold=%.1f%%). "
                "Consider running ingestion with --reset to renormalize sparse document lengths.",
                drift_ratio * 100.0,
                self.bm25.baseline_avg_doc_len or 0.0,
                self.bm25.avg_doc_len,
                drift_threshold * 100.0,
            )

        health = self.reconcile_index()
        if not health.healthy:
            logger.warning("Post-ingest index health check flagged issues: %s", health.issues)

        elapsed_s = round(time.perf_counter() - t0, 2)
        return {
            "elapsed_seconds": elapsed_s,
            "parsed_documents": len(prep_res.raw_docs),
            "kept_documents": len(prep_res.docs_to_chunk),
            "indexed_documents": len(prep_res.docs_to_index),
            "skipped_pre_parse_files": prep_res.skipped_pre_parse_files,
            "skipped_unchanged_documents": prep_res.skipped_unchanged_docs,
            "pruned_stale_documents": len(prep_res.stale_doc_ids),
            "failed_files": len(prep_res.failed_files),
            "streaming_batches": streaming_batches,
            "qa_sample_count": len(prep_res.qa_records),
            "dedup_dropped": prep_res.dedup_report.total_dropped,
            "parent_chunks": total_parents,
            "child_chunks_indexed": indexed_count,
            "empty_sparse_chunks": empty_sparse_chunks,
            "bm25_avg_doc_len": round(self.bm25.avg_doc_len, 2),
            "bm25_avg_doc_len_drift_ratio": drift_ratio,
            "bm25_num_chunks": self.bm25.num_docs,
            "qdrant_retries": int(getattr(self.vector_store, "retry_count", 0)),
            "index_timings_ms": index_timings_ms,
            "index_health": health.model_dump(mode="json"),
            "embedding_mode": effective_mode,
            "embedding_stats": embed_stats,
            "embedding_model": self.embed_model_version,
            "vision_engine": prep_res.ocr_engine,
            "ocr_backend": prep_res.ocr_backend.version
            if prep_res.ocr_backend is not None
            else None,
            "image_routing_counts": dict(prep_res.analyzer.route_counts),
            "total_images_extracted": sum(len(d.images) for d in prep_res.docs_to_chunk),
            "formats": _count_formats(prep_res.docs_to_chunk),
        }

    def _index_embedded_chunks(
        self,
        prep_res: _IngestPrepResult,
        children: list[ChildChunk],
        dense_vectors: list[list[float]],
        embed_stats: dict[str, Any],
        effective_mode: str,
        reset: bool,
        t0: float,
    ) -> dict[str, Any]:
        for ch, vec in zip(children, dense_vectors, strict=True):
            ch.dense_vector = vec

        t_bm25 = time.perf_counter()
        next_bm25 = self._init_next_bm25(reset=reset, stale_doc_ids=prep_res.stale_doc_ids)

        texts_by_doc: dict[str, list[str]] = {d.doc_id: [] for d in prep_res.docs_to_index}
        for ch in children:
            texts_by_doc.setdefault(ch.doc_id, []).append(ch.text)
        for doc_id, doc_texts in texts_by_doc.items():
            next_bm25.update_doc_stats(doc_id, doc_texts)

        title_boost = self.config.vector_store.bm25_title_boost
        context_boost = self.config.vector_store.bm25_context_boost
        for ch in children:
            ch.sparse_vector = next_bm25.encode_document(
                ch.text,
                title_boost_text=_build_title_boost_text(ch),
                title_boost=title_boost,
                context_boost_text=ch.contextual_header,
                context_boost=context_boost,
            )
        empty_sparse_chunks = sum(1 for ch in children if not ch.sparse_vector)
        bm25_ms = round((time.perf_counter() - t_bm25) * 1000, 2)

        indexed_hashes = {
            d.doc_id: prep_res.doc_signatures[d.doc_id] for d in prep_res.docs_to_index
        }
        chunk_counts = {
            d.doc_id: len(texts_by_doc.get(d.doc_id, [])) for d in prep_res.docs_to_index
        }
        vacuum_reset = self.config.vector_store.sqlite_vacuum_after_reset

        t_qdrant = time.perf_counter()
        t_parent = 0.0
        if reset:
            next_bm25.record_baseline()
        reset_kv = (
            {_BM25_KV_KEY: next_bm25.to_dict()}
            if self.config.vector_store.store_bm25_in_parent_store
            else None
        )
        if reset and self.config.vector_store.use_collection_aliases:
            staging_name = self.vector_store.begin_staged_collection()
            old_backing: str | None = None
            promoted = False
            try:
                self.vector_store.begin_bulk_load(collection_name_override=staging_name)
                indexed_count = self.vector_store.upsert_chunks(
                    children,
                    collection_name_override=staging_name,
                    wait=True,
                    skip_delete_existing=True,
                )
                self.vector_store.end_bulk_load(collection_name_override=staging_name)
                old_backing = self.vector_store.promote_staged_collection(
                    staging_name, drop_old=False
                )
                promoted = True
                qdrant_ms = round((time.perf_counter() - t_qdrant) * 1000, 2)
                t_p0 = time.perf_counter()
                self.parent_store.replace_all(
                    prep_res.docs_to_index,
                    prep_res.parents,
                    doc_hashes=indexed_hashes,
                    chunk_counts=chunk_counts,
                    source_records=prep_res.source_records_to_upsert,
                    kv_items=reset_kv,
                    vacuum=vacuum_reset,
                )
                t_parent = round((time.perf_counter() - t_p0) * 1000, 2)
            except Exception:
                if promoted:
                    self.vector_store.rollback_alias(old_backing, staging_name)
                else:
                    self.vector_store.abort_staged_collection(staging_name)
                raise
            if old_backing and old_backing != staging_name:
                self.vector_store.drop_collection(old_backing)
            self.vector_store.cleanup_orphaned_staging_collections()
        elif reset:
            self.vector_store.ensure_collection(recreate=True)
            self.vector_store.begin_bulk_load()
            try:
                indexed_count = self.vector_store.upsert_chunks(
                    children,
                    wait=True,
                    skip_delete_existing=True,
                )
            finally:
                self.vector_store.end_bulk_load()
            qdrant_ms = round((time.perf_counter() - t_qdrant) * 1000, 2)
            t_p0 = time.perf_counter()
            self.parent_store.replace_all(
                prep_res.docs_to_index,
                prep_res.parents,
                doc_hashes=indexed_hashes,
                chunk_counts=chunk_counts,
                source_records=prep_res.source_records_to_upsert,
                kv_items=reset_kv,
                vacuum=vacuum_reset,
            )
            t_parent = round((time.perf_counter() - t_p0) * 1000, 2)
        else:
            self.vector_store.ensure_collection(recreate=False)
            if prep_res.stale_doc_ids:
                self.vector_store.delete_by_doc_ids(prep_res.stale_doc_ids)
            indexed_count = self.vector_store.upsert_chunks(children) if children else 0
            empty_reindexed = [
                d.doc_id for d in prep_res.docs_to_index if not texts_by_doc.get(d.doc_id)
            ]
            if empty_reindexed:
                self.vector_store.delete_by_doc_ids(empty_reindexed)
            qdrant_ms = round((time.perf_counter() - t_qdrant) * 1000, 2)

            t_p0 = time.perf_counter()
            if prep_res.stale_doc_ids:
                self.parent_store.delete_documents(prep_res.stale_doc_ids)
            if prep_res.stale_source_paths:
                self.parent_store.delete_source_file_records(prep_res.stale_source_paths)
            if prep_res.docs_to_index or prep_res.source_records_to_upsert:
                self.parent_store.upsert_document_batch(
                    prep_res.docs_to_index,
                    prep_res.parents,
                    doc_hashes=indexed_hashes,
                    chunk_counts=chunk_counts,
                    empty_doc_ids=empty_reindexed,
                    source_records=prep_res.source_records_to_upsert,
                )
            t_parent = round((time.perf_counter() - t_p0) * 1000, 2)

        return self._commit_bm25_and_summarize(
            next_bm25=next_bm25,
            prep_res=prep_res,
            total_parents=len(prep_res.parents),
            indexed_count=indexed_count,
            empty_sparse_chunks=empty_sparse_chunks,
            embed_stats=embed_stats,
            effective_mode=effective_mode,
            reset=reset,
            streaming_batches=1 if prep_res.docs_to_index else 0,
            index_timings_ms={
                "bm25_ms": bm25_ms,
                "qdrant_upsert_ms": qdrant_ms,
                "parent_store_ms": t_parent,
            },
            t0=t0,
        )

    def _checkpoint_live_bm25(self, bm25_state: BM25SparseEncoder) -> None:
        """Persist an isolated snapshot of ``bm25_state`` after incremental streaming checkpoints."""
        snapshot = bm25_state.clone()
        self.bm25 = snapshot
        if hasattr(self.vector_store, "bm25"):
            self.vector_store.bm25 = snapshot
        self.searcher.vector_store = self.vector_store
        snapshot.save(self.bm25_path)
        if self.config.vector_store.store_bm25_in_parent_store:
            self.parent_store.set_kv(_BM25_KV_KEY, snapshot.to_dict())

    @staticmethod
    def _ready_source_records(
        all_records: dict[str, tuple[str, str, list[str]]],
        committed_doc_ids: set[str],
        flushed_paths: set[str],
    ) -> dict[str, tuple[str, str, list[str]]]:
        """Select source-file records whose produced ``doc_id``s are all committed."""
        ready: dict[str, tuple[str, str, list[str]]] = {}
        for rel_path, record in all_records.items():
            if rel_path in flushed_paths:
                continue
            produced_ids = record[2]
            if produced_ids and all(did in committed_doc_ids for did in produced_ids):
                ready[rel_path] = record
                flushed_paths.add(rel_path)
        return ready

    def _run_streaming_ingest(
        self,
        prep_res: _IngestPrepResult,
        effective_mode: str,
        reset: bool,
        t0: float,
        skip_graph: bool = False,
    ) -> dict[str, Any]:
        """Bounded-memory sync ingestion streaming docs in fixed-size batches."""
        batch_size = max(1, self.config.project.ingest_doc_batch_size)
        chunker = self._build_chunker()
        next_bm25 = self._init_next_bm25(reset=reset, stale_doc_ids=prep_res.stale_doc_ids)
        title_boost = self.config.vector_store.bm25_title_boost
        vacuum_reset = self.config.vector_store.sqlite_vacuum_after_reset
        use_staged = reset and self.config.vector_store.use_collection_aliases
        graph_active = self.config.graph.enabled and not skip_graph
        graph_mutated = False
        graph_stats_accum = ExtractionStats()

        embed_stats: dict[str, Any] = {
            "total": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "api_batches": 0,
        }
        total_parents = 0
        total_indexed = 0
        empty_sparse_chunks = 0
        bm25_ms_total = 0.0
        qdrant_ms_total = 0.0
        parent_ms_total = 0.0
        staged_parents_buffer: list[ParentChunk] = []
        staged_chunk_counts: dict[str, int] = {}
        committed_doc_ids: set[str] = set()
        flushed_source_paths: set[str] = set()

        staging_name: str | None = None
        old_backing: str | None = None
        promoted = False
        bulk_load_active = False
        if use_staged:
            staging_name = self.vector_store.begin_staged_collection()
            self.vector_store.begin_bulk_load(collection_name_override=staging_name)
        elif reset:
            self.vector_store.ensure_collection(recreate=True)
            self.vector_store.begin_bulk_load()
            bulk_load_active = True
        else:
            self.vector_store.ensure_collection(recreate=False)
            if prep_res.stale_doc_ids:
                t_q0 = time.perf_counter()
                self.vector_store.delete_by_doc_ids(prep_res.stale_doc_ids)
                qdrant_ms_total += (time.perf_counter() - t_q0) * 1000
                t_p0 = time.perf_counter()
                self.parent_store.delete_documents(prep_res.stale_doc_ids)
                parent_ms_total += (time.perf_counter() - t_p0) * 1000
            if prep_res.stale_source_paths:
                t_p0 = time.perf_counter()
                self.parent_store.delete_source_file_records(prep_res.stale_source_paths)
                parent_ms_total += (time.perf_counter() - t_p0) * 1000
            if prep_res.stale_doc_ids:
                # Checkpoint BM25 immediately after stale docs are pruned from Qdrant/ParentStore.
                self._checkpoint_live_bm25(next_bm25)
                if graph_active:
                    self.graph_store.delete_documents(prep_res.stale_doc_ids)
                    graph_mutated = True

        docs = prep_res.docs_to_index
        num_batches = 0
        try:
            for start in range(0, len(docs), batch_size):
                batch_docs = docs[start : start + batch_size]
                num_batches += 1

                b_parents, b_children = chunker.chunk_documents(batch_docs)
                b_children = self.contextual_enricher.enrich_chunks(
                    b_children, b_parents, docs=batch_docs
                )
                b_texts = [c.embedding_text for c in b_children]
                if b_texts:
                    b_vecs, b_stats = self.embedder.embed_texts(b_texts)
                    _merge_embed_stats(embed_stats, b_stats)
                    for ch, vec in zip(b_children, b_vecs, strict=True):
                        ch.dense_vector = vec

                t_b0 = time.perf_counter()
                batch_bm25 = next_bm25 if reset else next_bm25.clone()
                texts_by_doc: dict[str, list[str]] = {d.doc_id: [] for d in batch_docs}
                for ch in b_children:
                    texts_by_doc.setdefault(ch.doc_id, []).append(ch.text)
                for did, d_texts in texts_by_doc.items():
                    batch_bm25.update_doc_stats(did, d_texts)
                context_boost = self.config.vector_store.bm25_context_boost
                for ch in b_children:
                    ch.sparse_vector = batch_bm25.encode_document(
                        ch.text,
                        title_boost_text=_build_title_boost_text(ch),
                        title_boost=title_boost,
                        context_boost_text=ch.contextual_header,
                        context_boost=context_boost,
                    )
                empty_sparse_chunks += sum(1 for ch in b_children if not ch.sparse_vector)
                bm25_ms_total += (time.perf_counter() - t_b0) * 1000

                t_q0 = time.perf_counter()
                if b_children:
                    total_indexed += self.vector_store.upsert_chunks(
                        b_children,
                        collection_name_override=staging_name,
                        wait=True,
                        skip_delete_existing=reset,
                    )
                empty_reindexed = [d.doc_id for d in batch_docs if not texts_by_doc.get(d.doc_id)]
                if not reset and empty_reindexed:
                    self.vector_store.delete_by_doc_ids(empty_reindexed)
                qdrant_ms_total += (time.perf_counter() - t_q0) * 1000

                b_counts = {d.doc_id: len(texts_by_doc.get(d.doc_id, [])) for d in batch_docs}
                total_parents += len(b_parents)
                if reset:
                    staged_parents_buffer.extend(b_parents)
                    staged_chunk_counts.update(b_counts)
                else:
                    t_p0 = time.perf_counter()
                    b_hashes = {d.doc_id: prep_res.doc_signatures[d.doc_id] for d in batch_docs}
                    committed_doc_ids.update(d.doc_id for d in batch_docs)
                    batch_src_records = self._ready_source_records(
                        prep_res.source_records_to_upsert,
                        committed_doc_ids,
                        flushed_source_paths,
                    )
                    self.parent_store.upsert_document_batch(
                        batch_docs,
                        b_parents,
                        doc_hashes=b_hashes,
                        chunk_counts=b_counts,
                        empty_doc_ids=empty_reindexed,
                        source_records=batch_src_records,
                    )
                    next_bm25 = batch_bm25
                    self._checkpoint_live_bm25(next_bm25)
                    parent_ms_total += (time.perf_counter() - t_p0) * 1000
                    if graph_active:
                        b_payloads, b_gstats = self.graph_extractor.extract_documents(
                            batch_docs, b_parents
                        )
                        for payload in b_payloads:
                            self.graph_store.upsert_document_graph(
                                doc_id=payload.doc_id,
                                entities=payload.entities,
                                mentions=payload.mentions,
                                relations=payload.relations,
                            )
                        _merge_extraction_stats(graph_stats_accum, b_gstats)
                        graph_mutated = True

            if reset:
                next_bm25.record_baseline()
            reset_kv = (
                {_BM25_KV_KEY: next_bm25.to_dict()}
                if self.config.vector_store.store_bm25_in_parent_store
                else None
            )
            if use_staged and staging_name is not None:
                self.vector_store.end_bulk_load(collection_name_override=staging_name)
                old_backing = self.vector_store.promote_staged_collection(
                    staging_name, drop_old=False
                )
                promoted = True
                t_p0 = time.perf_counter()
                all_hashes = {d.doc_id: prep_res.doc_signatures[d.doc_id] for d in docs}
                self.parent_store.replace_all(
                    docs,
                    staged_parents_buffer,
                    doc_hashes=all_hashes,
                    chunk_counts=staged_chunk_counts,
                    source_records=prep_res.source_records_to_upsert,
                    kv_items=reset_kv,
                    vacuum=vacuum_reset,
                )
                parent_ms_total += (time.perf_counter() - t_p0) * 1000
                if old_backing and old_backing != staging_name:
                    self.vector_store.drop_collection(old_backing)
                self.vector_store.cleanup_orphaned_staging_collections()
            elif reset:
                if bulk_load_active:
                    self.vector_store.end_bulk_load()
                    bulk_load_active = False
                t_p0 = time.perf_counter()
                all_hashes = {d.doc_id: prep_res.doc_signatures[d.doc_id] for d in docs}
                self.parent_store.replace_all(
                    docs,
                    staged_parents_buffer,
                    doc_hashes=all_hashes,
                    chunk_counts=staged_chunk_counts,
                    source_records=prep_res.source_records_to_upsert,
                    kv_items=reset_kv,
                    vacuum=vacuum_reset,
                )
                parent_ms_total += (time.perf_counter() - t_p0) * 1000
            else:
                remaining_records = {
                    k: v
                    for k, v in prep_res.source_records_to_upsert.items()
                    if k not in flushed_source_paths
                }
                if remaining_records:
                    t_p0 = time.perf_counter()
                    self.parent_store.upsert_source_file_records(remaining_records)
                    parent_ms_total += (time.perf_counter() - t_p0) * 1000
        except Exception:
            if use_staged and staging_name is not None:
                if promoted:
                    self.vector_store.rollback_alias(old_backing, staging_name)
                else:
                    self.vector_store.abort_staged_collection(staging_name)
            raise
        finally:
            if bulk_load_active:
                self.vector_store.end_bulk_load()

        summary = self._commit_bm25_and_summarize(
            next_bm25=next_bm25,
            prep_res=prep_res,
            total_parents=total_parents,
            indexed_count=total_indexed,
            empty_sparse_chunks=empty_sparse_chunks,
            embed_stats=embed_stats,
            effective_mode=effective_mode,
            reset=reset,
            streaming_batches=num_batches,
            index_timings_ms={
                "bm25_ms": round(bm25_ms_total, 2),
                "qdrant_upsert_ms": round(qdrant_ms_total, 2),
                "parent_store_ms": round(parent_ms_total, 2),
            },
            t0=t0,
        )
        if not graph_active:
            summary["graph"] = {"enabled": False}
        elif reset:
            summary["graph"] = self._update_graph_index(
                docs=docs,
                parents=staged_parents_buffer,
                stale_doc_ids=[],
                reset=True,
                skip_graph=skip_graph,
            )
        else:
            comm_info = (
                self.community_builder.rebuild()
                if graph_mutated
                else {"communities": self.graph_store.get_graph_stats()["communities"]}
            )
            summary["graph"] = self._format_graph_summary(graph_stats_accum, comm_info)
        summary["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
        return summary

    async def _arun_streaming_ingest(
        self,
        prep_res: _IngestPrepResult,
        effective_mode: str,
        reset: bool,
        t0: float,
        skip_graph: bool = False,
    ) -> dict[str, Any]:
        """Bounded-memory async ingestion streaming docs in fixed-size batches."""
        batch_size = max(1, self.config.project.ingest_doc_batch_size)
        chunker = self._build_chunker()
        next_bm25 = self._init_next_bm25(reset=reset, stale_doc_ids=prep_res.stale_doc_ids)
        title_boost = self.config.vector_store.bm25_title_boost
        vacuum_reset = self.config.vector_store.sqlite_vacuum_after_reset
        use_staged = reset and self.config.vector_store.use_collection_aliases
        graph_active = self.config.graph.enabled and not skip_graph
        graph_mutated = False
        graph_stats_accum = ExtractionStats()

        embed_stats: dict[str, Any] = {
            "total": 0,
            "cache_hits": 0,
            "cache_misses": 0,
            "api_batches": 0,
        }
        total_parents = 0
        total_indexed = 0
        empty_sparse_chunks = 0
        bm25_ms_total = 0.0
        qdrant_ms_total = 0.0
        parent_ms_total = 0.0
        staged_parents_buffer: list[ParentChunk] = []
        staged_chunk_counts: dict[str, int] = {}
        committed_doc_ids: set[str] = set()
        flushed_source_paths: set[str] = set()

        staging_name: str | None = None
        old_backing: str | None = None
        promoted = False
        bulk_load_active = False
        if use_staged:
            staging_name = await asyncio.to_thread(self.vector_store.begin_staged_collection)
            await asyncio.to_thread(self.vector_store.begin_bulk_load, staging_name)
        elif reset:
            await asyncio.to_thread(self.vector_store.ensure_collection, True)
            await asyncio.to_thread(self.vector_store.begin_bulk_load)
            bulk_load_active = True
        else:
            await asyncio.to_thread(self.vector_store.ensure_collection, False)
            if prep_res.stale_doc_ids:
                t_q0 = time.perf_counter()
                await asyncio.to_thread(self.vector_store.delete_by_doc_ids, prep_res.stale_doc_ids)
                qdrant_ms_total += (time.perf_counter() - t_q0) * 1000
                t_p0 = time.perf_counter()
                await asyncio.to_thread(self.parent_store.delete_documents, prep_res.stale_doc_ids)
                parent_ms_total += (time.perf_counter() - t_p0) * 1000
            if prep_res.stale_source_paths:
                t_p0 = time.perf_counter()
                await asyncio.to_thread(
                    self.parent_store.delete_source_file_records, prep_res.stale_source_paths
                )
                parent_ms_total += (time.perf_counter() - t_p0) * 1000
            if prep_res.stale_doc_ids:
                await asyncio.to_thread(self._checkpoint_live_bm25, next_bm25)
                if graph_active:
                    await asyncio.to_thread(
                        self.graph_store.delete_documents, prep_res.stale_doc_ids
                    )
                    graph_mutated = True

        docs = prep_res.docs_to_index
        num_batches = 0
        try:
            for start in range(0, len(docs), batch_size):
                batch_docs = docs[start : start + batch_size]
                num_batches += 1

                b_parents, b_children = await asyncio.to_thread(chunker.chunk_documents, batch_docs)
                b_children = await self.contextual_enricher.aenrich_chunks(
                    b_children, b_parents, docs=batch_docs
                )
                b_texts = [c.embedding_text for c in b_children]
                if b_texts:
                    if effective_mode == "async":
                        b_vecs, b_stats = await self.embedder.aembed_texts(b_texts)
                    else:
                        b_vecs, b_stats = await asyncio.to_thread(
                            self.embedder.embed_texts, b_texts
                        )
                    _merge_embed_stats(embed_stats, b_stats)
                    for ch, vec in zip(b_children, b_vecs, strict=True):
                        ch.dense_vector = vec

                batch_bm25 = next_bm25 if reset else next_bm25.clone()
                context_boost = self.config.vector_store.bm25_context_boost

                def _encode_batch_bm25(
                    b_docs: list[RawDocument] = batch_docs,
                    b_chs: list[ChildChunk] = b_children,
                    b_enc: BM25SparseEncoder = batch_bm25,
                    ctx_boost: float = context_boost,
                ) -> tuple[dict[str, list[str]], int]:
                    by_doc: dict[str, list[str]] = {d.doc_id: [] for d in b_docs}
                    for ch in b_chs:
                        by_doc.setdefault(ch.doc_id, []).append(ch.text)
                    for did, d_texts in by_doc.items():
                        b_enc.update_doc_stats(did, d_texts)
                    for ch in b_chs:
                        ch.sparse_vector = b_enc.encode_document(
                            ch.text,
                            title_boost_text=_build_title_boost_text(ch),
                            title_boost=title_boost,
                            context_boost_text=ch.contextual_header,
                            context_boost=ctx_boost,
                        )
                    return by_doc, sum(1 for ch in b_chs if not ch.sparse_vector)

                t_b0 = time.perf_counter()
                texts_by_doc, b_empty_sparse = await asyncio.to_thread(_encode_batch_bm25)
                empty_sparse_chunks += b_empty_sparse
                bm25_ms_total += (time.perf_counter() - t_b0) * 1000

                t_q0 = time.perf_counter()
                if b_children:
                    upserted = await asyncio.to_thread(
                        self.vector_store.upsert_chunks,
                        b_children,
                        None,
                        staging_name,
                        wait=True,
                        skip_delete_existing=reset,
                    )
                    total_indexed += upserted
                empty_reindexed = [d.doc_id for d in batch_docs if not texts_by_doc.get(d.doc_id)]
                if not reset and empty_reindexed:
                    await asyncio.to_thread(self.vector_store.delete_by_doc_ids, empty_reindexed)
                qdrant_ms_total += (time.perf_counter() - t_q0) * 1000

                b_counts = {d.doc_id: len(texts_by_doc.get(d.doc_id, [])) for d in batch_docs}
                total_parents += len(b_parents)
                if reset:
                    staged_parents_buffer.extend(b_parents)
                    staged_chunk_counts.update(b_counts)
                else:
                    t_p0 = time.perf_counter()
                    b_hashes = {d.doc_id: prep_res.doc_signatures[d.doc_id] for d in batch_docs}
                    committed_doc_ids.update(d.doc_id for d in batch_docs)
                    batch_src_records = self._ready_source_records(
                        prep_res.source_records_to_upsert,
                        committed_doc_ids,
                        flushed_source_paths,
                    )
                    await asyncio.to_thread(
                        self.parent_store.upsert_document_batch,
                        batch_docs,
                        b_parents,
                        doc_hashes=b_hashes,
                        chunk_counts=b_counts,
                        empty_doc_ids=empty_reindexed,
                        source_records=batch_src_records,
                    )
                    next_bm25 = batch_bm25
                    await asyncio.to_thread(self._checkpoint_live_bm25, next_bm25)
                    parent_ms_total += (time.perf_counter() - t_p0) * 1000
                    if graph_active:
                        b_payloads, b_gstats = await self.graph_extractor.aextract_documents(
                            batch_docs, b_parents
                        )
                        await asyncio.to_thread(self._upsert_graph_payloads, b_payloads)
                        _merge_extraction_stats(graph_stats_accum, b_gstats)
                        graph_mutated = True

            if reset:
                next_bm25.record_baseline()
            reset_kv = (
                {_BM25_KV_KEY: next_bm25.to_dict()}
                if self.config.vector_store.store_bm25_in_parent_store
                else None
            )
            if use_staged and staging_name is not None:
                await asyncio.to_thread(self.vector_store.end_bulk_load, staging_name)
                old_backing = await asyncio.to_thread(
                    self.vector_store.promote_staged_collection,
                    staging_name,
                    drop_old=False,
                )
                promoted = True
                t_p0 = time.perf_counter()
                all_hashes = {d.doc_id: prep_res.doc_signatures[d.doc_id] for d in docs}
                await asyncio.to_thread(
                    self.parent_store.replace_all,
                    docs,
                    staged_parents_buffer,
                    doc_hashes=all_hashes,
                    chunk_counts=staged_chunk_counts,
                    source_records=prep_res.source_records_to_upsert,
                    kv_items=reset_kv,
                    vacuum=vacuum_reset,
                )
                parent_ms_total += (time.perf_counter() - t_p0) * 1000
                if old_backing and old_backing != staging_name:
                    await asyncio.to_thread(self.vector_store.drop_collection, old_backing)
                await asyncio.to_thread(self.vector_store.cleanup_orphaned_staging_collections)
            elif reset:
                if bulk_load_active:
                    await asyncio.to_thread(self.vector_store.end_bulk_load)
                    bulk_load_active = False
                t_p0 = time.perf_counter()
                all_hashes = {d.doc_id: prep_res.doc_signatures[d.doc_id] for d in docs}
                await asyncio.to_thread(
                    self.parent_store.replace_all,
                    docs,
                    staged_parents_buffer,
                    doc_hashes=all_hashes,
                    chunk_counts=staged_chunk_counts,
                    source_records=prep_res.source_records_to_upsert,
                    kv_items=reset_kv,
                    vacuum=vacuum_reset,
                )
                parent_ms_total += (time.perf_counter() - t_p0) * 1000
            else:
                remaining_records = {
                    k: v
                    for k, v in prep_res.source_records_to_upsert.items()
                    if k not in flushed_source_paths
                }
                if remaining_records:
                    t_p0 = time.perf_counter()
                    await asyncio.to_thread(
                        self.parent_store.upsert_source_file_records,
                        remaining_records,
                    )
                    parent_ms_total += (time.perf_counter() - t_p0) * 1000
        except Exception:
            if use_staged and staging_name is not None:
                if promoted:
                    await asyncio.to_thread(
                        self.vector_store.rollback_alias, old_backing, staging_name
                    )
                else:
                    await asyncio.to_thread(self.vector_store.abort_staged_collection, staging_name)
            raise
        finally:
            if bulk_load_active:
                await asyncio.to_thread(self.vector_store.end_bulk_load)

        summary = await asyncio.to_thread(
            self._commit_bm25_and_summarize,
            next_bm25=next_bm25,
            prep_res=prep_res,
            total_parents=total_parents,
            indexed_count=total_indexed,
            empty_sparse_chunks=empty_sparse_chunks,
            embed_stats=embed_stats,
            effective_mode=effective_mode,
            reset=reset,
            streaming_batches=num_batches,
            index_timings_ms={
                "bm25_ms": round(bm25_ms_total, 2),
                "qdrant_upsert_ms": round(qdrant_ms_total, 2),
                "parent_store_ms": round(parent_ms_total, 2),
            },
            t0=t0,
        )
        if not graph_active:
            summary["graph"] = {"enabled": False}
        elif reset:
            summary["graph"] = await self._aupdate_graph_index(
                docs=docs,
                parents=staged_parents_buffer,
                stale_doc_ids=[],
                reset=True,
                skip_graph=skip_graph,
            )
        else:
            comm_info = (
                await self.community_builder.arebuild()
                if graph_mutated
                else {"communities": self.graph_store.get_graph_stats()["communities"]}
            )
            summary["graph"] = self._format_graph_summary(graph_stats_accum, comm_info)
        summary["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
        return summary

    def reconcile_index(self) -> IndexHealthReport:
        """Cross-check Qdrant, ParentStore and BM25 counts, drift & orphaned staging collections."""
        qdrant_points = self.vector_store.count()
        p_stats = self.parent_store.get_stats()
        expected_chunks = p_stats["expected_chunks"]
        bm25_chunks = self.bm25.num_docs
        drift_ratio = round(self.bm25.avg_doc_len_drift_ratio(), 4)
        orphans = self.vector_store.list_orphaned_staging_collections()

        issues: list[str] = []
        if qdrant_points != expected_chunks:
            issues.append(
                f"qdrant_points ({qdrant_points}) != parent_store.expected_chunks ({expected_chunks})"
            )
        if bm25_chunks != expected_chunks:
            issues.append(
                f"bm25_num_chunks ({bm25_chunks}) != parent_store.expected_chunks ({expected_chunks})"
            )
        if drift_ratio > self.config.vector_store.bm25_avg_doc_len_drift_threshold:
            issues.append(
                f"bm25_avg_doc_len drift ({drift_ratio:.2%}) exceeds threshold "
                f"({self.config.vector_store.bm25_avg_doc_len_drift_threshold:.2%})"
            )
        if orphans:
            issues.append(f"orphaned staging collections present: {', '.join(orphans)}")

        return IndexHealthReport(
            healthy=not issues,
            qdrant_points=qdrant_points,
            parent_store_documents=p_stats["documents"],
            parent_store_parents=p_stats["parents"],
            parent_store_expected_chunks=expected_chunks,
            bm25_num_chunks=bm25_chunks,
            bm25_avg_doc_len=round(self.bm25.avg_doc_len, 2),
            bm25_avg_doc_len_drift_ratio=drift_ratio,
            orphaned_staging_collections=orphans,
            issues=issues,
        )

    def _ingestion_lock(self) -> IngestionLock:
        return IngestionLock(
            self.config.resolve_path(self.config.project.ingest_lock_path),
            timeout_seconds=self.config.project.ingest_lock_timeout_seconds,
        )

    def _upsert_graph_payloads(self, payloads: list[DocGraphPayload]) -> None:
        for payload in payloads:
            self.graph_store.upsert_document_graph(
                doc_id=payload.doc_id,
                entities=payload.entities,
                mentions=payload.mentions,
                relations=payload.relations,
            )

    def _commit_graph_payloads(
        self,
        payloads: list[DocGraphPayload],
        stale_doc_ids: list[str],
        reset: bool,
    ) -> bool:
        if reset:
            self.graph_store.clear()
        elif stale_doc_ids:
            self.graph_store.delete_documents(stale_doc_ids)

        self._upsert_graph_payloads(payloads)
        return bool(reset or payloads or stale_doc_ids)

    def _format_graph_summary(
        self,
        stats: ExtractionStats,
        comm_info: dict[str, int],
    ) -> dict[str, Any]:
        return {
            "enabled": True,
            "stats": self.graph_store.get_graph_stats(),
            "docs_extracted": stats.docs_processed,
            "llm_parents_processed": stats.llm_parents_processed,
            "llm_cache_hits": stats.llm_cache_hits,
            "llm_cache_misses": stats.llm_cache_misses,
            "community_rebuild": comm_info,
        }

    async def _aupdate_graph_index(
        self,
        *,
        docs: list[RawDocument],
        parents: list[ParentChunk],
        stale_doc_ids: list[str],
        reset: bool,
        skip_graph: bool,
    ) -> dict[str, Any]:
        if not self.config.graph.enabled or skip_graph:
            return {"enabled": False}
        payloads, stats = await self.graph_extractor.aextract_documents(docs, parents)
        mutated = await asyncio.to_thread(
            self._commit_graph_payloads, payloads, stale_doc_ids, reset
        )
        comm_info = (
            await self.community_builder.arebuild()
            if mutated
            else {"communities": self.graph_store.get_graph_stats()["communities"]}
        )
        return self._format_graph_summary(stats, comm_info)

    def _update_graph_index(
        self,
        *,
        docs: list[RawDocument],
        parents: list[ParentChunk],
        stale_doc_ids: list[str],
        reset: bool,
        skip_graph: bool,
    ) -> dict[str, Any]:
        if not self.config.graph.enabled or skip_graph:
            return {"enabled": False}
        payloads, stats = self.graph_extractor.extract_documents(docs, parents)
        mutated = self._commit_graph_payloads(payloads, stale_doc_ids, reset)
        comm_info = (
            self.community_builder.rebuild()
            if mutated
            else {"communities": self.graph_store.get_graph_stats()["communities"]}
        )
        return self._format_graph_summary(stats, comm_info)

    async def aingest(
        self,
        raw_dir: Path | None = None,
        reset: bool = False,
        skip_vision: bool = False,
        skip_graph: bool = False,
        limit: int | None = None,
        force_reindex: bool = False,
        embedding_mode: str | None = None,
        resume_batch_id: str | None = None,
        allow_mass_prune: bool = False,
    ) -> dict[str, Any]:
        """Run full offline ingestion asynchronously with pre-parse delta, streaming, graph & aliases."""
        t0 = time.perf_counter()
        effective_mode = self._resolve_embedding_mode(embedding_mode, resume_batch_id)
        lock = self._ingestion_lock()
        await asyncio.to_thread(lock.acquire)
        try:
            prep_res = await asyncio.to_thread(
                self._prepare_chunks_for_ingestion,
                raw_dir,
                skip_vision,
                limit,
                reset,
                force_reindex,
                effective_mode,
                allow_mass_prune,
                skip_graph,
            )
            if prep_res.chunking_deferred:
                return await self._arun_streaming_ingest(
                    prep_res, effective_mode, reset, t0, skip_graph=skip_graph
                )

            children = await self.contextual_enricher.aenrich_chunks(
                prep_res.children,
                prep_res.parents,
                docs=prep_res.docs_to_index,
            )
            child_texts = [c.embedding_text for c in children]

            dense_vectors: list[list[float]]
            embed_stats: dict[str, Any]
            if not child_texts and not (
                effective_mode == "azure_batch" and resume_batch_id is not None
            ):
                dense_vectors = []
                embed_stats = {"total": 0, "cache_hits": 0, "cache_misses": 0, "api_batches": 0}
            elif effective_mode == "async":
                dense_vectors, embed_stats = await self.embedder.aembed_texts(child_texts)
            elif effective_mode == "sync":
                dense_vectors, embed_stats = await asyncio.to_thread(
                    self.embedder.embed_texts, child_texts
                )
            else:
                batch_embedder = self._get_batch_embedder(need_async=True)
                dense_vectors, embed_stats = await batch_embedder.aembed_texts(
                    child_texts,
                    resume_batch_id=resume_batch_id,
                )

            summary = await asyncio.to_thread(
                self._index_embedded_chunks,
                prep_res,
                children,
                dense_vectors,
                embed_stats,
                effective_mode,
                reset,
                t0,
            )
            summary["graph"] = await self._aupdate_graph_index(
                docs=prep_res.docs_to_index,
                parents=prep_res.parents,
                stale_doc_ids=prep_res.stale_doc_ids,
                reset=reset,
                skip_graph=skip_graph,
            )
            summary["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
            return summary
        finally:
            lock.release()

    def ingest(
        self,
        raw_dir: Path | None = None,
        reset: bool = False,
        skip_vision: bool = False,
        skip_graph: bool = False,
        limit: int | None = None,
        force_reindex: bool = False,
        embedding_mode: str | None = None,
        resume_batch_id: str | None = None,
        allow_mass_prune: bool = False,
    ) -> dict[str, Any]:
        """Run full offline ingestion: pre-parse delta -> parse -> dedup -> chunk -> embed -> index -> graph."""
        effective_mode = self._resolve_embedding_mode(embedding_mode, resume_batch_id)

        if effective_mode == "async":
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return asyncio.run(
                    self.aingest(
                        raw_dir=raw_dir,
                        reset=reset,
                        skip_vision=skip_vision,
                        skip_graph=skip_graph,
                        limit=limit,
                        force_reindex=force_reindex,
                        embedding_mode="async",
                        resume_batch_id=resume_batch_id,
                        allow_mass_prune=allow_mass_prune,
                    )
                )
            raise RuntimeError(
                "Cannot run synchronous ingest(embedding_mode='async') inside a running event "
                "loop; await pipeline.aingest(...) instead."
            )

        t0 = time.perf_counter()
        with self._ingestion_lock():
            prep_res = self._prepare_chunks_for_ingestion(
                raw_dir,
                skip_vision,
                limit,
                reset,
                force_reindex,
                effective_mode,
                allow_mass_prune,
                skip_graph,
            )
            if prep_res.chunking_deferred:
                return self._run_streaming_ingest(
                    prep_res, effective_mode, reset, t0, skip_graph=skip_graph
                )

            children = self.contextual_enricher.enrich_chunks(
                prep_res.children,
                prep_res.parents,
                docs=prep_res.docs_to_index,
            )
            child_texts = [c.embedding_text for c in children]

            dense_vectors: list[list[float]]
            embed_stats: dict[str, Any]
            if not child_texts and not (
                effective_mode == "azure_batch" and resume_batch_id is not None
            ):
                dense_vectors = []
                embed_stats = {"total": 0, "cache_hits": 0, "cache_misses": 0, "api_batches": 0}
            elif effective_mode == "sync":
                dense_vectors, embed_stats = self.embedder.embed_texts(child_texts)
            else:
                batch_embedder = self._get_batch_embedder(need_async=False)
                dense_vectors, embed_stats = batch_embedder.embed_texts(
                    child_texts,
                    resume_batch_id=resume_batch_id,
                )

            summary = self._index_embedded_chunks(
                prep_res,
                children,
                dense_vectors,
                embed_stats,
                effective_mode,
                reset,
                t0,
            )
            summary["graph"] = self._update_graph_index(
                docs=prep_res.docs_to_index,
                parents=prep_res.parents,
                stale_doc_ids=prep_res.stale_doc_ids,
                reset=reset,
                skip_graph=skip_graph,
            )
            summary["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
            return summary

    def _run_coarse_sync(
        self,
        *,
        rewritten: str,
        sub_queries: list[str],
        hyde_doc: str | None,
        active_filter: RetrievalFilter | None,
        mode: str,
        top_k: int | None,
        record_stage_traces: bool,
        raw_lexical_query: str | None,
        profile: QueryProfile,
    ) -> tuple[list[dict[str, Any]], SearchTrace]:
        w_dense, w_sparse, w_graph_base = compute_adaptive_channel_weights(
            profile,
            base_dense=self.config.vector_store.dense_weight,
            base_sparse=self.config.vector_store.sparse_weight,
            base_graph=self.config.graph.graph_rrf_weight,
            enable_adaptive=self.config.vector_store.enable_adaptive_fusion_weights,
        )

        if mode == "graph_local":
            candidates, _gctx, trace = self.graph_searcher.search_local(
                query=rewritten,
                filters=active_filter,
                top_k=self.config.graph.graph_coarse_top_k,
            )
        elif mode == "graph_global":
            candidates, _gctx, trace = self.graph_searcher.search_global(
                query=rewritten,
                filters=active_filter,
                top_k=top_k or self.config.graph.global_top_communities,
            )
        elif mode in {"hybrid_graph", "hybrid_graph_rerank"} and self.config.graph.enabled:
            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_h = pool.submit(
                    self.searcher.search_multi,
                    sub_queries,
                    hyde_doc,
                    active_filter,
                    "hybrid",
                    record_stage_traces,
                    raw_lexical_query,
                    w_dense,
                    w_sparse,
                )
                fut_g = pool.submit(
                    self.graph_searcher.search_local,
                    rewritten,
                    active_filter,
                    self.config.graph.graph_coarse_top_k,
                    None,
                )
                hybrid_cands, trace = fut_h.result()
                graph_cands, _gctx, g_trace = fut_g.result()

            anchor_score = g_trace.effective_weights.get("graph_anchor_score")
            _, _, w_graph = compute_adaptive_channel_weights(
                profile,
                base_dense=self.config.vector_store.dense_weight,
                base_sparse=self.config.vector_store.sparse_weight,
                base_graph=self.config.graph.graph_rrf_weight,
                top_anchor_score=anchor_score,
                min_anchor_confidence=self.config.graph.min_anchor_confidence,
                enable_adaptive=self.config.vector_store.enable_adaptive_fusion_weights,
            )
            candidates = fuse_hybrid_and_graph(
                hybrid_candidates=hybrid_cands,
                graph_candidates=graph_cands if w_graph > 0.0 else [],
                rrf_k=self.config.vector_store.rrf_k,
                dense_weight=w_dense,
                sparse_weight=w_sparse,
                graph_weight=w_graph,
                fusion_mode=self.config.vector_store.fusion_mode,
                top_n=self.config.vector_store.coarse_top_k,
            )
            trace.graph_top10 = g_trace.graph_top10
            trace.graph_doc_ids = g_trace.graph_doc_ids
            trace.graph_entities = g_trace.graph_entities
            trace.rrf_top10 = [str(c["doc_id"]) for c in candidates[:10]]
            trace.rrf_doc_ids = list(dict.fromkeys(str(c["doc_id"]) for c in candidates))
            trace.timings_ms["graph_ms"] = g_trace.timings_ms.get("graph_ms", 0.0)
            trace.effective_weights = {
                "dense": w_dense,
                "sparse": w_sparse,
                "graph": w_graph,
                **({"graph_anchor_score": anchor_score} if anchor_score is not None else {}),
            }
        else:
            candidates, trace = self.searcher.search_multi(
                queries=sub_queries,
                hyde_document=hyde_doc,
                filters=active_filter,
                mode=mode,
                record_stage_traces=record_stage_traces,
                raw_lexical_query=raw_lexical_query,
                dense_weight=w_dense,
                sparse_weight=w_sparse,
            )
            trace.effective_weights = {"dense": w_dense, "sparse": w_sparse, "graph": w_graph_base}

        if (
            self.config.query_optimizer.auto_filter_mode == "soft_boost"
            and mode not in {"dense", "sparse"}
            and candidates
        ):
            candidates = apply_soft_metadata_boost(
                candidates,
                profile,
                entity_registry=self.entity_registry,
                company_weight=self.config.query_optimizer.soft_boost_company_weight,
                period_weight=self.config.query_optimizer.soft_boost_period_weight,
                period_mismatch_penalty=self.config.query_optimizer.soft_boost_period_mismatch_penalty,
            )
            trace.rrf_top10 = [str(c["doc_id"]) for c in candidates[:10]]
            trace.rrf_doc_ids = list(dict.fromkeys(str(c["doc_id"]) for c in candidates))
        return candidates, trace

    async def _run_coarse_async(
        self,
        *,
        rewritten: str,
        sub_queries: list[str],
        hyde_doc: str | None,
        active_filter: RetrievalFilter | None,
        mode: str,
        top_k: int | None,
        record_stage_traces: bool,
        raw_lexical_query: str | None,
        profile: QueryProfile,
    ) -> tuple[list[dict[str, Any]], SearchTrace]:
        w_dense, w_sparse, w_graph_base = compute_adaptive_channel_weights(
            profile,
            base_dense=self.config.vector_store.dense_weight,
            base_sparse=self.config.vector_store.sparse_weight,
            base_graph=self.config.graph.graph_rrf_weight,
            enable_adaptive=self.config.vector_store.enable_adaptive_fusion_weights,
        )

        if mode == "graph_local":
            candidates, _gctx, trace = await self.graph_searcher.asearch_local(
                query=rewritten,
                filters=active_filter,
                top_k=self.config.graph.graph_coarse_top_k,
            )
        elif mode == "graph_global":
            candidates, _gctx, trace = await self.graph_searcher.asearch_global(
                query=rewritten,
                filters=active_filter,
                top_k=top_k or self.config.graph.global_top_communities,
            )
        elif mode in {"hybrid_graph", "hybrid_graph_rerank"} and self.config.graph.enabled:
            (hybrid_cands, trace), (graph_cands, _gctx, g_trace) = await asyncio.gather(
                self.searcher.asearch_multi(
                    queries=sub_queries,
                    hyde_document=hyde_doc,
                    filters=active_filter,
                    mode="hybrid",
                    record_stage_traces=record_stage_traces,
                    raw_lexical_query=raw_lexical_query,
                    dense_weight=w_dense,
                    sparse_weight=w_sparse,
                ),
                self.graph_searcher.asearch_local(
                    query=rewritten,
                    filters=active_filter,
                    top_k=self.config.graph.graph_coarse_top_k,
                ),
            )
            anchor_score = g_trace.effective_weights.get("graph_anchor_score")
            _, _, w_graph = compute_adaptive_channel_weights(
                profile,
                base_dense=self.config.vector_store.dense_weight,
                base_sparse=self.config.vector_store.sparse_weight,
                base_graph=self.config.graph.graph_rrf_weight,
                top_anchor_score=anchor_score,
                min_anchor_confidence=self.config.graph.min_anchor_confidence,
                enable_adaptive=self.config.vector_store.enable_adaptive_fusion_weights,
            )
            candidates = fuse_hybrid_and_graph(
                hybrid_candidates=hybrid_cands,
                graph_candidates=graph_cands if w_graph > 0.0 else [],
                rrf_k=self.config.vector_store.rrf_k,
                dense_weight=w_dense,
                sparse_weight=w_sparse,
                graph_weight=w_graph,
                fusion_mode=self.config.vector_store.fusion_mode,
                top_n=self.config.vector_store.coarse_top_k,
            )
            trace.graph_top10 = g_trace.graph_top10
            trace.graph_doc_ids = g_trace.graph_doc_ids
            trace.graph_entities = g_trace.graph_entities
            trace.rrf_top10 = [str(c["doc_id"]) for c in candidates[:10]]
            trace.rrf_doc_ids = list(dict.fromkeys(str(c["doc_id"]) for c in candidates))
            trace.timings_ms["graph_ms"] = g_trace.timings_ms.get("graph_ms", 0.0)
            trace.effective_weights = {
                "dense": w_dense,
                "sparse": w_sparse,
                "graph": w_graph,
                **({"graph_anchor_score": anchor_score} if anchor_score is not None else {}),
            }
        else:
            candidates, trace = await self.searcher.asearch_multi(
                queries=sub_queries,
                hyde_document=hyde_doc,
                filters=active_filter,
                mode=mode,
                record_stage_traces=record_stage_traces,
                raw_lexical_query=raw_lexical_query,
                dense_weight=w_dense,
                sparse_weight=w_sparse,
            )
            trace.effective_weights = {"dense": w_dense, "sparse": w_sparse, "graph": w_graph_base}

        if (
            self.config.query_optimizer.auto_filter_mode == "soft_boost"
            and mode not in {"dense", "sparse"}
            and candidates
        ):
            candidates = apply_soft_metadata_boost(
                candidates,
                profile,
                entity_registry=self.entity_registry,
                company_weight=self.config.query_optimizer.soft_boost_company_weight,
                period_weight=self.config.query_optimizer.soft_boost_period_weight,
                period_mismatch_penalty=self.config.query_optimizer.soft_boost_period_mismatch_penalty,
            )
            trace.rrf_top10 = [str(c["doc_id"]) for c in candidates[:10]]
            trace.rrf_doc_ids = list(dict.fromkeys(str(c["doc_id"]) for c in candidates))
        return candidates, trace

    def retrieve(
        self,
        query: str,
        filters: RetrievalFilter | None = None,
        mode: str = "hybrid",
        use_query_optimizer: bool = True,
        apply_rerank: bool | None = None,
        top_k: int | None = None,
        chat_history: str = "",
        record_stage_traces: bool = False,
    ) -> tuple[list[RetrievalResult], SearchTrace]:
        """Run full online retrieval: optimize -> dense/sparse/hybrid/graph -> rerank -> hydrate."""
        t0 = time.perf_counter()
        profile = analyze_query(query, self.entity_registry)
        if use_query_optimizer:
            if self.config.query_optimizer.multi_query_mode == "selective":
                rewritten, sub_queries, hyde_doc = self.query_optimizer.optimize(
                    query, chat_history=chat_history, query_profile=profile
                )
            else:
                rewritten, sub_queries, hyde_doc = self.query_optimizer.optimize(
                    query, chat_history=chat_history
                )
        else:
            rewritten, sub_queries, hyde_doc = query, [query], None

        raw_lexical_query = (
            query
            if (
                use_query_optimizer
                and self.config.query_optimizer.preserve_raw_query
                and not queries_equivalent(rewritten, query)
            )
            else None
        )

        auto_applied: dict[str, Any] = {}
        auto_fallback = False
        active_filter = filters
        if self.config.query_optimizer.auto_filter_mode == "hard_with_fallback":
            active_filter, auto_applied = build_hard_auto_filter(
                profile, filters, include_period=True
            )

        candidates, trace = self._run_coarse_sync(
            rewritten=rewritten,
            sub_queries=sub_queries,
            hyde_doc=hyde_doc,
            active_filter=active_filter,
            mode=mode,
            top_k=top_k,
            record_stage_traces=record_stage_traces,
            raw_lexical_query=raw_lexical_query,
            profile=profile,
        )

        min_hits = max(1, self.config.reranker.min_keep_top_k)
        if auto_applied and len(candidates) < min_hits:
            auto_fallback = True
            if "fiscal_periods" in auto_applied:
                relaxed_filter, relaxed_applied = build_hard_auto_filter(
                    profile, filters, include_period=False
                )
                candidates, trace = self._run_coarse_sync(
                    rewritten=rewritten,
                    sub_queries=sub_queries,
                    hyde_doc=hyde_doc,
                    active_filter=relaxed_filter,
                    mode=mode,
                    top_k=top_k,
                    record_stage_traces=record_stage_traces,
                    raw_lexical_query=raw_lexical_query,
                    profile=profile,
                )
                auto_applied = relaxed_applied
            if len(candidates) < min_hits:
                candidates, trace = self._run_coarse_sync(
                    rewritten=rewritten,
                    sub_queries=sub_queries,
                    hyde_doc=hyde_doc,
                    active_filter=filters,
                    mode=mode,
                    top_k=top_k,
                    record_stage_traces=record_stage_traces,
                    raw_lexical_query=raw_lexical_query,
                    profile=profile,
                )
                auto_applied = {}

        trace.auto_filter_applied = auto_applied
        trace.auto_filter_fallback = auto_fallback
        trace.raw_query = query
        trace.rewritten_query = rewritten
        trace.sub_queries = sub_queries
        trace.hyde_document = hyde_doc

        should_rerank = (
            apply_rerank
            if apply_rerank is not None
            else (mode in {"hybrid_rerank", "hybrid_graph_rerank"} and self.config.reranker.enabled)
        )
        effective_rerank = should_rerank and self.config.reranker.provider != "none"
        trace.rerank_applied = effective_rerank
        if record_stage_traces:
            trace.coarse_parent_ids = list(
                dict.fromkeys(str(c["parent_id"]) for c in candidates if c.get("parent_id"))
            )
        if effective_rerank:
            shortlist, _ = self.reranker._select_rerank_candidates(candidates)
            trace.pre_rerank_doc_ids = list(dict.fromkeys(str(c["doc_id"]) for c in shortlist))
            if record_stage_traces:
                trace.pre_rerank_parent_ids = list(
                    dict.fromkeys(str(c["parent_id"]) for c in shortlist if c.get("parent_id"))
                )
        else:
            trace.pre_rerank_doc_ids = list(trace.rrf_doc_ids)
            if record_stage_traces:
                trace.pre_rerank_parent_ids = list(trace.coarse_parent_ids)
        dropped_docs: list[str] = []
        results, rerank_ms = self.reranker.rerank_and_hydrate(
            query=rewritten,
            candidates=candidates,
            top_k=top_k,
            apply_rerank=should_rerank,
            per_doc_cap_dropped_sink=dropped_docs if record_stage_traces else None,
        )
        trace.rerank_top10 = [r.doc_id for r in results[:10]]
        trace.rerank_doc_ids = list(dict.fromkeys(r.doc_id for r in results))
        if record_stage_traces:
            trace.rerank_parent_ids = list(
                dict.fromkeys(r.parent_id for r in results if r.parent_id)
            )
            trace.per_doc_cap_dropped_doc_ids = dropped_docs
        trace.timings_ms["rerank_ms"] = rerank_ms
        trace.timings_ms["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return results, trace

    async def aretrieve(
        self,
        query: str,
        filters: RetrievalFilter | None = None,
        mode: str = "hybrid",
        use_query_optimizer: bool = True,
        apply_rerank: bool | None = None,
        top_k: int | None = None,
        chat_history: str = "",
        record_stage_traces: bool = False,
    ) -> tuple[list[RetrievalResult], SearchTrace]:
        """Async online retrieval: optimize -> dense/sparse/hybrid/graph -> rerank -> hydrate."""
        t0 = time.perf_counter()
        profile = analyze_query(query, self.entity_registry)
        if use_query_optimizer:
            if self.config.query_optimizer.multi_query_mode == "selective":
                rewritten, sub_queries, hyde_doc = await self.query_optimizer.aoptimize(
                    query, chat_history=chat_history, query_profile=profile
                )
            else:
                rewritten, sub_queries, hyde_doc = await self.query_optimizer.aoptimize(
                    query, chat_history=chat_history
                )
        else:
            rewritten, sub_queries, hyde_doc = query, [query], None

        raw_lexical_query = (
            query
            if (
                use_query_optimizer
                and self.config.query_optimizer.preserve_raw_query
                and not queries_equivalent(rewritten, query)
            )
            else None
        )

        auto_applied: dict[str, Any] = {}
        auto_fallback = False
        active_filter = filters
        if self.config.query_optimizer.auto_filter_mode == "hard_with_fallback":
            active_filter, auto_applied = build_hard_auto_filter(
                profile, filters, include_period=True
            )

        candidates, trace = await self._run_coarse_async(
            rewritten=rewritten,
            sub_queries=sub_queries,
            hyde_doc=hyde_doc,
            active_filter=active_filter,
            mode=mode,
            top_k=top_k,
            record_stage_traces=record_stage_traces,
            raw_lexical_query=raw_lexical_query,
            profile=profile,
        )

        min_hits = max(1, self.config.reranker.min_keep_top_k)
        if auto_applied and len(candidates) < min_hits:
            auto_fallback = True
            if "fiscal_periods" in auto_applied:
                relaxed_filter, relaxed_applied = build_hard_auto_filter(
                    profile, filters, include_period=False
                )
                candidates, trace = await self._run_coarse_async(
                    rewritten=rewritten,
                    sub_queries=sub_queries,
                    hyde_doc=hyde_doc,
                    active_filter=relaxed_filter,
                    mode=mode,
                    top_k=top_k,
                    record_stage_traces=record_stage_traces,
                    raw_lexical_query=raw_lexical_query,
                    profile=profile,
                )
                auto_applied = relaxed_applied
            if len(candidates) < min_hits:
                candidates, trace = await self._run_coarse_async(
                    rewritten=rewritten,
                    sub_queries=sub_queries,
                    hyde_doc=hyde_doc,
                    active_filter=filters,
                    mode=mode,
                    top_k=top_k,
                    record_stage_traces=record_stage_traces,
                    raw_lexical_query=raw_lexical_query,
                    profile=profile,
                )
                auto_applied = {}

        trace.auto_filter_applied = auto_applied
        trace.auto_filter_fallback = auto_fallback
        trace.raw_query = query
        trace.rewritten_query = rewritten
        trace.sub_queries = sub_queries
        trace.hyde_document = hyde_doc

        should_rerank = (
            apply_rerank
            if apply_rerank is not None
            else (mode in {"hybrid_rerank", "hybrid_graph_rerank"} and self.config.reranker.enabled)
        )
        effective_rerank = should_rerank and self.config.reranker.provider != "none"
        trace.rerank_applied = effective_rerank
        if record_stage_traces:
            trace.coarse_parent_ids = list(
                dict.fromkeys(str(c["parent_id"]) for c in candidates if c.get("parent_id"))
            )
        if effective_rerank:
            shortlist, _ = self.reranker._select_rerank_candidates(candidates)
            trace.pre_rerank_doc_ids = list(dict.fromkeys(str(c["doc_id"]) for c in shortlist))
            if record_stage_traces:
                trace.pre_rerank_parent_ids = list(
                    dict.fromkeys(str(c["parent_id"]) for c in shortlist if c.get("parent_id"))
                )
        else:
            trace.pre_rerank_doc_ids = list(trace.rrf_doc_ids)
            if record_stage_traces:
                trace.pre_rerank_parent_ids = list(trace.coarse_parent_ids)
        dropped_docs: list[str] = []
        results, rerank_ms = await self.reranker.arerank_and_hydrate(
            query=rewritten,
            candidates=candidates,
            top_k=top_k,
            apply_rerank=should_rerank,
            per_doc_cap_dropped_sink=dropped_docs if record_stage_traces else None,
        )
        trace.rerank_top10 = [r.doc_id for r in results[:10]]
        trace.rerank_doc_ids = list(dict.fromkeys(r.doc_id for r in results))
        if record_stage_traces:
            trace.rerank_parent_ids = list(
                dict.fromkeys(r.parent_id for r in results if r.parent_id)
            )
            trace.per_doc_cap_dropped_doc_ids = dropped_docs
        trace.timings_ms["rerank_ms"] = rerank_ms
        trace.timings_ms["total_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        return results, trace

    def as_langchain_retriever(
        self,
        top_k: int = 5,
        filters: RetrievalFilter | None = None,
    ) -> EnterpriseHybridRetriever:
        """Expose this pipeline as a standard LangChain ``BaseRetriever``."""
        return EnterpriseHybridRetriever(pipeline=self, top_k=top_k, filters=filters)

    def close(self) -> None:
        if self._batch_embedder is not None:
            self._batch_embedder.close()
        self.contextual_enricher.close()
        self.vector_store.close()
        self.parent_store.close()
        self.graph_store.close()
        self.embed_cache.close()
        self.vision_cache.close()

    async def aclose(self) -> None:
        if self._batch_embedder is not None:
            await self._batch_embedder.aclose()
        self.close()


class EnterpriseHybridRetriever(BaseRetriever):
    """LangChain ``BaseRetriever`` adapter over ``EnterpriseRAGPipeline``."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    pipeline: EnterpriseRAGPipeline
    top_k: int = 5
    filters: RetrievalFilter | None = None

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        hits, _ = self.pipeline.retrieve(query=query, filters=self.filters, top_k=self.top_k)
        return _hits_to_documents(hits)

    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: AsyncCallbackManagerForRetrieverRun,
    ) -> list[Document]:
        hits, _ = await self.pipeline.aretrieve(query=query, filters=self.filters, top_k=self.top_k)
        return _hits_to_documents(hits)


def _count_formats(docs: list[RawDocument]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for d in docs:
        fmt = d.metadata.file_format
        counts[fmt] = counts.get(fmt, 0) + 1
    return counts
