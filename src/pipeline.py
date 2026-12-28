"""End-to-end orchestration facade for async/batch ingestion, delta/tombstone sync & retrieval."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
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
from src.indexing.bm25 import BM25SparseEncoder
from src.indexing.parent_store import ParentStore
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
from src.preprocessing.router import parse_directory
from src.retrieval.hybrid_search import HybridSearcher
from src.retrieval.query_optimizer import QueryOptimizer
from src.retrieval.reranker import RerankerPipeline
from src.schemas import (
    ChildChunk,
    DedupReport,
    ParentChunk,
    RawDocument,
    RetrievalFilter,
    RetrievalResult,
    SearchTrace,
)

logger = logging.getLogger(__name__)

_VALID_EMBEDDING_MODES = {"async", "sync", "azure_batch"}


@dataclass
class _IngestPrepResult:
    raw_docs: list[RawDocument]
    docs_to_chunk: list[RawDocument]
    docs_to_index: list[RawDocument]
    doc_signatures: dict[str, str]
    skipped_unchanged_docs: int
    stale_doc_ids: list[str]
    qa_records: list[dict[str, Any]]
    dedup_report: DedupReport
    parents: list[ParentChunk]
    children: list[ChildChunk]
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


def _compute_doc_signature(
    doc: RawDocument,
    vision_engine: str,
    chunk_cfg_sig: str,
    embed_model_version: str,
) -> str:
    """Composite content + pipeline config signature for delta skipping during incremental runs."""
    base_hash = doc.metadata.doc_hash or hashlib.sha256(doc.content.encode("utf-8")).hexdigest()
    raw = f"{base_hash}|{vision_engine}|{chunk_cfg_sig}|{embed_model_version}"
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


class EnterpriseRAGPipeline:
    """Unified runtime owning caches, vector store, parent store, optimizer & reranker."""

    def __init__(self, config: AppConfig, enable_llm_components: bool = True) -> None:
        self.config = config
        self.embed_cache = EmbeddingCache(config.resolve_path(config.embedding.cache_path))
        self.vision_cache = VisionDescriptionCache(
            config.resolve_path(config.preprocessing.vision_cache_path)
        )
        self.parent_store = ParentStore(config.resolve_path(config.project.parent_store_path))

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
        else:
            self.bm25 = BM25SparseEncoder(
                k1=config.vector_store.bm25_k1, b=config.vector_store.bm25_b
            )

        self.vector_store = QdrantHybridStore(
            config=config.vector_store,
            vector_dim=config.embedding.active_dimensions,
            bm25_encoder=self.bm25,
            storage_path=config.resolve_path(config.vector_store.storage_path),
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
            use_native_hybrid=config.vector_store.use_native_hybrid,
        )
        self.reranker = RerankerPipeline(
            config=config.reranker,
            parent_store=self.parent_store,
            llm=self.fast_llm,
            is_mock_llm=is_mock_llm,
        )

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
    ) -> _IngestPrepResult:
        """Parse, deduplicate, compute delta/tombstone sets, and chunk changed docs (no index writes)."""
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

        # Stage 1: Parse complex multimodal files
        raw_docs = parse_directory(target_dir, config=self.config, analyzer=analyzer, limit=limit)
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
            )

        # Persist cleaned parsed documents JSONL
        parsed_path = self.config.resolve_path(self.config.project.parsed_docs_path)
        parsed_path.parent.mkdir(parents=True, exist_ok=True)
        with parsed_path.open("w", encoding="utf-8") as f:
            for d in raw_docs:
                f.write(d.model_dump_json() + "\n")

        # Export 5% QA sample prioritizing tables & images
        qa_records = export_qa_sample(
            raw_docs,
            output_path=self.config.resolve_path(prep.qa_sample_path),
            sample_ratio=prep.qa_sample_ratio,
        )

        # Stage 1b: MinHash + LSH near-duplicate detection
        deduplicator = MinHashDeduplicator(
            jaccard_threshold=prep.dedup_jaccard_threshold,
            num_perm=prep.dedup_num_perm,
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
        if prep.dedup_scope == "document":
            docs_to_chunk, dedup_report = deduplicator.deduplicate_documents(raw_docs)
            dedup_report_path.write_text(dedup_report.model_dump_json(indent=2), encoding="utf-8")

        # Stage 1c: Delta change detection & stale tombstone identification (deferred until indexing)
        ctx_sig = (
            f"|ctx=True|ctx_model={self.config.llm.fast_model_name}"
            if self.config.embedding.enable_contextual_enrichment
            else "|ctx=False"
        )
        chunk_cfg_sig = (
            json.dumps(self.config.chunking.model_dump(mode="json"), sort_keys=True)
            + f"|k1={self.config.vector_store.bm25_k1}"
            + f"|b={self.config.vector_store.bm25_b}"
            + f"|tb={self.config.vector_store.bm25_title_boost}"
            + ctx_sig
        )
        doc_signatures = {
            d.doc_id: _compute_doc_signature(d, ocr_engine, chunk_cfg_sig, self.embed_model_version)
            for d in docs_to_chunk
        }

        stale_doc_ids: list[str] = []
        skipped_unchanged_docs = 0

        if reset:
            docs_to_index = docs_to_chunk
        else:
            stored_hashes = self.parent_store.get_doc_hashes()
            collection_exists = self.vector_store.collection_exists()
            if not collection_exists or force_reindex:
                docs_to_index = docs_to_chunk
            else:
                docs_to_index = [
                    d
                    for d in docs_to_chunk
                    if stored_hashes.get(d.doc_id) != doc_signatures[d.doc_id]
                ]
                skipped_unchanged_docs = len(docs_to_chunk) - len(docs_to_index)

            if limit is None:
                current_ids = {d.doc_id for d in docs_to_chunk}
                stale_doc_ids = sorted(set(stored_hashes.keys()) - current_ids)

        # Stage 2: LangChain Parent-Child semantic chunking (only for changed/new docs)
        chunker = ParentChildChunker(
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
        )
        parents, children = chunker.chunk_documents(docs_to_index)

        if prep.dedup_scope == "chunk":
            children, dedup_report = deduplicator.deduplicate_chunks(children)
            dedup_report_path.write_text(dedup_report.model_dump_json(indent=2), encoding="utf-8")

        return _IngestPrepResult(
            raw_docs=raw_docs,
            docs_to_chunk=docs_to_chunk,
            docs_to_index=docs_to_index,
            doc_signatures=doc_signatures,
            skipped_unchanged_docs=skipped_unchanged_docs,
            stale_doc_ids=stale_doc_ids,
            qa_records=qa_records,
            dedup_report=dedup_report,
            parents=parents,
            children=children,
            ocr_engine=ocr_engine,
            ocr_backend=ocr_backend,
            analyzer=analyzer,
        )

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

        # Stage 4: Compute next BM25 state on an isolated copy so failed Qdrant writes /
        # rolled-back alias rebuilds never corrupt live self.bm25 or self.vector_store.bm25.
        if reset:
            next_bm25 = BM25SparseEncoder(
                k1=self.config.vector_store.bm25_k1,
                b=self.config.vector_store.bm25_b,
            )
        else:
            next_bm25 = self.bm25.clone()
            for stale_id in prep_res.stale_doc_ids:
                next_bm25.remove_doc_stats(stale_id)

        texts_by_doc: dict[str, list[str]] = {d.doc_id: [] for d in prep_res.docs_to_index}
        for ch in children:
            texts_by_doc.setdefault(ch.doc_id, []).append(ch.text)
        for doc_id, doc_texts in texts_by_doc.items():
            next_bm25.update_doc_stats(doc_id, doc_texts)

        title_boost = self.config.vector_store.bm25_title_boost
        for ch in children:
            ch.sparse_vector = next_bm25.encode_document(
                ch.text,
                title_boost_text=_build_title_boost_text(ch),
                title_boost=title_boost,
            )
        empty_sparse_chunks = sum(1 for ch in children if not ch.sparse_vector)

        # Stage 5: Upsert Qdrant (optional zero-downtime staging + alias swap) & ParentStore v2
        indexed_hashes = {
            d.doc_id: prep_res.doc_signatures[d.doc_id] for d in prep_res.docs_to_index
        }
        chunk_counts = {
            d.doc_id: len(texts_by_doc.get(d.doc_id, [])) for d in prep_res.docs_to_index
        }

        if reset and self.config.vector_store.use_collection_aliases:
            staging_name = self.vector_store.begin_staged_collection()
            try:
                indexed_count = self.vector_store.upsert_chunks(
                    children, collection_name_override=staging_name
                )
                self.vector_store.promote_staged_collection(staging_name)
            except Exception:
                self.vector_store.abort_staged_collection(staging_name)
                raise
            self.parent_store.clear()
            self.parent_store.upsert_documents(
                prep_res.docs_to_index,
                doc_hashes=indexed_hashes,
                chunk_counts=chunk_counts,
            )
            self.parent_store.upsert_parents(prep_res.parents)
        elif reset:
            self.vector_store.ensure_collection(recreate=True)
            indexed_count = self.vector_store.upsert_chunks(children)
            self.parent_store.clear()
            self.parent_store.upsert_documents(
                prep_res.docs_to_index,
                doc_hashes=indexed_hashes,
                chunk_counts=chunk_counts,
            )
            self.parent_store.upsert_parents(prep_res.parents)
        else:
            self.vector_store.ensure_collection(recreate=False)
            if prep_res.stale_doc_ids:
                self.vector_store.delete_by_doc_ids(prep_res.stale_doc_ids)
                self.parent_store.delete_documents(prep_res.stale_doc_ids)
            indexed_count = self.vector_store.upsert_chunks(children) if children else 0
            empty_reindexed = [
                d.doc_id for d in prep_res.docs_to_index if not texts_by_doc.get(d.doc_id)
            ]
            if empty_reindexed:
                self.vector_store.delete_by_doc_ids(empty_reindexed)
            if prep_res.docs_to_index:
                self.parent_store.upsert_documents(
                    prep_res.docs_to_index,
                    doc_hashes=indexed_hashes,
                    chunk_counts=chunk_counts,
                )
                if prep_res.parents:
                    self.parent_store.upsert_parents(prep_res.parents)
                if empty_reindexed:
                    self.parent_store.delete_parents_for_docs(empty_reindexed)

        # Commit live BM25 state and persist atomically only after Qdrant & ParentStore succeed.
        self.bm25 = next_bm25
        self.vector_store.bm25 = next_bm25
        self.searcher.vector_store = self.vector_store
        if reset or prep_res.docs_to_index or prep_res.stale_doc_ids or not self.bm25_path.exists():
            self.bm25.save(self.bm25_path)

        elapsed_s = round(time.perf_counter() - t0, 2)
        return {
            "elapsed_seconds": elapsed_s,
            "parsed_documents": len(prep_res.raw_docs),
            "kept_documents": len(prep_res.docs_to_chunk),
            "indexed_documents": len(prep_res.docs_to_index),
            "skipped_unchanged_documents": prep_res.skipped_unchanged_docs,
            "pruned_stale_documents": len(prep_res.stale_doc_ids),
            "qa_sample_count": len(prep_res.qa_records),
            "dedup_dropped": prep_res.dedup_report.total_dropped,
            "parent_chunks": len(prep_res.parents),
            "child_chunks_indexed": indexed_count,
            "empty_sparse_chunks": empty_sparse_chunks,
            "bm25_avg_doc_len": round(self.bm25.avg_doc_len, 2),
            "bm25_num_chunks": self.bm25.num_docs,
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

    async def aingest(
        self,
        raw_dir: Path | None = None,
        reset: bool = False,
        skip_vision: bool = False,
        limit: int | None = None,
        force_reindex: bool = False,
        embedding_mode: str | None = None,
        resume_batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Run full offline ingestion asynchronously with delta/tombstone sync & alias support."""
        t0 = time.perf_counter()
        effective_mode = self._resolve_embedding_mode(embedding_mode, resume_batch_id)

        prep_res = await asyncio.to_thread(
            self._prepare_chunks_for_ingestion,
            raw_dir,
            skip_vision,
            limit,
            reset,
            force_reindex,
        )
        children = await self.contextual_enricher.aenrich_chunks(
            prep_res.children,
            prep_res.parents,
        )
        child_texts = [c.text for c in children]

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

        return await asyncio.to_thread(
            self._index_embedded_chunks,
            prep_res,
            children,
            dense_vectors,
            embed_stats,
            effective_mode,
            reset,
            t0,
        )

    def ingest(
        self,
        raw_dir: Path | None = None,
        reset: bool = False,
        skip_vision: bool = False,
        limit: int | None = None,
        force_reindex: bool = False,
        embedding_mode: str | None = None,
        resume_batch_id: str | None = None,
    ) -> dict[str, Any]:
        """Run full offline ingestion: parse -> dedup -> delta -> chunk -> embed -> index."""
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
                        limit=limit,
                        force_reindex=force_reindex,
                        embedding_mode="async",
                        resume_batch_id=resume_batch_id,
                    )
                )
            raise RuntimeError(
                "Cannot run synchronous ingest(embedding_mode='async') inside a running event "
                "loop; await pipeline.aingest(...) instead."
            )

        t0 = time.perf_counter()
        prep_res = self._prepare_chunks_for_ingestion(
            raw_dir, skip_vision, limit, reset, force_reindex
        )
        children = self.contextual_enricher.enrich_chunks(prep_res.children, prep_res.parents)
        child_texts = [c.text for c in children]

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

        return self._index_embedded_chunks(
            prep_res,
            children,
            dense_vectors,
            embed_stats,
            effective_mode,
            reset,
            t0,
        )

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
        """Run full online retrieval: optimize -> coarse dense/sparse/hybrid -> rerank -> hydrate."""
        t0 = time.perf_counter()
        if use_query_optimizer:
            rewritten, sub_queries, hyde_doc = self.query_optimizer.optimize(
                query, chat_history=chat_history
            )
        else:
            rewritten, sub_queries, hyde_doc = query, [query], None

        candidates, trace = self.searcher.search_multi(
            queries=sub_queries,
            hyde_document=hyde_doc,
            filters=filters,
            mode=mode,
            record_stage_traces=record_stage_traces,
        )
        trace.raw_query = query
        trace.rewritten_query = rewritten
        trace.sub_queries = sub_queries
        trace.hyde_document = hyde_doc

        # For ablation modes dense/sparse/hybrid without reranking, disable rerank step.
        should_rerank = (
            apply_rerank
            if apply_rerank is not None
            else (mode == "hybrid_rerank" and self.config.reranker.enabled)
        )
        results, rerank_ms = self.reranker.rerank_and_hydrate(
            query=rewritten,
            candidates=candidates,
            top_k=top_k,
            apply_rerank=should_rerank,
        )
        trace.rerank_top10 = [r.doc_id for r in results[:10]]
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
        """Async online retrieval: optimize -> batched async dense/sparse/hybrid -> rerank -> hydrate."""
        t0 = time.perf_counter()
        if use_query_optimizer:
            rewritten, sub_queries, hyde_doc = await asyncio.to_thread(
                self.query_optimizer.optimize,
                query,
                chat_history,
            )
        else:
            rewritten, sub_queries, hyde_doc = query, [query], None

        candidates, trace = await self.searcher.asearch_multi(
            queries=sub_queries,
            hyde_document=hyde_doc,
            filters=filters,
            mode=mode,
            record_stage_traces=record_stage_traces,
        )
        trace.raw_query = query
        trace.rewritten_query = rewritten
        trace.sub_queries = sub_queries
        trace.hyde_document = hyde_doc

        should_rerank = (
            apply_rerank
            if apply_rerank is not None
            else (mode == "hybrid_rerank" and self.config.reranker.enabled)
        )
        results, rerank_ms = await asyncio.to_thread(
            self.reranker.rerank_and_hydrate,
            rewritten,
            candidates,
            top_k,
            None,
            should_rerank,
        )
        trace.rerank_top10 = [r.doc_id for r in results[:10]]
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
