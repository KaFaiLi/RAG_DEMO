"""End-to-end orchestration facade for ingestion, delta/tombstone sync, retrieval & cleanup."""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.decisions import BaseDecisionModel
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict

from src.cache import EmbeddingCache, VisionDescriptionCache
from src.chunking.parent_child import ParentChildChunker
from src.config import AppConfig
from src.embedding.embedder import CachedBatchEmbedder
from src.indexing.bm25 import BM25SparseEncoder
from src.indexing.parent_store import ParentStore
from src.indexing.vector_store import QdrantHybridStore
from src.llm_factory import create_chat_llm, create_decision_model, create_embeddings
from src.preprocessing.deduplicator import MinHashDeduplicator
from src.preprocessing.image_processor import ImageAnalyzer
from src.preprocessing.metadata_extractor import enrich_metadata
from src.preprocessing.ocr_backends import create_ocr_backend
from src.preprocessing.ocr_router import create_route_decider
from src.preprocessing.qa_sampler import export_qa_sample
from src.preprocessing.router import parse_directory
from src.retrieval.hybrid_search import HybridSearcher
from src.retrieval.query_optimizer import QueryOptimizer
from src.retrieval.reranker import RerankerPipeline
from src.schemas import (
    ChildChunk,
    DedupReport,
    RawDocument,
    RetrievalFilter,
    RetrievalResult,
    SearchTrace,
)

logger = logging.getLogger(__name__)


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
            max_concurrency=config.embedding.max_concurrency,
        )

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

    def ingest(
        self,
        raw_dir: Path | None = None,
        reset: bool = False,
        skip_vision: bool = False,
        limit: int | None = None,
        force_reindex: bool = False,
    ) -> dict[str, Any]:
        """Run offline ingestion with delta skipping, tombstone pruning & optional alias swaps."""
        t0 = time.perf_counter()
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

        # Stage 1c: Delta change detection & stale tombstone pruning
        chunk_cfg_sig = (
            json.dumps(self.config.chunking.model_dump(mode="json"), sort_keys=True)
            + f"|k1={self.config.vector_store.bm25_k1}"
            + f"|b={self.config.vector_store.bm25_b}"
            + f"|tb={self.config.vector_store.bm25_title_boost}"
        )
        doc_signatures = {
            d.doc_id: _compute_doc_signature(d, ocr_engine, chunk_cfg_sig, self.embed_model_version)
            for d in docs_to_chunk
        }

        stale_doc_ids: list[str] = []
        skipped_unchanged_docs = 0

        if reset:
            docs_to_index = docs_to_chunk
            self.bm25 = BM25SparseEncoder(
                k1=self.config.vector_store.bm25_k1,
                b=self.config.vector_store.bm25_b,
            )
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
                if stale_doc_ids:
                    self.vector_store.delete_by_doc_ids(stale_doc_ids)
                    self.parent_store.delete_documents(stale_doc_ids)
                    for stale_id in stale_doc_ids:
                        self.bm25.remove_doc_stats(stale_id)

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

        # Stage 3: Cached batch embedding (Azure OpenAI or explicit mock)
        child_texts = [c.text for c in children]
        if child_texts:
            dense_vectors, embed_stats = self.embedder.embed_texts(child_texts)
            for ch, vec in zip(children, dense_vectors, strict=True):
                ch.dense_vector = vec
        else:
            embed_stats = {"total": 0, "cache_hits": 0, "cache_misses": 0, "api_batches": 0}

        # Stage 4: Update incremental BM25 length stats & encode sparse vectors (BM25F title boost)
        texts_by_doc: dict[str, list[str]] = {d.doc_id: [] for d in docs_to_index}
        for ch in children:
            texts_by_doc.setdefault(ch.doc_id, []).append(ch.text)
        for doc_id, doc_texts in texts_by_doc.items():
            self.bm25.update_doc_stats(doc_id, doc_texts)

        self.vector_store.bm25 = self.bm25
        self.searcher.vector_store = self.vector_store

        title_boost = self.config.vector_store.bm25_title_boost
        for ch in children:
            ch.sparse_vector = self.bm25.encode_document(
                ch.text,
                title_boost_text=_build_title_boost_text(ch),
                title_boost=title_boost,
            )
        empty_sparse_chunks = sum(1 for ch in children if not ch.sparse_vector)

        # Stage 5: Upsert Qdrant (optional zero-downtime staging + alias swap) & ParentStore v2
        indexed_hashes = {d.doc_id: doc_signatures[d.doc_id] for d in docs_to_index}
        chunk_counts = {d.doc_id: len(texts_by_doc.get(d.doc_id, [])) for d in docs_to_index}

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
                docs_to_index, doc_hashes=indexed_hashes, chunk_counts=chunk_counts
            )
            self.parent_store.upsert_parents(parents)
        elif reset:
            self.vector_store.ensure_collection(recreate=True)
            indexed_count = self.vector_store.upsert_chunks(children)
            self.parent_store.clear()
            self.parent_store.upsert_documents(
                docs_to_index, doc_hashes=indexed_hashes, chunk_counts=chunk_counts
            )
            self.parent_store.upsert_parents(parents)
        else:
            self.vector_store.ensure_collection(recreate=False)
            indexed_count = self.vector_store.upsert_chunks(children) if children else 0
            empty_reindexed = [d.doc_id for d in docs_to_index if not texts_by_doc.get(d.doc_id)]
            if empty_reindexed:
                self.vector_store.delete_by_doc_ids(empty_reindexed)
            if docs_to_index:
                self.parent_store.upsert_documents(
                    docs_to_index, doc_hashes=indexed_hashes, chunk_counts=chunk_counts
                )
                if parents:
                    self.parent_store.upsert_parents(parents)
                if empty_reindexed:
                    self.parent_store.delete_parents_for_docs(empty_reindexed)

        if reset or docs_to_index or stale_doc_ids or not self.bm25_path.exists():
            self.bm25.save(self.bm25_path)

        elapsed_s = round(time.perf_counter() - t0, 2)
        summary = {
            "elapsed_seconds": elapsed_s,
            "parsed_documents": len(raw_docs),
            "kept_documents": len(docs_to_chunk),
            "indexed_documents": len(docs_to_index),
            "skipped_unchanged_documents": skipped_unchanged_docs,
            "pruned_stale_documents": len(stale_doc_ids),
            "qa_sample_count": len(qa_records),
            "dedup_dropped": dedup_report.total_dropped,
            "parent_chunks": len(parents),
            "child_chunks_indexed": indexed_count,
            "empty_sparse_chunks": empty_sparse_chunks,
            "bm25_avg_doc_len": round(self.bm25.avg_doc_len, 2),
            "bm25_num_chunks": self.bm25.num_docs,
            "embedding_stats": embed_stats,
            "embedding_model": self.embed_model_version,
            "vision_engine": ocr_engine,
            "ocr_backend": ocr_backend.version if ocr_backend is not None else None,
            "image_routing_counts": dict(analyzer.route_counts),
            "total_images_extracted": sum(len(d.images) for d in docs_to_chunk),
            "formats": _count_formats(docs_to_chunk),
        }
        return summary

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

    def as_langchain_retriever(
        self,
        top_k: int = 5,
        filters: RetrievalFilter | None = None,
    ) -> EnterpriseHybridRetriever:
        """Expose this pipeline as a standard LangChain ``BaseRetriever``."""
        return EnterpriseHybridRetriever(pipeline=self, top_k=top_k, filters=filters)

    def close(self) -> None:
        self.vector_store.close()
        self.parent_store.close()
        self.embed_cache.close()
        self.vision_cache.close()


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


def _count_formats(docs: list[RawDocument]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for d in docs:
        fmt = d.metadata.file_format
        counts[fmt] = counts.get(fmt, 0) + 1
    return counts
