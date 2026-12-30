"""Centralized configuration loader combining config/config.yaml and .env secrets."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

load_dotenv(override=False)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ProjectConfig(BaseModel):
    name: str = "enterprise-finance-rag"
    raw_data_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    images_dir: str = "data/processed/images"
    eval_dir: str = "data/eval"
    manifest_path: str = "data/raw/manifest.json"
    parent_store_path: str = "data/parent_store.db"
    bm25_stats_path: str = "data/processed/bm25_stats.json"
    parsed_docs_path: str = "data/processed/parsed_docs.jsonl"
    dedup_report_path: str = "data/processed/dedup_report.json"
    embedding_batch_state_path: str = "data/processed/embedding_batch_state.json"
    company_aliases_path: str = "config/company_aliases.yaml"
    financial_synonyms_path: str = "config/financial_synonyms.yaml"
    ingest_doc_batch_size: int = 32
    ingest_lock_path: str = "data/processed/.ingest.lock"
    ingest_lock_timeout_seconds: float = 0.0
    max_stale_prune_ratio: float = 0.50


class AzureOpenAIConfig(BaseModel):
    api_version_default: str = "2025-04-01-preview"
    max_retries: int = 4
    timeout_seconds: int = 60
    temperature: float | None = None
    reasoning_effort: Literal["none", "minimal", "low", "medium", "high"] | None = None


class PdfParsingConfig(BaseModel):
    """Layout-aware PDF parsing knobs (generic across digital, scanned, hybrid & multi-column)."""

    table_strategy: Literal["auto", "lines", "text", "none"] = "auto"
    min_text_chars: int = 40
    max_garbled_ratio: float = 0.30
    image_coverage_raster_ratio: float = 0.50
    render_vector_chart_pages: bool = True
    vector_chart_min_drawings: int = 60
    max_vector_pages_per_doc: int = 6
    raster_dpi: int = 180
    remove_running_headers: bool = True
    running_header_min_page_ratio: float = 0.5
    running_header_margin_ratio: float = 0.08
    detect_headings: bool = True
    heading_size_ratio: float = 1.2
    multi_column: bool = True
    merge_cross_page_tables: bool = True
    dehyphenate: bool = True


class PreprocessingConfig(BaseModel):
    ocr_engine: Literal["hybrid", "azure_vision", "paddleocr", "none"] = "azure_vision"
    ocr_backend: str = "paddleocr"
    ocr_api_url: str | None = None
    ocr_model_name: str = "deepseek-ocr"
    routing_decider: Literal["azure_decisions", "openai_decisions", "heuristic"] = "azure_decisions"
    decision_min_confidence: float = 0.75
    decision_fallback_route: Literal["ocr", "vision", "ocr_plus_vision"] = "vision"
    hybrid_min_ocr_chars: int = 40
    hybrid_min_ocr_confidence: float = 0.85
    hybrid_min_text_area_ratio: float = 0.08
    enable_vision_descriptions: bool = True
    max_images_per_doc: int = 12
    min_image_width: int = 120
    min_image_height: int = 80
    enhance_images_for_ocr: bool = True
    qa_sample_ratio: float = 0.05
    qa_sample_path: str = "data/processed/qa_sample.jsonl"
    dedup_jaccard_threshold: float = 0.85
    dedup_num_perm: int = 128
    dedup_scope: Literal["document", "chunk"] = "document"
    dedup_finance_aware: bool = True
    dedup_numeric_min_jaccard: float = Field(default=0.50, ge=0.0, le=1.0)
    max_xlsx_rows_per_chunk_block: int = 45
    max_xlsx_sheets_per_workbook: int = 40
    max_xlsx_columns: int = 64
    max_csv_rows: int = 1000
    excel_priority_sheets_first: bool = True
    use_llm_metadata_fallback: bool = False
    vision_cache_path: str = "data/vision_cache.db"
    pdf: PdfParsingConfig = Field(default_factory=PdfParsingConfig)


class ChunkingConfig(BaseModel):
    parent_token_size: int = 1024
    parent_max_token_size: int = 1200
    child_token_size: int = 256
    child_overlap_ratio: float = 0.15
    min_chunk_tokens: int = 24
    table_aware: bool = True
    table_row_overlap: int = 0
    preserve_table_row_groups: bool = True
    enable_structural_context: bool = True
    emit_table_synopses: bool = True
    tiktoken_encoding: str = "cl100k_base"
    separators: list[str] = Field(
        default_factory=lambda: [
            "\n# ",
            "\n## ",
            "\n### ",
            "\n\n",
            "\n",
            "。",
            "！",
            "？",
            "；",
            ". ",
            " ",
        ]
    )


class EmbeddingConfig(BaseModel):
    provider: Literal["azure", "mock"] = "azure"
    mode: Literal["async", "sync", "azure_batch"] = "async"
    model_name: str = "text-embedding-3-large"
    dimensions: int = 3072
    mock_dimensions: int = 256
    max_tokens: int = 8191
    batch_size: int = 32
    max_tokens_per_batch: int = 24000
    max_concurrency: int = 4
    max_retries: int = 4
    retry_base_seconds: float = 1.0
    retry_max_seconds: float = 30.0
    rate_limit_cooldown_seconds: float = 2.0
    query_instruction: str = ""
    document_instruction: str = ""
    enable_contextual_enrichment: bool = False
    batch_api_poll_interval_seconds: float = 15.0
    batch_api_timeout_seconds: float = 3600.0
    batch_api_min_misses: int = 250
    batch_api_max_inputs_per_file: int = 50000
    cache_path: str = "data/embedding_cache.db"

    @property
    def active_dimensions(self) -> int:
        if self.provider == "mock":
            return self.mock_dimensions
        env_dim = os.getenv("AZURE_OPENAI_EMBEDDING_DIMENSIONS")
        if env_dim and env_dim.strip().isdigit():
            return int(env_dim.strip())
        return self.dimensions


class LLMConfig(BaseModel):
    provider: Literal["azure", "mock"] = "azure"
    model_name: str = "gpt-4o"
    fast_model_name: str = "gpt-4o-mini"
    vision_model_name: str = "gpt-4o"
    decisions_model_name: str = "gpt-6-luna"


class VectorStoreConfig(BaseModel):
    backend: Literal["qdrant"] = "qdrant"
    storage_path: str = "data/qdrant_storage"
    collection_name: str = "finance_enterprise_rag"
    url: str | None = None
    prefer_grpc: bool = False
    timeout_seconds: int = 30
    max_retries: int = 3
    retry_base_seconds: float = 0.5
    retry_max_seconds: float = 10.0
    upsert_batch_size: int = 128
    bulk_defer_indexing: bool = True
    distance: Literal["cosine", "dot", "euclid"] = "cosine"
    hnsw_m: int = 16
    hnsw_ef_construction: int = 200
    hnsw_ef: int = 64
    on_disk_vectors: bool = False
    sparse_on_disk: bool = False
    quantization: Literal["none", "scalar_int8", "binary", "product"] = "none"
    quantization_always_ram: bool = True
    quantization_rescore: bool = True
    quantization_oversampling: float = 2.0
    fusion_mode: Literal["rrf", "dbsf"] = "rrf"
    rrf_k: int = 60
    dense_weight: float = 1.0
    sparse_weight: float = 1.0
    enable_adaptive_fusion_weights: bool = True
    use_native_hybrid: bool = True
    use_grouped_search: bool = False
    grouped_search_group_size: int = 2
    use_collection_aliases: bool = False
    coarse_top_k: int = 100
    bm25_k1: float = 1.5
    bm25_b: float = 0.75
    bm25_title_boost: float = 1.5
    bm25_context_boost: float = Field(default=0.7, ge=0.0)
    bm25_query_stem_weight: float = Field(default=0.55, ge=0.0, le=1.0)
    bm25_query_bigram_weight: float = Field(default=0.65, ge=0.0, le=1.0)
    bm25_query_synonym_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    bm25_avg_doc_len_drift_threshold: float = 0.25
    store_bm25_in_parent_store: bool = True
    sqlite_vacuum_after_reset: bool = False


class RerankerConfig(BaseModel):
    enabled: bool = True
    provider: Literal["azure_llm", "cross_encoder", "lexical", "none"] = "azure_llm"
    model_name: str = "gpt-4o-mini"
    candidate_limit: int = 20
    max_passage_chars: int = Field(default=2400, ge=100)
    pre_rerank_max_chunks_per_doc: int = 4
    final_top_k: int = 5
    max_chunks_per_doc: int = 2
    neighbor_window: int = 0
    adaptive_neighbor_window: bool = True
    max_hydrated_chars: int = Field(default=6000, ge=1000)
    enrich_passage_metadata: bool = True
    coarse_score_blend_weight: float = Field(default=0.0, ge=0.0, le=0.5)
    abstention_score_floor: float = Field(default=0.0, ge=0.0, le=1.0)
    calibration_path: str | None = None
    min_relevance_score: float = Field(default=0.0, ge=0.0, le=1.0)
    score_drop_ratio: float = Field(default=0.0, ge=0.0, lt=1.0)
    min_keep_top_k: int = Field(default=1, ge=0)


class QueryOptimizerConfig(BaseModel):
    enable_rewriting: bool = True
    preserve_raw_query: bool = True
    enable_hyde: bool = False
    multi_query_mode: Literal["off", "always", "selective"] = "off"
    multi_query_count: int = 3
    auto_filter_mode: Literal["off", "soft_boost", "hard_with_fallback"] = "soft_boost"
    soft_boost_company_weight: float = Field(default=0.12, ge=0.0, le=1.0)
    soft_boost_period_weight: float = Field(default=0.15, ge=0.0, le=1.0)
    soft_boost_period_mismatch_penalty: float = Field(default=0.90, gt=0.0, le=1.0)
    reference_date: str = "2026-12-27"


class AgentConfig(BaseModel):
    max_iterations: int = 8
    default_top_k: int = 6
    preview_chars: int = 750
    use_query_optimizer_in_agent: bool = False
    routing_mode: Literal["auto", "fast_rag", "agentic", "global_map_reduce"] = "auto"
    router_agentic_threshold: float = Field(default=0.55, ge=0.1, le=0.95)
    router_llm_uncertainty_margin: float = Field(default=0.18, ge=0.0, le=0.5)
    enable_verifier: bool = True
    enable_llm_faithfulness_check: bool = False
    max_repair_attempts: int = 1
    enable_excel_tool: bool = True
    enable_image_tool: bool = True
    enable_vision_zoom_tool: bool = True
    enable_calculator_tool: bool = True
    enable_graph_tools: bool = True
    enable_memory: bool = True


class GraphConfig(BaseModel):
    """Knowledge-graph storage, extraction, community detection & local/global retrieval knobs."""

    enabled: bool = True
    backend: Literal["sqlite"] = "sqlite"
    storage_path: str = "data/graph_store.db"
    enable_deterministic_extraction: bool = True
    enable_llm_extraction: bool = False
    enable_communities: bool = True
    enable_community_llm_summaries: bool = False
    enable_entity_embeddings: bool = True
    ontology_version: str = "v1"
    max_concurrency: int = 4
    max_parents_for_llm_per_doc: int = 40
    max_hops: int = 2
    ppr_alpha: float = 0.85
    ppr_entity_idf_power: float = Field(default=1.0, ge=0.0, le=3.0)
    ppr_hub_degree_penalty: float = Field(default=1.0, ge=0.0, le=2.0)
    co_mention_edge_weight_factor: float = Field(default=0.35, ge=0.05, le=1.0)
    max_entities_per_scope: int = Field(default=10, ge=2, le=50)
    primary_org_anchor_confidence: float = Field(default=0.55, ge=0.1, le=1.0)
    primary_org_anchor_edge_weight_scale: float = Field(default=0.65, ge=0.1, le=1.0)
    max_anchor_entities: int = 8
    max_subgraph_entities: int = 25
    max_subgraph_edges: int = 40
    graph_coarse_top_k: int = 50
    graph_rrf_weight: float = 0.6
    min_anchor_confidence: float = Field(default=0.35, ge=0.0, le=5.0)
    temporal_edge_boost: float = Field(default=1.35, ge=1.0, le=3.0)
    temporal_edge_decay: float = Field(default=0.75, gt=0.0, le=1.0)
    local_window_chars: int = Field(default=1000, ge=200)
    community_resolutions: list[float] = Field(default_factory=lambda: [1.0, 2.0])
    community_min_size: int = 3
    global_top_communities: int = 6


class EvaluationConfig(BaseModel):
    golden_dataset_path: str = "data/eval/golden.jsonl"
    bad_cases_path: str = "data/eval/bad_cases.jsonl"
    reports_dir: str = "data/eval/reports"
    recall_ks: list[int] = Field(default_factory=lambda: [5, 10, 50, 100])
    hit_rate_ks: list[int] = Field(default_factory=lambda: [1, 3, 5, 10])
    ndcg_k: int = 10
    bootstrap_resamples: int = 1000
    bootstrap_seed: int = 42


class APIConfig(BaseModel):
    """OpenAI-compatible FastAPI server settings for Open WebUI and external chat clients."""

    host: str = "0.0.0.0"
    port: int = 8000
    api_key: str | None = None
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])
    stream_tokens: bool = True
    include_reasoning_trace: bool = True
    include_citations_section: bool = True
    include_calculations_section: bool = True
    include_verification_footer: bool = True
    default_model: str = "enterprise-rag-auto"


class AppConfig(BaseModel):
    project: ProjectConfig = Field(default_factory=ProjectConfig)
    azure_openai: AzureOpenAIConfig = Field(default_factory=AzureOpenAIConfig)
    preprocessing: PreprocessingConfig = Field(default_factory=PreprocessingConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    vector_store: VectorStoreConfig = Field(default_factory=VectorStoreConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    query_optimizer: QueryOptimizerConfig = Field(default_factory=QueryOptimizerConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    api: APIConfig = Field(default_factory=APIConfig)
    root_dir: Path = PROJECT_ROOT

    def resolve_path(self, rel_or_abs: str | Path) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (self.root_dir / p)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = v
    return merged


def load_config(
    config_path: str | Path | None = None,
    overrides: dict[str, Any] | None = None,
) -> AppConfig:
    """Load YAML config with optional env var and programmatic overrides."""
    load_dotenv(override=False)
    path_str = config_path or os.getenv("RAG_CONFIG_PATH") or "config/config.yaml"
    cfg_path = Path(path_str)
    if not cfg_path.is_absolute():
        cfg_path = PROJECT_ROOT / cfg_path

    raw: dict[str, Any] = {}
    if cfg_path.exists():
        loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = loaded

    if env_qdrant_url := os.getenv("QDRANT_URL"):
        raw.setdefault("vector_store", {})["url"] = env_qdrant_url
    if env_rag_api_key := os.getenv("RAG_API_KEY"):
        raw.setdefault("api", {})["api_key"] = env_rag_api_key

    if overrides:
        raw = _deep_merge(raw, overrides)

    return AppConfig.model_validate(raw)
