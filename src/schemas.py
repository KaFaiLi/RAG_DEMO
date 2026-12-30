"""Pydantic v2 data contracts enforced across every stage of the RAG pipeline."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

_FP_SEP_RE = re.compile(r"[\s_\-–—'’]+")
_FP_FY_Q_RE = re.compile(r"^(?:fy|fiscal(?:\s+year)?)\s*(\d{2}|\d{4})\s*q([1-4])$")
_FP_Q_FY_RE = re.compile(r"^q([1-4])\s*(?:fy|fiscal(?:\s+year)?)\s*(\d{2}|\d{4})$")
_FP_NQ_FY_RE = re.compile(r"^([1-4])q\s*(?:fy|fiscal(?:\s+year)?)\s*(\d{2}|\d{4})$")
_FP_FY_H_RE = re.compile(r"^(?:fy|fiscal(?:\s+year)?)\s*(\d{2}|\d{4})\s*(?:h([12])|([12])h)$")
_FP_H_FY_RE = re.compile(r"^(?:h([12])|([12])h)\s*(?:fy|fiscal(?:\s+year)?)\s*(\d{2}|\d{4})$")
_FP_FY_ONLY_RE = re.compile(r"^(?:fy|fiscal(?:\s+year)?)\s*(\d{2}|\d{4})$")
_FP_Q_CAL_RE = re.compile(r"^q([1-4])\s*(\d{4}|\d{2})$")
_FP_CAL_Q_RE = re.compile(r"^(\d{4})\s*q([1-4])$")
_FP_NQ_CAL_RE = re.compile(r"^([1-4])q\s*(\d{4}|\d{2})$")
_FP_H_CAL_RE = re.compile(r"^(?:h([12])|([12])h)\s*(\d{4}|\d{2})$")
_FP_CAL_H_RE = re.compile(r"^(\d{4})\s*(?:h([12])|([12])h)$")


def _to_fy_yy(year_str: str) -> str:
    if len(year_str) == 4 and year_str.startswith("20"):
        return year_str[2:]
    return year_str


def _to_cal_yyyy(year_str: str) -> str:
    if len(year_str) == 2:
        return f"20{year_str}"
    return year_str


def normalize_fiscal_period_key(value: str | None) -> str | None:
    """Canonicalize fiscal/calendar period labels into a stable lowercase filter key.

    Examples:
        - ``'FY24'`` / ``'FY2024'`` / ``'Fiscal Year 2024'`` -> ``'fy24'``
        - ``'Q4 FY26'`` / ``'FY26 Q4'`` / ``'Q4 FY2026'`` -> ``'fy26 q4'``
        - ``'FY26 H1'`` / ``'1H FY2026'`` -> ``'fy26 h1'``
        - ``'Q3 2026'`` / ``'2026 Q3'`` / ``'3Q26'`` -> ``'2026 q3'``
        - ``'1H26'`` / ``'H1 2026'`` / ``'2026 H1'`` -> ``'2026 h1'``
    """
    if value is None:
        return None
    norm = _FP_SEP_RE.sub(" ", value.strip().lower()).strip()
    if not norm:
        return None
    if m := _FP_FY_Q_RE.match(norm):
        return f"fy{_to_fy_yy(m.group(1))} q{m.group(2)}"
    if m := _FP_Q_FY_RE.match(norm):
        return f"fy{_to_fy_yy(m.group(2))} q{m.group(1)}"
    if m := _FP_NQ_FY_RE.match(norm):
        return f"fy{_to_fy_yy(m.group(2))} q{m.group(1)}"
    if m := _FP_FY_H_RE.match(norm):
        half = m.group(2) or m.group(3)
        return f"fy{_to_fy_yy(m.group(1))} h{half}"
    if m := _FP_H_FY_RE.match(norm):
        half = m.group(1) or m.group(2)
        return f"fy{_to_fy_yy(m.group(3))} h{half}"
    if m := _FP_FY_ONLY_RE.match(norm):
        return f"fy{_to_fy_yy(m.group(1))}"
    if m := _FP_Q_CAL_RE.match(norm):
        return f"{_to_cal_yyyy(m.group(2))} q{m.group(1)}"
    if m := _FP_CAL_Q_RE.match(norm):
        return f"{m.group(1)} q{m.group(2)}"
    if m := _FP_NQ_CAL_RE.match(norm):
        return f"{_to_cal_yyyy(m.group(2))} q{m.group(1)}"
    if m := _FP_H_CAL_RE.match(norm):
        half = m.group(1) or m.group(2)
        return f"{_to_cal_yyyy(m.group(3))} h{half}"
    if m := _FP_CAL_H_RE.match(norm):
        half = m.group(2) or m.group(3)
        return f"{m.group(1)} h{half}"
    return norm


def format_fiscal_period_display(value: str) -> str:
    """Format a period string into its canonical uppercase display label (e.g. ``'FY26 Q4'``)."""
    key = normalize_fiscal_period_key(value)
    return key.upper() if key is not None else value.strip()


class ImageAsset(BaseModel):
    """Metadata and extracted textual/visual understanding for an embedded or standalone image."""

    image_id: str
    parent_doc_id: str
    image_path: str
    source_location: str = Field(
        default="",
        description="Origin inside the document, e.g., 'page_3', 'slide_5', 'sheet_Revenue', 'cid:chart1'.",
    )
    width: int = 0
    height: int = 0
    sha256: str = ""
    table_detected: bool = False
    description: str | None = None
    ocr_text: str | None = None
    vision_model: str | None = None
    routing_decision: str | None = None
    image_category: str | None = None
    routing_confidence: float | None = None
    ocr_confidence: float | None = None


class AttachmentAsset(BaseModel):
    """Metadata for an attachment extracted from an email (.msg / .eml)."""

    filename: str
    saved_path: str
    content_type: str | None = None
    size_bytes: int = 0
    nested_doc_id: str | None = None


class DocumentMetadata(BaseModel):
    """Rich metadata schema for citations, pre-filtering, and lineage tracking."""

    doc_id: str
    title: str
    section: str | None = None
    doc_date: date | None = None
    doc_type: str | None = None
    source_path: str
    page_num: int | None = None

    # Extended enterprise finance & multimodal fields
    file_format: str = "txt"
    company: str | None = None
    fiscal_period: str | None = None
    fiscal_periods: list[str] = Field(default_factory=list)
    category: str | None = None
    source_url: str | None = None
    slide_num: int | None = None
    sheet_name: str | None = None
    total_pages: int | None = None
    total_sheets: int | None = None
    email_from: str | None = None
    email_to: str | None = None
    email_cc: str | None = None
    email_subject: str | None = None
    parent_email_doc_id: str | None = None
    has_tables: bool = False
    has_images: bool = False
    image_count: int = 0
    attachment_count: int = 0
    doc_hash: str | None = None
    tenant_id: str | None = None
    acl_groups: list[str] = Field(default_factory=list)
    sensitivity: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _sync_fiscal_periods(self) -> DocumentMetadata:
        merged: list[str] = []
        seen: set[str] = set()
        candidates = (
            [self.fiscal_period, *self.fiscal_periods]
            if self.fiscal_period
            else list(self.fiscal_periods)
        )
        for item in candidates:
            cleaned = item.strip()
            if not cleaned:
                continue
            key = normalize_fiscal_period_key(cleaned)
            if key is None or key in seen:
                continue
            seen.add(key)
            merged.append(cleaned)
        self.fiscal_periods = merged
        return self


class RawDocument(BaseModel):
    """Parsed document ready for QA sampling, deduplication, and chunking."""

    doc_id: str
    content: str
    metadata: DocumentMetadata
    images: list[ImageAsset] = Field(default_factory=list)
    attachments: list[AttachmentAsset] = Field(default_factory=list)


class ParentChunk(BaseModel):
    """Large semantic context window (~1024 tokens) stored for hydration after reranking."""

    parent_id: str
    doc_id: str
    parent_index: int = 0
    text: str
    token_count: int = 0
    metadata: DocumentMetadata


class ChildChunk(BaseModel):
    """Fine-grained retrieval unit (~256 tokens) indexed in both dense and sparse stores."""

    child_id: str
    parent_id: str
    doc_id: str
    text: str
    contextual_header: str | None = None
    is_synopsis: bool = False
    token_count: int = 0
    dense_vector: list[float] | None = None
    sparse_vector: dict[int, float] | None = None
    metadata: DocumentMetadata

    @property
    def embedding_text(self) -> str:
        """Dense embedding input combining optional situating context with chunk text."""
        if self.contextual_header and self.contextual_header.strip():
            return f"{self.contextual_header.strip()}\n{self.text}"
        return self.text


class RetrievalFilter(BaseModel):
    """Pre-filter criteria executed before ANN vector search in Qdrant."""

    doc_types: list[str] | None = None
    file_formats: list[str] | None = None
    companies: list[str] | None = None
    fiscal_periods: list[str] | None = None
    date_from: date | None = None
    date_to: date | None = None
    doc_ids: list[str] | None = None
    has_tables: bool | None = None
    has_images: bool | None = None
    tenant_id: str | None = None
    acl_groups: list[str] | None = None
    sensitivities: list[str] | None = None

    def is_empty(self) -> bool:
        return not any(
            v is not None and v != []
            for v in (
                self.doc_types,
                self.file_formats,
                self.companies,
                self.fiscal_periods,
                self.date_from,
                self.date_to,
                self.doc_ids,
                self.has_tables,
                self.has_images,
                self.tenant_id,
                self.acl_groups,
                self.sensitivities,
            )
        )


class RetrievalResult(BaseModel):
    """Hydrated retrieval hit returned by hybrid search / reranker pipelines."""

    child_id: str
    parent_id: str
    doc_id: str
    child_text: str = ""
    parent_text: str
    score: float
    source: Literal[
        "dense",
        "sparse",
        "hybrid_rrf",
        "graph_local",
        "graph_global",
        "hybrid_graph_rrf",
        "reranked",
    ]
    metadata: DocumentMetadata
    stage_scores: dict[str, float] = Field(default_factory=dict)


class SearchTrace(BaseModel):
    """Stage-by-stage trace recorded for evaluation debugging and bad-case attribution."""

    raw_query: str
    rewritten_query: str | None = None
    sub_queries: list[str] = Field(default_factory=list)
    hyde_document: str | None = None
    dense_top10: list[str] = Field(default_factory=list)
    sparse_top10: list[str] = Field(default_factory=list)
    graph_top10: list[str] = Field(default_factory=list)
    graph_entities: list[str] = Field(default_factory=list)
    rrf_top10: list[str] = Field(default_factory=list)
    rerank_top10: list[str] = Field(default_factory=list)
    dense_doc_ids: list[str] = Field(default_factory=list)
    sparse_doc_ids: list[str] = Field(default_factory=list)
    graph_doc_ids: list[str] = Field(default_factory=list)
    rrf_doc_ids: list[str] = Field(default_factory=list)
    pre_rerank_doc_ids: list[str] = Field(default_factory=list)
    rerank_doc_ids: list[str] = Field(default_factory=list)
    coarse_parent_ids: list[str] = Field(default_factory=list)
    pre_rerank_parent_ids: list[str] = Field(default_factory=list)
    rerank_parent_ids: list[str] = Field(default_factory=list)
    per_doc_cap_dropped_doc_ids: list[str] = Field(default_factory=list)
    auto_filter_applied: dict[str, Any] = Field(default_factory=dict)
    auto_filter_fallback: bool = False
    effective_weights: dict[str, float] = Field(default_factory=dict)
    rerank_applied: bool = False
    timings_ms: dict[str, float] = Field(default_factory=dict)


class DedupReport(BaseModel):
    """Summary of MinHash + LSH near-duplicate removal."""

    total_input: int
    total_kept: int
    total_dropped: int
    jaccard_threshold: float
    dropped_ids: list[str] = Field(default_factory=list)
    duplicate_pairs: list[dict[str, Any]] = Field(default_factory=list)
    vetoed_pairs: list[dict[str, Any]] = Field(default_factory=list)


NumberUnit = Literal["none", "currency", "percent", "bps", "ratio"]
NumberScale = Literal[
    "raw", "thousand", "ten_thousand", "million", "hundred_million", "billion", "trillion"
]


class ExpectedPassage(BaseModel):
    """Chunk/location-level relevance target grounded in document metadata and text."""

    doc_id: str
    section: str | None = None
    sheet_name: str | None = None
    page_num: int | None = None
    slide_num: int | None = None
    must_contain: list[str] = Field(default_factory=list)


class ExpectedNumber(BaseModel):
    """Scale-, currency-, and unit-aware numeric assertion for agentic evaluation."""

    value: float
    scale: NumberScale | None = None
    unit: NumberUnit | None = None
    currency_code: str | None = None
    rel_tol: float = Field(default=0.005, ge=0.0)
    abs_tol: float = Field(default=0.05, ge=0.0)


GenerationRoute = Literal["fast_rag", "agentic", "global_map_reduce"]
BadCaseFailureType = Literal[
    "doc_miss",
    "passage_miss",
    "multi_doc_incomplete",
    "unanswerable_false_positive",
]
AgentRootCause = Literal[
    "ok",
    "retrieval_miss",
    "route_miss",
    "tool_miss",
    "numeric_error",
    "citation_error",
    "abstention_error",
]


class GoldenQuery(BaseModel):
    """Offline evaluation item grounded in the indexed corpus."""

    query_id: str
    query: str
    expected_doc_ids: list[str]
    expected_passages: list[ExpectedPassage] = Field(default_factory=list)
    relevance_grades: dict[str, int] = Field(default_factory=dict)
    filters: RetrievalFilter | None = None
    tags: list[str] = Field(default_factory=list)
    notes: str | None = None
    expected_answer_facts: list[str] = Field(default_factory=list)
    expected_numbers: list[float | str | ExpectedNumber] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)
    expected_route: GenerationRoute | None = None
    unanswerable: bool = False


class BadCaseRecord(BaseModel):
    """Failed query (doc miss, passage miss, incomplete multi-hop, or false positive)."""

    query_id: str
    raw_query: str
    expected_doc_ids: list[str]
    failure_type: BadCaseFailureType = "doc_miss"
    missing_doc_ids: list[str] = Field(default_factory=list)
    missing_passages: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    rewritten_query: str | None = None
    dense_top10: list[str] = Field(default_factory=list)
    sparse_top10: list[str] = Field(default_factory=list)
    graph_top10: list[str] = Field(default_factory=list)
    rrf_top10: list[str] = Field(default_factory=list)
    rerank_top10: list[str] = Field(default_factory=list)
    stage_ranks: dict[str, int | None] = Field(default_factory=dict)
    failure_stage: str = "unknown"
    passage_stage_attribution: str | None = None


class QueryEvalMetrics(BaseModel):
    """Per-query metric snapshot enabling paired bootstrap significance tests in eval_diff."""

    query_id: str
    hr_at_1: float
    hr_at_5: float
    recall_at_5: float
    mrr: float
    ndcg_at_10: float
    context_precision_at_5: float = 0.0
    passage_hr_at_5: float | None = None
    passage_recall_at_5: float | None = None
    passage_mrr: float | None = None
    serving_hit_at_k: float | None = None
    serving_passage_hit_at_k: float | None = None
    serving_returned_count: int | None = None
    unanswerable_rejected: bool | None = None
    unanswerable: bool = False
    tags: list[str] = Field(default_factory=list)


class SliceMetrics(BaseModel):
    """Per-tag/category stratified retrieval metric summary."""

    tag: str
    query_count: int
    hit_rate_at_5: float
    recall_at_5: float
    mrr: float
    ndcg_at_10: float
    context_precision_at_5: float = 0.0
    passage_hit_rate_at_5: float | None = None
    passage_recall_at_5: float | None = None
    passage_mrr: float | None = None
    unanswerable_rejection_rate: float | None = None
    low_power: bool = False


class BootstrapCI(BaseModel):
    """Deterministic paired bootstrap confidence interval for a per-query metric delta."""

    mean_delta: float
    ci_low: float
    ci_high: float
    p_value: float
    p_value_fdr: float | None = None
    n_queries: int
    n_boot: int = 1000
    significant: bool = False
    significant_fdr: bool = False
    mde_80: float | None = None
    underpowered: bool = False


class RiskCoveragePoint(BaseModel):
    """Single threshold operating point on a selective-prediction risk-coverage curve."""

    threshold: float
    coverage: float
    answerable_recall: float
    unanswerable_rejection: float
    selective_risk: float


class CalibrationMetrics(BaseModel):
    """Reranker probability calibration and selective-prediction answerability telemetry."""

    ece: float
    brier_score: float
    hit_auroc: float | None = None
    hit_pr_auc: float | None = None
    answerability_auroc: float | None = None
    optimal_abstention_threshold: float | None = None
    n_scored_hits: int = 0
    risk_coverage_curve: list[RiskCoveragePoint] = Field(default_factory=list)


class CutoffEvalSummary(BaseModel):
    """Serving-cut relevance threshold & distractor rejection telemetry."""

    serving_top_k: int = 5
    context_precision_at_5: float = 0.0
    cutoff_doc_recall_loss: float = 0.0
    cutoff_passage_recall_loss: float | None = None
    avg_returned_after_cutoff: float = 0.0
    unanswerable_count: int = 0
    unanswerable_rejection_rate: float | None = None


class ChannelDiagnostics(BaseModel):
    """Oracle recall ceiling, per-channel unique contribution, and fusion/reranker regret."""

    oracle_hr_at_5: float = 0.0
    oracle_recall_at_5: float = 0.0
    oracle_recall_at_100: float = 0.0
    unique_hits_top10: dict[str, int] = Field(default_factory=dict)
    unique_hits_coarse: dict[str, int] = Field(default_factory=dict)
    fusion_regret_count: int = 0
    pre_rerank_cap_regret_count: int = 0
    reranker_regret_count: int = 0
    per_doc_cap_regret_count: int = 0


class EvalReport(BaseModel):
    """Aggregated offline evaluation metrics for a retrieval configuration."""

    mode: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    total_queries: int
    answerable_queries: int | None = None
    recall_at_k: dict[str, float]
    hit_rate_at_k: dict[str, float]
    mrr: float
    ndcg_at_10: float
    context_precision_at_5: float = 0.0
    passage_query_count: int = 0
    passage_hit_rate_at_k: dict[str, float] = Field(default_factory=dict)
    passage_recall_at_k: dict[str, float] = Field(default_factory=dict)
    passage_mrr: float | None = None
    cutoff_summary: CutoffEvalSummary | None = None
    calibration: CalibrationMetrics | None = None
    channel_diagnostics: ChannelDiagnostics | None = None
    slice_metrics: dict[str, SliceMetrics] = Field(default_factory=dict)
    per_query_metrics: list[QueryEvalMetrics] = Field(default_factory=list)
    bad_case_count: int
    passage_bad_case_count: int = 0
    multi_doc_incomplete_count: int = 0
    unanswerable_false_positive_count: int = 0
    avg_latency_ms: float = 0.0


class EmbeddingBatchState(BaseModel):
    """Atomically persisted state for resumable Azure OpenAI v1 Batch embedding jobs."""

    batch_ids: list[str] = Field(default_factory=list)
    input_file_ids: list[str] = Field(default_factory=list)
    output_file_ids: dict[str, str] = Field(default_factory=dict)
    error_file_ids: dict[str, str] = Field(default_factory=dict)
    model_version: str
    expected_dims: int
    endpoint: str = "/v1/embeddings"
    deployment: str
    custom_id_to_cache_key: dict[str, str] = Field(default_factory=dict)
    status: str = "submitted"
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class IndexHealthReport(BaseModel):
    """Cross-store reconciliation & drift telemetry produced after indexing or on demand."""

    healthy: bool
    qdrant_points: int
    parent_store_documents: int
    parent_store_parents: int
    parent_store_expected_chunks: int
    bm25_num_chunks: int
    bm25_avg_doc_len: float
    bm25_avg_doc_len_drift_ratio: float = 0.0
    orphaned_staging_collections: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    checked_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


EntityType = Literal[
    "ORGANIZATION",
    "REGULATOR",
    "PERSON",
    "REGULATION",
    "FINANCIAL_METRIC",
    "RISK_FACTOR",
    "PRODUCT_SEGMENT",
    "LOCATION",
    "FISCAL_PERIOD",
    "EVENT",
    "DOCUMENT",
]


class GraphEntity(BaseModel):
    """Canonical entity node in the enterprise finance knowledge graph."""

    entity_id: str
    name: str
    entity_type: EntityType
    description: str = ""
    aliases: list[str] = Field(default_factory=list)
    doc_count: int = 0
    mention_count: int = 0
    degree: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class GraphMention(BaseModel):
    """Provenance link tying a canonical entity to a specific document and ParentChunk."""

    entity_id: str
    doc_id: str
    parent_id: str
    surface_form: str = ""
    confidence: float = 1.0


class GraphRelation(BaseModel):
    """Typed directed relationship between two canonical entities with chunk provenance."""

    relation_id: str
    source_id: str
    target_id: str
    relation_type: str
    description: str = ""
    weight: float = 1.0
    doc_ids: list[str] = Field(default_factory=list)
    parent_ids: list[str] = Field(default_factory=list)
    fiscal_period: str | None = None


class GraphCommunity(BaseModel):
    """Hierarchical Louvain community cluster with summary for Global GraphRAG."""

    community_id: str
    level: int = 0
    title: str
    summary: str
    entity_ids: list[str] = Field(default_factory=list)
    top_entities: list[str] = Field(default_factory=list)
    doc_ids: list[str] = Field(default_factory=list)
    size: int = 0
    rank_score: float = 0.0
    member_digest: str = ""


class GraphContext(BaseModel):
    """Structured subgraph or community bundle returned alongside graph retrieval hits."""

    anchor_entities: list[GraphEntity] = Field(default_factory=list)
    subgraph_entities: list[GraphEntity] = Field(default_factory=list)
    relations: list[GraphRelation] = Field(default_factory=list)
    communities: list[GraphCommunity] = Field(default_factory=list)


class RouteDecision(BaseModel):
    """Adaptive routing decision selecting the optimal generation strategy."""

    route: GenerationRoute
    reason: str = ""
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    probabilities: dict[str, float] = Field(default_factory=dict)


class EvidenceItem(BaseModel):
    """Immutable evidence record stored in a session EvidenceLedger for grounded citations."""

    eid: str
    doc_id: str
    parent_id: str = ""
    parent_index: int | None = None
    citation: str
    excerpt: str
    source_tool: str
    score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class CalculationRecord(BaseModel):
    """Deterministic AST calculation recorded during agent execution."""

    calc_id: str
    expression: str
    result: str
    label: str = ""


class ToolCallTrace(BaseModel):
    """Telemetry for a single tool invocation within an agentic RAG run."""

    step: int
    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    latency_ms: float = 0.0
    result_chars: int = 0
    evidence_ids: list[str] = Field(default_factory=list)


class VerificationReport(BaseModel):
    """Post-generation grounding, citation, and numerical consistency audit."""

    passed: bool = True
    cited_eids: list[str] = Field(default_factory=list)
    invalid_eids: list[str] = Field(default_factory=list)
    unverified_numbers: list[str] = Field(default_factory=list)
    llm_faithfulness_passed: bool | None = None
    issues: list[str] = Field(default_factory=list)


class AgentTrace(BaseModel):
    """Execution telemetry for a generation / agentic RAG run."""

    route: GenerationRoute = "agentic"
    route_reason: str = ""
    iterations: int = 0
    tool_calls: list[ToolCallTrace] = Field(default_factory=list)
    doc_ids_consulted: list[str] = Field(default_factory=list)
    evidence_count: int = 0
    repair_attempts: int = 0
    budget_exhausted: bool = False
    timings_ms: dict[str, float] = Field(default_factory=dict)


class AnalystResponse(BaseModel):
    """Structured, citation-verified output contract for generation & agentic RAG."""

    answer: str
    citations: list[EvidenceItem] = Field(default_factory=list)
    calculations: list[CalculationRecord] = Field(default_factory=list)
    conflicts_or_gaps: list[str] = Field(default_factory=list)
    confidence: Literal["high", "medium", "insufficient_evidence"] = "medium"
    verification: VerificationReport = Field(default_factory=VerificationReport)
    trace: AgentTrace = Field(default_factory=AgentTrace)


class AgentEvalItemResult(BaseModel):
    """Per-query generation & agentic evaluation score breakdown."""

    query_id: str
    query: str
    route: GenerationRoute
    expected_route: GenerationRoute | None = None
    route_correct: bool | None = None
    citation_precision: float = 0.0
    citation_recall: float = 0.0
    invalid_citation_count: int = 0
    numeric_accuracy: float | None = None
    fact_coverage: float | None = None
    tool_hit_rate: float | None = None
    abstention_correct: bool | None = None
    verification_passed: bool = True
    confidence: Literal["high", "medium", "insufficient_evidence"] = "medium"
    root_cause: AgentRootCause = "ok"
    tool_call_count: int = 0
    latency_ms: float = 0.0
    tags: list[str] = Field(default_factory=list)


class AgentSliceMetrics(BaseModel):
    """Per-tag stratified generation & agentic metrics."""

    tag: str
    query_count: int
    avg_citation_precision: float = 0.0
    avg_citation_recall: float = 0.0
    verification_pass_rate: float = 0.0
    route_accuracy: float | None = None
    avg_numeric_accuracy: float | None = None
    abstention_accuracy: float | None = None


class VerifierAuditMetrics(BaseModel):
    """Deterministic precision/recall benchmark for the grounding verifier."""

    total_cases: int = 0
    true_positives: int = 0
    true_negatives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    precision: float = 1.0
    recall: float = 1.0
    f1: float = 1.0
    failed_case_ids: list[str] = Field(default_factory=list)


class AgentEvalReport(BaseModel):
    """Aggregated generation & agentic evaluation report across golden queries."""

    mode: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    total_queries: int
    avg_citation_precision: float = 0.0
    avg_citation_recall: float = 0.0
    invalid_citation_rate: float = 0.0
    avg_numeric_accuracy: float | None = None
    avg_fact_coverage: float | None = None
    avg_tool_hit_rate: float | None = None
    abstention_accuracy: float | None = None
    route_accuracy: float | None = None
    route_confusion: dict[str, dict[str, int]] = Field(default_factory=dict)
    root_cause_counts: dict[str, int] = Field(default_factory=dict)
    verification_pass_rate: float = 0.0
    avg_tool_calls: float = 0.0
    avg_latency_ms: float = 0.0
    route_distribution: dict[str, int] = Field(default_factory=dict)
    slice_metrics: dict[str, AgentSliceMetrics] = Field(default_factory=dict)
    verifier_audit: VerifierAuditMetrics | None = None
    items: list[AgentEvalItemResult] = Field(default_factory=list)
