# Enterprise Finance Multimodal RAG Pipeline

A production-grade **LangChain v1 + Azure OpenAI** Retrieval-Augmented Generation pipeline built for complex, real-world finance and business documents (`.xlsx`, `.pptx`, `.docx`, `.pdf`, `.msg`/`.eml`, and `.png`/`.jpg` charts and embedded visuals).

Managed with **`uv`** and formatted/linted with **`ruff`** targeting modern Python 3.11+ standards (Pydantic v2, strict typing, `pathlib`, zero legacy `fitz`/`utcnow`/`eval` patterns).

---

## Architecture Overview

```mermaid
flowchart LR
    A["data/raw/<br/>PDF, XLSX, PPTX,<br/>DOCX, MSG, PNG"] --> B["Multimodal Router<br/>& Image Extractor"]
    B --> C["ImageAnalyzer<br/>Azure Vision / PaddleOCR<br/>+ SQLite VisionCache"]
    C --> D["Metadata Enrichment<br/>QA 5% Sampler<br/>MinHash+LSH Dedup"]
    D --> E["LangChain Parent-Child<br/>Semantic Chunker<br/>1024 / 256 tok (15% overlap)"]
    E --> F["CachedBatchEmbedder / AzureBatchEmbedder<br/>Async & v1 Batch API (/v1/embeddings)<br/>+ SQLite v2 float32 BLOB Cache"]
    E --> G["BM25SparseEncoder<br/>Stateless Hash + Financial/CJK"]
    F --> H["Qdrant Hybrid Index<br/>Modifier.IDF + Native RRF/DBSF<br/>Quantization, Grouping & Aliases"]
    G --> H
    E --> I["ParentStore (SQLite v2)<br/>FK Cascade, FTS5 & Neighbors"]

    Q["User Query"] --> O["QueryOptimizer<br/>Rewrite / HyDE / Multi-Query"]
    O --> H
    H --> R["RRF Fusion (k=60)<br/>Top-100 Candidates"]
    R --> RR["Two-Stage Reranker<br/>Azure LLM / Cross-Encoder<br/>+ Parent Hydration"]
    I --> RR
    RR --> AG["LangChain v1 create_agent<br/>RAG + Excel + Image +<br/>AST Calculator Tools"]
```

### Key Capabilities
- **All LLM, embedding, chunking, and agent calls use LangChain v1**: `AzureChatOpenAI`, `AzureOpenAIEmbeddings`, `RecursiveCharacterTextSplitter` (with `tiktoken`), `BaseRetriever`, `@tool`, and `langchain.agents.create_agent`.
- **Complex real-life document parsers**:
  - **Excel (`.xlsx`/`.xlsm`)**: Prioritizes core financial statements (`INCOME STATEMENTS`, `BALANCE SHEETS`, `CASH FLOWS`, `STOCKHOLDERS' EQUITY`, `SEGMENT`) ahead of footnote detail sheets, propagates merged header cells, detects merged banner rows by distinct cell count, windows large sheets with repeated headers, and extracts `xl/media/*` embedded visuals.
  - **PowerPoint (`.pptx`)**: Slide-by-slide extraction including grouped shapes, Markdown tables, native chart series/categories (`shape.chart`), speaker notes, and embedded images (critical for image-based corporate decks like Microsoft's FY26 slides).
  - **Word (`.docx`)**: True XML body-order traversal preserving interleaved headings, paragraphs, and tables (handling merged cells), plus `word/media/*` image extraction.
  - **PDF (`.pdf`)**: Unified `pymupdf` layout engine (`src/preprocessing/pdf_layout.py`, configured under `preprocessing.pdf`): page classification (digital / scanned / garbled-encoding / image-hybrid / vector-chart pages), ruled + validated borderless table extraction with prose de-duplication and cross-page continuation, XY-cut multi-column reading order, running header/footer & page-number removal, font-based `### ` headings, in-flow embedded raster images, and per-page fallback resilience.
  - **Outlook `.msg` & `.eml`**: Real OLE2 compound binary parsing via `extract-msg` (with resilient fallback decoding for malformed legacy RFC 2047 headers such as `gb2312` and hardened `htmlBody`/`rtfBody` `RTFDE` decoding), HTML-to-Markdown/RTF fallback, inline CID image extraction, and **recursive parsing of nested file attachments** linked by `parent_email_doc_id`.
  - **Standalone Images (`.png`/`.jpg`/`.webp`/`.tiff`)**: Upscaling/contrast/sharpen preprocessing, thin-line grid table detection (NumPy), Vision-LLM transcription via `AzureChatOpenAI` (cached in SQLite), and optional `paddleocr` extra.
- **Idempotent Dual Indexing, Async/Batch Embedding, Delta Sync & Retrieval**:
  - SQLite v2 `EmbeddingCache` storing compact `float32` BLOB vectors (`PRAGMA user_version = 2`), role-namespaced keys (`{role}:{sha256(normalized_text)}:{model_version}`), dimension validation, NaN/Inf guards, `prune_model()`, `evict_lru()`, and `stats()`, alongside `VisionDescriptionCache`.
  - Native async real-time embedding (`embedding.mode: "async"`, default) with `asyncio.Semaphore`, token-budget batching (`max_tokens_per_batch`), transient-only retry with shared HTTP 429 cooldown gate, bisect-on-400 poison-item isolation, plus offline **Azure OpenAI v1 Batch API** (`embedding.mode: "azure_batch"`, strictly `/v1/embeddings`, 24h window, resumable via `--resume-batch`) and optional LLM contextual chunk enrichment.
  - **Stateless Feature-Hashed BM25F + Qdrant `Modifier.IDF`**: deterministic `uint32` BLAKE2b term hashing eliminates incremental vocab drift and double-IDF squaring; BM25F title/company/section (`bm25_title_boost`) and contextual header (`bm25_context_boost`) field boosting; financial & bilingual CJK tokenizer (dual currency/scale & written-out scale tokens e.g. `59.3 billion` → `59.3b`, `250 basis points` → `250bps`/`2.5%`, curated English financial phrase bigrams, config-driven query-side synonyms in `config/financial_synonyms.yaml`, `Tier 1`/`Basel 3`/`Note 14` compounds, `R&D`/`EV/EBITDA`/`CA-G-5`/`10-K` codes, dependency-free light English stemmer, expanded Traditional→Simplified HKMA CJK unigrams + bigrams).
  - **Contextual Retrieval & Table Synopses**: Zero-LLM deterministic structural context (heading hierarchy, detected table units, parent email context) plus optional prompt-cache-friendly document-skeleton LLM `ContextualEnricher` stored separately on `ChildChunk.contextual_header` (embedded via `ChildChunk.embedding_text` without polluting BM25 citation-prefix stripping), deterministic table/sheet synopsis child chunks (`is_synopsis=True`), and structured Finance Vision prompt (`VISION_FINANCE_PROMPT` v2).
  - **Qdrant Dual Index (`HybridVectorStore` protocol)**: Dense HNSW + Sparse `Modifier.IDF`, configurable on-disk vectors & quantization (`scalar_int8`/`binary`/`product` with rescore/oversampling), single-request native hybrid prefetch + weighted RRF or DBSF, `query_points_groups` doc-level grouping, case-insensitive + company-alias pre-filtering (`msft`/`Microsoft` → `company_aliases`), streaming batch upsert, and optional zero-downtime staging collection + atomic alias swap (`use_collection_aliases: true`).
  - **SQLite v2 `ParentStore` & Incremental Delta/Tombstone Sync**: WAL + `foreign_keys=ON` (`ON DELETE CASCADE`), `ON CONFLICT DO UPDATE` catalog upserts, FTS5 prefix document catalog search (`documents_fts`), ordered `parent_index` with fixed or adaptive ±1 neighbor-window hydration (`adaptive_neighbor_window: true`), automatic skipping of unchanged documents via composite hash signatures (`--force-reindex` to override), and stale/deleted document tombstone pruning across Qdrant, `ParentStore`, and BM25 stats.
  - **Query Intelligence, Temporal GraphRAG & Calibrated Reranker**: Deterministic `QueryProfile` analysis (`src/retrieval/query_analyzer.py`) driving query-adaptive 3-way fusion weights + graph anchor confidence gating, `soft_boost` / `hard_with_fallback` auto-filtering, selective multi-query decomposition (`multi_query_mode: "selective"`), temporal PPR edge weighting (`relation_evidence.fiscal_period`), native async `QueryOptimizer.aoptimize()` and `RerankerPipeline.arerank_and_hydrate()`, structured `[Metadata: ...]` + `contextual_header` passage enrichment across `azure_llm`, `cross_encoder`, and `lexical` rerankers, optional `PlattCalibrator` (`src/retrieval/calibration.py`) & `coarse_score_blend_weight` safeguard, and decoupled query-level `abstention_score_floor` + calibrated tail-elbow cutoff (`apply_serving_cutoff`).
- **Agentic Financial Analyst & Generation Layer (`src/agent/`)**:
  - **Calibrated Complexity Routing (`router.py`)**: Auditable 3-class softmax linear router (`RouterWeights`, `fit_router_weights`) outputting calibrated probabilities across Fast Cited RAG (`--mode answer`), Global Louvain Map-Reduce (`--mode global`), and the LangChain v1 `create_agent` loop (`--mode agent`, or automatic via `--mode auto`), with cost-sensitive `router_agentic_threshold` and uncertainty-gated LLM tie-breaking.
  - **Progressive-Disclosure, ACL-Safe Toolset (`tools.py`, `evidence.py`)**: Shared session `EvidenceLedger` (`[E#]`/`[C#]`) with `parent_id` deduplication, immutable `security_filter` (tenant/ACL/sensitivity + CLI scope) enforcement across all tools, compact search previews + zero-hit diagnostics, `read_chunk_context` neighbor hydration, paginated/searchable `inspect_excel_sheet`, on-demand `ask_document_image`, `get_related_documents` (email ↔ attachment + peer filings), safe AST `financial_calculator`, and 4 GraphRAG tools.
  - **Verification Gate, Budget Control & Memory (`verifier.py`, `numeric.py`, `rag_agent.py`)**: `IterationBudgetMiddleware` gracefully strips tools on the final allowed turn (`agent.max_iterations`); deterministic citation & scale-/currency-/sign-aware financial numeric verification (ISO currency codes, table-inherited currencies, English + CJK negative polarity grounding) with optional LLM faithfulness audit + repair loop; multi-turn `InMemorySaver` memory (`--interactive` / `--thread-id`) and `--stream` progress events.
- **Offline Retrieval, Calibration, Agentic & Verifier Evaluation (`src/evaluation/`)**:
  - Retrieval ablation & calibration (`metrics.py` / `calibration.py` / `scripts/run_eval.py` / `scripts/ci_eval_gate.py`): `Recall@K`, `Hit Rate@K`, `MRR`, `NDCG@10`, Passage `PHR@5`/`PR@5`/`P-MRR`, dual-cut serving cutoff (`Context Precision@5`, `Cutoff Recall Loss`, `Unanswerable Rejection Rate`), `CalibrationMetrics` (`ECE`, `Brier`, `Hit AUROC`, `Hit PR-AUC`, `Answerability AUROC`, `Risk-Coverage` curve), `ChannelDiagnostics`, 4-type `bad_cases.jsonl` attribution, and paired bootstrap 95% CIs with **Benjamini-Hochberg FDR** (`**`) + MDE / low-power (`N < 15`) diagnostics (`scripts/eval_diff.py`).
  - Generation, Router & Verifier eval (`agent_metrics.py` / `scripts/run_agent_eval.py` / `scripts/ci_agent_eval_gate.py`): citation precision/recall, invalid citation rate, scale-/currency-/sign-aware numeric accuracy, fact coverage, tool trajectory hit rate, route accuracy & confusion matrix, root-cause attribution, abstention accuracy, and a deterministic 28-case `VerificationGate` P/R/F1 CI audit (`data/eval/ci_verifier_cases.jsonl`).
  - Stratified datasets & nested-CV hyperparameter/calibration tuner: 102-query stratified `data/eval/golden.jsonl` across 7 slices, 34-query multimodal `data/eval/ci_golden.jsonl` (including `.pdf`, `.xlsx`, `.pptx` fixtures + unanswerable queries), finance-aware MinHash deduplication (`dedup_finance_aware`), and multi-label iterative stratified nested-CV tuning harness (`scripts/tune_retrieval.py --stage fusion|cutoff|bm25|calibrate`).

---

## Real Public Finance, Business & HKMA / Federal Reserve Regulatory Corpus (`data/raw/`)

All **112 source files** (~118.9 MB) are downloaded directly from official public URLs into **per-type subfolders**, magic-byte & SHA-256 verified, and cataloged in `data/raw/manifest.json` via `scripts/download_corpus.py`:

| Folder | Count | Sources & Provenance | Structure / Multimodal Profile |
| :--- | :---: | :--- | :--- |
| `data/raw/xlsx/` | **20** | **7 HKMA Monthly Statistical Bulletin workbooks** (Residential Mortgage Survey `T0307`, Quarterly Banking `T0316`, Interbank `T0401`, Exchange Fund Balance Sheet `T080101`, Currency Board Account `T0803`, Foreign Currency Liquidity IMF SDDS `T0806`, FPS Payments `T031204`) + **8 SEC Form 10-K multi-tab workbooks** (MSFT, AAPL, BLK, BRK, Visa, Mastercard, AmEx, Schwab) + **5 BoE PRA / BIS Basel III / HM Treasury GIAA workbooks** | Balanced mix of **human-readable multi-tab financial & central bank reports** (`human_formatted_report`) and **structured regulatory/statistical datasets** (`structured_dataset`, plus 8 native Excel charts in GIAA tool) |
| `data/raw/pdf/` | **20** | **10 official HKMA PDFs** (Supervisory Policy Manual modules `CA-G-5` Dec 2026, `CA-G-4` Jul 2025, `CG-1` Jul 2025, `GS-2` Aug 2026, `GS-1`, `OR-2`, `LM-2`, `AML-1`, GenAI Consumer Protection Circular & Sep 2025 Quarterly Bulletin) + **8 U.S. Federal Reserve PDFs** (Financial Stability Reports Nov 2026 & Nov 2025, Supervision & Regulation Jun 2026, 2026 & 2025 DFAST Stress Test Results, 2026 Stress Test Methodology, 2026 Stress Test Scenarios, Monetary Policy Report Jul 2026) + Apple Consolidated Statements & Berkshire Hathaway 2025 Letter | Rich **text + regulatory tables + embedded raster images + vector-chart page rasterization** for Vision LLM |
| `data/raw/pptx/` | **18** | **11 U.S. FDIC *Money Smart for Small Business* regulatory decks** + **5 UK Government economic/business decks** (Creative Industries Economic Estimates w/ 4 native charts, Labour Market Transitions w/ 7 speaker notes, Gender-Smart Manufacturing w/ 19 speaker notes & native chart, Economic Inclusion, UK IPO) + **2 Microsoft IR earnings decks** (`FY26Q4`, `FY26Q1`) | **16/18 true `TEXT + IMG` decks** with **5 native PPTX charts** and **26 speaker-note slides** + 2 full-slide visual decks for Vision LLM |
| `data/raw/docx/` | **18** | **14 true `TEXT + TBL + IMG` UK regulatory documents** (6 HM Treasury governance frameworks w/ 6 images each, 1 DBT Insolvency Service framework, 7 HM Treasury OFSI financial sanctions compliance forms w/ 5–65 tables each) + **4 Microsoft IR press releases & earnings call transcripts** (`FY26Q4`, `FY26Q1`) | **14/18 multimodal Word documents** combining text, complex compliance tables, and embedded images |
| `data/raw/msg/` | **18** | Real binary Outlook OLE2 `.msg` files (`bbottema/outlook-message-parser`, `TeamMsgExtractor/msg-extractor`, Apache POI HSMF) — **zero short stubs** (`min_body = 140` chars, up to `12,335` chars) | Mix of **HTML/RTF/plain bodies, 1–11 embedded CID images per email, S/MIME signatures, X.500 addresses, Simplified/Traditional Chinese encodings, and nested `.pdf` attachments** |
| `data/raw/png/` | **18** | **9 varied-resolution Wikimedia Commons financial & regulatory visuals** (`806x453` to `2460x1200`: Basel III AT1 capital stack, Federal Reserve balance sheet charts, IMF money-creation table, TIPS yield curve, inflation vs. rates, corporate leverage diagram, subprime crisis flowchart, U.S. macro dashboard) + **9 World Bank / IMF / OWID macro charts** | **9 distinct aspect ratios/resolutions** spanning diagrams, tables, dashboards, and time-series charts |

---

## Repository Structure

```text
RAG_DEMO/
├── config/config.yaml              # Centralized hyperparameters & backend switches
├── .env.example                    # Azure OpenAI credentials & deployment template
├── pyproject.toml                  # uv project, optional extras, ruff & pytest config
├── data/
│   ├── raw/
│   │   ├── manifest.json           # Tracked SHA-256 provenance & per-folder counts
│   │   ├── xlsx/                   # 20 Excel workbooks (gitignored; via download_corpus.py)
│   │   ├── pptx/                   # 18 PowerPoint decks (gitignored)
│   │   ├── docx/                   # 18 Word documents (gitignored)
│   │   ├── pdf/                    # 20 HKMA, Federal Reserve & financial PDFs (gitignored)
│   │   ├── msg/                    # 18 Binary Outlook .msg files (gitignored)
│   │   └── png/                    # 18 Varied financial/regulatory PNG visuals (gitignored)
│   ├── processed/                  # parsed_docs.jsonl, qa_sample.jsonl, dedup_report.json, images/
│   └── eval/                       # golden.jsonl (102 stratified queries), ci_corpus/ (incl. PDF/XLSX/PPTX), ci_golden.jsonl, ci_verifier_cases.jsonl
├── src/
│   ├── config.py                   # Pydantic Settings + YAML loader
│   ├── schemas.py                  # Pydantic v2 data contracts
│   ├── cache.py                    # SQLite embedding & vision description caches
│   ├── llm_factory.py              # LangChain AzureChatOpenAI, AzureOpenAIEmbeddings & Azure Decisions API (+ mock)
│   ├── pipeline.py                 # End-to-end orchestration + LangChain BaseRetriever
│   ├── preprocessing/
│   │   ├── image_processor.py      # Pillow/NumPy enhancement, table-line detection, ImageAnalyzer (hybrid / Vision / OCR)
│   │   ├── ocr_backends.py         # Pluggable OCRBackend registry (PaddleOCR v3/v2, DeepSeek-OCR, HTTP OCR)
│   │   ├── ocr_router.py           # LangChain Decisions API router (ocr / vision / ocr_plus_vision / skip_decorative) & HeuristicDecider
│   │   ├── pdf_layout.py           # Unified PyMuPDF layout engine (tables w/ dedup, XY-cut multi-column, page classification)
│   │   ├── ocr_parser.py           # PDF wrapper (`preprocessing.pdf`) & standalone image parser
│   │   ├── table_render.py         # Shared windowed Markdown table renderer (XLSX & CSV)
│   │   ├── office_parsers.py       # XLSX, PPTX, DOCX, MSG, EML parsers
│   │   ├── router.py               # Format dispatcher + recursive email attachments
│   │   ├── deduplicator.py         # datasketch MinHash + LSH (Jaccard >= 0.85)
│   │   ├── metadata_extractor.py   # Regex/manifest metadata + optional LLM fallback
│   │   └── qa_sampler.py           # 5% prioritized QA sample exporter
│   ├── chunking/
│   │   ├── parent_child.py         # Structure- & table-aware Parent-Child chunker + tiktoken
│   │   └── table_splitter.py       # Row-wise Markdown table splitter w/ repeated headers
│   ├── embedding/
│   │   ├── embedder.py             # Async & sync CachedBatchEmbedder (token-budget batching, 429 gate, bisect-on-400)
│   │   ├── azure_batch.py          # Offline Azure OpenAI v1 Batch API embedder (/v1/embeddings, resumable)
│   │   └── contextual.py           # Optional async LLM contextual chunk enricher (cached)
│   ├── indexing/
│   │   ├── bm25.py                 # Stateless feature-hashed BM25 (Modifier.IDF, financial/CJK tokenizer, BM25F title boost)
│   │   ├── parent_store.py         # SQLite v2 ParentStore (FK cascade, FTS5 catalog search, ordered neighbor hydration)
│   │   ├── protocol.py             # HybridVectorStore Protocol contract
│   │   └── vector_store.py         # Qdrant hybrid store (Modifier.IDF, native RRF/DBSF, quantization, aliases, alias pre-filters)
│   ├── retrieval/
│   │   ├── query_optimizer.py      # Rewriting, HyDE, Multi-Query Expansion
│   │   ├── hybrid_search.py        # Native Qdrant hybrid fusion or parallel dense+sparse weighted RRF
│   │   └── reranker.py             # Azure LLM / Cross-Encoder / Lexical + pre-rerank doc cap + neighbor hydration
│   ├── agent/rag_agent.py          # LangChain v1 create_agent + 5 finance tools
│   └── evaluation/metrics.py       # Recall@K, Hit Rate@K, MRR, NDCG@10, bad-case logger
├── scripts/
│   ├── download_corpus.py          # Download & verify all 110 public finance/regulatory docs
│   ├── run_ingest.py               # Offline ingestion CLI
│   ├── run_query.py                # Online retrieval & agent CLI
│   └── run_eval.py                 # Offline 4-mode ablation & benchmark CLI
└── tests/                          # pytest unit & integration tests
```

---

## Setup & Quickstart (`uv` + Azure OpenAI)

### 1. Install Dependencies
```bash
uv sync
```

Optional extras:
```bash
uv sync --extra azure-identity   # Entra ID / DefaultAzureCredential auth
uv sync --extra local-rerank     # sentence-transformers BAAI/bge-reranker-v2-m3
uv sync --extra local-ocr        # PaddleOCR local engine
uv sync --extra legacy-xls       # Legacy .xls support via xlrd
uv sync --extra milvus           # Optional Milvus client dependency
```

### 2. Configure Azure OpenAI (`.env`)
Copy `.env.example` to `.env` and fill in your Azure OpenAI / Microsoft Foundry values:
```powershell
Copy-Item .env.example .env
```
Required variables for default `provider="azure"`:
- `AZURE_OPENAI_ENDPOINT`
- `AZURE_OPENAI_API_KEY` (or set `AZURE_OPENAI_USE_ENTRA_ID=true`)
- `AZURE_OPENAI_API_VERSION` (default `2025-04-01-preview`)
- `AZURE_OPENAI_CHAT_DEPLOYMENT` (e.g., `gpt-4o`)
- `AZURE_OPENAI_FAST_CHAT_DEPLOYMENT` (e.g., `gpt-4o-mini`)
- `AZURE_OPENAI_VISION_DEPLOYMENT` (e.g., `gpt-4o`)
- `AZURE_OPENAI_DECISIONS_DEPLOYMENT` (optional, e.g., `gpt-6-luna`, used when `preprocessing.ocr_engine: "hybrid"`)
- `AZURE_OPENAI_EMBEDDING_DEPLOYMENT` (e.g., `text-embedding-3-large`)
- `AZURE_OPENAI_EMBEDDING_BATCH_DEPLOYMENT` (optional dedicated Global Batch deployment for `embedding.mode: "azure_batch"`; falls back to `AZURE_OPENAI_EMBEDDING_DEPLOYMENT`)

> Note: When Azure credentials are missing, `provider="azure"` fails loudly with an explicit `AzureConfigError` instead of silently falling back to fake vectors.

### 3. Download the Real Finance Corpus
Downloaded third-party source files in `data/raw/` are gitignored; provenance and SHA-256 checksums are tracked in `data/raw/manifest.json`. Populate `data/raw/` locally with:
```bash
uv run python scripts/download_corpus.py
```

### 4. Run Ingestion (Azure OpenAI + Vision for PPTX Slides & Charts)
```bash
# Default async real-time embedding mode (configured via config/config.yaml embedding.mode)
uv run python scripts/run_ingest.py --reset

# Offline Azure OpenAI v1 Batch API mode (strictly /v1/embeddings, 50% cost discount)
uv run python scripts/run_ingest.py --reset --embedding-mode azure_batch
# Resume a timed-out Batch job without re-uploading inputs:
uv run python scripts/run_ingest.py --embedding-mode azure_batch --resume-batch <batch_id>
```
Subsequent runs without `--reset` perform incremental delta sync (skipping unchanged documents and pruning deleted files); add `--force-reindex` to bypass delta skipping or `--skip-vision` for fast text/table runs.

### 5. Query — Direct Hybrid Retrieval or Agentic Analyst
```bash
# Direct hybrid retrieval with case-insensitive / ticker alias pre-filters and parent hydration
uv run python scripts/run_query.py "Microsoft FY26 Q4 revenue and Microsoft Cloud" --company MSFT --top-k 5

# Full LangChain v1 agentic analyst (with Excel, Vision, and AST calculator tools)
uv run python scripts/run_query.py "Compare Microsoft FY24 10-K revenue against FY26 Q4 annualized run-rate and compute growth %" --mode agent
```

### 6. Launch the Open WebUI Chatbot Frontend (Optional)
Run the OpenAI-compatible FastAPI server locally (so it shares your host `uv` environment and local Qdrant/SQLite stores cleanly) and connect Open WebUI via Docker Compose:

```bash
# Terminal 1: start the RAG API server (use --provider mock for offline testing without Azure .env)
uv run python scripts/run_api.py [--provider mock]

# Terminal 2 (Option A — Docker Compose): launch Open WebUI pre-configured at http://localhost:3000
docker compose -f docker-compose.open-webui.yml up -d

# Terminal 2 (Option B — Native Python via uvx, no Docker required):
# OPENAI_API_BASE_URLS=http://127.0.0.1:8000/v1 OPENAI_API_KEYS=sk-rag-demo-local ENABLE_OLLAMA_API=false ENABLE_FORWARD_USER_INFO_HEADERS=true DEFAULT_MODELS=enterprise-rag-auto WEBUI_AUTH=false uvx --python 3.11 open-webui serve --port 3000
```

Open WebUI automatically discovers all 4 routing models (`enterprise-rag-auto`, `enterprise-rag-fast`, `enterprise-rag-agentic`, `enterprise-rag-global`), streams route/status/tool/verification progress into its collapsible reasoning panel (`delta.reasoning_content`), streams LLM answer tokens live over SSE (`api.stream_tokens: true`), and preserves multi-turn thread memory via `X-OpenWebUI-Chat-Id`. Set `RAG_API_KEY` to enforce Bearer authentication and `OPEN_WEBUI_AUTH=true` to enable multi-user login.

### 7. Run Offline Evaluation, CI Gates & Tuning
```bash
uv run python scripts/run_eval.py
uv run python scripts/ci_eval_gate.py --check
uv run python scripts/ci_agent_eval_gate.py --check
uv run python scripts/tune_retrieval.py --stage calibrate
uv run python scripts/tune_retrieval.py --stage cutoff
```
Reports are written to `data/eval/reports/` and 4-type bad-case traces to `data/eval/bad_cases.jsonl`.

---

## Verified Offline Smoke Test (`--provider mock`, before `.env` is configured)

To run everything offline without Azure credentials (deterministic feature-hash embeddings + lexical reranker; Vision disabled):
```bash
uv run python scripts/run_ingest.py --provider mock --reset
uv run python scripts/run_eval.py --provider mock
uv run python scripts/run_query.py "Microsoft FY26 Q4 revenue and Microsoft Cloud" --provider mock --company Microsoft --top-k 3
```

Observed results on the real 112-source corpus (**114 parsed documents**, **113 kept** after MinHash LSH deduplicated 1 real near-duplicate at Jaccard `0.922`, **396 extracted images** including rasterized vector-chart PDF pages, **2,316 parent chunks**, **9,759 child chunks**, **37,587 BM25 terms**) across 30 grounded HKMA, Federal Reserve, and finance queries:

| Mode | HR@1 | HR@3 | HR@5 | HR@10 | R@5 | R@10 | R@50 | MRR | NDCG@10 | Bad@5 | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 0.767 | 0.800 | 0.900 | 0.933 | 0.900 | 0.933 | 1.000 | 0.812 | 0.836 | 3 | 25.0 |
| `sparse` | **0.933** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **0.961** | **0.960** | **0** | 46.4 |
| `hybrid` | 0.900 | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | 0.939 | 0.947 | **0** | 70.3 |
| `hybrid_rerank` | 0.900 | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | **1.000** | 0.950 | 0.958 | **0** | 71.3 |

> **Important**: The table above is from offline `--provider mock` verification (lexical/hash baseline without Vision slide/chart transcripts). After filling `.env`, re-run `scripts/run_ingest.py --reset` and `scripts/run_eval.py` to index `text-embedding-3-large` vectors, transcribe embedded slide/chart images with GPT-4o Vision, and benchmark `azure_llm` reranking on real semantic queries.

---

## Code Quality & Testing

```bash
uv run pre-commit install
uv run pre-commit run --all-files
uv run --locked ruff format --check src scripts tests
uv run --locked ruff check src scripts tests
uv run --locked mypy
uv run pytest
```
