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
    E --> F["CachedBatchEmbedder<br/>AzureOpenAIEmbeddings<br/>+ SQLite EmbeddingCache"]
    E --> G["BM25SparseEncoder<br/>EN Financial + CJK Bigrams"]
    F --> H["Qdrant Hybrid Index<br/>Dense HNSW + Sparse BM25<br/>Pre-Filter & Grouping"]
    G --> H
    E --> I["ParentStore (SQLite)<br/>+ Doc/Image Catalog"]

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
  - **PDF (`.pdf`)**: `pymupdf` text + `pdfplumber` table-to-Markdown restoration + deduplicated embedded image extraction + automatic full-page rasterization for scanned pages (`< 40` chars selectable text).
  - **Outlook `.msg` & `.eml`**: Real OLE2 compound binary parsing via `extract-msg` (with resilient fallback decoding for malformed legacy RFC 2047 headers such as `gb2312`), HTML-to-Markdown/RTF fallback, inline CID image extraction, and **recursive parsing of nested file attachments** linked by `parent_email_doc_id`.
  - **Standalone Images (`.png`/`.jpg`/`.webp`/`.tiff`)**: Upscaling/contrast/sharpen preprocessing, thin-line grid table detection (NumPy), Vision-LLM transcription via `AzureChatOpenAI` (cached in SQLite), and optional `paddleocr` extra.
- **Idempotent Dual Indexing & Retrieval**:
  - SQLite `EmbeddingCache` keyed by `sha256(normalized_text):model_version`.
  - SQLite `VisionDescriptionCache` keyed by `sha256(image_bytes):model_version`.
  - Qdrant dual index (Dense HNSW + Sparse BM25 with English financial tokens & CJK bigrams), deterministic UUID5 upsert with stale-doc cleanup, dimension-mismatch safety guard, metadata pre-filtering before ANN search, and per-document chunk grouping.
  - Reciprocal Rank Fusion (`k=60`), pluggable two-stage reranker (`azure_llm` | `cross_encoder` | `lexical` | `none`), and `ParentChunk` hydration from SQLite.
- **Agentic Financial Analyst (`src/agent/rag_agent.py`)**:
  - Built with LangChain v1 `create_agent` and 5 tools:
    1. `search_financial_documents` (hybrid RRF + rerank + pre-filters + inline citations)
    2. `list_indexed_documents` (catalog inspection across formats/companies/dates)
    3. `inspect_excel_sheet` (direct row/column verification inside `.xlsx` workbooks)
    4. `inspect_document_images` (Vision/OCR transcripts of embedded charts and slides)
    5. `financial_calculator` (safe AST-based arithmetic — never `eval()`)
- **Offline Evaluation & Attribution (`src/evaluation/metrics.py`)**:
  - Exact `Recall@K`, `Hit Rate@K`, `MRR`, `NDCG@10` (graded relevance), 4-mode ablation (`dense` / `sparse` / `hybrid` / `hybrid_rerank`), and stage-by-stage `bad_cases.jsonl` failure attribution (`coarse_retrieval_miss`, `rrf_fusion_drop`, `reranker_demotion`).

---

## Real Public Finance, Business & Regulatory Corpus (`data/raw/`)

All **110 source files** (~152.9 MB) are downloaded directly from official public URLs into **per-type subfolders**, magic-byte & SHA-256 verified, and cataloged in `data/raw/manifest.json` via `scripts/download_corpus.py`:

| Folder | Count | Sources & Provenance | Structure / Multimodal Profile |
| :--- | :---: | :--- | :--- |
| `data/raw/xlsx/` | **20** | 10 SEC EDGAR Form 10-K workbooks (Microsoft, Apple, BlackRock, Berkshire Hathaway, Visa, Mastercard, American Express, Charles Schwab, S&P Global, Moody's) + 6 Bank of England PRA Basel 3.1 / Branch Return templates & validations + 1 BIS Basel III QIS validation checks + 3 HM Treasury OFSI/GIAA/Assurance workbooks | Mix of **human-readable multi-tab financial & regulatory disclosure reports** (`human_formatted_report`) and **structured tabular validation/assurance datasets** (`structured_dataset`) |
| `data/raw/pptx/` | **18** | 14 U.S. FDIC *Money Smart for Small Business* regulatory training decks (Banking Services, Financial Management, Recordkeeping, Budgeting & Financial Statements, Credit Reporting, Risk Management, Insurance, Tax Planning, Cash Flow, etc.) + 4 Microsoft IR quarterly earnings decks (`FY25Q2`–`FY26Q4`) | 14 decks contain **editable slide text + 20–30 embedded images per deck**; 4 Microsoft IR decks are full-slide visual charts transcribed via Azure GPT-4o Vision |
| `data/raw/docx/` | **18** | 10 UK HM Treasury OFSI financial sanctions compliance forms & public-corporation governance frameworks + 8 Microsoft IR press releases & earnings call transcripts (`FY24Q4`–`FY26Q4`) | Mix of **regulatory forms with embedded images, tables, and compliance text** + GAAP/Non-GAAP financial press releases & Q&A transcripts |
| `data/raw/pdf/` | **18** | 15 U.S. Federal Reserve regulatory publications (6 Financial Stability Reports 2024–2026, 4 Supervision & Regulation Reports 2024–2026, 2025 DFAST Stress Test Results, 2025–2026 Supervisory Stress Test Scenarios, 2 Monetary Policy Reports) + Apple FY25 Q4 Consolidated Financial Statements + Berkshire Hathaway 2024 & 2025 Letters | Rich **text + regulatory tables + embedded charts/figures** extracted via `pymupdf` & `pdfplumber` |
| `data/raw/msg/` | **18** | Real binary Outlook OLE2 `.msg` fixtures from `bbottema/outlook-message-parser`, `TeamMsgExtractor/msg-extractor`, and Apache POI HSMF | Mix of **HTML/RTF/plain bodies, embedded inline CID images, CJK/Unicode headers, S/MIME, and nested `.pdf`/`.txt`/`.msg` attachments** recursively parsed into linked child docs |
| `data/raw/png/` | **18** | World Bank, IMF, OECD, UNU-WIDER, CEPII & Our World in Data macroeconomic/financial charts (GDP, CPI inflation, government revenues, FDI, trade openness, unemployment, oil prices, tax share, Gini, labor share, private AI investment, ESG CO2/GDP) | Standalone financial & macro chart PNGs for Vision LLM / OCR analysis |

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
│   │   ├── pdf/                    # 18 Regulatory & financial PDFs (gitignored)
│   │   ├── msg/                    # 18 Binary Outlook .msg files (gitignored)
│   │   └── png/                    # 18 Financial/macro chart PNGs (gitignored)
│   ├── processed/                  # parsed_docs.jsonl, qa_sample.jsonl, dedup_report.json, images/
│   └── eval/                       # golden.jsonl (26 queries) + generated reports & bad_cases.jsonl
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
│   │   ├── ocr_parser.py           # PyMuPDF + pdfplumber PDF & standalone image parser
│   │   ├── office_parsers.py       # XLSX, PPTX, DOCX, MSG, EML parsers
│   │   ├── router.py               # Format dispatcher + recursive email attachments
│   │   ├── deduplicator.py         # datasketch MinHash + LSH (Jaccard >= 0.85)
│   │   ├── metadata_extractor.py   # Regex/manifest metadata + optional LLM fallback
│   │   └── qa_sampler.py           # 5% prioritized QA sample exporter
│   ├── chunking/parent_child.py    # LangChain RecursiveCharacterTextSplitter + tiktoken
│   ├── embedding/embedder.py       # Cached multi-threaded batch embedder w/ retry
│   ├── indexing/
│   │   ├── bm25.py                 # Persisted BM25 encoder (EN financial + CJK bigrams)
│   │   ├── parent_store.py         # SQLite KV store for ParentChunks & doc/image catalog
│   │   └── vector_store.py         # Qdrant hybrid dense+sparse store, pre-filter, grouping
│   ├── retrieval/
│   │   ├── query_optimizer.py      # Rewriting, HyDE, Multi-Query Expansion
│   │   ├── hybrid_search.py        # Dense + Sparse RRF fusion (k=60)
│   │   └── reranker.py             # Azure LLM / Cross-Encoder / Lexical + Parent Hydration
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

> Note: When Azure credentials are missing, `provider="azure"` fails loudly with an explicit `AzureConfigError` instead of silently falling back to fake vectors.

### 3. Download the Real Finance Corpus
Downloaded third-party source files in `data/raw/` are gitignored; provenance and SHA-256 checksums are tracked in `data/raw/manifest.json`. Populate `data/raw/` locally with:
```bash
uv run python scripts/download_corpus.py
```

### 4. Run Ingestion (Azure OpenAI + Vision for PPTX Slides & Charts)
```bash
uv run python scripts/run_ingest.py --reset
```
Add `--skip-vision` if you want to skip Vision LLM transcription during a fast text/table test.

### 5. Query — Direct Hybrid Retrieval or Agentic Analyst
```bash
# Direct hybrid retrieval with pre-filters and parent hydration
uv run python scripts/run_query.py "Microsoft FY26 Q4 revenue and Microsoft Cloud" --company Microsoft --top-k 5

# Full LangChain v1 agentic analyst (with Excel, Vision, and AST calculator tools)
uv run python scripts/run_query.py "Compare Microsoft FY24 10-K revenue against FY26 Q4 annualized run-rate and compute growth %" --mode agent
```

### 6. Run Offline Evaluation
```bash
uv run python scripts/run_eval.py
```
Reports are written to `data/eval/reports/` and `Hit Rate@5 == 0` traces to `data/eval/bad_cases.jsonl`.

---

## Verified Offline Smoke Test (`--provider mock`, before `.env` is configured)

To run everything offline without Azure credentials (deterministic feature-hash embeddings + lexical reranker; Vision disabled):
```bash
uv run python scripts/run_ingest.py --provider mock --reset
uv run python scripts/run_eval.py --provider mock
uv run python scripts/run_query.py "Microsoft FY26 Q4 revenue and Microsoft Cloud" --provider mock --company Microsoft --top-k 3
```

Observed results on the real 110-source corpus (**117 parsed documents** including 7 recursively extracted `.pdf`/`.txt` attachments from `.msg`, **420 extracted images**, **2,337 parent chunks**, **9,399 child chunks**, **26,028 BM25 terms**) across 26 grounded regulatory & finance queries:

| Mode | HR@1 | HR@3 | HR@5 | HR@10 | R@5 | R@10 | R@50 | MRR | NDCG@10 | Bad@5 | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 0.577 | 0.769 | 0.808 | 0.923 | 0.808 | 0.923 | 1.000 | 0.700 | 0.740 | 5 | 23.1 |
| `sparse` | 0.769 | 0.885 | 0.885 | 0.962 | 0.885 | 0.962 | 1.000 | 0.839 | 0.858 | 3 | 37.9 |
| `hybrid` | **0.769** | **0.923** | **0.962** | 0.962 | **0.962** | 0.962 | **1.000** | **0.838** | 0.852 | **1** | 58.5 |
| `hybrid_rerank` | 0.731 | **0.923** | 0.923 | **1.000** | 0.923 | **1.000** | **1.000** | 0.831 | **0.862** | 2 | 62.9 |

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
