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

## Real Public Finance/Business Corpus (`data/raw/`)

All 15 source files are downloaded directly from official public URLs and SHA-256 verified in `data/raw/manifest.json` via `scripts/download_corpus.py`:

| Format | File(s) | Source / Provenance | Notes |
| :--- | :--- | :--- | :--- |
| `.xlsx` | `msft_fy24_10k_financial_report.xlsx` (121 sheets), `aapl_fy24_10k_financial_report.xlsx` (73 sheets) | SEC EDGAR Form 10-K XBRL (`Financial_Report.xlsx`) | SEC generated `Financial_Report.xlsx` through FY2024 10-Ks; primary financial statements prioritized first |
| `.pptx` | `msft_fy26_q4_slides.pptx` (23 slides), `msft_fy26_q1_slides.pptx` (22 slides) | Microsoft Investor Relations CDN | Full-slide 1920x1080 image decks — Azure GPT-4o Vision transcribes all charts/KPIs once `.env` is configured |
| `.docx` | `msft_fy26_q4_press_release.docx`, `msft_fy26_q4_transcript.docx`, `msft_fy26_q1_press_release.docx` | Microsoft Investor Relations CDN | Rich GAAP/Non-GAAP tables + full executive Q&A transcript |
| `.pdf` | `apple_fy25_q4_consolidated_financial_statements.pdf`, `berkshire_2025_shareholder_letter.pdf`, `berkshire_2024_shareholder_letter.pdf` | Apple Newsroom & Berkshire Hathaway IR | Dense tabular financial PDFs + multi-year annual letters |
| `.png` | `worldbank_gdp_per_capita_chart.png`, `owid_inflation_consumer_prices_chart.png` | World Bank / Our World in Data | Macroeconomic chart PNGs for Vision/OCR extraction |
| `.msg` | `msg_forward_with_attachments_and_images.msg`, `msg_html_reply_attachment_image.msg`, `msg_unicode_header.msg` | Open-source Outlook `.msg` test fixtures (`bbottema/outlook-message-parser`, `TeamMsgExtractor/msg-extractor`) | Real binary OLE2 `.msg` files verifying forwarded chains, inline images, recursive `.txt` attachments, and malformed `gb2312` header recovery |

---

## Repository Structure

```text
RAG_DEMO/
├── config/config.yaml              # Centralized hyperparameters & backend switches
├── .env.example                    # Azure OpenAI credentials & deployment template
├── pyproject.toml                  # uv project, optional extras, ruff & pytest config
├── data/
│   ├── raw/                        # Downloaded corpus + manifest.json
│   ├── processed/                  # parsed_docs.jsonl, qa_sample.jsonl, dedup_report.json, images/
│   └── eval/                       # golden.jsonl + generated reports & bad_cases.jsonl
├── src/
│   ├── config.py                   # Pydantic Settings + YAML loader
│   ├── schemas.py                  # Pydantic v2 data contracts
│   ├── cache.py                    # SQLite embedding & vision description caches
│   ├── llm_factory.py              # LangChain AzureChatOpenAI / AzureOpenAIEmbeddings (+ mock)
│   ├── pipeline.py                 # End-to-end orchestration + LangChain BaseRetriever
│   ├── preprocessing/
│   │   ├── image_processor.py      # Pillow/NumPy enhancement, table-line detection, Vision/OCR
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
│   ├── download_corpus.py          # Download & verify the 15-file public finance corpus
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

Observed results on the real 15-source corpus (**17 parsed documents** including 2 recursively extracted `.txt` attachments from `.msg`, **50 extracted images**, **170 parent chunks**, **699 child chunks**, **6,841 BM25 terms**):

| Mode | HR@1 | HR@3 | HR@5 | R@5 | R@10 | MRR | NDCG@10 | Bad@5 | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `dense` | 0.722 | 0.944 | 1.000 | 0.972 | 1.000 | 0.838 | 0.860 | 0 | 5.6 |
| `sparse` | 0.833 | 0.944 | 1.000 | 1.000 | 1.000 | 0.893 | 0.903 | 0 | 5.8 |
| `hybrid` | 0.778 | 1.000 | 1.000 | 1.000 | 1.000 | 0.880 | 0.897 | 0 | 11.5 |
| `hybrid_rerank` | **0.833** | **1.000** | **1.000** | **1.000** | **1.000** | **0.917** | **0.929** | **0** | 17.6 |

> **Important**: The table above is from offline `--provider mock` verification (lexical/hash baseline without Vision slide transcripts). After filling `.env`, re-run `scripts/run_ingest.py --reset` and `scripts/run_eval.py` to index `text-embedding-3-large` vectors, transcribe all 45 Microsoft FY26 deck slide images + 2 macro PNG charts with GPT-4o Vision, and benchmark `azure_llm` reranking on real semantic queries.

---

## Code Quality & Testing

```bash
uv run ruff format --check src scripts tests
uv run ruff check src scripts tests
uv run pytest
```
