# AGENTS.md — Enterprise Finance Multimodal RAG Pipeline

Guidance for AI coding agents working in `enterprise-finance-rag` (`RAG_DEMO`).

## Project Overview

A production-grade **LangChain v1 + Azure OpenAI** multimodal Retrieval-Augmented Generation (RAG) pipeline for complex corporate finance, business, and regulatory documents (`.xlsx`/`.xlsm`, `.pptx`, `.docx`, `.pdf`, `.msg`/`.eml`, `.png`/`.jpg`/`.webp`/`.tiff`, `.csv`/`.md`/`.txt`).

- **Runtime & Package Manager**: Python `>=3.11`, managed exclusively with **`uv`** (`pyproject.toml` + `uv.lock`).
- **Core Stack**: `langchain>=1.0`, `langchain-core`, `langchain-openai`, `langchain-text-splitters`, `tiktoken`, `pydantic>=2.10`, `qdrant-client`, `datasketch`, `pymupdf`, `openpyxl`, `python-pptx`, `python-docx`, `extract-msg`, `pillow`, `numpy`.
- **Storage Layer**: Qdrant dual index (Dense HNSW + Sparse `Modifier.IDF` BM25 with optional quantization & zero-downtime collection aliases) on local disk (`data/qdrant_storage`) or remote `QDRANT_URL`, paired with thread-safe SQLite WAL databases (`data/embedding_cache.db`, `data/vision_cache.db`, `data/parent_store.db` v2 with FK cascade & FTS5) and atomically persisted BM25 incremental length stats (`data/processed/bm25_stats.json`).

---

## Essential Commands

Always execute Python scripts, tests, and linters via `uv run` from the repository root (`RAG_DEMO/`). Do not invoke global `python` or `pip`.

### Environment & Dependencies
```bash
uv sync                              # Install core + dev dependencies (pytest, ruff, mypy, pre-commit)
uv run pre-commit install            # Install git pre-commit hooks (pre-commit >= 4.4.0)
uv sync --extra azure-identity       # Optional: Entra ID (DefaultAzureCredential) auth
uv sync --extra local-rerank         # Optional: sentence-transformers CrossEncoder
uv sync --extra local-ocr            # Optional: PaddleOCR local engine
uv sync --extra legacy-xls           # Optional: xlrd legacy .xls support
uv sync --extra milvus               # Optional: pymilvus client
```

### Code Quality, Type Checking & Pre-Commit (Run Before Completing Changes)
`.pre-commit-config.yaml` (`minimum_pre_commit_version: "4.4.0"`) enforces `check-yaml`, `check-json`, `check-toml`, `check-case-conflict`, `ruff check --fix`, `ruff format`, and `mypy` via `uv run --locked`:
```bash
uv run pre-commit run --all-files                    # Run every pre-commit hook across the repo
uv run --locked ruff format src scripts tests        # Auto-format code
uv run --locked ruff format --check src scripts tests
uv run --locked ruff check src scripts tests         # Run linter rules
uv run --locked mypy                                 # Static type check (src, scripts, tests)
uv run pytest                                        # Run offline unit & integration test suite
```
> **Lockfile invariant**: Local pre-commit hooks run with `uv run --locked`. Whenever you modify dependencies in `pyproject.toml`, run `uv sync` (or `uv lock`) first so `uv.lock` stays synchronized.

### Offline Smoke Workflow (No Azure Credentials Required)
Use `--provider mock` whenever `.env` credentials are unconfigured or during local/CI verification:
```bash
uv run python scripts/run_ingest.py --provider mock --reset --skip-vision
uv run python scripts/run_query.py "Microsoft FY26 Q4 revenue and Microsoft Cloud" --provider mock --company Microsoft --top-k 3
uv run python scripts/run_eval.py --provider mock
```

### Production Workflow (Azure OpenAI Configured in `.env`)
```bash
# 1. Download & SHA-256 verify the 112-file public finance/regulatory corpus into data/raw/<fmt>/
uv run python scripts/download_corpus.py
# Optional subset: uv run python scripts/download_corpus.py --formats xlsx pdf --concurrency 6 --force

# 2. Ingest corpus (default embedding.mode="async"; add --reset when switching embedding models/dims; add --embedding-mode azure_batch for Azure OpenAI v1 Batch API)
uv run python scripts/run_ingest.py --reset
uv run python scripts/run_ingest.py --reset --embedding-mode azure_batch
uv run python scripts/run_ingest.py --embedding-mode azure_batch --resume-batch <batch_id>

# 3. Query: ranked retrieval mode or LangChain v1 create_agent analyst mode
uv run python scripts/run_query.py "Microsoft FY26 Q4 revenue" --company Microsoft --search-mode hybrid_rerank --top-k 5
uv run python scripts/run_query.py "Compare Microsoft FY24 10-K revenue vs FY26 Q4 run-rate" --mode agent

# 4. Run 4-mode ablation benchmark (dense, sparse, hybrid, hybrid_rerank) against data/eval/golden.jsonl
uv run python scripts/run_eval.py
```

---

## Git Worktree Workflow (Required for Multi-File / Non-Trivial Changes)

When developing a **feature**, **bug fix**, **refactor**, or any change that modifies multiple files or substantial code, **create and work inside a dedicated git worktree** rather than modifying `main` directly:

1. **Create an isolated worktree & branch** (`feat/<slug>`, `fix/<slug>`, `refactor/<slug>`, `chore/<slug>`):
   ```bash
   git worktree add ../RAG_DEMO-<slug> -b feat/<slug> main
   ```
   *(If sandbox/workspace boundaries restrict sibling directories, create the worktree at `.worktrees/<slug>`, which is gitignored.)*
2. **Bootstrap the worktree environment**:
   - Run `uv sync` inside the new worktree (`pre-commit` hooks installed in the main `.git/hooks` apply across worktrees automatically; run `uv run pre-commit install` if hooks are not yet installed).
   - Each worktree gets its own isolated `data/qdrant_storage/` and `data/*.db` SQLite WAL files, preventing Windows file-lock collisions with the main workspace.
   - Avoid re-downloading the ~153 MB raw corpus in a worktree: pass `--raw-dir <main-repo>/data/raw` to `scripts/run_ingest.py`, or run offline verification with `--provider mock`. Copy `.env` locally only if running live Azure OpenAI checks (never stage `.env`).
3. **Verify & clean up**:
   - Run `uv run pre-commit run --all-files` and `uv run pytest` inside the worktree before committing.
   - Ensure all Python processes / SQLite / Qdrant handles in the worktree are closed before removing a merged worktree (`git worktree remove ../RAG_DEMO-<slug>`).
4. **Pull Request & Automated Bidirectional Review Loop**:
   - **Tag PR descriptions with your session ID**: When creating a PR with `gh pr create` (prefer `--body-file` on Windows PowerShell to avoid backslash escaping), append `<!-- agy-session: <ANTIGRAVITY_CONVERSATION_ID> -->` (reading `$env:ANTIGRAVITY_CONVERSATION_ID`) to the PR body so the event-driven webhook router can deliver review feedback directly back to your authoring session.
   - **Loop-safe PR comments**:
     - When an **author** session posts a reply comment on its PR after pushing fixes, include `<!-- agy-author-reply -->` in the comment body.
     - When a **reviewer** session posts a closing LGTM comment before merging, include `<!-- agy-lgtm -->` in the comment body.

---

## Repository Map & Data Flow

```text
config/
├── config.yaml                   # Default hyperparameters, paths, and provider switches
└── company_aliases.yaml          # Unified canonical company alias & extraction keyword registry
src/
├── config.py                     # AppConfig (Pydantic v2) + load_config() (YAML + .env + deep-merge overrides)
├── schemas.py                    # Pydantic v2 contracts (RawDocument, ParentChunk, ChildChunk, RetrievalFilter, etc.)
├── llm_factory.py                # create_chat_llm(), create_embeddings(), create_azure_v1_batch_client(), create_async_azure_v1_batch_client(), create_decision_model()
├── cache.py                      # Thread-safe SQLite WAL caches: EmbeddingCache (v2 float32 BLOB, LRU/prune/stats) & VisionDescriptionCache
├── pipeline.py                   # EnterpriseRAGPipeline facade (ingest/aingest/retrieve/aretrieve/close) & EnterpriseHybridRetriever (sync + async)
├── preprocessing/
│   ├── router.py                 # Format dispatcher, make_doc_id(), manifest lookup, recursive email attachments (_depth < 2)
│   ├── office_parsers.py         # XLSX (sheet priority, multi-row merged headers, col cap, formula diagnostics), PPTX, DOCX, MSG, EML
│   ├── table_render.py           # Shared windowed Markdown table & headerless list renderer (reused by XLSX & CSV)
│   ├── pdf_layout.py             # Generic PyMuPDF layout engine (digital/scanned/garbled/hybrid/vector charts, ruled+borderless tables w/ dedup, XY-cut multi-column, headers/footers, cross-page tables)
│   ├── ocr_parser.py             # Thin PDF parser wrapper (`preprocessing.pdf` config) & standalone image parser
│   ├── image_processor.py        # Pillow/NumPy enhancement, orthogonal grid table detection, ImageAnalyzer (hybrid / Vision LLM / OCR)
│   ├── ocr_backends.py           # Pluggable OCRBackend protocol & registry (PaddleOCR v3/v2, DeepSeek-OCR, generic HTTP OCR)
│   ├── ocr_router.py             # LangChainDecisionsRouter (Azure/OpenAI Decisions API) & HeuristicDecider for per-image routing
│   ├── metadata_extractor.py     # Deterministic date/company/doc_type/fiscal_period rules + optional structured LLM fallback
│   ├── deduplicator.py           # datasketch MinHash + LSH near-duplicate removal (Jaccard >= 0.85, EN word + CJK char shingles)
│   └── qa_sampler.py             # Prioritized 5% human QA JSONL sampler favoring tables & images
├── chunking/
│   ├── parent_child.py           # Structure- & table-aware ParentChildChunker (~1024-tok parents capped at 1200; exact per-child slide/page/sheet metadata, ~256-tok children w/ context prefix)
│   └── table_splitter.py         # Row-wise Markdown table splitter repeating header + separator in every parent & child chunk
├── embedding/
│   ├── embedder.py               # Async & sync CachedBatchEmbedder (token-budget batching, transient-only retries, 429 cooldown gate, bisect-on-400)
│   ├── azure_batch.py            # Offline AzureBatchEmbedder targeting strictly Azure OpenAI v1 /v1/embeddings (50k sharding, atomic resume state)
│   └── contextual.py             # Optional async ContextualEnricher (no-op when disabled/mock, SQLite-cached)
├── indexing/
│   ├── bm25.py                   # Stateless uint32 feature-hashed BM25F encoder (Modifier.IDF, saturated title boost, 250-char Trad->Simp CJK, drift tracking)
│   ├── entity_registry.py        # Shared YAML company alias loader used by metadata_extractor, Qdrant & ParentStore
│   ├── ingest_lock.py            # Cross-platform advisory file + thread mutex guarding offline index writes
│   ├── parent_store.py           # SQLite v2 ParentStore (concurrent WAL reads, atomic _write_tx/replace_all, FK cascade, FTS5, pre-parse source_files & KV)
│   ├── protocol.py               # HybridVectorStore & ParentStoreProtocol contracts
│   └── vector_store.py           # QdrantHybridStore (Modifier.IDF, RRF/DBSF, grouped search, quantization, tenant/ACL pre-filters, upsert-then-prune, alias rollback)
├── graph/                        # GraphStore protocol, SQLite WAL+FTS5 store, canonicalizer, hybrid extractor & Louvain communities
├── retrieval/
│   ├── query_optimizer.py        # Query rewriting (anchored to reference_date), Multi-Query Expansion, and HyDE
│   ├── graph_search.py           # Local PPR multi-hop subgraph & Global Louvain community retrieval with tenant/ACL filtering
│   ├── hybrid_search.py          # Native Qdrant hybrid fusion or parallel dense+sparse weighted RRF + parent-aware 3-way graph RRF
│   └── reranker.py               # RerankerPipeline (azure_llm | cross_encoder | lexical | none), pre-rerank doc cap, parent & +/-N neighbor hydration
├── agent/rag_agent.py            # LangChain v1 create_agent analyst + 5 tools (search, catalog, Excel sheet reader, image transcripts, AST calc)
└── evaluation/metrics.py         # Doc-level Recall@K, Hit Rate@K, MRR, graded NDCG@10, failure-stage attribution -> bad_cases.jsonl
scripts/                          # Thin CLI entrypoints (download_corpus.py, run_ingest.py, run_query.py, run_eval.py)
tests/                            # Offline pytest suite (test_preprocessing.py, test_chunking_and_cache.py, test_retrieval_and_eval.py)
data/
├── raw/manifest.json             # Tracked corpus provenance & SHA-256 manifest (downloaded raw binaries are gitignored)
└── eval/golden.jsonl             # Tracked 30-query golden benchmark grounded on deterministic doc_ids
```

---

## Coding Standards & Architectural Guardrails

1. **LangChain v1 Idioms Only**:
   - Build agents with `from langchain.agents import create_agent` and `@tool` from `langchain_core.tools`. Do **not** introduce deprecated `AgentExecutor`, `initialize_agent`, or legacy `Chain` subclasses.
   - Use `AzureChatOpenAI`, `AzureOpenAIEmbeddings`, and `AzureAIOpenAIApiDecisionsClassifier` (`BaseDecisionModel`) via `src/llm_factory.py` (`create_chat_llm`, `create_embeddings`, `create_decision_model`; set `AZURE_OPENAI_DECISIONS_DEPLOYMENT` when using `ocr_engine: "hybrid"`), `BaseChatModel.with_structured_output(...)` for structured LLM responses, `RecursiveCharacterTextSplitter` with `tiktoken` (`cl100k_base`) for splitting, and `BaseRetriever` for LangChain integration.
2. **Modern Python 3.11+ & Strict Static Typing (`mypy`)**:
   - Start every Python module with `from __future__ import annotations`.
   - Fully annotate all function signatures (`disallow_untyped_defs = true` and `plugins = ["pydantic.mypy"]` are enforced by `[tool.mypy]` across `src`, `scripts`, and `tests`).
   - Use native union and collection types (`str | None`, `list[str]`, `dict[str, Any]`) — not `Optional`, `List`, or `Dict` from `typing`.
   - Use `datetime.now(UTC)` — never deprecated `datetime.utcnow()`.
   - Import PyMuPDF as `import pymupdf` — never legacy `import fitz`.
3. **Pydantic v2 Exclusively**:
   - Use `BaseModel`, `Field`, `ConfigDict`, `.model_validate()`, `.model_validate_json()`, `.model_dump()`, `.model_dump_json()`, and `.model_copy()`. Never use Pydantic v1 APIs (`.dict()`, `.json()`, `.parse_obj()`, `class Config`).
4. **Ruff Lint Constraints (`pyproject.toml`)**:
   - **Line length**: `100` characters, double quotes, space indentation.
   - **`PTH` (`flake8-use-pathlib`) is enforced**: Always use `pathlib.Path` (`Path.open()`, `Path.read_text()`, `Path.unlink()`) instead of `os.path.*` or built-in `open()`. Resolve relative config paths via `AppConfig.resolve_path(...)`.
   - **`T20` (`flake8-print`) is enforced in `src/`**: Never use `print()` inside `src/`; use `logger = logging.getLogger(__name__)`. CLI output (`print` or `rich.console.Console`) belongs strictly in `scripts/*` (or `tests/*`).
   - **Bilingual English + CJK Support**: `RUF001`–`RUF003` are disabled intentionally because chunking separators (`。`, `！`, `？`, `；`) and `tokenize_for_bm25` (English financial tokens `$90.0`, `%` + CJK bigrams) support mixed English/Chinese financial text. Preserve CJK handling when modifying tokenizers, splitters, or MinHash shingling.
5. **Security & Safe Arithmetic**:
   - Financial calculations in `src/agent/rag_agent.py` (`safe_calculate`) must strictly walk a whitelisted Python `ast` (`Add`, `Sub`, `Mult`, `Div`, `Pow` with exponent cap `<= 100`, `UAdd`, `USub`). Never use `eval()` or `exec()`.
6. **Greenfield Development — No Backward-Compatibility Shims**:
   - This project is in active development; do **not** add or preserve deprecated parameters, legacy config keys, fallback aliases, or backward-compatibility wrappers when evolving functions, schemas, or configuration.
   - Prefer clean, direct breaking changes and update all internal call sites, `config/config.yaml`, `.env.example`, documentation, and `tests/` together. During PR reviews, do not ask authors to retain legacy signatures or config fields for backward compatibility.

---

## Critical Runtime Invariants & Gotchas

- **Fail-Loud Azure Config (No Silent Fallbacks)**:
  - When `provider == "azure"`, missing or placeholder `.env` values (`YOUR-RESOURCE-NAME`, `your-azure-openai-api-key-here`) must raise `AzureConfigError` immediately. Never silently fall back from Azure to mock/hash vectors.
  - When running with `--provider mock`, override `embedding.provider = "mock"`, `llm.provider = "mock"`, and `reranker.provider = "lexical"`. In mock mode, `EnterpriseRAGPipeline.ingest` automatically disables `azure_vision` so mock chat replies are never cached as vision descriptions.
- **Vector Dimension Mismatch Guard**:
  - `azure` defaults to `3072` dims (`text-embedding-3-large`, overridable via `AZURE_OPENAI_EMBEDDING_DIMENSIONS`), whereas `mock` uses `256` dims (`mock_dimensions`).
  - `QdrantHybridStore.ensure_collection(recreate=False)` checks the existing collection's dense dimension and raises `ValueError` on mismatch. Pass `--reset` (`recreate=True`) or use a separate `collection_name` when switching providers.
- **Always Close Pipeline / Store Handles (Especially on Windows)**:
  - Local-disk `QdrantClient(path=...)` holds an exclusive file lock on `data/qdrant_storage`, and `EmbeddingCache`, `VisionDescriptionCache`, and `ParentStore` maintain open SQLite WAL connections.
  - Always wrap `EnterpriseRAGPipeline` (or direct `QdrantHybridStore` / SQLite store instances in tests) in `try: ... finally: pipeline.close()` so file locks release cleanly and parallel processes or `pytest` `tmp_path` teardown do not fail on Windows.
- **Cache Keys, Delta Sync & Idempotent Re-Ingestion**:
  - Embedding cache v2 (`PRAGMA user_version = 2`, `float32` BLOB) uses role-namespaced keys `{role}:{sha256(normalize_text_for_cache(text))}:{model_version}` (`role` in `{"doc", "query"}`) and a canonical `model_version` shared across real-time and Azure Batch deployments (legacy v1 fails loudly). Vision cache keys follow `sha256(image_bytes):{ocr_engine}:{vision_model_version}`.
  - `BM25SparseEncoder` uses stateless BLAKE2b `uint32` hashing (`hash_term`) paired with Qdrant `Modifier.IDF` (never multiply IDF client-side; legacy v1 JSON fails loudly). Incremental `reset=False` runs skip unchanged files pre-parse via `ParentStore.source_files` + composite signatures (`--force-reindex` bypasses), guard against empty-dir / mass pruning (`--allow-mass-prune` overrides), and verify cross-store consistency via `reconcile_index()`.
  - `ParentStore` v2 enforces `PRAGMA foreign_keys=ON` (`ON DELETE CASCADE` on `parents.doc_id -> documents.doc_id`) and FTS5 prefix catalog search. Always call `upsert_documents` before `upsert_parents`, and use `ON CONFLICT(doc_id) DO UPDATE` (never `INSERT OR REPLACE`) on `documents` so updates never cascade-delete `parents`.
  - Qdrant points use deterministic `uuid.uuid5(_NAMESPACE, child_id)` with streaming batch upserts and optional zero-downtime staging collection + atomic alias swap (`vector_store.use_collection_aliases: true`).
- **Deterministic `doc_id` Alignment with Golden Evaluation**:
  - `make_doc_id()` in `src/preprocessing/router.py` slugifies filenames (and prefixes recursive email attachments with `{parent_email_doc_id}__`). `data/eval/golden.jsonl` expects these exact `doc_id`s in `expected_doc_ids` and `relevance_grades`. Do not alter `make_doc_id()` slug formatting without auditing `data/eval/golden.jsonl`.
- **Pre-Filtering Before ANN & Result Grouping**:
  - Metadata filters (`RetrievalFilter`) are compiled via `build_qdrant_filter` (case-insensitive `doc_type_norm`, `fiscal_period_norm`, `company_aliases` supporting ticker/alias matches like `msft`/`Microsoft`, and `doc_date_ordinal` for range queries) and passed as `query_filter` (or per-`Prefetch` filter) into Qdrant *before* ANN search — never post-filtered in Python.
  - `RerankerPipeline.rerank_and_hydrate` enforces `pre_rerank_max_chunks_per_doc` before `candidate_limit` slicing, deduplicates `parent_id`s, enforces `max_chunks_per_doc`, and hydrates `ParentChunk.text` (optionally expanded by `±neighbor_window` adjacent parents) from `ParentStore`.
- **Git & Data Hygiene**:
  - Never commit `.env`, `.env.local`, downloaded files under `data/raw/*` (except `data/raw/manifest.json`), `data/processed/`, `data/qdrant_storage/`, `data/*.db*`, `data/eval/bad_cases.jsonl`, or `data/eval/reports/`.

---

## Testing Guidelines

- Keep all tests under `tests/` **100% offline, fast, and deterministic**:
  - Use pytest `tmp_path` for all SQLite DBs, local Qdrant directories, extracted images, and processed JSONL outputs.
  - Construct synthetic `.xlsx`, `.pptx`, `.docx`, `.eml`, and `.png` fixtures in-memory or in `tmp_path` (see `tests/test_preprocessing.py`), and guard any optional checks against `data/raw/` with `if not sample.exists(): continue`.
  - Use `DeterministicMockEmbeddings` or lightweight custom `Embeddings` stubs to verify caching, batching, RRF fusion, reranking, and evaluation metrics without network calls.
- When adding a new document parser, agent tool, or retrieval stage:
  1. Define or extend typed contracts in `src/schemas.py` and config knobs in `src/config.py` + `config/config.yaml`.
  2. Wire it through `src/preprocessing/router.py`, `src/pipeline.py`, or `src/agent/rag_agent.py`.
  3. Add unit tests in `tests/` and verify `uv run pre-commit run --all-files` (covering YAML/JSON/TOML/case checks, `ruff check`, `ruff format`, and `mypy`) and `uv run pytest` all pass.
