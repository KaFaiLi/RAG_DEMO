# AGENTS.md — Enterprise Finance Multimodal RAG Pipeline

Guidance for AI coding agents working in `enterprise-finance-rag` (`RAG_DEMO`). Keep this file concise (`< 24,000` bytes); detailed workflows live in repo-local skills under `.agents/skills/`.

## Project Overview

Production-grade **LangChain v1 + Azure OpenAI** multimodal RAG + GraphRAG pipeline for corporate finance and regulatory documents (`.xlsx`/`.xlsm`, `.pptx`, `.docx`, `.pdf`, `.msg`/`.eml`, `.png`/`.jpg`/`.webp`/`.tiff`, `.csv`/`.md`/`.txt`).

- **Runtime & Package Manager**: Python `>=3.11`, managed exclusively with **`uv`** (`pyproject.toml` + `uv.lock`).
- **Storage Layer**: Qdrant dual index (Dense HNSW + Sparse `Modifier.IDF` BM25 with optional quantization & collection aliases) on local disk (`data/qdrant_storage`) or remote `QDRANT_URL`, paired with thread-safe SQLite WAL stores (`data/embedding_cache.db`, `data/vision_cache.db`, `data/parent_store.db` v2 with FK cascade & FTS5, `data/graph_store.db` WAL+FTS5) and atomically persisted BM25 stats (`data/processed/bm25_stats.json`).

---

## Essential Commands

Always run Python scripts, tests, and linters via `uv run` from the repository root (`RAG_DEMO/`). Never invoke global `python` or `pip`.

### Quality, Type Check, Tests & Eval Gate (Required Before Pushing)
```bash
uv sync                                              # Sync core + dev deps (also run after pyproject.toml edits)
uv run pre-commit run --all-files                    # YAML/JSON/TOML/case, ruff check --fix, ruff format, mypy
uv run --locked ruff check src scripts tests .agents/scripts .agents/sidecar
uv run --locked ruff format --check src scripts tests .agents/scripts .agents/sidecar
uv run --locked mypy                                 # Strict static types across src, scripts, tests, .agents
uv run pytest                                        # 100% offline unit & integration test suite
uv run python scripts/ci_eval_gate.py --check        # Offline synthetic RAG eval-diff regression gate
```
> **Lockfile invariant**: Pre-commit and CI use `uv run --locked`. Whenever dependencies change in `pyproject.toml`, run `uv sync` (or `uv lock`) first.

### Worktree & Offline/Production CLI Entrypoints
```bash
# Standardized worktree lifecycle (hardlinks uv cache, prunes merged worktrees, audits infra)
uv run python scripts/dev_worktree.py create <slug> --branch feat/<slug>
uv run python scripts/dev_worktree.py list
uv run python scripts/dev_worktree.py prune
uv run python scripts/dev_worktree.py doctor

# Offline mock smoke (no Azure credentials needed)
uv run python scripts/run_ingest.py --provider mock --reset --skip-vision
uv run python scripts/run_query.py "Microsoft FY26 Q4 revenue" --provider mock --company Microsoft --top-k 3
uv run python scripts/run_eval.py --provider mock

# Production workflow (Azure OpenAI configured in .env)
uv run python scripts/download_corpus.py
uv run python scripts/run_ingest.py --reset [--embedding-mode azure_batch] [--graph-llm]
uv run python scripts/run_query.py "Compare Microsoft FY24 10-K revenue vs FY26 Q4 run-rate" --mode auto --stream
uv run python scripts/run_api.py [--provider mock]   # OpenAI-compatible FastAPI server for Open WebUI
docker compose -f docker-compose.open-webui.yml up -d
uv run python scripts/run_eval.py
uv run python scripts/run_agent_eval.py --mode auto
```

---

## Agentic Workflow & Repo-Local Skills

Multi-file changes **must** be developed in an isolated git worktree under `.worktrees/<slug>` (never directly on `main`). Load the matching workspace skill under `.agents/skills/` for full step-by-step runbooks:

- **`rag-worktree-pr`** (`.agents/skills/rag-worktree-pr/SKILL.md`): Worktree creation, verification gates, PR creation with `<!-- agy-session: <id> -->` (via `--body-file`), and replying to review/CI alerts with `<!-- agy-author-reply -->`.
- **`rag-pr-review`** (`.agents/skills/rag-pr-review/SKILL.md`): Isolated temporary worktree review, `git merge-tree` check, RAG invariant audit, closing `<!-- agy-lgtm -->` + squash-merge.
- **`rag-eval-triage`** (`.agents/skills/rag-eval-triage/SKILL.md`): Diagnosing `ci_eval_gate.py` / `eval_diff.py` regressions and `bad_cases.jsonl` failure stages.

Workspace lifecycle hooks (`.agents/hooks.json`) automatically guard against staging secrets/DBs, prompt before direct code commits on `main`, surface immediate `ruff` errors after Python edits, and track PR/branch ownership for the versioned webhook sidecar (`.agents/sidecar/pr_webhook_listener.py`, synced via `python .agents/sidecar/sync_sidecar.py`). On PR merge, the sidecar automatically removes clean worktrees, deletes local branches, and fast-forwards `main`.

---

## Repository Map

```text
.agents/
├── hooks.json                    # PreToolUse (git hygiene) + PostToolUse (PR session tracker, ruff edit lint)
├── scripts/                      # _state_lock.py, record_pr_session.py, git_hygiene_guard.py, python_edit_lint.py
├── sidecar/                      # Versioned pr_webhook_listener.py, sidecar.json.template, sync_sidecar.py
└── skills/                       # Repo-local skills: rag-worktree-pr, rag-pr-review, rag-eval-triage
.github/
├── workflows/ci.yml              # Required CI: quality (ruff/mypy/AGENTS.md budget), tests, eval-gate + PR comment
├── PULL_REQUEST_TEMPLATE.md      # Standard PR template with verification checklist & agy-session tag
└── ISSUE_TEMPLATE/agent-task.yml # Structured issue form (add label `agent-ready` for autonomous dispatch)
config/
├── config.yaml                   # Default hyperparameters, paths, and provider switches
└── company_aliases.yaml          # Unified canonical company alias & extraction keyword registry
src/
├── config.py                     # AppConfig (Pydantic v2) + load_config() (YAML + .env + deep-merge overrides)
├── schemas.py                    # Pydantic v2 contracts (RawDocument, ParentChunk, ChildChunk, RetrievalFilter, etc.)
├── llm_factory.py                # create_chat_llm(), create_embeddings(), Azure v1 batch clients, create_decision_model()
├── cache.py                      # Thread-safe SQLite WAL caches: EmbeddingCache v2 (float32 BLOB) & VisionDescriptionCache
├── pipeline.py                   # EnterpriseRAGPipeline facade (ingest/aingest/retrieve/aretrieve/close) & EnterpriseHybridRetriever
├── preprocessing/                # router.py (make_doc_id), office_parsers.py, table_render.py, pdf_layout.py, ocr_parser.py, image_processor.py, ocr_backends.py, ocr_router.py, metadata_extractor.py, deduplicator.py, qa_sampler.py
├── chunking/                     # parent_child.py (structure/table-aware ~1024-tok parents / ~256-tok children), table_splitter.py
├── embedding/                    # embedder.py (async/sync token-budget batching), azure_batch.py (v1 /v1/embeddings), contextual.py
├── indexing/                     # bm25.py (stateless uint32 Modifier.IDF), entity_registry.py, ingest_lock.py, parent_store.py (SQLite v2 FTS5), protocol.py, vector_store.py (QdrantHybridStore)
├── graph/                        # GraphStore protocol, SQLite WAL+FTS5 store, canonicalizer, hybrid extractor & Louvain communities
├── retrieval/                    # query_optimizer.py, graph_search.py (Local PPR + Global Louvain), hybrid_search.py (3-way RRF), reranker.py
├── agent/                        # evidence.py (EvidenceLedger+ACL merge), tools.py, router.py, synthesizer.py, verifier.py, rag_agent.py (Orchestrator)
├── api/                          # server.py (OpenAI-compatible FastAPI server for Open WebUI: /v1/models, /v1/chat/completions, /v1/documents)
└── evaluation/                   # metrics.py (Doc-level R@K/HR@K/MRR/NDCG@10) & agent_metrics.py (citation/numeric/abstention evals)
scripts/                          # download_corpus.py, run_ingest.py, run_query.py, run_api.py, run_eval.py, run_agent_eval.py, ci_eval_gate.py, eval_diff.py, dev_worktree.py
tests/                            # 100% offline pytest suite (including test_agent_infra.py)
data/
├── raw/manifest.json             # Tracked corpus provenance & SHA-256 manifest (raw binaries are gitignored)
└── eval/                         # golden.jsonl + tracked synthetic ci_corpus/, ci_golden.jsonl, ci_baseline.json
```

---

## Coding Standards & Architectural Guardrails

1. **LangChain v1 Idioms Only**:
   - Build agents with `from langchain.agents import create_agent` and `@tool` from `langchain_core.tools`. Do **not** introduce deprecated `AgentExecutor`, `initialize_agent`, or legacy `Chain` subclasses.
   - Construct clients via `src/llm_factory.py` (`AzureChatOpenAI`, `AzureOpenAIEmbeddings`, `AzureAIOpenAIApiDecisionsClassifier`; set `AZURE_OPENAI_DECISIONS_DEPLOYMENT` for `ocr_engine: "hybrid"`), use `with_structured_output(...)`, `RecursiveCharacterTextSplitter` (`cl100k_base`), and `BaseRetriever`.
2. **Modern Python 3.11+ & Strict Static Typing (`mypy`)**:
   - Start every module with `from __future__ import annotations`; annotate all function signatures (`disallow_untyped_defs = true`, `pydantic.mypy`).
   - Use native types (`str | None`, `list[str]`, `dict[str, Any]`), `datetime.now(UTC)` (never `utcnow()`), and `import pymupdf` (never `fitz`).
3. **Pydantic v2 Exclusively**:
   - Use `BaseModel`, `Field`, `ConfigDict`, `.model_validate()`, `.model_dump()`, `.model_copy()` — never Pydantic v1 APIs.
4. **Ruff Constraints (`pyproject.toml`)**:
   - Line length `100`, double quotes, spaces; `PTH` enforced (`pathlib.Path` + `AppConfig.resolve_path(...)`, never `os.path.*` or bare `open()`).
   - `T20` enforced in `src/`: never `print()` in `src/` (use `logging.getLogger(__name__)`).
   - Preserve bilingual English + CJK handling (`RUF001`–`RUF003` disabled intentionally for CJK splitters, BM25 bigrams, and MinHash shingling).
5. **Safe Arithmetic**: `safe_calculate` in `src/agent/rag_agent.py` strictly walks a whitelisted Python `ast` (`Pow` cap `<= 100`); never `eval()` or `exec()`.
6. **Greenfield Policy — No Backward-Compatibility Shims**:
   - Do **not** add or retain deprecated parameters, legacy config keys, or fallback aliases. Make clean breaking changes and update all call sites, `config/config.yaml`, docs, and `tests/` together.

---

## Critical Runtime Invariants & Gotchas

- **Fail-Loud Azure Config**: Missing/placeholder `.env` values under `provider == "azure"` must raise `AzureConfigError` immediately — never silently fall back to mock vectors. In `--provider mock`, override `embedding.provider = "mock"`, `llm.provider = "mock"`, `reranker.provider = "lexical"` (`ingest` disables `azure_vision` automatically).
- **Vector Dimension Guard**: `azure` defaults to `3072` dims vs. `mock` `256` dims. `QdrantHybridStore.ensure_collection(recreate=False)` raises `ValueError` on mismatch; pass `--reset` when switching providers.
- **Always Close Handles (Windows Locks)**: Wrap `EnterpriseRAGPipeline` and direct Qdrant/SQLite store instances in `try: ... finally: pipeline.close()` so exclusive file locks and WAL handles release cleanly.
- **Cache, BM25, ParentStore & GraphStore Contracts**:
  - Embedding cache v2 (`float32` BLOB) uses `{role}:{sha256(normalize_text_for_cache(text))}:{model_version}`; vision cache uses `sha256(image_bytes):{ocr_engine}:{vision_model_version}`.
  - `BM25SparseEncoder` uses stateless BLAKE2b `uint32` hashing paired with Qdrant `Modifier.IDF` (never multiply IDF client-side). Incremental `reset=False` skips unchanged files pre-parse via `ParentStore.source_files` + composite signatures (`--force-reindex` bypasses; `--allow-mass-prune` overrides empty/mass-prune guard).
  - `ParentStore` v2 & `SQLiteGraphStore` enforce `PRAGMA foreign_keys=ON` and wrap multi-statement writes in atomic `_write_tx()` (`BEGIN IMMEDIATE` -> `COMMIT`/`ROLLBACK`). Always call `upsert_documents` before `upsert_parents`, use `ON CONFLICT(doc_id) DO UPDATE` (never `INSERT OR REPLACE`), and chunk large SQL `IN (...)` parameter lists (`<= 200`).
  - Qdrant points use deterministic `uuid.uuid5(_NAMESPACE, child_id)` with optional staging collection + atomic alias swap (`vector_store.use_collection_aliases: true`).
- **Deterministic `doc_id`s & Pre-Filtering**: `make_doc_id()` aligns with `data/eval/golden.jsonl`. Compile `RetrievalFilter` (including `tenant_id`, `acl_groups`, `sensitivities`) into Qdrant/Graph pre-filters *before* ANN search — never post-filter in Python.
- **Git & Data Hygiene**: Never commit `.env`, `.env.local`, downloaded `data/raw/*` (except `data/raw/manifest.json`), `data/processed/`, `data/qdrant_storage/`, `data/*.db*`, `data/eval/bad_cases.jsonl`, or `data/eval/reports/`.

---

## Testing Guidelines

- Keep `tests/` **100% offline, fast, and deterministic** using pytest `tmp_path`, synthetic fixtures, and `DeterministicMockEmbeddings` / lightweight stubs (guard any optional `data/raw/` checks with `if not sample.exists(): continue`).
- When adding a parser, tool, config knob, or retrieval stage: extend typed contracts in `src/schemas.py` & `src/config.py` + `config/config.yaml`, wire into the pipeline/agent, add offline tests in `tests/`, and pass `uv run pre-commit run --all-files`, `uv run pytest`, and `uv run python scripts/ci_eval_gate.py --check`.
