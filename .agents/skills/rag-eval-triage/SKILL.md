---
name: rag-eval-triage
description: >-
  Diagnostic runbook for triaging RAG retrieval evaluation regressions using
  scripts/ci_eval_gate.py, scripts/eval_diff.py, and bad_cases.jsonl failure-stage
  attribution. Activate when eval-gate fails or retrieval metrics (HR@K, R@K,
  MRR, NDCG@10) regress.
---

# RAG_DEMO Retrieval Evaluation Triage Runbook

Use this workflow whenever `eval-gate` fails in CI or retrieval metrics regress locally.

## 1. Reproduce Locally

For the fast synthetic CI gate:
```powershell
uv run python scripts/ci_eval_gate.py --check --markdown-out eval_summary.md
```

For the full 112-doc corpus (requires downloaded `data/raw/`):
```powershell
uv run python scripts/run_eval.py --provider mock
uv run python scripts/eval_diff.py --current data/eval/reports --baseline <baseline_dir> --provider mock
```

## 2. Inspect `bad_cases.jsonl` Failure-Stage Attribution

Each failed query (`Hit Rate@5 == 0`) records `failure_stage` computed by `attribute_failure_stage()` in `src/evaluation/metrics.py`:

| `failure_stage` | Meaning | Primary Modules to Inspect |
| :--- | :--- | :--- |
| `coarse_retrieval_miss` | Expected doc missing from `dense_top10`, `sparse_top10`, AND `graph_top10` | `src/preprocessing/router.py` (`make_doc_id`), `src/indexing/bm25.py` (CJK/tokenization), `src/indexing/vector_store.py` (filter compilation), `src/graph/extractor.py` & `src/retrieval/graph_search.py` |
| `rrf_fusion_drop` | Found in at least one coarse channel, but dropped out of `rrf_top10` | `src/retrieval/hybrid_search.py` (`rrf_k`, `dense_weight`, `sparse_weight`, `graph_rrf_weight`, `fuse_hybrid_and_graph`) |
| `reranker_demotion` | Survived `rrf_top10`, but demoted outside `rerank_top5` | `src/retrieval/reranker.py` (`pre_rerank_max_chunks_per_doc`, `candidate_limit`, `max_chunks_per_doc`, lexical/LLM scoring) |

## 3. Validate & Update Baseline (Only When Intentional)

- Never loosen `--tolerance` to hide a real regression.
- Only run `uv run python scripts/ci_eval_gate.py --update-baseline` when an intentional retrieval improvement raises baseline metrics or when `data/eval/ci_golden.jsonl` / `data/eval/ci_corpus/` was updated.
- Document metric deltas in the PR's **Eval Impact** section.
