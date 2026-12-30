---
name: rag-eval-triage
description: >-
  Diagnostic runbook for triaging RAG retrieval evaluation regressions using
  scripts/ci_eval_gate.py, scripts/ci_agent_eval_gate.py, scripts/eval_diff.py,
  scripts/tune_retrieval.py, and bad_cases.jsonl failure-stage attribution.
  Activate when eval-gate or agent-eval-gate fails or retrieval metrics regress.
---

# RAG_DEMO Retrieval & Agent Evaluation Triage Runbook

Use this workflow whenever `eval-gate` or `agent-eval-gate` fails in CI or retrieval/agent metrics regress locally.

## 1. Reproduce Locally

For the fast synthetic retrieval CI gate (34 queries incl. PDF/XLSX/PPTX multimodal & unanswerable):
```powershell
uv run python scripts/ci_eval_gate.py --check --markdown-out eval_summary.md
```

For the fast synthetic agent/router/verifier CI gate (28 deterministic currency/sign/citation verifier cases + offline mock agent):
```powershell
uv run python scripts/ci_agent_eval_gate.py --check --markdown-out agent_eval_summary.md
```

For the full 112-doc corpus (102 stratified queries across 7 slices; requires downloaded `data/raw/`):
```powershell
uv run python scripts/run_eval.py --provider mock
uv run python scripts/eval_diff.py --current data/eval/reports --baseline <baseline_dir> --provider mock
```

## 2. Inspect Channel Complementarity, Dual-Cut Cutoff & `bad_cases.jsonl`

The eval summary now exposes:
- **Dual-Cut Metrics**: Full-list retrieval (`R@5`, `MRR`, `NDCG@10`, `PHR@5`, `PR@5`, `P-MRR`) alongside serving-cutoff metrics (`CtxP@5`, `Cutoff Doc Loss`, `UnansRej`) via `RerankerPipeline.apply_serving_cutoff(...)` with decoupled `abstention_score_floor`.
- **Calibration & Selective-Prediction Diagnostics (`CalibrationMetrics`)**: `ECE`, `Brier`, `Hit AUROC`, `Hit PR-AUC`, `Answerability AUROC`, `Optimal τ`, and `Risk-Coverage` curve.
- **Statistical Rigor**: Paired bootstrap 95% CIs with **Benjamini-Hochberg FDR** (`**` = $q < 0.05$ vs `*` = unadjusted CI excludes 0), `mde_80`, and `low-N` underpowered slice markers (`N < 15`).
- **Channel Complementarity & Regret (`ChannelDiagnostics`)**: `Oracle HR@5 / R@5 / R@100`, `Unique@10 (D / S / G)`, `Fusion Regret`, `PreCap Regret`, and `Rerank Regret`.
- **4-Type `BadCaseRecord`** (`failure_type` + `failure_stage` + `passage_stage_attribution`):

| `failure_type` / `failure_stage` | Meaning | Primary Modules to Inspect |
| :--- | :--- | :--- |
| `doc_miss` / `coarse_retrieval_miss` | Expected doc missing from dense, sparse, AND graph top-10 | `src/preprocessing/router.py` (`make_doc_id`), `src/indexing/bm25.py` (BM25F/CJK/synonyms/bigrams), `src/indexing/vector_store.py` (pre-filters), `src/graph/extractor.py` & `src/retrieval/graph_search.py` |
| `doc_miss` / `rrf_fusion_drop` | Found in ≥1 coarse channel, but dropped out of fused top-10 (`Fusion Regret`) | `src/retrieval/hybrid_search.py` (`rrf_k`, `fuse_hybrid_and_graph`), `src/retrieval/query_analyzer.py` (adaptive weights & soft metadata boost) |
| `doc_miss` / `pre_rerank_cap_drop` | Survived fusion, but dropped before reranker `candidate_limit` (`PreCap Regret`) | `src/retrieval/reranker.py` (`pre_rerank_max_chunks_per_doc`, `candidate_limit`) |
| `doc_miss` / `reranker_demotion` | Survived shortlist, but demoted outside top-5 (`Rerank Regret`) | `src/retrieval/reranker.py` (`_format_rerank_passage`, `coarse_score_blend_weight`, `max_chunks_per_doc`) |
| `passage_miss` (`doc_hit_wrong_chunk`, `passage_lost_at_rerank`, etc.) | Right doc retrieved, wrong chunk/page/sheet/slide ranked top-5 (`PBad@5`) | `src/chunking/parent_child.py` (structural context, table synopses), `src/retrieval/reranker.py` (metadata header, adaptive neighbor window) |
| `multi_doc_incomplete` | Partial doc recall on multi-hop/comparative queries (`0 < R@5 < 1`) | `src/retrieval/query_optimizer.py` (`multi_query_mode: "selective"`), `src/retrieval/graph_search.py` (temporal PPR), `reranker.max_chunks_per_doc` |
| `unanswerable_false_positive` | Unanswerable query survived serving relevance cutoff (`UnansRej`) | `src/retrieval/reranker.py` (`min_relevance_score`, `score_drop_ratio`, `min_keep_top_k`) |

## 3. Systematic Hyperparameter & Calibration Tuning (Nested Multi-Label K-Fold CV + Bootstrap CI)

Before hand-editing fusion weights, BM25F boosts, or serving cutoff / abstention thresholds, sweep with multi-label iterative stratified nested K-fold CV:
```powershell
uv run python scripts/tune_retrieval.py --stage calibrate --out-calibration data/processed/reranker_calibration.json
uv run python scripts/tune_retrieval.py --stage cutoff --folds 5
uv run python scripts/tune_retrieval.py --stage fusion --folds 5
uv run python scripts/tune_retrieval.py --stage bm25 --folds 5
```

## 4. Validate & Update Baseline (Only When Intentional)

- Never loosen `--tolerance` to hide a real regression.
- Only run `uv run python scripts/ci_eval_gate.py --update-baseline` or `uv run python scripts/ci_agent_eval_gate.py --update-baseline` when an intentional improvement raises baseline metrics or when `data/eval/ci_golden.jsonl`, `data/eval/ci_corpus/`, or `data/eval/ci_verifier_cases.jsonl` was updated.
- Document metric deltas (including paired bootstrap 95% CIs) in the PR's **Eval Impact** section.
