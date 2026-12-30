"""Offline retrieval hyperparameter & calibration tuning harness with nested CV.

Supports four stages:
- ``fusion``: caches coarse dense/sparse/graph hits once and sweeps ``(rrf_k, dense_weight,
  sparse_weight, graph_rrf_weight, fusion_mode)`` in milliseconds.
- ``cutoff``: sweeps ``(abstention_score_floor, min_relevance_score, score_drop_ratio,
  min_keep_top_k)`` over cached reranked hits, maximizing context precision & unanswerable
  rejection subject to a recall loss cap.
- ``bm25``: sweeps ``(bm25_k1, bm25_b, bm25_title_boost, bm25_query_stem_weight)`` on a corpus.
- ``calibrate``: fits out-of-fold Platt score calibrators via multi-label stratified K-fold CV,
  reports unbiased OOF ECE/Brier/AUROC/optimal threshold, and optionally saves a final calibrator.

All hyperparameter stages default to multi-label iterative stratified nested CV (Sechidis et al.,
2011) with L1 shrinkage toward config defaults and report unbiased out-of-fold paired bootstrap
95% CIs vs. ``config/config.yaml`` defaults.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import random
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT, AppConfig, load_config
from src.evaluation.metrics import (
    compute_eval_report,
    load_golden_dataset,
    paired_bootstrap_ci,
    passage_matches,
)
from src.pipeline import EnterpriseRAGPipeline
from src.retrieval.calibration import (
    compute_brier_score,
    compute_calibration_metrics,
    compute_ece,
    fit_platt_calibrator,
)
from src.retrieval.hybrid_search import FusionMode, fuse_three_way
from src.schemas import BootstrapCI, GoldenQuery, RetrievalResult, SearchTrace


@dataclass(frozen=True)
class TuningTrial:
    params: dict[str, Any]
    train_objective: float
    val_objective: float
    val_ndcg10: float
    val_pr5: float
    val_ctx_p5: float
    val_unans_rej: float | None
    val_cutoff_loss: float
    val_per_query_ndcg: list[float]


@dataclass(frozen=True)
class NestedCVSummary:
    """Unbiased out-of-fold (OOF) nested cross-validation summary vs. config defaults."""

    oof_best_mean: float
    oof_default_mean: float
    bootstrap_ci: BootstrapCI
    selected_params_per_fold: list[dict[str, Any]]


class TuningOutcome(tuple[list[TuningTrial], TuningTrial]):
    """Backward-compatible 2-tuple ``(ranked, default_trial)`` carrying optional ``nested_cv``."""

    nested_cv: NestedCVSummary | None

    def __new__(
        cls,
        ranked: list[TuningTrial],
        default_trial: TuningTrial,
        nested_cv: NestedCVSummary | None = None,
    ) -> TuningOutcome:
        obj = super().__new__(cls, (ranked, default_trial))
        obj.nested_cv = nested_cv
        return obj

    @property
    def ranked(self) -> list[TuningTrial]:
        return self[0]

    @property
    def default_trial(self) -> TuningTrial:
        return self[1]


@dataclass(frozen=True)
class _SplitEval:
    objective: float
    ndcg10: float
    pr5: float
    ctx_p5: float
    unans_rej: float | None
    cutoff_loss: float
    per_query_scores: list[float]


def stratified_train_val_split(
    queries: list[GoldenQuery],
    *,
    val_ratio: float = 0.35,
    seed: int = 42,
) -> tuple[list[GoldenQuery], list[GoldenQuery]]:
    """Deterministically split queries into train/val preserving answerable/unanswerable balance."""
    rng = random.Random(seed)
    ans = [q for q in queries if not q.unanswerable]
    unans = [q for q in queries if q.unanswerable]
    rng.shuffle(ans)
    rng.shuffle(unans)

    def _split(group: list[GoldenQuery]) -> tuple[list[GoldenQuery], list[GoldenQuery]]:
        if len(group) <= 1:
            return group, list(group)
        n_val = max(1, round(len(group) * val_ratio))
        return group[n_val:], group[:n_val]

    tr_a, va_a = _split(ans)
    tr_u, va_u = _split(unans)
    return tr_a + tr_u, va_a + va_u


def iterative_stratified_kfold(
    queries: list[GoldenQuery],
    *,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[list[GoldenQuery], list[GoldenQuery]]]:
    """Multi-label iterative stratified K-fold split (Sechidis et al., 2011).

    Stratifies jointly over ``{"unanswerable" if q.unanswerable else "answerable"} | set(q.tags)``.
    Deterministic given ``seed``; clamps ``n_splits = max(2, min(n_splits, len(queries)))`` when
    ``len(queries) >= 2`` and guarantees every query appears in exactly one validation fold.
    """
    n = len(queries)
    if n == 0:
        return []
    if n == 1:
        return [([], list(queries))]

    k = max(2, min(n_splits, n))
    rng = random.Random(seed)

    labels_per_item: list[frozenset[str]] = [
        frozenset({"unanswerable" if q.unanswerable else "answerable", *q.tags}) for q in queries
    ]
    all_labels = sorted({lbl for ls in labels_per_item for lbl in ls})

    c_fold = [n / k for _ in range(k)]
    c_label_fold: dict[str, list[float]] = {}
    for lbl in all_labels:
        lbl_count = sum(1 for ls in labels_per_item if lbl in ls)
        c_label_fold[lbl] = [lbl_count / k for _ in range(k)]

    item_order = list(range(n))
    rng.shuffle(item_order)
    item_rank = {idx: rank for rank, idx in enumerate(item_order)}

    unassigned: set[int] = set(range(n))
    folds: list[list[int]] = [[] for _ in range(k)]
    tol = 1e-12

    while unassigned:
        active_by_label: dict[str, list[int]] = {}
        for lbl in all_labels:
            members = [idx for idx in unassigned if lbl in labels_per_item[idx]]
            if members:
                active_by_label[lbl] = members
        if not active_by_label:
            break

        min_cnt = min(len(v) for v in active_by_label.values())
        min_labels = [lbl for lbl, members in active_by_label.items() if len(members) == min_cnt]
        chosen_label = min_labels[0] if len(min_labels) == 1 else rng.choice(min_labels)

        candidates = sorted(active_by_label[chosen_label], key=lambda idx: item_rank[idx])
        for idx in candidates:
            if idx not in unassigned:
                continue
            desired_lbl = c_label_fold[chosen_label]
            max_lbl = max(desired_lbl)
            best_folds = [j for j in range(k) if desired_lbl[j] >= max_lbl - tol]
            if len(best_folds) > 1:
                max_cap = max(c_fold[j] for j in best_folds)
                best_folds = [j for j in best_folds if c_fold[j] >= max_cap - tol]
            chosen_fold = best_folds[0] if len(best_folds) == 1 else rng.choice(best_folds)

            folds[chosen_fold].append(idx)
            unassigned.remove(idx)
            c_fold[chosen_fold] -= 1.0
            for lbl in labels_per_item[idx]:
                c_label_fold[lbl][chosen_fold] -= 1.0

    # Guarantee every fold is non-empty when n >= k.
    for f_idx in range(k):
        if not folds[f_idx]:
            donor = max(range(k), key=lambda j: len(folds[j]))
            if len(folds[donor]) > 1:
                folds[f_idx].append(folds[donor].pop())

    splits: list[tuple[list[GoldenQuery], list[GoldenQuery]]] = []
    for val_indices in folds:
        val_set = set(val_indices)
        val_q = [queries[i] for i in range(n) if i in val_set]
        train_q = [queries[i] for i in range(n) if i not in val_set]
        splits.append((train_q, val_q))
    return splits


def _objective_score(
    ndcg10: float,
    pr5: float | None,
    ctx_p5: float,
    unans_rej: float | None = None,
) -> float:
    p_term = pr5 if pr5 is not None else ndcg10
    base = 0.40 * ndcg10 + 0.40 * p_term + 0.20 * ctx_p5
    if unans_rej is not None:
        return round(0.85 * base + 0.15 * unans_rej, 4)
    return round(base, 4)


def _param_l1_distance(
    params: dict[str, Any],
    default_params: dict[str, Any],
    scales: dict[str, float] | None = None,
) -> float:
    """Normalized L1 distance between candidate parameters and default parameters."""
    scale_map = scales or {}
    dist = 0.0
    for key, def_val in default_params.items():
        val = params.get(key, def_val)
        if isinstance(def_val, bool) or isinstance(val, bool):
            dist += 0.0 if val == def_val else 1.0
        elif isinstance(def_val, (int, float)) and isinstance(val, (int, float)):
            denom = scale_map.get(key, 1.0)
            dist += abs(float(val) - float(def_val)) / max(denom, 1e-9)
        else:
            dist += 0.0 if val == def_val else 1.0
    return dist


def _run_cv_or_holdout(
    queries: list[GoldenQuery],
    combos: list[dict[str, Any]],
    eval_subset_fn: Callable[[list[GoldenQuery], int], _SplitEval],
    *,
    param_scales: dict[str, float] | None = None,
    n_splits: int = 5,
    nested_cv: bool = True,
    val_ratio: float = 0.35,
    reg_lambda: float = 0.01,
    seed: int = 42,
) -> TuningOutcome:
    """Evaluate parameter grid under multi-label nested CV or single stratified holdout."""
    default_params = combos[0]
    dists = [_param_l1_distance(p, default_params, param_scales) for p in combos]

    if nested_cv and n_splits >= 2 and len(queries) >= n_splits:
        splits = iterative_stratified_kfold(queries, n_splits=n_splits, seed=seed)
        k = len(splits)
        tr_evals: list[list[_SplitEval]] = [
            [eval_subset_fn(tr_q, c_idx) for tr_q, _va_q in splits] for c_idx in range(len(combos))
        ]
        va_evals: list[list[_SplitEval]] = [
            [eval_subset_fn(va_q, c_idx) for _tr_q, va_q in splits] for c_idx in range(len(combos))
        ]

        selected_params_per_fold: list[dict[str, Any]] = []
        oof_best_pq: list[float] = []
        oof_default_pq: list[float] = []
        for f_idx in range(k):
            best_c = max(
                range(len(combos)),
                key=lambda c: (
                    round(tr_evals[c][f_idx].objective - reg_lambda * dists[c], 8),
                    -dists[c],
                ),
            )
            selected_params_per_fold.append(dict(combos[best_c]))
            oof_best_pq.extend(va_evals[best_c][f_idx].per_query_scores)
            oof_default_pq.extend(va_evals[0][f_idx].per_query_scores)

        oof_best_mean = round(sum(oof_best_pq) / len(oof_best_pq), 4) if oof_best_pq else 0.0
        oof_default_mean = (
            round(sum(oof_default_pq) / len(oof_default_pq), 4) if oof_default_pq else 0.0
        )
        cv_ci = paired_bootstrap_ci(oof_best_pq, oof_default_pq, n_boot=500, seed=seed)
        summary = NestedCVSummary(
            oof_best_mean=oof_best_mean,
            oof_default_mean=oof_default_mean,
            bootstrap_ci=cv_ci,
            selected_params_per_fold=selected_params_per_fold,
        )

        trials: list[TuningTrial] = []
        for c_idx, params in enumerate(combos):
            c_tr = tr_evals[c_idx]
            c_va = va_evals[c_idx]
            unans_vals = [e.unans_rej for e in c_va if e.unans_rej is not None]
            trials.append(
                TuningTrial(
                    params=params,
                    train_objective=round(sum(e.objective for e in c_tr) / k, 4),
                    val_objective=round(sum(e.objective for e in c_va) / k, 4),
                    val_ndcg10=round(sum(e.ndcg10 for e in c_va) / k, 4),
                    val_pr5=round(sum(e.pr5 for e in c_va) / k, 4),
                    val_ctx_p5=round(sum(e.ctx_p5 for e in c_va) / k, 4),
                    val_unans_rej=(
                        round(sum(unans_vals) / len(unans_vals), 4) if unans_vals else None
                    ),
                    val_cutoff_loss=round(sum(e.cutoff_loss for e in c_va) / k, 4),
                    val_per_query_ndcg=[s for e in c_va for s in e.per_query_scores],
                )
            )

        default_trial = trials[0]
        ranked_indices = sorted(
            range(len(trials)),
            key=lambda c: (
                round(trials[c].val_objective - reg_lambda * dists[c], 8),
                round(trials[c].train_objective - reg_lambda * dists[c], 8),
                -dists[c],
            ),
            reverse=True,
        )
        ranked = [trials[i] for i in ranked_indices]
        return TuningOutcome(ranked, default_trial, nested_cv=summary)

    train_q, val_q = stratified_train_val_split(queries, val_ratio=val_ratio, seed=seed)
    holdout_trials: list[TuningTrial] = []
    for c_idx, params in enumerate(combos):
        tr_e = eval_subset_fn(train_q, c_idx)
        va_e = eval_subset_fn(val_q, c_idx)
        holdout_trials.append(
            TuningTrial(
                params=params,
                train_objective=tr_e.objective,
                val_objective=va_e.objective,
                val_ndcg10=va_e.ndcg10,
                val_pr5=va_e.pr5,
                val_ctx_p5=va_e.ctx_p5,
                val_unans_rej=va_e.unans_rej,
                val_cutoff_loss=va_e.cutoff_loss,
                val_per_query_ndcg=va_e.per_query_scores,
            )
        )

    default_trial = holdout_trials[0]
    ranked_indices = sorted(
        range(len(holdout_trials)),
        key=lambda c: (
            round(holdout_trials[c].train_objective - reg_lambda * dists[c], 8),
            -dists[c],
        ),
        reverse=True,
    )
    ranked = [holdout_trials[i] for i in ranked_indices]
    return TuningOutcome(ranked, default_trial, nested_cv=None)


def _build_temp_config(
    tmp_path: Path, corpus_dir: Path, extra_overrides: dict[str, Any] | None = None
) -> AppConfig:
    overrides: dict[str, Any] = {
        "project": {
            "raw_data_dir": str(corpus_dir),
            "processed_dir": str(tmp_path / "processed"),
            "images_dir": str(tmp_path / "processed" / "images"),
            "parent_store_path": str(tmp_path / "parent_store.db"),
            "bm25_stats_path": str(tmp_path / "processed" / "bm25_stats.json"),
            "parsed_docs_path": str(tmp_path / "processed" / "parsed_docs.jsonl"),
            "dedup_report_path": str(tmp_path / "processed" / "dedup_report.json"),
            "ingest_lock_path": str(tmp_path / "processed" / ".ingest.lock"),
        },
        "preprocessing": {
            "ocr_engine": "none",
            "enable_vision_descriptions": False,
            "vision_cache_path": str(tmp_path / "vision_cache.db"),
            "qa_sample_path": str(tmp_path / "processed" / "qa_sample.jsonl"),
        },
        "embedding": {
            "provider": "mock",
            "mode": "sync",
            "cache_path": str(tmp_path / "embedding_cache.db"),
        },
        "llm": {"provider": "mock"},
        "vector_store": {
            "storage_path": str(tmp_path / "qdrant_storage"),
            "collection_name": "tune_retrieval",
            "url": None,
        },
        "reranker": {"provider": "lexical"},
        "graph": {
            "enabled": True,
            "storage_path": str(tmp_path / "graph_store.db"),
            "enable_llm_extraction": False,
            "enable_community_llm_summaries": False,
        },
    }
    if extra_overrides:
        for sect, vals in extra_overrides.items():
            if isinstance(vals, dict) and isinstance(overrides.get(sect), dict):
                overrides[sect].update(vals)
            else:
                overrides[sect] = vals
    return load_config(overrides=overrides)


def tune_fusion(
    corpus_dir: Path,
    queries: list[GoldenQuery],
    *,
    seed: int = 42,
    val_ratio: float = 0.35,
    n_splits: int = 5,
    nested_cv: bool = True,
    reg_lambda: float = 0.01,
) -> TuningOutcome:
    """Cache coarse dense/sparse/graph channels once and sweep 3-way fusion knobs."""
    with tempfile.TemporaryDirectory(prefix="rag_tune_fusion_") as tmp:
        cfg = _build_temp_config(Path(tmp), corpus_dir)
        pipeline = EnterpriseRAGPipeline(cfg, enable_llm_components=True)
        try:
            pipeline.ingest(raw_dir=corpus_dir, reset=True, skip_vision=True)
            cached: dict[
                str, tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]
            ] = {}
            for gq in queries:
                q_vec = pipeline.embedder.embed_query(gq.query)
                d_hits = pipeline.vector_store.search_dense(
                    q_vec, top_k=cfg.vector_store.coarse_top_k, filters=gq.filters
                )
                s_hits = pipeline.vector_store.search_sparse(
                    gq.query, top_k=cfg.vector_store.coarse_top_k, filters=gq.filters
                )
                g_hits, _gctx, _gtr = pipeline.graph_searcher.search_local(
                    gq.query,
                    filters=gq.filters,
                    top_k=cfg.graph.graph_coarse_top_k,
                    precomputed_query_vector=q_vec,
                )
                cached[gq.query_id] = (d_hits, s_hits, g_hits)

            default_params: dict[str, Any] = {
                "fusion_mode": cfg.vector_store.fusion_mode,
                "rrf_k": cfg.vector_store.rrf_k,
                "dense_weight": cfg.vector_store.dense_weight,
                "sparse_weight": cfg.vector_store.sparse_weight,
                "graph_weight": cfg.graph.graph_rrf_weight,
            }
            grid_modes: list[FusionMode] = ["rrf", "dbsf"]
            grid_k = [30, 60]
            grid_dw = [0.7, 1.0, 1.3]
            grid_sw = [0.8, 1.0, 1.4]
            grid_gw = [0.3, 0.6, 0.9]

            raw_combos = [default_params] + [
                {
                    "fusion_mode": fm,
                    "rrf_k": rk if fm == "rrf" else 60,
                    "dense_weight": dw,
                    "sparse_weight": sw,
                    "graph_weight": gw,
                }
                for fm, rk, dw, sw, gw in itertools.product(
                    grid_modes, grid_k, grid_dw, grid_sw, grid_gw
                )
            ]
            combos: list[dict[str, Any]] = []
            seen_keys: set[tuple[Any, ...]] = set()
            for params in raw_combos:
                key = (
                    params["fusion_mode"],
                    params["rrf_k"],
                    params["dense_weight"],
                    params["sparse_weight"],
                    params["graph_weight"],
                )
                if key not in seen_keys:
                    seen_keys.add(key)
                    combos.append(params)

            # Precompute per-query reranked outputs once per candidate combo (no redundant work).
            per_combo_hits: list[dict[str, tuple[list[RetrievalResult], SearchTrace]]] = []
            for params in combos:
                combo_map: dict[str, tuple[list[RetrievalResult], SearchTrace]] = {}
                for gq in queries:
                    d_hits, s_hits, g_hits = cached[gq.query_id]
                    fused = fuse_three_way(
                        d_hits,
                        s_hits,
                        g_hits,
                        rrf_k=int(params["rrf_k"]),
                        dense_weight=float(params["dense_weight"]),
                        sparse_weight=float(params["sparse_weight"]),
                        graph_weight=float(params["graph_weight"]),
                        fusion_mode=params["fusion_mode"],
                        top_n=cfg.vector_store.coarse_top_k,
                    )
                    hits, _ = pipeline.reranker.rerank_and_hydrate(
                        gq.query,
                        fused,
                        top_k=20,
                        apply_rerank=True,
                        apply_relevance_cutoff=False,
                    )
                    combo_map[gq.query_id] = (
                        hits,
                        SearchTrace(raw_query=gq.query, rerank_applied=True),
                    )
                per_combo_hits.append(combo_map)
        finally:
            pipeline.close()

    def _eval_subset(subset: list[GoldenQuery], c_idx: int) -> _SplitEval:
        cmap = per_combo_hits[c_idx]
        ranked_lists = [[h.doc_id for h in cmap[gq.query_id][0]] for gq in subset]
        res_lists = [cmap[gq.query_id][0] for gq in subset]
        traces = [cmap[gq.query_id][1] for gq in subset]
        rep, _ = compute_eval_report(
            mode="tune",
            queries=subset,
            ranked_lists=ranked_lists,
            traces=traces,
            ranked_results=res_lists,
        )
        pr5 = rep.passage_recall_at_k.get("PR@5")
        obj = _objective_score(rep.ndcg_at_10, pr5, rep.context_precision_at_5)
        pq = [
            _objective_score(m.ndcg_at_10, m.passage_recall_at_5, m.context_precision_at_5)
            for m in rep.per_query_metrics
            if not m.unanswerable
        ]
        return _SplitEval(
            objective=obj,
            ndcg10=rep.ndcg_at_10,
            pr5=(pr5 if pr5 is not None else rep.ndcg_at_10),
            ctx_p5=rep.context_precision_at_5,
            unans_rej=None,
            cutoff_loss=0.0,
            per_query_scores=pq,
        )

    return _run_cv_or_holdout(
        queries,
        combos,
        _eval_subset,
        param_scales={"rrf_k": 60.0},
        n_splits=n_splits,
        nested_cv=nested_cv,
        val_ratio=val_ratio,
        reg_lambda=reg_lambda,
        seed=seed,
    )


def tune_cutoff(
    corpus_dir: Path,
    queries: list[GoldenQuery],
    *,
    seed: int = 42,
    val_ratio: float = 0.35,
    max_recall_loss: float = 0.05,
    n_splits: int = 5,
    nested_cv: bool = True,
    reg_lambda: float = 0.01,
) -> TuningOutcome:
    """Sweep ``(abstention_score_floor, min_relevance_score, score_drop_ratio, min_keep_top_k)``."""
    with tempfile.TemporaryDirectory(prefix="rag_tune_cutoff_") as tmp:
        cfg = _build_temp_config(Path(tmp), corpus_dir)
        pipeline = EnterpriseRAGPipeline(cfg, enable_llm_components=True)
        try:
            pipeline.ingest(raw_dir=corpus_dir, reset=True, skip_vision=True)
            cached: dict[str, tuple[list[RetrievalResult], SearchTrace]] = {}
            eval_top_k = max(cfg.evaluation.recall_ks)
            for gq in queries:
                hits, trace = pipeline.retrieve(
                    gq.query,
                    filters=gq.filters,
                    mode="hybrid_graph_rerank",
                    apply_rerank=True,
                    top_k=eval_top_k,
                    record_stage_traces=True,
                )
                cached[gq.query_id] = (hits, trace)

            default_params: dict[str, Any] = {
                "abstention_score_floor": cfg.reranker.abstention_score_floor,
                "min_relevance_score": cfg.reranker.min_relevance_score,
                "score_drop_ratio": cfg.reranker.score_drop_ratio,
                "min_keep_top_k": cfg.reranker.min_keep_top_k,
            }
            raw_combos = [default_params] + [
                {
                    "abstention_score_floor": abst,
                    "min_relevance_score": floor,
                    "score_drop_ratio": drop,
                    "min_keep_top_k": keep,
                }
                for abst, floor, drop, keep in itertools.product(
                    [0.0, 0.15, 0.20, 0.25, 0.35],
                    [0.0, 0.15, 0.25, 0.35, 0.45],
                    [0.0, 0.45, 0.65, 0.80],
                    [0, 1],
                )
            ]
            combos: list[dict[str, Any]] = []
            seen: set[tuple[Any, ...]] = set()
            for params in raw_combos:
                key = (
                    params["abstention_score_floor"],
                    params["min_relevance_score"],
                    params["score_drop_ratio"],
                    params["min_keep_top_k"],
                )
                if key not in seen:
                    seen.add(key)
                    combos.append(params)

            # Precompute serving-cutoff slices per (combo, query_id) once.
            per_combo_serv: list[dict[str, list[RetrievalResult]]] = []
            for params in combos:
                serv_map: dict[str, list[RetrievalResult]] = {}
                for gq in queries:
                    hits, _tr = cached[gq.query_id]
                    serv_map[gq.query_id] = pipeline.reranker.apply_serving_cutoff(
                        hits,
                        top_k=cfg.reranker.final_top_k,
                        abstention_score_floor=float(params["abstention_score_floor"]),
                        min_relevance_score=float(params["min_relevance_score"]),
                        score_drop_ratio=float(params["score_drop_ratio"]),
                        min_keep_top_k=int(params["min_keep_top_k"]),
                    )
                per_combo_serv.append(serv_map)
        finally:
            pipeline.close()

    final_top_k = cfg.reranker.final_top_k

    def _eval_subset(subset: list[GoldenQuery], c_idx: int) -> _SplitEval:
        params = combos[c_idx]
        smap = per_combo_serv[c_idx]
        ranked_lists = [[h.doc_id for h in cached[gq.query_id][0]] for gq in subset]
        res_lists = [cached[gq.query_id][0] for gq in subset]
        serv_lists = [smap[gq.query_id] for gq in subset]
        traces = [cached[gq.query_id][1] for gq in subset]
        rep, _ = compute_eval_report(
            mode="tune_cutoff",
            queries=subset,
            ranked_lists=ranked_lists,
            traces=traces,
            ranked_results=res_lists,
            serving_results=serv_lists,
            serving_top_k=final_top_k,
            min_relevance_score=float(params["min_relevance_score"]),
            abstention_score_floor=float(params["abstention_score_floor"]),
        )
        cs = rep.cutoff_summary
        loss = cs.cutoff_doc_recall_loss if cs is not None else 0.0
        unans = cs.unanswerable_rejection_rate if cs is not None else None
        pr5 = rep.passage_recall_at_k.get("PR@5")
        obj = _objective_score(rep.ndcg_at_10, pr5, rep.context_precision_at_5, unans)
        if loss > max_recall_loss:
            obj = round(obj - (loss - max_recall_loss), 4)
        pq: list[float] = []
        for m in rep.per_query_metrics:
            if m.unanswerable:
                pq.append(1.0 if m.unanswerable_rejected else 0.0)
            else:
                serv_hit = m.serving_hit_at_k if m.serving_hit_at_k is not None else m.hr_at_5
                pq.append(round(0.5 * m.context_precision_at_5 + 0.5 * serv_hit, 4))
        return _SplitEval(
            objective=obj,
            ndcg10=rep.ndcg_at_10,
            pr5=(pr5 if pr5 is not None else rep.ndcg_at_10),
            ctx_p5=rep.context_precision_at_5,
            unans_rej=unans,
            cutoff_loss=loss,
            per_query_scores=pq,
        )

    return _run_cv_or_holdout(
        queries,
        combos,
        _eval_subset,
        n_splits=n_splits,
        nested_cv=nested_cv,
        val_ratio=val_ratio,
        reg_lambda=reg_lambda,
        seed=seed,
    )


def tune_bm25(
    corpus_dir: Path,
    queries: list[GoldenQuery],
    *,
    seed: int = 42,
    val_ratio: float = 0.35,
    n_splits: int = 5,
    nested_cv: bool = True,
    reg_lambda: float = 0.01,
) -> TuningOutcome:
    """Sweep ``(bm25_k1, bm25_b, bm25_title_boost, bm25_query_stem_weight)`` on a corpus."""
    base_cfg = load_config()
    default_params: dict[str, Any] = {
        "bm25_k1": base_cfg.vector_store.bm25_k1,
        "bm25_b": base_cfg.vector_store.bm25_b,
        "bm25_title_boost": base_cfg.vector_store.bm25_title_boost,
        "bm25_query_stem_weight": base_cfg.vector_store.bm25_query_stem_weight,
    }
    raw_combos = [default_params] + [
        {
            "bm25_k1": k1,
            "bm25_b": b,
            "bm25_title_boost": tb,
            "bm25_query_stem_weight": sw,
        }
        for k1, b, tb, sw in itertools.product(
            [1.2, 1.5, 1.8],
            [0.65, 0.75],
            [1.0, 1.5, 2.0],
            [0.45, 0.55],
        )
    ]

    combos: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for params in raw_combos:
        key = (
            params["bm25_k1"],
            params["bm25_b"],
            params["bm25_title_boost"],
            params["bm25_query_stem_weight"],
        )
        if key not in seen:
            seen.add(key)
            combos.append(params)

    per_combo_hits: list[dict[str, tuple[list[RetrievalResult], SearchTrace]]] = []
    for params in combos:
        with tempfile.TemporaryDirectory(prefix="rag_tune_bm25_") as tmp:
            cfg = _build_temp_config(
                Path(tmp), corpus_dir, extra_overrides={"vector_store": params}
            )
            pipeline = EnterpriseRAGPipeline(cfg, enable_llm_components=True)
            try:
                pipeline.ingest(raw_dir=corpus_dir, reset=True, skip_vision=True, skip_graph=True)
                combo_map: dict[str, tuple[list[RetrievalResult], SearchTrace]] = {}
                for gq in queries:
                    hits, tr = pipeline.retrieve(
                        gq.query, filters=gq.filters, mode="sparse", top_k=20
                    )
                    combo_map[gq.query_id] = (hits, tr)
                per_combo_hits.append(combo_map)
            finally:
                pipeline.close()

    def _eval_subset(subset: list[GoldenQuery], c_idx: int) -> _SplitEval:
        cmap = per_combo_hits[c_idx]
        rl = [[h.doc_id for h in cmap[gq.query_id][0]] for gq in subset]
        hl = [cmap[gq.query_id][0] for gq in subset]
        tl = [cmap[gq.query_id][1] for gq in subset]
        rep, _ = compute_eval_report(
            mode="sparse",
            queries=subset,
            ranked_lists=rl,
            traces=tl,
            ranked_results=hl,
        )
        pr5 = rep.passage_recall_at_k.get("PR@5")
        obj = _objective_score(rep.ndcg_at_10, pr5, rep.context_precision_at_5)
        pq = [
            _objective_score(m.ndcg_at_10, m.passage_recall_at_5, m.context_precision_at_5)
            for m in rep.per_query_metrics
            if not m.unanswerable
        ]
        return _SplitEval(
            objective=obj,
            ndcg10=rep.ndcg_at_10,
            pr5=(pr5 if pr5 is not None else rep.ndcg_at_10),
            ctx_p5=rep.context_precision_at_5,
            unans_rej=None,
            cutoff_loss=0.0,
            per_query_scores=pq,
        )

    return _run_cv_or_holdout(
        queries,
        combos,
        _eval_subset,
        param_scales={"bm25_k1": 1.5},
        n_splits=n_splits,
        nested_cv=nested_cv,
        val_ratio=val_ratio,
        reg_lambda=reg_lambda,
        seed=seed,
    )


def tune_calibrate(
    corpus_dir: Path,
    queries: list[GoldenQuery],
    *,
    n_splits: int = 5,
    seed: int = 42,
    out_calibration: Path | None = None,
) -> dict[str, Any]:
    """Fit out-of-fold Platt calibrators via stratified K-fold CV and optional final artifact."""
    with tempfile.TemporaryDirectory(prefix="rag_tune_calibrate_") as tmp:
        cfg = _build_temp_config(
            Path(tmp),
            corpus_dir,
            extra_overrides={
                "reranker": {
                    "provider": "lexical",
                    "calibration_path": None,
                    "abstention_score_floor": 0.0,
                    "min_relevance_score": 0.0,
                    "score_drop_ratio": 0.0,
                }
            },
        )
        provider = cfg.reranker.provider
        pipeline = EnterpriseRAGPipeline(cfg, enable_llm_components=True)
        try:
            pipeline.ingest(raw_dir=corpus_dir, reset=True, skip_vision=True)
            eval_top_k = max(cfg.evaluation.recall_ks)
            serving_top_k = cfg.reranker.final_top_k
            per_query_hits: dict[str, list[tuple[float, int]]] = {}
            for gq in queries:
                hits, _trace = pipeline.retrieve(
                    gq.query,
                    filters=gq.filters,
                    mode="hybrid_graph_rerank",
                    apply_rerank=True,
                    top_k=eval_top_k,
                    record_stage_traces=True,
                )
                expected_docs = set(gq.expected_doc_ids)
                scored_pairs: list[tuple[float, int]] = []
                for h in hits[:serving_top_k]:
                    raw_s = h.stage_scores.get("rerank_calibrated_score")
                    if raw_s is None:
                        continue
                    if gq.unanswerable:
                        label = 0
                    elif gq.expected_passages:
                        label = 1 if any(passage_matches(h, t) for t in gq.expected_passages) else 0
                    else:
                        label = 1 if h.doc_id in expected_docs else 0
                    scored_pairs.append((float(raw_s), label))
                per_query_hits[gq.query_id] = scored_pairs
        finally:
            pipeline.close()

    splits = (
        iterative_stratified_kfold(queries, n_splits=n_splits, seed=seed)
        if len(queries) >= 2
        else [(list(queries), list(queries))]
    )

    oof_raw_scores: list[float] = []
    oof_cal_scores: list[float] = []
    oof_labels: list[int] = []
    oof_cal_top1: list[float] = []
    oof_is_answerable: list[bool] = []
    fold_calibrators: list[dict[str, Any]] = []

    for tr_q, va_q in splits:
        tr_scores = [s for q in tr_q for s, _ in per_query_hits[q.query_id]]
        tr_labels = [y for q in tr_q for _, y in per_query_hits[q.query_id]]
        fold_cal = fit_platt_calibrator(tr_scores, tr_labels, provider=provider)
        fold_calibrators.append(fold_cal.model_dump(mode="json"))

        for q in va_q:
            q_pairs = per_query_hits[q.query_id]
            q_raw = [s for s, _ in q_pairs]
            q_lbl = [y for _, y in q_pairs]
            q_cal = fold_cal.predict_many(q_raw)
            oof_raw_scores.extend(q_raw)
            oof_cal_scores.extend(q_cal)
            oof_labels.extend(q_lbl)
            oof_cal_top1.append(max(q_cal) if q_cal else 0.0)
            oof_is_answerable.append(not q.unanswerable)

    clipped_raw = [max(0.0, min(1.0, s)) for s in oof_raw_scores]
    ece_before = round(compute_ece(clipped_raw, oof_labels), 4)
    brier_before = round(compute_brier_score(clipped_raw, oof_labels), 4)
    oof_metrics = compute_calibration_metrics(
        hit_scores=oof_cal_scores,
        hit_labels=oof_labels,
        top1_scores=oof_cal_top1,
        is_answerable=oof_is_answerable,
    )

    all_scores = [s for q in queries for s, _ in per_query_hits[q.query_id]]
    all_labels = [y for q in queries for _, y in per_query_hits[q.query_id]]
    final_cal = fit_platt_calibrator(all_scores, all_labels, provider=provider)
    if out_calibration is not None:
        final_cal.save(out_calibration)

    return {
        "provider": provider,
        "n_queries": len(queries),
        "n_splits": len(splits),
        "n_scored_hits": len(oof_labels),
        "ece_before": ece_before,
        "ece_after": round(oof_metrics.ece, 4) if oof_metrics is not None else 0.0,
        "brier_before": brier_before,
        "brier_after": round(oof_metrics.brier_score, 4) if oof_metrics is not None else 0.0,
        "hit_auroc": (
            round(oof_metrics.hit_auroc, 4)
            if (oof_metrics is not None and oof_metrics.hit_auroc is not None)
            else None
        ),
        "hit_pr_auc": (
            round(oof_metrics.hit_pr_auc, 4)
            if (oof_metrics is not None and oof_metrics.hit_pr_auc is not None)
            else None
        ),
        "answerability_auroc": (
            round(oof_metrics.answerability_auroc, 4)
            if (oof_metrics is not None and oof_metrics.answerability_auroc is not None)
            else None
        ),
        "optimal_abstention_threshold": (
            round(oof_metrics.optimal_abstention_threshold, 4)
            if (oof_metrics is not None and oof_metrics.optimal_abstention_threshold is not None)
            else None
        ),
        "calibrator": final_cal.model_dump(mode="json"),
        "fold_calibrators": fold_calibrators,
        "out_calibration": str(out_calibration) if out_calibration is not None else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline retrieval hyperparameter tuning harness.")
    parser.add_argument(
        "--stage",
        choices=["fusion", "cutoff", "bm25", "calibrate"],
        default="fusion",
    )
    parser.add_argument(
        "--corpus-dir", type=Path, default=PROJECT_ROOT / "data" / "eval" / "ci_corpus"
    )
    parser.add_argument(
        "--golden", type=Path, default=PROJECT_ROOT / "data" / "eval" / "ci_golden.jsonl"
    )
    parser.add_argument("--val-ratio", type=float, default=0.35)
    parser.add_argument("--folds", type=int, default=5, help="Multi-label stratified CV folds")
    parser.add_argument(
        "--no-nested-cv",
        action="store_true",
        help="Disable nested CV and fall back to a single stratified train/val split",
    )
    parser.add_argument(
        "--reg-lambda",
        type=float,
        default=0.01,
        help="L1 regularization penalty toward config defaults",
    )
    parser.add_argument(
        "--out-calibration",
        type=Path,
        default=None,
        help="Optional JSON path to save fitted PlattCalibrator (--stage calibrate)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--log-level", default="ERROR")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.ERROR))
    queries = load_golden_dataset(args.golden)

    if args.stage == "calibrate":
        cal_res = tune_calibrate(
            args.corpus_dir,
            queries,
            n_splits=args.folds,
            seed=args.seed,
            out_calibration=args.out_calibration,
        )
        print(
            f"=== Reranker Calibration Stage ({cal_res['provider']}, "
            f"folds={cal_res['n_splits']}, hits={cal_res['n_scored_hits']}) ==="
        )
        print(
            f"OOF ECE:   {cal_res['ece_before']:.4f} -> {cal_res['ece_after']:.4f}\n"
            f"OOF Brier: {cal_res['brier_before']:.4f} -> {cal_res['brier_after']:.4f}\n"
            f"OOF Hit AUROC={cal_res['hit_auroc']} | Ans AUROC={cal_res['answerability_auroc']} "
            f"| Optimal tau={cal_res['optimal_abstention_threshold']}"
        )
        cal_obj = cal_res["calibrator"]
        print(
            f"Final PlattCalibrator: scale={cal_obj['scale']:.4f}, "
            f"bias={cal_obj['bias']:.4f}, fitted_on_n={cal_obj['fitted_on_n']}"
        )
        if args.out_calibration is not None:
            print(f"Saved PlattCalibrator to {args.out_calibration}")
        if args.json_out:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(cal_res, indent=2) + "\n", encoding="utf-8")
        return 0

    use_nested = not args.no_nested_cv
    if args.stage == "fusion":
        outcome = tune_fusion(
            args.corpus_dir,
            queries,
            seed=args.seed,
            val_ratio=args.val_ratio,
            n_splits=args.folds,
            nested_cv=use_nested,
            reg_lambda=args.reg_lambda,
        )
    elif args.stage == "cutoff":
        outcome = tune_cutoff(
            args.corpus_dir,
            queries,
            seed=args.seed,
            val_ratio=args.val_ratio,
            n_splits=args.folds,
            nested_cv=use_nested,
            reg_lambda=args.reg_lambda,
        )
    else:
        outcome = tune_bm25(
            args.corpus_dir,
            queries,
            seed=args.seed,
            val_ratio=args.val_ratio,
            n_splits=args.folds,
            nested_cv=use_nested,
            reg_lambda=args.reg_lambda,
        )

    ranked, default_trial = outcome
    best = ranked[0]
    cv_summary = outcome.nested_cv
    ci = (
        cv_summary.bootstrap_ci
        if cv_summary is not None
        else paired_bootstrap_ci(
            best.val_per_query_ndcg, default_trial.val_per_query_ndcg, n_boot=500, seed=args.seed
        )
    )

    mode_label = f"nested {args.folds}-fold CV" if cv_summary is not None else "single split"
    print(f"=== Retrieval Tuning Stage: {args.stage} ({mode_label}, n_trials={len(ranked)}) ===")
    print(
        f"Default: train={default_trial.train_objective:.4f} | val={default_trial.val_objective:.4f} "
        f"| NDCG@10={default_trial.val_ndcg10:.4f} | PR@5={default_trial.val_pr5:.4f} "
        f"| CtxP@5={default_trial.val_ctx_p5:.4f} | params={default_trial.params}"
    )
    print("\nTop Regularized Candidates:")
    for idx, t in enumerate(ranked[: args.top_n], start=1):
        unans_s = f" | UnansRej={t.val_unans_rej:.3f}" if t.val_unans_rej is not None else ""
        print(
            f"{idx}. train={t.train_objective:.4f} | val={t.val_objective:.4f} "
            f"| NDCG@10={t.val_ndcg10:.4f} | PR@5={t.val_pr5:.4f} | CtxP@5={t.val_ctx_p5:.4f}"
            f"{unans_s} | loss={t.val_cutoff_loss:.3f} | {t.params}"
        )

    if cv_summary is not None:
        print(
            f"\nUnbiased OOF Nested-CV vs Default: oof_best={cv_summary.oof_best_mean:.4f} "
            f"vs oof_default={cv_summary.oof_default_mean:.4f} | delta={ci.mean_delta:+.4f} "
            f"[{ci.ci_low:+.4f}, {ci.ci_high:+.4f}], p={ci.p_value:.4f}, "
            f"significant={ci.significant}, mde_80={ci.mde_80}, underpowered={ci.underpowered}"
        )
    else:
        print(
            f"\nBest vs Default (val paired bootstrap 95% CI): delta={ci.mean_delta:+.4f} "
            f"[{ci.ci_low:+.4f}, {ci.ci_high:+.4f}], significant={ci.significant}, "
            f"mde_80={ci.mde_80}, underpowered={ci.underpowered}"
        )

    if args.json_out:
        payload: dict[str, Any] = {
            "stage": args.stage,
            "default": default_trial.params,
            "best": best.params,
            "val_bootstrap_ci": ci.model_dump(mode="json"),
            "top_trials": [
                {
                    "params": t.params,
                    "train_objective": t.train_objective,
                    "val_objective": t.val_objective,
                    "val_ndcg10": t.val_ndcg10,
                    "val_pr5": t.val_pr5,
                    "val_ctx_p5": t.val_ctx_p5,
                    "val_unans_rej": t.val_unans_rej,
                    "val_cutoff_loss": t.val_cutoff_loss,
                }
                for t in ranked[: args.top_n]
            ],
        }
        if cv_summary is not None:
            payload["nested_cv"] = {
                "oof_best_mean": cv_summary.oof_best_mean,
                "oof_default_mean": cv_summary.oof_default_mean,
                "bootstrap_ci": cv_summary.bootstrap_ci.model_dump(mode="json"),
                "selected_params_per_fold": cv_summary.selected_params_per_fold,
            }
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
