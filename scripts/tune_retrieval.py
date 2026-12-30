"""Offline retrieval hyperparameter & calibration tuning harness with train/val splits.

Supports three stages:
- ``fusion``: caches coarse dense/sparse/graph hits once and sweeps ``(rrf_k, dense_weight,
  sparse_weight, graph_rrf_weight, fusion_mode)`` in milliseconds.
- ``cutoff``: sweeps ``(min_relevance_score, score_drop_ratio, min_keep_top_k)`` over cached
  reranked hits, maximizing context precision & unanswerable rejection subject to recall loss cap.
- ``bm25``: sweeps ``(bm25_k1, bm25_b, bm25_title_boost, bm25_query_stem_weight)`` on a corpus.

All stages evaluate on a deterministic stratified train/val split and report paired bootstrap
95% CIs vs. current ``config/config.yaml`` defaults on the held-out validation fold.
"""

from __future__ import annotations

import argparse
import itertools
import json
import logging
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.config import PROJECT_ROOT, AppConfig, load_config
from src.evaluation.metrics import (
    compute_eval_report,
    load_golden_dataset,
    paired_bootstrap_ci,
)
from src.pipeline import EnterpriseRAGPipeline
from src.retrieval.hybrid_search import FusionMode, fuse_three_way
from src.schemas import GoldenQuery, RetrievalResult, SearchTrace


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
) -> tuple[list[TuningTrial], TuningTrial]:
    """Cache coarse dense/sparse/graph channels once and sweep 3-way fusion knobs."""
    train_q, val_q = stratified_train_val_split(queries, val_ratio=val_ratio, seed=seed)
    all_q = train_q + [q for q in val_q if q.query_id not in {t.query_id for t in train_q}]

    with tempfile.TemporaryDirectory(prefix="rag_tune_fusion_") as tmp:
        cfg = _build_temp_config(Path(tmp), corpus_dir)
        pipeline = EnterpriseRAGPipeline(cfg, enable_llm_components=True)
        try:
            pipeline.ingest(raw_dir=corpus_dir, reset=True, skip_vision=True)
            cached: dict[
                str, tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]
            ] = {}
            for gq in all_q:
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

            def _eval_split(
                subset: list[GoldenQuery],
                params: dict[str, Any],
            ) -> tuple[float, float, float, float, list[float]]:
                ranked_lists: list[list[str]] = []
                res_lists: list[list[RetrievalResult]] = []
                traces: list[SearchTrace] = []
                for gq in subset:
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
                        gq.query, fused, top_k=20, apply_rerank=True
                    )
                    ranked_lists.append([h.doc_id for h in hits])
                    res_lists.append(hits)
                    traces.append(SearchTrace(raw_query=gq.query, rerank_applied=True))
                rep, _ = compute_eval_report(
                    mode="tune",
                    queries=subset,
                    ranked_lists=ranked_lists,
                    traces=traces,
                    ranked_results=res_lists,
                )
                pr5 = rep.passage_recall_at_k.get("PR@5")
                obj = _objective_score(rep.ndcg_at_10, pr5, rep.context_precision_at_5)
                pq = [m.ndcg_at_10 for m in rep.per_query_metrics if not m.unanswerable]
                return (
                    obj,
                    rep.ndcg_at_10,
                    (pr5 if pr5 is not None else rep.ndcg_at_10),
                    rep.context_precision_at_5,
                    pq,
                )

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

            trials: list[TuningTrial] = []
            seen_keys: set[tuple[Any, ...]] = set()
            param_combos = [default_params] + [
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
            for params in param_combos:
                key = (
                    params["fusion_mode"],
                    params["rrf_k"],
                    params["dense_weight"],
                    params["sparse_weight"],
                    params["graph_weight"],
                )
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                tr_obj, *_ = _eval_split(train_q, params)
                va_obj, va_ndcg, va_pr5, va_ctx, va_pq = _eval_split(val_q, params)
                trials.append(
                    TuningTrial(
                        params=params,
                        train_objective=tr_obj,
                        val_objective=va_obj,
                        val_ndcg10=va_ndcg,
                        val_pr5=va_pr5,
                        val_ctx_p5=va_ctx,
                        val_unans_rej=None,
                        val_cutoff_loss=0.0,
                        val_per_query_ndcg=va_pq,
                    )
                )
        finally:
            pipeline.close()

    default_trial = trials[0]
    ranked = sorted(trials, key=lambda t: (t.train_objective, t.val_objective), reverse=True)
    return ranked, default_trial


def tune_cutoff(
    corpus_dir: Path,
    queries: list[GoldenQuery],
    *,
    seed: int = 42,
    val_ratio: float = 0.35,
    max_recall_loss: float = 0.05,
) -> tuple[list[TuningTrial], TuningTrial]:
    """Sweep ``(min_relevance_score, score_drop_ratio, min_keep_top_k)`` over cached hits."""
    train_q, val_q = stratified_train_val_split(queries, val_ratio=val_ratio, seed=seed)
    all_q = train_q + [q for q in val_q if q.query_id not in {t.query_id for t in train_q}]

    with tempfile.TemporaryDirectory(prefix="rag_tune_cutoff_") as tmp:
        cfg = _build_temp_config(Path(tmp), corpus_dir)
        pipeline = EnterpriseRAGPipeline(cfg, enable_llm_components=True)
        try:
            pipeline.ingest(raw_dir=corpus_dir, reset=True, skip_vision=True)
            cached: dict[str, tuple[list[RetrievalResult], SearchTrace]] = {}
            for gq in all_q:
                hits, trace = pipeline.retrieve(
                    gq.query,
                    filters=gq.filters,
                    mode="hybrid_graph_rerank",
                    apply_rerank=True,
                    top_k=20,
                    record_stage_traces=True,
                )
                cached[gq.query_id] = (hits, trace)

            def _eval_split(
                subset: list[GoldenQuery],
                params: dict[str, Any],
            ) -> tuple[float, float, float, float, float | None, float, list[float]]:
                ranked_lists: list[list[str]] = []
                res_lists: list[list[RetrievalResult]] = []
                serv_lists: list[list[RetrievalResult]] = []
                traces: list[SearchTrace] = []
                for gq in subset:
                    hits, tr = cached[gq.query_id]
                    serv = pipeline.reranker.apply_serving_cutoff(
                        hits,
                        top_k=cfg.reranker.final_top_k,
                        min_relevance_score=float(params["min_relevance_score"]),
                        score_drop_ratio=float(params["score_drop_ratio"]),
                        min_keep_top_k=int(params["min_keep_top_k"]),
                    )
                    ranked_lists.append([h.doc_id for h in hits])
                    res_lists.append(hits)
                    serv_lists.append(serv)
                    traces.append(tr)
                rep, _ = compute_eval_report(
                    mode="tune_cutoff",
                    queries=subset,
                    ranked_lists=ranked_lists,
                    traces=traces,
                    ranked_results=res_lists,
                    serving_results=serv_lists,
                    serving_top_k=cfg.reranker.final_top_k,
                    min_relevance_score=float(params["min_relevance_score"]),
                )
                cs = rep.cutoff_summary
                loss = cs.cutoff_doc_recall_loss if cs is not None else 0.0
                unans = cs.unanswerable_rejection_rate if cs is not None else None
                pr5 = rep.passage_recall_at_k.get("PR@5")
                obj = _objective_score(rep.ndcg_at_10, pr5, rep.context_precision_at_5, unans)
                if loss > max_recall_loss:
                    obj = round(obj - (loss - max_recall_loss), 4)
                pq = [m.context_precision_at_5 for m in rep.per_query_metrics if not m.unanswerable]
                return (
                    obj,
                    rep.ndcg_at_10,
                    (pr5 if pr5 is not None else rep.ndcg_at_10),
                    rep.context_precision_at_5,
                    unans,
                    loss,
                    pq,
                )

            default_params: dict[str, Any] = {
                "min_relevance_score": cfg.reranker.min_relevance_score,
                "score_drop_ratio": cfg.reranker.score_drop_ratio,
                "min_keep_top_k": cfg.reranker.min_keep_top_k,
            }
            combos = [default_params] + [
                {
                    "min_relevance_score": floor,
                    "score_drop_ratio": drop,
                    "min_keep_top_k": keep,
                }
                for floor, drop, keep in itertools.product(
                    [0.0, 0.15, 0.25, 0.35, 0.45],
                    [0.0, 0.45, 0.65, 0.80],
                    [0, 1],
                )
            ]
            trials: list[TuningTrial] = []
            seen: set[tuple[Any, ...]] = set()
            for params in combos:
                key = (
                    params["min_relevance_score"],
                    params["score_drop_ratio"],
                    params["min_keep_top_k"],
                )
                if key in seen:
                    continue
                seen.add(key)
                tr_obj, *_ = _eval_split(train_q, params)
                va_obj, va_ndcg, va_pr5, va_ctx, va_unans, va_loss, va_pq = _eval_split(
                    val_q, params
                )
                trials.append(
                    TuningTrial(
                        params=params,
                        train_objective=tr_obj,
                        val_objective=va_obj,
                        val_ndcg10=va_ndcg,
                        val_pr5=va_pr5,
                        val_ctx_p5=va_ctx,
                        val_unans_rej=va_unans,
                        val_cutoff_loss=va_loss,
                        val_per_query_ndcg=va_pq,
                    )
                )
        finally:
            pipeline.close()

    default_trial = trials[0]
    ranked = sorted(trials, key=lambda t: (t.train_objective, t.val_objective), reverse=True)
    return ranked, default_trial


def tune_bm25(
    corpus_dir: Path,
    queries: list[GoldenQuery],
    *,
    seed: int = 42,
    val_ratio: float = 0.35,
) -> tuple[list[TuningTrial], TuningTrial]:
    """Sweep ``(bm25_k1, bm25_b, bm25_title_boost, bm25_query_stem_weight)`` on a corpus."""
    train_q, val_q = stratified_train_val_split(queries, val_ratio=val_ratio, seed=seed)
    base_cfg = load_config()
    default_params: dict[str, Any] = {
        "bm25_k1": base_cfg.vector_store.bm25_k1,
        "bm25_b": base_cfg.vector_store.bm25_b,
        "bm25_title_boost": base_cfg.vector_store.bm25_title_boost,
        "bm25_query_stem_weight": base_cfg.vector_store.bm25_query_stem_weight,
    }
    combos = [default_params] + [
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

    trials: list[TuningTrial] = []
    seen: set[tuple[Any, ...]] = set()
    for params in combos:
        key = (
            params["bm25_k1"],
            params["bm25_b"],
            params["bm25_title_boost"],
            params["bm25_query_stem_weight"],
        )
        if key in seen:
            continue
        seen.add(key)
        with tempfile.TemporaryDirectory(prefix="rag_tune_bm25_") as tmp:
            cfg = _build_temp_config(
                Path(tmp), corpus_dir, extra_overrides={"vector_store": params}
            )
            pipeline = EnterpriseRAGPipeline(cfg, enable_llm_components=True)
            try:
                pipeline.ingest(raw_dir=corpus_dir, reset=True, skip_vision=True, skip_graph=True)

                def _run_sub(
                    subset: list[GoldenQuery],
                    *,
                    active_pipeline: EnterpriseRAGPipeline = pipeline,
                ) -> tuple[float, float, float, float, list[float]]:
                    rl: list[list[str]] = []
                    hl: list[list[RetrievalResult]] = []
                    tl: list[SearchTrace] = []
                    for gq in subset:
                        hits, tr = active_pipeline.retrieve(
                            gq.query, filters=gq.filters, mode="sparse", top_k=20
                        )
                        rl.append([h.doc_id for h in hits])
                        hl.append(hits)
                        tl.append(tr)
                    rep, _ = compute_eval_report(
                        mode="sparse",
                        queries=subset,
                        ranked_lists=rl,
                        traces=tl,
                        ranked_results=hl,
                    )
                    pr5 = rep.passage_recall_at_k.get("PR@5")
                    obj = _objective_score(rep.ndcg_at_10, pr5, rep.context_precision_at_5)
                    pq = [m.ndcg_at_10 for m in rep.per_query_metrics if not m.unanswerable]
                    return (
                        obj,
                        rep.ndcg_at_10,
                        (pr5 if pr5 is not None else rep.ndcg_at_10),
                        rep.context_precision_at_5,
                        pq,
                    )

                tr_obj, *_ = _run_sub(train_q)
                va_obj, va_ndcg, va_pr5, va_ctx, va_pq = _run_sub(val_q)
                trials.append(
                    TuningTrial(
                        params=params,
                        train_objective=tr_obj,
                        val_objective=va_obj,
                        val_ndcg10=va_ndcg,
                        val_pr5=va_pr5,
                        val_ctx_p5=va_ctx,
                        val_unans_rej=None,
                        val_cutoff_loss=0.0,
                        val_per_query_ndcg=va_pq,
                    )
                )
            finally:
                pipeline.close()

    default_trial = trials[0]
    ranked = sorted(trials, key=lambda t: (t.train_objective, t.val_objective), reverse=True)
    return ranked, default_trial


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline retrieval hyperparameter tuning harness.")
    parser.add_argument("--stage", choices=["fusion", "cutoff", "bm25"], default="fusion")
    parser.add_argument(
        "--corpus-dir", type=Path, default=PROJECT_ROOT / "data" / "eval" / "ci_corpus"
    )
    parser.add_argument(
        "--golden", type=Path, default=PROJECT_ROOT / "data" / "eval" / "ci_golden.jsonl"
    )
    parser.add_argument("--val-ratio", type=float, default=0.35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--log-level", default="ERROR")
    args = parser.parse_args(argv)

    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.ERROR))
    queries = load_golden_dataset(args.golden)

    if args.stage == "fusion":
        ranked, default_trial = tune_fusion(
            args.corpus_dir, queries, seed=args.seed, val_ratio=args.val_ratio
        )
    elif args.stage == "cutoff":
        ranked, default_trial = tune_cutoff(
            args.corpus_dir, queries, seed=args.seed, val_ratio=args.val_ratio
        )
    else:
        ranked, default_trial = tune_bm25(
            args.corpus_dir, queries, seed=args.seed, val_ratio=args.val_ratio
        )

    best = ranked[0]
    ci = paired_bootstrap_ci(
        best.val_per_query_ndcg, default_trial.val_per_query_ndcg, n_boot=500, seed=args.seed
    )

    print(f"=== Retrieval Tuning Stage: {args.stage} (n_trials={len(ranked)}) ===")
    print(
        f"Default: train={default_trial.train_objective:.4f} | val={default_trial.val_objective:.4f} "
        f"| NDCG@10={default_trial.val_ndcg10:.4f} | PR@5={default_trial.val_pr5:.4f} "
        f"| CtxP@5={default_trial.val_ctx_p5:.4f} | params={default_trial.params}"
    )
    print("\nTop Pareto Candidates (ranked by train objective, validated on held-out fold):")
    for idx, t in enumerate(ranked[: args.top_n], start=1):
        unans_s = f" | UnansRej={t.val_unans_rej:.3f}" if t.val_unans_rej is not None else ""
        print(
            f"{idx}. train={t.train_objective:.4f} | val={t.val_objective:.4f} "
            f"| NDCG@10={t.val_ndcg10:.4f} | PR@5={t.val_pr5:.4f} | CtxP@5={t.val_ctx_p5:.4f}"
            f"{unans_s} | loss={t.val_cutoff_loss:.3f} | {t.params}"
        )
    print(
        f"\nBest vs Default (val paired bootstrap 95% CI): delta={ci.mean_delta:+.4f} "
        f"[{ci.ci_low:+.4f}, {ci.ci_high:+.4f}], significant={ci.significant}"
    )

    if args.json_out:
        payload = {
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
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
