"""Exact retrieval evaluation metrics, passage checks, stage attribution & bootstrap CIs."""

from __future__ import annotations

import json
import math
import random
import statistics
from collections.abc import Sequence
from pathlib import Path

from src.retrieval.calibration import compute_calibration_metrics
from src.schemas import (
    BadCaseRecord,
    BootstrapCI,
    ChannelDiagnostics,
    CutoffEvalSummary,
    EvalReport,
    ExpectedPassage,
    GoldenQuery,
    QueryEvalMetrics,
    RetrievalResult,
    SearchTrace,
    SliceMetrics,
)


def _dedupe_doc_order(doc_ids: list[str]) -> list[str]:
    """Preserve first occurrence order of unique ``doc_id``s for doc-level ranking metrics."""
    return list(dict.fromkeys(doc_ids))


def recall_at_k(ranked_doc_ids: list[str], expected_doc_ids: set[str], k: int) -> float:
    if not expected_doc_ids:
        return 0.0
    top_k = set(_dedupe_doc_order(ranked_doc_ids)[:k])
    return len(top_k & expected_doc_ids) / len(expected_doc_ids)


def hit_rate_at_k(ranked_doc_ids: list[str], expected_doc_ids: set[str], k: int) -> float:
    if not expected_doc_ids:
        return 0.0
    top_k = set(_dedupe_doc_order(ranked_doc_ids)[:k])
    return 1.0 if (top_k & expected_doc_ids) else 0.0


def reciprocal_rank(ranked_doc_ids: list[str], expected_doc_ids: set[str]) -> float:
    for rank, did in enumerate(_dedupe_doc_order(ranked_doc_ids), start=1):
        if did in expected_doc_ids:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(
    ranked_doc_ids: list[str],
    expected_doc_ids: set[str],
    relevance_grades: dict[str, int] | None = None,
    k: int = 10,
) -> float:
    """Compute NDCG@K supporting graded relevance (defaults to binary grade=1)."""
    if not expected_doc_ids:
        return 0.0
    grades = relevance_grades or dict.fromkeys(expected_doc_ids, 1)
    top_k = _dedupe_doc_order(ranked_doc_ids)[:k]

    dcg = 0.0
    for idx, did in enumerate(top_k, start=1):
        rel = grades.get(did, 1 if did in expected_doc_ids else 0)
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(idx + 1.0)

    ideal_rels = sorted(
        (grades.get(did, 1) for did in expected_doc_ids),
        reverse=True,
    )[:k]
    idcg = sum(
        (2.0**rel - 1.0) / math.log2(idx + 1.0)
        for idx, rel in enumerate(ideal_rels, start=1)
        if rel > 0
    )
    return (dcg / idcg) if idcg > 0.0 else 0.0


def passage_matches(hit: RetrievalResult, target: ExpectedPassage) -> bool:
    """Return True iff ``hit`` satisfies every non-null location and text constraint."""
    if hit.doc_id != target.doc_id:
        return False
    extra = hit.metadata.extra if isinstance(hit.metadata.extra, dict) else {}
    if target.section is not None:
        sec = (hit.metadata.section or "").strip().lower()
        if not sec or target.section.strip().lower() not in sec:
            return False
    if target.sheet_name is not None:
        want_sheet = target.sheet_name.strip().lower()
        sheets = [
            s.strip().lower()
            for s in ([hit.metadata.sheet_name] if hit.metadata.sheet_name else [])
            + [str(v) for v in (extra.get("sheets") or [])]
            if s and s.strip()
        ]
        if not any(want_sheet in sh for sh in sheets):
            return False
    if target.page_num is not None:
        pages = {hit.metadata.page_num} if hit.metadata.page_num is not None else set()
        pages.update(int(v) for v in (extra.get("pages") or []) if isinstance(v, int))
        if target.page_num not in pages:
            return False
    if target.slide_num is not None:
        slides = {hit.metadata.slide_num} if hit.metadata.slide_num is not None else set()
        slides.update(int(v) for v in (extra.get("slides") or []) if isinstance(v, int))
        if target.slide_num not in slides:
            return False
    if target.must_contain:
        haystack = f"{hit.child_text}\n{hit.parent_text}".lower()
        for sub in target.must_contain:
            if sub and sub.lower() not in haystack:
                return False
    return True


def passage_hit_rate_at_k(
    ranked_results: list[RetrievalResult],
    expected_passages: list[ExpectedPassage],
    k: int,
) -> float:
    """Return 1.0 if at least one hit in ``ranked_results[:k]`` matches any expected passage."""
    if not expected_passages or k <= 0:
        return 0.0
    for hit in ranked_results[:k]:
        if any(passage_matches(hit, target) for target in expected_passages):
            return 1.0
    return 0.0


def passage_recall_at_k(
    ranked_results: list[RetrievalResult],
    expected_passages: list[ExpectedPassage],
    k: int,
) -> float:
    """Return fraction of ``expected_passages`` matched by at least one hit in ``ranked_results[:k]``."""
    if not expected_passages or k <= 0:
        return 0.0
    top_k = ranked_results[:k]
    matched = sum(
        1 for target in expected_passages if any(passage_matches(hit, target) for hit in top_k)
    )
    return matched / len(expected_passages)


def passage_reciprocal_rank(
    ranked_results: list[RetrievalResult],
    expected_passages: list[ExpectedPassage],
) -> float:
    """Return 1/rank of the first passage hit matching any expected passage (no doc dedup)."""
    if not expected_passages:
        return 0.0
    for rank, hit in enumerate(ranked_results, start=1):
        if any(passage_matches(hit, target) for target in expected_passages):
            return 1.0 / rank
    return 0.0


def context_precision_at_k(
    ranked_results: list[RetrievalResult] | None,
    ranked_doc_ids: list[str],
    expected_doc_ids: set[str],
    expected_passages: list[ExpectedPassage] | None = None,
    k: int = 5,
) -> float:
    """Fraction of top-K returned chunks matching expected passages (or expected docs)."""
    if k <= 0:
        return 0.0
    if ranked_results is not None:
        top_k = ranked_results[:k]
        if not top_k:
            return 0.0
        if expected_passages:
            relevant = sum(
                1 for hit in top_k if any(passage_matches(hit, t) for t in expected_passages)
            )
        else:
            relevant = sum(1 for hit in top_k if hit.doc_id in expected_doc_ids)
        return relevant / len(top_k)

    top_docs = ranked_doc_ids[:k]
    if not top_docs:
        return 0.0
    relevant = sum(1 for did in top_docs if did in expected_doc_ids)
    return relevant / len(top_docs)


def _format_expected_passage(target: ExpectedPassage) -> str:
    parts = [target.doc_id]
    if target.sheet_name:
        parts.append(f"sheet={target.sheet_name}")
    elif target.slide_num is not None:
        parts.append(f"slide={target.slide_num}")
    elif target.page_num is not None:
        parts.append(f"page={target.page_num}")
    if target.section:
        parts.append(f"section={target.section}")
    if target.must_contain:
        parts.append(f"contains={target.must_contain[:2]}")
    return " | ".join(parts)


def attribute_passage_failure_stage(
    ranked_results: list[RetrievalResult],
    expected_passages: list[ExpectedPassage],
    trace: SearchTrace,
) -> str:
    """Attribute why expected passages missed top-5 even though the document was found."""
    in_tail = any(
        any(passage_matches(hit, target) for target in expected_passages)
        for hit in ranked_results[5:]
    )
    if in_tail:
        return "passage_reranker_demotion" if trace.rerank_applied else "coarse_passage_rank_drop"
    target_docs = {t.doc_id for t in expected_passages}
    if target_docs & set(trace.per_doc_cap_dropped_doc_ids):
        return "per_doc_cap_drop"
    return "doc_hit_wrong_chunk"


def compute_channel_diagnostics(
    queries: list[GoldenQuery],
    traces: list[SearchTrace],
) -> ChannelDiagnostics:
    """Compute oracle recall ceiling, per-channel unique hits, and fusion/reranker regret."""
    answerable = [
        (gq, tr)
        for gq, tr in zip(queries, traces, strict=True)
        if not gq.unanswerable and gq.expected_doc_ids
    ]
    if not answerable:
        return ChannelDiagnostics()

    n = len(answerable)
    oracle_hr5_sum = 0.0
    oracle_r5_sum = 0.0
    oracle_r100_sum = 0.0
    unique_top10 = {"dense_only": 0, "sparse_only": 0, "graph_only": 0}
    unique_coarse = {"dense_only": 0, "sparse_only": 0, "graph_only": 0}
    fusion_regret = 0
    pre_rerank_cap_regret = 0
    reranker_regret = 0
    per_doc_cap_regret = 0

    for gq, trace in answerable:
        expected = set(gq.expected_doc_ids)
        dense_pool = _dedupe_doc_order(trace.dense_doc_ids or trace.dense_top10)
        sparse_pool = _dedupe_doc_order(trace.sparse_doc_ids or trace.sparse_top10)
        graph_pool = _dedupe_doc_order(trace.graph_doc_ids or trace.graph_top10)
        rrf_pool = _dedupe_doc_order(trace.rrf_doc_ids or trace.rrf_top10)
        pre_rerank_pool = _dedupe_doc_order(trace.pre_rerank_doc_ids)
        rerank_pool = _dedupe_doc_order(trace.rerank_doc_ids or trace.rerank_top10)

        active_channels = sum(1 for pool in (dense_pool, sparse_pool, graph_pool) if pool)
        if active_channels > 0:
            union_top5 = set(dense_pool[:5]) | set(sparse_pool[:5]) | set(graph_pool[:5])
            union_coarse = set(dense_pool) | set(sparse_pool) | set(graph_pool)
        else:
            union_top5 = set(rrf_pool[:5])
            union_coarse = set(rrf_pool)

        if union_top5 & expected:
            oracle_hr5_sum += 1.0
        oracle_r5_sum += len(union_top5 & expected) / len(expected)
        oracle_r100_sum += len(union_coarse & expected) / len(expected)

        d10 = bool(set(dense_pool[:10]) & expected)
        s10 = bool(set(sparse_pool[:10]) & expected)
        g10 = bool(set(graph_pool[:10]) & expected)
        if d10 and not s10 and not g10:
            unique_top10["dense_only"] += 1
        elif s10 and not d10 and not g10:
            unique_top10["sparse_only"] += 1
        elif g10 and not d10 and not s10:
            unique_top10["graph_only"] += 1

        dc = bool(set(dense_pool) & expected)
        sc = bool(set(sparse_pool) & expected)
        gc = bool(set(graph_pool) & expected)
        if dc and not sc and not gc:
            unique_coarse["dense_only"] += 1
        elif sc and not dc and not gc:
            unique_coarse["sparse_only"] += 1
        elif gc and not dc and not sc:
            unique_coarse["graph_only"] += 1

        in_oracle = bool(union_coarse & expected)
        in_rrf = bool(set(rrf_pool) & expected)
        in_rrf5 = bool(set(rrf_pool[:5]) & expected)
        if active_channels >= 2 and in_oracle and not in_rrf5:
            fusion_regret += 1
        if trace.rerank_applied:
            in_pre = bool(set(pre_rerank_pool) & expected)
            in_rerank5 = bool(set(rerank_pool[:5]) & expected)
            if in_rrf and pre_rerank_pool and not in_pre:
                pre_rerank_cap_regret += 1
            elif in_pre and not in_rerank5:
                reranker_regret += 1
            if (expected & set(trace.per_doc_cap_dropped_doc_ids)) and not in_rerank5:
                per_doc_cap_regret += 1

    return ChannelDiagnostics(
        oracle_hr_at_5=round(oracle_hr5_sum / n, 4),
        oracle_recall_at_5=round(oracle_r5_sum / n, 4),
        oracle_recall_at_100=round(oracle_r100_sum / n, 4),
        unique_hits_top10=unique_top10,
        unique_hits_coarse=unique_coarse,
        fusion_regret_count=fusion_regret,
        pre_rerank_cap_regret_count=pre_rerank_cap_regret,
        reranker_regret_count=reranker_regret,
        per_doc_cap_regret_count=per_doc_cap_regret,
    )


def _best_rank(doc_ids: list[str], expected_doc_ids: set[str]) -> int | None:
    for rank, did in enumerate(_dedupe_doc_order(doc_ids), start=1):
        if did in expected_doc_ids:
            return rank
    return None


def compute_stage_ranks(trace: SearchTrace, expected_doc_ids: set[str]) -> dict[str, int | None]:
    """Return best 1-based deduplicated rank of any expected doc across each pipeline stage."""
    return {
        "dense": _best_rank(trace.dense_doc_ids or trace.dense_top10, expected_doc_ids),
        "sparse": _best_rank(trace.sparse_doc_ids or trace.sparse_top10, expected_doc_ids),
        "graph": _best_rank(trace.graph_doc_ids or trace.graph_top10, expected_doc_ids),
        "rrf": _best_rank(trace.rrf_doc_ids or trace.rrf_top10, expected_doc_ids),
        "pre_rerank": _best_rank(trace.pre_rerank_doc_ids, expected_doc_ids),
        "rerank": _best_rank(trace.rerank_doc_ids or trace.rerank_top10, expected_doc_ids),
    }


def attribute_failure_stage(trace: SearchTrace, expected_doc_ids: set[str]) -> str:
    """Pinpoint the first retrieval stage where relevant documents were lost using full windows."""
    dense_pool = _dedupe_doc_order(trace.dense_doc_ids or trace.dense_top10)
    sparse_pool = _dedupe_doc_order(trace.sparse_doc_ids or trace.sparse_top10)
    graph_pool = _dedupe_doc_order(trace.graph_doc_ids or trace.graph_top10)
    rrf_pool = _dedupe_doc_order(trace.rrf_doc_ids or trace.rrf_top10)
    pre_rerank_pool = _dedupe_doc_order(trace.pre_rerank_doc_ids)
    rerank_pool = _dedupe_doc_order(trace.rerank_doc_ids or trace.rerank_top10)

    in_dense = bool(set(dense_pool) & expected_doc_ids)
    in_sparse = bool(set(sparse_pool) & expected_doc_ids)
    in_graph = bool(set(graph_pool) & expected_doc_ids)
    in_rrf = bool(set(rrf_pool) & expected_doc_ids)
    in_rerank5 = bool(set(rerank_pool[:5]) & expected_doc_ids)

    active_channels = sum(1 for pool in (dense_pool, sparse_pool, graph_pool) if pool)

    # 1. Coarse retrieval stage (full dense/sparse/graph windows, or rrf_pool for native hybrid)
    if active_channels == 0:
        if not in_rrf:
            return "coarse_retrieval_miss"
    elif not (in_dense or in_sparse or in_graph):
        return "coarse_retrieval_miss"

    # 2. Fusion stage (when RRF / multi-channel pool exists)
    if rrf_pool and not in_rrf:
        return "rrf_fusion_drop"

    # 3. Pre-rerank shortlist cap & reranker stage
    if trace.rerank_applied:
        if pre_rerank_pool and not (set(pre_rerank_pool) & expected_doc_ids):
            return "pre_rerank_cap_drop"
        if not in_rerank5:
            return "reranker_demotion"
        return "unknown"

    # 4. Non-reranked full-window pipeline runs
    if trace.rrf_doc_ids or trace.graph_doc_ids:
        if not in_rerank5:
            if active_channels >= 2 or (active_channels == 0 and in_rrf):
                return "rrf_fusion_drop"
            return "coarse_retrieval_miss"
        return "unknown"

    # 5. Minimal hand-crafted traces (only *_top10 populated)
    if pre_rerank_pool and not (set(pre_rerank_pool) & expected_doc_ids):
        return "pre_rerank_cap_drop"
    if not in_rerank5:
        return "reranker_demotion"
    return "unknown"


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Compute linear-interpolated quantile ``q in [0, 1]`` over a non-empty sorted list."""
    n = len(sorted_vals)
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (pos - lo) * (sorted_vals[hi] - sorted_vals[lo])


def benjamini_hochberg_adjust(p_values: Sequence[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR-adjusted q-values preserving original order."""
    m = len(p_values)
    if m == 0:
        return []

    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda pair: pair[1])
    adj_sorted = [0.0] * m
    running_min = 1.0
    for pos in range(m - 1, -1, -1):
        rank = pos + 1
        raw = (indexed[pos][1] * m) / rank
        running_min = min(running_min, raw)
        adj_sorted[pos] = max(0.0, min(1.0, running_min))

    adjusted = [0.0] * m
    for pos, (orig_idx, _p) in enumerate(indexed):
        adjusted[orig_idx] = adj_sorted[pos]
    return adjusted


def estimate_min_detectable_effect(
    deltas: Sequence[float],
    *,
    alpha: float = 0.05,
    power: float = 0.80,
) -> float | None:
    """Estimate two-sided paired minimum detectable effect (MDE) at given alpha and power."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")
    if not (0.0 < power < 1.0):
        raise ValueError("power must be in (0, 1)")

    n = len(deltas)
    if n < 2:
        return None

    vals = [float(d) for d in deltas]
    mean_d = sum(vals) / n
    var_d = sum((d - mean_d) ** 2 for d in vals) / (n - 1)
    s_d = math.sqrt(max(0.0, var_d))
    if s_d <= 1e-12:
        return 0.0

    norm = statistics.NormalDist()
    z_alpha = norm.inv_cdf(1.0 - alpha / 2.0)
    z_power = norm.inv_cdf(power)
    return round((z_alpha + z_power) * s_d / math.sqrt(n), 4)


def paired_bootstrap_ci(
    current_scores: list[float],
    baseline_scores: list[float],
    *,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> BootstrapCI:
    """Compute deterministic paired bootstrap confidence interval over per-query score deltas."""
    if len(current_scores) != len(baseline_scores):
        raise ValueError(
            f"Paired bootstrap requires equal lengths (got {len(current_scores)} vs "
            f"{len(baseline_scores)})"
        )
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1)")

    n = len(current_scores)
    if n == 0:
        return BootstrapCI(
            mean_delta=0.0,
            ci_low=0.0,
            ci_high=0.0,
            p_value=1.0,
            n_queries=0,
            n_boot=n_boot,
            significant=False,
            mde_80=None,
            underpowered=True,
        )

    deltas = [float(c) - float(b) for c, b in zip(current_scores, baseline_scores, strict=True)]
    mean_delta = sum(deltas) / n
    mde_80 = estimate_min_detectable_effect(deltas, alpha=alpha, power=0.80)
    underpowered = n < 15

    if n == 1:
        rounded = round(mean_delta, 4)
        return BootstrapCI(
            mean_delta=rounded,
            ci_low=rounded,
            ci_high=rounded,
            p_value=1.0 if mean_delta == 0.0 else 0.0,
            n_queries=1,
            n_boot=n_boot,
            significant=False,
            mde_80=mde_80,
            underpowered=underpowered,
        )

    if all(d == deltas[0] for d in deltas):
        rounded = round(mean_delta, 4)
        is_zero = rounded == 0.0
        return BootstrapCI(
            mean_delta=rounded,
            ci_low=rounded,
            ci_high=rounded,
            p_value=1.0 if is_zero else 0.0,
            n_queries=n,
            n_boot=n_boot,
            significant=not is_zero,
            mde_80=mde_80,
            underpowered=underpowered,
        )

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_boot):
        sample_sum = 0.0
        for _ in range(n):
            sample_sum += deltas[rng.randrange(n)]
        boot_means.append(sample_sum / n)

    boot_means.sort()
    ci_low = _percentile(boot_means, alpha / 2.0)
    ci_high = _percentile(boot_means, 1.0 - alpha / 2.0)
    p_pos = sum(1 for m in boot_means if m <= 0.0) / n_boot
    p_neg = sum(1 for m in boot_means if m >= 0.0) / n_boot
    p_value = min(1.0, 2.0 * min(p_pos, p_neg))

    return BootstrapCI(
        mean_delta=round(mean_delta, 4),
        ci_low=round(ci_low, 4),
        ci_high=round(ci_high, 4),
        p_value=round(p_value, 4),
        n_queries=n,
        n_boot=n_boot,
        significant=(ci_low > 0.0) or (ci_high < 0.0),
        mde_80=mde_80,
        underpowered=underpowered,
    )


def load_golden_dataset(path: str | Path) -> list[GoldenQuery]:
    items: list[GoldenQuery] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            items.append(GoldenQuery.model_validate_json(s))
    return items


def write_bad_cases(bad_cases: list[BadCaseRecord], output_path: str | Path) -> None:
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        for rec in bad_cases:
            f.write(rec.model_dump_json() + "\n")


def compute_eval_report(
    mode: str,
    queries: list[GoldenQuery],
    ranked_lists: list[list[str]],
    traces: list[SearchTrace],
    recall_ks: list[int] | None = None,
    hit_rate_ks: list[int] | None = None,
    ndcg_k: int = 10,
    latencies_ms: list[float] | None = None,
    ranked_results: list[list[RetrievalResult]] | None = None,
    serving_results: list[list[RetrievalResult]] | None = None,
    serving_top_k: int = 5,
    min_relevance_score: float = 0.0,
    abstention_score_floor: float = 0.0,
) -> tuple[EvalReport, list[BadCaseRecord]]:
    """Aggregate doc/passage/cutoff/channel/slice metrics & collect typed bad cases."""
    r_ks = recall_ks or [5, 10, 50, 100]
    h_ks = hit_rate_ks or [1, 3, 5, 10]
    n = len(queries)
    if n == 0:
        return (
            EvalReport(
                mode=mode,
                total_queries=0,
                answerable_queries=0,
                recall_at_k={f"R@{k}": 0.0 for k in r_ks},
                hit_rate_at_k={f"HR@{k}": 0.0 for k in h_ks},
                mrr=0.0,
                ndcg_at_10=0.0,
                bad_case_count=0,
            ),
            [],
        )

    if ranked_results is not None and len(ranked_results) != n:
        raise ValueError(
            f"ranked_results length ({len(ranked_results)}) must match queries length ({n})"
        )
    if serving_results is not None and len(serving_results) != n:
        raise ValueError(
            f"serving_results length ({len(serving_results)}) must match queries length ({n})"
        )

    recall_sums = dict.fromkeys(r_ks, 0.0)
    hit_sums = dict.fromkeys(h_ks, 0.0)
    mrr_sum = 0.0
    ndcg_sum = 0.0
    ctx_prec5_sum = 0.0
    answerable_count = 0

    passage_hit_sums = dict.fromkeys(h_ks, 0.0)
    passage_recall_sums = dict.fromkeys(r_ks, 0.0)
    passage_mrr_sum = 0.0
    passage_query_count = 0

    serving_doc_uncut_sum = 0.0
    serving_doc_cut_sum = 0.0
    serving_passage_uncut_sum = 0.0
    serving_passage_cut_sum = 0.0
    serving_passage_count = 0
    serving_returned_sum = 0.0
    unanswerable_count = 0
    unanswerable_rejected_count = 0

    bad_cases: list[BadCaseRecord] = []
    doc_bad_count = 0
    passage_bad_count = 0
    multi_doc_incomplete_count = 0
    unanswerable_fp_count = 0

    per_query_metrics: list[QueryEvalMetrics] = []
    tag_buckets: dict[str, list[QueryEvalMetrics]] = {}
    cal_hit_scores: list[float] = []
    cal_hit_labels: list[int] = []
    cal_top1_scores: list[float] = []
    cal_is_answerable: list[bool] = []
    effective_abstention_floor = max(abstention_score_floor, min_relevance_score)

    for idx, (gq, ranked, trace) in enumerate(zip(queries, ranked_lists, traces, strict=True)):
        hits_all = ranked_results[idx] if ranked_results is not None else None
        serv_hits = serving_results[idx] if serving_results is not None else None

        if hits_all is not None:
            pre_cutoff_hits = hits_all[:serving_top_k]
            scored_pairs = [
                (h, float(h.stage_scores["rerank_calibrated_score"]))
                for h in pre_cutoff_hits
                if "rerank_calibrated_score" in h.stage_scores
            ]
            if scored_pairs:
                expected_set = set(gq.expected_doc_ids)
                for h, cal_s in scored_pairs:
                    if gq.unanswerable:
                        label = 0
                    elif gq.expected_passages:
                        label = 1 if any(passage_matches(h, t) for t in gq.expected_passages) else 0
                    else:
                        label = 1 if h.doc_id in expected_set else 0
                    cal_hit_scores.append(cal_s)
                    cal_hit_labels.append(label)
                cal_top1_scores.append(max(cal_s for _, cal_s in scored_pairs))
                cal_is_answerable.append(not gq.unanswerable)
            elif trace.rerank_applied:
                cal_top1_scores.append(0.0)
                cal_is_answerable.append(not gq.unanswerable)

        if gq.unanswerable:
            unanswerable_count += 1
            eval_hits = (
                serv_hits
                if serv_hits is not None
                else (hits_all[:serving_top_k] if hits_all is not None else [])
            )
            returned_cnt = len(eval_hits)
            cal_scores = [
                float(h.stage_scores["rerank_calibrated_score"])
                for h in eval_hits
                if "rerank_calibrated_score" in h.stage_scores
            ]
            if returned_cnt == 0:
                rejected = True
            elif cal_scores and effective_abstention_floor > 0.0:
                rejected = max(cal_scores) < effective_abstention_floor
            else:
                rejected = False

            if rejected:
                unanswerable_rejected_count += 1
            else:
                unanswerable_fp_count += 1
                bad_cases.append(
                    BadCaseRecord(
                        query_id=gq.query_id,
                        raw_query=gq.query,
                        expected_doc_ids=[],
                        failure_type="unanswerable_false_positive",
                        tags=gq.tags,
                        rewritten_query=trace.rewritten_query,
                        dense_top10=trace.dense_top10,
                        sparse_top10=trace.sparse_top10,
                        graph_top10=trace.graph_top10,
                        rrf_top10=trace.rrf_top10,
                        rerank_top10=trace.rerank_top10,
                        failure_stage="cutoff_false_positive",
                    )
                )

            qm = QueryEvalMetrics(
                query_id=gq.query_id,
                hr_at_1=0.0,
                hr_at_5=0.0,
                recall_at_5=0.0,
                mrr=0.0,
                ndcg_at_10=0.0,
                context_precision_at_5=0.0,
                serving_returned_count=returned_cnt,
                unanswerable_rejected=rejected,
                unanswerable=True,
                tags=list(gq.tags),
            )
            per_query_metrics.append(qm)
            for tag in gq.tags:
                tag_buckets.setdefault(tag, []).append(qm)
            continue

        answerable_count += 1
        expected = set(gq.expected_doc_ids)
        for k in r_ks:
            recall_sums[k] += recall_at_k(ranked, expected, k)
        for k in h_ks:
            hit_sums[k] += hit_rate_at_k(ranked, expected, k)

        q_hr1 = hit_rate_at_k(ranked, expected, 1)
        q_hr5 = hit_rate_at_k(ranked, expected, 5)
        q_r5 = recall_at_k(ranked, expected, 5)
        q_mrr = reciprocal_rank(ranked, expected)
        q_ndcg = ndcg_at_k(ranked, expected, gq.relevance_grades or None, k=ndcg_k)
        q_ctx_prec5 = context_precision_at_k(
            serv_hits if serv_hits is not None else hits_all,
            ranked,
            expected,
            gq.expected_passages or None,
            k=serving_top_k,
        )
        mrr_sum += q_mrr
        ndcg_sum += q_ndcg
        ctx_prec5_sum += q_ctx_prec5

        q_phr5: float | None = None
        q_pr5: float | None = None
        q_pmrr: float | None = None
        if hits_all is not None and gq.expected_passages:
            passage_query_count += 1
            for k in h_ks:
                passage_hit_sums[k] += passage_hit_rate_at_k(hits_all, gq.expected_passages, k)
            for k in r_ks:
                passage_recall_sums[k] += passage_recall_at_k(hits_all, gq.expected_passages, k)
            q_phr5 = passage_hit_rate_at_k(hits_all, gq.expected_passages, 5)
            q_pr5 = passage_recall_at_k(hits_all, gq.expected_passages, 5)
            q_pmrr = passage_reciprocal_rank(hits_all, gq.expected_passages)
            passage_mrr_sum += q_pmrr

        q_serv_hit: float | None = None
        q_serv_phit: float | None = None
        q_serv_cnt: int | None = None
        if serv_hits is not None:
            q_serv_cnt = len(serv_hits)
            serving_returned_sum += q_serv_cnt
            uncut_doc_hit = hit_rate_at_k(ranked, expected, serving_top_k)
            q_serv_hit = hit_rate_at_k([h.doc_id for h in serv_hits], expected, serving_top_k)
            serving_doc_uncut_sum += uncut_doc_hit
            serving_doc_cut_sum += q_serv_hit
            if hits_all is not None and gq.expected_passages:
                serving_passage_count += 1
                uncut_p_hit = passage_hit_rate_at_k(hits_all, gq.expected_passages, serving_top_k)
                q_serv_phit = passage_hit_rate_at_k(serv_hits, gq.expected_passages, serving_top_k)
                serving_passage_uncut_sum += uncut_p_hit
                serving_passage_cut_sum += q_serv_phit

        qm = QueryEvalMetrics(
            query_id=gq.query_id,
            hr_at_1=round(q_hr1, 4),
            hr_at_5=round(q_hr5, 4),
            recall_at_5=round(q_r5, 4),
            mrr=round(q_mrr, 4),
            ndcg_at_10=round(q_ndcg, 4),
            context_precision_at_5=round(q_ctx_prec5, 4),
            passage_hr_at_5=round(q_phr5, 4) if q_phr5 is not None else None,
            passage_recall_at_5=round(q_pr5, 4) if q_pr5 is not None else None,
            passage_mrr=round(q_pmrr, 4) if q_pmrr is not None else None,
            serving_hit_at_k=round(q_serv_hit, 4) if q_serv_hit is not None else None,
            serving_passage_hit_at_k=round(q_serv_phit, 4) if q_serv_phit is not None else None,
            serving_returned_count=q_serv_cnt,
            unanswerable=False,
            tags=list(gq.tags),
        )
        per_query_metrics.append(qm)
        for tag in gq.tags:
            tag_buckets.setdefault(tag, []).append(qm)

        top5_docs = set(_dedupe_doc_order(ranked)[:5])
        missing_docs = [did for did in gq.expected_doc_ids if did not in top5_docs]
        missing_passages: list[str] = []
        if hits_all is not None and gq.expected_passages:
            top5_hits = hits_all[:5]
            missing_passages = [
                _format_expected_passage(target)
                for target in gq.expected_passages
                if not any(passage_matches(h, target) for h in top5_hits)
            ]

        if q_hr5 == 0.0:
            doc_bad_count += 1
            bad_cases.append(
                BadCaseRecord(
                    query_id=gq.query_id,
                    raw_query=gq.query,
                    expected_doc_ids=gq.expected_doc_ids,
                    failure_type="doc_miss",
                    missing_doc_ids=missing_docs,
                    missing_passages=missing_passages,
                    tags=gq.tags,
                    rewritten_query=trace.rewritten_query,
                    dense_top10=trace.dense_top10,
                    sparse_top10=trace.sparse_top10,
                    graph_top10=trace.graph_top10,
                    rrf_top10=trace.rrf_top10,
                    rerank_top10=trace.rerank_top10,
                    stage_ranks=compute_stage_ranks(trace, expected),
                    failure_stage=attribute_failure_stage(trace, expected),
                )
            )
        elif q_phr5 is not None and q_phr5 == 0.0 and hits_all is not None:
            passage_bad_count += 1
            p_stage = attribute_passage_failure_stage(hits_all, gq.expected_passages, trace)
            bad_cases.append(
                BadCaseRecord(
                    query_id=gq.query_id,
                    raw_query=gq.query,
                    expected_doc_ids=gq.expected_doc_ids,
                    failure_type="passage_miss",
                    missing_doc_ids=missing_docs,
                    missing_passages=missing_passages,
                    tags=gq.tags,
                    rewritten_query=trace.rewritten_query,
                    dense_top10=trace.dense_top10,
                    sparse_top10=trace.sparse_top10,
                    graph_top10=trace.graph_top10,
                    rrf_top10=trace.rrf_top10,
                    rerank_top10=trace.rerank_top10,
                    stage_ranks=compute_stage_ranks(trace, expected),
                    failure_stage=p_stage,
                    passage_stage_attribution=p_stage,
                )
            )
        elif len(expected) >= 2 and q_r5 < 1.0:
            multi_doc_incomplete_count += 1
            bad_cases.append(
                BadCaseRecord(
                    query_id=gq.query_id,
                    raw_query=gq.query,
                    expected_doc_ids=gq.expected_doc_ids,
                    failure_type="multi_doc_incomplete",
                    missing_doc_ids=missing_docs,
                    missing_passages=missing_passages,
                    tags=gq.tags,
                    rewritten_query=trace.rewritten_query,
                    dense_top10=trace.dense_top10,
                    sparse_top10=trace.sparse_top10,
                    graph_top10=trace.graph_top10,
                    rrf_top10=trace.rrf_top10,
                    rerank_top10=trace.rerank_top10,
                    stage_ranks=compute_stage_ranks(trace, set(missing_docs) or expected),
                    failure_stage=attribute_failure_stage(trace, set(missing_docs) or expected),
                )
            )

    slice_metrics: dict[str, SliceMetrics] = {}
    for tag in sorted(tag_buckets):
        items = tag_buckets[tag]
        ans_items = [it for it in items if not it.unanswerable]
        unans_items = [it for it in items if it.unanswerable]
        ans_cnt = len(ans_items)
        p_hr5_vals = [it.passage_hr_at_5 for it in ans_items if it.passage_hr_at_5 is not None]
        p_r5_vals = [
            it.passage_recall_at_5 for it in ans_items if it.passage_recall_at_5 is not None
        ]
        p_mrr_vals = [it.passage_mrr for it in ans_items if it.passage_mrr is not None]
        unans_rej_rate = (
            round(sum(1.0 for it in unans_items if it.unanswerable_rejected) / len(unans_items), 4)
            if unans_items
            else None
        )
        slice_metrics[tag] = SliceMetrics(
            tag=tag,
            query_count=len(items),
            hit_rate_at_5=(
                round(sum(it.hr_at_5 for it in ans_items) / ans_cnt, 4) if ans_cnt > 0 else 0.0
            ),
            recall_at_5=(
                round(sum(it.recall_at_5 for it in ans_items) / ans_cnt, 4) if ans_cnt > 0 else 0.0
            ),
            mrr=(round(sum(it.mrr for it in ans_items) / ans_cnt, 4) if ans_cnt > 0 else 0.0),
            ndcg_at_10=(
                round(sum(it.ndcg_at_10 for it in ans_items) / ans_cnt, 4) if ans_cnt > 0 else 0.0
            ),
            context_precision_at_5=(
                round(sum(it.context_precision_at_5 for it in ans_items) / ans_cnt, 4)
                if ans_cnt > 0
                else 0.0
            ),
            passage_hit_rate_at_5=(
                round(sum(p_hr5_vals) / len(p_hr5_vals), 4) if p_hr5_vals else None
            ),
            passage_recall_at_5=(round(sum(p_r5_vals) / len(p_r5_vals), 4) if p_r5_vals else None),
            passage_mrr=(round(sum(p_mrr_vals) / len(p_mrr_vals), 4) if p_mrr_vals else None),
            unanswerable_rejection_rate=unans_rej_rate,
            low_power=(len(items) < 15),
        )

    denom = max(1, answerable_count)
    passage_hr_dict = (
        {f"PHR@{k}": round(passage_hit_sums[k] / passage_query_count, 4) for k in h_ks}
        if passage_query_count > 0
        else {}
    )
    passage_recall_dict = (
        {f"PR@{k}": round(passage_recall_sums[k] / passage_query_count, 4) for k in r_ks}
        if passage_query_count > 0
        else {}
    )
    passage_mrr_val = (
        round(passage_mrr_sum / passage_query_count, 4) if passage_query_count > 0 else None
    )
    avg_ctx_prec5 = round(ctx_prec5_sum / denom, 4) if answerable_count > 0 else 0.0

    cutoff_summary: CutoffEvalSummary | None = None
    if serving_results is not None or unanswerable_count > 0:
        doc_loss = (
            round((serving_doc_uncut_sum - serving_doc_cut_sum) / answerable_count, 4)
            if (serving_results is not None and answerable_count > 0)
            else 0.0
        )
        p_loss = (
            round((serving_passage_uncut_sum - serving_passage_cut_sum) / serving_passage_count, 4)
            if serving_passage_count > 0
            else None
        )
        avg_ret = (
            round(serving_returned_sum / answerable_count, 2)
            if (serving_results is not None and answerable_count > 0)
            else float(serving_top_k)
        )
        unans_rate = (
            round(unanswerable_rejected_count / unanswerable_count, 4)
            if unanswerable_count > 0
            else None
        )
        cutoff_summary = CutoffEvalSummary(
            serving_top_k=serving_top_k,
            context_precision_at_5=avg_ctx_prec5,
            cutoff_doc_recall_loss=doc_loss,
            cutoff_passage_recall_loss=p_loss,
            avg_returned_after_cutoff=avg_ret,
            unanswerable_count=unanswerable_count,
            unanswerable_rejection_rate=unans_rate,
        )

    calibration = compute_calibration_metrics(
        hit_scores=cal_hit_scores,
        hit_labels=cal_hit_labels,
        top1_scores=cal_top1_scores,
        is_answerable=cal_is_answerable,
    )
    channel_diag = compute_channel_diagnostics(queries, traces)
    avg_lat = (sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0.0
    report = EvalReport(
        mode=mode,
        total_queries=n,
        answerable_queries=answerable_count,
        recall_at_k={
            f"R@{k}": (round(recall_sums[k] / denom, 4) if answerable_count > 0 else 0.0)
            for k in r_ks
        },
        hit_rate_at_k={
            f"HR@{k}": (round(hit_sums[k] / denom, 4) if answerable_count > 0 else 0.0)
            for k in h_ks
        },
        mrr=(round(mrr_sum / denom, 4) if answerable_count > 0 else 0.0),
        ndcg_at_10=(round(ndcg_sum / denom, 4) if answerable_count > 0 else 0.0),
        context_precision_at_5=avg_ctx_prec5,
        passage_query_count=passage_query_count,
        passage_hit_rate_at_k=passage_hr_dict,
        passage_recall_at_k=passage_recall_dict,
        passage_mrr=passage_mrr_val,
        cutoff_summary=cutoff_summary,
        calibration=calibration,
        channel_diagnostics=channel_diag,
        slice_metrics=slice_metrics,
        per_query_metrics=per_query_metrics,
        bad_case_count=doc_bad_count,
        passage_bad_case_count=passage_bad_count,
        multi_doc_incomplete_count=multi_doc_incomplete_count,
        unanswerable_false_positive_count=unanswerable_fp_count,
        avg_latency_ms=round(avg_lat, 2),
    )
    return report, bad_cases


def save_eval_report(report: EvalReport, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")
