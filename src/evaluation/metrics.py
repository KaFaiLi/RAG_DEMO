"""Exact retrieval evaluation metrics, passage checks, stage attribution & bootstrap CIs."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

from src.schemas import (
    BadCaseRecord,
    BootstrapCI,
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
    if target.section is not None:
        sec = (hit.metadata.section or "").strip().lower()
        if not sec or target.section.strip().lower() not in sec:
            return False
    if target.sheet_name is not None:
        sheet = (hit.metadata.sheet_name or "").strip().lower()
        if not sheet or target.sheet_name.strip().lower() not in sheet:
            return False
    if target.page_num is not None and hit.metadata.page_num != target.page_num:
        return False
    if target.slide_num is not None and hit.metadata.slide_num != target.slide_num:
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
        )

    deltas = [float(c) - float(b) for c, b in zip(current_scores, baseline_scores, strict=True)]
    mean_delta = sum(deltas) / n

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
) -> tuple[EvalReport, list[BadCaseRecord]]:
    """Aggregate doc/passage/slice metrics across golden queries and collect ``HR@5 == 0`` bad cases."""
    r_ks = recall_ks or [5, 10, 50, 100]
    h_ks = hit_rate_ks or [1, 3, 5, 10]
    n = len(queries)
    if n == 0:
        return (
            EvalReport(
                mode=mode,
                total_queries=0,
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

    recall_sums = dict.fromkeys(r_ks, 0.0)
    hit_sums = dict.fromkeys(h_ks, 0.0)
    mrr_sum = 0.0
    ndcg_sum = 0.0

    passage_hit_sums = dict.fromkeys(h_ks, 0.0)
    passage_recall_sums = dict.fromkeys(r_ks, 0.0)
    passage_mrr_sum = 0.0
    passage_query_count = 0

    bad_cases: list[BadCaseRecord] = []
    per_query_metrics: list[QueryEvalMetrics] = []
    tag_buckets: dict[str, list[QueryEvalMetrics]] = {}

    for idx, (gq, ranked, trace) in enumerate(zip(queries, ranked_lists, traces, strict=True)):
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
        mrr_sum += q_mrr
        ndcg_sum += q_ndcg

        q_phr5: float | None = None
        q_pr5: float | None = None
        q_pmrr: float | None = None
        if ranked_results is not None and gq.expected_passages:
            hits = ranked_results[idx]
            passage_query_count += 1
            for k in h_ks:
                passage_hit_sums[k] += passage_hit_rate_at_k(hits, gq.expected_passages, k)
            for k in r_ks:
                passage_recall_sums[k] += passage_recall_at_k(hits, gq.expected_passages, k)
            q_phr5 = passage_hit_rate_at_k(hits, gq.expected_passages, 5)
            q_pr5 = passage_recall_at_k(hits, gq.expected_passages, 5)
            q_pmrr = passage_reciprocal_rank(hits, gq.expected_passages)
            passage_mrr_sum += q_pmrr

        qm = QueryEvalMetrics(
            query_id=gq.query_id,
            hr_at_1=round(q_hr1, 4),
            hr_at_5=round(q_hr5, 4),
            recall_at_5=round(q_r5, 4),
            mrr=round(q_mrr, 4),
            ndcg_at_10=round(q_ndcg, 4),
            passage_hr_at_5=round(q_phr5, 4) if q_phr5 is not None else None,
            passage_recall_at_5=round(q_pr5, 4) if q_pr5 is not None else None,
            passage_mrr=round(q_pmrr, 4) if q_pmrr is not None else None,
            tags=list(gq.tags),
        )
        per_query_metrics.append(qm)
        for tag in gq.tags:
            tag_buckets.setdefault(tag, []).append(qm)

        if q_hr5 == 0.0:
            bad_cases.append(
                BadCaseRecord(
                    query_id=gq.query_id,
                    raw_query=gq.query,
                    expected_doc_ids=gq.expected_doc_ids,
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

    slice_metrics: dict[str, SliceMetrics] = {}
    for tag in sorted(tag_buckets):
        items = tag_buckets[tag]
        cnt = len(items)
        p_hr5_vals = [it.passage_hr_at_5 for it in items if it.passage_hr_at_5 is not None]
        p_r5_vals = [it.passage_recall_at_5 for it in items if it.passage_recall_at_5 is not None]
        p_mrr_vals = [it.passage_mrr for it in items if it.passage_mrr is not None]
        slice_metrics[tag] = SliceMetrics(
            tag=tag,
            query_count=cnt,
            hit_rate_at_5=round(sum(it.hr_at_5 for it in items) / cnt, 4),
            recall_at_5=round(sum(it.recall_at_5 for it in items) / cnt, 4),
            mrr=round(sum(it.mrr for it in items) / cnt, 4),
            ndcg_at_10=round(sum(it.ndcg_at_10 for it in items) / cnt, 4),
            passage_hit_rate_at_5=(
                round(sum(p_hr5_vals) / len(p_hr5_vals), 4) if p_hr5_vals else None
            ),
            passage_recall_at_5=(round(sum(p_r5_vals) / len(p_r5_vals), 4) if p_r5_vals else None),
            passage_mrr=(round(sum(p_mrr_vals) / len(p_mrr_vals), 4) if p_mrr_vals else None),
        )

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

    avg_lat = (sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0.0
    report = EvalReport(
        mode=mode,
        total_queries=n,
        recall_at_k={f"R@{k}": round(recall_sums[k] / n, 4) for k in r_ks},
        hit_rate_at_k={f"HR@{k}": round(hit_sums[k] / n, 4) for k in h_ks},
        mrr=round(mrr_sum / n, 4),
        ndcg_at_10=round(ndcg_sum / n, 4),
        passage_query_count=passage_query_count,
        passage_hit_rate_at_k=passage_hr_dict,
        passage_recall_at_k=passage_recall_dict,
        passage_mrr=passage_mrr_val,
        slice_metrics=slice_metrics,
        per_query_metrics=per_query_metrics,
        bad_case_count=len(bad_cases),
        avg_latency_ms=round(avg_lat, 2),
    )
    return report, bad_cases


def save_eval_report(report: EvalReport, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")
