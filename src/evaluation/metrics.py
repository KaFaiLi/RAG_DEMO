"""Exact retrieval evaluation metrics and stage-by-stage bad-case attribution."""

from __future__ import annotations

import json
import math
from pathlib import Path

from src.schemas import BadCaseRecord, EvalReport, GoldenQuery, SearchTrace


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


def attribute_failure_stage(trace: SearchTrace, expected_doc_ids: set[str]) -> str:
    """Pinpoint the first retrieval stage where relevant documents were lost."""
    in_dense = bool(set(trace.dense_top10) & expected_doc_ids)
    in_sparse = bool(set(trace.sparse_top10) & expected_doc_ids)
    in_graph = bool(set(trace.graph_top10) & expected_doc_ids)
    in_rrf = bool(set(trace.rrf_top10) & expected_doc_ids)
    in_rerank5 = bool(set(trace.rerank_top10[:5]) & expected_doc_ids)

    if not in_dense and not in_sparse and not in_graph:
        return "coarse_retrieval_miss"
    if not in_rrf:
        return "rrf_fusion_drop"
    if not in_rerank5:
        return "reranker_demotion"
    return "unknown"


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
) -> tuple[EvalReport, list[BadCaseRecord]]:
    """Aggregate metrics across all golden queries and collect ``Hit Rate@5 == 0`` bad cases."""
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

    recall_sums = dict.fromkeys(r_ks, 0.0)
    hit_sums = dict.fromkeys(h_ks, 0.0)
    mrr_sum = 0.0
    ndcg_sum = 0.0
    bad_cases: list[BadCaseRecord] = []

    for gq, ranked, trace in zip(queries, ranked_lists, traces, strict=True):
        expected = set(gq.expected_doc_ids)
        for k in r_ks:
            recall_sums[k] += recall_at_k(ranked, expected, k)
        for k in h_ks:
            hit_sums[k] += hit_rate_at_k(ranked, expected, k)
        mrr_sum += reciprocal_rank(ranked, expected)
        ndcg_sum += ndcg_at_k(ranked, expected, gq.relevance_grades or None, k=ndcg_k)

        if hit_rate_at_k(ranked, expected, 5) == 0.0:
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
                    failure_stage=attribute_failure_stage(trace, expected),
                )
            )

    avg_lat = (sum(latencies_ms) / len(latencies_ms)) if latencies_ms else 0.0
    report = EvalReport(
        mode=mode,
        total_queries=n,
        recall_at_k={f"R@{k}": round(recall_sums[k] / n, 4) for k in r_ks},
        hit_rate_at_k={f"HR@{k}": round(hit_sums[k] / n, 4) for k in h_ks},
        mrr=round(mrr_sum / n, 4),
        ndcg_at_10=round(ndcg_sum / n, 4),
        bad_case_count=len(bad_cases),
        avg_latency_ms=round(avg_lat, 2),
    )
    return report, bad_cases


def save_eval_report(report: EvalReport, path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report.model_dump(mode="json"), indent=2), encoding="utf-8")
