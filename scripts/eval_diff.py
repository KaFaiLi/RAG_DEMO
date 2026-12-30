"""Reusable evaluation baseline diff engine, paired bootstrap CIs & Markdown reporter."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.evaluation.metrics import benjamini_hochberg_adjust, paired_bootstrap_ci
from src.schemas import BootstrapCI


@dataclass
class ModeDiff:
    mode: str
    hr1: float
    hr1_delta: float
    hr5: float
    hr5_delta: float
    r5: float
    r5_delta: float
    mrr: float
    mrr_delta: float
    ndcg10: float
    ndcg10_delta: float
    bad_cases: int
    bad_cases_delta: int
    avg_latency_ms: float
    ctx_prec5: float | None = None
    ctx_prec5_delta: float | None = None
    passage_bad_cases: int = 0
    passage_bad_cases_delta: int = 0
    cutoff_doc_loss: float | None = None
    unans_rej_rate: float | None = None
    unans_rej_rate_delta: float | None = None
    phr5: float | None = None
    phr5_delta: float | None = None
    pr5: float | None = None
    pr5_delta: float | None = None
    pmrr: float | None = None
    pmrr_delta: float | None = None
    channel_diagnostics: dict[str, Any] = field(default_factory=dict)
    calibration: dict[str, Any] = field(default_factory=dict)
    bootstrap_cis: dict[str, BootstrapCI] = field(default_factory=dict)
    slice_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    regressions: list[str] = field(default_factory=list)


@dataclass
class EvalDiffResult:
    passed: bool
    tolerance: float
    mode_diffs: list[ModeDiff]
    regressions: list[str]
    bad_case_details: list[dict[str, Any]] = field(default_factory=list)
    n_boot: int = 1000
    seed: int = 42


def _metric(report: dict[str, Any], section: str, key: str, default: float = 0.0) -> float:
    nested = report.get(section)
    if isinstance(nested, dict) and key in nested:
        return float(nested[key])
    return default


def _opt_metric(report: dict[str, Any], section: str, key: str) -> float | None:
    nested = report.get(section)
    if isinstance(nested, dict) and key in nested and nested[key] is not None:
        return float(nested[key])
    return None


def _compute_mode_bootstrap_cis(
    cur: dict[str, Any],
    base: dict[str, Any],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, BootstrapCI]:
    cur_pq = cur.get("per_query_metrics")
    base_pq = base.get("per_query_metrics")
    if not isinstance(cur_pq, list) or not isinstance(base_pq, list):
        return {}

    cur_by_id = {
        str(row["query_id"]): row for row in cur_pq if isinstance(row, dict) and "query_id" in row
    }
    base_by_id = {
        str(row["query_id"]): row for row in base_pq if isinstance(row, dict) and "query_id" in row
    }
    common_ids = sorted(set(cur_by_id) & set(base_by_id))
    if not common_ids:
        return {}

    metric_fields = (
        ("HR@5", "hr_at_5"),
        ("R@5", "recall_at_5"),
        ("MRR", "mrr"),
        ("NDCG@10", "ndcg_at_10"),
        ("CtxP@5", "context_precision_at_5"),
        ("PHR@5", "passage_hr_at_5"),
        ("PR@5", "passage_recall_at_5"),
        ("P-MRR", "passage_mrr"),
    )
    cis: dict[str, BootstrapCI] = {}
    for label, field_name in metric_fields:
        c_vals: list[float] = []
        b_vals: list[float] = []
        for qid in common_ids:
            if cur_by_id[qid].get("unanswerable") or base_by_id[qid].get("unanswerable"):
                continue
            cv = cur_by_id[qid].get(field_name)
            bv = base_by_id[qid].get(field_name)
            if cv is not None and bv is not None:
                c_vals.append(float(cv))
                b_vals.append(float(bv))
        if c_vals:
            cis[label] = paired_bootstrap_ci(c_vals, b_vals, n_boot=n_boot, seed=seed)
    return cis


def compare_eval_reports(
    current: dict[str, dict[str, Any]],
    baseline: dict[str, dict[str, Any]],
    *,
    tolerance: float = 0.02,
    bad_case_details: list[dict[str, Any]] | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> EvalDiffResult:
    """Compare per-mode ``EvalReport`` dicts against baseline with paired bootstrap 95% CIs."""
    mode_diffs: list[ModeDiff] = []
    all_regressions: list[str] = []

    for mode, cur in current.items():
        base = baseline.get(mode, {})
        hr1 = _metric(cur, "hit_rate_at_k", "HR@1")
        hr5 = _metric(cur, "hit_rate_at_k", "HR@5")
        r5 = _metric(cur, "recall_at_k", "R@5")
        mrr = float(cur.get("mrr", 0.0))
        ndcg10 = float(cur.get("ndcg_at_10", 0.0))
        bad = int(cur.get("bad_case_count", 0))
        p_bad = int(cur.get("passage_bad_case_count", 0))
        lat = float(cur.get("avg_latency_ms", 0.0))

        b_hr1 = _metric(base, "hit_rate_at_k", "HR@1", hr1)
        b_hr5 = _metric(base, "hit_rate_at_k", "HR@5", hr5)
        b_r5 = _metric(base, "recall_at_k", "R@5", r5)
        b_mrr = float(base.get("mrr", mrr))
        b_ndcg10 = float(base.get("ndcg_at_10", ndcg10))
        b_bad = int(base.get("bad_case_count", bad))
        b_p_bad = int(base.get("passage_bad_case_count", p_bad))

        d_hr1 = round(hr1 - b_hr1, 4)
        d_hr5 = round(hr5 - b_hr5, 4)
        d_r5 = round(r5 - b_r5, 4)
        d_mrr = round(mrr - b_mrr, 4)
        d_ndcg10 = round(ndcg10 - b_ndcg10, 4)
        d_bad = bad - b_bad
        d_p_bad = p_bad - b_p_bad

        ctx_p5_raw = cur.get("context_precision_at_5")
        ctx_p5 = float(ctx_p5_raw) if ctx_p5_raw is not None else None
        b_ctx_p5_raw = base.get("context_precision_at_5")
        b_ctx_p5 = float(b_ctx_p5_raw) if b_ctx_p5_raw is not None else None
        d_ctx_p5 = (
            round(ctx_p5 - b_ctx_p5, 4) if (ctx_p5 is not None and b_ctx_p5 is not None) else None
        )

        raw_cur_cs = cur.get("cutoff_summary")
        cur_cs: dict[str, Any] = raw_cur_cs if isinstance(raw_cur_cs, dict) else {}
        raw_base_cs = base.get("cutoff_summary")
        base_cs: dict[str, Any] = raw_base_cs if isinstance(raw_base_cs, dict) else {}
        cutoff_doc_loss = (
            float(cur_cs["cutoff_doc_recall_loss"])
            if cur_cs.get("cutoff_doc_recall_loss") is not None
            else None
        )
        unans_rej = (
            float(cur_cs["unanswerable_rejection_rate"])
            if cur_cs.get("unanswerable_rejection_rate") is not None
            else None
        )
        b_unans_rej = (
            float(base_cs["unanswerable_rejection_rate"])
            if base_cs.get("unanswerable_rejection_rate") is not None
            else None
        )
        d_unans_rej = (
            round(unans_rej - b_unans_rej, 4)
            if (unans_rej is not None and b_unans_rej is not None)
            else None
        )

        phr5 = _opt_metric(cur, "passage_hit_rate_at_k", "PHR@5")
        b_phr5 = _opt_metric(base, "passage_hit_rate_at_k", "PHR@5")
        d_phr5 = round(phr5 - b_phr5, 4) if (phr5 is not None and b_phr5 is not None) else None

        pr5 = _opt_metric(cur, "passage_recall_at_k", "PR@5")
        b_pr5 = _opt_metric(base, "passage_recall_at_k", "PR@5")
        d_pr5 = round(pr5 - b_pr5, 4) if (pr5 is not None and b_pr5 is not None) else None

        pmrr_raw = cur.get("passage_mrr")
        pmrr = float(pmrr_raw) if pmrr_raw is not None else None
        b_pmrr_raw = base.get("passage_mrr")
        b_pmrr = float(b_pmrr_raw) if b_pmrr_raw is not None else None
        d_pmrr = round(pmrr - b_pmrr, 4) if (pmrr is not None and b_pmrr is not None) else None

        boot_cis = _compute_mode_bootstrap_cis(cur, base, n_boot=n_boot, seed=seed) if base else {}

        mode_regs: list[str] = []
        if base:
            checked_deltas: list[tuple[str, float]] = [
                ("HR@5", d_hr5),
                ("R@5", d_r5),
                ("MRR", d_mrr),
                ("NDCG@10", d_ndcg10),
            ]
            if d_ctx_p5 is not None:
                checked_deltas.append(("CtxP@5", d_ctx_p5))
            if d_phr5 is not None:
                checked_deltas.append(("PHR@5", d_phr5))
            if d_pr5 is not None:
                checked_deltas.append(("PR@5", d_pr5))
            if d_unans_rej is not None:
                checked_deltas.append(("UnansRej", d_unans_rej))

            for label, delta in checked_deltas:
                if delta < -tolerance:
                    ci_note = ""
                    if label in boot_cis:
                        ci = boot_cis[label]
                        sig = "yes" if ci.significant else "no"
                        ci_note = f" [95% CI: {ci.ci_low:+.3f}, {ci.ci_high:+.3f}, sig={sig}]"
                    mode_regs.append(
                        f"{mode}: {label} regressed by {delta:+.3f} (tol={tolerance}){ci_note}"
                    )
            if d_bad > 0:
                mode_regs.append(f"{mode}: Bad@5 increased by +{d_bad} ({b_bad} -> {bad})")
            if "passage_bad_case_count" in base and d_p_bad > 0:
                mode_regs.append(f"{mode}: PBad@5 increased by +{d_p_bad} ({b_p_bad} -> {p_bad})")

        all_regressions.extend(mode_regs)
        raw_slices = cur.get("slice_metrics")
        slices = dict(raw_slices) if isinstance(raw_slices, dict) else {}
        raw_cd = cur.get("channel_diagnostics")
        cd = dict(raw_cd) if isinstance(raw_cd, dict) else {}
        raw_cal = cur.get("calibration")
        cal = dict(raw_cal) if isinstance(raw_cal, dict) else {}
        mode_diffs.append(
            ModeDiff(
                mode=mode,
                hr1=hr1,
                hr1_delta=d_hr1,
                hr5=hr5,
                hr5_delta=d_hr5,
                r5=r5,
                r5_delta=d_r5,
                mrr=mrr,
                mrr_delta=d_mrr,
                ndcg10=ndcg10,
                ndcg10_delta=d_ndcg10,
                bad_cases=bad,
                bad_cases_delta=d_bad,
                avg_latency_ms=lat,
                ctx_prec5=ctx_p5,
                ctx_prec5_delta=d_ctx_p5,
                passage_bad_cases=p_bad,
                passage_bad_cases_delta=d_p_bad,
                cutoff_doc_loss=cutoff_doc_loss,
                unans_rej_rate=unans_rej,
                unans_rej_rate_delta=d_unans_rej,
                phr5=phr5,
                phr5_delta=d_phr5,
                pr5=pr5,
                pr5_delta=d_pr5,
                pmrr=pmrr,
                pmrr_delta=d_pmrr,
                channel_diagnostics=cd,
                calibration=cal,
                bootstrap_cis=boot_cis,
                slice_metrics=slices,
                regressions=mode_regs,
            )
        )

    fdr_entries: list[tuple[int, str, float]] = []
    for m_idx, m_diff in enumerate(mode_diffs):
        for metric_key, ci in m_diff.bootstrap_cis.items():
            fdr_entries.append((m_idx, metric_key, ci.p_value))
    if fdr_entries:
        q_vals = benjamini_hochberg_adjust([p for _, _, p in fdr_entries])
        for (m_idx, metric_key, _), q_val in zip(fdr_entries, q_vals, strict=True):
            old_ci = mode_diffs[m_idx].bootstrap_cis[metric_key]
            mode_diffs[m_idx].bootstrap_cis[metric_key] = old_ci.model_copy(
                update={
                    "p_value_fdr": round(q_val, 4),
                    "significant_fdr": (q_val < 0.05 and old_ci.significant),
                }
            )

    return EvalDiffResult(
        passed=len(all_regressions) == 0,
        tolerance=tolerance,
        mode_diffs=mode_diffs,
        regressions=all_regressions,
        bad_case_details=list(bad_case_details or []),
        n_boot=n_boot,
        seed=seed,
    )


def _fmt_cell(val: float, delta: float) -> str:
    sign = f"{delta:+.3f}" if abs(delta) >= 0.0005 else "0.000"
    return f"{val:.3f} ({sign})"


def _fmt_opt_cell(val: float | None, delta: float | None) -> str:
    if val is None:
        return "—"
    if delta is None:
        return f"{val:.3f}"
    return _fmt_cell(val, delta)


def _fmt_ci_cell(ci: BootstrapCI | None) -> str:
    if ci is None:
        return "—"
    if ci.significant_fdr:
        star = "**"
    elif ci.significant:
        star = "*"
    else:
        star = ""
    low_n = " (low-N)" if ci.underpowered else ""
    return f"{ci.mean_delta:+.3f} [{ci.ci_low:+.3f}, {ci.ci_high:+.3f}]{star}{low_n}"


def format_eval_diff_markdown(
    diff: EvalDiffResult,
    *,
    title: str = "RAG Offline Eval-Diff Gate",
) -> str:
    status_badge = "PASS" if diff.passed else "FAIL (Regression Detected)"
    has_passages = any(m.phr5 is not None for m in diff.mode_diffs)
    has_ctx = any(m.ctx_prec5 is not None for m in diff.mode_diffs)
    has_unans = any(m.unans_rej_rate is not None for m in diff.mode_diffs)

    header_cols = ["Mode", "HR@1 (Δ)", "HR@5 (Δ)", "R@5 (Δ)", "MRR (Δ)", "NDCG@10 (Δ)"]
    if has_ctx:
        header_cols.append("CtxP@5 (Δ)")
    if has_passages:
        header_cols.extend(["PHR@5 (Δ)", "PR@5 (Δ)", "P-MRR (Δ)"])
    if has_unans:
        header_cols.append("UnansRej (Δ)")
    header_cols.extend(["Bad@5 (Δ)", "PBad@5 (Δ)", "Latency (ms)"])

    align_cols = [":---"] + [":---:"] * (len(header_cols) - 1)
    lines = [
        f"### {title} — **{status_badge}**",
        "",
        "| " + " | ".join(header_cols) + " |",
        "| " + " | ".join(align_cols) + " |",
    ]
    for m in diff.mode_diffs:
        bad_delta = f"{m.bad_cases_delta:+d}" if m.bad_cases_delta != 0 else "0"
        pbad_delta = f"{m.passage_bad_cases_delta:+d}" if m.passage_bad_cases_delta != 0 else "0"
        row = [
            f"`{m.mode}`",
            _fmt_cell(m.hr1, m.hr1_delta),
            _fmt_cell(m.hr5, m.hr5_delta),
            _fmt_cell(m.r5, m.r5_delta),
            _fmt_cell(m.mrr, m.mrr_delta),
            _fmt_cell(m.ndcg10, m.ndcg10_delta),
        ]
        if has_ctx:
            row.append(_fmt_opt_cell(m.ctx_prec5, m.ctx_prec5_delta))
        if has_passages:
            row.extend(
                [
                    _fmt_opt_cell(m.phr5, m.phr5_delta),
                    _fmt_opt_cell(m.pr5, m.pr5_delta),
                    _fmt_opt_cell(m.pmrr, m.pmrr_delta),
                ]
            )
        if has_unans:
            row.append(_fmt_opt_cell(m.unans_rej_rate, m.unans_rej_rate_delta))
        row.extend(
            [
                f"{m.bad_cases} ({bad_delta})",
                f"{m.passage_bad_cases} ({pbad_delta})",
                f"{m.avg_latency_ms:.1f}",
            ]
        )
        lines.append("| " + " | ".join(row) + " |")

    if diff.mode_diffs and diff.mode_diffs[-1].channel_diagnostics:
        fm = diff.mode_diffs[-1]
        cd = fm.channel_diagnostics
        u10 = cd.get("unique_hits_top10", {})
        lines.extend(
            [
                "",
                f"#### Channel Complementarity & Regret (`{fm.mode}`)",
                "",
                "| Oracle HR@5 | Oracle R@5 | Oracle R@100 | Unique@10 (D / S / G) | Fusion Regret | PreCap Regret | Rerank Regret | Cutoff Doc Loss |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                f"| {float(cd.get('oracle_hr_at_5', 0.0)):.3f} "
                f"| {float(cd.get('oracle_recall_at_5', 0.0)):.3f} "
                f"| {float(cd.get('oracle_recall_at_100', 0.0)):.3f} "
                f"| {int(u10.get('dense_only', 0))} / {int(u10.get('sparse_only', 0))} / {int(u10.get('graph_only', 0))} "
                f"| {int(cd.get('fusion_regret_count', 0))} "
                f"| {int(cd.get('pre_rerank_cap_regret_count', 0))} "
                f"| {int(cd.get('reranker_regret_count', 0))} "
                f"| {f'{fm.cutoff_doc_loss:.3f}' if fm.cutoff_doc_loss is not None else '—'} |",
            ]
        )

    if diff.mode_diffs and diff.mode_diffs[-1].calibration:
        fm = diff.mode_diffs[-1]
        cal = fm.calibration
        hit_auroc = f"{float(cal['hit_auroc']):.3f}" if cal.get("hit_auroc") is not None else "—"
        hit_pr_auc = f"{float(cal['hit_pr_auc']):.3f}" if cal.get("hit_pr_auc") is not None else "—"
        ans_auroc = (
            f"{float(cal['answerability_auroc']):.3f}"
            if cal.get("answerability_auroc") is not None
            else "—"
        )
        opt_tau = (
            f"{float(cal['optimal_abstention_threshold']):.3f}"
            if cal.get("optimal_abstention_threshold") is not None
            else "—"
        )
        lines.extend(
            [
                "",
                f"#### Calibration & Abstention Diagnostics (`{fm.mode}`)",
                "",
                "| ECE | Brier | Hit AUROC | Hit PR-AUC | Answerability AUROC | Optimal τ | Scored Hits |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
                f"| {float(cal.get('ece', 0.0)):.3f} "
                f"| {float(cal.get('brier_score', 0.0)):.3f} "
                f"| {hit_auroc} "
                f"| {hit_pr_auc} "
                f"| {ans_auroc} "
                f"| {opt_tau} "
                f"| {int(cal.get('n_scored_hits', 0))} |",
            ]
        )

    if any(m.bootstrap_cis for m in diff.mode_diffs):
        ci_metrics = ["HR@5", "R@5", "MRR", "NDCG@10"]
        if any("PHR@5" in m.bootstrap_cis for m in diff.mode_diffs):
            ci_metrics.extend(["PHR@5", "PR@5"])
        lines.extend(
            [
                "",
                f"#### Paired Bootstrap 95% CIs (n_boot={diff.n_boot}, seed={diff.seed}; "
                "`*` = 95% CI excludes 0; `**` = BH-FDR q < 0.05; `low-N` = N < 15)",
                "",
                "| Mode | " + " | ".join(ci_metrics) + " |",
                "| :--- | " + " | ".join([":---:"] * len(ci_metrics)) + " |",
            ]
        )
        for m in diff.mode_diffs:
            if not m.bootstrap_cis:
                continue
            cells = [_fmt_ci_cell(m.bootstrap_cis.get(k)) for k in ci_metrics]
            lines.append(f"| `{m.mode}` | " + " | ".join(cells) + " |")

    if diff.mode_diffs and diff.mode_diffs[-1].slice_metrics:
        final_mode = diff.mode_diffs[-1]
        lines.extend(
            [
                "",
                f"#### Slice Breakdown (`{final_mode.mode}`; `low-N` = underpowered, N < 15)",
                "",
                "| Slice | N | HR@5 | R@5 | MRR | NDCG@10 | PHR@5 | PR@5 | P-MRR |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for tag in sorted(final_mode.slice_metrics):
            sl = final_mode.slice_metrics[tag]
            q_cnt = int(sl.get("query_count", 0))
            is_low_power = bool(sl.get("low_power")) or q_cnt < 15
            n_cell = f"{q_cnt} (low-N)" if is_low_power else str(q_cnt)
            phr5_s = (
                f"{float(sl['passage_hit_rate_at_5']):.3f}"
                if sl.get("passage_hit_rate_at_5") is not None
                else "—"
            )
            pr5_s = (
                f"{float(sl['passage_recall_at_5']):.3f}"
                if sl.get("passage_recall_at_5") is not None
                else "—"
            )
            pmrr_s = f"{float(sl['passage_mrr']):.3f}" if sl.get("passage_mrr") is not None else "—"
            lines.append(
                f"| `{tag}` | {n_cell} "
                f"| {float(sl.get('hit_rate_at_5', 0.0)):.3f} "
                f"| {float(sl.get('recall_at_5', 0.0)):.3f} "
                f"| {float(sl.get('mrr', 0.0)):.3f} "
                f"| {float(sl.get('ndcg_at_10', 0.0)):.3f} "
                f"| {phr5_s} | {pr5_s} | {pmrr_s} |"
            )

    if diff.regressions:
        lines.extend(["", "#### Regressions", ""])
        for reg in diff.regressions:
            lines.append(f"- {reg}")

    if diff.bad_case_details:
        lines.extend(["", "#### Bad Cases (Final Mode)", ""])
        for bc in diff.bad_case_details[:10]:
            qid = bc.get("query_id", "?")
            ftype = bc.get("failure_type", "doc_miss")
            stage = bc.get("failure_stage", "unknown")
            expected = ", ".join(bc.get("expected_doc_ids", []))
            top5 = ", ".join(bc.get("rerank_top10", [])[:5])
            ranks = bc.get("stage_ranks")
            rank_str = ""
            if isinstance(ranks, dict) and ranks:
                compact = ", ".join(f"{k}={v if v is not None else '-'}" for k, v in ranks.items())
                rank_str = f" (ranks: {compact})"
            lines.append(
                f"- `{qid}` (`{ftype}` / `{stage}`): expected `[{expected}]`, got `[{top5}]`{rank_str}"
            )

    lines.append("")
    return "\n".join(lines)


@dataclass
class AgentEvalDiffResult:
    passed: bool
    tolerance: float
    citation_precision: float
    citation_precision_delta: float
    citation_recall: float
    citation_recall_delta: float
    verification_pass_rate: float
    verification_pass_rate_delta: float
    invalid_citation_rate: float
    invalid_citation_rate_delta: float
    route_accuracy: float | None = None
    route_accuracy_delta: float | None = None
    abstention_accuracy: float | None = None
    abstention_accuracy_delta: float | None = None
    numeric_accuracy: float | None = None
    numeric_accuracy_delta: float | None = None
    verifier_precision: float | None = None
    verifier_recall: float | None = None
    verifier_f1: float | None = None
    route_confusion: dict[str, dict[str, int]] = field(default_factory=dict)
    root_cause_counts: dict[str, int] = field(default_factory=dict)
    slice_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    bootstrap_cis: dict[str, BootstrapCI] = field(default_factory=dict)
    regressions: list[str] = field(default_factory=list)
    n_boot: int = 1000
    seed: int = 42


def _compute_agent_bootstrap_cis(
    cur: dict[str, Any],
    base: dict[str, Any],
    *,
    n_boot: int,
    seed: int,
) -> dict[str, BootstrapCI]:
    cur_items = cur.get("items")
    base_items = base.get("items")
    if not isinstance(cur_items, list) or not isinstance(base_items, list):
        return {}
    cur_by_id = {
        str(r["query_id"]): r for r in cur_items if isinstance(r, dict) and "query_id" in r
    }
    base_by_id = {
        str(r["query_id"]): r for r in base_items if isinstance(r, dict) and "query_id" in r
    }
    common = sorted(set(cur_by_id) & set(base_by_id))
    if not common:
        return {}

    fields: tuple[tuple[str, str, bool], ...] = (
        ("CitePrec", "citation_precision", False),
        ("CiteRec", "citation_recall", False),
        ("VerifyPass", "verification_passed", True),
        ("RouteAcc", "route_correct", True),
        ("AbstainAcc", "abstention_correct", True),
    )
    cis: dict[str, BootstrapCI] = {}
    for label, key, is_bool in fields:
        c_vals: list[float] = []
        b_vals: list[float] = []
        for qid in common:
            cv = cur_by_id[qid].get(key)
            bv = base_by_id[qid].get(key)
            if cv is not None and bv is not None:
                c_vals.append((1.0 if cv else 0.0) if is_bool else float(cv))
                b_vals.append((1.0 if bv else 0.0) if is_bool else float(bv))
        if c_vals:
            cis[label] = paired_bootstrap_ci(c_vals, b_vals, n_boot=n_boot, seed=seed)
    return cis


def compare_agent_eval_reports(
    current: dict[str, Any],
    baseline: dict[str, Any],
    *,
    tolerance: float = 0.02,
    min_verifier_f1: float = 0.95,
    n_boot: int = 1000,
    seed: int = 42,
) -> AgentEvalDiffResult:
    """Compare an ``AgentEvalReport`` dict against baseline with paired bootstrap 95% CIs."""
    cp = float(current.get("avg_citation_precision", 0.0))
    cr = float(current.get("avg_citation_recall", 0.0))
    vp = float(current.get("verification_pass_rate", 0.0))
    inv = float(current.get("invalid_citation_rate", 0.0))

    b_cp = float(baseline.get("avg_citation_precision", cp)) if baseline else cp
    b_cr = float(baseline.get("avg_citation_recall", cr)) if baseline else cr
    b_vp = float(baseline.get("verification_pass_rate", vp)) if baseline else vp
    b_inv = float(baseline.get("invalid_citation_rate", inv)) if baseline else inv

    d_cp = round(cp - b_cp, 4)
    d_cr = round(cr - b_cr, 4)
    d_vp = round(vp - b_vp, 4)
    d_inv = round(inv - b_inv, 4)

    def _opt_pair(key: str) -> tuple[float | None, float | None]:
        cv_raw = current.get(key)
        cv = float(cv_raw) if cv_raw is not None else None
        if not baseline:
            return cv, (0.0 if cv is not None else None)
        bv_raw = baseline.get(key)
        bv = float(bv_raw) if bv_raw is not None else None
        if cv is None or bv is None:
            return cv, None
        return cv, round(cv - bv, 4)

    route_acc, d_route = _opt_pair("route_accuracy")
    abst_acc, d_abst = _opt_pair("abstention_accuracy")
    num_acc, d_num = _opt_pair("avg_numeric_accuracy")

    raw_va = current.get("verifier_audit")
    va: dict[str, Any] = raw_va if isinstance(raw_va, dict) else {}
    v_prec = float(va["precision"]) if va.get("precision") is not None else None
    v_rec = float(va["recall"]) if va.get("recall") is not None else None
    v_f1 = float(va["f1"]) if va.get("f1") is not None else None

    cis = (
        _compute_agent_bootstrap_cis(current, baseline, n_boot=n_boot, seed=seed)
        if baseline
        else {}
    )
    if cis:
        ci_keys = list(cis.keys())
        q_vals = benjamini_hochberg_adjust([cis[k].p_value for k in ci_keys])
        for k, q_val in zip(ci_keys, q_vals, strict=True):
            old_ci = cis[k]
            cis[k] = old_ci.model_copy(
                update={
                    "p_value_fdr": round(q_val, 4),
                    "significant_fdr": (q_val < 0.05 and old_ci.significant),
                }
            )
    regressions: list[str] = []
    if baseline:
        for label, delta in (
            ("CitePrec", d_cp),
            ("CiteRec", d_cr),
            ("VerifyPass", d_vp),
            ("RouteAcc", d_route),
            ("AbstainAcc", d_abst),
            ("NumAcc", d_num),
        ):
            if delta is not None and delta < -tolerance:
                regressions.append(f"{label} regressed by {delta:+.3f} (tol={tolerance})")
        if d_inv > tolerance:
            regressions.append(f"InvalidCitationRate increased by {d_inv:+.3f} (tol={tolerance})")
    if v_f1 is not None and v_f1 < min_verifier_f1:
        regressions.append(
            f"Verifier audit F1={v_f1:.3f} below floor {min_verifier_f1:.3f} "
            f"(failed={va.get('failed_case_ids', [])})"
        )

    raw_rc = current.get("route_confusion")
    raw_root = current.get("root_cause_counts")
    raw_sl = current.get("slice_metrics")
    return AgentEvalDiffResult(
        passed=len(regressions) == 0,
        tolerance=tolerance,
        citation_precision=cp,
        citation_precision_delta=d_cp,
        citation_recall=cr,
        citation_recall_delta=d_cr,
        verification_pass_rate=vp,
        verification_pass_rate_delta=d_vp,
        invalid_citation_rate=inv,
        invalid_citation_rate_delta=d_inv,
        route_accuracy=route_acc,
        route_accuracy_delta=d_route,
        abstention_accuracy=abst_acc,
        abstention_accuracy_delta=d_abst,
        numeric_accuracy=num_acc,
        numeric_accuracy_delta=d_num,
        verifier_precision=v_prec,
        verifier_recall=v_rec,
        verifier_f1=v_f1,
        route_confusion=dict(raw_rc) if isinstance(raw_rc, dict) else {},
        root_cause_counts=dict(raw_root) if isinstance(raw_root, dict) else {},
        slice_metrics=dict(raw_sl) if isinstance(raw_sl, dict) else {},
        bootstrap_cis=cis,
        regressions=regressions,
        n_boot=n_boot,
        seed=seed,
    )


def format_agent_eval_diff_markdown(
    diff: AgentEvalDiffResult,
    *,
    title: str = "RAG Offline Agentic CI Eval-Diff Gate",
) -> str:
    status_badge = "PASS" if diff.passed else "FAIL (Regression Detected)"
    lines = [
        f"### {title} — **{status_badge}**",
        "",
        "| CitePrec (Δ) | CiteRec (Δ) | VerifyPass (Δ) | InvalidCite (Δ) | RouteAcc (Δ) | AbstainAcc (Δ) | Verifier P / R / F1 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    va_cell = (
        f"{diff.verifier_precision:.3f} / {diff.verifier_recall:.3f} / {diff.verifier_f1:.3f}"
        if (
            diff.verifier_precision is not None
            and diff.verifier_recall is not None
            and diff.verifier_f1 is not None
        )
        else "—"
    )
    lines.append(
        f"| {_fmt_cell(diff.citation_precision, diff.citation_precision_delta)} "
        f"| {_fmt_cell(diff.citation_recall, diff.citation_recall_delta)} "
        f"| {_fmt_cell(diff.verification_pass_rate, diff.verification_pass_rate_delta)} "
        f"| {_fmt_cell(diff.invalid_citation_rate, diff.invalid_citation_rate_delta)} "
        f"| {_fmt_opt_cell(diff.route_accuracy, diff.route_accuracy_delta)} "
        f"| {_fmt_opt_cell(diff.abstention_accuracy, diff.abstention_accuracy_delta)} "
        f"| {va_cell} |"
    )

    if diff.root_cause_counts:
        summary = ", ".join(f"`{k}`={v}" for k, v in sorted(diff.root_cause_counts.items()))
        lines.extend(["", f"**Root-Cause Breakdown:** {summary}"])

    if diff.route_confusion:
        lines.extend(
            [
                "",
                "#### Route Confusion Matrix (Expected → Predicted)",
                "",
                "| Expected \\ Predicted | `fast_rag` | `agentic` | `global_map_reduce` |",
                "| :--- | :---: | :---: | :---: |",
            ]
        )
        for exp_r in ("fast_rag", "agentic", "global_map_reduce"):
            row_map = diff.route_confusion.get(exp_r, {})
            if row_map:
                lines.append(
                    f"| `{exp_r}` | {int(row_map.get('fast_rag', 0))} "
                    f"| {int(row_map.get('agentic', 0))} "
                    f"| {int(row_map.get('global_map_reduce', 0))} |"
                )

    if diff.bootstrap_cis:
        cols = list(diff.bootstrap_cis.keys())
        lines.extend(
            [
                "",
                f"#### Paired Bootstrap 95% CIs (n_boot={diff.n_boot}, seed={diff.seed}; "
                "`*` = 95% CI excludes 0; `**` = BH-FDR q < 0.05; `low-N` = N < 15)",
                "",
                "| " + " | ".join(cols) + " |",
                "| " + " | ".join([":---:"] * len(cols)) + " |",
                "| " + " | ".join(_fmt_ci_cell(diff.bootstrap_cis[c]) for c in cols) + " |",
            ]
        )

    if diff.regressions:
        lines.extend(["", "#### Regressions", ""])
        for reg in diff.regressions:
            lines.append(f"- {reg}")

    lines.append("")
    return "\n".join(lines)


def load_reports_from_dir(reports_dir: Path, provider: str = "mock") -> dict[str, dict[str, Any]]:
    reports: dict[str, dict[str, Any]] = {}
    suffix = f"_{provider}.json"
    for fp in sorted(reports_dir.glob(f"eval_*{suffix}")):
        mode = fp.name.removeprefix("eval_").removesuffix(suffix)
        raw = json.loads(fp.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            reports[mode] = raw
    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare RAG evaluation reports against baseline.")
    parser.add_argument("--current", type=Path, required=True, help="Current JSON or reports dir")
    parser.add_argument("--baseline", type=Path, required=True, help="Baseline JSON or reports dir")
    parser.add_argument(
        "--provider", default="mock", help="Provider suffix when loading directories"
    )
    parser.add_argument("--tolerance", type=float, default=0.02, help="Allowed metric drop")
    parser.add_argument("--n-boot", type=int, default=1000, help="Bootstrap resamples")
    parser.add_argument("--seed", type=int, default=42, help="Bootstrap RNG seed")
    parser.add_argument("--markdown-out", type=Path, default=None, help="Optional Markdown file")
    args = parser.parse_args(argv)

    cur_data = (
        load_reports_from_dir(args.current, args.provider)
        if args.current.is_dir()
        else json.loads(args.current.read_text(encoding="utf-8"))
    )
    base_data = (
        load_reports_from_dir(args.baseline, args.provider)
        if args.baseline.is_dir()
        else json.loads(args.baseline.read_text(encoding="utf-8"))
    )

    diff = compare_eval_reports(
        cur_data,
        base_data,
        tolerance=args.tolerance,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    md = format_eval_diff_markdown(diff)
    print(md)
    if args.markdown_out:
        args.markdown_out.write_text(md, encoding="utf-8")
    return 0 if diff.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
