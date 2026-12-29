"""Reusable evaluation baseline diff engine, paired bootstrap CIs & Markdown reporter."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.evaluation.metrics import paired_bootstrap_ci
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
    phr5: float | None = None
    phr5_delta: float | None = None
    pr5: float | None = None
    pr5_delta: float | None = None
    pmrr: float | None = None
    pmrr_delta: float | None = None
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
        ("PHR@5", "passage_hr_at_5"),
        ("PR@5", "passage_recall_at_5"),
        ("P-MRR", "passage_mrr"),
    )
    cis: dict[str, BootstrapCI] = {}
    for label, field_name in metric_fields:
        c_vals: list[float] = []
        b_vals: list[float] = []
        for qid in common_ids:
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
        lat = float(cur.get("avg_latency_ms", 0.0))

        b_hr1 = _metric(base, "hit_rate_at_k", "HR@1", hr1)
        b_hr5 = _metric(base, "hit_rate_at_k", "HR@5", hr5)
        b_r5 = _metric(base, "recall_at_k", "R@5", r5)
        b_mrr = float(base.get("mrr", mrr))
        b_ndcg10 = float(base.get("ndcg_at_10", ndcg10))
        b_bad = int(base.get("bad_case_count", bad))

        d_hr1 = round(hr1 - b_hr1, 4)
        d_hr5 = round(hr5 - b_hr5, 4)
        d_r5 = round(r5 - b_r5, 4)
        d_mrr = round(mrr - b_mrr, 4)
        d_ndcg10 = round(ndcg10 - b_ndcg10, 4)
        d_bad = bad - b_bad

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
            if d_phr5 is not None:
                checked_deltas.append(("PHR@5", d_phr5))
            if d_pr5 is not None:
                checked_deltas.append(("PR@5", d_pr5))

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

        all_regressions.extend(mode_regs)
        raw_slices = cur.get("slice_metrics")
        slices = dict(raw_slices) if isinstance(raw_slices, dict) else {}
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
                phr5=phr5,
                phr5_delta=d_phr5,
                pr5=pr5,
                pr5_delta=d_pr5,
                pmrr=pmrr,
                pmrr_delta=d_pmrr,
                bootstrap_cis=boot_cis,
                slice_metrics=slices,
                regressions=mode_regs,
            )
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
    star = "*" if ci.significant else ""
    return f"{ci.mean_delta:+.3f} [{ci.ci_low:+.3f}, {ci.ci_high:+.3f}]{star}"


def format_eval_diff_markdown(
    diff: EvalDiffResult,
    *,
    title: str = "RAG Offline Eval-Diff Gate",
) -> str:
    status_badge = "PASS" if diff.passed else "FAIL (Regression Detected)"
    has_passages = any(m.phr5 is not None for m in diff.mode_diffs)

    header_cols = ["Mode", "HR@1 (Δ)", "HR@5 (Δ)", "R@5 (Δ)", "MRR (Δ)", "NDCG@10 (Δ)"]
    if has_passages:
        header_cols.extend(["PHR@5 (Δ)", "PR@5 (Δ)", "P-MRR (Δ)"])
    header_cols.extend(["Bad@5 (Δ)", "Latency (ms)"])

    align_cols = [":---"] + [":---:"] * (len(header_cols) - 1)
    lines = [
        f"### {title} — **{status_badge}**",
        "",
        "| " + " | ".join(header_cols) + " |",
        "| " + " | ".join(align_cols) + " |",
    ]
    for m in diff.mode_diffs:
        bad_delta = f"{m.bad_cases_delta:+d}" if m.bad_cases_delta != 0 else "0"
        row = [
            f"`{m.mode}`",
            _fmt_cell(m.hr1, m.hr1_delta),
            _fmt_cell(m.hr5, m.hr5_delta),
            _fmt_cell(m.r5, m.r5_delta),
            _fmt_cell(m.mrr, m.mrr_delta),
            _fmt_cell(m.ndcg10, m.ndcg10_delta),
        ]
        if has_passages:
            row.extend(
                [
                    _fmt_opt_cell(m.phr5, m.phr5_delta),
                    _fmt_opt_cell(m.pr5, m.pr5_delta),
                    _fmt_opt_cell(m.pmrr, m.pmrr_delta),
                ]
            )
        row.extend([f"{m.bad_cases} ({bad_delta})", f"{m.avg_latency_ms:.1f}"])
        lines.append("| " + " | ".join(row) + " |")

    if any(m.bootstrap_cis for m in diff.mode_diffs):
        ci_metrics = ["HR@5", "R@5", "MRR", "NDCG@10"]
        if any("PHR@5" in m.bootstrap_cis for m in diff.mode_diffs):
            ci_metrics.extend(["PHR@5", "PR@5"])
        lines.extend(
            [
                "",
                f"#### Paired Bootstrap 95% CIs (n_boot={diff.n_boot}, seed={diff.seed}; `*` = 95% CI excludes 0)",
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
                f"#### Slice Breakdown (`{final_mode.mode}`)",
                "",
                "| Slice | N | HR@5 | R@5 | MRR | NDCG@10 | PHR@5 | PR@5 | P-MRR |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for tag in sorted(final_mode.slice_metrics):
            sl = final_mode.slice_metrics[tag]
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
                f"| `{tag}` | {int(sl.get('query_count', 0))} "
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
            stage = bc.get("failure_stage", "unknown")
            expected = ", ".join(bc.get("expected_doc_ids", []))
            top5 = ", ".join(bc.get("rerank_top10", [])[:5])
            ranks = bc.get("stage_ranks")
            rank_str = ""
            if isinstance(ranks, dict) and ranks:
                compact = ", ".join(f"{k}={v if v is not None else '-'}" for k, v in ranks.items())
                rank_str = f" (ranks: {compact})"
            lines.append(
                f"- `{qid}` (`{stage}`): expected `[{expected}]`, got `[{top5}]`{rank_str}"
            )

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
