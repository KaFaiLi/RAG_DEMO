"""Reusable evaluation baseline diff engine & Markdown reporter for RAG_DEMO."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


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
    regressions: list[str] = field(default_factory=list)


@dataclass
class EvalDiffResult:
    passed: bool
    tolerance: float
    mode_diffs: list[ModeDiff]
    regressions: list[str]
    bad_case_details: list[dict[str, Any]] = field(default_factory=list)


def _metric(report: dict[str, Any], section: str, key: str, default: float = 0.0) -> float:
    nested = report.get(section)
    if isinstance(nested, dict) and key in nested:
        return float(nested[key])
    return default


def compare_eval_reports(
    current: dict[str, dict[str, Any]],
    baseline: dict[str, dict[str, Any]],
    *,
    tolerance: float = 0.02,
    bad_case_details: list[dict[str, Any]] | None = None,
) -> EvalDiffResult:
    """Compare per-mode ``EvalReport`` dicts against baseline and flag regressions."""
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

        mode_regs: list[str] = []
        if base:
            for label, delta in (
                ("HR@5", d_hr5),
                ("R@5", d_r5),
                ("MRR", d_mrr),
                ("NDCG@10", d_ndcg10),
            ):
                if delta < -tolerance:
                    mode_regs.append(f"{mode}: {label} regressed by {delta:+.3f} (tol={tolerance})")
            if d_bad > 0:
                mode_regs.append(f"{mode}: Bad@5 increased by +{d_bad} ({b_bad} -> {bad})")

        all_regressions.extend(mode_regs)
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
                regressions=mode_regs,
            )
        )

    return EvalDiffResult(
        passed=len(all_regressions) == 0,
        tolerance=tolerance,
        mode_diffs=mode_diffs,
        regressions=all_regressions,
        bad_case_details=list(bad_case_details or []),
    )


def _fmt_cell(val: float, delta: float) -> str:
    sign = f"{delta:+.3f}" if abs(delta) >= 0.0005 else "0.000"
    return f"{val:.3f} ({sign})"


def format_eval_diff_markdown(
    diff: EvalDiffResult,
    *,
    title: str = "RAG Offline Eval-Diff Gate",
) -> str:
    status_badge = "PASS" if diff.passed else "FAIL (Regression Detected)"
    lines = [
        f"### {title} — **{status_badge}**",
        "",
        "| Mode | HR@1 (Δ) | HR@5 (Δ) | R@5 (Δ) | MRR (Δ) | NDCG@10 (Δ) | Bad@5 (Δ) | Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in diff.mode_diffs:
        bad_delta = f"{m.bad_cases_delta:+d}" if m.bad_cases_delta != 0 else "0"
        lines.append(
            f"| `{m.mode}` "
            f"| {_fmt_cell(m.hr1, m.hr1_delta)} "
            f"| {_fmt_cell(m.hr5, m.hr5_delta)} "
            f"| {_fmt_cell(m.r5, m.r5_delta)} "
            f"| {_fmt_cell(m.mrr, m.mrr_delta)} "
            f"| {_fmt_cell(m.ndcg10, m.ndcg10_delta)} "
            f"| {m.bad_cases} ({bad_delta}) "
            f"| {m.avg_latency_ms:.1f} |"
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
            top5 = ", ".join(bc.get("retrieved_top5", []))
            lines.append(f"- `{qid}` (`{stage}`): expected `[{expected}]`, got `[{top5}]`")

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

    diff = compare_eval_reports(cur_data, base_data, tolerance=args.tolerance)
    md = format_eval_diff_markdown(diff)
    print(md)
    if args.markdown_out:
        args.markdown_out.write_text(md, encoding="utf-8")
    return 0 if diff.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
