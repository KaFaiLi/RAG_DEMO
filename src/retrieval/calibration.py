"""Score calibration (Platt scaling), calibration diagnostics & selective-prediction curves."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path

import numpy as np
from pydantic import BaseModel

from src.schemas import CalibrationMetrics, RiskCoveragePoint

logger = logging.getLogger(__name__)

DEFAULT_RISK_COVERAGE_THRESHOLDS: tuple[float, ...] = (
    0.0,
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
    1.0,
)


def _stable_sigmoid(z: float) -> float:
    """Numerically stable scalar logistic sigmoid mapping ``(-inf, +inf) -> [0, 1]``."""
    if math.isnan(z):
        return 0.0
    if z >= 0.0:
        if z > 500.0:
            return 1.0
        return 1.0 / (1.0 + math.exp(-z))
    if z < -500.0:
        return 0.0
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def _stable_sigmoid_array(z: np.ndarray) -> np.ndarray:
    """Numerically stable vectorized logistic sigmoid."""
    z_clipped = np.clip(z, -500.0, 500.0)
    pos_mask = z_clipped >= 0.0
    out = np.empty_like(z_clipped, dtype=np.float64)
    out[pos_mask] = 1.0 / (1.0 + np.exp(-z_clipped[pos_mask]))
    exp_neg = np.exp(z_clipped[~pos_mask])
    out[~pos_mask] = exp_neg / (1.0 + exp_neg)
    return out


def _validate_same_length(a: Sequence[object], b: Sequence[object], names: str) -> None:
    if len(a) != len(b):
        raise ValueError(f"{names} must have equal length (got {len(a)} vs {len(b)})")


class PlattCalibrator(BaseModel):
    """Monotonic logistic (Platt) score calibrator mapping base scores to probabilities."""

    provider: str
    scale: float = 1.0
    bias: float = 0.0
    fitted_on_n: int = 0
    ece_before: float | None = None
    ece_after: float | None = None
    brier_before: float | None = None
    brier_after: float | None = None

    def predict_one(self, score: float) -> float:
        """Map a single score through ``sigmoid(scale * score + bias)``."""
        return _stable_sigmoid(self.scale * float(score) + self.bias)

    def predict_many(self, scores: Sequence[float]) -> list[float]:
        """Map a sequence of scores into calibrated probabilities in ``[0.0, 1.0]``."""
        return [self.predict_one(s) for s in scores]

    def save(self, path: str | Path) -> None:
        """Persist calibrator parameters to a JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> PlattCalibrator:
        """Load a single ``PlattCalibrator`` from a JSON file."""
        source = Path(path)
        return cls.model_validate_json(source.read_text(encoding="utf-8"))


def load_calibrator_for_provider(path: str | Path, provider: str) -> PlattCalibrator | None:
    """Load a ``PlattCalibrator`` for ``provider`` from either a single-object or bundle JSON.

    Returns ``None`` cleanly if ``path`` does not exist, cannot be parsed, or does not contain
    a matching entry for ``provider`` (or ``"generic"`` fallback).
    """
    source = Path(path)
    if not source.is_file():
        logger.debug("Calibration file does not exist: %s", source)
        return None

    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("Failed to read calibration file '%s': %s", source, exc)
        return None

    if not isinstance(raw, dict):
        logger.warning("Calibration file '%s' must contain a JSON object.", source)
        return None

    # Format 1: single PlattCalibrator JSON object
    if isinstance(raw.get("provider"), str):
        try:
            cal = PlattCalibrator.model_validate(raw)
        except ValueError as exc:
            logger.warning("Invalid PlattCalibrator payload in '%s': %s", source, exc)
            return None
        if cal.provider in {provider, "generic"}:
            return cal
        return None

    # Format 2: multi-provider bundle dict (top-level or under "calibrators")
    calibrators_obj = raw.get("calibrators")
    bundle = calibrators_obj if isinstance(calibrators_obj, dict) else raw
    for key in (provider, "generic"):
        entry = bundle.get(key)
        if isinstance(entry, dict):
            payload = dict(entry)
            payload.setdefault("provider", key)
            try:
                return PlattCalibrator.model_validate(payload)
            except ValueError as exc:
                logger.warning("Invalid PlattCalibrator entry '%s' in '%s': %s", key, source, exc)
                return None

    return None


def compute_ece(
    probs: Sequence[float],
    labels: Sequence[int | bool],
    *,
    n_bins: int = 10,
) -> float:
    """Compute equal-width-bin Expected Calibration Error (ECE) in ``[0.0, 1.0]``."""
    _validate_same_length(probs, labels, "probs and labels")
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1 (got {n_bins})")
    n = len(probs)
    if n == 0:
        return 0.0

    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    y = np.asarray([1.0 if bool(v) else 0.0 for v in labels], dtype=np.float64)
    bin_indices = np.minimum(n_bins - 1, np.floor(p * n_bins).astype(np.int64))

    ece = 0.0
    for b in range(n_bins):
        mask = bin_indices == b
        count = int(np.sum(mask))
        if count == 0:
            continue
        avg_conf = float(np.mean(p[mask]))
        avg_acc = float(np.mean(y[mask]))
        ece += (count / n) * abs(avg_acc - avg_conf)
    return float(max(0.0, min(1.0, ece)))


def compute_brier_score(
    probs: Sequence[float],
    labels: Sequence[int | bool],
) -> float:
    """Compute Brier score ``mean((p - y)^2)``. Returns ``0.0`` if empty."""
    _validate_same_length(probs, labels, "probs and labels")
    if not probs:
        return 0.0
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray([1.0 if bool(v) else 0.0 for v in labels], dtype=np.float64)
    return float(np.mean((p - y) ** 2))


def compute_auroc(
    scores: Sequence[float],
    labels: Sequence[int | bool],
) -> float | None:
    """Exact tie-aware Mann-Whitney U / rank-sum AUROC in ``[0.0, 1.0]``.

    Returns ``None`` when inputs are empty or all labels belong to a single class.
    """
    _validate_same_length(scores, labels, "scores and labels")
    n = len(scores)
    if n == 0:
        return None

    y_bool = [bool(v) for v in labels]
    n_pos = sum(1 for v in y_bool if v)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    order = sorted(range(n), key=lambda idx: float(scores[idx]))
    rank_sum_pos = 0.0
    i = 0
    while i < n:
        s_val = float(scores[order[i]])
        j = i + 1
        while j < n and float(scores[order[j]]) == s_val:
            j += 1
        # 1-based average rank for tied block [i, j)
        avg_rank = 0.5 * ((i + 1) + j)
        pos_in_block = sum(1 for k in range(i, j) if y_bool[order[k]])
        rank_sum_pos += avg_rank * pos_in_block
        i = j

    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    auroc = u_stat / (n_pos * n_neg)
    return float(max(0.0, min(1.0, auroc)))


def compute_pr_auc(
    scores: Sequence[float],
    labels: Sequence[int | bool],
) -> float | None:
    """Exact tie-safe Average Precision (area under precision-recall curve).

    Groups identical scores at a single threshold step so result is invariant to input ordering
    of tied items. Returns ``None`` if empty or if there are no positive labels.
    """
    _validate_same_length(scores, labels, "scores and labels")
    n = len(scores)
    if n == 0:
        return None

    y_bool = [bool(v) for v in labels]
    n_pos = sum(1 for v in y_bool if v)
    if n_pos == 0:
        return None

    order = sorted(range(n), key=lambda idx: float(scores[idx]), reverse=True)
    ap = 0.0
    cum_tp = 0
    cum_total = 0
    i = 0
    while i < n:
        s_val = float(scores[order[i]])
        j = i + 1
        while j < n and float(scores[order[j]]) == s_val:
            j += 1
        block_pos = sum(1 for k in range(i, j) if y_bool[order[k]])
        cum_tp += block_pos
        cum_total += j - i
        if block_pos > 0:
            precision = cum_tp / cum_total
            delta_recall = block_pos / n_pos
            ap += precision * delta_recall
        i = j

    return float(max(0.0, min(1.0, ap)))


def _evaluate_threshold(
    scores: Sequence[float],
    answerable: Sequence[bool],
    threshold: float,
    n_ans: int,
    n_unans: int,
) -> RiskCoveragePoint:
    n_total = len(scores)
    n_answered = 0
    n_ans_answered = 0
    n_unans_rejected = 0
    for s, is_ans in zip(scores, answerable, strict=True):
        if s >= threshold:
            n_answered += 1
            if is_ans:
                n_ans_answered += 1
        elif not is_ans:
            n_unans_rejected += 1

    coverage = n_answered / n_total
    answerable_recall = (n_ans_answered / n_ans) if n_ans > 0 else 1.0
    unanswerable_rejection = (n_unans_rejected / n_unans) if n_unans > 0 else 1.0
    n_unans_answered = n_unans - n_unans_rejected
    selective_risk = (n_unans_answered / n_answered) if n_answered > 0 else 0.0
    return RiskCoveragePoint(
        threshold=float(threshold),
        coverage=float(coverage),
        answerable_recall=float(answerable_recall),
        unanswerable_rejection=float(unanswerable_rejection),
        selective_risk=float(selective_risk),
    )


def compute_risk_coverage_curve(
    top1_scores: Sequence[float],
    is_answerable: Sequence[bool],
    *,
    thresholds: Sequence[float] | None = None,
) -> tuple[list[RiskCoveragePoint], float | None]:
    """Compute selective-prediction risk-coverage points and Youden's J optimal threshold."""
    _validate_same_length(top1_scores, is_answerable, "top1_scores and is_answerable")
    n_total = len(top1_scores)
    if n_total == 0:
        return [], None

    scores_f = [float(s) for s in top1_scores]
    ans_b = [bool(a) for a in is_answerable]
    n_ans = sum(1 for a in ans_b if a)
    n_unans = n_total - n_ans

    eval_thresholds = (
        sorted({float(t) for t in thresholds})
        if thresholds is not None
        else list(DEFAULT_RISK_COVERAGE_THRESHOLDS)
    )
    curve = [
        _evaluate_threshold(scores_f, ans_b, t, n_ans=n_ans, n_unans=n_unans)
        for t in eval_thresholds
    ]

    if n_ans == 0 or n_unans == 0:
        return curve, None

    unique_scores = sorted(set(scores_f))
    candidate_thresholds: list[float] = [min(0.0, unique_scores[0])]
    for left, right in pairwise(unique_scores):
        candidate_thresholds.append(0.5 * (left + right))

    best_threshold: float | None = None
    best_key: tuple[float, float, float] | None = None
    for cand_t in candidate_thresholds:
        pt = _evaluate_threshold(scores_f, ans_b, cand_t, n_ans=n_ans, n_unans=n_unans)
        youden_j = pt.answerable_recall + pt.unanswerable_rejection - 1.0
        # Maximize Youden's J, tie-break by higher answerable_recall, then lower threshold.
        key = (round(youden_j, 12), round(pt.answerable_recall, 12), -cand_t)
        if best_key is None or key > best_key:
            best_key = key
            best_threshold = float(cand_t)

    return curve, best_threshold


def fit_platt_calibrator(
    scores: Sequence[float],
    labels: Sequence[int | bool],
    *,
    provider: str = "generic",
    l2: float = 1e-2,
    max_iter: int = 100,
    tol: float = 1e-7,
) -> PlattCalibrator:
    """Fit a deterministic L2-regularized monotonic Platt calibrator via damped Newton-Raphson.

    Uses Platt Laplace-smoothed targets so linearly separable datasets converge cleanly without
    exploding weights, and enforces ``scale >= 0.0`` (monotonically non-decreasing relevance).
    """
    _validate_same_length(scores, labels, "scores and labels")
    if l2 < 0.0:
        raise ValueError(f"l2 must be >= 0.0 (got {l2})")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1 (got {max_iter})")

    n = len(scores)
    if n == 0:
        return PlattCalibrator(provider=provider, scale=1.0, bias=0.0, fitted_on_n=0)

    x = np.asarray(scores, dtype=np.float64)
    y = np.asarray([1.0 if bool(v) else 0.0 for v in labels], dtype=np.float64)
    pre_probs = np.clip(x, 0.0, 1.0).tolist()
    ece_before = compute_ece(pre_probs, labels)
    brier_before = compute_brier_score(pre_probs, labels)

    n_pos = float(np.sum(y))
    n_neg = float(n) - n_pos
    t_pos = (n_pos + 1.0) / (n_pos + 2.0)
    t_neg = 1.0 / (n_neg + 2.0)
    targets = np.where(y > 0.5, t_pos, t_neg)
    mean_t = float(np.clip(np.mean(targets), 1e-12, 1.0 - 1e-12))
    prior_bias = math.log(mean_t / (1.0 - mean_t))

    x_std_dev = float(np.std(x))
    if n_pos == 0.0 or n_neg == 0.0 or x_std_dev < 1e-12:
        cal = PlattCalibrator(
            provider=provider,
            scale=0.0,
            bias=prior_bias,
            fitted_on_n=n,
            ece_before=ece_before,
            brier_before=brier_before,
        )
        post_probs = cal.predict_many(scores)
        return cal.model_copy(
            update={
                "ece_after": compute_ece(post_probs, labels),
                "brier_after": compute_brier_score(post_probs, labels),
            }
        )

    x_mean = float(np.mean(x))
    x_norm = (x - x_mean) / x_std_dev

    a = 0.0
    b = prior_bias

    def _loss(cur_a: float, cur_b: float) -> float:
        z = cur_a * x_norm + cur_b
        nll = float(np.sum(np.logaddexp(0.0, z) - targets * z))
        return nll + 0.5 * l2 * cur_a * cur_a

    cur_loss = _loss(a, b)
    for _ in range(max_iter):
        z = a * x_norm + b
        p = _stable_sigmoid_array(z)
        diff = p - targets
        g_a = float(np.dot(diff, x_norm)) + l2 * a
        g_b = float(np.sum(diff))
        if max(abs(g_a), abs(g_b)) < tol:
            break

        w = p * (1.0 - p)
        h_aa = float(np.dot(w, x_norm * x_norm)) + l2 + 1e-10
        h_ab = float(np.dot(w, x_norm))
        h_bb = float(np.sum(w)) + 1e-10

        det = h_aa * h_bb - h_ab * h_ab
        if det <= 1e-18:
            # Levenberg-Marquardt damping fallback for near-singular Hessians
            h_aa += 1e-4
            h_bb += 1e-4
            det = h_aa * h_bb - h_ab * h_ab

        d_a = -(h_bb * g_a - h_ab * g_b) / det
        d_b = -(-h_ab * g_a + h_aa * g_b) / det
        directional = g_a * d_a + g_b * d_b
        if directional >= 0.0:
            d_a, d_b = -g_a, -g_b
            directional = -(g_a * g_a + g_b * g_b)

        step = 1.0
        accepted = False
        while step >= 1e-12:
            cand_a = a + step * d_a
            cand_b = b + step * d_b
            cand_loss = _loss(cand_a, cand_b)
            if cand_loss <= cur_loss + 1e-4 * step * directional:
                a, b, cur_loss = cand_a, cand_b, cand_loss
                accepted = True
                break
            step *= 0.5

        if not accepted or max(abs(step * d_a), abs(step * d_b)) < tol:
            break

    # Convexity guarantees that if unconstrained slope flips negative, the constrained
    # optimum under scale >= 0 lies on the boundary scale = 0, bias = logit(mean(targets)).
    if a < 0.0:
        scale = 0.0
        bias = prior_bias
    else:
        scale = a / x_std_dev
        bias = b - (a * x_mean) / x_std_dev

    cal = PlattCalibrator(
        provider=provider,
        scale=float(scale),
        bias=float(bias),
        fitted_on_n=n,
        ece_before=ece_before,
        brier_before=brier_before,
    )
    post_probs = cal.predict_many(scores)
    return cal.model_copy(
        update={
            "ece_after": compute_ece(post_probs, labels),
            "brier_after": compute_brier_score(post_probs, labels),
        }
    )


def compute_calibration_metrics(
    *,
    hit_scores: Sequence[float],
    hit_labels: Sequence[int | bool],
    top1_scores: Sequence[float] = (),
    is_answerable: Sequence[bool] = (),
    n_bins: int = 10,
) -> CalibrationMetrics | None:
    """Aggregate hit calibration (ECE, Brier, AUROC, PR-AUC) and answerability risk-coverage."""
    _validate_same_length(hit_scores, hit_labels, "hit_scores and hit_labels")
    _validate_same_length(top1_scores, is_answerable, "top1_scores and is_answerable")
    if not hit_scores:
        return None

    clipped_probs = [max(0.0, min(1.0, float(s))) for s in hit_scores]
    ece = compute_ece(clipped_probs, hit_labels, n_bins=n_bins)
    brier = compute_brier_score(clipped_probs, hit_labels)
    hit_auroc = compute_auroc(hit_scores, hit_labels)
    hit_pr_auc = compute_pr_auc(hit_scores, hit_labels)

    if top1_scores:
        answerability_auroc = compute_auroc(top1_scores, is_answerable)
        curve, optimal_threshold = compute_risk_coverage_curve(top1_scores, is_answerable)
    else:
        answerability_auroc = None
        curve = []
        optimal_threshold = None

    return CalibrationMetrics(
        ece=ece,
        brier_score=brier,
        hit_auroc=hit_auroc,
        hit_pr_auc=hit_pr_auc,
        answerability_auroc=answerability_auroc,
        optimal_abstention_threshold=optimal_threshold,
        n_scored_hits=len(hit_scores),
        risk_coverage_curve=curve,
    )
