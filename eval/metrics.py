"""Evaluation Metrics Suite for EQlizer v3.1 (constraints.md §5 & §6).

Includes:
- Concordance Correlation Coefficient (CCC) for Arousal & Valence
- Unweighted Average Recall (UAR) & per-class recall
- Speaker-level cluster bootstrap confidence intervals (never inflated clip-level CIs!)
- Krippendorff's alpha (interval for A/V, nominal for discrete states)
- Alert Precision & Break-Even ROI Sensitivity Calculator
"""
from __future__ import annotations

import numpy as np


def concordance_correlation_coefficient(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if len(yt) < 2:
        return 0.0
    mu_t, mu_p = np.mean(yt), np.mean(yp)
    var_t, var_p = np.var(yt), np.var(yp)
    cov = np.mean((yt - mu_t) * (yp - mu_p))
    denom = var_t + var_p + (mu_t - mu_p) ** 2
    return float((2.0 * cov) / denom) if denom > 1e-12 else 0.0


def unweighted_average_recall(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 5) -> tuple[float, dict[int, float]]:
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    per_cls: dict[int, float] = {}
    recalls = []
    for c in range(n_classes):
        mask = yt == c
        if np.any(mask):
            rec = float(np.mean(yp[mask] == c))
            per_cls[c] = rec
            recalls.append(rec)
    uar = float(np.mean(recalls)) if recalls else 0.0
    return uar, per_cls


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Top-label Expected Calibration Error (ECE) over probability simplex."""
    p = np.asarray(probs, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.int64)
    if len(yt) == 0:
        return 0.0
    conf = np.max(p, axis=1)
    pred = np.argmax(p, axis=1)
    acc = (pred == yt).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(yt))
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n) * abs(float(np.mean(acc[mask])) - float(np.mean(conf[mask])))
    return float(ece)


def speaker_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    speaker_ids: np.ndarray,
    metric_fn,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Cluster bootstrap resampling whole speakers so effective N = speakers, not clips."""
    rng = np.random.default_rng(seed)
    uniq_spk = np.unique(speaker_ids)
    point = float(metric_fn(y_true, y_pred))
    if len(uniq_spk) < 2:
        return point, point, point

    spk_to_idx = {s: np.flatnonzero(speaker_ids == s) for s in uniq_spk}
    vals = []
    for _ in range(n_boot):
        sampled = rng.choice(uniq_spk, size=len(uniq_spk), replace=True)
        idx = np.concatenate([spk_to_idx[s] for s in sampled])
        vals.append(float(metric_fn(y_true[idx], y_pred[idx])))
    lo = float(np.percentile(vals, 100.0 * (1.0 - ci) / 2.0))
    hi = float(np.percentile(vals, 100.0 * (1.0 + ci) / 2.0))
    return point, lo, hi


def krippendorff_alpha(ratings: np.ndarray, level: str = "interval") -> float:
    """Compute Krippendorff's alpha for matrix shape (n_raters, n_items); NaN = missing."""
    data = np.asarray(ratings, dtype=np.float64)
    n_raters, n_items = data.shape
    num_obs = 0.0
    num_expected = 0.0

    # Observed disagreement Do
    pair_count = 0.0
    all_vals = []
    for j in range(n_items):
        col = data[:, j]
        col = col[np.isfinite(col)]
        m_j = len(col)
        if m_j < 2:
            continue
        all_vals.append(col)
        diff_mat = col[:, None] - col[None, :]
        dist = (diff_mat ** 2) if level == "interval" else (diff_mat != 0).astype(np.float64)
        num_obs += float(np.sum(dist)) / (m_j - 1)
        pair_count += m_j

    if pair_count < 2 or not all_vals:
        return 0.0
    pooled = np.concatenate(all_vals)
    n_tot = len(pooled)
    diff_all = pooled[:, None] - pooled[None, :]
    dist_all = (diff_all ** 2) if level == "interval" else (diff_all != 0).astype(np.float64)
    d_o = num_obs / pair_count
    d_e = float(np.sum(dist_all)) / (n_tot * (n_tot - 1))
    return float(1.0 - d_o / d_e) if d_e > 1e-12 else 1.0


def compute_bfsi_roi_economics(
    n_calls: int = 10_000,
    distress_prevalence: float = 0.015,
    recall: float = 0.80,
    call_far: float = 0.08,
    r_prevent: float = 0.10,
    ombudsman_cost_inr: float = 20_000.0,
    qa_savings_inr: float = 35_000.0,
    review_minutes: float = 4.0,
    agent_cost_per_min_inr: float = 12.0,
) -> dict[str, float]:
    """Explicit transparent unit economics + alert precision & break-even calculator."""
    n_distress = n_calls * distress_prevalence
    n_non_distress = n_calls - n_distress
    tp = n_distress * recall
    fp = n_non_distress * call_far
    precision = tp / max(tp + fp, 1e-9)
    review_cost = fp * review_minutes * agent_cost_per_min_inr
    escalation_savings = tp * r_prevent * ombudsman_cost_inr
    net_value = escalation_savings + qa_savings_inr - review_cost
    breakeven_loss_per_tp = review_cost / max(tp, 1e-9)
    breakeven_r_prevent = breakeven_loss_per_tp / max(ombudsman_cost_inr, 1e-9)
    return {
        "true_catches": round(tp, 1),
        "false_handoffs": round(fp, 1),
        "alert_precision_pct": round(100.0 * precision, 2),
        "escalation_savings_inr": round(escalation_savings, 2),
        "false_handoff_review_cost_inr": round(review_cost, 2),
        "net_value_inr": round(net_value, 2),
        "breakeven_inr_per_true_catch": round(breakeven_loss_per_tp, 2),
        "breakeven_r_prevent_pct": round(100.0 * breakeven_r_prevent, 2),
    }
