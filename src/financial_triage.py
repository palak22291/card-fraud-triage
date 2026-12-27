
"""
Dollar-Weighted Financial Triage & ROI Analysis Module.
Translates statistical anomaly alerts into business impact:
    Net Savings = sum(Amount of TP) - (Total Alerts * review_cost)
Supports both labeled backtesting (validation/test ROI optimization)
and unlabeled live batch exposure estimation for analyst queues.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def evaluate_financial_impact(
    amounts: np.ndarray | pd.Series,
    y_true: np.ndarray | pd.Series,
    alerts: np.ndarray | pd.Series,
    review_cost: float = 15.0,
) -> dict[str, Any]:
    """Compute dollar-weighted ROI metrics for a binary alert vector."""
    amt = np.asarray(amounts, dtype=np.float64)
    y = np.asarray(y_true, dtype=bool)
    flagged = np.asarray(alerts, dtype=bool)

    tp_mask = flagged & y
    fp_mask = flagged & ~y
    fn_mask = ~flagged & y

    n_tp = int(tp_mask.sum())
    n_fp = int(fp_mask.sum())
    n_fn = int(fn_mask.sum())
    n_alerts = n_tp + n_fp

    total_fraud_exposure = float(amt[y].sum())
    fraud_prevented = float(amt[tp_mask].sum())
    fraud_missed = float(amt[fn_mask].sum())
    total_review_cost = float(n_alerts * review_cost)

    net_savings = fraud_prevented - total_review_cost
    residual_loss = fraud_missed + total_review_cost
    dollar_capture_rate = (100.0 * fraud_prevented / total_fraud_exposure) if total_fraud_exposure > 0 else 0.0
    roi_multiple = (fraud_prevented / total_review_cost) if total_review_cost > 0 else 0.0

    return {
        "review_cost_usd": round(float(review_cost), 2),
        "alerts_total": n_alerts,
        "tp": n_tp,
        "fp": n_fp,
        "fn": n_fn,
        "total_fraud_exposure_usd": round(total_fraud_exposure, 2),
        "fraud_prevented_usd": round(fraud_prevented, 2),
        "fraud_missed_usd": round(fraud_missed, 2),
        "review_spend_usd": round(total_review_cost, 2),
        "net_savings_usd": round(net_savings, 2),
        "residual_loss_usd": round(residual_loss, 2),
        "dollar_capture_rate_pct": round(dollar_capture_rate, 2),
        "roi_multiple": round(roi_multiple, 2),
    }


def sweep_roi_curve(
    amounts: np.ndarray | pd.Series,
    y_true: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    review_cost: float = 15.0,
    quantiles: np.ndarray | None = None,
) -> pd.DataFrame:
    """Evaluate financial ROI across high-tail score cutoffs (95.0% to 99.98%)."""
    sc = np.asarray(scores, dtype=np.float64)
    if quantiles is None:
        quantiles = np.concatenate([
            np.linspace(0.950, 0.990, 20, endpoint=False),
            np.linspace(0.990, 0.9998, 40),
        ])

    rows = []
    seen_cutoffs = set()
    for q in quantiles:
        cutoff = float(np.quantile(sc, q))
        if cutoff in seen_cutoffs:
            continue
        seen_cutoffs.add(cutoff)
        metrics = evaluate_financial_impact(amounts, y_true, sc > cutoff, review_cost=review_cost)
        metrics["score_quantile"] = round(float(q), 5)
        metrics["cutoff"] = round(cutoff, 4)
        rows.append(metrics)

    return pd.DataFrame(rows)


def find_optimal_roi_cutoff(
    amounts: np.ndarray | pd.Series,
    y_true: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    review_cost: float = 15.0,
) -> dict[str, Any]:
    """Select the score cutoff that maximizes Net Financial Savings on a calibration split."""
    curve = sweep_roi_curve(amounts, y_true, scores, review_cost=review_cost)
    best_row = curve.sort_values(
        by=["net_savings_usd", "fraud_prevented_usd"],
        ascending=[False, False],
    ).iloc[0]
    return best_row.to_dict()


def estimate_unlabeled_queue_exposure(
    amounts: np.ndarray | pd.Series,
    alerts: np.ndarray | pd.Series,
    review_cost: float = 15.0,
) -> dict[str, Any]:
    """Summarize flagged dollar volume and analyst review budget for unlabeled live batches."""
    amt = np.asarray(amounts, dtype=np.float64)
    flagged = np.asarray(alerts, dtype=bool)
    n_alerts = int(flagged.sum())

    total_volume = float(amt.sum())
    flagged_volume = float(amt[flagged].sum())
    review_spend = float(n_alerts * review_cost)
    micro_alerts = int((flagged & (amt < review_cost)).sum())

    return {
        "total_batch_volume_usd": round(total_volume, 2),
        "flagged_alerts": n_alerts,
        "flagged_dollar_exposure_usd": round(flagged_volume, 2),
        "flagged_volume_share_pct": round(100.0 * flagged_volume / total_volume, 3) if total_volume > 0 else 0.0,
        "estimated_review_cost_usd": round(review_spend, 2),
        "micro_amount_alerts_below_review_cost": micro_alerts,
    }


