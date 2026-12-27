"""
Concept Drift & Input Stability Monitor (PSI + Kolmogorov-Smirnov).
Compares incoming transaction features and anomaly score distributions
against frozen baselines from configs/baseline_stats.json (derived strictly
from deduplicated legitimate training data).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE_PATH = PROJECT_ROOT / "configs" / "baseline_stats.json"

MONITORED_FEATURES = ["Amount", "V14", "V17", "V12", "V10", "V16"]
MONITORED_SCORES = ["gmm_score", "ae_score"]


def compute_psi(
    expected_probs: np.ndarray,
    bin_edges: np.ndarray,
    actual_values: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index against fixed baseline quantile bins."""
    counts, _ = np.histogram(actual_values, bins=bin_edges)
    actual_probs = counts.astype(np.float64) / max(len(actual_values), 1)

    e = np.clip(np.asarray(expected_probs, dtype=np.float64), eps, None)
    a = np.clip(actual_probs, eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def classify_psi(psi_value: float) -> str:
    if psi_value >= 0.20:
        return "DRIFT_ALERT"
    if psi_value >= 0.10:
        return "WATCH"
    return "STABLE"


class DriftMonitor:
    """Evaluates feature and anomaly-score distribution shift on incoming batches."""

    def __init__(self, baseline_path: str | Path = DEFAULT_BASELINE_PATH) -> None:
        self.baseline_path = Path(baseline_path).resolve()
        if not self.baseline_path.is_file():
            raise FileNotFoundError(
                f"Baseline stats not found at {self.baseline_path}. "
                "Run `python scripts/prepare_part2_artifacts.py` first."
            )
        with open(self.baseline_path, "r", encoding="utf-8") as f:
            self.baseline: dict[str, Any] = json.load(f)

    def evaluate_batch(self, scored_df: pd.DataFrame) -> dict[str, Any]:
        """Compute PSI and two-sample KS statistics across all available monitored signals."""
        signals_report: list[dict[str, Any]] = []

        for signal_name, ref in self.baseline["signals"].items():
            if signal_name not in scored_df.columns:
                continue

            incoming = scored_df[signal_name].to_numpy(dtype=np.float64)
            incoming = incoming[np.isfinite(incoming)]
            if len(incoming) == 0:
                continue

            edges = np.asarray(ref["bin_edges"], dtype=np.float64)
            edges[0] = -np.inf
            edges[-1] = np.inf
            expected_probs = np.asarray(ref["expected_probs"], dtype=np.float64)
            ref_quantiles = np.asarray(ref["ks_reference_grid"], dtype=np.float64)

            psi = compute_psi(expected_probs, edges, incoming)
            ks_res = ks_2samp(ref_quantiles, incoming)
            status = classify_psi(psi)

            signals_report.append({
                "signal": signal_name,
                "signal_type": ref["signal_type"],
                "psi": round(psi, 4),
                "ks_stat": round(float(ks_res.statistic), 4),
                "ks_p_value": round(float(ks_res.pvalue), 6),
                "baseline_mean": round(float(ref["mean"]), 4),
                "incoming_mean": round(float(np.mean(incoming)), 4),
                "status": status,
            })

        n_alert = sum(1 for r in signals_report if r["status"] == "DRIFT_ALERT")
        n_watch = sum(1 for r in signals_report if r["status"] == "WATCH")
        max_psi = max((r["psi"] for r in signals_report), default=0.0)

        if n_alert > 0:
            overall_status = "DRIFT_ALERT"
            recommendation = "Significant distribution shift detected (PSI >= 0.20). Recalibrate thresholds or retrain."
        elif n_watch > 0:
            overall_status = "WATCH"
            recommendation = "Moderate distribution shift detected (0.10 <= PSI < 0.20). Continue monitoring."
        else:
            overall_status = "STABLE"
            recommendation = "Incoming batch aligns with training baseline. No action required."

        return {
            "n_transactions": int(len(scored_df)),
            "overall_status": overall_status,
            "recommendation": recommendation,
            "max_psi": round(max_psi, 4),
            "signals_checked": len(signals_report),
            "drift_alert_count": n_alert,
            "watch_count": n_watch,
            "signals": signals_report,
        }
