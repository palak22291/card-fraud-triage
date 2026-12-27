"""
Part 2 Preparation & Verification Script:
1. Computes frozen baseline distributions (10-bin PSI edges + 500-point KS grid)
   from deduplicated legitimate training data into configs/baseline_stats.json.
2. Evaluates Dollar-Weighted Financial ROI on held-out test.csv across FPR budgets
   and compares against a validation-selected profit-optimal cutoff.
3. Runs DriftMonitor on chronological test.csv AND a synthetic drift stress test.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.drift import DriftMonitor, MONITORED_FEATURES, MONITORED_SCORES
from src.financial_triage import evaluate_financial_impact, find_optimal_roi_cutoff
from src.inference import FraudTriageEngine

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
BASELINE_PATH = PROJECT_ROOT / "configs" / "baseline_stats.json"


def build_signal_profile(values: np.ndarray, signal_type: str, n_bins: int = 10) -> dict:
    clean = values[np.isfinite(values)].astype(np.float64)
    raw_edges = np.quantile(clean, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(raw_edges)
    if len(edges) < 3:
        edges = np.array([-np.inf, float(np.median(clean)), np.inf])
    else:
        edges[0] = -np.inf
        edges[-1] = np.inf

    counts, _ = np.histogram(clean, bins=edges)
    expected_probs = (counts / len(clean)).tolist()

    # Replace +/-inf with finite sentinels for clean JSON serialization
    json_edges = [None if not np.isfinite(x) else round(float(x), 6) for x in edges]
    ks_grid = np.quantile(clean, np.linspace(0.001, 0.999, 500))

    return {
        "signal_type": signal_type,
        "mean": round(float(np.mean(clean)), 6),
        "std": round(float(np.std(clean)), 6),
        "p50": round(float(np.median(clean)), 6),
        "p99": round(float(np.quantile(clean, 0.99)), 6),
        "bin_edges": json_edges,
        "expected_probs": [round(p, 6) for p in expected_probs],
        "ks_reference_grid": [round(float(x), 5) for x in ks_grid],
    }


def generate_baseline_stats(engine: FraudTriageEngine, val_df: pd.DataFrame) -> Path:
    train_df = pd.read_csv(PROCESSED_DIR / "train_legit_dedup.csv")
    val_legit_df = val_df[val_df["Class"] == 0].reset_index(drop=True)

    scored_val_legit, summary = engine.score_batch(val_legit_df)
    print(f"[OK] Scored {summary['n_transactions']:,} unseen legit validation rows in {summary['latency_ms']:.1f} ms")

    signals: dict[str, dict] = {}
    # Feature baselines from deduplicated training distribution
    for col in MONITORED_FEATURES:
        signals[col] = build_signal_profile(train_df[col].to_numpy(), signal_type="feature")
    # Score baselines from unseen legitimate validation rows (prevents in-sample optimism bias!)
    for col in MONITORED_SCORES:
        signals[col] = build_signal_profile(scored_val_legit[col].to_numpy(), signal_type="anomaly_score")

    payload = {
        "schema_version": "1.1.0",
        "feature_baseline_partition": "data/processed/train_legit_dedup.csv",
        "score_baseline_partition": "data/processed/val.csv (Class == 0)",
        "n_feature_baseline_rows": int(len(train_df)),
        "n_score_baseline_rows": int(len(scored_val_legit)),
        "psi_thresholds": {"stable_lt": 0.10, "watch_lt": 0.20, "drift_gte": 0.20},
        "signals": signals,
    }

    BASELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BASELINE_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    size_kb = BASELINE_PATH.stat().st_size / 1024
    print(f"[OK] Saved {BASELINE_PATH.relative_to(PROJECT_ROOT)} ({size_kb:.1f} KB)")
    return BASELINE_PATH


def run_financial_audit(engine: FraudTriageEngine, val_df: pd.DataFrame, test_df: pd.DataFrame) -> None:
    scored_val, _ = engine.score_batch(val_df)
    scored_test, _ = engine.score_batch(test_df)

    print("\n=== FINANCIAL ROI AUDIT ON HELD-OUT TEST SET (C_review = $15.00/alert) ===")
    rows = []
    for budget in ("0.1", "0.5", "1.0"):
        gmm_cut, ae_cut, _ = engine.get_cutoffs(budget)
        gmm_res = evaluate_financial_impact(
            scored_test["Amount"], scored_test["Class"], scored_test["gmm_score"] > gmm_cut, review_cost=15.0
        )
        ae_res = evaluate_financial_impact(
            scored_test["Amount"], scored_test["Class"], scored_test["ae_score"] > ae_cut, review_cost=15.0
        )
        rows.append({"Policy": f"GMM @ {budget}% Val FPR", **gmm_res})
        rows.append({"Policy": f"AE  @ {budget}% Val FPR", **ae_res})

    # Validation-selected profit-optimal GMM cutoff (strictly calibrated on val.csv!)
    best_val = find_optimal_roi_cutoff(
        scored_val["Amount"], scored_val["Class"], scored_val["gmm_score"], review_cost=15.0
    )
    opt_cutoff = float(best_val["cutoff"])
    opt_test = evaluate_financial_impact(
        scored_test["Amount"], scored_test["Class"], scored_test["gmm_score"] > opt_cutoff, review_cost=15.0
    )
    rows.append({"Policy": f"GMM ROI-Optimal (tau={opt_cutoff:.2f})", **opt_test})

    cols = [
        "Policy", "alerts_total", "tp", "fp", "fraud_prevented_usd",
        "review_spend_usd", "net_savings_usd", "dollar_capture_rate_pct", "roi_multiple",
    ]
    print(pd.DataFrame(rows)[cols].to_string(index=False))


def run_drift_audit(engine: FraudTriageEngine, test_df: pd.DataFrame) -> None:
    monitor = DriftMonitor(BASELINE_PATH)

    scored_test, _ = engine.score_batch(test_df)
    normal_report = monitor.evaluate_batch(scored_test)
    print("\n=== CONCEPT DRIFT REPORT: HELD-OUT CHRONOLOGICAL TEST STREAM ===")
    print(f"Overall Status: {normal_report['overall_status']} | Max PSI: {normal_report['max_psi']}")
    print(pd.DataFrame(normal_report["signals"])[["signal", "psi", "ks_stat", "status"]].to_string(index=False))

    # Synthetic stress test: simulate adversarial shift (+1.5 on V14, 2.5x Amount)
    drifted_df = test_df.sample(n=1000, random_state=42).copy()
    drifted_df["V14"] = drifted_df["V14"] - 1.5
    drifted_df["Amount"] = drifted_df["Amount"] * 2.5
    scored_drifted, _ = engine.score_batch(drifted_df)
    drift_report = monitor.evaluate_batch(scored_drifted)
    print("\n=== CONCEPT DRIFT STRESS TEST (SYNTHETIC SHIFT: V14 - 1.5, Amount x 2.5) ===")
    print(f"Overall Status: {drift_report['overall_status']} | Max PSI: {drift_report['max_psi']}")
    print(f"Recommendation: {drift_report['recommendation']}")


def main() -> None:
    engine = FraudTriageEngine()
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")
    

    generate_baseline_stats(engine,val_df)
    run_financial_audit(engine, val_df, test_df)
    run_drift_audit(engine, test_df)


if __name__ == "__main__":
    main()
