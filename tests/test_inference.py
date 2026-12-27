"""Unit tests for inference engine, financial ROI triage, and concept drift monitor."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.drift import DriftMonitor
from src.financial_triage import estimate_unlabeled_queue_exposure, evaluate_financial_impact
from src.inference import FraudTriageEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = PROJECT_ROOT / "data" / "sample_transactions.csv"


@pytest.fixture(scope="module")
def sample_df() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_CSV)


@pytest.fixture(scope="module")
def engine() -> FraudTriageEngine:
    return FraudTriageEngine()


def test_single_fraud_and_legit_scoring(engine: FraudTriageEngine, sample_df: pd.DataFrame) -> None:
    fraud_row = sample_df[sample_df["Class"] == 1].iloc[0].to_dict()
    legit_row = sample_df[sample_df["Class"] == 0].iloc[0].to_dict()

    fraud_out = engine.score_single(fraud_row, fpr_budget="0.1", top_k_features=5)
    legit_out = engine.score_single(legit_row, fpr_budget="0.1", top_k_features=5)

    assert fraud_out["gmm_score"] > legit_out["gmm_score"]
    assert len(fraud_out["top_contributing_features"]) == 5
    assert fraud_out["latency_ms"] >= 0.0
    assert fraud_out["risk_tier"] in {"CRITICAL_CONSENSUS", "HIGH_GMM_ALERT", "ELEVATED_AE_ONLY", "NORMAL"}


def test_batch_scoring_shapes_and_alert_counts(engine: FraudTriageEngine, sample_df: pd.DataFrame) -> None:
    scored, summary = engine.score_batch(sample_df, fpr_budget="0.1")
    assert len(scored) == len(sample_df)
    assert summary["n_transactions"] == len(sample_df)
    assert summary["gmm_alerts"] >= summary["consensus_alerts"] >= 0
    assert {"gmm_score", "ae_score", "risk_tier", "top_driver_feature"}.issubset(scored.columns)


def test_invalid_fpr_budget_raises(engine: FraudTriageEngine, sample_df: pd.DataFrame) -> None:
    row = sample_df.iloc[0].to_dict()
    with pytest.raises(ValueError, match="Unsupported fpr_budget"):
        engine.score_single(row, fpr_budget="2.5")


def test_financial_roi_math() -> None:
    amounts = np.array([100.0, 200.0, 50.0, 10.0])
    y_true = np.array([1, 1, 0, 0])
    alerts = np.array([1, 0, 1, 0])  # 1 TP ($100), 1 FP, 1 FN ($200)

    res = evaluate_financial_impact(amounts, y_true, alerts, review_cost=15.0)
    assert res["tp"] == 1
    assert res["fp"] == 1
    assert res["fn"] == 1
    assert res["fraud_prevented_usd"] == 100.0
    assert res["review_spend_usd"] == 30.0
    assert res["net_savings_usd"] == 70.0

    unlabeled = estimate_unlabeled_queue_exposure(amounts, alerts, review_cost=15.0)
    assert unlabeled["flagged_alerts"] == 2
    assert unlabeled["flagged_dollar_exposure_usd"] == 150.0


def test_drift_monitor_flags_synthetic_shift(engine: FraudTriageEngine, sample_df: pd.DataFrame) -> None:
    monitor = DriftMonitor()
    shifted = sample_df.copy()
    shifted["V14"] = shifted["V14"] - 2.0
    shifted["Amount"] = shifted["Amount"] * 3.0

    scored_shifted, _ = engine.score_batch(shifted)
    report = monitor.evaluate_batch(scored_shifted)

    assert report["overall_status"] == "DRIFT_ALERT"
    assert report["max_psi"] >= 0.20
    assert report["signals_checked"] == 8
