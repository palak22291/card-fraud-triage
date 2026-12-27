"""Integration tests for FastAPI endpoints using FastAPI TestClient."""

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import app
from src.preprocess import FEATURE_COLS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_CSV = PROJECT_ROOT / "data" / "sample_transactions.csv"


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def sample_df() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_CSV)


def test_health_endpoint(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["models_loaded"] is True
    assert "0.1" in body["gmm_cutoffs"]


def test_score_single_endpoint(client: TestClient, sample_df: pd.DataFrame) -> None:
    fraud_features = sample_df[sample_df["Class"] == 1][FEATURE_COLS].iloc[0].to_dict()
    resp = client.post("/score", json={"features": fraud_features, "fpr_budget": "0.1"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["gmm_alert"] is True
    assert len(body["top_contributing_features"]) == 5


def test_score_rejects_invalid_payload(client: TestClient, sample_df: pd.DataFrame) -> None:
    bad_features = sample_df[FEATURE_COLS].iloc[0].to_dict()
    bad_features["Amount"] = -50.0  # Violates ge=0.0 constraint
    resp = client.post("/score", json={"features": bad_features})
    assert resp.status_code == 422


def test_triage_batch_labeled_and_unlabeled(client: TestClient, sample_df: pd.DataFrame) -> None:
    # 1. Labeled batch -> returns labeled_financial_roi
    labeled_rows = sample_df.head(50)[["tx_id", *FEATURE_COLS, "Class"]].to_dict(orient="records")
    resp = client.post(
        "/triage-batch",
        json={"transactions": labeled_rows, "fpr_budget": "0.1", "review_cost": 15.0, "top_k_queue": 10},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["summary"]["n_transactions"] == 50
    assert body["labeled_financial_roi"] is not None
    assert len(body["top_alerts"]) == 10
    assert "overall_status" in body["drift_report"]

    # 2. Unlabeled batch -> labeled_financial_roi is None, queue_exposure still present
    unlabeled_rows = sample_df.head(30)[FEATURE_COLS].to_dict(orient="records")
    resp2 = client.post("/triage-batch", json={"transactions": unlabeled_rows})
    assert resp2.status_code == 200
    body2 = resp2.json()
    assert body2["labeled_financial_roi"] is None
    assert body2["queue_exposure"]["total_batch_volume_usd"] >= 0.0
