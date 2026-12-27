
"""Pydantic v2 request and response schemas for the Card-Fraud Triage API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class TransactionFeatures(BaseModel):
    V1: float
    V2: float
    V3: float
    V4: float
    V5: float
    V6: float
    V7: float
    V8: float
    V9: float
    V10: float
    V11: float
    V12: float
    V13: float
    V14: float
    V15: float
    V16: float
    V17: float
    V18: float
    V19: float
    V20: float
    V21: float
    V22: float
    V23: float
    V24: float
    V25: float
    V26: float
    V27: float
    V28: float
    Amount: float = Field(..., ge=0.0, description="Transaction amount in USD")


class ScoreRequest(BaseModel):
    features: TransactionFeatures
    fpr_budget: Literal["0.1", "0.5", "1.0"] = "0.1"
    alpha: float = Field(default=1.0, ge=0.0, le=1.0, description="GMM blend weight in [0, 1]")
    top_k_features: int = Field(default=5, ge=1, le=29)


class FeatureAttribution(BaseModel):
    feature: str
    raw_value: float
    squared_error: float
    error_share_pct: float


class ScoreResponse(BaseModel):
    fpr_budget_pct: str
    hybrid_alpha: float
    gmm_score: float
    ae_score: float
    hybrid_score: float
    gmm_cutoff: float
    ae_cutoff: float
    gmm_alert: bool
    ae_alert: bool
    consensus_alert: bool
    risk_tier: str
    top_contributing_features: list[FeatureAttribution]
    latency_ms: float


class BatchTransaction(TransactionFeatures):
    tx_id: str | None = None
    Class: int | None = Field(default=None, ge=0, le=1, description="Optional ground-truth label for ROI audit")


class BatchTriageRequest(BaseModel):
    transactions: list[BatchTransaction] = Field(..., min_length=1, max_length=10_000)
    fpr_budget: Literal["0.1", "0.5", "1.0"] = "0.1"
    alpha: float = Field(default=1.0, ge=0.0, le=1.0)
    review_cost: float = Field(default=15.0, ge=0.0)
    top_k_queue: int = Field(default=50, ge=1, le=500)


class BatchTriageResponse(BaseModel):
    summary: dict[str, Any]
    queue_exposure: dict[str, Any]
    labeled_financial_roi: dict[str, Any] | None = None
    drift_report: dict[str, Any]
    top_alerts: list[dict[str, Any]]


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    default_fpr_budget: str
    default_hybrid_alpha: float
    gmm_cutoffs: dict[str, float]
    ae_cutoffs: dict[str, float]

