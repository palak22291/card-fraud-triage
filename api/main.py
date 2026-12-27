"""
FastAPI Real-Time Fraud Triage & Drift Monitoring Microservice.
Run locally with:
    uvicorn api.main:app --reload
Interactive Swagger docs:
    http://127.0.0.1:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    BatchTriageRequest,
    BatchTriageResponse,
    HealthResponse,
    ScoreRequest,
    ScoreResponse,
)
from src.drift import DriftMonitor
from src.financial_triage import estimate_unlabeled_queue_exposure, evaluate_financial_impact
from src.inference import FraudTriageEngine


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load GMM, ONNX Autoencoder, and drift baselines once at server startup."""
    app.state.engine = FraudTriageEngine()
    app.state.drift_monitor = DriftMonitor()
    yield


app = FastAPI(
    title="Card-Fraud Triage API",
    description=(
        "PyTorch-free real-time fraud scoring combining a 10-component Full-Covariance GMM "
        "and an ONNX Runtime 12D Deep Autoencoder with feature attribution, dollar-weighted ROI, "
        "and PSI/KS concept drift monitoring."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict[str, str]:
    return {
        "service": "Card-Fraud Triage API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    engine: FraudTriageEngine = request.app.state.engine
    return HealthResponse(
        status="ok",
        models_loaded=True,
        default_fpr_budget=engine.default_fpr_budget,
        default_hybrid_alpha=engine.default_alpha,
        gmm_cutoffs=engine.config["thresholds"]["gmm"],
        ae_cutoffs=engine.config["thresholds"]["autoencoder"],
    )


@app.post("/score", response_model=ScoreResponse)
def score_transaction(payload: ScoreRequest, request: Request) -> ScoreResponse:
    engine: FraudTriageEngine = request.app.state.engine
    try:
        result = engine.score_single(
            features=payload.features.model_dump(),
            fpr_budget=payload.fpr_budget,
            alpha=payload.alpha,
            top_k_features=payload.top_k_features,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return ScoreResponse(**result)


@app.post("/triage-batch", response_model=BatchTriageResponse)
def triage_batch(payload: BatchTriageRequest, request: Request) -> BatchTriageResponse:
    engine: FraudTriageEngine = request.app.state.engine
    monitor: DriftMonitor = request.app.state.drift_monitor

    rows = [tx.model_dump() for tx in payload.transactions]
    df = pd.DataFrame(rows)

    if "tx_id" not in df.columns or df["tx_id"].isna().any():
        df["tx_id"] = [
            tid if pd.notna(tid) else f"ROW_{i:05d}"
            for i, tid in enumerate(df.get("tx_id", [None] * len(df)))
        ]

    scored_df, summary = engine.score_batch(
        df=df,
        fpr_budget=payload.fpr_budget,
        alpha=payload.alpha,
    )

    queue_exposure = estimate_unlabeled_queue_exposure(
        amounts=scored_df["Amount"],
        alerts=scored_df["gmm_alert"],
        review_cost=payload.review_cost,
    )

    labeled_roi = None
    if "Class" in scored_df.columns and scored_df["Class"].notna().all():
        labeled_roi = evaluate_financial_impact(
            amounts=scored_df["Amount"],
            y_true=scored_df["Class"].astype(int),
            alerts=scored_df["gmm_alert"],
            review_cost=payload.review_cost,
        )

    drift_report = monitor.evaluate_batch(scored_df)

    # Return highest-risk transactions ranked for analyst review
    display_cols = [
        "tx_id",
        "Amount",
        "gmm_score",
        "ae_score",
        "hybrid_score",
        "gmm_alert",
        "ae_alert",
        "consensus_alert",
        "risk_tier",
        "top_driver_feature",
    ]
    if "Class" in scored_df.columns and scored_df["Class"].notna().all():
        display_cols.append("Class")

    ranked = scored_df.sort_values("gmm_score", ascending=False).head(payload.top_k_queue)
    top_alerts = ranked[display_cols].to_dict(orient="records")

    return BatchTriageResponse(
        summary=summary,
        queue_exposure=queue_exposure,
        labeled_financial_roi=labeled_roi,
        drift_report=drift_report,
        top_alerts=top_alerts,
    )
