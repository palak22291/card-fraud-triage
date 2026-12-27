"""
Card-Fraud Triage: Interactive Fraud Analyst Workbench (Streamlit).
Run locally with:
    streamlit run app/streamlit_app.py
Supports both Direct In-Process ONNX Engine and live FastAPI Microservice modes.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.drift import DriftMonitor
from src.financial_triage import (
    estimate_unlabeled_queue_exposure,
    evaluate_financial_impact,
    sweep_roi_curve,
)
from src.inference import FraudTriageEngine
from src.preprocess import FEATURE_COLS

SAMPLE_CSV = PROJECT_ROOT / "data" / "sample_transactions.csv"

st.set_page_config(
    page_title="Card-Fraud Triage Workbench",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_engine() -> FraudTriageEngine:
    return FraudTriageEngine()


@st.cache_resource
def load_drift_monitor() -> DriftMonitor:
    return DriftMonitor()


@st.cache_data
def load_sample_data() -> pd.DataFrame:
    return pd.read_csv(SAMPLE_CSV)


def check_api_health(api_url: str) -> tuple[bool, dict[str, Any] | str]:
    try:
        resp = httpx.get(f"{api_url.rstrip('/')}/health", timeout=3.0)
        if resp.status_code == 200:
            return True, resp.json()
        return False, f"HTTP {resp.status_code}"
    except Exception as exc:
        return False, str(exc)


def score_single_tx(
    features: dict[str, float],
    fpr_budget: str,
    alpha: float,
    use_api: bool,
    api_url: str,
) -> dict[str, Any]:
    if use_api:
        resp = httpx.post(
            f"{api_url.rstrip('/')}/score",
            json={
                "features": features,
                "fpr_budget": fpr_budget,
                "alpha": alpha,
                "top_k_features": 5,
            },
            timeout=10.0,
        )
        resp.raise_for_status()
        return resp.json()
    return load_engine().score_single(features, fpr_budget=fpr_budget, alpha=alpha, top_k_features=5)


def run_batch_triage(
    df: pd.DataFrame,
    fpr_budget: str,
    alpha: float,
    review_cost: float,
    top_k_queue: int,
    use_api: bool,
    api_url: str,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run batch scoring, financial ROI, and drift evaluation via API or direct engine."""
    engine = load_engine()
    scored_df, summary = engine.score_batch(df, fpr_budget=fpr_budget, alpha=alpha)

    if use_api and len(df) <= 10_000:
        cols_to_send = [c for c in ["tx_id", *FEATURE_COLS, "Class"] if c in df.columns]
        clean_records = df[cols_to_send].where(pd.notna(df[cols_to_send]), None).to_dict(orient="records")
        resp = httpx.post(
            f"{api_url.rstrip('/')}/triage-batch",
            json={
                "transactions": clean_records,
                "fpr_budget": fpr_budget,
                "alpha": alpha,
                "review_cost": review_cost,
                "top_k_queue": top_k_queue,
            },
            timeout=30.0,
        )
        resp.raise_for_status()
        return scored_df, resp.json()

    monitor = load_drift_monitor()
    queue_exposure = estimate_unlabeled_queue_exposure(
        amounts=scored_df["Amount"],
        alerts=scored_df["gmm_alert"],
        review_cost=review_cost,
    )
    labeled_roi = None
    if "Class" in scored_df.columns and scored_df["Class"].notna().all():
        labeled_roi = evaluate_financial_impact(
            amounts=scored_df["Amount"],
            y_true=scored_df["Class"].astype(int),
            alerts=scored_df["gmm_alert"],
            review_cost=review_cost,
        )
    drift_report = monitor.evaluate_batch(scored_df)

    display_cols = [
        c
        for c in [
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
            "Class",
        ]
        if c in scored_df.columns
    ]
    top_alerts = (
        scored_df.sort_values("gmm_score", ascending=False)
        .head(top_k_queue)[display_cols]
        .to_dict(orient="records")
    )
    return scored_df, {
        "summary": summary,
        "queue_exposure": queue_exposure,
        "labeled_financial_roi": labeled_roi,
        "drift_report": drift_report,
        "top_alerts": top_alerts,
    }


def render_risk_banner(risk_tier: str, ground_truth: int | None = None) -> None:
    palette = {
        "CRITICAL_CONSENSUS": ("#991B1B", "#FEE2E2", "CRITICAL CONSENSUS ALERT (GMM + Autoencoder)"),
        "HIGH_GMM_ALERT": ("#9A3412", "#FFEDD5", "HIGH RISK ALERT (GMM Density Exceeded)"),
        "ELEVATED_AE_ONLY": ("#854D0E", "#FEF9C3", "ELEVATED RECONSTRUCTION ANOMALY (AE Only)"),
        "NORMAL": ("#166534", "#DCFCE7", "NORMAL TRANSACTION (Below FPR Cutoffs)"),
    }
    fg, bg, label = palette.get(risk_tier, ("#1F2937", "#F3F4F6", risk_tier))
    gt_html = ""
    if ground_truth is not None:
        gt_label = "Actual Label: FRAUD (Class=1)" if int(ground_truth) == 1 else "Actual Label: LEGITIMATE (Class=0)"
        gt_html = f"<div style='font-size:0.85rem;margin-top:4px;opacity:0.85;'>{gt_label}</div>"

    st.markdown(
        f"""
        <div style="background:{bg};color:{fg};padding:14px 18px;border-radius:8px;
                    border-left:6px solid {fg};margin-bottom:16px;">
            <div style="font-weight:700;font-size:1.05rem;">{label}</div>
            {gt_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    engine = load_engine()
    sample_df = load_sample_data()

    # ── Sidebar Controls ──────────────────────────────────────────────────────
    st.sidebar.title("Triage Controls")
    default_api_url = os.getenv("FRAUD_API_URL", "http://127.0.0.1:8000")
    inference_mode = st.sidebar.radio(
        "Inference Backend",
        options=["Local ONNX Engine", "FastAPI Microservice"],
        index=1 if os.getenv("FRAUD_API_URL") else 0,
        help="Run directly in-process via ONNX Runtime, or call the FastAPI REST server.",
    )
    use_api = inference_mode == "FastAPI Microservice"
    api_url = default_api_url
    if use_api:
        api_url = st.sidebar.text_input("FastAPI Base URL", value=default_api_url)
        healthy, info = check_api_health(api_url)
        if healthy:
            st.sidebar.success("API Connected (`/health` OK)")
        else:
            st.sidebar.error(f"API Unreachable ({info}). Start `uvicorn api.main:app` or switch to Local Engine.")
            use_api = False

    st.sidebar.markdown("---")
    fpr_budget = st.sidebar.select_slider(
        "Validation FPR Budget (%)",
        options=["0.1", "0.5", "1.0"],
        value="0.1",
        help="Strict false-positive budget calibrated on chronological validation split.",
    )
    alpha = st.sidebar.slider(
        "Hybrid GMM Blend Weight (α)",
        min_value=0.0,
        max_value=1.0,
        value=1.0,
        step=0.05,
        help="Validation AP selected α = 1.00 (pure GMM). Adjust to inspect custom GMM/AE blends.",
    )
    review_cost = st.sidebar.slider(
        "Analyst Review Cost ($/Alert)",
        min_value=5.0,
        max_value=50.0,
        value=15.0,
        step=2.5,
    )

    gmm_cut, ae_cut, _ = engine.get_cutoffs(fpr_budget)
    st.sidebar.markdown("---")
    st.sidebar.caption(
        f"**Active Cutoffs (FPR ≤ {fpr_budget}%)**\n\n"
        f"- GMM NLL: `> {gmm_cut:.2f}`\n"
        f"- AE MSE: `> {ae_cut:.2f}`\n"
        f"- Runtime: ONNX CPU (PyTorch-free)"
    )

    # ── Page Header ───────────────────────────────────────────────────────────
    st.title("Card-Fraud Triage Workbench")
    st.caption(
        "Unsupervised Full-Covariance GMM (K=10) + ONNX 12D Deep Autoencoder · "
        "Validation-Calibrated FPR Budgets · Dollar-Weighted ROI · PSI/KS Concept Drift"
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "1. Live Transaction Inspector",
            "2. Batch Triage & Financial ROI",
            "3. Concept Drift & Health",
        ]
    )

    # Pre-score sample once for clean preset filtering in Tab 1
    scored_sample, _ = engine.score_batch(sample_df, fpr_budget="0.1")

    # ── TAB 1: Single Transaction Inspector ───────────────────────────────────
    with tab1:
        st.subheader("Real-Time Single Transaction Scoring & Root-Cause Attribution")

        preset_col, select_col = st.columns([2, 1])
        with preset_col:
            preset = st.radio(
                "Quick Test Presets (Real Held-Out Test Transactions)",
                options=[
                    "Fraud — Consensus Hit (GMM + AE)",
                    "Fraud — GMM-Only Hit",
                    "Fraud — Missed by Both (PCA Ceiling)",
                    "Legitimate Transaction",
                    "Pick Any Sample by ID",
                ],
                horizontal=True,
            )

        if preset == "Fraud — Consensus Hit (GMM + AE)":
            pool = scored_sample[(scored_sample["Class"] == 1) & (scored_sample["consensus_alert"] == 1)]
        elif preset == "Fraud — GMM-Only Hit":
            pool = scored_sample[
                (scored_sample["Class"] == 1)
                & (scored_sample["gmm_alert"] == 1)
                & (scored_sample["ae_alert"] == 0)
            ]
        elif preset == "Fraud — Missed by Both (PCA Ceiling)":
            pool = scored_sample[(scored_sample["Class"] == 1) & (scored_sample["gmm_alert"] == 0)]
        elif preset == "Legitimate Transaction":
            pool = scored_sample[(scored_sample["Class"] == 0) & (scored_sample["gmm_alert"] == 0)]
        else:
            pool = scored_sample

        if pool.empty:
            pool = scored_sample

        with select_col:
            selected_tx_id = st.selectbox("Transaction ID", options=pool["tx_id"].tolist(), index=0)

        row = sample_df[sample_df["tx_id"] == selected_tx_id].iloc[0]
        base_features = {col: float(row[col]) for col in FEATURE_COLS}
        ground_truth = int(row["Class"]) if "Class" in row and pd.notna(row["Class"]) else None

        with st.expander("Interactive What-If Override (Simulate Feature Perturbations)", expanded=False):
            c1, c2, c3, c4 = st.columns(4)
            base_features["Amount"] = c1.number_input("Amount ($)", min_value=0.0, value=base_features["Amount"], step=10.0)
            base_features["V14"] = c2.number_input("V14", value=base_features["V14"], step=0.5, format="%.4f")
            base_features["V17"] = c3.number_input("V17", value=base_features["V17"], step=0.5, format="%.4f")
            base_features["V12"] = c4.number_input("V12", value=base_features["V12"], step=0.5, format="%.4f")

        res = score_single_tx(base_features, fpr_budget, alpha, use_api, api_url)
        render_risk_banner(res["risk_tier"], ground_truth=ground_truth)

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Amount", f"${base_features['Amount']:,.2f}")
        m2.metric(
            "GMM NLL Score",
            f"{res['gmm_score']:.2f}",
            delta=f"{res['gmm_score'] - res['gmm_cutoff']:+.2f} vs cutoff",
            delta_color="inverse",
        )
        m3.metric(
            "AE MSE Score",
            f"{res['ae_score']:.2f}",
            delta=f"{res['ae_score'] - res['ae_cutoff']:+.2f} vs cutoff",
            delta_color="inverse",
        )
        m4.metric("Hybrid z-Score", f"{res['hybrid_score']:.3f}")
        m5.metric("Inference Latency", f"{res['latency_ms']:.2f} ms")

        # Per-Feature Attribution Bar Chart
        attr_df = pd.DataFrame(res["top_contributing_features"])
        left_col, right_col = st.columns([3, 2])
        with left_col:
            fig_attr = px.bar(
                attr_df.sort_values("error_share_pct", ascending=True),
                x="error_share_pct",
                y="feature",
                orientation="h",
                text="error_share_pct",
                color="squared_error",
                color_continuous_scale="YlOrRd",
                title="Top-5 Autoencoder Root-Cause Feature Drivers (% of Reconstruction Error)",
                labels={"error_share_pct": "Share of Total MSE (%)", "feature": "Feature"},
            )
            fig_attr.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig_attr.update_layout(height=340, margin=dict(l=10, r=30, t=45, b=10), coloraxis_showscale=False)
            st.plotly_chart(fig_attr, use_container_width=True)

        with right_col:
            st.markdown("**Top Feature Attribution Details**")
            st.dataframe(attr_df, use_container_width=True, hide_index=True)

    # ── TAB 2: Batch Triage & Financial ROI Simulator ─────────────────────────
    with tab2:
        st.subheader("Batch Analyst Queue & Dollar-Weighted Financial ROI")

        src_col1, src_col2 = st.columns([2, 1])
        with src_col1:
            uploaded = st.file_uploader(
                "Upload Transaction CSV (must contain V1–V28 and Amount; optional Class column)",
                type=["csv"],
            )
        with src_col2:
            top_k_queue = st.slider("Analyst Queue Capacity (Top-K)", min_value=10, max_value=200, value=75, step=5)

        if uploaded is not None:
            active_df = pd.read_csv(uploaded)
            missing_cols = [c for c in FEATURE_COLS if c not in active_df.columns]
            if missing_cols:
                st.error(f"Uploaded CSV is missing required columns: {missing_cols}")
                st.stop()
            if "tx_id" not in active_df.columns:
                active_df.insert(0, "tx_id", [f"UP_{i:05d}" for i in range(len(active_df))])
            batch_source_label = f"Uploaded CSV ({len(active_df):,} rows)"
        else:
            active_df = sample_df.copy()
            batch_source_label = "Built-in Held-Out Sample (500 rows, 75 real frauds)"

        st.info(f"**Active Batch:** {batch_source_label} · **Review Cost:** ${review_cost:.2f}/alert · **FPR Budget:** ≤ {fpr_budget}%")

        scored_batch, triage_out = run_batch_triage(
            active_df, fpr_budget, alpha, review_cost, top_k_queue, use_api, api_url
        )
        summary = triage_out["summary"]
        exposure = triage_out["queue_exposure"]
        roi = triage_out["labeled_financial_roi"]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("GMM Alerts", f"{summary['gmm_alerts']:,}", f"{summary['alert_rate_pct']:.2f}% of batch")
        k2.metric("Consensus Alerts", f"{summary['consensus_alerts']:,}", "Both GMM & AE")
        if roi is not None:
            k3.metric("Fraud Prevented", f"${roi['fraud_prevented_usd']:,.2f}", f"{roi['dollar_capture_rate_pct']:.1f}% of $ fraud")
            k4.metric("Net Savings", f"${roi['net_savings_usd']:,.2f}", f"Review spend: ${roi['review_spend_usd']:,.0f}")
            k5.metric("ROI Multiple", f"{roi['roi_multiple']:.2f}x", f"TP={roi['tp']} | FP={roi['fp']} | FN={roi['fn']}")
        else:
            k3.metric("Flagged Volume", f"${exposure['flagged_dollar_exposure_usd']:,.2f}")
            k4.metric("Est. Review Cost", f"${exposure['estimated_review_cost_usd']:,.2f}")
            k5.metric("Micro-Alerts (<Cost)", f"{exposure['micro_amount_alerts_below_review_cost']:,}", "Auto-challenge candidates")

        if roi is not None:
            q_grid = np.linspace(0.70, 0.996, 60) if len(scored_batch) <= 2000 else None
            roi_curve = sweep_roi_curve(
                scored_batch["Amount"],
                scored_batch["Class"].astype(int),
                scored_batch["gmm_score"],
                review_cost=review_cost,
                quantiles=q_grid,
            )
            fig_roi = go.Figure()
            fig_roi.add_trace(
                go.Scatter(
                    x=roi_curve["alerts_total"],
                    y=roi_curve["net_savings_usd"],
                    mode="lines+markers",
                    name="Net Savings ($)",
                    line=dict(color="#06745D", width=2.5),
                )
            )
            fig_roi.add_trace(
                go.Scatter(
                    x=roi_curve["alerts_total"],
                    y=roi_curve["fraud_prevented_usd"],
                    mode="lines",
                    name="Gross Fraud Prevented ($)",
                    line=dict(color="#1B4F8C", width=1.8, dash="dash"),
                )
            )
            fig_roi.add_hline(y=0, line_dash="dot", line_color="#6B7280")
            fig_roi.add_vline(
                x=roi["alerts_total"],
                line_dash="dot",
                line_color="#DC2626",
                annotation_text=f"Active ({roi['alerts_total']} alerts)",
            )
            fig_roi.update_layout(
                title=f"Financial ROI Curve vs. Analyst Alert Volume (C_review = ${review_cost:.2f})",
                xaxis_title="Total Alerts Reviewed (TP + FP)",
                yaxis_title="USD ($)",
                height=360,
                margin=dict(l=10, r=10, t=45, b=10),
            )
            st.plotly_chart(fig_roi, use_container_width=True)

        st.markdown(f"**Ranked Analyst Alert Queue (Top {len(triage_out['top_alerts'])} by GMM Score)**")
        queue_df = pd.DataFrame(triage_out["top_alerts"])
        st.dataframe(queue_df, use_container_width=True, hide_index=True)

        st.download_button(
            label="Download Ranked Alert Queue (CSV)",
            data=queue_df.to_csv(index=False).encode("utf-8"),
            file_name=f"fraud_triage_queue_fpr_{fpr_budget}.csv",
            mime="text/csv",
        )

    # ── TAB 3: Concept Drift & System Health ──────────────────────────────────
    with tab3:
        st.subheader("Concept Drift Monitor (PSI & Kolmogorov-Smirnov)")
        st.caption(
            "Feature baselines: deduplicated training split (`train_legit_dedup.csv`). "
            "Anomaly score baselines: out-of-sample legitimate validation split (`val.csv`, prevents optimism bias)."
        )

        sim_drift = st.toggle(
            "Simulate Adversarial Distribution Shift (V14 - 1.5, Amount × 2.5)",
            value=False,
            help="Inject synthetic drift into the current batch to verify automated PSI alerting.",
        )

        drift_input = active_df.copy()
        if sim_drift:
            drift_input["V14"] = drift_input["V14"] - 1.5
            drift_input["Amount"] = drift_input["Amount"] * 2.5

        scored_for_drift, _ = engine.score_batch(drift_input, fpr_budget=fpr_budget, alpha=alpha)
        drift_report = load_drift_monitor().evaluate_batch(scored_for_drift)

        status = drift_report["overall_status"]
        if status == "DRIFT_ALERT":
            st.error(f"**Status: {status}** (Max PSI = `{drift_report['max_psi']}`) — {drift_report['recommendation']}")
        elif status == "WATCH":
            st.warning(f"**Status: {status}** (Max PSI = `{drift_report['max_psi']}`) — {drift_report['recommendation']}")
        else:
            st.success(f"**Status: {status}** (Max PSI = `{drift_report['max_psi']}`) — {drift_report['recommendation']}")

        drift_df = pd.DataFrame(drift_report["signals"])
        color_map = {"STABLE": "#16A34A", "WATCH": "#D97706", "DRIFT_ALERT": "#DC2626"}
        fig_psi = px.bar(
            drift_df,
            x="signal",
            y="psi",
            color="status",
            color_discrete_map=color_map,
            text="psi",
            title="Population Stability Index (PSI) Across Key Features & Model Scores",
            labels={"signal": "Monitored Signal", "psi": "PSI Value"},
        )
        fig_psi.add_hline(y=0.10, line_dash="dash", line_color="#D97706", annotation_text="Watch (0.10)")
        fig_psi.add_hline(y=0.20, line_dash="dash", line_color="#DC2626", annotation_text="Drift Alert (0.20)")
        fig_psi.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig_psi.update_layout(height=370, margin=dict(l=10, r=10, t=45, b=10))
        st.plotly_chart(fig_psi, use_container_width=True)

        st.dataframe(drift_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
