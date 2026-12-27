
"""
Production PyTorch-Free Fraud Triage Inference Engine.
- Runs Full-Covariance GMM (joblib) + 12D Autoencoder (ONNX Runtime CPU) in parallel.
- Applies validation-calibrated tie-safe FPR thresholds loaded from configs/triage_config.json.
- Computes per-feature squared reconstruction error attribution for explainable alerting.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "triage_config.json"


class FraudTriageEngine:
    """Unified multi-model inference & explainability engine for credit card triage."""

    def __init__(self, config_path: str | Path = DEFAULT_CONFIG_PATH) -> None:
        self.config_path = Path(config_path).resolve()
        if not self.config_path.is_file():
            raise FileNotFoundError(
                f"Config not found at {self.config_path}. Run `python scripts/prepare_part1_artifacts.py` first."
            )

        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config: dict[str, Any] = json.load(f)

        self.root_dir = self.config_path.parent.parent
        self.feature_cols: list[str] = self.config["feature_cols"]
        self.default_fpr_budget: str = str(self.config["default_fpr_budget"])
        self.default_alpha: float = float(self.config["default_hybrid_alpha"])

        artifacts = self.config["artifacts"]
        self.gmm = joblib.load(self.root_dir / artifacts["gmm_model"])
        self.gmm_scaler = joblib.load(self.root_dir / artifacts["gmm_scaler"])
        self.ae_scaler = joblib.load(self.root_dir / artifacts["ae_scaler"])

        onnx_model_path = self.root_dir / artifacts["ae_onnx_model"]
        sess_opts = ort.SessionOptions()
        sess_opts.inter_op_num_threads = 1
        sess_opts.intra_op_num_threads = 1
        self.ae_session = ort.InferenceSession(
            str(onnx_model_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.onnx_input_name = self.ae_session.get_inputs()[0].name
        self.onnx_output_name = self.ae_session.get_outputs()[0].name

        norm = self.config["score_normalizer"]
        self.gmm_mean = float(norm["gmm_mean"])
        self.gmm_std = float(norm["gmm_std"])
        self.ae_mean = float(norm["ae_mean"])
        self.ae_std = float(norm["ae_std"])

    def get_cutoffs(self, fpr_budget: str | None = None) -> tuple[float, float, str]:
        budget = str(fpr_budget or self.default_fpr_budget)
        gmm_map = self.config["thresholds"]["gmm"]
        ae_map = self.config["thresholds"]["autoencoder"]
        if budget not in gmm_map or budget not in ae_map:
            valid = sorted(gmm_map.keys())
            raise ValueError(f"Unsupported fpr_budget='{budget}'. Valid options: {valid}")
        return float(gmm_map[budget]), float(ae_map[budget]), budget

    def _compute_raw_outputs(self, features_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (gmm_nll, ae_mse, per_feature_sq_err) with zero sklearn warnings."""
        ordered_df = features_df[self.feature_cols]

        # GMM scaler was fitted on DataFrame with feature names
        X_gmm = self.gmm_scaler.transform(ordered_df)
        gmm_scores = -self.gmm.score_samples(X_gmm)

        # AE scaler was fitted on deduplicated numpy array
        X_ae = self.ae_scaler.transform(ordered_df.to_numpy(dtype=np.float64)).astype(np.float32)
        X_hat = self.ae_session.run([self.onnx_output_name], {self.onnx_input_name: X_ae})[0]

        feat_sq_err = (X_ae - X_hat) ** 2
        ae_scores = np.mean(feat_sq_err, axis=1).astype(np.float64)
        return gmm_scores, ae_scores, feat_sq_err

    def _hybrid_score(self, gmm_scores: np.ndarray, ae_scores: np.ndarray, alpha: float) -> np.ndarray:
        z_gmm = (gmm_scores - self.gmm_mean) / self.gmm_std
        z_ae = (ae_scores - self.ae_mean) / self.ae_std
        return alpha * z_gmm + (1.0 - alpha) * z_ae

    @staticmethod
    def _assign_risk_tier(gmm_alert: bool, ae_alert: bool) -> str:
        if gmm_alert and ae_alert:
            return "CRITICAL_CONSENSUS"
        if gmm_alert:
            return "HIGH_GMM_ALERT"
        if ae_alert:
            return "ELEVATED_AE_ONLY"
        return "NORMAL"

    def _to_dataframe(self, features: Mapping[str, float] | Sequence[float]) -> pd.DataFrame:
        if isinstance(features, Mapping):
            missing = [col for col in self.feature_cols if col not in features]
            if missing:
                raise ValueError(f"Missing required features: {missing}")
            row = {col: float(features[col]) for col in self.feature_cols}
            return pd.DataFrame([row], columns=self.feature_cols)

        arr = np.asarray(features, dtype=np.float64)
        if arr.shape != (len(self.feature_cols),):
            raise ValueError(f"Expected {len(self.feature_cols)} features, received shape {arr.shape}")
        return pd.DataFrame([arr], columns=self.feature_cols)

    def score_single(
        self,
        features: Mapping[str, float] | Sequence[float],
        fpr_budget: str | None = None,
        alpha: float | None = None,
        top_k_features: int = 5,
    ) -> dict[str, Any]:
        """Score one transaction and return triage decision, explainability & latency."""
        t0 = time.perf_counter()
        gmm_cutoff, ae_cutoff, budget = self.get_cutoffs(fpr_budget)
        blend_alpha = self.default_alpha if alpha is None else float(alpha)

        df = self._to_dataframe(features)
        gmm_scores, ae_scores, feat_sq_err = self._compute_raw_outputs(df)

        gmm_val = float(gmm_scores[0])
        ae_val = float(ae_scores[0])
        hybrid_val = float(self._hybrid_score(gmm_scores, ae_scores, blend_alpha)[0])

        gmm_alert = bool(gmm_val > gmm_cutoff)
        ae_alert = bool(ae_val > ae_cutoff)
        consensus_alert = bool(gmm_alert and ae_alert)

        # Per-feature reconstruction error attribution
        row_err = feat_sq_err[0]
        total_err = float(np.sum(row_err)) + 1e-12
        top_idx = np.argsort(row_err)[::-1][:top_k_features]
        attributions = [
            {
                "feature": self.feature_cols[i],
                "raw_value": round(float(df.iloc[0, i]), 4),
                "squared_error": round(float(row_err[i]), 4),
                "error_share_pct": round(100.0 * float(row_err[i]) / total_err, 2),
            }
            for i in top_idx
        ]

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "fpr_budget_pct": budget,
            "hybrid_alpha": blend_alpha,
            "gmm_score": round(gmm_val, 4),
            "ae_score": round(ae_val, 4),
            "hybrid_score": round(hybrid_val, 4),
            "gmm_cutoff": gmm_cutoff,
            "ae_cutoff": ae_cutoff,
            "gmm_alert": gmm_alert,
            "ae_alert": ae_alert,
            "consensus_alert": consensus_alert,
            "risk_tier": self._assign_risk_tier(gmm_alert, ae_alert),
            "top_contributing_features": attributions,
            "latency_ms": round(latency_ms, 3),
        }

    def score_batch(
        self,
        df: pd.DataFrame,
        fpr_budget: str | None = None,
        alpha: float | None = None,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Score a transaction DataFrame and return enriched results + batch summary."""
        missing = [col for col in self.feature_cols if col not in df.columns]
        if missing:
            raise ValueError(f"Input DataFrame missing required columns: {missing}")

        t0 = time.perf_counter()
        gmm_cutoff, ae_cutoff, budget = self.get_cutoffs(fpr_budget)
        blend_alpha = self.default_alpha if alpha is None else float(alpha)

        gmm_scores, ae_scores, feat_sq_err = self._compute_raw_outputs(df)
        hybrid_scores = self._hybrid_score(gmm_scores, ae_scores, blend_alpha)

        gmm_alerts = gmm_scores > gmm_cutoff
        ae_alerts = ae_scores > ae_cutoff
        consensus_alerts = gmm_alerts & ae_alerts

        top_feat_idx = np.argmax(feat_sq_err, axis=1)
        top_drivers = [self.feature_cols[i] for i in top_feat_idx]

        tiers = [self._assign_risk_tier(bool(g), bool(a)) for g, a in zip(gmm_alerts, ae_alerts)]

        out = df.copy()
        out["gmm_score"] = np.round(gmm_scores, 4)
        out["ae_score"] = np.round(ae_scores, 4)
        out["hybrid_score"] = np.round(hybrid_scores, 4)
        out["gmm_alert"] = gmm_alerts.astype(int)
        out["ae_alert"] = ae_alerts.astype(int)
        out["consensus_alert"] = consensus_alerts.astype(int)
        out["risk_tier"] = tiers
        out["top_driver_feature"] = top_drivers

        elapsed_s = max(time.perf_counter() - t0, 1e-9)
        summary = {
            "n_transactions": int(len(out)),
            "fpr_budget_pct": budget,
            "hybrid_alpha": blend_alpha,
            "gmm_alerts": int(gmm_alerts.sum()),
            "ae_alerts": int(ae_alerts.sum()),
            "consensus_alerts": int(consensus_alerts.sum()),
            "alert_rate_pct": round(100.0 * float(gmm_alerts.mean()), 3),
            "latency_ms": round(elapsed_s * 1000.0, 2),
            "throughput_tx_per_sec": round(len(out) / elapsed_s, 1),
        }
        return out, summary


if __name__ == "__main__":
    sample_path = PROJECT_ROOT / "data" / "sample_transactions.csv"
    sample_df = pd.read_csv(sample_path)
    engine = FraudTriageEngine()

    fraud_row = sample_df[sample_df["Class"] == 1].iloc[0]
    legit_row = sample_df[sample_df["Class"] == 0].iloc[0]

    print("=== SINGLE FRAUD SAMPLE ===")
    print(json.dumps(engine.score_single(fraud_row.to_dict()), indent=2))

    print("\n=== SINGLE LEGIT SAMPLE ===")
    print(json.dumps(engine.score_single(legit_row.to_dict()), indent=2))

    _, batch_summary = engine.score_batch(sample_df)
    print("\n=== 500-ROW BATCH BENCHMARK ===")
    print(json.dumps(batch_summary, indent=2))

