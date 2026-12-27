"""
Part 1 Artifact Preparation Script:
1. Exports trained PyTorch FraudAutoencoder (.pt) -> ONNX (.onnx) with dynamic batching.
2. Verifies strict numerical parity between PyTorch and ONNX Runtime CPU inference.
3. Freezes validation-calibrated FPR cutoffs & score normalizer stats into configs/triage_config.json.
4. Creates an anonymized 500-row sample CSV (data/sample_transactions.csv) for demos & CI tests.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.autoencoder import FraudAutoencoder
from src.preprocess import FEATURE_COLS, TARGET_COL

MODEL_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CONFIG_DIR = PROJECT_ROOT / "configs"
SAMPLE_CSV_PATH = PROJECT_ROOT / "data" / "sample_transactions.csv"


class AutoencoderONNXWrapper(torch.nn.Module):
    """Ensures ONNX export always returns a single reconstruction tensor [batch, 29]."""

    def __init__(self, ae_model: FraudAutoencoder) -> None:
        super().__init__()
        self.ae = ae_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.ae(x)
        return out[0] if isinstance(out, tuple) else out


def export_and_verify_onnx(ae_model: FraudAutoencoder, X_sample: np.ndarray) -> Path:
    onnx_path = MODEL_DIR / "best_autoencoder.onnx"
    wrapper = AutoencoderONNXWrapper(ae_model).eval()
    dummy_input = torch.randn(1, len(FEATURE_COLS), dtype=torch.float32)

    export_kwargs = dict(
        input_names=["features"],
        output_names=["reconstructed"],
        dynamic_axes={"features": {0: "batch_size"}, "reconstructed": {0: "batch_size"}},
        opset_version=17,
        do_constant_folding=True,
    )
    try:
        torch.onnx.export(wrapper, dummy_input, str(onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(wrapper, dummy_input, str(onnx_path), **export_kwargs)

    # Validate ONNX graph structure
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    # Parity test: PyTorch vs ONNX Runtime on 512 real validation rows
    x_check = X_sample[:512].astype(np.float32)
    pt_mse = ae_model.reconstruction_errors(x_check)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x_hat = session.run(["reconstructed"], {"features": x_check})[0]
    ort_mse = np.mean((x_check - x_hat) ** 2, axis=1)

    max_diff = float(np.max(np.abs(pt_mse - ort_mse)))
    assert max_diff < 1e-4, f"ONNX parity check failed! max_abs_diff={max_diff:.6e}"

    pt_kb = (MODEL_DIR / "best_autoencoder.pt").stat().st_size / 1024
    onnx_kb = onnx_path.stat().st_size / 1024
    print(f"[OK] Exported {onnx_path.relative_to(PROJECT_ROOT)} ({onnx_kb:.1f} KB vs {pt_kb:.1f} KB .pt)")
    print(f"[OK] PyTorch vs ONNX Runtime max MSE diff (n=512): {max_diff:.2e}")
    return onnx_path


def compute_tie_safe_cutoffs(legit_scores: np.ndarray, budgets_bp: tuple[int, ...] = (10, 50, 100)) -> dict[str, float]:
    """Matches Phase 2 Notebook 3 order-statistic calibration with strict '>' alerting."""
    legit_desc = np.sort(legit_scores)[::-1]
    cutoffs: dict[str, float] = {}
    for bp in budgets_bp:
        allowed = bp * len(legit_desc) // 10_000
        cutoff = float(legit_desc[allowed])
        val_fp = int(np.count_nonzero(legit_desc > cutoff))
        assert val_fp <= allowed
        cutoffs[f"{bp / 100:.1f}"] = round(cutoff, 6)
    return cutoffs


def build_triage_config(
    gmm,
    gmm_scaler,
    ae_scaler,
    onnx_path: Path,
    val_df: pd.DataFrame,
) -> Path:
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config_path = CONFIG_DIR / "triage_config.json"

    y_val = val_df[TARGET_COL].astype(bool).to_numpy()
    X_val_df = val_df[FEATURE_COLS]
    X_val_gmm = gmm_scaler.transform(X_val_df)
    X_val_ae = ae_scaler.transform(X_val_df.to_numpy()).astype(np.float32)

    gmm_scores = -gmm.score_samples(X_val_gmm)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x_hat = session.run(["reconstructed"], {"features": X_val_ae})[0]
    ae_scores = np.mean((X_val_ae - x_hat) ** 2, axis=1).astype(np.float64)

    # Validation z-score normalizer (for interactive hybrid alpha blending)
    score_matrix = np.column_stack([gmm_scores, ae_scores])
    normalizer = StandardScaler().fit(score_matrix)
    z_gmm = (gmm_scores - normalizer.mean_[0]) / normalizer.scale_[0]

    gmm_cutoffs = compute_tie_safe_cutoffs(gmm_scores[~y_val])
    ae_cutoffs = compute_tie_safe_cutoffs(ae_scores[~y_val])
    hybrid_cutoffs = compute_tie_safe_cutoffs(z_gmm[~y_val])  # alpha = 1.00 endpoint

    config = {
        "schema_version": "1.0.0",
        "feature_cols": FEATURE_COLS,
        "comparison_rule": "strict_gt",
        "default_fpr_budget": "0.1",
        "default_hybrid_alpha": 1.0,
        "artifacts": {
            "gmm_model": "models/best_gmm.joblib",
            "gmm_scaler": "models/scaler.joblib",
            "ae_onnx_model": "models/best_autoencoder.onnx",
            "ae_scaler": "models/scaler_dedup.joblib",
        },
        "score_normalizer": {
            "gmm_mean": float(normalizer.mean_[0]),
            "gmm_std": float(normalizer.scale_[0]),
            "ae_mean": float(normalizer.mean_[1]),
            "ae_std": float(normalizer.scale_[1]),
        },
        "thresholds": {
            "gmm": gmm_cutoffs,
            "autoencoder": ae_cutoffs,
            "hybrid_alpha_1": hybrid_cutoffs,
        },
        "benchmark_reference": {
            "test_rows": 56962,
            "test_frauds": 75,
            "gmm_test_ap": 0.4833,
            "ae_test_ap": 0.2453,
            "gmm_test_roc_auc": 0.9106,
            "ae_test_roc_auc": 0.9274,
        },
    }

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"[OK] Saved {config_path.relative_to(PROJECT_ROOT)}")
    print(f"     GMM Cutoffs (0.1 / 0.5 / 1.0% FPR): {gmm_cutoffs}")
    print(f"     AE  Cutoffs (0.1 / 0.5 / 1.0% FPR): {ae_cutoffs}")
    return config_path


def create_sample_dataset(test_df: pd.DataFrame, total_rows: int = 500, seed: int = 42) -> Path:
    """Builds a compact 500-row sample containing all 75 real frauds + 425 legit rows."""
    frauds = test_df[test_df[TARGET_COL] == 1].copy()
    legit = test_df[test_df[TARGET_COL] == 0].sample(n=total_rows - len(frauds), random_state=seed).copy()

    sample = pd.concat([frauds, legit], axis=0)
    sample.insert(0, "tx_id", [f"TX_{idx:05d}" for idx in sample.index])
    sample = sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    sample.to_csv(SAMPLE_CSV_PATH, index=False)
    size_kb = SAMPLE_CSV_PATH.stat().st_size / 1024
    print(
        f"[OK] Saved {SAMPLE_CSV_PATH.relative_to(PROJECT_ROOT)} "
        f"({len(sample)} rows, {int(sample[TARGET_COL].sum())} frauds, {size_kb:.1f} KB)"
    )
    return SAMPLE_CSV_PATH


def main() -> None:
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    gmm = joblib.load(MODEL_DIR / "best_gmm.joblib")
    gmm_scaler = joblib.load(MODEL_DIR / "scaler.joblib")
    ae_scaler = joblib.load(MODEL_DIR / "scaler_dedup.joblib")

    ckpt = torch.load(MODEL_DIR / "best_autoencoder.pt", map_location="cpu", weights_only=True)
    ae_model = FraudAutoencoder(
        input_dim=len(FEATURE_COLS),
        hidden_dims=tuple(ckpt["hidden_dims"]),
        latent_dim=int(ckpt["latent_dim"]),
        dropout_rate=float(ckpt["dropout_rate"]),
    )
    ae_model.load_state_dict(ckpt["state_dict"])
    ae_model.eval()

    X_val_ae = ae_scaler.transform(val_df[FEATURE_COLS].to_numpy())
    onnx_path = export_and_verify_onnx(ae_model, X_val_ae)
    build_triage_config(gmm, gmm_scaler, ae_scaler, onnx_path, val_df)
    create_sample_dataset(test_df)
    print("\nPart 1 artifacts prepared successfully!")


if __name__ == "__main__":
    main()
