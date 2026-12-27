"""
CPU Latency & Throughput Benchmark for the PyTorch-Free Triage Engine.
Measures single-transaction p50/p95/p99 latency and batch throughput.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import FraudTriageEngine
from src.preprocess import FEATURE_COLS


def main() -> None:
    engine = FraudTriageEngine()
    sample_df = pd.read_csv(PROJECT_ROOT / "data" / "sample_transactions.csv")
    rows = sample_df[FEATURE_COLS].to_dict(orient="records")

    # Warmup ONNX Runtime & sklearn caches
    for i in range(25):
        engine.score_single(rows[i % len(rows)])

    # 1. Single-transaction latency (n = 500 calls)
    latencies_ms = []
    for i in range(500):
        t0 = time.perf_counter()
        engine.score_single(rows[i % len(rows)])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(latencies_ms)
    print("=== SINGLE-TRANSACTION CPU LATENCY (n=500, ONNX + GMM) ===")
    print(f"Mean : {np.mean(arr):.3f} ms")
    print(f"p50  : {np.percentile(arr, 50):.3f} ms")
    print(f"p95  : {np.percentile(arr, 95):.3f} ms")
    print(f"p99  : {np.percentile(arr, 99):.3f} ms")

    # 2. Batch throughput (1,000 rows x 20 runs)
    batch_1k = pd.concat([sample_df, sample_df], ignore_index=True)
    batch_times = []
    for _ in range(20):
        t0 = time.perf_counter()
        engine.score_batch(batch_1k)
        batch_times.append((time.perf_counter() - t0) * 1000.0)

    b_arr = np.asarray(batch_times)
    mean_batch_ms = float(np.mean(b_arr))
    print("\n=== 1,000-ROW BATCH CPU BENCHMARK (20 runs) ===")
    print(f"Mean Batch Latency : {mean_batch_ms:.2f} ms")
    print(f"p95 Batch Latency  : {np.percentile(b_arr, 95):.2f} ms")
    print(f"Throughput         : {1000.0 / (mean_batch_ms / 1000.0):,.0f} tx/sec")


if __name__ == "__main__":
    main()
