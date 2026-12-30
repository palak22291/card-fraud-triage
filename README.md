# Card-Fraud Triage: Sub-Millisecond Unsupervised Anomaly Detection & MLOps Platform

[![CI](https://github.com/palak22291/card-fraud-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/palak22291/card-fraud-triage/actions/workflows/ci.yml)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime%20(PyTorch--Free)-005CED)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Container-Docker-2496ED?logo=docker&logoColor=white)

> **Why PR-AUC lies in production fraud triage:** Under a strict `0.1%` validation FPR budget and `$15/alert` analyst review cost, a 12D Deep Autoencoder caught 22 frauds at 42% precision—and still **lost `$437`** because it flagged `$1` card-testing probes. A 10-component Full-Covariance GMM prevented **`$5,327`** and delivered **`+$3,947` net savings (`3.86x` ROI)** on the exact same held-out stream.

**Live Deployments**
* **Analyst Workbench (Streamlit):** `https://<your-streamlit-subdomain>.streamlit.app` *(replace with your live URL)*
* **Real-Time Scoring API (Swagger UI on Render):** https://card-fraud-triage.onrender.com/docs
* **API Health Check:** https://card-fraud-triage.onrender.com/health

---

## Key Highlights

* **Zero-Leakage Unsupervised Pipeline:** Chronological `60 / 20 / 20` split on the ULB European credit card stream (`284,807` transactions, `0.173%` fraud rate, `577.9:1` imbalance). Models train strictly on deduplicated legitimate transactions (`165,279` rows). Pruning the non-stationary `Time` column eliminated temporal covariate shift and lifted Test PR-AUC from `0.3622` to **`0.4736` (`+30.7%`, `359.7x` lift over baseline)**.
* **PyTorch-Free ONNX Serving (`0.65 ms` p95 CPU):** Exported the 12D PyTorch Deep Autoencoder (`29 -> 22 -> 14 -> 12 -> 14 -> 22 -> 29`) to ONNX (`14.2 KB` vs. `20.6 KB` `.pt`) with **`9.54e-07`** max MSE numerical parity across `512` validation samples. Decoupled inference hits **`0.651 ms` p95 single-transaction latency** and **`516,848 tx/sec`** batch throughput on CPU.
* **Dollar-Weighted Financial Triage:** Translates raw anomaly cutoffs into P&L impact (`Net Savings = Fraud Dollars Prevented - Alerts * Review Cost`) and surfaces per-feature Autoencoder reconstruction error attribution (`(x_j - x_hat_j)^2` share) to turn alerts into root-cause explanations (`V14`, `V17`, `V12`, `V10`).
* **Out-of-Sample Concept Drift Monitoring (PSI & KS):** Monitors 6 key features and both anomaly scores against frozen quantile baselines. Fixed train-set optimism bias by calibrating score baselines on unseen legitimate validation rows (`56,904` rows), eliminating false model-score drift (`ae_score` PSI `1.7645 -> 0.0215`, `gmm_score` PSI `0.6084 -> 0.0114`) while still flagging chronological `V12` shift (`PSI = 0.2918`) and synthetic adversarial drift (`PSI = 12.43`).
* **Production Microservice, Docker & CI:** Containerized FastAPI backend with Pydantic v2 schema validation, a 3-tab Streamlit analyst workbench supporting both direct ONNX and live HTTP API modes, and `9/9` automated `pytest` unit + integration tests running on every push via GitHub Actions.

---

## System Architecture

```text
Incoming Transaction(s) (29 Behavioral Features: V1–V28, Amount)
                        │
        ┌───────────────┴───────────────┐
        ▼                               ▼
FastAPI Microservice (Render)    Streamlit Workbench (3 Tabs)
  POST /score  |  /triage-batch    Live Inspector | ROI | Drift
        │                               │ (HTTP or Direct Mode)
        └───────────────┬───────────────┘
                        ▼
        FraudTriageEngine (src/inference.py — PyTorch-Free)
          ├── Frozen StandardScaler (29D behavioral space)
          ├── Full-Covariance GMM (K=10) ──► NLL Density Score
          └── ONNX Runtime Autoencoder   ──► MSE Score + Top-5 Feature Drivers
                        │
        ┌───────────────┴───────────────┐
        ▼                               ▼
Dollar-Weighted ROI Module       DriftMonitor (PSI + KS)
  Net Savings & Queue Exposure     Feature + Out-of-Sample Score Baselines
```

---

## Production Evaluation & Benchmarks

### 1. Held-Out Financial ROI Audit (`test.csv`, `N = 56,962`, `75` Frauds, `C_review = $15.00/alert`)

All operating cutoffs are calibrated strictly on `val.csv` (`strict >` tie-safe rule) and frozen in `configs/triage_config.json`.

| Operating Policy | Alerts | TP | FP | Fraud Prevented | Review Spend | Net Savings | $ Capture | ROI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GMM @ 0.1% Val FPR (`> 114.75`)** | **92** | **57** | **35** | **$5,327.25** | **$1,380.00** | **+$3,947.25** | **68.92%** | **3.86x** |
| AE @ 0.1% Val FPR (`> 9.78`) | 52 | 22 | 30 | $342.96 | $780.00 | -$437.04 | 4.44% | 0.44x |
| GMM @ 0.5% Val FPR (`> 68.72`) | 251 | 59 | 192 | $5,340.56 | $3,765.00 | +$1,575.56 | 69.10% | 1.42x |
| AE @ 0.5% Val FPR (`> 3.06`) | 194 | 53 | 141 | $5,231.79 | $2,910.00 | +$2,321.79 | 67.69% | 1.80x |
| GMM @ 1.0% Val FPR (`> 60.69`) | 405 | 59 | 346 | $5,340.56 | $6,075.00 | -$734.44 | 69.10% | 0.88x |
| GMM ROI-Optimal (`> 137.55`, val-tuned) | 73 | 47 | 26 | $4,593.17 | $1,095.00 | +$3,498.17 | 59.43% | **4.19x** |

*Operational Takeaway:* Loosening GMM from `0.1%` to `0.5%` FPR adds `159` false alarms (`$2,385` review cost) to catch only 2 extra frauds worth `$13.31`. High-MSE micro-dollar alerts (`Amount < $15`) should be routed to automated 3DS/OTP challenges rather than manual analyst queues.

### 2. CPU Inference Latency & Throughput (`scripts/benchmark_latency.py`)

| Workload (GMM + ONNX Runtime, CPU) | Mean | p50 | p95 | p99 | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Single Transaction (`n = 500`) | `0.619 ms` | `0.613 ms` | **`0.651 ms`** | `0.695 ms` | ~1,615 tx/sec |
| 1,000-Row Batch (`20` runs) | `1.93 ms` | — | `2.18 ms` | — | **`516,848 tx/sec`** |

### 3. Concept Drift Baseline Calibration (Held-Out `test.csv`)

| Signal | In-Sample Train Baseline PSI | Out-of-Sample Val Baseline PSI | Status |
| :--- | :---: | :---: | :---: |
| `gmm_score` | `0.6084` *(false alarm)* | **`0.0114`** | `STABLE` |
| `ae_score` | `1.7645` *(false alarm)* | **`0.0215`** | `STABLE` |
| `V12` *(feature)* | `0.2918` | **`0.2918`** | `DRIFT_ALERT` |
| `V14` *(feature)* | `0.1132` | **`0.1132`** | `WATCH` |
| Synthetic Shift (`V14 - 1.5`, `Amount x 2.5`) | `12.4339` | **`12.4336`** | `DRIFT_ALERT` |

---

## Repository Structure

```text
card-fraud-triage/
├── api/
│   ├── main.py                    # FastAPI app (/health, /score, /triage-batch)
│   └── schemas.py                 # Pydantic v2 request/response contracts
├── app/
│   └── streamlit_app.py           # 3-tab Fraud Analyst Workbench (Direct + API modes)
├── configs/
│   ├── triage_config.json         # Frozen validation FPR cutoffs & z-score stats
│   └── baseline_stats.json        # Frozen 10-bin PSI edges & 500-pt KS reference grids
├── models/
│   ├── best_gmm.joblib            # Trained K=10 Full-Covariance GMM
│   ├── best_autoencoder.onnx      # Exported PyTorch-free 12D Autoencoder (14.2 KB)
│   └── scaler*.joblib             # Leak-free 29D StandardScalers
├── src/
│   ├── inference.py               # PyTorch-free FraudTriageEngine + feature attribution
│   ├── financial_triage.py        # Dollar-weighted ROI & queue exposure module
│   ├── drift.py                   # PSI & Kolmogorov-Smirnov DriftMonitor
│   ├── autoencoder.py             # PyTorch Deep Autoencoder training architecture
│   └── preprocess.py              # Chronological anti-leakage feature pipeline
├── scripts/
│   ├── prepare_part1_artifacts.py # ONNX export, parity check & config freezing
│   ├── prepare_part2_artifacts.py # Out-of-sample drift baselines & ROI audit
│   └── benchmark_latency.py       # CPU p50/p95/p99 & batch throughput profiler
├── tests/
│   ├── test_inference.py          # Unit tests (scoring, ROI math, synthetic drift)
│   └── test_api.py                # FastAPI integration & schema rejection tests
├── Dockerfile                     # Lean python:3.12-slim PyTorch-free container
├── requirements-prod.txt          # Minimal API & ONNX Runtime dependencies
├── requirements.txt               # Streamlit Cloud dependencies (-r requirements-prod.txt)
└── .github/workflows/ci.yml       # Automated pytest CI pipeline
```

---

## Quickstart

### Run Locally (API + Analyst Workbench)

```bash
git clone https://github.com/palak22291/card-fraud-triage.git
cd card-fraud-triage
pip install -r requirements.txt

# 1. Start the FastAPI microservice (Swagger UI at http://127.0.0.1:8000/docs)
uvicorn api.main:app --reload

# 2. In a second terminal, launch the 3-tab Streamlit workbench
streamlit run app/streamlit_app.py
```

### Run Tests & Latency Benchmark

```bash
python -m pytest -v
python scripts/benchmark_latency.py
```

### Run via Docker

```bash
docker build -t card-fraud-api .
docker run -p 8000:8000 card-fraud-api
```

### Example API Request

```bash
curl -X GET https://card-fraud-triage.onrender.com/health
```