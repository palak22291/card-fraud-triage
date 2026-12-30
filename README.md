# Card-Fraud Triage: Sub-Millisecond Unsupervised Anomaly Detection & MLOps Platform

<div align="center">

[![CI](https://github.com/palak22291/card-fraud-triage/actions/workflows/ci.yml/badge.svg)](https://github.com/palak22291/card-fraud-triage/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime%20(PyTorch--Free)-005CED)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Container-Docker-2496ED?logo=docker&logoColor=white)
![PyTorch](https://img.shields.io/badge/Training-PyTorch%202.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**An End-to-End Unsupervised Fraud Triage System Combining Full-Covariance GMMs and ONNX-Exported Deep Autoencoders under Strict FPR Budgets, Dollar-Weighted ROI, and PSI/KS Concept Drift Monitoring.**

</div>

> **Why PR-AUC lies in production fraud triage:** Under a strict `0.1%` validation FPR budget and `$15/alert` analyst review cost, a 12D Deep Autoencoder caught 22 frauds at 42.3% precision—and still **lost `$437`** because it flagged `$1` card-testing probes. A 10-component Full-Covariance GMM prevented **`$5,327`** and delivered **`+$3,947` net savings (`3.86x` ROI)** on the exact same held-out stream.

### Live Deployments
* **Analyst Workbench (Streamlit 3-Tab UI):** `https://card-fraud-triage.streamlit.app/` 
* **Real-Time Scoring API (Swagger UI on Render):** https://card-fraud-triage.onrender.com/docs
* **API Health Check:** https://card-fraud-triage.onrender.com/health

---

## Executive Summary & Engineering Highlights

Credit card fraud detection operates under extreme class imbalance (`0.173%` fraud rate, `577.9 : 1` ratio) and non-stationary adversarial behavior. Conventional supervised classifiers overfit to historical attack signatures, decay under concept drift, and trigger costly false declines. This platform solves the problem end-to-end across three phases:

1. **Zero-Leakage Unsupervised Modeling (Phases 1 & 2):** Chronological `60 / 20 / 20` split on the ULB European credit card stream (`284,807` transactions). Models train strictly on legitimate historical transactions (`165,279` deduplicated rows). Pruning the non-stationary `Time` column eliminated temporal covariate shift and lifted Test PR-AUC from `0.3622` to **`0.4736`** (non-interpolated AP **`0.4833`**).
2. **PyTorch-Free Sub-Millisecond Serving:** Exported the 12D PyTorch Deep Autoencoder (`29 -> 22 -> 14 -> 12 -> 14 -> 22 -> 29`) to ONNX (`14.2 KB` vs. `20.6 KB` `.pt`) with **`9.54e-07`** max MSE numerical parity across `512` validation samples. Decoupled CPU inference achieves **`0.651 ms` p95 single-transaction latency** and **`516,848 tx/sec`** batch throughput.
3. **Dollar-Weighted Financial Triage & Root-Cause Attribution:** Translates anomaly cutoffs into P&L impact (`Net Savings = Fraud Dollars Prevented - Alerts × Review Cost`) and decomposes per-feature Autoencoder squared error (`(x_j - x_hat_j)^2` share) to explain every alert (`V14`, `V17`, `V12`, `V10`).
4. **Out-of-Sample Concept Drift Monitoring (PSI & KS):** Tracks 6 key features and both anomaly scores against frozen quantile baselines. Fixed train-set optimism bias by calibrating score baselines on unseen legitimate validation rows (`56,904` rows), eliminating false model-score drift (`ae_score` PSI `1.7645 -> 0.0215`, `gmm_score` PSI `0.6084 -> 0.0114`) while still flagging chronological `V12` shift (`PSI = 0.2918`) and synthetic adversarial drift (`PSI = 12.43`).
5. **Production Microservice, Docker & CI:** Containerized FastAPI backend with Pydantic v2 validation, a dual-mode 3-tab Streamlit workbench (supporting both direct ONNX and live HTTP API modes), and `9/9` automated `pytest` unit + integration tests running on every push via GitHub Actions.

---

## System Architecture

```mermaid
flowchart TD
    subgraph Prep ["1. Chronological Anti-Leakage Pipeline"]
        A["ULB Stream (284,807 txs)"] --> B["Sort by Time & Drop Time Feature"]
        B --> C["Train Legit Only (165,279 dedup / 170,524 full)"]
        B --> D["Validation Split (56,961 rows, 57 frauds)"]
        B --> E["Held-Out Test Split (56,962 rows, 75 frauds)"]
    end

    subgraph Models ["2. Unsupervised Training & ONNX Export"]
        C --> M1["Full-Covariance GMM (K=10) -> NLL Score"]
        C --> M2["PyTorch 12D Autoencoder -> Export to ONNX (14.2 KB)"]
        D --> CAL["Freeze Tie-Safe FPR Cutoffs & Out-of-Sample PSI Baselines"]
    end

    subgraph Serving ["3. Production Serving & MLOps (PyTorch-Free)"]
        IN["Incoming Transaction(s) (29 Features)"] --> API["FastAPI Microservice (Docker / Render)"]
        IN --> UI["Streamlit 3-Tab Workbench (Direct or HTTP)"]
        API --> ENG["FraudTriageEngine (src/inference.py · 0.65ms p95)"]
        UI --> ENG
        M1 --> ENG
        M2 --> ENG
        CAL --> ENG
        ENG --> ROI["Financial ROI & Queue Exposure ($15/alert)"]
        ENG --> DRIFT["DriftMonitor (PSI + KS-Stat)"]
    end
```

---

## Production Evaluation & Benchmarks

All detectors are trained exclusively on legitimate historical transactions and evaluated on the final 20% chronological test window (`test.csv`, `N = 56,962`, `75` frauds).

### 1. Golden Held-Out Detection Benchmark

| Model / Architecture | Paradigm | Test AP (PR-AUC) | Test ROC-AUC | Recall @ Val FPR <= 0.10% | Precision @ Val FPR <= 0.10% | Test Alerts (TP / FP) | Top-100 Prec / Rec |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Isolation Forest (`n=200`) | Unsupervised Tree | `0.0358` | `0.9470` | `0.00%` (0/75) | `0.00%` | `42` (0 / 42) | `4.00%` / `5.33%` |
| Single Gaussian (`K=1`) | Unsupervised Mahalanobis | `0.1443` | `0.9594` | `0.00%` (0/75) | `0.00%` | `37` (0 / 37) | `26.00%` / `34.67%` |
| Deep Autoencoder (`12D`) | Unsupervised Neural Manifold | `0.2453` | **`0.9274`** | `29.33%` (22/75) | `42.31%` | `52` (22 / 30) | `35.00%` / `46.67%` |
| **Full-Covariance GMM (`K=10`)** | **Unsupervised Density Mixture** | **`0.4833`** | `0.9106` | **`76.00%` (57/75)** | **`61.96%`** | **`92` (57 / 35)** | **`57.00%` / `76.00%`** |
| **Validation Hybrid (`alpha=1.00`)** | **Calibrated Standardized Blend** | **`0.4833`** | `0.9106` | **`76.00%` (57/75)** | **`61.96%`** | **`92` (57 / 35)** | **`57.00%` / `76.00%`** |
| *Logistic Regression (Balanced)* | *Supervised Reference Ceiling* | *`0.7438`* | *`0.9821`* | *`80.00%` (60/75)* | *`49.59%`* | *`121` (60 / 61)* | *`54.00%` / `72.00%`* |

*Metric Note:* Phase 2 reports scikit-learn non-interpolated Average Precision (`AP = 0.4833` for GMM); Phase 1 reported trapezoidal PR-AUC (`0.4736`). Validation AP sweep across blend weights $\alpha \in [0, 1]$ degraded monotonically when mixing AE with GMM, so the pipeline honestly selected $\alpha = 1.00$ rather than deploying a diluted ensemble.

### 2. Dollar-Weighted Financial ROI Audit (`C_review = $15.00/alert`)

| Operating Policy | Alerts | TP | FP | Fraud Prevented | Review Spend | Net Savings | $ Capture | ROI |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **GMM @ 0.1% Val FPR (`> 114.75`)** | **92** | **57** | **35** | **$5,327.25** | **$1,380.00** | **+$3,947.25** | **68.92%** | **3.86x** |
| AE @ 0.1% Val FPR (`> 9.78`) | 52 | 22 | 30 | $342.96 | $780.00 | -$437.04 | 4.44% | 0.44x |
| GMM @ 0.5% Val FPR (`> 68.72`) | 251 | 59 | 192 | $5,340.56 | $3,765.00 | +$1,575.56 | 69.10% | 1.42x |
| AE @ 0.5% Val FPR (`> 3.06`) | 194 | 53 | 141 | $5,231.79 | $2,910.00 | +$2,321.79 | 67.69% | 1.80x |
| GMM @ 1.0% Val FPR (`> 60.69`) | 405 | 59 | 346 | $5,340.56 | $6,075.00 | -$734.44 | 69.10% | 0.88x |
| GMM ROI-Optimal (`> 137.55`, val-tuned) | 73 | 47 | 26 | $4,593.17 | $1,095.00 | +$3,498.17 | 59.43% | **4.19x** |

*Operational Takeaway:* Loosening GMM from `0.1%` to `0.5%` FPR adds `159` false alarms (`$2,385` review cost) to catch only 2 extra frauds worth `$13.31`. High-MSE micro-dollar alerts (`Amount < $15`) should be routed to automated 3DS/OTP challenges rather than manual analyst queues.

### 3. CPU Inference Latency & Throughput (`scripts/benchmark_latency.py`)

| Workload (GMM + ONNX Runtime, CPU) | Mean | p50 | p95 | p99 | Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Single Transaction (`n = 500`) | `0.619 ms` | `0.613 ms` | **`0.651 ms`** | `0.695 ms` | ~1,615 tx/sec |
| 1,000-Row Batch (`20` runs) | `1.93 ms` | — | `2.18 ms` | — | **`516,848 tx/sec`** |

### 4. Concept Drift Baseline Calibration (Held-Out `test.csv`)

| Signal | In-Sample Train Baseline PSI | Out-of-Sample Val Baseline PSI | Status |
| :--- | :---: | :---: | :---: |
| `gmm_score` | `0.6084` *(false alarm)* | **`0.0114`** | `STABLE` |
| `ae_score` | `1.7645` *(false alarm)* | **`0.0215`** | `STABLE` |
| `V12` *(feature)* | `0.2918` | **`0.2918`** | `DRIFT_ALERT` |
| `V14` *(feature)* | `0.1132` | **`0.1132`** | `WATCH` |
| Synthetic Shift (`V14 - 1.5`, `Amount x 2.5`) | `12.4339` | **`12.4336`** | `DRIFT_ALERT` |

---

## Error Analysis & The 18-Fraud PCA Ceiling

An exhaustive disagreement audit across all 75 held-out frauds showed **0 AE-only hits** (every fraud caught by the Autoencoder was also caught by GMM) and proved that both models miss the **exact same 18 frauds**. Decomposing Autoencoder reconstruction error identified the primary behavioral drivers: **V14** (`123.28x` fraud/legit MSE ratio), **V17** (`137.34x`), and **V12** (`59.79x`).

| Subgroup (`Val FPR <= 0.10%`) | $n$ | Median Amount [IQR] | V14 Median | V17 Median | V12 Median | Diagnosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Both Caught (Consensus)** | `22` | `$1.00` [0.77, 3.79] | **`-11.93`** | **`-5.73`** | **`-6.40`** | Extreme card-testing probes |
| **GMM Only** | `35` | `$10.70` [0.98, 139.34] | **`-6.28`** | **`-2.52`** | **`-3.81`** | Moderate multivariate outliers |
| **Missed by Both** | `18` | **`$7.80`** [2.28, 36.89] | **`-1.89`** | **`+1.33`** | **`-0.17`** | **Inseparable in 29D PCA space** |

**Engineering Finding:** The 18 missed frauds sit directly inside the high-density legitimate PCA manifold with normal retail amounts. Overcoming this ceiling requires upstream contextual signals (device velocity, IP-billing mismatch, merchant category risk) rather than deeper architectures on PCA features alone.

---

## Modeling Details & Ablations

<details>
<summary><b>Click to expand: Chronological Splits, Deduplication Ablation, AE Bottleneck Sweep & Intrinsic Geometry</b></summary>

### 1. Chronological Partitioning & Duplicate Feature Audit
* **Splits:** Train Legit Full (`170,524` rows, `0` frauds) -> Train Legit Dedup (`165,279` rows after removing `5,245` exact 29D feature duplicates, `3.076%`) -> Validation (`56,961` rows, `57` frauds) -> Held-Out Test (`56,962` rows, `75` frauds).
* **Deduplication Ablation (8D AE):** Training on deduplicated legitimate rows lowered unseen Validation Legit MSE from `0.5953` to **`0.5929`**.

### 2. Model Selection
* **Phase 1 GMM:** Swept $K=1 \dots 10$ (`n_init=5`, full covariance, $\lambda=10^{-6}$). Selected **$K=10$** via BIC minimization ($\text{BIC} = -9,773,479.62$, $\Delta\text{BIC} = -1.02 \times 10^6$ vs. $K=9$).
* **Phase 2 Autoencoder Bottleneck Sweep (`29 -> 22 -> 14 -> d -> 14 -> 22 -> 29`, AdamW, CosineLR):**

| Architecture | Bottleneck ($d$) | Noise ($\sigma$) | Params | Train MSE | Val Legit MSE | Val AP | Val ROC-AUC | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| AE (`d=4`) | 4 | 0.00 | 2,253 | `0.4907` | `0.7418` | `0.0478` | `0.9357` | Underfitting |
| AE (`d=8`) | 8 | 0.00 | 2,369 | `0.3506` | `0.5929` | `0.0683` | `0.9449` | Baseline |
| **AE (`d=12`)** | **12** | **0.00** | **2,485** | **`0.2967`** | **`0.4860`** | **`0.1222`** | **`0.9467`** | **Optimal** |
| AE (`d=16`) | 16 | 0.00 | 2,601 | `0.2884` | `0.5121` | `0.0785` | `0.9415` | Overfitting |
| DAE (`d=12`) | 12 | 0.05 | 2,485 | `0.3068` | `0.5405` | `0.0846` | `0.9531` | Lower tail AP |

### 3. Intrinsic Unsupervised Geometry & Consensus (Zero Labels Used)
* **Manifold Clustering (10,000 unlabeled test rows):** The 12D AE latent space achieved Silhouette **`0.1836`**, Davies-Bouldin **`1.5472`**, and Calinski-Harabasz **`1048.19`** (vs. `0.0364` / `4.4603` / `168.82` in raw 29D GMM space).
* **Unsupervised Consensus (99.9% train quantile):** Spearman $\rho = 0.5049$, Cohen's $\kappa = 0.6918$, Jaccard `0.5294` across `72` consensus alerts (post-hoc audit: `34` true frauds at `47.22%` precision).

</details>

---

## Research Deliverables & Notebooks

* **Papers & Slides:**
  * [Phase 2 IEEE Conference Paper (PDF)](docs/phase2_dl_ieee/main.pdf) · [LaTeX Source](docs/phase2_dl_ieee/main.tex)
  * [Combined 20-Slide Presentation Deck (PDF)](docs/phase2_dl_presentation/Card_Fraud_Triage_Presentation.pdf) · [HTML Deck](docs/phase2_dl_presentation/presentation.html)
  * [Phase 1 IEEE Technical Report (PDF)](docs/phase1_ml/card_fraud_triage_ieee.pdf)
* **Executed Notebooks:**
  * Phase 1 (ML): [`01_eda_and_quality`](notebooks/phase1_ml_01_eda_and_quality.ipynb) · [`02_gmm_selection`](notebooks/phase1_ml_02_gmm_selection.ipynb) · [`03_gmm_evaluation`](notebooks/phase1_ml_03_gmm_evaluation.ipynb)
  * Phase 2 (DL): [`01_autoencoder_training`](notebooks/phase2_dl_01_autoencoder_training.ipynb) · [`02_unsupervised_metrics`](notebooks/phase2_dl_02_unsupervised_metrics.ipynb) · [`03_gmm_vs_ae_triage`](notebooks/phase2_dl_03_gmm_vs_ae_triage.ipynb)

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
│   ├── best_autoencoder.pt        # Original PyTorch checkpoint (training/parity ref)
│   └── scaler*.joblib             # Leak-free 29D StandardScalers
├── src/
│   ├── inference.py               # PyTorch-free FraudTriageEngine + feature attribution
│   ├── financial_triage.py        # Dollar-weighted ROI & queue exposure module
│   ├── drift.py                   # PSI & Kolmogorov-Smirnov DriftMonitor
│   ├── autoencoder.py             # PyTorch FraudAutoencoder architecture & trainer
│   ├── preprocess.py              # Chronological anti-leakage pipeline & dedup
│   ├── data_audit.py              # Data ingestion & invariant checks
│   └── unsupervised_metrics.py    # Silhouette, DB, CH & pseudo-label consensus
├── scripts/
│   ├── prepare_part1_artifacts.py # ONNX export, parity check & config freezing
│   ├── prepare_part2_artifacts.py # Out-of-sample drift baselines & ROI audit
│   └── benchmark_latency.py       # CPU p50/p95/p99 & batch throughput profiler
├── tests/
│   ├── test_inference.py          # Unit tests (scoring, ROI math, synthetic drift)
│   └── test_api.py                # FastAPI integration & schema rejection tests
├── notebooks/                     # Phase 1 (GMM) & Phase 2 (AE) executed notebooks
├── docs/                          # IEEE PDFs, LaTeX sources & slide decks
├── Dockerfile                     # Lean python:3.12-slim PyTorch-free container
├── requirements-prod.txt          # Minimal API & ONNX Runtime dependencies
├── requirements.txt               # Streamlit Cloud dependencies (-r requirements-prod.txt)
├── requirements-train.txt         # Full notebook & PyTorch training dependencies
└── .github/workflows/ci.yml       # Automated pytest CI pipeline
```

---

## Quickstart & Reproduction

### 1. Run the Live Stack Locally (API + Analyst Workbench)

```bash
git clone https://github.com/palak22291/card-fraud-triage.git
cd card-fraud-triage
pip install -r requirements.txt

# Terminal 1: Start FastAPI microservice (Swagger UI at http://127.0.0.1:8000/docs)
uvicorn api.main:app --reload

# Terminal 2: Launch 3-tab Streamlit Analyst Workbench
streamlit run app/streamlit_app.py
```

### 2. Run Automated Tests, Benchmarks & Docker

```bash
python -m pytest -v
python scripts/benchmark_latency.py

# Containerized API
docker build -t card-fraud-api .
docker run -p 8000:8000 card-fraud-api
```

### 3. Reproduce Training & Notebooks from Scratch (Optional)

Place Kaggle's `creditcard.csv` into `data/raw/`, install `requirements-train.txt`, and run:

```bash
pip install -r requirements-train.txt
python src/data_audit.py
python -m src.preprocess
python scripts/prepare_part1_artifacts.py
python scripts/prepare_part2_artifacts.py
```

---

## Future Engineering Roadmap

1. **Upstream Contextual Signals:** Break past the 18-fraud PCA ceiling by adding device velocity counters, cross-border IP-billing mismatch, and merchant category risk (MCC) features.
2. **Semi-Supervised Active Learning:** Feed human analyst dispositions from the daily top-K alert queue back into a lightweight online boundary updater.
3. **Sliding-Window Adaptation:** Implement streaming EM updates on legitimate traffic to adapt to seasonal shopping surges without full retraining.

---

## License

This project is open-source under the [MIT License](LICENSE).