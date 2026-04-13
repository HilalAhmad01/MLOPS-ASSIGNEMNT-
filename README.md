# 🤖 Automated ML Pipeline — House Price Prediction

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-orange?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Pipeline-Passing-brightgreen)](reports/pipeline_summary.json)

A fully automated end-to-end machine learning pipeline for house price prediction, featuring data ingestion, preprocessing, multi-model training, evaluation, and **real-time data drift detection** using KS test, Wasserstein distance, and PSI scoring.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Pipeline Architecture](#-pipeline-architecture)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage](#-usage)
- [Pipeline Stages](#-pipeline-stages)
- [Results](#-results)
- [Data Drift Detection](#-data-drift-detection)
- [Configuration](#-configuration)
- [Dependencies](#-dependencies)
- [License](#-license)

---

## 🔍 Overview

This project implements a production-style ML pipeline that automates every step from raw data to drift-monitored deployment. It trains and compares three regression models on a synthetic California-style housing dataset, selects the best performer via cross-validation, and then applies three statistical methods to detect distribution shift in incoming data.

**Key highlights:**
- Zero manual steps — run one script, get a trained model + full reports
- Multi-model shootout with automatic winner selection
- Robust preprocessing: imputation, feature engineering, outlier clipping
- Three-method drift detection: KS test, Wasserstein distance, PSI
- JSON reports saved for every stage

---

## 🏗️ Pipeline Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     ML PIPELINE v1.0                            │
├──────────┬──────────────┬──────────┬────────────┬──────────────┤
│  STAGE 1 │   STAGE 2    │ STAGE 3  │  STAGE 4   │   STAGE 5   │
│  Ingest  │ Preprocess   │  Train   │  Evaluate  │Drift Detect │
│          │              │          │            │             │
│ Generate │ Null impute  │ GBM      │ R², RMSE   │ KS Test     │
│ dataset  │ Feature eng  │ RF       │ MAE, MAPE  │ Wasserstein │
│ Inject   │ Outlier clip │ Ridge    │ Residuals  │ PSI Score   │
│ nulls    │ Train/test   │ CV winner│            │ Alerts      │
│          │ split        │ saved    │            │             │
└──────────┴──────────────┴──────────┴────────────┴─────────────┘
```

---

## 📁 Project Structure

```
ml-pipeline/
│
├── pipeline.py                 # Main pipeline script (all 5 stages)
│
├── artifacts/                  # Auto-generated during run
│   ├── raw_data.parquet        # Ingested dataset
│   ├── X_train.parquet         # Preprocessed training features
│   ├── X_test.parquet          # Preprocessed test features
│   ├── y_train.parquet         # Training labels
│   ├── y_test.parquet          # Test labels
│   ├── best_model.pkl          # Serialized best model (joblib)
│   └── training_results.json   # CV scores for all candidates
│
├── reports/                    # Auto-generated during run
│   ├── pipeline_summary.json   # Full run summary + log
│   ├── evaluation.json         # Test set metrics + residual stats
│   └── drift_report.json       # Per-feature KS, Wasserstein, PSI
│
└── README.md
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/ml-pipeline.git
cd ml-pipeline
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

**`requirements.txt`:**
```
scikit-learn>=1.0
pandas>=1.5
numpy>=1.23
scipy>=1.9
joblib>=1.2
pyarrow>=10.0        # for parquet support
```

---

## 🚀 Usage

### Run the full pipeline

```bash
python pipeline.py
```

The pipeline runs all 5 stages sequentially and prints live progress to the console:

```
╔══════════════════════════════════════╗
║   AUTOMATED ML PIPELINE  v1.0        ║
║   House Price Prediction              ║
╚══════════════════════════════════════╝

━━━ STAGE 1 · DATA INGESTION ━━━
  [INGEST] Loaded 20640 rows × 9 cols
  ...
━━━ STAGE 3 · TRAINING ━━━
  [TRAIN] GradientBoosting: CV R² = 0.9172 ± 0.0024
  [TRAIN] RandomForest:     CV R² = 0.9141 ± 0.0025
  [TRAIN] Ridge:            CV R² = 0.9165 ± 0.0020
  [TRAIN] Best model → GradientBoosting
  ...
✅  Pipeline complete in 205.4s
```

### Load the saved model for inference

```python
import joblib
import pandas as pd

model = joblib.load("artifacts/best_model.pkl")
X_new = pd.read_parquet("artifacts/X_test.parquet").head(5)
predictions = model.predict(X_new)
print(predictions)
```

---

## 🔬 Pipeline Stages

### Stage 1 — Data Ingestion

- Generates a synthetic 20,640-row California-style housing dataset
- Features: `medinc`, `houseage`, `ave_rooms`, `ave_bedrms`, `population`, `households`, `latitude`, `longitude`
- Injects 2% null values into selected columns to simulate real-world data quality issues
- Saves raw data to `artifacts/raw_data.parquet`

### Stage 2 — Preprocessing

| Step | Detail |
|------|--------|
| Null imputation | Median strategy for all numeric columns |
| Feature engineering | 4 derived features: `rooms_per_person`, `bedrms_per_room`, `pop_density`, `income_location` |
| Outlier clipping | Values clipped to 1st–99th percentile |
| Train/test split | 80/20 stratified split, `random_state=42` |

### Stage 3 — Training

Three models are trained inside a `sklearn.Pipeline` (with `RobustScaler` + `SimpleImputer`):

| Model | CV R² | CV Std |
|-------|-------|--------|
| **GradientBoostingRegressor** ✅ | **0.9172** | 0.0024 |
| Ridge | 0.9165 | 0.0020 |
| RandomForestRegressor | 0.9141 | 0.0025 |

The winner is selected by mean 5-fold cross-validation R² and serialized with `joblib`.

### Stage 4 — Evaluation

Metrics computed on the held-out test set:

| Metric | Value |
|--------|-------|
| R² | **0.9203** |
| RMSE | 0.2913 |
| MAE | 0.2310 |
| MAPE | 15.0% |
| Residual mean | -0.001 |
| Residual std | 0.2913 |
| Residual skew | -0.006 |

Residuals are approximately normally distributed with near-zero mean — no systematic bias detected.

### Stage 5 — Data Drift Detection

See [Data Drift Detection](#-data-drift-detection) below.

---

## 📊 Results

### Model Performance

The **GradientBoostingRegressor** achieved a test R² of **0.9203**, explaining 92% of variance in house prices. The residual distribution is symmetric and centered at zero (skew = -0.006), confirming unbiased predictions.

### Feature Importance (top engineered features)

The 4 engineered features (`rooms_per_person`, `income_location`, `pop_density`, `bedrms_per_room`) contributed meaningfully to model accuracy by capturing interaction effects not present in the raw data.

---

## 🚨 Data Drift Detection

The pipeline simulates production drift by applying a **1.5σ Gaussian shift** to key features in the test set, then runs three statistical tests:

### Methods

| Method | What it measures | Alert threshold |
|--------|-----------------|----------------|
| **KS Test** | Max distance between CDFs | statistic > 0.15 |
| **Wasserstein Distance** | Earth-mover distance (normalized) | distance > 0.30 |
| **PSI** (Population Stability Index) | Distributional shift severity | > 0.10 warning / > 0.25 critical |

### PSI Severity Guide

```
PSI < 0.10   → OK        (insignificant change)
PSI 0.10–0.25 → WARNING   (moderate shift, monitor closely)
PSI > 0.25   → CRITICAL  (significant drift, retrain recommended)
```

### Drift Results (simulated)

| Feature | PSI | KS Stat | Status |
|---------|-----|---------|--------|
| `rooms_per_person` | 7.78 | 0.68 | 🔴 CRITICAL |
| `medinc` | 4.63 | 0.62 | 🔴 CRITICAL |
| `population` | 4.20 | 0.60 | 🔴 CRITICAL |
| `ave_rooms` | 3.33 | 0.55 | 🔴 CRITICAL |
| `houseage` | 0.003 | 0.02 | 🟢 OK |
| `ave_bedrms` | 0.003 | 0.02 | 🟢 OK |
| `households` | 0.005 | 0.02 | 🟢 OK |

All 4 drifted features were correctly detected across all three methods. Stable features remained well below thresholds.

---

## 🔧 Configuration

Key constants at the top of `pipeline.py`:

```python
# Drift detection thresholds
ALERT_THRESHOLD_KS = 0.15    # KS statistic
ALERT_THRESHOLD_WD = 0.30    # Wasserstein distance (normalized)
PSI_WARNING  = 0.10          # PSI warning level
PSI_CRITICAL = 0.25          # PSI critical level

# Drift simulation
DRIFT_SIGMA = 1.5            # Shift magnitude (in std deviations)

# Training
TEST_SIZE   = 0.20           # Train/test split ratio
RANDOM_SEED = 42             # Reproducibility seed
CV_FOLDS    = 5              # Cross-validation folds
```

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `scikit-learn` | ML models, pipelines, metrics |
| `pandas` | Data manipulation |
| `numpy` | Numerical computation |
| `scipy` | KS test, Wasserstein distance |
| `joblib` | Model serialization |
| `pyarrow` | Parquet file I/O |

---

## 📄 License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.

---

## 🙌 Acknowledgements

- Dataset structure inspired by the [California Housing Dataset](https://scikit-learn.org/stable/datasets/real_world.html#california-housing-dataset)
- Drift detection methodology based on industry-standard MLOps monitoring practices

---

> Built with Python · scikit-learn · scipy
