# Barangay Flood Risk Classification & Screening App (CS 105 — Dataset S3)

> **Synthetic Data Disclaimer (Educational Use Only):** This project is trained exclusively on **Dataset S3 (`S3_barangay_flood_risk.csv`)**, a course-provided synthetic dataset modeled on a Philippine / Western Visayas context. All model predictions, risk probabilities, and preparedness notes in this repository and web app are strictly for **educational purposes only** and **must NOT** be used for real-world disaster response, evacuation orders, or emergency management decisions.

---

## Executive Summary

This repository implements an end-to-end **4-class ordinal, imbalanced multiclass machine learning pipeline** and **4-tab Streamlit web application** for barangay-level flood risk screening (`Low`, `Moderate`, `High`, `Severe`) designed for Barangay DRRMO / LGU preparedness workflows.

- **Dataset Audit (`data/S3_barangay_flood_risk.csv`):** `1,800` barangays × `13` columns, `0` raw missing values, `0` exact duplicates, strict exclusion of `barangay_id` (`B0001`–`B1800`) from model features, and pronounced ordinal class imbalance: **Low `45.0%` (810)**, **Moderate `30.0%` (540)**, **High `17.0%` (306)**, and **Severe `8.0%` (144)** (`5.625:1` Low:Severe ratio).
- **Zero-Leakage Pipeline (`src/features.py`):** Stratified 80/20 train/test split (`1,440` train / `360` untouched test, `random_state=42`). Stateless `FloodFeatureEngineer` (+9 hydrological/geographic features) and `ColumnTransformer` (defensive median/mode imputation, `StandardScaler`, ordinal drainage encoding, one-hot soil encoding) are fit strictly inside each 5-fold Stratified CV fold.
- **Selected Model (Strict 5-Fold CV Macro F1 Winner):** **Stacking Ensemble** combining 4 diverse Level-0 base models (Balanced Logistic Regression, Tuned kNN, Balanced Random Forest, and Tuned LightGBM) via out-of-fold probabilities into a tuned Logistic Regression meta-learner.

---

## Verified 4-Model Benchmark (5-Fold CV & Untouched Held-Out Test Set, N = 360)

All metrics below are generated directly from `notebooks/flood_risk_ml_pipeline.ipynb` and persisted in `models/model_metadata.json`.

| Model | 5-Fold CV Macro F1 | Test Accuracy | Test Macro Precision | Test Macro Recall | Test Macro F1 | Test Severe F1 | Test Severe Recall | Test Macro ROC-AUC | Test QWK |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **★ Stacking Ensemble (Selected)** | **0.6411 ± 0.0246** | **0.6528** | 0.5825 | **0.6013** | **0.5897** | **0.6250** | 0.6897 | **0.8817** | **0.7932** |
| LightGBM Classifier | 0.5760 ± 0.0269 | 0.6167 | 0.5374 | 0.5683 | 0.5489 | 0.5217 | 0.6207 | 0.8406 | 0.7335 |
| k-Nearest Neighbors (kNN) | 0.4813 ± 0.0327 | 0.5833 | **0.6102** | 0.4704 | 0.4941 | 0.3784 | 0.2414 | 0.8045 | 0.6873 |
| Decision Tree (Baseline) | 0.4722 ± 0.0300 | 0.4778 | 0.4361 | 0.4940 | 0.4492 | 0.4884 | **0.7241** | 0.7253 | 0.5748 |

### Winning Model Per-Class Test Performance (`Stacking Ensemble`, N = 360)

| Flood Risk Level | Test Support | Precision | Recall | F1-Score | One-vs-Rest ROC-AUC |
|---|---:|---:|---:|---:|---:|
| **Low** | 162 | 0.8187 | 0.8642 | 0.8408 | 0.9352 |
| **Moderate** | 108 | 0.5248 | 0.4907 | 0.5072 | 0.7780 |
| **High** | 61 | 0.4151 | 0.3607 | 0.3860 | 0.8525 |
| **Severe** | 29 | 0.5714 | 0.6897 | 0.6250 | **0.9611** |

### Key Error Analysis & SHAP Interpretability Highlights

- **Ordinal Safety Accuracy:** **`98.33%` (`354 / 360`)** of held-out test predictions land exact (`65.28%`) or within ±1 adjacent risk tier (`33.06%`).
- **Zero Catastrophic 3-Level Jumps:** `0` actual `Severe` barangays were predicted `Low`, and `0` `Low` barangays were predicted `Severe`.
- **Minority-Class Capture:** **`28 / 29` (`96.55%`)** of actual `Severe` test barangays were flagged as `Severe` (`20`) or `High` (`8`); only `1` actual `Severe` barangay (`B1708`) was under-predicted by 2 tiers as `Moderate` (with `44.4%` High-risk probability).
- **Top Global SHAP Drivers:** `Drainage Condition (Poor↑)` (`0.2574`), `24-Hour Rainfall (mm)` (`0.2523`, #1 `Severe` driver), `Elevation (m)` (`0.1884`), `Flood History × Rain Stress` (`0.1305`, engineered feature), `Distance to River (m)` (`0.1066`), and `Soil Type: Clay` (`0.0895`).
- **Feature Engineering Ablation (5-Fold CV Macro F1 on Train):** Adding our 9 hydrological features improved LightGBM (`0.5461 → 0.5643`, `+0.0182`) and Logistic Regression (`0.6117 → 0.6163`, `+0.0046`).

---

## Repository Structure

```text
.
├── .streamlit/
│   └── config.toml                        # Streamlit theme & server configuration
├── assets/                                # 13 high-DPI EDA, Evaluation & SHAP PNG charts
│   ├── eda_01_class_distribution.png
│   ├── eda_02_rainfall_elevation_by_risk.png
│   ├── eda_03_water_proximity_tide.png
│   ├── eda_04_drainage_soil_impact.png
│   ├── eda_05_urban_history_factors.png
│   ├── eda_06_correlation_heatmap.png
│   ├── eval_01_model_comparison.png
│   ├── eval_02_confusion_matrix.png
│   ├── eval_03_multiclass_roc_curves.png
│   ├── eval_04_ordinal_error_analysis.png
│   ├── shap_01_global_importance_bar.png
│   ├── shap_02_severe_risk_beeswarm.png
│   └── shap_03_single_barangay_explanation.png
├── data/
│   └── S3_barangay_flood_risk.csv         # Raw Dataset S3 (1,800 x 13)
├── models/
│   ├── best_flood_pipeline.joblib         # Fitted end-to-end Stacking Ensemble Pipeline
│   ├── model_metadata.json                # Verified metrics, schemas, presets & batch rows
│   └── shap_background.csv                # 50-row stratified training background for live SHAP
├── notebooks/
│   └── flood_risk_ml_pipeline.ipynb       # Fully executed EDA, tuning, evaluation & SHAP notebook
├── src/
│   ├── __init__.py
│   ├── features.py                        # Stateless FloodFeatureEngineer, ColumnTransformer & CSV validator
│   └── explain.py                         # Tree/Kernel SHAP utilities for notebook & live Streamlit
├── tests/
│   └── test_pipeline_and_app.py           # 7-test automated pytest suite (pipeline, SHAP, validation, AppTest)
├── app.py                                 # 4-tab production Streamlit web application
├── requirements.txt                       # Lean runtime-only pinned deps (Streamlit Community Cloud)
├── requirements-dev.txt                   # Development, Jupyter notebook & pytest deps
└── README.md
```

---

## Local Setup & Execution (Python 3.12)

### 1. Create Virtual Environment & Install Dependencies

Using **`uv`** (recommended):
```powershell
uv venv --python 3.12 .venv
.venv\Scripts\activate
uv pip install -r requirements-dev.txt
```

Or using standard **`python -m venv`**:
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
```

### 2. Run the Streamlit Web Application Locally
```powershell
streamlit run app.py
```
Open `http://localhost:8501` in your browser to explore all 4 tabs:
1. **Barangay Risk Assessment** (single prediction + 3 demo presets + live local SHAP)
2. **Batch CSV Screening** (download 10-row sample CSV, upload valid/invalid CSV, filter & export predictions)
3. **Flood Trends & EDA Insights** (dataset KPIs + 6 hydrological visualizations)
4. **About Model, Metrics & Ethics** (live-loaded benchmarks, error analysis, SHAP, RA 10173 & Synthetic Data Disclaimer)

### 3. Run the Automated Test Suite (`pytest`)
```powershell
pytest -v tests/test_pipeline_and_app.py
```

### 4. Re-Execute the Full ML Pipeline Notebook
```powershell
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 notebooks/flood_risk_ml_pipeline.ipynb
```

---

## Deploying to Streamlit Community Cloud (Python 3.12)

1. Push this repository to a **public GitHub repository** (ensure every group member commits their assigned module/documentation for commit-history credit).
2. Sign in to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch (`main`), and set **Main file path** to `app.py`.
4. Open **Advanced settings** → choose **Python version: `3.12`**.
5. Click **Deploy** — Streamlit Community Cloud automatically installs only the lean runtime packages pinned in `requirements.txt` and serves `app.py` with `models/best_flood_pipeline.joblib`, `models/model_metadata.json`, `models/shap_background.csv`, and `assets/`.

---

## Data Privacy (RA 10173) & Ethics

- **Zero PII Collected:** Only aggregate barangay-level geographic, weather, drainage, and historical flood indicators are accepted; no personal resident records are ever collected or persisted, aligning with the **Philippine Data Privacy Act of 2012 (Republic Act No. 10173)**.
- **Educational Scope Only:** Synthetic data cannot replace official PAGASA rainfall advisories, Project NOAH hazard maps, or LGU/DRRMO incident command directives.
