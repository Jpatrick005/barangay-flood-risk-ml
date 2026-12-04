"""Automated pytest verification suite for Barangay Flood Risk ML Pipeline & Streamlit App."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explain import build_shap_explainer, explain_single_prediction
from src.features import (
    CLASS_LABELS,
    ID_COLUMN,
    RAW_FEATURE_COLUMNS,
    validate_input_dataframe,
)
MODEL_PATH = PROJECT_ROOT / "models" / "best_flood_pipeline.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
SHAP_BG_PATH = PROJECT_ROOT / "models" / "shap_background.csv"
ASSETS_DIR = PROJECT_ROOT / "assets"
DATA_PATH = PROJECT_ROOT / "data" / "S3_barangay_flood_risk.csv"


@pytest.fixture(scope="module")
def loaded_artifacts():
    assert MODEL_PATH.exists(), f"Missing trained pipeline at {MODEL_PATH}"
    assert METADATA_PATH.exists(), f"Missing model metadata at {METADATA_PATH}"
    assert SHAP_BG_PATH.exists(), f"Missing SHAP background at {SHAP_BG_PATH}"

    pipeline = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    bg_df = pd.read_csv(SHAP_BG_PATH)
    explainer_bundle = build_shap_explainer(pipeline, bg_df, max_kernel_background=40)
    return pipeline, metadata, bg_df, explainer_bundle


def test_required_assets_and_metadata_exist(loaded_artifacts):
    _, metadata, _, _ = loaded_artifacts
    expected_assets = [
        "eda_01_class_distribution.png",
        "eda_02_rainfall_elevation_by_risk.png",
        "eda_03_water_proximity_tide.png",
        "eda_04_drainage_soil_impact.png",
        "eda_05_urban_history_factors.png",
        "eda_06_correlation_heatmap.png",
        "eval_01_model_comparison.png",
        "eval_02_confusion_matrix.png",
        "eval_03_multiclass_roc_curves.png",
        "eval_04_ordinal_error_analysis.png",
        "shap_01_global_importance_bar.png",
        "shap_02_severe_risk_beeswarm.png",
        "shap_03_single_barangay_explanation.png",
    ]
    for fname in expected_assets:
        path = ASSETS_DIR / fname
        assert path.exists() and path.stat().st_size > 10_000, f"Missing or tiny chart: {fname}"

    assert metadata["dataset"]["n_rows"] == 1800
    assert metadata["dataset"]["n_cols"] == 13
    assert len(metadata["model_comparison"]) == 4
    assert sum(1 for m in metadata["model_comparison"] if m["is_winner"]) == 1
    assert len(metadata["sample_batch_rows"]) == 10


def test_barangay_id_strictly_excluded_from_model_predictions(loaded_artifacts):
    pipeline, metadata, _, _ = loaded_artifacts
    row = pd.DataFrame([metadata["demo_presets"]["Moderate Urban Barangay"]])

    row_id_a = row.copy()
    row_id_a.insert(0, ID_COLUMN, "B0001")
    row_id_b = row.copy()
    row_id_b.insert(0, ID_COLUMN, "B9999")

    probs_base = pipeline.predict_proba(row)
    probs_a = pipeline.predict_proba(row_id_a)
    probs_b = pipeline.predict_proba(row_id_b)

    assert np.allclose(probs_base, probs_a, atol=1e-12)
    assert np.allclose(probs_base, probs_b, atol=1e-12)

    transformed = pipeline.named_steps["preprocessor"].transform(row_id_a)
    assert ID_COLUMN not in transformed.columns


def test_single_prediction_probabilities_and_local_shap(loaded_artifacts):
    pipeline, metadata, bg_df, explainer_bundle = loaded_artifacts
    row = pd.DataFrame([metadata["demo_presets"]["Moderate Urban Barangay"]])

    result = explain_single_prediction(
        pipeline=pipeline,
        single_row_df=row,
        background_raw_df=bg_df,
        top_k=5,
        explainer_bundle=explainer_bundle,
        nsamples=80,
    )

    assert result["predicted_class"] in CLASS_LABELS
    probs = list(result["probabilities"].values())
    assert len(probs) == 4
    assert np.isclose(sum(probs), 1.0, atol=1e-6)
    assert all(0.0 <= p <= 1.0 for p in probs)
    assert len(result["top_contributions"]) == 5
    assert np.all(np.isfinite(result["top_contributions"]["shap_value"].to_numpy()))


def test_extreme_low_and_severe_edge_cases(loaded_artifacts):
    pipeline, metadata, _, _ = loaded_artifacts
    low_df = pd.DataFrame([metadata["demo_presets"]["Low-Risk Upland Barangay"]])
    severe_df = pd.DataFrame([metadata["demo_presets"]["Severe Coastal Typhoon Scenario"]])

    low_probs = pipeline.predict_proba(low_df)[0]
    sev_probs = pipeline.predict_proba(severe_df)[0]

    assert np.isclose(low_probs.sum(), 1.0, atol=1e-6)
    assert np.isclose(sev_probs.sum(), 1.0, atol=1e-6)
    assert CLASS_LABELS[int(np.argmax(low_probs))] == "Low"
    assert CLASS_LABELS[int(np.argmax(sev_probs))] in ("High", "Severe")
    assert sev_probs[3] > low_probs[3] + 0.50


def test_input_validation_rejects_invalid_and_handles_missing_numeric(loaded_artifacts):
    pipeline, metadata, _, _ = loaded_artifacts
    base_row = dict(metadata["demo_presets"]["Moderate Urban Barangay"])

    # 1. Missing required column
    bad_missing_col = pd.DataFrame([base_row]).drop(columns=["rainfall_24h_mm"])
    _, errs, _ = validate_input_dataframe(bad_missing_col)
    assert any("Missing required column" in e for e in errs)

    # 2. Out-of-range numeric value
    bad_range = dict(base_row)
    bad_range["impervious_surface_ratio"] = 1.8
    bad_range["elevation_m"] = -10.0
    _, errs, _ = validate_input_dataframe(pd.DataFrame([bad_range]))
    assert len(errs) >= 2

    # 3. Non-numeric string in numeric field & invalid category
    bad_types = dict(base_row)
    bad_types["rainfall_24h_mm"] = "heavy"
    bad_types["soil_type"] = "Volcanic"
    _, errs, _ = validate_input_dataframe(pd.DataFrame([bad_types]))
    assert any("non-numeric" in e for e in errs)
    assert any("invalid value" in e for e in errs)

    # 4. Graceful missing numeric imputation for batch CSV
    missing_num = dict(base_row)
    missing_num["rainfall_24h_mm"] = np.nan
    missing_num["drainage_condition"] = np.nan
    cleaned, errs, warns = validate_input_dataframe(
        pd.DataFrame([missing_num]), allow_missing_numeric=True
    )
    assert errs == []
    assert len(warns) >= 2
    probs = pipeline.predict_proba(cleaned)[0]
    assert np.isclose(probs.sum(), 1.0, atol=1e-6)
    assert np.all(np.isfinite(probs))


def test_batch_csv_inference_on_sample_barangays(loaded_artifacts):
    pipeline, metadata, _, _ = loaded_artifacts
    batch_df = pd.DataFrame(metadata["sample_batch_rows"])
    assert ID_COLUMN in batch_df.columns
    assert all(col in batch_df.columns for col in RAW_FEATURE_COLUMNS)

    cleaned, errs, _ = validate_input_dataframe(batch_df, allow_missing_numeric=True)
    assert errs == []

    probs = pipeline.predict_proba(cleaned)
    assert probs.shape == (len(batch_df), 4)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)
    preds = [CLASS_LABELS[i] for i in np.argmax(probs, axis=1)]
    assert len(set(preds)) >= 3, "Sample 10 barangays should span multiple risk levels"


def test_streamlit_app_renders_cleanly_without_exceptions():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=30)
    at.run()
    assert not at.exception, f"Streamlit app raised exception: {at.exception}"
    assert len(at.tabs) == 4
    # Click the Severe Coastal Typhoon Scenario preset button and re-submit form
    severe_btn = [b for b in at.button if "Severe Coastal" in b.label][0]
    severe_btn.click().run()
    assert not at.exception, f"Streamlit app raised exception after preset click: {at.exception}"

