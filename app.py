"""CS 105 Machine Learning Final Project — Barangay Flood Risk Screening Web App.

Production 4-tab Streamlit application backed by the trained scikit-learn pipeline
(`models/best_flood_pipeline.joblib`), verified metrics (`models/model_metadata.json`),
and live local SHAP explanations (`src/explain.py`).

EDUCATIONAL USE ONLY: Dataset S3 is synthetic. Predictions must NOT be used for
real-world disaster response, evacuation, or emergency management decisions.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# Ensure repository root is importable for `src.features` during joblib unpickling
APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from src.explain import build_shap_explainer, explain_single_prediction
from src.features import (
    CLASS_LABELS,
    DRAINAGE_CATEGORIES,
    FEATURE_DISPLAY_NAMES,
    FEATURE_VALIDATION_BOUNDS,
    ID_COLUMN,
    RAW_FEATURE_COLUMNS,
    SOIL_CATEGORIES,
    validate_input_dataframe,
)

MODELS_DIR = APP_DIR / "models"
ASSETS_DIR = APP_DIR / "assets"
MODEL_PATH = MODELS_DIR / "best_flood_pipeline.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
SHAP_BG_PATH = MODELS_DIR / "shap_background.csv"

RISK_META: Dict[str, Dict[str, str]] = {
    "Low": {
        "color": "#2E8B57",
        "bg": "#EAF7EF",
        "border": "#2E8B57",
        "badge": "LOW FLOOD RISK",
        "advisory": (
            "Educational Simulation Note: Routine barangay drainage maintenance, "
            "seasonal canal clearing, and standard PAGASA rainfall monitoring are "
            "typically associated with Low-risk profiles."
        ),
    },
    "Moderate": {
        "color": "#B8860B",
        "bg": "#FFF9E6",
        "border": "#E6A817",
        "badge": "MODERATE FLOOD RISK",
        "advisory": (
            "Educational Simulation Note: Heightened weather watch, inspection of "
            "choke-point drainage canals, and early advisory notifications for "
            "low-lying sitio households are typically emphasized at Moderate risk."
        ),
    },
    "High": {
        "color": "#D35400",
        "bg": "#FFF2E6",
        "border": "#E66101",
        "badge": "HIGH FLOOD RISK",
        "advisory": (
            "Educational Simulation Note: Standby Barangay DRRMO response teams, "
            "evacuation-center readiness checks, and pre-positioning of rescue gear "
            "near riverine or coastal zones are commonly prioritized at High risk."
        ),
    },
    "Severe": {
        "color": "#C62828",
        "bg": "#FDECEC",
        "border": "#C62828",
        "badge": "SEVERE FLOOD RISK",
        "advisory": (
            "Educational Simulation Note: Highest screening alert tier — in real LGU "
            "protocols this profile corresponds to priority pre-emptive evacuation "
            "planning, continuous river/tide monitoring, and inter-agency coordination. "
            "(Reminder: This app uses synthetic data for academic demonstration only.)"
        ),
    },
}

st.set_page_config(
    page_title="Barangay Flood Risk Screening (Dataset S3)",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Clean custom CSS for high readability and non-technical usability
st.markdown(
    """
    <style>
    .hero-banner {
        background: linear-gradient(135deg, #0F4C81 0%, #1B6CA8 100%);
        color: #FFFFFF;
        padding: 1.35rem 1.7rem;
        border-radius: 12px;
        margin-bottom: 0.9rem;
        box-shadow: 0 4px 12px rgba(15, 76, 129, 0.14);
    }
    .hero-banner h1 {
        color: #FFFFFF;
        margin: 0 0 0.3rem 0;
        font-size: 1.75rem;
        font-weight: 700;
    }
    .hero-banner p {
        color: #E8F1F8;
        margin: 0;
        font-size: 0.98rem;
    }
    .disclaimer-strip {
        background-color: #FFF4E5;
        border-left: 5px solid #E66101;
        padding: 0.75rem 1.0rem;
        border-radius: 6px;
        margin-bottom: 1.0rem;
        color: #5C3300;
        font-size: 0.92rem;
    }
    .risk-card {
        padding: 1.2rem 1.4rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
    .risk-badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        color: #FFFFFF;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.04em;
        margin-bottom: 0.5rem;
    }
    .section-note {
        background-color: #EAF0F7;
        padding: 0.85rem 1.1rem;
        border-radius: 8px;
        font-size: 0.92rem;
        color: #13293D;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading trained flood risk ML pipeline...")
def load_model_and_explainer():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Trained pipeline not found at {MODEL_PATH}")
    if not SHAP_BG_PATH.exists():
        raise FileNotFoundError(f"SHAP background sample not found at {SHAP_BG_PATH}")

    pipeline = joblib.load(MODEL_PATH)
    bg_df = pd.read_csv(SHAP_BG_PATH)
    explainer_bundle = build_shap_explainer(pipeline, bg_df, max_kernel_background=40)
    return pipeline, bg_df, explainer_bundle


@st.cache_data(show_spinner=False)
def load_metadata() -> Dict[str, Any]:
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata file not found at {METADATA_PATH}")
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_probability_bars(probabilities: Dict[str, float]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.0, 3.6))
    labels = CLASS_LABELS
    values = [probabilities[c] * 100.0 for c in labels]
    colors = [RISK_META[c]["color"] for c in labels]

    bars = ax.barh(labels, values, color=colors, edgecolor="#222222", linewidth=0.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xlabel("Predicted Class Probability (%)")
    ax.set_title("4-Class Flood Risk Probability Profile", fontsize=11.5, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)

    for bar, val in zip(bars, values):
        ax.text(
            val + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.1f}%",
            va="center",
            fontsize=9.5,
            fontweight="bold",
            color="#13293D",
        )
    fig.tight_layout()
    return fig


def plot_local_shap(top_df: pd.DataFrame, predicted_class: str) -> plt.Figure:
    plot_df = top_df.head(8).iloc[::-1].copy()
    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    colors = ["#C62828" if v >= 0 else "#1565C0" for v in plot_df["shap_value"]]

    y_labels = []
    for _, row in plot_df.iterrows():
        fv = row["feature_value"]
        fv_str = f"{fv:.2f}" if isinstance(fv, (float, np.floating)) else str(fv)
        y_labels.append(f"{row['display_name']} ({fv_str})")

    ax.barh(y_labels, plot_df["shap_value"], color=colors, edgecolor="#222222", linewidth=0.5)
    ax.axvline(0.0, color="#222222", linewidth=0.9)
    max_abs = max(float(plot_df["abs_shap"].max()), 0.04)
    ax.set_xlim(-max_abs * 1.28, max_abs * 1.32)
    ax.set_xlabel(f"SHAP Impact on '{predicted_class}' Probability")
    ax.set_title(
        f"Top Local Drivers for '{predicted_class}' Risk (Red = Pushes Higher, Blue = Lower)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", labelsize=8.8)

    for idx, val in enumerate(plot_df["shap_value"]):
        offset = max_abs * 0.03 if val >= 0 else -max_abs * 0.03
        ha = "left" if val >= 0 else "right"
        ax.text(val + offset, idx, f"{val:+.3f}", va="center", ha=ha, fontsize=8.3, fontweight="bold")

    fig.tight_layout()
    return fig


def init_form_defaults(metadata: Dict[str, Any]) -> None:
    if "form_initialized" in st.session_state:
        return
    default_preset = metadata["demo_presets"]["Moderate Urban Barangay"]
    for key, val in default_preset.items():
        st.session_state[f"inp_{key}"] = val
    st.session_state["form_initialized"] = True


def apply_preset(preset_values: Dict[str, Any]) -> None:
    for key, val in preset_values.items():
        st.session_state[f"inp_{key}"] = val


def render_asset_image(filename: str, caption: str) -> None:
    img_path = ASSETS_DIR / filename
    if img_path.exists():
        st.image(str(img_path), caption=caption, width="stretch")
    else:
        st.warning(f"Chart asset '{filename}' is not yet available. Re-run the ML notebook to regenerate it.")


def main() -> None:
    try:
        metadata = load_metadata()
        pipeline, shap_bg_df, explainer_bundle = load_model_and_explainer()
    except Exception as exc:
        st.error(
            "Unable to initialize the trained Barangay Flood Risk pipeline. "
            "Please verify that `models/best_flood_pipeline.joblib`, `models/model_metadata.json`, "
            "and `models/shap_background.csv` exist by running `notebooks/flood_risk_ml_pipeline.ipynb`."
        )
        st.caption(f"Diagnostic detail: {type(exc).__name__}")
        return

    init_form_defaults(metadata)
    win_info = metadata["winning_model"]
    win_test = win_info["test_heldout"]

    # Header Banner
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>Barangay Flood Risk Screening & Preparedness System</h1>
            <p>
                CS 105 Machine Learning Final Project &bull; Dataset S3 (Philippine / Western Visayas Synthetic Context)
                &bull; Active Model: <strong>{win_info['name']}</strong>
                (Held-Out Test Macro F1: <strong>{win_test['macro_f1']:.4f}</strong>,
                Macro ROC-AUC: <strong>{win_test['macro_roc_auc']:.4f}</strong>)
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="disclaimer-strip">
            <strong>Educational &amp; Synthetic Data Disclaimer:</strong>
            This application was trained exclusively on course-provided synthetic data
            (<code>S3_barangay_flood_risk.csv</code>). All risk classifications, probabilities, and
            preparedness notes are strictly for <strong>educational purposes only</strong> and must
            <strong>NOT</strong> be used for real-world disaster response, evacuation orders, or emergency decisions.
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Barangay Risk Assessment",
            "2. Batch CSV Screening",
            "3. Flood Trends & EDA Insights",
            "4. About Model, Metrics & Ethics",
        ]
    )

    # =========================================================================
    # TAB 1: SINGLE BARANGAY FLOOD RISK ASSESSMENT + LIVE LOCAL SHAP
    # =========================================================================
    with tab1:
        st.subheader("Single-Barangay Flood Risk Screening")
        st.write(
            "Select a quick demo scenario or enter barangay geographic, hydrological, drainage, "
            "and flood-history parameters below to generate an instant 4-tier risk classification "
            "with a live **local SHAP explanation**."
        )

        # Quick demo preset buttons
        st.markdown("**Quick Demo Scenarios:**")
        presets = metadata["demo_presets"]
        preset_cols = st.columns(len(presets))
        for col_ui, (preset_name, preset_vals) in zip(preset_cols, presets.items()):
            with col_ui:
                if st.button(preset_name, width="stretch", key=f"btn_{preset_name}"):
                    apply_preset(preset_vals)

        bounds = FEATURE_VALIDATION_BOUNDS

        with st.form("single_barangay_form"):
            c1, c2, c3 = st.columns(3)

            with c1:
                st.markdown("#### Geography & Water Proximity")
                elevation_m = st.number_input(
                    "Elevation Above Sea Level (m)",
                    min_value=float(bounds["elevation_m"][0]),
                    max_value=float(bounds["elevation_m"][1]),
                    value=float(st.session_state["inp_elevation_m"]),
                    step=0.5,
                    help="Average barangay elevation in meters (dataset range: 0.7 to 114.3 m). Lower ground pools water faster.",
                )
                slope_deg = st.number_input(
                    "Terrain Slope (degrees)",
                    min_value=float(bounds["slope_deg"][0]),
                    max_value=float(bounds["slope_deg"][1]),
                    value=float(st.session_state["inp_slope_deg"]),
                    step=0.2,
                    help="Average slope angle in degrees (dataset range: 0.0 to 32.2°). Flatter basins drain more slowly.",
                )
                dist_to_river_m = st.number_input(
                    "Distance to Nearest River (m)",
                    min_value=float(bounds["dist_to_river_m"][0]),
                    max_value=float(bounds["dist_to_river_m"][1]),
                    value=float(st.session_state["inp_dist_to_river_m"]),
                    step=50.0,
                    help="Distance in meters to the nearest major river or tributary (dataset range: 20 to 6,000 m).",
                )
                dist_to_coast_m = st.number_input(
                    "Distance to Coastline (m)",
                    min_value=float(bounds["dist_to_coast_m"][0]),
                    max_value=float(bounds["dist_to_coast_m"][1]),
                    value=float(st.session_state["inp_dist_to_coast_m"]),
                    step=100.0,
                    help="Distance in meters to the coastline (dataset range: 50 to 22,080 m).",
                )

            with c2:
                st.markdown("#### Weather & Infrastructure")
                rainfall_24h_mm = st.number_input(
                    "24-Hour Cumulative Rainfall (mm)",
                    min_value=float(bounds["rainfall_24h_mm"][0]),
                    max_value=float(bounds["rainfall_24h_mm"][1]),
                    value=float(st.session_state["inp_rainfall_24h_mm"]),
                    step=5.0,
                    help="Total rainfall over 24 hours in millimeters (dataset range: 8 to 450 mm). PAGASA torrential rain > 200 mm/24h.",
                )
                tide_choice = st.selectbox(
                    "High Tide Coinciding With Rain?",
                    options=[0, 1],
                    index=int(st.session_state["inp_high_tide_during_rain"]),
                    format_func=lambda v: "Yes (1) — High Tide During Rain" if v == 1 else "No (0) — Normal Tide",
                    help="Indicates whether peak rainfall overlaps with coastal/estuarine high tide, impeding outflow.",
                )
                drainage_idx = DRAINAGE_CATEGORIES.index(
                    str(st.session_state["inp_drainage_condition"])
                )
                drainage_condition = st.selectbox(
                    "Drainage Infrastructure Condition",
                    options=DRAINAGE_CATEGORIES,
                    index=drainage_idx,
                    help="Overall drainage canal capacity and maintenance status (Good, Fair, or Poor).",
                )
                soil_idx = SOIL_CATEGORIES.index(str(st.session_state["inp_soil_type"]))
                soil_type = st.selectbox(
                    "Dominant Soil Type",
                    options=SOIL_CATEGORIES,
                    index=soil_idx,
                    help="Soil permeability class: Clay (low infiltration), Loam (moderate), or Sandy (fast drainage).",
                )

            with c3:
                st.markdown("#### Urbanization & Flood History")
                impervious_surface_ratio = st.slider(
                    "Impervious Surface Ratio (0.00 – 1.00)",
                    min_value=0.0,
                    max_value=1.0,
                    value=float(st.session_state["inp_impervious_surface_ratio"]),
                    step=0.01,
                    help="Share of barangay area covered by concrete, asphalt, or roofs that block ground absorption.",
                )
                population_density = st.number_input(
                    "Population Density (residents / km²)",
                    min_value=float(bounds["population_density"][0]),
                    max_value=float(bounds["population_density"][1]),
                    value=float(st.session_state["inp_population_density"]),
                    step=100.0,
                    help="Residents per square kilometer (dataset range: 50 to 40,000 /km²).",
                )
                past_flood_events_5yr = st.number_input(
                    "Recorded Flood Events in Past 5 Years",
                    min_value=0,
                    max_value=50,
                    value=int(st.session_state["inp_past_flood_events_5yr"]),
                    step=1,
                    help="Number of documented flood incidents over the past 5 years (dataset range: 0 to 7).",
                )

            submitted = st.form_submit_button(
                "Assess Barangay Flood Risk", type="primary", width="stretch"
            )

        # Keep session_state synced with form edits and always show result cleanly
        input_record = {
            "elevation_m": elevation_m,
            "dist_to_river_m": dist_to_river_m,
            "dist_to_coast_m": dist_to_coast_m,
            "rainfall_24h_mm": rainfall_24h_mm,
            "drainage_condition": drainage_condition,
            "impervious_surface_ratio": impervious_surface_ratio,
            "soil_type": soil_type,
            "population_density": population_density,
            "slope_deg": slope_deg,
            "high_tide_during_rain": int(tide_choice),
            "past_flood_events_5yr": int(past_flood_events_5yr),
        }
        for k, v in input_record.items():
            st.session_state[f"inp_{k}"] = v

        if submitted or "last_single_result" not in st.session_state:
            raw_df = pd.DataFrame([input_record])
            cleaned_df, val_errors, val_warnings = validate_input_dataframe(
                raw_df, allow_missing_numeric=False
            )
            if val_errors:
                for err in val_errors:
                    st.error(err)
            else:
                for warn in val_warnings:
                    st.warning(warn)
                try:
                    with st.spinner("Computing flood risk probabilities and local SHAP explanation..."):
                        explanation = explain_single_prediction(
                            pipeline=pipeline,
                            single_row_df=cleaned_df,
                            background_raw_df=shap_bg_df,
                            top_k=8,
                            explainer_bundle=explainer_bundle,
                            nsamples=120,
                        )
                    st.session_state["last_single_result"] = {
                        "explanation": explanation,
                        "input_df": cleaned_df,
                    }
                except Exception as exc:
                    st.error(
                        "An unexpected issue occurred while generating the prediction. "
                        "Please check your input values and try again."
                    )
                    st.caption(f"Error type: {type(exc).__name__}")

        if "last_single_result" in st.session_state:
            res = st.session_state["last_single_result"]["explanation"]
            inp_used = st.session_state["last_single_result"]["input_df"]
            pred_cls = res["predicted_class"]
            conf_pct = res["confidence"] * 100.0
            high_severe_pct = (
                res["probabilities"]["High"] + res["probabilities"]["Severe"]
            ) * 100.0
            style = RISK_META[pred_cls]

            st.markdown("---")
            st.markdown(
                f"""
                <div class="risk-card" style="background-color:{style['bg']}; border-left: 6px solid {style['border']};">
                    <span class="risk-badge" style="background-color:{style['color']};">{style['badge']}</span>
                    <h2 style="margin:0.15rem 0 0.4rem 0; color:#13293D;">
                        Predicted Level: {pred_cls} &nbsp;|&nbsp; Confidence: {conf_pct:.1f}%
                    </h2>
                    <p style="margin:0 0 0.45rem 0; color:#13293D; font-size:0.96rem;">
                        <strong>Combined High + Severe Alert Probability:</strong> {high_severe_pct:.1f}%
                        &nbsp;&bull;&nbsp;
                        (Low: {res['probabilities']['Low']*100:.1f}% &bull;
                        Moderate: {res['probabilities']['Moderate']*100:.1f}% &bull;
                        High: {res['probabilities']['High']*100:.1f}% &bull;
                        Severe: {res['probabilities']['Severe']*100:.1f}%)
                    </p>
                    <p style="margin:0; color:#2C3E50; font-size:0.92rem;">{style['advisory']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            col_prob, col_shap = st.columns([1.0, 1.25])
            with col_prob:
                fig_prob = plot_probability_bars(res["probabilities"])
                st.pyplot(fig_prob, width="stretch")
                plt.close(fig_prob)

            with col_shap:
                fig_shap = plot_local_shap(res["top_contributions"], pred_cls)
                st.pyplot(fig_shap, width="stretch")
                plt.close(fig_shap)

            # Plain-language top-5 SHAP bullet explanation
            st.markdown(f"#### Plain-Language Explanation: Why '{pred_cls}' Was Predicted")
            top5 = res["top_contributions"].head(5)
            bullet_lines: List[str] = []
            for _, r in top5.iterrows():
                fv = r["feature_value"]
                fv_txt = f"{fv:.2f}" if isinstance(fv, (float, np.floating)) else str(fv)
                verb = "pushed probability **higher**" if r["shap_value"] >= 0 else "pulled probability **lower**"
                bullet_lines.append(
                    f"- **{r['display_name']}** (`{fv_txt}`) {verb} toward **{pred_cls}** (`{r['shap_value']:+.3f}` SHAP impact)."
                )
            st.markdown("\n".join(bullet_lines))

            with st.expander("Inspect Engineered Hydrological Features Computed for This Barangay"):
                fe_step = pipeline.named_steps["preprocessor"].named_steps["feature_engineer"]
                eng_row = fe_step.transform(inp_used).iloc[0]
                eng_table = pd.DataFrame(
                    {
                        "Feature": [FEATURE_DISPLAY_NAMES.get(k, k) for k in eng_row.index],
                        "Column Name": list(eng_row.index),
                        "Value": [
                            round(float(v), 4) if isinstance(v, (int, float, np.number)) else str(v)
                            for v in eng_row.values
                        ],
                    }
                )
                st.dataframe(eng_table, hide_index=True, width="stretch")

    # =========================================================================
    # TAB 2: BATCH BARANGAY CSV SCREENING
    # =========================================================================
    with tab2:
        st.subheader("Batch Barangay CSV Flood Risk Screening")
        st.write(
            "Upload a CSV containing multiple barangays to run automated schema validation, "
            "missing-value median/mode imputation (when applicable), risk prioritization, and CSV export."
        )

        sample_df = pd.DataFrame(metadata["sample_batch_rows"])
        sample_csv_bytes = sample_df.to_csv(index=False).encode("utf-8")

        dl_col, guide_col = st.columns([1.0, 2.0])
        with dl_col:
            st.download_button(
                label="Download Sample CSV (10 Valid Barangays)",
                data=sample_csv_bytes,
                file_name="sample_barangays_10_valid.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
            )
        with guide_col:
            with st.expander("Required CSV Columns & Validation Rules"):
                st.markdown(
                    """
                    - **Optional identifier column:** `barangay_id` (kept in output for reference, **strictly excluded** from model features).
                    - **Required numeric columns:** `elevation_m` (0–500), `dist_to_river_m` (0–50,000), `dist_to_coast_m` (0–100,000), `rainfall_24h_mm` (0–1,000), `impervious_surface_ratio` (0–1), `population_density` (0–100,000), `slope_deg` (0–90), `high_tide_during_rain` (0 or 1), `past_flood_events_5yr` (0–50).
                    - **Required categorical columns:** `drainage_condition` (`Good`, `Fair`, `Poor`), `soil_type` (`Clay`, `Loam`, `Sandy`).
                    - Blank numeric/categorical cells are handled gracefully using training-set median/mode imputation (with a clear warning); invalid text or out-of-range values are rejected safely with friendly messages.
                    """
                )

        uploaded_file = st.file_uploader(
            "Upload Barangay CSV File",
            type=["csv"],
            help="Upload a CSV file formatted with the 11 required barangay risk columns (optional barangay_id).",
        )

        if uploaded_file is not None:
            try:
                raw_upload = pd.read_csv(uploaded_file)
            except Exception:
                st.error(
                    "Could not read the uploaded file as a valid UTF-8 CSV. "
                    "Please verify the file is not corrupted or empty and try again."
                )
                raw_upload = None

            if raw_upload is not None:
                cleaned_batch, batch_errors, batch_warnings = validate_input_dataframe(
                    raw_upload, allow_missing_numeric=True
                )

                for warn in batch_warnings:
                    st.warning(warn)

                if batch_errors:
                    st.error("Batch validation failed. Please fix the following issue(s) and re-upload:")
                    for err in batch_errors:
                        st.markdown(f"- {err}")
                else:
                    try:
                        probs_batch = pipeline.predict_proba(cleaned_batch)
                        pred_idx_batch = np.argmax(probs_batch, axis=1)
                        pred_labels_batch = [CLASS_LABELS[i] for i in pred_idx_batch]
                        conf_batch = probs_batch[np.arange(len(probs_batch)), pred_idx_batch]

                        result_df = pd.DataFrame()
                        col_map = {str(c).strip(): c for c in raw_upload.columns}
                        if ID_COLUMN in col_map:
                            result_df[ID_COLUMN] = raw_upload[col_map[ID_COLUMN]].astype(str)
                        else:
                            result_df[ID_COLUMN] = [
                                f"ROW_{i + 1:04d}" for i in range(len(cleaned_batch))
                            ]

                        result_df["predicted_flood_risk"] = pred_labels_batch
                        result_df["confidence_pct"] = np.round(conf_batch * 100.0, 1)
                        result_df["prob_low"] = np.round(probs_batch[:, 0], 4)
                        result_df["prob_moderate"] = np.round(probs_batch[:, 1], 4)
                        result_df["prob_high"] = np.round(probs_batch[:, 2], 4)
                        result_df["prob_severe"] = np.round(probs_batch[:, 3], 4)
                        result_df["high_plus_severe_prob"] = np.round(
                            probs_batch[:, 2] + probs_batch[:, 3], 4
                        )

                        for feat in RAW_FEATURE_COLUMNS:
                            result_df[feat] = cleaned_batch[feat].values

                        # Sort highest priority (Severe/High probability) to top
                        result_df = result_df.sort_values(
                            ["prob_severe", "high_plus_severe_prob"], ascending=False
                        ).reset_index(drop=True)

                        n_total = len(result_df)
                        counts = {
                            c: int((result_df["predicted_flood_risk"] == c).sum())
                            for c in CLASS_LABELS
                        }

                        k1, k2, k3, k4, k5 = st.columns(5)
                        k1.metric("Total Barangays", f"{n_total:,}")
                        k2.metric(
                            "Severe Risk",
                            f"{counts['Severe']:,}",
                            f"{counts['Severe'] / n_total * 100:.1f}%",
                            delta_color="inverse",
                        )
                        k3.metric(
                            "High Risk",
                            f"{counts['High']:,}",
                            f"{counts['High'] / n_total * 100:.1f}%",
                            delta_color="inverse",
                        )
                        k4.metric(
                            "Moderate Risk",
                            f"{counts['Moderate']:,}",
                            f"{counts['Moderate'] / n_total * 100:.1f}%",
                            delta_color="off",
                        )
                        k5.metric(
                            "Low Risk",
                            f"{counts['Low']:,}",
                            f"{counts['Low'] / n_total * 100:.1f}%",
                            delta_color="off",
                        )

                        selected_tiers = st.multiselect(
                            "Filter Preview by Predicted Risk Level",
                            options=CLASS_LABELS,
                            default=CLASS_LABELS,
                        )
                        filtered_df = result_df[
                            result_df["predicted_flood_risk"].isin(selected_tiers)
                        ]

                        st.dataframe(filtered_df, hide_index=True, width="stretch")

                        out_csv = result_df.to_csv(index=False).encode("utf-8")
                        st.download_button(
                            label="Download Risk Assessment CSV",
                            data=out_csv,
                            file_name="barangay_flood_risk_predictions.csv",
                            mime="text/csv",
                            type="primary",
                            width="stretch",
                        )
                    except Exception as exc:
                        st.error(
                            "Batch prediction encountered an unexpected issue. "
                            "Please verify your CSV formatting and try again."
                        )
                        st.caption(f"Error type: {type(exc).__name__}")
        else:
            st.info(
                "Tip: Click **Download Sample CSV (10 Valid Barangays)** above, then upload it here "
                "to test multi-barangay screening, KPI rollups, filtering, and CSV export immediately."
            )

    # =========================================================================
    # TAB 3: FLOOD RISK TRENDS & EDA INSIGHTS
    # =========================================================================
    with tab3:
        ds = metadata["dataset"]
        st.subheader("Exploratory Data Analysis — Dataset S3 (Barangay Flood Risk)")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Total Barangays", f"{ds['n_rows']:,}")
        m2.metric("Raw Features Used", f"{len(metadata['features']['raw_features'])}")
        m3.metric("Engineered Features", f"+{len(metadata['features']['engineered_features'])}")
        m4.metric("Raw Missing Values", f"{ds['missing_values_raw']}")
        m5.metric("Low : Severe Ratio", f"{ds['imbalance_ratio_low_to_severe']:.2f} : 1")

        st.markdown(
            """
            <div class="section-note">
                <strong>Key Data Audit Findings:</strong> Dataset S3 contains <strong>1,800 synthetic barangays</strong>
                with zero missing entries and zero duplicate rows. <code>barangay_id</code> (B0001–B1800) is strictly excluded from
                modeling. Extreme IQR values (e.g., 450 mm 24-hour rainfall, 40,000 /km² density) represent realistic typhoon
                and urban extremes and are preserved.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")

        eda_gallery = [
            (
                "eda_01_class_distribution.png",
                "1. Ordinal Target Distribution & Imbalance",
                f"Low ({ds['class_percentages']['Low']:.1f}%) and Moderate ({ds['class_percentages']['Moderate']:.1f}%) dominate, "
                f"while High ({ds['class_percentages']['High']:.1f}%) and Severe ({ds['class_percentages']['Severe']:.1f}%) are minorities — "
                "requiring stratified splitting, cost-sensitive weighting, and Macro F1 model selection.",
            ),
            (
                "eda_02_rainfall_elevation_by_risk.png",
                "2. Rainfall & Elevation by Flood Risk Tier",
                "Higher 24-hour rainfall and lower elevation sharply separate High/Severe barangays from Low-risk upland barangays, "
                "motivating our engineered rain-to-elevation intensity ratio.",
            ),
            (
                "eda_03_water_proximity_tide.png",
                "3. River/Coast Proximity & High-Tide Compounding",
                "Proximity to rivers strongly raises risk, and rain coinciding with high tide noticeably lifts High and Severe flood shares.",
            ),
            (
                "eda_04_drainage_soil_impact.png",
                "4. Drainage Condition & Soil Permeability Impact",
                "Poor drainage and low-permeability Clay soil dramatically multiply High and Severe risk rates compared to Good drainage and Sandy soil.",
            ),
            (
                "eda_05_urban_history_factors.png",
                "5. Past Flood History, Impervious Cover, Slope & Population Density",
                "Frequent 5-year flood history, flatter terrain slopes, and urban impervious cover compound runoff severity across highly populated barangays.",
            ),
            (
                "eda_06_correlation_heatmap.png",
                "6. Feature Correlations With Ordinal Flood Severity",
                "Engineered hydrological features (flood_history_rain_stress, rain_per_elevation, runoff_index) achieve the strongest correlations with ordinal flood risk.",
            ),
        ]

        for i in range(0, len(eda_gallery), 2):
            row_cols = st.columns(2)
            for col_ui, item in zip(row_cols, eda_gallery[i : i + 2]):
                fname, title, takeaway = item
                with col_ui:
                    st.markdown(f"#### {title}")
                    render_asset_image(fname, title)
                    st.caption(takeaway)

    # =========================================================================
    # TAB 4: ABOUT THE MODEL, EVALUATION & ETHICS / DISCLAIMER
    # =========================================================================
    with tab4:
        st.error(
            "**SYNTHETIC DATA DISCLAIMER (MANDATORY):** This application and its underlying "
            "machine learning model were developed exclusively on **Dataset S3 (`S3_barangay_flood_risk.csv`)**, "
            "a synthetic dataset generated for CS 105 Machine Learning coursework in a Philippine / Western Visayas "
            "context. All predictions, probabilities, and explanations are strictly for **educational purposes only** "
            "and **MUST NOT** be used for real-world disaster response, pre-emptive evacuation, rescue dispatch, "
            "or emergency management decisions."
        )

        st.subheader("1. Selected Model Architecture & Validation Design")
        win_cv = win_info["cv_5fold"]
        ord_err = win_info["ordinal_error_analysis"]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Winning Model", win_info["name"])
        k2.metric("5-Fold CV Macro F1", f"{win_cv['macro_f1_mean']:.4f}")
        k3.metric("Test Macro F1", f"{win_test['macro_f1']:.4f}")
        k4.metric("Test Macro ROC-AUC", f"{win_test['macro_roc_auc']:.4f}")
        k5.metric("Within ±1 Tier Acc.", f"{ord_err['within_1_tier_accuracy_pct']:.1f}%")

        meta_info = win_info.get("meta_learner_info")
        if meta_info:
            base_str = ", ".join(meta_info["base_estimators"])
            st.markdown(
                f"""
                - **Selection Rule:** Strictly selected from 5-fold Stratified Cross-Validation **Macro F1** on the 80% training split (`1,440` barangays) before touching the held-out 20% test set (`360` barangays).
                - **Architecture:** `{win_info['name']}` combining four diverse Level-0 base learners (`{base_str}`) via 5-fold out-of-fold probability stacking into a tuned `{meta_info['meta_estimator']}` meta-learner.
                - **Zero-Leakage Preprocessing:** `FloodFeatureEngineer` (+9 hydrological features) + `ColumnTransformer` (median imputation + `StandardScaler`, ordinal drainage encoding, one-hot soil encoding) fit exclusively inside each training fold.
                - **Test Ordinal Agreement:** Quadratic Weighted Kappa = **{win_test['quadratic_weighted_kappa']:.4f}**; **{ord_err['within_1_tier_accuracy_pct']:.1f}%** of test predictions land either exact (`{ord_err['exact_match_pct']:.1f}%`) or within 1 adjacent risk tier (`{ord_err['adjacent_1_level_pct']:.1f}%`).
                """
            )

        st.subheader("2. Four-Model Benchmark Comparison (5-Fold CV & Held-Out Test)")
        bench_rows = []
        for m in metadata["model_comparison"]:
            t = m["test_heldout"]
            c = m["cv_5fold"]
            bench_rows.append(
                {
                    "Model": ("★ " if m["is_winner"] else "") + m["name"],
                    "CV Macro F1": f"{c['macro_f1_mean']:.4f} ± {c['macro_f1_std']:.4f}",
                    "Test Accuracy": round(t["accuracy"], 4),
                    "Test Macro Prec": round(t["macro_precision"], 4),
                    "Test Macro Rec": round(t["macro_recall"], 4),
                    "Test Macro F1": round(t["macro_f1"], 4),
                    "Test Severe F1": round(t["per_class"]["Severe"]["f1"], 4),
                    "Test Severe Rec": round(t["per_class"]["Severe"]["recall"], 4),
                    "Test Macro ROC-AUC": round(t["macro_roc_auc"], 4),
                    "Test QWK": round(t["quadratic_weighted_kappa"], 4),
                }
            )
        st.dataframe(pd.DataFrame(bench_rows), hide_index=True, width="stretch")

        st.subheader(f"3. Per-Class Held-Out Test Metrics — {win_info['name']}")
        per_cls_rows = []
        for cls_name in CLASS_LABELS:
            pc = win_test["per_class"][cls_name]
            per_cls_rows.append(
                {
                    "Flood Risk Class": cls_name,
                    "Support (Test n)": pc["support"],
                    "Precision": round(pc["precision"], 4),
                    "Recall": round(pc["recall"], 4),
                    "F1-Score": round(pc["f1"], 4),
                    "One-vs-Rest ROC-AUC": round(pc["roc_auc_ovr"], 4),
                }
            )
        st.dataframe(pd.DataFrame(per_cls_rows), hide_index=True, width="stretch")

        st.subheader("4. Diagnostic Evaluation & Ordinal Error Analysis Charts")
        ev_c1, ev_c2 = st.columns(2)
        with ev_c1:
            render_asset_image("eval_01_model_comparison.png", "4-Model CV & Test Comparison")
            render_asset_image("eval_03_multiclass_roc_curves.png", "Multiclass One-vs-Rest ROC Curves")
        with ev_c2:
            render_asset_image("eval_02_confusion_matrix.png", "Held-Out Test Confusion Matrix")
            render_asset_image("eval_04_ordinal_error_analysis.png", "Per-Class & Ordinal Error Audit")

        st.subheader("5. Global & Local SHAP Interpretability")
        sh_c1, sh_c2 = st.columns(2)
        with sh_c1:
            render_asset_image("shap_01_global_importance_bar.png", "Global & Per-Class Mean |SHAP|")
        with sh_c2:
            render_asset_image("shap_02_severe_risk_beeswarm.png", "SHAP Beeswarm — Severe Risk Class")
        render_asset_image("shap_03_single_barangay_explanation.png", "Single Held-Out Severe Barangay Case Study")

        st.subheader("6. Data Privacy (RA 10173), Fairness & Ethical Governance")
        st.markdown(
            """
            - **Data Privacy Act of 2012 (Republic Act No. 10173) Compliance:** This system processes **only aggregate barangay-level geographic, hydrological, and infrastructure indicators**. Zero personally identifiable information (PII)—such as resident names, household addresses, contact numbers, or sensitive personal data—is collected, transmitted, or stored. Uploaded batch CSVs are processed strictly in ephemeral session memory.
            - **Minority-Class & False-Negative Safety Bias:** Because `Severe` flood barangays constitute only **8.0%** of Dataset S3, unweighted classifiers under-predict catastrophic events. Our pipeline applies cost-sensitive class weighting and evaluates `Severe` Recall/F1 and dangerous ≥2-level under-predictions explicitly.
            - **Limitation & Misuse Prevention:** Synthetic training distributions cannot capture real-time river-gauge telemetry, dam spillway releases, localized clogged culverts, or sudden typhoon track shifts. Any operational deployment in Philippine LGUs would require real historical PAGASA/NOAH/MDRRMO datasets, hydrological validation, and mandatory human-in-the-loop DRRMO authority.
            """
        )


if __name__ == "__main__":
    main()
