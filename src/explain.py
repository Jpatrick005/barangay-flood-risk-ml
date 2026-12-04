"""SHAP interpretability utilities for Barangay Flood Risk multiclass models.

Supports both fast exact TreeExplainer (LightGBM, DecisionTree, RandomForest)
and model-agnostic KernelExplainer (StackingClassifier, kNN) over preprocessed
feature matrices so both the Jupyter notebook and live Streamlit app produce
consistent, accurate local and global explanations.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.features import CLASS_LABELS, FEATURE_DISPLAY_NAMES


def _is_tree_model(estimator: Any) -> bool:
    return isinstance(
        estimator, (LGBMClassifier, DecisionTreeClassifier, RandomForestClassifier)
    )


def get_transformed_features(
    pipeline: Pipeline, X_raw: pd.DataFrame
) -> pd.DataFrame:
    """Apply the fitted preprocessor step of the pipeline and return a DataFrame."""
    preprocessor = pipeline.named_steps["preprocessor"]
    X_trans = preprocessor.transform(X_raw)
    if not isinstance(X_trans, pd.DataFrame):
        feature_names = list(preprocessor.get_feature_names_out())
        X_trans = pd.DataFrame(X_trans, columns=feature_names, index=X_raw.index)
    return X_trans


def normalize_shap_values(
    raw_shap: Any, n_samples: int, n_features: int, n_classes: int = 4
) -> np.ndarray:
    """Normalize SHAP output across SHAP versions and explainer types to (N, F, C)."""
    if isinstance(raw_shap, shap.Explanation):
        arr = np.asarray(raw_shap.values)
    elif isinstance(raw_shap, list):
        # Older list format: list of n_classes arrays of shape (n_samples, n_features)
        arr = np.stack([np.asarray(cls_arr) for cls_arr in raw_shap], axis=-1)
    else:
        arr = np.asarray(raw_shap)

    if arr.ndim == 2:
        # Single sample -> (n_features, n_classes) or binary (n_samples, n_features)
        if n_samples == 1 and arr.shape == (n_features, n_classes):
            arr = arr[np.newaxis, :, :]
        elif arr.shape == (n_classes, n_features) and n_samples == 1:
            arr = arr.T[np.newaxis, :, :]
    elif arr.ndim == 3:
        # Handle (n_classes, n_samples, n_features) if returned in that order
        if arr.shape == (n_classes, n_samples, n_features):
            arr = np.transpose(arr, (1, 2, 0))

    if arr.shape != (n_samples, n_features, n_classes):
        raise ValueError(
            f"Unexpected SHAP array shape {arr.shape}; expected {(n_samples, n_features, n_classes)}"
        )
    return arr.astype(float)


def normalize_expected_value(
    expected_value: Any, n_classes: int = 4
) -> np.ndarray:
    """Normalize explainer expected_value to a 1D array of length n_classes."""
    ev = np.asarray(expected_value, dtype=float).ravel()
    if ev.size == n_classes:
        return ev
    return np.zeros(n_classes, dtype=float)


def build_shap_explainer(
    pipeline: Pipeline,
    background_raw_df: pd.DataFrame,
    max_kernel_background: int = 50,
) -> Tuple[Any, str, pd.DataFrame]:
    """Create the appropriate SHAP explainer for the fitted pipeline's model step."""
    model = pipeline.named_steps["model"]
    X_bg = get_transformed_features(pipeline, background_raw_df)

    if _is_tree_model(model):
        explainer = shap.TreeExplainer(model)
        return explainer, "tree", X_bg

    # Model-agnostic KernelExplainer for StackingClassifier / kNN / Linear
    bg_sub = X_bg.iloc[:max_kernel_background].copy()
    feature_cols = list(bg_sub.columns)

    def _predict_fn(data_array: np.ndarray) -> np.ndarray:
        df_in = pd.DataFrame(data_array, columns=feature_cols)
        return model.predict_proba(df_in)

    explainer = shap.KernelExplainer(_predict_fn, bg_sub.to_numpy())
    return explainer, "kernel", bg_sub


def compute_shap_matrix(
    pipeline: Pipeline,
    X_raw: pd.DataFrame,
    background_raw_df: pd.DataFrame,
    explainer_bundle: Tuple[Any, str, pd.DataFrame] | None = None,
    nsamples: int = 128,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, str]:
    """Compute multiclass SHAP values of shape (N, F, C) for X_raw.

    Returns:
        (shap_values_3d, expected_values, X_transformed_df, explainer_type)
    """
    if explainer_bundle is None:
        explainer, exp_type, _ = build_shap_explainer(pipeline, background_raw_df)
    else:
        explainer, exp_type, _ = explainer_bundle

    X_trans = get_transformed_features(pipeline, X_raw)
    n_samples, n_features = X_trans.shape
    n_classes = len(CLASS_LABELS)

    if exp_type == "tree":
        raw_vals = explainer.shap_values(X_trans)
    else:
        raw_vals = explainer.shap_values(
            X_trans.to_numpy(), nsamples=nsamples, silent=True
        )

    shap_3d = normalize_shap_values(raw_vals, n_samples, n_features, n_classes)
    expected = normalize_expected_value(explainer.expected_value, n_classes)
    return shap_3d, expected, X_trans, exp_type


def explain_single_prediction(
    pipeline: Pipeline,
    single_row_df: pd.DataFrame,
    background_raw_df: pd.DataFrame,
    top_k: int = 8,
    explainer_bundle: Tuple[Any, str, pd.DataFrame] | None = None,
    nsamples: int = 128,
) -> Dict[str, Any]:
    """Predict risk and compute local SHAP attributions for one barangay record."""
    if len(single_row_df) != 1:
        raise ValueError("single_row_df must contain exactly 1 row.")

    probs = pipeline.predict_proba(single_row_df)[0]
    pred_idx = int(np.argmax(probs))
    pred_label = CLASS_LABELS[pred_idx]

    shap_3d, expected, X_trans, exp_type = compute_shap_matrix(
        pipeline=pipeline,
        X_raw=single_row_df,
        background_raw_df=background_raw_df,
        explainer_bundle=explainer_bundle,
        nsamples=nsamples,
    )

    # Also grab pre-scaled engineered feature values for human-readable display
    fe_step = pipeline.named_steps["preprocessor"].named_steps["feature_engineer"]
    raw_engineered = fe_step.transform(single_row_df).iloc[0]

    feature_names = list(X_trans.columns)
    class_shap = shap_3d[0, :, pred_idx]
    severe_shap = shap_3d[0, :, CLASS_LABELS.index("Severe")]

    records: List[Dict[str, Any]] = []
    for fname, sval, sev_val in zip(feature_names, class_shap, severe_shap):
        display_name = FEATURE_DISPLAY_NAMES.get(fname, fname)
        if fname in raw_engineered.index:
            raw_val = raw_engineered[fname]
        elif fname.startswith("soil_type_"):
            soil_val = str(raw_engineered["soil_type"])
            raw_val = "Yes" if fname == f"soil_type_{soil_val}" else "No"
        else:
            raw_val = X_trans.iloc[0][fname]

        records.append(
            {
                "feature": fname,
                "display_name": display_name,
                "feature_value": raw_val,
                "shap_value": float(sval),
                "abs_shap": float(abs(sval)),
                "severe_shap_value": float(sev_val),
                "direction": "Increases risk probability"
                if sval >= 0
                else "Decreases risk probability",
            }
        )

    contrib_df = (
        pd.DataFrame(records)
        .sort_values("abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    return {
        "predicted_index": pred_idx,
        "predicted_class": pred_label,
        "confidence": float(probs[pred_idx]),
        "probabilities": {
            label: float(p) for label, p in zip(CLASS_LABELS, probs)
        },
        "base_value": float(expected[pred_idx]),
        "explainer_type": exp_type,
        "contributions": contrib_df,
        "top_contributions": contrib_df.head(top_k).copy(),
    }
