"""Stateless feature engineering, preprocessing, and input validation for Barangay Flood Risk (Dataset S3).

Keeping all custom transformers in this module ensures clean joblib serialization
and identical feature transformations between training notebooks, pytest suites,
and the Streamlit web application.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

# Canonical target ordering (ordinal flood severity)
CLASS_LABELS: List[str] = ["Low", "Moderate", "High", "Severe"]
CLASS_TO_INT: Dict[str, int] = {label: idx for idx, label in enumerate(CLASS_LABELS)}
INT_TO_CLASS: Dict[int, str] = {idx: label for idx, label in enumerate(CLASS_LABELS)}

ID_COLUMN = "barangay_id"
TARGET_COLUMN = "flood_risk_level"

RAW_NUMERIC_FEATURES: List[str] = [
    "elevation_m",
    "dist_to_river_m",
    "dist_to_coast_m",
    "rainfall_24h_mm",
    "impervious_surface_ratio",
    "population_density",
    "slope_deg",
    "high_tide_during_rain",
    "past_flood_events_5yr",
]

RAW_ORDINAL_FEATURES: List[str] = ["drainage_condition"]
RAW_NOMINAL_FEATURES: List[str] = ["soil_type"]

RAW_FEATURE_COLUMNS: List[str] = (
    RAW_NUMERIC_FEATURES + RAW_ORDINAL_FEATURES + RAW_NOMINAL_FEATURES
)

DRAINAGE_CATEGORIES: List[str] = ["Good", "Fair", "Poor"]
SOIL_CATEGORIES: List[str] = ["Clay", "Loam", "Sandy"]

ENGINEERED_NUMERIC_FEATURES: List[str] = [
    "min_water_dist_m",
    "log_pop_density",
    "log_river_dist",
    "log_coast_dist",
    "coastal_surge_exposure",
    "rain_per_elevation",
    "runoff_index",
    "lowland_flatness",
    "flood_history_rain_stress",
]

ALL_NUMERIC_FEATURES: List[str] = RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES

# Validation bounds for Streamlit form and batch CSV uploads (generous realistic limits)
FEATURE_VALIDATION_BOUNDS: Dict[str, Tuple[float, float]] = {
    "elevation_m": (0.0, 500.0),
    "dist_to_river_m": (0.0, 50000.0),
    "dist_to_coast_m": (0.0, 100000.0),
    "rainfall_24h_mm": (0.0, 1000.0),
    "impervious_surface_ratio": (0.0, 1.0),
    "population_density": (0.0, 100000.0),
    "slope_deg": (0.0, 90.0),
    "high_tide_during_rain": (0.0, 1.0),
    "past_flood_events_5yr": (0.0, 50.0),
}

# Human-readable labels for charts and SHAP explanations
FEATURE_DISPLAY_NAMES: Dict[str, str] = {
    "elevation_m": "Elevation (m)",
    "dist_to_river_m": "Distance to River (m)",
    "dist_to_coast_m": "Distance to Coast (m)",
    "rainfall_24h_mm": "24-Hour Rainfall (mm)",
    "impervious_surface_ratio": "Impervious Surface Ratio",
    "population_density": "Population Density (/km²)",
    "slope_deg": "Terrain Slope (°)",
    "high_tide_during_rain": "High Tide During Rain",
    "past_flood_events_5yr": "Past Floods (5-Yr)",
    "min_water_dist_m": "Min Distance to Water (m)",
    "log_pop_density": "Log Population Density",
    "log_river_dist": "Log River Distance",
    "log_coast_dist": "Log Coast Distance",
    "coastal_surge_exposure": "Coastal Surge Exposure",
    "rain_per_elevation": "Rainfall / Elevation Ratio",
    "runoff_index": "Urban Runoff Index",
    "lowland_flatness": "Lowland Flatness Index",
    "flood_history_rain_stress": "Flood History × Rain Stress",
    "drainage_condition": "Drainage Condition (Poor↑)",
    "soil_type_Clay": "Soil Type: Clay",
    "soil_type_Loam": "Soil Type: Loam",
    "soil_type_Sandy": "Soil Type: Sandy",
}


class FloodFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless hydrological and geographic feature engineer for Barangay Flood Risk.

    Strictly drops identifier (`barangay_id`) and target (`flood_risk_level`) columns
    if present, converts numeric fields safely, and computes domain-grounded features:
      - min_water_dist_m: proximity to nearest major water body (river or coast)
      - log_pop_density / log_river_dist / log_coast_dist: log1p transforms for skewed scales
      - coastal_surge_exposure: compound high-tide × coastal proximity hazard
      - rain_per_elevation: 24h rainfall intensity relative to elevation
      - runoff_index: rainfall × impervious urban cover (surface runoff load)
      - lowland_flatness: inverse product of elevation and slope (basin pooling tendency)
      - flood_history_rain_stress: historical flood frequency amplified by current storm rain
    """

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FloodFeatureEngineer":
        self.input_features_ = list(RAW_FEATURE_COLUMNS)
        self.output_features_ = (
            ALL_NUMERIC_FEATURES + RAW_ORDINAL_FEATURES + RAW_NOMINAL_FEATURES
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=RAW_FEATURE_COLUMNS)

        df = X.copy()
        # Explicitly drop non-feature columns if passed in
        for drop_col in (ID_COLUMN, TARGET_COLUMN):
            if drop_col in df.columns:
                df = df.drop(columns=[drop_col])

        missing_cols = [c for c in RAW_FEATURE_COLUMNS if c not in df.columns]
        if missing_cols:
            raise ValueError(f"Missing required input columns: {missing_cols}")

        df = df[RAW_FEATURE_COLUMNS].copy()

        # Coerce numeric columns cleanly (preserve NaNs for downstream SimpleImputer)
        for col in RAW_NUMERIC_FEATURES:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

        # Clean categorical string formatting without replacing true NaNs (pandas 3.x safe)
        for col in RAW_ORDINAL_FEATURES + RAW_NOMINAL_FEATURES:
            cleaned_vals = [
                str(v).strip().title()
                if pd.notna(v) and str(v).strip() != ""
                else np.nan
                for v in df[col].tolist()
            ]
            df[col] = pd.Series(cleaned_vals, index=df.index, dtype=object)

        elev = df["elevation_m"].clip(lower=0.0)
        river = df["dist_to_river_m"].clip(lower=0.0)
        coast = df["dist_to_coast_m"].clip(lower=0.0)
        rain = df["rainfall_24h_mm"].clip(lower=0.0)
        imperv = df["impervious_surface_ratio"].clip(lower=0.0, upper=1.0)
        pop = df["population_density"].clip(lower=0.0)
        slope = df["slope_deg"].clip(lower=0.0)
        tide = df["high_tide_during_rain"].clip(lower=0.0, upper=1.0)
        past = df["past_flood_events_5yr"].clip(lower=0.0)

        df["min_water_dist_m"] = np.minimum(river, coast)
        df["log_pop_density"] = np.log1p(pop)
        df["log_river_dist"] = np.log1p(river)
        df["log_coast_dist"] = np.log1p(coast)
        df["coastal_surge_exposure"] = tide / (coast / 1000.0 + 0.5)
        df["rain_per_elevation"] = rain / (elev + 1.0)
        df["runoff_index"] = rain * imperv
        df["lowland_flatness"] = 1.0 / ((elev + 1.0) * (slope + 0.5))
        df["flood_history_rain_stress"] = (past + 1.0) * (rain / 100.0)

        return df[ALL_NUMERIC_FEATURES + RAW_ORDINAL_FEATURES + RAW_NOMINAL_FEATURES]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        return np.array(
            ALL_NUMERIC_FEATURES + RAW_ORDINAL_FEATURES + RAW_NOMINAL_FEATURES,
            dtype=object,
        )


def build_preprocessor() -> Pipeline:
    """Build leak-free feature engineering + ColumnTransformer preprocessing pipeline.

    Output is configured as a pandas DataFrame with clean feature names so tree-based
    models (e.g., LightGBM) and SHAP receive consistent column names without warnings.
    """
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    ordinal_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(
                    categories=[DRAINAGE_CATEGORIES],
                    handle_unknown="use_encoded_value",
                    unknown_value=np.nan,
                ),
            ),
            ("post_imputer", SimpleImputer(strategy="median")),
        ]
    )

    nominal_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    categories=[SOIL_CATEGORIES],
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, ALL_NUMERIC_FEATURES),
            ("ord", ordinal_transformer, RAW_ORDINAL_FEATURES),
            ("nom", nominal_transformer, RAW_NOMINAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    column_transformer.set_output(transform="pandas")

    return Pipeline(
        steps=[
            ("feature_engineer", FloodFeatureEngineer()),
            ("column_transformer", column_transformer),
        ]
    )


def validate_input_dataframe(
    df: pd.DataFrame,
    allow_missing_numeric: bool = True,
) -> Tuple[pd.DataFrame, List[str], List[str]]:
    """Validate an uploaded or form-created DataFrame for Barangay Flood Risk inference.

    Returns:
        (cleaned_feature_df, errors, warnings)
        - errors: blocking validation issues (empty file, missing required columns,
          non-numeric text in numeric fields, out-of-range values, invalid categories)
        - warnings: non-blocking notices (e.g., missing numeric values that will be
          median-imputed by the trained pipeline, or ignored extra columns)
    """
    errors: List[str] = []
    warnings: List[str] = []

    if df is None or df.empty:
        errors.append("Input dataset is empty. Please provide at least one barangay record.")
        return pd.DataFrame(columns=RAW_FEATURE_COLUMNS), errors, warnings

    working = df.copy()
    working.columns = [str(c).strip() for c in working.columns]

    missing_required = [c for c in RAW_FEATURE_COLUMNS if c not in working.columns]
    if missing_required:
        errors.append(
            "Missing required column(s): " + ", ".join(missing_required)
        )
        return pd.DataFrame(columns=RAW_FEATURE_COLUMNS), errors, warnings

    extra_cols = [
        c
        for c in working.columns
        if c not in RAW_FEATURE_COLUMNS and c not in (ID_COLUMN, TARGET_COLUMN)
    ]
    if extra_cols:
        warnings.append(
            "Ignored unrecognized extra column(s): " + ", ".join(extra_cols)
        )

    cleaned = working[RAW_FEATURE_COLUMNS].copy()

    # Validate numeric fields
    for col in RAW_NUMERIC_FEATURES:
        raw_series = cleaned[col]
        is_originally_missing = raw_series.isna() | (
            raw_series.astype(str).str.strip() == ""
        )
        numeric_series = pd.to_numeric(raw_series, errors="coerce")
        bad_type_mask = numeric_series.isna() & (~is_originally_missing)
        if bad_type_mask.any():
            bad_rows = (np.where(bad_type_mask)[0] + 1).tolist()[:5]
            errors.append(
                f"Column '{col}' contains non-numeric value(s) at row(s): {bad_rows}."
            )
            continue

        missing_count = int(is_originally_missing.sum())
        if missing_count > 0:
            if allow_missing_numeric:
                warnings.append(
                    f"Column '{col}' has {missing_count} missing value(s); the pipeline will apply training-set median imputation."
                )
            else:
                errors.append(f"Column '{col}' contains {missing_count} missing value(s).")

        low_b, high_b = FEATURE_VALIDATION_BOUNDS[col]
        valid_nums = numeric_series.dropna()
        out_of_bounds = (valid_nums < low_b) | (valid_nums > high_b)
        if out_of_bounds.any():
            bad_min = float(valid_nums[out_of_bounds].min())
            bad_max = float(valid_nums[out_of_bounds].max())
            errors.append(
                f"Column '{col}' has value(s) outside realistic range [{low_b:g}, {high_b:g}] (found {bad_min:g} to {bad_max:g})."
            )

        if col == "high_tide_during_rain" and not valid_nums.empty:
            non_binary = ~valid_nums.isin([0, 1])
            if non_binary.any():
                errors.append(
                    "Column 'high_tide_during_rain' must be binary (0 = No, 1 = Yes)."
                )

        cleaned[col] = numeric_series

    # Validate categorical fields
    cat_specs = {
        "drainage_condition": DRAINAGE_CATEGORIES,
        "soil_type": SOIL_CATEGORIES,
    }
    for col, allowed in cat_specs.items():
        raw_series = cleaned[col]
        is_missing = raw_series.isna() | (raw_series.astype(str).str.strip() == "")
        missing_count = int(is_missing.sum())
        if missing_count > 0:
            if allow_missing_numeric:
                warnings.append(
                    f"Column '{col}' has {missing_count} missing value(s); the pipeline will apply training-set mode imputation."
                )
            else:
                errors.append(f"Column '{col}' contains {missing_count} missing value(s).")

        normalized = pd.Series(
            [
                str(v).strip().title()
                if pd.notna(v) and str(v).strip() != ""
                else np.nan
                for v in raw_series.tolist()
            ],
            index=cleaned.index,
            dtype=object,
        )
        non_null = normalized.notna()
        invalid_mask = non_null & (~normalized.isin(allowed))
        if invalid_mask.any():
            invalid_vals = sorted(normalized[invalid_mask].unique().tolist())[:5]
            errors.append(
                f"Column '{col}' has invalid value(s) {invalid_vals}. Allowed values: {allowed}."
            )
        cleaned[col] = normalized

    return cleaned, errors, warnings
