"""Machine Learning service for Phase 6.1 Linear Regression web integration.

Strict rules:
  - Uses ONLY existing saved Linear Regression artifacts under
    reports/phase_6/linear_regression/.
  - Never trains models, never touches test.csv, and never modifies datasets.
  - Restricts model selection to an explicit allowlist of experiment IDs.
  - Never exposes local file paths or internal tracebacks to API callers.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LR_ROOT = ROOT / "reports/phase_6/linear_regression"
EXP_ROOT = LR_ROOT / "experiments"

ALLOWED_DATASETS = ("zone_1", "zone_2", "zone_4", "zone_5", "combined_all_zones")
ALLOWED_EC_MODES = ("with_ec", "without_ec")
ALLOWED_HISTORY_MODES = ("current_only", "full_history")
ACTIVE_ZONES = (1, 2, 4, 5)

DATASET_LABELS = {
    "zone_1": "Zone 1 (Open-field Tomato)",
    "zone_2": "Zone 2 (Open-field Tomato)",
    "zone_4": "Zone 4 (Zucchini)",
    "zone_5": "Zone 5 (Blueberry)",
    "combined_all_zones": "Combined All Zones (1, 2, 4, 5)",
}

# Field schema for manual entry: (name, group, label, unit, min_val, max_val, step, required_mode, tooltip)
# Deterministic time features and sm_diff_* are computed on the backend and NOT requested as raw inputs.
INSTANTANEOUS_SCHEMA: List[Dict[str, Any]] = [
    # Soil measurements
    {
        "name": "soil_moisture",
        "group": "soil",
        "label": "Current Soil Moisture",
        "unit": "%",
        "min": 0.0,
        "max": 100.0,
        "step": 0.1,
        "required": True,
        "tooltip": "Current volumetric soil moisture reading (0–100%).",
    },
    {
        "name": "soil_temperature_0-7cm",
        "group": "soil",
        "label": "Soil Temperature (0–7 cm)",
        "unit": "°C",
        "min": -10.0,
        "max": 60.0,
        "step": 0.1,
        "required": True,
        "tooltip": "Shallow soil temperature at 0–7 cm depth.",
    },
    {
        "name": "soil_temperature_7-18cm",
        "group": "soil",
        "label": "Soil Temperature (7–18 cm)",
        "unit": "°C",
        "min": -10.0,
        "max": 50.0,
        "step": 0.1,
        "required": True,
        "tooltip": "Deeper root-zone soil temperature at 7–18 cm depth.",
    },
    {
        "name": "ph",
        "group": "soil",
        "label": "Soil pH",
        "unit": "pH",
        "min": 1.0,
        "max": 9.0,
        "step": 0.1,
        "required": True,
        "tooltip": "Soil acidity/alkalinity (cleaned dataset range: 3.0–8.2).",
    },
    {
        "name": "ec",
        "group": "soil",
        "label": "Electrical Conductivity (EC)",
        "unit": "µS/cm",
        "min": 0.0,
        "max": 2000.0,
        "step": 1.0,
        "required": "with_ec_only",
        "tooltip": "Soil EC in µS/cm (required only when 'Model with EC' is selected).",
    },
    # Weather measurements
    {
        "name": "weather_temp",
        "group": "weather",
        "label": "Air Temperature",
        "unit": "°C",
        "min": -10.0,
        "max": 55.0,
        "step": 0.1,
        "required": True,
        "tooltip": "Ambient air temperature.",
    },
    {
        "name": "weather_humidity",
        "group": "weather",
        "label": "Relative Humidity",
        "unit": "%",
        "min": 0.0,
        "max": 100.0,
        "step": 0.5,
        "required": True,
        "tooltip": "Ambient relative air humidity (0–100%).",
    },
    {
        "name": "weather_rain",
        "group": "weather",
        "label": "Rainfall (10-min slot)",
        "unit": "mm",
        "min": 0.0,
        "max": 50.0,
        "step": 0.01,
        "required": True,
        "tooltip": "Precipitation recorded in the current 10-minute interval (0 if dry).",
    },
    {
        "name": "weather_pressure",
        "group": "weather",
        "label": "Atmospheric Pressure",
        "unit": "hPa",
        "min": 950.0,
        "max": 1060.0,
        "step": 0.1,
        "required": True,
        "tooltip": "Barometric pressure in hPa (typical range: 996–1030 hPa).",
    },
    {
        "name": "weather_wind_speed",
        "group": "weather",
        "label": "Wind Speed",
        "unit": "m/s",
        "min": 0.0,
        "max": 60.0,
        "step": 0.1,
        "required": True,
        "tooltip": "Ambient wind speed in m/s.",
    },
    {
        "name": "weather_radiation",
        "group": "weather",
        "label": "Solar Radiation",
        "unit": "W/m²",
        "min": 0.0,
        "max": 1400.0,
        "step": 1.0,
        "required": True,
        "tooltip": "Incoming solar irradiance (0 at night).",
    },
    # Irrigation
    {
        "name": "irrigation_duration_minutes",
        "group": "irrigation",
        "label": "Current Irrigation Duration",
        "unit": "min",
        "min": 0.0,
        "max": 10.0,
        "step": 1.0,
        "required": True,
        "tooltip": "Active irrigation minutes in the current 10-minute slot (0–10 min).",
    },
]

HISTORICAL_SCHEMA: List[Dict[str, Any]] = [
    {"name": "sm_lag_1h", "group": "history_sm", "label": "Soil Moisture 1h Ago", "unit": "%", "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "Soil moisture 1 hour prior; also used to compute sm_diff_1h."},
    {"name": "sm_lag_3h", "group": "history_sm", "label": "Soil Moisture 3h Ago", "unit": "%", "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "Soil moisture 3 hours prior; also used to compute sm_diff_3h."},
    {"name": "sm_lag_6h", "group": "history_sm", "label": "Soil Moisture 6h Ago", "unit": "%", "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "Soil moisture 6 hours prior; also used to compute sm_diff_6h."},
    {"name": "sm_lag_12h", "group": "history_sm", "label": "Soil Moisture 12h Ago", "unit": "%", "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "Soil moisture 12 hours prior; also used to compute sm_diff_12h."},
    {"name": "sm_lag_24h", "group": "history_sm", "label": "Soil Moisture 24h Ago", "unit": "%", "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "Soil moisture 24 hours prior; also used to compute sm_diff_24h."},
    {"name": "sm_roll_mean_3h", "group": "history_sm", "label": "Soil Moisture 3h Rolling Mean", "unit": "%", "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "Backward 3h average soil moisture."},
    {"name": "sm_roll_std_3h", "group": "history_sm", "label": "Soil Moisture 3h Rolling Std", "unit": "%", "min": 0.0, "max": 50.0, "step": 0.1, "tooltip": "Backward 3h standard deviation of soil moisture."},
    {"name": "sm_roll_mean_6h", "group": "history_sm", "label": "Soil Moisture 6h Rolling Mean", "unit": "%", "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "Backward 6h average soil moisture."},
    {"name": "sm_roll_std_6h", "group": "history_sm", "label": "Soil Moisture 6h Rolling Std", "unit": "%", "min": 0.0, "max": 50.0, "step": 0.1, "tooltip": "Backward 6h standard deviation of soil moisture."},
    {"name": "sm_roll_mean_24h", "group": "history_sm", "label": "Soil Moisture 24h Rolling Mean", "unit": "%", "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "Backward 24h average soil moisture."},
    {"name": "sm_roll_std_24h", "group": "history_sm", "label": "Soil Moisture 24h Rolling Std", "unit": "%", "min": 0.0, "max": 50.0, "step": 0.1, "tooltip": "Backward 24h standard deviation of soil moisture."},
    {"name": "irr_min_past_1h", "group": "history_irr", "label": "Irrigation Minutes (Past 1h)", "unit": "min", "min": 0.0, "max": 60.0, "step": 1.0, "tooltip": "Cumulative irrigation minutes in the past 1 hour."},
    {"name": "irr_min_past_4h", "group": "history_irr", "label": "Irrigation Minutes (Past 4h)", "unit": "min", "min": 0.0, "max": 240.0, "step": 1.0, "tooltip": "Cumulative irrigation minutes in the past 4 hours."},
    {"name": "irr_min_past_24h", "group": "history_irr", "label": "Irrigation Minutes (Past 24h)", "unit": "min", "min": 0.0, "max": 1440.0, "step": 1.0, "tooltip": "Cumulative irrigation minutes in the past 24 hours."},
    {"name": "hours_since_last_irrigation", "group": "history_irr", "label": "Hours Since Last Irrigation", "unit": "hours", "min": 0.0, "max": 2000.0, "step": 0.1, "tooltip": "Elapsed hours since last positive irrigation event."},
    {"name": "rain_sum_past_1h", "group": "history_weather", "label": "Rainfall Sum (Past 1h)", "unit": "mm", "min": 0.0, "max": 200.0, "step": 0.1, "tooltip": "Cumulative rainfall over the past 1 hour."},
    {"name": "rain_sum_past_6h", "group": "history_weather", "label": "Rainfall Sum (Past 6h)", "unit": "mm", "min": 0.0, "max": 300.0, "step": 0.1, "tooltip": "Cumulative rainfall over the past 6 hours."},
    {"name": "rain_sum_past_24h", "group": "history_weather", "label": "Rainfall Sum (Past 24h)", "unit": "mm", "min": 0.0, "max": 500.0, "step": 0.1, "tooltip": "Cumulative rainfall over the past 24 hours."},
    {"name": "temp_roll_mean_24h", "group": "history_weather", "label": "Air Temp 24h Mean", "unit": "°C", "min": -10.0, "max": 55.0, "step": 0.1, "tooltip": "Backward 24h mean air temperature."},
    {"name": "humidity_roll_mean_24h", "group": "history_weather", "label": "Humidity 24h Mean", "unit": "%", "min": 0.0, "max": 100.0, "step": 0.5, "tooltip": "Backward 24h mean relative humidity."},
    {"name": "radiation_roll_mean_24h", "group": "history_weather", "label": "Radiation 24h Mean", "unit": "W/m²", "min": 0.0, "max": 1000.0, "step": 1.0, "tooltip": "Backward 24h mean solar radiation."},
    {"name": "hours_since_last_rain", "group": "history_weather", "label": "Hours Since Last Rain", "unit": "hours", "min": 0.0, "max": 2000.0, "step": 0.1, "tooltip": "Elapsed hours since last positive rainfall event."},
]

_PIPELINE_CACHE: Dict[str, Any] = {}


def _validate_experiment_id(dataset: str, ec_mode: str) -> str:
    if dataset not in ALLOWED_DATASETS:
        raise ValueError("Invalid dataset selection.")
    if ec_mode not in ALLOWED_EC_MODES:
        raise ValueError("Invalid EC mode selection.")
    return f"{dataset}_{ec_mode}"


def _load_experiment_artifacts(exp_id: str) -> Dict[str, Any]:
    exp_dir = EXP_ROOT / exp_id
    pipeline_path = exp_dir / "pipeline.joblib"
    feat_path = exp_dir / "feature_names.json"
    metrics_path = exp_dir / "metrics.json"
    if not (pipeline_path.exists() and feat_path.exists() and metrics_path.exists()):
        raise FileNotFoundError(f"Saved model artifacts for '{exp_id}' are unavailable.")

    if exp_id not in _PIPELINE_CACHE:
        try:
            pipeline = joblib.load(pipeline_path)
            with open(feat_path) as f:
                feature_names = json.load(f)
            with open(metrics_path) as f:
                metrics = json.load(f)
        except Exception as exc:
            raise RuntimeError(f"Failed to load saved model '{exp_id}'.") from exc
        _PIPELINE_CACHE[exp_id] = {
            "pipeline": pipeline,
            "feature_names": feature_names,
            "metrics": metrics,
        }
    return _PIPELINE_CACHE[exp_id]


def get_available_experiments() -> List[Dict[str, Any]]:
    """Return metadata for all available saved Linear Regression experiments."""
    summary_path = LR_ROOT / "metrics_summary.csv"
    if not summary_path.exists():
        return []
    df = pd.read_csv(summary_path)
    out = []
    for _, row in df.iterrows():
        exp_id = str(row["experiment"])
        exists = (EXP_ROOT / exp_id / "pipeline.joblib").exists()
        if not exists:
            continue
        out.append({
            "experiment": exp_id,
            "dataset": str(row["dataset"]),
            "dataset_label": DATASET_LABELS.get(str(row["dataset"]), str(row["dataset"])),
            "ec_mode": str(row["ec_mode"]),
            "target": str(row["target"]),
            "train_rows": int(row["train_rows"]),
            "val_rows": int(row["val_rows"]),
            "n_input_features": int(row["n_input_features"]),
            "n_transformed_features": int(row["n_transformed_features"]),
            "val_ec_missing_pct": None if pd.isna(row["val_ec_missing_pct"]) else float(row["val_ec_missing_pct"]),
            "train_mae": float(row["train_mae"]),
            "train_rmse": float(row["train_rmse"]),
            "train_r2": float(row["train_r2"]),
            "val_mae": float(row["val_mae"]),
            "val_rmse": float(row["val_rmse"]),
            "val_r2": float(row["val_r2"]),
            "intercept": float(row["intercept"]),
        })
    return out


def get_ml_overview_data() -> Dict[str, Any]:
    """Return structured overview information for the Machine Learning Overview page."""
    experiments = get_available_experiments()
    total_train_combined = next(
        (e["train_rows"] for e in experiments if e["experiment"] == "combined_all_zones_with_ec"),
        26742,
    )
    total_val_combined = next(
        (e["val_rows"] for e in experiments if e["experiment"] == "combined_all_zones_with_ec"),
        5167,
    )
    return {
        "project_objective": "Predict volumetric soil moisture (%) 24 hours into the future using historical soil, weather, irrigation, and temporal features.",
        "prediction_target": {
            "primary": "target_sm_24h_point",
            "secondary_future": "target_sm_24h_mean",
            "horizon": "24 hours (±10 minutes timestamp matching)",
        },
        "regression_explanation": "Regression models estimate a continuous numerical outcome (future soil moisture percentage) from observed sensor, weather, and actuator inputs.",
        "linear_regression_explanation": "Ordinary Least Squares (OLS) Linear Regression fits a weighted linear combination of standardized numerical features (and one-hot encoded zone indicators for the combined model) by minimizing squared residuals on the training set.",
        "active_zones": [
            {"zone": 1, "crop": "Open-field Tomato"},
            {"zone": 2, "crop": "Open-field Tomato"},
            {"zone": 4, "crop": "Zucchini"},
            {"zone": 5, "crop": "Blueberry"},
        ],
        "excluded_zone": {"zone": 3, "reason": "Insufficient data / sensor issues (archived in Phase 1)."},
        "split_info": {
            "strategy": "Chronological split with 24-hour embargo gaps (no random shuffling).",
            "combined_train_rows": total_train_combined,
            "combined_val_rows": total_val_combined,
            "test_set_status": "Untouched — held out until all model comparisons are finalized.",
        },
        "workflow": [
            {"step": 1, "name": "Train", "description": "Fit median imputer, StandardScaler, OneHotEncoder (if combined), and Linear Regression strictly on train.csv."},
            {"step": 2, "name": "Validation", "description": "Apply frozen training pipeline to val.csv (after 24h embargo gap) to generate out-of-sample predictions."},
            {"step": 3, "name": "Model Evaluation", "description": "Compare MAE, RMSE, and R² across all 10 experiments while keeping test.csv untouched."},
        ],
        "metrics_guide": [
            {"metric": "MAE", "full_name": "Mean Absolute Error", "description": "Average absolute error in soil moisture percentage points; robust to isolated outliers."},
            {"metric": "RMSE", "full_name": "Root Mean Squared Error", "description": "Square root of mean squared error; penalizes large errors more heavily than MAE."},
            {"metric": "R²", "full_name": "Coefficient of Determination", "description": "Proportion of validation variance explained relative to a validation-mean baseline (negative values mean worse MSE than predicting the validation mean)."},
        ],
        "experiments_count": len(experiments),
    }


def get_linear_regression_dashboard_data(experiment: Optional[str] = None) -> Dict[str, Any]:
    """Return saved Linear Regression metrics, predictions, and coefficients for the dashboard."""
    experiments = get_available_experiments()
    valid_ids = {e["experiment"] for e in experiments}
    selected_id = experiment if experiment in valid_ids else "combined_all_zones_with_ec"
    if selected_id not in valid_ids and experiments:
        selected_id = experiments[0]["experiment"]

    exp_dir = EXP_ROOT / selected_id
    pred_df = pd.read_csv(exp_dir / "val_predictions.csv")
    coef_df = pd.read_csv(exp_dir / "coefficients.csv").head(20)

    # Scatter: keep up to 1,500 evenly spaced points for responsive browser rendering
    if len(pred_df) > 1500:
        idx = np.linspace(0, len(pred_df) - 1, 1500, dtype=int)
        scatter_df = pred_df.iloc[idx]
    else:
        scatter_df = pred_df

    # Time-series: break lines at gaps > 30 min using null, downsample if > 1,500 rows
    ts_df = pred_df.copy()
    if len(ts_df) > 1500:
        idx = np.linspace(0, len(ts_df) - 1, 1500, dtype=int)
        ts_df = ts_df.iloc[idx].reset_index(drop=True)

    return {
        "experiments": experiments,
        "selected_experiment": selected_id,
        "selected_summary": next((e for e in experiments if e["experiment"] == selected_id), None),
        "scatter": {
            "y_true": [round(float(v), 4) for v in scatter_df["y_true"]],
            "y_pred": [round(float(v), 4) for v in scatter_df["y_pred"]],
        },
        "timeseries": {
            "ts": ts_df["ts"].astype(str).tolist(),
            "y_true": [round(float(v), 4) for v in ts_df["y_true"]],
            "y_pred": [round(float(v), 4) for v in ts_df["y_pred"]],
        },
        "coefficients": [
            {
                "feature_name": str(r["feature_name"]),
                "coefficient": round(float(r["coefficient"]), 4),
                "abs_coefficient": round(float(r["abs_coefficient"]), 4),
            }
            for _, r in coef_df.iterrows()
        ],
    }


def get_manual_prediction_schema() -> Dict[str, Any]:
    """Return available experiments and exact input field schema for Manual Prediction."""
    experiments = get_available_experiments()
    return {
        "available_experiments": [
            {
                "experiment": e["experiment"],
                "dataset": e["dataset"],
                "dataset_label": e["dataset_label"],
                "ec_mode": e["ec_mode"],
                "n_input_features": e["n_input_features"],
                "val_mae": e["val_mae"],
                "val_rmse": e["val_rmse"],
                "val_r2": e["val_r2"],
            }
            for e in experiments
        ],
        "active_zones": list(ACTIVE_ZONES),
        "instantaneous_fields": INSTANTANEOUS_SCHEMA,
        "historical_fields": HISTORICAL_SCHEMA,
        "auto_computed_features": [
            "hour", "dayofweek", "month", "dayofyear",
            "hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
            "sm_diff_1h", "sm_diff_3h", "sm_diff_6h", "sm_diff_12h", "sm_diff_24h",
        ],
    }


def _compute_deterministic_time_features(ts: pd.Timestamp) -> Dict[str, float]:
    hour = int(ts.hour)
    dayofweek = int(ts.dayofweek)
    month = int(ts.month)
    dayofyear = int(ts.dayofyear)
    hour_frac = ts.hour + ts.minute / 60.0
    return {
        "hour": hour,
        "dayofweek": dayofweek,
        "month": month,
        "dayofyear": dayofyear,
        "hour_sin": math.sin(2.0 * math.pi * hour_frac / 24.0),
        "hour_cos": math.cos(2.0 * math.pi * hour_frac / 24.0),
        "dow_sin": math.sin(2.0 * math.pi * dayofweek / 7.0),
        "dow_cos": math.cos(2.0 * math.pi * dayofweek / 7.0),
        "doy_sin": math.sin(2.0 * math.pi * dayofyear / 365.25),
        "doy_cos": math.cos(2.0 * math.pi * dayofyear / 365.25),
    }


def predict_linear_regression(
    dataset: str,
    ec_mode: str,
    history_mode: str,
    timestamp_str: str,
    inputs: Dict[str, Optional[float]],
    zone_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate inputs, build exact feature vector, and run saved Linear Regression pipeline."""
    exp_id = _validate_experiment_id(dataset, ec_mode)
    if history_mode not in ALLOWED_HISTORY_MODES:
        raise ValueError("Invalid history_mode. Must be 'current_only' or 'full_history'.")

    try:
        ts = pd.Timestamp(timestamp_str)
        if pd.isna(ts):
            raise ValueError("Invalid timestamp.")
    except Exception as exc:
        raise ValueError("Invalid timestamp format. Expected ISO date-time (e.g. 2025-07-15T14:00).") from exc

    artifacts = _load_experiment_artifacts(exp_id)
    pipeline = artifacts["pipeline"]
    expected_features: List[str] = list(artifacts["feature_names"]["input_features"])

    # Zone handling
    if dataset == "combined_all_zones":
        if zone_id not in ACTIVE_ZONES:
            raise ValueError("For combined_all_zones, zone_id must be one of 1, 2, 4, 5.")
        resolved_zone_id = int(zone_id)
    else:
        resolved_zone_id = int(dataset.split("_")[1])

    row: Dict[str, Any] = {}

    # 1. Validate instantaneous inputs against schema
    for spec in INSTANTANEOUS_SCHEMA:
        fname = spec["name"]
        if fname not in expected_features:
            continue
        raw_val = inputs.get(fname)
        if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)):
            raise ValueError(f"Missing required input: {spec['label']} ({fname}).")
        val = float(raw_val)
        if val < spec["min"] or val > spec["max"]:
            raise ValueError(
                f"{spec['label']} ({fname})={val} is outside valid range [{spec['min']}, {spec['max']}] {spec['unit']}."
            )
        row[fname] = val

    # 2. Deterministic time features from timestamp
    row.update(_compute_deterministic_time_features(ts))

    # 3. Historical lag/rolling features (never fabricated or zero-filled!)
    provided_hist = 0
    imputed_hist = 0
    for spec in HISTORICAL_SCHEMA:
        fname = spec["name"]
        if fname not in expected_features:
            continue
        if history_mode == "current_only":
            row[fname] = np.nan
            imputed_hist += 1
        else:
            raw_val = inputs.get(fname)
            if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)):
                row[fname] = np.nan
                imputed_hist += 1
            else:
                val = float(raw_val)
                if val < spec["min"] or val > spec["max"]:
                    raise ValueError(
                        f"{spec['label']} ({fname})={val} is outside valid range [{spec['min']}, {spec['max']}] {spec['unit']}."
                    )
                row[fname] = val
                provided_hist += 1

    # 4. Deterministic sm_diff_* from soil_moisture and sm_lag_*
    sm_now = row["soil_moisture"]
    for suffix in ("1h", "3h", "6h", "12h", "24h"):
        lag_val = row.get(f"sm_lag_{suffix}", np.nan)
        diff_col = f"sm_diff_{suffix}"
        if diff_col in expected_features:
            if lag_val is None or (isinstance(lag_val, float) and math.isnan(lag_val)):
                row[diff_col] = np.nan
            else:
                row[diff_col] = float(sm_now - lag_val)

    # 5. Add zone_id if expected by combined model
    if "zone_id" in expected_features:
        row["zone_id"] = resolved_zone_id

    # Verify exact feature alignment
    missing_cols = [c for c in expected_features if c not in row]
    if missing_cols:
        raise ValueError(f"Internal feature alignment error: missing {len(missing_cols)} expected feature(s).")

    X_df = pd.DataFrame([row], columns=expected_features)
    raw_pred = float(pipeline.predict(X_df)[0])
    out_of_range = bool(raw_pred < 0.0 or raw_pred > 100.0)
    bounded_pred = float(min(100.0, max(0.0, raw_pred)))

    target_ts = ts + pd.Timedelta("24h")
    warnings_list: List[str] = []
    if out_of_range:
        warnings_list.append(
            f"Raw model prediction ({raw_pred:.2f}%) falls outside the physically meaningful 0–100% range. "
            "Linear Regression is unbounded and can extrapolate beyond physical limits."
        )
    if imputed_hist > 0:
        warnings_list.append(
            f"{imputed_hist} historical lag/rolling feature(s) were not provided and were handled by the "
            "saved training-fitted median imputer (not fabricated or set to zero)."
        )

    return {
        "experiment": exp_id,
        "dataset": dataset,
        "dataset_label": DATASET_LABELS[dataset],
        "ec_mode": ec_mode,
        "history_mode": history_mode,
        "zone_id": resolved_zone_id,
        "prediction_timestamp": ts.strftime("%Y-%m-%d %H:%M"),
        "target_timestamp_24h": target_ts.strftime("%Y-%m-%d %H:%M"),
        "predicted_soil_moisture_raw": round(raw_pred, 2),
        "predicted_soil_moisture_bounded": round(bounded_pred, 2) if out_of_range else None,
        "out_of_physical_range": out_of_range,
        "provided_historical_count": provided_hist,
        "imputed_historical_count": imputed_hist,
        "explanation": "This prediction is generated by the trained Linear Regression model using the values you entered.",
        "warnings": warnings_list,
    }
