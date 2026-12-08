"""Phase 6.1: Linear Regression baseline for 24-hour soil moisture prediction.

Strict rules:
  - Uses ONLY sklearn.linear_model.LinearRegression.
  - Fits all preprocessing (imputers, StandardScaler, OneHotEncoder) on
    training data ONLY.
  - Evaluates ONLY on validation data (test.csv is NEVER touched).
  - Target column is strictly `target_sm_24h_point`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
MODEL_DATA_DIR = ROOT / "data/processed/modeling"
REG_DATA_DIR = MODEL_DATA_DIR / "regression"
OUT_DIR = ROOT / "reports/phase_6/linear_regression"

TARGET_COL = "target_sm_24h_point"
FORBIDDEN_COLS = {
    "target_sm_24h_point",
    "target_sm_24h_mean",
    "target_ts_24h",
    "target_offset_min",
    "target_sm_delta_24h",
    "n_valid_sm_next_24h",
    "irrigation_min_next_24h_UNVERIFIED",
    "legacy_target_point_24h",
    "legacy_target_mean_24h",
    "legacy_water_vol_to_24h",
    "legacy_real_moisture_delta",
    "water_vol_past_4h",
    "ts",
}

DATASETS = ["zone_1", "zone_2", "zone_4", "zone_5", "combined_all_zones"]
EC_MODES = ["with_ec", "without_ec"]


def load_feature_lists() -> Dict[str, List[str]]:
    """Load Phase 5 feature_lists.json without modifying it."""
    with open(MODEL_DATA_DIR / "feature_lists.json") as f:
        return json.load(f)


def get_experiment_feature_cols(
    dataset_name: str, ec_mode: str, feature_lists: Dict[str, List[str]]
) -> List[str]:
    """Return the exact input feature list for a given dataset and EC mode."""
    is_combined = dataset_name.startswith("combined_")
    key = f"regression_{'combined_' if is_combined else ''}{ec_mode}"
    cols = list(feature_lists[key])
    if set(cols) & FORBIDDEN_COLS:
        raise ValueError(f"Forbidden column(s) found in {key}: {set(cols) & FORBIDDEN_COLS}")
    return cols


def load_train_val_data(
    dataset_name: str, feature_cols: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load ONLY train.csv and val.csv (never test.csv) and verify chronology."""
    ds_dir = REG_DATA_DIR / dataset_name
    train_df = pd.read_csv(ds_dir / "train.csv", parse_dates=["ts"])
    val_df = pd.read_csv(ds_dir / "val.csv", parse_dates=["ts"])

    if train_df["ts"].max() >= val_df["ts"].min():
        raise ValueError(f"Chronological violation in {dataset_name}: train max ts >= val min ts")
    if train_df[TARGET_COL].isna().any() or val_df[TARGET_COL].isna().any():
        raise ValueError(f"Missing target values in {dataset_name} train/val")

    X_train = train_df[feature_cols].copy()
    y_train = train_df[TARGET_COL].astype(np.float64).copy()
    X_val = val_df[feature_cols].copy()
    y_val = val_df[TARGET_COL].astype(np.float64).copy()

    train_meta = train_df[["ts", "zone_id"]].copy()
    val_meta = val_df[["ts", "zone_id"]].copy()
    return train_meta, X_train, y_train, val_meta, X_val, y_val


def build_linear_regression_pipeline(feature_cols: List[str]) -> Pipeline:
    """Create a leak-free preprocessing + LinearRegression pipeline."""
    cat_cols = [c for c in feature_cols if c == "zone_id"]
    num_cols = [c for c in feature_cols if c != "zone_id"]

    transformers = [
        (
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            num_cols,
        )
    ]
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(drop="first", sparse_output=False)),
                ]),
                cat_cols,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression()),
    ])


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE, and R2 Score."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "rmse": rmse, "r2": r2}


def run_single_experiment(
    dataset_name: str,
    ec_mode: str,
    feature_lists: Dict[str, List[str]],
    save_root: Path = OUT_DIR,
) -> Dict:
    """Train Linear Regression on train.csv and evaluate on val.csv for one experiment."""
    exp_name = f"{dataset_name}_{ec_mode}"
    feature_cols = get_experiment_feature_cols(dataset_name, ec_mode, feature_lists)
    _, X_train, y_train, val_meta, X_val, y_val = load_train_val_data(dataset_name, feature_cols)

    pipeline = build_linear_regression_pipeline(feature_cols)
    pipeline.fit(X_train, y_train)

    y_train_pred = pipeline.predict(X_train)
    y_val_pred = pipeline.predict(X_val)

    train_metrics = compute_regression_metrics(y_train.to_numpy(), y_train_pred)
    val_metrics = compute_regression_metrics(y_val.to_numpy(), y_val_pred)

    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    regressor: LinearRegression = pipeline.named_steps["regressor"]
    transformed_names = [str(n) for n in preprocessor.get_feature_names_out()]

    coef_df = pd.DataFrame({
        "feature_name": transformed_names,
        "coefficient": regressor.coef_.astype(np.float64),
        "abs_coefficient": np.abs(regressor.coef_.astype(np.float64)),
    }).sort_values("abs_coefficient", ascending=False).reset_index(drop=True)

    val_pred_df = pd.DataFrame({
        "ts": val_meta["ts"].values,
        "zone_id": val_meta["zone_id"].values,
        "y_true": y_val.to_numpy(),
        "y_pred": y_val_pred.astype(np.float64),
        "residual": y_val.to_numpy() - y_val_pred.astype(np.float64),
    })

    val_ec_missing_pct = (
        round(100.0 * float(X_val["ec"].isna().mean()), 2) if "ec" in X_val.columns else None
    )

    exp_dir = save_root / "experiments" / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    coef_df.to_csv(exp_dir / "coefficients.csv", index=False)
    val_pred_df.to_csv(exp_dir / "val_predictions.csv", index=False)
    joblib.dump(pipeline, exp_dir / "pipeline.joblib")

    with open(exp_dir / "feature_names.json", "w") as f:
        json.dump(
            {
                "input_features": feature_cols,
                "transformed_features": transformed_names,
            },
            f,
            indent=2,
        )

    metrics_record = {
        "experiment": exp_name,
        "dataset": dataset_name,
        "ec_mode": ec_mode,
        "target": TARGET_COL,
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "n_input_features": int(len(feature_cols)),
        "n_transformed_features": int(len(transformed_names)),
        "val_ec_missing_pct": val_ec_missing_pct,
        "train_mae": round(train_metrics["mae"], 4),
        "train_rmse": round(train_metrics["rmse"], 4),
        "train_r2": round(train_metrics["r2"], 4),
        "val_mae": round(val_metrics["mae"], 4),
        "val_rmse": round(val_metrics["rmse"], 4),
        "val_r2": round(val_metrics["r2"], 4),
        "intercept": round(float(regressor.intercept_), 4),
    }
    with open(exp_dir / "metrics.json", "w") as f:
        json.dump(metrics_record, f, indent=2)

    return metrics_record


def run_all_experiments(save_root: Path = OUT_DIR) -> pd.DataFrame:
    """Run all 10 Linear Regression experiments (5 datasets x 2 EC modes)."""
    save_root.mkdir(parents=True, exist_ok=True)
    feature_lists = load_feature_lists()
    records = []
    for ds in DATASETS:
        for ec_mode in EC_MODES:
            records.append(run_single_experiment(ds, ec_mode, feature_lists, save_root=save_root))
    summary = pd.DataFrame(records)
    summary.to_csv(save_root / "metrics_summary.csv", index=False)
    return summary


if __name__ == "__main__":
    df_summary = run_all_experiments()
    print(df_summary.to_string(index=False))
