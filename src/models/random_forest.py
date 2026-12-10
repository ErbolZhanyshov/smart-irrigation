"""Phase 6.3: Random Forest Regressor for 24-hour soil moisture prediction.

Strict rules:
  - Implements ONLY sklearn.ensemble.RandomForestRegressor.
  - Fits all preprocessing (median imputer, OneHotEncoder) on training data ONLY.
  - Does NOT apply StandardScaler (trees are scale-invariant).
  - Tunes hyperparameters strictly on validation data (test.csv is NEVER touched).
  - Target column is strictly `target_sm_24h_point`.
  - Never modifies Linear Regression, Decision Tree, or Phase 5 artifacts.
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Dict, List
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.models.linear_regression import (
    DATASETS,
    EC_MODES,
    TARGET_COL,
    compute_regression_metrics,
    get_experiment_feature_cols,
    load_feature_lists,
    load_train_val_data,
)

ROOT = Path(__file__).resolve().parents[2]
LR_SUMMARY_PATH = ROOT / "reports/phase_6/linear_regression/metrics_summary.csv"
DT_SUMMARY_PATH = ROOT / "reports/phase_6/decision_tree/metrics_summary.csv"
OUT_DIR = ROOT / "reports/phase_6/random_forest"

PARAM_GRID = {
    "n_estimators": [100, 200],
    "max_depth": [5, 10, None],
    "min_samples_split": [2, 10],
    "min_samples_leaf": [1, 5],
    "max_features": ["sqrt", 1.0],
}
RANDOM_STATE = 42


def build_rf_preprocessor(feature_cols: List[str]) -> ColumnTransformer:
    """Create training-only imputer + OneHotEncoder preprocessor (no StandardScaler)."""
    cat_cols = [c for c in feature_cols if c == "zone_id"]
    num_cols = [c for c in feature_cols if c != "zone_id"]

    transformers = [
        ("num", SimpleImputer(strategy="median"), num_cols),
    ]
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_random_forest_pipeline(feature_cols: List[str], **rf_params) -> Pipeline:
    """Build a self-contained preprocessing + RandomForestRegressor pipeline."""
    return Pipeline([
        ("preprocessor", build_rf_preprocessor(feature_cols)),
        ("regressor", RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **rf_params)),
    ])


def tune_and_train_experiment(
    dataset_name: str,
    ec_mode: str,
    feature_lists: Dict[str, List[str]],
    save_root: Path = OUT_DIR,
) -> Dict:
    """Tune RandomForestRegressor on validation data and save best artifacts."""
    exp_name = f"{dataset_name}_{ec_mode}"
    feature_cols = get_experiment_feature_cols(dataset_name, ec_mode, feature_lists)
    _, X_train, y_train, val_meta, X_val, y_val = load_train_val_data(dataset_name, feature_cols)

    # Fit preprocessor ONCE on training data only
    preprocessor = build_rf_preprocessor(feature_cols)
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    y_train_np = y_train.to_numpy(dtype=np.float64)
    y_val_np = y_val.to_numpy(dtype=np.float64)

    tuning_rows = []
    best_score = float("inf")
    best_params: Dict = {}

    for n_est, max_depth, min_split, min_leaf, max_feat in itertools.product(
        PARAM_GRID["n_estimators"],
        PARAM_GRID["max_depth"],
        PARAM_GRID["min_samples_split"],
        PARAM_GRID["min_samples_leaf"],
        PARAM_GRID["max_features"],
    ):
        rf = RandomForestRegressor(
            n_estimators=n_est,
            max_depth=max_depth,
            min_samples_split=min_split,
            min_samples_leaf=min_leaf,
            max_features=max_feat,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        rf.fit(X_train_t, y_train_np)
        val_pred = rf.predict(X_val_t)
        tr_pred = rf.predict(X_train_t)
        vm = compute_regression_metrics(y_val_np, val_pred)
        tm = compute_regression_metrics(y_train_np, tr_pred)
        tuning_rows.append({
            "n_estimators": n_est,
            "max_depth": "None" if max_depth is None else max_depth,
            "min_samples_split": min_split,
            "min_samples_leaf": min_leaf,
            "max_features": str(max_feat),
            "train_mae": round(tm["mae"], 4),
            "train_rmse": round(tm["rmse"], 4),
            "train_r2": round(tm["r2"], 4),
            "val_mae": round(vm["mae"], 4),
            "val_rmse": round(vm["rmse"], 4),
            "val_r2": round(vm["r2"], 4),
        })
        if vm["rmse"] < best_score:
            best_score = vm["rmse"]
            best_params = {
                "n_estimators": n_est,
                "max_depth": max_depth,
                "min_samples_split": min_split,
                "min_samples_leaf": min_leaf,
                "max_features": max_feat,
            }

    best_pipeline = build_random_forest_pipeline(feature_cols, **best_params)
    best_pipeline.fit(X_train, y_train_np)

    y_train_pred = best_pipeline.predict(X_train)
    y_val_pred = best_pipeline.predict(X_val)
    train_metrics = compute_regression_metrics(y_train_np, y_train_pred)
    val_metrics = compute_regression_metrics(y_val_np, y_val_pred)

    fitted_prep: ColumnTransformer = best_pipeline.named_steps["preprocessor"]
    fitted_rf: RandomForestRegressor = best_pipeline.named_steps["regressor"]
    transformed_names = [str(n) for n in fitted_prep.get_feature_names_out()]

    imp_df = pd.DataFrame({
        "feature_name": transformed_names,
        "importance": fitted_rf.feature_importances_.astype(np.float64),
    }).sort_values("importance", ascending=False).reset_index(drop=True)

    val_pred_df = pd.DataFrame({
        "ts": val_meta["ts"].values,
        "zone_id": val_meta["zone_id"].values,
        "y_true": y_val_np,
        "y_pred": y_val_pred.astype(np.float64),
        "residual": y_val_np - y_val_pred.astype(np.float64),
    })

    val_ec_missing_pct = (
        round(100.0 * float(X_val["ec"].isna().mean()), 2) if "ec" in X_val.columns else None
    )

    exp_dir = save_root / "experiments" / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    imp_df.to_csv(exp_dir / "feature_importance.csv", index=False)
    val_pred_df.to_csv(exp_dir / "val_predictions.csv", index=False)
    pd.DataFrame(tuning_rows).sort_values("val_rmse").to_csv(exp_dir / "tuning_results.csv", index=False)
    joblib.dump(best_pipeline, exp_dir / "pipeline.joblib")

    with open(exp_dir / "feature_names.json", "w") as f:
        json.dump(
            {"input_features": feature_cols, "transformed_features": transformed_names},
            f,
            indent=2,
        )

    best_config = {
        "experiment": exp_name,
        "dataset": dataset_name,
        "ec_mode": ec_mode,
        "target": TARGET_COL,
        "random_state": RANDOM_STATE,
        "selection_metric": "val_rmse",
        "best_hyperparameters": best_params,
    }
    with open(exp_dir / "best_hyperparameters.json", "w") as f:
        json.dump(best_config, f, indent=2)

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
        "best_n_estimators": best_params["n_estimators"],
        "best_max_depth": "None" if best_params["max_depth"] is None else best_params["max_depth"],
        "best_min_samples_split": best_params["min_samples_split"],
        "best_min_samples_leaf": best_params["min_samples_leaf"],
        "best_max_features": str(best_params["max_features"]),
        "train_mae": round(train_metrics["mae"], 4),
        "train_rmse": round(train_metrics["rmse"], 4),
        "train_r2": round(train_metrics["r2"], 4),
        "val_mae": round(val_metrics["mae"], 4),
        "val_rmse": round(val_metrics["rmse"], 4),
        "val_r2": round(val_metrics["r2"], 4),
    }
    with open(exp_dir / "metrics.json", "w") as f:
        json.dump(metrics_record, f, indent=2)

    return metrics_record


def build_three_models_comparison(rf_summary: pd.DataFrame, save_root: Path = OUT_DIR) -> pd.DataFrame:
    """Compare Linear Regression, Decision Tree, and Random Forest validation metrics."""
    lr_summary = pd.read_csv(LR_SUMMARY_PATH)
    dt_summary = pd.read_csv(DT_SUMMARY_PATH)

    merged = lr_summary[["experiment", "dataset", "ec_mode", "train_rows", "val_rows", "val_mae", "val_rmse", "val_r2"]].rename(
        columns={"val_mae": "val_mae_lr", "val_rmse": "val_rmse_lr", "val_r2": "val_r2_lr"}
    ).merge(
        dt_summary[["experiment", "val_mae", "val_rmse", "val_r2"]].rename(
            columns={"val_mae": "val_mae_dt", "val_rmse": "val_rmse_dt", "val_r2": "val_r2_dt"}
        ),
        on="experiment",
    ).merge(
        rf_summary[[
            "experiment", "best_n_estimators", "best_max_depth", "best_min_samples_split",
            "best_min_samples_leaf", "best_max_features", "val_mae", "val_rmse", "val_r2"
        ]].rename(
            columns={"val_mae": "val_mae_rf", "val_rmse": "val_rmse_rf", "val_r2": "val_r2_rf"}
        ),
        on="experiment",
    )
    merged["mae_delta_rf_minus_lr"] = (merged["val_mae_rf"] - merged["val_mae_lr"]).round(4)
    merged["rmse_delta_rf_minus_lr"] = (merged["val_rmse_rf"] - merged["val_rmse_lr"]).round(4)
    merged["mae_delta_rf_minus_dt"] = (merged["val_mae_rf"] - merged["val_mae_dt"]).round(4)
    merged["rmse_delta_rf_minus_dt"] = (merged["val_rmse_rf"] - merged["val_rmse_dt"]).round(4)
    merged.to_csv(save_root / "three_models_comparison.csv", index=False)
    return merged


def run_all_experiments(save_root: Path = OUT_DIR) -> pd.DataFrame:
    """Run all 10 Random Forest experiments and save 3-model comparison."""
    save_root.mkdir(parents=True, exist_ok=True)
    feature_lists = load_feature_lists()
    records = []
    for ds in DATASETS:
        for ec_mode in EC_MODES:
            print(f"Running {ds}_{ec_mode}...", flush=True)
            records.append(tune_and_train_experiment(ds, ec_mode, feature_lists, save_root=save_root))
    summary = pd.DataFrame(records)
    summary.to_csv(save_root / "metrics_summary.csv", index=False)
    build_three_models_comparison(summary, save_root=save_root)
    return summary


if __name__ == "__main__":
    df_sum = run_all_experiments()
    print(df_sum.to_string(index=False))
