"""Phase 6.5: XGBoost Regressor for 24-hour soil moisture prediction.

Strict rules:
  - Uses ONLY xgboost.XGBRegressor.
  - Runs ONLY the 5 EC-included experiments (zone_1, zone_2, zone_4, zone_5, combined_all_zones).
  - Fits all preprocessing (median imputer, OneHotEncoder) on training data ONLY.
  - Tunes hyperparameters strictly on validation data using validation MAE (test.csv is NEVER touched).
  - Target column is strictly `target_sm_24h_point`.
  - Never modifies Linear Regression, Decision Tree, Random Forest, SVR, or Phase 5 artifacts.
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Any, Dict, List
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBRegressor

from src.models.linear_regression import (
    DATASETS,
    TARGET_COL,
    get_experiment_feature_cols,
    load_feature_lists,
    load_train_val_data,
)

ROOT = Path(__file__).resolve().parents[2]
LR_SUMMARY_PATH = ROOT / "reports/phase_6/linear_regression/metrics_summary.csv"
DT_SUMMARY_PATH = ROOT / "reports/phase_6/decision_tree/metrics_summary.csv"
RF_SUMMARY_PATH = ROOT / "reports/phase_6/random_forest/metrics_summary.csv"
SVR_SUMMARY_PATH = ROOT / "reports/phase_6/svr/metrics_summary.csv"
OUT_DIR = ROOT / "reports/phase_6/xgboost"

EC_MODE = "with_ec"
RANDOM_STATE = 42


def _build_param_candidates() -> List[Dict[str, Any]]:
    """Build a controlled 36-configuration search space covering key XGBoost parameters."""
    candidates: List[Dict[str, Any]] = []
    for n_est, max_depth, lr, subsample, min_cw in itertools.product(
        [200, 400],
        [3, 5],
        [0.03, 0.08],
        [0.8, 1.0],
        [1, 5],
    ):
        candidates.append({
            "n_estimators": n_est,
            "max_depth": max_depth,
            "learning_rate": lr,
            "subsample": subsample,
            "colsample_bytree": 0.8,
            "min_child_weight": min_cw,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
        })
    # Add 4 deeper / stronger-regularization configurations
    extra = [
        {"n_estimators": 300, "max_depth": 7, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5, "reg_alpha": 0.5, "reg_lambda": 5.0},
        {"n_estimators": 300, "max_depth": 7, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.7, "min_child_weight": 10, "reg_alpha": 1.0, "reg_lambda": 5.0},
        {"n_estimators": 400, "max_depth": 4, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.7, "min_child_weight": 3, "reg_alpha": 0.5, "reg_lambda": 2.0},
        {"n_estimators": 200, "max_depth": 3, "learning_rate": 0.05, "subsample": 0.9, "colsample_bytree": 1.0, "min_child_weight": 5, "reg_alpha": 0.0, "reg_lambda": 5.0},
    ]
    candidates.extend(extra)
    return candidates


PARAM_CANDIDATES: List[Dict[str, Any]] = _build_param_candidates()


def compute_xgb_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2 Score."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2}


def build_xgb_preprocessor(feature_cols: List[str]) -> ColumnTransformer:
    """Create training-only median imputer + OneHotEncoder preprocessor (no StandardScaler)."""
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


def build_xgb_pipeline(feature_cols: List[str], **xgb_params: Any) -> Pipeline:
    """Build a self-contained preprocessing + XGBRegressor pipeline."""
    return Pipeline([
        ("preprocessor", build_xgb_preprocessor(feature_cols)),
        (
            "regressor",
            XGBRegressor(
                random_state=RANDOM_STATE,
                n_jobs=-1,
                tree_method="hist",
                **xgb_params,
            ),
        ),
    ])


def tune_and_train_experiment(
    dataset_name: str,
    feature_lists: Dict[str, List[str]],
    save_root: Path = OUT_DIR,
    param_candidates: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Tune XGBRegressor on validation MAE and save best artifacts for one EC-included experiment."""
    candidates = param_candidates or PARAM_CANDIDATES
    exp_name = f"{dataset_name}_{EC_MODE}"
    feature_cols = get_experiment_feature_cols(dataset_name, EC_MODE, feature_lists)
    _, X_train, y_train, val_meta, X_val, y_val = load_train_val_data(dataset_name, feature_cols)

    # Fit preprocessor ONCE on training data only
    preprocessor = build_xgb_preprocessor(feature_cols)
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    y_train_np = y_train.to_numpy(dtype=np.float64)
    y_val_np = y_val.to_numpy(dtype=np.float64)

    tuning_rows = []
    best_val_mae = float("inf")
    best_params: Dict[str, Any] = {}
    t_tune_start = time.perf_counter()

    for cfg in candidates:
        t0 = time.perf_counter()
        xgb = XGBRegressor(
            random_state=RANDOM_STATE,
            n_jobs=-1,
            tree_method="hist",
            **cfg,
        )
        xgb.fit(X_train_t, y_train_np)
        fit_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        val_pred = xgb.predict(X_val_t)
        pred_sec = time.perf_counter() - t1
        tr_pred = xgb.predict(X_train_t)

        vm = compute_xgb_metrics(y_val_np, val_pred)
        tm = compute_xgb_metrics(y_train_np, tr_pred)
        tuning_rows.append({
            "n_estimators": int(cfg["n_estimators"]),
            "max_depth": int(cfg["max_depth"]),
            "learning_rate": float(cfg["learning_rate"]),
            "subsample": float(cfg["subsample"]),
            "colsample_bytree": float(cfg["colsample_bytree"]),
            "min_child_weight": int(cfg["min_child_weight"]),
            "reg_alpha": float(cfg["reg_alpha"]),
            "reg_lambda": float(cfg["reg_lambda"]),
            "fit_seconds": round(fit_sec, 4),
            "predict_seconds": round(pred_sec, 5),
            "train_mae": round(tm["mae"], 4),
            "train_mse": round(tm["mse"], 4),
            "train_rmse": round(tm["rmse"], 4),
            "train_r2": round(tm["r2"], 4),
            "val_mae": round(vm["mae"], 4),
            "val_mse": round(vm["mse"], 4),
            "val_rmse": round(vm["rmse"], 4),
            "val_r2": round(vm["r2"], 4),
        })
        if vm["mae"] < best_val_mae:
            best_val_mae = vm["mae"]
            best_params = dict(cfg)

    tuning_total_seconds = time.perf_counter() - t_tune_start

    # Fit final self-contained pipeline with best hyperparameters
    t_best_fit = time.perf_counter()
    best_pipeline = build_xgb_pipeline(feature_cols, **best_params)
    best_pipeline.fit(X_train, y_train_np)
    best_fit_seconds = time.perf_counter() - t_best_fit

    y_train_pred = best_pipeline.predict(X_train)
    t_best_pred = time.perf_counter()
    y_val_pred = best_pipeline.predict(X_val)
    best_predict_seconds = time.perf_counter() - t_best_pred

    train_metrics = compute_xgb_metrics(y_train_np, y_train_pred)
    val_metrics = compute_xgb_metrics(y_val_np, y_val_pred)

    fitted_prep: ColumnTransformer = best_pipeline.named_steps["preprocessor"]
    fitted_xgb: XGBRegressor = best_pipeline.named_steps["regressor"]
    transformed_names = [str(n) for n in fitted_prep.get_feature_names_out()]

    imp_df = pd.DataFrame({
        "feature_name": transformed_names,
        "importance": fitted_xgb.feature_importances_.astype(np.float64),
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
    pd.DataFrame(tuning_rows).sort_values("val_mae").to_csv(exp_dir / "tuning_results.csv", index=False)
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
        "ec_mode": EC_MODE,
        "target": TARGET_COL,
        "model_class": "xgboost.XGBRegressor",
        "random_state": RANDOM_STATE,
        "selection_metric": "val_mae",
        "best_hyperparameters": best_params,
        "best_fit_seconds": round(best_fit_seconds, 4),
        "best_predict_seconds": round(best_predict_seconds, 5),
        "tuning_total_seconds": round(tuning_total_seconds, 3),
    }
    with open(exp_dir / "best_hyperparameters.json", "w") as f:
        json.dump(best_config, f, indent=2)

    metrics_record = {
        "experiment": exp_name,
        "dataset": dataset_name,
        "ec_mode": EC_MODE,
        "target": TARGET_COL,
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "n_input_features": int(len(feature_cols)),
        "n_transformed_features": int(len(transformed_names)),
        "val_ec_missing_pct": val_ec_missing_pct,
        "best_n_estimators": int(best_params["n_estimators"]),
        "best_max_depth": int(best_params["max_depth"]),
        "best_learning_rate": float(best_params["learning_rate"]),
        "best_subsample": float(best_params["subsample"]),
        "best_colsample_bytree": float(best_params["colsample_bytree"]),
        "best_min_child_weight": int(best_params["min_child_weight"]),
        "best_reg_alpha": float(best_params["reg_alpha"]),
        "best_reg_lambda": float(best_params["reg_lambda"]),
        "best_fit_seconds": round(best_fit_seconds, 4),
        "best_predict_seconds": round(best_predict_seconds, 5),
        "tuning_total_seconds": round(tuning_total_seconds, 3),
        "train_mae": round(train_metrics["mae"], 4),
        "train_mse": round(train_metrics["mse"], 4),
        "train_rmse": round(train_metrics["rmse"], 4),
        "train_r2": round(train_metrics["r2"], 4),
        "val_mae": round(val_metrics["mae"], 4),
        "val_mse": round(val_metrics["mse"], 4),
        "val_rmse": round(val_metrics["rmse"], 4),
        "val_r2": round(val_metrics["r2"], 4),
    }
    with open(exp_dir / "metrics.json", "w") as f:
        json.dump(metrics_record, f, indent=2)

    return metrics_record


def build_five_models_comparison(xgb_summary: pd.DataFrame, save_root: Path = OUT_DIR) -> pd.DataFrame:
    """Compare LR, DT, RF, SVR, and XGBoost validation metrics across the 5 EC-included experiments."""
    lr_summary = pd.read_csv(LR_SUMMARY_PATH)
    dt_summary = pd.read_csv(DT_SUMMARY_PATH)
    rf_summary = pd.read_csv(RF_SUMMARY_PATH)
    svr_summary = pd.read_csv(SVR_SUMMARY_PATH)

    lr_ec = lr_summary[lr_summary["ec_mode"] == EC_MODE]
    dt_ec = dt_summary[dt_summary["ec_mode"] == EC_MODE]
    rf_ec = rf_summary[rf_summary["ec_mode"] == EC_MODE]
    svr_ec = svr_summary[svr_summary["ec_mode"] == EC_MODE]

    merged = (
        lr_ec[["experiment", "dataset", "ec_mode", "train_rows", "val_rows", "val_mae", "val_rmse", "val_r2"]]
        .rename(columns={"val_mae": "val_mae_lr", "val_rmse": "val_rmse_lr", "val_r2": "val_r2_lr"})
        .merge(
            dt_ec[["experiment", "val_mae", "val_rmse", "val_r2"]].rename(
                columns={"val_mae": "val_mae_dt", "val_rmse": "val_rmse_dt", "val_r2": "val_r2_dt"}
            ),
            on="experiment",
        )
        .merge(
            rf_ec[["experiment", "val_mae", "val_rmse", "val_r2"]].rename(
                columns={"val_mae": "val_mae_rf", "val_rmse": "val_rmse_rf", "val_r2": "val_r2_rf"}
            ),
            on="experiment",
        )
        .merge(
            svr_ec[["experiment", "val_mae", "val_rmse", "val_r2"]].rename(
                columns={"val_mae": "val_mae_svr", "val_rmse": "val_rmse_svr", "val_r2": "val_r2_svr"}
            ),
            on="experiment",
        )
        .merge(
            xgb_summary[[
                "experiment", "best_n_estimators", "best_max_depth", "best_learning_rate",
                "val_mae", "val_mse", "val_rmse", "val_r2",
            ]].rename(
                columns={
                    "val_mae": "val_mae_xgb",
                    "val_mse": "val_mse_xgb",
                    "val_rmse": "val_rmse_xgb",
                    "val_r2": "val_r2_xgb",
                }
            ),
            on="experiment",
        )
    )
    merged["mae_delta_xgb_minus_lr"] = (merged["val_mae_xgb"] - merged["val_mae_lr"]).round(4)
    merged["mae_delta_xgb_minus_dt"] = (merged["val_mae_xgb"] - merged["val_mae_dt"]).round(4)
    merged["mae_delta_xgb_minus_rf"] = (merged["val_mae_xgb"] - merged["val_mae_rf"]).round(4)
    merged["mae_delta_xgb_minus_svr"] = (merged["val_mae_xgb"] - merged["val_mae_svr"]).round(4)
    merged["rmse_delta_xgb_minus_lr"] = (merged["val_rmse_xgb"] - merged["val_rmse_lr"]).round(4)
    merged["rmse_delta_xgb_minus_dt"] = (merged["val_rmse_xgb"] - merged["val_rmse_dt"]).round(4)
    merged["rmse_delta_xgb_minus_rf"] = (merged["val_rmse_xgb"] - merged["val_rmse_rf"]).round(4)
    merged["rmse_delta_xgb_minus_svr"] = (merged["val_rmse_xgb"] - merged["val_rmse_svr"]).round(4)

    merged.to_csv(save_root / "five_models_comparison.csv", index=False)
    return merged


def run_all_experiments(save_root: Path = OUT_DIR) -> pd.DataFrame:
    """Run all 5 EC-included XGBoost experiments and save 5-model comparison."""
    save_root.mkdir(parents=True, exist_ok=True)
    feature_lists = load_feature_lists()
    records = []
    for ds in DATASETS:
        print(f"Running {ds}_{EC_MODE}...", flush=True)
        rec = tune_and_train_experiment(ds, feature_lists, save_root=save_root)
        print(
            f"  Done {ds}_{EC_MODE}: n={rec['best_n_estimators']} depth={rec['best_max_depth']} "
            f"lr={rec['best_learning_rate']} | val_mae={rec['val_mae']:.4f}, "
            f"val_rmse={rec['val_rmse']:.4f}, val_r2={rec['val_r2']:.4f} "
            f"(tune={rec['tuning_total_seconds']:.1f}s)",
            flush=True,
        )
        records.append(rec)
    summary = pd.DataFrame(records)
    summary.to_csv(save_root / "metrics_summary.csv", index=False)
    build_five_models_comparison(summary, save_root=save_root)
    return summary


if __name__ == "__main__":
    df_sum = run_all_experiments()
    print(df_sum.to_string(index=False))
