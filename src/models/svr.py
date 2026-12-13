"""Phase 6.4: Support Vector Regression (SVR) for 24-hour soil moisture prediction.

Strict rules:
  - Uses ONLY sklearn.svm.SVR.
  - Runs ONLY the 5 EC-included experiments (zone_1, zone_2, zone_4, zone_5, combined_all_zones).
  - Fits all preprocessing (median imputer, StandardScaler, OneHotEncoder) on training data ONLY.
  - Tunes hyperparameters strictly on validation data using validation MAE (test.csv is NEVER touched).
  - Target column is strictly `target_sm_24h_point`.
  - Never modifies Linear Regression, Decision Tree, Random Forest, or Phase 5 artifacts.
"""
from __future__ import annotations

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
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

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
OUT_DIR = ROOT / "reports/phase_6/svr"

EC_MODE = "with_ec"

# Controlled 12-configuration search grid (justified by O(n^2..n^3) SVR runtime on 26,742 rows)
PARAM_CANDIDATES: List[Dict[str, Any]] = [
    {"kernel": "linear", "C": 0.1, "epsilon": 0.1, "gamma": "scale"},
    {"kernel": "linear", "C": 0.1, "epsilon": 0.5, "gamma": "scale"},
    {"kernel": "linear", "C": 1.0, "epsilon": 0.1, "gamma": "scale"},
    {"kernel": "linear", "C": 1.0, "epsilon": 0.5, "gamma": "scale"},
    {"kernel": "rbf", "C": 1.0, "epsilon": 0.1, "gamma": "scale"},
    {"kernel": "rbf", "C": 1.0, "epsilon": 0.5, "gamma": "scale"},
    {"kernel": "rbf", "C": 10.0, "epsilon": 0.1, "gamma": "scale"},
    {"kernel": "rbf", "C": 10.0, "epsilon": 0.1, "gamma": 0.01},
    {"kernel": "rbf", "C": 10.0, "epsilon": 0.1, "gamma": 0.001},
    {"kernel": "rbf", "C": 10.0, "epsilon": 0.5, "gamma": 0.001},
    {"kernel": "rbf", "C": 50.0, "epsilon": 0.1, "gamma": 0.001},
    {"kernel": "rbf", "C": 50.0, "epsilon": 0.5, "gamma": 0.005},
]


def compute_svr_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2 Score."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2}


def build_svr_preprocessor(feature_cols: List[str]) -> ColumnTransformer:
    """Create training-only median imputer + StandardScaler and OneHotEncoder preprocessor."""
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
        ),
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


def build_svr_pipeline(feature_cols: List[str], **svr_params: Any) -> Pipeline:
    """Build a self-contained preprocessing + SVR pipeline."""
    return Pipeline([
        ("preprocessor", build_svr_preprocessor(feature_cols)),
        ("regressor", SVR(cache_size=500, **svr_params)),
    ])


def tune_and_train_experiment(
    dataset_name: str,
    feature_lists: Dict[str, List[str]],
    save_root: Path = OUT_DIR,
    param_candidates: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Tune SVR on validation MAE and save best artifacts for one EC-included experiment."""
    candidates = param_candidates or PARAM_CANDIDATES
    exp_name = f"{dataset_name}_{EC_MODE}"
    feature_cols = get_experiment_feature_cols(dataset_name, EC_MODE, feature_lists)
    _, X_train, y_train, val_meta, X_val, y_val = load_train_val_data(dataset_name, feature_cols)

    # Fit preprocessor ONCE on training data only
    preprocessor = build_svr_preprocessor(feature_cols)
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
        svr = SVR(
            kernel=cfg["kernel"],
            C=cfg["C"],
            epsilon=cfg["epsilon"],
            gamma=cfg["gamma"],
            cache_size=500,
        )
        svr.fit(X_train_t, y_train_np)
        val_pred = svr.predict(X_val_t)
        tr_pred = svr.predict(X_train_t)
        runtime_sec = time.perf_counter() - t0

        vm = compute_svr_metrics(y_val_np, val_pred)
        tm = compute_svr_metrics(y_train_np, tr_pred)
        tuning_rows.append({
            "kernel": cfg["kernel"],
            "C": cfg["C"],
            "epsilon": cfg["epsilon"],
            "gamma": str(cfg["gamma"]),
            "n_support_vectors": int(len(svr.support_)),
            "runtime_seconds": round(runtime_sec, 3),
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
    t_best = time.perf_counter()
    best_pipeline = build_svr_pipeline(feature_cols, **best_params)
    best_pipeline.fit(X_train, y_train_np)
    best_fit_seconds = time.perf_counter() - t_best

    y_train_pred = best_pipeline.predict(X_train)
    y_val_pred = best_pipeline.predict(X_val)
    train_metrics = compute_svr_metrics(y_train_np, y_train_pred)
    val_metrics = compute_svr_metrics(y_val_np, y_val_pred)

    fitted_prep: ColumnTransformer = best_pipeline.named_steps["preprocessor"]
    fitted_svr: SVR = best_pipeline.named_steps["regressor"]
    transformed_names = [str(n) for n in fitted_prep.get_feature_names_out()]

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

    val_pred_df.to_csv(exp_dir / "val_predictions.csv", index=False)
    pd.DataFrame(tuning_rows).sort_values("val_mae").to_csv(exp_dir / "tuning_results.csv", index=False)
    joblib.dump(best_pipeline, exp_dir / "pipeline.joblib")

    # Save linear weights only when the selected SVR kernel is linear
    if best_params["kernel"] == "linear" and hasattr(fitted_svr, "coef_"):
        coefs = fitted_svr.coef_.ravel().astype(np.float64)
        coef_df = pd.DataFrame({
            "feature_name": transformed_names,
            "coefficient": coefs,
            "abs_coefficient": np.abs(coefs),
        }).sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
        coef_df.to_csv(exp_dir / "linear_coefficients.csv", index=False)

    with open(exp_dir / "feature_names.json", "w") as f:
        json.dump(
            {"input_features": feature_cols, "transformed_features": transformed_names},
            f,
            indent=2,
        )

    n_sv = int(len(fitted_svr.support_))
    sv_ratio = round(100.0 * n_sv / len(X_train), 2)

    best_config = {
        "experiment": exp_name,
        "dataset": dataset_name,
        "ec_mode": EC_MODE,
        "target": TARGET_COL,
        "model_class": "sklearn.svm.SVR",
        "selection_metric": "val_mae",
        "best_hyperparameters": best_params,
        "n_support_vectors": n_sv,
        "support_vector_ratio_pct": sv_ratio,
        "best_fit_seconds": round(best_fit_seconds, 3),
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
        "best_kernel": str(best_params["kernel"]),
        "best_C": float(best_params["C"]),
        "best_epsilon": float(best_params["epsilon"]),
        "best_gamma": str(best_params["gamma"]),
        "n_support_vectors": n_sv,
        "support_vector_ratio_pct": sv_ratio,
        "best_fit_seconds": round(best_fit_seconds, 3),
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


def build_four_models_comparison(svr_summary: pd.DataFrame, save_root: Path = OUT_DIR) -> pd.DataFrame:
    """Compare LR, DT, RF, and SVR validation metrics across the 5 EC-included experiments."""
    lr_summary = pd.read_csv(LR_SUMMARY_PATH)
    dt_summary = pd.read_csv(DT_SUMMARY_PATH)
    rf_summary = pd.read_csv(RF_SUMMARY_PATH)

    lr_ec = lr_summary[lr_summary["ec_mode"] == EC_MODE]
    dt_ec = dt_summary[dt_summary["ec_mode"] == EC_MODE]
    rf_ec = rf_summary[rf_summary["ec_mode"] == EC_MODE]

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
            svr_summary[[
                "experiment", "best_kernel", "best_C", "best_epsilon", "best_gamma",
                "val_mae", "val_mse", "val_rmse", "val_r2",
            ]].rename(
                columns={
                    "val_mae": "val_mae_svr",
                    "val_mse": "val_mse_svr",
                    "val_rmse": "val_rmse_svr",
                    "val_r2": "val_r2_svr",
                }
            ),
            on="experiment",
        )
    )
    merged["mae_delta_svr_minus_lr"] = (merged["val_mae_svr"] - merged["val_mae_lr"]).round(4)
    merged["mae_delta_svr_minus_dt"] = (merged["val_mae_svr"] - merged["val_mae_dt"]).round(4)
    merged["mae_delta_svr_minus_rf"] = (merged["val_mae_svr"] - merged["val_mae_rf"]).round(4)
    merged["rmse_delta_svr_minus_lr"] = (merged["val_rmse_svr"] - merged["val_rmse_lr"]).round(4)
    merged["rmse_delta_svr_minus_dt"] = (merged["val_rmse_svr"] - merged["val_rmse_dt"]).round(4)
    merged["rmse_delta_svr_minus_rf"] = (merged["val_rmse_svr"] - merged["val_rmse_rf"]).round(4)

    merged.to_csv(save_root / "four_models_comparison.csv", index=False)
    return merged


def run_all_experiments(save_root: Path = OUT_DIR) -> pd.DataFrame:
    """Run all 5 EC-included SVR experiments and save 4-model comparison."""
    save_root.mkdir(parents=True, exist_ok=True)
    feature_lists = load_feature_lists()
    records = []
    for ds in DATASETS:
        print(f"Running {ds}_{EC_MODE}...", flush=True)
        rec = tune_and_train_experiment(ds, feature_lists, save_root=save_root)
        print(
            f"  Done {ds}_{EC_MODE}: kernel={rec['best_kernel']} C={rec['best_C']} "
            f"eps={rec['best_epsilon']} gamma={rec['best_gamma']} | "
            f"val_mae={rec['val_mae']:.4f}, val_rmse={rec['val_rmse']:.4f}, val_r2={rec['val_r2']:.4f} "
            f"({rec['tuning_total_seconds']:.1f}s)",
            flush=True,
        )
        records.append(rec)
    summary = pd.DataFrame(records)
    summary.to_csv(save_root / "metrics_summary.csv", index=False)
    build_four_models_comparison(summary, save_root=save_root)
    return summary


if __name__ == "__main__":
    df_sum = run_all_experiments()
    print(df_sum.to_string(index=False))
