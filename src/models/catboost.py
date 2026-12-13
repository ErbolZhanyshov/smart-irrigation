"""Phase 6.6: CatBoost Regression for 24-hour soil moisture prediction.

Strict rules:
  - Uses ONLY catboost.CatBoostRegressor.
  - Runs ONLY the 5 EC-included experiments (zone_1, zone_2, zone_4, zone_5, combined_all_zones).
  - Uses CatBoost's native categorical feature support (`cat_features=['zone_id']` for combined)
    and native missing numerical value handling (`nan_mode='Min'`), without external
    OneHotEncoder, SimpleImputer, or StandardScaler.
  - Tunes hyperparameters strictly on validation data using validation MAE (test.csv is NEVER touched).
  - Target column is strictly `target_sm_24h_point`.
  - Never modifies previous algorithm implementations or artifacts.
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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
XGB_SUMMARY_PATH = ROOT / "reports/phase_6/xgboost/metrics_summary.csv"
OUT_DIR = ROOT / "reports/phase_6/catboost"

EC_MODE = "with_ec"
RANDOM_SEED = 42


def _build_param_candidates() -> List[Dict[str, Any]]:
    """Build a controlled 24-configuration search space for CatBoostRegressor."""
    candidates: List[Dict[str, Any]] = []
    for iters, depth, lr, l2 in itertools.product(
        [300, 600],
        [4, 6],
        [0.03, 0.08],
        [1.0, 5.0],
    ):
        candidates.append({
            "iterations": iters,
            "depth": depth,
            "learning_rate": lr,
            "l2_leaf_reg": l2,
            "loss_function": "RMSE",
        })
    extra = [
        {"iterations": 400, "depth": 8, "learning_rate": 0.05, "l2_leaf_reg": 3.0, "loss_function": "RMSE"},
        {"iterations": 600, "depth": 8, "learning_rate": 0.03, "l2_leaf_reg": 5.0, "loss_function": "RMSE"},
        {"iterations": 400, "depth": 4, "learning_rate": 0.05, "l2_leaf_reg": 3.0, "loss_function": "MAE"},
        {"iterations": 400, "depth": 6, "learning_rate": 0.05, "l2_leaf_reg": 3.0, "loss_function": "MAE"},
        {"iterations": 600, "depth": 6, "learning_rate": 0.03, "l2_leaf_reg": 5.0, "loss_function": "MAE"},
        {"iterations": 600, "depth": 6, "learning_rate": 0.08, "l2_leaf_reg": 1.0, "loss_function": "MAE"},
        {"iterations": 300, "depth": 6, "learning_rate": 0.08, "l2_leaf_reg": 5.0, "loss_function": "MAE"},
        {"iterations": 600, "depth": 8, "learning_rate": 0.05, "l2_leaf_reg": 5.0, "loss_function": "MAE"},
    ]
    candidates.extend(extra)
    return candidates


PARAM_CANDIDATES: List[Dict[str, Any]] = _build_param_candidates()


def compute_catboost_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2 Score."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2}


def prepare_catboost_inputs(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Prepare dataframes for CatBoost: cast categorical zone_id to string, keep numerical NaNs native."""
    X_tr_cb = X_train.copy()
    X_va_cb = X_val.copy()
    cat_features: List[str] = []
    if "zone_id" in X_tr_cb.columns:
        X_tr_cb["zone_id"] = X_tr_cb["zone_id"].fillna(-1).astype(int).astype(str)
        X_va_cb["zone_id"] = X_va_cb["zone_id"].fillna(-1).astype(int).astype(str)
        cat_features = ["zone_id"]
    return X_tr_cb, X_va_cb, cat_features


def tune_and_train_experiment(
    dataset_name: str,
    feature_lists: Dict[str, List[str]],
    save_root: Path = OUT_DIR,
    param_candidates: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Tune CatBoostRegressor on validation MAE and save best artifacts for one EC-included experiment."""
    candidates = param_candidates or PARAM_CANDIDATES
    exp_name = f"{dataset_name}_{EC_MODE}"
    feature_cols = get_experiment_feature_cols(dataset_name, EC_MODE, feature_lists)
    _, X_train, y_train, val_meta, X_val, y_val = load_train_val_data(dataset_name, feature_cols)

    X_tr_cb, X_va_cb, cat_features = prepare_catboost_inputs(X_train, X_val)
    y_train_np = y_train.to_numpy(dtype=np.float64)
    y_val_np = y_val.to_numpy(dtype=np.float64)

    tuning_rows = []
    best_val_mae = float("inf")
    best_params: Dict[str, Any] = {}
    t_tune_start = time.perf_counter()

    for cfg in candidates:
        t0 = time.perf_counter()
        cb = CatBoostRegressor(
            iterations=cfg["iterations"],
            depth=cfg["depth"],
            learning_rate=cfg["learning_rate"],
            l2_leaf_reg=cfg["l2_leaf_reg"],
            loss_function=cfg["loss_function"],
            random_seed=RANDOM_SEED,
            nan_mode="Min",
            verbose=0,
            allow_writing_files=False,
            thread_count=-1,
        )
        cb.fit(X_tr_cb, y_train_np, cat_features=cat_features or None)
        fit_sec = time.perf_counter() - t0

        t1 = time.perf_counter()
        val_pred = cb.predict(X_va_cb)
        pred_sec = time.perf_counter() - t1
        tr_pred = cb.predict(X_tr_cb)

        vm = compute_catboost_metrics(y_val_np, val_pred)
        tm = compute_catboost_metrics(y_train_np, tr_pred)
        tuning_rows.append({
            "iterations": int(cfg["iterations"]),
            "depth": int(cfg["depth"]),
            "learning_rate": float(cfg["learning_rate"]),
            "l2_leaf_reg": float(cfg["l2_leaf_reg"]),
            "loss_function": str(cfg["loss_function"]),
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

    # Fit final CatBoost model with best hyperparameters
    t_best_fit = time.perf_counter()
    best_model = CatBoostRegressor(
        iterations=best_params["iterations"],
        depth=best_params["depth"],
        learning_rate=best_params["learning_rate"],
        l2_leaf_reg=best_params["l2_leaf_reg"],
        loss_function=best_params["loss_function"],
        random_seed=RANDOM_SEED,
        nan_mode="Min",
        verbose=0,
        allow_writing_files=False,
        thread_count=-1,
    )
    best_model.fit(X_tr_cb, y_train_np, cat_features=cat_features or None)
    best_fit_seconds = time.perf_counter() - t_best_fit

    y_train_pred = best_model.predict(X_tr_cb)
    t_best_pred = time.perf_counter()
    y_val_pred = best_model.predict(X_va_cb)
    best_predict_seconds = time.perf_counter() - t_best_pred

    train_metrics = compute_catboost_metrics(y_train_np, y_train_pred)
    val_metrics = compute_catboost_metrics(y_val_np, y_val_pred)

    raw_imp = best_model.get_feature_importance().astype(np.float64)
    imp_sum = float(raw_imp.sum())
    norm_imp = raw_imp / imp_sum if imp_sum > 0 else raw_imp
    imp_df = pd.DataFrame({
        "feature_name": feature_cols,
        "importance": norm_imp,
        "importance_raw": raw_imp,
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
    best_model.save_model(str(exp_dir / "model.cbm"))

    with open(exp_dir / "feature_names.json", "w") as f:
        json.dump(
            {
                "input_features": feature_cols,
                "cat_features": cat_features,
                "nan_mode": "Min",
            },
            f,
            indent=2,
        )

    best_config = {
        "experiment": exp_name,
        "dataset": dataset_name,
        "ec_mode": EC_MODE,
        "target": TARGET_COL,
        "model_class": "catboost.CatBoostRegressor",
        "random_seed": RANDOM_SEED,
        "selection_metric": "val_mae",
        "native_cat_features": cat_features,
        "nan_mode": "Min",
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
        "n_cat_features": int(len(cat_features)),
        "val_ec_missing_pct": val_ec_missing_pct,
        "best_iterations": int(best_params["iterations"]),
        "best_depth": int(best_params["depth"]),
        "best_learning_rate": float(best_params["learning_rate"]),
        "best_l2_leaf_reg": float(best_params["l2_leaf_reg"]),
        "best_loss_function": str(best_params["loss_function"]),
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


def build_six_models_comparison(cb_summary: pd.DataFrame, save_root: Path = OUT_DIR) -> pd.DataFrame:
    """Compare LR, DT, RF, SVR, XGBoost, and CatBoost across the 5 EC-included experiments."""
    lr_ec = pd.read_csv(LR_SUMMARY_PATH)
    lr_ec = lr_ec[lr_ec["ec_mode"] == EC_MODE]
    dt_ec = pd.read_csv(DT_SUMMARY_PATH)
    dt_ec = dt_ec[dt_ec["ec_mode"] == EC_MODE]
    rf_ec = pd.read_csv(RF_SUMMARY_PATH)
    rf_ec = rf_ec[rf_ec["ec_mode"] == EC_MODE]
    svr_ec = pd.read_csv(SVR_SUMMARY_PATH)
    xgb_ec = pd.read_csv(XGB_SUMMARY_PATH)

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
            xgb_ec[["experiment", "val_mae", "val_rmse", "val_r2"]].rename(
                columns={"val_mae": "val_mae_xgb", "val_rmse": "val_rmse_xgb", "val_r2": "val_r2_xgb"}
            ),
            on="experiment",
        )
        .merge(
            cb_summary[[
                "experiment", "best_iterations", "best_depth", "best_learning_rate",
                "best_l2_leaf_reg", "best_loss_function",
                "val_mae", "val_mse", "val_rmse", "val_r2",
            ]].rename(
                columns={
                    "val_mae": "val_mae_cb",
                    "val_mse": "val_mse_cb",
                    "val_rmse": "val_rmse_cb",
                    "val_r2": "val_r2_cb",
                }
            ),
            on="experiment",
        )
    )
    merged["mae_delta_cb_minus_xgb"] = (merged["val_mae_cb"] - merged["val_mae_xgb"]).round(4)
    merged["rmse_delta_cb_minus_xgb"] = (merged["val_rmse_cb"] - merged["val_rmse_xgb"]).round(4)

    merged.to_csv(save_root / "six_models_comparison.csv", index=False)
    return merged


def run_all_experiments(save_root: Path = OUT_DIR) -> pd.DataFrame:
    """Run all 5 EC-included CatBoost experiments and save 6-model comparison."""
    save_root.mkdir(parents=True, exist_ok=True)
    feature_lists = load_feature_lists()
    records = []
    for ds in DATASETS:
        print(f"Running {ds}_{EC_MODE}...", flush=True)
        rec = tune_and_train_experiment(ds, feature_lists, save_root=save_root)
        print(
            f"  Done {ds}_{EC_MODE}: iter={rec['best_iterations']} depth={rec['best_depth']} "
            f"lr={rec['best_learning_rate']} loss={rec['best_loss_function']} | "
            f"val_mae={rec['val_mae']:.4f}, val_rmse={rec['val_rmse']:.4f}, val_r2={rec['val_r2']:.4f} "
            f"(tune={rec['tuning_total_seconds']:.1f}s)",
            flush=True,
        )
        records.append(rec)
    summary = pd.DataFrame(records)
    summary.to_csv(save_root / "metrics_summary.csv", index=False)
    build_six_models_comparison(summary, save_root=save_root)
    return summary


if __name__ == "__main__":
    df_sum = run_all_experiments()
    print(df_sum.to_string(index=False))
