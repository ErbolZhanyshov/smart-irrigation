"""Validation tests for Phase 6.6: CatBoost Regression."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from catboost import CatBoostRegressor

from src.models.linear_regression import (
    DATASETS,
    TARGET_COL,
    get_experiment_feature_cols,
    load_feature_lists,
    load_train_val_data,
)
from src.models.catboost import (
    EC_MODE,
    PARAM_CANDIDATES,
    compute_catboost_metrics,
    prepare_catboost_inputs,
)

ROOT = Path(__file__).resolve().parents[1]
CB_OUT_DIR = ROOT / "reports/phase_6/catboost"
NB_PATH = ROOT / "notebooks/06_6_catboost.ipynb"


def test_catboost_target_ec_inclusion_and_no_leakage():
    assert TARGET_COL == "target_sm_24h_point"
    assert EC_MODE == "with_ec"
    fl = load_feature_lists()
    for ds in DATASETS:
        cols = get_experiment_feature_cols(ds, EC_MODE, fl)
        assert "ec" in cols
        assert TARGET_COL not in cols
        assert "target_sm_24h_mean" not in cols
        assert not [c for c in cols if c.startswith(("target_", "legacy_"))]


def test_catboost_native_categorical_and_missing_values_and_chronology():
    fl = load_feature_lists()
    cols = get_experiment_feature_cols("combined_all_zones", EC_MODE, fl)
    train_meta, X_train, _, val_meta, X_val, _ = load_train_val_data("combined_all_zones", cols)
    assert train_meta["ts"].max() < val_meta["ts"].min()

    X_tr_cb, X_va_cb, cat_feats = prepare_catboost_inputs(X_train, X_val)
    assert cat_feats == ["zone_id"]
    assert X_tr_cb["zone_id"].dtype == object
    assert int(X_va_cb["ec"].isna().sum()) > 0  # Native NaN handling without external imputer

    model = CatBoostRegressor()
    model.load_model(str(CB_OUT_DIR / "experiments/combined_all_zones_with_ec/model.cbm"))
    preds = model.predict(X_va_cb)
    assert len(preds) == len(X_va_cb)
    assert not np.isnan(preds).any()


@pytest.mark.parametrize("ds", DATASETS)
def test_catboost_artifacts_tuning_metrics_and_alignment(ds):
    exp_name = f"{ds}_{EC_MODE}"
    exp_dir = CB_OUT_DIR / "experiments" / exp_name
    for fname in [
        "metrics.json",
        "best_hyperparameters.json",
        "feature_importance.csv",
        "val_predictions.csv",
        "tuning_results.csv",
        "model.cbm",
        "feature_names.json",
    ]:
        assert (exp_dir / fname).exists(), f"Missing {fname} in {exp_name}"

    with open(exp_dir / "metrics.json") as f:
        metrics = json.load(f)
    with open(exp_dir / "best_hyperparameters.json") as f:
        best_cfg = json.load(f)
    assert metrics["target"] == TARGET_COL
    assert metrics["ec_mode"] == "with_ec"
    assert best_cfg["selection_metric"] == "val_mae"
    assert best_cfg["model_class"] == "catboost.CatBoostRegressor"

    tun = pd.read_csv(exp_dir / "tuning_results.csv")
    assert len(tun) == len(PARAM_CANDIDATES)
    top_row = tun.iloc[0]
    assert abs(float(top_row["val_mae"]) - metrics["val_mae"]) < 1e-3

    pred_df = pd.read_csv(exp_dir / "val_predictions.csv", parse_dates=["ts"])
    assert len(pred_df) == metrics["val_rows"]
    assert pred_df[["y_true", "y_pred", "residual"]].isna().sum().sum() == 0
    recomputed = compute_catboost_metrics(pred_df["y_true"].to_numpy(), pred_df["y_pred"].to_numpy())
    assert abs(recomputed["mae"] - metrics["val_mae"]) < 1e-3
    assert abs(recomputed["mse"] - metrics["val_mse"]) < 1e-2
    assert abs(recomputed["rmse"] - metrics["val_rmse"]) < 1e-3
    assert abs(recomputed["r2"] - metrics["val_r2"]) < 1e-3

    imp = pd.read_csv(exp_dir / "feature_importance.csv")
    assert abs(float(imp["importance"].sum()) - 1.0) < 1e-4


def test_catboost_only_five_ec_experiments_and_six_models_comparison():
    summary = pd.read_csv(CB_OUT_DIR / "metrics_summary.csv")
    assert len(summary) == 5
    assert set(summary["ec_mode"]) == {"with_ec"}

    comp_path = CB_OUT_DIR / "six_models_comparison.csv"
    assert comp_path.exists()
    df = pd.read_csv(comp_path)
    assert len(df) == 5
    for col in [
        "val_mae_lr", "val_mae_dt", "val_mae_rf", "val_mae_svr", "val_mae_xgb", "val_mae_cb",
        "val_rmse_lr", "val_rmse_dt", "val_rmse_rf", "val_rmse_svr", "val_rmse_xgb", "val_rmse_cb",
        "val_r2_lr", "val_r2_dt", "val_r2_rf", "val_r2_svr", "val_r2_xgb", "val_r2_cb",
    ]:
        assert col in df.columns


def test_catboost_notebook_executed_without_errors():
    assert NB_PATH.exists()
    with open(NB_PATH, encoding="utf-8") as f:
        nb = json.load(f)
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 8
    for c in code_cells:
        assert c.get("execution_count") is not None
        for out in c.get("outputs", []):
            assert out.get("output_type") != "error"
