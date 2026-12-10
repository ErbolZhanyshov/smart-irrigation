"""Validation tests for Phase 6.3: Random Forest Regressor."""
from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

from src.models.linear_regression import (
    DATASETS,
    EC_MODES,
    TARGET_COL,
    compute_regression_metrics,
    get_experiment_feature_cols,
    load_feature_lists,
    load_train_val_data,
)

ROOT = Path(__file__).resolve().parents[1]
RF_OUT_DIR = ROOT / "reports/phase_6/random_forest"


def test_rf_target_and_no_leakage():
    assert TARGET_COL == "target_sm_24h_point"
    fl = load_feature_lists()
    for ds in DATASETS:
        for ec in EC_MODES:
            cols = get_experiment_feature_cols(ds, ec, fl)
            assert TARGET_COL not in cols
            assert "target_sm_24h_mean" not in cols
            assert not [c for c in cols if c.startswith(("target_", "legacy_"))]


def test_rf_training_only_imputation_no_scaler_and_chronology():
    fl = load_feature_lists()
    for ds in ["zone_1", "combined_all_zones"]:
        exp_name = f"{ds}_with_ec"
        cols = get_experiment_feature_cols(ds, "with_ec", fl)
        train_meta, X_train, _, val_meta, _, _ = load_train_val_data(ds, cols)
        assert train_meta["ts"].max() < val_meta["ts"].min()

        pipe = joblib.load(RF_OUT_DIR / "experiments" / exp_name / "pipeline.joblib")
        assert isinstance(pipe.named_steps["regressor"], RandomForestRegressor)

        num_trans = pipe.named_steps["preprocessor"].named_transformers_["num"]
        assert isinstance(num_trans, SimpleImputer)  # No StandardScaler for Random Forest

        num_cols = [c for c in cols if c != "zone_id"]
        expected_medians = X_train[num_cols].median().to_numpy(dtype=np.float64)
        np.testing.assert_allclose(num_trans.statistics_, expected_medians, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("ds", DATASETS)
@pytest.mark.parametrize("ec_mode", EC_MODES)
def test_rf_artifacts_tuning_metrics_and_reload(ds, ec_mode):
    exp_name = f"{ds}_{ec_mode}"
    exp_dir = RF_OUT_DIR / "experiments" / exp_name
    for fname in [
        "metrics.json",
        "best_hyperparameters.json",
        "feature_importance.csv",
        "val_predictions.csv",
        "tuning_results.csv",
        "pipeline.joblib",
        "feature_names.json",
    ]:
        assert (exp_dir / fname).exists(), f"Missing {fname} in {exp_name}"

    with open(exp_dir / "metrics.json") as f:
        metrics = json.load(f)
    with open(exp_dir / "best_hyperparameters.json") as f:
        best_cfg = json.load(f)
    assert metrics["target"] == TARGET_COL
    assert best_cfg["selection_metric"] == "val_rmse"

    tun = pd.read_csv(exp_dir / "tuning_results.csv")
    assert len(tun) == 48
    top_row = tun.iloc[0]
    assert abs(float(top_row["val_rmse"]) - metrics["val_rmse"]) < 1e-3

    pred_df = pd.read_csv(exp_dir / "val_predictions.csv", parse_dates=["ts"])
    assert len(pred_df) == metrics["val_rows"]
    recomputed = compute_regression_metrics(pred_df["y_true"].to_numpy(), pred_df["y_pred"].to_numpy())
    assert abs(recomputed["mae"] - metrics["val_mae"]) < 1e-3
    assert abs(recomputed["rmse"] - metrics["val_rmse"]) < 1e-3
    assert abs(recomputed["r2"] - metrics["val_r2"]) < 1e-3

    imp = pd.read_csv(exp_dir / "feature_importance.csv")
    assert abs(float(imp["importance"].sum()) - 1.0) < 1e-5


def test_rf_three_models_comparison_exists():
    comp_path = RF_OUT_DIR / "three_models_comparison.csv"
    assert comp_path.exists()
    df = pd.read_csv(comp_path)
    assert len(df) == 10
    for col in ["val_mae_lr", "val_mae_dt", "val_mae_rf", "val_rmse_lr", "val_rmse_dt", "val_rmse_rf", "val_r2_lr", "val_r2_dt", "val_r2_rf"]:
        assert col in df.columns
