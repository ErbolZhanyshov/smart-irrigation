"""Validation tests for Phase 6.1: Linear Regression baseline."""
from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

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
REG_DATA_DIR = ROOT / "data/processed/modeling/regression"
OUT_DIR = ROOT / "reports/phase_6/linear_regression"


def test_correct_target_and_no_leakage():
    assert TARGET_COL == "target_sm_24h_point"
    fl = load_feature_lists()
    for ds in DATASETS:
        for ec in EC_MODES:
            cols = get_experiment_feature_cols(ds, ec, fl)
            assert TARGET_COL not in cols
            assert "target_sm_24h_mean" not in cols
            assert "ts" not in cols
            assert not [c for c in cols if c.startswith(("target_", "legacy_"))]


def test_training_only_preprocessing_and_chronology():
    """Verify imputer medians & scaler means match X_train ONLY (never X_val)."""
    fl = load_feature_lists()
    for ds in ["zone_1", "combined_all_zones"]:
        exp_name = f"{ds}_with_ec"
        cols = get_experiment_feature_cols(ds, "with_ec", fl)
        train_meta, X_train, _, val_meta, X_val, _ = load_train_val_data(ds, cols)

        # Chronological separation
        assert train_meta["ts"].max() < val_meta["ts"].min()

        pipe = joblib.load(OUT_DIR / "experiments" / exp_name / "pipeline.joblib")
        assert isinstance(pipe.named_steps["regressor"], LinearRegression)

        num_pipe = pipe.named_steps["preprocessor"].named_transformers_["num"]
        imputer = num_pipe.named_steps["imputer"]
        scaler = num_pipe.named_steps["scaler"]

        num_cols = [c for c in cols if c != "zone_id"]
        expected_medians = X_train[num_cols].median().to_numpy(dtype=np.float64)
        np.testing.assert_allclose(imputer.statistics_, expected_medians, rtol=1e-6, atol=1e-6)

        X_train_imp = X_train[num_cols].fillna(X_train[num_cols].median()).to_numpy(dtype=np.float64)
        expected_means = X_train_imp.mean(axis=0)
        np.testing.assert_allclose(scaler.mean_, expected_means, rtol=1e-6, atol=1e-6)

        # Ensure validation mean is NOT equal to scaler mean
        assert not np.allclose(scaler.mean_, X_val[num_cols].fillna(0).mean(axis=0))


@pytest.mark.parametrize("ds", DATASETS)
@pytest.mark.parametrize("ec_mode", EC_MODES)
def test_saved_artifacts_metrics_and_model_reload(ds, ec_mode):
    exp_name = f"{ds}_{ec_mode}"
    exp_dir = OUT_DIR / "experiments" / exp_name
    assert (exp_dir / "metrics.json").exists()
    assert (exp_dir / "coefficients.csv").exists()
    assert (exp_dir / "val_predictions.csv").exists()
    assert (exp_dir / "pipeline.joblib").exists()
    assert (exp_dir / "feature_names.json").exists()

    with open(exp_dir / "metrics.json") as f:
        metrics = json.load(f)
    assert metrics["target"] == TARGET_COL

    pred_df = pd.read_csv(exp_dir / "val_predictions.csv", parse_dates=["ts"])
    assert len(pred_df) == metrics["val_rows"]

    # Verify saved metrics match val_predictions.csv
    recomputed = compute_regression_metrics(pred_df["y_true"].to_numpy(), pred_df["y_pred"].to_numpy())
    assert abs(recomputed["mae"] - metrics["val_mae"]) < 1e-3
    assert abs(recomputed["rmse"] - metrics["val_rmse"]) < 1e-3
    assert abs(recomputed["r2"] - metrics["val_r2"]) < 1e-3

    # Verify reloaded joblib pipeline reproduces exact validation predictions
    fl = load_feature_lists()
    cols = get_experiment_feature_cols(ds, ec_mode, fl)
    val_df = pd.read_csv(REG_DATA_DIR / ds / "val.csv", parse_dates=["ts"])
    pipe = joblib.load(exp_dir / "pipeline.joblib")
    reloaded_preds = pipe.predict(val_df[cols])
    np.testing.assert_allclose(reloaded_preds, pred_df["y_pred"].to_numpy(), rtol=1e-6, atol=1e-6)


def test_summary_table_has_all_10_experiments():
    summary = pd.read_csv(OUT_DIR / "metrics_summary.csv")
    assert len(summary) == 10
    assert set(summary["dataset"]) == set(DATASETS)
    assert set(summary["ec_mode"]) == set(EC_MODES)
