"""Validation tests for Phase 7: LSTM Deep Learning Regression."""
from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from src.data.lstm_sequence import build_sequences_from_arrays
from src.models.linear_regression import (
    DATASETS,
    TARGET_COL,
    get_experiment_feature_cols,
    load_feature_lists,
    load_train_val_data,
)
from src.models.lstm import EC_MODE, LSTMRegressor, compute_lstm_metrics

ROOT = Path(__file__).resolve().parents[1]
LSTM_OUT_DIR = ROOT / "reports/phase_7/lstm"
NB_PATH = ROOT / "notebooks/07_1_lstm.ipynb"


def test_sequence_gap_rejection_and_zone_boundary():
    ts = pd.to_datetime([
        "2025-07-01 00:00", "2025-07-01 00:10", "2025-07-01 00:20", "2025-07-01 00:30",
        "2025-07-01 02:00",  # 90-min gap (>30m)
        "2025-07-01 02:10", "2025-07-01 02:20",
        "2025-07-01 02:30",  # zone 2 starts immediately
    ])
    meta = pd.DataFrame({"ts": ts, "zone_id": [1, 1, 1, 1, 1, 1, 1, 2]})
    X = np.arange(len(meta) * 2, dtype=np.float32).reshape(len(meta), 2)
    y = np.arange(len(meta), dtype=np.float64)

    X_seq, y_seq, out_meta, stats = build_sequences_from_arrays(meta, X, y, lookback=3)
    # Only two valid windows in zone 1: [0,1,2] and [1,2,3], plus [4,5,6] (02:00,02:10,02:20).
    # Zone 2 has only 1 row (< lookback=3), and never crosses zone 1.
    assert len(X_seq) == 3
    assert (out_meta["zone_id"] == 1).all()
    assert stats["rejected_gap_sequences"] == 2
    assert list(y_seq) == [2.0, 3.0, 6.0]


def test_lstm_target_ec_inclusion_and_no_leakage():
    assert TARGET_COL == "target_sm_24h_point"
    assert EC_MODE == "with_ec"
    fl = load_feature_lists()
    for ds in DATASETS:
        cols = get_experiment_feature_cols(ds, EC_MODE, fl)
        assert "ec" in cols
        assert TARGET_COL not in cols
        assert "target_sm_24h_mean" not in cols
        assert not [c for c in cols if c.startswith(("target_", "legacy_"))]


def test_lstm_training_only_scaling_and_reproduction():
    fl = load_feature_lists()
    cols = get_experiment_feature_cols("zone_1", EC_MODE, fl)
    train_meta, X_train, _, val_meta, X_val, y_val = load_train_val_data("zone_1", cols)
    assert train_meta["ts"].max() < val_meta["ts"].min()

    exp_dir = LSTM_OUT_DIR / "experiments/zone_1_with_ec"
    prep_bundle = joblib.load(exp_dir / "preprocessor.joblib")
    feat_prep = prep_bundle["feature_preprocessor"]
    target_scaler = prep_bundle["target_scaler"]
    assert isinstance(target_scaler, StandardScaler)

    num_pipe = feat_prep.named_transformers_["num"]
    imp = num_pipe.named_steps["imputer"]
    sc = num_pipe.named_steps["scaler"]
    expected_medians = X_train[cols].median().to_numpy(dtype=np.float64)
    np.testing.assert_allclose(imp.statistics_, expected_medians, rtol=1e-6, atol=1e-6)
    X_num_imp = imp.transform(X_train[cols])
    np.testing.assert_allclose(sc.mean_, np.mean(X_num_imp, axis=0), rtol=1e-6, atol=1e-6)

    ckpt = torch.load(exp_dir / "model.pt", map_location="cpu", weights_only=True)
    model = LSTMRegressor(ckpt["input_size"], ckpt["hidden_size"], ckpt["num_layers"], ckpt["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    X_va_t = feat_prep.transform(X_val)
    X_va_seq, y_va_seq, _, _ = build_sequences_from_arrays(val_meta, X_va_t, y_val.to_numpy(), lookback=ckpt["lookback"])
    with torch.no_grad():
        pred_sc = model(torch.from_numpy(X_va_seq)).numpy()
    pred_orig = target_scaler.inverse_transform(pred_sc.reshape(-1, 1)).ravel()
    saved_pred = pd.read_csv(exp_dir / "val_predictions.csv")["y_pred"].to_numpy()
    np.testing.assert_allclose(pred_orig, saved_pred, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("ds", DATASETS)
def test_lstm_artifacts_tuning_metrics_and_alignment(ds):
    exp_name = f"{ds}_{EC_MODE}"
    exp_dir = LSTM_OUT_DIR / "experiments" / exp_name
    for fname in [
        "metrics.json",
        "best_hyperparameters.json",
        "training_history.csv",
        "sequence_summary.json",
        "val_predictions.csv",
        "tuning_results.csv",
        "model.pt",
        "preprocessor.joblib",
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

    tun = pd.read_csv(exp_dir / "tuning_results.csv")
    assert len(tun) == 12
    assert abs(float(tun.iloc[0]["val_mae"]) - metrics["val_mae"]) < 1e-3

    pred_df = pd.read_csv(exp_dir / "val_predictions.csv", parse_dates=["ts"])
    assert len(pred_df) == metrics["val_sequences"]
    assert pred_df[["y_true", "y_pred", "residual"]].isna().sum().sum() == 0
    recomputed = compute_lstm_metrics(pred_df["y_true"].to_numpy(), pred_df["y_pred"].to_numpy())
    assert abs(recomputed["mae"] - metrics["val_mae"]) < 1e-3
    assert abs(recomputed["mse"] - metrics["val_mse"]) < 1e-2
    assert abs(recomputed["rmse"] - metrics["val_rmse"]) < 1e-3
    assert abs(recomputed["r2"] - metrics["val_r2"]) < 1e-3


def test_lstm_seven_models_original_and_common_comparisons():
    orig = pd.read_csv(LSTM_OUT_DIR / "seven_models_comparison.csv")
    comm = pd.read_csv(LSTM_OUT_DIR / "seven_models_common_samples_comparison.csv")
    assert len(orig) == 5
    assert len(comm) == 5
    assert (comm["common_val_rows"] <= comm["original_val_rows"]).all()
    assert (comm["excluded_val_rows"] == comm["original_val_rows"] - comm["common_val_rows"]).all()
    for k in ["lr", "dt", "rf", "svr", "xgb", "cb", "lstm"]:
        assert f"val_mae_{k}" in comm.columns
        assert f"val_rmse_{k}" in comm.columns
        assert f"val_r2_{k}" in comm.columns


def test_lstm_notebook_executed_without_errors():
    assert NB_PATH.exists()
    with open(NB_PATH, encoding="utf-8") as f:
        nb = json.load(f)
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 8
    for c in code_cells:
        assert c.get("execution_count") is not None
        for out in c.get("outputs", []):
            assert out.get("output_type") != "error"
