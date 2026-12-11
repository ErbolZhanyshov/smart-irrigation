"""Audit tests for Phase 6.1 Linear Regression metrics, variance decomposition, and website alignment."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from app.main import app

ROOT = Path(__file__).resolve().parents[1]
LR_DIR = ROOT / "reports/phase_6/linear_regression"
REG_DIR = ROOT / "data/processed/modeling/regression"
client = TestClient(app)


def test_audit_all_10_lr_metrics_and_alignment():
    summary = pd.read_csv(LR_DIR / "metrics_summary.csv")
    assert len(summary) == 10
    for _, row in summary.iterrows():
        exp = str(row["experiment"])
        ds = str(row["dataset"])
        pred_df = pd.read_csv(LR_DIR / "experiments" / exp / "val_predictions.csv", parse_dates=["ts"])
        val_df = pd.read_csv(REG_DIR / ds / "val.csv", parse_dates=["ts"])
        with open(LR_DIR / "experiments" / exp / "metrics.json") as f:
            m = json.load(f)

        assert len(pred_df) == len(val_df) == m["val_rows"]
        assert not pred_df[["y_true", "y_pred", "residual"]].isna().any().any()
        assert (pred_df["ts"].values == val_df["ts"].values).all()
        assert (pred_df["zone_id"].values == val_df["zone_id"].values).all()
        assert np.allclose(pred_df["y_true"].values, val_df["target_sm_24h_point"].values, atol=1e-12)

        yt = pred_df["y_true"].to_numpy()
        yp = pred_df["y_pred"].to_numpy()
        assert round(float(mean_absolute_error(yt, yp)), 4) == m["val_mae"] == float(row["val_mae"])
        assert round(float(np.sqrt(mean_squared_error(yt, yp))), 4) == m["val_rmse"] == float(row["val_rmse"])
        assert round(float(r2_score(yt, yp)), 4) == m["val_r2"] == float(row["val_r2"])


def test_audit_combined_variance_decomposition_and_zone_5():
    df = pd.read_csv(LR_DIR / "experiments/combined_all_zones_with_ec/val_predictions.csv")
    assert sorted(df["zone_id"].unique().tolist()) == [1, 2, 4, 5]

    y = df["y_true"].to_numpy()
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    ss_between = sum(
        float(len(g) * (np.mean(g["y_true"]) - np.mean(y)) ** 2)
        for _, g in df.groupby("zone_id")
    )
    assert ss_between / ss_tot > 0.75  # ~79.53% between-zone variance

    z5 = pd.read_csv(LR_DIR / "experiments/zone_5_with_ec/val_predictions.csv")
    assert float((z5["y_pred"] > z5["y_true"]).mean()) > 0.90  # 92.76% over-prediction


def test_audit_report_and_website_consistency():
    assert (LR_DIR / "metrics_audit_report.md").exists()
    summary = pd.read_csv(LR_DIR / "metrics_summary.csv")
    for exp in summary["experiment"]:
        r = client.get(f"/api/ml/linear-regression?experiment={exp}")
        assert r.status_code == 200
        d = r.json()
        assert d["selected_experiment"] == exp
        assert len(d["timeseries"]["ts"]) == len(set(d["timeseries"]["ts"]))
