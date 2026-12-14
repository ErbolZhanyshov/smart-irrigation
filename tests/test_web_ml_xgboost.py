"""Integration & API validation tests for Phase 6.5 XGBoost Web UI."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
XGB_ROOT = Path(__file__).resolve().parents[1] / "reports/phase_6/xgboost"


def test_xgboost_page_renders_turkish_ui():
    r = client.get("/ml?page=xgboost")
    assert r.status_code == 200
    assert "XGBoost" in r.text
    assert "ml-panel-xgboost" in r.text
    assert "Yedi Algoritmanın Karşılaştırılması" in r.text


def test_xgboost_api_five_ec_experiments_and_metrics():
    r = client.get("/api/ml/xgboost")
    assert r.status_code == 200
    d = r.json()

    assert len(d["experiments"]) == 5
    assert all(e["ec_mode"] == "with_ec" for e in d["experiments"])
    assert d["selected_experiment"] == "combined_all_zones_with_ec"

    saved_df = pd.read_csv(XGB_ROOT / "metrics_summary.csv")
    api_by_id = {e["experiment"]: e for e in d["experiments"]}
    for _, row in saved_df.iterrows():
        exp_id = str(row["experiment"])
        assert exp_id in api_by_id
        assert api_by_id[exp_id]["val_mae"] == float(row["val_mae"])
        assert api_by_id[exp_id]["val_mse"] == float(row["val_mse"])
        assert api_by_id[exp_id]["val_rmse"] == float(row["val_rmse"])
        assert api_by_id[exp_id]["val_r2"] == float(row["val_r2"])


def test_xgboost_api_details_residuals_importance_and_5models():
    r = client.get("/api/ml/xgboost?experiment=combined_all_zones_with_ec")
    assert r.status_code == 200
    d = r.json()

    assert len(d["scatter"]["y_true"]) > 0
    assert len(d["scatter"]["y_true"]) == len(d["scatter"]["y_pred"])
    assert len(d["timeseries"]["ts"]) > 0
    assert len(d["residuals"]["y_pred"]) == len(d["residuals"]["residual"])
    assert len(d["residuals"]["hist_counts"]) == 24
    assert len(d["feature_importance"]) > 0
    assert len(d["tuning_results"]) == 36
    assert len(d["five_models_comparison"]) == 5


def test_xgboost_api_rejects_invalid_experiment_safely():
    r = client.get("/api/ml/xgboost?experiment=../zone_3")
    assert r.status_code == 200
    d = r.json()
    assert d["selected_experiment"] == "combined_all_zones_with_ec"
    assert "/Users/" not in r.text


def test_five_models_comparison_endpoint():
    r = client.get("/api/ml/comparison")
    assert r.status_code == 200
    d = r.json()
    assert len(d["experiments"]) == 5
    c = d["combined_with_ec"]
    assert c["experiment_label"] == "Birleşik Model — EC Dahil"
    assert c["val_mae_xgb"] == 3.1938
    assert c["val_rmse_xgb"] == 4.9586
    assert c["val_r2_xgb"] == 0.9599
