"""Integration & API validation tests for Phase 6.6 CatBoost Web UI."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
CB_ROOT = Path(__file__).resolve().parents[1] / "reports/phase_6/catboost"


def test_catboost_page_renders_turkish_ui():
    r = client.get("/ml?page=catboost")
    assert r.status_code == 200
    assert "CatBoost" in r.text
    assert "ml-panel-catboost" in r.text
    assert "Altı Algoritmanın Karşılaştırılması" in r.text


def test_catboost_api_five_ec_experiments_and_metrics():
    r = client.get("/api/ml/catboost")
    assert r.status_code == 200
    d = r.json()

    assert len(d["experiments"]) == 5
    assert all(e["ec_mode"] == "with_ec" for e in d["experiments"])
    assert d["selected_experiment"] == "combined_all_zones_with_ec"

    saved_df = pd.read_csv(CB_ROOT / "metrics_summary.csv")
    api_by_id = {e["experiment"]: e for e in d["experiments"]}
    for _, row in saved_df.iterrows():
        exp_id = str(row["experiment"])
        assert exp_id in api_by_id
        assert api_by_id[exp_id]["val_mae"] == float(row["val_mae"])
        assert api_by_id[exp_id]["val_mse"] == float(row["val_mse"])
        assert api_by_id[exp_id]["val_rmse"] == float(row["val_rmse"])
        assert api_by_id[exp_id]["val_r2"] == float(row["val_r2"])


def test_catboost_api_details_residuals_importance_and_6models():
    r = client.get("/api/ml/catboost?experiment=combined_all_zones_with_ec")
    assert r.status_code == 200
    d = r.json()

    assert len(d["scatter"]["y_true"]) > 0
    assert len(d["scatter"]["y_true"]) == len(d["scatter"]["y_pred"])
    assert len(d["timeseries"]["ts"]) > 0
    assert len(d["residuals"]["y_pred"]) == len(d["residuals"]["residual"])
    assert len(d["residuals"]["hist_counts"]) == 24
    assert len(d["feature_importance"]) > 0
    assert len(d["tuning_results"]) == 24
    assert len(d["six_models_comparison"]) == 5


def test_catboost_api_rejects_invalid_experiment_safely():
    r = client.get("/api/ml/catboost?experiment=../zone_3")
    assert r.status_code == 200
    d = r.json()
    assert d["selected_experiment"] == "combined_all_zones_with_ec"
    assert "/Users/" not in r.text


def test_six_models_comparison_endpoint():
    r = client.get("/api/ml/comparison")
    assert r.status_code == 200
    d = r.json()
    assert len(d["experiments"]) == 5
    c = d["combined_with_ec"]
    assert c["experiment_label"] == "Birleşik Model — EC Dahil"
    assert c["val_mae_cb"] == 3.0466
    assert c["val_rmse_cb"] == 4.9931
    assert c["val_r2_cb"] == 0.9593
