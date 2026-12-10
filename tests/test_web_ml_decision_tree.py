"""Integration & API validation tests for Phase 6.2 Decision Tree Web UI."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
DT_ROOT = Path(__file__).resolve().parents[1] / "reports/phase_6/decision_tree"


def test_decision_tree_page_renders_turkish():
    r = client.get("/ml?page=decision-tree")
    assert r.status_code == 200
    assert "Karar Ağacı Regresyonu" in r.text
    assert "ml-panel-decision-tree" in r.text
    assert "AKILLI" in r.text


def test_decision_tree_api_all_experiments_and_metrics():
    r = client.get("/api/ml/decision-tree")
    assert r.status_code == 200
    d = r.json()

    assert len(d["experiments"]) == 10
    assert d["selected_experiment"] == "combined_all_zones_with_ec"

    saved_df = pd.read_csv(DT_ROOT / "metrics_summary.csv")
    api_by_id = {e["experiment"]: e for e in d["experiments"]}
    for _, row in saved_df.iterrows():
        exp_id = str(row["experiment"])
        assert exp_id in api_by_id
        assert api_by_id[exp_id]["val_mae"] == float(row["val_mae"])
        assert api_by_id[exp_id]["val_rmse"] == float(row["val_rmse"])
        assert api_by_id[exp_id]["val_r2"] == float(row["val_r2"])

    comb_ec = api_by_id["combined_all_zones_with_ec"]
    assert comb_ec["val_mae"] == 3.5451
    assert comb_ec["val_rmse"] == 6.1155
    assert comb_ec["val_r2"] == 0.9389
    assert comb_ec["best_max_depth"] == 5

    comb_no_ec = api_by_id["combined_all_zones_without_ec"]
    assert comb_no_ec["val_mae"] == 3.6661
    assert comb_no_ec["val_rmse"] == 6.2224
    assert comb_no_ec["val_r2"] == 0.9368


def test_decision_tree_api_details_tuning_and_comparison():
    r = client.get("/api/ml/decision-tree?experiment=combined_all_zones_with_ec")
    assert r.status_code == 200
    d = r.json()

    assert len(d["scatter"]["y_true"]) > 0
    assert len(d["scatter"]["y_true"]) == len(d["scatter"]["y_pred"])
    assert len(d["timeseries"]["ts"]) > 0

    assert len(d["feature_importance"]) > 0
    assert d["feature_importance"][0]["feature_name"] == "num__soil_moisture"
    assert abs(d["feature_importance"][0]["importance_pct"] - 94.54) < 0.05

    assert len(d["tuning_results"]) == 45
    assert len(d["tuning_by_depth"]["depths"]) == 5
    assert len(d["lr_vs_dt_comparison"]) == 10


def test_decision_tree_api_rejects_invalid_experiment_safely():
    r = client.get("/api/ml/decision-tree?experiment=../zone_3")
    assert r.status_code == 200
    d = r.json()
    assert d["selected_experiment"] == "combined_all_zones_with_ec"
    assert "/Users/" not in r.text
