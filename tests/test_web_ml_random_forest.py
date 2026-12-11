"""Integration & API validation tests for Phase 6.3 Random Forest Web UI."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
RF_ROOT = Path(__file__).resolve().parents[1] / "reports/phase_6/random_forest"


def test_random_forest_page_renders_turkish():
    r = client.get("/ml?page=random-forest")
    assert r.status_code == 200
    assert "Rastgele Orman Regresyonu" in r.text
    assert "ml-panel-random-forest" in r.text
    assert "AKILLI" in r.text


def test_random_forest_api_all_experiments_and_metrics():
    r = client.get("/api/ml/random-forest")
    assert r.status_code == 200
    d = r.json()

    assert len(d["experiments"]) == 10
    assert d["selected_experiment"] == "combined_all_zones_with_ec"

    saved_df = pd.read_csv(RF_ROOT / "metrics_summary.csv")
    api_by_id = {e["experiment"]: e for e in d["experiments"]}
    for _, row in saved_df.iterrows():
        exp_id = str(row["experiment"])
        assert exp_id in api_by_id
        assert api_by_id[exp_id]["val_mae"] == float(row["val_mae"])
        assert api_by_id[exp_id]["val_rmse"] == float(row["val_rmse"])
        assert api_by_id[exp_id]["val_r2"] == float(row["val_r2"])


def test_random_forest_api_details_tuning_and_3models():
    r = client.get("/api/ml/random-forest?experiment=combined_all_zones_with_ec")
    assert r.status_code == 200
    d = r.json()

    assert len(d["scatter"]["y_true"]) > 0
    assert len(d["scatter"]["y_true"]) == len(d["scatter"]["y_pred"])
    assert len(d["timeseries"]["ts"]) > 0

    assert len(d["feature_importance"]) > 0
    assert d["feature_importance"][0]["feature_name"] == "num__soil_moisture"

    assert len(d["tuning_results"]) == 48
    assert len(d["tuning_by_depth"]["depths"]) == 3
    assert len(d["three_models_comparison"]) == 10


def test_random_forest_api_rejects_invalid_experiment_safely():
    r = client.get("/api/ml/random-forest?experiment=../zone_3")
    assert r.status_code == 200
    d = r.json()
    assert d["selected_experiment"] == "combined_all_zones_with_ec"
    assert "/Users/" not in r.text


def test_comparison_page_and_turkish_display_labels():
    r_page = client.get("/ml?page=comparison")
    assert r_page.status_code == 200
    assert "Üç Algoritmanın Karşılaştırılması" in r_page.text

    r_api = client.get("/api/ml/comparison")
    assert r_api.status_code == 200
    d = r_api.json()
    assert len(d["experiments"]) == 10
    assert d["combined_with_ec"]["experiment_label"] == "Birleşik Model — EC Dahil"
    assert d["combined_without_ec"]["experiment_label"] == "Birleşik Model — EC Hariç"

    # Verify LR coefficients and DT/RF feature importance strip num__/cat__ in display_label
    lr = client.get("/api/ml/linear-regression?experiment=combined_all_zones_with_ec").json()
    assert lr["selected_summary"]["experiment_label"] == "Birleşik Model — EC Dahil"
    assert len(lr["timeseries"]["ts"]) == len(set(lr["timeseries"]["ts"]))  # no zig-zag duplicate timestamps
    for c in lr["coefficients"]:
        assert not c["display_label"].startswith(("num__", "cat__"))

    dt = client.get("/api/ml/decision-tree?experiment=zone_5_without_ec").json()
    assert dt["selected_summary"]["experiment_label"] == "Bölge 5 — EC Hariç"
    for f in dt["feature_importance"]:
        assert not f["display_label"].startswith(("num__", "cat__"))
