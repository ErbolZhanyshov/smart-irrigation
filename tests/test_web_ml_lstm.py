"""Integration & API validation tests for Phase 7 LSTM Web UI."""
from __future__ import annotations

from pathlib import Path
import pandas as pd
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)
LSTM_ROOT = Path(__file__).resolve().parents[1] / "reports/phase_7/lstm"


def test_lstm_page_renders_turkish_ui():
    r = client.get("/ml?page=lstm")
    assert r.status_code == 200
    assert "LSTM" in r.text
    assert "ml-panel-lstm" in r.text
    assert "Yedi Algoritmanın Karşılaştırılması" in r.text


def test_lstm_api_five_ec_experiments_and_metrics():
    r = client.get("/api/ml/lstm")
    assert r.status_code == 200
    d = r.json()

    assert len(d["experiments"]) == 5
    assert all(e["ec_mode"] == "with_ec" for e in d["experiments"])
    assert d["selected_experiment"] == "combined_all_zones_with_ec"

    saved_df = pd.read_csv(LSTM_ROOT / "metrics_summary.csv")
    api_by_id = {e["experiment"]: e for e in d["experiments"]}
    for _, row in saved_df.iterrows():
        exp_id = str(row["experiment"])
        assert exp_id in api_by_id
        assert api_by_id[exp_id]["val_mae"] == float(row["val_mae"])
        assert api_by_id[exp_id]["val_mse"] == float(row["val_mse"])
        assert api_by_id[exp_id]["val_rmse"] == float(row["val_rmse"])
        assert api_by_id[exp_id]["val_r2"] == float(row["val_r2"])


def test_lstm_api_details_loss_curves_residuals_and_sequences():
    r = client.get("/api/ml/lstm?experiment=combined_all_zones_with_ec")
    assert r.status_code == 200
    d = r.json()

    assert len(d["scatter"]["y_true"]) > 0
    assert len(d["scatter"]["y_true"]) == len(d["scatter"]["y_pred"])
    assert len(d["timeseries"]["ts"]) > 0
    assert len(d["training_history"]["epochs"]) > 0
    assert len(d["residuals"]["y_pred"]) == len(d["residuals"]["residual"])
    assert len(d["residuals"]["hist_counts"]) == 24
    assert len(d["tuning_results"]) == 12
    assert d["sequence_summary"]["selected_lookback"] == 24


def test_lstm_api_rejects_invalid_experiment_safely():
    r = client.get("/api/ml/lstm?experiment=../zone_3")
    assert r.status_code == 200
    d = r.json()
    assert d["selected_experiment"] == "combined_all_zones_with_ec"
    assert "/Users/" not in r.text


def test_seven_models_comparison_endpoint_distinguishes_original_and_common():
    r = client.get("/api/ml/comparison")
    assert r.status_code == 200
    d = r.json()
    assert len(d["experiments"]) == 5
    assert len(d["common_experiments"]) == 5
    assert d["combined_with_ec"]["val_mae_lstm"] == 4.9087
    assert d["common_combined_with_ec"]["common_val_rows"] == 4968
    assert d["common_combined_with_ec"]["excluded_val_rows"] == 199
    assert d["common_combined_with_ec"]["val_r2_lstm"] == 0.9155
