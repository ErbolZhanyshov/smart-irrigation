"""Integration & API validation tests for Phase 6.1 Linear Regression Web UI & Prediction."""
from __future__ import annotations

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

VALID_BASE_INPUTS = {
    "soil_moisture": 35.0,
    "soil_temperature_0-7cm": 22.5,
    "soil_temperature_7-18cm": 20.1,
    "ph": 6.4,
    "ec": 220.0,
    "weather_temp": 24.0,
    "weather_humidity": 55.0,
    "weather_rain": 0.0,
    "weather_pressure": 1013.0,
    "weather_wind_speed": 3.2,
    "weather_radiation": 420.0,
    "irrigation_duration_minutes": 0.0,
}


def test_ml_pages_render():
    for page in ["overview", "linear-regression", "predict"]:
        r = client.get(f"/ml?page={page}")
        assert r.status_code == 200
        assert "Machine Learning" in r.text
        assert "AKILLI" in r.text


def test_ml_overview_and_dashboard_apis():
    ov = client.get("/api/ml/overview")
    assert ov.status_code == 200
    d_ov = ov.json()
    assert d_ov["experiments_count"] == 10
    assert d_ov["prediction_target"]["primary"] == "target_sm_24h_point"

    lr = client.get("/api/ml/linear-regression")
    assert lr.status_code == 200
    d_lr = lr.json()
    assert len(d_lr["experiments"]) == 10
    comb = next(e for e in d_lr["experiments"] if e["experiment"] == "combined_all_zones_with_ec")
    assert comb["val_r2"] == 0.8965

    sch = client.get("/api/ml/linear-regression/schema")
    assert sch.status_code == 200
    d_sch = sch.json()
    assert len(d_sch["available_experiments"]) == 10
    assert len(d_sch["instantaneous_fields"]) == 12
    assert len(d_sch["historical_fields"]) == 22


def test_predict_api_success_single_zone_and_combined():
    # Zone 1 without EC
    r1 = client.post(
        "/api/ml/linear-regression/predict",
        json={
            "dataset": "zone_1",
            "ec_mode": "without_ec",
            "history_mode": "current_only",
            "timestamp": "2025-07-15T14:00",
            "inputs": {k: v for k, v in VALID_BASE_INPUTS.items() if k != "ec"},
        },
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["experiment"] == "zone_1_without_ec"
    assert d1["zone_id"] == 1
    assert d1["prediction_timestamp"] == "2025-07-15 14:00"
    assert d1["target_timestamp_24h"] == "2025-07-16 14:00"
    assert isinstance(d1["predicted_soil_moisture_raw"], float)
    assert d1["imputed_historical_count"] == 22

    # Combined all zones with EC (full_history partial)
    hist_inputs = dict(VALID_BASE_INPUTS)
    hist_inputs["sm_lag_1h"] = 34.0
    hist_inputs["sm_lag_24h"] = 33.5
    r2 = client.post(
        "/api/ml/linear-regression/predict",
        json={
            "dataset": "combined_all_zones",
            "ec_mode": "with_ec",
            "history_mode": "full_history",
            "timestamp": "2025-07-15T14:00",
            "zone_id": 4,
            "inputs": hist_inputs,
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["experiment"] == "combined_all_zones_with_ec"
    assert d2["zone_id"] == 4
    assert d2["provided_historical_count"] == 2
    assert d2["imputed_historical_count"] == 20


def test_predict_api_rejects_invalid_and_missing_inputs():
    # 1. Disallowed dataset (Zone 3 / path traversal)
    for bad_ds in ["zone_3", "../zone_1", "unknown"]:
        r = client.post(
            "/api/ml/linear-regression/predict",
            json={
                "dataset": bad_ds,
                "ec_mode": "without_ec",
                "history_mode": "current_only",
                "timestamp": "2025-07-15T14:00",
                "inputs": VALID_BASE_INPUTS,
            },
        )
        assert r.status_code == 400
        assert "/Users/" not in r.text

    # 2. Missing required EC when with_ec selected
    r_no_ec = client.post(
        "/api/ml/linear-regression/predict",
        json={
            "dataset": "zone_1",
            "ec_mode": "with_ec",
            "history_mode": "current_only",
            "timestamp": "2025-07-15T14:00",
            "inputs": {k: v for k, v in VALID_BASE_INPUTS.items() if k != "ec"},
        },
    )
    assert r_no_ec.status_code == 400

    # 3. Out-of-range soil_moisture
    bad_sm = dict(VALID_BASE_INPUTS)
    bad_sm["soil_moisture"] = 150.0
    r_range = client.post(
        "/api/ml/linear-regression/predict",
        json={
            "dataset": "zone_1",
            "ec_mode": "with_ec",
            "history_mode": "current_only",
            "timestamp": "2025-07-15T14:00",
            "inputs": bad_sm,
        },
    )
    assert r_range.status_code == 400

    # 4. Missing zone_id for combined_all_zones
    r_no_zone = client.post(
        "/api/ml/linear-regression/predict",
        json={
            "dataset": "combined_all_zones",
            "ec_mode": "without_ec",
            "history_mode": "current_only",
            "timestamp": "2025-07-15T14:00",
            "inputs": VALID_BASE_INPUTS,
        },
    )
    assert r_no_zone.status_code == 400
