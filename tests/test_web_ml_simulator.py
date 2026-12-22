"""Tests for Akıllı Sulama Simülatörü (Phase 7+ interactive manual prediction)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)

BASE_INPUTS = {
    "soil_moisture": 55.0,
    "soil_temperature_0-7cm": 28.0,
    "soil_temperature_7-18cm": 28.5,
    "ph": 6.1,
    "ec": 230.0,
    "weather_temp": 26.0,
    "weather_humidity": 55.0,
    "weather_rain": 0.0,
    "weather_pressure": 1010.0,
    "weather_wind_speed": 11.5,
    "weather_radiation": 220.0,
    "irrigation_duration_minutes": 0.0,
}


def test_simulator_page_renders_turkish_ui():
    r = client.get("/ml?page=predict")
    assert r.status_code == 200
    assert "Akıllı Sulama Simülatörü" in r.text
    assert "Normal Koşullar" in r.text
    assert "Kuraklık Senaryosu" in r.text
    assert "Yağışlı Koşullar" in r.text
    assert "Sulama Durumu Değerlendirmesi" in r.text
    assert "What-if Senaryo Karşılaştırma Simülatörü" in r.text
    assert "Model Şeffaflığı" in r.text


def test_simulator_schema_contains_presets_and_lstm_notice():
    r = client.get("/api/ml/linear-regression/schema")
    assert r.status_code == 200
    d = r.json()
    assert set(d["presets"].keys()) == {"normal", "dry", "rainy"}
    algo_ids = [a["id"] for a in d["supported_algorithms"]]
    assert algo_ids == ["catboost", "xgboost", "random_forest", "decision_tree", "svr", "linear_regression"]
    assert d["unsupported_algorithms"][0]["id"] == "lstm"


@pytest.mark.parametrize("algo", ["catboost", "xgboost", "random_forest", "decision_tree", "svr", "linear_regression"])
def test_simulator_predicts_with_all_six_supported_models(algo):
    r = client.post(
        "/api/ml/simulate",
        json={
            "algorithm": algo,
            "dataset": "combined_all_zones",
            "ec_mode": "with_ec",
            "history_mode": "current_only",
            "timestamp": "2025-07-15T14:00",
            "zone_id": 1,
            "inputs": BASE_INPUTS,
        },
    )
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["algorithm"] == algo
    assert d["zone_id"] == 1
    assert d["current_soil_moisture"] == 55.0
    assert isinstance(d["predicted_soil_moisture_raw"], float)
    assert d["inference_ms"] >= 0.0
    assert d["imputed_historical_count"] == 22


def test_simulator_zone_selection_and_what_if_difference():
    # Zone 4's training quartiles are 78% and 85%; 25% and 55% are both below its minimum.
    zone_inputs = {**BASE_INPUTS, "soil_moisture": 85.0}
    base = client.post(
        "/api/ml/simulate",
        json={
            "algorithm": "xgboost",
            "dataset": "zone_4",
            "ec_mode": "with_ec",
            "history_mode": "current_only",
            "timestamp": "2025-07-15T14:00",
            "inputs": zone_inputs,
        },
    )
    assert base.status_code == 200
    mod_inputs = {**zone_inputs, "soil_moisture": 78.0}
    mod = client.post(
        "/api/ml/simulate",
        json={
            "algorithm": "xgboost",
            "dataset": "zone_4",
            "ec_mode": "with_ec",
            "history_mode": "current_only",
            "timestamp": "2025-07-15T14:00",
            "inputs": mod_inputs,
        },
    )
    assert mod.status_code == 200
    assert base.json()["zone_id"] == 4
    assert base.json()["predicted_soil_moisture_raw"] != mod.json()["predicted_soil_moisture_raw"]


def test_simulator_rejects_lstm_and_invalid_inputs():
    r_lstm = client.post(
        "/api/ml/simulate",
        json={
            "algorithm": "lstm",
            "dataset": "zone_1",
            "ec_mode": "with_ec",
            "history_mode": "current_only",
            "timestamp": "2025-07-15T14:00",
            "inputs": BASE_INPUTS,
        },
    )
    assert r_lstm.status_code == 400

    bad_inputs = dict(BASE_INPUTS)
    bad_inputs["soil_moisture"] = 150.0
    r_bad = client.post(
        "/api/ml/simulate",
        json={
            "algorithm": "catboost",
            "dataset": "zone_1",
            "ec_mode": "with_ec",
            "history_mode": "current_only",
            "timestamp": "2025-07-15T14:00",
            "inputs": bad_inputs,
        },
    )
    assert r_bad.status_code == 400

    r_ts = client.post(
        "/api/ml/simulate",
        json={
            "algorithm": "catboost",
            "dataset": "zone_1",
            "ec_mode": "with_ec",
            "history_mode": "current_only",
            "timestamp": "not-a-timestamp",
            "inputs": BASE_INPUTS,
        },
    )
    assert r_ts.status_code == 400


def test_random_scenario_generator_consecutive_variation_plausibility_and_inference():
    r_html = client.get("/ml?page=predict")
    assert r_html.status_code == 200
    assert "Rastgele Senaryo Oluştur" in r_html.text
    assert "btn-random-scenario" in r_html.text

    schema = client.get("/api/ml/linear-regression/schema").json()
    bounds = {f["name"]: (f["min"], f["max"]) for f in schema["instantaneous_fields"]}

    s1 = client.get("/api/ml/simulator/random-scenario").json()
    s2 = client.get(f"/api/ml/simulator/random-scenario?exclude_regime={s1['regime']}").json()
    s3 = client.get(f"/api/ml/simulator/random-scenario?exclude_regime={s2['regime']}").json()

    assert s1["scenario_number"] < s2["scenario_number"] < s3["scenario_number"]
    assert s1["regime"] != s2["regime"]
    assert s2["regime"] != s3["regime"]
    assert s1["inputs"] != s2["inputs"]

    for s in (s1, s2, s3):
        assert s["is_simulated"] is True
        assert s["zone_id"] in (1, 2, 4, 5)
        assert set(s["inputs"].keys()) == set(bounds.keys())
        for k, (lo, hi) in bounds.items():
            assert lo <= s["inputs"][k] <= hi
        if s["regime"] == "rainy_wet":
            assert s["inputs"]["weather_rain"] > 0.0
        elif s["regime"] == "irrigated":
            assert s["inputs"]["irrigation_duration_minutes"] > 0

        # Verify generated scenario works directly with real model inference
        r_sim = client.post(
            "/api/ml/simulate",
            json={
                "algorithm": "catboost",
                "dataset": "combined_all_zones",
                "ec_mode": "with_ec",
                "history_mode": "current_only",
                "timestamp": s["timestamp"],
                "zone_id": s["zone_id"],
                "inputs": s["inputs"],
            },
        )
        assert r_sim.status_code == 200
        assert isinstance(r_sim.json()["predicted_soil_moisture_raw"], float)
