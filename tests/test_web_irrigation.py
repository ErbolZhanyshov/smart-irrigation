"""Web integration tests for Sulama Önerisi UI and FastAPI irrigation endpoints."""
from fastapi.testclient import TestClient
import pytest

from app.main import app
from src.services.weather_forecast import WeatherForecastError
from tests.test_weather_forecast import _make_mock_open_meteo_payload


def test_irrigation_page_renders_turkish_ui():
    client = TestClient(app)
    resp = client.get("/irrigation")
    assert resp.status_code == 200
    assert "AKILLI SULAMA SİSTEMİ" in resp.text
    assert "Sulama Hesaplama Merkezi" not in resp.text
    assert "01 — CANLI HAVA DURUMUNA GÖRE SULAMA HESAPLAMASI" in resp.text
    assert "02 — GEÇMİŞ VERİLERE GÖRE SULAMA HESAPLAMASI" in resp.text
    assert "İki Yöntem, İki Farklı Veri Kaynağı" in resp.text
    assert "LIVE WEATHER API" in resp.text
    assert "HISTORICAL DATA ANALYSIS" in resp.text
    assert "/static/js/irrigation.js" in resp.text
    assert "/static/js/historical.js" in resp.text
    assert 'id="irr-crop"' in resp.text
    assert 'id="irr-use-ml"' in resp.text
    assert 'id="hist-zone"' in resp.text
    assert 'id="btn-hist-run"' in resp.text
    assert "REFERANS EVAPOTRANSPİRASYON (ET₀)" in resp.text
    assert "BİTKİ SU TÜKETİMİ (ETc)" in resp.text
    assert "Yöntem ve Sınırlılıklar" in resp.text
    assert "chart-irr-kc-compare" in resp.text
    assert "chart-irr-eto-etc" in resp.text
    assert "chart-irr-water-balance" in resp.text
    assert "6.2092" in resp.text and "7.14" in resp.text

    r_hw = client.get("/api/historical/day-weather?zone=zone_1&date=2025-07-24")
    assert r_hw.status_code == 200
    hw = r_hw.json()
    assert hw["observation_count"] == 144
    assert len(hw["hourly"]) == 24


def test_api_irrigation_crops_catalog():
    client = TestClient(app)
    resp = client.get("/api/irrigation/crops")
    assert resp.status_code == 200
    body = resp.json()
    crops = {c["key"]: c for c in body["crops"]}

    assert crops["tomato"]["supported"] is True
    assert crops["tomato"]["stages"]["end"]["is_range"] is True
    assert crops["tomato"]["stages"]["end"]["min"] == pytest.approx(0.70)
    assert crops["tomato"]["stages"]["end"]["max"] == pytest.approx(0.90)

    assert crops["zucchini"]["supported"] is True
    assert crops["blueberry"]["supported"] is False
    assert crops["blueberry"]["status"] == "unavailable"


def test_api_irrigation_recommend_without_ml_and_with_ml(monkeypatch):
    client = TestClient(app)
    payload = _make_mock_open_meteo_payload(hours=24)
    # Set precipitation to 0.0 for a clean dry-day balance check
    payload["hourly"]["precipitation"] = [0.0] * 24

    monkeypatch.setattr(
        "src.services.weather_forecast._default_http_get",
        lambda url, timeout: payload,
    )

    # 1. Without ML prediction
    r1 = client.post(
        "/api/irrigation/recommend",
        json={"crop": "tomato", "growth_stage": "mid", "use_ml_prediction": False},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["recommendation_status"] == "preliminary_irrigation_needed"
    assert d1["ml_context"]["used"] is False
    assert d1["soil_moisture"]["soil_storage_deficit_available"] is False

    # 2. With explicit ML prediction above high threshold (82%)
    r2 = client.post(
        "/api/irrigation/recommend",
        json={
            "crop": "tomato",
            "growth_stage": "mid",
            "use_ml_prediction": True,
            "predicted_soil_moisture_24h": 82.0,
            "current_soil_moisture": 78.0,
            "ml_prediction_timestamp": "2025-07-24T12:00",
            "ml_algorithm_label": "CatBoost",
            "ml_zone_id": 4,
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["recommendation_status"] == "hold_high_predicted_soil_moisture"
    assert d2["ml_context"]["used"] is True
    assert "2025-07-24T12:00" in d2["ml_context"]["time_context_note"]

    # 3. Tomato end-season without explicit Kc returns range
    r3 = client.post(
        "/api/irrigation/recommend",
        json={"crop": "tomato", "growth_stage": "end", "use_ml_prediction": False},
    )
    assert r3.status_code == 200
    assert r3.json()["recommendation_status"] == "preliminary_range_only"


def test_api_irrigation_recommend_error_cases(monkeypatch):
    client = TestClient(app)

    # Unsupported crop (blueberry) rejected with 400
    r_blue = client.post(
        "/api/irrigation/recommend",
        json={"crop": "blueberry", "growth_stage": "mid"},
    )
    assert r_blue.status_code == 400

    # use_ml_prediction=True without predicted_soil_moisture_24h rejected with 400
    r_ml_missing = client.post(
        "/api/irrigation/recommend",
        json={"crop": "tomato", "growth_stage": "mid", "use_ml_prediction": True},
    )
    assert r_ml_missing.status_code == 400

    # Incomplete forecast returns insufficient_data safely
    short_payload = _make_mock_open_meteo_payload(hours=12)
    monkeypatch.setattr(
        "src.services.weather_forecast._default_http_get",
        lambda url, timeout: short_payload,
    )
    r_inc = client.post(
        "/api/irrigation/recommend",
        json={"crop": "tomato", "growth_stage": "mid"},
    )
    assert r_inc.status_code == 200
    assert r_inc.json()["recommendation_status"] == "insufficient_data"

    # Weather API timeout returns 504
    def _raise_timeout(url: str, timeout: float):
        raise WeatherForecastError("Open-Meteo API request timed out after 10.0s", status_code=504)

    monkeypatch.setattr("src.services.weather_forecast._default_http_get", _raise_timeout)
    r_to = client.post(
        "/api/irrigation/recommend",
        json={"crop": "tomato", "growth_stage": "mid"},
    )
    assert r_to.status_code == 504
