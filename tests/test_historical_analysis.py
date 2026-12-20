"""Tests for Historical Data Analysis service and FastAPI endpoints."""
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from app.main import app
from src.services.historical_analysis import analyze_historical_period


def test_historical_page_renders_turkish_ui():
    client = TestClient(app)
    resp = client.get("/historical")
    assert resp.status_code == 200
    assert "Geçmiş Veri Analizi" in resp.text
    assert "/static/js/historical.js" in resp.text
    assert 'id="hist-zone"' in resp.text
    assert 'id="btn-hist-run"' in resp.text


def test_api_historical_zones_and_available_dates():
    client = TestClient(app)
    r_zones = client.get("/api/historical/zones")
    assert r_zones.status_code == 200
    zones = {z["zone_key"]: z for z in r_zones.json()["zones"]}
    assert set(zones.keys()) == {"zone_1", "zone_2", "zone_4", "zone_5"}
    assert zones["zone_1"]["default_crop"] == "tomato"
    assert zones["zone_5"]["default_crop"] == "blueberry"

    r_dates = client.get("/api/historical/available-dates?zone=zone_1")
    assert r_dates.status_code == 200
    d_body = r_dates.json()
    assert d_body["valid_days_count"] >= 31
    assert d_body["unavailable_days_count"] >= 100
    assert d_body["first_valid_date"] == "2025-07-24"
    assert d_body["last_valid_date"] == "2025-09-03"

    r_bad = client.get("/api/historical/available-dates?zone=zone_99")
    assert r_bad.status_code == 400

    for z in ("zone_1", "zone_2", "zone_4", "zone_5"):
        rz = client.get(f"/api/historical/available-dates?zone={z}")
        assert rz.status_code == 200
        zb = rz.json()
        assert zb["first_valid_date"] == "2025-07-24"
        assert len(zb["valid_dates"]) == zb["valid_days_count"]
        assert len(zb["insufficient_dates"]) == zb["unavailable_days_count"]


def test_presentation_page_renders_verified_content():
    client = TestClient(app)
    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "AKILLI SULAMA SİSTEMİ" in r_home.text
    assert "Makine Öğrenmesi ve Meteorolojik Veriler ile Tarımsal Sulama Analizi" in r_home.text
    assert "home-cover-viewport" in r_home.text
    assert "desktop-sidebar-toggle" in r_home.text
    assert 'id="section-presentation"' not in r_home.text
    assert "presentation.js" not in r_home.text
    assert "home-kpis" not in r_home.text
    assert "Hızlı Aşama Geçişi" not in r_home.text

    r_irr = client.get("/irrigation")
    assert r_irr.status_code == 200
    assert r_irr.text.index("Sistem Nasıl Çalışır?") < r_irr.text.index("Etkileşimli Sulama Önerisi Hesaplayıcı")

    r_ml_ov = client.get("/ml?page=overview")
    assert r_ml_ov.status_code == 200
    assert "MAKİNE ÖĞRENMESİ" in r_ml_ov.text
    assert "24 Saat Sonraki Toprak Nemi Tahmini" in r_ml_ov.text
    assert "chart-ml-ov-preview" in r_ml_ov.text
    assert "mlov-algo-grid" in r_ml_ov.text

    r_ds = client.get("/dataset")
    assert r_ds.status_code == 200
    assert "VERİ SETİ VE KEŞİFSEL VERİ ANALİZİ" in r_ds.text
    assert "ds-features-table" in r_ds.text
    assert "target_sm_24h_point" in r_ds.text
    assert "chart-ds-zone-obs" in r_ds.text
    assert "chart-ds-timeline" in r_ds.text
    assert "/static/js/dataset.js" in r_ds.text


def test_historical_valid_et0_etc_soil_moisture_and_ml_without_leakage():
    client = TestClient(app)
    resp = client.post(
        "/api/historical/analyze",
        json={
            "zone": "zone_1",
            "start_date": "2025-07-24",
            "end_date": "2025-07-28",
            "crop": "tomato",
            "growth_stage": "mid",
            "include_ml": True,
            "algorithm": "catboost",
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    assert body["period"]["total_calendar_days"] == 5
    assert body["period"]["valid_days_count"] >= 3
    assert body["summary"]["period_et0_total_mm"] > 0.0
    assert body["summary"]["period_etc_total_mm"] == pytest.approx(
        round(sum(d["etc_mm_day"] for d in body["daily"] if d["etc_mm_day"] is not None), 2)
    )

    day0 = body["daily"][0]
    assert day0["date"] == "2025-07-24"
    assert day0["et0_mm_day"] == pytest.approx(6.21, abs=0.02)
    assert day0["kc"] == pytest.approx(1.15)
    assert day0["etc_mm_day"] == pytest.approx(7.14, abs=0.03)
    assert day0["rainfall_mm_day"] == pytest.approx(0.0)

    sm = body["soil_moisture_stats"]
    assert 0.0 <= sm["min_pct"] <= sm["avg_pct"] <= sm["max_pct"] <= 100.0
    assert "0–100" in sm["sensor_note"]

    ml = body["ml_comparison"]
    assert ml["available"] is True
    assert ml["prediction_count"] >= 2
    assert ml["mae"] >= 0.0
    assert ml["rmse"] >= 0.0
    assert "actual_sm_24h_later" in ml["series"][0]
    assert "ml_predicted_sm" in ml["series"][0]
    assert "historical_actual_sm" in ml["series"][0]


def test_historical_rainfall_aggregation_uses_mean_times_24():
    # Zone 2 on 2025-07-29 has 144 interpolated 10-min rows where sum=6.0 but true daily rainfall = mean*24 = 1.00 mm
    res = analyze_historical_period(
        zone="zone_2",
        start_date="2025-07-29",
        end_date="2025-07-29",
        crop="zucchini",
        growth_stage="mid",
        include_ml=False,
    )
    assert res["daily"][0]["rainfall_mm_day"] == pytest.approx(1.00, abs=0.01)
    assert res["daily"][0]["kc"] == pytest.approx(0.95)


def test_insufficient_observations_and_missing_weather_marked_unavailable(tmp_path):
    # Real insufficient day in zone_1 (2025-03-01 has only 7 rows)
    res_insuff = analyze_historical_period(
        zone="zone_1",
        start_date="2025-03-01",
        end_date="2025-03-01",
        crop="tomato",
        growth_stage="initial",
        include_ml=False,
    )
    assert res_insuff["period"]["valid_days_count"] == 0
    assert res_insuff["period"]["unavailable_days_count"] == 1
    assert res_insuff["daily"][0]["data_status"] == "unavailable"
    assert res_insuff["daily"][0]["et0_mm_day"] is None

    # Synthetic CSV with 144 rows but 30 NaN radiation values -> 114 valid obs (< 120)
    ts = pd.date_range("2025-07-10 00:00:00", periods=144, freq="10min")
    df = pd.DataFrame(
        {
            "ts": ts,
            "weather_temp": 25.0,
            "weather_humidity": 55.0,
            "weather_rain": 0.0,
            "weather_pressure": 1012.0,
            "weather_wind_speed": 10.8,
            "weather_radiation": 250.0,
            "soil_moisture": 40.0,
        }
    )
    df.loc[:29, "weather_radiation"] = np.nan
    df.to_csv(tmp_path / "zone_1_cleaned.csv", index=False)

    res_nan = analyze_historical_period(
        zone="zone_1",
        start_date="2025-07-10",
        end_date="2025-07-10",
        crop="tomato",
        growth_stage="mid",
        include_ml=False,
        clean_dir=tmp_path,
    )
    assert res_nan["period"]["valid_days_count"] == 0
    assert res_nan["period"]["unavailable_days_count"] == 1
    assert res_nan["daily"][0]["data_status"] == "unavailable"


def test_tomato_end_range_invalid_dates_and_unsupported_crop():
    client = TestClient(app)

    # Tomato end-season without selected_kc returns range
    r_range = client.post(
        "/api/historical/analyze",
        json={
            "zone": "zone_1",
            "start_date": "2025-07-24",
            "end_date": "2025-07-24",
            "crop": "tomato",
            "growth_stage": "end",
            "include_ml": False,
        },
    )
    assert r_range.status_code == 200
    assert r_range.json()["summary"]["period_etc_total_mm"] is None
    assert r_range.json()["summary"]["period_etc_range_mm"] is not None

    # Unsupported crop (blueberry) rejected with 400
    r_blue = client.post(
        "/api/historical/analyze",
        json={
            "zone": "zone_5",
            "start_date": "2025-07-24",
            "end_date": "2025-07-24",
            "crop": "blueberry",
            "growth_stage": "mid",
            "include_ml": False,
        },
    )
    assert r_blue.status_code == 400

    # Invalid date range (start > end) rejected with 400
    r_inv = client.post(
        "/api/historical/analyze",
        json={
            "zone": "zone_1",
            "start_date": "2025-07-28",
            "end_date": "2025-07-24",
            "crop": "tomato",
            "growth_stage": "mid",
            "include_ml": False,
        },
    )
    assert r_inv.status_code == 400

    # Out-of-bounds date rejected with 400
    r_oob = client.post(
        "/api/historical/analyze",
        json={
            "zone": "zone_1",
            "start_date": "2024-01-01",
            "end_date": "2024-01-05",
            "crop": "tomato",
            "growth_stage": "mid",
            "include_ml": False,
        },
    )
    assert r_oob.status_code == 400
