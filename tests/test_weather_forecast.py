"""Mocked unit and FastAPI tests for Open-Meteo weather forecast integration (offline)."""
from datetime import datetime, timedelta
from typing import Any, Dict

from fastapi.testclient import TestClient
import pytest

from app.main import app
from src.services.weather_forecast import (
    DEFAULT_LATITUDE,
    DEFAULT_LONGITUDE,
    HOURLY_VARIABLES,
    WeatherForecastError,
    build_open_meteo_url,
    fetch_next_24h_forecast,
)


def _make_mock_open_meteo_payload(
    hours: int = 24,
    *,
    latitude: float = DEFAULT_LATITUDE,
    longitude: float = DEFAULT_LONGITUDE,
    utc_offset_seconds: int = 7200,
    null_et0_index: int = -1,
    null_precip_index: int = -1,
) -> Dict[str, Any]:
    start = datetime(2025, 7, 24, 0, 0)
    times = [(start + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M") for i in range(hours)]

    # Diurnal curve for realistic summer day
    temps = [22.0 + 10.0 * max(0.0, (1.0 - abs(i - 14) / 10.0)) for i in range(hours)]
    rhs = [80.0 - 45.0 * max(0.0, (1.0 - abs(i - 14) / 10.0)) for i in range(hours)]
    winds = [10.8 for _ in range(hours)]  # 10.8 km/h = 3.0 m/s
    rads = [750.0 * max(0.0, 1.0 - abs(i - 13) / 6.0) for i in range(hours)]
    precips = [0.0 if i != 20 else 1.4 for i in range(hours)]
    et0s = [0.45 * max(0.0, 1.0 - abs(i - 13) / 7.0) for i in range(hours)]

    if 0 <= null_et0_index < hours:
        et0s[null_et0_index] = None  # type: ignore[call-overload]
    if 0 <= null_precip_index < hours:
        precips[null_precip_index] = None  # type: ignore[call-overload]

    return {
        "latitude": latitude,
        "longitude": longitude,
        "elevation": 33.0,
        "timezone": "Europe/Rome",
        "timezone_abbreviation": "CEST",
        "utc_offset_seconds": utc_offset_seconds,
        "hourly": {
            "time": times,
            "temperature_2m": temps,
            "relative_humidity_2m": rhs,
            "wind_speed_10m": winds,
            "shortwave_radiation": rads,
            "precipitation": precips,
            "et0_fao_evapotranspiration": et0s,
        },
    }


def test_build_open_meteo_url_defaults_and_variables():
    url = build_open_meteo_url()
    assert "https://api.open-meteo.com/v1/forecast" in url
    assert f"latitude={DEFAULT_LATITUDE:.6f}" in url
    assert f"longitude={DEFAULT_LONGITUDE:.6f}" in url
    assert "forecast_hours=24" in url
    assert "timezone=auto" in url
    for var in HOURLY_VARIABLES:
        assert var in url


def test_fetch_next_24h_forecast_success_and_comparison():
    payload = _make_mock_open_meteo_payload(hours=24)
    res = fetch_next_24h_forecast(http_get=lambda url, timeout: payload)

    assert res["status"] == "ok"
    assert res["location"]["is_default_dataset_location"] is True
    assert res["location"]["name"] == "Arnesano, Lecce, Italy"
    assert res["location"]["timezone"] == "Europe/Rome"
    assert res["window"]["is_complete_24h"] is True
    assert res["window"]["hours_received"] == 24
    assert res["hourly"][0]["time"].endswith("+02:00")

    expected_et0 = round(sum(payload["hourly"]["et0_fao_evapotranspiration"]), 4)
    assert res["summary_24h"]["total_et0_24h_mm"] == pytest.approx(expected_et0)
    assert res["summary_24h"]["total_precipitation_24h_mm"] == pytest.approx(1.4)

    comp = res["et0_method_comparison"]
    assert comp["comparable"] is True
    assert comp["api_et0_24h_mm"] == pytest.approx(expected_et0)
    assert comp["local_fao56_24h_mm"] > 0.0
    assert comp["difference_mm"] == pytest.approx(
        round(comp["api_et0_24h_mm"] - comp["local_fao56_24h_mm"], 4)
    )


def test_incomplete_forecast_and_missing_values_handled_explicitly():
    # Case 1: Only 12 hours returned
    short_payload = _make_mock_open_meteo_payload(hours=12)
    res_short = fetch_next_24h_forecast(http_get=lambda url, timeout: short_payload)
    assert res_short["status"] == "incomplete_forecast"
    assert res_short["window"]["is_complete_24h"] is False
    assert res_short["summary_24h"]["total_et0_24h_mm"] is None
    assert res_short["summary_24h"]["total_precipitation_24h_mm"] is None
    assert res_short["et0_method_comparison"]["comparable"] is False
    assert len(res_short["warnings"]) >= 1

    # Case 2: 24 hours returned, but one hour has None in ET0
    null_payload = _make_mock_open_meteo_payload(hours=24, null_et0_index=10)
    res_null = fetch_next_24h_forecast(http_get=lambda url, timeout: null_payload)
    assert res_null["status"] == "incomplete_forecast"
    assert res_null["summary_24h"]["total_et0_24h_mm"] is None
    assert res_null["summary_24h"]["total_precipitation_24h_mm"] == pytest.approx(1.4)
    assert res_null["et0_method_comparison"]["comparable"] is False


def test_open_meteo_error_payload_raises():
    err_payload = {"error": True, "reason": "Invalid coordinate"}
    with pytest.raises(WeatherForecastError, match="Invalid coordinate"):
        fetch_next_24h_forecast(http_get=lambda url, timeout: err_payload)


def test_fastapi_weather_forecast_endpoint(monkeypatch):
    client = TestClient(app)
    custom_payload = _make_mock_open_meteo_payload(hours=24, latitude=41.0, longitude=29.0)

    monkeypatch.setattr(
        "src.services.weather_forecast._default_http_get",
        lambda url, timeout: custom_payload,
    )

    resp = client.get("/api/weather/forecast?latitude=41.0&longitude=29.0")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["location"]["is_default_dataset_location"] is False
    assert body["location"]["latitude"] == pytest.approx(41.0)
    assert body["summary_24h"]["total_precipitation_24h_mm"] == pytest.approx(1.4)


def test_fastapi_weather_forecast_endpoint_handles_timeout(monkeypatch):
    client = TestClient(app)

    def _raise_timeout(url: str, timeout: float):
        raise WeatherForecastError("Open-Meteo API request timed out after 10.0s", status_code=504)

    monkeypatch.setattr("src.services.weather_forecast._default_http_get", _raise_timeout)
    resp = client.get("/api/weather/forecast")
    assert resp.status_code == 504
    assert "timed out" in resp.json()["detail"]
