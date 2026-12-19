"""Unit tests for preliminary irrigation recommendation and water-balance module."""
import pytest

from src.irrigation.crop_water_requirement import CropWaterRequirementError
from src.irrigation.irrigation_recommendation import (
    IrrigationRecommendationError,
    calculate_irrigation_recommendation,
)
from src.services.weather_forecast import fetch_next_24h_forecast
from tests.test_weather_forecast import _make_mock_open_meteo_payload


def test_dry_day_tomato_mid_with_low_soil_moisture_and_efficiency():
    res = calculate_irrigation_recommendation(
        crop="tomato",
        growth_stage="mid",
        et0_24h_mm=5.0,
        precipitation_24h_mm=0.0,
        irrigation_efficiency=0.90,
        predicted_soil_moisture_24h=25.0,
        current_soil_moisture=28.0,
    )
    assert res["recommendation_status"] == "preliminary_irrigation_needed"
    assert res["etc_24h_mm"] == pytest.approx(5.75)
    assert res["etc_l_m2"] == pytest.approx(5.75)
    assert res["estimated_effective_precipitation_mm"] == pytest.approx(0.0)
    assert res["preliminary_net_irrigation_mm"] == pytest.approx(5.75)
    assert res["preliminary_net_irrigation_l_m2"] == pytest.approx(5.75)
    assert res["gross_irrigation_mm"] == pytest.approx(round(5.75 / 0.90, 4))
    assert res["soil_moisture"]["moisture_status"] == "below_reference_threshold"
    assert res["soil_moisture"]["soil_storage_deficit_available"] is False


def test_high_predicted_soil_moisture_holds_irrigation():
    res = calculate_irrigation_recommendation(
        crop="zucchini",
        growth_stage="mid",
        et0_24h_mm=4.0,
        precipitation_24h_mm=0.0,
        predicted_soil_moisture_24h=82.0,
    )
    assert res["recommendation_status"] == "hold_high_predicted_soil_moisture"
    assert res["soil_moisture"]["moisture_status"] == "above_reference_threshold"
    assert res["preliminary_net_irrigation_mm"] == pytest.approx(3.8)
    assert res["gross_irrigation_mm"] is None


def test_sufficient_effective_precipitation_requires_no_irrigation():
    res = calculate_irrigation_recommendation(
        crop="zucchini",
        growth_stage="mid",
        et0_24h_mm=4.0,
        precipitation_24h_mm=8.0,
        effective_precip_fraction=0.80,
        predicted_soil_moisture_24h=50.0,
    )
    assert res["recommendation_status"] == "no_irrigation_needed_precipitation_sufficient"
    assert res["estimated_effective_precipitation_mm"] == pytest.approx(6.4)
    assert res["preliminary_net_irrigation_mm"] == pytest.approx(0.0)
    assert res["soil_moisture"]["moisture_status"] == "within_reference_range"


def test_rain_without_effective_precip_fraction_does_not_fabricate():
    forecast = fetch_next_24h_forecast(http_get=lambda u, t: _make_mock_open_meteo_payload(hours=24))
    res = calculate_irrigation_recommendation(
        crop="tomato",
        growth_stage="mid",
        forecast_payload=forecast,
        predicted_soil_moisture_24h=45.0,
    )
    assert res["forecast_precipitation_mm"] == pytest.approx(1.4)
    assert res["estimated_effective_precipitation_mm"] is None
    assert res["preliminary_net_irrigation_mm"] is None
    assert res["recommendation_status"] == "insufficient_effective_precip_data"


def test_tomato_end_range_returns_preliminary_range():
    res = calculate_irrigation_recommendation(
        crop="tomato",
        growth_stage="end",
        et0_24h_mm=5.0,
        precipitation_24h_mm=0.0,
    )
    assert res["recommendation_status"] == "preliminary_range_only"
    assert res["preliminary_net_irrigation_mm"] is None
    assert res["preliminary_net_irrigation_range_mm"] == {"min": 3.5, "max": 4.5}


def test_incomplete_forecast_and_unsupported_crop_handled_safely():
    incomplete = fetch_next_24h_forecast(http_get=lambda u, t: _make_mock_open_meteo_payload(hours=10))
    res = calculate_irrigation_recommendation(
        crop="tomato",
        growth_stage="mid",
        forecast_payload=incomplete,
    )
    assert res["recommendation_status"] == "insufficient_data"
    assert res["preliminary_net_irrigation_mm"] is None

    with pytest.raises(CropWaterRequirementError, match="unavailable"):
        calculate_irrigation_recommendation(
            crop="blueberry",
            growth_stage="mid",
            et0_24h_mm=5.0,
            precipitation_24h_mm=0.0,
        )


def test_invalid_soil_moisture_or_thresholds_rejected():
    with pytest.raises(IrrigationRecommendationError, match="predicted_soil_moisture_24h"):
        calculate_irrigation_recommendation(
            crop="tomato",
            growth_stage="mid",
            et0_24h_mm=5.0,
            precipitation_24h_mm=0.0,
            predicted_soil_moisture_24h=120.0,
        )

    with pytest.raises(IrrigationRecommendationError, match="Invalid soil moisture thresholds"):
        calculate_irrigation_recommendation(
            crop="tomato",
            growth_stage="mid",
            et0_24h_mm=5.0,
            precipitation_24h_mm=0.0,
            low_moisture_threshold=70.0,
            high_moisture_threshold=30.0,
        )
