"""Unit tests for crop evapotranspiration (ETc = ET0 * Kc) module."""
import pytest

from src.irrigation.crop_water_requirement import (
    CropWaterRequirementError,
    calculate_etc,
    calculate_etc_from_forecast,
)
from src.services.weather_forecast import fetch_next_24h_forecast
from tests.test_weather_forecast import _make_mock_open_meteo_payload


def test_tomato_initial_and_mid_known_examples():
    res_ini = calculate_etc(et0_24h_mm=5.0, crop="tomato", growth_stage="initial")
    assert res_ini["selected_kc"] == pytest.approx(0.60)
    assert res_ini["etc_24h_mm"] == pytest.approx(3.0)
    assert res_ini["etc_l_m2"] == pytest.approx(3.0)
    assert res_ini["classification"] == "group-level"
    assert res_ini["is_irrigation_recommendation"] is False

    res_mid = calculate_etc(et0_24h_mm=6.0, crop="tomato", growth_stage="mid")
    assert res_mid["selected_kc"] == pytest.approx(1.15)
    assert res_mid["etc_24h_mm"] == pytest.approx(6.9)
    assert res_mid["etc_l_m2"] == pytest.approx(6.9)
    assert res_mid["classification"] == "crop-specific"


def test_tomato_end_range_explicit_handling():
    # Without explicit selection, must return range and NOT silently pick a value
    res_range = calculate_etc(et0_24h_mm=5.0, crop="tomato", growth_stage="end")
    assert res_range["kc_mode"] == "range_unselected"
    assert res_range["selected_kc"] is None
    assert res_range["etc_24h_mm"] is None
    assert res_range["etc_l_m2"] is None
    assert res_range["kc_range"] == {"min": 0.70, "max": 0.90}
    assert res_range["etc_range_mm"] == {"min": 3.5, "max": 4.5}
    assert res_range["etc_range_l_m2"] == {"min": 3.5, "max": 4.5}

    # With explicit selection inside [0.70, 0.90]
    res_sel = calculate_etc(et0_24h_mm=5.0, crop="tomato", growth_stage="end", selected_kc=0.80)
    assert res_sel["kc_mode"] == "range_explicit_selection"
    assert res_sel["selected_kc"] == pytest.approx(0.80)
    assert res_sel["etc_24h_mm"] == pytest.approx(4.0)
    assert res_sel["etc_l_m2"] == pytest.approx(4.0)

    # Out-of-range explicit selection must be rejected
    with pytest.raises(CropWaterRequirementError, match="outside the FAO-56 reference range"):
        calculate_etc(et0_24h_mm=5.0, crop="tomato", growth_stage="end", selected_kc=0.95)


def test_zucchini_all_stages():
    res_ini = calculate_etc(et0_24h_mm=4.0, crop="zucchini", growth_stage="initial")
    assert res_ini["selected_kc"] == pytest.approx(0.50)
    assert res_ini["etc_24h_mm"] == pytest.approx(2.0)

    res_mid = calculate_etc(et0_24h_mm=4.0, crop="zucchini", growth_stage="mid")
    assert res_mid["selected_kc"] == pytest.approx(0.95)
    assert res_mid["etc_24h_mm"] == pytest.approx(3.8)

    res_end = calculate_etc(et0_24h_mm=4.0, crop="zucchini", growth_stage="end")
    assert res_end["selected_kc"] == pytest.approx(0.75)
    assert res_end["etc_24h_mm"] == pytest.approx(3.0)


def test_unsupported_crops_and_invalid_inputs_rejected():
    with pytest.raises(CropWaterRequirementError, match="unavailable"):
        calculate_etc(et0_24h_mm=5.0, crop="blueberry", growth_stage="mid")

    with pytest.raises(CropWaterRequirementError, match="Unsupported crop"):
        calculate_etc(et0_24h_mm=5.0, crop="corn", growth_stage="mid")

    with pytest.raises(CropWaterRequirementError, match="Unsupported growth_stage"):
        calculate_etc(et0_24h_mm=5.0, crop="tomato", growth_stage="flowering")

    with pytest.raises(CropWaterRequirementError, match="Cannot override fixed reference"):
        calculate_etc(et0_24h_mm=5.0, crop="tomato", growth_stage="mid", selected_kc=1.20)

    with pytest.raises(CropWaterRequirementError, match="finite and >= 0"):
        calculate_etc(et0_24h_mm=-1.0, crop="tomato", growth_stage="mid")


def test_calculate_etc_from_mocked_weather_forecast():
    payload = _make_mock_open_meteo_payload(hours=24)
    forecast = fetch_next_24h_forecast(http_get=lambda url, timeout: payload)

    res = calculate_etc_from_forecast(forecast, crop="tomato", growth_stage="mid")
    assert res["et0_24h_mm"] == pytest.approx(3.15)
    assert res["selected_kc"] == pytest.approx(1.15)
    assert res["etc_24h_mm"] == pytest.approx(round(3.15 * 1.15, 4))
    assert res["etc_l_m2"] == pytest.approx(round(3.15 * 1.15, 4))
    assert res["forecast_location"]["name"] == "Arnesano, Lecce, Italy"


def test_incomplete_forecast_rejected():
    short_payload = _make_mock_open_meteo_payload(hours=12)
    incomplete_forecast = fetch_next_24h_forecast(http_get=lambda url, timeout: short_payload)

    with pytest.raises(CropWaterRequirementError, match="Incomplete weather forecast"):
        calculate_etc_from_forecast(incomplete_forecast, crop="zucchini", growth_stage="mid")
