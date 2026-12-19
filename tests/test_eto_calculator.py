"""Unit and integration tests for FAO-56 Penman-Monteith ET0 calculator."""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.irrigation.eto_calculator import (
    DailyET0Inputs,
    calculate_daily_eto,
    calculate_daily_eto_from_10min,
    convert_pressure_to_kpa,
    convert_wind_speed_to_2m,
    convert_wind_unit_to_ms,
    extraterrestrial_radiation_mj_m2_day,
    psychrometric_constant_kpa_c,
    saturation_vapour_pressure_kpa,
    slope_vapour_pressure_curve_kpa_c,
)

ROOT = Path(__file__).resolve().parents[1]
ZONE_1_PATH = ROOT / "data" / "processed" / "cleaned" / "zone_1_cleaned.csv"

# Arnesano, Lecce, Italy approximate site coordinates
ARNESANO_LAT_DEG = 40.335
ARNESANO_ELEV_M = 33.0


def test_fao56_intermediate_equations():
    # FAO-56 Eq. 11: saturation vapour pressure at 20 °C -> 2.338 kPa
    assert saturation_vapour_pressure_kpa(20.0) == pytest.approx(2.338, abs=1e-3)
    # FAO-56 Eq. 13: slope at 20 °C -> 0.1447 kPa/°C
    assert slope_vapour_pressure_curve_kpa_c(20.0) == pytest.approx(0.1447, abs=1e-4)
    # FAO-56 Eq. 8: psychrometric constant at 101.3 kPa -> 0.06736 kPa/°C
    assert psychrometric_constant_kpa_c(101.3) == pytest.approx(0.06736, abs=1e-5)
    # FAO-56 Eq. 47: wind speed at 10 m -> factor 4.87 / ln(67.8*10 - 5.42) ≈ 0.7479
    assert convert_wind_speed_to_2m(2.0, 10.0) == pytest.approx(2.0 * 0.74795, abs=1e-4)
    assert convert_wind_speed_to_2m(2.5, 2.0) == pytest.approx(2.5)


def test_unit_conversions():
    assert convert_wind_unit_to_ms(3.6, "km/h") == pytest.approx(1.0)
    assert convert_wind_unit_to_ms(2.5, "m/s") == pytest.approx(2.5)
    assert convert_pressure_to_kpa(1013.25, "hPa") == pytest.approx(101.325)
    assert convert_pressure_to_kpa(101.325, "kPa") == pytest.approx(101.325)


def test_extraterrestrial_radiation_summer_mid_latitude():
    # July 6 (DOY 187) at ~50.8° N: Ra ≈ 40.9 MJ/(m^2*day)
    ra = extraterrestrial_radiation_mj_m2_day(day_of_year=187, latitude_deg=50.8)
    assert 39.5 < ra < 42.0


def test_calculate_daily_eto_reference_case():
    # Reference summer day (DOY 187, 50.8° N, 100 m, u10=3.8 m/s, Rs=20.9 MJ/m2/d)
    inputs = DailyET0Inputs(
        day_of_year=187,
        latitude_deg=50.8,
        elevation_m=100.0,
        t_min_c=12.3,
        t_max_c=21.5,
        rh_min_pct=51.0,
        rh_max_pct=82.0,
        rs_mj_m2_day=20.9,
        wind_speed_ms=3.8,
        wind_height_m=10.0,
        pressure_kpa=100.1,
    )
    res = calculate_daily_eto(inputs)
    assert res.t_mean_c == pytest.approx(16.9)
    assert res.u2_ms == pytest.approx(3.8 * 4.87 / math.log(67.8 * 10.0 - 5.42), rel=1e-6)
    assert res.es_kpa == pytest.approx(1.997, abs=0.01)
    assert res.ea_kpa == pytest.approx(1.2405, abs=0.01)
    assert res.rn_mj_m2_day > 0.0
    assert 3.8 < res.eto_mm_day < 4.5


def test_invalid_inputs_raise_explicitly():
    base = dict(
        day_of_year=180,
        latitude_deg=ARNESANO_LAT_DEG,
        elevation_m=ARNESANO_ELEV_M,
        t_min_c=18.0,
        t_max_c=30.0,
        rh_min_pct=35.0,
        rh_max_pct=80.0,
        rs_mj_m2_day=24.0,
        wind_speed_ms=3.0,
        wind_height_m=10.0,
        pressure_kpa=101.0,
    )
    with pytest.raises(ValueError, match="Temperature"):
        calculate_daily_eto(DailyET0Inputs(**{**base, "t_min_c": 32.0, "t_max_c": 30.0}))
    with pytest.raises(ValueError, match="Humidity"):
        calculate_daily_eto(DailyET0Inputs(**{**base, "rh_max_pct": 105.0}))
    with pytest.raises(ValueError, match="rs_mj_m2_day"):
        calculate_daily_eto(DailyET0Inputs(**{**base, "rs_mj_m2_day": -1.0}))
    with pytest.raises(ValueError, match="pressure_kpa"):
        calculate_daily_eto(DailyET0Inputs(**{**base, "pressure_kpa": 1010.0}))
    with pytest.raises(ValueError, match="finite"):
        calculate_daily_eto(DailyET0Inputs(**{**base, "t_max_c": float("nan")}))


def test_10min_aggregation_rejects_partial_or_missing_days():
    ts_full = pd.date_range("2025-07-01 00:00:00", periods=144, freq="10min")
    ts_partial = pd.date_range("2025-07-02 00:00:00", periods=50, freq="10min")
    ts = ts_full.append(ts_partial)

    df = pd.DataFrame(
        {
            "ts": ts,
            "weather_temp": 25.0,
            "weather_humidity": 55.0,
            "weather_radiation": 280.0,
            "weather_wind_speed": 10.8,  # km/h -> 3.0 m/s at 10 m
            "weather_pressure": 1012.0,  # hPa -> 101.2 kPa
        }
    )
    # Introduce NaNs in 30 rows of day 1 -> 114 valid rows (< 120 threshold)
    df_with_nans = df.copy()
    df_with_nans.loc[:29, "weather_radiation"] = np.nan

    res_strict = calculate_daily_eto_from_10min(
        df_with_nans,
        latitude_deg=ARNESANO_LAT_DEG,
        elevation_m=ARNESANO_ELEV_M,
        min_observations_per_day=120,
    )
    assert list(res_strict["status"]) == ["insufficient_observations", "insufficient_observations"]
    assert res_strict["eto_mm_day"].isna().all()

    res_clean = calculate_daily_eto_from_10min(
        df,
        latitude_deg=ARNESANO_LAT_DEG,
        elevation_m=ARNESANO_ELEV_M,
        min_observations_per_day=120,
    )
    assert res_clean.loc[0, "status"] == "ok"
    assert res_clean.loc[0, "eto_mm_day"] > 0.0
    assert res_clean.loc[1, "status"] == "insufficient_observations"
    assert np.isnan(res_clean.loc[1, "eto_mm_day"])


def test_real_dataset_zone1_eto_calculation():
    if not ZONE_1_PATH.exists():
        pytest.skip("zone_1_cleaned.csv not found")
    df = pd.read_csv(ZONE_1_PATH)
    daily = calculate_daily_eto_from_10min(
        df,
        latitude_deg=ARNESANO_LAT_DEG,
        elevation_m=ARNESANO_ELEV_M,
        wind_height_m=10.0,
        wind_unit="km/h",
        pressure_unit="hPa",
        min_observations_per_day=120,
    )
    valid = daily.dropna(subset=["eto_mm_day"])
    assert len(valid) >= 31
    assert (valid["eto_mm_day"] >= 0.5).all() and (valid["eto_mm_day"] <= 10.0).all()
    assert (daily["status"] == "insufficient_observations").any()
