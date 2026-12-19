"""FAO-56 Penman-Monteith daily reference evapotranspiration (ET0) calculator.

This module computes **historical** daily ET0 (mm/day) from observed
meteorological data (including 10-minute interval weather records).
It does NOT generate or assume weather forecasts, and must NOT be used
with future weather observations treated as forecasts.

Reference:
    Allen, R.G., Pereira, L.S., Raes, D., Smith, M. (1998).
    Crop evapotranspiration - Guidelines for computing crop water requirements.
    FAO Irrigation and Drainage Paper No. 56, Chapter 3 & Chapter 4.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Optional

import numpy as np
import pandas as pd

SOLAR_CONSTANT_MJ_M2_MIN = 0.0820
STEFAN_BOLTZMANN_MJ_K4_M2_DAY = 4.903e-9
ALBEDO_REFERENCE_GRASS = 0.23
W_M2_TO_MJ_M2_DAY = 0.0864
EXPECTED_10MIN_OBS_PER_DAY = 144

WindUnit = Literal["m/s", "km/h"]
PressureUnit = Literal["kPa", "hPa"]


@dataclass(frozen=True)
class DailyET0Inputs:
    """Validated daily meteorological inputs for FAO-56 Penman-Monteith ET0."""

    day_of_year: int
    latitude_deg: float
    elevation_m: float
    t_min_c: float
    t_max_c: float
    rh_min_pct: float
    rh_max_pct: float
    rs_mj_m2_day: float
    wind_speed_ms: float
    wind_height_m: float
    pressure_kpa: float


@dataclass(frozen=True)
class DailyET0Result:
    """Detailed FAO-56 Penman-Monteith daily ET0 result and intermediates."""

    eto_mm_day: float
    t_mean_c: float
    es_kpa: float
    ea_kpa: float
    vpd_kpa: float
    delta_kpa_c: float
    gamma_kpa_c: float
    u2_ms: float
    ra_mj_m2_day: float
    rso_mj_m2_day: float
    rs_mj_m2_day: float
    rns_mj_m2_day: float
    rnl_mj_m2_day: float
    rn_mj_m2_day: float


def saturation_vapour_pressure_kpa(temp_c: float) -> float:
    """Compute saturation vapour pressure e°(T) in kPa (FAO-56 Eq. 11)."""
    return 0.6108 * math.exp((17.27 * temp_c) / (temp_c + 237.3))


def slope_vapour_pressure_curve_kpa_c(temp_c: float) -> float:
    """Compute slope of saturation vapour pressure curve Delta in kPa/°C (FAO-56 Eq. 13)."""
    es_t = saturation_vapour_pressure_kpa(temp_c)
    denom = (temp_c + 237.3) ** 2
    return (4098.0 * es_t) / denom


def psychrometric_constant_kpa_c(pressure_kpa: float) -> float:
    """Compute psychrometric constant gamma in kPa/°C from pressure in kPa (FAO-56 Eq. 8)."""
    return 0.665e-3 * pressure_kpa


def convert_wind_speed_to_2m(wind_speed_ms: float, height_m: float) -> float:
    """Adjust wind speed measured at height_m to 2 m height (FAO-56 Eq. 47)."""
    if height_m <= 0.08:
        raise ValueError(f"wind_height_m must be > 0.08 m, got {height_m}")
    if wind_speed_ms < 0.0:
        raise ValueError(f"wind_speed_ms must be >= 0, got {wind_speed_ms}")
    if math.isclose(height_m, 2.0, rel_tol=1e-9):
        return wind_speed_ms
    return wind_speed_ms * (4.87 / math.log(67.8 * height_m - 5.42))


def convert_wind_unit_to_ms(wind_speed: float, unit: WindUnit) -> float:
    """Convert wind speed from 'm/s' or 'km/h' to m/s."""
    if unit == "m/s":
        return wind_speed
    if unit == "km/h":
        return wind_speed / 3.6
    raise ValueError(f"Unsupported wind unit: {unit!r}. Expected 'm/s' or 'km/h'.")


def convert_pressure_to_kpa(pressure: float, unit: PressureUnit) -> float:
    """Convert atmospheric pressure from 'kPa' or 'hPa' to kPa."""
    if unit == "kPa":
        return pressure
    if unit == "hPa":
        return pressure / 10.0
    raise ValueError(f"Unsupported pressure unit: {unit!r}. Expected 'kPa' or 'hPa'.")


def extraterrestrial_radiation_mj_m2_day(day_of_year: int, latitude_deg: float) -> float:
    """Compute daily extraterrestrial radiation Ra in MJ/(m^2*day) (FAO-56 Eq. 21-25)."""
    if not 1 <= day_of_year <= 366:
        raise ValueError(f"day_of_year must be in [1, 366], got {day_of_year}")
    if not -90.0 <= latitude_deg <= 90.0:
        raise ValueError(f"latitude_deg must be in [-90, 90], got {latitude_deg}")

    lat_rad = math.radians(latitude_deg)
    dr = 1.0 + 0.033 * math.cos((2.0 * math.pi / 365.0) * day_of_year)
    delta = 0.409 * math.sin((2.0 * math.pi / 365.0) * day_of_year - 1.39)

    cos_ws_arg = max(-1.0, min(1.0, -math.tan(lat_rad) * math.tan(delta)))
    ws = math.acos(cos_ws_arg)

    ra = (
        (24.0 * 60.0 / math.pi)
        * SOLAR_CONSTANT_MJ_M2_MIN
        * dr
        * (ws * math.sin(lat_rad) * math.sin(delta) + math.cos(lat_rad) * math.cos(delta) * math.sin(ws))
    )
    return max(0.0, ra)


def validate_daily_inputs(inputs: DailyET0Inputs) -> None:
    """Validate physical bounds and finiteness of daily FAO-56 inputs."""
    numeric_fields = {
        "latitude_deg": inputs.latitude_deg,
        "elevation_m": inputs.elevation_m,
        "t_min_c": inputs.t_min_c,
        "t_max_c": inputs.t_max_c,
        "rh_min_pct": inputs.rh_min_pct,
        "rh_max_pct": inputs.rh_max_pct,
        "rs_mj_m2_day": inputs.rs_mj_m2_day,
        "wind_speed_ms": inputs.wind_speed_ms,
        "wind_height_m": inputs.wind_height_m,
        "pressure_kpa": inputs.pressure_kpa,
    }
    for name, val in numeric_fields.items():
        if not math.isfinite(val):
            raise ValueError(f"{name} must be finite, got {val}")

    if not 1 <= inputs.day_of_year <= 366:
        raise ValueError(f"day_of_year must be in [1, 366], got {inputs.day_of_year}")
    if not -90.0 <= inputs.latitude_deg <= 90.0:
        raise ValueError(f"latitude_deg must be in [-90, 90], got {inputs.latitude_deg}")
    if not -100.0 <= inputs.elevation_m <= 6000.0:
        raise ValueError(f"elevation_m out of plausible range [-100, 6000]: {inputs.elevation_m}")
    if not -60.0 <= inputs.t_min_c <= inputs.t_max_c <= 65.0:
        raise ValueError(
            f"Temperature bounds invalid: t_min_c={inputs.t_min_c}, t_max_c={inputs.t_max_c}"
        )
    if not 0.0 <= inputs.rh_min_pct <= inputs.rh_max_pct <= 100.0:
        raise ValueError(
            f"Humidity bounds invalid: rh_min_pct={inputs.rh_min_pct}, rh_max_pct={inputs.rh_max_pct}"
        )
    if inputs.rs_mj_m2_day < 0.0:
        raise ValueError(f"rs_mj_m2_day must be >= 0, got {inputs.rs_mj_m2_day}")
    if inputs.wind_speed_ms < 0.0:
        raise ValueError(f"wind_speed_ms must be >= 0, got {inputs.wind_speed_ms}")
    if inputs.wind_height_m <= 0.08:
        raise ValueError(f"wind_height_m must be > 0.08 m, got {inputs.wind_height_m}")
    if not 50.0 <= inputs.pressure_kpa <= 110.0:
        raise ValueError(f"pressure_kpa out of plausible range [50, 110]: {inputs.pressure_kpa}")


def calculate_daily_eto(inputs: DailyET0Inputs) -> DailyET0Result:
    """Calculate daily FAO-56 Penman-Monteith ET0 (mm/day) from validated daily inputs."""
    validate_daily_inputs(inputs)

    t_mean = 0.5 * (inputs.t_min_c + inputs.t_max_c)
    e_tmin = saturation_vapour_pressure_kpa(inputs.t_min_c)
    e_tmax = saturation_vapour_pressure_kpa(inputs.t_max_c)
    es = 0.5 * (e_tmin + e_tmax)
    ea = 0.5 * (e_tmin * (inputs.rh_max_pct / 100.0) + e_tmax * (inputs.rh_min_pct / 100.0))
    vpd = max(0.0, es - ea)

    delta = slope_vapour_pressure_curve_kpa_c(t_mean)
    gamma = psychrometric_constant_kpa_c(inputs.pressure_kpa)
    u2 = convert_wind_speed_to_2m(inputs.wind_speed_ms, inputs.wind_height_m)

    ra = extraterrestrial_radiation_mj_m2_day(inputs.day_of_year, inputs.latitude_deg)
    rso = (0.75 + 2.0e-5 * inputs.elevation_m) * ra
    if rso <= 0.0:
        raise ValueError(f"Clear-sky radiation Rso must be > 0, got {rso}")

    rns = (1.0 - ALBEDO_REFERENCE_GRASS) * inputs.rs_mj_m2_day
    rs_rso_ratio = max(0.0, min(1.0, inputs.rs_mj_m2_day / rso))

    t_max_k4 = (inputs.t_max_c + 273.16) ** 4
    t_min_k4 = (inputs.t_min_c + 273.16) ** 4
    rnl = (
        STEFAN_BOLTZMANN_MJ_K4_M2_DAY
        * (0.5 * (t_max_k4 + t_min_k4))
        * (0.34 - 0.14 * math.sqrt(max(0.0, ea)))
        * (1.35 * rs_rso_ratio - 0.35)
    )
    rn = rns - rnl
    g_day = 0.0  # FAO-56 Eq. 42: soil heat flux G ≈ 0 for daily time steps

    numerator = (
        0.408 * delta * (rn - g_day)
        + gamma * (900.0 / (t_mean + 273.0)) * u2 * vpd
    )
    denominator = delta + gamma * (1.0 + 0.34 * u2)
    eto = max(0.0, numerator / denominator)

    return DailyET0Result(
        eto_mm_day=eto,
        t_mean_c=t_mean,
        es_kpa=es,
        ea_kpa=ea,
        vpd_kpa=vpd,
        delta_kpa_c=delta,
        gamma_kpa_c=gamma,
        u2_ms=u2,
        ra_mj_m2_day=ra,
        rso_mj_m2_day=rso,
        rs_mj_m2_day=inputs.rs_mj_m2_day,
        rns_mj_m2_day=rns,
        rnl_mj_m2_day=rnl,
        rn_mj_m2_day=rn,
    )


def calculate_daily_eto_from_10min(
    df: pd.DataFrame,
    *,
    latitude_deg: float,
    elevation_m: float,
    wind_height_m: float = 10.0,
    wind_unit: WindUnit = "km/h",
    pressure_unit: PressureUnit = "hPa",
    min_observations_per_day: int = 120,
    ts_col: str = "ts",
    temp_col: str = "weather_temp",
    humidity_col: str = "weather_humidity",
    radiation_col: str = "weather_radiation",
    wind_col: str = "weather_wind_speed",
    pressure_col: str = "weather_pressure",
) -> pd.DataFrame:
    """Aggregate historical 10-minute weather records to daily FAO-56 ET0.

    Days with fewer than `min_observations_per_day` valid complete rows
    (out of 144 expected 10-minute intervals) or invalid values are marked
    with `eto_mm_day = NaN` and an explicit `status` reason instead of
    silently producing biased estimates.
    """
    required_cols = [ts_col, temp_col, humidity_col, radiation_col, wind_col, pressure_col]
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required weather columns: {missing_cols}")
    if not 1 <= min_observations_per_day <= EXPECTED_10MIN_OBS_PER_DAY:
        raise ValueError(
            f"min_observations_per_day must be in [1, {EXPECTED_10MIN_OBS_PER_DAY}], "
            f"got {min_observations_per_day}"
        )

    work = df[required_cols].copy()
    work[ts_col] = pd.to_datetime(work[ts_col], errors="coerce")
    work = work.dropna(subset=[ts_col]).sort_values(ts_col)
    work["date"] = work[ts_col].dt.date

    weather_cols = [temp_col, humidity_col, radiation_col, wind_col, pressure_col]
    for col in weather_cols:
        work[col] = pd.to_numeric(work[col], errors="coerce")

    rows = []
    for day_date, grp in work.groupby("date", sort=True):
        total_obs = len(grp)
        valid_grp = grp.dropna(subset=weather_cols)
        valid_obs = len(valid_grp)

        if valid_obs < min_observations_per_day:
            rows.append(
                {
                    "date": day_date,
                    "total_obs": total_obs,
                    "valid_obs": valid_obs,
                    "eto_mm_day": np.nan,
                    "status": "insufficient_observations",
                    "t_min_c": np.nan,
                    "t_max_c": np.nan,
                    "rh_min_pct": np.nan,
                    "rh_max_pct": np.nan,
                    "rs_mj_m2_day": np.nan,
                    "u2_ms": np.nan,
                    "pressure_kpa": np.nan,
                    "rn_mj_m2_day": np.nan,
                }
            )
            continue

        t_min = float(valid_grp[temp_col].min())
        t_max = float(valid_grp[temp_col].max())
        rh_min = float(valid_grp[humidity_col].min())
        rh_max = float(valid_grp[humidity_col].max())
        rs_mj = float(valid_grp[radiation_col].mean()) * W_M2_TO_MJ_M2_DAY
        wind_raw_mean = float(valid_grp[wind_col].mean())
        wind_ms = convert_wind_unit_to_ms(wind_raw_mean, wind_unit)
        pressure_raw_mean = float(valid_grp[pressure_col].mean())
        pressure_kpa = convert_pressure_to_kpa(pressure_raw_mean, pressure_unit)
        doy = pd.Timestamp(day_date).dayofyear

        try:
            daily_inputs = DailyET0Inputs(
                day_of_year=doy,
                latitude_deg=latitude_deg,
                elevation_m=elevation_m,
                t_min_c=t_min,
                t_max_c=t_max,
                rh_min_pct=rh_min,
                rh_max_pct=rh_max,
                rs_mj_m2_day=rs_mj,
                wind_speed_ms=wind_ms,
                wind_height_m=wind_height_m,
                pressure_kpa=pressure_kpa,
            )
            res = calculate_daily_eto(daily_inputs)
            rows.append(
                {
                    "date": day_date,
                    "total_obs": total_obs,
                    "valid_obs": valid_obs,
                    "eto_mm_day": res.eto_mm_day,
                    "status": "ok" if valid_obs == EXPECTED_10MIN_OBS_PER_DAY else "ok_partial_day",
                    "t_min_c": t_min,
                    "t_max_c": t_max,
                    "rh_min_pct": rh_min,
                    "rh_max_pct": rh_max,
                    "rs_mj_m2_day": rs_mj,
                    "u2_ms": res.u2_ms,
                    "pressure_kpa": pressure_kpa,
                    "rn_mj_m2_day": res.rn_mj_m2_day,
                }
            )
        except ValueError as exc:
            rows.append(
                {
                    "date": day_date,
                    "total_obs": total_obs,
                    "valid_obs": valid_obs,
                    "eto_mm_day": np.nan,
                    "status": f"invalid_data: {exc}",
                    "t_min_c": t_min,
                    "t_max_c": t_max,
                    "rh_min_pct": rh_min,
                    "rh_max_pct": rh_max,
                    "rs_mj_m2_day": rs_mj,
                    "u2_ms": np.nan,
                    "pressure_kpa": pressure_kpa,
                    "rn_mj_m2_day": np.nan,
                }
            )

    return pd.DataFrame(rows)
