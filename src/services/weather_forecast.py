"""Open-Meteo weather forecast integration service for Smart Irrigation System.

Retrieves timezone-aware next-24-hour hourly meteorological forecasts from
the Open-Meteo Forecast API (https://api.open-meteo.com/v1/forecast) for a
configurable farm location (defaulting to Arnesano, Lecce, Italy).

This service keeps API-provided forecast ET0 (`et0_fao_evapotranspiration`)
strictly separate from local historical FAO-56 ET0 calculations
(`src/irrigation/eto_calculator.py`). It does NOT compute ETc or irrigation
volumes.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import math
from typing import Any, Callable, Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from src.irrigation.eto_calculator import (
    DailyET0Inputs,
    W_M2_TO_MJ_M2_DAY,
    calculate_daily_eto,
    convert_wind_unit_to_ms,
)

OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

# Agricultural dataset location: Arnesano, Lecce, Italy
DEFAULT_LOCATION_NAME = "Arnesano, Lecce, Italy"
DEFAULT_LATITUDE = 40.335
DEFAULT_LONGITUDE = 17.997
DEFAULT_ELEVATION_M = 33.0
DEFAULT_TIMEZONE = "auto"
DEFAULT_TIMEOUT_SECONDS = 10.0

HOURLY_VARIABLES = (
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "shortwave_radiation",
    "precipitation",
    "et0_fao_evapotranspiration",
)

EXPECTED_FORECAST_HOURS = 24


class WeatherForecastError(RuntimeError):
    """Raised when Open-Meteo API requests fail or return invalid/unusable data."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


def _estimate_pressure_kpa_from_elevation(elevation_m: float) -> float:
    """Estimate standard atmospheric pressure in kPa from elevation (FAO-56 Eq. 7)."""
    return 101.3 * (((293.0 - 0.0065 * elevation_m) / 293.0) ** 5.26)


def _default_http_get(url: str, timeout_seconds: float) -> Dict[str, Any]:
    """Fetch JSON payload from Open-Meteo API using stdlib urllib."""
    req = Request(url, headers={"Accept": "application/json", "User-Agent": "smart-irrigation/1.0"})
    try:
        with urlopen(req, timeout=timeout_seconds) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except HTTPError as exc:
        raise WeatherForecastError(
            f"Open-Meteo API HTTP error {exc.code}: {exc.reason}", status_code=502
        ) from exc
    except TimeoutError as exc:
        raise WeatherForecastError(
            f"Open-Meteo API request timed out after {timeout_seconds}s", status_code=504
        ) from exc
    except URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise WeatherForecastError(
                f"Open-Meteo API request timed out after {timeout_seconds}s", status_code=504
            ) from exc
        raise WeatherForecastError(f"Open-Meteo API connection error: {exc.reason}", status_code=502) from exc
    except json.JSONDecodeError as exc:
        raise WeatherForecastError(f"Invalid JSON received from Open-Meteo API: {exc}", status_code=502) from exc


def build_open_meteo_url(
    latitude: float = DEFAULT_LATITUDE,
    longitude: float = DEFAULT_LONGITUDE,
    timezone_param: str = DEFAULT_TIMEZONE,
    forecast_hours: int = EXPECTED_FORECAST_HOURS,
) -> str:
    """Build the Open-Meteo Forecast API query URL for the next 24 hours."""
    if not -90.0 <= latitude <= 90.0:
        raise ValueError(f"latitude must be in [-90, 90], got {latitude}")
    if not -180.0 <= longitude <= 180.0:
        raise ValueError(f"longitude must be in [-180, 180], got {longitude}")
    if forecast_hours < 1:
        raise ValueError(f"forecast_hours must be >= 1, got {forecast_hours}")

    params = {
        "latitude": f"{latitude:.6f}",
        "longitude": f"{longitude:.6f}",
        "hourly": ",".join(HOURLY_VARIABLES),
        "forecast_hours": str(forecast_hours),
        "wind_speed_unit": "kmh",
        "timezone": timezone_param,
    }
    return f"{OPEN_METEO_FORECAST_URL}?{urlencode(params)}"


def _parse_tz_aware_timestamps(time_list: List[str], utc_offset_seconds: int) -> List[str]:
    """Attach explicit UTC offset to Open-Meteo ISO timestamps."""
    tz = timezone(timedelta(seconds=int(utc_offset_seconds)))
    aware_iso: List[str] = []
    for raw_ts in time_list:
        dt = datetime.fromisoformat(raw_ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=tz)
        aware_iso.append(dt.isoformat())
    return aware_iso


def _is_valid_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def compare_api_et0_with_local_fao56(
    hourly_records: List[Dict[str, Any]],
    *,
    latitude: float,
    elevation_m: float,
) -> Dict[str, Any]:
    """Compare Open-Meteo 24h ET0 sum with local FAO-56 Penman-Monteith calculation.

    This comparison is strictly informational and never mixes the two methods
    into a single output field. Requires 24 complete hourly records with valid
    temperature, humidity, wind speed, and shortwave radiation.
    """
    if len(hourly_records) < EXPECTED_FORECAST_HOURS:
        return {
            "comparable": False,
            "reason": f"Yetersiz saatlik tahmin verisi ({len(hourly_records)}/24 saat); karşılaştırma yapılamadı.",
            "api_et0_24h_mm": None,
            "local_fao56_24h_mm": None,
            "difference_mm": None,
        }

    window = hourly_records[:EXPECTED_FORECAST_HOURS]
    required = ("temperature_2m", "relative_humidity_2m", "wind_speed_10m", "shortwave_radiation", "et0_fao_evapotranspiration")
    for rec in window:
        if any(not _is_valid_number(rec.get(k)) for k in required):
            return {
                "comparable": False,
                "reason": "24 saatlik pencerede eksik veya geçersiz meteorolojik değer bulunduğu için yerel FAO-56 karşılaştırması yapılamadı.",
                "api_et0_24h_mm": None,
                "local_fao56_24h_mm": None,
                "difference_mm": None,
            }

    temps = [float(r["temperature_2m"]) for r in window]
    rhs = [float(r["relative_humidity_2m"]) for r in window]
    winds_kmh = [float(r["wind_speed_10m"]) for r in window]
    rads_wm2 = [float(r["shortwave_radiation"]) for r in window]
    api_et0_sum = sum(float(r["et0_fao_evapotranspiration"]) for r in window)

    first_dt = datetime.fromisoformat(window[0]["time"])
    doy = first_dt.timetuple().tm_yday
    estimated_pressure_kpa = _estimate_pressure_kpa_from_elevation(elevation_m)

    local_inputs = DailyET0Inputs(
        day_of_year=doy,
        latitude_deg=latitude,
        elevation_m=elevation_m,
        t_min_c=min(temps),
        t_max_c=max(temps),
        rh_min_pct=min(rhs),
        rh_max_pct=max(rhs),
        rs_mj_m2_day=(sum(rads_wm2) / len(rads_wm2)) * W_M2_TO_MJ_M2_DAY,
        wind_speed_ms=convert_wind_unit_to_ms(sum(winds_kmh) / len(winds_kmh), "km/h"),
        wind_height_m=10.0,
        pressure_kpa=estimated_pressure_kpa,
    )
    local_res = calculate_daily_eto(local_inputs)
    diff_mm = api_et0_sum - local_res.eto_mm_day

    return {
        "comparable": True,
        "api_et0_24h_mm": round(api_et0_sum, 4),
        "local_fao56_24h_mm": round(local_res.eto_mm_day, 4),
        "difference_mm": round(diff_mm, 4),
        "estimated_pressure_kpa": round(estimated_pressure_kpa, 3),
        "methodology_note": (
            "Open-Meteo API saatlik et0_fao_evapotranspiration toplamı ile yerel günlük FAO-56 "
            "Penman-Monteith hesaplaması (basınç rakımdan FAO-56 Denk. 7 ile kestirilerek) "
            "karşılaştırılmıştır. İki yöntem ayrı alanlarda tutulur ve birbirine karıştırılmaz."
        ),
    }


def fetch_next_24h_forecast(
    *,
    latitude: float = DEFAULT_LATITUDE,
    longitude: float = DEFAULT_LONGITUDE,
    elevation_m: Optional[float] = None,
    timezone_param: str = DEFAULT_TIMEZONE,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    include_comparison: bool = True,
    http_get: Optional[Callable[[str, float], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Fetch and aggregate the next 24 hours of Open-Meteo weather forecast."""
    url = build_open_meteo_url(
        latitude=latitude,
        longitude=longitude,
        timezone_param=timezone_param,
        forecast_hours=EXPECTED_FORECAST_HOURS,
    )
    fetcher = http_get or _default_http_get
    payload = fetcher(url, timeout_seconds)

    if not isinstance(payload, dict):
        raise WeatherForecastError("Open-Meteo API response must be a JSON object.", status_code=502)
    if payload.get("error"):
        reason = payload.get("reason", "Unknown Open-Meteo API error")
        raise WeatherForecastError(f"Open-Meteo API error: {reason}", status_code=502)

    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or not isinstance(hourly.get("time"), list):
        raise WeatherForecastError("Open-Meteo API response missing 'hourly.time' array.", status_code=502)

    utc_offset = int(payload.get("utc_offset_seconds", 0))
    aware_times = _parse_tz_aware_timestamps(hourly["time"], utc_offset)
    n_hours = min(len(aware_times), EXPECTED_FORECAST_HOURS)

    records: List[Dict[str, Any]] = []
    for idx in range(n_hours):
        rec: Dict[str, Any] = {"time": aware_times[idx]}
        for var in HOURLY_VARIABLES:
            series = hourly.get(var)
            val = series[idx] if isinstance(series, list) and idx < len(series) else None
            rec[var] = float(val) if _is_valid_number(val) else None
        records.append(rec)

    et0_vals = [r["et0_fao_evapotranspiration"] for r in records if r["et0_fao_evapotranspiration"] is not None]
    precip_vals = [r["precipitation"] for r in records if r["precipitation"] is not None]
    temp_vals = [r["temperature_2m"] for r in records if r["temperature_2m"] is not None]
    rh_vals = [r["relative_humidity_2m"] for r in records if r["relative_humidity_2m"] is not None]
    wind_vals = [r["wind_speed_10m"] for r in records if r["wind_speed_10m"] is not None]
    rad_vals = [r["shortwave_radiation"] for r in records if r["shortwave_radiation"] is not None]

    warnings: List[str] = []
    is_complete_24h = len(records) == EXPECTED_FORECAST_HOURS
    if not is_complete_24h:
        warnings.append(
            f"Eksik tahmin penceresi: 24 saat yerine {len(records)} saatlik veri döndü."
        )

    et0_complete = is_complete_24h and len(et0_vals) == EXPECTED_FORECAST_HOURS
    precip_complete = is_complete_24h and len(precip_vals) == EXPECTED_FORECAST_HOURS

    if not et0_complete:
        warnings.append(
            f"et0_fao_evapotranspiration verisi eksik ({len(et0_vals)}/{EXPECTED_FORECAST_HOURS} saat); 24 saatlik toplam null bırakıldı."
        )
    if not precip_complete:
        warnings.append(
            f"precipitation verisi eksik ({len(precip_vals)}/{EXPECTED_FORECAST_HOURS} saat); 24 saatlik toplam null bırakıldı."
        )

    resolved_elev = (
        float(elevation_m)
        if elevation_m is not None
        else float(payload["elevation"])
        if _is_valid_number(payload.get("elevation"))
        else DEFAULT_ELEVATION_M
    )

    is_default_loc = math.isclose(latitude, DEFAULT_LATITUDE, abs_tol=1e-4) and math.isclose(
        longitude, DEFAULT_LONGITUDE, abs_tol=1e-4
    )

    result: Dict[str, Any] = {
        "source": "Open-Meteo Forecast API",
        "source_url": OPEN_METEO_FORECAST_URL,
        "status": "ok" if (et0_complete and precip_complete) else "incomplete_forecast",
        "location": {
            "name": DEFAULT_LOCATION_NAME if is_default_loc else "Custom Farm Location",
            "is_default_dataset_location": is_default_loc,
            "latitude": float(payload.get("latitude", latitude)),
            "longitude": float(payload.get("longitude", longitude)),
            "elevation_m": resolved_elev,
            "timezone": payload.get("timezone", timezone_param),
            "timezone_abbreviation": payload.get("timezone_abbreviation"),
            "utc_offset_seconds": utc_offset,
        },
        "window": {
            "start_time": records[0]["time"] if records else None,
            "end_time": records[-1]["time"] if records else None,
            "hours_received": len(records),
            "expected_hours": EXPECTED_FORECAST_HOURS,
            "is_complete_24h": is_complete_24h,
        },
        "units": {
            "temperature_2m": "°C",
            "relative_humidity_2m": "%",
            "wind_speed_10m": "km/h",
            "shortwave_radiation": "W/m²",
            "precipitation": "mm",
            "et0_fao_evapotranspiration": "mm",
        },
        "summary_24h": {
            "total_et0_24h_mm": round(sum(et0_vals), 4) if et0_complete else None,
            "total_precipitation_24h_mm": round(sum(precip_vals), 4) if precip_complete else None,
            "temp_min_c": round(min(temp_vals), 2) if temp_vals else None,
            "temp_max_c": round(max(temp_vals), 2) if temp_vals else None,
            "rh_min_pct": round(min(rh_vals), 2) if rh_vals else None,
            "rh_max_pct": round(max(rh_vals), 2) if rh_vals else None,
            "wind_speed_10m_mean_kmh": round(sum(wind_vals) / len(wind_vals), 2) if wind_vals else None,
            "shortwave_radiation_mean_wm2": round(sum(rad_vals) / len(rad_vals), 2) if rad_vals else None,
        },
        "warnings": warnings,
        "hourly": records,
    }

    if include_comparison:
        result["et0_method_comparison"] = compare_api_et0_with_local_fao56(
            records,
            latitude=result["location"]["latitude"],
            elevation_m=resolved_elev,
        )

    return result
