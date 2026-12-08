"""Phase 5: Leakage-free, gap-aware feature engineering for Smart Irrigation.

All functions in this module operate strictly backward in time (t <= ts)
and respect irregular timestamp gaps. No machine learning models are trained
here, and original cleaned datasets are never modified.
"""
from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

ACTIVE_ZONES: List[int] = [1, 2, 4, 5]
EXCLUDED_ZONES: List[int] = [3]
FLOW_L_PER_MIN: float = 1.1
LAG_TOLERANCE = pd.Timedelta("10min")

# Lag definitions: (feature_suffix, lag_timedelta)
SM_LAGS: List[Tuple[str, pd.Timedelta]] = [
    ("1h", pd.Timedelta("1h")),
    ("3h", pd.Timedelta("3h")),
    ("6h", pd.Timedelta("6h")),
    ("12h", pd.Timedelta("12h")),
    ("24h", pd.Timedelta("24h")),
]

# Rolling window definitions: (suffix, window_str, min_periods)
# min_periods = 50% of nominal 10-min slots in the window
SM_ROLL_WINDOWS: List[Tuple[str, str, int]] = [
    ("3h", "3h", 9),
    ("6h", "6h", 18),
    ("24h", "24h", 72),
]

IRR_SUM_WINDOWS: List[Tuple[str, str, int]] = [
    ("1h", "1h", 3),
    ("4h", "4h", 12),
    ("24h", "24h", 72),
]

RAIN_SUM_WINDOWS: List[Tuple[str, str, int]] = [
    ("1h", "1h", 3),
    ("6h", "6h", 18),
    ("24h", "24h", 72),
]

WEATHER_ROLL_WINDOWS: List[Tuple[str, str, int]] = [
    ("24h", "24h", 72),
]


def classify_raw_columns() -> Dict[str, List[str]]:
    """Classify all columns present in cleaned feature and target files."""
    return {
        "identifier": ["ts"],
        "soil_measurements": [
            "soil_moisture",
            "soil_temperature_0-7cm",
            "soil_temperature_7-18cm",
            "ec",
            "ph",
        ],
        "weather_measurements": [
            "weather_temp",
            "weather_humidity",
            "weather_rain",
            "weather_pressure",
            "weather_wind_speed",
            "weather_radiation",
        ],
        "irrigation_measurements": [
            "irrigation_duration_minutes",
            "water_vol_past_4h",  # defective row-based rolling in raw; excluded from X
        ],
        "time_features_raw": [
            "month",
            "day",
            "hour",
            "day_period",
            "quarter",
        ],
        "quality_flags": [
            "ec_flag",
            "ph_flag",
            "soil_moisture_flag",
            "ec_zero_kept_flag",
            "sm_zero_kept_flag",
            "gap_prev_min",
            "long_missing_period_flag",
        ],
        "target_columns_primary": [
            "target_sm_24h_point",
            "target_sm_24h_mean",
        ],
        "target_columns_auxiliary_and_legacy": [
            "target_ts_24h",
            "target_offset_min",
            "target_sm_delta_24h",
            "n_valid_sm_next_24h",
            "irrigation_min_next_24h_UNVERIFIED",
            "legacy_target_point_24h",
            "legacy_target_mean_24h",
            "legacy_water_vol_to_24h",
            "legacy_real_moisture_delta",
        ],
    }


def engineer_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create calendar and cyclical time encodings from `ts`."""
    out = df.copy()
    ts = out["ts"]
    out["hour"] = ts.dt.hour.astype(np.int64)
    out["dayofweek"] = ts.dt.dayofweek.astype(np.int64)
    out["month"] = ts.dt.month.astype(np.int64)
    out["dayofyear"] = ts.dt.dayofyear.astype(np.int64)

    # Cyclical encodings (hour: 24, dayofweek: 7, dayofyear: 365.25)
    hour_frac = ts.dt.hour + ts.dt.minute / 60.0
    out["hour_sin"] = np.sin(2.0 * np.pi * hour_frac / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour_frac / 24.0)

    out["dow_sin"] = np.sin(2.0 * np.pi * out["dayofweek"] / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * out["dayofweek"] / 7.0)

    out["doy_sin"] = np.sin(2.0 * np.pi * out["dayofyear"] / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * out["dayofyear"] / 365.25)
    return out


def _exact_backward_lag(
    ts_ns: np.ndarray,
    values: np.ndarray,
    lag: pd.Timedelta,
    tol: pd.Timedelta = LAG_TOLERANCE,
) -> np.ndarray:
    """Find valid value closest to `ts - lag` within `+-tol` and strictly <= ts - lag + tol (< ts).

    Returns NaN when no valid observation exists in the matched window (respects gaps).
    """
    n = len(ts_ns)
    out = np.full(n, np.nan, dtype=np.float64)
    lag_ns = lag.value
    tol_ns = tol.value
    valid = ~np.isnan(values)

    for k in range(n):
        target = ts_ns[k] - lag_ns
        # Strictly past: upper bound cannot exceed ts_ns[k] - 1ns
        hi_bound = min(target + tol_ns, ts_ns[k] - 1)
        lo_bound = target - tol_ns
        if hi_bound < lo_bound:
            continue
        j0 = np.searchsorted(ts_ns, lo_bound, side="left")
        j1 = np.searchsorted(ts_ns, hi_bound, side="right")
        best_j = -1
        best_dist = np.iinfo(np.int64).max
        for j in range(j0, j1):
            if valid[j]:
                d = abs(ts_ns[j] - target)
                if d < best_dist:
                    best_dist = d
                    best_j = j
        if best_j >= 0:
            out[k] = values[best_j]
    return out


def engineer_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute gap-aware timestamp-matched soil moisture lags and differences."""
    out = df.copy()
    ts_ns = out["ts"].astype("int64").values
    sm = out["soil_moisture"].to_numpy(dtype=np.float64)

    for suffix, lag_td in SM_LAGS:
        lag_col = f"sm_lag_{suffix}"
        diff_col = f"sm_diff_{suffix}"
        lag_vals = _exact_backward_lag(ts_ns, sm, lag_td, LAG_TOLERANCE)
        out[lag_col] = lag_vals
        out[diff_col] = sm - lag_vals
    return out


def _hours_since_last_event(ts: pd.Series, event_mask: pd.Series) -> np.ndarray:
    """Strictly backward-looking hours since the most recent True in `event_mask`.

    At an event timestamp itself, returns 0.0. Before any event has occurred, returns NaN.
    """
    event_ts = ts.where(event_mask)
    last_event_ts = event_ts.ffill()
    return (ts - last_event_ts).dt.total_seconds().div(3600.0).to_numpy(dtype=np.float64)


def engineer_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute true time-based backward-looking rolling features (closed='both' on (ts-W, ts]).

    Uses min_periods >= 50% of nominal 10-minute slots so long logger gaps do not
    produce misleading rolling statistics or false-zero cumulative sums.
    """
    out = df.copy()
    indexed = out.set_index("ts")

    # Soil moisture rolling mean & std
    for suffix, win, min_p in SM_ROLL_WINDOWS:
        r = indexed["soil_moisture"].rolling(win, min_periods=min_p)
        out[f"sm_roll_mean_{suffix}"] = r.mean().to_numpy(dtype=np.float64)
        out[f"sm_roll_std_{suffix}"] = r.std(ddof=1).to_numpy(dtype=np.float64)

    # Irrigation cumulative minutes (replaces defective row-based water_vol_past_4h)
    for suffix, win, min_p in IRR_SUM_WINDOWS:
        r = indexed["irrigation_duration_minutes"].rolling(win, min_periods=min_p)
        out[f"irr_min_past_{suffix}"] = r.sum().to_numpy(dtype=np.float64)

    # Estimated irrigation water volume over past 4h (kept for audit/reference; collinear with irr_min_past_4h)
    out["irr_vol_past_4h_est"] = out["irr_min_past_4h"] * FLOW_L_PER_MIN

    # Rainfall cumulative sums
    for suffix, win, min_p in RAIN_SUM_WINDOWS:
        r = indexed["weather_rain"].rolling(win, min_periods=min_p)
        out[f"rain_sum_past_{suffix}"] = r.sum().to_numpy(dtype=np.float64)

    # Weather 24h rolling means
    for suffix, win, min_p in WEATHER_ROLL_WINDOWS:
        out[f"temp_roll_mean_{suffix}"] = (
            indexed["weather_temp"].rolling(win, min_periods=min_p).mean().to_numpy(dtype=np.float64)
        )
        out[f"humidity_roll_mean_{suffix}"] = (
            indexed["weather_humidity"].rolling(win, min_periods=min_p).mean().to_numpy(dtype=np.float64)
        )
        out[f"radiation_roll_mean_{suffix}"] = (
            indexed["weather_radiation"].rolling(win, min_periods=min_p).mean().to_numpy(dtype=np.float64)
        )

    # Time since last irrigation / rain event
    out["hours_since_last_irrigation"] = _hours_since_last_event(
        out["ts"], out["irrigation_duration_minutes"] > 0
    )
    out["hours_since_last_rain"] = _hours_since_last_event(
        out["ts"], out["weather_rain"] > 0
    )
    return out


def build_zone_features(df: pd.DataFrame, zone_id: int | None = None) -> pd.DataFrame:
    """Run full leakage-free feature engineering pipeline on one zone's cleaned DataFrame."""
    if not df["ts"].is_monotonic_increasing:
        raise ValueError("Input DataFrame must be sorted chronologically by `ts`.")
    if df["ts"].duplicated().any():
        raise ValueError("Input DataFrame contains duplicate timestamps.")

    out = engineer_time_features(df)
    out = engineer_lag_features(out)
    out = engineer_rolling_features(out)
    if zone_id is not None:
        out["zone_id"] = int(zone_id)
    return out


def get_regression_feature_columns(include_ec: bool = True, include_zone_id: bool = False) -> List[str]:
    """Return ordered list of input feature columns for regression."""
    cols = [
        # Instantaneous soil measurements
        "soil_moisture",
        "soil_temperature_0-7cm",
        "soil_temperature_7-18cm",
        "ph",
    ]
    if include_ec:
        cols.append("ec")

    # Instantaneous weather measurements (shared across zones at matching timestamps)
    cols.extend([
        "weather_temp",
        "weather_humidity",
        "weather_rain",
        "weather_pressure",
        "weather_wind_speed",
        "weather_radiation",
        # Instantaneous irrigation
        "irrigation_duration_minutes",
        # Calendar & cyclical time features
        "hour",
        "dayofweek",
        "month",
        "dayofyear",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "doy_sin",
        "doy_cos",
        # Gap-aware soil moisture lags & changes
        "sm_lag_1h",
        "sm_lag_3h",
        "sm_lag_6h",
        "sm_lag_12h",
        "sm_lag_24h",
        "sm_diff_1h",
        "sm_diff_3h",
        "sm_diff_6h",
        "sm_diff_12h",
        "sm_diff_24h",
        # Time-based backward rolling soil moisture stats
        "sm_roll_mean_3h",
        "sm_roll_std_3h",
        "sm_roll_mean_6h",
        "sm_roll_std_6h",
        "sm_roll_mean_24h",
        "sm_roll_std_24h",
        # Time-based backward irrigation & rain sums
        "irr_min_past_1h",
        "irr_min_past_4h",
        "irr_min_past_24h",
        "rain_sum_past_1h",
        "rain_sum_past_6h",
        "rain_sum_past_24h",
        # Time-based backward weather rolling means
        "temp_roll_mean_24h",
        "humidity_roll_mean_24h",
        "radiation_roll_mean_24h",
        # Recency of moisture inputs
        "hours_since_last_irrigation",
        "hours_since_last_rain",
    ])
    if include_zone_id:
        cols.append("zone_id")
    return cols


def get_clustering_feature_columns(include_ec: bool = True) -> List[str]:
    """Return ordered list of features for K-Means clustering (no targets, no IDs)."""
    cols = [
        "soil_moisture",
        "soil_temperature_0-7cm",
        "soil_temperature_7-18cm",
        "ph",
    ]
    if include_ec:
        cols.append("ec")
    cols.extend([
        "weather_temp",
        "weather_humidity",
        "weather_rain",
        "weather_pressure",
        "weather_wind_speed",
        "weather_radiation",
        "irrigation_duration_minutes",
        "irr_min_past_4h",
        "rain_sum_past_24h",
        "hour_sin",
        "hour_cos",
        "doy_sin",
        "doy_cos",
    ])
    return cols


def get_feature_catalog() -> pd.DataFrame:
    """Build the comprehensive Phase 5 feature description table."""
    reg_with_ec = set(get_regression_feature_columns(include_ec=True, include_zone_id=True))
    clust_with_ec = set(get_clustering_feature_columns(include_ec=True))

    rows = [
        # Identifiers & metadata
        ("ts", "Observation timestamp (UTC/local aligned 10-min grid)", "datetime64[ns]", "cleaned: ts", False, False, "Identifier only; used for chronological split and alignment, never as numeric feature."),
        ("zone_id", "Active zone identifier (1, 2, 4, 5)", "int64", "metadata: zone_id", True, False, "Included only in combined multi-zone regression; excluded from clustering."),
        # Soil
        ("soil_moisture", "Volumetric soil moisture (%)", "float64", "cleaned: soil_moisture", True, True, "Zone 5 has 441 NaNs (3.73%) from sensor outages; Zone 4 has 260 readings at 100% saturation."),
        ("soil_temperature_0-7cm", "Soil temperature at 0-7 cm depth (C)", "float64", "cleaned: soil_temperature_0-7cm", True, True, "Shared across zones at matching timestamps."),
        ("soil_temperature_7-18cm", "Soil temperature at 7-18 cm depth (C)", "float64", "cleaned: soil_temperature_7-18cm", True, True, "Shared across zones at matching timestamps."),
        ("ec", "Soil electrical conductivity (uS/cm)", "float64", "cleaned: ec", True, True, "Substantial missingness in Zone 2 (32.9%, 100% of val/test) and Zone 5 (20.0%, 100% of test). Evaluated in with-EC vs without-EC comparisons."),
        ("ph", "Soil pH", "float64", "cleaned: ph", True, True, "Zone 5 has 33 NaNs (0.28%) and 12 flagged low-pH fertigation readings (ph_flag=3)."),
        # Weather
        ("weather_temp", "Air temperature (C)", "float64", "cleaned: weather_temp", True, True, "Shared weather source across all zones at matching timestamps."),
        ("weather_humidity", "Relative humidity (%)", "float64", "cleaned: weather_humidity", True, True, "Shared weather source across all zones at matching timestamps."),
        ("weather_rain", "Precipitation in 10-min slot (mm)", "float64", "cleaned: weather_rain", True, True, "Zero-inflated (>90% zeros); shared weather source across zones."),
        ("weather_pressure", "Atmospheric pressure (hPa)", "float64", "cleaned: weather_pressure", True, True, "Shared weather source across zones."),
        ("weather_wind_speed", "Wind speed (m/s)", "float64", "cleaned: weather_wind_speed", True, True, "Shared weather source across zones."),
        ("weather_radiation", "Solar radiation (W/m2)", "float64", "cleaned: weather_radiation", True, True, "Shared weather source across zones."),
        # Irrigation
        ("irrigation_duration_minutes", "Active irrigation minutes in 10-min slot (0-10)", "int64", "cleaned: irrigation_duration_minutes", True, True, "Zero-inflated; actuator log."),
        ("water_vol_past_4h", "Raw 24-row rolling water volume (DEFECTIVE)", "float64", "cleaned: water_vol_past_4h", False, False, "EXCLUDED: computed over 24 rows instead of 4h timestamps, carrying stale values across multi-day gaps. Replaced by irr_min_past_4h."),
        ("irr_vol_past_4h_est", "Estimated irrigation volume in past 4h (L)", "float64", "irr_min_past_4h * 1.1", False, False, "Excluded from X to avoid exact collinearity with irr_min_past_4h; volume is estimated (duration * 1.1 L/min), not metered."),
        # Raw time excluded
        ("day", "Day of month (1-31)", "int64", "cleaned: day", False, False, "Excluded: non-informative calendar artifact for soil moisture."),
        ("day_period", "Coarse 4-bin time of day (0-3)", "int64", "cleaned: day_period", False, False, "Excluded: superseded by continuous cyclical hour_sin/hour_cos and hour."),
        ("quarter", "Calendar quarter (1-3)", "int64", "cleaned: quarter", False, False, "Excluded: coarse proxy superseded by month and cyclical dayofyear."),
        # Engineered time
        ("hour", "Hour of day (0-23)", "int64", "ts.dt.hour", True, False, "Retained for tree models; cyclical hour_sin/cos preferred for linear/distance models."),
        ("dayofweek", "Day of week (0=Mon..6=Sun)", "int64", "ts.dt.dayofweek", True, False, "Captures weekly operational irrigation schedules."),
        ("month", "Calendar month (2-9)", "int64", "ts.dt.month", True, False, "Captures seasonal regime; note Test is late Aug-Sep."),
        ("dayofyear", "Day of year (42-266)", "int64", "ts.dt.dayofyear", True, False, "Monotonic seasonal index within single-year span; watch extrapolation in linear models."),
        ("hour_sin", "Sine of fractional hour (period 24h)", "float64", "sin(2*pi*(hour + min/60)/24)", True, True, "Continuous diurnal phase."),
        ("hour_cos", "Cosine of fractional hour (period 24h)", "float64", "cos(2*pi*(hour + min/60)/24)", True, True, "Continuous diurnal phase."),
        ("dow_sin", "Sine of day of week (period 7d)", "float64", "sin(2*pi*dayofweek/7)", True, False, "Continuous weekly phase."),
        ("dow_cos", "Cosine of day of week (period 7d)", "float64", "cos(2*pi*dayofweek/7)", True, False, "Continuous weekly phase."),
        ("doy_sin", "Sine of day of year (period 365.25d)", "float64", "sin(2*pi*dayofyear/365.25)", True, True, "Continuous seasonal phase."),
        ("doy_cos", "Cosine of day of year (period 365.25d)", "float64", "cos(2*pi*dayofyear/365.25)", True, True, "Continuous seasonal phase."),
    ]

    # Lags & diffs
    for suffix, _ in SM_LAGS:
        rows.append((
            f"sm_lag_{suffix}",
            f"Soil moisture {suffix} prior (matched within +-10 min)",
            "float64",
            f"exact timestamp match at ts - {suffix} (+-10 min)",
            True,
            False,
            "NaN when no valid reading exists within +-10 min of ts - lag (respects gaps).",
        ))
        rows.append((
            f"sm_diff_{suffix}",
            f"Soil moisture change over past {suffix}",
            "float64",
            f"soil_moisture - sm_lag_{suffix}",
            True,
            False,
            "NaN if either current or lagged soil moisture is missing.",
        ))

    # Rolling SM
    for suffix, win, min_p in SM_ROLL_WINDOWS:
        rows.append((
            f"sm_roll_mean_{suffix}",
            f"Backward {suffix} rolling mean of soil moisture",
            "float64",
            f"rolling('{win}', min_periods={min_p}).mean() on ts",
            True,
            False,
            f"Requires >= {min_p} valid readings in ({win}] window; NaN across sparse/missing segments.",
        ))
        rows.append((
            f"sm_roll_std_{suffix}",
            f"Backward {suffix} rolling std of soil moisture",
            "float64",
            f"rolling('{win}', min_periods={min_p}).std() on ts",
            True,
            False,
            f"Requires >= {min_p} valid readings in ({win}] window; measures recent volatility.",
        ))

    # Rolling irrigation
    for suffix, win, min_p in IRR_SUM_WINDOWS:
        rows.append((
            f"irr_min_past_{suffix}",
            f"Cumulative irrigation minutes in past {suffix}",
            "float64",
            f"rolling('{win}', min_periods={min_p}).sum() on ts",
            True,
            suffix == "4h",
            f"Time-based window (replaces row-based water_vol_past_4h); NaN if < {min_p} records in window.",
        ))

    # Rolling rain
    for suffix, win, min_p in RAIN_SUM_WINDOWS:
        rows.append((
            f"rain_sum_past_{suffix}",
            f"Cumulative rainfall (mm) in past {suffix}",
            "float64",
            f"rolling('{win}', min_periods={min_p}).sum() on ts",
            True,
            suffix == "24h",
            f"Time-based window; NaN if < {min_p} records in window. Shared weather source.",
        ))

    # Rolling weather
    for wcol, label in [
        ("temp", "air temperature"),
        ("humidity", "relative humidity"),
        ("radiation", "solar radiation"),
    ]:
        rows.append((
            f"{wcol}_roll_mean_24h",
            f"Backward 24h rolling mean of {label}",
            "float64",
            f"weather_{wcol}.rolling('24h', min_periods=72).mean()",
            True,
            False,
            "Requires >= 72 records in past 24h; shared weather source.",
        ))

    rows.extend([
        ("hours_since_last_irrigation", "Hours elapsed since last positive irrigation record", "float64", "(ts - last_irr_ts) / 3600", True, False, "Strictly backward-looking; NaN before first observed irrigation."),
        ("hours_since_last_rain", "Hours elapsed since last positive rainfall record", "float64", "(ts - last_rain_ts) / 3600", True, False, "Strictly backward-looking; NaN before first observed rain."),
        # Quality flags (metadata only)
        ("ec_flag", "EC quality flag (0=orig, 1=NaN, 2=interp<=30m, 3=suspicious)", "int64", "cleaned: ec_flag", False, False, "Metadata/audit flag; excluded from model X."),
        ("ph_flag", "pH quality flag (0=orig, 1=NaN, 2=interp<=30m, 3=suspicious)", "int64", "cleaned: ph_flag", False, False, "Metadata/audit flag; excluded from model X."),
        ("soil_moisture_flag", "Soil moisture quality flag (0=orig, 1=NaN, 3=suspicious)", "int64", "cleaned: soil_moisture_flag", False, False, "Metadata/audit flag; excluded from model X."),
        ("ec_zero_kept_flag", "Indicator for short EC==0 runs retained", "int64", "cleaned: ec_zero_kept_flag", False, False, "Metadata/audit flag; excluded from model X."),
        ("sm_zero_kept_flag", "Indicator for dry-soil SM==0 readings retained", "int64", "cleaned: sm_zero_kept_flag", False, False, "Metadata/audit flag; excluded from model X."),
        ("gap_prev_min", "Minutes since previous observation", "float64", "cleaned: gap_prev_min", False, False, "Metadata/audit flag; excluded from model X."),
        ("long_missing_period_flag", "Indicator for gap > 30 min or >= 6 NaN outage", "int64", "cleaned: long_missing_period_flag", False, False, "Metadata/audit flag; excluded from model X."),
        # Targets (strictly excluded from X)
        ("target_sm_24h_point", "Target: soil moisture closest to ts + 24h (+-10 min)", "float64", "targets: target_sm_24h_point", False, False, "PRIMARY TARGET: strictly excluded from all input features."),
        ("target_sm_24h_mean", "Target: mean soil moisture in (ts, ts + 24h] with full coverage", "float64", "targets: target_sm_24h_mean", False, False, "SECONDARY TARGET: strictly excluded from all input features."),
    ])

    catalog = pd.DataFrame(
        rows,
        columns=[
            "feature_name",
            "description",
            "data_type",
            "source_or_calculation",
            "suitable_for_regression",
            "suitable_for_clustering",
            "leakage_or_quality_notes",
        ],
    )
    # Sanity check against helper lists
    assert set(catalog.loc[catalog["suitable_for_regression"], "feature_name"]) == reg_with_ec
    assert set(catalog.loc[catalog["suitable_for_clustering"], "feature_name"]) == clust_with_ec
    return catalog
