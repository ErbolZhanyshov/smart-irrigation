"""Phase 8: features, chronological splits and loaders for the soil-state estimation model.

The model estimates the CURRENT soil state (moisture, soil temperature at two depths, EC, pH) from the
current weather/irrigation inputs and from the recent history of those same four variables. It does
not forecast, and no soil-sensor value and no calendar feature is ever an input.

Leakage rules (enforced here and by tests/test_soil_state_data.py):
  - history features are computed only from `ts` and the four current inputs, strictly backward in time;
  - every target is split chronologically on the rows where THAT target is valid, with a 24 h embargo
    (the longest history window) between train/validation and validation/test;
  - trainers read only `load_train_val`; the test partition is exposed by `load_test`, which only the
    one-time evaluation step may call.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.data.feature_engineering import (
    ACTIVE_ZONES,
    IRR_SUM_WINDOWS,
    RAIN_SUM_WINDOWS,
    WEATHER_ROLL_WINDOWS,
    _hours_since_last_event,
)

ROOT = Path(__file__).resolve().parents[2]
CLEAN_DIR = ROOT / "data/processed/cleaned"
SOIL_STATE_DIR = ROOT / "data/processed/modeling/soil_state"
SPLIT_METADATA_PATH = SOIL_STATE_DIR / "split_metadata.json"

CURRENT_INPUTS: List[str] = ["weather_temp", "weather_humidity", "weather_rain", "irrigation_duration_minutes"]

# target key (used in file names, API paths and the UI) -> column in the cleaned zone files
TARGETS: Dict[str, str] = {
    "soil_moisture": "soil_moisture",
    "soil_temp_0_7cm": "soil_temperature_0-7cm",
    "soil_temp_7_18cm": "soil_temperature_7-18cm",
    "ec": "ec",
    "ph": "ph",
}
TARGET_LABELS: Dict[str, str] = {
    "soil_moisture": "Toprak Nemi (%)",
    "soil_temp_0_7cm": "Toprak Sıcaklığı 0-7 cm (°C)",
    "soil_temp_7_18cm": "Toprak Sıcaklığı 7-18 cm (°C)",
    "ec": "EC",
    "ph": "pH",
}
TARGET_SHORT_LABELS: Dict[str, str] = {
    "soil_moisture": "Toprak Nemi",
    "soil_temp_0_7cm": "Sıcaklık 0-7 cm",
    "soil_temp_7_18cm": "Sıcaklık 7-18 cm",
    "ec": "EC",
    "ph": "pH",
}
TARGET_UNITS: Dict[str, str] = {"soil_moisture": "%", "soil_temp_0_7cm": "°C", "soil_temp_7_18cm": "°C", "ec": "", "ph": ""}

DATASETS: List[str] = ["zone_1", "zone_2", "zone_4", "zone_5", "combined_all_zones"]
COMBINED = "combined_all_zones"

TRAIN_FRACTION = 0.70
EMBARGO = pd.Timedelta(hours=24)  # equals the longest history window, so no val/test feature window reaches into the previous partition
MIN_SPLIT_ROWS = 300  # about two days of 10-minute data; below this a partition cannot tune or evaluate a model
SLOTS_PER_HOUR = 6


def _hours(windows) -> Tuple[int, ...]:
    return tuple(int(w[1].rstrip("h")) for w in windows)


@dataclass(frozen=True)
class HistoryWindows:
    """Window lengths (hours) of the history features; the defaults reuse the Phase 5 definitions."""

    rain_sum_hours: Tuple[int, ...] = _hours(RAIN_SUM_WINDOWS)
    irrigation_sum_hours: Tuple[int, ...] = _hours(IRR_SUM_WINDOWS)
    weather_mean_hours: Tuple[int, ...] = _hours(WEATHER_ROLL_WINDOWS)


DEFAULT_WINDOWS = HistoryWindows(
    irrigation_sum_hours=(1, 4, 8, 24),
    weather_mean_hours=(3, 24),
)
# Wider candidate set used only by the exploratory analysis (EDA phase 5) to justify the window lengths.
EDA_WINDOWS = HistoryWindows(
    rain_sum_hours=(1, 3, 6, 12, 24, 48, 72, 168),
    irrigation_sum_hours=(1, 2, 4, 8, 12, 24, 48, 72, 168),
    weather_mean_hours=(1, 3, 6, 12, 24, 48, 72),
)


def history_feature_names(windows: HistoryWindows = DEFAULT_WINDOWS) -> List[str]:
    names = [f"rain_sum_past_{h}h" for h in windows.rain_sum_hours]
    names += [f"irr_min_past_{h}h" for h in windows.irrigation_sum_hours]
    names += [f"temp_roll_mean_{h}h" for h in windows.weather_mean_hours]
    names += [f"humidity_roll_mean_{h}h" for h in windows.weather_mean_hours]
    return names + ["hours_since_last_irrigation", "hours_since_last_rain"]


def get_feature_columns(include_zone_id: bool = False, windows: HistoryWindows = DEFAULT_WINDOWS) -> List[str]:
    """Ordered model inputs: the four current inputs, their history, and zone_id for the combined experiment only."""
    cols = CURRENT_INPUTS + history_feature_names(windows)
    return cols + ["zone_id"] if include_zone_id else cols


def feature_columns_for(dataset: str, windows: HistoryWindows = DEFAULT_WINDOWS) -> List[str]:
    return get_feature_columns(include_zone_id=dataset == COMBINED, windows=windows)


def engineer_history_features(inputs: pd.DataFrame, windows: HistoryWindows = DEFAULT_WINDOWS) -> pd.DataFrame:
    """Backward-looking history features computed ONLY from `ts` and the four current inputs.

    Rolling windows are time based (ts - W, ts] with min_periods = 50 % of the nominal 10-minute slots, as
    in Phase 5, so logger gaps give NaN instead of misleading sums. Passing any other column is an error:
    that is what keeps soil-sensor values out of the inputs.
    """
    unexpected = set(inputs.columns) - {"ts", *CURRENT_INPUTS}
    if unexpected:
        raise ValueError(f"Only ts and {CURRENT_INPUTS} may be used as inputs; got extra columns {sorted(unexpected)}")
    if not inputs["ts"].is_monotonic_increasing or inputs["ts"].duplicated().any():
        raise ValueError("Input frame must be sorted chronologically with unique timestamps.")

    out = inputs[["ts", *CURRENT_INPUTS]].copy()
    indexed = inputs.set_index("ts")

    def rolled(column: str, hours: int, how: str) -> np.ndarray:
        window = indexed[column].rolling(f"{hours}h", min_periods=max(1, SLOTS_PER_HOUR * hours // 2))
        return getattr(window, how)().to_numpy(dtype=np.float64)

    for h in windows.rain_sum_hours:
        out[f"rain_sum_past_{h}h"] = rolled("weather_rain", h, "sum")
    for h in windows.irrigation_sum_hours:
        out[f"irr_min_past_{h}h"] = rolled("irrigation_duration_minutes", h, "sum")
    for h in windows.weather_mean_hours:
        out[f"temp_roll_mean_{h}h"] = rolled("weather_temp", h, "mean")
        out[f"humidity_roll_mean_{h}h"] = rolled("weather_humidity", h, "mean")
    out["hours_since_last_irrigation"] = _hours_since_last_event(out["ts"], out["irrigation_duration_minutes"] > 0)
    out["hours_since_last_rain"] = _hours_since_last_event(out["ts"], out["weather_rain"] > 0)
    return out


def build_zone_frame(zone: int, windows: HistoryWindows = DEFAULT_WINDOWS) -> pd.DataFrame:
    """Features and the five targets of one cleaned zone file (read-only on the cleaned data)."""
    if zone not in ACTIVE_ZONES:
        raise ValueError(f"Zone {zone} is not an active zone ({ACTIVE_ZONES}).")
    cleaned = pd.read_csv(CLEAN_DIR / f"zone_{zone}_cleaned.csv", parse_dates=["ts"])
    frame = engineer_history_features(cleaned[["ts", *CURRENT_INPUTS]], windows)
    frame.insert(1, "zone_id", int(zone))
    for key, column in TARGETS.items():
        frame[f"target_{key}"] = cleaned[column].to_numpy(dtype=np.float64)
    return frame


def build_dataset_frame(dataset: str, windows: HistoryWindows = DEFAULT_WINDOWS) -> pd.DataFrame:
    """One zone, or all four zones stacked and ordered by (ts, zone_id) for the combined experiment."""
    if dataset == COMBINED:
        frame = pd.concat([build_zone_frame(z, windows) for z in ACTIVE_ZONES], ignore_index=True)
        return frame.sort_values(["ts", "zone_id"]).reset_index(drop=True)
    if not dataset.startswith("zone_"):
        raise ValueError(f"Unknown dataset '{dataset}'. Expected one of {DATASETS}.")
    return build_zone_frame(int(dataset.split("_")[1]), windows)


# ------------------------------------------------------------------ chronological splits


def split_bounds(valid_ts: pd.Series, train_frac: float = TRAIN_FRACTION) -> Dict[str, Any]:
    """Chronological boundaries for one target from the timestamps of its valid rows.

    Duplicated timestamps (combined experiment) are never separated, because every boundary is a
    timestamp and each partition is a timestamp interval. The embargo removes the 24 h after the train
    and validation partitions; validation and test then share the remaining rows about equally.
    """
    ts = pd.Series(pd.to_datetime(valid_ts)).sort_values().reset_index(drop=True)
    n = len(ts)
    if n < 3 * MIN_SPLIT_ROWS:
        raise ValueError(f"Too few valid rows ({n}) to split chronologically.")
    train_end = ts.iloc[int(train_frac * n) - 1]
    val_floor = train_end + EMBARGO
    post = ts[ts > val_floor].reset_index(drop=True)
    rows_per_timestamp = n / ts.nunique()
    embargo_rows = int(round(EMBARGO / pd.Timedelta(minutes=10) * rows_per_timestamp))
    val_len = max(1, (len(post) - embargo_rows) // 2)
    val_end = post.iloc[min(val_len, len(post)) - 1]
    test_floor = val_end + EMBARGO
    return {
        "train_end": train_end,
        "val_floor": val_floor,
        "val_end": val_end,
        "test_floor": test_floor,
    }


def partition(frame: pd.DataFrame, column: str, bounds: Dict[str, Any]) -> Dict[str, pd.DataFrame]:
    """train / val / test rows of `frame` where `column` is valid, using timestamp boundaries."""
    valid = frame[frame[column].notna()]
    return {
        "train": valid[valid["ts"] <= bounds["train_end"]],
        "val": valid[(valid["ts"] > bounds["val_floor"]) & (valid["ts"] <= bounds["val_end"])],
        "test": valid[valid["ts"] > bounds["test_floor"]],
    }


def _bounds_to_json(bounds: Dict[str, Any]) -> Dict[str, str]:
    return {k: pd.Timestamp(v).isoformat() for k, v in bounds.items()}


def _bounds_from_json(raw: Dict[str, str]) -> Dict[str, Any]:
    return {k: pd.Timestamp(raw[k]) for k in ("train_end", "val_floor", "val_end", "test_floor")}


def build_split_metadata(frames: Optional[Dict[str, pd.DataFrame]] = None) -> Dict[str, Any]:
    """Boundaries, row counts and training means for every (dataset, target) pair."""
    frames = frames or {d: build_dataset_frame(d) for d in DATASETS}
    datasets: Dict[str, Any] = {}
    for dataset, frame in frames.items():
        per_target: Dict[str, Any] = {}
        for key in TARGETS:
            column = f"target_{key}"
            valid = frame[frame[column].notna()]
            bounds = split_bounds(valid["ts"])
            parts = partition(frame, column, bounds)
            counts = {name: int(len(part)) for name, part in parts.items()}
            status = "ok"
            if counts["val"] < MIN_SPLIT_ROWS:
                status = "insufficient_validation_rows"
            elif counts["test"] < MIN_SPLIT_ROWS:
                status = "insufficient_test_rows"
            train = parts["train"]
            per_target[key] = {
                **_bounds_to_json(bounds),
                "valid_rows": int(len(valid)),
                "train_rows": counts["train"],
                "val_rows": counts["val"],
                "test_rows": counts["test"],
                "train_start": pd.Timestamp(train["ts"].min()).isoformat(),
                "val_start": pd.Timestamp(parts["val"]["ts"].min()).isoformat() if counts["val"] else None,
                "test_start": pd.Timestamp(parts["test"]["ts"].min()).isoformat() if counts["test"] else None,
                "test_end": pd.Timestamp(parts["test"]["ts"].max()).isoformat() if counts["test"] else None,
                "train_mean": round(float(train[column].mean()), 6),
                "train_mean_by_zone": {
                    str(int(z)): round(float(v), 6) for z, v in train.groupby("zone_id")[column].mean().items()
                },
                "status": status,
            }
        datasets[dataset] = per_target
    return {
        "train_fraction": TRAIN_FRACTION,
        "embargo_hours": int(EMBARGO / pd.Timedelta(hours=1)),
        "min_split_rows": MIN_SPLIT_ROWS,
        "targets": TARGETS,
        "feature_columns": {
            "zone": get_feature_columns(False),
            "combined_all_zones": get_feature_columns(True),
        },
        "datasets": datasets,
    }


# ------------------------------------------------------------------ loaders


def zone_features_path(zone: int) -> Path:
    return SOIL_STATE_DIR / f"zone_{zone}_features.csv"


def load_dataset(dataset: str) -> pd.DataFrame:
    """Prepared feature table (all partitions; use `load_train_val` / `load_test` for modelling)."""
    if dataset == COMBINED:
        frame = pd.concat([load_dataset(f"zone_{z}") for z in ACTIVE_ZONES], ignore_index=True)
        return frame.sort_values(["ts", "zone_id"]).reset_index(drop=True)
    zone = int(dataset.split("_")[1])
    return pd.read_csv(zone_features_path(zone), parse_dates=["ts"])


def load_split_metadata() -> Dict[str, Any]:
    with open(SPLIT_METADATA_PATH, encoding="utf-8") as f:
        return json.load(f)


def get_split_info(dataset: str, target: str) -> Dict[str, Any]:
    return load_split_metadata()["datasets"][dataset][target]


def _xy(part: pd.DataFrame, target: str, feature_cols: List[str]) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    meta = part[["ts", "zone_id"]].reset_index(drop=True)
    X = part[feature_cols].reset_index(drop=True)
    y = part[f"target_{target}"].astype(np.float64).reset_index(drop=True)
    return X, y, meta


def load_train_val(
    dataset: str, target: str, feature_cols: Optional[List[str]] = None
) -> Tuple[Tuple[pd.DataFrame, pd.Series, pd.DataFrame], Tuple[pd.DataFrame, pd.Series, pd.DataFrame]]:
    """(X, y, meta) of the train and validation partitions of one target. Never returns test rows."""
    feature_cols = feature_cols or feature_columns_for(dataset)
    frame = load_dataset(dataset)
    bounds = _bounds_from_json(get_split_info(dataset, target))
    parts = partition(frame, f"target_{target}", bounds)
    train, val = parts["train"], parts["val"]
    if len(val) and train["ts"].max() >= val["ts"].min():
        raise ValueError(f"Chronological violation in {dataset}/{target}: train overlaps validation")
    return _xy(train, target, feature_cols), _xy(val, target, feature_cols)


def load_test(dataset: str, target: str, feature_cols: Optional[List[str]] = None):
    """(X, y, meta) of the test partition. Reserved for the one-time evaluation of the final reduced models."""
    feature_cols = feature_cols or feature_columns_for(dataset)
    frame = load_dataset(dataset)
    bounds = _bounds_from_json(get_split_info(dataset, target))
    return _xy(partition(frame, f"target_{target}", bounds)["test"], target, feature_cols)


def split_label(dataset: str, target: str, ts: pd.Timestamp) -> str:
    """'train' | 'embargo' | 'val' | 'test' for a timestamp (used by the historical analysis view)."""
    b = _bounds_from_json(get_split_info(dataset, target))
    ts = pd.Timestamp(ts)
    if ts <= b["train_end"]:
        return "train"
    if ts <= b["val_floor"]:
        return "embargo"
    if ts <= b["val_end"]:
        return "val"
    if ts <= b["test_floor"]:
        return "embargo"
    return "test"
