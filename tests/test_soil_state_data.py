"""Tests for the soil-state estimation datasets: inputs, leakage rules and chronological splits."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import soil_state_features as sf
from src.data.soil_state_features import (
    COMBINED,
    CURRENT_INPUTS,
    DATASETS,
    EMBARGO,
    MIN_SPLIT_ROWS,
    TARGETS,
    build_dataset_frame,
    build_zone_frame,
    engineer_history_features,
    feature_columns_for,
    get_feature_columns,
    history_feature_names,
    load_dataset,
    load_test,
    load_train_val,
    partition,
    split_label,
)

ROOT = Path(__file__).resolve().parents[1]
CLEAN_ZONE_1 = ROOT / "data/processed/cleaned/zone_1_cleaned.csv"
PHASE5_ZONE_1_TRAIN = ROOT / "data/processed/modeling/regression/zone_1/train.csv"

PLANNED_FEATURES = [
    "weather_temp", "weather_humidity", "weather_rain", "irrigation_duration_minutes",
    "rain_sum_past_1h", "rain_sum_past_6h", "rain_sum_past_24h",
    "irr_min_past_1h", "irr_min_past_4h", "irr_min_past_8h", "irr_min_past_24h",
    "temp_roll_mean_3h", "temp_roll_mean_24h", "humidity_roll_mean_3h", "humidity_roll_mean_24h",
    "hours_since_last_irrigation", "hours_since_last_rain",
]
SOIL_AND_CALENDAR = {
    "soil_moisture", "soil_temperature_0-7cm", "soil_temperature_7-18cm", "ec", "ph",
    "hour", "dayofweek", "month", "dayofyear", "day", "quarter", "day_period",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
}


def test_model_inputs_are_the_four_current_inputs_and_their_history():
    cols = get_feature_columns(False)
    assert cols == PLANNED_FEATURES
    assert cols[:4] == CURRENT_INPUTS
    assert get_feature_columns(True) == PLANNED_FEATURES + ["zone_id"]
    assert feature_columns_for("zone_2") == PLANNED_FEATURES
    assert feature_columns_for(COMBINED)[-1] == "zone_id"
    assert not set(cols) & SOIL_AND_CALENDAR
    assert not [c for c in cols if c.startswith(("sm_", "target_", "legacy_"))]


def test_history_builder_refuses_any_soil_or_calendar_column():
    cleaned = pd.read_csv(CLEAN_ZONE_1, parse_dates=["ts"])
    for extra in ("soil_moisture", "ec", "hour"):
        with pytest.raises(ValueError, match="may be used as inputs"):
            engineer_history_features(cleaned[["ts", *CURRENT_INPUTS, extra]])


def test_history_features_match_the_phase5_definitions():
    ours = build_zone_frame(1).set_index("ts")
    phase5 = pd.read_csv(PHASE5_ZONE_1_TRAIN, parse_dates=["ts"]).set_index("ts")
    shared = [c for c in history_feature_names() if c in phase5.columns]
    assert len(shared) == 10
    common = phase5.index.intersection(ours.index)
    assert len(common) > 1000
    for column in shared:
        np.testing.assert_allclose(
            ours.loc[common, column].to_numpy(dtype=float), phase5.loc[common, column].to_numpy(dtype=float),
            rtol=1e-9, atol=1e-9, equal_nan=True, err_msg=column,
        )


def test_history_features_are_strictly_backward_looking():
    cleaned = pd.read_csv(CLEAN_ZONE_1, parse_dates=["ts"])[["ts", *CURRENT_INPUTS]]
    cutoff = 5000
    altered = cleaned.copy()
    altered.loc[cutoff + 1:, CURRENT_INPUTS] = altered.loc[cutoff + 1:, CURRENT_INPUTS] * 3.0 + 1.0
    before = engineer_history_features(cleaned).iloc[: cutoff + 1]
    after = engineer_history_features(altered).iloc[: cutoff + 1]
    pd.testing.assert_frame_equal(before, after)


@pytest.fixture(scope="module")
def frames():
    return {d: build_dataset_frame(d) for d in DATASETS}


def test_prepared_files_and_metadata_are_written(soil_state_dir):
    for zone in (1, 2, 4, 5):
        assert (soil_state_dir / f"zone_{zone}_features.csv").exists()
    for name in ("split_metadata.json", "target_availability.csv", "feature_description_table.csv"):
        assert (soil_state_dir / name).exists()
    meta = json.loads((soil_state_dir / "split_metadata.json").read_text(encoding="utf-8"))
    assert meta["embargo_hours"] == 24 and meta["train_fraction"] == 0.70
    assert set(meta["datasets"]) == set(DATASETS)
    assert set(meta["datasets"]["zone_1"]) == set(TARGETS)
    assert meta["feature_columns"]["zone"] == PLANNED_FEATURES
    assert meta["feature_columns"][COMBINED] == PLANNED_FEATURES + ["zone_id"]


def test_prepared_zone_file_equals_in_memory_build(soil_state_dir):
    saved = load_dataset("zone_4")
    fresh = build_dataset_frame("zone_4")
    assert list(saved.columns) == list(fresh.columns)
    np.testing.assert_allclose(
        saved.drop(columns="ts").to_numpy(dtype=float), fresh.drop(columns="ts").to_numpy(dtype=float),
        rtol=1e-9, atol=1e-9, equal_nan=True,
    )


@pytest.mark.parametrize("dataset,target", list(itertools.product(DATASETS, TARGETS)))
def test_every_target_is_split_chronologically_with_a_24h_embargo(soil_state_dir, frames, dataset, target):
    info = sf.get_split_info(dataset, target)
    bounds = sf._bounds_from_json(info)
    assert bounds["val_floor"] - bounds["train_end"] == EMBARGO
    assert bounds["test_floor"] - bounds["val_end"] == EMBARGO
    parts = partition(frames[dataset], f"target_{target}", bounds)
    train, val, test = parts["train"], parts["val"], parts["test"]
    for part in (train, val, test):
        assert len(part) >= MIN_SPLIT_ROWS
        assert part[f"target_{target}"].notna().all()
    assert train["ts"].max() <= bounds["train_end"]
    assert val["ts"].min() > bounds["train_end"] + EMBARGO
    assert test["ts"].min() > val["ts"].max() + EMBARGO
    valid = int(frames[dataset][f"target_{target}"].notna().sum())
    assert abs(len(train) / valid - 0.70) < 0.01
    assert abs(len(val) - len(test)) / max(len(val), len(test)) < 0.15
    assert (info["train_rows"], info["val_rows"], info["test_rows"]) == (len(train), len(val), len(test))
    assert info["status"] == "ok"


@pytest.mark.parametrize("target", list(TARGETS))
def test_combined_split_never_separates_a_timestamp(soil_state_dir, frames, target):
    bounds = sf._bounds_from_json(sf.get_split_info(COMBINED, target))
    parts = partition(frames[COMBINED], f"target_{target}", bounds)
    stamps = {name: set(part["ts"]) for name, part in parts.items()}
    assert not (stamps["train"] & stamps["val"]) and not (stamps["val"] & stamps["test"]) and not (stamps["train"] & stamps["test"])


def test_ec_stays_estimable_in_zones_with_late_season_gaps(soil_state_dir, frames):
    for zone in (2, 5):
        info = sf.get_split_info(f"zone_{zone}", "ec")
        moisture = sf.get_split_info(f"zone_{zone}", "soil_moisture")
        assert info["val_rows"] >= 1000 and info["test_rows"] >= 1000
        last_valid = frames[f"zone_{zone}"].loc[frames[f"zone_{zone}"]["target_ec"].notna(), "ts"].max()
        assert pd.Timestamp(info["test_end"]) <= last_valid
        assert pd.Timestamp(info["train_end"]) < pd.Timestamp(moisture["train_end"])  # boundaries follow the valid rows of each target


def test_loaders_never_return_test_rows_and_use_only_allowed_columns(soil_state_dir):
    for dataset, target in (("zone_2", "ec"), ("combined_all_zones", "soil_temp_0_7cm"), ("zone_5", "soil_moisture")):
        bounds = sf._bounds_from_json(sf.get_split_info(dataset, target))
        (X_tr, y_tr, m_tr), (X_va, y_va, m_va) = load_train_val(dataset, target)
        assert list(X_tr.columns) == feature_columns_for(dataset) == list(X_va.columns)
        assert m_tr["ts"].max() <= bounds["train_end"] and m_va["ts"].max() <= bounds["val_end"]
        assert m_va["ts"].min() > bounds["val_floor"] - pd.Timedelta(seconds=1)
        assert y_tr.notna().all() and y_va.notna().all()
        X_te, y_te, m_te = load_test(dataset, target)
        assert m_te["ts"].min() > bounds["test_floor"] and y_te.notna().all()
        assert set(m_tr["zone_id"]) <= {1, 2, 4, 5}
        if dataset == COMBINED:
            assert set(m_tr["zone_id"]) == {1, 2, 4, 5}
        else:
            assert set(m_tr["zone_id"]) == {int(dataset.split("_")[1])}


def test_split_labels_follow_the_boundaries(soil_state_dir):
    bounds = sf._bounds_from_json(sf.get_split_info("zone_4", "soil_moisture"))
    assert split_label("zone_4", "soil_moisture", bounds["train_end"]) == "train"
    assert split_label("zone_4", "soil_moisture", bounds["train_end"] + pd.Timedelta(hours=12)) == "embargo"
    assert split_label("zone_4", "soil_moisture", bounds["val_end"]) == "val"
    assert split_label("zone_4", "soil_moisture", bounds["test_floor"] + pd.Timedelta(minutes=10)) == "test"


def test_training_means_in_metadata_match_the_training_rows(soil_state_dir):
    (_, y_tr, m_tr), _ = load_train_val("combined_all_zones", "ph")
    info = sf.get_split_info("combined_all_zones", "ph")
    assert info["train_mean"] == pytest.approx(float(y_tr.mean()), abs=1e-5)
    for zone, mean in info["train_mean_by_zone"].items():
        assert mean == pytest.approx(float(y_tr[m_tr["zone_id"] == int(zone)].mean()), abs=1e-5)
