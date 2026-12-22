"""Tests of the soil-state web service: availability messages, dashboards, simulator and historical estimation.

Models are tiny ones trained into temporary folders on temporarily prepared data; nothing is read from or
written to reports/phase_8 or data/processed/modeling/soil_state.
"""
from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from app.services import soil_state_service as service
from src.data import soil_state_features as sf
from src.data.soil_state_features import ACTIVE_ZONES, COMBINED, DATASETS, TARGETS, feature_columns_for
from src.models.soil_state import common, predict, trainer
from src.models.soil_state.algorithms import ALGORITHM_KEYS, get_spec

TINY_GRIDS = {
    "linear_regression": [{}],
    "decision_tree": [
        {"max_depth": 3, "min_samples_split": 10, "min_samples_leaf": 5},
        {"max_depth": 6, "min_samples_split": 10, "min_samples_leaf": 5},
    ],
}
COMBINED_TARGETS = ("soil_moisture", "soil_temp_0_7cm")


def tiny_spec(algorithm: str):
    grid = TINY_GRIDS[algorithm]
    return replace(get_spec(algorithm), candidates=lambda: [dict(p) for p in grid], parallel_candidates=False)


@pytest.fixture(scope="module")
def models(soil_state_dir, tmp_path_factory):
    """linear_regression on zone_1 (all five targets) and decision_tree on the combined experiment (two targets)."""
    root = tmp_path_factory.mktemp("soil_state_service_models")
    for target in TARGETS:
        trainer.train_one("linear_regression", "zone_1", target, out_root=root, spec=tiny_spec("linear_regression"), n_repeats=2)
    for target in COMBINED_TARGETS:
        trainer.train_one("decision_tree", COMBINED, target, out_root=root, spec=tiny_spec("decision_tree"), n_repeats=2)
    patch = pytest.MonkeyPatch()
    patch.setattr(common, "OUT_DIR", root)
    predict.clear_cache()
    yield root
    patch.undo()
    predict.clear_cache()


@pytest.fixture
def empty_state(tmp_path, monkeypatch):
    """No prepared data and no trained model at all."""
    monkeypatch.setattr(common, "OUT_DIR", tmp_path / "no_models")
    monkeypatch.setattr(sf, "SOIL_STATE_DIR", tmp_path / "no_data")
    monkeypatch.setattr(sf, "SPLIT_METADATA_PATH", tmp_path / "no_data" / "split_metadata.json")
    predict.clear_cache()
    yield
    predict.clear_cache()


def day_with_rows(zone: int, after: str, minimum: int = 50) -> str:
    frame = sf.load_dataset(f"zone_{zone}")
    counts = frame.loc[frame["ts"] >= pd.Timestamp(after), "ts"].dt.normalize().value_counts().sort_index()
    return counts[counts >= minimum].index[0].strftime("%Y-%m-%d")


def assert_json_serialisable(payload) -> None:
    json.dumps(payload, allow_nan=False)


# ------------------------------------------------------------------ nothing trained yet


def test_every_endpoint_explains_how_to_create_the_missing_artifacts(empty_state):
    payloads = [
        service.get_overview(),
        service.get_dashboard("random_forest"),
        service.get_detail("random_forest", "zone_1", "soil_moisture"),
        service.get_comparison(),
        service.get_simulator_schema("random_forest", "zone_1"),
        service.get_scenario("zone_1"),
        service.get_historical("random_forest", "zone_1", 1, "2025-05-01"),
    ]
    for payload in payloads:
        assert payload["available"] is False
        assert payload["message"] == common.MISSING_MESSAGE_TR
        assert payload["commands"] == common.COMMANDS
        assert_json_serialisable(payload)
    assert service.data_ready() is False


def test_overview_describes_the_model_even_before_training(empty_state):
    model = service.get_overview()["model"]
    assert [t["key"] for t in model["targets"]] == list(TARGETS)
    assert [a["key"] for a in model["algorithms"]] == ALGORITHM_KEYS
    assert [f["key"] for f in model["inputs"]] == feature_columns_for(COMBINED)
    assert model["experiments"] == DATASETS
    assert any(str(common.TOLERANCE_RATIO) in line or "1.01" in line for line in model["protocol"])


def test_unknown_names_are_rejected(models):
    with pytest.raises(ValueError):
        service.get_dashboard("lstm")
    with pytest.raises(ValueError):
        service.get_detail("linear_regression", "zone_3", "soil_moisture")
    with pytest.raises(ValueError):
        service.get_detail("linear_regression", "zone_1", "salinity")
    with pytest.raises(ValueError):
        service.get_simulator_schema("linear_regression", "everything")


def test_untrained_combinations_are_reported_unavailable_not_as_errors(models):
    assert service.get_dashboard("catboost")["available"] is False
    assert service.get_detail("catboost", "zone_1", "ph")["available"] is False
    assert service.get_simulator_schema("catboost", "zone_1")["available"] is False
    with pytest.raises(FileNotFoundError):
        service.simulate("catboost", "zone_1", {"weather_temp": 20.0})
    with pytest.raises(FileNotFoundError):
        service.get_historical("catboost", "zone_1", 1, day_with_rows(1, "2025-04-01"))


# ------------------------------------------------------------------ overview, dashboard, detail, comparison


def test_overview_counts_the_trained_models_and_lists_the_splits(models):
    overview = service.get_overview()
    assert overview["available"] is True and overview["data_ready"] is True
    assert overview["coverage"] == {"trained": 5 + len(COMBINED_TARGETS), "total": 150, "tested": 0}
    assert len(overview["splits"]) == len(DATASETS) * len(TARGETS)
    assert {row["status"] for row in overview["splits"]} <= {"ok", "insufficient_validation_rows", "insufficient_test_rows"}
    assert {(row["algorithm"], row["experiment"], row["target"]) for row in overview["best"]} == (
        {("linear_regression", "zone_1", t) for t in TARGETS} | {("decision_tree", COMBINED, t) for t in COMBINED_TARGETS}
    )
    assert_json_serialisable(overview)


def test_dashboard_lists_only_the_models_of_that_algorithm(models):
    dashboard = service.get_dashboard("decision_tree")
    assert dashboard["available"] is True
    assert {(r["experiment"], r["target"]) for r in dashboard["rows"]} == {(COMBINED, t) for t in COMBINED_TARGETS}
    assert dashboard["coverage"] == {"trained": 2, "total": len(DATASETS) * len(TARGETS), "tested": 0}
    for row in dashboard["rows"]:
        assert row["reduced_val_mae"] <= common.TOLERANCE_RATIO * row["full_val_mae"] + 1e-9
        assert row["n_features_selected"] <= row["n_features_full"]
    assert_json_serialisable(dashboard)


def test_detail_exposes_features_importances_elimination_and_validation_series(models):
    detail = service.get_detail("linear_regression", "zone_1", "soil_temp_0_7cm")
    assert detail["available"] is True
    selected = [f["key"] for f in detail["selected_features"]]
    removed = [f["key"] for f in detail["removed_features"]]
    assert selected and set(selected) | set(removed) == set(feature_columns_for("zone_1"))
    assert not set(selected) & set(removed)
    assert all(f["label"] for f in detail["selected_features"] + detail["removed_features"])
    assert {row["feature"] for row in detail["importances"]} == set(feature_columns_for("zone_1"))
    assert {row["feature"] for row in detail["importances"] if row["selected"]} == set(selected)
    assert [row["removed_feature"] for row in detail["elimination"]][: len(removed)] == removed
    assert set(detail["series"]) == {"1"}
    series = detail["series"]["1"]
    assert 0 < len(series["ts"]) <= service.MAX_SERIES_POINTS
    assert len(series["ts"]) == len(series["actual"]) == len(series["estimated"])
    scatter = detail["scatter"]
    assert 0 < len(scatter["actual"]) <= service.MAX_SCATTER_POINTS
    assert len(scatter["actual"]) == len(scatter["estimated"]) == len(scatter["zone_id"])
    assert detail["metrics"]["test"] is None
    assert_json_serialisable(detail)


def test_detail_of_the_combined_experiment_has_one_series_per_zone(models):
    detail = service.get_detail("decision_tree", COMBINED, "soil_moisture")
    assert set(detail["series"]) == {str(z) for z in ACTIVE_ZONES}
    assert set(detail["scatter"]["zone_id"]) == set(ACTIVE_ZONES)
    assert set(detail["metrics"]["val_by_zone"]) == {str(z) for z in ACTIVE_ZONES}


def test_comparison_summarises_which_features_the_models_kept(models):
    comparison = service.get_comparison()
    assert comparison["available"] is True and len(comparison["rows"]) == 5 + len(COMBINED_TARGETS)
    summary = {row["key"]: row for row in comparison["feature_summary"]}
    assert set(summary) == set(TARGETS)
    assert summary["soil_moisture"]["models"] == 2 and summary["ph"]["models"] == 1
    for row in summary.values():
        assert row["mean_selected"] <= row["mean_full"]
        assert all(0 < f["share"] <= 1 and f["count"] <= row["models"] for f in row["features"])
        assert [f["count"] for f in row["features"]] == sorted((f["count"] for f in row["features"]), reverse=True)
    assert_json_serialisable(comparison)


# ------------------------------------------------------------------ simulator


def test_simulator_schema_asks_only_for_the_selected_inputs(models):
    schema = service.get_simulator_schema("linear_regression", "zone_1")
    per_target = predict.selected_features("linear_regression", "zone_1")
    asked = [f["key"] for f in schema["fields"]]
    assert set(asked) == {f for features in per_target.values() for f in features}
    assert asked == [f for f in feature_columns_for("zone_1") if f in set(asked)], "dataset order is kept"
    assert schema["needs_zone"] is False and schema["zones"] == [1]
    for field in schema["fields"]:
        expected = [t for t, features in per_target.items() if field["key"] in features]
        assert field["used_by"] == expected
        assert field["min"] <= field["median"] <= field["max"]
    assert all(t["trained"] for t in schema["targets"])
    assert_json_serialisable(schema)


def test_combined_schema_marks_the_targets_without_a_model(models):
    schema = service.get_simulator_schema("decision_tree", COMBINED)
    assert schema["zones"] == list(ACTIVE_ZONES)
    assert {t["key"] for t in schema["targets"] if t["trained"]} == set(COMBINED_TARGETS)
    assert schema["needs_zone"] == any("zone_id" in t["features"] for t in schema["targets"])


def test_scenario_returns_a_historical_moment_with_its_observed_soil_state(models):
    scenario = service.get_scenario("zone_1", seed=7)
    assert scenario["zone_id"] == 1 and set(scenario["inputs"]) == set(feature_columns_for("zone_1"))
    assert set(scenario["actual"]) == set(TARGETS)
    assert set(scenario["split"].values()) <= {"train", "embargo", "val", "test"}
    assert service.get_scenario("zone_1", seed=7) == scenario, "the random scenario is reproducible"
    again = service.get_scenario("zone_1", timestamp=scenario["timestamp"])
    assert again["timestamp"] == scenario["timestamp"] and again["inputs"] == scenario["inputs"]
    assert_json_serialisable(scenario)


def test_scenario_rejects_unknown_zones_and_moments_without_data(models):
    with pytest.raises(ValueError):
        service.get_scenario("zone_1", zone=3)
    with pytest.raises(ValueError):
        service.get_scenario("zone_1", zone=2)
    with pytest.raises(ValueError):
        service.get_scenario("zone_1", timestamp="2020-01-01 00:00")


def test_simulate_reproduces_the_saved_model_predictions_within_physical_bounds(models):
    scenario = service.get_scenario("zone_1", seed=3)
    result = service.simulate("linear_regression", "zone_1", scenario["inputs"])
    assert [e["key"] for e in result["estimates"]] == list(TARGETS)
    frame = pd.DataFrame([scenario["inputs"]]).astype(float)
    for estimate in result["estimates"]:
        assert estimate["available"] is True
        raw = float(predict.load("linear_regression", "zone_1", estimate["key"]).predict(frame)[0])
        assert estimate["raw_value"] == pytest.approx(raw, abs=1e-3)
        assert estimate["value"] == pytest.approx(service._bounded(estimate["key"], raw)[0], abs=1e-3)
        assert estimate["features"] == predict.selected_features("linear_regression", "zone_1")[estimate["key"]]
    assert_json_serialisable(result)


def test_simulate_flags_missing_and_out_of_range_inputs(models):
    scenario = service.get_scenario("zone_1", seed=3)
    schema = service.get_simulator_schema("linear_regression", "zone_1")
    asked = [f["key"] for f in schema["fields"]]
    inputs = dict(scenario["inputs"])
    inputs[asked[0]] = None
    inputs[asked[-1]] = schema["fields"][-1]["max"] + 1000.0
    result = service.simulate("linear_regression", "zone_1", inputs)
    flagged_missing = {f for e in result["estimates"] for f in e["missing_inputs"]}
    flagged_outside = {f for e in result["estimates"] for f in e["out_of_range"]}
    assert asked[0] in flagged_missing and asked[-1] in flagged_outside
    assert result["warnings"] and all(isinstance(w, str) for w in result["warnings"])


def test_simulate_rejects_unknown_and_non_finite_inputs(models):
    with pytest.raises(ValueError):
        service.simulate("linear_regression", "zone_1", {"soil_moisture": 30.0})
    with pytest.raises(ValueError):
        service.simulate("linear_regression", "zone_1", {"weather_temp": float("inf")})
    with pytest.raises(ValueError):
        service.simulate("linear_regression", "zone_1", {"zone_id": 1.0})


def test_physical_bounds_clip_only_the_targets_that_have_them():
    assert service._bounded("ph", 15.2) == (14.0, True)
    assert service._bounded("soil_moisture", -3.0) == (0.0, True)
    assert service._bounded("soil_moisture", 120.0) == (100.0, True)
    assert service._bounded("ec", -1.0) == (0.0, True)
    assert service._bounded("ec", 2500.0) == (2500.0, False)
    assert service._bounded("soil_temp_0_7cm", -4.0) == (-4.0, False)


def test_combined_simulation_needs_a_zone_and_skips_targets_without_a_model(models):
    scenario = service.get_scenario(COMBINED, zone=2, seed=5)
    assert scenario["zone_id"] == 2 and scenario["inputs"]["zone_id"] == 2
    result = service.simulate("decision_tree", COMBINED, scenario["inputs"], zone_id=2)
    available = {e["key"] for e in result["estimates"] if e["available"]}
    assert available == set(COMBINED_TARGETS)
    assert [e["key"] for e in result["estimates"]] == list(TARGETS)
    inputs = {k: v for k, v in scenario["inputs"].items() if k != "zone_id"}
    with pytest.raises(ValueError):
        service.simulate("decision_tree", COMBINED, inputs)
    with pytest.raises(ValueError):
        service.simulate("decision_tree", COMBINED, inputs, zone_id=3)
    assert_json_serialisable(result)


# ------------------------------------------------------------------ historical estimation


def test_historical_day_compares_estimates_with_observations_and_labels_the_split(models):
    info = sf.get_split_info("zone_1", "soil_moisture")
    date = day_with_rows(1, info["val_start"])
    result = service.get_historical("linear_regression", "zone_1", 1, date)
    assert result["available"] is True and result["date"] == date and result["zone"] == 1
    assert set(result["targets"]) == set(TARGETS) and set(result["summary"]) == set(TARGETS)
    for key, target in result["targets"].items():
        assert target["available"] is True
        n = len(target["ts"])
        assert n == len(target["actual"]) == len(target["estimated"]) == len(target["split"]) > 0
        assert set(target["split"]) <= {"train", "embargo", "val", "test"}
        summary = result["summary"][key]
        assert summary["rows"] == n and sum(summary["partitions"].values()) == n
        valid = [a is not None for a in target["actual"]]
        assert summary["rows_with_actual"] == sum(valid)
        if summary["rows_with_actual"]:
            errors = [abs(a - e) for a, e in zip(target["actual"], target["estimated"]) if a is not None]
            assert summary["mae"] == pytest.approx(float(np.mean(errors)), abs=1e-3)
    assert_json_serialisable(result)


def test_historical_estimates_equal_the_saved_model_predictions(models):
    date = day_with_rows(1, "2025-04-01")
    result = service.get_historical("linear_regression", "zone_1", 1, date)
    frame = sf.load_dataset("zone_1")
    rows = frame[(frame["ts"] >= pd.Timestamp(date)) & (frame["ts"] < pd.Timestamp(date) + pd.Timedelta(days=1))]
    for key in TARGETS:
        direct = predict.load("linear_regression", "zone_1", key).predict(rows)
        np.testing.assert_allclose(result["targets"][key]["estimated"], direct, atol=1e-3)


def test_historical_day_of_the_test_partition_is_labelled_test(models):
    info = sf.get_split_info("zone_1", "soil_moisture")
    date = day_with_rows(1, pd.Timestamp(info["test_floor"]) + pd.Timedelta(days=1))
    summary = service.get_historical("linear_regression", "zone_1", 1, date)["summary"]["soil_moisture"]
    assert summary["dominant_split"] == "test" and summary["partitions"]["test"] == summary["rows"]


def test_historical_combined_model_reports_the_targets_it_has(models):
    date = day_with_rows(2, "2025-04-01")
    result = service.get_historical("decision_tree", COMBINED, 2, date)
    assert {k for k, v in result["targets"].items() if v["available"]} == set(COMBINED_TARGETS)
    assert set(result["summary"]) == set(COMBINED_TARGETS)


def test_historical_rejects_mismatched_zones_bad_dates_and_empty_days(models):
    date = day_with_rows(1, "2025-04-01")
    with pytest.raises(ValueError):
        service.get_historical("linear_regression", "zone_1", 3, date)
    with pytest.raises(ValueError):
        service.get_historical("linear_regression", "zone_1", 2, date)
    with pytest.raises(ValueError):
        service.get_historical("linear_regression", "zone_1", 1, "not-a-date")
    with pytest.raises(ValueError):
        service.get_historical("linear_regression", "zone_1", 1, "2020-01-01")
