"""Tests for the soil-state trainers: feature selection, saved artifacts, restore and the one-time test evaluation."""
from __future__ import annotations

import ast
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import soil_state_features as sf
from src.data.soil_state_features import COMBINED, TARGETS, feature_columns_for
from src.models.soil_state import common, evaluate_test, predict, report, restore, selection, trainer
from src.models.soil_state.algorithms import REGISTRY, AlgorithmSpec, get_spec, model_feature_names

ROOT = Path(__file__).resolve().parents[1]
SOIL_OR_CALENDAR = {
    "soil_moisture", "soil_temperature_0-7cm", "soil_temperature_7-18cm", "ec", "ph",
    "hour", "dayofweek", "month", "dayofyear", "hour_sin", "hour_cos", "target_soil_moisture",
}
TINY_GRIDS = {
    "linear_regression": [{}],
    "decision_tree": [
        {"max_depth": 3, "min_samples_split": 10, "min_samples_leaf": 5},
        {"max_depth": 6, "min_samples_split": 10, "min_samples_leaf": 5},
    ],
    "random_forest": [
        {"n_estimators": 8, "max_depth": 6, "min_samples_split": 10, "min_samples_leaf": 5, "max_features": 1.0},
        {"n_estimators": 8, "max_depth": None, "min_samples_split": 10, "min_samples_leaf": 5, "max_features": "sqrt"},
    ],
    "svr": [{"kernel": "linear", "C": 1.0, "epsilon": 0.1}, {"kernel": "rbf", "C": 1.0, "epsilon": 0.1, "gamma": "scale"}],
    "xgboost": [
        {"n_estimators": 30, "max_depth": 3, "learning_rate": 0.1, "subsample": 0.8, "colsample_bytree": 0.8,
         "min_child_weight": 1, "reg_alpha": 0.0, "reg_lambda": 1.0},
        {"n_estimators": 40, "max_depth": 4, "learning_rate": 0.1, "subsample": 1.0, "colsample_bytree": 1.0,
         "min_child_weight": 3, "reg_alpha": 0.0, "reg_lambda": 1.0},
    ],
    "catboost": [
        {"iterations": 30, "depth": 4, "learning_rate": 0.1, "l2_leaf_reg": 3.0, "loss_function": "RMSE"},
        {"iterations": 30, "depth": 4, "learning_rate": 0.1, "l2_leaf_reg": 3.0, "loss_function": "MAE"},
    ],
}
# SVR is only exercised on the small per-zone experiment to keep the suite fast.
CASES = [(a, "zone_1", "soil_temp_0_7cm") for a in TINY_GRIDS] + [
    (a, COMBINED, "soil_moisture") for a in TINY_GRIDS if a != "svr"
]


def tiny_spec(algorithm: str):
    grid = TINY_GRIDS[algorithm]
    return replace(get_spec(algorithm), candidates=lambda: [dict(p) for p in grid], parallel_candidates=False)


@pytest.fixture(scope="module")
def trained(soil_state_dir, tmp_path_factory):
    out = tmp_path_factory.mktemp("soil_state_models")
    metrics = {}
    for algorithm, experiment, target in CASES:
        metrics[(algorithm, experiment, target)] = trainer.train_one(
            algorithm, experiment, target, out_root=out, spec=tiny_spec(algorithm), max_search_rows=800 if algorithm == "svr" else None, n_repeats=2
        )
    return {"root": out, "metrics": metrics}


# ------------------------------------------------------------------ pure selection logic


def test_backward_elimination_stops_at_the_first_removal_that_breaks_the_limit():
    maes = {frozenset("abc"): 1.0, frozenset("ab"): 1.009, frozenset("a"): 1.2}
    selected, removed, log = selection.backward_elimination(lambda cols: maes[frozenset(cols)], ["a", "b", "c", "d"], 1.0)
    assert selected == ["a", "b"] and removed == ["d", "c"]
    assert list(log["removed_feature"]) == ["d", "c", "b"] and list(log["accepted"]) == [True, True, False]
    assert log["ratio_to_full"].iloc[1] == pytest.approx(1.009)


def test_backward_elimination_accepts_exactly_the_limit_and_keeps_at_least_one_feature():
    selected, removed, log = selection.backward_elimination(lambda cols: 1.01, ["a", "b", "c"], 1.0)
    assert selected == ["a"] and removed == ["c", "b"] and log["accepted"].all()
    selected, removed, _ = selection.backward_elimination(lambda cols: 1.0100001, ["a", "b"], 1.0)
    assert selected == ["a", "b"] and removed == []


def test_restore_until_within_tolerance_adds_back_the_most_important_removed_feature_first():
    calls = []

    def evaluate(cols):
        calls.append(list(cols))
        return 1.5 if len(cols) < 3 else 1.0

    kept, pending, info = selection.restore_until_within_tolerance(evaluate, ["a"], ["d", "c", "b"], 1.0)
    assert kept == ["a", "b", "c"] and pending == ["d"] and info["val_mae"] == 1.0
    assert calls == [["a"], ["a", "b"], ["a", "b", "c"]]


class ScriptedModel:
    """Stand-in model whose validation error is scripted by (parameter set, fitted on the subsample?, complete feature set?)."""

    def __init__(self, columns, params, y_val, n_full_rows, n_features, errors):
        self.feature_names_in_ = np.array(list(columns))
        self.name = params["name"]
        self.y_val = np.asarray(y_val, dtype=np.float64)
        self.n_full_rows = n_full_rows
        self.is_full_set = len(columns) == n_features
        self.errors = errors
        self.on_subsample = False

    def fit(self, X, y):
        self.on_subsample = len(X) < self.n_full_rows
        return self

    def predict(self, X):
        if len(X) != len(self.y_val):  # only the validation rows are scripted
            return np.zeros(len(X))
        return self.y_val + self.errors[(self.name, self.on_subsample, self.is_full_set)]


def test_restoring_every_removed_feature_gives_the_full_model_back_so_the_tolerance_still_holds(soil_state_dir, tmp_path):
    (X_tr, _, _), (_, y_va, _) = sf.load_train_val("zone_1", "soil_temp_0_7cm")
    n_features, n_rows = X_tr.shape[1], len(X_tr)
    assert len(y_va) > 100  # the scripted model recognises the validation rows by their number
    errors = {
        ("a", True, True): 1.0, ("a", True, False): 1.005,  # on the search subsample "a" tolerates dropping features
        ("b", True, True): 1.5, ("b", True, False): 0.9,    # "b" wins the brief re-tune on the reduced set ...
        ("a", False, True): 1.0, ("a", False, False): 1.0,
        ("b", False, True): 1.2, ("b", False, False): 1.2,  # ... but is 20 % worse than "a" when fitted on all rows
    }
    spec = AlgorithmSpec(
        "linear_regression", "scripted", "model.joblib",
        candidates=lambda: [{"name": "a"}, {"name": "b"}],
        build=lambda columns, params: ScriptedModel(columns, params, y_va, n_rows, n_features, errors),
    )
    metrics = trainer.train_one("linear_regression", "zone_1", "soil_temp_0_7cm", out_root=tmp_path, spec=spec, max_search_rows=100, n_repeats=1)

    log = pd.read_csv(common.target_dir("linear_regression", "zone_1", "soil_temp_0_7cm", tmp_path) / "elimination_log.csv")
    assert metrics["rows"]["search_is_subsample"]
    assert len(log) == n_features - 1 and log["accepted"].all()  # the subsample search removed all but one feature
    assert metrics["features"]["removed"] == [] and metrics["features"]["n_selected"] == n_features  # the all-rows check restored them
    assert metrics["hyperparameters"]["reduced"] == metrics["hyperparameters"]["full"] == {"name": "a"}
    assert metrics["val_mae_ratio_reduced_to_full"] <= common.TOLERANCE_RATIO


def test_permutation_importance_ranks_the_informative_feature_first_and_is_deterministic():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"signal": rng.normal(size=400), "noise": rng.normal(size=400), "unused": rng.normal(size=400)})
    y = 3.0 * X["signal"] + 0.1 * rng.normal(size=400)

    class Model:
        def predict(self, frame):
            return 3.0 * frame["signal"].to_numpy()

    first = selection.permutation_importance(Model(), X, y, n_repeats=3)
    again = selection.permutation_importance(Model(), X, y, n_repeats=3)
    pd.testing.assert_frame_equal(first, again)
    assert list(first["feature"])[0] == "signal" and first["importance_mean"].iloc[0] > 1.0
    assert first.set_index("feature").loc[["noise", "unused"], "importance_mean"].abs().max() < 1e-9
    assert list(first["rank"]) == [1, 2, 3]


# ------------------------------------------------------------------ trained models


@pytest.mark.parametrize("algorithm,experiment,target", CASES)
def test_selected_features_are_a_subset_of_the_allowed_inputs(trained, algorithm, experiment, target):
    folder = common.target_dir(algorithm, experiment, target, trained["root"])
    info = common.read_json(folder / "selected_features.json")
    allowed = set(feature_columns_for(experiment))
    selected = info["selected_features"]
    assert selected and set(selected) <= allowed and len(selected) == len(set(selected))
    assert selected == [f for f in feature_columns_for(experiment) if f in set(selected)], "feature order follows the dataset"
    assert not set(selected) & SOIL_OR_CALENDAR
    assert ("zone_id" in selected) <= (experiment == COMBINED)
    assert set(info["removed_features"]) | set(selected) == set(info["full_features"]) == allowed


@pytest.mark.parametrize("algorithm,experiment,target", CASES)
def test_reduced_validation_mae_is_within_one_percent_of_the_full_model(trained, algorithm, experiment, target):
    folder = common.target_dir(algorithm, experiment, target, trained["root"])
    metrics = common.read_json(folder / "metrics.json")
    full, reduced = metrics["full"]["val"]["mae"], metrics["reduced"]["val"]["mae"]
    assert reduced <= common.TOLERANCE_RATIO * full + 1e-12
    assert metrics["val_mae_ratio_reduced_to_full"] == pytest.approx(reduced / full)
    predictions = pd.read_csv(folder / "val_predictions.csv")
    recomputed = float(np.mean(np.abs(predictions["y_true"] - predictions["y_pred_reduced"])))
    assert recomputed == pytest.approx(reduced, abs=5e-4)
    assert metrics["test"] is None, "training never evaluates the test split"


@pytest.mark.parametrize("algorithm,experiment,target", CASES)
def test_saved_model_expects_exactly_the_selected_features_and_reproduces_its_predictions(trained, algorithm, experiment, target):
    root = trained["root"]
    folder = common.target_dir(algorithm, experiment, target, root)
    selected = common.read_json(folder / "selected_features.json")["selected_features"]
    assert (folder / get_spec(algorithm).artifact).exists()
    predict.clear_cache()
    loaded = predict.load(algorithm, experiment, target, root)
    assert loaded.features == selected and model_feature_names(loaded.model) == selected
    (X_tr, _, _), (X_va, y_va, m_va) = sf.load_train_val(experiment, target)
    reloaded = loaded.predict(X_va)
    expected = pd.read_csv(folder / "val_predictions.csv")["y_pred_reduced"].to_numpy()
    np.testing.assert_allclose(reloaded, expected, atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="Missing input features"):
        loaded.predict(X_va.drop(columns=[selected[0]]))
    assert predict.required_inputs(algorithm, experiment, root) == [f for f in feature_columns_for(experiment) if any(
        f in common.read_json(common.target_dir(algorithm, experiment, t, root) / "selected_features.json")["selected_features"]
        for t in TARGETS if (common.target_dir(algorithm, experiment, t, root) / "selected_features.json").exists()
    )]


@pytest.mark.parametrize("algorithm,experiment,target", CASES)
def test_elimination_log_and_importances_are_consistent(trained, algorithm, experiment, target):
    folder = common.target_dir(algorithm, experiment, target, trained["root"])
    metrics = common.read_json(folder / "metrics.json")
    log = pd.read_csv(folder / "elimination_log.csv")
    importances = pd.read_csv(folder / "importances.csv")
    allowed = feature_columns_for(experiment)
    assert sorted(importances["feature"]) == sorted(allowed) and list(importances["rank"]) == list(range(1, len(allowed) + 1))
    assert importances["importance_mean"].is_monotonic_decreasing
    if len(log):
        assert log["step"].is_monotonic_increasing
        accepted = log[log["accepted"]]
        assert (accepted["ratio_to_full"] <= common.TOLERANCE_RATIO + 1e-9).all()
        assert not log["accepted"].iloc[:-1].eq(False).any(), "elimination stops at the first breaking removal"
        # removals follow ascending permutation importance
        order = list(importances["feature"])[::-1]
        assert list(log["removed_feature"]) == order[: len(log)]
    final_removed = metrics["features"]["removed"]
    assert final_removed == list(log[log["accepted"]]["removed_feature"])[: len(final_removed)]
    assert metrics["features"]["n_selected"] >= 1
    tuning = pd.read_csv(folder / "tuning_results.csv")
    assert tuning["val_mae"].is_monotonic_increasing and len(tuning) == len(TINY_GRIDS[algorithm])


@pytest.mark.parametrize("algorithm,experiment,target", CASES)
def test_split_metadata_baseline_and_search_rows_are_recorded(trained, algorithm, experiment, target):
    metrics = trained["metrics"][(algorithm, experiment, target)]
    info = sf.get_split_info(experiment, target)
    assert metrics["rows"]["train"] == info["train_rows"] and metrics["rows"]["val"] == info["val_rows"]
    assert metrics["rows"]["train_end"] == info["train_end"] and metrics["rows"]["val_end"] == info["val_end"]
    assert metrics["baseline"]["type"] == "per_zone_train_mean"
    (_, y_tr, m_tr), (_, y_va, m_va) = sf.load_train_val(experiment, target)
    zone_means = y_tr.groupby(m_tr["zone_id"].to_numpy()).mean()
    expected = float(np.mean(np.abs(y_va.to_numpy() - m_va["zone_id"].map(zone_means).to_numpy())))
    assert metrics["baseline"]["val"]["mae"] == pytest.approx(expected)
    assert metrics["rows"]["search_is_subsample"] == (algorithm == "svr")
    assert metrics["random_state"] == 42 and metrics["selection_metric"] == "val_mae"
    if experiment == COMBINED:
        assert set(metrics["val_by_zone"]) == {"1", "2", "4", "5"}


def test_temperature_models_clearly_beat_the_training_mean_baseline(trained):
    for algorithm in ("linear_regression", "random_forest", "xgboost", "catboost"):
        metrics = trained["metrics"][(algorithm, "zone_1", "soil_temp_0_7cm")]
        assert metrics["reduced"]["val"]["mae"] < 0.5 * metrics["baseline"]["val"]["mae"], algorithm


def test_trainers_never_touch_the_test_split():
    allowed = {"evaluate_test.py"}
    for path in (ROOT / "src/models/soil_state").glob("*.py"):
        if path.name in allowed:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        imported = {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
        assert "load_test" not in names | imported, f"{path.name} must not read the test split"
    source = (ROOT / "src/models/soil_state/trainer.py").read_text(encoding="utf-8")
    assert "load_train_val" in source and 'partition(' not in source


# ------------------------------------------------------------------ restore and the one-time test evaluation


def test_restore_rebuilds_a_deleted_model_only_if_it_reproduces_the_validation_predictions(trained):
    root = trained["root"]
    algorithm, experiment, target = "random_forest", "zone_1", "soil_temp_0_7cm"
    folder = common.target_dir(algorithm, experiment, target, root)
    artifact = folder / "model.joblib"
    before = predict.load(algorithm, experiment, target, root).predict(sf.load_train_val(experiment, target)[1][0])
    assert restore.restore_one(algorithm, experiment, target, root)["status"] == "exists"
    artifact.unlink()
    assert restore.restore_one(algorithm, experiment, target, root)["status"] == "restored" and artifact.exists()
    predict.clear_cache()
    after = predict.load(algorithm, experiment, target, root).predict(sf.load_train_val(experiment, target)[1][0])
    np.testing.assert_allclose(before, after, atol=1e-9)

    good = pd.read_csv(folder / "val_predictions.csv")
    tampered = good.copy()
    tampered["y_pred_reduced"] = tampered["y_pred_reduced"] + 0.5
    tampered.to_csv(folder / "val_predictions.csv", index=False)
    artifact.unlink()
    result = restore.restore_one(algorithm, experiment, target, root)
    assert result["status"] == "mismatch_not_written" and not artifact.exists()
    good.to_csv(folder / "val_predictions.csv", index=False)
    assert restore.restore_one(algorithm, experiment, target, root)["status"] == "restored"
    assert restore.restore_one("catboost", "zone_2", "ph", root)["status"] == "not_trained"


def test_test_split_is_evaluated_once_with_the_final_reduced_model(trained):
    root = trained["root"]
    algorithm, experiment, target = "decision_tree", "zone_1", "soil_temp_0_7cm"
    folder = common.target_dir(algorithm, experiment, target, root)
    assert common.read_json(folder / "metrics.json")["test"] is None
    first = evaluate_test.evaluate_one(algorithm, experiment, target, root)
    assert first["status"] == "evaluated"
    metrics = common.read_json(folder / "metrics.json")
    test = metrics["test"]
    info = sf.get_split_info(experiment, target)
    assert test["rows"] == info["test_rows"] and test["test_start"] == info["test_start"] and test["test_end"] == info["test_end"]
    assert pd.Timestamp(test["test_start"]) > pd.Timestamp(info["val_end"]) + pd.Timedelta(hours=24)
    assert test["features_used"] == metrics["features"]["selected"]
    assert test["baseline_mae"] > 0 and test["mae"] < test["baseline_mae"]
    again = evaluate_test.evaluate_one(algorithm, experiment, target, root)
    assert again["status"] == "already_evaluated"
    assert common.read_json(folder / "metrics.json")["test"]["evaluated_at"] == test["evaluated_at"]
    assert evaluate_test.evaluate_one("catboost", "zone_2", "ph", root)["status"] == "not_trained"
    (folder / "model.joblib").rename(folder / "model.joblib.bak")
    try:
        forced = evaluate_test.evaluate_one(algorithm, experiment, target, root, force=True)
        assert forced["status"] == "pending_missing_artifact"
    finally:
        (folder / "model.joblib.bak").rename(folder / "model.joblib")


def test_comparison_table_and_turkish_report_are_generated_from_the_saved_metrics(trained, tmp_path):
    root = trained["root"]
    table = report.build_comparison(root)
    assert len(table) == len(CASES) and list(table.columns) == report.COMPARISON_COLUMNS
    assert (root / "comparison.csv").exists()
    assert (table["reduced_val_mae"] <= common.TOLERANCE_RATIO * table["full_val_mae"] + 1e-12).all()
    assert (table["n_features_selected"] <= table["n_features_full"]).all()
    with_test = table[table["test_mae"].notna()]
    assert len(with_test) == 1 and with_test["algorithm"].iloc[0] == "decision_tree"
    path = tmp_path / "report.md"
    report.write_report(table, path)
    text = path.read_text(encoding="utf-8")
    for heading in ("## 1. Amaç ve yöntem", "## 2. Hedef ve deney başına en iyi algoritma", "## 3. Seçilen özellikler", "## 4. Tabanı geçemeyen modeller"):
        assert heading in text
    assert "gelecek tahmin etmez" in text and "/home/" not in text
    with pytest.raises(ValueError, match="No trained models"):
        report.write_report(table.iloc[0:0], tmp_path / "empty.md")


def test_unknown_names_and_missing_models_are_rejected_clearly(trained, tmp_path):
    with pytest.raises(ValueError, match="Unknown algorithm"):
        get_spec("lstm")
    with pytest.raises(ValueError, match="Unknown target"):
        predict.model_exists("random_forest", "zone_1", "salinity", trained["root"])
    with pytest.raises(FileNotFoundError):
        predict.load("random_forest", "zone_4", "ph", tmp_path)
    assert list(REGISTRY) == common.ALGORITHM_KEYS
    assert json.loads(json.dumps(get_spec("svr").candidates()))
