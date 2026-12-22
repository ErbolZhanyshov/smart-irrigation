"""Tests for the evaluation additions: persistence baseline and one-time test-set evaluation."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from src.models import evaluation, train_all
from src.models.evaluation import ALGORITHMS, Algorithm, run_test_set_evaluation

ROOT = Path(__file__).resolve().parents[1]
REG_DIR = ROOT / "data/processed/modeling/regression"
EVAL_DIR = ROOT / "reports/evaluation"
client = TestClient(app)

DATASETS = ["zone_1", "zone_2", "zone_4", "zone_5", "combined_all_zones"]
TARGET = "target_sm_24h_point"

# The one-time test evaluation needs every saved model; until it has been run its table does not exist.
requires_test_evaluation = pytest.mark.skipif(
    not (EVAL_DIR / "test_set_evaluation.csv").exists(),
    reason="reports/evaluation/test_set_evaluation.csv not generated: restore all models "
    "(python -m src.models.restore_artifacts), then run python -m src.models.evaluation test",
)


def _persistence_mae(dataset: str, split: str) -> tuple[float, int]:
    df = pd.read_csv(REG_DIR / dataset / f"{split}.csv").dropna(subset=["soil_moisture", TARGET])
    return float(np.mean(np.abs(df[TARGET] - df["soil_moisture"]))), int(len(df))


def test_persistence_baseline_matches_raw_data():
    table = pd.read_csv(EVAL_DIR / "persistence_baseline.csv")
    for dataset in DATASETS:
        for split in ("val", "test"):
            row = table[(table["dataset"] == dataset) & (table["split"] == split) & (table["sample"] == "full")]
            assert len(row) == 1
            mae, rows = _persistence_mae(dataset, split)
            assert int(row["rows"].iloc[0]) == rows
            assert float(row["mae"].iloc[0]) == pytest.approx(mae, abs=6e-5)


def test_lstm_common_persistence_sample_matches_common_sample_comparison():
    table = pd.read_csv(EVAL_DIR / "persistence_baseline.csv")
    common = pd.read_csv(ROOT / "reports/phase_7/lstm/seven_models_common_samples_comparison.csv")
    for _, c in common.iterrows():
        row = table[(table["dataset"] == c["dataset"]) & (table["split"] == "val") & (table["sample"] == "lstm_common")]
        assert int(row["rows"].iloc[0]) == int(c["common_val_rows"])


def test_exported_comparisons_match_their_validation_samples(tmp_path):
    baseline = pd.read_csv(EVAL_DIR / "persistence_baseline.csv")
    evaluation.write_comparisons(baseline, tmp_path)
    for algorithm in ALGORITHMS:
        for source in algorithm.root.glob("*_comparison.csv"):
            original = pd.read_csv(source)
            result = pd.read_csv(tmp_path / source.name)
            pd.testing.assert_frame_equal(result[original.columns], original)
            sample = "lstm_common" if "common_val_rows" in original else "full"
            reference = baseline.query("split == 'val' and sample == @sample").set_index("dataset")
            for metric in ("mae", "rmse", "r2"):
                np.testing.assert_allclose(result[f"val_{metric}_persistence"], original["dataset"].map(reference[metric]))


def test_partial_retrain_refreshes_downstream_comparisons_without_refitting(monkeypatch):
    from src.models import catboost, lstm, xgboost

    refreshed = []
    monkeypatch.setattr(xgboost, "run_all_experiments", lambda: refreshed.append(("xgb", "refit")))
    monkeypatch.setattr(catboost, "build_six_models_comparison", lambda summary: refreshed.append(("cb", len(summary))))
    monkeypatch.setattr(lstm, "build_seven_models_comparisons", lambda summary: refreshed.append(("lstm", len(summary))))
    train_all.main(["--only", "xgboost", "--skip-evaluation"])
    assert refreshed == [("xgb", "refit"), ("cb", 5), ("lstm", 5)]


def test_comparison_api_exposes_persistence_columns():
    d = client.get("/api/ml/comparison").json()
    table = pd.read_csv(EVAL_DIR / "persistence_baseline.csv")
    for key, sample in (("common_experiments", "lstm_common"), ("experiments", "full")):
        assert d[key]
        for row in d[key]:
            ref = table[(table["dataset"] == row["dataset"]) & (table["split"] == "val") & (table["sample"] == sample)].iloc[0]
            assert row["val_mae_persistence"] == pytest.approx(ref["mae"], abs=1e-4)
            assert row["val_rmse_persistence"] == pytest.approx(ref["rmse"], abs=1e-4)
            assert row["val_r2_persistence"] == pytest.approx(ref["r2"], abs=1e-4)
    assert d["common_combined_with_ec"]["val_mae_persistence"] > 0


def test_committed_training_outputs_are_not_modified_by_evaluation_code():
    """The evaluation step only writes new files under reports/evaluation/."""
    source = (ROOT / "src/models/evaluation.py").read_text(encoding="utf-8")
    assert "phase_6" not in source and "phase_7" not in source
    for path in (ROOT / "reports/phase_6").rglob("*_comparison.csv"):
        assert "persistence" not in path.read_text(encoding="utf-8").splitlines()[0]


@requires_test_evaluation
def test_evaluation_api_shows_validation_and_test_side_by_side():
    d = client.get("/api/ml/evaluation").json()
    assert d["available"] is True
    assert len(d["persistence"]) == 15
    assert len(d["models"]) == 50  # LR/DT/RF: 10 experiments each, SVR/XGBoost/CatBoost/LSTM: 5 each
    assert {m["algorithm"] for m in d["models"]} == {a.key for a in ALGORITHMS}
    for m in d["models"]:
        saved = json.loads((next(a.root for a in ALGORITHMS if a.key == m["algorithm"]) / "experiments" / m["experiment"] / "metrics.json").read_text())
        assert m["val_mae"] == pytest.approx(saved["val_mae"], abs=1e-4)
        assert m["test_mae"] > 0 and m["persistence_test_mae"] > 0
        assert m["beats_persistence_test"] == (m["test_mae"] < m["persistence_test_mae"])
    assert d["meta"]["models_evaluated"] == 50


@requires_test_evaluation
def test_saved_test_scores_use_aligned_persistence_without_rescoring_models():
    table = pd.read_csv(EVAL_DIR / "test_set_evaluation.csv")
    assert not table.duplicated(["algorithm", "experiment"]).any()
    for dataset in DATASETS:
        mae, rows = _persistence_mae(dataset, "test")
        tabular = table[(table["dataset"] == dataset) & (table["algorithm"] != "lstm")]
        assert len(tabular) == 9 and (tabular["test_rows"] == rows).all()
        np.testing.assert_allclose(tabular["persistence_test_mae"], mae, atol=6e-5)


def test_test_split_is_evaluated_only_once(tmp_path, monkeypatch):
    existing = tmp_path / "test_set_evaluation.csv"
    existing.write_text("algorithm\n", encoding="utf-8")
    monkeypatch.setattr(evaluation, "TEST_EVAL_CSV", existing)
    with pytest.raises(FileExistsError, match="already exists"):
        run_test_set_evaluation()


def test_missing_artifacts_fail_with_restore_hint(tmp_path, monkeypatch):
    (tmp_path / "experiments" / "zone_1_with_ec").mkdir(parents=True)
    monkeypatch.setattr(evaluation, "ROOT", tmp_path)
    monkeypatch.setattr(evaluation, "ALGORITHMS", (Algorithm("linear_regression", "Linear Regression", tmp_path, "sklearn"),))
    monkeypatch.setattr(evaluation, "TEST_EVAL_CSV", tmp_path / "does_not_exist.csv")
    with pytest.raises(FileNotFoundError, match="restore_artifacts"):
        run_test_set_evaluation()


def test_trainers_never_read_the_test_split():
    """Tuning stays on validation: no trainer module may reference the test split in executable code."""
    offenders = []
    for path in sorted((ROOT / "src/models").glob("*.py")):
        if path.name in {"evaluation.py", "restore_artifacts.py"}:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        docstrings = {
            id(node.body[0].value)
            for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body
            and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docstrings:
                if node.value in {"test", "test.csv"} or node.value.endswith("/test.csv"):
                    offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, offenders
