"""Tests of the soil-state notebooks (notebooks/08_0_soil_state_eda.ipynb and notebooks/08_soil_state_estimation.ipynb).

The notebooks are shipped unexecuted: their inputs (EDA tables, trained models) only exist after the documented commands
have been run. The tests therefore check their structure and then execute every code cell against tiny artifacts built in
temporary folders; nothing is read from or written to the real output folders.
"""
from __future__ import annotations

import ast
import importlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import nbformat  # noqa: E402
import pytest  # noqa: E402

from src.data import eda_phase_5_soil_state as eda  # noqa: E402
from src.data import soil_state_features as sf  # noqa: E402
from src.models.soil_state import common, evaluate_test, predict, trainer  # noqa: E402
from src.models.soil_state.algorithms import get_spec  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EDA_NOTEBOOK = ROOT / "notebooks/08_0_soil_state_eda.ipynb"
ESTIMATION_NOTEBOOK = ROOT / "notebooks/08_soil_state_estimation.ipynb"
NOTEBOOKS = [EDA_NOTEBOOK, ESTIMATION_NOTEBOOK]
TRAINED = [("linear_regression", "zone_1", "soil_temp_0_7cm"), ("linear_regression", "zone_1", "ph"), ("linear_regression", "zone_2", "soil_temp_0_7cm")]


def code_cells(path: Path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return [(cell, "".join(cell["source"])) for cell in notebook["cells"] if cell["cell_type"] == "code"]


def run_cells(path: Path, only=None):
    """Execute the code cells in one shared namespace, like 'Run All' (cell indices in `only` if given)."""
    namespace = {"__name__": "__notebook__"}
    try:
        for index, (_, source) in enumerate(code_cells(path)):
            if only is None or index in only:
                exec(compile(source, f"{path.name}[cell {index}]", "exec"), namespace)
    finally:
        plt.close("all")
    return namespace


def resolves(module_name: str, attribute: str) -> bool:
    module = importlib.import_module(module_name)
    if hasattr(module, attribute):
        return True
    try:
        importlib.import_module(f"{module_name}.{attribute}")
    except ImportError:
        return False
    return True


# ------------------------------------------------------------------ structure


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_valid_nbformat_with_parsable_code_and_no_errors(path):
    notebook = nbformat.reads(path.read_text(encoding="utf-8"), as_version=4)
    nbformat.validate(notebook)
    cells = code_cells(path)
    assert len(cells) >= 10
    for cell, source in cells:
        ast.parse(source)
        assert all(output.get("output_type") != "error" for output in cell.get("outputs", []))


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_has_no_absolute_paths_and_bootstraps_the_project_root(path):
    text = path.read_text(encoding="utf-8")
    for fragment in ("/home/", "/Users/", "C:\\\\", "file:///"):
        assert fragment not in text, fragment
    assert "sys.path.insert(0, str(ROOT))" in text


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_imports_resolve(path):
    checked = 0
    for _, source in code_cells(path):
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in {"src", "app"}:
                for alias in node.names:
                    assert resolves(node.module, alias.name), f"{node.module}.{alias.name}"
                    checked += 1
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    importlib.import_module(alias.name)
    assert checked >= 2


# ------------------------------------------------------------------ the EDA notebook on a temporary EDA output


@pytest.fixture(scope="module")
def eda_out(tmp_path_factory):
    out = tmp_path_factory.mktemp("notebook_eda") / "phase_5"
    eda.run_eda(out, None, mi_rows=300)
    return out


def test_eda_notebook_asks_for_the_commands_when_the_outputs_are_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(eda, "OUT_DIR", tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="python -m src.data.eda_phase_5_soil_state"):
        run_cells(EDA_NOTEBOOK, only={0})


def test_eda_notebook_runs_end_to_end_on_the_eda_outputs(eda_out, monkeypatch):
    monkeypatch.setattr(eda, "OUT_DIR", eda_out)
    ns = run_cells(EDA_NOTEBOOK)
    assert ns["summary"]["zones"] == [1, 2, 4, 5]
    assert {"descriptive", "missingness", "associations", "window_recommendations", "vif"} <= set(ns["tables"])
    assert list(ns["pivot"].columns) == list(sf.TARGETS) and list(ns["pivot"].index) == [1, 2, 4, 5]
    assert ns["top"].groupby("target").size().max() <= 5 and set(ns["top"]["target"]) == set(sf.TARGETS)
    assert set(ns["per_zone"]["dataset"]) == {"zone_1", "zone_2", "zone_4", "zone_5"}
    assert ns["conclusions"]["conclusions_tr"]


# ------------------------------------------------------------------ the estimation notebook on tiny temporary models


@pytest.fixture(scope="module")
def models_root(soil_state_dir, tmp_path_factory):
    root = tmp_path_factory.mktemp("notebook_models")
    spec = replace(get_spec("linear_regression"), candidates=lambda: [{}], parallel_candidates=False)
    for algorithm, experiment, target in TRAINED:
        trainer.train_one(algorithm, experiment, target, out_root=root, spec=spec, n_repeats=2)
    return root


@pytest.fixture
def with_models(models_root, monkeypatch):
    monkeypatch.setattr(common, "OUT_DIR", models_root)
    predict.clear_cache()
    yield models_root
    predict.clear_cache()


def test_estimation_notebook_asks_for_the_commands_when_no_model_exists(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "OUT_DIR", tmp_path / "no_models")
    with pytest.raises(FileNotFoundError, match="python -m src.models.soil_state.train"):
        run_cells(ESTIMATION_NOTEBOOK, only={0})


def test_estimation_notebook_runs_end_to_end_before_the_test_evaluation(with_models):
    ns = run_cells(ESTIMATION_NOTEBOOK)
    assert len(ns["comparison"]) == len(TRAINED) and ns["tested"].empty
    assert (ns["ALGORITHM"], ns["TARGET"]) == ("linear_regression", "soil_temp_0_7cm")
    assert ns["loaded"].features == ns["metrics"]["features"]["selected"]
    assert set(ns["usage"].columns) == {"Sıcaklık 0-7 cm", "pH"}
    assert ns["reduction"]["en_buyuk_mae_orani"].max() <= common.TOLERANCE_RATIO + 1e-9


def test_estimation_notebook_reports_test_results_once_they_exist(models_root, tmp_path, monkeypatch, capsys, soil_state_dir):
    evaluated = tmp_path / "evaluated"
    shutil.copytree(models_root, evaluated)
    evaluate_test.evaluate_all(["linear_regression"], ["zone_1", "zone_2"], None, evaluated)
    monkeypatch.setattr(common, "OUT_DIR", evaluated)
    predict.clear_cache()
    ns = run_cells(ESTIMATION_NOTEBOOK)
    predict.clear_cache()
    assert len(ns["tested"]) == len(TRAINED)
    printed = capsys.readouterr().out
    assert "test_mae" in printed and "Test değerlendirmesi henüz çalıştırılmadı" not in printed
