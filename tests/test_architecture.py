"""Architecture guards: layering (src never imports app) and no duplicated definitions/routes."""
from __future__ import annotations

import ast
from collections import Counter
from pathlib import Path

from src.services.historical_analysis import analyze_historical_period

ROOT = Path(__file__).resolve().parents[1]


def _python_files(*folders: str):
    for folder in folders:
        yield from sorted((ROOT / folder).rglob("*.py"))


def _imported_modules(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module


def test_src_layer_does_not_import_app_layer():
    offenders = [
        f"{path.relative_to(ROOT)} imports {module}"
        for path in _python_files("src")
        for module in _imported_modules(path)
        if module == "app" or module.startswith("app.")
    ]
    assert offenders == []


def test_no_duplicate_top_level_definitions():
    duplicates = []
    for path in _python_files("app", "src"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = Counter(
            node.name
            for node in tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        )
        duplicates.extend(f"{path.relative_to(ROOT)}: {name} x{count}" for name, count in names.items() if count > 1)
    assert duplicates == []


def test_no_duplicate_route_registrations():
    from app.main import app

    registrations = Counter(
        (route.path, method)
        for route in app.routes
        if hasattr(route, "methods")
        for method in route.methods
    )
    assert [key for key, count in registrations.items() if count > 1] == []


def test_historical_analysis_uses_injected_predictor_only():
    calls = []

    def fake_predictor(**kwargs):
        calls.append(kwargs)
        return {"predicted_soil_moisture_raw": 42.0, "predicted_soil_moisture_bounded": 42.0, "out_of_physical_range": False}

    kwargs = dict(
        zone="zone_1",
        start_date="2025-07-24",
        end_date="2025-07-26",
        crop="tomato",
        growth_stage="mid",
        include_ml=True,
        algorithm="catboost",
    )

    with_predictor = analyze_historical_period(**kwargs, predictor=fake_predictor)
    assert calls, "the injected predictor must be used"
    assert with_predictor["ml_comparison"]["available"] is True
    assert {point["ml_predicted_sm"] for point in with_predictor["ml_comparison"]["series"]} == {42.0}
    assert all(call["algorithm"] == "catboost" and call["dataset"] == "zone_1" for call in calls)

    without_predictor = analyze_historical_period(**kwargs)
    assert without_predictor["ml_comparison"]["available"] is False
    assert "predictor" in without_predictor["ml_comparison"]["reason"]


def _module_defs(path: Path) -> set:
    return {node.name for node in ast.parse(path.read_text(encoding="utf-8")).body if isinstance(node, ast.FunctionDef)}


def test_train_all_registry_lists_every_trainer_in_dependency_order():
    """Checked statically: the registry must be importable-by-name and ordered so each comparison CSV can extend the previous one."""
    tree = ast.parse((ROOT / "src/models/train_all.py").read_text(encoding="utf-8"))
    registry = next(
        ast.literal_eval(node.value)
        for node in tree.body
        if isinstance(node, ast.Assign) and any(getattr(target, "id", None) == "TRAINERS" for target in node.targets)
    )
    assert [key for key, _ in registry] == ["linear_regression", "decision_tree", "random_forest", "svr", "xgboost", "catboost", "lstm"]
    for key, module in registry:
        path = ROOT / (module.replace(".", "/") + ".py")
        assert path.exists(), f"{key}: {module} not found"
        assert "run_all_experiments" in _module_defs(path), f"{module} has no run_all_experiments()"
