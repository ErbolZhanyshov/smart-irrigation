"""API tests of the soil-state endpoints (/api/soil-state/*) and of the EDA Aşama 5 endpoints (/api/eda/phase5*).

Models are tiny ones trained into temporary folders on temporarily prepared data; nothing in the repository is read
or written. The numerical behaviour of the service is covered in test_soil_state_service.py.
"""
from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import eda_phase5_service
from src.data import eda_phase_5_soil_state as eda
from src.data import soil_state_features as sf
from src.models.soil_state import common, predict, trainer
from src.models.soil_state.algorithms import get_spec

client = TestClient(app)
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
API_PATHS_WITHOUT_ARGUMENTS = [
    "/api/soil-state/overview",
    "/api/soil-state/algorithms/random_forest",
    "/api/soil-state/detail?algorithm=random_forest&experiment=zone_1&target=soil_moisture",
    "/api/soil-state/comparison",
    "/api/soil-state/simulator/schema?algorithm=random_forest&experiment=zone_1",
    "/api/soil-state/simulator/scenario?experiment=zone_1",
    "/api/soil-state/historical?algorithm=random_forest&experiment=zone_1&zone=1&date=2025-05-01",
]


@pytest.fixture(scope="module")
def web_models(soil_state_dir, tmp_path_factory):
    """linear_regression on zone_1 for soil_temp_0_7cm and ph."""
    root = tmp_path_factory.mktemp("soil_state_web_models")
    spec = replace(get_spec("linear_regression"), candidates=lambda: [{}], parallel_candidates=False)
    for target in ("soil_temp_0_7cm", "ph"):
        trainer.train_one("linear_regression", "zone_1", target, out_root=root, spec=spec, n_repeats=2)
    patch = pytest.MonkeyPatch()
    patch.setattr(common, "OUT_DIR", root)
    predict.clear_cache()
    yield root
    patch.undo()
    predict.clear_cache()


@pytest.fixture
def empty_state(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "OUT_DIR", tmp_path / "no_models")
    monkeypatch.setattr(sf, "SOIL_STATE_DIR", tmp_path / "no_data")
    monkeypatch.setattr(sf, "SPLIT_METADATA_PATH", tmp_path / "no_data" / "split_metadata.json")
    predict.clear_cache()
    yield
    predict.clear_cache()


@pytest.fixture(scope="module")
def eda_output(tmp_path_factory):
    base = tmp_path_factory.mktemp("eda_phase_5_web")
    eda.run_eda(base / "phase_5", None, mi_rows=300)
    return base / "phase_5"


@pytest.fixture
def historical_day(web_models):
    frame = sf.load_dataset("zone_1")
    counts = frame.loc[frame["ts"] >= pd.Timestamp("2025-04-01"), "ts"].dt.normalize().value_counts().sort_index()
    return counts[counts >= 50].index[0].strftime("%Y-%m-%d")


# ------------------------------------------------------------------ pages


@pytest.mark.parametrize(
    "path,expected",
    [
        ("/ml?page=ss-overview", "ss-overview"),
        ("/ml?page=ss-comparison", "ss-comparison"),
        ("/ml?page=ss-predict", "ss-predict"),
        ("/ml?page=ss-catboost", "ss-catboost"),
        ("/ml?page=ss-unknown", "overview"),
        ("/eda?phase=phase5", "phase5"),
    ],
)
def test_pages_open_on_the_requested_tab(path, expected):
    response = client.get(path)
    assert response.status_code == 200
    assert f'data-initial-phase="{expected}"' in response.text


# ------------------------------------------------------------------ nothing trained yet


@pytest.mark.parametrize("path", API_PATHS_WITHOUT_ARGUMENTS)
def test_endpoints_answer_with_the_creation_commands_while_nothing_exists(empty_state, path):
    response = client.get(path)
    assert response.status_code == 200
    body = response.json()
    assert body["available"] is False
    assert body["message"] == common.MISSING_MESSAGE_TR
    assert body["commands"] == common.COMMANDS


def test_simulating_an_untrained_model_is_a_404_that_names_the_fix(empty_state):
    response = client.post("/api/soil-state/simulate", json={"algorithm": "catboost", "experiment": "zone_1", "inputs": {"weather_temp": 21.0}})
    assert response.status_code == 404
    assert "python -m src.models.soil_state.train" in response.json()["detail"]


def test_unknown_names_are_a_400(web_models):
    assert client.get("/api/soil-state/algorithms/lstm").status_code == 400
    assert client.get("/api/soil-state/detail?algorithm=lstm&experiment=zone_1&target=ph").status_code == 400
    assert client.get("/api/soil-state/detail?algorithm=catboost&experiment=zone_9&target=ph").status_code == 400
    assert client.get("/api/soil-state/detail?algorithm=catboost&experiment=zone_1&target=salinity").status_code == 400


def test_missing_query_arguments_and_bad_bodies_are_validated():
    assert client.get("/api/soil-state/detail?algorithm=catboost").status_code == 422
    assert client.get("/api/soil-state/historical?algorithm=catboost&experiment=zone_1&zone=1").status_code == 422
    assert client.post("/api/soil-state/simulate", json={"algorithm": "catboost"}).status_code == 422
    assert client.post("/api/soil-state/simulate", json={"experiment": "zone_1", "inputs": {"weather_temp": "warm"}}).status_code == 422


# ------------------------------------------------------------------ with trained models


def test_overview_dashboard_detail_and_comparison(web_models):
    overview = client.get("/api/soil-state/overview").json()
    assert overview["available"] is True and overview["coverage"]["trained"] == 2 and overview["coverage"]["total"] == 150
    dashboard = client.get("/api/soil-state/algorithms/linear_regression").json()
    assert dashboard["available"] is True and {r["target"] for r in dashboard["rows"]} == {"soil_temp_0_7cm", "ph"}
    assert client.get("/api/soil-state/algorithms/catboost").json()["available"] is False
    detail = client.get("/api/soil-state/detail?algorithm=linear_regression&experiment=zone_1&target=ph").json()
    assert detail["available"] is True and detail["selected_features"] and detail["series"]["1"]["ts"]
    comparison = client.get("/api/soil-state/comparison").json()
    assert comparison["available"] is True and len(comparison["rows"]) == 2


def test_scenario_then_simulation_round_trip(web_models):
    schema = client.get("/api/soil-state/simulator/schema?algorithm=linear_regression&experiment=zone_1").json()
    assert schema["available"] is True and schema["fields"]
    scenario = client.get("/api/soil-state/simulator/scenario?experiment=zone_1&seed=11").json()
    assert scenario["available"] is True and scenario["zone_id"] == 1
    asked = {f["key"] for f in schema["fields"]}
    inputs = {k: v for k, v in scenario["inputs"].items() if k in asked}
    response = client.post("/api/soil-state/simulate", json={"algorithm": "linear_regression", "experiment": "zone_1", "inputs": inputs})
    assert response.status_code == 200
    estimates = {e["key"]: e for e in response.json()["estimates"]}
    assert estimates["ph"]["available"] and estimates["soil_temp_0_7cm"]["available"]
    assert not estimates["ec"]["available"] and not estimates["soil_moisture"]["available"]
    assert 0.0 <= estimates["ph"]["value"] <= 14.0


def test_bad_simulator_requests_are_400_or_404(web_models):
    base = {"algorithm": "linear_regression", "experiment": "zone_1"}
    assert client.post("/api/soil-state/simulate", json={**base, "inputs": {"soil_moisture": 30.0}}).status_code == 400
    assert client.post("/api/soil-state/simulate", json={"algorithm": "catboost", "experiment": "zone_1", "inputs": {}}).status_code == 404
    assert client.get("/api/soil-state/simulator/scenario?experiment=zone_1&zone=2").status_code == 400
    assert client.get("/api/soil-state/simulator/scenario?experiment=zone_1&timestamp=2020-01-01T00:00").status_code == 400
    assert client.get("/api/soil-state/simulator/scenario?experiment=zone_1&timestamp=garbage").status_code == 400


def test_historical_day_and_its_errors(web_models, historical_day):
    ok = client.get(f"/api/soil-state/historical?algorithm=linear_regression&experiment=zone_1&zone=1&date={historical_day}")
    assert ok.status_code == 200
    body = ok.json()
    assert body["available"] is True and set(body["summary"]) == {"soil_temp_0_7cm", "ph"}
    assert body["targets"]["ec"]["available"] is False
    assert client.get("/api/soil-state/historical?algorithm=linear_regression&experiment=zone_1&zone=2&date=" + historical_day).status_code == 400
    assert client.get("/api/soil-state/historical?algorithm=linear_regression&experiment=zone_1&zone=1&date=2020-01-01").status_code == 400
    assert client.get("/api/soil-state/historical?algorithm=catboost&experiment=zone_1&zone=1&date=" + historical_day).status_code == 404


def test_existing_24h_endpoints_are_unchanged(web_models):
    assert client.get("/api/ml/overview").status_code == 200
    assert client.get("/api/ml/linear-regression/schema").status_code == 200
    assert client.get("/api/eda/phase4").status_code == 200


# ------------------------------------------------------------------ EDA Aşama 5


def test_eda_phase5_is_unavailable_until_the_script_has_run(tmp_path, monkeypatch):
    monkeypatch.setattr(eda_phase5_service, "PHASE5_DIR", tmp_path / "missing")
    body = client.get("/api/eda/phase5").json()
    assert body["available"] is False
    assert body["message"] == eda_phase5_service.MISSING_MESSAGE
    assert body["commands"] == eda_phase5_service.COMMANDS
    assert client.get("/api/eda/phase5/figure/01_target_availability.png").status_code == 404


def test_eda_phase5_serves_tables_conclusions_and_figures(eda_output, monkeypatch):
    monkeypatch.setattr(eda_phase5_service, "PHASE5_DIR", eda_output)
    body = client.get("/api/eda/phase5").json()
    assert body["available"] is True
    assert body["zones"] == [1, 2, 4, 5] and len(body["planned_features"]) == 17
    assert {"descriptive", "missingness", "associations", "window_recommendations", "vif"} <= set(body["tables"])
    assert body["conclusions_tr"] and all(isinstance(line, str) for line in body["conclusions_tr"])
    assert body["recommended_history_windows"] and body["current_history_windows"]
    assert len(body["figures"]) == 9 and all(f["caption"] and f["url"].startswith("/api/eda/phase5/figure/") for f in body["figures"])
    figure = client.get(body["figures"][0]["url"])
    assert figure.status_code == 200 and figure.headers["content-type"] == "image/png"
    assert figure.content.startswith(PNG_MAGIC)


@pytest.mark.parametrize("name", ["notes.txt", "..png", "a.b.png", "01_target_availability.PNG", "missing_figure.png"])
def test_figure_endpoint_accepts_only_existing_plain_png_names(eda_output, monkeypatch, name):
    monkeypatch.setattr(eda_phase5_service, "PHASE5_DIR", eda_output)
    assert client.get(f"/api/eda/phase5/figure/{name}").status_code in (400, 404)
    with pytest.raises((ValueError, FileNotFoundError)):
        eda_phase5_service.get_phase5_figure_path(name)


def test_figure_endpoint_does_not_escape_the_figures_folder(eda_output, monkeypatch):
    monkeypatch.setattr(eda_phase5_service, "PHASE5_DIR", eda_output)
    (eda_output / "secret.png").write_bytes(PNG_MAGIC)
    for name in ("..%2Fsecret.png", "%2E%2E%2Fsecret.png", "..%5Csecret.png"):
        assert client.get(f"/api/eda/phase5/figure/{name}").status_code in (400, 404)
    with pytest.raises(ValueError):
        eda_phase5_service.get_phase5_figure_path("../secret.png")


# ------------------------------------------------------------------ page markup and static assets

FORECAST_PAGES = ["overview", "linear-regression", "decision-tree", "random-forest", "svr", "xgboost", "catboost", "lstm", "comparison", "predict"]
SOIL_STATE_PAGES = ["ss-overview"] + [f"ss-{key}" for key in ("linear-regression", "decision-tree", "random-forest", "svr", "xgboost", "catboost")] + ["ss-comparison", "ss-predict"]


@pytest.fixture(scope="module")
def main_page():
    response = client.get("/")
    assert response.status_code == 200
    return response.text


def test_ml_section_has_a_switcher_with_the_two_models(main_page):
    assert main_page.count('data-ml-model="forecast"') == 2  # section switcher and sidebar switcher
    assert main_page.count('data-ml-model="soil-state"') == 2
    assert "24 Saatlik Nem Tahmini" in main_page and "Anlık Toprak Durumu Tahmini" in main_page
    assert 'id="ss-tabbar"' in main_page


def test_soil_state_has_one_tab_one_sidebar_entry_and_one_panel_per_page(main_page):
    assert len(SOIL_STATE_PAGES) == 9
    for page in SOIL_STATE_PAGES:
        assert main_page.count(f'class="ml-tab" data-ml-page="{page}"') == 1, page
        assert main_page.count(f'class="ml-subnav-item hidden" data-ml-page="{page}"') == 1, page
        assert main_page.count(f'id="ml-panel-{page}"') == 1, page


def test_the_24h_model_keeps_all_of_its_tabs_and_panels(main_page):
    for page in FORECAST_PAGES:
        assert main_page.count(f'data-ml-page="{page}"') == 2, page  # section tab and sidebar entry
        assert main_page.count(f'id="ml-panel-{page}"') == 1, page


def test_soil_state_panels_start_hidden_and_the_24h_overview_stays_the_default(main_page):
    assert 'id="ml-panel-overview" class="ml-panel mlov-root"' in main_page
    for page in SOIL_STATE_PAGES:
        assert f'id="ml-panel-{page}" class="ml-panel hidden"' in main_page, page


def test_eda_has_the_phase5_tab_and_panel(main_page):
    assert 'class="phase-tab" data-phase="phase5"' in main_page
    assert 'class="subnav-item" data-phase="phase5"' in main_page
    assert 'id="eda-panel-phase5"' in main_page
    for phase in ("phase1", "phase2", "phase3", "phase4"):
        assert f'data-phase="{phase}"' in main_page


def test_historical_analysis_has_both_model_tabs(main_page):
    assert 'data-hist-model="forecast"' in main_page and 'data-hist-model="soil-state"' in main_page
    assert main_page.count('id="hist-soil-state-panel"') == 1
    assert client.get("/historical").status_code == 200


@pytest.mark.parametrize(
    "path",
    [
        "/static/css/soil_state.css",
        "/static/js/soil_state.js",
        "/static/js/soil_state_simulator.js",
        "/static/js/soil_state_historical.js",
        "/static/js/soil_state_eda.js",
    ],
)
def test_soil_state_assets_are_served_and_referenced_by_the_page(main_page, path):
    assert client.get(path).status_code == 200
    assert f'"{path}?v=' in main_page


def test_existing_scripts_route_to_the_soil_state_pages():
    ml = client.get("/static/js/ml.js").text
    assert "isSoilStatePage(page)" in ml and "showSoilStatePage(page)" in ml and 'ssSyncModelSwitcher("forecast"' in ml
    eda_js = client.get("/static/js/eda.js").text
    assert "phase5:" in eda_js and "loadPhase5()" in eda_js
