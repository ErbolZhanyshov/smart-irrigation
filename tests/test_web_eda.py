"""API and data-consistency tests for the Smart Irrigation EDA Web App."""
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_and_pages():
    assert client.get("/health").json()["status"] == "healthy"
    assert client.get("/").status_code == 200
    for phase in ["overview", "phase1", "phase2", "phase3", "phase4"]:
        r = client.get(f"/eda?phase={phase}")
        assert r.status_code == 200
        assert "AKILLI" in r.text


def test_api_overview_real_counts():
    r = client.get("/api/eda/overview")
    assert r.status_code == 200
    d = r.json()
    info = d["dataset_info"]
    assert info["active_zones"] == [1, 2, 4, 5]
    assert info["excluded_zone"]["zone"] == 3
    assert info["excluded_zone"]["rows"] == 1118
    rows_by_zone = {z["zone"]: z["rows"] for z in d["zone_stats"]}
    assert rows_by_zone == {1: 9531, 2: 11929, 4: 12676, 5: 11814}
    assert info["total_rows"] == 45950
    miss = {(m["zone"], m["column"]): m["missing_after_pct"] for m in d["data_quality"]["missing_summary"]}
    assert miss[(2, "ec")] == 32.92
    assert miss[(5, "ec")] == 19.951
    assert miss[(5, "soil_moisture")] == 3.733
    assert miss[(5, "ph")] == 0.279


def test_api_phase1():
    r = client.get("/api/eda/phase1")
    assert r.status_code == 200
    d = r.json()
    assert len(d["zone_comparison"]) == 4
    assert len(d["descriptive_stats"]) == 52  # 4 zones x 13 features


def test_api_phase2_filters_and_zero_inflation():
    for z in [1, 2, 4, 5]:
        r = client.get(f"/api/eda/phase2?zone={z}&feature=soil_moisture")
        assert r.status_code == 200
        d = r.json()
        assert d["selected_zone"] == z
        assert len(d["histogram"]["counts"]) == 30
        assert len(d["box_summary"]) == 4
        for zi in d["zero_inflation"]:
            assert 90.0 <= zi["irrigation_zero_pct"] <= 99.0


def test_api_phase3_matrices():
    for z in [1, 2, 4, 5]:
        for m in ["pearson", "spearman"]:
            r = client.get(f"/api/eda/phase3?zone={z}&method={m}")
            assert r.status_code == 200
            d = r.json()
            assert len(d["matrix"]) == 12
            assert d["matrix"][0][0] == 1.0


def test_api_phase4_temporal():
    for z in [1, 2, 4, 5]:
        r = client.get(f"/api/eda/phase4?zone={z}")
        assert r.status_code == 200
        d = r.json()
        assert d["selected_zone"] == z
        assert len(d["daily_series"]["dates"]) > 150
        assert len(d["irrigation_response"]) == 48  # 4 zones x 12 offsets
        assert len(d["lag_correlations"]) == 144    # 4 zones x 4 vars x 9 lags
