"""Validation tests for data/reference/crop_coefficients.json and its documentation."""
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KC_PATH = ROOT / "data" / "reference" / "crop_coefficients.json"
REPORT_PATH = ROOT / "reports" / "crop_coefficient_sources.md"
EXPECTED_URL = "https://www.fao.org/4/x0490e/x0490e0b.htm"
REQUIRED_STAGE_FIELDS = {
    "growth_stage",
    "classification",
    "source_title",
    "source_url",
    "fao_reference",
    "assumptions_and_limitations",
}


@pytest.fixture(scope="module")
def kc_data():
    assert KC_PATH.exists(), f"Missing reference file: {KC_PATH}"
    with KC_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def test_source_metadata(kc_data):
    source = kc_data["source"]
    assert source["url"] == EXPECTED_URL
    assert source["table"] == "Table 12"
    assert "FAO" in source["name"]
    assert source["standard_climate_conditions"]["rh_min_percent"] == 45
    assert source["standard_climate_conditions"]["wind_speed_2m_ms"] == 2.0


@pytest.mark.parametrize("crop_key", ["tomato", "zucchini"])
def test_available_crops_have_complete_stage_metadata(kc_data, crop_key):
    crop = kc_data["crops"][crop_key]
    kc = crop["kc"]
    assert set(kc.keys()) == {"initial", "mid", "end"}

    for stage_name, entry in kc.items():
        missing = REQUIRED_STAGE_FIELDS - set(entry.keys())
        assert not missing, f"{crop_key}.{stage_name} missing fields: {missing}"
        assert entry["growth_stage"] == stage_name
        assert entry["classification"] in {"crop-specific", "group-level"}
        assert entry["source_url"] == EXPECTED_URL
        assert "Table 12" in entry["fao_reference"]
        assert isinstance(entry["assumptions_and_limitations"], str)
        assert len(entry["assumptions_and_limitations"].strip()) > 20

        has_single = "value" in entry and entry["value"] is not None
        has_range = "min" in entry and "max" in entry
        assert has_single != has_range, f"{crop_key}.{stage_name} must define either value or min/max range"
        if has_single:
            assert isinstance(entry["value"], (int, float))
            assert 0.0 < entry["value"] < 2.0
        else:
            assert isinstance(entry["min"], (int, float))
            assert isinstance(entry["max"], (int, float))
            assert 0.0 < entry["min"] < entry["max"] < 2.0


def test_tomato_fao56_values(kc_data):
    tomato_kc = kc_data["crops"]["tomato"]["kc"]
    assert tomato_kc["initial"]["value"] == pytest.approx(0.60)
    assert tomato_kc["initial"]["classification"] == "group-level"
    assert tomato_kc["mid"]["value"] == pytest.approx(1.15)
    assert tomato_kc["mid"]["classification"] == "crop-specific"
    assert "value" not in tomato_kc["end"]
    assert tomato_kc["end"]["min"] == pytest.approx(0.70)
    assert tomato_kc["end"]["max"] == pytest.approx(0.90)
    assert tomato_kc["end"]["classification"] == "crop-specific"


def test_zucchini_fao56_values(kc_data):
    zucchini_kc = kc_data["crops"]["zucchini"]["kc"]
    assert zucchini_kc["initial"]["value"] == pytest.approx(0.50)
    assert zucchini_kc["initial"]["classification"] == "group-level"
    assert zucchini_kc["mid"]["value"] == pytest.approx(0.95)
    assert zucchini_kc["mid"]["classification"] == "crop-specific"
    assert zucchini_kc["end"]["value"] == pytest.approx(0.75)
    assert zucchini_kc["end"]["classification"] == "crop-specific"


def test_blueberry_is_unavailable(kc_data):
    blueberry = kc_data["crops"]["blueberry"]
    assert blueberry["kc"] is None
    assert blueberry["status"] == "unavailable"
    assert isinstance(blueberry["note"], str) and len(blueberry["note"].strip()) > 20


def test_turkish_source_report_exists():
    assert REPORT_PATH.exists(), f"Missing report file: {REPORT_PATH}"
    content = REPORT_PATH.read_text(encoding="utf-8")
    assert EXPECTED_URL in content
    assert "0.60" in content and "1.15" in content and "0.70" in content and "0.90" in content
    assert "0.50" in content and "0.95" in content and "0.75" in content
    assert "Solanaceae" in content and "Cucurbitaceae" in content
