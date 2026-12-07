"""Validation tests for data/processed/cleaned/ datasets (no ML)."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data/processed/cleaned"
RAW_DIR = ROOT / "data/raw"
ZONES = [1, 2, 4, 5]
FUTURE = ["target_point_24h", "target_mean_24h", "water_vol_to_24h", "real_moisture_delta"]


@pytest.mark.parametrize("z", ZONES)
def test_cleaned_rows_and_chronology(z):
    c = pd.read_csv(CLEAN_DIR / f"zone_{z}_cleaned.csv", parse_dates=["ts"])
    r = pd.read_csv(RAW_DIR / f"dataset_zone_{z}_preprocessed.csv", parse_dates=["ts"])
    assert len(c) == len(r)
    assert c.ts.is_monotonic_increasing and not c.ts.duplicated().any()
    assert (c.ts.values == r.ts.values).all()


@pytest.mark.parametrize("z", ZONES)
def test_no_impossible_ph_or_ec(z):
    c = pd.read_csv(CLEAN_DIR / f"zone_{z}_cleaned.csv")
    ph = c["ph"].dropna()
    ec = c["ec"].dropna()
    assert (ph >= 1.0).all() and (ph <= 9.0).all()
    assert (ec >= 0.0).all() and (ec <= 2000.0).all()


def test_plausible_zeros_and_extremes_preserved():
    c2 = pd.read_csv(CLEAN_DIR / "zone_2_cleaned.csv")
    assert (c2["ec"] == 0).sum() == 55
    assert (c2["ec_flag"] == 3).sum() == 55

    c4 = pd.read_csv(CLEAN_DIR / "zone_4_cleaned.csv")
    assert (c4["soil_moisture"] == 100).sum() == 260

    c5 = pd.read_csv(CLEAN_DIR / "zone_5_cleaned.csv")
    assert (c5["soil_moisture"] == 0).sum() == 5
    assert (c5["soil_moisture_flag"] == 3).sum() == 5
    assert (c5["ph_flag"] == 1).sum() == 33
    assert (c5["ph_flag"] == 3).sum() == 12


@pytest.mark.parametrize("z", ZONES)
def test_quality_flags_valid_and_no_future_cols(z):
    c = pd.read_csv(CLEAN_DIR / f"zone_{z}_cleaned.csv")
    for col in ["ec_flag", "ph_flag", "soil_moisture_flag"]:
        assert set(c[col].unique()) <= {0, 1, 2, 3}
    assert set(c["long_missing_period_flag"].unique()) <= {0, 1}
    assert not set(FUTURE) & set(c.columns)
    assert not [col for col in c.columns if col.startswith(("target_", "legacy_"))]


def test_audit_log_exists():
    log = pd.read_csv(ROOT / "reports/data_cleaning_log.csv")
    assert {"Zone", "Timestamp", "Column", "Original_value", "New_value", "Action", "Reason"} <= set(log.columns)
    assert len(log) > 0
