"""Sanity checks for processed datasets (no ML)."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
ZONES = [1, 2, 4, 5]
FUTURE = ["target_point_24h", "target_mean_24h", "water_vol_to_24h", "real_moisture_delta"]
TOL_S = 10 * 60


def load(z):
    f = pd.read_csv(ROOT / f"data/processed/zone_{z}_cleaned.csv", parse_dates=["ts"])
    t = pd.read_csv(ROOT / f"data/processed/zone_{z}_targets.csv", parse_dates=["ts", "target_ts_24h"])
    r = pd.read_csv(ROOT / f"data/raw/dataset_zone_{z}_preprocessed.csv", parse_dates=["ts"])
    return f, t, r


@pytest.mark.parametrize("z", ZONES)
def test_all_rows_kept_and_ordered(z):
    f, t, r = load(z)
    assert len(f) == len(t) == len(r)          # no documented exclusions
    assert f.ts.is_monotonic_increasing and not f.ts.duplicated().any()
    assert (f.ts.values == t.ts.values).all() and (f.ts.values == r.ts.values).all()
    assert {"ec", "ph", "soil_moisture"} <= set(f.columns)


def test_zones_keep_natural_sizes():
    sizes = {z: len(load(z)[0]) for z in ZONES}
    assert len(set(sizes.values())) > 1


@pytest.mark.parametrize("z", ZONES)
def test_no_future_columns_in_features(z):
    f, t, _ = load(z)
    assert not set(FUTURE) & set(f.columns)
    assert not [c for c in f.columns if c.startswith(("target_", "legacy_"))]


@pytest.mark.parametrize("z", ZONES)
def test_target_timestamp_alignment(z):
    f, t, _ = load(z)
    ok = t.target_ts_24h.notna()
    d = (t.target_ts_24h[ok] - t.ts[ok]).dt.total_seconds() - 86400
    assert (d.abs() <= TOL_S).all()
    assert t.target_sm_24h_point[~ok].isna().all()
    # target value equals actual soil moisture at target timestamp
    sm = f.set_index("ts").soil_moisture
    assert np.allclose(sm.loc[t.target_ts_24h[ok]].values, t.target_sm_24h_point[ok].values)


@pytest.mark.parametrize("z", ZONES)
def test_raw_not_modified_by_cleaning(z):
    f, _, r = load(z)
    same = f["weather_temp"].values == r["weather_temp"].values
    assert same.all()


def test_zone3_not_active():
    assert not list((ROOT / "data/raw").glob("*zone_3*"))
    assert not list((ROOT / "data/processed").glob("*zone_3*"))
    assert (ROOT / "data/archive/excluded_zone_3/dataset_zone_3_preprocessed.csv").exists()
