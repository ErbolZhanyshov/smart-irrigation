"""Validation tests for Phase 5: Feature Engineering & Modeling Data Preparation."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data.feature_engineering import (
    ACTIVE_ZONES,
    build_zone_features,
    get_clustering_feature_columns,
    get_feature_catalog,
    get_regression_feature_columns,
)

ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = ROOT / "data/processed/cleaned"
TARGET_DIR = ROOT / "data/processed"
MODEL_DIR = ROOT / "data/processed/modeling"
REG_DIR = MODEL_DIR / "regression"
CLUST_DIR = MODEL_DIR / "clustering"
REP_DIR = ROOT / "reports/phase_5"

FORBIDDEN_INPUT_COLS = {
    "target_sm_24h_point",
    "target_sm_24h_mean",
    "target_ts_24h",
    "target_offset_min",
    "target_sm_delta_24h",
    "n_valid_sm_next_24h",
    "irrigation_min_next_24h_UNVERIFIED",
    "legacy_target_point_24h",
    "legacy_target_mean_24h",
    "legacy_water_vol_to_24h",
    "legacy_real_moisture_delta",
    "water_vol_past_4h",
}


def test_target_and_defective_cols_excluded_from_input_features():
    with open(MODEL_DIR / "feature_lists.json") as f:
        fl = json.load(f)

    for key in [
        "regression_with_ec",
        "regression_without_ec",
        "regression_combined_with_ec",
        "regression_combined_without_ec",
        "clustering_with_ec",
        "clustering_without_ec",
    ]:
        cols = set(fl[key])
        assert not (cols & FORBIDDEN_INPUT_COLS), f"Forbidden columns in {key}: {cols & FORBIDDEN_INPUT_COLS}"
        assert not [c for c in cols if c.startswith(("target_", "legacy_"))]


def test_no_future_information_prefix_invariance():
    """Truncating input at row k must produce identical engineered features for all rows <= k."""
    df = pd.read_csv(CLEAN_DIR / "zone_1_cleaned.csv", parse_dates=["ts"])
    cutoff = 2500
    full_feat = build_zone_features(df, zone_id=1).iloc[:cutoff].reset_index(drop=True)
    trunc_feat = build_zone_features(df.iloc[:cutoff].copy(), zone_id=1).reset_index(drop=True)

    feat_cols = get_regression_feature_columns(include_ec=True, include_zone_id=True)
    for col in feat_cols:
        np.testing.assert_allclose(
            full_feat[col].to_numpy(dtype=np.float64),
            trunc_feat[col].to_numpy(dtype=np.float64),
            equal_nan=True,
            err_msg=f"Feature {col} changed when future rows were removed (leakage!)",
        )


def test_rolling_and_lags_respect_timestamp_gaps():
    """Verify Zone 1 row 32 (after a 37h gap) does not carry stale 4h irrigation or 1h lag."""
    df = pd.read_csv(CLEAN_DIR / "zone_1_cleaned.csv", parse_dates=["ts"])
    feat = build_zone_features(df, zone_id=1)
    # Row 32 is 2025-03-06 08:50:00, gap_prev_min = 2220.0 (37h)
    assert pd.isna(feat.loc[32, "irr_min_past_4h"])
    assert pd.isna(feat.loc[32, "sm_lag_1h"])
    assert pd.isna(feat.loc[32, "sm_roll_mean_3h"])


@pytest.mark.parametrize("z", ACTIVE_ZONES)
def test_per_zone_chronology_embargo_and_no_duplicates(z):
    tr = pd.read_csv(REG_DIR / f"zone_{z}/train.csv", parse_dates=["ts"])
    va = pd.read_csv(REG_DIR / f"zone_{z}/val.csv", parse_dates=["ts"])
    te = pd.read_csv(REG_DIR / f"zone_{z}/test.csv", parse_dates=["ts"])
    with open(REG_DIR / f"zone_{z}/split_metadata.json") as f:
        meta = json.load(f)

    for part in [tr, va, te]:
        assert part["ts"].is_monotonic_increasing
        assert not part["ts"].duplicated().any()
        assert part["target_sm_24h_point"].notna().all()
        assert set(part["zone_id"].unique()) == {z}

    # Strict chronological ordering & 24h embargo
    assert va["ts"].min() > pd.Timestamp(meta["train_max_target_ts"])
    assert te["ts"].min() > pd.Timestamp(meta["val_max_target_ts"])
    assert tr["ts"].max() < va["ts"].min()
    assert va["ts"].max() < te["ts"].min()


@pytest.mark.parametrize("name,expected_zones", [
    ("combined_all_zones", {1, 2, 4, 5}),
    ("combined_excl_zone4", {1, 2, 5}),
])
def test_combined_splits_no_cross_zone_timestamp_leakage(name, expected_zones):
    tr = pd.read_csv(REG_DIR / f"{name}/train.csv", parse_dates=["ts"])
    va = pd.read_csv(REG_DIR / f"{name}/val.csv", parse_dates=["ts"])
    te = pd.read_csv(REG_DIR / f"{name}/test.csv", parse_dates=["ts"])
    with open(REG_DIR / f"{name}/split_metadata.json") as f:
        meta = json.load(f)

    all_zones_seen = set(tr["zone_id"]) | set(va["zone_id"]) | set(te["zone_id"])
    assert all_zones_seen == expected_zones
    assert 3 not in all_zones_seen

    # No duplicate (ts, zone_id) in any split
    for part in [tr, va, te]:
        assert not part.duplicated(subset=["ts", "zone_id"]).any()
        assert part["target_sm_24h_point"].notna().all()

    # No shared timestamps across splits (prevents weather/soil-temp leakage across zones)
    tr_ts, va_ts, te_ts = set(tr["ts"]), set(va["ts"]), set(te["ts"])
    assert not (tr_ts & va_ts)
    assert not (va_ts & te_ts)
    assert not (tr_ts & te_ts)

    # 24h embargo respected globally
    assert va["ts"].min() > pd.Timestamp(meta["train_max_target_ts"])
    assert te["ts"].min() > pd.Timestamp(meta["val_max_target_ts"])


def test_zone3_excluded_everywhere():
    with open(MODEL_DIR / "feature_lists.json") as f:
        fl = json.load(f)
    assert fl["active_zones"] == [1, 2, 4, 5]
    assert fl["excluded_zones"] == [3]
    assert not (REG_DIR / "zone_3").exists()

    clust_meta = pd.read_csv(CLUST_DIR / "clustering_metadata_all_rows.csv")
    assert 3 not in set(clust_meta["zone_id"].unique())


def test_clustering_datasets_separated_and_clean():
    c_with = pd.read_csv(CLUST_DIR / "clustering_complete_with_ec.csv")
    c_no = pd.read_csv(CLUST_DIR / "clustering_complete_without_ec.csv")

    assert not c_with.isna().any().any()
    assert not c_no.isna().any().any()
    assert len(c_no) > len(c_with)  # dropping EC preserves Zone 2 & 5 end-of-season rows

    for df in [c_with, c_no]:
        assert "ts" not in df.columns
        assert "zone_id" not in df.columns
        assert not [c for c in df.columns if c.startswith(("target_", "legacy_"))]


def test_feature_catalog_and_reports_exist():
    cat = get_feature_catalog()
    saved_cat = pd.read_csv(REP_DIR / "feature_description_table.csv")
    assert len(cat) == len(saved_cat)
    assert (REP_DIR / "split_summary.csv").exists()
    assert (REP_DIR / "missing_values_modeling.csv").exists()
    assert (REP_DIR / "comparison_datasets_summary.csv").exists()
    assert (REP_DIR / "clustering_preparation_summary.csv").exists()
