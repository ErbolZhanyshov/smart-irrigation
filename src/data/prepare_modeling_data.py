"""Phase 5: Prepare leakage-free modeling datasets for regression and clustering.

Reads:
  - data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv (read-only)
  - data/processed/zone_{1,2,4,5}_targets.csv (read-only)

Writes:
  - data/processed/modeling/feature_lists.json
  - data/processed/modeling/regression/zone_{1,2,4,5}/{train,val,test}.csv
  - data/processed/modeling/regression/combined_all_zones/{train,val,test}.csv
  - data/processed/modeling/regression/combined_excl_zone4/{train,val,test}.csv
  - data/processed/modeling/clustering/*.csv and clustering_scaling_strategy.json
  - reports/phase_5/*.csv

No ML models or K-Means are trained here.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

from src.data.feature_engineering import (
    ACTIVE_ZONES,
    build_zone_features,
    get_clustering_feature_columns,
    get_feature_catalog,
    get_regression_feature_columns,
)

ROOT = Path(__file__).resolve().parents[2]
CLEAN_DIR = ROOT / "data/processed/cleaned"
TARGET_DIR = ROOT / "data/processed"
MODEL_DIR = ROOT / "data/processed/modeling"
REG_DIR = MODEL_DIR / "regression"
CLUST_DIR = MODEL_DIR / "clustering"
REP_DIR = ROOT / "reports/phase_5"

TARGETS = ["target_sm_24h_point", "target_sm_24h_mean"]
METADATA_FLAGS = [
    "ec_flag",
    "ph_flag",
    "soil_moisture_flag",
    "ec_zero_kept_flag",
    "sm_zero_kept_flag",
    "gap_prev_min",
    "long_missing_period_flag",
]


def load_zone_with_targets(zone: int) -> pd.DataFrame:
    """Load cleaned zone data, engineer backward-looking features, and attach targets."""
    if zone not in ACTIVE_ZONES:
        raise ValueError(f"Zone {zone} is not an active zone ({ACTIVE_ZONES}).")

    df_clean = pd.read_csv(CLEAN_DIR / f"zone_{zone}_cleaned.csv", parse_dates=["ts"])
    df_tgt = pd.read_csv(
        TARGET_DIR / f"zone_{zone}_targets.csv",
        parse_dates=["ts", "target_ts_24h"],
    )
    if not (df_clean["ts"].values == df_tgt["ts"].values).all():
        raise ValueError(f"Timestamp mismatch between cleaned and target files for Zone {zone}.")

    feat = build_zone_features(df_clean, zone_id=zone)
    feat["target_ts_24h"] = df_tgt["target_ts_24h"].values
    feat["target_sm_24h_point"] = df_tgt["target_sm_24h_point"].values
    feat["target_sm_24h_mean"] = df_tgt["target_sm_24h_mean"].values
    return feat


def chronological_embargo_split(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    align_by_timestamp: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """Split a chronologically sorted DataFrame into train/val/test with 24h embargo gaps.

    Ensures:
      - No row without valid `target_sm_24h_point` is included.
      - `min(val.ts) > max(train.target_ts_24h)` (no 24h target-horizon overlap).
      - `min(test.ts) > max(val.target_ts_24h)` (no 24h target-horizon overlap).
      - When `align_by_timestamp=True` (for multi-zone combined datasets), identical
        timestamps across zones are never split across different partitions.
    """
    valid = df[df["target_sm_24h_point"].notna()].copy()
    sort_cols = ["ts", "zone_id"] if "zone_id" in valid.columns else ["ts"]
    valid = valid.sort_values(sort_cols).reset_index(drop=True)
    n = len(valid)
    if n < 500:
        raise ValueError(f"Too few valid rows ({n}) to split.")

    if align_by_timestamp:
        tr_cutoff_ts = valid.loc[int(train_frac * n) - 1, "ts"]
        train = valid[valid["ts"] <= tr_cutoff_ts].copy()

        tr_max_target = train["target_ts_24h"].max()
        post_tr = valid[valid["ts"] > tr_max_target].reset_index(drop=True)
        # Split remaining rows roughly 50/50 after reserving ~24h * 4 zones (~288 rows half-buffer)
        n_zones_present = max(1, valid["zone_id"].nunique())
        mid_idx = max(1, (len(post_tr) // 2) - 72 * n_zones_present)
        val_cutoff_ts = post_tr.loc[mid_idx - 1, "ts"]
        val = valid[(valid["ts"] > tr_max_target) & (valid["ts"] <= val_cutoff_ts)].copy()

        val_max_target = val["target_ts_24h"].max()
        test = valid[valid["ts"] > val_max_target].copy()

        embargo_1_rows = int(((valid["ts"] > tr_cutoff_ts) & (valid["ts"] <= tr_max_target)).sum())
        embargo_2_rows = int(((valid["ts"] > val_cutoff_ts) & (valid["ts"] <= val_max_target)).sum())
    else:
        tr_end_idx = int(train_frac * n) - 1
        train = valid.iloc[: tr_end_idx + 1].copy()
        tr_max_target = train["target_ts_24h"].max()

        val_candidates = valid.index[valid["ts"] > tr_max_target]
        val_start_idx = int(val_candidates[0])
        rem_len = n - val_start_idx
        val_end_idx = min(val_start_idx + max(1, (rem_len // 2) - 72) - 1, n - 1)
        val = valid.iloc[val_start_idx : val_end_idx + 1].copy()

        val_max_target = val["target_ts_24h"].max()
        test_candidates = valid.index[valid["ts"] > val_max_target]
        test_start_idx = int(test_candidates[0])
        test = valid.iloc[test_start_idx:].copy()

        embargo_1_rows = val_start_idx - (tr_end_idx + 1)
        embargo_2_rows = test_start_idx - (val_end_idx + 1)

    meta = {
        "total_valid_target_rows": int(n),
        "train_rows": int(len(train)),
        "embargo_1_rows": int(embargo_1_rows),
        "val_rows": int(len(val)),
        "embargo_2_rows": int(embargo_2_rows),
        "test_rows": int(len(test)),
        "train_pct": round(100.0 * len(train) / n, 2),
        "val_pct": round(100.0 * len(val) / n, 2),
        "test_pct": round(100.0 * len(test) / n, 2),
        "train_start": str(train["ts"].min()),
        "train_end": str(train["ts"].max()),
        "train_max_target_ts": str(tr_max_target),
        "val_start": str(val["ts"].min()),
        "val_end": str(val["ts"].max()),
        "val_max_target_ts": str(val_max_target),
        "test_start": str(test["ts"].min()),
        "test_end": str(test["ts"].max()),
        "train_ec_missing_pct": round(100.0 * float(train["ec"].isna().mean()), 2),
        "val_ec_missing_pct": round(100.0 * float(val["ec"].isna().mean()), 2),
        "test_ec_missing_pct": round(100.0 * float(test["ec"].isna().mean()), 2),
        "train_mean_target_avail_pct": round(100.0 * float(train["target_sm_24h_mean"].notna().mean()), 2),
        "val_mean_target_avail_pct": round(100.0 * float(val["target_sm_24h_mean"].notna().mean()), 2),
        "test_mean_target_avail_pct": round(100.0 * float(test["target_sm_24h_mean"].notna().mean()), 2),
    }
    return train, val, test, meta


def _save_regression_splits(
    out_dir: Path,
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    feature_cols: List[str],
    meta: Dict,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    save_cols = ["ts", "zone_id"] + [c for c in feature_cols if c != "zone_id"] + TARGETS
    train[save_cols].to_csv(out_dir / "train.csv", index=False)
    val[save_cols].to_csv(out_dir / "val.csv", index=False)
    test[save_cols].to_csv(out_dir / "test.csv", index=False)
    with open(out_dir / "split_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)


def prepare_clustering_datasets(zone_frames: Dict[int, pd.DataFrame]) -> pd.DataFrame:
    """Prepare separate clustering datasets (no targets, no IDs in feature matrix)."""
    CLUST_DIR.mkdir(parents=True, exist_ok=True)
    combined = pd.concat([zone_frames[z] for z in ACTIVE_ZONES], ignore_index=True)
    combined = combined.sort_values(["ts", "zone_id"]).reset_index(drop=True)

    feat_with_ec = get_clustering_feature_columns(include_ec=True)
    feat_no_ec = get_clustering_feature_columns(include_ec=False)
    meta_cols = ["ts", "zone_id"] + METADATA_FLAGS

    # 1. All rows (for inspection / imputation experiments)
    combined[feat_with_ec].to_csv(CLUST_DIR / "clustering_all_rows_with_ec.csv", index=False)
    combined[meta_cols].to_csv(CLUST_DIR / "clustering_metadata_all_rows.csv", index=False)

    # 2. Complete cases WITH EC
    mask_with_ec = combined[feat_with_ec].notna().all(axis=1)
    combined.loc[mask_with_ec, feat_with_ec].to_csv(
        CLUST_DIR / "clustering_complete_with_ec.csv", index=False
    )
    combined.loc[mask_with_ec, meta_cols].to_csv(
        CLUST_DIR / "clustering_metadata_complete_with_ec.csv", index=False
    )

    # 3. Complete cases WITHOUT EC (preserves Zone 2 & 5 end-of-season observations)
    mask_no_ec = combined[feat_no_ec].notna().all(axis=1)
    combined.loc[mask_no_ec, feat_no_ec].to_csv(
        CLUST_DIR / "clustering_complete_without_ec.csv", index=False
    )
    combined.loc[mask_no_ec, meta_cols].to_csv(
        CLUST_DIR / "clustering_metadata_complete_without_ec.csv", index=False
    )

    # Scaling strategy specification (not fitted to any model yet)
    robust_cols = [
        "weather_rain",
        "irrigation_duration_minutes",
        "irr_min_past_4h",
        "rain_sum_past_24h",
    ]
    cyclical_cols = ["hour_sin", "hour_cos", "doy_sin", "doy_cos"]
    standard_cols = [c for c in feat_with_ec if c not in robust_cols and c not in cyclical_cols]

    scaling_strategy = {
        "note": "Scaling strategy for future K-Means experiments. Fit scalers only in Phase 6+.",
        "standard_scaler_features": standard_cols,
        "robust_scaler_features": robust_cols,
        "already_bounded_cyclical_features": cyclical_cols,
        "excluded_columns": ["ts", "zone_id"] + TARGETS + METADATA_FLAGS,
        "datasets": {
            "all_rows_with_ec": int(len(combined)),
            "complete_with_ec": int(mask_with_ec.sum()),
            "complete_without_ec": int(mask_no_ec.sum()),
        },
    }
    with open(CLUST_DIR / "clustering_scaling_strategy.json", "w") as f:
        json.dump(scaling_strategy, f, indent=2)

    # Summary CSV per zone
    summary_rows = []
    for z in ACTIVE_ZONES:
        zm = combined["zone_id"] == z
        summary_rows.append({
            "zone_id": z,
            "total_rows": int(zm.sum()),
            "complete_with_ec_rows": int((zm & mask_with_ec).sum()),
            "complete_with_ec_pct": round(100.0 * float((zm & mask_with_ec).sum()) / int(zm.sum()), 2),
            "complete_without_ec_rows": int((zm & mask_no_ec).sum()),
            "complete_without_ec_pct": round(100.0 * float((zm & mask_no_ec).sum()) / int(zm.sum()), 2),
        })
    summary_rows.append({
        "zone_id": "ALL",
        "total_rows": int(len(combined)),
        "complete_with_ec_rows": int(mask_with_ec.sum()),
        "complete_with_ec_pct": round(100.0 * float(mask_with_ec.sum()) / len(combined), 2),
        "complete_without_ec_rows": int(mask_no_ec.sum()),
        "complete_without_ec_pct": round(100.0 * float(mask_no_ec.sum()) / len(combined), 2),
    })
    return pd.DataFrame(summary_rows)


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REG_DIR.mkdir(parents=True, exist_ok=True)
    REP_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load & engineer features for each active zone
    zone_frames: Dict[int, pd.DataFrame] = {}
    for z in ACTIVE_ZONES:
        zone_frames[z] = load_zone_with_targets(z)

    reg_cols_with_ec = get_regression_feature_columns(include_ec=True, include_zone_id=False)
    reg_cols_no_ec = get_regression_feature_columns(include_ec=False, include_zone_id=False)
    reg_comb_with_ec = get_regression_feature_columns(include_ec=True, include_zone_id=True)
    reg_comb_no_ec = get_regression_feature_columns(include_ec=False, include_zone_id=True)

    feature_lists = {
        "regression_with_ec": reg_cols_with_ec,
        "regression_without_ec": reg_cols_no_ec,
        "regression_combined_with_ec": reg_comb_with_ec,
        "regression_combined_without_ec": reg_comb_no_ec,
        "targets": TARGETS,
        "clustering_with_ec": get_clustering_feature_columns(include_ec=True),
        "clustering_without_ec": get_clustering_feature_columns(include_ec=False),
        "active_zones": ACTIVE_ZONES,
        "excluded_zones": [3],
    }
    with open(MODEL_DIR / "feature_lists.json", "w") as f:
        json.dump(feature_lists, f, indent=2)

    # 2. Per-zone chronological splits with 24h embargo
    split_rows = []
    for z in ACTIVE_ZONES:
        tr, va, te, meta = chronological_embargo_split(zone_frames[z], align_by_timestamp=False)
        _save_regression_splits(REG_DIR / f"zone_{z}", tr, va, te, reg_cols_with_ec, meta)
        split_rows.append({"dataset": f"zone_{z}", **meta})

    # 3. Combined multi-zone splits (global timestamp boundaries to prevent cross-zone weather leakage)
    comb_all = pd.concat([zone_frames[z] for z in ACTIVE_ZONES], ignore_index=True)
    tr_a, va_a, te_a, meta_a = chronological_embargo_split(comb_all, align_by_timestamp=True)
    _save_regression_splits(REG_DIR / "combined_all_zones", tr_a, va_a, te_a, reg_comb_with_ec, meta_a)
    split_rows.append({"dataset": "combined_all_zones", **meta_a})

    comb_no_z4 = pd.concat([zone_frames[z] for z in [1, 2, 5]], ignore_index=True)
    tr_nz4, va_nz4, te_nz4, meta_nz4 = chronological_embargo_split(comb_no_z4, align_by_timestamp=True)
    _save_regression_splits(REG_DIR / "combined_excl_zone4", tr_nz4, va_nz4, te_nz4, reg_comb_with_ec, meta_nz4)
    split_rows.append({"dataset": "combined_excl_zone4", **meta_nz4})

    pd.DataFrame(split_rows).to_csv(REP_DIR / "split_summary.csv", index=False)

    # 4. Feature description table
    catalog = get_feature_catalog()
    catalog.to_csv(REP_DIR / "feature_description_table.csv", index=False)

    # 5. Missing values summary on prepared regression datasets (combined_all_zones)
    miss_rows = []
    for col in reg_comb_with_ec:
        miss_rows.append({
            "feature": col,
            "train_missing_count": int(tr_a[col].isna().sum()),
            "train_missing_pct": round(100.0 * float(tr_a[col].isna().mean()), 2),
            "val_missing_count": int(va_a[col].isna().sum()),
            "val_missing_pct": round(100.0 * float(va_a[col].isna().mean()), 2),
            "test_missing_count": int(te_a[col].isna().sum()),
            "test_missing_pct": round(100.0 * float(te_a[col].isna().mean()), 2),
        })
    pd.DataFrame(miss_rows).to_csv(REP_DIR / "missing_values_modeling.csv", index=False)

    # 6. Comparison datasets summary
    comp_rows = [
        {
            "experiment": "all_zones_with_ec",
            "zones": "1,2,4,5",
            "n_features": len(reg_comb_with_ec),
            "train_rows": len(tr_a),
            "val_rows": len(va_a),
            "test_rows": len(te_a),
            "notes": "Includes EC (100% missing in Zone 2 val/test and Zone 5 test).",
        },
        {
            "experiment": "all_zones_without_ec",
            "zones": "1,2,4,5",
            "n_features": len(reg_comb_no_ec),
            "train_rows": len(tr_a),
            "val_rows": len(va_a),
            "test_rows": len(te_a),
            "notes": "Excludes EC so all zones have uniform sensor availability at test time.",
        },
        {
            "experiment": "excl_zone4_with_ec",
            "zones": "1,2,5",
            "n_features": len(reg_comb_with_ec),
            "train_rows": len(tr_nz4),
            "val_rows": len(va_nz4),
            "test_rows": len(te_nz4),
            "notes": "Excludes high-moisture/high-irrigation Zone 4 (zucchini).",
        },
        {
            "experiment": "excl_zone4_without_ec",
            "zones": "1,2,5",
            "n_features": len(reg_comb_no_ec),
            "train_rows": len(tr_nz4),
            "val_rows": len(va_nz4),
            "test_rows": len(te_nz4),
            "notes": "Excludes both Zone 4 and EC.",
        },
    ]
    pd.DataFrame(comp_rows).to_csv(REP_DIR / "comparison_datasets_summary.csv", index=False)

    # 7. Clustering preparation
    clust_summary = prepare_clustering_datasets(zone_frames)
    clust_summary.to_csv(REP_DIR / "clustering_preparation_summary.csv", index=False)


if __name__ == "__main__":
    main()
