"""Phase 8: prepare the leakage-free datasets of the soil-state estimation model.

Reads:   data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv (read-only)
Writes:  data/processed/modeling/soil_state/zone_{1,2,4,5}_features.csv
         data/processed/modeling/soil_state/split_metadata.json
         data/processed/modeling/soil_state/target_availability.csv
         data/processed/modeling/soil_state/feature_description_table.csv

The combined experiment is the vertical stack of the four zone files (plus the zone_id feature); its
chronological boundaries are timestamps, so one timestamp is never split across partitions.
No model is trained here.
"""
from __future__ import annotations

import json
from typing import Dict

import pandas as pd

from src.data.soil_state_features import (
    ACTIVE_ZONES,
    CURRENT_INPUTS,
    DATASETS,
    SOIL_STATE_DIR,
    SPLIT_METADATA_PATH,
    TARGETS,
    TARGET_LABELS,
    build_dataset_frame,
    build_split_metadata,
    history_feature_names,
    zone_features_path,
)

FEATURE_DESCRIPTIONS: Dict[str, str] = {
    "weather_temp": "Anlık hava sıcaklığı (°C)",
    "weather_humidity": "Anlık bağıl nem (%)",
    "weather_rain": "Anlık yağış (ham birim)",
    "irrigation_duration_minutes": "Anlık sulama süresi (dk / 10 dk kayıt)",
    "hours_since_last_irrigation": "Son sulamadan bu yana geçen saat",
    "hours_since_last_rain": "Son yağıştan bu yana geçen saat",
    "zone_id": "Bölge numarası (yalnızca birleşik deneyde)",
}


def describe(feature: str) -> str:
    if feature in FEATURE_DESCRIPTIONS:
        return FEATURE_DESCRIPTIONS[feature]
    hours = feature.split("_")[-1]
    if feature.startswith("rain_sum_past"):
        return f"Geçmiş {hours} toplam yağış"
    if feature.startswith("irr_min_past"):
        return f"Geçmiş {hours} toplam sulama süresi (dk)"
    if feature.startswith("temp_roll_mean"):
        return f"Geçmiş {hours} ortalama hava sıcaklığı"
    if feature.startswith("humidity_roll_mean"):
        return f"Geçmiş {hours} ortalama bağıl nem"
    return feature


def main() -> None:
    SOIL_STATE_DIR.mkdir(parents=True, exist_ok=True)
    frames: Dict[str, pd.DataFrame] = {}
    availability = []
    for zone in ACTIVE_ZONES:
        frame = build_dataset_frame(f"zone_{zone}")
        frame.to_csv(zone_features_path(zone), index=False)
        frames[f"zone_{zone}"] = frame
        for key in TARGETS:
            col = frame[f"target_{key}"]
            availability.append({
                "zone": zone,
                "target": key,
                "rows": int(len(frame)),
                "valid_rows": int(col.notna().sum()),
                "missing_pct": round(100.0 * float(col.isna().mean()), 2),
                "first_valid_ts": frame.loc[col.notna(), "ts"].min(),
                "last_valid_ts": frame.loc[col.notna(), "ts"].max(),
            })
    frames["combined_all_zones"] = pd.concat([frames[f"zone_{z}"] for z in ACTIVE_ZONES], ignore_index=True)
    frames["combined_all_zones"] = frames["combined_all_zones"].sort_values(["ts", "zone_id"]).reset_index(drop=True)

    metadata = build_split_metadata({d: frames[d] for d in DATASETS})
    with open(SPLIT_METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    pd.DataFrame(availability).to_csv(SOIL_STATE_DIR / "target_availability.csv", index=False)

    rows = []
    for feature in CURRENT_INPUTS + history_feature_names() + ["zone_id"]:
        rows.append({
            "feature": feature,
            "group": "anlık girdi" if feature in CURRENT_INPUTS else ("bölge" if feature == "zone_id" else "geçmiş (girdilerden türetilmiş)"),
            "description": describe(feature),
        })
    pd.DataFrame(rows).to_csv(SOIL_STATE_DIR / "feature_description_table.csv", index=False)

    print("Soil-state datasets written to", SOIL_STATE_DIR)
    for dataset, per_target in metadata["datasets"].items():
        for key, info in per_target.items():
            print(
                f"{dataset:19s} {key:17s} train={info['train_rows']:6d} val={info['val_rows']:5d} "
                f"test={info['test_rows']:5d} status={info['status']}"
            )
    print("Targets:", {k: TARGET_LABELS[k] for k in TARGETS})


if __name__ == "__main__":
    main()
