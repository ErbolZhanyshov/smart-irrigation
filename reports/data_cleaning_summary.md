# Data Cleaning and Missing Value Treatment Summary

**Backup:** `data/backup/processed_before_cleaning/` (created before any modification).  
**Input:** `data/processed/zone_{1,2,4,5}_cleaned.csv` (left unchanged).  
**Output:** `data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv`.  
**Raw data:** `data/raw/` verified unchanged via MD5 checksums. Zone 3 remains archived in `data/archive/excluded_zone_3/`.  
**Script:** [clean_processed_datasets.py](file:///Users/bozui/smart-irrigation/src/preprocessing/clean_processed_datasets.py)  
**Audit Log:** [data_cleaning_log.csv](file:///Users/bozui/smart-irrigation/reports/data_cleaning_log.csv) (6,832 total entries across prior + current cleaning).  
**Figures:** `reports/figures/data_cleaning/` (`zone5_ph_before_after.png`, `missing_counts_before_after.png`, `quality_flags_breakdown.png`).

---

## 1. Investigation of Suspicious Sensor Readings

### Zone 1 – Soil Moisture (81 sudden jumps > 20 percentage points)
- **Evidence:** Across 118 total jumps > 20 percentage points (within ≤ 20 min), 33 coincide with logged irrigation, 6 with rainfall, and 81 have neither immediate irrigation nor rain. Inspecting all 81 "neither" cases shows **0 single-point spikes** (none revert on the next reading) and **81 sustained shifts**; 25 also have `water_vol_past_4h > 0`, and many occur at standard irrigation hours (e.g., 06:00–10:00, such as `2025-06-09 06:20:00`: 37% → 67% → 65.5%).
- **Decision:** **Preserve all 81 records.** These reflect sustained soil wetting/drying steps (likely unlogged or slightly offset irrigation) rather than single-point sensor glitches.

### Zone 5 – EC (144 sudden changes > 100)
- **Evidence:** Of 144 jumps > 100 (within ≤ 20 min), 27 coincide with irrigation, 40 with rain, and 65 have `water_vol_past_4h > 0`; 132 are sustained shifts and 12 are peaks that decay smoothly over subsequent readings (e.g., `2025-03-03 06:30:00`: 198 → 350 → 261), with 24 accompanied by concurrent pH changes > 0.3.
- **Decision:** **Preserve all plausible EC changes.** Confirmed sensor-fault periods (31 corrupt start-up frames + 2,326 sustained zero outage records) remain `NaN` (`ec_flag=1`).

### Zone 5 – Soil Moisture (441 NaN + 5 zeros)
- **Evidence:** 441 records were previously marked `NaN` (31 corrupt Feb start-up frames + 410 outage/glitch zeros in late September). The 5 remaining `0.0` records (`2025-09-16` to `2025-09-19`) are each immediately flanked by 1%–2% soil moisture readings (e.g., `1.0 → 1.0 → 0.0 → 1.0 → 1.0`).
- **Decision:** **Preserve all 5 `0.0` records** as plausible dry-soil measurements and mark them with `soil_moisture_flag=3` (suspicious/edge but retained) and `sm_zero_kept_flag=1`.

### Zone 4 – Soil Moisture (260 records at 100%)
- **Evidence:** Observed across 49 days; 155 occur alongside rainfall, irrigation, or `water_vol_past_4h > 0`. Neighboring values approach 100% smoothly (`99.4, 99.5, 99.67, 99.75, 99.83, 99.92, 100.0`).
- **Decision:** **Preserve all 260 records.** This represents physical soil saturation / sensor upper ceiling.

---

## 2. Corrections & Missing Value Treatment

| Zone | Column | Action | Count | Details |
|---|---|---|---|---|
| 5 | `ph` | Set to `NaN` (`ph_flag=1`) | 2 (total 33) | `2025-07-02 23:40:00` (`0.005814`) and `23:50:00` (`0.011628`). Residual interpolation artefacts next to a multi-day gap; not interpolated. |
| 5 | `ph` | Retained & flagged (`ph_flag=3`) | 12 | `pH 3.0–3.4` coinciding with high EC (possible fertigation/acid dosing). |
| 2 | `ec` | Retained & flagged (`ec_flag=3`) | 55 | Short `EC==0` runs (< 6 consecutive records) kept for review; 3,927 sustained outage zeros remain `NaN` (`ec_flag=1`). |
| 5 | `soil_moisture` | Retained & flagged (`soil_moisture_flag=3`) | 5 | Plausible dry-soil `0.0` readings in late September; 441 fault/outage records remain `NaN` (`soil_moisture_flag=1`). |
| 2 | `ph` | Short-gap interpolated (`ph_flag=2`) | 1 | `2025-03-03 11:20:00` (prior single-point outlier `3.0` within ≤ 30 min gap). |

### Missing Value & Imputation Policy
- **Short gaps (≤ 30 min):** Only 1 value (Zone 2 `ph`) qualified for time-based linear interpolation. No new ≤ 30 min gaps existed in `ec`, `ph`, or `soil_moisture`. Soil moisture is never automatically interpolated across potential irrigation/rain events.
- **Long gaps (> 30 min):** Left as `NaN` (no forward/backward fill, no artificial generation). Flagged via `long_missing_period_flag=1`.
- **Median / KNN imputation:** Not applied to the saved datasets to avoid global-statistics leakage across time; if used during modeling, parameters must be fit strictly on the training split.
- **Weather variables:** Identical across zones at matching timestamps (shared weather source); preserved as-is without treating them as independent local sensors.

---

## 3. Quality Flag Schema

- `ec_flag`, `ph_flag`, `soil_moisture_flag`:
  - `0`: Original valid measurement
  - `1`: Confirmed invalid sensor reading (set to `NaN`)
  - `2`: Short-gap interpolated value (≤ 30 min)
  - `3`: Suspicious but retained measurement
- `ec_zero_kept_flag`, `sm_zero_kept_flag`: `1` where short/plausible zeros are retained.
- `long_missing_period_flag`: `1` when `gap_prev_min > 30` or inside a ≥ 6-record `NaN` outage block.

---

## 4. Before vs. After Statistics & Validation

- **Row counts (unchanged, natural sizes preserved):** Zone 1: `9,531`, Zone 2: `11,929`, Zone 4: `12,676`, Zone 5: `11,814`.
- **Missing value changes:** Only Zone 5 `ph` changed (`31 → 33` missing, `0.262% → 0.279%`).
  - Zone 5 `ph` stats: `min` improved from `0.0058` to `3.0000`, `mean` `4.9864 → 4.9872`, `std` `0.4864 → 0.4821` (`median=5.0` unchanged).
- **Data leakage check:** Zero future-derived columns exist in `data/processed/cleaned/`. All flags and `gap_prev_min` are computed from past/current information only (except the single 1-step `2025-03-03 11:20:00` pH interpolation within a ≤ 30 min gap, which is strictly local). No global dataset statistics were used to fill values.
- **Validation tests:** `pytest -v tests` → **32 passed in 0.84s** (`tests/test_cleaned_data.py` + `tests/test_processed_data.py`).
- **Checksums:** `data/raw/*.csv` and `data/processed/*.csv` verified unchanged via MD5.
