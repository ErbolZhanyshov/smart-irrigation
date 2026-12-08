# Phase 5: Feature Engineering & Modeling Data Preparation Report

**Project:** Smart Irrigation System  
**Active Zones:** Zone 1 (Open-field tomato), Zone 2 (Open-field tomato), Zone 4 (Zucchini), Zone 5 (Blueberry)  
**Excluded Zone:** Zone 3 (`data/archive/excluded_zone_3/`)  
**Scope:** Strictly data preparation and feature engineering. No machine learning models or K-Means clustering were trained or evaluated.  
**Inputs (Read-Only):** `data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv` and `data/processed/zone_{1,2,4,5}_targets.csv`  
**Scripts & Notebook:**
- [feature_engineering.py](file:///Users/bozui/smart-irrigation/src/data/feature_engineering.py)
- [prepare_modeling_data.py](file:///Users/bozui/smart-irrigation/src/data/prepare_modeling_data.py)
- [05_feature_engineering.ipynb](file:///Users/bozui/smart-irrigation/notebooks/05_feature_engineering.ipynb)
- [test_phase5_modeling_data.py](file:///Users/bozui/smart-irrigation/tests/test_phase5_modeling_data.py)

---

## 1. Selected Features and Rationale

From the 26 columns in `cleaned/zone_{z}_cleaned.csv` and newly engineered backward-looking features, **48 per-zone regression features** (49 with `zone_id` for combined multi-zone datasets) and **18 clustering features** (17 without `ec`) were selected. See [feature_description_table.csv](file:///Users/bozui/smart-irrigation/reports/phase_5/feature_description_table.csv) for the complete 65-row catalog.

| Group | Selected Features | Rationale |
|---|---|---|
| **Soil measurements** | `soil_moisture`, `soil_temperature_0-7cm`, `soil_temperature_7-18cm`, `ph`, `ec` (optional) | Core physical state of the root zone; `soil_moisture` is the primary autoregressive anchor, while `ec` and `ph` correlate strongly with moisture in Zones 1 & 2. |
| **Weather measurements** | `weather_temp`, `weather_humidity`, `weather_rain`, `weather_pressure`, `weather_wind_speed`, `weather_radiation` | Evaporative demand and precipitation drivers (shared across zones at matching timestamps). |
| **Irrigation (instantaneous)** | `irrigation_duration_minutes` | Direct actuator input (0–10 min per 10-min slot). |
| **Calendar & cyclical time** | `hour`, `dayofweek`, `month`, `dayofyear`, `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `doy_sin`, `doy_cos` | Captures diurnal evapotranspiration/irrigation cycles and seasonal trends without boundary discontinuities. |
| **Gap-aware SM lags & changes** | `sm_lag_{1h,3h,6h,12h,24h}`, `sm_diff_{1h,3h,6h,12h,24h}` | Autoregressive moisture level and recent wetting/drying trajectory. |
| **Backward rolling SM** | `sm_roll_mean_{3h,6h,24h}`, `sm_roll_std_{3h,6h,24h}` | Smoothed recent moisture state and short-term volatility. |
| **Backward irrigation & rain sums** | `irr_min_past_{1h,4h,24h}`, `rain_sum_past_{1h,6h,24h}` | True time-window cumulative water inputs. |
| **Backward weather rolling** | `temp_roll_mean_24h`, `humidity_roll_mean_24h`, `radiation_roll_mean_24h` | 24-hour atmospheric drying/wetting context. |
| **Event recency** | `hours_since_last_irrigation`, `hours_since_last_rain` | Captures post-event drainage/decay phase. |

---

## 2. Excluded Features and Rationale

| Column / Group | Exclusion Reason |
|---|---|
| `water_vol_past_4h` (raw) | **Critical defect discovered during inspection:** Computed in the original dataset over a **24-row** window rather than a **4-hour timestamp** window. For example, in Zone 1, irrigation on `2025-03-04 16:30–16:50` (`30.8 L`) remained frozen at `30.8` on `2025-03-06 08:50` (37 hours later) and `22.0` on `2025-03-08 09:50` (nearly 4 days later) across multi-day logger gaps. Replaced by true time-based `irr_min_past_4h`. |
| `irr_vol_past_4h_est` | Computed for audit (`irr_min_past_4h * 1.1` L/min), but excluded from `X` to avoid exact linear collinearity with `irr_min_past_4h` (and because flow volume is estimated, not independently metered). |
| `day`, `day_period`, `quarter` | Non-informative (`day` of month) or coarse categorical proxies superseded by `hour_sin`/`hour_cos`, `month`, and `doy_sin`/`doy_cos`. |
| `ec_flag`, `ph_flag`, `soil_moisture_flag`, `ec_zero_kept_flag`, `sm_zero_kept_flag`, `gap_prev_min`, `long_missing_period_flag` | Audit/metadata flags kept for data-quality inspection and clustering metadata, excluded from model inputs so models do not learn logger-outage artifacts. |
| `target_*`, `legacy_*`, `n_valid_sm_next_24h`, `irrigation_min_next_24h_UNVERIFIED` | Future target or auxiliary/legacy columns — strictly excluded from all input feature matrices. |

![Zone 1 raw water_vol_past_4h bug vs true 4h window](figures/phase_5/04_water_vol_bug_vs_time_window.png)

---

## 3. Temporal Feature Engineering

All temporal features are computed solely from `ts` and observations at `t <= ts`:
- **Calendar:** `hour` (0–23), `dayofweek` (0–6), `month` (2–9), `dayofyear` (42–266).
- **Cyclical:**
  - `hour_sin`, `hour_cos` using fractional hour `(hour + minute/60) / 24`.
  - `dow_sin`, `dow_cos` using `dayofweek / 7`.
  - `doy_sin`, `doy_cos` using `dayofyear / 365.25`.
- **Event recency:** `hours_since_last_irrigation` and `hours_since_last_rain` track `(ts - last_positive_event_ts) / 3600` via forward-filled event timestamps (strictly `<= ts`; `NaN` prior to the first observed event).

---

## 4. Handling Timestamp Gaps

Irregular logger gaps (up to `77.3 h` in Zone 1, `200.0 h` in Zone 2, `69.7 h` in Zone 4, and `338.0 h` in Zone 5) mean row counts cannot be treated as fixed time intervals:
1. **Exact timestamp-matched lags (`_exact_backward_lag`):** Matches `ts - lag` within `±10 min` (`LAG_TOLERANCE`) and strictly `< ts`. If no valid reading exists in that window, the lag and its corresponding `sm_diff_*` are `NaN`.
2. **Time-indexed rolling windows with coverage thresholds:** Uses `df.set_index("ts").rolling(window, min_periods=...)` with `min_periods` set to **50% of nominal 10-minute slots** (`3` for 1h, `9` for 3h, `12` for 4h, `18` for 6h, `72` for 24h). Sparse windows across logger outages return `NaN` rather than stale averages or false-zero sums.

---

## 5. Missing Value Handling

- **No global imputation:** Mean, median, global `ffill`/`bfill`, and long-gap interpolation were NOT applied.
- **Zero-value preservation:** Meaningful zeros (`55` short `ec == 0` in Zone 2, `5` dry-soil `soil_moisture == 0` in Zone 5, `irrigation_duration_minutes == 0`, `weather_rain == 0`) are preserved.
- **EC missingness across splits:** Because `ec` drops out near the end of the season in Zone 2 (`32.9%` overall) and Zone 5 (`20.0%` overall), `ec` is **100.0% missing** in Zone 2 Validation & Test, **100.0% missing** in Zone 5 Test, and **100.0% missing** in `combined_excl_zone4` Test.
- **Model-appropriate handling in Phase 6:** Tree models (LightGBM/XGBoost) can ingest native `NaN`s in lags/rolling/EC; linear or neural models will require train-only imputation inside a `Pipeline` or dropping `ec` via the `without_ec` comparison set.

![EC missingness across splits](figures/phase_5/02_ec_missingness_across_splits.png)
![Feature missingness heatmap](figures/phase_5/03_feature_missingness_heatmap.png)

---

## 6. Preservation of the 24-Hour Targets

Existing targets from `data/processed/zone_{z}_targets.csv` were preserved without modification:
- `target_sm_24h_point` (primary): valid `soil_moisture` closest to `ts + 24h` within `±10 min`, requiring valid `soil_moisture` at `ts`. Available for `7,822` (Zone 1), `9,791` (Zone 2), `10,756` (Zone 4), and `9,833` (Zone 5) rows.
- `target_sm_24h_mean` (secondary): mean valid `soil_moisture` in `(ts, ts + 24h]` requiring `>= 108` valid records and max internal gap `<= 60 min`.
- Rows with missing `target_sm_24h_point` are excluded from all supervised regression splits.

---

## 7. Chronological Train / Validation / Test Splits

All splits are strictly chronological (no random `train_test_split`) with **24-hour embargo gaps** (`min(val.ts) > max(train.target_ts_24h)` and `min(test.ts) > max(val.target_ts_24h)`):

| Dataset | Valid Rows | Train (Embargo 1) | Val (Embargo 2) | Test | Train % / Val % / Test % |
|---|---:|---:|---:|---:|---|
| `zone_1` | 7,822 | 5,475 (144) | 1,029 (144) | 1,030 | 69.99% / 13.16% / 13.17% |
| `zone_2` | 9,791 | 6,853 (144) | 1,325 (144) | 1,325 | 69.99% / 13.53% / 13.53% |
| `zone_4` | 10,756 | 7,529 (144) | 1,469 (142) | 1,472 | 70.00% / 13.66% / 13.69% |
| `zone_5` | 9,833 | 6,883 (126) | 1,340 (144) | 1,340 | 70.00% / 13.63% / 13.63% |
| `combined_all_zones` | 38,202 | 26,742 (552) | 5,167 (432) | 5,309 | 70.00% / 13.53% / 13.90% |
| `combined_excl_zone4` | 27,446 | 19,213 (413) | 3,694 (288) | 3,838 | 70.00% / 13.46% / 13.98% |

![Chronological splits and 24h embargo timeline](figures/phase_5/01_chronological_splits_and_embargo.png)

---

## 8. Data Leakage Prevention

1. **Prefix-invariance verified:** Truncating a zone's time series at row `k` produces bit-for-bit identical engineered features for all rows `<= k` (`test_no_future_information_prefix_invariance`).
2. **24-hour embargo gaps:** No validation or test observation falls inside the 24-hour target horizon of any training/validation sample.
3. **Cross-zone weather alignment:** Because weather and soil temperatures are shared across zones at matching timestamps, `combined_all_zones` and `combined_excl_zone4` use **global timestamp cutoffs** so identical timestamps never appear in two different splits (`test_combined_splits_no_cross_zone_timestamp_leakage`).
4. **Target isolation:** All `target_*` and `legacy_*` columns are verified absent from `feature_lists.json` and clustering matrices.

---

## 9. Regression vs. Clustering Datasets

| Aspect | Regression (`modeling/regression/`) | Clustering (`modeling/clustering/`) |
|---|---|---|
| **Goal** | Supervised 24h-ahead `soil_moisture` prediction | Unsupervised K-Means regime discovery |
| **Row scope** | Rows with valid `target_sm_24h_point`, split into Train/Val/Test | All active-zone rows (`45,950`), plus complete-case subsets |
| **Feature count** | 48 per-zone / 49 combined (or 47/48 without EC) | 18 with EC / 17 without EC |
| **Targets & IDs** | `target_sm_24h_point`, `target_sm_24h_mean` included as targets; `zone_id` in combined | Strictly excluded from feature CSVs (`ts`, `zone_id`, flags stored in companion `clustering_metadata_*.csv`) |
| **Missingness** | Preserved as `NaN` for model-specific pipelines | `clustering_complete_with_ec.csv` (`25,226` rows, 54.9%) and `clustering_complete_without_ec.csv` (`30,976` rows, 67.4%) |
| **Scaling** | Deferred to Phase 6 train-only `Pipeline` | Strategy saved in `clustering_scaling_strategy.json` (`RobustScaler` for zero-inflated rain/irrigation, `StandardScaler` for continuous sensors, raw cyclical sin/cos) |

---

## 10. Limitations & Unresolved Decisions for Phase 6

1. **EC availability at test time:** Zone 2 and Zone 5 have 100% missing EC in Test. Phase 6 should compare `with_ec` vs `without_ec` using `feature_lists.json`.
2. **Seasonal shift:** All zones span Feb/Mar–Sep 2025, so Test falls in late August–September (drier/late-season regime). Models must be evaluated with this seasonal shift in mind.
3. **Shared weather source:** Weather and soil temperature columns are identical across zones at matching timestamps; Zone 1's weak rain response noted in EDA Phase 4 remains a data-source limitation.
4. **Estimated water volume:** `irr_vol_past_4h_est` (`duration * 1.1` L/min) is an inferred estimate, not a flow-meter measurement.
5. **Zone 4 regime difference:** Zone 4 (zucchini) operates at much higher moisture (`~77%` mean, `260` readings at `100%`) and irrigation volume; both `combined_all_zones` and `combined_excl_zone4` are prepared to quantify its impact.
