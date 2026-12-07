# Project Reset Report

## 1. Removed files (previous ML implementation)
- `models/`: best_model, decision_tree, gaussian_naive_bayes, k_nearest_neighbors, logistic_regression, random_forest, support_vector_machine (`.joblib`)
- `notebooks/01_data_exploration.ipynb`, `notebooks/02_model_training.ipynb`
- `reports/`: model_comparison.csv, cv_scores.csv, feature_ablation.csv, sensitivity_analysis.csv
- `src/models.py`, `src/data_loader.py` (tied to the old dataset/pump-status columns)
- `app/main.py`, `app/static/`, `app/templates/` (old prediction logic/UI; loaded old model + old dataset)
- `tests/test_api.py` (tested the old API)
- Previously (already deleted in the working tree before this task, now staged as removals): `data/raw/dataset.xlsx`, `data/raw/project_dataset.csv`.

## 2. Preserved
`.git/`, `.venv/`, `.gitignore` (was empty; now ignores .venv, caches, .DS_Store, model files), `requirements.txt` (checked; only duplicate `scipy` removed, `pytest` added; fastapi/flask/uvicorn/jinja2/xgboost kept for later work), `.python-version`, `README.md` (rewritten), `src/__init__.py`, all four raw CSVs (md5 verified unchanged). No credential files exist in the project.
> Note: `.venv/` files are tracked in git history/index from an earlier commit; they were not touched. Consider `git rm -r --cached .venv` later.

## 3. Zone 3
Removed from `data/raw/`. Not deleted: moved to `data/archive/excluded_zone_3/` (1,118 rows). Not used anywhere.

## 4. Row counts (8,000-row limit removed)
| Zone | Raw rows | Processed rows | Rows excluded |
|---|---|---|---|
| 1 | 9,531 | 9,531 | 0 |
| 2 | 11,929 | 11,929 | 0 |
| 4 | 12,676 | 12,676 | 0 |
| 5 | 11,814 | 11,814 | 0 |

All valid observations are kept in chronological order; no sampling or truncation. No row was confirmed unusable, so none was dropped (`reports/dropped_rows_all_zones.csv` is empty). Invalid *values* are set to NaN instead, and the rows stay. Zones keep their natural, different sizes. Zone 5 rows with corrupt EC/pH/moisture stay in the file with NaN in those columns and a quality flag.

## 5. Preserved columns
`zone_X_cleaned.csv`: ts, weather_temp, weather_humidity, weather_rain, weather_pressure, weather_wind_speed, weather_radiation, soil_temperature_0-7cm, soil_temperature_7-18cm, **ec**, **ph**, soil_moisture, irrigation_duration_minutes, month, day, hour, day_period, quarter, water_vol_past_4h (past-only, reconstructed), plus quality columns: `ec_flag`, `ph_flag`, `soil_moisture_flag` (0 original, 1 set to NaN, 2 interpolated), `ec_zero_kept_flag`, `sm_zero_kept_flag` (zeros kept but documented), `gap_prev_min` (minutes since previous record; past information only).
Future-derived columns (target_point_24h, target_mean_24h, water_vol_to_24h, real_moisture_delta) are not in the feature files; they appear only as `legacy_*` in the targets files.

## 6. Corrected / marked values (full log in `reports/cleaning_report_zone_X.csv`)
Only set to NaN (never invented). Zeros are not errors by default.
| Zone | Column | Action | Count | Reason |
|---|---|---|---|---|
| 1, 4 | all | none | 0 | no impossible values |
| 2 | ec | NaN | 3,927 | exact 0 in runs of >= 6 records, all after 2025-08-23 (longest 3,423) while soil moisture varies: sensor outage. 55 shorter zero records kept and flagged (`ec_zero_kept_flag`) |
| 2 | ph | NaN 1, then interpolated 1 | 1 | single pH 3.0 between ~6 values; interpolated from neighbours <= 30 min apart |
| 5 | ec | NaN | 2,357 | 2,326 sustained zeros from 2025-09-05 + 31 corrupt frames (EC from -32,256 to +31,488) |
| 5 | ph | NaN | 31 | pH 0 or 43-56 (impossible), Feb 11-14 |
| 5 | soil_moisture | NaN | 441 | 31 corrupt frames + 410 sustained/isolated zeros (5 single zeros kept and flagged) |
Interpolation: ec/ph only, span <= 30 min (1 value total); soil moisture is never interpolated. Long gaps are not filled; missing timestamps are not inserted. Remaining NaN: Z2 ec 3,927; Z5 ec 2,357, ph 31, soil_moisture 441.

## 7. Timestamp analysis and targets
Intervals: nominal 10 min (all intervals are multiples of 10). 86-92% of intervals are exactly 10 min, 93-97% <= 30 min; but there are 389-777 gaps > 30 min per zone, up to 14 days.
**Matching tolerance: +-10 min** (one nominal sampling interval). It limits timing error to one sample, and widening to 20/30/60 min adds only ~2-3% more targets each step (e.g. Z1: 7,822 -> 8,030 -> 8,188 -> 8,460).

Legacy findings: `target_point_24h` = soil_moisture shifted by 144 rows (not 24 h); `target_mean_24h` is row-window based; `real_moisture_delta` = point - current. `water_vol_to_24h` is reconstructed (irrigation minutes x assumed 1.1 L/min, not measured, not even an exact time-based forward sum): not actual crop water need, not a main target.

New targets (`zone_X_targets.csv`; key `ts` = source time, joinable 1:1 with cleaned file):
- `target_ts_24h`, `target_offset_min`: actual matched timestamp and its offset from ts+24 h.
- `target_sm_24h_point`: soil moisture at the valid record nearest ts+24 h within +-10 min, else NaN (also NaN if current moisture is NaN). Never extrapolated or interpolated across gaps.
- `target_sm_delta_24h` = point - current moisture.
- `target_sm_24h_mean`: mean over (ts, ts+24 h]; requires >= 108 valid records, window fully observed, no internal gap > 60 min, else NaN.
- `irrigation_min_next_24h_UNVERIFIED`: recorded actuator minutes (same coverage rule); analysis only.
- `legacy_*`: reference only; never use as inputs or targets.

| Zone | Point target valid | Point missing | Mean target valid | Mean missing |
|---|---|---|---|---|
| 1 | 7,822 | 1,709 | 4,852 | 4,679 |
| 2 | 9,791 | 2,138 | 7,264 | 4,665 |
| 4 | 10,756 | 1,920 | 7,694 | 4,982 |
| 5 | 9,833 | 1,981 | 6,005 | 5,809 |

Leakage rules: X = `zone_X_cleaned.csv` only (current/past info); y from the targets file; chronological split with >= 24 h buffer; fit scalers/imputers on train only; build lags only from past rows within contiguous time (check `gap_prev_min`).

## 9. Confirmations
- No old models remain (`models/` holds only `.gitkeep`; `.joblib`/`.pkl` are now git-ignored).
- No machine learning model was trained and no algorithm implemented; only data cleaning/preparation code exists.
- Zone 3 is archived and not in `data/raw/` or `data/processed/`.
- Original zone 1, 2, 4, 5 CSVs unchanged (md5 verified).
