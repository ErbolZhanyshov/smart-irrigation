# Missing Values and Outlier Analysis (analysis only)

No dataset was modified, filled, or filtered. Input: `data/processed/zone_{1,2,4,5}_cleaned.csv` (+ `_targets.csv`). Raw files and processed files were checksum-compared before/after the run (unchanged). Code: [analyze_data_quality.py](file:///Users/bozui/smart-irrigation/src/data/analyze_data_quality.py) (writes only to `reports/`).

**Outputs**
- CSV: `reports/data_quality_summary.csv` (missing + IQR + Z + zeros + jumps per zone/column), `missing_values_summary.csv`, `missing_runs.csv`, `missing_by_month.csv`, `outlier_summary.csv`, `sensor_checks_summary.csv`, `timestamp_gap_summary.csv`, `target_missing_summary.csv`, `data_quality_extra.json`
- Figures (`reports/figures/data_quality/`): `missing_pct_bar.png`, `target_missing_pct_bar.png`, `missing_heatmap_daily.png`, `boxplots_numeric.png`, `histograms_numeric.png`, `timeseries_zone_{1,2,4,5}.png`, `timeseries_{ec,ph,soil_moisture}_all_zones.png`

Method notes (sudden-jump counts are left empty in the CSV for step-like columns where the robust std is 0, e.g. soil moisture and pH; soil-moisture jumps in §F4 use a fixed 20-point threshold): IQR = outside Q1−1.5·IQR / Q3+1.5·IQR; Z-score = |z|>3 (on non-missing values, per zone). "Sudden jump" = change between records ≤20 min apart larger than 6 × robust std (1.4826·MAD) of that column's diffs. "Constant run" = ≥36 identical consecutive values (≥6 h, no gap >20 min), not computed for rain/irrigation/radiation. Statistical outliers are **candidates only**, not errors.

---
## 1. Missing values

### 1.1 Value-level missingness (columns present in the dataset)
All columns have 0 missing values in all zones **except**:

| Zone | Column | Missing | % |
|---|---|---|---|
| 2 | ec | 3,927 | 32.92 |
| 5 | ec | 2,357 | 19.95 |
| 5 | soil_moisture | 441 | 3.73 |
| 5 | ph | 31 | 0.26 |
| 1, 4 | all | 0 | 0 |

(`gap_prev_min` has 1 NaN per zone, the first record by construction.) These NaN were all created by the earlier documented cleaning (flags `*_flag`=1); the raw files have no NaN in these columns. Highest missingness: Zone 2 EC, then Zone 5 EC.

**Pattern: not random — consecutive blocks.** (`missing_runs.csv`, heatmap)
- Zone 2 EC: 13 runs, all between 2025-08-24 and 2025-09-23; one run of 3,423 records from 2025-08-30 → end of data, the rest are 8–111-record runs in 24–30 Aug (interleaved with 55 kept zero records).
- Zone 5 EC: one run of 2,326 records (2025-09-05 19:10 → end), one start-up block of 30 records (11–14 Feb), 1 single record (2025-07-02 23:30).
- Zone 5 soil moisture: start-up block (30), one record 2025-07-02 23:30, 56 records (2025-09-18 03:00–12:10), 354 records (2025-09-19 14:50 → end).
- Zone 5 pH: start-up block (30) + the single 2025-07-02 23:30 record.
So missingness is concentrated at the end of the series (sensor failure at the end of the campaign) and in the Feb start-up period.

### 1.2 Missing time (absent records) — the larger problem
Nominal sampling is 10 min, but records are absent in time:

| Zone | Intervals > 30 min | > 6 h | > 24 h | Longest gap | Missing 10-min slots (est.) |
|---|---|---|---|---|---|
| 1 | 574 | 140 | 15 | 77 h | ~17,300 |
| 2 | 777 | 99 | 15 | 200 h | ~17,500 |
| 4 | 641 | 141 | 12 | 70 h | ~16,600 |
| 5 | 389 | 161 | 13 | 338 h | ~19,100 |

Absent records outnumber present ones for every zone; they are invisible to `isna()` counts and visible in the heatmap ("records_per_day/144" row). Rows are not periodic: **row-based lags/windows are invalid**.

### 1.3 Target missingness (`*_targets.csv`)
| Zone | 24h point target missing | 24h mean target missing |
|---|---|---|
| 1 | 1,709 (17.9%) | 4,679 (49.1%) |
| 2 | 2,138 (17.9%) | 4,665 (39.1%) |
| 4 | 1,920 (15.2%) | 4,982 (39.3%) |
| 5 | 1,981 (16.8%) | 5,809 (49.2%) |
Caused by time gaps and by end-of-series rows (no t+24 h exists). These are intentionally NaN (not to be imputed).

---
## 2. Findings per suspicious feature
Format: detected · zone · records · likely nature · preprocessing options · risks.

### F1. EC – sensor outage / decay to zero (Zone 2, Zone 5)
- **Detected:** EC decays gradually to 0 and stays there (Z2: 2025-07→08-30; Z5: from ≈2025-09-01, exact 0 from 09-05). Figure `timeseries_ec_all_zones.png`. In Z2, 1,630 non-NaN records are between 0 and 20 and 55 exact zeros (23–28 Aug) are still present in the data (flag `ec_zero_kept_flag`).
- **Affected:** Z2 (3,927 NaN + 55 kept zeros), Z5 (2,357 NaN). Z1 and Z4 also show a smooth decline July→Sept but remain ≥ ~100.
- **Nature:** the long exact-zero blocks are almost certainly a sensor/logger fault (soil moisture and pH stay live). The slow approach to zero before it is **uncertain**: could be genuine desalination or probe drift/failure; irrigation water itself has EC > 0, so true soil EC of ≈0 is implausible.
- **Options:** keep NaN and add "EC unavailable" mask; train EC-dependent models only on periods with valid EC; train with/without EC; restrict the usable period (e.g. Z2 before ~July); treat the 55 kept zeros as NaN after review; model-based imputation only for validation experiments.
- **Risks:** imputing a month-long outage invents data and biases results; dropping rows loses soil moisture/irrigation information; the decline phase may bias models toward "late-season = low EC" (confounds season/time).

### F2. Zone 5 – corrupt start-up frames & residual artefacts (EC, pH, soil moisture)
- **Detected:** Feb 11–14: EC −32,256…+31,488, pH 51–56 or 0 (30 records now NaN). **Still present:** 2025-07-02 23:40 and 23:50 have pH 0.0058 / 0.0116 (EC ≈181, moisture ≈65.8) — a ramp from a 0 value, i.e. artefact of the original preprocessing interpolation next to a NaN record (23:30). Also isolated pH 3.0–3.4 values (12 records between 0.5 and 3.5, Z5; 14 records pH<3.5 total).
- **Nature:** the 2 residual pH≈0 records are **sensor/processing errors** (physically impossible). The pH 3.0–3.4 values coincide with high EC (e.g. 668–867) around 06:00–14:00 → possibly real fertigation/acid-dosing events (**potentially valid**; needs agronomic confirmation).
- **Options:** mark the 2 residual records NaN (new cleaning step, not done here); keep pH 3.0–3.4 with a "rare-but-valid" flag; robust scaling.
- **Risks:** deleting pH 3 events removes real treatment signal; keeping artefacts distorts scaling/regression.

### F3. Zone 5 soil moisture – zeros, jumps, bimodality
- **Detected:** 5 exact zeros kept (16–19 Sep), 441 NaN (see §1). 929 sudden jumps; IQR flags 2,261 records (19%) because the distribution is bimodal (a dry mode and a wet mode, `histograms_numeric.png`) — the IQR rule is not appropriate here. Z-score finds 0.
- **Nature:** the zero block at the end is a sensor fault; jumps are mostly irrigation/rain events (see F4); bimodality is a real regime difference (before/after event).
- **Options:** keep; use event-aware features; set remaining isolated zeros to NaN after checking neighbours.
- **Risks:** smoothing/clipping would erase real irrigation responses; excluding the late-Sept period shortens coverage.

### F4. Soil moisture – sudden jumps, plateaus, saturation (all zones)
- **Detected:** jumps >20 points within ≤20 min: Z1 118, Z2 52, Z4 15, Z5 57. Of these, near irrigation (±10 min) 33/11/7/26, near rain 6/10/2/16, **neither** 81/33/6/24 (Z1 81 unexplained). Constant runs ≥6 h: Z1 71 runs (4,736 records), Z4 28 runs (2,838), Z5 36 (2,376) Z2 89 runs (7,149 records). Zone 4 shows 260 records at exactly 100 on 49 days; Z5 6.
- **Nature:** plateaus are partly due to coarse resolution (integer %) and a stable soil; **saturation at 100** is likely a physical/sensor ceiling (valid but censored). The "neither" jumps in Z1 may be unlogged irrigation, sensor re-seating, or noise → **uncertain**.
- **Options:** keep as is; add "saturated" flag; median filtering only for visualisation; log-transform not suitable.
- **Risks:** filtering removes irrigation events (core signal); a censored ceiling at 100 compresses targets near saturation.

### F5. Soil temperature (both depths) – shared, not per-zone
- **Detected:** values are **identical across zones** at equal timestamps (100% equal, corr 1.0), the same as all weather columns; 7–18 cm has the same min/max in every zone (9.51 / 33.3 °C). IQR outlier shares are high for 7–18 cm (Z1 12.2%, Z2 20.0%, Z4 13.2%, Z5 17.9%) only because the distribution is narrow and left-skewed (many values around 27–28 °C); |z|>3: 344 / 0 / 338 / 0. 0–7 cm: IQR 55 / 111 / 83 / 68 records. No zeros/negatives; no 0–7 cm value > air temp + 15 °C.
- **Nature:** physically plausible; **likely not per-zone soil sensors** (shared weather-station or model-derived data). Statistical outliers are valid.
- **Options:** keep as shared environmental features; do not treat them as zone-specific measurements; no outlier removal.
- **Risks:** treating them as independent per-zone signals overstates information; removing "outliers" removes valid cold/hot episodes.

### F6. EC – high values and spikes (Zone 4, Zone 5, Zone 1)
- **Detected:** IQR outliers: Z1 1, Z2 0, Z4 181, Z5 815; |z|>3: 11 / 1 / 126 / 178. Maxima: Z1 679, Z2 529, Z4 956, Z5 942. EC jumps >100 within ≤20 min: Z1 22, Z2 26, Z4 9, Z5 144 (only 27 of Z5's near irrigation).
- **Nature:** mostly **potentially valid** (fertigation/irrigation pulses, daily cycles visible; Z4 May and Aug peaks, Z5 late May); Z5's many unexplained jumps may include noise.
- **Options:** keep, use robust scaling / log transform; rolling-median denoising only if justified; flag EC spikes.
- **Risks:** clipping removes fertigation events; unscaled EC dominates distance-based methods.

### F7. pH – range and low/high values
- **Detected:** ranges: Z1 4.9–8.2, Z2 4.2–7.9, Z4 4.6–7.6, Z5 0.006–6.8. IQR outliers: Z1 0, Z2 250, Z4 779, Z5 32; |z|>3: 0 / 96 / 151 / 29. Z2 single pH 3.0 was already set NaN/interpolated. Plateaus of ≥6 h identical pH: Z1 1, Z4 36 (pH has 0.1 resolution and changes slowly).
- **Nature:** zone medians differ strongly (Z1 5.9, Z2 6.1, Z4 6.8, Z5 5.0) → zone-specific soil/water chemistry, likely **valid**. Z4/Z2 IQR flags reflect tight distributions.
- **Options:** keep; per-zone scaling; zone indicator if zones are pooled.
- **Risks:** pooled global scaling mixes zone effects; deleting IQR outliers removes ~6% of Z4.

### F8. Air temperature / humidity / pressure / wind / radiation (shared weather)
- **Detected:** temperature range 1.8–41.3 °C (IQR outliers ~1.2–1.4%, mostly winter-cold/summer-hot); humidity 12–100% (0 IQR outliers; 100% occurs 24/80/77/89 times, fine); pressure IQR 2.4–4.3%; wind max 41.8 (unit not documented) (IQR <1%); radiation 0–813, no negative, no daytime anomalies, 0 at night (no night-time radiation).
- **Nature:** plausible and **valid**; identical across zones.
- **Options:** keep, standard/robust scaling; optionally cyclic encoding of time.
- **Risks:** treating extremes as errors removes heat/wind events relevant to irrigation.

### F9. Rainfall
- **Detected:** exact zero is the norm (rain>0 in 7.6–10.4% of records: Z1 792, Z2 1,161, Z4 962, Z5 1,226). Max 19.5 per record (identical in zones). IQR is degenerate (IQR=0) so it flags every positive value (792/1161/962/…) – not meaningful. 100% humidity with no rain: 24–80 records.
- **Nature:** zeros are valid "no rain"; the high values are potentially valid storm records (unit not documented — per 10 min vs. accumulated? **needs verification**).
- **Options:** keep zeros; binary rain flag + log1p(rain); rolling rain sums built from time windows.
- **Risks:** IQR/Z removal would delete all rain events; unit uncertainty may make cumulative features wrong.

### F10. Irrigation duration (and `water_vol_past_4h`)
- **Detected:** integer minutes 0–10 per record; positive in Z1 347, Z2 610, Z4 1,060, Z5 228 records; IQR degenerate (IQR=0); Z-score flags 3–4% (valid irrigation events). Irrigation recorded while rain>0: Z1 19, Z2 85, Z4 75, Z5 20. Most irrigation at 06:00 and 12–16 h. `water_vol_past_4h` is reconstructed (duration×1.1 L/min) and positive when current duration is 0 in 1,343 / 1,411 / 2,951 / 1,880 records (expected, it is a 4 h window).
- **Nature:** zeros are valid "valve closed"; positives are **valid actuator records**; overlap with rain is plausible (automatic schedule) or logging artefact (uncertain).
- **Options:** keep; derive rolling irrigation sums from timestamps; treat `water_vol_past_4h` only as reconstructed.
- **Risks:** treating it as measured volume is wrong; row-based windows would mis-handle gaps.

---
## 3. Summary of findings
1. Value-level missingness is confined to EC (Z2 32.9%, Z5 20.0%), Z5 soil moisture (3.7%), Z5 pH (0.3%); all in contiguous blocks at the end of the campaign or Z5's Feb start-up. Zones 1 and 4 have none.
2. The bigger issue is **missing time**: >16,000 absent 10-min slots per zone; gaps up to 14 days. Row-based lags are invalid.
3. Weather and both soil-temperature columns are identical across zones (shared source) – they are not zone-specific sensors.
4. EC decays to ~0 in Z2/Z5 late season; the exact-zero part is a fault, the decay part is uncertain. 55 EC zeros in Z2 and 2 pH≈0 records in Z5 (2025-07-02 23:40/23:50) remain in the data.
5. Most IQR/Z-score outliers are skewed/bimodal distributions or real events (irrigation, rain, fertigation, saturation at 100%) – **not errors**; IQR is invalid for rain and irrigation (IQR=0) and for bimodal soil moisture.
6. 81 soil-moisture jumps in Z1 and several Z5 EC jumps have no logged irrigation/rain explanation.

## 4. Recommended next steps
1. Decide per-zone usable periods for EC (Z2 pre-July/August, Z5 pre-September) and add an explicit "EC valid" mask; do not impute long outages.
2. Mark the 2 residual Z5 pH≈0 records and review the 55 Z2 EC zeros (new cleaning step, with logging).
3. Verify with the data owner: rainfall unit, source of soil temperature (shared?), whether pH 3.0–3.4 with high EC are fertigation events, irrigation logging near rain, soil moisture saturation at 100.
4. Do not remove statistical outliers; use robust scaling / log1p for rain & irrigation, per-zone scaling for EC and pH.
5. Build time-aware features (rolling windows by timestamp, flagging windows with gaps) and a chronological train/test split with a ≥24 h buffer.
6. Only after these decisions choose imputation: restrict to short gaps for continuous features; never impute targets.
