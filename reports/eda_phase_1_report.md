# EDA Phase 1: Descriptive Statistical Analysis Report

**Datasets analyzed:** `data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv` (read-only; Zone 3 excluded and archived).  
**Notebook:** [01_descriptive_statistics.ipynb](file:///Users/bozui/smart-irrigation/notebooks/01_descriptive_statistics.ipynb)  
**Supporting CSVs:** `reports/eda/phase_1/` (`general_info.csv`, `descriptive_stats_per_zone.csv`, `zone_comparison.csv`, `target_descriptive_stats.csv`)  
**Figures:** `reports/figures/eda/phase_1/` (`01_soil_moisture_comparison.png` through `06_irrigation_duration_comparison.png`)

---

## 1. General Dataset Information

All four cleaned datasets have **26 columns** (`1` datetime `ts` + `25` numerical columns: `13` sensor/weather/irrigation measurement features, `5` calendar integer columns, `7` quality/gap diagnostic columns), **0 duplicate rows**, and **100% unique timestamps**:

| Zone | Rows | Total Missing Cells | Missing % | Start Timestamp | End Timestamp |
|---|---|---|---|---|---|
| 1 | 9,531 | 1 | 0.000% | 2025-02-28 15:00:00 | 2025-09-04 18:50:00 |
| 2 | 11,929 | 3,928 | 1.266% | 2025-02-28 14:20:00 | 2025-09-23 10:10:00 |
| 4 | 12,676 | 1 | 0.000% | 2025-03-01 07:10:00 | 2025-09-23 14:40:00 |
| 5 | 11,814 | 2,832 | 0.922% | 2025-02-11 09:20:00 | 2025-09-22 20:00:00 |

*(Note: Every zone has `1` missing cell in `gap_prev_min` on its first row by construction.)*

---

## 2. Cross-Zone Comparison (Valid Observations Only)

| Metric | Zone 1 | Zone 2 | Zone 4 | Zone 5 |
|---|---:|---:|---:|---:|
| **Soil Moisture** (valid `n`) | 9,531 | 11,929 | 12,676 | 11,373 |
| Mean / Median Soil Moisture (%) | **32.44 / 23.0** | **25.51 / 19.0** | **76.73 / 80.0** | **56.19 / 67.0** |
| **EC** (valid `n`) | 9,531 | 8,002 | 12,676 | 9,457 |
| Mean / Median EC (µS/cm*) | **236.00 / 173.0** | **129.22 / 51.0** | **260.29 / 234.5** | **262.76 / 259.7** |
| **pH** (valid `n`) | 9,531 | 11,929 | 12,676 | 11,781 |
| Mean / Median pH | **6.22 / 5.90** | **6.17 / 6.10** | **6.64 / 6.80** | **4.99 / 5.00** |
| **Air Temp** (shared, valid `n`) | 26.58 °C (9,531) | 24.19 °C (11,929) | 25.59 °C (12,676) | 24.00 °C (11,814) |
| **Soil Temp 0–7 cm** (shared) | 29.15 °C | 26.34 °C | 27.97 °C | 26.11 °C |
| **Rain** (shared, mean / events > 0) | 0.0360 / 792 | 0.0458 / 1,161 | 0.0325 / 962 | 0.0474 / 1,226 |
| **Total Irrigation** (min / events > 0) | 3,012 / 347 | 5,262 / 610 | 9,163 / 1,060 | 1,607 / 228 |
| Mean Irrigation (all / active min) | 0.316 / 8.68 | 0.441 / 8.63 | 0.723 / 8.64 | 0.136 / 7.05 |

*\*EC unit is likely µS/cm (typical for soil sensors in the 0–1000 range), though not explicitly documented in the raw schema.*

---

## 3. What Descriptive Statistics Tell Us & Zone Differences

1. **Observed Moisture & Irrigation Regimes:**
   - **Zone 4** is consistently the wettest zone (mean `76.73%`, median `80.0%`, IQR `68.0%–84.0%`, min `35.0%`) and receives by far the most irrigation (`9,163` total minutes across `1,060` events).
   - **Zone 1** and **Zone 2** are much drier on average (medians `23.0%` and `19.0%`, respectively), with right-skewed distributions (means `32.44%` and `25.51%` > medians), indicating most readings are in a dry baseline with periodic wetting spikes. Zone 2 receives `5,262` minutes of irrigation (`610` events), while Zone 1 receives `3,012` minutes (`347` events).
   - **Zone 5** has the widest spread in soil moisture (`std = 25.79%`, range `0.0%–100.0%`, mean `56.19%` < median `67.0%`, left-skewed) despite receiving the **least** irrigation (`1,607` minutes across `228` events, mean active duration `7.05` min vs `~8.65` min in Zones 1, 2, and 4).
   - **Possible agricultural interpretations (to be verified, not assumed):** Differences may reflect different crop water requirements, soil textures/water-holding capacities, or irrigation schedules across the four zones.

2. **Observed Soil Chemistry (EC and pH):**
   - **pH** separates the zones clearly: Zone 5 is notably more acidic (mean `4.99`, median `5.00`, Q1–Q3 `4.6–5.3`) than Zones 1 (`6.22`), 2 (`6.17`), and 4 (`6.64`).
   - **EC** is lowest in Zone 2 (mean `129.22`, median `51.0`), driven in part by the July–August decline toward zero prior to the late-August sensor outage. Zones 4 and 5 have higher, tighter medians (`234.5` and `259.67`), while Zone 1 sits between them (median `173.0`, Q1–Q3 `140–351`).
   - **Possible interpretations:** Zone-specific soil chemistry, fertilization/fertigation practices, or sensor calibration differences.

3. **Shared Weather and Soil Temperature Variables:**
   - At matching timestamps, all weather columns (`weather_temp`, `weather_humidity`, `weather_rain`, `weather_pressure`, `weather_wind_speed`, `weather_radiation`) and both `soil_temperature` depths are **identical across zones**.
   - Minor differences in zone means (e.g., Zone 1 air temp `26.58 °C` vs Zone 5 `24.00 °C`) are purely caused by **different date spans and missing-time patterns** (e.g., Zone 5 starts earlier in February when temperatures are cooler; Zone 1 ends earlier on Sep 4).

---

## 4. Variables with Large Variation & High Missingness

- **Largest variation:**
  - `weather_radiation` (`std 246–274`, IQR `418–526`, range `0–813`) due to diurnal day/night cycles.
  - `ec` (`std 80–124`, range `0–956`) due to seasonal trends and fertigation/irrigation pulses.
  - `soil_moisture` in Zone 5 (`std 25.79%`, range `0–100%`) and Zone 1 (`std 15.74%`, IQR `26.46%`).
  - `weather_rain` and `irrigation_duration_minutes` are zero-inflated (`median = 0.0`, `Q3 = 0.0`, `IQR = 0.0`), with rare positive events driving high relative variance.
- **Highest missingness (in cleaned feature files):**
  - Zone 2 `ec`: **3,927 missing (32.92%)**
  - Zone 5 `ec`: **2,357 missing (19.95%)**
  - Zone 5 `soil_moisture`: **441 missing (3.73%)**
  - Zone 5 `ph`: **33 missing (0.28%)**
  - Zones 1 & 4 have **0% missing** in all sensor columns.
- **Target missingness (`target_sm_24h_point`):** `15.15%–17.93%` missing across zones due to timestamp gaps and end-of-series horizon limits.

---

## 5. Dataset Limitations

1. **Irregular timestamp coverage:** Although nominal sampling is 10 minutes, each zone has hundreds of multi-hour/multi-day logger gaps, meaning row counts do not represent uniform time intervals.
2. **Shared environmental features:** Weather and soil temperature are not independent local measurements per zone.
3. **Late-season EC outage:** Zone 2 (`32.9%`) and Zone 5 (`20.0%`) lose EC measurements near the end of the campaign.
4. **Undocumented units:** Raw schema does not explicitly state units for `weather_rain` (mm per 10-min interval vs. daily accumulation), `weather_wind_speed`, `weather_radiation`, or `ec`.
5. **Reconstructed volume:** `water_vol_past_4h` is reconstructed (`duration × 1.1 L/min`), not directly measured by a flow meter.
