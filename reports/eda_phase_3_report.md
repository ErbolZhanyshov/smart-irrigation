# EDA Phase 3: Correlation Analysis Report

**Datasets analyzed:** `data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv` (read-only; Zone 3 excluded and archived).  
**Notebook:** [03_correlation_analysis.ipynb](file:///Users/bozui/smart-irrigation/notebooks/03_correlation_analysis.ipynb)  
**Tables (`reports/eda/phase_3/`):** [pearson_correlations_by_zone.csv](file:///Users/bozui/smart-irrigation/reports/eda/phase_3/pearson_correlations_by_zone.csv), [spearman_correlations_by_zone.csv](file:///Users/bozui/smart-irrigation/reports/eda/phase_3/spearman_correlations_by_zone.csv), [soil_moisture_correlations.csv](file:///Users/bozui/smart-irrigation/reports/eda/phase_3/soil_moisture_correlations.csv), [correlation_sample_counts.csv](file:///Users/bozui/smart-irrigation/reports/eda/phase_3/correlation_sample_counts.csv)  
**Figures (`reports/figures/eda/phase_3/`):** `pearson_heatmap_zone_{1,2,4,5}.png`, `spearman_heatmap_zone_{1,2,4,5}.png`, `soil_moisture_correlation_comparison.png`, `strongest_correlations_summary.png`

*Scope note:* Contemporaneous correlations only (no lagged features, no future targets, no quality flags). `water_vol_past_4h` was excluded because it is a 4-hour lagged reconstruction of `irrigation_duration_minutes`. Pairwise complete observations are used throughout.

---

## 1. Soil Moisture Correlations Across Zones (`Pearson r` / `Spearman rho` / `N`)

| Feature | Zone 1 (`r` / `rho` / `N`) | Zone 2 (`r` / `rho` / `N`) | Zone 4 (`r` / `rho` / `N`) | Zone 5 (`r` / `rho` / `N`) |
|---|---|---|---|---|
| `ec` | **+0.926 / +0.953** (9,531) | **+0.939 / +0.943** (8,002) | **+0.573 / +0.582** (12,676) | **+0.685 / +0.575** (9,457) |
| `ph` | **+0.845 / +0.752** (9,531) | **+0.771 / +0.800** (11,929) | −0.177 / −0.110 (12,676) | +0.235 / **+0.427** (11,371) |
| `irrigation_duration_minutes` | +0.222 / +0.207 (9,531) | +0.292 / +0.265 (11,929) | +0.190 / +0.202 (12,676) | +0.097 / +0.126 (11,373) |
| `weather_rain` | −0.024 / −0.057 (9,531) | +0.045 / +0.167 (11,929) | +0.041 / +0.139 (12,676) | +0.056 / +0.222 (11,373) |
| `weather_humidity` | −0.382 / −0.471 (9,531) | −0.044 / −0.188 (11,929) | −0.279 / −0.346 (12,676) | −0.198 / −0.254 (11,373) |
| `weather_radiation` | +0.365 / +0.389 (9,531) | +0.117 / +0.193 (11,929) | +0.255 / +0.384 (12,676) | +0.178 / +0.417 (11,373) |
| `weather_temp` | +0.113 / +0.230 (9,531) | **−0.506** / −0.220 (11,929) | +0.033 / +0.156 (12,676) | −0.103 / −0.109 (11,373) |
| `soil_temperature_0-7cm` | +0.109 / +0.230 (9,531) | **−0.506** / −0.194 (11,929) | +0.015 / +0.123 (12,676) | −0.118 / −0.144 (11,373) |
| `soil_temperature_7-18cm` | −0.278 / +0.045 (9,531) | **−0.790 / −0.175** (11,929) | −0.217 / +0.118 (12,676) | −0.259 / −0.193 (11,373) |
| `weather_pressure` | +0.281 / +0.240 (9,531) | +0.075 / −0.167 (11,929) | −0.288 / −0.210 (12,676) | −0.243 / −0.177 (11,373) |
| `weather_wind_speed` | +0.257 / +0.291 (9,531) | +0.222 / +0.218 (11,929) | +0.159 / +0.207 (12,676) | +0.128 / +0.206 (11,373) |

---

## 2. Key Correlation Findings

### Strong Positive Correlations
1. **`soil_moisture` vs `ec` (all zones):** The strongest soil-variable relationship in every zone (`r = +0.57 to +0.94`, `rho = +0.57 to +0.95`).
   - *Possible interpretation (not proven causality):* Higher soil water content increases ionic mobility and probe-soil electrical contact, raising bulk EC readings; fertigation events also add water and dissolved salts together.
2. **`soil_moisture` vs `ph` (Zones 1 & 2) and `ec` vs `ph` (Zones 1 & 2):** Strong positive in Zone 1 (`r = +0.845`, `rho = +0.752`) and Zone 2 (`r = +0.771`, `rho = +0.800`).
3. **Shared Weather Block (all zones):** `soil_temperature_0-7cm` vs `weather_temp` (`r ≈ +0.94`, `rho ≈ +0.93` in Zone 1) and `weather_temp` vs `weather_radiation` (`r ≈ +0.67`, `rho ≈ +0.72`).

### Strong Negative Correlations
1. **Shared Weather Block:** `weather_temp` vs `weather_humidity` (`r = −0.79`, `rho = −0.84`) and `weather_humidity` vs `weather_radiation` (`r = −0.79`, `rho = −0.82`) reflect standard diurnal warming/drying cycles.
2. **Zone 2 `soil_moisture` vs `soil_temperature_7-18cm` (`r = −0.790`):** Strong negative *linear* correlation, also seen between `ec` and `soil_temperature_7-18cm` in Zone 2 (`r = −0.755`, `n = 8,002`).

### Weak or Negligible Contemporaneous Correlations
- **`weather_rain` vs `soil_moisture`:** Near-zero Pearson `r` (`−0.024 to +0.056`) and weak Spearman `rho` (`−0.057 to +0.222`).
- **`irrigation_duration_minutes` vs `soil_moisture`:** Weak-to-moderate positive (`r = +0.097 to +0.292`, `rho = +0.126 to +0.265`).
- *Why:* Both variables are ~90–98% zeros (heavy rank ties), and physically, soil moisture responds **after** rain or irrigation (a lagged effect not captured by contemporaneous correlation).

---

## 3. Pearson vs. Spearman Differences (Non-Linearity & Seasonal Confounding)

- **Zone 2 `soil_moisture` vs `soil_temperature_7-18cm`:** Pearson `r = −0.7904` vs. Spearman `rho = −0.1750` (difference `0.615`). In early spring, `soil_temperature_7-18cm` is low (`9.5–15 °C`) while soil moisture is high; in summer, `soil_temperature_7-18cm` clusters around `27–33 °C` while soil moisture is mostly dry (`~16–20%`). Those cold-spring points act as a strong linear lever arm, inflating Pearson `r` even though the within-season rank association is weak.
- **Zone 1 & Zone 4 `soil_moisture` vs `soil_temperature_7-18cm`:** Pearson is negative (`−0.278` and `−0.217`), whereas Spearman flips slightly positive (`+0.045` and `+0.118`) for the same seasonal-tail reason.
- **Zone 5 `soil_moisture` vs `weather_radiation` (`r = +0.178` vs `rho = +0.417`) and `ph` (`r = +0.235` vs `rho = +0.427`):** Monotonic relationships are noticeably stronger than linear ones due to skewed/bounded moisture distributions.

---

## 4. Differences Between Zones

- **Zone 1 & Zone 2** share very high positive `soil_moisture–ec` (`r > 0.92`) and `soil_moisture–ph` (`r > 0.77`) correlations.
- **Zone 4** (kept consistently wet, median `80%`) has much weaker `soil_moisture–ec` (`r = +0.573`) and slightly **negative** `soil_moisture–ph` (`r = −0.177`), likely because moisture variation is compressed near saturation (`68–100%`).
- **Zone 5** (acidic, median pH `5.0`) shows moderate `soil_moisture–ec` (`r = +0.685`) and `soil_moisture–ph` (`rho = +0.427`).

---

## 5. Limitations

1. **Missing EC periods:** Zone 2 EC correlations rely on `n = 8,002` (missing late-August/September), and Zone 5 EC relies on `n = 9,457` (missing September). Correlations involving EC cannot be assumed to hold during the missing late-season period.
2. **Shared environmental source:** Weather and both soil temperature columns are identical across zones at matching timestamps; their cross-correlations reflect one shared environmental signal, not four independent local sensors.
3. **Zero-inflation & seasonal trends:** High zero-tie counts depress Pearson/Spearman for rain and irrigation, while seasonal trends (Feb–Sep) create apparent contemporaneous correlations (e.g., diurnal/seasonal radiation vs. moisture) that do not imply causation.
4. **No lagged analysis yet:** Contemporaneous correlation misses delayed infiltration and drying dynamics; lagged relationships must be evaluated separately before feature engineering.
