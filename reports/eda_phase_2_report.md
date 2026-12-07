# EDA Phase 2: Distribution Analysis Report

**Datasets analyzed:** `data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv` (read-only; Zone 3 excluded and archived).  
**Notebook:** [02_distribution_analysis.ipynb](file:///Users/bozui/smart-irrigation/notebooks/02_distribution_analysis.ipynb)  
**Tables (`reports/eda/phase_2/`):** [distribution_statistics.csv](file:///Users/bozui/smart-irrigation/reports/eda/phase_2/distribution_statistics.csv), [skewness_summary.csv](file:///Users/bozui/smart-irrigation/reports/eda/phase_2/skewness_summary.csv), [kurtosis_summary.csv](file:///Users/bozui/smart-irrigation/reports/eda/phase_2/kurtosis_summary.csv)  
**Figures (`reports/figures/eda/phase_2/`):** `hist_kde_zone_{1,2,4,5}.png`, `kde_comparison_by_feature.png`, `boxplots_by_feature.png`, `zero_inflated_distributions.png`

*(Note: Kurtosis is reported as Fisher excess kurtosis, where Normal = 0.0. Missing values are excluded per variable, never treated as zero.)*

---

## 1. Skewness & Excess Kurtosis Summary Across Zones

| Variable | Z1 Skew / Kurt | Z2 Skew / Kurt | Z4 Skew / Kurt | Z5 Skew / Kurt |
|---|---|---|---|---|
| `soil_moisture` | +0.87 / −0.72 | +1.25 / +0.08 | −0.37 / −0.54 | −1.19 / −0.09 |
| `soil_temperature_0-7cm` | −0.29 / −0.07 | −0.35 / −0.15 | −0.27 / −0.05 | −0.27 / −0.31 |
| `soil_temperature_7-18cm` | −2.05 / +4.31 | −1.41 / +0.85 | −1.99 / +3.57 | −1.25 / +0.25 |
| `ec` | +0.71 / −1.01 | +0.57 / −1.25 | +1.49 / +4.82 | +0.92 / +7.22 |
| `ph` | +0.65 / −0.97 | +0.91 / +0.29 | −1.42 / +1.51 | −0.001 / −0.18 |
| `weather_temp` | −0.49 / +0.40 | −0.49 / +0.27 | −0.43 / +0.31 | −0.37 / +0.02 |
| `weather_humidity` | +0.23 / −0.97 | +0.01 / −1.06 | +0.12 / −1.06 | −0.03 / −1.03 |
| `weather_rain` | +29.67 / +1032.9 | +27.95 / +1006.7 | +31.53 / +1261.6 | +27.39 / +1068.1 |
| `irrigation_duration_minutes` | +5.32 / +26.68 | +4.43 / +17.90 | +3.29 / +8.99 | +8.19 / +67.68 |

---

## 2. Statistical Interpretation

### Approximately Symmetric Variables
- **`weather_temp`** (`skew −0.37 to −0.49`, `kurtosis +0.02 to +0.40`) and **`soil_temperature_0-7cm`** (`skew −0.27 to −0.35`, `kurtosis −0.05 to −0.31`) are approximately symmetric (slightly left-tailed due to cooler February–March start-up days).
- **`weather_humidity`** is nearly symmetric (`skew −0.03 to +0.23`) and notably **platykurtic** (`excess kurtosis ≈ −1.0`), reflecting a broad, flat spread across day/night humidity cycles (`IQR ≈ 34–35%`).
- **`ph` in Zone 5** is virtually symmetric (`skew = −0.001`, `kurtosis = −0.18`), whereas pH in Zones 1, 2, and 4 is skewed.

### Strongly Skewed Variables
- **`weather_rain`** (`skew +27.4 to +31.5`, `kurtosis > 1000`) and **`irrigation_duration_minutes`** (`skew +3.29 to +8.19`, `kurtosis +9.0 to +67.7`) are **extremely positively skewed and zero-inflated** (`89.6%–92.4%` zeros for rain; `91.6%–98.1%` zeros for irrigation).
- **`soil_temperature_7-18cm`** is **strongly negatively skewed** in all zones (`skew −1.25 to −2.05`), because most measurements cluster tightly around `27–29 °C` (summer plateau) with a long left tail down to `~9 °C` (late winter/early spring).
- **`ec` in Zone 4** (`skew +1.49`, `kurtosis +4.82`) and **Zone 5** (`kurtosis +7.22`) show heavy right tails driven by high-EC spikes (possible fertigation pulses).
- **`soil_moisture`** reverses skewness across zones: strongly positive in **Zone 2** (`+1.25`, dry baseline with occasional wetting) and moderately positive in **Zone 1** (`+0.87`), vs. strongly negative in **Zone 5** (`−1.19`, wet baseline around `67%` with a left tail down to `0%`).

### Multimodal Distributions (Multiple Peaks)
- **`soil_moisture`** shows **2 KDE peaks** in Zones 1, 2, and 4 (e.g., dry baseline vs. post-irrigation/rain wet regime in Z1/Z2; ~65% vs. ~82% in Z4).
- **`ec`** shows **2 KDE peaks** in Zones 1 and 2 (`excess kurtosis −1.01 and −1.25`), reflecting distinct seasonal/operational conductivity regimes (note Zone 2 has `32.92%` missing EC late-season).
- **`ph`** shows **2 KDE peaks** in Zones 1 and 2.
- **`soil_temperature_7-18cm`** shows 3 KDE peaks in Zones 2 and 5 (due to early-spring vs. summer seasonal plateaus and logger gaps).

### Widest Distributions & Zero-Dominated Variables
- **Widest distributions:** **Zone 5** has the widest `soil_moisture` distribution (`std = 25.79%`, range `0–100%`), while **Zone 1** has the largest `soil_moisture` IQR (`26.46%`). **Zone 2** has the widest `ec` IQR (`216.0`), and **Zone 1** has the widest `ph` (`std = 0.68`, `IQR = 1.20`).
- **Zero-dominated variables:** `weather_rain` (~90–92% zeros) and `irrigation_duration_minutes` (~92–98% zeros). These zeros are valid "no rain" and "valve closed" states, not missing values.

### Cross-Zone Differences
- Soil-specific variables (`soil_moisture`, `ec`, `ph`, `irrigation_duration_minutes`) **differ substantially** across zones in both location and shape (e.g., Z1/Z2 right-skewed dry moisture vs. Z4/Z5 high-moisture regimes; Z5 acidic pH `~5.0` vs. Z4 `~6.8`).
- Shared environmental variables (`weather_temp`, `weather_humidity`, `weather_rain`, `soil_temperature_*`) show very similar shapes across zones, differing mainly due to each zone's active date span.

---

## 3. Modeling Implications (Preparation for Next Phases)

1. Parametric methods assuming normality (e.g., standard Z-score thresholds or unscaled linear models) are **not appropriate** for `weather_rain`, `irrigation_duration_minutes`, `ec`, `soil_temperature_7-18cm`, or multimodal `soil_moisture`.
2. Non-parametric / rank-based correlation methods (Spearman) should be used alongside Pearson in Phase 3, and `log1p` or indicator + positive-value transforms should be considered later for zero-inflated variables.
3. No dataset was modified; `data/raw/*.csv` and `data/processed/cleaned/*.csv` checksums remain unchanged.
