# Phase 6.1: Linear Regression Baseline Report

**Project:** Smart Irrigation System  
**Model:** `sklearn.linear_model.LinearRegression` (Ordinary Least Squares)  
**Target:** `target_sm_24h_point` (volumetric soil moisture 24 hours ahead, %)  
**Evaluation Split:** Validation only (`val.csv`); `test.csv` remains completely untouched.  
**Script & Notebook:**
- [linear_regression.py](file:///Users/bozui/smart-irrigation/src/models/linear_regression.py)
- [06_1_linear_regression.ipynb](file:///Users/bozui/smart-irrigation/notebooks/06_1_linear_regression.ipynb)
- [test_phase6_linear_regression.py](file:///Users/bozui/smart-irrigation/tests/test_phase6_linear_regression.py)
- [metrics_summary.csv](file:///Users/bozui/smart-irrigation/reports/phase_6/linear_regression/metrics_summary.csv)

---

## 1. How Linear Regression Works

Ordinary Least Squares (OLS) Linear Regression models the target $y$ as an affine linear combination of the $p$ transformed input features $\mathbf{x} = (x_1, \dots, x_p)^\top$:
$$\hat{y} = \beta_0 + \sum_{j=1}^{p} \beta_j x_j$$
Training estimates the intercept $\beta_0$ and coefficients $\beta_1, \dots, \beta_p$ by minimizing the residual sum of squares $\sum_{i=1}^{n} (y_i - \hat{y}_i)^2$ on the training set.

---

## 2. Features, Missing Values, and Scaling

- **Features used:** Exact Phase 5 feature sets from [feature_lists.json](file:///Users/bozui/smart-irrigation/data/processed/modeling/feature_lists.json):
  - Per-zone: **49 features** (`with_ec`) or **48 features** (`without_ec`).
  - Combined (`combined_all_zones`): **50 input features** (`with_ec`, including `zone_id`) or **49 input features** (`without_ec`, including `zone_id`).
- **Missing value handling (training-only):** `SimpleImputer(strategy="median")` is fitted strictly on `train.csv` for numerical features, and the fitted medians are applied to `val.csv`. Median imputation was chosen for robustness against skewed/zero-inflated distributions (`weather_rain`, `irrigation_duration_minutes`, `hours_since_last_irrigation`).
- **Scaling & categorical encoding (training-only):**
  - Numerical features are standardized via `StandardScaler()` fitted on `train.csv` only. Scaling places all continuous features on zero-mean, unit-variance units so OLS coefficients are directly comparable in magnitude and numerically well-conditioned.
  - In `combined_all_zones`, `zone_id` is encoded via `OneHotEncoder(drop="first", sparse_output=False)` (reference category: Zone 1), yielding **52** (`with_ec`) or **51** (`without_ec`) transformed features without dummy-variable collinearity with the intercept.

---

## 3. Evaluation Metrics Explained

- **MAE (Mean Absolute Error):** $\frac{1}{n}\sum_{i=1}^{n} |y_i - \hat{y}_i|$ — average absolute prediction error in soil moisture percentage points; directly interpretable and robust to isolated outliers.
- **RMSE (Root Mean Squared Error):** $\sqrt{\frac{1}{n}\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$ — penalizes large errors more heavily than MAE.
- **$R^2$ Score (Coefficient of Determination):** $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ — proportion of validation target variance explained relative to predicting the validation mean $\bar{y}$. Values $< 0$ indicate higher MSE than a constant validation-mean predictor (which can occur when validation target variance is very small or when a model exhibits seasonal bias).

---

## 4. Validation Results (All 10 Experiments)

| Experiment | Train Rows | Val Rows | Val EC Missing | Train MAE | Train RMSE | Train $R^2$ | Val MAE | Val RMSE | Val $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `zone_1_with_ec` | 5,475 | 1,029 | 0.00% | 3.5115 | 5.8729 | 0.8727 | 2.9018 | 3.2716 | -21.7546 |
| `zone_1_without_ec` | 5,475 | 1,029 | — | 3.5305 | 5.8758 | 0.8726 | 3.2315 | 3.6160 | -26.7980 |
| `zone_2_with_ec` | 6,853 | 1,325 | 100.00% | 1.5792 | 3.1224 | 0.9415 | 0.7304 | 0.9441 | -2.3670 |
| `zone_2_without_ec` | 6,853 | 1,325 | — | 1.5729 | 3.1706 | 0.9397 | 0.6460 | 0.8971 | -2.0399 |
| `zone_4_with_ec` | 7,529 | 1,469 | 0.00% | 2.8855 | 4.0702 | 0.5115 | 8.1872 | 8.5287 | -9.6213 |
| `zone_4_without_ec` | 7,529 | 1,469 | — | 2.8750 | 4.0811 | 0.5089 | 9.2624 | 9.5438 | -12.3001 |
| `zone_5_with_ec` | 6,883 | 1,340 | 16.57% | 2.9403 | 4.0977 | 0.6692 | 29.6933 | 35.0338 | -1.6247 |
| `zone_5_without_ec` | 6,883 | 1,340 | — | 2.9444 | 4.1064 | 0.6678 | 29.8596 | 35.2750 | -1.6609 |
| `combined_all_zones_with_ec` | 26,742 | 5,167 | 30.52% | 2.8879 | 4.5702 | 0.9691 | 5.2198 | 7.9632 | 0.8965 |
| `combined_all_zones_without_ec` | 26,742 | 5,167 | — | 2.8879 | 4.5727 | 0.9691 | 5.4560 | 8.1521 | 0.8915 |

![Validation MAE and RMSE Comparison](../../figures/phase_6/linear_regression/01_val_metrics_comparison.png)
![Predicted vs Actual Scatter](../../figures/phase_6/linear_regression/02_pred_vs_actual_scatter.png)
![Validation Time Series](../../figures/phase_6/linear_regression/03_val_timeseries_actual_vs_pred.png)
![Top Standardized Coefficients](../../figures/phase_6/linear_regression/04_top_coefficients_combined.png)

---

## 5. Interpretation & Comparison

1. **Zone-by-zone performance:**
   - **Zone 2** achieved the lowest validation error (`MAE = 0.6460%` without EC, `0.7304%` with EC) because its validation window (Sep 2–12) sits near a stable dry baseline (`mean = 15.93%`, `std = 0.51%`). Its negative $R^2$ (`-2.04` / `-2.37`) reflects the tiny validation variance (`0.26`) rather than large absolute errors.
   - **Zone 1** achieved `MAE = 2.9018%` (`with_ec`) / `3.2315%` (`without_ec`), also in a low-variance dry validation period (`mean = 19.87%`, `std = 0.69%`), yielding negative $R^2$ due to a slight downward seasonal bias (`pred mean = 16.99%`).
   - **Zone 4** had `MAE = 8.1872%` (`with_ec`) / `9.2624%` (`without_ec`), overpredicting the validation period (`pred mean = 71.43%` vs `true mean = 63.25%`) due to linear extrapolation of `dayofyear` (`coef = -8.72`) and `doy_sin` (`coef = -5.55`).
   - **Zone 5** had the worst error (`MAE = 29.6933%` with EC, `29.8596%` without EC). Zone 5 remained wet (~65–85%) through most of `train.csv` and dried rapidly in late August–September (`val true mean = 33.90%`, `std = 21.63%`), while OLS predicted `mean = 63.19%` due to seasonal extrapolation.
   - **Combined (`combined_all_zones`)** achieved `Val R^2 = 0.8965` (`MAE = 5.2198%`, `RMSE = 7.9632%`) with EC and `Val R^2 = 0.8915` (`MAE = 5.4560%`, `RMSE = 8.1521%`) without EC. The high $R^2$ is driven primarily by between-zone moisture separation (`cat__zone_id_4 = +17.16`, `num__soil_moisture = +13.84`, `cat__zone_id_5 = +11.83`).
2. **Effect of EC:**
   - In Zones 1, 4, 5, and `combined_all_zones`, `with_ec` showed slightly lower validation MAE/RMSE than `without_ec`, while in Zone 2 (where validation EC is **100.0% missing** and imputed to the training median), `without_ec` was slightly lower (`0.6460` vs `0.7304`). Because no statistical significance test was run and differences are modest, we do not claim EC provides a statistically significant improvement.

---

## 6. Limitations of Linear Regression on This Dataset

1. **Non-linear drying/wetting dynamics:** Soil moisture response to irrigation, rainfall, and drainage is non-linear and saturates at `0%` and `100%` (Zone 4).
2. **Seasonal extrapolation:** Unregularized OLS assigns large weights to `dayofyear` and `doy_sin`/`doy_cos`, causing severe drift when validation enters a late-season drying regime (especially Zone 5).
3. **Multicollinearity among engineered features:** Exact/near-linear relationships (e.g., `sm_diff_24h = soil_moisture - sm_lag_24h`, `sm_roll_mean_3h` vs `soil_moisture`, and `dayofyear` vs `doy_sin`/`month`) can inflate unregularized OLS coefficient magnitudes.
4. **No native missingness handling:** Median imputation collapses missing `ec` (100% in Zone 2 Val) and missing gap-aware lags to constants.
