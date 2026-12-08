# Phase 6.2: Decision Tree Regressor Report

**Project:** Smart Irrigation System  
**Model:** `sklearn.tree.DecisionTreeRegressor` (`random_state=42`)  
**Target:** `target_sm_24h_point` (volumetric soil moisture 24 hours ahead, %)  
**Evaluation Split:** Validation only (`val.csv`); `test.csv` remains completely untouched.  
**Scripts & Notebook:**
- [decision_tree.py](file:///Users/bozui/smart-irrigation/src/models/decision_tree.py)
- [06_2_decision_tree.ipynb](file:///Users/bozui/smart-irrigation/notebooks/06_2_decision_tree.ipynb)
- [test_phase6_decision_tree.py](file:///Users/bozui/smart-irrigation/tests/test_phase6_decision_tree.py)
- [metrics_summary.csv](file:///Users/bozui/smart-irrigation/reports/phase_6/decision_tree/metrics_summary.csv)
- [linear_vs_decision_tree_comparison.csv](file:///Users/bozui/smart-irrigation/reports/phase_6/decision_tree/linear_vs_decision_tree_comparison.csv)

---

## 1. Preprocessing & Hyperparameter Tuning

- **Preprocessing (training-only):** `SimpleImputer(strategy="median")` for numerical features and `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` for `zone_id` (in combined experiments), fitted strictly on `train.csv`. **No `StandardScaler`** was applied because Decision Tree splits are invariant to monotonic feature scaling.
- **Hyperparameter Grid (45 combinations per experiment, selected by lowest validation RMSE):**
  - `max_depth`: `[3, 5, 10, 15, None]`
  - `min_samples_split`: `[2, 10, 20]`
  - `min_samples_leaf`: `[1, 5, 10]`

---

## 2. All 10 Experiment Results & Best Hyperparameters

| Experiment | Best (`depth`, `split`, `leaf`) | Train MAE | Train RMSE | Train $R^2$ | Val MAE | Val RMSE | Val $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `zone_1_with_ec` | `(5, 2, 10)` | 3.0320 | 5.3595 | 0.8940 | 0.4957 | 0.8145 | -0.4103 |
| `zone_1_without_ec` | `(5, 2, 10)` | 3.0210 | 5.3689 | 0.8936 | 0.4841 | 0.7995 | -0.3590 |
| `zone_2_with_ec` | `(5, 2, 1)` | 1.1775 | 2.7451 | 0.9548 | 0.1447 | 0.5483 | -0.1355 |
| `zone_2_without_ec` | `(5, 2, 1)` | 1.1899 | 2.7644 | 0.9541 | 0.1447 | 0.5483 | -0.1355 |
| `zone_4_with_ec` | `(5, 2, 1)` | 2.5564 | 3.5542 | 0.6275 | 14.9816 | 15.6101 | -34.5812 |
| `zone_4_without_ec` | `(5, 2, 5)` | 2.5555 | 3.5633 | 0.6256 | 14.9816 | 15.6101 | -34.5812 |
| `zone_5_with_ec` | `(5, 2, 10)` | 2.4850 | 3.6984 | 0.7306 | 32.0048 | 38.4009 | -2.1534 |
| `zone_5_without_ec` | `(5, 2, 10)` | 2.4848 | 3.6989 | 0.7305 | 31.8488 | 38.2752 | -2.1328 |
| `combined_all_zones_with_ec` | `(5, 2, 1)` | 2.6920 | 4.4566 | 0.9706 | **3.5451** | **6.1155** | **0.9389** |
| `combined_all_zones_without_ec` | `(5, 2, 1)` | 2.7131 | 4.4569 | 0.9706 | **3.6661** | **6.2224** | **0.9368** |

Every experiment selected **`max_depth = 5`**, preventing deeper trees (`10, 15, None`) from overfitting training-period noise.

![Hyperparameter depth curve](../../figures/phase_6/decision_tree/05_hyperparameter_depth_curve.png)

---

## 3. Linear Regression vs. Decision Tree Comparison

| Experiment | LR Val MAE | DT Val MAE | Δ MAE (DT − LR) | LR Val RMSE | DT Val RMSE | Δ RMSE (DT − LR) | LR Val $R^2$ | DT Val $R^2$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `zone_1_with_ec` | 2.9018 | 0.4957 | **-2.4061** | 3.2716 | 0.8145 | **-2.4571** | -21.7546 | -0.4103 |
| `zone_1_without_ec` | 3.2315 | 0.4841 | **-2.7474** | 3.6160 | 0.7995 | **-2.8165** | -26.7980 | -0.3590 |
| `zone_2_with_ec` | 0.7304 | 0.1447 | **-0.5857** | 0.9441 | 0.5483 | **-0.3958** | -2.3670 | -0.1355 |
| `zone_2_without_ec` | 0.6460 | 0.1447 | **-0.5013** | 0.8971 | 0.5483 | **-0.3488** | -2.0399 | -0.1355 |
| `zone_4_with_ec` | 8.1872 | 14.9816 | +6.7944 | 8.5287 | 15.6101 | +7.0814 | -9.6213 | -34.5812 |
| `zone_4_without_ec` | 9.2624 | 14.9816 | +5.7192 | 9.5438 | 15.6101 | +6.0663 | -12.3001 | -34.5812 |
| `zone_5_with_ec` | 29.6933 | 32.0048 | +2.3115 | 35.0338 | 38.4009 | +3.3671 | -1.6247 | -2.1534 |
| `zone_5_without_ec` | 29.8596 | 31.8488 | +1.9892 | 35.2750 | 38.2752 | +3.0002 | -1.6609 | -2.1328 |
| `combined_all_zones_with_ec` | 5.2198 | 3.5451 | **-1.6747** | 7.9632 | 6.1155 | **-1.8477** | 0.8965 | **0.9389** |
| `combined_all_zones_without_ec` | 5.4560 | 3.6661 | **-1.7899** | 8.1521 | 6.2224 | **-1.9297** | 0.8915 | **0.9368** |

**Why Decision Tree improves on Combined, Zone 1, and Zone 2, but struggles on Zones 4 & 5:**
- Decision Trees partition the feature space via **non-linear threshold splits** (e.g., separating dry-soil regimes from irrigated/saturated regimes without linear extrapolation of `dayofyear`), capturing saturation and regime thresholds that Linear Regression cannot represent. This reduces combined validation MAE by `~1.67–1.79` percentage points and improves combined $R^2$ from `0.8965` to `0.9389`.
- Conversely, a single shallow tree (`max_depth=5`) outputs **piecewise-constant leaf averages** and cannot extrapolate below the lowest training leaf average when Zone 4 or Zone 5 enters a drier late-season regime.

![LR vs DT Validation Comparison](../../figures/phase_6/decision_tree/01_val_metrics_lr_vs_dt.png)
![DT Predicted vs Actual Scatter](../../figures/phase_6/decision_tree/02_pred_vs_actual_scatter.png)
![DT Validation Time Series](../../figures/phase_6/decision_tree/03_val_timeseries_actual_vs_pred.png)

---

## 4. Feature Importance Findings

In `combined_all_zones_with_ec`, the top split contributors are:
1. `num__soil_moisture`: **0.9454** (94.54%)
2. `num__dayofyear`: **0.0213** (2.13%)
3. `cat__zone_id_4`: **0.0154** (1.54%)
4. `num__ph`: **0.0072** (0.72%)
5. `cat__zone_id_5`: **0.0037** (0.37%)

*Interpretation note:* Feature importance measures how much each feature reduces squared-error impurity across the tree's splits; it reflects predictive split utility within the training data and **does not imply physical causation**.

![Top Feature Importances](../../figures/phase_6/decision_tree/04_feature_importance_combined.png)
