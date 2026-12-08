# Phase 6.1 — Linear Regression Website Integration & Manual Prediction Report

**Scope:** Integration of the saved Phase 6.1 Linear Regression models into the existing FastAPI web application without retraining models, modifying Phase 5 datasets, or altering EDA functionality.

---

## 1. Website & Navigation Changes

- **Sidebar Navigation ([index.html](file:///Users/bozui/smart-irrigation/app/templates/index.html)):**
  - Added a **Machine Learning** section with three sub-pages:
    1. **Overview** (`/ml?page=overview`)
    2. **Linear Regression** (`/ml?page=linear-regression`)
    3. **Manual Prediction** (`/ml?page=predict`)
  - Only the selected section/panel is visible at a time; existing **Home** (`/`) and **EDA** (`/eda`) sections remain unchanged.
- **Styling & Client Logic:**
  - [style.css](file:///Users/bozui/smart-irrigation/app/static/css/style.css) — added styles for the ML workflow grid, sub-navigation, manual prediction form groups, and result card.
  - [eda.js](file:///Users/bozui/smart-irrigation/app/static/js/eda.js) — added a 2-line `ml` section hook in `showSection`.
  - [ml.js](file:///Users/bozui/smart-irrigation/app/static/js/ml.js) — implements ML Overview, filtered Linear Regression Dashboard (MAE/RMSE/R² bars, Actual vs Predicted scatter, Time-Series, Top 15 Coefficients), and the dynamic Manual Prediction form.

---

## 2. Backend Architecture & API Endpoints

- **Service Layer ([ml_service.py](file:///Users/bozui/smart-irrigation/app/services/ml_service.py)):**
  - Reads saved artifacts from `reports/phase_6/linear_regression/experiments/<exp>/` (`pipeline.joblib`, `feature_names.json`, `metrics.json`, `coefficients.csv`, `val_predictions.csv`).
  - Enforces an explicit allowlist (`ALLOWED_DATASETS`, `ALLOWED_EC_MODES`, `ALLOWED_HISTORY_MODES`) so arbitrary paths or model names cannot be supplied.
  - Never exposes local file paths or internal exception tracebacks in API responses.
- **Endpoints ([main.py](file:///Users/bozui/smart-irrigation/app/main.py)):**
  - `GET /ml` — renders the web interface on the requested ML page.
  - `GET /api/ml/overview` — returns project objective, target definition, workflow (`Train → Validation → Model Evaluation`), test-set status, active zones, and metric explanations.
  - `GET /api/ml/linear-regression?experiment=<id>` — returns all 10 saved experiment metrics plus scatter, time-series, and top-20 coefficient data for the selected experiment.
  - `GET /api/ml/linear-regression/schema` — returns available experiments and the exact manual input schema.
  - `POST /api/ml/linear-regression/predict` — validates inputs, computes deterministic time and `sm_diff_*` features, runs the saved `pipeline.joblib`, and returns the raw prediction, metadata, and any physical-range or imputation warnings.

---

## 3. Available Model Experiments (10 Saved Pipelines)

| Experiment ID | Dataset | EC Mode | Input Features |
|---|---|---|---|
| `zone_1_with_ec` / `zone_1_without_ec` | Zone 1 (Open-field Tomato) | With / Without EC | 49 / 48 |
| `zone_2_with_ec` / `zone_2_without_ec` | Zone 2 (Open-field Tomato) | With / Without EC | 49 / 48 |
| `zone_4_with_ec` / `zone_4_without_ec` | Zone 4 (Zucchini) | With / Without EC | 49 / 48 |
| `zone_5_with_ec` / `zone_5_without_ec` | Zone 5 (Blueberry) | With / Without EC | 49 / 48 |
| `combined_all_zones_with_ec` / `combined_all_zones_without_ec` | Combined All Zones (1, 2, 4, 5) | With / Without EC | 50 / 49 |

On the validation set, `combined_all_zones_with_ec` achieves **$R^2 = 0.8965$** (`MAE = 5.2198%`, `RMSE = 7.9632%`). Individual-zone negative $R^2$ values reflect low validation variance in Zones 1–2 and late-season drying drift in Zones 4–5 relative to a constant validation-mean baseline.

---

## 4. Manual Prediction Workflow & Exact Input Features

1. **Instantaneous Required Inputs (12 fields, or 11 without EC):**
   - **Soil:** `soil_moisture` (%), `soil_temperature_0-7cm` (°C), `soil_temperature_7-18cm` (°C), `ph` (pH), and `ec` (µS/cm, required only when `ec_mode == "with_ec"`).
   - **Weather:** `weather_temp` (°C), `weather_humidity` (%), `weather_rain` (mm), `weather_pressure` (hPa), `weather_wind_speed` (m/s), `weather_radiation` (W/m²).
   - **Irrigation:** `irrigation_duration_minutes` (0–10 min).
   - **Time & Zone:** `timestamp` (ISO date-time) and `zone_id` (1, 2, 4, or 5 when `combined_all_zones` is selected).
2. **Automatically Computed Features (15 fields):**
   - **Time (10):** `hour`, `dayofweek`, `month`, `dayofyear`, `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `doy_sin`, `doy_cos`.
   - **Differences (5):** `sm_diff_{1h,3h,6h,12h,24h}` computed as `soil_moisture - sm_lag_*` when the corresponding lag is provided (otherwise `NaN`).
3. **Historical Lag & Rolling Features (22 fields — Limitation Handling):**
   - `sm_lag_{1h,3h,6h,12h,24h}`, `sm_roll_mean_{3h,6h,24h}`, `sm_roll_std_{3h,6h,24h}`, `irr_min_past_{1h,4h,24h}`, `rain_sum_past_{1h,6h,24h}`, `{temp,humidity,radiation}_roll_mean_24h`, `hours_since_last_{irrigation,rain}`.
   - In **Current Observation Only** mode (or when left blank in **Full History** mode), these fields are **not fabricated or zero-filled**; they are passed as `NaN` so the saved training-fitted `SimpleImputer(strategy="median")` handles them transparently, and the UI/API explicitly reports the count of imputed historical features.
4. **Physical Range Warning:**
   - Raw predictions outside `[0, 100]%` are never silently altered; both `predicted_soil_moisture_raw` and `predicted_soil_moisture_bounded` are returned with an explicit warning.

---

## 5. Validation & Testing Results

- Test file: [test_web_ml_linear_regression.py](file:///Users/bozui/smart-irrigation/tests/test_web_ml_linear_regression.py)
- Full test suite (`./.venv/bin/python -m pytest -v`): **67 passed, 0 failed** (including all existing EDA, data-cleaning, Phase 5, and Phase 6.1 tests).
