# 🌱 Smart Irrigation System

A data-mining and machine-learning project for precision irrigation. It combines four parts:

- **24-hour soil-moisture forecast** — predicts `target_sm_24h_point` (soil moisture 24 hours ahead) from the current soil state, weather, irrigation history and calendar features, using seven regression algorithms.
- **Instant soil-state estimation** — does *not* look into the future: it estimates the current soil moisture, soil temperature (0–7 cm and 7–18 cm), EC and pH from weather and irrigation inputs only, with six tabular algorithms and automatic feature selection (see [Anlık Toprak Durumu Modeli](#-anlık-toprak-durumu-modeli-soil-state-estimation)).
- **Irrigation advisor** — FAO-56 reference evapotranspiration (ET0), crop water consumption (ETc) and a preliminary irrigation recommendation driven by the Open-Meteo 24-hour forecast or by historical records.
- **Interactive web application** — FastAPI + Chart.js (Turkish UI) with EDA (phases 1–5), model dashboards and comparisons, what-if simulators and historical analysis; every model has its own tab set.

## 🎯 Features

- Exploratory Data Analysis (EDA): descriptive statistics, distributions, correlations and temporal patterns (phase 5 is dedicated to the soil-state model)
- Data cleaning and leakage-free feature engineering (chronological train/validation/test split with a 24 h embargo)
- Seven regression algorithms tuned on the validation split only, compared on the same samples
- Persistence baseline ("moisture in 24 h = moisture now") and a one-time test-set evaluation
- Soil-state estimation of five targets with backward feature elimination (a feature is dropped only if the validation MAE stays within 1 % of the full feature set)
- FAO-56 Penman-Monteith ET0, crop water requirement and irrigation recommendation
- Open-Meteo weather forecast integration and historical irrigation analysis
- Interactive web application with dashboards, simulators and model comparison; separate model tabs in the Machine Learning, Simulator and Historical Analysis sections

## 🧠 Machine Learning Models

The project implements seven regression algorithms for the 24-hour soil-moisture forecast:

| Phase | Algorithm | Trainer |
|---|---|---|
| 6.1 | Linear Regression | `src/models/linear_regression.py` |
| 6.2 | Decision Tree | `src/models/decision_tree.py` |
| 6.3 | Random Forest | `src/models/random_forest.py` |
| 6.4 | Support Vector Regression (SVR) | `src/models/svr.py` |
| 6.5 | XGBoost | `src/models/xgboost.py` |
| 6.6 | CatBoost | `src/models/catboost.py` |
| 7 | LSTM (PyTorch, sequences of 6–24 ten-minute steps) | `src/models/lstm.py` |

Models are evaluated across five experiments: Zone 1, Zone 2, Zone 4, Zone 5, and a Combined Model (Linear Regression, Decision Tree and Random Forest are additionally run with and without the EC feature).

**Prediction Target:** `target_sm_24h_point`

**Evaluation Metrics:** MAE, MSE, RMSE, R²

**Protocol:** chronological 70/15/15 split per zone with a 24-hour embargo (the combined model uses timestamp-aligned boundaries); imputation, scaling and encoding are fitted on the training split only; hyperparameters are tuned on the validation split only with `random_state=42` (selection metric: MAE for SVR, XGBoost, CatBoost and LSTM; RMSE for Decision Tree and Random Forest; Linear Regression has nothing to tune).

**Baseline and test set:** `python -m src.models.evaluation baseline` exports copies of the comparison CSVs under `reports/evaluation/` with the persistence baseline (24-hour-ahead moisture = current moisture). The common-sample table uses only timestamps the LSTM can predict. The *Model Comparison* tab shows persistence and, after one-time evaluation, the saved models' test metrics alongside validation.

**Forecast results:** [The one-time evaluation](reports/evaluation/test_set_evaluation.csv) found that none of the 50 saved forecasts beat persistence on the same test rows. For the combined dataset, CatBoost had the lowest validation MAE among the trained models (3.0466); its test MAE was 5.5878. Persistence scored 2.0533 and 0.5183 respectively. These are 24-hour forecast results, not instantaneous soil-state estimates.

## 🌿 Anlık Toprak Durumu Modeli (Soil-State Estimation)

A second, independent model family next to the 24-hour forecast. It estimates the soil state **at the same moment** — it does not look into the future.

**Availability:** The prepared data and [Phase 5 EDA](reports/eda_phase_5_report.md) are included. The production soil-state models have not been trained. The tabs show a missing-results message rather than simulated estimates until the training outputs exist.

| | |
|---|---|
| **Outputs (5 targets)** | `soil_moisture`, `soil_temp_0_7cm`, `soil_temp_7_18cm`, `ec`, `ph` |
| **Inputs (17)** | the four current values `weather_temp`, `weather_humidity`, `weather_rain`, `irrigation_duration_minutes` plus thirteen history features derived only from them: rain sums over the past 1/6/24 h, irrigation minutes over the past 1/4/8/24 h, 3 h and 24 h rolling means of temperature and humidity, hours since the last irrigation and since the last rain. The combined experiment adds `zone_id`. No soil-sensor values and no calendar features are used. |
| **Algorithms (6)** | Linear Regression, Decision Tree, Random Forest, SVR, XGBoost, CatBoost |
| **Experiments (5)** | Zone 1, Zone 2, Zone 4, Zone 5, combined (all zones) |
| **Models** | 6 × 5 × 5 = 150 (algorithm × experiment × target) |

**Protocol:** every target is split chronologically on its own valid rows (70 % train, 24 h embargo, then 15 % validation and 15 % test; the combined experiment uses timestamp-aligned boundaries), so a target with gaps (for example the late-season EC readings) does not shrink the data of the other targets. Preprocessing is fitted on the training rows only, hyperparameters are tuned on the validation MAE with `random_state=42`, and the per-zone training mean is reported as a baseline. SVR runs its search and elimination on a deterministic 8,000-row time-ordered subsample (`--svr-max-rows`); the final model is fitted on all training rows.

**Feature selection (not PCA — original features are kept or dropped):** per algorithm × experiment × target the features are ranked by permutation importance on the validation split using the tuned full model; the least important feature is then removed one at a time, retraining with the tuned hyperparameters, and a removal is kept while the validation MAE stays ≤ 1.01 × the full-set MAE (the search stops at the first removal that breaks this). The final model is refitted on the selected features with a brief re-tune on the validation split. Any feature may be dropped, including the four current inputs. The test split is read only afterwards, once, for the final reduced model.

**Outputs:** `reports/phase_8/soil_state/<algorithm>/experiments/<experiment>/<target>/` holds `metrics.json` (full vs. reduced metrics, baseline, hyperparameters, test result), `selected_features.json`, `elimination_log.csv`, `importances.csv`, `tuning_results.csv`, `val_predictions.csv` and the reduced model (`model.joblib`, git-ignored, or `model.cbm` for CatBoost). `reports/phase_8/soil_state/comparison.csv` and the Turkish `reports/phase_8_soil_state_report.md` are generated from these files. The website, the simulator and the historical analysis always use the reduced models.

**Run it, in this order** (importing the modules trains nothing; the tests only train tiny models into temporary folders):

```bash
python -m src.data.prepare_soil_state_data   # 1. leakage-free datasets -> data/processed/modeling/soil_state/
python -m src.data.eda_phase_5_soil_state    # 2. EDA phase 5 (before modelling) -> reports/eda/phase_5/, reports/eda_phase_5_report.md
python -m src.models.soil_state.train --list # 3. print the plan (no training)
python -m src.models.soil_state.train --algorithm random_forest --experiments combined_all_zones --targets soil_moisture   # 4. benchmark one combination first
python -m src.models.soil_state.train        # 5. all 150 combinations; resumable (finished ones are skipped, --force redoes them)
python -m src.models.soil_state.evaluate_test   # 6. one-time test evaluation of the final reduced models (--force only after retraining)
python -m src.models.soil_state.report       # 7. rewrite comparison.csv and the Turkish report so that both include the test metrics
```

The history features include the EDA-supported 8 h irrigation total and 3 h weather means in addition to the original windows. These were adopted after the EDA found materially stronger training-only associations (3 of 4 zones for the 8 h irrigation total; all zones for the 3 h weather means). Optional helper: `python -m src.models.soil_state.restore` rebuilds the git-ignored `model.joblib` files from the saved metrics (a file is written only if it reproduces the saved validation predictions). Until the outputs exist, every soil-state tab shows an amber "outputs not yet produced" banner with these commands.

**Web:** *Machine Learning* has a model switcher (**24 Saatlik Nem Tahmini** | **Anlık Toprak Durumu Tahmini**) in the section header and in the sidebar. The soil-state side has an overview, one tab per algorithm (selected/removed features and full vs. reduced MAE for each target), a six-algorithm comparison and its own simulator (`/ml?page=ss-overview`, `ss-random-forest` and the other algorithm tabs, `ss-comparison`, `ss-predict`). The simulator asks only for the inputs the chosen reduced model still needs, can prefill them from a historical moment or a random scenario, and shows all five estimates. *Historical Analysis* has the same two tabs; the soil-state tab compares estimated and actual values for the chosen zone and day. *EDA* has the tab **Aşama 5 – Toprak Durumu Modeli EDA** (`/eda?phase=phase5`). JSON endpoints: `/api/soil-state/{overview, algorithms/{algorithm}, detail, comparison, simulator/schema, simulator/scenario, simulate, historical}` and `/api/eda/phase5`.

**Notebooks:** `notebooks/08_0_soil_state_eda.ipynb` (reads the EDA outputs) and `notebooks/08_soil_state_estimation.ipynb` (reads the saved models and metrics; its checks cover leakage, the 1.01 tolerance and that reloaded models reproduce the saved predictions).

## 💧 Irrigation Module

- `src/irrigation/eto_calculator.py` — FAO-56 Penman-Monteith daily ET0 from historical 10-minute weather records
- `src/irrigation/crop_water_requirement.py` — ETc = ET0 × Kc with crop coefficients from `data/reference/crop_coefficients.json`
- `src/irrigation/irrigation_recommendation.py` — preliminary 24-hour water balance (ETc, forecast rain, optional ML soil-moisture prediction)
- `src/services/weather_forecast.py` — next-24-hour forecast from the [Open-Meteo](https://open-meteo.com/) API (default location: Arnesano, Lecce; requires internet access)
- `src/services/historical_analysis.py` — day-range analysis of the cleaned records; the optional ML comparison uses a predictor injected by the web layer, so `src/` never imports `app/`

## 🖥️ Web Application

Single-page Turkish interface served by FastAPI: Home, Dataset, EDA (phases 1–5), Machine Learning, and Smart Irrigation (recommendation, historical analysis). Charts use Chart.js. Machine Learning, the simulator and the historical analysis each have a separate tab set per model, selected with the **24 Saatlik Nem Tahmini** | **Anlık Toprak Durumu Tahmini** switcher:

| Section | 24 Saatlik Nem Tahmini | Anlık Toprak Durumu Tahmini |
|---|---|---|
| Machine Learning | overview, one dashboard per algorithm (7), seven-model comparison with persistence baseline and test metrics | overview, one dashboard per algorithm (6), six-algorithm comparison with selected features and full vs. reduced MAE |
| Simulator | Akıllı Sulama Simülatörü (24 h moisture forecast) | Toprak Durumu Simülatörü (five estimates from the selected inputs) |
| Historical analysis | day-range water balance (ET0, ETc, rain, irrigation) with the optional 24 h ML comparison | estimated vs. actual moisture, soil temperatures, EC and pH for one chosen zone and day |

## 📊 Dataset

**Dataset:** Soil Moisture, Irrigation Actuator and Weather Dataset — Multi-Sector Precision-Irrigation

- **Source:** Mendeley Data
- **License:** CC BY 4.0
- **Location:** Arnesano, Lecce, Italy
- **Year:** 2025
- **Active Records:** 45,950
- **Active Zones:** 1, 2, 4, 5

## 🛠️ Technologies

- **Language:** Python 3.10–3.12 (developed on 3.12)
- **Backend:** FastAPI, Uvicorn, Jinja2
- **Machine Learning:** Scikit-learn, XGBoost, CatBoost, PyTorch (LSTM)
- **Irrigation:** FAO-56 Penman-Monteith (own implementation), Open-Meteo forecast API
- **Data Analysis:** Pandas, NumPy, SciPy
- **Visualization:** Matplotlib, Seaborn (reports and notebooks), Chart.js (web)
- **Frontend:** HTML, CSS, JavaScript
- **Testing:** Pytest, FastAPI TestClient (httpx)

## 📁 Project Structure

```text
smart-irrigation/
├── app/                        # FastAPI web application
│   ├── main.py                 # pages and JSON APIs
│   ├── services/               # eda_service, ml_service, evaluation_service, ml_labels,
│   │                           # soil_state_service, eda_phase5_service
│   ├── templates/              # index.html (single-page Turkish UI) + soil_state/ partials
│   └── static/                 # css/ and js/ (Chart.js dashboards; soil_state*.js for the second model)
├── data/
│   ├── raw/                    # preprocessed source files (zones 1, 2, 4, 5)
│   ├── processed/              # cleaned zone files, modeling splits (train/val/test), modeling/soil_state/
│   ├── reference/              # FAO-56 crop coefficients
│   └── archive/, backup/       # excluded zone 3 and pre-cleaning snapshots
├── docs/presentation/          # presentation notes (Turkish)
├── notebooks/                  # 01–05 EDA and features, 06_x per algorithm, 07_1 LSTM,
│                               # 08_0 soil-state EDA, 08 soil-state estimation
├── reports/                    # EDA, per-algorithm experiments, evaluation, written reports
│   ├── eda/ (phases 1–5) · phase_5/ · phase_6/<algorithm>/ · phase_7/lstm/ · phase_8/soil_state/
│   └── evaluation/             # persistence baseline and one-time test-set evaluation
├── src/
│   ├── preprocessing/          # build and clean processed datasets
│   ├── data/                   # EDA phases 1–5, feature engineering, chronological splits, LSTM sequences,
│   │                           # soil_state_features, prepare_soil_state_data, eda_phase_5_soil_state
│   ├── models/                 # one trainer per algorithm, train_all, evaluation, restore_artifacts
│   │   └── soil_state/         # soil-state trainer: algorithms, selection, train, restore, evaluate_test, report, predict
│   ├── irrigation/             # FAO-56 ET0, crop water requirement, irrigation recommendation
│   └── services/               # Open-Meteo forecast, historical analysis
├── tests/                      # pytest suite
├── requirements.txt
└── README.md
```

## ⚙️ Installation

```bash
git clone https://github.com/ErbolZhanyshov/smart-irrigation.git
cd smart-irrigation

# Create a fresh environment; do not reuse a previously tracked Python 3.9 `.venv/`.
python3.12 -m venv .venv312
source .venv312/bin/activate

pip install -r requirements.txt

uvicorn app.main:app --reload
```

For a CPU-only PyTorch wheel, install the pinned version with `pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu` before installing the remaining requirements. Merging this branch untracks the repository's existing `.venv/`; Git will remove those tracked files from the checkout. Recreate it with `python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt`.

Open `http://127.0.0.1:8000` in your browser.

## 🧰 Model Artifacts, Training and Evaluation

The 24-hour forecast includes 40 fitted scikit-learn / XGBoost pipelines, five LSTM preprocessors and their weights (`model.pt`), and five CatBoost models (`model.cbm`). A fresh checkout needs no training for forecast inference. Only load serialized models from trusted sources. If forecast joblib files are missing, rebuild them with:

```bash
python -m src.models.restore_artifacts          # refit from committed hyperparameters and verify against committed predictions
```

The restore step skips existing files and writes a rebuilt file only if it reproduces the saved validation predictions. Refits can differ across platforms and library builds. Compared with the previous forecast reports, the largest absolute changes in validation MAE were 0.1094 for Random Forest, 0.0097 for SVR and 0.2475 for XGBoost. The comparison tables use the updated validation results.

Training and evaluation commands:

```bash
python -m src.models.linear_regression          # one algorithm (also: decision_tree, random_forest, svr, xgboost, catboost, lstm)
python -m src.models.train_all --list           # list trainers in dependency order
python -m src.models.train_all                  # retrain all forecasts and replace their evaluation
python -m src.models.evaluation baseline        # persistence baseline -> reports/evaluation/
python -m src.models.evaluation test            # one-time test-set evaluation (needs all saved models; refuses to run twice, --force only after full retraining)
```

Hyperparameters are tuned on the validation split only. Only the evaluation module (`src/models/evaluation.py`) scores models on `test.csv`. A partial forecast refit (`--only random_forest,svr,xgboost`) refreshes downstream validation comparisons but does not replace the original test scores. Do not use test scores to select models or features.

## 🧪 Run Tests

```bash
python -m pytest -q
```

The soil-state tests (`tests/test_soil_state_*.py`, `tests/test_eda_phase5.py`, `tests/test_web_soil_state.py`) do not depend on the 24-hour model artifacts. They use temporary folders and tiny test models, including for notebook execution. The forecast tests load the saved pipelines and reports without repeating the one-time test evaluation.

## 👨‍💻 Authors

- Erbol Zhanyshov

---

*Smart Irrigation System — Machine Learning for Smarter Water Management.*