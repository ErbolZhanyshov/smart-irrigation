"""Machine Learning service for Phase 6.1 Linear Regression web integration.

Strict rules:
  - Uses ONLY existing saved Linear Regression artifacts under
    reports/phase_6/linear_regression/.
  - Never trains models, never touches test.csv, and never modifies datasets.
  - Restricts model selection to an explicit allowlist of experiment IDs.
  - Never exposes local file paths or internal tracebacks to API callers.
"""
from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from app.services.ml_labels import (
    DATASET_DISPLAY_LABELS,
    EC_MODE_LABELS,
    get_experiment_display_label,
    get_feature_display_label,
)

ROOT = Path(__file__).resolve().parents[2]
LR_ROOT = ROOT / "reports/phase_6/linear_regression"
EXP_ROOT = LR_ROOT / "experiments"
DT_ROOT = ROOT / "reports/phase_6/decision_tree"
DT_EXP_ROOT = DT_ROOT / "experiments"
RF_ROOT = ROOT / "reports/phase_6/random_forest"
RF_EXP_ROOT = RF_ROOT / "experiments"
SVR_ROOT = ROOT / "reports/phase_6/svr"
SVR_EXP_ROOT = SVR_ROOT / "experiments"
XGB_ROOT = ROOT / "reports/phase_6/xgboost"
XGB_EXP_ROOT = XGB_ROOT / "experiments"
CB_ROOT = ROOT / "reports/phase_6/catboost"
CB_EXP_ROOT = CB_ROOT / "experiments"
LSTM_ROOT = ROOT / "reports/phase_7/lstm"
LSTM_EXP_ROOT = LSTM_ROOT / "experiments"

ALLOWED_DATASETS = ("zone_1", "zone_2", "zone_4", "zone_5", "combined_all_zones")
ALLOWED_EC_MODES = ("with_ec", "without_ec")
ALLOWED_HISTORY_MODES = ("current_only", "full_history")
ACTIVE_ZONES = (1, 2, 4, 5)

DATASET_LABELS = DATASET_DISPLAY_LABELS


def _prepare_scatter_and_timeseries(pred_df: pd.DataFrame, is_combined: bool) -> Dict[str, Any]:
    """Prepare scatter and timestamp-aligned time-series arrays without shifting targets."""
    if len(pred_df) > 1500:
        idx = np.linspace(0, len(pred_df) - 1, 1500, dtype=int)
        scatter_df = pred_df.iloc[idx]
    else:
        scatter_df = pred_df

    if is_combined:
        ts_df = (
            pred_df.groupby("ts", as_index=False)[["y_true", "y_pred"]]
            .mean()
            .sort_values("ts")
            .reset_index(drop=True)
        )
    else:
        ts_df = pred_df.sort_values("ts").reset_index(drop=True)

    if len(ts_df) > 1500:
        idx = np.linspace(0, len(ts_df) - 1, 1500, dtype=int)
        ts_df = ts_df.iloc[idx].reset_index(drop=True)

    return {
        "scatter": {
            "y_true": [round(float(v), 4) for v in scatter_df["y_true"]],
            "y_pred": [round(float(v), 4) for v in scatter_df["y_pred"]],
        },
        "timeseries": {
            "ts": ts_df["ts"].astype(str).tolist(),
            "y_true": [round(float(v), 4) for v in ts_df["y_true"]],
            "y_pred": [round(float(v), 4) for v in ts_df["y_pred"]],
            "is_zone_mean": bool(is_combined),
        },
    }

# Field schema for manual entry: (name, group, label, unit, min_val, max_val, step, required_mode, tooltip)
# Deterministic time features and sm_diff_* are computed on the backend and NOT requested as raw inputs.
INSTANTANEOUS_SCHEMA: List[Dict[str, Any]] = [
    # Soil measurements
    {
        "name": "soil_moisture",
        "group": "soil",
        "label": "Current Soil Moisture",
        "unit": "%",
        "min": 0.0,
        "max": 100.0,
        "step": 0.1,
        "required": True,
        "tooltip": "Current volumetric soil moisture reading (0–100%).",
    },
    {
        "name": "soil_temperature_0-7cm",
        "group": "soil",
        "label": "Soil Temperature (0–7 cm)",
        "unit": "°C",
        "min": -10.0,
        "max": 60.0,
        "step": 0.1,
        "required": True,
        "tooltip": "Shallow soil temperature at 0–7 cm depth.",
    },
    {
        "name": "soil_temperature_7-18cm",
        "group": "soil",
        "label": "Soil Temperature (7–18 cm)",
        "unit": "°C",
        "min": -10.0,
        "max": 50.0,
        "step": 0.1,
        "required": True,
        "tooltip": "Deeper root-zone soil temperature at 7–18 cm depth.",
    },
    {
        "name": "ph",
        "group": "soil",
        "label": "Soil pH",
        "unit": "pH",
        "min": 1.0,
        "max": 9.0,
        "step": 0.1,
        "required": True,
        "tooltip": "Soil acidity/alkalinity (cleaned dataset range: 3.0–8.2).",
    },
    {
        "name": "ec",
        "group": "soil",
        "label": "Electrical Conductivity (EC)",
        "unit": "µS/cm",
        "min": 0.0,
        "max": 2000.0,
        "step": 1.0,
        "required": "with_ec_only",
        "tooltip": "Soil EC in µS/cm (required only when 'Model with EC' is selected).",
    },
    # Weather measurements
    {
        "name": "weather_temp",
        "group": "weather",
        "label": "Air Temperature",
        "unit": "°C",
        "min": -10.0,
        "max": 55.0,
        "step": 0.1,
        "required": True,
        "tooltip": "Ambient air temperature.",
    },
    {
        "name": "weather_humidity",
        "group": "weather",
        "label": "Relative Humidity",
        "unit": "%",
        "min": 0.0,
        "max": 100.0,
        "step": 0.5,
        "required": True,
        "tooltip": "Ambient relative air humidity (0–100%).",
    },
    {
        "name": "weather_rain",
        "group": "weather",
        "label": "Rainfall (10-min slot)",
        "unit": "mm",
        "min": 0.0,
        "max": 50.0,
        "step": 0.01,
        "required": True,
        "tooltip": "Precipitation recorded in the current 10-minute interval (0 if dry).",
    },
    {
        "name": "weather_pressure",
        "group": "weather",
        "label": "Atmospheric Pressure",
        "unit": "hPa",
        "min": 950.0,
        "max": 1060.0,
        "step": 0.1,
        "required": True,
        "tooltip": "Barometric pressure in hPa (typical range: 996–1030 hPa).",
    },
    {
        "name": "weather_wind_speed",
        "group": "weather",
        "label": "Wind Speed",
        "unit": "m/s",
        "min": 0.0,
        "max": 60.0,
        "step": 0.1,
        "required": True,
        "tooltip": "Ambient wind speed in m/s.",
    },
    {
        "name": "weather_radiation",
        "group": "weather",
        "label": "Solar Radiation",
        "unit": "W/m²",
        "min": 0.0,
        "max": 1400.0,
        "step": 1.0,
        "required": True,
        "tooltip": "Incoming solar irradiance (0 at night).",
    },
    # Irrigation
    {
        "name": "irrigation_duration_minutes",
        "group": "irrigation",
        "label": "Current Irrigation Duration",
        "unit": "min",
        "min": 0.0,
        "max": 10.0,
        "step": 1.0,
        "required": True,
        "tooltip": "Active irrigation minutes in the current 10-minute slot (0–10 min).",
    },
]

HISTORICAL_SCHEMA: List[Dict[str, Any]] = [
    {"name": "sm_lag_1h", "group": "history_sm", "label": "Soil Moisture 1h Ago", "unit": "%", "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "Soil moisture 1 hour prior; also used to compute sm_diff_1h."},
    {"name": "sm_lag_3h", "group": "history_sm", "label": "Soil Moisture 3h Ago", "unit": "%", "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "Soil moisture 3 hours prior; also used to compute sm_diff_3h."},
    {"name": "sm_lag_6h", "group": "history_sm", "label": "Soil Moisture 6h Ago", "unit": "%", "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "Soil moisture 6 hours prior; also used to compute sm_diff_6h."},
    {"name": "sm_lag_12h", "group": "history_sm", "label": "Soil Moisture 12h Ago", "unit": "%", "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "Soil moisture 12 hours prior; also used to compute sm_diff_12h."},
    {"name": "sm_lag_24h", "group": "history_sm", "label": "Soil Moisture 24h Ago", "unit": "%", "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "Soil moisture 24 hours prior; also used to compute sm_diff_24h."},
    {"name": "sm_roll_mean_3h", "group": "history_sm", "label": "Soil Moisture 3h Rolling Mean", "unit": "%", "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "Backward 3h average soil moisture."},
    {"name": "sm_roll_std_3h", "group": "history_sm", "label": "Soil Moisture 3h Rolling Std", "unit": "%", "min": 0.0, "max": 50.0, "step": 0.1, "tooltip": "Backward 3h standard deviation of soil moisture."},
    {"name": "sm_roll_mean_6h", "group": "history_sm", "label": "Soil Moisture 6h Rolling Mean", "unit": "%", "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "Backward 6h average soil moisture."},
    {"name": "sm_roll_std_6h", "group": "history_sm", "label": "Soil Moisture 6h Rolling Std", "unit": "%", "min": 0.0, "max": 50.0, "step": 0.1, "tooltip": "Backward 6h standard deviation of soil moisture."},
    {"name": "sm_roll_mean_24h", "group": "history_sm", "label": "Soil Moisture 24h Rolling Mean", "unit": "%", "min": 0.0, "max": 100.0, "step": 0.1, "tooltip": "Backward 24h average soil moisture."},
    {"name": "sm_roll_std_24h", "group": "history_sm", "label": "Soil Moisture 24h Rolling Std", "unit": "%", "min": 0.0, "max": 50.0, "step": 0.1, "tooltip": "Backward 24h standard deviation of soil moisture."},
    {"name": "irr_min_past_1h", "group": "history_irr", "label": "Irrigation Minutes (Past 1h)", "unit": "min", "min": 0.0, "max": 60.0, "step": 1.0, "tooltip": "Cumulative irrigation minutes in the past 1 hour."},
    {"name": "irr_min_past_4h", "group": "history_irr", "label": "Irrigation Minutes (Past 4h)", "unit": "min", "min": 0.0, "max": 240.0, "step": 1.0, "tooltip": "Cumulative irrigation minutes in the past 4 hours."},
    {"name": "irr_min_past_24h", "group": "history_irr", "label": "Irrigation Minutes (Past 24h)", "unit": "min", "min": 0.0, "max": 1440.0, "step": 1.0, "tooltip": "Cumulative irrigation minutes in the past 24 hours."},
    {"name": "hours_since_last_irrigation", "group": "history_irr", "label": "Hours Since Last Irrigation", "unit": "hours", "min": 0.0, "max": 2000.0, "step": 0.1, "tooltip": "Elapsed hours since last positive irrigation event."},
    {"name": "rain_sum_past_1h", "group": "history_weather", "label": "Rainfall Sum (Past 1h)", "unit": "mm", "min": 0.0, "max": 200.0, "step": 0.1, "tooltip": "Cumulative rainfall over the past 1 hour."},
    {"name": "rain_sum_past_6h", "group": "history_weather", "label": "Rainfall Sum (Past 6h)", "unit": "mm", "min": 0.0, "max": 300.0, "step": 0.1, "tooltip": "Cumulative rainfall over the past 6 hours."},
    {"name": "rain_sum_past_24h", "group": "history_weather", "label": "Rainfall Sum (Past 24h)", "unit": "mm", "min": 0.0, "max": 500.0, "step": 0.1, "tooltip": "Cumulative rainfall over the past 24 hours."},
    {"name": "temp_roll_mean_24h", "group": "history_weather", "label": "Air Temp 24h Mean", "unit": "°C", "min": -10.0, "max": 55.0, "step": 0.1, "tooltip": "Backward 24h mean air temperature."},
    {"name": "humidity_roll_mean_24h", "group": "history_weather", "label": "Humidity 24h Mean", "unit": "%", "min": 0.0, "max": 100.0, "step": 0.5, "tooltip": "Backward 24h mean relative humidity."},
    {"name": "radiation_roll_mean_24h", "group": "history_weather", "label": "Radiation 24h Mean", "unit": "W/m²", "min": 0.0, "max": 1000.0, "step": 1.0, "tooltip": "Backward 24h mean solar radiation."},
    {"name": "hours_since_last_rain", "group": "history_weather", "label": "Hours Since Last Rain", "unit": "hours", "min": 0.0, "max": 2000.0, "step": 0.1, "tooltip": "Elapsed hours since last positive rainfall event."},
]

_PIPELINE_CACHE: Dict[str, Any] = {}


def _validate_experiment_id(dataset: str, ec_mode: str) -> str:
    if dataset not in ALLOWED_DATASETS:
        raise ValueError("Invalid dataset selection.")
    if ec_mode not in ALLOWED_EC_MODES:
        raise ValueError("Invalid EC mode selection.")
    return f"{dataset}_{ec_mode}"


def _load_experiment_artifacts(exp_id: str) -> Dict[str, Any]:
    exp_dir = EXP_ROOT / exp_id
    pipeline_path = exp_dir / "pipeline.joblib"
    feat_path = exp_dir / "feature_names.json"
    metrics_path = exp_dir / "metrics.json"
    if not (pipeline_path.exists() and feat_path.exists() and metrics_path.exists()):
        raise FileNotFoundError(f"Saved model artifacts for '{exp_id}' are unavailable.")

    if exp_id not in _PIPELINE_CACHE:
        try:
            pipeline = joblib.load(pipeline_path)
            with open(feat_path) as f:
                feature_names = json.load(f)
            with open(metrics_path) as f:
                metrics = json.load(f)
        except Exception as exc:
            raise RuntimeError(f"Failed to load saved model '{exp_id}'.") from exc
        _PIPELINE_CACHE[exp_id] = {
            "pipeline": pipeline,
            "feature_names": feature_names,
            "metrics": metrics,
        }
    return _PIPELINE_CACHE[exp_id]


def get_available_experiments() -> List[Dict[str, Any]]:
    """Return metadata for all available saved Linear Regression experiments."""
    summary_path = LR_ROOT / "metrics_summary.csv"
    if not summary_path.exists():
        return []
    df = pd.read_csv(summary_path)
    out = []
    for _, row in df.iterrows():
        exp_id = str(row["experiment"])
        exists = (EXP_ROOT / exp_id / "pipeline.joblib").exists()
        if not exists:
            continue
        out.append({
            "experiment": exp_id,
            "experiment_label": get_experiment_display_label(str(row["dataset"]), str(row["ec_mode"])),
            "dataset": str(row["dataset"]),
            "dataset_label": DATASET_LABELS.get(str(row["dataset"]), str(row["dataset"])),
            "ec_mode": str(row["ec_mode"]),
            "ec_label": EC_MODE_LABELS.get(str(row["ec_mode"]), str(row["ec_mode"])),
            "target": str(row["target"]),
            "train_rows": int(row["train_rows"]),
            "val_rows": int(row["val_rows"]),
            "n_input_features": int(row["n_input_features"]),
            "n_transformed_features": int(row["n_transformed_features"]),
            "val_ec_missing_pct": None if pd.isna(row["val_ec_missing_pct"]) else float(row["val_ec_missing_pct"]),
            "train_mae": float(row["train_mae"]),
            "train_rmse": float(row["train_rmse"]),
            "train_r2": float(row["train_r2"]),
            "val_mae": float(row["val_mae"]),
            "val_rmse": float(row["val_rmse"]),
            "val_r2": float(row["val_r2"]),
            "intercept": float(row["intercept"]),
        })
    return out


def get_ml_overview_data() -> Dict[str, Any]:
    """Return structured overview information for the Machine Learning Overview page."""
    experiments = get_available_experiments()
    total_train_combined = next(
        (e["train_rows"] for e in experiments if e["experiment"] == "combined_all_zones_with_ec"),
        26742,
    )
    total_val_combined = next(
        (e["val_rows"] for e in experiments if e["experiment"] == "combined_all_zones_with_ec"),
        5167,
    )
    return {
        "project_objective": "Geçmiş toprak, hava durumu, sulama ve zamansal özellikleri kullanarak 24 saat sonraki hacimsel toprak nemini (%) tahmin etmek.",
        "prediction_target": {
            "primary": "target_sm_24h_point",
            "secondary_future": "target_sm_24h_mean",
            "horizon": "24 saat (±10 dakika zaman damgası eşleştirmesi)",
        },
        "regression_explanation": "Regresyon modelleri, gözlemlenen sensör, hava durumu ve sulama girdilerinden sürekli bir sayısal değeri (gelecekteki toprak nemi yüzdesini) tahmin eder.",
        "linear_regression_explanation": "Linear Regression (OLS), eğitim setinde hata kareler toplamını en aza indirerek standartlaştırılmış sayısal özelliklerin (ve birleşik modelde one-hot kodlanmış bölge göstergelerinin) doğrusal birleşimini öğrenir.",
        "decision_tree_explanation": "Decision Tree (DecisionTreeRegressor), veri uzayını doğrusal olmayan eşik kurallarıyla bölerek yaprak ortalamaları üzerinden tahmin üretir; ölçeklendirme (StandardScaler) gerektirmez ve hiperparametreleri yalnızca doğrulama seti üzerinde optimize edilir.",
        "random_forest_explanation": "Random Forest (RandomForestRegressor), bootstrap örnekleme ve rastgele özellik seçimiyle eğitilen çok sayıda karar ağacının ortalamasını alarak model varyansını düşüren bir topluluk (ensemble) yöntemidir.",
        "svr_explanation": "SVR (Support Vector Regression), StandardScaler ile ölçeklendirilmiş özellikler üzerinde ε-duyarsız kayıp fonksiyonu ve çekirdek (linear/rbf) kullanarak yüksek genelleme gücüne sahip bir regresyon düzlemi öğrenir.",
        "xgboost_explanation": "XGBoost (Extreme Gradient Boosting), önceki ağaçların artık hatalarını ardışık olarak düzelten ve L1/L2 yaprak düzenlileştirmesi içeren yüksek performanslı bir gradyan artırma algoritmasıdır.",
        "catboost_explanation": "CatBoost (Categorical Boosting), Sıralı Artırma (Ordered Boosting) ve simetrik ağaçlar kullanarak kategorik özellikleri (zone_id) ve eksik değerleri yerel olarak işleyen bir gradyan artırma algoritmasıdır.",
        "lstm_explanation": "LSTM (Long Short-Term Memory), zaman damgaları doğrulanmış ardışık sensör ve hava durumu pencereleri üzerinden uzun/kısa vadeli zamansal bağımlılıkları öğrenen bir derin öğrenme modelidir.",
        "active_zones": [
            {"zone": 1, "crop": "Aktif Bölge"},
            {"zone": 2, "crop": "Aktif Bölge"},
            {"zone": 4, "crop": "Aktif Bölge"},
            {"zone": 5, "crop": "Aktif Bölge"},
        ],
        "excluded_zone": {"zone": 3, "reason": "Yetersiz veri / sensör sorunları (1.118 satır; Faz 1'de arşivlendi)."},
        "split_info": {
            "strategy": "24 saatlik ambargo boşluklu kronolojik bölme (rastgele karıştırma yok).",
            "combined_train_rows": total_train_combined,
            "combined_val_rows": total_val_combined,
            "test_set_status": "Dokunulmadı — tüm model karşılaştırmaları tamamlanana kadar ayrı tutulmaktadır.",
        },
        "workflow": [
            {"step": 1, "name": "Eğitim (Train)", "description": "Ön işleme adımlarını (medyan imputer, OneHotEncoder ve LR için StandardScaler) ve modeli yalnızca train.csv üzerinde eğit."},
            {"step": 2, "name": "Doğrulama (Validation)", "description": "Eğitimden öğrenilen hattı 24 saatlik ambargo sonrasındaki val.csv verisine uygulayarak örnek dışı tahminler üret."},
            {"step": 3, "name": "Model Değerlendirme", "description": "test.csv'ye dokunmadan tüm 10 deneyde MAE, RMSE ve R² metriklerini karşılaştır."},
        ],
        "metrics_guide": [
            {"metric": "MAE", "full_name": "Ortalama Mutlak Hata", "description": "Toprak nemi yüzde puanı cinsinden ortalama mutlak hata; aykırı değerlere karşı daha dayanıklıdır."},
            {"metric": "RMSE", "full_name": "Kök Ortalama Kare Hata", "description": "Ortalama kare hatanın karekökü; büyük sapmaları MAE'den daha ağır cezalandırır."},
            {"metric": "R²", "full_name": "Determinasyon Katsayısı", "description": "Doğrulama ortalaması tahmincisine kıyasla açıklanan varyans oranı (negatif değerler, sabit ortalama tahmincisinden daha yüksek MSE anlamına gelir)."},
        ],
        "experiments_count": len(experiments),
    }


def get_linear_regression_dashboard_data(experiment: Optional[str] = None) -> Dict[str, Any]:
    """Return saved Linear Regression metrics, predictions, and coefficients for the dashboard."""
    experiments = get_available_experiments()
    valid_ids = {e["experiment"] for e in experiments}
    selected_id = experiment if experiment in valid_ids else "combined_all_zones_with_ec"
    if selected_id not in valid_ids and experiments:
        selected_id = experiments[0]["experiment"]

    exp_dir = EXP_ROOT / selected_id
    pred_df = pd.read_csv(exp_dir / "val_predictions.csv")
    coef_df = pd.read_csv(exp_dir / "coefficients.csv").head(20)
    charts_data = _prepare_scatter_and_timeseries(pred_df, is_combined=selected_id.startswith("combined_"))

    return {
        "experiments": experiments,
        "selected_experiment": selected_id,
        "selected_summary": next((e for e in experiments if e["experiment"] == selected_id), None),
        "scatter": charts_data["scatter"],
        "timeseries": charts_data["timeseries"],
        "coefficients": [
            {
                "feature_name": str(r["feature_name"]),
                "display_label": get_feature_display_label(str(r["feature_name"])),
                "coefficient": round(float(r["coefficient"]), 4),
                "abs_coefficient": round(float(r["abs_coefficient"]), 4),
            }
            for _, r in coef_df.iterrows()
        ],
    }


def get_manual_prediction_schema() -> Dict[str, Any]:
    """Return available experiments and exact input field schema for Manual Prediction."""
    experiments = get_available_experiments()
    return {
        "available_experiments": [
            {
                "experiment": e["experiment"],
                "dataset": e["dataset"],
                "dataset_label": e["dataset_label"],
                "ec_mode": e["ec_mode"],
                "n_input_features": e["n_input_features"],
                "val_mae": e["val_mae"],
                "val_rmse": e["val_rmse"],
                "val_r2": e["val_r2"],
            }
            for e in experiments
        ],
        "active_zones": list(ACTIVE_ZONES),
        "instantaneous_fields": INSTANTANEOUS_SCHEMA,
        "historical_fields": HISTORICAL_SCHEMA,
        "auto_computed_features": [
            "hour", "dayofweek", "month", "dayofyear",
            "hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos",
            "sm_diff_1h", "sm_diff_3h", "sm_diff_6h", "sm_diff_12h", "sm_diff_24h",
        ],
        "supported_algorithms": SIMULATOR_ALGORITHMS,
        "unsupported_algorithms": UNSUPPORTED_SIMULATOR_ALGORITHMS,
        "presets": SIMULATOR_PRESETS,
    }


SIMULATOR_ALGORITHMS: List[Dict[str, Any]] = [
    {"id": "catboost", "label": "CatBoost (Faz 6.6 — En Düşük Birleşik MAE)", "uses_saved_pipeline": False, "preprocessing_note": "Yerel kategorik (zone_id) ve yerel eksik değer (nan_mode='Min') işleme kullanır."},
    {"id": "xgboost", "label": "XGBoost (Faz 6.5 — En Yüksek Birleşik R²)", "uses_saved_pipeline": True, "preprocessing_note": "Eğitimde fit edilmiş SimpleImputer (medyan) ve OneHotEncoder hattını kullanır."},
    {"id": "random_forest", "label": "Random Forest (Faz 6.3)", "uses_saved_pipeline": True, "preprocessing_note": "Eğitimde fit edilmiş SimpleImputer (medyan) ve OneHotEncoder hattını kullanır."},
    {"id": "decision_tree", "label": "Decision Tree (Faz 6.2)", "uses_saved_pipeline": True, "preprocessing_note": "Eğitimde fit edilmiş SimpleImputer (medyan) ve OneHotEncoder hattını kullanır."},
    {"id": "svr", "label": "SVR (Faz 6.4)", "uses_saved_pipeline": True, "preprocessing_note": "Eğitimde fit edilmiş SimpleImputer (medyan), StandardScaler ve OneHotEncoder hattını kullanır."},
    {"id": "linear_regression", "label": "Linear Regression (Faz 6.1)", "uses_saved_pipeline": True, "preprocessing_note": "Eğitimde fit edilmiş SimpleImputer (medyan), StandardScaler ve OneHotEncoder hattını kullanır."},
]

UNSUPPORTED_SIMULATOR_ALGORITHMS: List[Dict[str, str]] = [
    {
        "id": "lstm",
        "label": "LSTM (Faz 7 — Derin Öğrenme)",
        "reason": "LSTM modeli tek bir anlık gözlem satırı yerine 12 veya 24 ardışık 10 dakikalık zaman serisi penceresi gerektirdiğinden tek-satırlı manuel simülasyonda desteklenmez.",
    }
]

SIMULATOR_PRESETS: Dict[str, Dict[str, Any]] = {
    "normal": {
        "id": "normal",
        "label": "Normal Koşullar",
        "description": "Eğitim veri seti medyanlarına yakın dengeli toprak nemi, ılımlı hava ve yağışsız gösterim senaryosu (gerçek sensör ölçümü değildir).",
        "timestamp": "2025-07-15T14:00",
        "inputs": {
            "soil_moisture": 55.0,
            "soil_temperature_0-7cm": 28.0,
            "soil_temperature_7-18cm": 28.5,
            "ph": 6.1,
            "ec": 230.0,
            "weather_temp": 26.0,
            "weather_humidity": 55.0,
            "weather_rain": 0.0,
            "weather_pressure": 1010.0,
            "weather_wind_speed": 11.5,
            "weather_radiation": 220.0,
            "irrigation_duration_minutes": 0.0,
        },
    },
    "dry": {
        "id": "dry",
        "label": "Kuraklık Senaryosu",
        "description": "Düşük toprak nemi, yüksek sıcaklık ve düşük bağıl nem içeren kurak dönem gösterim senaryosu (gerçek sensör ölçümü değildir).",
        "timestamp": "2025-08-05T14:30",
        "inputs": {
            "soil_moisture": 18.0,
            "soil_temperature_0-7cm": 36.0,
            "soil_temperature_7-18cm": 31.0,
            "ph": 6.4,
            "ec": 165.0,
            "weather_temp": 35.5,
            "weather_humidity": 28.0,
            "weather_rain": 0.0,
            "weather_pressure": 1007.0,
            "weather_wind_speed": 16.5,
            "weather_radiation": 620.0,
            "irrigation_duration_minutes": 0.0,
        },
    },
    "rainy": {
        "id": "rainy",
        "label": "Yağışlı Koşullar",
        "description": "Yüksek toprak nemi, yüksek bağıl nem ve aktif yağış içeren yağışlı dönem gösterim senaryosu (gerçek sensör ölçümü değildir).",
        "timestamp": "2025-06-20T16:00",
        "inputs": {
            "soil_moisture": 78.0,
            "soil_temperature_0-7cm": 22.5,
            "soil_temperature_7-18cm": 25.5,
            "ph": 5.9,
            "ec": 275.0,
            "weather_temp": 20.0,
            "weather_humidity": 86.0,
            "weather_rain": 2.4,
            "weather_pressure": 1005.5,
            "weather_wind_speed": 14.0,
            "weather_radiation": 45.0,
            "irrigation_duration_minutes": 0.0,
        },
    },
}


def _compute_deterministic_time_features(ts: pd.Timestamp) -> Dict[str, float]:
    hour = int(ts.hour)
    dayofweek = int(ts.dayofweek)
    month = int(ts.month)
    dayofyear = int(ts.dayofyear)
    hour_frac = ts.hour + ts.minute / 60.0
    return {
        "hour": hour,
        "dayofweek": dayofweek,
        "month": month,
        "dayofyear": dayofyear,
        "hour_sin": math.sin(2.0 * math.pi * hour_frac / 24.0),
        "hour_cos": math.cos(2.0 * math.pi * hour_frac / 24.0),
        "dow_sin": math.sin(2.0 * math.pi * dayofweek / 7.0),
        "dow_cos": math.cos(2.0 * math.pi * dayofweek / 7.0),
        "doy_sin": math.sin(2.0 * math.pi * dayofyear / 365.25),
        "doy_cos": math.cos(2.0 * math.pi * dayofyear / 365.25),
    }


def predict_linear_regression(
    dataset: str,
    ec_mode: str,
    history_mode: str,
    timestamp_str: str,
    inputs: Dict[str, Optional[float]],
    zone_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Validate inputs, build exact feature vector, and run saved Linear Regression pipeline."""
    exp_id = _validate_experiment_id(dataset, ec_mode)
    if history_mode not in ALLOWED_HISTORY_MODES:
        raise ValueError("Invalid history_mode. Must be 'current_only' or 'full_history'.")

    try:
        ts = pd.Timestamp(timestamp_str)
        if pd.isna(ts):
            raise ValueError("Invalid timestamp.")
    except Exception as exc:
        raise ValueError("Invalid timestamp format. Expected ISO date-time (e.g. 2025-07-15T14:00).") from exc

    artifacts = _load_experiment_artifacts(exp_id)
    pipeline = artifacts["pipeline"]
    expected_features: List[str] = list(artifacts["feature_names"]["input_features"])

    # Zone handling
    if dataset == "combined_all_zones":
        if zone_id not in ACTIVE_ZONES:
            raise ValueError("For combined_all_zones, zone_id must be one of 1, 2, 4, 5.")
        resolved_zone_id = int(zone_id)
    else:
        resolved_zone_id = int(dataset.split("_")[1])

    row: Dict[str, Any] = {}

    # 1. Validate instantaneous inputs against schema
    for spec in INSTANTANEOUS_SCHEMA:
        fname = spec["name"]
        if fname not in expected_features:
            continue
        raw_val = inputs.get(fname)
        if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)):
            raise ValueError(f"Missing required input: {spec['label']} ({fname}).")
        val = float(raw_val)
        if val < spec["min"] or val > spec["max"]:
            raise ValueError(
                f"{spec['label']} ({fname})={val} is outside valid range [{spec['min']}, {spec['max']}] {spec['unit']}."
            )
        row[fname] = val

    # 2. Deterministic time features from timestamp
    row.update(_compute_deterministic_time_features(ts))

    # 3. Historical lag/rolling features (never fabricated or zero-filled!)
    provided_hist = 0
    imputed_hist = 0
    for spec in HISTORICAL_SCHEMA:
        fname = spec["name"]
        if fname not in expected_features:
            continue
        if history_mode == "current_only":
            row[fname] = np.nan
            imputed_hist += 1
        else:
            raw_val = inputs.get(fname)
            if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)):
                row[fname] = np.nan
                imputed_hist += 1
            else:
                val = float(raw_val)
                if val < spec["min"] or val > spec["max"]:
                    raise ValueError(
                        f"{spec['label']} ({fname})={val} is outside valid range [{spec['min']}, {spec['max']}] {spec['unit']}."
                    )
                row[fname] = val
                provided_hist += 1

    # 4. Deterministic sm_diff_* from soil_moisture and sm_lag_*
    sm_now = row["soil_moisture"]
    for suffix in ("1h", "3h", "6h", "12h", "24h"):
        lag_val = row.get(f"sm_lag_{suffix}", np.nan)
        diff_col = f"sm_diff_{suffix}"
        if diff_col in expected_features:
            if lag_val is None or (isinstance(lag_val, float) and math.isnan(lag_val)):
                row[diff_col] = np.nan
            else:
                row[diff_col] = float(sm_now - lag_val)

    # 5. Add zone_id if expected by combined model
    if "zone_id" in expected_features:
        row["zone_id"] = resolved_zone_id

    # Verify exact feature alignment
    missing_cols = [c for c in expected_features if c not in row]
    if missing_cols:
        raise ValueError(f"Internal feature alignment error: missing {len(missing_cols)} expected feature(s).")

    X_df = pd.DataFrame([row], columns=expected_features)
    raw_pred = float(pipeline.predict(X_df)[0])
    out_of_range = bool(raw_pred < 0.0 or raw_pred > 100.0)
    bounded_pred = float(min(100.0, max(0.0, raw_pred)))

    target_ts = ts + pd.Timedelta("24h")
    warnings_list: List[str] = []
    if out_of_range:
        warnings_list.append(
            f"Raw model prediction ({raw_pred:.2f}%) falls outside the physically meaningful 0–100% range. "
            "Linear Regression is unbounded and can extrapolate beyond physical limits."
        )
    if imputed_hist > 0:
        warnings_list.append(
            f"{imputed_hist} historical lag/rolling feature(s) were not provided and were handled by the "
            "saved training-fitted median imputer (not fabricated or set to zero)."
        )

    return {
        "experiment": exp_id,
        "dataset": dataset,
        "dataset_label": DATASET_LABELS[dataset],
        "ec_mode": ec_mode,
        "history_mode": history_mode,
        "zone_id": resolved_zone_id,
        "prediction_timestamp": ts.strftime("%Y-%m-%d %H:%M"),
        "target_timestamp_24h": target_ts.strftime("%Y-%m-%d %H:%M"),
        "predicted_soil_moisture_raw": round(raw_pred, 2),
        "predicted_soil_moisture_bounded": round(bounded_pred, 2) if out_of_range else None,
        "out_of_physical_range": out_of_range,
        "provided_historical_count": provided_hist,
        "imputed_historical_count": imputed_hist,
        "explanation": "Bu tahmin, girdiğiniz değerler kullanılarak eğitilmiş Linear Regression modeli tarafından üretilmiştir.",
        "warnings": warnings_list,
    }


_SIMULATOR_MODEL_CACHE: Dict[str, Any] = {}
_ALGO_EXP_ROOTS: Dict[str, Path] = {
    "linear_regression": EXP_ROOT,
    "decision_tree": DT_EXP_ROOT,
    "random_forest": RF_EXP_ROOT,
    "svr": SVR_EXP_ROOT,
    "xgboost": XGB_EXP_ROOT,
    "catboost": CB_EXP_ROOT,
}


def _load_simulator_artifacts(algorithm: str, exp_id: str) -> Dict[str, Any]:
    if algorithm not in _ALGO_EXP_ROOTS:
        if algorithm == "lstm":
            raise ValueError(
                "LSTM modeli ardışık 12–24 zaman adımı gerektirdiğinden tek-satırlı simülasyonda kullanılamaz."
            )
        raise ValueError(f"Desteklenmeyen algoritma seçimi: {algorithm}")

    cache_key = f"{algorithm}::{exp_id}"
    if cache_key in _SIMULATOR_MODEL_CACHE:
        return _SIMULATOR_MODEL_CACHE[cache_key]

    exp_dir = _ALGO_EXP_ROOTS[algorithm] / exp_id
    feat_path = exp_dir / "feature_names.json"
    metrics_path = exp_dir / "metrics.json"
    if not (feat_path.exists() and metrics_path.exists()):
        raise FileNotFoundError(f"'{algorithm}' / '{exp_id}' için kayıtlı model dosyaları bulunamadı.")

    with open(feat_path) as f:
        feature_names = json.load(f)
    with open(metrics_path) as f:
        metrics = json.load(f)

    if algorithm == "catboost":
        model_path = exp_dir / "model.cbm"
        if not model_path.exists():
            raise FileNotFoundError(f"CatBoost modeli bulunamadı: '{exp_id}'.")
        model = CatBoostRegressor()
        model.load_model(str(model_path))
        bundle = {"model": model, "is_catboost": True, "feature_names": feature_names, "metrics": metrics}
    else:
        pipe_path = exp_dir / "pipeline.joblib"
        if not pipe_path.exists():
            raise FileNotFoundError(f"Pipeline bulunamadı: '{algorithm}' / '{exp_id}'.")
        pipeline = joblib.load(pipe_path)
        bundle = {"model": pipeline, "is_catboost": False, "feature_names": feature_names, "metrics": metrics}

    _SIMULATOR_MODEL_CACHE[cache_key] = bundle
    return bundle


def predict_simulator(
    algorithm: str,
    dataset: str,
    ec_mode: str,
    history_mode: str,
    timestamp_str: str,
    inputs: Dict[str, Optional[float]],
    zone_id: Optional[int] = None,
) -> Dict[str, Any]:
    """Run real inference with any of the 6 supported single-snapshot algorithms and measure duration."""
    if ec_mode != "with_ec":
        raise ValueError("Simülatör yalnızca EC-dahil (with_ec) modelleri desteklemektedir.")
    exp_id = _validate_experiment_id(dataset, ec_mode)
    if history_mode not in ALLOWED_HISTORY_MODES:
        raise ValueError("Geçersiz history_mode. 'current_only' veya 'full_history' olmalıdır.")

    try:
        ts = pd.Timestamp(timestamp_str)
        if pd.isna(ts):
            raise ValueError("Geçersiz zaman damgası.")
    except Exception as exc:
        raise ValueError("Geçersiz tarih/saat formatı. Örnek: 2025-07-15T14:00.") from exc

    artifacts = _load_simulator_artifacts(algorithm, exp_id)
    expected_features: List[str] = list(artifacts["feature_names"]["input_features"])
    algo_meta = next((a for a in SIMULATOR_ALGORITHMS if a["id"] == algorithm), None)

    if dataset == "combined_all_zones":
        if zone_id not in ACTIVE_ZONES:
            raise ValueError("Birleşik Model için zone_id 1, 2, 4 veya 5 olmalıdır.")
        resolved_zone_id = int(zone_id)
    else:
        resolved_zone_id = int(dataset.split("_")[1])

    row: Dict[str, Any] = {}
    provided_inst = 0
    for spec in INSTANTANEOUS_SCHEMA:
        fname = spec["name"]
        if fname not in expected_features:
            continue
        raw_val = inputs.get(fname)
        if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)):
            raise ValueError(f"Zorunlu girdi eksik: {spec['label']} ({fname}).")
        val = float(raw_val)
        if val < spec["min"] or val > spec["max"]:
            raise ValueError(
                f"{spec['label']} ({fname})={val} geçerli aralık [{spec['min']}, {spec['max']}] {spec['unit']} dışındadır."
            )
        row[fname] = val
        provided_inst += 1

    row.update(_compute_deterministic_time_features(ts))

    provided_hist = 0
    imputed_hist = 0
    for spec in HISTORICAL_SCHEMA:
        fname = spec["name"]
        if fname not in expected_features:
            continue
        if history_mode == "current_only":
            row[fname] = np.nan
            imputed_hist += 1
        else:
            raw_val = inputs.get(fname)
            if raw_val is None or (isinstance(raw_val, float) and math.isnan(raw_val)):
                row[fname] = np.nan
                imputed_hist += 1
            else:
                val = float(raw_val)
                if val < spec["min"] or val > spec["max"]:
                    raise ValueError(
                        f"{spec['label']} ({fname})={val} geçerli aralık [{spec['min']}, {spec['max']}] {spec['unit']} dışındadır."
                    )
                row[fname] = val
                provided_hist += 1

    sm_now = row["soil_moisture"]
    for suffix in ("1h", "3h", "6h", "12h", "24h"):
        lag_val = row.get(f"sm_lag_{suffix}", np.nan)
        diff_col = f"sm_diff_{suffix}"
        if diff_col in expected_features:
            if lag_val is None or (isinstance(lag_val, float) and math.isnan(lag_val)):
                row[diff_col] = np.nan
            else:
                row[diff_col] = float(sm_now - lag_val)

    if "zone_id" in expected_features:
        row["zone_id"] = str(resolved_zone_id) if artifacts["is_catboost"] else resolved_zone_id

    missing_cols = [c for c in expected_features if c not in row]
    if missing_cols:
        raise ValueError(f"Özellik hizalama hatası: {len(missing_cols)} beklenen özellik eksik.")

    X_df = pd.DataFrame([row], columns=expected_features)

    t0 = time.perf_counter()
    raw_pred = float(artifacts["model"].predict(X_df)[0])
    inference_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    out_of_range = bool(raw_pred < 0.0 or raw_pred > 100.0)
    bounded_pred = float(min(100.0, max(0.0, raw_pred)))
    change_raw = raw_pred - sm_now
    change_bounded = bounded_pred - sm_now

    target_ts = ts + pd.Timedelta("24h")
    warnings_list: List[str] = []
    if out_of_range:
        warnings_list.append(
            f"Ham model tahmini ({raw_pred:.2f}%) fiziksel %0–100 aralığının dışındadır; gösterim için %0–100 aralığına sınırlandırılmıştır ({bounded_pred:.2f}%)."
        )
    if imputed_hist > 0:
        warnings_list.append(
            f"Girilmeyen {imputed_hist} adet geçmiş gecikme/kayan pencere özelliği uydurma sıfırlarla doldurulmamış, kayıtlı modelin eğitim aşamasında öğrendiği işleme mekanizmasına (medyan imputer veya yerel NaN yönlendirmesi) bırakılmıştır."
        )

    return {
        "algorithm": algorithm,
        "algorithm_label": algo_meta["label"] if algo_meta else algorithm,
        "uses_saved_pipeline": bool(algo_meta["uses_saved_pipeline"]) if algo_meta else True,
        "preprocessing_note": algo_meta["preprocessing_note"] if algo_meta else "",
        "experiment": exp_id,
        "dataset": dataset,
        "dataset_label": DATASET_LABELS[dataset],
        "ec_mode": ec_mode,
        "history_mode": history_mode,
        "zone_id": resolved_zone_id,
        "prediction_timestamp": ts.strftime("%Y-%m-%d %H:%M"),
        "target_timestamp_24h": target_ts.strftime("%Y-%m-%d %H:%M"),
        "current_soil_moisture": round(sm_now, 2),
        "predicted_soil_moisture_raw": round(raw_pred, 2),
        "predicted_soil_moisture_bounded": round(bounded_pred, 2),
        "predicted_change_raw": round(change_raw, 2),
        "predicted_change_bounded": round(change_bounded, 2),
        "out_of_physical_range": out_of_range,
        "inference_ms": inference_ms,
        "provided_instantaneous_count": provided_inst,
        "provided_historical_count": provided_hist,
        "imputed_historical_count": imputed_hist,
        "n_input_features": len(expected_features),
        "explanation": f"Bu tahmin, kayıtlı {algo_meta['label'] if algo_meta else algorithm} modeli tarafından gerçek zamanlı çıkarımla üretilmiştir.",
        "warnings": warnings_list,
    }


_SCENARIO_POOL_CACHE: Dict[str, pd.DataFrame] = {}
_SCENARIO_COUNTER = 0
_REGIME_META: Dict[str, Dict[str, str]] = {
    "dry_hot": {
        "title": "Düşük Nemli ve Sıcak Hava Koşulları",
        "description": "Düşük toprak nemi (≤%30), yüksek hava sıcaklığı (≥28°C) ve kurak çevre koşulları.",
    },
    "rainy_wet": {
        "title": "Yağış Sonrası Yüksek Toprak Nemi",
        "description": "Aktif veya yakın tarihli yağış ile yüksek bağıl nem içeren yağışlı dönem koşulları.",
    },
    "irrigated": {
        "title": "Aktif Sulama Uygulaması Koşulları",
        "description": "Yakın zamanda sulama süresinin kaydedildiği ve toprak neminin desteklendiği koşullar.",
    },
    "moderate": {
        "title": "Orta Nemli Ilıman Koşullar",
        "description": "Dengeli toprak nemi (%30–%60) ve yağışsız ılıman çevre koşulları.",
    },
    "high_sm_humid": {
        "title": "Yüksek Nemli Çevresel Koşullar",
        "description": "Yüksek toprak nemi (>%60) ve nemli toprak profili içeren serin/dengeli koşullar.",
    },
}


def _load_scenario_pools() -> Dict[str, pd.DataFrame]:
    """Load coherent non-null template records from combined training data (never test.csv)."""
    if _SCENARIO_POOL_CACHE:
        return _SCENARIO_POOL_CACHE
    train_path = ROOT / "data/processed/modeling/regression/combined_all_zones/train.csv"
    cols = ["ts", "zone_id"] + [s["name"] for s in INSTANTANEOUS_SCHEMA]
    df = pd.read_csv(train_path, usecols=cols)
    clean = df.dropna().reset_index(drop=True)

    pools = {
        "dry_hot": clean[(clean["soil_moisture"] <= 30.0) & (clean["weather_temp"] >= 28.0)].reset_index(drop=True),
        "rainy_wet": clean[clean["weather_rain"] > 0.0].reset_index(drop=True),
        "irrigated": clean[clean["irrigation_duration_minutes"] > 0.0].reset_index(drop=True),
        "moderate": clean[(clean["soil_moisture"] > 30.0) & (clean["soil_moisture"] <= 60.0) & (clean["weather_rain"] == 0.0)].reset_index(drop=True),
        "high_sm_humid": clean[(clean["soil_moisture"] > 60.0) & (clean["weather_rain"] == 0.0)].reset_index(drop=True),
    }
    _SCENARIO_POOL_CACHE.update({k: v for k, v in pools.items() if len(v) > 0})
    return _SCENARIO_POOL_CACHE


def generate_random_scenario(exclude_regime: Optional[str] = None) -> Dict[str, Any]:
    """Sample a coherent, realistic simulated scenario from training distributions without consecutive repeats."""
    global _SCENARIO_COUNTER
    pools = _load_scenario_pools()
    regimes = [r for r in pools.keys() if r != exclude_regime] or list(pools.keys())
    chosen_regime = random.choice(regimes)
    pool = pools[chosen_regime]
    row = pool.iloc[random.randrange(len(pool))]

    _SCENARIO_COUNTER += 1
    schema_map = {s["name"]: s for s in INSTANTANEOUS_SCHEMA}
    inputs: Dict[str, float] = {}

    for fname, spec in schema_map.items():
        base_val = float(row[fname])
        if fname in ("weather_rain", "irrigation_duration_minutes"):
            if base_val > 0.0:
                jitter = random.uniform(-0.1, 0.1) * base_val
                val = base_val + jitter
                if fname == "irrigation_duration_minutes":
                    val = round(val)
            else:
                val = 0.0
        else:
            span = max(1.0, abs(base_val))
            val = base_val + random.uniform(-0.02, 0.02) * span
        val = max(float(spec["min"]), min(float(spec["max"]), val))
        decimals = 2 if spec["step"] < 0.1 else (1 if spec["step"] < 1.0 else 0)
        inputs[fname] = round(float(val), decimals)

    ts_raw = pd.Timestamp(row["ts"])
    ts_iso = ts_raw.strftime("%Y-%m-%dT%H:%M")
    zone_id = int(row["zone_id"])
    meta = _REGIME_META.get(chosen_regime, {"title": "Simüle Edilmiş Senaryo", "description": "Eğitim veri dağılımından örneklenmiş tutarlı koşullar."})

    return {
        "scenario_number": _SCENARIO_COUNTER,
        "regime": chosen_regime,
        "title": meta["title"],
        "description": meta["description"],
        "zone_id": zone_id,
        "dataset_label": f"Bölge {zone_id}",
        "timestamp": ts_iso,
        "is_simulated": True,
        "simulated_label": "Simüle Edilmiş Gösterim Verisi (Gerçek Canlı Sensör Ölçümü Değildir)",
        "inputs": inputs,
    }


def get_dt_available_experiments() -> List[Dict[str, Any]]:
    """Return metadata for all available saved Decision Tree experiments."""
    summary_path = DT_ROOT / "metrics_summary.csv"
    if not summary_path.exists():
        return []
    df = pd.read_csv(summary_path)
    out = []
    for _, row in df.iterrows():
        exp_id = str(row["experiment"])
        if not (DT_EXP_ROOT / exp_id / "metrics.json").exists():
            continue
        max_depth_val = row["best_max_depth"]
        best_depth = "None" if pd.isna(max_depth_val) or str(max_depth_val) == "None" else int(float(max_depth_val))
        out.append({
            "experiment": exp_id,
            "experiment_label": get_experiment_display_label(str(row["dataset"]), str(row["ec_mode"])),
            "dataset": str(row["dataset"]),
            "dataset_label": DATASET_LABELS.get(str(row["dataset"]), str(row["dataset"])),
            "ec_mode": str(row["ec_mode"]),
            "ec_label": EC_MODE_LABELS.get(str(row["ec_mode"]), str(row["ec_mode"])),
            "target": str(row["target"]),
            "train_rows": int(row["train_rows"]),
            "val_rows": int(row["val_rows"]),
            "n_input_features": int(row["n_input_features"]),
            "n_transformed_features": int(row["n_transformed_features"]),
            "val_ec_missing_pct": None if pd.isna(row["val_ec_missing_pct"]) else float(row["val_ec_missing_pct"]),
            "best_max_depth": best_depth,
            "best_min_samples_split": int(row["best_min_samples_split"]),
            "best_min_samples_leaf": int(row["best_min_samples_leaf"]),
            "actual_tree_depth": int(row["actual_tree_depth"]),
            "actual_n_leaves": int(row["actual_n_leaves"]),
            "train_mae": float(row["train_mae"]),
            "train_rmse": float(row["train_rmse"]),
            "train_r2": float(row["train_r2"]),
            "val_mae": float(row["val_mae"]),
            "val_rmse": float(row["val_rmse"]),
            "val_r2": float(row["val_r2"]),
        })
    return out


def get_decision_tree_dashboard_data(experiment: Optional[str] = None) -> Dict[str, Any]:
    """Return saved Decision Tree metrics, predictions, feature importance, tuning, and LR comparison."""
    experiments = get_dt_available_experiments()
    valid_ids = {e["experiment"] for e in experiments}
    selected_id = experiment if experiment in valid_ids else "combined_all_zones_with_ec"
    if selected_id not in valid_ids and experiments:
        selected_id = experiments[0]["experiment"]

    exp_dir = DT_EXP_ROOT / selected_id
    pred_df = pd.read_csv(exp_dir / "val_predictions.csv")
    imp_df = pd.read_csv(exp_dir / "feature_importance.csv").head(20)
    tun_df = pd.read_csv(exp_dir / "tuning_results.csv")
    comp_path = DT_ROOT / "linear_vs_decision_tree_comparison.csv"
    comp_df = pd.read_csv(comp_path) if comp_path.exists() else pd.DataFrame()
    charts_data = _prepare_scatter_and_timeseries(pred_df, is_combined=selected_id.startswith("combined_"))

    tun_df["depth_label"] = tun_df["max_depth"].apply(
        lambda v: "None" if pd.isna(v) or str(v) == "None" else str(int(float(v)))
    )
    depth_order = ["3", "5", "10", "15", "None"]
    depth_agg = (
        tun_df.groupby("depth_label")[["train_rmse", "val_rmse"]]
        .mean()
        .reindex([d for d in depth_order if d in tun_df["depth_label"].values])
    )

    return {
        "experiments": experiments,
        "selected_experiment": selected_id,
        "selected_summary": next((e for e in experiments if e["experiment"] == selected_id), None),
        "scatter": charts_data["scatter"],
        "timeseries": charts_data["timeseries"],
        "feature_importance": [
            {
                "feature_name": str(r["feature_name"]),
                "display_label": get_feature_display_label(str(r["feature_name"])),
                "importance": round(float(r["importance"]), 6),
                "importance_pct": round(float(r["importance"]) * 100.0, 2),
            }
            for _, r in imp_df.iterrows()
        ],
        "tuning_by_depth": {
            "depths": depth_agg.index.tolist(),
            "train_rmse": [round(float(v), 4) for v in depth_agg["train_rmse"]],
            "val_rmse": [round(float(v), 4) for v in depth_agg["val_rmse"]],
        },
        "tuning_results": [
            {
                "max_depth": "None" if pd.isna(r["max_depth"]) or str(r["max_depth"]) == "None" else int(float(r["max_depth"])),
                "min_samples_split": int(r["min_samples_split"]),
                "min_samples_leaf": int(r["min_samples_leaf"]),
                "train_mae": round(float(r["train_mae"]), 4),
                "train_rmse": round(float(r["train_rmse"]), 4),
                "train_r2": round(float(r["train_r2"]), 4),
                "val_mae": round(float(r["val_mae"]), 4),
                "val_rmse": round(float(r["val_rmse"]), 4),
                "val_r2": round(float(r["val_r2"]), 4),
            }
            for _, r in tun_df.iterrows()
        ],
        "lr_vs_dt_comparison": [
            {
                "experiment": str(r["experiment"]),
                "dataset": str(r["dataset"]),
                "ec_mode": str(r["ec_mode"]),
                "val_mae_lr": round(float(r["val_mae_lr"]), 4),
                "val_mae_dt": round(float(r["val_mae_dt"]), 4),
                "mae_delta_dt_minus_lr": round(float(r["mae_delta_dt_minus_lr"]), 4),
                "val_rmse_lr": round(float(r["val_rmse_lr"]), 4),
                "val_rmse_dt": round(float(r["val_rmse_dt"]), 4),
                "rmse_delta_dt_minus_lr": round(float(r["rmse_delta_dt_minus_lr"]), 4),
                "val_r2_lr": round(float(r["val_r2_lr"]), 4),
                "val_r2_dt": round(float(r["val_r2_dt"]), 4),
                "r2_delta_dt_minus_lr": round(float(r["r2_delta_dt_minus_lr"]), 4),
            }
            for _, r in comp_df.iterrows()
        ],
    }


def get_rf_available_experiments() -> List[Dict[str, Any]]:
    """Return metadata for all available saved Random Forest experiments."""
    summary_path = RF_ROOT / "metrics_summary.csv"
    if not summary_path.exists():
        return []
    df = pd.read_csv(summary_path)
    out = []
    for _, row in df.iterrows():
        exp_id = str(row["experiment"])
        if not (RF_EXP_ROOT / exp_id / "metrics.json").exists():
            continue
        max_depth_val = row["best_max_depth"]
        best_depth = "None" if pd.isna(max_depth_val) or str(max_depth_val) == "None" else int(float(max_depth_val))
        out.append({
            "experiment": exp_id,
            "experiment_label": get_experiment_display_label(str(row["dataset"]), str(row["ec_mode"])),
            "dataset": str(row["dataset"]),
            "dataset_label": DATASET_LABELS.get(str(row["dataset"]), str(row["dataset"])),
            "ec_mode": str(row["ec_mode"]),
            "ec_label": EC_MODE_LABELS.get(str(row["ec_mode"]), str(row["ec_mode"])),
            "target": str(row["target"]),
            "train_rows": int(row["train_rows"]),
            "val_rows": int(row["val_rows"]),
            "n_input_features": int(row["n_input_features"]),
            "n_transformed_features": int(row["n_transformed_features"]),
            "val_ec_missing_pct": None if pd.isna(row["val_ec_missing_pct"]) else float(row["val_ec_missing_pct"]),
            "best_n_estimators": int(row["best_n_estimators"]),
            "best_max_depth": best_depth,
            "best_min_samples_split": int(row["best_min_samples_split"]),
            "best_min_samples_leaf": int(row["best_min_samples_leaf"]),
            "best_max_features": str(row["best_max_features"]),
            "train_mae": float(row["train_mae"]),
            "train_rmse": float(row["train_rmse"]),
            "train_r2": float(row["train_r2"]),
            "val_mae": float(row["val_mae"]),
            "val_rmse": float(row["val_rmse"]),
            "val_r2": float(row["val_r2"]),
        })
    return out


def get_random_forest_dashboard_data(experiment: Optional[str] = None) -> Dict[str, Any]:
    """Return saved Random Forest metrics, predictions, feature importance, tuning, and 3-model comparison."""
    experiments = get_rf_available_experiments()
    valid_ids = {e["experiment"] for e in experiments}
    selected_id = experiment if experiment in valid_ids else "combined_all_zones_with_ec"
    if selected_id not in valid_ids and experiments:
        selected_id = experiments[0]["experiment"]

    exp_dir = RF_EXP_ROOT / selected_id
    pred_df = pd.read_csv(exp_dir / "val_predictions.csv")
    imp_df = pd.read_csv(exp_dir / "feature_importance.csv").head(20)
    tun_df = pd.read_csv(exp_dir / "tuning_results.csv")
    comp_path = RF_ROOT / "three_models_comparison.csv"
    comp_df = pd.read_csv(comp_path) if comp_path.exists() else pd.DataFrame()
    charts_data = _prepare_scatter_and_timeseries(pred_df, is_combined=selected_id.startswith("combined_"))

    tun_df["depth_label"] = tun_df["max_depth"].apply(
        lambda v: "None" if pd.isna(v) or str(v) == "None" else str(int(float(v)))
    )
    depth_order = ["5", "10", "None"]
    depth_agg = (
        tun_df.groupby("depth_label")[["train_rmse", "val_rmse"]]
        .mean()
        .reindex([d for d in depth_order if d in tun_df["depth_label"].values])
    )

    return {
        "experiments": experiments,
        "selected_experiment": selected_id,
        "selected_summary": next((e for e in experiments if e["experiment"] == selected_id), None),
        "scatter": charts_data["scatter"],
        "timeseries": charts_data["timeseries"],
        "feature_importance": [
            {
                "feature_name": str(r["feature_name"]),
                "display_label": get_feature_display_label(str(r["feature_name"])),
                "importance": round(float(r["importance"]), 6),
                "importance_pct": round(float(r["importance"]) * 100.0, 2),
            }
            for _, r in imp_df.iterrows()
        ],
        "tuning_by_depth": {
            "depths": depth_agg.index.tolist(),
            "train_rmse": [round(float(v), 4) for v in depth_agg["train_rmse"]],
            "val_rmse": [round(float(v), 4) for v in depth_agg["val_rmse"]],
        },
        "tuning_results": [
            {
                "n_estimators": int(r["n_estimators"]),
                "max_depth": "None" if pd.isna(r["max_depth"]) or str(r["max_depth"]) == "None" else int(float(r["max_depth"])),
                "min_samples_split": int(r["min_samples_split"]),
                "min_samples_leaf": int(r["min_samples_leaf"]),
                "max_features": str(r["max_features"]),
                "train_mae": round(float(r["train_mae"]), 4),
                "train_rmse": round(float(r["train_rmse"]), 4),
                "train_r2": round(float(r["train_r2"]), 4),
                "val_mae": round(float(r["val_mae"]), 4),
                "val_rmse": round(float(r["val_rmse"]), 4),
                "val_r2": round(float(r["val_r2"]), 4),
            }
            for _, r in tun_df.iterrows()
        ],
        "three_models_comparison": [
            {
                "experiment": str(r["experiment"]),
                "experiment_label": get_experiment_display_label(str(r["dataset"]), str(r["ec_mode"])),
                "dataset": str(r["dataset"]),
                "dataset_label": DATASET_LABELS.get(str(r["dataset"]), str(r["dataset"])),
                "ec_mode": str(r["ec_mode"]),
                "ec_label": EC_MODE_LABELS.get(str(r["ec_mode"]), str(r["ec_mode"])),
                "val_mae_lr": round(float(r["val_mae_lr"]), 4),
                "val_mae_dt": round(float(r["val_mae_dt"]), 4),
                "val_mae_rf": round(float(r["val_mae_rf"]), 4),
                "val_rmse_lr": round(float(r["val_rmse_lr"]), 4),
                "val_rmse_dt": round(float(r["val_rmse_dt"]), 4),
                "val_rmse_rf": round(float(r["val_rmse_rf"]), 4),
                "val_r2_lr": round(float(r["val_r2_lr"]), 4),
                "val_r2_dt": round(float(r["val_r2_dt"]), 4),
                "val_r2_rf": round(float(r["val_r2_rf"]), 4),
                "mae_delta_rf_minus_lr": round(float(r["mae_delta_rf_minus_lr"]), 4),
                "rmse_delta_rf_minus_lr": round(float(r["rmse_delta_rf_minus_lr"]), 4),
                "mae_delta_rf_minus_dt": round(float(r["mae_delta_rf_minus_dt"]), 4),
                "rmse_delta_rf_minus_dt": round(float(r["rmse_delta_rf_minus_dt"]), 4),
            }
            for _, r in comp_df.iterrows()
        ],
    }


def get_three_models_comparison_data() -> Dict[str, Any]:
    """Return full 3-algorithm comparison dataset for the dedicated comparison page."""
    comp_path = RF_ROOT / "three_models_comparison.csv"
    if not comp_path.exists():
        return {"experiments": [], "combined_with_ec": None, "combined_without_ec": None}
    comp_df = pd.read_csv(comp_path)
    rows = []
    for _, r in comp_df.iterrows():
        ds = str(r["dataset"])
        ec = str(r["ec_mode"])
        rows.append({
            "experiment": str(r["experiment"]),
            "experiment_label": get_experiment_display_label(ds, ec),
            "dataset": ds,
            "dataset_label": DATASET_LABELS.get(ds, ds),
            "ec_mode": ec,
            "ec_label": EC_MODE_LABELS.get(ec, ec),
            "train_rows": int(r["train_rows"]),
            "val_rows": int(r["val_rows"]),
            "val_mae_lr": round(float(r["val_mae_lr"]), 4),
            "val_mae_dt": round(float(r["val_mae_dt"]), 4),
            "val_mae_rf": round(float(r["val_mae_rf"]), 4),
            "val_rmse_lr": round(float(r["val_rmse_lr"]), 4),
            "val_rmse_dt": round(float(r["val_rmse_dt"]), 4),
            "val_rmse_rf": round(float(r["val_rmse_rf"]), 4),
            "val_r2_lr": round(float(r["val_r2_lr"]), 4),
            "val_r2_dt": round(float(r["val_r2_dt"]), 4),
            "val_r2_rf": round(float(r["val_r2_rf"]), 4),
        })
    return {
        "experiments": rows,
        "combined_with_ec": next((x for x in rows if x["experiment"] == "combined_all_zones_with_ec"), None),
        "combined_without_ec": next((x for x in rows if x["experiment"] == "combined_all_zones_without_ec"), None),
    }


def get_svr_available_experiments() -> List[Dict[str, Any]]:
    """Return metadata for the 5 EC-included SVR experiments."""
    summary_path = SVR_ROOT / "metrics_summary.csv"
    if not summary_path.exists():
        return []
    df = pd.read_csv(summary_path)
    out = []
    for _, row in df.iterrows():
        exp_id = str(row["experiment"])
        if str(row["ec_mode"]) != "with_ec":
            continue
        if not (SVR_EXP_ROOT / exp_id / "metrics.json").exists():
            continue
        out.append({
            "experiment": exp_id,
            "experiment_label": get_experiment_display_label(str(row["dataset"]), str(row["ec_mode"])),
            "dataset": str(row["dataset"]),
            "dataset_label": DATASET_LABELS.get(str(row["dataset"]), str(row["dataset"])),
            "ec_mode": str(row["ec_mode"]),
            "ec_label": EC_MODE_LABELS.get(str(row["ec_mode"]), str(row["ec_mode"])),
            "target": str(row["target"]),
            "train_rows": int(row["train_rows"]),
            "val_rows": int(row["val_rows"]),
            "n_input_features": int(row["n_input_features"]),
            "n_transformed_features": int(row["n_transformed_features"]),
            "val_ec_missing_pct": None if pd.isna(row["val_ec_missing_pct"]) else float(row["val_ec_missing_pct"]),
            "best_kernel": str(row["best_kernel"]),
            "best_C": float(row["best_C"]),
            "best_epsilon": float(row["best_epsilon"]),
            "best_gamma": str(row["best_gamma"]),
            "n_support_vectors": int(row["n_support_vectors"]),
            "support_vector_ratio_pct": float(row["support_vector_ratio_pct"]),
            "best_fit_seconds": float(row["best_fit_seconds"]),
            "tuning_total_seconds": float(row["tuning_total_seconds"]),
            "train_mae": float(row["train_mae"]),
            "train_mse": float(row["train_mse"]),
            "train_rmse": float(row["train_rmse"]),
            "train_r2": float(row["train_r2"]),
            "val_mae": float(row["val_mae"]),
            "val_mse": float(row["val_mse"]),
            "val_rmse": float(row["val_rmse"]),
            "val_r2": float(row["val_r2"]),
        })
    return out


def get_svr_dashboard_data(experiment: Optional[str] = None) -> Dict[str, Any]:
    """Return saved SVR metrics, predictions, residual analysis, tuning, and 4-model comparison."""
    experiments = get_svr_available_experiments()
    valid_ids = {e["experiment"] for e in experiments}
    selected_id = experiment if experiment in valid_ids else "combined_all_zones_with_ec"
    if selected_id not in valid_ids and experiments:
        selected_id = experiments[0]["experiment"]

    exp_dir = SVR_EXP_ROOT / selected_id
    pred_df = pd.read_csv(exp_dir / "val_predictions.csv")
    tun_df = pd.read_csv(exp_dir / "tuning_results.csv")
    comp_path = SVR_ROOT / "four_models_comparison.csv"
    comp_df = pd.read_csv(comp_path) if comp_path.exists() else pd.DataFrame()
    charts_data = _prepare_scatter_and_timeseries(pred_df, is_combined=selected_id.startswith("combined_"))

    # Residual analysis (scatter + histogram)
    res_vals = pred_df["residual"].to_numpy(dtype=np.float64)
    if len(pred_df) > 1500:
        idx = np.linspace(0, len(pred_df) - 1, 1500, dtype=int)
        res_sample = pred_df.iloc[idx]
    else:
        res_sample = pred_df
    hist_counts, hist_edges = np.histogram(res_vals, bins=24)
    hist_labels = [
        f"{(hist_edges[i] + hist_edges[i + 1]) / 2.0:.1f}"
        for i in range(len(hist_counts))
    ]

    # Linear SVR weights are only available when best_kernel == 'linear' and saved
    coef_path = exp_dir / "linear_coefficients.csv"
    if coef_path.exists():
        coef_df = pd.read_csv(coef_path).head(15)
        feature_analysis = {
            "available": True,
            "type": "linear_svr_weights",
            "items": [
                {
                    "feature_name": str(r["feature_name"]),
                    "display_label": get_feature_display_label(str(r["feature_name"])),
                    "coefficient": round(float(r["coefficient"]), 6),
                    "abs_coefficient": round(float(r["abs_coefficient"]), 6),
                }
                for _, r in coef_df.iterrows()
            ],
        }
    else:
        feature_analysis = {
            "available": False,
            "type": "none",
            "items": [],
        }

    return {
        "experiments": experiments,
        "selected_experiment": selected_id,
        "selected_summary": next((e for e in experiments if e["experiment"] == selected_id), None),
        "scatter": charts_data["scatter"],
        "timeseries": charts_data["timeseries"],
        "residuals": {
            "y_pred": [round(float(v), 4) for v in res_sample["y_pred"]],
            "residual": [round(float(v), 4) for v in res_sample["residual"]],
            "hist_labels": hist_labels,
            "hist_counts": [int(c) for c in hist_counts],
            "mean": round(float(np.mean(res_vals)), 4),
            "median": round(float(np.median(res_vals)), 4),
            "std": round(float(np.std(res_vals)), 4),
        },
        "feature_analysis": feature_analysis,
        "tuning_results": [
            {
                "kernel": str(r["kernel"]),
                "C": float(r["C"]),
                "epsilon": float(r["epsilon"]),
                "gamma": str(r["gamma"]),
                "n_support_vectors": int(r["n_support_vectors"]),
                "runtime_seconds": round(float(r["runtime_seconds"]), 3),
                "train_mae": round(float(r["train_mae"]), 4),
                "train_mse": round(float(r["train_mse"]), 4),
                "train_rmse": round(float(r["train_rmse"]), 4),
                "train_r2": round(float(r["train_r2"]), 4),
                "val_mae": round(float(r["val_mae"]), 4),
                "val_mse": round(float(r["val_mse"]), 4),
                "val_rmse": round(float(r["val_rmse"]), 4),
                "val_r2": round(float(r["val_r2"]), 4),
            }
            for _, r in tun_df.iterrows()
        ],
        "four_models_comparison": [
            {
                "experiment": str(r["experiment"]),
                "experiment_label": get_experiment_display_label(str(r["dataset"]), str(r["ec_mode"])),
                "dataset": str(r["dataset"]),
                "dataset_label": DATASET_LABELS.get(str(r["dataset"]), str(r["dataset"])),
                "ec_mode": str(r["ec_mode"]),
                "ec_label": EC_MODE_LABELS.get(str(r["ec_mode"]), str(r["ec_mode"])),
                "val_mae_lr": round(float(r["val_mae_lr"]), 4),
                "val_mae_dt": round(float(r["val_mae_dt"]), 4),
                "val_mae_rf": round(float(r["val_mae_rf"]), 4),
                "val_mae_svr": round(float(r["val_mae_svr"]), 4),
                "val_rmse_lr": round(float(r["val_rmse_lr"]), 4),
                "val_rmse_dt": round(float(r["val_rmse_dt"]), 4),
                "val_rmse_rf": round(float(r["val_rmse_rf"]), 4),
                "val_rmse_svr": round(float(r["val_rmse_svr"]), 4),
                "val_r2_lr": round(float(r["val_r2_lr"]), 4),
                "val_r2_dt": round(float(r["val_r2_dt"]), 4),
                "val_r2_rf": round(float(r["val_r2_rf"]), 4),
                "val_r2_svr": round(float(r["val_r2_svr"]), 4),
            }
            for _, r in comp_df.iterrows()
        ],
    }


def get_four_models_comparison_data() -> Dict[str, Any]:
    """Return full 4-algorithm comparison dataset (5 EC-included experiments)."""
    comp_path = SVR_ROOT / "four_models_comparison.csv"
    if not comp_path.exists():
        return {"experiments": [], "combined_with_ec": None}
    comp_df = pd.read_csv(comp_path)
    rows = []
    for _, r in comp_df.iterrows():
        ds = str(r["dataset"])
        ec = str(r["ec_mode"])
        rows.append({
            "experiment": str(r["experiment"]),
            "experiment_label": get_experiment_display_label(ds, ec),
            "dataset": ds,
            "dataset_label": DATASET_LABELS.get(ds, ds),
            "ec_mode": ec,
            "ec_label": EC_MODE_LABELS.get(ec, ec),
            "train_rows": int(r["train_rows"]),
            "val_rows": int(r["val_rows"]),
            "val_mae_lr": round(float(r["val_mae_lr"]), 4),
            "val_mae_dt": round(float(r["val_mae_dt"]), 4),
            "val_mae_rf": round(float(r["val_mae_rf"]), 4),
            "val_mae_svr": round(float(r["val_mae_svr"]), 4),
            "val_rmse_lr": round(float(r["val_rmse_lr"]), 4),
            "val_rmse_dt": round(float(r["val_rmse_dt"]), 4),
            "val_rmse_rf": round(float(r["val_rmse_rf"]), 4),
            "val_rmse_svr": round(float(r["val_rmse_svr"]), 4),
            "val_r2_lr": round(float(r["val_r2_lr"]), 4),
            "val_r2_dt": round(float(r["val_r2_dt"]), 4),
            "val_r2_rf": round(float(r["val_r2_rf"]), 4),
            "val_r2_svr": round(float(r["val_r2_svr"]), 4),
        })
    return {
        "experiments": rows,
        "combined_with_ec": next((x for x in rows if x["experiment"] == "combined_all_zones_with_ec"), None),
    }


def get_lstm_available_experiments() -> List[Dict[str, Any]]:
    """Return metadata for the 5 EC-included LSTM experiments."""
    summary_path = LSTM_ROOT / "metrics_summary.csv"
    if not summary_path.exists():
        return []
    df = pd.read_csv(summary_path)
    out = []
    for _, row in df.iterrows():
        exp_id = str(row["experiment"])
        if str(row["ec_mode"]) != "with_ec":
            continue
        if not (LSTM_EXP_ROOT / exp_id / "metrics.json").exists():
            continue
        out.append({
            "experiment": exp_id,
            "experiment_label": get_experiment_display_label(str(row["dataset"]), str(row["ec_mode"])),
            "dataset": str(row["dataset"]),
            "dataset_label": DATASET_LABELS.get(str(row["dataset"]), str(row["dataset"])),
            "ec_mode": str(row["ec_mode"]),
            "ec_label": EC_MODE_LABELS.get(str(row["ec_mode"]), str(row["ec_mode"])),
            "target": str(row["target"]),
            "train_rows": int(row["train_sequences"]),
            "val_rows": int(row["val_sequences"]),
            "train_rows_raw": int(row["train_rows_raw"]),
            "val_rows_raw": int(row["val_rows_raw"]),
            "train_sequences": int(row["train_sequences"]),
            "val_sequences": int(row["val_sequences"]),
            "train_rejected_gaps": int(row["train_rejected_gaps"]),
            "val_rejected_gaps": int(row["val_rejected_gaps"]),
            "n_input_features": int(row["n_input_features"]),
            "n_transformed_features": int(row["n_transformed_features"]),
            "best_lookback": int(row["best_lookback"]),
            "best_hidden_size": int(row["best_hidden_size"]),
            "best_learning_rate": float(row["best_learning_rate"]),
            "best_dropout": float(row["best_dropout"]),
            "best_batch_size": int(row["best_batch_size"]),
            "best_epoch": int(row["best_epoch"]),
            "epochs_completed": int(row["epochs_completed"]),
            "best_fit_seconds": float(row["best_fit_seconds"]),
            "best_predict_seconds": float(row["best_predict_seconds"]),
            "tuning_total_seconds": float(row["tuning_total_seconds"]),
            "train_mae": float(row["train_mae"]),
            "train_mse": float(row["train_mse"]),
            "train_rmse": float(row["train_rmse"]),
            "train_r2": float(row["train_r2"]),
            "val_mae": float(row["val_mae"]),
            "val_mse": float(row["val_mse"]),
            "val_rmse": float(row["val_rmse"]),
            "val_r2": float(row["val_r2"]),
        })
    return out


def get_lstm_dashboard_data(experiment: Optional[str] = None) -> Dict[str, Any]:
    """Return saved LSTM metrics, predictions, loss history, residuals, sequence info, and 7-model comparison."""
    experiments = get_lstm_available_experiments()
    valid_ids = {e["experiment"] for e in experiments}
    selected_id = experiment if experiment in valid_ids else "combined_all_zones_with_ec"
    if selected_id not in valid_ids and experiments:
        selected_id = experiments[0]["experiment"]

    exp_dir = LSTM_EXP_ROOT / selected_id
    pred_df = pd.read_csv(exp_dir / "val_predictions.csv")
    hist_df = pd.read_csv(exp_dir / "training_history.csv")
    tun_df = pd.read_csv(exp_dir / "tuning_results.csv")
    with open(exp_dir / "sequence_summary.json") as f:
        seq_summary = json.load(f)
    charts_data = _prepare_scatter_and_timeseries(pred_df, is_combined=selected_id.startswith("combined_"))

    res_vals = pred_df["residual"].to_numpy(dtype=np.float64)
    if len(pred_df) > 1500:
        idx = np.linspace(0, len(pred_df) - 1, 1500, dtype=int)
        res_sample = pred_df.iloc[idx]
    else:
        res_sample = pred_df
    hist_counts, hist_edges = np.histogram(res_vals, bins=24)
    hist_labels = [f"{(hist_edges[i] + hist_edges[i + 1]) / 2.0:.1f}" for i in range(len(hist_counts))]

    return {
        "experiments": experiments,
        "selected_experiment": selected_id,
        "selected_summary": next((e for e in experiments if e["experiment"] == selected_id), None),
        "sequence_summary": seq_summary,
        "scatter": charts_data["scatter"],
        "timeseries": charts_data["timeseries"],
        "training_history": {
            "epochs": [int(e) for e in hist_df["epoch"]],
            "train_loss": [round(float(v), 5) for v in hist_df["train_loss_scaled"]],
            "val_loss": [round(float(v), 5) for v in hist_df["val_loss_scaled"]],
            "val_mae": [round(float(v), 4) for v in hist_df["val_mae"]],
            "val_rmse": [round(float(v), 4) for v in hist_df["val_rmse"]],
        },
        "residuals": {
            "y_pred": [round(float(v), 4) for v in res_sample["y_pred"]],
            "residual": [round(float(v), 4) for v in res_sample["residual"]],
            "hist_labels": hist_labels,
            "hist_counts": [int(c) for c in hist_counts],
            "mean": round(float(np.mean(res_vals)), 4),
            "median": round(float(np.median(res_vals)), 4),
            "std": round(float(np.std(res_vals)), 4),
        },
        "tuning_results": [
            {
                "lookback": int(r["lookback"]),
                "hidden_size": int(r["hidden_size"]),
                "learning_rate": float(r["learning_rate"]),
                "best_epoch": int(r["best_epoch"]),
                "epochs_completed": int(r["epochs_completed"]),
                "fit_seconds": round(float(r["fit_seconds"]), 3),
                "val_mae": round(float(r["val_mae"]), 4),
                "val_mse": round(float(r["val_mse"]), 4),
                "val_rmse": round(float(r["val_rmse"]), 4),
                "val_r2": round(float(r["val_r2"]), 4),
            }
            for _, r in tun_df.iterrows()
        ],
    }


def _format_seven_model_rows(df: pd.DataFrame, is_common: bool) -> List[Dict[str, Any]]:
    rows = []
    for _, r in df.iterrows():
        ds = str(r["dataset"])
        ec = str(r["ec_mode"])
        item: Dict[str, Any] = {
            "experiment": str(r["experiment"]),
            "experiment_label": get_experiment_display_label(ds, ec),
            "dataset": ds,
            "dataset_label": DATASET_LABELS.get(ds, ds),
            "ec_mode": ec,
            "ec_label": EC_MODE_LABELS.get(ec, ec),
        }
        if is_common:
            item["original_val_rows"] = int(r["original_val_rows"])
            item["common_val_rows"] = int(r["common_val_rows"])
            item["excluded_val_rows"] = int(r["excluded_val_rows"])
        else:
            item["train_rows"] = int(r["train_rows"])
            item["val_rows"] = int(r["val_rows"])
            item["val_rows_lstm"] = int(r["val_rows_lstm"])
        for k in ["lr", "dt", "rf", "svr", "xgb", "cb", "lstm"]:
            item[f"val_mae_{k}"] = round(float(r[f"val_mae_{k}"]), 4)
            item[f"val_rmse_{k}"] = round(float(r[f"val_rmse_{k}"]), 4)
            item[f"val_r2_{k}"] = round(float(r[f"val_r2_{k}"]), 4)
        rows.append(item)
    return rows


def get_seven_models_comparison_data() -> Dict[str, Any]:
    """Return both original-sample and common-sample 7-algorithm comparisons."""
    orig_path = LSTM_ROOT / "seven_models_comparison.csv"
    comm_path = LSTM_ROOT / "seven_models_common_samples_comparison.csv"
    orig_rows = _format_seven_model_rows(pd.read_csv(orig_path), is_common=False) if orig_path.exists() else []
    comm_rows = _format_seven_model_rows(pd.read_csv(comm_path), is_common=True) if comm_path.exists() else []
    return {
        "experiments": orig_rows,
        "combined_with_ec": next((x for x in orig_rows if x["experiment"] == "combined_all_zones_with_ec"), None),
        "common_experiments": comm_rows,
        "common_combined_with_ec": next((x for x in comm_rows if x["experiment"] == "combined_all_zones_with_ec"), None),
    }


def get_catboost_available_experiments() -> List[Dict[str, Any]]:
    """Return metadata for the 5 EC-included CatBoost experiments."""
    summary_path = CB_ROOT / "metrics_summary.csv"
    if not summary_path.exists():
        return []
    df = pd.read_csv(summary_path)
    out = []
    for _, row in df.iterrows():
        exp_id = str(row["experiment"])
        if str(row["ec_mode"]) != "with_ec":
            continue
        if not (CB_EXP_ROOT / exp_id / "metrics.json").exists():
            continue
        out.append({
            "experiment": exp_id,
            "experiment_label": get_experiment_display_label(str(row["dataset"]), str(row["ec_mode"])),
            "dataset": str(row["dataset"]),
            "dataset_label": DATASET_LABELS.get(str(row["dataset"]), str(row["dataset"])),
            "ec_mode": str(row["ec_mode"]),
            "ec_label": EC_MODE_LABELS.get(str(row["ec_mode"]), str(row["ec_mode"])),
            "target": str(row["target"]),
            "train_rows": int(row["train_rows"]),
            "val_rows": int(row["val_rows"]),
            "n_input_features": int(row["n_input_features"]),
            "n_cat_features": int(row["n_cat_features"]),
            "val_ec_missing_pct": None if pd.isna(row["val_ec_missing_pct"]) else float(row["val_ec_missing_pct"]),
            "best_iterations": int(row["best_iterations"]),
            "best_depth": int(row["best_depth"]),
            "best_learning_rate": float(row["best_learning_rate"]),
            "best_l2_leaf_reg": float(row["best_l2_leaf_reg"]),
            "best_loss_function": str(row["best_loss_function"]),
            "best_fit_seconds": float(row["best_fit_seconds"]),
            "best_predict_seconds": float(row["best_predict_seconds"]),
            "tuning_total_seconds": float(row["tuning_total_seconds"]),
            "train_mae": float(row["train_mae"]),
            "train_mse": float(row["train_mse"]),
            "train_rmse": float(row["train_rmse"]),
            "train_r2": float(row["train_r2"]),
            "val_mae": float(row["val_mae"]),
            "val_mse": float(row["val_mse"]),
            "val_rmse": float(row["val_rmse"]),
            "val_r2": float(row["val_r2"]),
        })
    return out


def get_catboost_dashboard_data(experiment: Optional[str] = None) -> Dict[str, Any]:
    """Return saved CatBoost metrics, predictions, residuals, feature importance, tuning, and 6-model comparison."""
    experiments = get_catboost_available_experiments()
    valid_ids = {e["experiment"] for e in experiments}
    selected_id = experiment if experiment in valid_ids else "combined_all_zones_with_ec"
    if selected_id not in valid_ids and experiments:
        selected_id = experiments[0]["experiment"]

    exp_dir = CB_EXP_ROOT / selected_id
    pred_df = pd.read_csv(exp_dir / "val_predictions.csv")
    imp_df = pd.read_csv(exp_dir / "feature_importance.csv").head(15)
    tun_df = pd.read_csv(exp_dir / "tuning_results.csv")
    comp_path = CB_ROOT / "six_models_comparison.csv"
    comp_df = pd.read_csv(comp_path) if comp_path.exists() else pd.DataFrame()
    charts_data = _prepare_scatter_and_timeseries(pred_df, is_combined=selected_id.startswith("combined_"))

    res_vals = pred_df["residual"].to_numpy(dtype=np.float64)
    if len(pred_df) > 1500:
        idx = np.linspace(0, len(pred_df) - 1, 1500, dtype=int)
        res_sample = pred_df.iloc[idx]
    else:
        res_sample = pred_df
    hist_counts, hist_edges = np.histogram(res_vals, bins=24)
    hist_labels = [f"{(hist_edges[i] + hist_edges[i + 1]) / 2.0:.1f}" for i in range(len(hist_counts))]

    return {
        "experiments": experiments,
        "selected_experiment": selected_id,
        "selected_summary": next((e for e in experiments if e["experiment"] == selected_id), None),
        "scatter": charts_data["scatter"],
        "timeseries": charts_data["timeseries"],
        "residuals": {
            "y_pred": [round(float(v), 4) for v in res_sample["y_pred"]],
            "residual": [round(float(v), 4) for v in res_sample["residual"]],
            "hist_labels": hist_labels,
            "hist_counts": [int(c) for c in hist_counts],
            "mean": round(float(np.mean(res_vals)), 4),
            "median": round(float(np.median(res_vals)), 4),
            "std": round(float(np.std(res_vals)), 4),
        },
        "feature_importance": [
            {
                "feature_name": str(r["feature_name"]),
                "display_label": get_feature_display_label(str(r["feature_name"])),
                "importance": round(float(r["importance"]), 6),
                "importance_pct": round(float(r["importance"]) * 100.0, 2),
            }
            for _, r in imp_df.iterrows()
        ],
        "tuning_results": [
            {
                "iterations": int(r["iterations"]),
                "depth": int(r["depth"]),
                "learning_rate": float(r["learning_rate"]),
                "l2_leaf_reg": float(r["l2_leaf_reg"]),
                "loss_function": str(r["loss_function"]),
                "fit_seconds": round(float(r["fit_seconds"]), 4),
                "predict_seconds": round(float(r["predict_seconds"]), 5),
                "val_mae": round(float(r["val_mae"]), 4),
                "val_mse": round(float(r["val_mse"]), 4),
                "val_rmse": round(float(r["val_rmse"]), 4),
                "val_r2": round(float(r["val_r2"]), 4),
            }
            for _, r in tun_df.iterrows()
        ],
        "six_models_comparison": [
            {
                "experiment": str(r["experiment"]),
                "experiment_label": get_experiment_display_label(str(r["dataset"]), str(r["ec_mode"])),
                "dataset": str(r["dataset"]),
                "dataset_label": DATASET_LABELS.get(str(r["dataset"]), str(r["dataset"])),
                "ec_mode": str(r["ec_mode"]),
                "ec_label": EC_MODE_LABELS.get(str(r["ec_mode"]), str(r["ec_mode"])),
                "val_mae_lr": round(float(r["val_mae_lr"]), 4),
                "val_mae_dt": round(float(r["val_mae_dt"]), 4),
                "val_mae_rf": round(float(r["val_mae_rf"]), 4),
                "val_mae_svr": round(float(r["val_mae_svr"]), 4),
                "val_mae_xgb": round(float(r["val_mae_xgb"]), 4),
                "val_mae_cb": round(float(r["val_mae_cb"]), 4),
                "val_rmse_lr": round(float(r["val_rmse_lr"]), 4),
                "val_rmse_dt": round(float(r["val_rmse_dt"]), 4),
                "val_rmse_rf": round(float(r["val_rmse_rf"]), 4),
                "val_rmse_svr": round(float(r["val_rmse_svr"]), 4),
                "val_rmse_xgb": round(float(r["val_rmse_xgb"]), 4),
                "val_rmse_cb": round(float(r["val_rmse_cb"]), 4),
                "val_r2_lr": round(float(r["val_r2_lr"]), 4),
                "val_r2_dt": round(float(r["val_r2_dt"]), 4),
                "val_r2_rf": round(float(r["val_r2_rf"]), 4),
                "val_r2_svr": round(float(r["val_r2_svr"]), 4),
                "val_r2_xgb": round(float(r["val_r2_xgb"]), 4),
                "val_r2_cb": round(float(r["val_r2_cb"]), 4),
            }
            for _, r in comp_df.iterrows()
        ],
    }


def get_six_models_comparison_data() -> Dict[str, Any]:
    """Return full 6-algorithm comparison dataset (5 EC-included experiments)."""
    comp_path = CB_ROOT / "six_models_comparison.csv"
    if not comp_path.exists():
        return {"experiments": [], "combined_with_ec": None}
    comp_df = pd.read_csv(comp_path)
    rows = []
    for _, r in comp_df.iterrows():
        ds = str(r["dataset"])
        ec = str(r["ec_mode"])
        rows.append({
            "experiment": str(r["experiment"]),
            "experiment_label": get_experiment_display_label(ds, ec),
            "dataset": ds,
            "dataset_label": DATASET_LABELS.get(ds, ds),
            "ec_mode": ec,
            "ec_label": EC_MODE_LABELS.get(ec, ec),
            "train_rows": int(r["train_rows"]),
            "val_rows": int(r["val_rows"]),
            "val_mae_lr": round(float(r["val_mae_lr"]), 4),
            "val_mae_dt": round(float(r["val_mae_dt"]), 4),
            "val_mae_rf": round(float(r["val_mae_rf"]), 4),
            "val_mae_svr": round(float(r["val_mae_svr"]), 4),
            "val_mae_xgb": round(float(r["val_mae_xgb"]), 4),
            "val_mae_cb": round(float(r["val_mae_cb"]), 4),
            "val_rmse_lr": round(float(r["val_rmse_lr"]), 4),
            "val_rmse_dt": round(float(r["val_rmse_dt"]), 4),
            "val_rmse_rf": round(float(r["val_rmse_rf"]), 4),
            "val_rmse_svr": round(float(r["val_rmse_svr"]), 4),
            "val_rmse_xgb": round(float(r["val_rmse_xgb"]), 4),
            "val_rmse_cb": round(float(r["val_rmse_cb"]), 4),
            "val_r2_lr": round(float(r["val_r2_lr"]), 4),
            "val_r2_dt": round(float(r["val_r2_dt"]), 4),
            "val_r2_rf": round(float(r["val_r2_rf"]), 4),
            "val_r2_svr": round(float(r["val_r2_svr"]), 4),
            "val_r2_xgb": round(float(r["val_r2_xgb"]), 4),
            "val_r2_cb": round(float(r["val_r2_cb"]), 4),
        })
    return {
        "experiments": rows,
        "combined_with_ec": next((x for x in rows if x["experiment"] == "combined_all_zones_with_ec"), None),
    }


def get_lstm_available_experiments() -> List[Dict[str, Any]]:
    """Return metadata for the 5 EC-included LSTM experiments."""
    summary_path = LSTM_ROOT / "metrics_summary.csv"
    if not summary_path.exists():
        return []
    df = pd.read_csv(summary_path)
    out = []
    for _, row in df.iterrows():
        exp_id = str(row["experiment"])
        if str(row["ec_mode"]) != "with_ec":
            continue
        if not (LSTM_EXP_ROOT / exp_id / "metrics.json").exists():
            continue
        out.append({
            "experiment": exp_id,
            "experiment_label": get_experiment_display_label(str(row["dataset"]), str(row["ec_mode"])),
            "dataset": str(row["dataset"]),
            "dataset_label": DATASET_LABELS.get(str(row["dataset"]), str(row["dataset"])),
            "ec_mode": str(row["ec_mode"]),
            "ec_label": EC_MODE_LABELS.get(str(row["ec_mode"]), str(row["ec_mode"])),
            "target": str(row["target"]),
            "train_rows": int(row["train_sequences"]),
            "val_rows": int(row["val_sequences"]),
            "train_rows_raw": int(row["train_rows_raw"]),
            "val_rows_raw": int(row["val_rows_raw"]),
            "train_sequences": int(row["train_sequences"]),
            "val_sequences": int(row["val_sequences"]),
            "train_rejected_gaps": int(row["train_rejected_gaps"]),
            "val_rejected_gaps": int(row["val_rejected_gaps"]),
            "n_input_features": int(row["n_input_features"]),
            "n_transformed_features": int(row["n_transformed_features"]),
            "best_lookback": int(row["best_lookback"]),
            "best_hidden_size": int(row["best_hidden_size"]),
            "best_learning_rate": float(row["best_learning_rate"]),
            "best_dropout": float(row["best_dropout"]),
            "best_batch_size": int(row["best_batch_size"]),
            "best_epoch": int(row["best_epoch"]),
            "epochs_completed": int(row["epochs_completed"]),
            "best_fit_seconds": float(row["best_fit_seconds"]),
            "best_predict_seconds": float(row["best_predict_seconds"]),
            "tuning_total_seconds": float(row["tuning_total_seconds"]),
            "train_mae": float(row["train_mae"]),
            "train_mse": float(row["train_mse"]),
            "train_rmse": float(row["train_rmse"]),
            "train_r2": float(row["train_r2"]),
            "val_mae": float(row["val_mae"]),
            "val_mse": float(row["val_mse"]),
            "val_rmse": float(row["val_rmse"]),
            "val_r2": float(row["val_r2"]),
        })
    return out


def get_lstm_dashboard_data(experiment: Optional[str] = None) -> Dict[str, Any]:
    """Return saved LSTM metrics, predictions, loss history, residuals, sequence info, and 7-model comparison."""
    experiments = get_lstm_available_experiments()
    valid_ids = {e["experiment"] for e in experiments}
    selected_id = experiment if experiment in valid_ids else "combined_all_zones_with_ec"
    if selected_id not in valid_ids and experiments:
        selected_id = experiments[0]["experiment"]

    exp_dir = LSTM_EXP_ROOT / selected_id
    pred_df = pd.read_csv(exp_dir / "val_predictions.csv")
    hist_df = pd.read_csv(exp_dir / "training_history.csv")
    tun_df = pd.read_csv(exp_dir / "tuning_results.csv")
    with open(exp_dir / "sequence_summary.json") as f:
        seq_summary = json.load(f)
    charts_data = _prepare_scatter_and_timeseries(pred_df, is_combined=selected_id.startswith("combined_"))

    res_vals = pred_df["residual"].to_numpy(dtype=np.float64)
    if len(pred_df) > 1500:
        idx = np.linspace(0, len(pred_df) - 1, 1500, dtype=int)
        res_sample = pred_df.iloc[idx]
    else:
        res_sample = pred_df
    hist_counts, hist_edges = np.histogram(res_vals, bins=24)
    hist_labels = [f"{(hist_edges[i] + hist_edges[i + 1]) / 2.0:.1f}" for i in range(len(hist_counts))]

    return {
        "experiments": experiments,
        "selected_experiment": selected_id,
        "selected_summary": next((e for e in experiments if e["experiment"] == selected_id), None),
        "sequence_summary": seq_summary,
        "scatter": charts_data["scatter"],
        "timeseries": charts_data["timeseries"],
        "training_history": {
            "epochs": [int(e) for e in hist_df["epoch"]],
            "train_loss": [round(float(v), 5) for v in hist_df["train_loss_scaled"]],
            "val_loss": [round(float(v), 5) for v in hist_df["val_loss_scaled"]],
            "val_mae": [round(float(v), 4) for v in hist_df["val_mae"]],
            "val_rmse": [round(float(v), 4) for v in hist_df["val_rmse"]],
        },
        "residuals": {
            "y_pred": [round(float(v), 4) for v in res_sample["y_pred"]],
            "residual": [round(float(v), 4) for v in res_sample["residual"]],
            "hist_labels": hist_labels,
            "hist_counts": [int(c) for c in hist_counts],
            "mean": round(float(np.mean(res_vals)), 4),
            "median": round(float(np.median(res_vals)), 4),
            "std": round(float(np.std(res_vals)), 4),
        },
        "tuning_results": [
            {
                "lookback": int(r["lookback"]),
                "hidden_size": int(r["hidden_size"]),
                "learning_rate": float(r["learning_rate"]),
                "best_epoch": int(r["best_epoch"]),
                "epochs_completed": int(r["epochs_completed"]),
                "fit_seconds": round(float(r["fit_seconds"]), 3),
                "val_mae": round(float(r["val_mae"]), 4),
                "val_mse": round(float(r["val_mse"]), 4),
                "val_rmse": round(float(r["val_rmse"]), 4),
                "val_r2": round(float(r["val_r2"]), 4),
            }
            for _, r in tun_df.iterrows()
        ],
    }


def _format_seven_model_rows(df: pd.DataFrame, is_common: bool) -> List[Dict[str, Any]]:
    rows = []
    for _, r in df.iterrows():
        ds = str(r["dataset"])
        ec = str(r["ec_mode"])
        item: Dict[str, Any] = {
            "experiment": str(r["experiment"]),
            "experiment_label": get_experiment_display_label(ds, ec),
            "dataset": ds,
            "dataset_label": DATASET_LABELS.get(ds, ds),
            "ec_mode": ec,
            "ec_label": EC_MODE_LABELS.get(ec, ec),
        }
        if is_common:
            item["original_val_rows"] = int(r["original_val_rows"])
            item["common_val_rows"] = int(r["common_val_rows"])
            item["excluded_val_rows"] = int(r["excluded_val_rows"])
        else:
            item["train_rows"] = int(r["train_rows"])
            item["val_rows"] = int(r["val_rows"])
            item["val_rows_lstm"] = int(r["val_rows_lstm"])
        for k in ["lr", "dt", "rf", "svr", "xgb", "cb", "lstm"]:
            item[f"val_mae_{k}"] = round(float(r[f"val_mae_{k}"]), 4)
            item[f"val_rmse_{k}"] = round(float(r[f"val_rmse_{k}"]), 4)
            item[f"val_r2_{k}"] = round(float(r[f"val_r2_{k}"]), 4)
        rows.append(item)
    return rows


def get_seven_models_comparison_data() -> Dict[str, Any]:
    """Return both original-sample and common-sample 7-algorithm comparisons."""
    orig_path = LSTM_ROOT / "seven_models_comparison.csv"
    comm_path = LSTM_ROOT / "seven_models_common_samples_comparison.csv"
    orig_rows = _format_seven_model_rows(pd.read_csv(orig_path), is_common=False) if orig_path.exists() else []
    comm_rows = _format_seven_model_rows(pd.read_csv(comm_path), is_common=True) if comm_path.exists() else []
    return {
        "experiments": orig_rows,
        "combined_with_ec": next((x for x in orig_rows if x["experiment"] == "combined_all_zones_with_ec"), None),
        "common_experiments": comm_rows,
        "common_combined_with_ec": next((x for x in comm_rows if x["experiment"] == "combined_all_zones_with_ec"), None),
    }


def get_xgboost_available_experiments() -> List[Dict[str, Any]]:
    """Return metadata for the 5 EC-included XGBoost experiments."""
    summary_path = XGB_ROOT / "metrics_summary.csv"
    if not summary_path.exists():
        return []
    df = pd.read_csv(summary_path)
    out = []
    for _, row in df.iterrows():
        exp_id = str(row["experiment"])
        if str(row["ec_mode"]) != "with_ec":
            continue
        if not (XGB_EXP_ROOT / exp_id / "metrics.json").exists():
            continue
        out.append({
            "experiment": exp_id,
            "experiment_label": get_experiment_display_label(str(row["dataset"]), str(row["ec_mode"])),
            "dataset": str(row["dataset"]),
            "dataset_label": DATASET_LABELS.get(str(row["dataset"]), str(row["dataset"])),
            "ec_mode": str(row["ec_mode"]),
            "ec_label": EC_MODE_LABELS.get(str(row["ec_mode"]), str(row["ec_mode"])),
            "target": str(row["target"]),
            "train_rows": int(row["train_rows"]),
            "val_rows": int(row["val_rows"]),
            "n_input_features": int(row["n_input_features"]),
            "n_transformed_features": int(row["n_transformed_features"]),
            "val_ec_missing_pct": None if pd.isna(row["val_ec_missing_pct"]) else float(row["val_ec_missing_pct"]),
            "best_n_estimators": int(row["best_n_estimators"]),
            "best_max_depth": int(row["best_max_depth"]),
            "best_learning_rate": float(row["best_learning_rate"]),
            "best_subsample": float(row["best_subsample"]),
            "best_colsample_bytree": float(row["best_colsample_bytree"]),
            "best_min_child_weight": int(row["best_min_child_weight"]),
            "best_reg_alpha": float(row["best_reg_alpha"]),
            "best_reg_lambda": float(row["best_reg_lambda"]),
            "best_fit_seconds": float(row["best_fit_seconds"]),
            "best_predict_seconds": float(row["best_predict_seconds"]),
            "tuning_total_seconds": float(row["tuning_total_seconds"]),
            "train_mae": float(row["train_mae"]),
            "train_mse": float(row["train_mse"]),
            "train_rmse": float(row["train_rmse"]),
            "train_r2": float(row["train_r2"]),
            "val_mae": float(row["val_mae"]),
            "val_mse": float(row["val_mse"]),
            "val_rmse": float(row["val_rmse"]),
            "val_r2": float(row["val_r2"]),
        })
    return out


def get_xgboost_dashboard_data(experiment: Optional[str] = None) -> Dict[str, Any]:
    """Return saved XGBoost metrics, predictions, residuals, feature importance, tuning, and 5-model comparison."""
    experiments = get_xgboost_available_experiments()
    valid_ids = {e["experiment"] for e in experiments}
    selected_id = experiment if experiment in valid_ids else "combined_all_zones_with_ec"
    if selected_id not in valid_ids and experiments:
        selected_id = experiments[0]["experiment"]

    exp_dir = XGB_EXP_ROOT / selected_id
    pred_df = pd.read_csv(exp_dir / "val_predictions.csv")
    imp_df = pd.read_csv(exp_dir / "feature_importance.csv").head(15)
    tun_df = pd.read_csv(exp_dir / "tuning_results.csv")
    comp_path = XGB_ROOT / "five_models_comparison.csv"
    comp_df = pd.read_csv(comp_path) if comp_path.exists() else pd.DataFrame()
    charts_data = _prepare_scatter_and_timeseries(pred_df, is_combined=selected_id.startswith("combined_"))

    res_vals = pred_df["residual"].to_numpy(dtype=np.float64)
    if len(pred_df) > 1500:
        idx = np.linspace(0, len(pred_df) - 1, 1500, dtype=int)
        res_sample = pred_df.iloc[idx]
    else:
        res_sample = pred_df
    hist_counts, hist_edges = np.histogram(res_vals, bins=24)
    hist_labels = [f"{(hist_edges[i] + hist_edges[i + 1]) / 2.0:.1f}" for i in range(len(hist_counts))]

    return {
        "experiments": experiments,
        "selected_experiment": selected_id,
        "selected_summary": next((e for e in experiments if e["experiment"] == selected_id), None),
        "scatter": charts_data["scatter"],
        "timeseries": charts_data["timeseries"],
        "residuals": {
            "y_pred": [round(float(v), 4) for v in res_sample["y_pred"]],
            "residual": [round(float(v), 4) for v in res_sample["residual"]],
            "hist_labels": hist_labels,
            "hist_counts": [int(c) for c in hist_counts],
            "mean": round(float(np.mean(res_vals)), 4),
            "median": round(float(np.median(res_vals)), 4),
            "std": round(float(np.std(res_vals)), 4),
        },
        "feature_importance": [
            {
                "feature_name": str(r["feature_name"]),
                "display_label": get_feature_display_label(str(r["feature_name"])),
                "importance": round(float(r["importance"]), 6),
                "importance_pct": round(float(r["importance"]) * 100.0, 2),
            }
            for _, r in imp_df.iterrows()
        ],
        "tuning_results": [
            {
                "n_estimators": int(r["n_estimators"]),
                "max_depth": int(r["max_depth"]),
                "learning_rate": float(r["learning_rate"]),
                "subsample": float(r["subsample"]),
                "colsample_bytree": float(r["colsample_bytree"]),
                "min_child_weight": int(r["min_child_weight"]),
                "reg_alpha": float(r["reg_alpha"]),
                "reg_lambda": float(r["reg_lambda"]),
                "fit_seconds": round(float(r["fit_seconds"]), 4),
                "predict_seconds": round(float(r["predict_seconds"]), 5),
                "val_mae": round(float(r["val_mae"]), 4),
                "val_mse": round(float(r["val_mse"]), 4),
                "val_rmse": round(float(r["val_rmse"]), 4),
                "val_r2": round(float(r["val_r2"]), 4),
            }
            for _, r in tun_df.iterrows()
        ],
        "five_models_comparison": [
            {
                "experiment": str(r["experiment"]),
                "experiment_label": get_experiment_display_label(str(r["dataset"]), str(r["ec_mode"])),
                "dataset": str(r["dataset"]),
                "dataset_label": DATASET_LABELS.get(str(r["dataset"]), str(r["dataset"])),
                "ec_mode": str(r["ec_mode"]),
                "ec_label": EC_MODE_LABELS.get(str(r["ec_mode"]), str(r["ec_mode"])),
                "val_mae_lr": round(float(r["val_mae_lr"]), 4),
                "val_mae_dt": round(float(r["val_mae_dt"]), 4),
                "val_mae_rf": round(float(r["val_mae_rf"]), 4),
                "val_mae_svr": round(float(r["val_mae_svr"]), 4),
                "val_mae_xgb": round(float(r["val_mae_xgb"]), 4),
                "val_rmse_lr": round(float(r["val_rmse_lr"]), 4),
                "val_rmse_dt": round(float(r["val_rmse_dt"]), 4),
                "val_rmse_rf": round(float(r["val_rmse_rf"]), 4),
                "val_rmse_svr": round(float(r["val_rmse_svr"]), 4),
                "val_rmse_xgb": round(float(r["val_rmse_xgb"]), 4),
                "val_r2_lr": round(float(r["val_r2_lr"]), 4),
                "val_r2_dt": round(float(r["val_r2_dt"]), 4),
                "val_r2_rf": round(float(r["val_r2_rf"]), 4),
                "val_r2_svr": round(float(r["val_r2_svr"]), 4),
                "val_r2_xgb": round(float(r["val_r2_xgb"]), 4),
            }
            for _, r in comp_df.iterrows()
        ],
    }


def get_five_models_comparison_data() -> Dict[str, Any]:
    """Return full 5-algorithm comparison dataset (5 EC-included experiments)."""
    comp_path = XGB_ROOT / "five_models_comparison.csv"
    if not comp_path.exists():
        return {"experiments": [], "combined_with_ec": None}
    comp_df = pd.read_csv(comp_path)
    rows = []
    for _, r in comp_df.iterrows():
        ds = str(r["dataset"])
        ec = str(r["ec_mode"])
        rows.append({
            "experiment": str(r["experiment"]),
            "experiment_label": get_experiment_display_label(ds, ec),
            "dataset": ds,
            "dataset_label": DATASET_LABELS.get(ds, ds),
            "ec_mode": ec,
            "ec_label": EC_MODE_LABELS.get(ec, ec),
            "train_rows": int(r["train_rows"]),
            "val_rows": int(r["val_rows"]),
            "val_mae_lr": round(float(r["val_mae_lr"]), 4),
            "val_mae_dt": round(float(r["val_mae_dt"]), 4),
            "val_mae_rf": round(float(r["val_mae_rf"]), 4),
            "val_mae_svr": round(float(r["val_mae_svr"]), 4),
            "val_mae_xgb": round(float(r["val_mae_xgb"]), 4),
            "val_rmse_lr": round(float(r["val_rmse_lr"]), 4),
            "val_rmse_dt": round(float(r["val_rmse_dt"]), 4),
            "val_rmse_rf": round(float(r["val_rmse_rf"]), 4),
            "val_rmse_svr": round(float(r["val_rmse_svr"]), 4),
            "val_rmse_xgb": round(float(r["val_rmse_xgb"]), 4),
            "val_r2_lr": round(float(r["val_r2_lr"]), 4),
            "val_r2_dt": round(float(r["val_r2_dt"]), 4),
            "val_r2_rf": round(float(r["val_r2_rf"]), 4),
            "val_r2_svr": round(float(r["val_r2_svr"]), 4),
            "val_r2_xgb": round(float(r["val_r2_xgb"]), 4),
        })
    return {
        "experiments": rows,
        "combined_with_ec": next((x for x in rows if x["experiment"] == "combined_all_zones_with_ec"), None),
    }


def get_lstm_available_experiments() -> List[Dict[str, Any]]:
    """Return metadata for the 5 EC-included LSTM experiments."""
    summary_path = LSTM_ROOT / "metrics_summary.csv"
    if not summary_path.exists():
        return []
    df = pd.read_csv(summary_path)
    out = []
    for _, row in df.iterrows():
        exp_id = str(row["experiment"])
        if str(row["ec_mode"]) != "with_ec":
            continue
        if not (LSTM_EXP_ROOT / exp_id / "metrics.json").exists():
            continue
        out.append({
            "experiment": exp_id,
            "experiment_label": get_experiment_display_label(str(row["dataset"]), str(row["ec_mode"])),
            "dataset": str(row["dataset"]),
            "dataset_label": DATASET_LABELS.get(str(row["dataset"]), str(row["dataset"])),
            "ec_mode": str(row["ec_mode"]),
            "ec_label": EC_MODE_LABELS.get(str(row["ec_mode"]), str(row["ec_mode"])),
            "target": str(row["target"]),
            "train_rows": int(row["train_sequences"]),
            "val_rows": int(row["val_sequences"]),
            "train_rows_raw": int(row["train_rows_raw"]),
            "val_rows_raw": int(row["val_rows_raw"]),
            "train_sequences": int(row["train_sequences"]),
            "val_sequences": int(row["val_sequences"]),
            "train_rejected_gaps": int(row["train_rejected_gaps"]),
            "val_rejected_gaps": int(row["val_rejected_gaps"]),
            "n_input_features": int(row["n_input_features"]),
            "n_transformed_features": int(row["n_transformed_features"]),
            "best_lookback": int(row["best_lookback"]),
            "best_hidden_size": int(row["best_hidden_size"]),
            "best_learning_rate": float(row["best_learning_rate"]),
            "best_dropout": float(row["best_dropout"]),
            "best_batch_size": int(row["best_batch_size"]),
            "best_epoch": int(row["best_epoch"]),
            "epochs_completed": int(row["epochs_completed"]),
            "best_fit_seconds": float(row["best_fit_seconds"]),
            "best_predict_seconds": float(row["best_predict_seconds"]),
            "tuning_total_seconds": float(row["tuning_total_seconds"]),
            "train_mae": float(row["train_mae"]),
            "train_mse": float(row["train_mse"]),
            "train_rmse": float(row["train_rmse"]),
            "train_r2": float(row["train_r2"]),
            "val_mae": float(row["val_mae"]),
            "val_mse": float(row["val_mse"]),
            "val_rmse": float(row["val_rmse"]),
            "val_r2": float(row["val_r2"]),
        })
    return out


def get_lstm_dashboard_data(experiment: Optional[str] = None) -> Dict[str, Any]:
    """Return saved LSTM metrics, predictions, loss history, residuals, sequence info, and 7-model comparison."""
    experiments = get_lstm_available_experiments()
    valid_ids = {e["experiment"] for e in experiments}
    selected_id = experiment if experiment in valid_ids else "combined_all_zones_with_ec"
    if selected_id not in valid_ids and experiments:
        selected_id = experiments[0]["experiment"]

    exp_dir = LSTM_EXP_ROOT / selected_id
    pred_df = pd.read_csv(exp_dir / "val_predictions.csv")
    hist_df = pd.read_csv(exp_dir / "training_history.csv")
    tun_df = pd.read_csv(exp_dir / "tuning_results.csv")
    with open(exp_dir / "sequence_summary.json") as f:
        seq_summary = json.load(f)
    charts_data = _prepare_scatter_and_timeseries(pred_df, is_combined=selected_id.startswith("combined_"))

    res_vals = pred_df["residual"].to_numpy(dtype=np.float64)
    if len(pred_df) > 1500:
        idx = np.linspace(0, len(pred_df) - 1, 1500, dtype=int)
        res_sample = pred_df.iloc[idx]
    else:
        res_sample = pred_df
    hist_counts, hist_edges = np.histogram(res_vals, bins=24)
    hist_labels = [f"{(hist_edges[i] + hist_edges[i + 1]) / 2.0:.1f}" for i in range(len(hist_counts))]

    return {
        "experiments": experiments,
        "selected_experiment": selected_id,
        "selected_summary": next((e for e in experiments if e["experiment"] == selected_id), None),
        "sequence_summary": seq_summary,
        "scatter": charts_data["scatter"],
        "timeseries": charts_data["timeseries"],
        "training_history": {
            "epochs": [int(e) for e in hist_df["epoch"]],
            "train_loss": [round(float(v), 5) for v in hist_df["train_loss_scaled"]],
            "val_loss": [round(float(v), 5) for v in hist_df["val_loss_scaled"]],
            "val_mae": [round(float(v), 4) for v in hist_df["val_mae"]],
            "val_rmse": [round(float(v), 4) for v in hist_df["val_rmse"]],
        },
        "residuals": {
            "y_pred": [round(float(v), 4) for v in res_sample["y_pred"]],
            "residual": [round(float(v), 4) for v in res_sample["residual"]],
            "hist_labels": hist_labels,
            "hist_counts": [int(c) for c in hist_counts],
            "mean": round(float(np.mean(res_vals)), 4),
            "median": round(float(np.median(res_vals)), 4),
            "std": round(float(np.std(res_vals)), 4),
        },
        "tuning_results": [
            {
                "lookback": int(r["lookback"]),
                "hidden_size": int(r["hidden_size"]),
                "learning_rate": float(r["learning_rate"]),
                "best_epoch": int(r["best_epoch"]),
                "epochs_completed": int(r["epochs_completed"]),
                "fit_seconds": round(float(r["fit_seconds"]), 3),
                "val_mae": round(float(r["val_mae"]), 4),
                "val_mse": round(float(r["val_mse"]), 4),
                "val_rmse": round(float(r["val_rmse"]), 4),
                "val_r2": round(float(r["val_r2"]), 4),
            }
            for _, r in tun_df.iterrows()
        ],
    }


def _format_seven_model_rows(df: pd.DataFrame, is_common: bool) -> List[Dict[str, Any]]:
    rows = []
    for _, r in df.iterrows():
        ds = str(r["dataset"])
        ec = str(r["ec_mode"])
        item: Dict[str, Any] = {
            "experiment": str(r["experiment"]),
            "experiment_label": get_experiment_display_label(ds, ec),
            "dataset": ds,
            "dataset_label": DATASET_LABELS.get(ds, ds),
            "ec_mode": ec,
            "ec_label": EC_MODE_LABELS.get(ec, ec),
        }
        if is_common:
            item["original_val_rows"] = int(r["original_val_rows"])
            item["common_val_rows"] = int(r["common_val_rows"])
            item["excluded_val_rows"] = int(r["excluded_val_rows"])
        else:
            item["train_rows"] = int(r["train_rows"])
            item["val_rows"] = int(r["val_rows"])
            item["val_rows_lstm"] = int(r["val_rows_lstm"])
        for k in ["lr", "dt", "rf", "svr", "xgb", "cb", "lstm"]:
            item[f"val_mae_{k}"] = round(float(r[f"val_mae_{k}"]), 4)
            item[f"val_rmse_{k}"] = round(float(r[f"val_rmse_{k}"]), 4)
            item[f"val_r2_{k}"] = round(float(r[f"val_r2_{k}"]), 4)
        rows.append(item)
    return rows


def get_seven_models_comparison_data() -> Dict[str, Any]:
    """Return both original-sample and common-sample 7-algorithm comparisons."""
    orig_path = LSTM_ROOT / "seven_models_comparison.csv"
    comm_path = LSTM_ROOT / "seven_models_common_samples_comparison.csv"
    orig_rows = _format_seven_model_rows(pd.read_csv(orig_path), is_common=False) if orig_path.exists() else []
    comm_rows = _format_seven_model_rows(pd.read_csv(comm_path), is_common=True) if comm_path.exists() else []
    return {
        "experiments": orig_rows,
        "combined_with_ec": next((x for x in orig_rows if x["experiment"] == "combined_all_zones_with_ec"), None),
        "common_experiments": comm_rows,
        "common_combined_with_ec": next((x for x in comm_rows if x["experiment"] == "combined_all_zones_with_ec"), None),
    }


def get_catboost_available_experiments() -> List[Dict[str, Any]]:
    """Return metadata for the 5 EC-included CatBoost experiments."""
    summary_path = CB_ROOT / "metrics_summary.csv"
    if not summary_path.exists():
        return []
    df = pd.read_csv(summary_path)
    out = []
    for _, row in df.iterrows():
        exp_id = str(row["experiment"])
        if str(row["ec_mode"]) != "with_ec":
            continue
        if not (CB_EXP_ROOT / exp_id / "metrics.json").exists():
            continue
        out.append({
            "experiment": exp_id,
            "experiment_label": get_experiment_display_label(str(row["dataset"]), str(row["ec_mode"])),
            "dataset": str(row["dataset"]),
            "dataset_label": DATASET_LABELS.get(str(row["dataset"]), str(row["dataset"])),
            "ec_mode": str(row["ec_mode"]),
            "ec_label": EC_MODE_LABELS.get(str(row["ec_mode"]), str(row["ec_mode"])),
            "target": str(row["target"]),
            "train_rows": int(row["train_rows"]),
            "val_rows": int(row["val_rows"]),
            "n_input_features": int(row["n_input_features"]),
            "n_cat_features": int(row["n_cat_features"]),
            "val_ec_missing_pct": None if pd.isna(row["val_ec_missing_pct"]) else float(row["val_ec_missing_pct"]),
            "best_iterations": int(row["best_iterations"]),
            "best_depth": int(row["best_depth"]),
            "best_learning_rate": float(row["best_learning_rate"]),
            "best_l2_leaf_reg": float(row["best_l2_leaf_reg"]),
            "best_loss_function": str(row["best_loss_function"]),
            "best_fit_seconds": float(row["best_fit_seconds"]),
            "best_predict_seconds": float(row["best_predict_seconds"]),
            "tuning_total_seconds": float(row["tuning_total_seconds"]),
            "train_mae": float(row["train_mae"]),
            "train_mse": float(row["train_mse"]),
            "train_rmse": float(row["train_rmse"]),
            "train_r2": float(row["train_r2"]),
            "val_mae": float(row["val_mae"]),
            "val_mse": float(row["val_mse"]),
            "val_rmse": float(row["val_rmse"]),
            "val_r2": float(row["val_r2"]),
        })
    return out


def get_catboost_dashboard_data(experiment: Optional[str] = None) -> Dict[str, Any]:
    """Return saved CatBoost metrics, predictions, residuals, feature importance, tuning, and 6-model comparison."""
    experiments = get_catboost_available_experiments()
    valid_ids = {e["experiment"] for e in experiments}
    selected_id = experiment if experiment in valid_ids else "combined_all_zones_with_ec"
    if selected_id not in valid_ids and experiments:
        selected_id = experiments[0]["experiment"]

    exp_dir = CB_EXP_ROOT / selected_id
    pred_df = pd.read_csv(exp_dir / "val_predictions.csv")
    imp_df = pd.read_csv(exp_dir / "feature_importance.csv").head(15)
    tun_df = pd.read_csv(exp_dir / "tuning_results.csv")
    comp_path = CB_ROOT / "six_models_comparison.csv"
    comp_df = pd.read_csv(comp_path) if comp_path.exists() else pd.DataFrame()
    charts_data = _prepare_scatter_and_timeseries(pred_df, is_combined=selected_id.startswith("combined_"))

    res_vals = pred_df["residual"].to_numpy(dtype=np.float64)
    if len(pred_df) > 1500:
        idx = np.linspace(0, len(pred_df) - 1, 1500, dtype=int)
        res_sample = pred_df.iloc[idx]
    else:
        res_sample = pred_df
    hist_counts, hist_edges = np.histogram(res_vals, bins=24)
    hist_labels = [f"{(hist_edges[i] + hist_edges[i + 1]) / 2.0:.1f}" for i in range(len(hist_counts))]

    return {
        "experiments": experiments,
        "selected_experiment": selected_id,
        "selected_summary": next((e for e in experiments if e["experiment"] == selected_id), None),
        "scatter": charts_data["scatter"],
        "timeseries": charts_data["timeseries"],
        "residuals": {
            "y_pred": [round(float(v), 4) for v in res_sample["y_pred"]],
            "residual": [round(float(v), 4) for v in res_sample["residual"]],
            "hist_labels": hist_labels,
            "hist_counts": [int(c) for c in hist_counts],
            "mean": round(float(np.mean(res_vals)), 4),
            "median": round(float(np.median(res_vals)), 4),
            "std": round(float(np.std(res_vals)), 4),
        },
        "feature_importance": [
            {
                "feature_name": str(r["feature_name"]),
                "display_label": get_feature_display_label(str(r["feature_name"])),
                "importance": round(float(r["importance"]), 6),
                "importance_pct": round(float(r["importance"]) * 100.0, 2),
            }
            for _, r in imp_df.iterrows()
        ],
        "tuning_results": [
            {
                "iterations": int(r["iterations"]),
                "depth": int(r["depth"]),
                "learning_rate": float(r["learning_rate"]),
                "l2_leaf_reg": float(r["l2_leaf_reg"]),
                "loss_function": str(r["loss_function"]),
                "fit_seconds": round(float(r["fit_seconds"]), 4),
                "predict_seconds": round(float(r["predict_seconds"]), 5),
                "val_mae": round(float(r["val_mae"]), 4),
                "val_mse": round(float(r["val_mse"]), 4),
                "val_rmse": round(float(r["val_rmse"]), 4),
                "val_r2": round(float(r["val_r2"]), 4),
            }
            for _, r in tun_df.iterrows()
        ],
        "six_models_comparison": [
            {
                "experiment": str(r["experiment"]),
                "experiment_label": get_experiment_display_label(str(r["dataset"]), str(r["ec_mode"])),
                "dataset": str(r["dataset"]),
                "dataset_label": DATASET_LABELS.get(str(r["dataset"]), str(r["dataset"])),
                "ec_mode": str(r["ec_mode"]),
                "ec_label": EC_MODE_LABELS.get(str(r["ec_mode"]), str(r["ec_mode"])),
                "val_mae_lr": round(float(r["val_mae_lr"]), 4),
                "val_mae_dt": round(float(r["val_mae_dt"]), 4),
                "val_mae_rf": round(float(r["val_mae_rf"]), 4),
                "val_mae_svr": round(float(r["val_mae_svr"]), 4),
                "val_mae_xgb": round(float(r["val_mae_xgb"]), 4),
                "val_mae_cb": round(float(r["val_mae_cb"]), 4),
                "val_rmse_lr": round(float(r["val_rmse_lr"]), 4),
                "val_rmse_dt": round(float(r["val_rmse_dt"]), 4),
                "val_rmse_rf": round(float(r["val_rmse_rf"]), 4),
                "val_rmse_svr": round(float(r["val_rmse_svr"]), 4),
                "val_rmse_xgb": round(float(r["val_rmse_xgb"]), 4),
                "val_rmse_cb": round(float(r["val_rmse_cb"]), 4),
                "val_r2_lr": round(float(r["val_r2_lr"]), 4),
                "val_r2_dt": round(float(r["val_r2_dt"]), 4),
                "val_r2_rf": round(float(r["val_r2_rf"]), 4),
                "val_r2_svr": round(float(r["val_r2_svr"]), 4),
                "val_r2_xgb": round(float(r["val_r2_xgb"]), 4),
                "val_r2_cb": round(float(r["val_r2_cb"]), 4),
            }
            for _, r in comp_df.iterrows()
        ],
    }


def get_six_models_comparison_data() -> Dict[str, Any]:
    """Return full 6-algorithm comparison dataset (5 EC-included experiments)."""
    comp_path = CB_ROOT / "six_models_comparison.csv"
    if not comp_path.exists():
        return {"experiments": [], "combined_with_ec": None}
    comp_df = pd.read_csv(comp_path)
    rows = []
    for _, r in comp_df.iterrows():
        ds = str(r["dataset"])
        ec = str(r["ec_mode"])
        rows.append({
            "experiment": str(r["experiment"]),
            "experiment_label": get_experiment_display_label(ds, ec),
            "dataset": ds,
            "dataset_label": DATASET_LABELS.get(ds, ds),
            "ec_mode": ec,
            "ec_label": EC_MODE_LABELS.get(ec, ec),
            "train_rows": int(r["train_rows"]),
            "val_rows": int(r["val_rows"]),
            "val_mae_lr": round(float(r["val_mae_lr"]), 4),
            "val_mae_dt": round(float(r["val_mae_dt"]), 4),
            "val_mae_rf": round(float(r["val_mae_rf"]), 4),
            "val_mae_svr": round(float(r["val_mae_svr"]), 4),
            "val_mae_xgb": round(float(r["val_mae_xgb"]), 4),
            "val_mae_cb": round(float(r["val_mae_cb"]), 4),
            "val_rmse_lr": round(float(r["val_rmse_lr"]), 4),
            "val_rmse_dt": round(float(r["val_rmse_dt"]), 4),
            "val_rmse_rf": round(float(r["val_rmse_rf"]), 4),
            "val_rmse_svr": round(float(r["val_rmse_svr"]), 4),
            "val_rmse_xgb": round(float(r["val_rmse_xgb"]), 4),
            "val_rmse_cb": round(float(r["val_rmse_cb"]), 4),
            "val_r2_lr": round(float(r["val_r2_lr"]), 4),
            "val_r2_dt": round(float(r["val_r2_dt"]), 4),
            "val_r2_rf": round(float(r["val_r2_rf"]), 4),
            "val_r2_svr": round(float(r["val_r2_svr"]), 4),
            "val_r2_xgb": round(float(r["val_r2_xgb"]), 4),
            "val_r2_cb": round(float(r["val_r2_cb"]), 4),
        })
    return {
        "experiments": rows,
        "combined_with_ec": next((x for x in rows if x["experiment"] == "combined_all_zones_with_ec"), None),
    }


def get_lstm_available_experiments() -> List[Dict[str, Any]]:
    """Return metadata for the 5 EC-included LSTM experiments."""
    summary_path = LSTM_ROOT / "metrics_summary.csv"
    if not summary_path.exists():
        return []
    df = pd.read_csv(summary_path)
    out = []
    for _, row in df.iterrows():
        exp_id = str(row["experiment"])
        if str(row["ec_mode"]) != "with_ec":
            continue
        if not (LSTM_EXP_ROOT / exp_id / "metrics.json").exists():
            continue
        out.append({
            "experiment": exp_id,
            "experiment_label": get_experiment_display_label(str(row["dataset"]), str(row["ec_mode"])),
            "dataset": str(row["dataset"]),
            "dataset_label": DATASET_LABELS.get(str(row["dataset"]), str(row["dataset"])),
            "ec_mode": str(row["ec_mode"]),
            "ec_label": EC_MODE_LABELS.get(str(row["ec_mode"]), str(row["ec_mode"])),
            "target": str(row["target"]),
            "train_rows": int(row["train_sequences"]),
            "val_rows": int(row["val_sequences"]),
            "train_rows_raw": int(row["train_rows_raw"]),
            "val_rows_raw": int(row["val_rows_raw"]),
            "train_sequences": int(row["train_sequences"]),
            "val_sequences": int(row["val_sequences"]),
            "train_rejected_gaps": int(row["train_rejected_gaps"]),
            "val_rejected_gaps": int(row["val_rejected_gaps"]),
            "n_input_features": int(row["n_input_features"]),
            "n_transformed_features": int(row["n_transformed_features"]),
            "best_lookback": int(row["best_lookback"]),
            "best_hidden_size": int(row["best_hidden_size"]),
            "best_learning_rate": float(row["best_learning_rate"]),
            "best_dropout": float(row["best_dropout"]),
            "best_batch_size": int(row["best_batch_size"]),
            "best_epoch": int(row["best_epoch"]),
            "epochs_completed": int(row["epochs_completed"]),
            "best_fit_seconds": float(row["best_fit_seconds"]),
            "best_predict_seconds": float(row["best_predict_seconds"]),
            "tuning_total_seconds": float(row["tuning_total_seconds"]),
            "train_mae": float(row["train_mae"]),
            "train_mse": float(row["train_mse"]),
            "train_rmse": float(row["train_rmse"]),
            "train_r2": float(row["train_r2"]),
            "val_mae": float(row["val_mae"]),
            "val_mse": float(row["val_mse"]),
            "val_rmse": float(row["val_rmse"]),
            "val_r2": float(row["val_r2"]),
        })
    return out


def get_lstm_dashboard_data(experiment: Optional[str] = None) -> Dict[str, Any]:
    """Return saved LSTM metrics, predictions, loss history, residuals, sequence info, and 7-model comparison."""
    experiments = get_lstm_available_experiments()
    valid_ids = {e["experiment"] for e in experiments}
    selected_id = experiment if experiment in valid_ids else "combined_all_zones_with_ec"
    if selected_id not in valid_ids and experiments:
        selected_id = experiments[0]["experiment"]

    exp_dir = LSTM_EXP_ROOT / selected_id
    pred_df = pd.read_csv(exp_dir / "val_predictions.csv")
    hist_df = pd.read_csv(exp_dir / "training_history.csv")
    tun_df = pd.read_csv(exp_dir / "tuning_results.csv")
    with open(exp_dir / "sequence_summary.json") as f:
        seq_summary = json.load(f)
    charts_data = _prepare_scatter_and_timeseries(pred_df, is_combined=selected_id.startswith("combined_"))

    res_vals = pred_df["residual"].to_numpy(dtype=np.float64)
    if len(pred_df) > 1500:
        idx = np.linspace(0, len(pred_df) - 1, 1500, dtype=int)
        res_sample = pred_df.iloc[idx]
    else:
        res_sample = pred_df
    hist_counts, hist_edges = np.histogram(res_vals, bins=24)
    hist_labels = [f"{(hist_edges[i] + hist_edges[i + 1]) / 2.0:.1f}" for i in range(len(hist_counts))]

    return {
        "experiments": experiments,
        "selected_experiment": selected_id,
        "selected_summary": next((e for e in experiments if e["experiment"] == selected_id), None),
        "sequence_summary": seq_summary,
        "scatter": charts_data["scatter"],
        "timeseries": charts_data["timeseries"],
        "training_history": {
            "epochs": [int(e) for e in hist_df["epoch"]],
            "train_loss": [round(float(v), 5) for v in hist_df["train_loss_scaled"]],
            "val_loss": [round(float(v), 5) for v in hist_df["val_loss_scaled"]],
            "val_mae": [round(float(v), 4) for v in hist_df["val_mae"]],
            "val_rmse": [round(float(v), 4) for v in hist_df["val_rmse"]],
        },
        "residuals": {
            "y_pred": [round(float(v), 4) for v in res_sample["y_pred"]],
            "residual": [round(float(v), 4) for v in res_sample["residual"]],
            "hist_labels": hist_labels,
            "hist_counts": [int(c) for c in hist_counts],
            "mean": round(float(np.mean(res_vals)), 4),
            "median": round(float(np.median(res_vals)), 4),
            "std": round(float(np.std(res_vals)), 4),
        },
        "tuning_results": [
            {
                "lookback": int(r["lookback"]),
                "hidden_size": int(r["hidden_size"]),
                "learning_rate": float(r["learning_rate"]),
                "best_epoch": int(r["best_epoch"]),
                "epochs_completed": int(r["epochs_completed"]),
                "fit_seconds": round(float(r["fit_seconds"]), 3),
                "val_mae": round(float(r["val_mae"]), 4),
                "val_mse": round(float(r["val_mse"]), 4),
                "val_rmse": round(float(r["val_rmse"]), 4),
                "val_r2": round(float(r["val_r2"]), 4),
            }
            for _, r in tun_df.iterrows()
        ],
    }


def _format_seven_model_rows(df: pd.DataFrame, is_common: bool) -> List[Dict[str, Any]]:
    rows = []
    for _, r in df.iterrows():
        ds = str(r["dataset"])
        ec = str(r["ec_mode"])
        item: Dict[str, Any] = {
            "experiment": str(r["experiment"]),
            "experiment_label": get_experiment_display_label(ds, ec),
            "dataset": ds,
            "dataset_label": DATASET_LABELS.get(ds, ds),
            "ec_mode": ec,
            "ec_label": EC_MODE_LABELS.get(ec, ec),
        }
        if is_common:
            item["original_val_rows"] = int(r["original_val_rows"])
            item["common_val_rows"] = int(r["common_val_rows"])
            item["excluded_val_rows"] = int(r["excluded_val_rows"])
        else:
            item["train_rows"] = int(r["train_rows"])
            item["val_rows"] = int(r["val_rows"])
            item["val_rows_lstm"] = int(r["val_rows_lstm"])
        for k in ["lr", "dt", "rf", "svr", "xgb", "cb", "lstm"]:
            item[f"val_mae_{k}"] = round(float(r[f"val_mae_{k}"]), 4)
            item[f"val_rmse_{k}"] = round(float(r[f"val_rmse_{k}"]), 4)
            item[f"val_r2_{k}"] = round(float(r[f"val_r2_{k}"]), 4)
        rows.append(item)
    return rows


def get_seven_models_comparison_data() -> Dict[str, Any]:
    """Return both original-sample and common-sample 7-algorithm comparisons."""
    orig_path = LSTM_ROOT / "seven_models_comparison.csv"
    comm_path = LSTM_ROOT / "seven_models_common_samples_comparison.csv"
    orig_rows = _format_seven_model_rows(pd.read_csv(orig_path), is_common=False) if orig_path.exists() else []
    comm_rows = _format_seven_model_rows(pd.read_csv(comm_path), is_common=True) if comm_path.exists() else []
    return {
        "experiments": orig_rows,
        "combined_with_ec": next((x for x in orig_rows if x["experiment"] == "combined_all_zones_with_ec"), None),
        "common_experiments": comm_rows,
        "common_combined_with_ec": next((x for x in comm_rows if x["experiment"] == "combined_all_zones_with_ec"), None),
    }
