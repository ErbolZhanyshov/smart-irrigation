"""Akıllı Sulama Sistemi - FastAPI Web Uygulaması."""
from pathlib import Path
from typing import Dict, Optional
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.services.eda_service import (
    get_overview_data,
    get_phase1_data,
    get_phase2_data,
    get_phase3_data,
    get_phase4_data,
)
from app.services.ml_service import (
    get_catboost_dashboard_data,
    get_decision_tree_dashboard_data,
    get_linear_regression_dashboard_data,
    get_lstm_dashboard_data,
    get_manual_prediction_schema,
    get_ml_overview_data,
    get_random_forest_dashboard_data,
    get_seven_models_comparison_data,
    get_svr_dashboard_data,
    get_xgboost_dashboard_data,
    generate_random_scenario,
    predict_linear_regression,
    predict_simulator,
)
from src.services.weather_forecast import (
    DEFAULT_LATITUDE,
    DEFAULT_LONGITUDE,
    DEFAULT_TIMEZONE,
    WeatherForecastError,
    fetch_next_24h_forecast,
)

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(
    title="Akıllı Sulama Sistemi (Smart Irrigation System)",
    description="Veri Madenciliği ve Keşifsel Veri Analizi (EDA) Sunum Paneli",
    version="2.0.0",
)

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))


@app.get("/health")
def health_check():
    """Uygulama sağlık kontrolü."""
    return {"status": "healthy", "eda_ready": True}


@app.get("/", response_class=HTMLResponse)
def read_home(request: Request):
    """Ana sayfa (Proje Özeti ve Hızlı Geçiş)."""
    return templates.TemplateResponse(request=request, name="index.html", context={"initial_section": "home"})


@app.get("/eda", response_class=HTMLResponse)
def read_eda(request: Request, phase: str = Query("overview")):
    """EDA (Keşifsel Veri Analizi) sayfası."""
    valid_phases = {"overview", "phase1", "phase2", "phase3", "phase4"}
    if phase not in valid_phases:
        phase = "overview"
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"initial_section": "eda", "initial_phase": phase},
    )


@app.get("/api/eda/overview")
def api_eda_overview():
    """EDA Genel Bakış: veri seti bilgileri, sütun kataloğu ve veri kalitesi özeti."""
    return get_overview_data()


@app.get("/api/eda/phase1")
def api_eda_phase1():
    """EDA Phase 1: Betimsel İstatistiksel Analiz verileri."""
    return get_phase1_data()


@app.get("/api/eda/phase2")
def api_eda_phase2(zone: int = Query(1), feature: str = Query("soil_moisture")):
    """EDA Phase 2: Dağılım Analizi (seçili bölge ve özellik için)."""
    return get_phase2_data(zone=zone, feature=feature)


@app.get("/api/eda/phase3")
def api_eda_phase3(zone: int = Query(1), method: str = Query("pearson")):
    """EDA Phase 3: Korelasyon Analizi (seçili bölge ve yöntem için)."""
    return get_phase3_data(zone=zone, method=method)


@app.get("/api/eda/phase4")
def api_eda_phase4(zone: int = Query(4)):
    """EDA Phase 4: Zamansal Analiz (seçili bölge için)."""
    return get_phase4_data(zone=zone)


# ---------------- Machine Learning (Phase 6.1 Linear Regression) ----------------


class LinearRegressionPredictRequest(BaseModel):
    dataset: str = Field(..., description="One of zone_1, zone_2, zone_4, zone_5, combined_all_zones")
    ec_mode: str = Field(..., description="with_ec or without_ec")
    history_mode: str = Field("current_only", description="current_only or full_history")
    timestamp: str = Field(..., description="ISO date-time string (e.g. 2025-07-15T14:00)")
    zone_id: Optional[int] = Field(None, description="Required when dataset == combined_all_zones")
    inputs: Dict[str, Optional[float]] = Field(default_factory=dict)


class SimulatorPredictRequest(BaseModel):
    algorithm: str = Field("catboost", description="catboost, xgboost, random_forest, decision_tree, svr, or linear_regression")
    dataset: str = Field(..., description="One of zone_1, zone_2, zone_4, zone_5, combined_all_zones")
    ec_mode: str = Field("with_ec", description="with_ec")
    history_mode: str = Field("current_only", description="current_only or full_history")
    timestamp: str = Field(..., description="ISO date-time string (e.g. 2025-07-15T14:00)")
    zone_id: Optional[int] = Field(None, description="Required when dataset == combined_all_zones")
    inputs: Dict[str, Optional[float]] = Field(default_factory=dict)


@app.get("/ml", response_class=HTMLResponse)
def read_ml(request: Request, page: str = Query("overview")):
    """Machine Learning (Phase 6.1–6.6 & Phase 7 LSTM Karşılaştırma) sayfası."""
    valid_pages = {"overview", "linear-regression", "decision-tree", "random-forest", "svr", "xgboost", "catboost", "lstm", "comparison", "predict"}
    if page not in valid_pages:
        page = "overview"
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"initial_section": "ml", "initial_phase": page},
    )


@app.get("/api/ml/overview")
def api_ml_overview():
    """ML Overview: problem tanımı, veri seti özeti, metrikler ve iş akışı."""
    return get_ml_overview_data()


@app.get("/api/ml/linear-regression")
def api_ml_linear_regression(experiment: Optional[str] = Query(None)):
    """Linear Regression 10 deney sonucu, saçılım/zaman serisi verisi ve katsayılar."""
    return get_linear_regression_dashboard_data(experiment=experiment)


@app.get("/api/ml/decision-tree")
def api_ml_decision_tree(experiment: Optional[str] = Query(None)):
    """Decision Tree 10 deney sonucu, özellik önemi, hiperparametre optimizasyonu ve LR karşılaştırması."""
    return get_decision_tree_dashboard_data(experiment=experiment)


@app.get("/api/ml/random-forest")
def api_ml_random_forest(experiment: Optional[str] = Query(None)):
    """Random Forest 10 deney sonucu, özellik önemi, hiperparametre optimizasyonu ve 3 model karşılaştırması."""
    return get_random_forest_dashboard_data(experiment=experiment)


@app.get("/api/ml/svr")
def api_ml_svr(experiment: Optional[str] = Query(None)):
    """SVR 5 EC-dahil deney sonucu, artık analizi, hiperparametre araması ve 4 model karşılaştırması."""
    return get_svr_dashboard_data(experiment=experiment)


@app.get("/api/ml/xgboost")
def api_ml_xgboost(experiment: Optional[str] = Query(None)):
    """XGBoost 5 EC-dahil deney sonucu, özellik önemi, artık analizi ve 5 model karşılaştırması."""
    return get_xgboost_dashboard_data(experiment=experiment)


@app.get("/api/ml/catboost")
def api_ml_catboost(experiment: Optional[str] = Query(None)):
    """CatBoost 5 EC-dahil deney sonucu, özellik önemi, artık analizi ve 6 model karşılaştırması."""
    return get_catboost_dashboard_data(experiment=experiment)


@app.get("/api/ml/lstm")
def api_ml_lstm(experiment: Optional[str] = Query(None)):
    """LSTM 5 EC-dahil deney sonucu, kayıp eğrileri, dizi bilgisi ve artık analizi."""
    return get_lstm_dashboard_data(experiment=experiment)


@app.get("/api/ml/comparison")
def api_ml_comparison():
    """Yedi algoritmanın (LR, DT, RF, SVR, XGBoost, CatBoost, LSTM) özgün ve ortak-örnek karşılaştırması."""
    return get_seven_models_comparison_data()


@app.get("/api/ml/linear-regression/schema")
def api_ml_linear_regression_schema():
    """Manual Prediction formu için mevcut deneyler ve kesin giriş şeması."""
    return get_manual_prediction_schema()


@app.get("/api/ml/simulator/random-scenario")
def api_ml_simulator_random_scenario(exclude_regime: Optional[str] = Query(None)):
    """Akıllı Sulama Simülatörü için eğitim dağılımından tutarlı rastgele senaryo üretir."""
    return generate_random_scenario(exclude_regime=exclude_regime)


@app.post("/api/ml/linear-regression/predict")
def api_ml_linear_regression_predict(payload: LinearRegressionPredictRequest):
    """Kayıtlı Linear Regression pipeline ile 24 saat sonrası toprak nemi tahmini."""
    try:
        return predict_linear_regression(
            dataset=payload.dataset,
            ec_mode=payload.ec_mode,
            history_mode=payload.history_mode,
            timestamp_str=payload.timestamp,
            inputs=payload.inputs,
            zone_id=payload.zone_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError:
        raise HTTPException(status_code=500, detail="Model pipeline could not be loaded.")


@app.post("/api/ml/simulate")
def api_ml_simulate(payload: SimulatorPredictRequest):
    """Akıllı Sulama Simülatörü: 6 desteklenen modelden seçilenle gerçek çıkarım yapar."""
    try:
        return predict_simulator(
            algorithm=payload.algorithm,
            dataset=payload.dataset,
            ec_mode=payload.ec_mode,
            history_mode=payload.history_mode,
            timestamp_str=payload.timestamp,
            inputs=payload.inputs,
            zone_id=payload.zone_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except RuntimeError:
        raise HTTPException(status_code=500, detail="Model artifacts could not be loaded.")


@app.get("/api/weather/forecast")
def api_weather_forecast(
    latitude: float = Query(DEFAULT_LATITUDE, ge=-90.0, le=90.0, description="Tarım alanı enlemi (varsayılan: Arnesano, Lecce)"),
    longitude: float = Query(DEFAULT_LONGITUDE, ge=-180.0, le=180.0, description="Tarım alanı boylamı (varsayılan: Arnesano, Lecce)"),
    elevation_m: Optional[float] = Query(None, ge=-100.0, le=6000.0, description="İsteğe bağlı rakım (m)"),
    timezone: str = Query(DEFAULT_TIMEZONE, description="Zaman dilimi ('auto' veya IANA zaman dilimi)"),
    include_comparison: bool = Query(True, description="API ET0 ile yerel FAO-56 hesaplaması karşılaştırması"),
):
    """Open-Meteo API üzerinden sonraki 24 saatlik hava durumu ve ET0 tahminini getirir."""
    try:
        return fetch_next_24h_forecast(
            latitude=latitude,
            longitude=longitude,
            elevation_m=elevation_m,
            timezone_param=timezone,
            include_comparison=include_comparison,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except WeatherForecastError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))
