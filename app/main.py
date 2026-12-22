"""Akıllı Sulama Sistemi - FastAPI Web Uygulaması."""
from pathlib import Path
from typing import Dict, Optional
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.services import soil_state_service
from app.services.eda_phase5_service import get_phase5_data, get_phase5_figure_path
from app.services.eda_service import (
    get_overview_data,
    get_phase1_data,
    get_phase2_data,
    get_phase3_data,
    get_phase4_data,
)
from app.services.evaluation_service import get_evaluation_data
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
from src.irrigation.crop_water_requirement import (
    CropWaterRequirementError,
    get_crop_stage_kc,
    load_crop_coefficients,
)
from src.irrigation.irrigation_recommendation import (
    IrrigationRecommendationError,
    calculate_irrigation_recommendation,
)
from src.services.weather_forecast import (
    DEFAULT_LATITUDE,
    DEFAULT_LONGITUDE,
    DEFAULT_TIMEZONE,
    WeatherForecastError,
    fetch_next_24h_forecast,
)
from src.services.historical_analysis import (
    analyze_historical_period,
    get_available_dates,
    get_historical_day_weather,
    get_historical_zones,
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
    """Ana sayfa: Genel Bakış (Sunum Başlangıç Sayfası)."""
    return templates.TemplateResponse(request=request, name="index.html", context={"initial_section": "home"})


@app.get("/eda", response_class=HTMLResponse)
def read_eda(request: Request, phase: str = Query("overview")):
    """EDA (Keşifsel Veri Analizi) sayfası."""
    valid_phases = {"overview", "phase1", "phase2", "phase3", "phase4", "phase5"}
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


@app.get("/api/eda/phase5")
def api_eda_phase5():
    """EDA Aşama 5: Anlık Toprak Durumu modeli için tablolar, şekiller ve sonuçlar (çıktılar yoksa available=false)."""
    return get_phase5_data()


@app.get("/api/eda/phase5/figure/{name}")
def api_eda_phase5_figure(name: str):
    """Aşama 5 EDA şekillerinden birini (PNG) döndürür."""
    try:
        return FileResponse(get_phase5_figure_path(name), media_type="image/png")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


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


class IrrigationRecommendRequest(BaseModel):
    crop: str = Field(..., description="Crop key from crop_coefficients.json (e.g. tomato, zucchini)")
    growth_stage: str = Field(..., description="One of initial, mid, end")
    selected_kc: Optional[float] = Field(None, description="Explicit Kc selection when stage uses a range (e.g. tomato.end)")
    latitude: float = Field(DEFAULT_LATITUDE, ge=-90.0, le=90.0)
    longitude: float = Field(DEFAULT_LONGITUDE, ge=-180.0, le=180.0)
    elevation_m: Optional[float] = Field(None, ge=-100.0, le=6000.0)
    timezone: str = Field(DEFAULT_TIMEZONE)
    effective_precip_fraction: Optional[float] = Field(None, ge=0.0, le=1.0)
    irrigation_efficiency: Optional[float] = Field(None, gt=0.0, le=1.0)
    use_ml_prediction: bool = Field(False, description="True only when user explicitly chooses to include ML soil moisture prediction")
    predicted_soil_moisture_24h: Optional[float] = Field(None, ge=0.0, le=100.0)
    current_soil_moisture: Optional[float] = Field(None, ge=0.0, le=100.0)
    ml_prediction_timestamp: Optional[str] = None
    ml_algorithm_label: Optional[str] = None
    ml_zone_id: Optional[int] = None
    low_moisture_threshold: float = Field(30.0, ge=0.0, le=95.0)
    high_moisture_threshold: float = Field(70.0, ge=5.0, le=100.0)


class HistoricalAnalyzeRequest(BaseModel):
    zone: str = Field(..., description="One of zone_1, zone_2, zone_4, zone_5")
    start_date: str = Field(..., description="ISO date YYYY-MM-DD")
    end_date: str = Field(..., description="ISO date YYYY-MM-DD")
    crop: str = Field(..., description="Crop key from crop_coefficients.json")
    growth_stage: str = Field(..., description="initial, mid, or end")
    selected_kc: Optional[float] = Field(None, description="Explicit Kc selection for range stages")
    include_ml: bool = Field(True, description="Include leak-free historical 24h ML comparison")
    algorithm: str = Field("catboost", description="catboost, xgboost, random_forest, decision_tree, svr, or linear_regression")


@app.get("/ml", response_class=HTMLResponse)
def read_ml(request: Request, page: str = Query("overview")):
    """Machine Learning (Phase 6.1–6.6 & Phase 7 LSTM Karşılaştırma) sayfası."""
    valid_pages = {
        "overview", "linear-regression", "decision-tree", "random-forest", "svr", "xgboost", "catboost", "lstm", "comparison", "predict",
        "ss-overview", "ss-linear-regression", "ss-decision-tree", "ss-random-forest", "ss-svr", "ss-xgboost", "ss-catboost",
        "ss-comparison", "ss-predict",
    }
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


@app.get("/api/ml/evaluation")
def api_ml_evaluation():
    """Persistence taban çizgisi ve tek seferlik test kümesi değerlendirmesi (doğrulama ile yan yana)."""
    return get_evaluation_data()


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


# ---------------- Anlık Toprak Durumu Tahmini (Phase 8 soil-state modeli) ----------------


class SoilStateSimulateRequest(BaseModel):
    algorithm: str = Field("catboost", description="linear_regression, decision_tree, random_forest, svr, xgboost or catboost")
    experiment: str = Field(..., description="One of zone_1, zone_2, zone_4, zone_5, combined_all_zones")
    zone_id: Optional[int] = Field(None, description="Required when experiment == combined_all_zones")
    inputs: Dict[str, Optional[float]] = Field(default_factory=dict, description="Feature values; missing ones are imputed by the model")


def _soil_state_call(func, *args, **kwargs):
    """Runs a soil-state service function and maps its errors to HTTP status codes."""
    try:
        return func(*args, **kwargs)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/soil-state/overview")
def api_soil_state_overview():
    """Anlık Toprak Durumu modeli: tanım, protokol, veri bölmeleri, eğitilmiş model sayısı ve en iyi algoritmalar."""
    return _soil_state_call(soil_state_service.get_overview)


@app.get("/api/soil-state/algorithms/{algorithm}")
def api_soil_state_algorithm(algorithm: str):
    """Bir algoritmanın deney x hedef sonuçları (tam ve azaltılmış özellik kümesi)."""
    return _soil_state_call(soil_state_service.get_dashboard, algorithm)


@app.get("/api/soil-state/detail")
def api_soil_state_detail(algorithm: str = Query(...), experiment: str = Query(...), target: str = Query(...)):
    """Tek model ayrıntısı: seçilen/çıkarılan özellikler, önem, eleme eğrisi ve doğrulama tahminleri."""
    return _soil_state_call(soil_state_service.get_detail, algorithm, experiment, target)


@app.get("/api/soil-state/comparison")
def api_soil_state_comparison():
    """Altı algoritmanın hedef ve deney bazında karşılaştırması ile seçilen özelliklerin özeti."""
    return _soil_state_call(soil_state_service.get_comparison)


@app.get("/api/soil-state/simulator/schema")
def api_soil_state_simulator_schema(algorithm: str = Query(...), experiment: str = Query(...)):
    """Simülatör formu: yalnızca özellik seçiminden sonra gerekli kalan girdiler ve aralıkları."""
    return _soil_state_call(soil_state_service.get_simulator_schema, algorithm, experiment)


@app.get("/api/soil-state/simulator/scenario")
def api_soil_state_simulator_scenario(
    experiment: str = Query(...),
    zone: Optional[int] = Query(None),
    timestamp: Optional[str] = Query(None, description="Geçmiş bir an (ISO); yoksa rastgele senaryo"),
    seed: Optional[int] = Query(None),
):
    """Simülatörü doldurmak için gerçek bir geçmiş an (seçilen veya rastgele) ve gözlenen toprak durumu."""
    return _soil_state_call(soil_state_service.get_scenario, experiment, zone, timestamp, seed)


@app.post("/api/soil-state/simulate")
def api_soil_state_simulate(payload: SoilStateSimulateRequest):
    """Seçilen algoritmanın kayıtlı (azaltılmış özellikli) modelleriyle beş toprak durumu çıktısını tahmin eder."""
    return _soil_state_call(
        soil_state_service.simulate, payload.algorithm, payload.experiment, payload.inputs, payload.zone_id
    )


@app.get("/api/soil-state/historical")
def api_soil_state_historical(
    algorithm: str = Query(...), experiment: str = Query(...), zone: int = Query(...), date: str = Query(..., description="YYYY-MM-DD")
):
    """Seçilen bölge ve gün için tahmin edilen ve gözlenen toprak durumu (her satır eğitim/doğrulama/test etiketli)."""
    return _soil_state_call(soil_state_service.get_historical, algorithm, experiment, zone, date)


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


@app.get("/historical", response_class=HTMLResponse)
def read_historical(request: Request):
    """Akıllı Sulama Sistemi içindeki Geçmiş Veri Analizi bölümüne yönlendirir."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"initial_section": "irrigation", "initial_phase": "historical"},
    )


@app.get("/presentation", response_class=HTMLResponse)
def read_presentation(request: Request):
    """Birleşik web sitesi ana sayfasına (Genel Bakış) yönlendirir."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"initial_section": "home", "initial_phase": "overview"},
    )


@app.get("/dataset", response_class=HTMLResponse)
def read_dataset(request: Request):
    """Veri Seti ve Aktif Bölgeler sayfası."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"initial_section": "dataset", "initial_phase": "overview"},
    )


@app.get("/api/historical/zones")
def api_historical_zones():
    """Tarihsel analiz için desteklenen sulama bölgelerini ve tarih aralıklarını döndürür."""
    try:
        return {"zones": get_historical_zones()}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/historical/available-dates")
def api_historical_available_dates(zone: str = Query("zone_1")):
    """Seçili bölgedeki kullanılabilir tarihleri ve günlük ET0 uygunluğunu döndürür."""
    try:
        return get_available_dates(zone)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/api/historical/day-weather")
def api_historical_day_weather(zone: str = Query("zone_1"), date: str = Query("2025-07-24")):
    """Belirli bir gün için saatlik ortalama gerçek meteoroloji gözlemlerini döndürür."""
    try:
        return get_historical_day_weather(zone, date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/historical/analyze")
def api_historical_analyze(payload: HistoricalAnalyzeRequest):
    """Seçili bölge ve tarih aralığı için tarihsel ET0, ETc, yağış, nem ve ML analizi çalıştırır."""
    try:
        return analyze_historical_period(
            zone=payload.zone,
            start_date=payload.start_date,
            end_date=payload.end_date,
            crop=payload.crop,
            growth_stage=payload.growth_stage,
            selected_kc=payload.selected_kc,
            include_ml=payload.include_ml,
            algorithm=payload.algorithm,
            predictor=predict_simulator,
        )
    except (CropWaterRequirementError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.get("/irrigation", response_class=HTMLResponse)
def read_irrigation(request: Request):
    """Sulama Önerisi ve Su Dengesi sayfası."""
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"initial_section": "irrigation", "initial_phase": "overview"},
    )


@app.get("/api/irrigation/crops")
def api_irrigation_crops():
    """data/reference/crop_coefficients.json üzerinden ürün ve Kc referans kataloğunu döndürür."""
    data = load_crop_coefficients()
    crops_out = []
    for key, entry in data.get("crops", {}).items():
        kc_map = entry.get("kc")
        supported = kc_map is not None and entry.get("status") != "unavailable"
        stages = {}
        if supported and isinstance(kc_map, dict):
            for st_key, st_val in kc_map.items():
                stages[st_key] = {
                    "growth_stage": st_val.get("growth_stage", st_key),
                    "growth_stage_tr": st_val.get("growth_stage_tr", st_key),
                    "classification": st_val.get("classification"),
                    "value": st_val.get("value"),
                    "min": st_val.get("min"),
                    "max": st_val.get("max"),
                    "is_range": "min" in st_val and "max" in st_val and st_val.get("value") is None,
                    "fao_reference": st_val.get("fao_reference"),
                    "assumptions_and_limitations": st_val.get("assumptions_and_limitations"),
                }
        crops_out.append(
            {
                "key": key,
                "display_name": entry.get("display_name", key),
                "fao_name": entry.get("fao_name"),
                "botanical_family": entry.get("botanical_family"),
                "supported": supported,
                "status": "supported" if supported else entry.get("status", "unavailable"),
                "note": entry.get("note"),
                "stages": stages,
            }
        )
    return {"source": data.get("source", {}), "crops": crops_out}


@app.post("/api/irrigation/recommend")
def api_irrigation_recommend(payload: IrrigationRecommendRequest):
    """24 saatlik hava tahmini, FAO-56 ETc ve isteğe bağlı ML nem tahminiyle ön sulama önerisi üretir."""
    try:
        # Validate crop, stage, and Kc selection before calling external weather API
        get_crop_stage_kc(crop=payload.crop, growth_stage=payload.growth_stage)
        if payload.use_ml_prediction and payload.predicted_soil_moisture_24h is None:
            raise IrrigationRecommendationError(
                "Son ML tahmini kullanılmak istendi ancak predicted_soil_moisture_24h değeri sağlanmadı."
            )

        forecast = fetch_next_24h_forecast(
            latitude=payload.latitude,
            longitude=payload.longitude,
            elevation_m=payload.elevation_m,
            timezone_param=payload.timezone,
            include_comparison=True,
        )

        rec = calculate_irrigation_recommendation(
            crop=payload.crop,
            growth_stage=payload.growth_stage,
            forecast_payload=forecast,
            selected_kc=payload.selected_kc,
            effective_precip_fraction=payload.effective_precip_fraction,
            irrigation_efficiency=payload.irrigation_efficiency,
            predicted_soil_moisture_24h=payload.predicted_soil_moisture_24h if payload.use_ml_prediction else None,
            current_soil_moisture=payload.current_soil_moisture if payload.use_ml_prediction else None,
            low_moisture_threshold=payload.low_moisture_threshold,
            high_moisture_threshold=payload.high_moisture_threshold,
        )

        rec["weather_forecast"] = {
            "source": forecast.get("source"),
            "status": forecast.get("status"),
            "location": forecast.get("location"),
            "window": forecast.get("window"),
            "summary_24h": forecast.get("summary_24h"),
            "et0_method_comparison": forecast.get("et0_method_comparison"),
            "warnings": forecast.get("warnings", []),
        }
        rec["ml_context"] = {
            "used": bool(payload.use_ml_prediction),
            "ml_prediction_timestamp": payload.ml_prediction_timestamp if payload.use_ml_prediction else None,
            "ml_algorithm_label": payload.ml_algorithm_label if payload.use_ml_prediction else None,
            "ml_zone_id": payload.ml_zone_id if payload.use_ml_prediction else None,
            "time_context_note": (
                f"Seçili ML tahmini ({payload.ml_prediction_timestamp or 'zaman belirtilmedi'}) ile "
                f"canlı Open-Meteo 24 saatlik hava tahmini ({forecast.get('window', {}).get('start_time')} – "
                f"{forecast.get('window', {}).get('end_time')}) farklı zaman bağlamlarına ait olabilir; "
                "iki kaynak şeffaf biçimde ayrı değerlendirilir."
            )
            if payload.use_ml_prediction
            else "ML toprak nemi tahmini dahil edilmedi; yalnızca 24 saatlik atmosferik su dengesi hesaplandı.",
        }
        return rec
    except (CropWaterRequirementError, IrrigationRecommendationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except WeatherForecastError as exc:
        raise HTTPException(status_code=exc.status_code, detail=str(exc))
