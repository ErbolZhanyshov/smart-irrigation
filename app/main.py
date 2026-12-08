"""Akıllı Sulama Sistemi - FastAPI Web Uygulaması."""
from pathlib import Path
from fastapi import FastAPI, Request, Query
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.services.eda_service import (
    get_overview_data,
    get_phase1_data,
    get_phase2_data,
    get_phase3_data,
    get_phase4_data,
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
