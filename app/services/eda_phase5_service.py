"""Read-only service of the "Aşama 5 – Toprak Durumu Modeli EDA" tab.

It serves the tables, figures and conclusions written by ``python -m src.data.eda_phase_5_soil_state``
(reports/eda/phase_5/). Until that script has been run the payload is ``available: false`` with the commands
that create it. The Phase 1-4 EDA service (eda_service) is not touched.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PHASE5_DIR = ROOT / "reports/eda/phase_5"
REPORT_RELATIVE_PATH = "reports/eda_phase_5_report.md"
SUMMARY_NAME = "eda_phase_5_summary.json"
COMMANDS: List[str] = [
    "python -m src.data.prepare_soil_state_data",
    "python -m src.data.eda_phase_5_soil_state",
]
MISSING_MESSAGE = (
    "Aşama 5 EDA çıktıları henüz üretilmedi. Sırayla çalıştırın: "
    f"`{COMMANDS[0]}` → `{COMMANDS[1]}`."
)
FIGURE_NAME = re.compile(r"^[A-Za-z0-9_]+\.png$")
FIGURE_CAPTIONS: Dict[str, str] = {
    "01_target_availability.png": "Hedef değişkenlerin aylık veri kullanılabilirliği (EC boşlukları sezon sonunda)",
    "02_target_distributions_by_zone.png": "Hedef değişkenlerin bölgelere göre dağılımı",
    "03_zero_inflation.png": "Yağış ve sulama girdilerinin sıfır şişkinliği",
    "04_association_heatmap_combined.png": "Aday özellik–hedef ilişkileri (birleşik eğitim verisi)",
    "05_association_heatmaps_by_zone.png": "Bölgelere göre Spearman ρ (eğitim bölümü)",
    "06_window_association_curves.png": "Geçmiş pencere uzunluğuna göre hedef ilişkisi",
    "07_lag_response.png": "Gecikmeli tepki: toprak sıcaklığı gecikmesi ve sulama/yağış sonrası nem",
    "08_redundancy.png": "Aday özellikler arası artıklık (korelasyon ve VIF)",
    "09_zone_differences.png": "Bölgelere göre düzey ve aralık farkları",
}


def _records(frame: pd.DataFrame) -> List[Dict[str, Any]]:
    return json.loads(frame.to_json(orient="records"))


def _folder(base_dir: Optional[Path]) -> Path:
    return Path(base_dir) if base_dir is not None else PHASE5_DIR


def figure_url(name: str) -> str:
    return f"/api/eda/phase5/figure/{name}"


def get_phase5_data(base_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Tables (as records), figure list and Turkish conclusions of the soil-state EDA."""
    folder = _folder(base_dir)
    summary_path = folder / SUMMARY_NAME
    if not summary_path.exists():
        return {"available": False, "message": MISSING_MESSAGE, "commands": COMMANDS}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    tables: Dict[str, List[Dict[str, Any]]] = {}
    for key, name in summary.get("files", {}).items():
        path = folder / name
        if path.exists():
            tables[key] = _records(pd.read_csv(path))
    figures = [
        {"name": name, "caption": FIGURE_CAPTIONS.get(name, name), "url": figure_url(name)}
        for name in summary.get("figures", [])
        if (folder / "figures" / name).exists()
    ]
    conclusions = summary.get("conclusions", {})
    return {
        "available": True,
        "commands": COMMANDS,
        "report_path": REPORT_RELATIVE_PATH,
        "zones": summary.get("zones", []),
        "targets": summary.get("targets", {}),
        "candidate_features": summary.get("candidate_features", []),
        "planned_features": summary.get("planned_features", []),
        "mi_rows": summary.get("mi_rows"),
        "conclusions_tr": conclusions.get("conclusions_tr", []),
        "recommended_history_windows": conclusions.get("recommended_history_windows"),
        "current_history_windows": conclusions.get("current_history_windows"),
        "tables": tables,
        "figures": figures,
    }


def get_phase5_figure_path(name: str, base_dir: Optional[Path] = None) -> Path:
    """Path of one EDA figure; only plain ``*.png`` file names inside the figures folder are accepted."""
    if not FIGURE_NAME.fullmatch(name):
        raise ValueError("Geçersiz şekil adı.")
    path = _folder(base_dir) / "figures" / name
    if not path.is_file():
        raise FileNotFoundError(f"Şekil bulunamadı: {name}")
    return path
