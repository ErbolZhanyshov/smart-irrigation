"""Preliminary 24-hour irrigation recommendation and water-balance module.

Combines:
- 24-hour crop evapotranspiration (ETc) from `src/irrigation/crop_water_requirement.py`
- 24-hour forecast precipitation from `src/services/weather_forecast.py`
- Optional 24-hour ahead soil moisture prediction from existing ML models

IMPORTANT:
    - Relative soil moisture sensor readings (0–100) are NEVER converted
      directly into liters or mm.
    - Exact soil-water storage deficit cannot be calculated without physical
      soil water capacity (field capacity, wilting point, root depth) and
      sensor calibration.
    - Unsupported crops (such as blueberry without verified Kc) are rejected.
    - Fabricated effective precipitation or irrigation efficiency values are
      never invented silently.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.irrigation.crop_water_requirement import (
    DEFAULT_KC_JSON_PATH,
    CropWaterRequirementError,
    calculate_etc,
    calculate_etc_from_forecast,
)


class IrrigationRecommendationError(ValueError):
    """Raised when inputs for irrigation water-balance calculation are invalid."""


def _evaluate_soil_moisture(
    predicted_soil_moisture_24h: Optional[float],
    current_soil_moisture: Optional[float],
    low_threshold: float,
    high_threshold: float,
) -> Dict[str, Any]:
    """Compare ML-predicted 24h soil moisture against documented reference thresholds."""
    if not (0.0 <= low_threshold < high_threshold <= 100.0):
        raise IrrigationRecommendationError(
            f"Invalid soil moisture thresholds: low={low_threshold}, high={high_threshold}."
        )

    for label, val in (
        ("predicted_soil_moisture_24h", predicted_soil_moisture_24h),
        ("current_soil_moisture", current_soil_moisture),
    ):
        if val is not None:
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
                raise IrrigationRecommendationError(f"{label} must be finite, got {val}.")
            if not 0.0 <= float(val) <= 100.0:
                raise IrrigationRecommendationError(f"{label} must be in [0, 100], got {val}.")

    if predicted_soil_moisture_24h is None:
        moisture_status = "unavailable"
        moisture_interpretation = (
            "24 saat sonrası ML toprak nemi tahmini sağlanmadı; yalnızca atmosferik su dengesi değerlendirildi."
        )
    else:
        pred = float(predicted_soil_moisture_24h)
        if pred < low_threshold:
            moisture_status = "below_reference_threshold"
            moisture_interpretation = (
                f"Tahmini 24 saat sonraki toprak nemi ({pred:.2f}%), gösterim alt referans "
                f"eşiğinin ({low_threshold:.0f}%) altındadır."
            )
        elif pred > high_threshold:
            moisture_status = "above_reference_threshold"
            moisture_interpretation = (
                f"Tahmini 24 saat sonraki toprak nemi ({pred:.2f}%), gösterim üst referans "
                f"eşiğinin ({high_threshold:.0f}%) üzerindedir; aşırı sulamadan kaçınılmalıdır."
            )
        else:
            moisture_status = "within_reference_range"
            moisture_interpretation = (
                f"Tahmini 24 saat sonraki toprak nemi ({pred:.2f}%), referans aralığı "
                f"({low_threshold:.0f}%–{high_threshold:.0f}%) içindedir."
            )

    return {
        "current_soil_moisture_pct": round(float(current_soil_moisture), 2)
        if current_soil_moisture is not None
        else None,
        "predicted_soil_moisture_24h_pct": round(float(predicted_soil_moisture_24h), 2)
        if predicted_soil_moisture_24h is not None
        else None,
        "reference_thresholds_pct": {
            "low": low_threshold,
            "high": high_threshold,
            "source": "app/templates/index.html & app/static/js/ml.js (gösterim amaçlı referans eşik aralığı)",
        },
        "moisture_status": moisture_status,
        "interpretation": moisture_interpretation,
        "soil_storage_deficit_available": False,
        "soil_storage_limitation": (
            "Göreceli sensör okumaları (0–100) doğrudan litreye veya mm'ye dönüştürülmez. "
            "Fiziksel toprak su tutma kapasitesi (tarla kapasitesi, solma noktası, kök derinliği) "
            "ve sensör kalibrasyonu mevcut olmadığı için kesin toprak su depolama açığı hesaplanamaz."
        ),
    }


def calculate_irrigation_recommendation(
    *,
    crop: str,
    growth_stage: str,
    forecast_payload: Optional[Dict[str, Any]] = None,
    et0_24h_mm: Optional[float] = None,
    precipitation_24h_mm: Optional[float] = None,
    selected_kc: Optional[float] = None,
    effective_precip_fraction: Optional[float] = None,
    irrigation_efficiency: Optional[float] = None,
    predicted_soil_moisture_24h: Optional[float] = None,
    current_soil_moisture: Optional[float] = None,
    low_moisture_threshold: float = 30.0,
    high_moisture_threshold: float = 70.0,
    kc_data: Optional[Dict[str, Any]] = None,
    json_path: Path = DEFAULT_KC_JSON_PATH,
) -> Dict[str, Any]:
    """Compute a transparent 24-hour preliminary water balance and irrigation status."""
    if effective_precip_fraction is not None:
        if (
            not isinstance(effective_precip_fraction, (int, float))
            or isinstance(effective_precip_fraction, bool)
            or not math.isfinite(float(effective_precip_fraction))
            or not (0.0 <= float(effective_precip_fraction) <= 1.0)
        ):
            raise IrrigationRecommendationError(
                f"effective_precip_fraction must be in [0, 1], got {effective_precip_fraction}."
            )

    if irrigation_efficiency is not None:
        if (
            not isinstance(irrigation_efficiency, (int, float))
            or isinstance(irrigation_efficiency, bool)
            or not math.isfinite(float(irrigation_efficiency))
            or not (0.0 < float(irrigation_efficiency) <= 1.0)
        ):
            raise IrrigationRecommendationError(
                f"irrigation_efficiency must be in (0, 1], got {irrigation_efficiency}."
            )

    soil_info = _evaluate_soil_moisture(
        predicted_soil_moisture_24h=predicted_soil_moisture_24h,
        current_soil_moisture=current_soil_moisture,
        low_threshold=low_moisture_threshold,
        high_threshold=high_moisture_threshold,
    )

    assumptions: List[str] = []
    missing_or_unavailable: List[str] = []

    # 1. Compute ETc (rejects unsupported crops like blueberry, invalid stages, or incomplete forecasts)
    if forecast_payload is not None:
        window = forecast_payload.get("window", {})
        summary = forecast_payload.get("summary_24h", {})
        status = forecast_payload.get("status")
        if status != "ok" or not window.get("is_complete_24h", False):
            # Still validate crop/stage first so unsupported crops fail explicitly
            calculate_etc(
                et0_24h_mm=0.0,
                crop=crop,
                growth_stage=growth_stage,
                selected_kc=selected_kc,
                kc_data=kc_data,
                json_path=json_path,
            )
            return {
                "recommendation_status": "insufficient_data",
                "crop": crop.strip().lower(),
                "growth_stage": growth_stage,
                "etc_24h_mm": None,
                "etc_l_m2": None,
                "forecast_precipitation_mm": summary.get("total_precipitation_24h_mm"),
                "estimated_effective_precipitation_mm": None,
                "preliminary_net_irrigation_mm": None,
                "preliminary_net_irrigation_l_m2": None,
                "gross_irrigation_mm": None,
                "gross_irrigation_l_m2": None,
                "soil_moisture": soil_info,
                "assumptions": assumptions,
                "missing_or_unavailable": [
                    f"Eksik veya tamamlanmamış 24 saatlik hava tahmini (status={status!r})."
                ],
                "explanation": (
                    "24 saatlik hava durumu tahmini eksik olduğu için güvenilir bir su dengesi "
                    "veya sulama gereksinimi hesaplanamadı; uydurma değer üretilmedi."
                ),
            }

        etc_res = calculate_etc_from_forecast(
            forecast_payload,
            crop=crop,
            growth_stage=growth_stage,
            selected_kc=selected_kc,
            kc_data=kc_data,
            json_path=json_path,
        )
        precip_raw = summary.get("total_precipitation_24h_mm")
    else:
        if et0_24h_mm is None:
            raise IrrigationRecommendationError(
                "Either forecast_payload or et0_24h_mm must be provided."
            )
        etc_res = calculate_etc(
            et0_24h_mm=et0_24h_mm,
            crop=crop,
            growth_stage=growth_stage,
            selected_kc=selected_kc,
            kc_data=kc_data,
            json_path=json_path,
        )
        precip_raw = precipitation_24h_mm

    if precip_raw is None or not math.isfinite(float(precip_raw)) or float(precip_raw) < 0.0:
        return {
            "recommendation_status": "insufficient_data",
            "crop": etc_res["crop"],
            "growth_stage": growth_stage,
            "etc_24h_mm": etc_res["etc_24h_mm"],
            "etc_l_m2": etc_res["etc_l_m2"],
            "etc_range_mm": etc_res["etc_range_mm"],
            "forecast_precipitation_mm": None,
            "estimated_effective_precipitation_mm": None,
            "preliminary_net_irrigation_mm": None,
            "preliminary_net_irrigation_l_m2": None,
            "gross_irrigation_mm": None,
            "gross_irrigation_l_m2": None,
            "soil_moisture": soil_info,
            "assumptions": assumptions,
            "missing_or_unavailable": [
                "24 saatlik yağış tahmini (precipitation_24h_mm) eksik veya geçersiz."
            ],
            "explanation": (
                "ETc hesaplandı ancak 24 saatlik yağış tahmini eksik olduğu için ön net sulama "
                "gereksinimi hesaplanamadı."
            ),
        }

    precip_mm = round(float(precip_raw), 4)

    # 2. Effective precipitation: only estimate when justified or when P == 0.0
    if precip_mm == 0.0:
        effective_precip_mm: Optional[float] = 0.0
        assumptions.append("24 saatlik yağış tahmini 0.0 mm olduğundan etkili yağış 0.0 mm alınmıştır.")
    elif effective_precip_fraction is not None:
        effective_precip_mm = round(precip_mm * float(effective_precip_fraction), 4)
        assumptions.append(
            f"Etkili yağış, açıkça sağlanan katsayı ile Pe = P * {float(effective_precip_fraction):.2f} "
            "olarak hesaplanmıştır."
        )
    else:
        effective_precip_mm = None
        missing_or_unavailable.append(
            "Yağış > 0 mm olmasına rağmen doğrulanmış etkili yağış yöntemi/katsayısı (effective_precip_fraction) verilmedi."
        )

    # 3. Preliminary net irrigation requirement
    is_range_unselected = etc_res["etc_24h_mm"] is None and etc_res["etc_range_mm"] is not None

    if effective_precip_mm is None:
        net_mm: Optional[float] = None
        net_range: Optional[Dict[str, float]] = None
        gross_mm: Optional[float] = None
        rec_status = "insufficient_effective_precip_data"
        explanation = (
            f"ETc hesaplandı ancak {precip_mm:.2f} mm yağış için doğrulanmış bir etkili yağış "
            "katsayısı sağlanmadığından ön net sulama gereksinimi belirsiz bırakılmıştır."
        )
    elif is_range_unselected:
        etc_min = float(etc_res["etc_range_mm"]["min"])
        etc_max = float(etc_res["etc_range_mm"]["max"])
        net_min = round(max(0.0, etc_min - effective_precip_mm), 4)
        net_max = round(max(0.0, etc_max - effective_precip_mm), 4)
        net_mm = None
        net_range = {"min": net_min, "max": net_max}
        gross_mm = None
        rec_status = "preliminary_range_only"
        assumptions.append(
            "Domates sezon sonu Kc aralığı (0.70–0.90) için açık bir değer seçilmediğinden "
            "ön net sulama gereksinimi aralık olarak verilmiştir."
        )
        explanation = (
            f"Domates sezon sonu aralığı için ön net sulama gereksinimi {net_min:.2f}–{net_max:.2f} mm "
            f"({net_min:.2f}–{net_max:.2f} L/m²) aralığındadır."
        )
    else:
        etc_val = float(etc_res["etc_24h_mm"])
        net_mm = round(max(0.0, etc_val - effective_precip_mm), 4)
        net_range = None

        if irrigation_efficiency is not None:
            gross_mm = round(net_mm / float(irrigation_efficiency), 4)
            assumptions.append(
                f"Brüt sulama gereksinimi, açıkça sağlanan sulama randımanı Ea={float(irrigation_efficiency):.2f} "
                "ile (Net / Ea) hesaplanmıştır."
            )
        else:
            gross_mm = None
            missing_or_unavailable.append(
                "Sulama sistemi randımanı (irrigation_efficiency) belirtilmediği için brüt sulama miktarı hesaplanmadı."
            )

        if soil_info["moisture_status"] == "above_reference_threshold":
            rec_status = "hold_high_predicted_soil_moisture"
            explanation = (
                f"Atmosferik su dengesi ön net gereksinimi {net_mm:.2f} mm ({net_mm:.2f} L/m²) olsa da "
                f"24 saat sonraki ML toprak nemi tahmini ({soil_info['predicted_soil_moisture_24h_pct']}%) "
                f"üst eşik ({high_moisture_threshold:.0f}%) üzerinde olduğundan sulama bekletilmelidir."
            )
        elif net_mm == 0.0:
            rec_status = "no_irrigation_needed_precipitation_sufficient"
            explanation = (
                f"Etkili yağış ({effective_precip_mm:.2f} mm), 24 saatlik ETc ({etc_val:.2f} mm) "
                "tüketimini karşıladığı için ön net sulama gereksinimi 0.0 mm'dir."
            )
        else:
            rec_status = "preliminary_irrigation_needed"
            explanation = (
                f"24 saatlik ETc ({etc_val:.2f} mm) eksi etkili yağış ({effective_precip_mm:.2f} mm) "
                f"sonucu ön net sulama gereksinimi {net_mm:.2f} mm ({net_mm:.2f} L/m²) olarak "
                "hesaplanmıştır. Fiziksel toprak su kapasitesi ve sensör kalibrasyonu bulunmadığı "
                "için bu değer ön su dengesi niteliğindedir."
            )

    return {
        "recommendation_status": rec_status,
        "crop": etc_res["crop"],
        "display_name": etc_res["display_name"],
        "growth_stage": growth_stage,
        "et0_24h_mm": etc_res["et0_24h_mm"],
        "selected_kc": etc_res["selected_kc"],
        "etc_24h_mm": etc_res["etc_24h_mm"],
        "etc_l_m2": etc_res["etc_l_m2"],
        "etc_range_mm": etc_res["etc_range_mm"],
        "forecast_precipitation_mm": precip_mm,
        "estimated_effective_precipitation_mm": effective_precip_mm,
        "preliminary_net_irrigation_mm": net_mm,
        "preliminary_net_irrigation_l_m2": net_mm,
        "preliminary_net_irrigation_range_mm": net_range,
        "preliminary_net_irrigation_range_l_m2": net_range,
        "gross_irrigation_mm": gross_mm,
        "gross_irrigation_l_m2": gross_mm,
        "soil_moisture": soil_info,
        "assumptions": assumptions,
        "missing_or_unavailable": missing_or_unavailable,
        "explanation": explanation,
    }
