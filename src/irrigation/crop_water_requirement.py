"""Crop evapotranspiration (ETc = ET0 * Kc) calculation module.

Calculates 24-hour crop water consumption (ETc in mm and L/m^2) using:
- Reference crop coefficients loaded dynamically from
  `data/reference/crop_coefficients.json` (no coefficients are hardcoded here).
- 24-hour reference evapotranspiration (ET0) from
  `src/services/weather_forecast.py` or validated numeric ET0 inputs.

IMPORTANT:
    ETc represents **crop water consumption** (bitki su tüketimi), NOT the
    final irrigation volume to apply (which also depends on effective rainfall,
    soil moisture, leaching, and irrigation system efficiency).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional

DEFAULT_KC_JSON_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "reference" / "crop_coefficients.json"
)
VALID_GROWTH_STAGES = ("initial", "mid", "end")


class CropWaterRequirementError(ValueError):
    """Raised when crop, stage, Kc reference, or ET0 forecast inputs are invalid."""


def load_crop_coefficients(json_path: Path = DEFAULT_KC_JSON_PATH) -> Dict[str, Any]:
    """Load crop coefficient reference data from JSON."""
    if not json_path.exists():
        raise FileNotFoundError(f"Crop coefficients file not found: {json_path}")
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict) or "crops" not in data:
        raise CropWaterRequirementError("Invalid crop_coefficients.json format: missing 'crops'.")
    return data


def get_crop_stage_kc(
    crop: str,
    growth_stage: str,
    *,
    kc_data: Optional[Dict[str, Any]] = None,
    json_path: Path = DEFAULT_KC_JSON_PATH,
) -> Dict[str, Any]:
    """Retrieve and validate the Kc entry for a given crop and growth stage."""
    if not isinstance(crop, str) or not crop.strip():
        raise CropWaterRequirementError("Crop name must be a non-empty string.")
    crop_key = crop.strip().lower()

    if growth_stage not in VALID_GROWTH_STAGES:
        raise CropWaterRequirementError(
            f"Unsupported growth_stage {growth_stage!r}. Expected one of {VALID_GROWTH_STAGES}."
        )

    data = kc_data if kc_data is not None else load_crop_coefficients(json_path)
    crops = data.get("crops", {})
    if crop_key not in crops:
        raise CropWaterRequirementError(
            f"Unsupported crop {crop!r}. Available crops: {sorted(crops.keys())}."
        )

    crop_entry = crops[crop_key]
    kc_map = crop_entry.get("kc")
    if kc_map is None or crop_entry.get("status") == "unavailable":
        note = crop_entry.get("note", "No verified Kc reference is available.")
        raise CropWaterRequirementError(
            f"Crop {crop_key!r} is unsupported because its Kc is unavailable: {note}"
        )

    if not isinstance(kc_map, dict) or growth_stage not in kc_map:
        raise CropWaterRequirementError(
            f"Missing Kc entry for crop={crop_key!r}, growth_stage={growth_stage!r}."
        )

    stage_entry = kc_map[growth_stage]
    has_single = "value" in stage_entry and stage_entry["value"] is not None
    has_range = "min" in stage_entry and "max" in stage_entry
    if not has_single and not has_range:
        raise CropWaterRequirementError(
            f"Kc entry for {crop_key}.{growth_stage} has neither 'value' nor 'min'/'max'."
        )

    return {
        "crop": crop_key,
        "display_name": crop_entry.get("display_name", crop_key),
        "stage_entry": stage_entry,
        "is_range": has_range and not has_single,
    }


def calculate_etc(
    *,
    et0_24h_mm: float,
    crop: str,
    growth_stage: str,
    selected_kc: Optional[float] = None,
    kc_data: Optional[Dict[str, Any]] = None,
    json_path: Path = DEFAULT_KC_JSON_PATH,
) -> Dict[str, Any]:
    """Calculate 24-hour ETc (mm and L/m^2) from 24-hour ET0 and JSON Kc reference.

    For range-based Kc entries (e.g. tomato end-season 0.70–0.90):
    - If `selected_kc` is None, returns `etc_24h_mm = None` and explicit
      `etc_min_mm` / `etc_max_mm` (and L/m^2 equivalents) without silently
      picking a point value.
    - If `selected_kc` is provided, validates that `min <= selected_kc <= max`
      and computes `etc_24h_mm = et0_24h_mm * selected_kc`.
    """
    if not isinstance(et0_24h_mm, (int, float)) or isinstance(et0_24h_mm, bool):
        raise CropWaterRequirementError(f"et0_24h_mm must be numeric, got {type(et0_24h_mm).__name__}.")
    et0_val = float(et0_24h_mm)
    if not math.isfinite(et0_val) or et0_val < 0.0:
        raise CropWaterRequirementError(f"et0_24h_mm must be finite and >= 0, got {et0_24h_mm}.")

    kc_info = get_crop_stage_kc(
        crop=crop,
        growth_stage=growth_stage,
        kc_data=kc_data,
        json_path=json_path,
    )
    stage_entry = kc_info["stage_entry"]
    is_range = kc_info["is_range"]

    if is_range:
        kc_min = float(stage_entry["min"])
        kc_max = float(stage_entry["max"])
        etc_min_mm = round(et0_val * kc_min, 4)
        etc_max_mm = round(et0_val * kc_max, 4)

        if selected_kc is None:
            resolved_kc: Optional[float] = None
            etc_mm: Optional[float] = None
            etc_l_m2: Optional[float] = None
            kc_mode = "range_unselected"
        else:
            if not isinstance(selected_kc, (int, float)) or isinstance(selected_kc, bool):
                raise CropWaterRequirementError("selected_kc must be numeric when provided.")
            sel = float(selected_kc)
            if not math.isfinite(sel) or not (kc_min <= sel <= kc_max):
                raise CropWaterRequirementError(
                    f"selected_kc={sel} is outside the FAO-56 reference range [{kc_min}, {kc_max}] "
                    f"for {kc_info['crop']}.{growth_stage}."
                )
            resolved_kc = round(sel, 4)
            etc_mm = round(et0_val * sel, 4)
            etc_l_m2 = etc_mm
            kc_mode = "range_explicit_selection"
    else:
        kc_val = float(stage_entry["value"])
        if selected_kc is not None and not math.isclose(float(selected_kc), kc_val, rel_tol=1e-9):
            raise CropWaterRequirementError(
                f"Cannot override fixed reference Kc={kc_val} with {selected_kc} "
                f"for {kc_info['crop']}.{growth_stage}."
            )
        kc_min = None
        kc_max = None
        etc_min_mm = None
        etc_max_mm = None
        resolved_kc = round(kc_val, 4)
        etc_mm = round(et0_val * kc_val, 4)
        etc_l_m2 = etc_mm
        kc_mode = "single_reference_value"

    return {
        "crop": kc_info["crop"],
        "display_name": kc_info["display_name"],
        "growth_stage": growth_stage,
        "growth_stage_tr": stage_entry.get("growth_stage_tr"),
        "et0_24h_mm": round(et0_val, 4),
        "kc_mode": kc_mode,
        "selected_kc": resolved_kc,
        "kc_range": {"min": kc_min, "max": kc_max} if is_range else None,
        "etc_24h_mm": etc_mm,
        "etc_l_m2": etc_l_m2,
        "etc_range_mm": {"min": etc_min_mm, "max": etc_max_mm} if is_range else None,
        "etc_range_l_m2": {"min": etc_min_mm, "max": etc_max_mm} if is_range else None,
        "classification": stage_entry.get("classification"),
        "fao_reference": stage_entry.get("fao_reference"),
        "source_url": stage_entry.get("source_url"),
        "assumptions_and_limitations": stage_entry.get("assumptions_and_limitations"),
        "is_irrigation_recommendation": False,
        "note": (
            "ETc yalnızca bitki su tüketimini temsil eder; etkili yağış, toprak nemi ve "
            "sulama sistemi randımanı dikkate alınmadan doğrudan sulama suyu miktarı olarak "
            "kullanılmamalıdır."
        ),
    }


def calculate_etc_from_forecast(
    forecast_payload: Dict[str, Any],
    *,
    crop: str,
    growth_stage: str,
    selected_kc: Optional[float] = None,
    kc_data: Optional[Dict[str, Any]] = None,
    json_path: Path = DEFAULT_KC_JSON_PATH,
) -> Dict[str, Any]:
    """Calculate 24-hour ETc from a validated `fetch_next_24h_forecast` response."""
    if not isinstance(forecast_payload, dict):
        raise CropWaterRequirementError("forecast_payload must be a dictionary.")

    window = forecast_payload.get("window", {})
    summary = forecast_payload.get("summary_24h", {})
    status = forecast_payload.get("status")

    if status != "ok" or not window.get("is_complete_24h", False):
        raise CropWaterRequirementError(
            f"Incomplete weather forecast cannot be used for 24h ETc calculation (status={status!r})."
        )

    et0_24h = summary.get("total_et0_24h_mm")
    if et0_24h is None:
        raise CropWaterRequirementError("Forecast summary is missing 'total_et0_24h_mm'.")

    result = calculate_etc(
        et0_24h_mm=float(et0_24h),
        crop=crop,
        growth_stage=growth_stage,
        selected_kc=selected_kc,
        kc_data=kc_data,
        json_path=json_path,
    )
    result["forecast_source"] = forecast_payload.get("source")
    result["forecast_location"] = forecast_payload.get("location")
    result["forecast_window"] = window
    return result
