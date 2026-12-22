"""Historical Data Analysis service for Smart Irrigation System.

Reads actual cleaned 10-minute historical records from:
    data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv

Reuses:
    - `src/irrigation/eto_calculator.py` (FAO-56 Penman-Monteith daily ET0)
    - `src/irrigation/crop_water_requirement.py` (ETc = ET0 * Kc from JSON)

The optional ML comparison uses a snapshot predictor that the caller injects
(`predictor=`), so this module never imports from the `app/` layer. The web
application passes `app.services.ml_service.predict_simulator`.

IMPORTANT:
    - `weather_rain` represents hourly ERA5 rainfall (mm/h) interpolated onto
      a 10-minute grid. Daily rainfall is therefore `mean(weather_rain) * 24`.
    - Relative soil moisture readings (0–100) are never converted to liters/mm.
    - ETc represents estimated crop water consumption, NOT an exact irrigation
      volume recommendation.
"""
from __future__ import annotations

from datetime import date
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from src.irrigation.crop_water_requirement import (
    DEFAULT_KC_JSON_PATH,
    calculate_etc,
    get_crop_stage_kc,
)
from src.irrigation.eto_calculator import calculate_daily_eto_from_10min

ROOT = Path(__file__).resolve().parents[2]
CLEAN_DIR = ROOT / "data" / "processed" / "cleaned"

# Keyword-only callable with the signature of `ml_service.predict_simulator`
# (algorithm, dataset, ec_mode, history_mode, timestamp_str, inputs) -> dict.
SnapshotPredictor = Callable[..., Dict[str, Any]]

SITE_LATITUDE_DEG = 40.335
SITE_ELEVATION_M = 33.0
SITE_WIND_HEIGHT_M = 10.0
MIN_OBS_PER_DAY = 120

HISTORICAL_ZONES: Dict[str, Dict[str, Any]] = {
    "zone_1": {
        "zone_key": "zone_1",
        "zone_id": 1,
        "label": "Bölge 1 – Açık Alan Domates",
        "default_crop": "tomato",
        "filename": "zone_1_cleaned.csv",
    },
    "zone_2": {
        "zone_key": "zone_2",
        "zone_id": 2,
        "label": "Bölge 2 – Açık Alan Domates",
        "default_crop": "tomato",
        "filename": "zone_2_cleaned.csv",
    },
    "zone_4": {
        "zone_key": "zone_4",
        "zone_id": 4,
        "label": "Bölge 4 – Kabak (Zucchini)",
        "default_crop": "zucchini",
        "filename": "zone_4_cleaned.csv",
    },
    "zone_5": {
        "zone_key": "zone_5",
        "zone_id": 5,
        "label": "Bölge 5 – Yaban Mersini",
        "default_crop": "blueberry",
        "filename": "zone_5_cleaned.csv",
    },
}

ML_INSTANTANEOUS_COLS = (
    "soil_moisture",
    "soil_temperature_0-7cm",
    "soil_temperature_7-18cm",
    "ec",
    "ph",
    "irrigation_duration_minutes",
    "weather_temp",
    "weather_humidity",
    "weather_rain",
    "weather_pressure",
    "weather_wind_speed",
    "weather_radiation",
)


def _load_zone_df(zone_key: str, clean_dir: Path = CLEAN_DIR) -> pd.DataFrame:
    if zone_key not in HISTORICAL_ZONES:
        raise ValueError(
            f"Geçersiz bölge: {zone_key!r}. Geçerli bölgeler: {list(HISTORICAL_ZONES.keys())}."
        )
    csv_path = clean_dir / HISTORICAL_ZONES[zone_key]["filename"]
    if not csv_path.exists():
        raise FileNotFoundError(f"Temizlenmiş veri dosyası bulunamadı: {csv_path}")
    df = pd.read_csv(csv_path, parse_dates=["ts"])
    return df.sort_values("ts").reset_index(drop=True)


def get_historical_zones(clean_dir: Path = CLEAN_DIR) -> List[Dict[str, Any]]:
    """Return metadata and date coverage for all supported historical zones."""
    zones_out: List[Dict[str, Any]] = []
    for key, meta in HISTORICAL_ZONES.items():
        df = _load_zone_df(key, clean_dir=clean_dir)
        min_d = df["ts"].dt.date.min().isoformat()
        max_d = df["ts"].dt.date.max().isoformat()
        zones_out.append(
            {
                "zone_key": key,
                "zone_id": meta["zone_id"],
                "label": meta["label"],
                "default_crop": meta["default_crop"],
                "row_count": int(len(df)),
                "min_date": min_d,
                "max_date": max_d,
            }
        )
    return zones_out


def get_available_dates(zone_key: str, clean_dir: Path = CLEAN_DIR) -> Dict[str, Any]:
    """Inspect daily observation counts and ET0 availability for a zone."""
    df = _load_zone_df(zone_key, clean_dir=clean_dir)
    daily = calculate_daily_eto_from_10min(
        df,
        latitude_deg=SITE_LATITUDE_DEG,
        elevation_m=SITE_ELEVATION_M,
        wind_height_m=SITE_WIND_HEIGHT_M,
        wind_unit="km/h",
        pressure_unit="hPa",
        min_observations_per_day=MIN_OBS_PER_DAY,
    )
    dates_list = [
        {
            "date": row["date"].isoformat(),
            "valid_obs": int(row["valid_obs"]),
            "et0_available": row["status"] in ("ok", "ok_partial_day"),
            "status": row["status"],
        }
        for _, row in daily.iterrows()
    ]
    valid_dates = [d["date"] for d in dates_list if d["et0_available"]]
    insufficient_dates = [d["date"] for d in dates_list if not d["et0_available"]]
    valid_count = len(valid_dates)
    return {
        "zone_key": zone_key,
        "zone_label": HISTORICAL_ZONES[zone_key]["label"],
        "min_date": dates_list[0]["date"] if dates_list else None,
        "max_date": dates_list[-1]["date"] if dates_list else None,
        "first_valid_date": valid_dates[0] if valid_dates else None,
        "last_valid_date": valid_dates[-1] if valid_dates else None,
        "total_calendar_days": len(dates_list),
        "valid_days_count": valid_count,
        "unavailable_days_count": len(insufficient_dates),
        "valid_dates": valid_dates,
        "insufficient_dates": insufficient_dates,
        "dates": dates_list,
    }


def get_historical_day_weather(
    zone_key: str,
    target_date: str,
    clean_dir: Path = CLEAN_DIR,
) -> Dict[str, Any]:
    """Return hourly-aggregated real historical weather observations for one date."""
    df = _load_zone_df(zone_key, clean_dir=clean_dir)
    try:
        d_obj = date.fromisoformat(target_date)
    except ValueError as exc:
        raise ValueError("Geçersiz tarih formatı. YYYY-AA-GG bekleniyor.") from exc

    day_df = df[df["ts"].dt.date == d_obj].copy()
    if day_df.empty:
        raise ValueError(f"{zone_key} için {target_date} tarihinde kayıt bulunamadı.")

    day_df["hour"] = day_df["ts"].dt.strftime("%H:00")
    hourly = (
        day_df.groupby("hour", sort=True)[
            ["weather_temp", "weather_humidity", "weather_radiation", "weather_wind_speed", "weather_rain"]
        ]
        .mean()
        .reset_index()
    )
    return {
        "zone_key": zone_key,
        "date": target_date,
        "observation_count": int(len(day_df)),
        "hourly": [
            {
                "hour": row["hour"],
                "temp_c": round(float(row["weather_temp"]), 2),
                "humidity_pct": round(float(row["weather_humidity"]), 2),
                "radiation_wm2": round(float(row["weather_radiation"]), 2),
                "wind_kmh": round(float(row["weather_wind_speed"]), 2),
                "rain_mm_h": round(float(row["weather_rain"]), 3),
            }
            for _, row in hourly.iterrows()
        ],
    }


def _compute_historical_ml_comparison(
    df_full: pd.DataFrame,
    *,
    zone_key: str,
    start_d: date,
    end_d: date,
    algorithm: str,
    predictor: SnapshotPredictor,
) -> Dict[str, Any]:
    """Run leak-free historical 24h ML predictions (12:00 snapshot per day) and compare with ts+24h."""
    df_indexed = df_full.set_index("ts").sort_index()
    period_df = df_full[(df_full["ts"].dt.date >= start_d) & (df_full["ts"].dt.date <= end_d)].copy()
    period_df["date"] = period_df["ts"].dt.date

    series: List[Dict[str, Any]] = []
    skipped_missing_features = 0
    skipped_missing_target_24h = 0

    for day_val, grp in period_df.groupby("date", sort=True):
        target_noon = pd.Timestamp(day_val) + pd.Timedelta(hours=12)
        grp_copy = grp.copy()
        grp_copy["dist_noon"] = (grp_copy["ts"] - target_noon).abs()
        snap = grp_copy.sort_values("dist_noon").iloc[0]

        if any(pd.isna(snap.get(c)) for c in ML_INSTANTANEOUS_COLS):
            skipped_missing_features += 1
            continue

        ts_now = pd.Timestamp(snap["ts"])
        ts_24h = ts_now + pd.Timedelta(hours=24)

        # Look up actual soil moisture 24h later (strictly for evaluation, NEVER as input!)
        window_24h = df_indexed.loc[
            (df_indexed.index >= ts_24h - pd.Timedelta(minutes=10))
            & (df_indexed.index <= ts_24h + pd.Timedelta(minutes=10))
        ]
        window_24h = window_24h.dropna(subset=["soil_moisture"])
        if len(window_24h) == 0:
            skipped_missing_target_24h += 1
            continue

        nearest_idx = (window_24h.index - ts_24h).to_series().abs().argmin()
        actual_24h = float(window_24h.iloc[nearest_idx]["soil_moisture"])

        inputs = {col: float(snap[col]) for col in ML_INSTANTANEOUS_COLS}
        try:
            pred_res = predictor(
                algorithm=algorithm,
                dataset=zone_key,
                ec_mode="with_ec",
                history_mode="current_only",
                timestamp_str=ts_now.strftime("%Y-%m-%dT%H:%M"),
                inputs=inputs,
            )
        except ValueError:
            skipped_missing_features += 1
            continue

        pred_val = float(
            pred_res["predicted_soil_moisture_bounded"]
            if pred_res.get("out_of_physical_range")
            else pred_res["predicted_soil_moisture_raw"]
        )
        series.append(
            {
                "date": day_val.isoformat(),
                "timestamp": ts_now.strftime("%Y-%m-%d %H:%M"),
                "target_timestamp_24h": ts_24h.strftime("%Y-%m-%d %H:%M"),
                "historical_actual_sm": round(float(snap["soil_moisture"]), 2),
                "ml_predicted_sm": round(pred_val, 2),
                "actual_sm_24h_later": round(actual_24h, 2),
            }
        )

    n_preds = len(series)
    if n_preds == 0:
        return {
            "available": False,
            "algorithm": algorithm,
            "prediction_count": 0,
            "mae": None,
            "rmse": None,
            "r2": None,
            "skipped_missing_features": skipped_missing_features,
            "skipped_missing_target_24h": skipped_missing_target_24h,
            "reason": (
                "Seçilen tarih aralığında hem anlık sensör girdileri tam olan hem de "
                "24 saat sonrası gerçek toprak nemi hedefi bulunan örnek bulunamadı."
            ),
            "series": [],
        }

    y_true = np.array([p["actual_sm_24h_later"] for p in series], dtype=float)
    y_pred = np.array([p["ml_predicted_sm"] for p in series], dtype=float)
    errors = y_pred - y_true
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2: Optional[float]
    if n_preds >= 2 and ss_tot > 1e-12:
        ss_res = float(np.sum(errors ** 2))
        r2 = round(1.0 - (ss_res / ss_tot), 4)
    else:
        r2 = None

    return {
        "available": True,
        "algorithm": algorithm,
        "prediction_count": n_preds,
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "r2": r2,
        "skipped_missing_features": skipped_missing_features,
        "skipped_missing_target_24h": skipped_missing_target_24h,
        "leakage_note": (
            "ML tahminleri yalnızca seçilen ts anındaki anlık sensör ve hava gözlemleriyle "
            "üretilmiştir; ts+24h gerçekleşen nem değeri hiçbir zaman girdi olarak kullanılmaz."
        ),
        "series": series,
    }


def analyze_historical_period(
    *,
    zone: str,
    start_date: str,
    end_date: str,
    crop: str,
    growth_stage: str,
    selected_kc: Optional[float] = None,
    include_ml: bool = True,
    algorithm: str = "catboost",
    predictor: Optional[SnapshotPredictor] = None,
    clean_dir: Path = CLEAN_DIR,
    kc_json_path: Path = DEFAULT_KC_JSON_PATH,
) -> Dict[str, Any]:
    """Run historical daily ET0, ETc, rainfall, soil moisture, and optional ML analysis.

    The ML comparison needs `predictor` (see `SnapshotPredictor`); without one it is
    reported as unavailable instead of importing an application-layer model service.
    """
    # Validate crop & stage first (rejects blueberry or unknown crop/stage)
    kc_meta = get_crop_stage_kc(crop=crop, growth_stage=growth_stage, json_path=kc_json_path)

    df_full = _load_zone_df(zone, clean_dir=clean_dir)
    min_d = df_full["ts"].dt.date.min()
    max_d = df_full["ts"].dt.date.max()

    try:
        start_d = date.fromisoformat(start_date)
        end_d = date.fromisoformat(end_date)
    except ValueError as exc:
        raise ValueError("Geçersiz tarih formatı. YYYY-AA-GG formatında tarih giriniz.") from exc

    if start_d > end_d:
        raise ValueError("Başlangıç tarihi bitiş tarihinden büyük olamaz.")
    if start_d < min_d or end_d > max_d:
        raise ValueError(
            f"Seçilen tarih aralığı ({start_d} – {end_d}) {HISTORICAL_ZONES[zone]['label']} "
            f"veri aralığı ({min_d} – {max_d}) dışındadır."
        )

    period_df = df_full[(df_full["ts"].dt.date >= start_d) & (df_full["ts"].dt.date <= end_d)].copy()
    if period_df.empty:
        raise ValueError("Seçilen tarih aralığında veri kaydı bulunamadı.")

    daily_eto_df = calculate_daily_eto_from_10min(
        period_df,
        latitude_deg=SITE_LATITUDE_DEG,
        elevation_m=SITE_ELEVATION_M,
        wind_height_m=SITE_WIND_HEIGHT_M,
        wind_unit="km/h",
        pressure_unit="hPa",
        min_observations_per_day=MIN_OBS_PER_DAY,
    )

    period_df["date"] = period_df["ts"].dt.date
    rain_by_day = period_df.groupby("date")["weather_rain"].agg(["count", "mean"])
    sm_by_day = period_df.groupby("date")["soil_moisture"].agg(["count", "min", "mean", "max"])

    all_dates = pd.date_range(start_d, end_d, freq="D").date
    eto_lookup = {row["date"]: row for _, row in daily_eto_df.iterrows()}

    daily_rows: List[Dict[str, Any]] = []
    valid_et0_vals: List[float] = []
    valid_etc_vals: List[float] = []
    valid_etc_min_vals: List[float] = []
    valid_etc_max_vals: List[float] = []
    valid_rain_vals: List[float] = []
    valid_days_count = 0
    unavailable_days_count = 0

    for d_val in all_dates:
        eto_row = eto_lookup.get(d_val)
        sm_stats = sm_by_day.loc[d_val] if d_val in sm_by_day.index else None
        sm_avg = round(float(sm_stats["mean"]), 2) if sm_stats is not None and pd.notna(sm_stats["mean"]) else None
        sm_min = round(float(sm_stats["min"]), 2) if sm_stats is not None and pd.notna(sm_stats["min"]) else None
        sm_max = round(float(sm_stats["max"]), 2) if sm_stats is not None and pd.notna(sm_stats["max"]) else None

        if eto_row is None or pd.isna(eto_row["eto_mm_day"]):
            unavailable_days_count += 1
            obs_count = int(eto_row["valid_obs"]) if eto_row is not None else 0
            status_text = (
                "Kayıt yok"
                if eto_row is None
                else f"Yetersiz gözlem ({obs_count}/{MIN_OBS_PER_DAY})"
            )
            daily_rows.append(
                {
                    "date": d_val.isoformat(),
                    "valid_obs": obs_count,
                    "et0_mm_day": None,
                    "kc": None,
                    "etc_mm_day": None,
                    "etc_range_mm_day": None,
                    "rainfall_mm_day": None,
                    "soil_moisture_avg_pct": sm_avg,
                    "soil_moisture_min_pct": sm_min,
                    "soil_moisture_max_pct": sm_max,
                    "data_status": "unavailable",
                    "status_detail": status_text,
                }
            )
            continue

        valid_days_count += 1
        et0_val = float(eto_row["eto_mm_day"])
        valid_et0_vals.append(et0_val)

        etc_res = calculate_etc(
            et0_24h_mm=et0_val,
            crop=crop,
            growth_stage=growth_stage,
            selected_kc=selected_kc,
            json_path=kc_json_path,
        )
        if etc_res["etc_24h_mm"] is not None:
            valid_etc_vals.append(float(etc_res["etc_24h_mm"]))
        elif etc_res["etc_range_mm"] is not None:
            valid_etc_min_vals.append(float(etc_res["etc_range_mm"]["min"]))
            valid_etc_max_vals.append(float(etc_res["etc_range_mm"]["max"]))

        # Hourly ERA5 rainfall interpolated to 10-min grid -> daily_rainfall = mean(weather_rain) * 24
        rain_info = rain_by_day.loc[d_val] if d_val in rain_by_day.index else None
        if rain_info is not None and int(rain_info["count"]) >= MIN_OBS_PER_DAY and pd.notna(rain_info["mean"]):
            rain_mm = round(float(rain_info["mean"]) * 24.0, 2)
            valid_rain_vals.append(rain_mm)
        else:
            rain_mm = None

        daily_rows.append(
            {
                "date": d_val.isoformat(),
                "valid_obs": int(eto_row["valid_obs"]),
                "et0_mm_day": round(et0_val, 2),
                "kc": etc_res["selected_kc"],
                "kc_range": etc_res["kc_range"],
                "etc_mm_day": round(float(etc_res["etc_24h_mm"]), 2) if etc_res["etc_24h_mm"] is not None else None,
                "etc_range_mm_day": (
                    {
                        "min": round(float(etc_res["etc_range_mm"]["min"]), 2),
                        "max": round(float(etc_res["etc_range_mm"]["max"]), 2),
                    }
                    if etc_res["etc_range_mm"] is not None
                    else None
                ),
                "rainfall_mm_day": rain_mm,
                "soil_moisture_avg_pct": sm_avg,
                "soil_moisture_min_pct": sm_min,
                "soil_moisture_max_pct": sm_max,
                "data_status": "valid" if eto_row["status"] == "ok" else "valid_partial",
                "status_detail": "Tam gün (144/144)" if eto_row["status"] == "ok" else f"Kısmi yeterli ({int(eto_row['valid_obs'])}/144)",
            }
        )

    sm_series = period_df["soil_moisture"].dropna()
    sm_daily_avgs = [r["soil_moisture_avg_pct"] for r in daily_rows if r["soil_moisture_avg_pct"] is not None]
    sm_trend_delta = (
        round(sm_daily_avgs[-1] - sm_daily_avgs[0], 2) if len(sm_daily_avgs) >= 2 else None
    )

    is_range_etc = len(valid_etc_vals) == 0 and len(valid_etc_min_vals) > 0
    period_etc_total = round(sum(valid_etc_vals), 2) if valid_etc_vals else None
    period_etc_range = (
        {"min": round(sum(valid_etc_min_vals), 2), "max": round(sum(valid_etc_max_vals), 2)}
        if is_range_etc
        else None
    )

    if include_ml and predictor is not None:
        ml_summary = _compute_historical_ml_comparison(
            df_full,
            zone_key=zone,
            start_d=start_d,
            end_d=end_d,
            algorithm=algorithm,
            predictor=predictor,
        )
    else:
        ml_summary = {
            "available": False,
            "algorithm": algorithm,
            "prediction_count": 0,
            "reason": (
                "Kullanıcı tarafından ML tahmini devre dışı bırakıldı."
                if not include_ml
                else "ML tahmin sağlayıcısı (predictor) bu çağrıda tanımlanmadığından karşılaştırma yapılamadı."
            ),
            "series": [],
        }

    return {
        "zone": HISTORICAL_ZONES[zone],
        "period": {
            "start_date": start_d.isoformat(),
            "end_date": end_d.isoformat(),
            "total_calendar_days": len(all_dates),
            "valid_days_count": valid_days_count,
            "unavailable_days_count": unavailable_days_count,
        },
        "crop": {
            "key": kc_meta["crop"],
            "display_name": kc_meta["display_name"],
            "growth_stage": growth_stage,
            "growth_stage_tr": kc_meta["stage_entry"].get("growth_stage_tr"),
            "is_range": kc_meta["is_range"],
            "selected_kc": selected_kc if kc_meta["is_range"] else kc_meta["stage_entry"].get("value"),
            "kc_range": (
                {"min": kc_meta["stage_entry"]["min"], "max": kc_meta["stage_entry"]["max"]}
                if kc_meta["is_range"]
                else None
            ),
            "fao_reference": kc_meta["stage_entry"].get("fao_reference"),
        },
        "summary": {
            "period_et0_total_mm": round(sum(valid_et0_vals), 2) if valid_et0_vals else None,
            "period_etc_total_mm": period_etc_total,
            "period_etc_range_mm": period_etc_range,
            "period_rainfall_total_mm": round(sum(valid_rain_vals), 2) if valid_rain_vals else None,
        },
        "soil_moisture_stats": {
            "observation_count": int(len(sm_series)),
            "avg_pct": round(float(sm_series.mean()), 2) if len(sm_series) > 0 else None,
            "min_pct": round(float(sm_series.min()), 2) if len(sm_series) > 0 else None,
            "max_pct": round(float(sm_series.max()), 2) if len(sm_series) > 0 else None,
            "trend_delta_pct": sm_trend_delta,
            "sensor_note": (
                "Toprak nemi değerleri 0–100 arasında göreceli sensör okumalarıdır; kalibre edilmiş "
                "hacimsel su içeriği değildir ve doğrudan litreye veya mm'ye dönüştürülemez."
            ),
        },
        "ml_comparison": ml_summary,
        "daily": daily_rows,
        "scientific_explanation": {
            "eto_method": "FAO-56 Penman-Monteith günlük denklemi (enlem 40.335° K, rakım 33 m, 10 m rüzgar yüksekliği, en az 120/144 gözlem şartı).",
            "rainfall_method": "weather_rain sütunu 10 dakikalık ızgaraya enterpole edilmiş saatlik ERA5 yağışı (mm/saat) olduğundan günlük yağış mean(weather_rain) × 24 formülüyle hesaplanmıştır.",
            "etc_disclaimer": (
                "ET0 referans evapotranspirasyonu, ETc ise tahmini bitki su tüketimini temsil eder. "
                "Kök derinliği, tarla kapasitesi, solma noktası, etkili yağış katsayısı ve sulama randımanı "
                "mevcut olmadığından ETc toplamı doğrudan kesin sulama suyu hacmi olarak yorumlanmamalıdır."
            ),
        },
    }
