"""Read-only EDA data service feeding real statistics from CSVs and reports."""
from functools import lru_cache
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

ROOT = Path(__file__).resolve().parents[2]
CLEAN_DIR = ROOT / "data/processed/cleaned"
TARGET_DIR = ROOT / "data/processed"
ARCHIVE_Z3 = ROOT / "data/archive/excluded_zone_3/dataset_zone_3_preprocessed.csv"
REP_DIR = ROOT / "reports"
EDA_DIR = REP_DIR / "eda"

ZONES = [1, 2, 4, 5]

FEATURE_CATALOG = [
    {
        "category": "1. Toprak Ölçümleri",
        "items": [
            {"name": "soil_moisture", "type": "float64", "desc": "Toprak hacimsel/yüzdesel nem oranı (%). Ana hedef değişkenimizin temelidir."},
            {"name": "ec", "type": "float64", "desc": "Toprak Elektriksel İletkenliği (Electrical Conductivity, µS/cm*). Tuzluluk ve gübreleme (fertigation) göstergesidir."},
            {"name": "ph", "type": "float64", "desc": "Toprak pH değeri (asitlik/bazlık düzeyi). Besin alımı ve gübreleme etkilerini yansıtır."},
            {"name": "soil_temperature_0-7cm", "type": "float64", "desc": "0–7 cm yüzey katmanı toprak sıcaklığı (°C). (Bölgeler arası ortak çevresel kaynak)"},
            {"name": "soil_temperature_7-18cm", "type": "float64", "desc": "7–18 cm kök bölgesi toprak sıcaklığı (°C). (Bölgeler arası ortak çevresel kaynak)"},
        ],
    },
    {
        "category": "2. Hava Durumu (Ortak Çevresel Kaynak)",
        "items": [
            {"name": "weather_temp", "type": "float64", "desc": "Hava sıcaklığı (°C). Buharlaşma ve terleme (evapotranspirasyon) hızını etkiler."},
            {"name": "weather_humidity", "type": "float64", "desc": "Atmosferik bağıl nem (%)."},
            {"name": "weather_rain", "type": "float64", "desc": "Yağış miktarı (ham birim/kayıt; %90–92 oranında sıfır değerlidir)."},
            {"name": "weather_pressure", "type": "float64", "desc": "Atmosferik basınç (hPa)."},
            {"name": "weather_wind_speed", "type": "float64", "desc": "Rüzgâr hızı (ham birim)."},
            {"name": "weather_radiation", "type": "float64", "desc": "Güneş radyasyonu (W/m²*). Gün içi fotosentez ve buharlaşma enerjisini gösterir."},
        ],
    },
    {
        "category": "3. Sulama ve Aktüatör Kayıtları",
        "items": [
            {"name": "irrigation_duration_minutes", "type": "int64", "desc": "İlgili 10 dakikalık zaman dilimindeki aktif sulama süresi (0–10 dakika)."},
            {"name": "water_vol_past_4h", "type": "float64", "desc": "Son 4 saatteki tahmini sulama hacmi (L); süre × varsayılan 1,1 L/dk ile yeniden yapılandırılmıştır (doğrudan debi ölçümü değildir)."},
        ],
    },
    {
        "category": "4. Zaman Özellikleri",
        "items": [
            {"name": "ts", "type": "datetime64[ns]", "desc": "Ölçüm zaman damgası (nominal 10 dakikalık aralıklarla, düzensiz boşluklar içerir)."},
            {"name": "hour", "type": "int64", "desc": "Günün saati (0–23)."},
            {"name": "day", "type": "int64", "desc": "Ayın günü (1–31)."},
            {"name": "month", "type": "int64", "desc": "Yılın ayı (2–9; Şubat–Eylül dönemi)."},
            {"name": "day_period", "type": "int64", "desc": "Günün zaman dilimi kodu (0–3)."},
            {"name": "quarter", "type": "int64", "desc": "Yılın çeyreği (1–3)."},
        ],
    },
    {
        "category": "5. Veri Kalitesi Göstergeleri (Quality Flags)",
        "items": [
            {"name": "ec_flag", "type": "int64", "desc": "EC kalite bayrağı: 0=Orijinal geçerli, 1=Onaylı hatalı (NaN), 2=Kısa boşluk enterpolasyonu, 3=Şüpheli ancak korunmuş."},
            {"name": "ph_flag", "type": "int64", "desc": "pH kalite bayrağı: 0=Orijinal geçerli, 1=Onaylı hatalı (NaN), 2=Kısa boşluk enterpolasyonu (≤30 dk), 3=Şüpheli ancak korunmuş."},
            {"name": "soil_moisture_flag", "type": "int64", "desc": "Toprak nemi kalite bayrağı: 0=Orijinal geçerli, 1=Onaylı hatalı (NaN), 3=Şüpheli ancak korunmuş kuru toprak 0,0."},
            {"name": "ec_zero_kept_flag", "type": "int64", "desc": "Kısa süreli EC=0 kaydı olarak korunan gözlemler için 1 (Bölge 2'de 55 kayıt)."},
            {"name": "sm_zero_kept_flag", "type": "int64", "desc": "Makul kuru toprak 0,0 okuması olarak korunan gözlemler için 1 (Bölge 5'te 5 kayıt)."},
            {"name": "gap_prev_min", "type": "float64", "desc": "Bir önceki gözlemle arasındaki gerçek zaman farkı (dakika). İlk satırda NaN'dır."},
            {"name": "long_missing_period_flag", "type": "int64", "desc": "Önceki boşluk >30 dk veya ≥6 ardışık NaN kesintisi içindeyse 1."},
        ],
    },
]


@lru_cache(maxsize=1)
def _load_cleaned_dfs() -> dict:
    return {z: pd.read_csv(CLEAN_DIR / f"zone_{z}_cleaned.csv", parse_dates=["ts"]) for z in ZONES}


def _clean_records(df: pd.DataFrame) -> list:
    return json.loads(df.to_json(orient="records"))


def get_overview_data() -> dict:
    dfs = _load_cleaned_dfs()
    z3_rows = 0
    if ARCHIVE_Z3.exists():
        with open(ARCHIVE_Z3, "r", encoding="utf-8") as f:
            z3_rows = sum(1 for _ in f) - 1

    zone_stats = []
    total_rows = 0
    for z, df in dfs.items():
        total_rows += len(df)
        dt = df["ts"].diff().dt.total_seconds() / 60.0
        zone_stats.append({
            "zone": z,
            "rows": len(df),
            "columns": len(df.columns),
            "ts_start": str(df["ts"].min()),
            "ts_end": str(df["ts"].max()),
            "active_days": int(df["ts"].dt.date.nunique()),
            "pct_10min_intervals": round(float((dt == 10).mean() * 100), 1),
            "gaps_over_30min": int((dt > 30).sum()),
        })

    dtypes_summary = dfs[1].dtypes.astype(str).value_counts().to_dict()
    miss_df = pd.read_csv(REP_DIR / "cleaned_missing_values_summary.csv")
    miss_nonzero = miss_df[miss_df["missing_after"] > 0].copy()
    gap_df = pd.read_csv(REP_DIR / "timestamp_gap_summary.csv")

    # Kalite bayrağı özetleri
    flag_summary = []
    for z, df in dfs.items():
        flag_summary.append({
            "zone": z,
            "ec_invalid_nan": int((df["ec_flag"] == 1).sum()),
            "ec_kept_suspicious": int((df["ec_flag"] == 3).sum()),
            "ph_invalid_nan": int((df["ph_flag"] == 1).sum()),
            "ph_interpolated": int((df["ph_flag"] == 2).sum()),
            "ph_kept_suspicious": int((df["ph_flag"] == 3).sum()),
            "sm_invalid_nan": int((df["soil_moisture_flag"] == 1).sum()),
            "sm_kept_suspicious": int((df["soil_moisture_flag"] == 3).sum()),
            "long_missing_flagged": int((df["long_missing_period_flag"] == 1).sum()),
        })

    return {
        "dataset_info": {
            "name": "Akıllı Sulama Sistemi Çok Bölgeli Sensör ve Hava Durumu Veri Seti",
            "source_files": [f"data/processed/cleaned/zone_{z}_cleaned.csv" for z in ZONES],
            "purpose": "Tarımsal sulama kararlarını ve 24 saatlik gelecek toprak nemi tahminini desteklemek için çok bölgeli toprak, sulama ve meteoroloji verilerinin analizi.",
            "collection_period": f"{min(z['ts_start'] for z in zone_stats)[:10]} – {max(z['ts_end'] for z in zone_stats)[:10]} (2025 yılı, Şubat–Eylül dönemi)",
            "location_note": "Ham veri şemasında coğrafi koordinat veya istasyon adı yer almamaktadır; dört bölgenin aynı meteoroloji ve toprak sıcaklığı kaynağını paylaştığı doğrulanmıştır.",
            "active_zones": ZONES,
            "excluded_zone": {
                "zone": 3,
                "rows": z3_rows,
                "reason": "Yalnızca 1.118 satır içerdiği ve uzun dönemli zaman serisi analizleri için yetersiz kapsama sahip olduğu için aktif analizden çıkarılarak data/archive/excluded_zone_3/ dizinine arşivlenmiştir.",
            },
            "total_rows": total_rows,
            "columns_per_zone": len(dfs[1].columns),
            "sampling_frequency": "Nominal 10 dakika (aralıkların %86,5–92,2'si tam 10 dk; ancak her bölgede 389–777 adet >30 dk veri kesintisi mevcuttur).",
            "dtypes_summary": dtypes_summary,
        },
        "zone_stats": zone_stats,
        "feature_catalog": FEATURE_CATALOG,
        "data_quality": {
            "missing_summary": _clean_records(miss_nonzero),
            "gap_summary": _clean_records(gap_df),
            "flag_summary": flag_summary,
            "highlights": [
                {"label": "Bölge 2 EC Eksikliği", "value": "%32,92", "detail": "3.927 kayıt (23 Ağustos sonrası sensör kesintisi; 55 kısa sıfır ise korunup bayraklandı)."},
                {"label": "Bölge 5 EC Eksikliği", "value": "%19,95", "detail": "2.357 kayıt (31 bozuk başlangıç çerçevesi + 2.326 Eylül kesintisi)."},
                {"label": "Bölge 5 Toprak Nemi Eksikliği", "value": "%3,73", "detail": "441 kayıt (31 bozuk çerçeve + 410 arıza sıfırı; 5 kuru toprak 0,0 okuması korundu)."},
                {"label": "Bölge 5 pH Eksikliği", "value": "%0,28", "detail": "33 kayıt (31 bozuk çerçeve + 2 Temmuz tarihli 0,006–0,012 artığı; 12 düşük pH 3,0–3,4 korundu)."},
            ],
        },
    }


def get_phase1_data() -> dict:
    desc = pd.read_csv(EDA_DIR / "phase_1/descriptive_stats_per_zone.csv")
    comp = pd.read_csv(EDA_DIR / "phase_1/zone_comparison.csv")
    tgt = pd.read_csv(EDA_DIR / "phase_1/target_descriptive_stats.csv")
    return {
        "descriptive_stats": _clean_records(desc),
        "zone_comparison": _clean_records(comp),
        "target_stats": _clean_records(tgt),
    }


def get_phase2_data(zone: int = 1, feature: str = "soil_moisture") -> dict:
    if zone not in ZONES:
        zone = 1
    dist_df = pd.read_csv(EDA_DIR / "phase_2/distribution_statistics.csv")
    skew_df = pd.read_csv(EDA_DIR / "phase_2/skewness_summary.csv")
    kurt_df = pd.read_csv(EDA_DIR / "phase_2/kurtosis_summary.csv")

    valid_vars = dist_df["variable"].unique().tolist()
    if feature not in valid_vars:
        feature = "soil_moisture"

    dfs = _load_cleaned_dfs()
    s = dfs[zone][feature].dropna()
    zero_pct = round(float((s == 0).mean() * 100), 2) if len(s) else 0.0

    # Histogram + KDE (yalnızca geçerli gözlemler)
    counts, edges = np.histogram(s.values, bins=30)
    centers = ((edges[:-1] + edges[1:]) / 2.0).round(3).tolist()
    hist_counts = counts.tolist()

    kde_x, kde_y = [], []
    if s.nunique() >= 10 and s.std() > 0 and zero_pct <= 75:
        grid = np.linspace(float(s.min()), float(s.max()), 80)
        kde_vals = gaussian_kde(s.values)(grid)
        kde_x = np.round(grid, 3).tolist()
        kde_y = np.round(kde_vals, 5).tolist()

    # Bölgeler arası kutu özeti (min, q1, median, q3, max, whiskers, outliers)
    box_summary = []
    for z in ZONES:
        sz = dfs[z][feature].dropna()
        q1_val = float(sz.quantile(0.25))
        q3_val = float(sz.quantile(0.75))
        iqr_val = q3_val - q1_val
        min_val = float(sz.min())
        max_val = float(sz.max())
        lw = max(min_val, q1_val - 1.5 * iqr_val)
        uw = min(max_val, q3_val + 1.5 * iqr_val)
        outlier_n = int(((sz < lw) | (sz > uw)).sum())
        box_summary.append({
            "zone": z,
            "n": int(len(sz)),
            "min": round(min_val, 3),
            "q1": round(q1_val, 3),
            "median": round(float(sz.median()), 3),
            "q3": round(q3_val, 3),
            "max": round(max_val, 3),
            "mean": round(float(sz.mean()), 3),
            "iqr": round(iqr_val, 3),
            "lower_whisker": round(lw, 3),
            "upper_whisker": round(uw, 3),
            "outlier_count": outlier_n,
        })

    # Sıfır yığılmalı sulama ve yağış doğrulaması
    zero_inflation = []
    for z in ZONES:
        irr = dfs[z]["irrigation_duration_minutes"].dropna()
        rain = dfs[z]["weather_rain"].dropna()
        zero_inflation.append({
            "zone": z,
            "irrigation_zero_pct": round(float((irr == 0).mean() * 100), 2),
            "rain_zero_pct": round(float((rain == 0).mean() * 100), 2),
        })

    return {
        "selected_zone": zone,
        "selected_feature": feature,
        "valid_features": valid_vars,
        "histogram": {"centers": centers, "counts": hist_counts, "zero_pct": zero_pct, "n_valid": int(len(s))},
        "kde": {"x": kde_x, "y": kde_y},
        "box_summary": box_summary,
        "zero_inflation": zero_inflation,
        "distribution_stats": _clean_records(dist_df),
        "skewness_summary": _clean_records(skew_df),
        "kurtosis_summary": _clean_records(kurt_df),
    }


def get_phase3_data(zone: int = 1, method: str = "pearson") -> dict:
    if zone not in ZONES:
        zone = 1
    if method not in ("pearson", "spearman"):
        method = "pearson"

    p_df = pd.read_csv(EDA_DIR / "phase_3/pearson_correlations_by_zone.csv")
    s_df = pd.read_csv(EDA_DIR / "phase_3/spearman_correlations_by_zone.csv")
    sm_df = pd.read_csv(EDA_DIR / "phase_3/soil_moisture_correlations.csv")

    features = [
        "soil_moisture", "ec", "ph", "irrigation_duration_minutes",
        "soil_temperature_0-7cm", "soil_temperature_7-18cm",
        "weather_temp", "weather_humidity", "weather_rain",
        "weather_pressure", "weather_wind_speed", "weather_radiation",
    ]
    labels = {
        "soil_moisture": "Toprak Nemi",
        "ec": "EC",
        "ph": "pH",
        "irrigation_duration_minutes": "Sulama Süresi",
        "soil_temperature_0-7cm": "Toprak Sıc. 0-7",
        "soil_temperature_7-18cm": "Toprak Sıc. 7-18",
        "weather_temp": "Hava Sıcaklığı",
        "weather_humidity": "Bağıl Nem",
        "weather_rain": "Yağış",
        "weather_pressure": "Basınç",
        "weather_wind_speed": "Rüzgâr",
        "weather_radiation": "Radyasyon",
    }

    src = p_df if method == "pearson" else s_df
    val_col = "pearson_r" if method == "pearson" else "spearman_rho"
    sub = src[src["zone"] == zone]

    n = len(features)
    matrix = [[1.0 if i == j else None for j in range(n)] for i in range(n)]
    counts = [[None for _ in range(n)] for _ in range(n)]
    idx_map = {f: i for i, f in enumerate(features)}
    for _, r in sub.iterrows():
        i, j = idx_map[r["var_1"]], idx_map[r["var_2"]]
        val = float(r[val_col])
        cnt = int(r["n_obs"])
        matrix[i][j] = val
        matrix[j][i] = val
        counts[i][j] = cnt
        counts[j][i] = cnt

    return {
        "selected_zone": zone,
        "selected_method": method,
        "features": features,
        "labels": [labels[f] for f in features],
        "matrix": matrix,
        "counts": counts,
        "soil_moisture_correlations": _clean_records(sm_df),
    }


def get_phase4_data(zone: int = 4) -> dict:
    if zone not in ZONES:
        zone = 4

    hourly_df = pd.read_csv(EDA_DIR / "phase_4/daily_hourly_profile.csv")
    weekly_df = pd.read_csv(EDA_DIR / "phase_4/weekly_trends.csv")
    irr_df = pd.read_csv(EDA_DIR / "phase_4/irrigation_event_response.csv")
    rain_df = pd.read_csv(EDA_DIR / "phase_4/rain_event_response.csv")
    lag_df = pd.read_csv(EDA_DIR / "phase_4/lag_correlations.csv")

    # Seçili bölge için günlük (gerçek veri boşluklarını koruyan) zaman serisi özeti
    dfs = _load_cleaned_dfs()
    df = dfs[zone]
    daily = df.assign(day_date=df["ts"].dt.floor("D")).groupby("day_date").agg(
        mean_sm=("soil_moisture", "mean"),
        min_sm=("soil_moisture", "min"),
        max_sm=("soil_moisture", "max"),
        total_irr=("irrigation_duration_minutes", "sum"),
        total_rain=("weather_rain", "sum"),
    ).reset_index()

    # Veri bulunmayan takvim günlerini null bırak (boşlukları yapay olarak birleştirme)
    full_days = pd.date_range(daily["day_date"].min(), daily["day_date"].max(), freq="D")
    daily = daily.set_index("day_date").reindex(full_days).reset_index().rename(columns={"index": "day_date"})
    daily["day_str"] = daily["day_date"].dt.strftime("%Y-%m-%d")

    return {
        "selected_zone": zone,
        "daily_series": {
            "dates": daily["day_str"].tolist(),
            "mean_sm": [None if pd.isna(v) else round(float(v), 2) for v in daily["mean_sm"]],
            "total_irr": [None if pd.isna(v) else int(v) for v in daily["total_irr"]],
            "total_rain": [None if pd.isna(v) else round(float(v), 2) for v in daily["total_rain"]],
        },
        "hourly_profile": _clean_records(hourly_df),
        "weekly_trends": _clean_records(weekly_df),
        "irrigation_response": _clean_records(irr_df),
        "rain_response": _clean_records(rain_df),
        "lag_correlations": _clean_records(lag_df),
    }
