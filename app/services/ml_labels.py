"""Central Turkish display-label mapping for Machine Learning web UI.

Technical identifiers (dataset keys, experiment IDs, feature names, target names)
remain unchanged in backend logic and APIs; this module provides user-friendly
Turkish labels for presentation.
"""
from __future__ import annotations

DATASET_DISPLAY_LABELS = {
    "zone_1": "Bölge 1 — Açık Alanda Domates",
    "zone_2": "Bölge 2 — Açık Alanda Domates",
    "zone_4": "Bölge 4 — Saksıda Kabak",
    "zone_5": "Bölge 5 — Yaban Mersini",
    "combined_all_zones": "Birleşik Model — Tüm Aktif Bölgeler",
}

DATASET_SHORT_LABELS = {
    "zone_1": "Bölge 1",
    "zone_2": "Bölge 2",
    "zone_4": "Bölge 4",
    "zone_5": "Bölge 5",
    "combined_all_zones": "Birleşik Model",
}

EC_MODE_LABELS = {
    "with_ec": "EC Dahil",
    "without_ec": "EC Hariç",
}

FEATURE_DISPLAY_LABELS = {
    "soil_moisture": "Mevcut Toprak Nemi (%)",
    "soil_temperature_0-7cm": "Toprak Sıcaklığı (0–7 cm)",
    "soil_temperature_7-18cm": "Toprak Sıcaklığı (7–18 cm)",
    "ph": "Toprak pH Değeri",
    "ec": "Elektriksel İletkenlik (EC)",
    "weather_temp": "Hava Sıcaklığı",
    "weather_humidity": "Bağıl Hava Nemi",
    "weather_rain": "Anlık Yağış (10 dk)",
    "weather_pressure": "Atmosfer Basıncı",
    "weather_wind_speed": "Rüzgâr Hızı",
    "weather_radiation": "Güneş Radyasyonu",
    "irrigation_duration_minutes": "Anlık Sulama Süresi (dk)",
    "hour": "Günün Saati",
    "dayofweek": "Haftanın Günü",
    "month": "Ay",
    "dayofyear": "Yılın Günü",
    "hour_sin": "Saat Döngüsü (Sinüs)",
    "hour_cos": "Saat Döngüsü (Kosinüs)",
    "dow_sin": "Hafta Döngüsü (Sinüs)",
    "dow_cos": "Hafta Döngüsü (Kosinüs)",
    "doy_sin": "Mevsim Döngüsü (Sinüs)",
    "doy_cos": "Mevsim Döngüsü (Kosinüs)",
    "sm_lag_1h": "1 Saat Önceki Toprak Nemi",
    "sm_lag_3h": "3 Saat Önceki Toprak Nemi",
    "sm_lag_6h": "6 Saat Önceki Toprak Nemi",
    "sm_lag_12h": "12 Saat Önceki Toprak Nemi",
    "sm_lag_24h": "24 Saat Önceki Toprak Nemi",
    "sm_diff_1h": "Son 1 Saatteki Nem Değişimi",
    "sm_diff_3h": "Son 3 Saatteki Nem Değişimi",
    "sm_diff_6h": "Son 6 Saatteki Nem Değişimi",
    "sm_diff_12h": "Son 12 Saatteki Nem Değişimi",
    "sm_diff_24h": "Son 24 Saatteki Nem Değişimi",
    "sm_roll_mean_3h": "Son 3 Saat Ortalama Toprak Nemi",
    "sm_roll_std_3h": "Son 3 Saat Nem Değişkenliği",
    "sm_roll_mean_6h": "Son 6 Saat Ortalama Toprak Nemi",
    "sm_roll_std_6h": "Son 6 Saat Nem Değişkenliği",
    "sm_roll_mean_24h": "Son 24 Saat Ortalama Toprak Nemi",
    "sm_roll_std_24h": "Son 24 Saat Nem Değişkenliği",
    "irr_min_past_1h": "Son 1 Saatteki Toplam Sulama (dk)",
    "irr_min_past_4h": "Son 4 Saatteki Toplam Sulama (dk)",
    "irr_min_past_24h": "Son 24 Saatteki Toplam Sulama (dk)",
    "rain_sum_past_1h": "Son 1 Saatteki Toplam Yağış",
    "rain_sum_past_6h": "Son 6 Saatteki Toplam Yağış",
    "rain_sum_past_24h": "Son 24 Saatteki Toplam Yağış",
    "temp_roll_mean_24h": "Son 24 Saat Ortalama Hava Sıcaklığı",
    "humidity_roll_mean_24h": "Son 24 Saat Ortalama Hava Nemi",
    "radiation_roll_mean_24h": "Son 24 Saat Ortalama Güneş Radyasyonu",
    "hours_since_last_irrigation": "Son Sulamadan Bu Yana Geçen Süre (Saat)",
    "hours_since_last_rain": "Son Yağıştan Bu Yana Geçen Süre (Saat)",
    "zone_id_1": "Bölge 1 Göstergesi (Domates)",
    "zone_id_2": "Bölge 2 Göstergesi (Domates)",
    "zone_id_4": "Bölge 4 Göstergesi (Kabak)",
    "zone_id_5": "Bölge 5 Göstergesi (Yaban Mersini)",
    "target_sm_24h_point": "24 Saat Sonraki Gerçek Toprak Nemi",
}


def get_experiment_display_label(dataset: str, ec_mode: str) -> str:
    """Return readable Turkish label such as 'Bölge 1 — EC Dahil'."""
    ds_short = DATASET_SHORT_LABELS.get(dataset, dataset)
    ec_label = EC_MODE_LABELS.get(ec_mode, ec_mode)
    return f"{ds_short} — {ec_label}"


def get_feature_display_label(transformed_name: str) -> str:
    """Strip sklearn ColumnTransformer prefixes and return Turkish display label."""
    raw = str(transformed_name)
    for prefix in ("num__", "cat__"):
        if raw.startswith(prefix):
            raw = raw[len(prefix):]
            break
    return FEATURE_DISPLAY_LABELS.get(raw, raw)
