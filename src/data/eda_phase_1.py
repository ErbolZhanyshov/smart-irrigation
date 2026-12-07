"""EDA Phase 1: Descriptive Statistical Analysis (read-only on cleaned datasets)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
CLEAN_DIR = ROOT / "data/processed/cleaned"
TARGET_DIR = ROOT / "data/processed"
OUT_CSV = ROOT / "reports/eda/phase_1"
OUT_FIG = ROOT / "reports/figures/eda/phase_1"
OUT_CSV.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)

ZONES = [1, 2, 4, 5]
MEASUREMENT_COLS = [
    "soil_moisture",
    "soil_temperature_0-7cm",
    "soil_temperature_7-18cm",
    "ec",
    "ph",
    "weather_temp",
    "weather_humidity",
    "weather_rain",
    "weather_pressure",
    "weather_wind_speed",
    "weather_radiation",
    "irrigation_duration_minutes",
    "water_vol_past_4h",
]


def main():
    dfs = {z: pd.read_csv(CLEAN_DIR / f"zone_{z}_cleaned.csv", parse_dates=["ts"]) for z in ZONES}
    tgts = {z: pd.read_csv(TARGET_DIR / f"zone_{z}_targets.csv", parse_dates=["ts"]) for z in ZONES}

    # 1. General dataset information
    info_rows = []
    for z, df in dfs.items():
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        non_num_cols = [c for c in df.columns if c not in num_cols]
        total_cells = len(df) * len(df.columns)
        total_miss = int(df.isna().sum().sum())
        info_rows.append({
            "zone": z,
            "rows": len(df),
            "columns": len(df.columns),
            "numerical_cols": len(num_cols),
            "non_numerical_cols": len(non_num_cols),
            "total_missing_cells": total_miss,
            "total_missing_pct": round(100 * total_miss / total_cells, 3),
            "duplicate_rows": int(df.duplicated().sum()),
            "ts_start": str(df["ts"].min()),
            "ts_end": str(df["ts"].max()),
            "unique_timestamps": int(df["ts"].nunique()),
        })
    info_df = pd.DataFrame(info_rows)
    info_df.to_csv(OUT_CSV / "general_info.csv", index=False)

    # 2. Descriptive statistics for continuous/sensor numerical features
    stat_rows = []
    for z, df in dfs.items():
        for col in MEASUREMENT_COLS:
            s = df[col].dropna()
            stat_rows.append({
                "zone": z,
                "feature": col,
                "valid_count": int(len(s)),
                "missing_count": int(df[col].isna().sum()),
                "missing_pct": round(100 * df[col].isna().mean(), 2),
                "mean": round(float(s.mean()), 3),
                "median": round(float(s.median()), 3),
                "std": round(float(s.std()), 3),
                "min": round(float(s.min()), 3),
                "q1": round(float(s.quantile(0.25)), 3),
                "q3": round(float(s.quantile(0.75)), 3),
                "max": round(float(s.max()), 3),
                "iqr": round(float(s.quantile(0.75) - s.quantile(0.25)), 3),
            })
    stats_df = pd.DataFrame(stat_rows)
    stats_df.to_csv(OUT_CSV / "descriptive_stats_per_zone.csv", index=False)

    # Separate target descriptive stats (for reference only)
    tgt_rows = []
    for z, t in tgts.items():
        s = t["target_sm_24h_point"].dropna()
        tgt_rows.append({
            "zone": z,
            "target": "target_sm_24h_point",
            "valid_count": int(len(s)),
            "missing_count": int(t["target_sm_24h_point"].isna().sum()),
            "mean": round(float(s.mean()), 3),
            "median": round(float(s.median()), 3),
            "std": round(float(s.std()), 3),
            "min": round(float(s.min()), 3),
            "q1": round(float(s.quantile(0.25)), 3),
            "q3": round(float(s.quantile(0.75)), 3),
            "max": round(float(s.max()), 3),
        })
    pd.DataFrame(tgt_rows).to_csv(OUT_CSV / "target_descriptive_stats.csv", index=False)

    # 3. Zone comparison table
    comp_rows = []
    for z, df in dfs.items():
        sm = df["soil_moisture"].dropna()
        ec = df["ec"].dropna()
        ph = df["ph"].dropna()
        wt = df["weather_temp"].dropna()
        st = df["soil_temperature_0-7cm"].dropna()
        rn = df["weather_rain"].dropna()
        ir = df["irrigation_duration_minutes"].dropna()
        ir_pos = ir[ir > 0]
        comp_rows.append({
            "zone": f"Zone {z}",
            "sm_valid_n": len(sm),
            "avg_soil_moisture": round(float(sm.mean()), 2),
            "median_soil_moisture": round(float(sm.median()), 2),
            "ec_valid_n": len(ec),
            "avg_ec": round(float(ec.mean()), 2),
            "ph_valid_n": len(ph),
            "avg_ph": round(float(ph.mean()), 2),
            "temp_valid_n": len(wt),
            "avg_air_temp_shared": round(float(wt.mean()), 2),
            "avg_soil_temp_0_7_shared": round(float(st.mean()), 2),
            "avg_rain_shared": round(float(rn.mean()), 4),
            "rain_events_n": int((rn > 0).sum()),
            "avg_irr_duration_all_min": round(float(ir.mean()), 3),
            "irr_events_n": int(len(ir_pos)),
            "total_irr_minutes": int(ir.sum()),
            "avg_irr_when_active_min": round(float(ir_pos.mean()), 2) if len(ir_pos) else 0.0,
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(OUT_CSV / "zone_comparison.csv", index=False)

    # 4. Visualizations (6 figures)
    sns.set_theme(style="whitegrid")
    all_df = pd.concat([df.assign(Zone=f"Bölge {z}") for z, df in dfs.items()], ignore_index=True)
    order = [f"Bölge {z}" for z in ZONES]
    pal = "Set2"

    # Fig 1: Soil moisture comparison (boxplot + mean/median bar)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.boxplot(data=all_df, x="Zone", y="soil_moisture", order=order, hue="Zone", legend=False, palette=pal, ax=axes[0], flierprops=dict(markersize=2, alpha=0.35))
    axes[0].set_title("Bölgelere Göre Toprak Nemi Dağılımı")
    axes[0].set_ylabel("Toprak Nemi (%)")
    axes[0].set_xlabel("")
    m_sm = comp_df.melt(id_vars="zone", value_vars=["avg_soil_moisture", "median_soil_moisture"], var_name="Metric", value_name="Value")
    m_sm["Metric"] = m_sm["Metric"].replace({"avg_soil_moisture": "Ortalama (Mean)", "median_soil_moisture": "Medyan (Median)"})
    sns.barplot(data=m_sm, x="zone", y="Value", hue="Metric", ax=axes[1], palette="Paired")
    axes[1].set_title("Bölgelere Göre Ortalama ve Medyan Toprak Nemi")
    axes[1].set_ylabel("Toprak Nemi (%)")
    axes[1].set_xlabel("")
    for p in axes[1].patches:
        if p.get_height() > 0:
            axes[1].annotate(f"{p.get_height():.1f}", (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom", fontsize=8)
    fig.suptitle("Aşama 1 – Bölgeler Arası Toprak Nemi Betimsel Karşılaştırması", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "01_soil_moisture_comparison.png", dpi=130)
    plt.close(fig)

    # Fig 2: EC comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.boxplot(data=all_df, x="Zone", y="ec", order=order, hue="Zone", legend=False, palette=pal, ax=axes[0], flierprops=dict(markersize=2, alpha=0.35))
    axes[0].set_title("EC Dağılımı (Yalnızca Geçerli Gözlemler)")
    axes[0].set_ylabel("Elektriksel İletkenlik (EC, µS/cm)")
    axes[0].set_xlabel("")
    sns.barplot(data=comp_df, x="zone", y="avg_ec", hue="zone", legend=False, palette=pal, ax=axes[1])
    axes[1].set_title("Bölgelere Göre Ortalama EC (Geçerli n: B1=9531, B2=8002, B4=12676, B5=9457)")
    axes[1].set_ylabel("Ortalama EC (µS/cm)")
    axes[1].set_xlabel("")
    for p in axes[1].patches:
        axes[1].annotate(f"{p.get_height():.1f}", (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom", fontsize=8)
    fig.suptitle("Aşama 1 – Bölgeler Arası Elektriksel İletkenlik (EC) Karşılaştırması", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "02_ec_comparison.png", dpi=130)
    plt.close(fig)

    # Fig 3: pH comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.boxplot(data=all_df, x="Zone", y="ph", order=order, hue="Zone", legend=False, palette=pal, ax=axes[0], flierprops=dict(markersize=2, alpha=0.35))
    axes[0].set_title("Bölgelere Göre Toprak pH Dağılımı")
    axes[0].set_ylabel("pH")
    axes[0].set_xlabel("")
    sns.barplot(data=comp_df, x="zone", y="avg_ph", hue="zone", legend=False, palette=pal, ax=axes[1])
    axes[1].set_title("Bölgelere Göre Ortalama Toprak pH")
    axes[1].set_ylabel("Ortalama pH")
    axes[1].set_xlabel("")
    axes[1].set_ylim(0, 8.5)
    for p in axes[1].patches:
        axes[1].annotate(f"{p.get_height():.2f}", (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom", fontsize=8)
    fig.suptitle("Aşama 1 – Bölgeler Arası Toprak pH Karşılaştırması", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "03_ph_comparison.png", dpi=130)
    plt.close(fig)

    # Fig 4: Temperature comparison (Air Temp + Soil Temp 0-7cm, noting shared source)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    t_melt = all_df.melt(id_vars="Zone", value_vars=["weather_temp", "soil_temperature_0-7cm", "soil_temperature_7-18cm"],
                         var_name="Sensor", value_name="Temp_C")
    sns.boxplot(data=t_melt, x="Zone", y="Temp_C", hue="Sensor", order=order, ax=axes[0], flierprops=dict(markersize=1.5, alpha=0.3))
    axes[0].set_title("Hava ve Toprak Sıcaklığı Dağılımları (Ortak Kaynak)")
    axes[0].set_ylabel("Sıcaklık (°C)")
    axes[0].set_xlabel("")
    axes[0].legend(fontsize=8)
    tm_bar = comp_df.melt(id_vars="zone", value_vars=["avg_air_temp_shared", "avg_soil_temp_0_7_shared"], var_name="Type", value_name="Mean_C")
    tm_bar["Type"] = tm_bar["Type"].replace({"avg_air_temp_shared": "Hava Sıcaklığı", "avg_soil_temp_0_7_shared": "Toprak Sıcaklığı (0-7cm)"})
    sns.barplot(data=tm_bar, x="zone", y="Mean_C", hue="Type", ax=axes[1], palette="coolwarm")
    axes[1].set_title("Bölgelere Göre Ortalama Sıcaklık (Kapsam Aralığına Göre Değişir)")
    axes[1].set_ylabel("Ortalama Sıcaklık (°C)")
    axes[1].set_xlabel("")
    for p in axes[1].patches:
        if p.get_height() > 0:
            axes[1].annotate(f"{p.get_height():.1f}", (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom", fontsize=8)
    fig.suptitle("Aşama 1 – Bölgeler Arası Sıcaklık Karşılaştırması (Ortak Hava/Toprak Kaynağı)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "04_temperature_comparison.png", dpi=130)
    plt.close(fig)

    # Fig 5: Rainfall comparison (mean + positive rain event count, noting shared source)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.barplot(data=comp_df, x="zone", y="avg_rain_shared", hue="zone", legend=False, palette=pal, ax=axes[0])
    axes[0].set_title("Kayıt Başına Ortalama Yağış (Ortak Kaynak)")
    axes[0].set_ylabel("Ortalama Yağış (ham birim/kayıt)")
    axes[0].set_xlabel("")
    for p in axes[0].patches:
        axes[0].annotate(f"{p.get_height():.4f}", (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom", fontsize=8)
    rain_pos = all_df[all_df["weather_rain"] > 0]
    sns.boxplot(data=rain_pos, x="Zone", y="weather_rain", order=order, hue="Zone", legend=False, palette=pal, ax=axes[1], flierprops=dict(markersize=2, alpha=0.35))
    axes[1].set_title("Yağışlı Anlarda Yağış Dağılımı (Yağış > 0)")
    axes[1].set_ylabel("Yağış (ham birim/kayıt)")
    axes[1].set_xlabel("")
    fig.suptitle("Aşama 1 – Bölgeler Arası Yağış Karşılaştırması (Ortak Hava Kaynağı)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "05_rainfall_comparison.png", dpi=130)
    plt.close(fig)

    # Fig 6: Irrigation duration comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.barplot(data=comp_df, x="zone", y="total_irr_minutes", hue="zone", legend=False, palette=pal, ax=axes[0])
    axes[0].set_title("Bölgelere Göre Toplam Kayıtlı Sulama Süresi")
    axes[0].set_ylabel("Toplam Sulama Süresi (dakika)")
    axes[0].set_xlabel("")
    for p in axes[0].patches:
        axes[0].annotate(f"{int(p.get_height()):,}", (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom", fontsize=8)
    irr_pos = all_df[all_df["irrigation_duration_minutes"] > 0]
    sns.boxplot(data=irr_pos, x="Zone", y="irrigation_duration_minutes", order=order, hue="Zone", legend=False, palette=pal, ax=axes[1])
    axes[1].set_title("Aktif Olduğunda Sulama Süresi (> 0 dk)")
    axes[1].set_ylabel("Kayıt Başına Süre (dakika)")
    axes[1].set_xlabel("")
    fig.suptitle("Aşama 1 – Bölgeler Arası Sulama Süresi Karşılaştırması", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "06_irrigation_duration_comparison.png", dpi=130)
    plt.close(fig)

    print("=== GENERAL INFO ===")
    print(info_df.to_string(index=False))
    print("\n=== ZONE COMPARISON ===")
    print(comp_df.to_string(index=False))
    print("\n=== TARGET STATS ===")
    print(pd.DataFrame(tgt_rows).to_string(index=False))


if __name__ == "__main__":
    main()
