"""EDA Aşama 4: Zamansal Analiz (Temporal Analysis) — Yalnızca salt okunur analiz."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
CLEAN_DIR = ROOT / "data/processed/cleaned"
OUT_CSV = ROOT / "reports/eda/phase_4"
OUT_FIG = ROOT / "reports/figures/eda/phase_4"
OUT_CSV.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)

ZONES = [1, 2, 4, 5]
OFFSETS_MIN = [-60, -30, -10, 0, 10, 20, 30, 60, 120, 180, 240, 360]
LAGS_MIN = [0, 10, 30, 60, 120, 240, 360, 720, 1440]
LAG_VARS = ["weather_rain", "irrigation_duration_minutes", "weather_temp", "weather_humidity"]


def with_gap_breaks(df: pd.DataFrame, col: str, max_gap_min: int = 30) -> pd.DataFrame:
    """Uzun zaman boşluklarını çizgiyle birleştirmemek için boşluk öncesine NaN ekler."""
    x = df[["ts", col]].copy()
    big = df["ts"].diff() > pd.Timedelta(minutes=max_gap_min)
    ins = x[big].copy()
    ins[col] = np.nan
    ins["ts"] = ins["ts"] - pd.Timedelta(minutes=1)
    return pd.concat([x, ins]).sort_values("ts")


def event_response(df: pd.DataFrame, event_col: str, zone: int, min_pre_zero_min: int = 60) -> pd.DataFrame:
    """Olay başlangıçları (t0) etrafında gerçek zaman damgalı toprak nemi değişimi."""
    sm_map = df.set_index("ts")["soil_moisture"].to_dict()
    ev_pos = df.loc[df[event_col] > 0, "ts"].values
    ev_set = set(df.loc[df[event_col] > 0, "ts"])

    # İzole başlangıç: önceki min_pre_zero_min içinde başka pozitif olay olmayan t0
    starts = []
    last_pos = None
    for ts in df["ts"]:
        val = df.loc[df["ts"] == ts, event_col].values[0] if False else None
    # Hızlı vektörel filtre
    pos_df = df[df[event_col] > 0][["ts", "soil_moisture"]].copy()
    prev_pos_ts = pos_df["ts"].shift()
    gap_from_prev_event = (pos_df["ts"] - prev_pos_ts).dt.total_seconds() / 60.0
    starts_df = pos_df[gap_from_prev_event.isna() | (gap_from_prev_event > min_pre_zero_min)].copy()

    # Ayrıca t0'da soil_moisture geçerli olmalı
    starts_df = starts_df[starts_df["soil_moisture"].notna()]

    # Her t0 için yalnızca gerçek zaman eşleşmesi bulunan ve t0 ile t0+dt arasında uzun boşluk (>60 dk) olmayanları al
    ts_arr = df["ts"].values.astype("datetime64[m]")
    rows = []
    for offset in OFFSETS_MIN:
        deltas = []
        delta_td = pd.Timedelta(minutes=offset)
        for _, r in starts_df.iterrows():
            t0 = r["ts"]
            sm0 = r["soil_moisture"]
            t1 = t0 + delta_td
            sm1 = sm_map.get(t1, np.nan)
            if pd.isna(sm1):
                continue
            # t0 ile t1 arasındaki gerçek zaman aralığında veri kesintisi (>60 dk) olup olmadığını kontrol et
            lo, hi = (t0, t1) if t0 <= t1 else (t1, t0)
            sub = df[(df["ts"] >= lo) & (df["ts"] <= hi)]["ts"]
            if len(sub) >= 2 and (sub.diff().dt.total_seconds().max() / 60.0) > 60:
                continue
            deltas.append(sm1 - sm0)
        rows.append({
            "zone": zone,
            "event_type": event_col,
            "offset_min": offset,
            "n_events_total": len(starts_df),
            "n_matched": len(deltas),
            "mean_sm_delta": round(float(np.mean(deltas)), 4) if deltas else np.nan,
            "median_sm_delta": round(float(np.median(deltas)), 4) if deltas else np.nan,
            "q25_delta": round(float(np.percentile(deltas, 25)), 4) if deltas else np.nan,
            "q75_delta": round(float(np.percentile(deltas, 75)), 4) if deltas else np.nan,
        })
    return pd.DataFrame(rows)


def compute_lag_correlations(df: pd.DataFrame, zone: int) -> pd.DataFrame:
    """Gerçek zaman damgası (ts - lag) eşleştirmesiyle gecikmeli Pearson/Spearman korelasyonu."""
    base = df.set_index("ts")
    rows = []
    for var in LAG_VARS:
        for lag in LAGS_MIN:
            shifted_ts = df["ts"] - pd.Timedelta(minutes=lag)
            lag_vals = base[var].reindex(shifted_ts).values
            sm_vals = df["soil_moisture"].values
            mask = (~np.isnan(lag_vals)) & (~np.isnan(sm_vals))
            n_obs = int(mask.sum())
            if n_obs >= 30 and np.std(lag_vals[mask]) > 0 and np.std(sm_vals[mask]) > 0:
                r, _ = pearsonr(sm_vals[mask], lag_vals[mask])
                rho, _ = spearmanr(sm_vals[mask], lag_vals[mask])
            else:
                r, rho = np.nan, np.nan
            rows.append({
                "zone": zone,
                "variable": var,
                "lag_min": lag,
                "lag_hours": round(lag / 60.0, 2),
                "n_obs": n_obs,
                "pearson_r": round(float(r), 4) if not np.isnan(r) else np.nan,
                "spearman_rho": round(float(rho), 4) if not np.isnan(rho) else np.nan,
            })
    return pd.DataFrame(rows)


def main():
    dfs = {z: pd.read_csv(CLEAN_DIR / f"zone_{z}_cleaned.csv", parse_dates=["ts"]) for z in ZONES}

    # 1. Günlük (saatlik) ve haftalık eğilimler
    hourly_rows, weekly_rows = [], []
    for z, df in dfs.items():
        h = df.groupby("hour").agg(
            n_obs=("soil_moisture", lambda s: int(s.notna().sum())),
            mean_sm=("soil_moisture", "mean"),
            median_sm=("soil_moisture", "median"),
            mean_temp=("weather_temp", "mean"),
            mean_irr=("irrigation_duration_minutes", "mean"),
        ).reset_index()
        h["zone"] = z
        hourly_rows.append(h)

        iso = df["ts"].dt.isocalendar()
        w = df.assign(iso_week=iso.week.astype(int), week_start=df["ts"].dt.to_period("W").apply(lambda p: p.start_time)).groupby("week_start").agg(
            n_obs=("soil_moisture", lambda s: int(s.notna().sum())),
            mean_sm=("soil_moisture", "mean"),
            median_sm=("soil_moisture", "median"),
            total_rain=("weather_rain", "sum"),
            total_irr_min=("irrigation_duration_minutes", "sum"),
        ).reset_index()
        w["zone"] = z
        weekly_rows.append(w)

    hourly_df = pd.concat(hourly_rows, ignore_index=True)
    weekly_df = pd.concat(weekly_rows, ignore_index=True)
    hourly_df.to_csv(OUT_CSV / "daily_hourly_profile.csv", index=False)
    weekly_df.to_csv(OUT_CSV / "weekly_trends.csv", index=False)

    # 2. Sulama ve Yağış Olay Analizi
    irr_resp = pd.concat([event_response(dfs[z], "irrigation_duration_minutes", z) for z in ZONES], ignore_index=True)
    rain_resp = pd.concat([event_response(dfs[z], "weather_rain", z) for z in ZONES], ignore_index=True)
    irr_resp.to_csv(OUT_CSV / "irrigation_event_response.csv", index=False)
    rain_resp.to_csv(OUT_CSV / "rain_event_response.csv", index=False)

    # 3. Gecikmeli İlişki Analizi
    lag_df = pd.concat([compute_lag_correlations(dfs[z], z) for z in ZONES], ignore_index=True)
    lag_df.to_csv(OUT_CSV / "lag_correlations.csv", index=False)

    # ---------- Görselleştirmeler (Tamamen Türkçe) ----------
    sns.set_theme(style="whitegrid")

    # Grafik 1: Bölge bazında toprak nemi zaman serileri (uzun boşluklar kesik)
    fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
    for ax, z in zip(axes, ZONES):
        x = with_gap_breaks(dfs[z], "soil_moisture")
        ax.plot(x["ts"], x["soil_moisture"], lw=0.65, color="#1f77b4")
        ax.set_ylabel("Nem (%)")
        ax.set_title(f"Bölge {z} – Toprak Nemi Zaman Serisi (Kesintiler >30 dk boşluktur)", fontsize=10)
        ax.set_ylim(-2, 105)
    axes[-1].set_xlabel("Tarih")
    fig.suptitle("Aşama 4 – Bölgelere Göre Toprak Nemi Zaman Serileri", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "01_soil_moisture_timeseries_by_zone.png", dpi=130)
    plt.close(fig)

    # Grafik 2: Diğer temel değişkenlerin zaman serisi özeti (EC, pH, Toprak/Hava Sıcaklığı, Yağış, Sulama)
    fig, axes = plt.subplots(3, 2, figsize=(15, 10), sharex=True)
    plot_specs = [
        ("ec", "EC (µS/cm*)"),
        ("ph", "Toprak pH"),
        ("soil_temperature_0-7cm", "Toprak Sıcaklığı 0-7 cm (°C)"),
        ("weather_temp", "Hava Sıcaklığı (°C)"),
        ("weather_rain", "Yağış (ham birim)"),
        ("irrigation_duration_minutes", "Sulama Süresi (dk)"),
    ]
    colors = {1: "#1b9e77", 2: "#d95f02", 4: "#7570b3", 5: "#e7298a"}
    for ax, (col, ylabel) in zip(axes.ravel(), plot_specs):
        for z in ZONES:
            if col in ("weather_temp", "weather_rain", "soil_temperature_0-7cm") and z != 5:
                continue  # ortak hava/sıcaklık en geniş kapsama sahip Bölge 5 üzerinden gösterilir
            x = with_gap_breaks(dfs[z], col)
            lbl = "Ortak Kaynak (B5 kapsamı)" if col in ("weather_temp", "weather_rain", "soil_temperature_0-7cm") else f"Bölge {z}"
            ax.plot(x["ts"], x[col], lw=0.6, alpha=0.8, color=colors[z], label=lbl)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(ylabel, fontsize=10)
        ax.legend(fontsize=7, loc="upper right")
    fig.suptitle("Aşama 4 – Sensör ve Çevresel Değişkenlerin Zamansal Seyri", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "02_all_variables_timeseries.png", dpi=120)
    plt.close(fig)

    # Grafik 3: Günlük (Saatlik) ve Haftalık Eğilimler
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for z in ZONES:
        sub_h = hourly_df[hourly_df["zone"] == z]
        axes[0].plot(sub_h["hour"], sub_h["mean_sm"], marker="o", ms=3.5, label=f"Bölge {z}", color=colors[z])
        sub_w = weekly_df[weekly_df["zone"] == z]
        axes[1].plot(sub_w["week_start"], sub_w["mean_sm"], marker="o", ms=3, label=f"Bölge {z}", color=colors[z])
    axes[0].set_title("Gün İçi Saatlik Ortalama Toprak Nemi (0–23 Saat)")
    axes[0].set_xlabel("Saat (0–23)")
    axes[0].set_ylabel("Ortalama Toprak Nemi (%)")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].legend(fontsize=8)
    axes[1].set_title("Haftalık Ortalama Toprak Nemi Eğilimi")
    axes[1].set_xlabel("Hafta Başlangıcı")
    axes[1].set_ylabel("Ortalama Toprak Nemi (%)")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend(fontsize=8)
    fig.suptitle("Aşama 4 – Günlük (Saatlik) ve Haftalık Toprak Nemi Eğilimleri", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "03_daily_weekly_trends.png", dpi=130)
    plt.close(fig)

    # Grafik 4: Sulama Öncesi ve Sonrası Toprak Nemi Değişimi
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for z in ZONES:
        sub = irr_resp[irr_resp["zone"] == z]
        n0 = sub.loc[sub["offset_min"] == 0, "n_matched"].values[0]
        axes[0].plot(sub["offset_min"], sub["mean_sm_delta"], marker="o", ms=4, label=f"Bölge {z} (n={n0})", color=colors[z])
        axes[1].plot(sub["offset_min"], sub["median_sm_delta"], marker="s", ms=4, label=f"Bölge {z} (n={n0})", color=colors[z])
    for ax, stat in zip(axes, ["Ortalama", "Medyan"]):
        ax.axvline(0, color="black", ls="--", lw=0.9, label="Sulama Başlangıcı (t0)")
        ax.axhline(0, color="gray", ls=":", lw=0.8)
        ax.set_title(f"Sulama Öncesi/Sonrası Nem Değişimi ({stat})")
        ax.set_xlabel("Sulama Başlangıcına Göre Zaman Farkı (dakika)")
        ax.set_ylabel("Toprak Nemi Değişimi (Δ % puan)")
        ax.legend(fontsize=8)
    fig.suptitle("Aşama 4 – Sulama Olayları Etrafında Toprak Nemi Tepkisi (Gerçek Zaman Eşleşmeli)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "04_irrigation_before_after_moisture.png", dpi=130)
    plt.close(fig)

    # Grafik 5: Yağış Öncesi ve Sonrası Toprak Nemi Değişimi
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for z in ZONES:
        sub = rain_resp[rain_resp["zone"] == z]
        n0 = sub.loc[sub["offset_min"] == 0, "n_matched"].values[0]
        axes[0].plot(sub["offset_min"], sub["mean_sm_delta"], marker="o", ms=4, label=f"Bölge {z} (n={n0})", color=colors[z])
        axes[1].plot(sub["offset_min"], sub["median_sm_delta"], marker="s", ms=4, label=f"Bölge {z} (n={n0})", color=colors[z])
    for ax, stat in zip(axes, ["Ortalama", "Medyan"]):
        ax.axvline(0, color="black", ls="--", lw=0.9, label="Yağış Başlangıcı (t0)")
        ax.axhline(0, color="gray", ls=":", lw=0.8)
        ax.set_title(f"Yağış Öncesi/Sonrası Nem Değişimi ({stat})")
        ax.set_xlabel("Yağış Başlangıcına Göre Zaman Farkı (dakika)")
        ax.set_ylabel("Toprak Nemi Değişimi (Δ % puan)")
        ax.legend(fontsize=8)
    fig.suptitle("Aşama 4 – Yağış Olayları Etrafında Toprak Nemi Tepkisi (Gerçek Zaman Eşleşmeli)", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "05_rain_before_after_moisture.png", dpi=130)
    plt.close(fig)

    # Grafik 6: Gecikmeli Korelasyon Grafikleri (Spearman rho & Pearson r)
    var_labels = {
        "weather_rain": "Yağış (t - τ)",
        "irrigation_duration_minutes": "Sulama Süresi (t - τ)",
        "weather_temp": "Hava Sıcaklığı (t - τ)",
        "weather_humidity": "Bağıl Nem (t - τ)",
    }
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=True)
    for ax, var in zip(axes.ravel(), LAG_VARS):
        sub_v = lag_df[lag_df["variable"] == var]
        for z in ZONES:
            sz = sub_v[sub_v["zone"] == z]
            ax.plot(sz["lag_hours"], sz["spearman_rho"], marker="o", ms=4, label=f"Bölge {z} (Spearman)", color=colors[z])
            ax.plot(sz["lag_hours"], sz["pearson_r"], ls="--", alpha=0.55, color=colors[z])
        ax.axhline(0, color="gray", ls=":", lw=0.8)
        ax.set_title(f"{var_labels[var]} ile Toprak Nemi(t) İlişkisi")
        ax.set_xlabel("Zaman Gecikmesi τ (saat)")
        ax.set_ylabel("Korelasyon (Düz: Spearman, Kesik: Pearson)")
        ax.legend(fontsize=7.5)
    fig.suptitle("Aşama 4 – Gerçek Zaman Damgalı Gecikmeli Korelasyon Analizi (Lag Analysis)", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "06_lag_correlations.png", dpi=130)
    plt.close(fig)

    print("=== SULAMA OLAY TEPKİSİ (ORTALAMA Δ NEM) ===")
    print(irr_resp.pivot(index="offset_min", columns="zone", values="mean_sm_delta").to_string())
    print("\n=== YAĞIŞ OLAY TEPKİSİ (ORTALAMA Δ NEM) ===")
    print(rain_resp.pivot(index="offset_min", columns="zone", values="mean_sm_delta").to_string())
    print("\n=== GECİKMELİ KORELASYON ÖZETİ (SPEARMAN RHO) ===")
    print(lag_df.pivot(index=["variable", "lag_hours"], columns="zone", values="spearman_rho").to_string())


if __name__ == "__main__":
    main()
