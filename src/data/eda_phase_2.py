"""EDA Phase 2: Distribution Analysis (read-only on cleaned datasets)."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
CLEAN_DIR = ROOT / "data/processed/cleaned"
OUT_CSV = ROOT / "reports/eda/phase_2"
OUT_FIG = ROOT / "reports/figures/eda/phase_2"
OUT_CSV.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)

ZONES = [1, 2, 4, 5]
VARS = [
    ("soil_moisture", "Toprak Nemi (%)"),
    ("soil_temperature_0-7cm", "Toprak Sıcaklığı 0-7 cm (°C)"),
    ("soil_temperature_7-18cm", "Toprak Sıcaklığı 7-18 cm (°C)"),
    ("ec", "EC (µS/cm*)"),
    ("ph", "pH"),
    ("weather_temp", "Hava Sıcaklığı (°C)"),
    ("weather_humidity", "Bağıl Nem (%)"),
    ("weather_rain", "Yağış (ham birim)"),
    ("irrigation_duration_minutes", "Sulama Süresi (dk)"),
]
VAR_NAMES = [v[0] for v in VARS]


def count_kde_peaks(s: pd.Series) -> int:
    if s.nunique() < 10 or s.std() == 0:
        return 1
    x = np.linspace(s.min(), s.max(), 300)
    kde = gaussian_kde(s.values)
    y = kde(x)
    peaks, _ = find_peaks(y, prominence=0.08 * y.max())
    return max(1, len(peaks))


def classify_shape(s: pd.Series, skew: float, zero_pct: float, n_peaks: int) -> str:
    if zero_pct > 75:
        return "Zero-inflated / strongly positively skewed"
    parts = []
    if n_peaks >= 2:
        parts.append(f"Multimodal ({n_peaks} peaks)")
    if abs(skew) < 0.5:
        parts.append("approx. symmetric")
    elif skew >= 1.0:
        parts.append("strongly positively skewed")
    elif skew >= 0.5:
        parts.append("moderately positively skewed")
    elif skew <= -1.0:
        parts.append("strongly negatively skewed")
    else:
        parts.append("moderately negatively skewed")
    return ", ".join(parts)


def main():
    dfs = {z: pd.read_csv(CLEAN_DIR / f"zone_{z}_cleaned.csv", parse_dates=["ts"]) for z in ZONES}

    rows = []
    for z, df in dfs.items():
        for col, _ in VARS:
            s = df[col].dropna()
            n_total = len(df)
            n_valid = len(s)
            miss_n = int(df[col].isna().sum())
            miss_pct = round(100 * miss_n / n_total, 3)
            zero_pct = round(100 * (s == 0).mean(), 2) if n_valid else np.nan
            sk = float(s.skew())
            ku = float(s.kurt())  # Fisher excess kurtosis (Normal = 0)
            n_peaks = 1 if zero_pct > 75 else count_kde_peaks(s)
            shape = classify_shape(s, sk, zero_pct, n_peaks)
            rows.append({
                "zone": z,
                "variable": col,
                "valid_count": n_valid,
                "missing_count": miss_n,
                "missing_pct": miss_pct,
                "zero_pct_of_valid": zero_pct,
                "mean": round(float(s.mean()), 3),
                "median": round(float(s.median()), 3),
                "std": round(float(s.std()), 3),
                "iqr": round(float(s.quantile(0.75) - s.quantile(0.25)), 3),
                "skewness": round(sk, 3),
                "excess_kurtosis": round(ku, 3),
                "kde_peaks": n_peaks,
                "distribution_shape": shape,
            })

    dist_df = pd.DataFrame(rows)
    dist_df.to_csv(OUT_CSV / "distribution_statistics.csv", index=False)

    skew_piv = dist_df.pivot(index="variable", columns="zone", values="skewness").reindex(VAR_NAMES)
    skew_piv.columns = [f"zone_{c}_skewness" for c in skew_piv.columns]
    skew_piv.to_csv(OUT_CSV / "skewness_summary.csv")

    kurt_piv = dist_df.pivot(index="variable", columns="zone", values="excess_kurtosis").reindex(VAR_NAMES)
    kurt_piv.columns = [f"zone_{c}_excess_kurtosis" for c in kurt_piv.columns]
    kurt_piv.to_csv(OUT_CSV / "kurtosis_summary.csv")

    # ---------- Visualizations ----------
    sns.set_theme(style="whitegrid")
    all_df = pd.concat([df.assign(Zone=f"Bölge {z}") for z, df in dfs.items()], ignore_index=True)
    order = [f"Bölge {z}" for z in ZONES]

    # 1. Per-zone Histogram + KDE grids
    for z, df in dfs.items():
        fig, axes = plt.subplots(3, 3, figsize=(15, 11))
        for ax, (col, label) in zip(axes.ravel(), VARS):
            s = df[col].dropna()
            if col in ("weather_rain", "irrigation_duration_minutes"):
                ax.hist(s, bins=30, color="steelblue", edgecolor="black", alpha=0.7)
                ax.set_yscale("log")
                ax.set_ylabel("Gözlem Sayısı (log ölçek)")
            else:
                sns.histplot(s, bins=35, kde=True, stat="density", ax=ax, color="steelblue", alpha=0.55)
                ax.set_ylabel("Yoğunluk (Density)")
            sk = dist_df.loc[(dist_df.zone == z) & (dist_df.variable == col), "skewness"].values[0]
            ku = dist_df.loc[(dist_df.zone == z) & (dist_df.variable == col), "excess_kurtosis"].values[0]
            ax.set_title(f"{label}\n(n={len(s):,}, skew={sk:.2f}, kurt={ku:.2f})", fontsize=9)
            ax.set_xlabel("")
        fig.suptitle(f"Aşama 2 – Bölge {z}: Histogram ve KDE Grafikleri (Sıfır Yığılmalı Değişkenler Log-Y)", fontsize=13)
        fig.tight_layout()
        fig.savefig(OUT_FIG / f"hist_kde_zone_{z}.png", dpi=120)
        plt.close(fig)

    # 2. Cross-zone KDE comparison for continuous variables
    cont_vars = [v for v in VARS if v[0] not in ("weather_rain", "irrigation_duration_minutes")]
    fig, axes = plt.subplots(2, 4, figsize=(17, 8))
    for ax, (col, label) in zip(axes.ravel(), cont_vars):
        for z in ZONES:
            s = dfs[z][col].dropna()
            sns.kdeplot(s, ax=ax, label=f"B{z} (n={len(s):,})", linewidth=1.6)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("")
        ax.legend(fontsize=7)
    axes.ravel()[-1].axis("off")
    fig.suptitle("Aşama 2 – Bölgeler Arası KDE Karşılaştırması (Yalnızca Geçerli Gözlemler)", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "kde_comparison_by_feature.png", dpi=120)
    plt.close(fig)

    # 3. Cross-zone Boxplots
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    for ax, (col, label) in zip(axes.ravel(), VARS):
        sns.boxplot(data=all_df, x="Zone", y=col, order=order, hue="Zone", legend=False,
                    palette="Set2", ax=ax, flierprops=dict(markersize=1.8, alpha=0.3))
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("")
        ax.set_ylabel("")
    fig.suptitle("Aşama 2 – Bölgeler Arası Kutu Grafikleri (Tüm Uç Değerler Korunmuştur)", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "boxplots_by_feature.png", dpi=120)
    plt.close(fig)

    # 4. Zero-inflated variables: Rain & Irrigation (Full log-y vs Positive-only)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for r, (col, label) in enumerate([("weather_rain", "Yağış (ham birim)"), ("irrigation_duration_minutes", "Sulama Süresi (dk)")]):
        for z in ZONES:
            s = dfs[z][col].dropna()
            axes[r, 0].hist(s, bins=25, alpha=0.45, label=f"Z{z}")
            pos = s[s > 0]
            axes[r, 1].hist(pos, bins=20, alpha=0.45, density=True, label=f"Z{z} (n={len(pos):,})")
        axes[r, 0].set_yscale("log")
        axes[r, 0].set_title(f"{label} – Tüm Dağılım (Log Y-Ölçeği)")
        axes[r, 0].set_ylabel("Gözlem Sayısı (log)")
        axes[r, 0].legend(fontsize=8)
        axes[r, 1].set_title(f"{label} – Yalnızca Pozitif Olaylar (> 0)")
        axes[r, 1].set_ylabel("Yoğunluk (Density)")
        axes[r, 1].legend(fontsize=8)
    fig.suptitle("Aşama 2 – Sıfır Yığılmalı Değişkenler: Tüm Dağılım ve Pozitif Olaylar", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "zero_inflated_distributions.png", dpi=120)
    plt.close(fig)

    print("=== DISTRIBUTION STATISTICS ===")
    print(dist_df[["zone", "variable", "valid_count", "missing_pct", "skewness", "excess_kurtosis", "kde_peaks", "distribution_shape"]].to_string(index=False))


if __name__ == "__main__":
    main()
