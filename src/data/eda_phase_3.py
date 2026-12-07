"""EDA Phase 3: Contemporaneous Correlation Analysis (read-only on cleaned datasets)."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
CLEAN_DIR = ROOT / "data/processed/cleaned"
OUT_CSV = ROOT / "reports/eda/phase_3"
OUT_FIG = ROOT / "reports/figures/eda/phase_3"
OUT_CSV.mkdir(parents=True, exist_ok=True)
OUT_FIG.mkdir(parents=True, exist_ok=True)

ZONES = [1, 2, 4, 5]
FEATURES = [
    "soil_moisture",
    "ec",
    "ph",
    "irrigation_duration_minutes",
    "soil_temperature_0-7cm",
    "soil_temperature_7-18cm",
    "weather_temp",
    "weather_humidity",
    "weather_rain",
    "weather_pressure",
    "weather_wind_speed",
    "weather_radiation",
]
SHORT_NAMES = {
    "soil_moisture": "SM",
    "ec": "EC",
    "ph": "pH",
    "irrigation_duration_minutes": "Irr_Min",
    "soil_temperature_0-7cm": "SoilT_0_7",
    "soil_temperature_7-18cm": "SoilT_7_18",
    "weather_temp": "Air_Temp",
    "weather_humidity": "Humidity",
    "weather_rain": "Rain",
    "weather_pressure": "Pressure",
    "weather_wind_speed": "Wind",
    "weather_radiation": "Radiation",
}
SM_FOCUS = [
    "weather_rain",
    "irrigation_duration_minutes",
    "soil_temperature_0-7cm",
    "soil_temperature_7-18cm",
    "weather_temp",
    "weather_humidity",
    "ec",
    "ph",
    "weather_pressure",
    "weather_wind_speed",
    "weather_radiation",
]


def pairwise_counts(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    valid = df[cols].notna().astype(int)
    return valid.T @ valid


def main():
    dfs = {z: pd.read_csv(CLEAN_DIR / f"zone_{z}_cleaned.csv", parse_dates=["ts"]) for z in ZONES}

    p_long, s_long, c_long, sm_rows = [], [], [], []
    p_mats, s_mats = {}, {}

    for z, df in dfs.items():
        sub = df[FEATURES]
        pm = sub.corr(method="pearson")
        sm = sub.corr(method="spearman")
        cm = pairwise_counts(df, FEATURES)
        p_mats[z], s_mats[z] = pm, sm

        for i, f1 in enumerate(FEATURES):
            for j, f2 in enumerate(FEATURES):
                if j > i:
                    p_long.append({"zone": z, "var_1": f1, "var_2": f2, "pearson_r": round(float(pm.loc[f1, f2]), 4), "n_obs": int(cm.loc[f1, f2])})
                    s_long.append({"zone": z, "var_1": f1, "var_2": f2, "spearman_rho": round(float(sm.loc[f1, f2]), 4), "n_obs": int(cm.loc[f1, f2])})
                    c_long.append({"zone": z, "var_1": f1, "var_2": f2, "n_obs": int(cm.loc[f1, f2])})

        for f in SM_FOCUS:
            sm_rows.append({
                "zone": z,
                "feature": f,
                "n_obs": int(cm.loc["soil_moisture", f]),
                "pearson_r": round(float(pm.loc["soil_moisture", f]), 4),
                "spearman_rho": round(float(sm.loc["soil_moisture", f]), 4),
                "diff_abs": round(abs(float(sm.loc["soil_moisture", f]) - float(pm.loc["soil_moisture", f])), 4),
            })

    p_df = pd.DataFrame(p_long)
    s_df = pd.DataFrame(s_long)
    c_df = pd.DataFrame(c_long)
    sm_df = pd.DataFrame(sm_rows)

    p_df.to_csv(OUT_CSV / "pearson_correlations_by_zone.csv", index=False)
    s_df.to_csv(OUT_CSV / "spearman_correlations_by_zone.csv", index=False)
    c_df.to_csv(OUT_CSV / "correlation_sample_counts.csv", index=False)
    sm_df.to_csv(OUT_CSV / "soil_moisture_correlations.csv", index=False)

    # ---------- Visualizations ----------
    sns.set_theme(style="white")

    # 1 & 2. Heatmaps per zone (Pearson and Spearman)
    for method, mats, prefix in [("Pearson", p_mats, "pearson"), ("Spearman", s_mats, "spearman")]:
        for z in ZONES:
            m = mats[z].rename(index=SHORT_NAMES, columns=SHORT_NAMES)
            mask = np.triu(np.ones_like(m, dtype=bool), k=1)
            fig, ax = plt.subplots(figsize=(9.5, 7.5))
            sns.heatmap(m, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, center=0,
                        square=True, linewidths=0.5, annot_kws={"size": 7.5}, ax=ax)
            ax.set_title(f"Phase 3 – Zone {z}: {method} Correlation Matrix (Pairwise Complete N)", fontsize=12)
            fig.tight_layout()
            fig.savefig(OUT_FIG / f"{prefix}_heatmap_zone_{z}.png", dpi=130)
            plt.close(fig)

    # 3. Soil moisture correlation comparison across zones (Pearson vs Spearman)
    sm_melt = sm_df.melt(id_vars=["zone", "feature"], value_vars=["pearson_r", "spearman_rho"],
                         var_name="Method", value_name="Correlation")
    sm_melt["Method"] = sm_melt["Method"].replace({"pearson_r": "Pearson r", "spearman_rho": "Spearman rho"})
    sm_melt["Feature"] = sm_melt["feature"].map(SHORT_NAMES)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)
    for ax, meth in zip(axes, ["Pearson r", "Spearman rho"]):
        sub = sm_melt[sm_melt["Method"] == meth]
        sns.barplot(data=sub, x="Correlation", y="Feature", hue="zone", palette="Set2", ax=ax)
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlim(-0.85, 0.85)
        ax.set_title(f"Soil Moisture vs Features ({meth})")
        ax.legend(title="Zone", fontsize=8)
    fig.suptitle("Phase 3 – Contemporaneous Correlations with Soil Moisture Across Zones", fontsize=13)
    fig.tight_layout()
    fig.savefig(OUT_FIG / "soil_moisture_correlation_comparison.png", dpi=130)
    plt.close(fig)

    # 4. Summary of strongest correlations (top pairs per zone, excluding shared-weather-to-shared-weather)
    merged = p_df.merge(s_df, on=["zone", "var_1", "var_2", "n_obs"])
    soil_irr = {"soil_moisture", "ec", "ph", "irrigation_duration_minutes"}
    non_shared_pairs = merged[merged["var_1"].isin(soil_irr) | merged["var_2"].isin(soil_irr)].copy()
    non_shared_pairs["abs_max"] = non_shared_pairs[["pearson_r", "spearman_rho"]].abs().max(axis=1)
    top_pairs = (non_shared_pairs.sort_values("abs_max", ascending=False)
                 .groupby("zone").head(5)
                 .sort_values(["zone", "abs_max"], ascending=[True, False]))
    top_pairs["pair"] = ("Z" + top_pairs["zone"].astype(str) + ": " +
                         top_pairs["var_1"].map(SHORT_NAMES) + " vs " + top_pairs["var_2"].map(SHORT_NAMES))

    fig, ax = plt.subplots(figsize=(11, 7))
    tp_m = top_pairs.melt(id_vars="pair", value_vars=["pearson_r", "spearman_rho"], var_name="Method", value_name="Correlation")
    tp_m["Method"] = tp_m["Method"].replace({"pearson_r": "Pearson r", "spearman_rho": "Spearman rho"})
    sns.barplot(data=tp_m, x="Correlation", y="pair", hue="Method", palette="Paired", ax=ax)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlim(-0.85, 0.85)
    ax.set_title("Phase 3 – Strongest Soil/Irrigation Correlations per Zone (Excluding Shared-Weather-Only Pairs)", fontsize=11)
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(OUT_FIG / "strongest_correlations_summary.png", dpi=130)
    plt.close(fig)

    print("=== SOIL MOISTURE CORRELATIONS ===")
    print(sm_df.to_string(index=False))
    print("\n=== TOP NON-SHARED-ONLY PAIRS PER ZONE ===")
    print(top_pairs[["zone", "var_1", "var_2", "pearson_r", "spearman_rho", "n_obs"]].to_string(index=False))
    print("\n=== SAMPLE SHARED WEATHER CORRELATIONS (ZONE 1) ===")
    w_only = merged[(merged["zone"] == 1) & (~merged["var_1"].isin(soil_irr)) & (~merged["var_2"].isin(soil_irr))]
    print(w_only.sort_values("pearson_r", key=lambda s: s.abs(), ascending=False).head(8).to_string(index=False))


if __name__ == "__main__":
    main()
