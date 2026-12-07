"""Data cleaning and missing value treatment on processed datasets.

Reads data/processed/zone_{1,2,4,5}_cleaned.csv (does NOT modify them or data/raw/).
Writes:
  - data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv
  - reports/data_cleaning_log.csv
  - reports/cleaned_missing_values_summary.csv
  - reports/cleaned_before_after_stats.csv
  - reports/figures/data_cleaning/*.png

Quality flag codes (ec_flag, ph_flag, soil_moisture_flag):
  0 = original valid measurement
  1 = confirmed invalid sensor reading (set to NaN)
  2 = short-gap interpolated value (<= 30 min)
  3 = suspicious but retained measurement
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
IN_DIR = ROOT / "data/processed"
OUT_DIR = ROOT / "data/processed/cleaned"
REP_DIR = ROOT / "reports"
FIG_DIR = REP_DIR / "figures/data_cleaning"
ZONES = [1, 2, 4, 5]
KEY_COLS = ["ec", "ph", "soil_moisture"]


def long_nan_mask(s: pd.Series, min_len: int = 6) -> pd.Series:
    m = s.isna()
    g = (m != m.shift()).cumsum()
    return m & (m.groupby(g).transform("size") >= min_len)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Carry forward prior cleaning log entries so the audit log is complete
    prior_log_path = REP_DIR / "cleaning_report_all_zones.csv"
    log_rows = []
    if prior_log_path.exists():
        prior = pd.read_csv(prior_log_path)
        for _, r in prior.iterrows():
            log_rows.append({
                "Zone": int(r["zone"]),
                "Timestamp": r["ts"],
                "Column": r["column"],
                "Original_value": r["old_value"],
                "New_value": r["new_value"],
                "Action": r["action"],
                "Reason": r["reason"],
            })

    miss_rows = []
    stat_rows = []
    before_dfs, after_dfs = {}, {}

    for z in ZONES:
        df_before = pd.read_csv(IN_DIR / f"zone_{z}_cleaned.csv", parse_dates=["ts"])
        df = df_before.copy()
        before_dfs[z] = df_before

        # 1. Zone 5 pH: correct 2 physically impossible readings (~0.006-0.012)
        if z == 5:
            bad_ph = df["ph"].notna() & (df["ph"] < 1.0)
            for idx in df.index[bad_ph]:
                orig_val = df.at[idx, "ph"]
                df.at[idx, "ph"] = np.nan
                df.at[idx, "ph_flag"] = 1
                log_rows.append({
                    "Zone": z,
                    "Timestamp": str(df.at[idx, "ts"]),
                    "Column": "ph",
                    "Original_value": orig_val,
                    "New_value": np.nan,
                    "Action": "set_missing",
                    "Reason": "physically impossible pH (< 1.0, residual interpolation artefact next to outage)",
                })

            # Mark suspicious-but-retained pH 3.0-3.4 (possible fertigation/acid dosing)
            susp_ph = df["ph"].notna() & (df["ph"] >= 1.0) & (df["ph"] < 3.5) & (df["ph_flag"] == 0)
            for idx in df.index[susp_ph]:
                df.at[idx, "ph_flag"] = 3
                log_rows.append({
                    "Zone": z,
                    "Timestamp": str(df.at[idx, "ts"]),
                    "Column": "ph",
                    "Original_value": df.at[idx, "ph"],
                    "New_value": df.at[idx, "ph"],
                    "Action": "retained_flagged",
                    "Reason": "low pH (3.0-3.4) coinciding with high EC; plausible fertigation/acid dosing",
                })

        # 2. Mark suspicious-but-retained zeros (Z2 EC short zeros, Z5 SM dry-soil zeros)
        if "ec_zero_kept_flag" in df.columns:
            m_ec0 = (df["ec_zero_kept_flag"] == 1) & (df["ec_flag"] == 0)
            for idx in df.index[m_ec0]:
                df.at[idx, "ec_flag"] = 3
                log_rows.append({
                    "Zone": z,
                    "Timestamp": str(df.at[idx, "ts"]),
                    "Column": "ec",
                    "Original_value": df.at[idx, "ec"],
                    "New_value": df.at[idx, "ec"],
                    "Action": "retained_flagged",
                    "Reason": "short EC==0 run (<6 records); retained with quality flag for review",
                })

        if "sm_zero_kept_flag" in df.columns:
            m_sm0 = (df["sm_zero_kept_flag"] == 1) & (df["soil_moisture_flag"] == 0)
            for idx in df.index[m_sm0]:
                df.at[idx, "soil_moisture_flag"] = 3
                log_rows.append({
                    "Zone": z,
                    "Timestamp": str(df.at[idx, "ts"]),
                    "Column": "soil_moisture",
                    "Original_value": df.at[idx, "soil_moisture"],
                    "New_value": df.at[idx, "soil_moisture"],
                    "Action": "retained_flagged",
                    "Reason": "isolated SM==0 surrounded by 1-2% dry soil readings; plausible dry soil",
                })

        # 3. Long missing period flag (logger gap > 30 min OR >= 6 consecutive NaNs in key sensor)
        long_gap = (df["gap_prev_min"] > 30).fillna(False)
        long_nan = long_nan_mask(df["ec"]) | long_nan_mask(df["ph"]) | long_nan_mask(df["soil_moisture"])
        df["long_missing_period_flag"] = (long_gap | long_nan).astype(int)

        # Save cleaned dataset
        df.to_csv(OUT_DIR / f"zone_{z}_cleaned.csv", index=False)
        after_dfs[z] = df

        # Collect missing value summary (before vs after)
        for col in KEY_COLS:
            nb = int(df_before[col].isna().sum())
            na = int(df[col].isna().sum())
            miss_rows.append({
                "zone": z,
                "column": col,
                "n_rows": len(df),
                "missing_before": nb,
                "missing_before_pct": round(100 * nb / len(df), 3),
                "missing_after": na,
                "missing_after_pct": round(100 * na / len(df), 3),
                "delta_missing": na - nb,
            })

            for stage, frame in [("before", df_before), ("after", df)]:
                s = frame[col].dropna()
                stat_rows.append({
                    "zone": z,
                    "column": col,
                    "stage": stage,
                    "count": int(len(s)),
                    "mean": round(float(s.mean()), 4),
                    "std": round(float(s.std()), 4),
                    "min": round(float(s.min()), 4),
                    "q25": round(float(s.quantile(0.25)), 4),
                    "median": round(float(s.median()), 4),
                    "q75": round(float(s.quantile(0.75)), 4),
                    "max": round(float(s.max()), 4),
                })

    # Write logs and summaries
    log_df = pd.DataFrame(log_rows)
    log_df.to_csv(REP_DIR / "data_cleaning_log.csv", index=False)
    miss_df = pd.DataFrame(miss_rows)
    miss_df.to_csv(REP_DIR / "cleaned_missing_values_summary.csv", index=False)
    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(REP_DIR / "cleaned_before_after_stats.csv", index=False)

    # Generate before/after comparison figures
    sns.set_theme(style="whitegrid")

    # Fig 1: Zone 5 pH before vs after (showing removal of 0.0058 / 0.0116)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    b5, a5 = before_dfs[5], after_dfs[5]
    axes[0].hist(b5["ph"].dropna(), bins=40, color="salmon", edgecolor="black")
    axes[0].set_title("Zone 5 pH - Before (min=0.0058)")
    axes[0].set_xlabel("pH")
    axes[1].hist(a5["ph"].dropna(), bins=40, color="steelblue", edgecolor="black")
    axes[1].set_title(f"Zone 5 pH - After (min={a5['ph'].min():.1f})")
    axes[1].set_xlabel("pH")
    fig.suptitle("Zone 5 pH Distribution Before vs After Cleaning")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "zone5_ph_before_after.png", dpi=130)
    plt.close(fig)

    # Fig 2: Missing value counts before vs after for affected columns
    m_melt = miss_df.melt(id_vars=["zone", "column"], value_vars=["missing_before", "missing_after"],
                          var_name="stage", value_name="missing_count")
    m_melt["label"] = "Z" + m_melt["zone"].astype(str) + " " + m_melt["column"]
    m_sub = m_melt[m_melt["missing_count"] > 0]
    fig, ax = plt.subplots(figsize=(9, 4))
    sns.barplot(data=m_sub, x="label", y="missing_count", hue="stage", ax=ax, palette=["#d95f02", "#1b9e77"])
    ax.set_title("Missing Value Counts: Before vs After Cleaning")
    ax.set_xlabel("Zone / Feature")
    ax.set_ylabel("Missing Count")
    for p in ax.patches:
        h = p.get_height()
        if h > 0:
            ax.annotate(f"{int(h)}", (p.get_x() + p.get_width() / 2, h), ha="center", va="bottom", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "missing_counts_before_after.png", dpi=130)
    plt.close(fig)

    # Fig 3: Quality flag breakdown across zones
    f_rows = []
    flag_map = {0: "0: Original Valid", 1: "1: Invalid (NaN)", 2: "2: Short-Gap Interp", 3: "3: Suspicious Retained"}
    for z in ZONES:
        for col in KEY_COLS:
            vc = after_dfs[z][f"{col}_flag"].value_counts()
            for k, v in vc.items():
                if k != 0:
                    f_rows.append({"zone": f"Z{z}", "feature": col, "flag": flag_map[k], "count": int(v)})
    if f_rows:
        fdf = pd.DataFrame(f_rows)
        fig, ax = plt.subplots(figsize=(9, 4))
        sns.barplot(data=fdf, x="zone", y="count", hue="flag", ax=ax)
        ax.set_yscale("log")
        ax.set_title("Non-Zero Quality Flag Counts by Zone (log scale)")
        fig.tight_layout()
        fig.savefig(FIG_DIR / "quality_flags_breakdown.png", dpi=130)
        plt.close(fig)

    print("Cleaned datasets saved to:", OUT_DIR)
    print(miss_df[miss_df["missing_after"] > 0].to_string(index=False))
    print("\nBefore/After Stats (changed):")
    print(stat_df[(stat_df["zone"] == 5) & (stat_df["column"] == "ph")].to_string(index=False))
    print("\nTotal audit log entries:", len(log_df))


if __name__ == "__main__":
    main()
