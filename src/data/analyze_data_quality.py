"""Read-only data quality analysis (missing values, outliers, sensor checks).
Reads data/processed/*; writes ONLY to reports/ (figures + CSV/JSON). No data is modified."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
PROC, REP = ROOT / "data/processed", ROOT / "reports"
FIG = REP / "figures/data_quality"
FIG.mkdir(parents=True, exist_ok=True)
ZONES = [1, 2, 4, 5]
NUM = ["weather_temp", "weather_humidity", "weather_rain", "weather_pressure", "weather_wind_speed",
       "weather_radiation", "soil_temperature_0-7cm", "soil_temperature_7-18cm", "ec", "ph",
       "soil_moisture", "irrigation_duration_minutes", "water_vol_past_4h"]
KEY = ["soil_moisture", "soil_temperature_0-7cm", "soil_temperature_7-18cm", "ec", "ph",
       "weather_temp", "weather_humidity", "weather_rain", "irrigation_duration_minutes"]
SKIP_CONST = {"weather_rain", "irrigation_duration_minutes", "water_vol_past_4h", "weather_radiation"}

data = {z: pd.read_csv(PROC / f"zone_{z}_cleaned.csv", parse_dates=["ts"]) for z in ZONES}
tgt = {z: pd.read_csv(PROC / f"zone_{z}_targets.csv", parse_dates=["ts"]) for z in ZONES}

# ---------- 1. missing values ----------
rows = []
for z, d in data.items():
    for c in d.columns:
        if c == "ts":
            continue
        n = int(d[c].isna().sum())
        rows.append(dict(zone=z, column=c, n_rows=len(d), missing=n, missing_pct=round(100 * n / len(d), 3)))
miss = pd.DataFrame(rows)
miss.to_csv(REP / "missing_values_summary.csv", index=False)

def runs(mask, ts):
    g = (mask != mask.shift()).cumsum()
    out = []
    for _, idx in mask.groupby(g):
        if idx.iloc[0]:
            out.append((ts[idx.index[0]], ts[idx.index[-1]], len(idx)))
    return out

miss_runs = []
for z, d in data.items():
    for c in ["ec", "ph", "soil_moisture"]:
        for s, e, n in runs(d[c].isna(), d.ts):
            miss_runs.append(dict(zone=z, column=c, start=s, end=e, n_records=n))
mr = pd.DataFrame(miss_runs, columns=["zone", "column", "start", "end", "n_records"])
mr.to_csv(REP / "missing_runs.csv", index=False)

# target-file missingness
trows = []
for z, t in tgt.items():
    for c in ["target_sm_24h_point", "target_sm_24h_mean", "target_sm_delta_24h"]:
        trows.append(dict(zone=z, column=c, missing=int(t[c].isna().sum()), n_rows=len(t),
                          missing_pct=round(100 * t[c].isna().mean(), 2)))
pd.DataFrame(trows).to_csv(REP / "target_missing_summary.csv", index=False)

# time-gap analysis (missing records in time)
grows = []
for z, d in data.items():
    dt = d.ts.diff().dt.total_seconds() / 60
    big = dt[dt > 30]
    grows.append(dict(zone=z, intervals=len(dt) - 1, gaps_gt_30min=len(big), gaps_gt_60min=int((dt > 60).sum()),
                      gaps_gt_6h=int((dt > 360).sum()), gaps_gt_24h=int((dt > 1440).sum()),
                      max_gap_hours=round(dt.max() / 60, 1),
                      est_missing_10min_slots=int(((big / 10) - 1).sum())))
gaps = pd.DataFrame(grows)
gaps.to_csv(REP / "timestamp_gap_summary.csv", index=False)

# ---------- 2/3. outliers & sensor checks ----------
orows, sens = [], []
for z, d in data.items():
    dt = d.ts.diff().dt.total_seconds() / 60
    for c in NUM:
        s = d[c].dropna()
        q1, q3 = s.quantile([.25, .75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        zs = (s - s.mean()) / s.std()
        iqr_n = int(((s < lo) | (s > hi)).sum())
        # IQR is degenerate when iqr==0 (e.g. rain, irrigation)
        orows.append(dict(zone=z, column=c, n_valid=len(s), mean=round(s.mean(), 3), std=round(s.std(), 3),
                          min=s.min(), q1=q1, median=s.median(), q3=q3, max=s.max(),
                          iqr_lower=round(lo, 3), iqr_upper=round(hi, 3), iqr_outliers=iqr_n,
                          iqr_outlier_pct=round(100 * iqr_n / len(s), 2),
                          z_gt_3=int((zs.abs() > 3).sum()), z_gt_3_pct=round(100 * (zs.abs() > 3).mean(), 2),
                          iqr_degenerate=bool(iqr == 0)))
        # sensor checks
        zero = int((d[c] == 0).sum())
        neg = int((d[c] < 0).sum())
        diff = d[c].diff()
        ok = dt <= 20
        dd = diff[ok].dropna()
        rs = 1.4826 * (dd - dd.median()).abs().median()
        thr = 6 * rs if rs > 0 else np.nan
        jumps = int((dd.abs() > thr).sum()) if rs > 0 else None  # robust std 0 (discrete/step data): not defined; see report for fixed-threshold jumps
        # constant runs >= 36 records time-contiguous (gap<=20 min)
        const_runs, const_rec = 0, 0
        if c not in SKIP_CONST:
            same = (d[c] == d[c].shift()) & ok & d[c].notna()
            g = (same != same.shift()).cumsum()
            for _, idx in same.groupby(g):
                if idx.iloc[0] and len(idx) + 1 >= 36:
                    const_runs += 1
                    const_rec += len(idx) + 1
        sens.append(dict(zone=z, column=c, zeros=zero, zero_pct=round(100 * zero / len(d), 2), negatives=neg,
                         jump_threshold=None if rs == 0 else round(thr, 3), sudden_jumps=jumps,
                         constant_runs_ge_6h=const_runs, records_in_constant_runs=const_rec))
out = pd.DataFrame(orows)
sensd = pd.DataFrame(sens)
out.to_csv(REP / "outlier_summary.csv", index=False)
sensd.to_csv(REP / "sensor_checks_summary.csv", index=False)
comb = miss.merge(out[["zone", "column", "iqr_outliers", "iqr_outlier_pct", "z_gt_3", "z_gt_3_pct"]], how="left",
                  on=["zone", "column"]).merge(
    sensd[["zone", "column", "zeros", "zero_pct", "sudden_jumps", "constant_runs_ge_6h"]], how="left",
    on=["zone", "column"])
comb.to_csv(REP / "data_quality_summary.csv", index=False)

# per-month missing for ec/ph/sm
mm = []
for z, d in data.items():
    for c in ["ec", "ph", "soil_moisture"]:
        g = d.groupby(d.ts.dt.to_period("M"))[c].apply(lambda s: round(100 * s.isna().mean(), 1))
        for k, v in g.items():
            if v > 0:
                mm.append(dict(zone=z, column=c, month=str(k), missing_pct=v))
pd.DataFrame(mm, columns=["zone", "column", "month", "missing_pct"]).to_csv(REP / "missing_by_month.csv", index=False)

# ---------- 4. figures ----------
sns.set_theme(style="whitegrid")
# (a) missing pct charts: all columns w/ any missing, + per-zone overview
fig, ax = plt.subplots(figsize=(8, 4))
m = miss[miss.column.isin(["ec", "ph", "soil_moisture"])]
sns.barplot(data=m, x="column", y="missing_pct", hue="zone", ax=ax, palette="Set2")
ax.set_title("Missing value % (cleaned datasets; all other columns have 0%)")
for p in ax.patches:
    if p.get_height() > 0:
        ax.annotate(f"{p.get_height():.1f}", (p.get_x() + p.get_width() / 2, p.get_height()), ha="center", va="bottom", fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "missing_pct_bar.png", dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 4))
t = pd.DataFrame(trows)
sns.barplot(data=t, x="column", y="missing_pct", hue="zone", ax=ax, palette="Set2")
ax.set_title("Future-target missing % (no valid observation near t+24h / window)")
ax.tick_params(axis="x", rotation=15)
fig.tight_layout(); fig.savefig(FIG / "target_missing_pct_bar.png", dpi=130); plt.close(fig)

# (b) heatmaps: day x column missing fraction per zone, plus data coverage (records/day)
fig, axes = plt.subplots(4, 1, figsize=(14, 10))
for ax, z in zip(axes, ZONES):
    d = data[z]
    day = d.ts.dt.floor("D")
    h = pd.DataFrame({c: d[c].isna().groupby(day).mean() for c in ["ec", "ph", "soil_moisture"]})
    h["records_per_day/144"] = (d.groupby(day).size() / 144).clip(upper=1)
    full = pd.date_range(day.min(), day.max(), freq="D")
    h = h.reindex(full)
    h["records_per_day/144"] = h["records_per_day/144"].fillna(0)
    sns.heatmap(h.T, ax=ax, cmap="Reds", vmin=0, vmax=1, cbar=z == 1, xticklabels=False)
    ticks = list(range(0, len(full), 14))
    ax.set_xticks([i + .5 for i in ticks]); ax.set_xticklabels([full[i].strftime("%m-%d") for i in ticks], rotation=0, fontsize=7)
    ax.set_title(f"Zone {z}: missing fraction per day (red = missing / no records)")
fig.tight_layout(); fig.savefig(FIG / "missing_heatmap_daily.png", dpi=120); plt.close(fig)

# (c) boxplots & histograms
labels = {z: f"Z{z}" for z in ZONES}
allv = pd.concat([d[["ts"] + NUM].assign(zone=f"Z{z}") for z, d in data.items()], ignore_index=True)
for kind in ["box", "hist"]:
    fig, axes = plt.subplots(3, 5, figsize=(20, 11))
    for ax, c in zip(axes.ravel(), NUM):
        if kind == "box":
            sns.boxplot(data=allv, x="zone", y=c, ax=ax, flierprops=dict(markersize=2, alpha=.4))
        else:
            for z in ZONES:
                ax.hist(data[z][c].dropna(), bins=50, alpha=.45, label=f"Z{z}", density=True)
            if c == "weather_rain" or c == "irrigation_duration_minutes":
                ax.set_yscale("log")
            ax.legend(fontsize=6)
        ax.set_title(c, fontsize=9)
    for ax in axes.ravel()[len(NUM):]:
        ax.axis("off")
    fig.suptitle("Boxplots (IQR whiskers 1.5x)" if kind == "box" else "Histograms (density; log-y for rain/irrigation)")
    fig.tight_layout(); fig.savefig(FIG / f"{kind}plots_numeric.png" if kind == "box" else FIG / "histograms_numeric.png", dpi=110); plt.close(fig)

# (d) time series of suspicious sensors; breaks at gaps > 30 min
def with_breaks(d, c):
    x = d[["ts", c]].copy()
    big = d.ts.diff() > pd.Timedelta("30min")
    ins = x[big].copy(); ins[c] = np.nan; ins["ts"] = ins["ts"] - pd.Timedelta("1min")
    return pd.concat([x, ins]).sort_values("ts")

for z, d in data.items():
    cols = ["ec", "ph", "soil_moisture", "soil_temperature_0-7cm", "weather_rain", "irrigation_duration_minutes"]
    fig, axes = plt.subplots(len(cols), 1, figsize=(14, 12), sharex=True)
    for ax, c in zip(axes, cols):
        x = with_breaks(d, c)
        ax.plot(x.ts, x[c], lw=.6)
        ax.set_ylabel(c, fontsize=8)
        if c in ("ec", "ph", "soil_moisture"):
            nn = d[d[c].isna()]
            ax.scatter(nn.ts, np.full(len(nn), d[c].min() if d[c].notna().any() else 0), s=2, c="red", label="NaN")
            ax.legend(fontsize=6, loc="upper right")
    axes[0].set_title(f"Zone {z}: sensor time series (line breaks = gap > 30 min; red = NaN in dataset)")
    fig.tight_layout(); fig.savefig(FIG / f"timeseries_zone_{z}.png", dpi=110); plt.close(fig)

# extra: ec/ph/soil_moisture all zones overlay
for c in ["ec", "ph", "soil_moisture"]:
    fig, axes = plt.subplots(4, 1, figsize=(14, 8), sharex=False)
    for ax, z in zip(axes, ZONES):
        x = with_breaks(data[z], c); ax.plot(x.ts, x[c], lw=.5); ax.set_ylabel(f"Z{z}")
    axes[0].set_title(f"{c} per zone")
    fig.tight_layout(); fig.savefig(FIG / f"timeseries_{c}_all_zones.png", dpi=110); plt.close(fig)

# ---------- extra stats for the report ----------
extra = {}
for z, d in data.items():
    e = {}
    e["ec_zero_short_runs_kept"] = int((d.ec == 0).sum())
    e["ec_zero_dates"] = [str(d.ts[d.ec == 0].min()), str(d.ts[d.ec == 0].max())] if (d.ec == 0).any() else None
    e["sm_zero_dates"] = [str(x) for x in d.ts[d.soil_moisture == 0].dt.date.unique()]
    e["rain_pos"] = int((d.weather_rain > 0).sum()); e["rain_max"] = float(d.weather_rain.max())
    e["irr_pos"] = int((d.irrigation_duration_minutes > 0).sum()); e["irr_vals"] = sorted(d.irrigation_duration_minutes.unique().tolist())
    e["hum_100"] = int((d.weather_humidity >= 100).sum())
    e["rad_neg"] = int((d.weather_radiation < 0).sum())
    e["rad_night_pos"] = int(((d.weather_radiation > 50) & (d.ts.dt.hour.isin([0, 1, 2, 3, 22, 23]))).sum())
    e["ph_range"] = [float(d.ph.min()), float(d.ph.max())]
    e["ec_range"] = [float(d.ec.min()), float(d.ec.max())]
    e["sm_range"] = [float(d.soil_moisture.min()), float(d.soil_moisture.max())]
    e["sm_100"] = int((d.soil_moisture >= 100).sum())
    e["st_gt_air_day"] = float(((d["soil_temperature_0-7cm"] > 45)).sum())
    e["flags"] = {c: d[c].value_counts().to_dict() for c in ["ec_flag", "ph_flag", "soil_moisture_flag"]}
    e["irr_zero_with_wvpast"] = int(((d.irrigation_duration_minutes == 0) & (d.water_vol_past_4h > 0)).sum())
    extra[z] = e
(REP / "data_quality_extra.json").write_text(json.dumps(extra, indent=1, default=str))
print(miss[miss.missing > 0].to_string()); print(gaps.to_string()); print(mr.groupby(["zone", "column"]).n_records.agg(["count", "sum", "max"]))
print(pd.DataFrame(trows).to_string())
