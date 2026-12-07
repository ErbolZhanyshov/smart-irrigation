"""Build processed datasets (zones 1, 2, 4, 5) from data/raw.  No ML here.

Order of operations (all on the FULL raw series, so timestamps stay intact):
 1. Load raw, sort, check duplicates.
 2. Mark demonstrably invalid EC / pH / soil-moisture values as NaN (logged).
 3. Interpolate ONLY ec and ph, ONLY gaps spanning <= 30 min (logged).
 4. Recompute future targets from real timestamps (not 144-row shifts).
 5. Keep ALL rows (no downsampling, no row dropped unless confirmed unusable;
    every drop would be logged in reports/dropped_rows_all_zones.csv).
 6. Save features (no future columns) and targets in separate files.
    Outputs are first written to a staging dir and promoted after verification.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT, REP = ROOT / "data/raw", ROOT / "data/processed", ROOT / "reports"
ZONES = [1, 2, 4, 5]
HORIZON = pd.Timedelta("24h")
TOL = pd.Timedelta("10min")          # +-1 nominal sampling interval for the point target
MAX_WINDOW_GAP = pd.Timedelta("60min")  # max internal gap for the 24h-mean target
STAGE = ROOT / "data/processed_staging"
MAX_INTERP = pd.Timedelta("30min")   # max span of an interpolated gap
MIN_RUN = 6                          # >= 1 h of constant zeros = outage
LEGACY = ["target_point_24h", "target_mean_24h", "water_vol_to_24h",
          "real_moisture_delta"]
FLOW_L_PER_MIN = 1.1                 # inferred, see report


def runs_mask(m: pd.Series, min_len: int) -> pd.Series:
    g = (m != m.shift()).cumsum()
    size = m.groupby(g).transform("size")
    return m & (size >= min_len)


def clean(d: pd.DataFrame, zone: int):
    log = []

    def mark(idx, col, reason):
        for i in idx:
            log.append(dict(zone=zone, ts=d.at[i, "ts"], column=col,
                            old_value=d.at[i, col], new_value=np.nan,
                            action="set_missing", reason=reason))
            d.at[i, col] = np.nan

    # (a) corrupted sensor frames: impossible pH / EC => whole soil frame invalid
    frame = (d.ph <= 0) | (d.ph > 9) | (d.ec.abs() > 2000)
    for col in ["ec", "ph", "soil_moisture"]:
        mark(d.index[frame & d[col].notna()], col,
             "corrupt sensor frame (pH<=0 or pH>9 or |EC|>2000 in same record)")
    # (b) EC exactly 0 only when sustained (outage); short zeros are kept
    z = runs_mask(d.ec == 0, MIN_RUN)
    mark(d.index[z], "ec", f"EC==0 for >= {MIN_RUN} consecutive records (sensor outage)")
    # (c) soil moisture exactly 0 sustained, or isolated 0 with both neighbours >10 away
    z = runs_mask(d.soil_moisture == 0, MIN_RUN)
    prev, nxt = d.soil_moisture.shift(), d.soil_moisture.shift(-1)
    iso = (d.soil_moisture == 0) & (prev - 0 > 10) & (nxt - 0 > 10)
    mark(d.index[z | iso], "soil_moisture", "soil moisture 0 sustained or isolated glitch")
    # (d) isolated implausible pH drop/spike (neighbours differ by > 2 units)
    p, n = d.ph.shift(), d.ph.shift(-1)
    spike = d.ph.notna() & ((d.ph - p).abs() > 2) & ((d.ph - n).abs() > 2)
    mark(d.index[spike], "ph", "isolated pH jump > 2 units vs both neighbours")

    # kept-zero audit
    audit = dict(ec_zero_kept=int(((d.ec == 0)).sum()),
                 sm_zero_kept=int(((d.soil_moisture == 0)).sum()))

    # interpolation (time based, ec & ph only, span <= 30 min)
    for col in ["ec", "ph"]:
        s = d[col]
        valid_ts = d["ts"].where(s.notna())
        prev_ts, next_ts = valid_ts.ffill(), valid_ts.bfill()
        ok = s.isna() & ((next_ts - prev_ts) <= MAX_INTERP)
        interp = pd.Series(s.values, index=d["ts"]).interpolate("time").values
        for i in d.index[ok]:
            log.append(dict(zone=zone, ts=d.at[i, "ts"], column=col, old_value=np.nan,
                            new_value=interp[i], action="interpolated",
                            reason="time interpolation, gap <= 30 min"))
            d.at[i, col] = interp[i]
    cols = ["zone", "ts", "column", "old_value", "new_value", "action", "reason"]
    return d, pd.DataFrame(log, columns=cols), audit


def make_targets(d: pd.DataFrame) -> pd.DataFrame:
    """Future targets from real timestamps. Row i = source time ts_i.

    target_sm_24h_point : soil moisture of the valid record closest to ts+24h,
                          only if |offset| <= TOL (10 min); else NaN.
    target_sm_24h_mean  : mean soil moisture of valid records in (ts, ts+24h],
                          only if >=108 valid records, window fully observed and no
                          internal gap > 60 min; else NaN.
    No interpolation / extrapolation; nothing is bridged across missing periods.
    """
    ts_i = d["ts"].astype("int64").values
    sm = d["soil_moisture"].values
    irr = d["irrigation_duration_minutes"].values
    H, TL, MG = HORIZON.value, TOL.value, MAX_WINDOW_GAP.value
    n = len(d)
    point = np.full(n, np.nan)
    t_ts = np.full(n, np.datetime64("NaT"), dtype="datetime64[ns]")
    off = np.full(n, np.nan)
    mean = np.full(n, np.nan)
    nvalid = np.zeros(n, int)
    irr24 = np.full(n, np.nan)
    valid = ~np.isnan(sm)
    vidx = np.flatnonzero(valid)
    for k in range(n):
        end = ts_i[k] + H
        lo = np.searchsorted(ts_i, ts_i[k], "right")
        hi = np.searchsorted(ts_i, end, "right")
        # point target (nearest valid record within tolerance)
        j0 = np.searchsorted(ts_i, end - TL, "left")
        j1 = np.searchsorted(ts_i, end + TL, "right")
        cand = [j for j in range(j0, j1) if valid[j]]
        if cand and not np.isnan(sm[k]):
            j = min(cand, key=lambda j: abs(ts_i[j] - end))
            point[k] = sm[j]
            t_ts[k] = d["ts"].values[j]
            off[k] = (ts_i[j] - end) / 60e9
        # window-based targets: window must be fully observed
        if ts_i[-1] < end - TL:
            continue
        w = np.flatnonzero(valid[lo:hi]) + lo
        nvalid[k] = len(w)
        if len(w) >= 108:
            pts = np.concatenate([[ts_i[k]], ts_i[w], [end]])
            if np.diff(pts).max() <= MG:
                mean[k] = sm[w].mean()
        # reconstructed irrigation minutes (actuator log), same coverage rule
        rec = ts_i[lo:hi]
        if len(rec) >= 108 and np.diff(np.concatenate([[ts_i[k]], rec, [end]])).max() <= MG:
            irr24[k] = irr[lo:hi].sum()
    out = pd.DataFrame({"ts": d["ts"]})
    out["target_ts_24h"] = t_ts
    out["target_offset_min"] = off
    out["target_sm_24h_point"] = point
    out["target_sm_delta_24h"] = point - sm
    out["target_sm_24h_mean"] = mean
    out["n_valid_sm_next_24h"] = nvalid
    out["irrigation_min_next_24h_UNVERIFIED"] = irr24
    for c in LEGACY:
        out["legacy_" + c] = d[c].values
    return out


def add_flags(d: pd.DataFrame, raw: pd.DataFrame, log: pd.DataFrame) -> pd.DataFrame:
    """Quality flags: 0 = original, 1 = set to NaN, 2 = interpolated."""
    d = d.copy()
    for col in ["ec", "ph", "soil_moisture"]:
        f = np.zeros(len(d), dtype=int)
        for act, code in [("set_missing", 1), ("interpolated", 2)]:
            ts = log.loc[(log.column == col) & (log.action == act), "ts"]
            f[d["ts"].isin(ts).values] = code
        d[f"{col}_flag"] = f
    # kept but suspicious: EC==0 in a short run (<MIN_RUN) -> documented, not removed
    d["ec_zero_kept_flag"] = ((d.ec == 0)).astype(int)
    d["sm_zero_kept_flag"] = ((d.soil_moisture == 0)).astype(int)
    d["gap_prev_min"] = d["ts"].diff().dt.total_seconds().div(60)
    return d


def main():
    STAGE.mkdir(exist_ok=True)
    summary, all_logs, dropped = {}, [], []
    for z in ZONES:
        raw = pd.read_csv(RAW / f"dataset_zone_{z}_preprocessed.csv", parse_dates=["ts"])
        n_raw = len(raw)
        assert raw.ts.is_monotonic_increasing and not raw.ts.duplicated().any()
        d, log, audit = clean(raw.copy(), z)
        log.to_csv(STAGE / f"cleaning_report_zone_{z}.csv", index=False)
        all_logs.append(log)
        tg = make_targets(d)
        feats = add_flags(d.drop(columns=LEGACY), raw, log)
        # no row is confirmed unusable: nothing dropped
        assert len(feats) == len(tg) == n_raw
        feats.to_csv(STAGE / f"zone_{z}_cleaned.csv", index=False)
        tg.to_csv(STAGE / f"zone_{z}_targets.csv", index=False)
        dt = raw.ts.diff().dt.total_seconds() / 60
        summary[z] = dict(
            raw_rows=n_raw, processed_rows=len(feats), rows_excluded=n_raw - len(feats),
            span=[str(raw.ts.min()), str(raw.ts.max())],
            interval_min_pct=dict(le10=round(float((dt <= 10).mean()), 4),
                                  le20=round(float((dt <= 20).mean()), 4),
                                  le30=round(float((dt <= 30).mean()), 4)),
            gaps_over_30min=int((dt > 30).sum()), max_gap_min=float(dt.max()),
            modifications=log.groupby(["column", "action", "reason"]).size()
                             .rename("n").reset_index().to_dict("records"),
            missing_after=feats[["ec", "ph", "soil_moisture"]].isna().sum().to_dict(),
            targets=dict(
                point_valid=int(tg.target_sm_24h_point.notna().sum()),
                point_missing=int(tg.target_sm_24h_point.isna().sum()),
                mean_valid=int(tg.target_sm_24h_mean.notna().sum()),
                mean_missing=int(tg.target_sm_24h_mean.isna().sum()),
                max_abs_offset_min=float(tg.target_offset_min.abs().max())),
            **audit)
    pd.concat([l for l in all_logs if len(l)]).to_csv(STAGE / "cleaning_report_all_zones.csv", index=False)
    pd.DataFrame(dropped, columns=["zone", "ts", "reason"]).to_csv(
        STAGE / "dropped_rows_all_zones.csv", index=False)
    (STAGE / "processing_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    verify_and_promote(summary)
    print(json.dumps(summary, indent=2, default=str))


def verify_and_promote(summary):
    """Verify staged outputs; only then replace the old processed files."""
    for z in ZONES:
        f = pd.read_csv(STAGE / f"zone_{z}_cleaned.csv", parse_dates=["ts"])
        t = pd.read_csv(STAGE / f"zone_{z}_targets.csv", parse_dates=["ts", "target_ts_24h"])
        assert len(f) == summary[z]["raw_rows"] - summary[z]["rows_excluded"]
        assert f.ts.is_monotonic_increasing and (f.ts.values == t.ts.values).all()
        ok = t.target_ts_24h.notna()
        delta = (t.target_ts_24h[ok] - t.ts[ok] - HORIZON).dt.total_seconds().abs()
        assert (delta <= TOL.total_seconds()).all()      # alignment
        assert (t.target_ts_24h[ok] > t.ts[ok]).all()    # strictly future
        assert {"ec", "ph"} <= set(f.columns)
        assert not set(LEGACY) & set(f.columns)
    # promote
    for old in OUT.glob("zone_*_*.csv"):
        old.unlink()
    for new in STAGE.glob("zone_*.csv"):
        new.replace(OUT / new.name)
    for name in ["cleaning_report_all_zones.csv", "dropped_rows_all_zones.csv",
                 "processing_summary.json"] + [f"cleaning_report_zone_{z}.csv" for z in ZONES]:
        (STAGE / name).replace(REP / name)
    STAGE.rmdir()


if __name__ == "__main__":
    main()
