"""EDA Aşama 5: Anlık Toprak Durumu Modeli için keşifsel veri analizi (EDA).

Bu betik model eğitmez. Salt okunur girdi: data/processed/cleaned/zone_{1,2,4,5}_cleaned.csv.
Çıktılar (varsayılan): reports/eda/phase_5/*.csv, eda_phase_5_summary.json, figures/*.png ve
reports/eda_phase_5_report.md.

Kural: özellik ve pencere kararlarına dayanak olan her analiz yalnızca EĞİTİM bölümünde yapılır
(her hedefin kendi kronolojik %70'lik bölümü, bkz. soil_state_features.split_bounds). Betimsel
istatistikler, eksik veri ve bölge karşılaştırmaları tüm veriyi kullanır ve hiçbir karar için
kullanılmaz. Böylece EDA, doğrulama ve test dönemlerinden bilgi sızdırmaz.

Kullanım:
    python -m src.data.eda_phase_5_soil_state [--out DIR] [--mi-rows N]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.feature_selection import mutual_info_regression

from src.data.soil_state_features import (
    ACTIVE_ZONES,
    COMBINED,
    CURRENT_INPUTS,
    DEFAULT_WINDOWS,
    EDA_WINDOWS,
    HistoryWindows,
    SLOTS_PER_HOUR,
    TARGETS,
    TARGET_LABELS,
    TARGET_SHORT_LABELS,
    build_dataset_frame,
    get_feature_columns,
    history_feature_names,
    partition,
    split_bounds,
)

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "reports/eda/phase_5"
REPORT_PATH = ROOT / "reports/eda_phase_5_report.md"

ZONES = list(ACTIVE_ZONES)
ZONE_COLORS = {1: "#1b9e77", 2: "#d95f02", 4: "#7570b3", 5: "#e7298a", COMBINED: "#222222"}
RANDOM_STATE = 42
MIN_PAIRS = 200
LAG_HOURS = list(range(0, 73))
BEST_LAG_SEARCH_HOURS = 12  # physical response delay; the 24 h diurnal echo is reported separately
OFFSETS_MIN = [-60, -30, 0, 30, 60, 120, 240, 360, 720, 1080, 1440]
STRENGTH_STRONG, STRENGTH_MODERATE = 0.5, 0.3
WINDOW_GAIN_THRESHOLD = 0.05
MAX_RECOMMENDED_WINDOW_H = 24  # response times found below are < 24 h; longer windows can stand in for the season

BASE_FEATURE_OF = {
    "rain_sum_past": "weather_rain",
    "irr_min_past": "irrigation_duration_minutes",
    "temp_roll_mean": "weather_temp",
    "humidity_roll_mean": "weather_humidity",
}
FAMILY_LABELS = {
    "rain_sum_past": "Yağış toplamı",
    "irr_min_past": "Sulama süresi toplamı",
    "temp_roll_mean": "Hava sıcaklığı ortalaması",
    "humidity_roll_mean": "Bağıl nem ortalaması",
}
# Keep the pre-EDA reference fixed so adopting a window doesn't erase its evidence on reruns.
INITIAL_WINDOWS = HistoryWindows()
FAMILY_WINDOWS = {
    "rain_sum_past": (INITIAL_WINDOWS.rain_sum_hours, EDA_WINDOWS.rain_sum_hours),
    "irr_min_past": (INITIAL_WINDOWS.irrigation_sum_hours, EDA_WINDOWS.irrigation_sum_hours),
    "temp_roll_mean": (INITIAL_WINDOWS.weather_mean_hours, EDA_WINDOWS.weather_mean_hours),
    "humidity_roll_mean": (INITIAL_WINDOWS.weather_mean_hours, EDA_WINDOWS.weather_mean_hours),
}
INPUT_LABELS = {
    "weather_temp": "Hava sıcaklığı",
    "weather_humidity": "Bağıl nem",
    "weather_rain": "Yağış",
    "irrigation_duration_minutes": "Sulama süresi",
}


# ------------------------------------------------------------------ loading


def dataset_names() -> List[str]:
    return [f"zone_{z}" for z in ZONES] + [COMBINED]


def load_frames() -> Dict[str, pd.DataFrame]:
    """Features (wide candidate windows) and the five targets of every zone plus the stacked combined frame."""
    frames = {f"zone_{z}": build_dataset_frame(f"zone_{z}", EDA_WINDOWS) for z in ZONES}
    stacked = pd.concat([frames[f"zone_{z}"] for z in ZONES], ignore_index=True)
    frames[COMBINED] = stacked.sort_values(["ts", "zone_id"]).reset_index(drop=True)
    return frames


def target_bounds(frame: pd.DataFrame, key: str) -> Dict[str, Any]:
    return split_bounds(frame.loc[frame[f"target_{key}"].notna(), "ts"])


def train_partition(frame: pd.DataFrame, key: str) -> pd.DataFrame:
    return partition(frame, f"target_{key}", target_bounds(frame, key))["train"]


def stride_sample(frame: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    """Deterministic, time-ordered subsample (every k-th row) used only to bound mutual-information cost."""
    if len(frame) <= max_rows:
        return frame
    return frame.iloc[:: int(np.ceil(len(frame) / max_rows))]


# ------------------------------------------------------------------ A. descriptive statistics, B. missingness, C. zero inflation


def descriptive_stats(frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    variables = [(c, c, "girdi") for c in CURRENT_INPUTS] + [(f"target_{k}", k, "hedef") for k in TARGETS]
    for name in dataset_names():
        for column, key, role in variables:
            series = frames[name][column]
            valid = series.dropna()
            q = valid.quantile([0.05, 0.25, 0.5, 0.75, 0.95]) if len(valid) else pd.Series([np.nan] * 5, index=[0.05, 0.25, 0.5, 0.75, 0.95])
            rows.append({
                "dataset": name,
                "variable": key,
                "role": role,
                "n_valid": int(len(valid)),
                "missing_pct": round(100.0 * float(series.isna().mean()), 2),
                "mean": float(valid.mean()) if len(valid) else np.nan,
                "std": float(valid.std()) if len(valid) > 1 else np.nan,
                "min": float(valid.min()) if len(valid) else np.nan,
                "p05": float(q[0.05]),
                "p25": float(q[0.25]),
                "median": float(q[0.5]),
                "p75": float(q[0.75]),
                "p95": float(q[0.95]),
                "max": float(valid.max()) if len(valid) else np.nan,
                "skew": float(skew(valid)) if len(valid) > 2 else np.nan,
            })
    return pd.DataFrame(rows).round(4)


def _longest_invalid_run(valid: pd.Series, ts: pd.Series) -> Tuple[int, float]:
    """(rows, hours) of the longest consecutive run of invalid target values."""
    invalid = ~valid.to_numpy()
    if not invalid.any():
        return 0, 0.0
    run_id = np.cumsum(np.r_[True, invalid[1:] != invalid[:-1]])
    best_rows, best_hours = 0, 0.0
    ts_values = ts.to_numpy()
    for rid in np.unique(run_id[invalid]):
        idx = np.flatnonzero((run_id == rid) & invalid)
        rows = len(idx)
        hours = float((ts_values[idx[-1]] - ts_values[idx[0]]) / np.timedelta64(1, "h")) + 1 / SLOTS_PER_HOUR
        if rows > best_rows:
            best_rows, best_hours = rows, hours
    return best_rows, round(best_hours, 2)


def missingness(frames: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    summary, monthly = [], []
    for z in ZONES:
        frame = frames[f"zone_{z}"]
        first_ts, last_ts = frame["ts"].min(), frame["ts"].max()
        month = frame["ts"].dt.to_period("M")
        for key in TARGETS:
            valid = frame[f"target_{key}"].notna()
            bounds = target_bounds(frame, key)
            parts = partition(frame, f"target_{key}", bounds)
            run_rows, run_hours = _longest_invalid_run(valid.reset_index(drop=True), frame["ts"].reset_index(drop=True))
            summary.append({
                "zone": z,
                "target": key,
                "rows": int(len(frame)),
                "valid_rows": int(valid.sum()),
                "missing_pct": round(100.0 * float((~valid).mean()), 2),
                "longest_invalid_run_rows": run_rows,
                "longest_invalid_run_hours": run_hours,
                "first_valid_ts": frame.loc[valid, "ts"].min(),
                "last_valid_ts": frame.loc[valid, "ts"].max(),
                "train_rows": int(len(parts["train"])),
                "val_rows": int(len(parts["val"])),
                "test_rows": int(len(parts["test"])),
                "train_end": bounds["train_end"],
                "test_floor": bounds["test_floor"],
            })
            counts = valid.groupby(month).sum()
            for period, n_valid in counts.items():
                start = max(period.start_time, first_ts.floor("10min"))
                end = min(period.end_time, last_ts)
                expected = max(1, int((end - start) / pd.Timedelta(minutes=10)) + 1)
                monthly.append({
                    "zone": z,
                    "target": key,
                    "month": str(period),
                    "valid_rows": int(n_valid),
                    "expected_slots": expected,
                    "valid_pct_of_calendar": round(min(100.0, 100.0 * n_valid / expected), 2),
                })
    return pd.DataFrame(summary), pd.DataFrame(monthly)


def zero_inflation(frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name in dataset_names():
        frame = frames[name]
        days = frame["ts"].dt.floor("D")
        for column in ("weather_rain", "irrigation_duration_minutes"):
            values = frame[column].dropna()
            positive = values[values > 0]
            daily_any = (frame[column].fillna(0) > 0).groupby(days).any()
            rows.append({
                "dataset": name,
                "variable": column,
                "rows": int(len(values)),
                "zero_share_pct": round(100.0 * float((values <= 0).mean()), 2),
                "positive_rows": int(len(positive)),
                "days_observed": int(daily_any.size),
                "days_with_event_pct": round(100.0 * float(daily_any.mean()), 2),
                "positive_mean": float(positive.mean()) if len(positive) else np.nan,
                "positive_median": float(positive.median()) if len(positive) else np.nan,
                "positive_p95": float(positive.quantile(0.95)) if len(positive) else np.nan,
                "positive_max": float(positive.max()) if len(positive) else np.nan,
            })
    return pd.DataFrame(rows).round(4)


# ------------------------------------------------------------------ E. associations and window curves


def candidate_features() -> List[str]:
    return CURRENT_INPUTS + history_feature_names(EDA_WINDOWS)


def association_table(frames: Dict[str, pd.DataFrame], mi_rows: int) -> pd.DataFrame:
    """Pearson, Spearman and mutual information of every candidate feature with every target (training rows only)."""
    rows = []
    for name in dataset_names():
        for key in TARGETS:
            train = train_partition(frames[name], key)
            ycol = f"target_{key}"
            for feature in candidate_features():
                pair = train[[feature, ycol]].dropna()
                pearson = spearman = mi = np.nan
                if len(pair) >= MIN_PAIRS and pair[feature].nunique() > 2 and pair[ycol].nunique() > 2:
                    pearson = pair[feature].corr(pair[ycol])
                    spearman = pair[feature].corr(pair[ycol], method="spearman")
                    sample = stride_sample(pair, mi_rows)
                    mi = float(
                        mutual_info_regression(
                            sample[[feature]].to_numpy(), sample[ycol].to_numpy(), n_neighbors=3, random_state=RANDOM_STATE
                        )[0]
                    )
                rows.append({
                    "dataset": name,
                    "target": key,
                    "feature": feature,
                    "n": int(len(pair)),
                    "pearson": pearson,
                    "spearman": spearman,
                    "mutual_info": mi,
                })
    return pd.DataFrame(rows).round(4)


def window_curves(assoc: pd.DataFrame) -> pd.DataFrame:
    """Association as a function of the window length (0 h = the current value) for each feature family."""
    lookup = assoc.set_index(["dataset", "target", "feature"])
    rows = []
    for family, base in BASE_FEATURE_OF.items():
        windows = (0,) + tuple(FAMILY_WINDOWS[family][1])
        for dataset in dataset_names():
            for key in TARGETS:
                for window in windows:
                    feature = base if window == 0 else f"{family}_{window}h"
                    if (dataset, key, feature) not in lookup.index:
                        continue
                    rec = lookup.loc[(dataset, key, feature)]
                    rows.append({
                        "family": family,
                        "dataset": dataset,
                        "target": key,
                        "window_hours": window,
                        "feature": feature,
                        "n": int(rec["n"]),
                        "spearman": rec["spearman"],
                        "abs_spearman": abs(rec["spearman"]) if pd.notna(rec["spearman"]) else np.nan,
                        "mutual_info": rec["mutual_info"],
                    })
    return pd.DataFrame(rows)


def seasonal_proxy_table(frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """|Spearman| between every candidate feature and elapsed time on each zone's training rows (mean over zones).

    A high value means the feature drifts with the season and could act as a calendar proxy under a chronological split."""
    rows = []
    for feature in candidate_features():
        values = []
        for z in ZONES:
            train = train_partition(frames[f"zone_{z}"], "soil_moisture")
            pair = pd.DataFrame({"x": train[feature], "t": (train["ts"] - train["ts"].min()).dt.total_seconds()}).dropna()
            if len(pair) >= MIN_PAIRS and pair["x"].nunique() > 2:
                values.append(abs(pair["x"].corr(pair["t"], method="spearman")))
        rows.append({"feature": feature, "abs_spearman_with_time": float(np.mean(values)) if values else np.nan})
    return pd.DataFrame(rows).round(4)


def window_recommendations(curves: pd.DataFrame, season: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Rule: an extra window is justified if it beats the best planned window by >= 0.05 |rho| in the combined data and
    also beats it in at least 3 of the 4 zones. It is recommended only if it is also <= 24 h long (see MAX_RECOMMENDED_WINDOW_H)."""
    season_of = {} if season is None else season.set_index("feature")["abs_spearman_with_time"].to_dict()
    rows = []
    for family, (planned, extended) in FAMILY_WINDOWS.items():
        extra = [w for w in extended if w not in planned]
        for key in TARGETS:
            sub = curves[(curves["family"] == family) & (curves["target"] == key)]
            comb = sub[sub["dataset"] == COMBINED].set_index("window_hours")["abs_spearman"]
            if comb.empty or comb.reindex(list(planned)).isna().all():
                continue
            best_planned_w = int(comb.reindex(list(planned)).idxmax())
            best_planned = float(comb.reindex(list(planned)).max())
            candidates = comb.reindex(extra).dropna()
            if candidates.empty:
                continue
            best_extra_w = int(candidates.idxmax())
            best_extra = float(candidates.max())
            zones_better = 0
            for z in ZONES:
                zsub = sub[sub["dataset"] == f"zone_{z}"].set_index("window_hours")["abs_spearman"]
                zp = zsub.reindex(list(planned)).max()
                if pd.notna(zsub.get(best_extra_w, np.nan)) and pd.notna(zp) and zsub[best_extra_w] > zp:
                    zones_better += 1
            gain = best_extra - best_planned
            justified = bool(gain >= WINDOW_GAIN_THRESHOLD and zones_better >= 3)
            rows.append({
                "family": family,
                "target": key,
                "best_planned_window_h": best_planned_w,
                "best_planned_abs_spearman": round(best_planned, 4),
                "best_extra_window_h": best_extra_w,
                "best_extra_abs_spearman": round(best_extra, 4),
                "gain": round(gain, 4),
                "zones_better": zones_better,
                "justified": justified,
                "recommended": bool(justified and best_extra_w <= MAX_RECOMMENDED_WINDOW_H),
                "best_extra_abs_corr_with_time": season_of.get(f"{family}_{best_extra_w}h", np.nan),
            })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ F. lagged response


def temperature_lag_table(frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """corr(soil temperature(t), air temperature(t - lag)) on the training rows of each zone."""
    rows = []
    for z in ZONES:
        frame = frames[f"zone_{z}"]
        grid = frame.set_index("ts")[["weather_temp", "target_soil_temp_0_7cm", "target_soil_temp_7_18cm"]].asfreq("10min")
        for key in ("soil_temp_0_7cm", "soil_temp_7_18cm"):
            train_ts = train_partition(frame, key)["ts"]
            y = grid[f"target_{key}"].reindex(train_ts)
            for lag in LAG_HOURS:
                x = grid["weather_temp"].shift(lag * SLOTS_PER_HOUR).reindex(train_ts)
                pair = pd.DataFrame({"x": x, "y": y}).dropna()
                rows.append({
                    "zone": z,
                    "target": key,
                    "lag_hours": lag,
                    "n": int(len(pair)),
                    "pearson_r": float(pair["x"].corr(pair["y"])) if len(pair) >= MIN_PAIRS else np.nan,
                })
    return pd.DataFrame(rows).round(4)


def best_temperature_lag(lags: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (zone, key), sub in lags.groupby(["zone", "target"]):
        sub = sub.set_index("lag_hours")["pearson_r"]
        window = sub.loc[:BEST_LAG_SEARCH_HOURS]
        best = int(window.idxmax())
        rows.append({
            "zone": zone,
            "target": key,
            "best_lag_hours": best,
            "r_at_best_lag": float(window.max()),
            "r_at_lag_0": float(sub.loc[0]),
            "r_at_lag_24h": float(sub.loc[24]),
        })
    return pd.DataFrame(rows).round(4)


def event_response(frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Change of each target after isolated irrigation / rain events (no event in the previous 60 minutes).

    Only events whose 24 h response window lies inside the training partition are used."""
    rows = []
    horizon = pd.Timedelta(minutes=max(OFFSETS_MIN))
    for z in ZONES:
        frame = frames[f"zone_{z}"]
        grid = frame.set_index("ts").asfreq("10min")
        for event, column in (("sulama", "irrigation_duration_minutes"), ("yağış", "weather_rain")):
            active = grid[column].fillna(0) > 0
            recent = pd.concat([active.shift(k, fill_value=False) for k in range(1, 7)], axis=1).any(axis=1)
            starts = grid.index[active & ~recent]
            for key in TARGETS:
                bounds = target_bounds(frame, key)
                usable = starts[(starts <= bounds["train_end"] - horizon)]
                series = grid[f"target_{key}"]
                baseline = series.reindex(usable - pd.Timedelta(minutes=10))
                for offset in OFFSETS_MIN:
                    delta = (series.reindex(usable + pd.Timedelta(minutes=offset)).to_numpy() - baseline.to_numpy())
                    delta = delta[~np.isnan(delta)]
                    rows.append({
                        "zone": z,
                        "event": event,
                        "target": key,
                        "offset_min": offset,
                        "n_events": int(len(usable)),
                        "n_matched": int(len(delta)),
                        "mean_delta": float(np.mean(delta)) if len(delta) else np.nan,
                        "median_delta": float(np.median(delta)) if len(delta) else np.nan,
                        "q25_delta": float(np.percentile(delta, 25)) if len(delta) else np.nan,
                        "q75_delta": float(np.percentile(delta, 75)) if len(delta) else np.nan,
                        "pct_positive": float(100.0 * np.mean(delta > 0)) if len(delta) else np.nan,
                    })
    return pd.DataFrame(rows).round(4)


def event_summary(events: pd.DataFrame) -> pd.DataFrame:
    """Peak and half-life of the mean response of every target after each event type."""
    rows = []
    for (zone, event, key), sub in events.groupby(["zone", "event", "target"]):
        after = sub[sub["offset_min"] >= 0].set_index("offset_min")["mean_delta"].dropna()
        if after.empty:
            continue
        peak_offset = int(after.abs().idxmax())
        peak = float(after[peak_offset])
        half_life = np.nan
        if peak != 0:
            later = after.loc[peak_offset:].iloc[1:]
            fallen = later[np.abs(later) <= 0.5 * abs(peak)]
            if not fallen.empty:
                half_life = int(fallen.index[0])
        rows.append({
            "zone": zone,
            "event": event,
            "target": key,
            "n_events": int(sub["n_events"].iloc[0]),
            "peak_offset_min": peak_offset,
            "peak_mean_delta": round(peak, 4),
            "half_life_min": half_life,
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ G. redundancy


def vif_table(features: pd.DataFrame) -> pd.DataFrame:
    """Variance inflation factors from the inverse correlation matrix of the complete cases."""
    complete = features.dropna()
    complete = complete.loc[:, complete.std() > 0]
    corr = np.corrcoef(complete.to_numpy(dtype=float), rowvar=False)
    try:
        inverse = np.linalg.inv(corr)
    except np.linalg.LinAlgError:
        inverse = np.linalg.pinv(corr)
    return pd.DataFrame({"feature": complete.columns, "vif": np.diag(inverse), "n": len(complete)})


def redundancy(frames: Dict[str, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    planned = get_feature_columns(False, DEFAULT_WINDOWS)
    extended = candidate_features()
    vif_rows = []
    sets = {"planned": planned, "extended": extended}
    for name in dataset_names():
        train = train_partition(frames[name], "soil_temp_0_7cm")
        for set_name, cols in sets.items():
            if set_name == "extended" and name != COMBINED:
                continue
            table = vif_table(train[cols])
            table.insert(0, "feature_set", set_name)
            table.insert(0, "dataset", name)
            vif_rows.append(table)
    base = train_partition(frames[COMBINED], "soil_temp_0_7cm")[planned].dropna()
    corr_rows = []
    for method in ("pearson", "spearman"):
        matrix = base.corr(method=method)
        for a in planned:
            for b in planned:
                corr_rows.append({"method": method, "feature_a": a, "feature_b": b, "correlation": float(matrix.loc[a, b])})
    return pd.concat(vif_rows, ignore_index=True).round(4), pd.DataFrame(corr_rows).round(4)


# ------------------------------------------------------------------ H. zone differences and shared signals


def zone_differences(frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    stacked = frames[COMBINED]
    for key in TARGETS:
        column = f"target_{key}"
        valid = stacked[stacked[column].notna()]
        grand = valid[column].mean()
        total = float(((valid[column] - grand) ** 2).sum())
        groups = valid.groupby("zone_id")[column]
        between = float((groups.count() * (groups.mean() - grand) ** 2).sum())
        eta2 = between / total if total > 0 else np.nan
        for zone, values in groups:
            rows.append({
                "target": key,
                "zone": int(zone),
                "n": int(len(values)),
                "mean": float(values.mean()),
                "std": float(values.std()),
                "p05": float(values.quantile(0.05)),
                "p95": float(values.quantile(0.95)),
                "min": float(values.min()),
                "max": float(values.max()),
                "eta_squared_zone": eta2,
            })
    return pd.DataFrame(rows).round(4)


def shared_signal_check(frames: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Share of identical values (and correlation) between zone pairs at common timestamps."""
    variables = [(c, c) for c in CURRENT_INPUTS] + [(f"target_{k}", k) for k in TARGETS]
    rows = []
    for column, name in variables:
        for i, a in enumerate(ZONES):
            for b in ZONES[i + 1:]:
                joined = (
                    frames[f"zone_{a}"].set_index("ts")[[column]]
                    .join(frames[f"zone_{b}"].set_index("ts")[[column]], how="inner", lsuffix="_a", rsuffix="_b")
                    .dropna()
                )
                if joined.empty:
                    continue
                x, y = joined[f"{column}_a"], joined[f"{column}_b"]
                rows.append({
                    "variable": name,
                    "zone_a": a,
                    "zone_b": b,
                    "n_common": int(len(joined)),
                    "identical_share": float(np.mean(np.isclose(x, y, atol=1e-9))),
                    "correlation": float(x.corr(y)) if x.std() > 0 and y.std() > 0 else np.nan,
                })
    return pd.DataFrame(rows).round(4)


# ------------------------------------------------------------------ conclusions


def strength_label(value: float) -> str:
    if value >= STRENGTH_STRONG:
        return "güçlü"
    if value >= STRENGTH_MODERATE:
        return "orta"
    return "zayıf"


def build_conclusions(
    assoc: pd.DataFrame,
    recs: pd.DataFrame,
    best_lags: pd.DataFrame,
    events_sum: pd.DataFrame,
    zone_diff: pd.DataFrame,
    shared: pd.DataFrame,
) -> Dict[str, Any]:
    planned = set(get_feature_columns(False, DEFAULT_WINDOWS))
    per_target: Dict[str, Any] = {}
    for key in TARGETS:
        sub = assoc[(assoc["target"] == key) & (assoc["feature"].isin(planned))].copy()
        sub["abs_spearman"] = sub["spearman"].abs()
        zone_best = [
            sub[sub["dataset"] == f"zone_{z}"].sort_values("abs_spearman", ascending=False).head(1) for z in ZONES
        ]
        zone_best_values = [float(b["abs_spearman"].iloc[0]) for b in zone_best if len(b) and pd.notna(b["abs_spearman"].iloc[0])]
        mean_best = float(np.mean(zone_best_values)) if zone_best_values else float("nan")
        comb = sub[sub["dataset"] == COMBINED].sort_values("abs_spearman", ascending=False)
        top = comb.iloc[0] if len(comb) else None
        per_target[key] = {
            "label": TARGET_LABELS[key],
            "mean_best_abs_spearman_by_zone": round(mean_best, 4),
            "strength": strength_label(mean_best) if np.isfinite(mean_best) else "belirsiz",
            "combined_best_feature": None if top is None else str(top["feature"]),
            "combined_best_abs_spearman": None if top is None else round(float(top["abs_spearman"]), 4),
            "combined_best_mutual_info": None if top is None else round(float(top["mutual_info"]), 4),
            "zone_best_features": {
                str(z): (str(b["feature"].iloc[0]) if len(b) else None) for z, b in zip(ZONES, zone_best)
            },
        }
    justified = recs[recs["justified"]] if len(recs) else recs
    recommended = recs[recs["recommended"]] if len(recs) else recs
    rejected_long = justified[~justified["recommended"]] if len(justified) else justified
    eta = zone_diff.drop_duplicates("target").set_index("target")["eta_squared_zone"].to_dict()
    identical = shared.groupby("variable")["identical_share"].min().to_dict()
    lag_summary = {
        key: {
            "median_best_lag_hours": float(sub["best_lag_hours"].median()),
            "r_at_best_lag": float(sub["r_at_best_lag"].mean()),
            "r_at_lag_0": float(sub["r_at_lag_0"].mean()),
        }
        for key, sub in best_lags.groupby("target")
    }
    moisture_events = events_sum[events_sum["target"] == "soil_moisture"]
    event_summary_json = {
        event: {
            "median_peak_offset_min": float(sub["peak_offset_min"].median()),
            "median_half_life_min": float(sub["half_life_min"].median()) if sub["half_life_min"].notna().any() else None,
            "zones_with_half_life": int(sub["half_life_min"].notna().sum()),
            "zones_with_positive_peak": int((sub["peak_mean_delta"] > 0).sum()),
            "zones": int(len(sub)),
        }
        for event, sub in moisture_events.groupby("event")
    }
    return {
        "targets": per_target,
        "justified_window_changes": json.loads(justified.to_json(orient="records")) if len(justified) else [],
        "recommended_window_changes": json.loads(recommended.to_json(orient="records")) if len(recommended) else [],
        "rejected_long_window_changes": json.loads(rejected_long.to_json(orient="records")) if len(rejected_long) else [],
        "recommended_history_windows": recommended_history_windows(recs),
        "current_history_windows": {
            "rain_sum_hours": list(DEFAULT_WINDOWS.rain_sum_hours),
            "irrigation_sum_hours": list(DEFAULT_WINDOWS.irrigation_sum_hours),
            "weather_mean_hours": list(DEFAULT_WINDOWS.weather_mean_hours),
        },
        "zone_eta_squared": {k: round(float(v), 4) for k, v in eta.items()},
        "min_identical_share_across_zones": {k: round(float(v), 4) for k, v in identical.items()},
        "temperature_lag": lag_summary,
        "moisture_event_response": event_summary_json,
        "thresholds": {
            "strong_abs_spearman": STRENGTH_STRONG,
            "moderate_abs_spearman": STRENGTH_MODERATE,
            "window_gain": WINDOW_GAIN_THRESHOLD,
            "max_recommended_window_h": MAX_RECOMMENDED_WINDOW_H,
        },
    }


def recommended_history_windows(recs: pd.DataFrame) -> Dict[str, List[int]]:
    """Window lengths the EDA recommends: the current ones plus every recommended extra window of the same family."""
    extra = {family: set() for family in FAMILY_WINDOWS}
    if len(recs):
        for _, r in recs[recs["recommended"]].iterrows():
            extra[r["family"]].add(int(r["best_extra_window_h"]))
    return {
        "rain_sum_hours": sorted(set(DEFAULT_WINDOWS.rain_sum_hours) | extra["rain_sum_past"]),
        "irrigation_sum_hours": sorted(set(DEFAULT_WINDOWS.irrigation_sum_hours) | extra["irr_min_past"]),
        "weather_mean_hours": sorted(set(DEFAULT_WINDOWS.weather_mean_hours) | extra["temp_roll_mean"] | extra["humidity_roll_mean"]),
    }


# ------------------------------------------------------------------ figures


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def make_figures(
    out_fig: Path,
    frames: Dict[str, pd.DataFrame],
    missing_monthly: pd.DataFrame,
    assoc: pd.DataFrame,
    curves: pd.DataFrame,
    lags: pd.DataFrame,
    events: pd.DataFrame,
    corr_long: pd.DataFrame,
    vif: pd.DataFrame,
    zone_diff: pd.DataFrame,
) -> List[str]:
    out_fig.mkdir(parents=True, exist_ok=True)
    written: List[str] = []
    keys = list(TARGETS)
    planned = get_feature_columns(False, DEFAULT_WINDOWS)

    # 01 availability heat map
    rows = [(z, k) for z in ZONES for k in keys]
    months = sorted(missing_monthly["month"].unique())
    matrix = np.full((len(rows), len(months)), np.nan)
    for i, (z, k) in enumerate(rows):
        sub = missing_monthly[(missing_monthly["zone"] == z) & (missing_monthly["target"] == k)].set_index("month")
        for j, m in enumerate(months):
            if m in sub.index:
                matrix[i, j] = sub.at[m, "valid_pct_of_calendar"]
    fig, ax = plt.subplots(figsize=(11, 8))
    image = ax.imshow(matrix, aspect="auto", vmin=0, vmax=100, cmap="YlGnBu")
    ax.set_xticks(range(len(months)), months)
    ax.set_yticks(range(len(rows)), [f"Bölge {z} – {TARGET_SHORT_LABELS[k]}" for z, k in rows], fontsize=8)
    for i in range(len(rows)):
        for j in range(len(months)):
            if not np.isnan(matrix[i, j]):
                ax.text(j, i, f"{matrix[i, j]:.0f}", ha="center", va="center", fontsize=7, color="black" if matrix[i, j] < 70 else "white")
    fig.colorbar(image, ax=ax, label="Geçerli ölçüm payı (takvim aralığı %)")
    ax.set_title("Aşama 5 – Hedef Değişkenlerin Aylık Veri Kullanılabilirliği (EC boşlukları sezon sonunda)")
    _save(fig, out_fig / "01_target_availability.png")
    written.append("01_target_availability.png")

    # 02 target distributions by zone
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.6))
    for ax, key in zip(axes, keys):
        data = [frames[f"zone_{z}"][f"target_{key}"].dropna().to_numpy() for z in ZONES]
        box = ax.boxplot(data, tick_labels=[f"B{z}" for z in ZONES], patch_artist=True, showfliers=False)
        for patch, z in zip(box["boxes"], ZONES):
            patch.set_facecolor(ZONE_COLORS[z])
            patch.set_alpha(0.55)
        ax.set_title(TARGET_LABELS[key], fontsize=10)
        ax.grid(alpha=0.3)
    fig.suptitle("Aşama 5 – Hedef Değişkenlerin Bölgelere Göre Dağılımı (kutu grafiği, 1.5×IQR bıyık)", fontsize=12)
    _save(fig, out_fig / "02_target_distributions_by_zone.png")
    written.append("02_target_distributions_by_zone.png")

    # 03 zero inflation of rain and irrigation
    stacked = frames[COMBINED]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    zi = {c: [100.0 * float((frames[f"zone_{z}"][c].dropna() <= 0).mean()) for z in ZONES] for c in ("weather_rain", "irrigation_duration_minutes")}
    x = np.arange(len(ZONES))
    axes[0].bar(x - 0.2, zi["weather_rain"], 0.4, label="Yağış", color="#4c78a8")
    axes[0].bar(x + 0.2, zi["irrigation_duration_minutes"], 0.4, label="Sulama", color="#f58518")
    axes[0].set_xticks(x, [f"Bölge {z}" for z in ZONES])
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Sıfır değerli kayıt payı (%)")
    axes[0].set_title("Sıfır şişkinliği")
    axes[0].legend()
    irrigation = stacked["irrigation_duration_minutes"]
    axes[1].hist(irrigation[irrigation > 0], bins=np.arange(0.5, 11.5, 1), color="#f58518")
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Sulama süresi (dk / 10 dk kayıt)")
    axes[1].set_title("Sıfırdan büyük sulama süreleri")
    rain = stacked["weather_rain"]
    axes[2].hist(rain[rain > 0], bins=40, color="#4c78a8")
    axes[2].set_yscale("log")
    axes[2].set_xlabel("Yağış (ham birim)")
    axes[2].set_title("Sıfırdan büyük yağış değerleri")
    fig.suptitle("Aşama 5 – Yağış ve Sulama Girdilerinin Sıfır Şişkinliği", fontsize=12)
    _save(fig, out_fig / "03_zero_inflation.png")
    written.append("03_zero_inflation.png")

    # 04 association heat maps (combined) and 05 per zone
    comb = assoc[assoc["dataset"] == COMBINED]
    sp = comb.pivot(index="feature", columns="target", values="spearman").reindex(index=planned, columns=keys)
    mi = comb.pivot(index="feature", columns="target", values="mutual_info").reindex(index=planned, columns=keys)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    for ax, table, title, cmap, vmin, vmax in (
        (axes[0], sp, "Spearman ρ (birleşik eğitim verisi)", "RdBu_r", -1, 1),
        (axes[1], mi / mi.max(axis=0), "Karşılıklı bilgi (hedef başına en yükseğe oranlanmış)", "viridis", 0, 1),
    ):
        image = ax.imshow(table.to_numpy(dtype=float), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(keys)), [TARGET_SHORT_LABELS[k] for k in keys], rotation=25, ha="right")
        ax.set_yticks(range(len(planned)), planned, fontsize=8)
        for i in range(len(planned)):
            for j in range(len(keys)):
                value = table.to_numpy(dtype=float)[i, j]
                if not np.isnan(value):
                    ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7)
        ax.set_title(title, fontsize=10)
        fig.colorbar(image, ax=ax, fraction=0.04)
    fig.suptitle("Aşama 5 – Aday Özellik–Hedef İlişkileri (yalnızca eğitim bölümü)", fontsize=12)
    _save(fig, out_fig / "04_association_heatmap_combined.png")
    written.append("04_association_heatmap_combined.png")

    fig, axes = plt.subplots(1, 4, figsize=(18, 6.5), sharey=True)
    for ax, z in zip(axes, ZONES):
        sub = assoc[assoc["dataset"] == f"zone_{z}"].pivot(index="feature", columns="target", values="spearman").reindex(index=planned, columns=keys)
        image = ax.imshow(sub.to_numpy(dtype=float), aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(keys)), [TARGET_SHORT_LABELS[k] for k in keys], rotation=40, ha="right", fontsize=8)
        ax.set_title(f"Bölge {z}", fontsize=10)
        for i in range(len(planned)):
            for j in range(len(keys)):
                value = sub.to_numpy(dtype=float)[i, j]
                if not np.isnan(value):
                    ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6)
    axes[0].set_yticks(range(len(planned)), planned, fontsize=8)
    fig.suptitle("Aşama 5 – Bölgelere Göre Spearman ρ (eğitim bölümü)", fontsize=12)
    _save(fig, out_fig / "05_association_heatmaps_by_zone.png")
    written.append("05_association_heatmaps_by_zone.png")

    # 06 window association curves
    families = list(BASE_FEATURE_OF)
    fig, axes = plt.subplots(len(families), len(keys), figsize=(18, 11), sharex="row")
    for r, family in enumerate(families):
        planned_w, _ = FAMILY_WINDOWS[family]
        for c, key in enumerate(keys):
            ax = axes[r][c]
            sub = curves[(curves["family"] == family) & (curves["target"] == key)]
            for dataset in dataset_names():
                s = sub[sub["dataset"] == dataset].sort_values("window_hours")
                zone = COMBINED if dataset == COMBINED else int(dataset.split("_")[1])
                ax.plot(range(len(s)), s["abs_spearman"], marker="o", ms=3, lw=2.2 if dataset == COMBINED else 1.1,
                        color=ZONE_COLORS[zone], ls="-" if dataset == COMBINED else "--", label="Birleşik" if dataset == COMBINED else f"B{zone}")
            labels = [str(w) for w in sorted(sub["window_hours"].unique())]
            ax.set_xticks(range(len(labels)), labels, fontsize=7)
            for idx, w in enumerate(sorted(sub["window_hours"].unique())):
                if w in planned_w:
                    ax.axvline(idx, color="gray", lw=0.8, ls=":")
            if r == 0:
                ax.set_title(TARGET_SHORT_LABELS[key], fontsize=10)
            if c == 0:
                ax.set_ylabel(f"{FAMILY_LABELS[family]}\n|Spearman ρ|", fontsize=8)
            if r == len(families) - 1:
                ax.set_xlabel("Pencere (saat; 0 = anlık)", fontsize=8)
            ax.grid(alpha=0.3)
    axes[0][0].legend(fontsize=7)
    fig.suptitle("Aşama 5 – Pencere Uzunluğuna Göre Hedef İlişkisi (noktalı çizgi: planlanan pencereler)", fontsize=12)
    _save(fig, out_fig / "06_window_association_curves.png")
    written.append("06_window_association_curves.png")

    # 07 lagged response
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for key, color in (("soil_temp_0_7cm", "#d95f02"), ("soil_temp_7_18cm", "#1b9e77")):
        sub = lags[(lags["target"] == key) & (lags["zone"] == ZONES[-1])]
        axes[0].plot(sub["lag_hours"], sub["pearson_r"], color=color, label=TARGET_SHORT_LABELS[key])
    axes[0].set_xlabel("Hava sıcaklığı gecikmesi τ (saat)")
    axes[0].set_ylabel("Pearson r (toprak sıc.(t), hava sıc.(t−τ))")
    axes[0].set_title("Toprak sıcaklığının hava sıcaklığına gecikmeli yanıtı")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    for ax, event in zip(axes[1:], ("sulama", "yağış")):
        for z in ZONES:
            sub = events[(events["zone"] == z) & (events["event"] == event) & (events["target"] == "soil_moisture")]
            ax.plot(sub["offset_min"] / 60.0, sub["mean_delta"], marker="o", ms=3.5, color=ZONE_COLORS[z], label=f"Bölge {z} (n={int(sub['n_events'].iloc[0]) if len(sub) else 0})")
        ax.axvline(0, color="black", ls="--", lw=0.9)
        ax.axhline(0, color="gray", ls=":", lw=0.8)
        ax.set_xlabel(f"{event.capitalize()} başlangıcına göre zaman (saat)")
        ax.set_ylabel("Ortalama toprak nemi değişimi (puan)")
        ax.set_title(f"{event.capitalize()} olayı sonrası nem tepkisi")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.suptitle("Aşama 5 – Gecikmeli Tepki Analizi (yalnızca eğitim bölümü)", fontsize=12)
    _save(fig, out_fig / "07_lag_response.png")
    written.append("07_lag_response.png")

    # 08 redundancy
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={"width_ratios": [1.3, 1]})
    sp_corr = corr_long[corr_long["method"] == "spearman"].pivot(index="feature_a", columns="feature_b", values="correlation").reindex(index=planned, columns=planned)
    image = axes[0].imshow(sp_corr.to_numpy(), cmap="RdBu_r", vmin=-1, vmax=1)
    axes[0].set_xticks(range(len(planned)), planned, rotation=75, ha="right", fontsize=7)
    axes[0].set_yticks(range(len(planned)), planned, fontsize=7)
    fig.colorbar(image, ax=axes[0], fraction=0.046)
    axes[0].set_title("Planlanan özellikler arası Spearman ρ (birleşik eğitim verisi)", fontsize=10)
    v = vif[(vif["dataset"] == COMBINED) & (vif["feature_set"] == "planned")].sort_values("vif")
    axes[1].barh(v["feature"], v["vif"], color=["#c0392b" if x >= 10 else "#4c78a8" for x in v["vif"]])
    axes[1].axvline(10, color="gray", ls="--", lw=0.8)
    axes[1].axvline(5, color="gray", ls=":", lw=0.8)
    axes[1].set_xlabel("VIF (5 ve 10 eşikleri çizili)")
    axes[1].set_title("Varyans şişirme faktörü (planlanan özellikler)", fontsize=10)
    axes[1].tick_params(axis="y", labelsize=7)
    fig.suptitle("Aşama 5 – Aday Özellikler Arası Artıklık", fontsize=12)
    _save(fig, out_fig / "08_redundancy.png")
    written.append("08_redundancy.png")

    # 09 zone differences
    fig, axes = plt.subplots(1, 5, figsize=(17, 4.6))
    for ax, key in zip(axes, keys):
        sub = zone_diff[zone_diff["target"] == key].sort_values("zone")
        ax.errorbar(range(len(sub)), sub["mean"], yerr=[sub["mean"] - sub["p05"], sub["p95"] - sub["mean"]], fmt="o", capsize=4,
                    color="#333", ecolor="#999")
        ax.set_xticks(range(len(sub)), [f"B{int(z)}" for z in sub["zone"]])
        ax.set_title(f"{TARGET_SHORT_LABELS[key]}\nη²(bölge)={sub['eta_squared_zone'].iloc[0]:.2f}", fontsize=10)
        ax.grid(alpha=0.3)
    fig.suptitle("Aşama 5 – Bölgelere Göre Düzey ve Aralık (ortalama ve %5–%95 aralığı)", fontsize=12)
    _save(fig, out_fig / "09_zone_differences.png")
    written.append("09_zone_differences.png")
    return written


# ------------------------------------------------------------------ report


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "–"
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}".replace(",", ".")
    return f"{float(value):.{digits}f}"


def _md_table(headers: List[str], rows: List[List[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def write_report(
    path: Path,
    out_dir: Path,
    tables: Dict[str, pd.DataFrame],
    conclusions: Dict[str, Any],
    figures: List[str],
) -> None:
    try:
        base = out_dir.relative_to(path.parent)
    except ValueError:
        base = out_dir
    desc, miss, zero = tables["descriptive"], tables["missingness"], tables["zero_inflation"]
    assoc, recs, best_lags = tables["associations"], tables["window_recommendations"], tables["temperature_best_lag"]
    events_sum, zone_diff = tables["event_summary"], tables["zone_differences"]
    vif, shared = tables["vif"], tables["shared_signal"]

    lines: List[str] = []
    lines.append("# EDA Aşama 5 — Anlık Toprak Durumu Modeli İçin Keşifsel Veri Analizi\n")
    lines.append(
        "Bu rapor `python -m src.data.eda_phase_5_soil_state` tarafından üretilmiştir; tablolar "
        f"`{base}/` altındadır, şekiller `{base}/figures/` altındadır. Betik veri kümelerini değiştirmez ve model eğitmez.\n"
    )
    lines.append("## 1. Amaç ve kapsam\n")
    lines.append(
        "24 saatlik nem tahmininden farklı olarak yeni model **gelecek tahmin etmez**; şu anki toprak durumunu "
        "(toprak nemi, 0-7 cm ve 7-18 cm toprak sıcaklığı, EC, pH) yalnızca **hava sıcaklığı, bağıl nem, yağış ve sulama "
        "süresi** ile bunların yakın geçmişinden türetilen özelliklerle tahmin eder. Hiçbir toprak sensörü değeri ve takvim "
        "özelliği girdi değildir. Bu EDA, modelleme ve özellik seçiminden **önce** yapılmıştır.\n"
    )
    lines.append(
        "**Sızıntı kuralı:** özellik ve pencere kararlarına dayanak olan tüm analizler (ilişkiler, gecikmeli tepki, pencere "
        "eğrileri, artıklık) yalnızca her hedefin kendi kronolojik **eğitim** bölümündedir (ilk %70). Betimsel istatistikler, eksik "
        "veri ve bölge karşılaştırmaları tüm veriyi kullanır ve hiçbir karar için kullanılmaz. 10 dakikalık ölçümler güçlü "
        "otokorelasyon taşıdığından p-değeri raporlanmamış, yalnızca etki büyüklükleri verilmiştir.\n"
    )

    lines.append("## 2. Betimsel istatistikler (tüm veri)\n")
    rows = []
    for dataset in [f"zone_{z}" for z in ZONES]:
        for variable in list(INPUT_LABELS) + list(TARGETS):
            r = desc[(desc["dataset"] == dataset) & (desc["variable"] == variable)]
            if r.empty:
                continue
            r = r.iloc[0]
            name = INPUT_LABELS.get(variable, TARGET_SHORT_LABELS.get(variable, variable))
            rows.append([dataset.replace("zone_", "Bölge "), name, _fmt(r["n_valid"]), _fmt(r["missing_pct"]),
                         _fmt(r["mean"]), _fmt(r["std"]), _fmt(r["min"]), _fmt(r["median"]), _fmt(r["max"]), _fmt(r["skew"])])
    lines.append(_md_table(["Bölge", "Değişken", "Geçerli n", "Eksik %", "Ort.", "Std", "Min", "Medyan", "Maks", "Çarpıklık"], rows))
    lines.append("\n")

    lines.append("## 3. Eksik veri ve kullanılabilirlik\n")
    rows = []
    for _, r in miss[miss["missing_pct"] > 0].sort_values(["target", "zone"]).iterrows():
        rows.append([f"Bölge {int(r['zone'])}", TARGET_SHORT_LABELS[r["target"]], _fmt(r["missing_pct"]),
                     _fmt(r["longest_invalid_run_hours"], 1), str(r["first_valid_ts"])[:10], str(r["last_valid_ts"])[:10]])
    lines.append(_md_table(["Bölge", "Hedef", "Eksik %", "En uzun boşluk (saat)", "İlk geçerli", "Son geçerli"], rows) if rows else "Hedeflerde eksik değer yoktur.")
    lines.append(
        "\n\nEksik değerler ağırlıkla **sezon sonunda** (ör. EC) toplanmıştır; bu nedenle her hedef, **kendi geçerli satırları** üzerinde "
        "kronolojik olarak %70 / %15 / %15 bölünür (aralarında 24 saatlik ambargo). Böylece EC gibi sezon sonunda boşluk olan hedefler "
        "de doğrulama ve test satırına sahip olur (bkz. `target_missingness.csv`). Şekil: "
        f"![Kullanılabilirlik]({base}/figures/01_target_availability.png)\n"
    )

    lines.append("## 4. Dağılımlar ve sıfır şişkinliği\n")
    rows = []
    for _, r in zero[zero["dataset"].str.startswith("zone_")].iterrows():
        rows.append([r["dataset"].replace("zone_", "Bölge "), INPUT_LABELS[r["variable"]], _fmt(r["zero_share_pct"]),
                     _fmt(r["days_with_event_pct"]), _fmt(r["positive_median"], 3), _fmt(r["positive_p95"], 3)])
    lines.append(_md_table(["Bölge", "Girdi", "Sıfır kayıt %", "Olay olan gün %", "Sıfırdan büyük medyan", "Sıfırdan büyük p95"], rows))
    lines.append(
        f"\n\nYağış ve sulama kayıtlarının büyük çoğunluğu sıfırdır (sıfır şişkinliği); anlık değerleri tek başına zayıf bilgi taşır, "
        "bu yüzden toplam ve \"son olaydan beri geçen süre\" özellikleri gerekir. Şekiller: "
        f"![Dağılımlar]({base}/figures/02_target_distributions_by_zone.png) ![Sıfır şişkinliği]({base}/figures/03_zero_inflation.png)\n"
    )

    lines.append("## 5. Özellik–hedef ilişkileri (Pearson, Spearman, karşılıklı bilgi)\n")
    planned = set(get_feature_columns(False, DEFAULT_WINDOWS))
    rows = []
    for key in TARGETS:
        sub = assoc[(assoc["dataset"] == COMBINED) & (assoc["target"] == key) & (assoc["feature"].isin(planned))].copy()
        sub["abs_spearman"] = sub["spearman"].abs()
        for _, r in sub.sort_values("abs_spearman", ascending=False).head(3).iterrows():
            rows.append([TARGET_SHORT_LABELS[key], r["feature"], _fmt(r["pearson"], 3), _fmt(r["spearman"], 3), _fmt(r["mutual_info"], 3)])
    lines.append("Her hedef için birleşik eğitim verisinde en güçlü üç planlanan özellik:\n")
    lines.append(_md_table(["Hedef", "Özellik", "Pearson r", "Spearman ρ", "Karşılıklı bilgi (nat)"], rows))
    lines.append(f"\n\nBölge bazlı tablo: `{base}/feature_target_associations.csv`. Şekiller: "
                 f"![Birleşik]({base}/figures/04_association_heatmap_combined.png) ![Bölgeler]({base}/figures/05_association_heatmaps_by_zone.png)\n")

    lines.append("## 6. Gecikmeli tepki\n")
    rows = []
    for _, r in best_lags.sort_values(["target", "zone"]).iterrows():
        rows.append([f"Bölge {int(r['zone'])}", TARGET_SHORT_LABELS[r["target"]], _fmt(r["best_lag_hours"]), _fmt(r["r_at_best_lag"], 3),
                     _fmt(r["r_at_lag_0"], 3), _fmt(r["r_at_lag_24h"], 3)])
    lines.append(f"Toprak sıcaklığı – hava sıcaklığı çapraz ilişkisi (en iyi gecikme 0–{BEST_LAG_SEARCH_HOURS} saat içinde aranır; 24 saatlik tepe günlük döngünün yankısıdır):\n")
    lines.append(_md_table(["Bölge", "Hedef", "En iyi gecikme (saat)", "r (en iyi)", "r (gecikme 0)", "r (24 saat)"], rows))
    rows = []
    for _, r in events_sum[events_sum["target"] == "soil_moisture"].sort_values(["event", "zone"]).iterrows():
        rows.append([f"Bölge {int(r['zone'])}", r["event"], _fmt(r["n_events"]), _fmt(r["peak_offset_min"]), _fmt(r["peak_mean_delta"], 2),
                     _fmt(r["half_life_min"])])
    lines.append("\n\nİzole sulama/yağış olaylarından sonra toprak nemi tepkisi (olay penceresi eğitim bölümü içinde kalan olaylar):\n")
    lines.append(_md_table(["Bölge", "Olay", "Olay sayısı", "Tepe zamanı (dk)", "Tepe Δ nem (puan)", "Yarı ömür (dk)"], rows))
    directions = conclusions.get("moisture_event_response", {})
    if directions:
        parts = [f"{event}: {i['zones_with_positive_peak']}/{i['zones']} bölgede tepe değişimi pozitif" for event, i in directions.items()]
        lines.append("\n\nTepe yönü — " + "; ".join(parts) + ". Yön bölgeler arasında tutarsızsa bu girdinin nem üzerindeki doğrudan etkisi zayıf veya belirsizdir.")
    lines.append(f"\n\nŞekil: ![Gecikmeli tepki]({base}/figures/07_lag_response.png)\n")

    lines.append("## 7. Geçmiş pencerelerinin uzunluğu\n")
    lines.append(
        f"Başlangıç planı: yağış {list(INITIAL_WINDOWS.rain_sum_hours)} saat, sulama {list(INITIAL_WINDOWS.irrigation_sum_hours)} saat, "
        f"hava sıcaklığı ve nem ortalaması {list(INITIAL_WINDOWS.weather_mean_hours)} saat. Aday olarak daha kısa ve uzun pencereler "
        f"(yağış {list(EDA_WINDOWS.rain_sum_hours)}, sulama {list(EDA_WINDOWS.irrigation_sum_hours)}, ortalamalar {list(EDA_WINDOWS.weather_mean_hours)} saat) "
        "yalnızca eğitim bölümünde karşılaştırılmıştır.\n"
    )
    lines.append(
        f"- **Gerekçe kuralı:** ek bir pencere, birleşik veride en iyi planlanan pencereden en az {WINDOW_GAIN_THRESHOLD:.2f} mutlak ρ daha iyiyse "
        "ve en az 3/4 bölgede de onu geçiyorsa gerekçelidir.\n"
        f"- **Öneri kuralı:** gerekçeli pencere ayrıca en fazla {MAX_RECOMMENDED_WINDOW_H} saat olmalıdır. Bu EDA'da bulunan tepki süreleri bir günü aşmaz "
        f"(sıcaklık için en iyi gecikme ≤ {BEST_LAG_SEARCH_HOURS} saat, sulama sonrası nem tepesi ≤ 12 saat); günlerce süren pencereler ise mevsimi taklit edebilir "
        "ve test dönemi sezon sonu olduğundan kronolojik bölmede yanıltıcıdır (tablodaki \"mevsimle mutlak ρ\" sütunu).\n"
        "- **Sınırlama:** hava durumu ve toprak sıcaklıkları bölgeler arasında özdeştir (bölüm 9); bu hedefler için \"≥ 3/4 bölge\" koşulu bağımsız bir doğrulama sağlamaz.\n"
    )
    justified = recs[recs["justified"]]
    if justified.empty:
        lines.append("**Sonuç:** hiçbir ek pencere gerekçe kuralını sağlamadı; başlangıç planı değiştirilmeden kullanılır.\n")
    else:
        rows = []
        for _, r in justified.iterrows():
            rows.append([FAMILY_LABELS[r["family"]], TARGET_SHORT_LABELS[r["target"]], _fmt(r["best_planned_window_h"]), _fmt(r["best_planned_abs_spearman"], 3),
                         _fmt(r["best_extra_window_h"]), _fmt(r["best_extra_abs_spearman"], 3), _fmt(r["zones_better"]),
                         _fmt(r["best_extra_abs_corr_with_time"], 2), "ÖNERİLİR" if r["recommended"] else f"önerilmez (> {MAX_RECOMMENDED_WINDOW_H} saat)"])
        lines.append("**Gerekçe kuralını sağlayan pencereler:**\n")
        lines.append(_md_table(["Aile", "Hedef", "En iyi planlanan (saat)", "Planlanan mutlak ρ", "Ek pencere (saat)", "Ek mutlak ρ",
                                "Daha iyi bölge sayısı", "Mevsimle mutlak ρ", "Karar"], rows))
    rec = conclusions["recommended_history_windows"]
    lines.append(
        f"\n\n**Öneri:** yağış {rec['rain_sum_hours']} saat, sulama {rec['irrigation_sum_hours']} saat, hava sıcaklığı ve nem ortalaması {rec['weather_mean_hours']} saat. "
        + ("Bu pencereler `DEFAULT_WINDOWS` içinde uygulanmıştır. Özellik seçimi, her hedef için gereksiz girdileri ayrıca sınar."
           if rec == conclusions["current_history_windows"] else
           "Öneri benimsenirse `DEFAULT_WINDOWS` güncellenmeli ve veri hazırlama yeniden çalıştırılmalıdır.")
    )
    lines.append(f"\n\nTüm karşılaştırmalar: `{base}/window_recommendations.csv`; şekil: ![Pencere eğrileri]({base}/figures/06_window_association_curves.png)\n")

    lines.append("## 8. Aday özellikler arası artıklık\n")
    v = vif[(vif["dataset"] == COMBINED) & (vif["feature_set"] == "planned")].sort_values("vif", ascending=False)
    rows = [[r["feature"], _fmt(r["vif"], 1)] for _, r in v.iterrows()]
    lines.append(f"Planlanan {len(planned)} özelliğin birleşik eğitim verisindeki VIF değerleri (VIF ≥ 10 ciddi çoklu doğrusallık göstergesidir):\n")
    lines.append(_md_table(["Özellik", "VIF"], rows))
    lines.append(
        "\n\nÖrtüşen pencereler (ör. 1 saatlik ve 6 saatlik toplam) ve anlık değerle onun kısa pencere toplamı birbirine bağımlıdır. "
        "Ağaç tabanlı modeller bundan etkilenmez; Doğrusal Regresyon ve SVR için bu, özellik seçiminin gerekçesidir. "
        f"Şekil: ![Artıklık]({base}/figures/08_redundancy.png)\n"
    )

    lines.append("## 9. Bölge farkları ve ortak sinyaller\n")
    rows = []
    for key in TARGETS:
        sub = zone_diff[zone_diff["target"] == key].sort_values("zone")
        eta = sub["eta_squared_zone"].iloc[0]
        for _, r in sub.iterrows():
            rows.append([TARGET_SHORT_LABELS[key], f"Bölge {int(r['zone'])}", _fmt(r["mean"]), _fmt(r["std"]), f"{_fmt(r['p05'])} – {_fmt(r['p95'])}", _fmt(eta, 3)])
    lines.append(_md_table(["Hedef", "Bölge", "Ortalama", "Std", "%5 – %95 aralık", "η² (bölge)"], rows))
    ident = shared.groupby("variable")["identical_share"].min()
    lines.append("\n\nAynı zaman damgasında bölgeler arası **özdeş değer payı** (en düşük bölge çifti):\n")
    lines.append(_md_table(["Değişken", "Özdeş değer payı"], [[INPUT_LABELS.get(k, TARGET_SHORT_LABELS.get(k, k)), _fmt(v_, 3)] for k, v_ in ident.items()]))
    lines.append(f"\n\nŞekil: ![Bölge farkları]({base}/figures/09_zone_differences.png)\n")

    lines.append("## 10. Sonuçlar ve model için çıkarımlar\n")
    rows = []
    for key, info in conclusions["targets"].items():
        rows.append([info["label"], info["strength"], _fmt(info["mean_best_abs_spearman_by_zone"], 3), str(info["combined_best_feature"]),
                     _fmt(info["combined_best_mutual_info"], 3)])
    lines.append("Bölge başına en güçlü planlanan özelliğin mutlak Spearman ρ değerinin ortalamasına göre beklenen ilişki gücü "
                 f"(≥ {STRENGTH_STRONG:.1f} güçlü, ≥ {STRENGTH_MODERATE:.1f} orta, altı zayıf):\n")
    lines.append(_md_table(["Hedef", "Beklenen güç", "Ort. en iyi mutlak ρ (bölge)", "Birleşik en iyi özellik", "Karşılıklı bilgi"], rows))
    lines.append("\n")
    for text in conclusion_sentences(conclusions):
        lines.append(f"- {text}")
    lines.append(
        "\n\n**Uyarı:** İlişki gücü yalnızca ön beklentidir. En iyi özellik, aday özellikler arasından seçilen bir maksimumdur (iyimser) ve 10 dakikalık "
        "ölçümler güçlü otokorelasyon taşır. Gerçek başarı model eğitiminden sonra doğrulama/test MAE ve eğitim ortalaması tabanıyla karşılaştırılarak raporlanır.\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def conclusion_sentences(conclusions: Dict[str, Any]) -> List[str]:
    """Turkish take-aways derived from the numbers (used in the report and the web tab)."""
    out: List[str] = []
    targets = conclusions["targets"]
    strong = [t["label"] for t in targets.values() if t["strength"] == "güçlü"]
    moderate = [t["label"] for t in targets.values() if t["strength"] == "orta"]
    weak = [t["label"] for t in targets.values() if t["strength"] == "zayıf"]
    if strong:
        out.append("Beklenen güçlü hedefler: " + ", ".join(strong) + ".")
    if moderate:
        out.append("Orta düzeyde beklenen hedefler: " + ", ".join(moderate) + ".")
    if weak:
        out.append("Zayıf beklenen hedefler (düzey ve mevsim bölgeye bağlıdır, hava + sulama geçmişi yetersiz kalabilir): " + ", ".join(weak) + ".")
    eta = conclusions["zone_eta_squared"]
    zone_driven = [TARGET_SHORT_LABELS[k] for k, v in eta.items() if v >= 0.3]
    if zone_driven:
        out.append("Bölge, hedef varyansının büyük bölümünü açıklıyor (η² ≥ 0,30): " + ", ".join(zone_driven) +
                   ". Birleşik deneyde zone_id özelliği bu yüzden gereklidir.")
    identical = conclusions["min_identical_share_across_zones"]
    shared_vars = [INPUT_LABELS.get(k, TARGET_SHORT_LABELS.get(k, k)) for k, v in identical.items() if v >= 0.999 and k not in ("irrigation_duration_minutes",)]
    if shared_vars:
        out.append("Bölgeler arasında aynı zaman damgasında değerleri özdeş olan (tek ortak istasyon/sensör) değişkenler: " + ", ".join(shared_vars) +
                   ". Bu hedefler için bölge deneyleri aynı sinyali farklı örtüşme aralıklarıyla öğrenir; birleşik deneyde aynı zaman damgası dört kez tekrarlanır.")
    lag = conclusions.get("temperature_lag", {})
    for key, info in lag.items():
        out.append(f"{TARGET_SHORT_LABELS[key]}: hava sıcaklığına en iyi yanıt ≈ {info['median_best_lag_hours']:.0f} saat gecikmeyle "
                   f"(r={info['r_at_best_lag']:.2f}; anlık r={info['r_at_lag_0']:.2f}).")
    events = conclusions.get("moisture_event_response", {})
    for event, info in events.items():
        half = info["median_half_life_min"]
        half_txt = f"yarı ömür ≈ {half:.0f} dk" if half is not None else "yarı ömür 24 saat içinde gözlenmedi"
        positive, zones = info["zones_with_positive_peak"], info["zones"]
        direction = (f"nem artışı {positive}/{zones} bölgede gözlendi"
                     + ("" if positive >= zones - 1 else "; tepki bölgeler arasında tutarsız, bu girdinin nem için tek başına katkısı zayıf beklenir"))
        out.append(f"{event.capitalize()} sonrası nem tepkisi: medyan tepe ≈ {info['median_peak_offset_min']:.0f} dk, {half_txt}; {direction}.")
    recommended = conclusions.get("recommended_window_changes", [])
    if recommended:
        details = "; ".join(f"{FAMILY_LABELS[c['family']]} için {c['best_extra_window_h']} saat ({TARGET_SHORT_LABELS[c['target']]})" for c in recommended)
        out.append(f"İlk plana göre gerekçelendirilen ek pencereler (≤ {MAX_RECOMMENDED_WINDOW_H} saat): {details}.")
    rejected = conclusions.get("rejected_long_window_changes", [])
    if rejected:
        details = "; ".join(
            f"{FAMILY_LABELS[c['family']]} {c['best_extra_window_h']} saat ({TARGET_SHORT_LABELS[c['target']]}, mevsimle mutlak ρ={c['best_extra_abs_corr_with_time']:.2f})"
            for c in rejected
        )
        out.append(f"Gerekçe kuralını sağlasa da önerilmeyen uzun pencereler (mevsim vekili riski): {details}.")
    if not recommended and not rejected:
        out.append("Başlangıç planındaki pencereler değiştirilmeden kullanılacaktır; daha kısa veya uzun pencereler gerekçe kuralını sağlamadı.")
    else:
        rec = conclusions["recommended_history_windows"]
        out.append(f"Önerilen pencereler: yağış {rec['rain_sum_hours']} saat, sulama {rec['irrigation_sum_hours']} saat, ortalamalar {rec['weather_mean_hours']} saat.")
    return out


# ------------------------------------------------------------------ orchestration


def run_eda(out_dir: Path = OUT_DIR, report_path: Optional[Path] = REPORT_PATH, mi_rows: int = 8000) -> Dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = load_frames()

    desc = descriptive_stats(frames)
    miss, miss_monthly = missingness(frames)
    zero = zero_inflation(frames)
    assoc = association_table(frames, mi_rows)
    curves = window_curves(assoc)
    season = seasonal_proxy_table(frames)
    recs = window_recommendations(curves, season)
    lags = temperature_lag_table(frames)
    best_lags = best_temperature_lag(lags)
    events = event_response(frames)
    events_sum = event_summary(events)
    vif, corr_long = redundancy(frames)
    zone_diff = zone_differences(frames)
    shared = shared_signal_check(frames)
    conclusions = build_conclusions(assoc, recs, best_lags, events_sum, zone_diff, shared)
    conclusions["conclusions_tr"] = conclusion_sentences(conclusions)

    tables = {
        "descriptive": desc,
        "missingness": miss,
        "missingness_by_month": miss_monthly,
        "zero_inflation": zero,
        "associations": assoc,
        "window_curves": curves,
        "window_recommendations": recs,
        "seasonal_proxy": season,
        "temperature_lag": lags,
        "temperature_best_lag": best_lags,
        "event_response": events,
        "event_summary": events_sum,
        "vif": vif,
        "correlation_matrix": corr_long,
        "zone_differences": zone_diff,
        "shared_signal": shared,
    }
    file_names = {
        "descriptive": "descriptive_stats.csv",
        "missingness": "target_missingness.csv",
        "missingness_by_month": "target_missingness_by_month.csv",
        "zero_inflation": "zero_inflation.csv",
        "associations": "feature_target_associations.csv",
        "window_curves": "window_curves.csv",
        "window_recommendations": "window_recommendations.csv",
        "seasonal_proxy": "seasonal_proxy.csv",
        "temperature_lag": "temperature_lag_correlations.csv",
        "temperature_best_lag": "temperature_best_lag.csv",
        "event_response": "event_response.csv",
        "event_summary": "event_response_summary.csv",
        "vif": "redundancy_vif.csv",
        "correlation_matrix": "redundancy_correlation_matrix.csv",
        "zone_differences": "zone_differences.csv",
        "shared_signal": "shared_signal_check.csv",
    }
    for name, table in tables.items():
        table.to_csv(out_dir / file_names[name], index=False)

    figures = make_figures(out_dir / "figures", frames, miss_monthly, assoc, curves, lags, events, corr_long, vif, zone_diff)
    summary = {
        "zones": ZONES,
        "targets": {k: {"label": TARGET_LABELS[k], "short_label": TARGET_SHORT_LABELS[k]} for k in TARGETS},
        "candidate_features": candidate_features(),
        "planned_features": get_feature_columns(False, DEFAULT_WINDOWS),
        "files": file_names,
        "figures": figures,
        "mi_rows": mi_rows,
        "conclusions": conclusions,
    }
    with open(out_dir / "eda_phase_5_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    if report_path is not None:
        write_report(report_path, out_dir, tables, conclusions, figures)
    return summary


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="output directory for tables, summary and figures")
    parser.add_argument("--report", type=Path, default=REPORT_PATH, help="Turkish markdown report path ('' disables)")
    parser.add_argument("--mi-rows", type=int, default=8000, help="rows per feature pair used for mutual information")
    args = parser.parse_args(argv)
    summary = run_eda(args.out, args.report if str(args.report) else None, args.mi_rows)
    print("EDA Aşama 5 tamamlandı:", args.out)
    for key, info in summary["conclusions"]["targets"].items():
        print(f"  {key:17s} {info['strength']:8s} ort. en iyi |ρ| = {info['mean_best_abs_spearman_by_zone']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
