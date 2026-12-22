"""Web service of the soil-state model "Anlık Toprak Durumu Tahmini".

It estimates the CURRENT soil moisture, soil temperature (0-7 cm and 7-18 cm), EC and pH from the weather,
the irrigation and their recent history. Everything here only reads the artifacts written by
``python -m src.data.prepare_soil_state_data`` and ``python -m src.models.soil_state.train``; while they are
missing every endpoint answers ``available: false`` with the commands that create them. The 24-hour moisture
forecast services (ml_service) are untouched.
"""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.data import soil_state_features as sf
from src.data.soil_state_features import (
    ACTIVE_ZONES,
    COMBINED,
    CURRENT_INPUTS,
    DATASETS,
    TARGET_LABELS,
    TARGET_SHORT_LABELS,
    TARGET_UNITS,
    TARGETS,
    feature_columns_for,
)
from src.models.soil_state import common, predict, report

MAX_SERIES_POINTS = 700
MAX_SCATTER_POINTS = 1200
PHYSICAL_BOUNDS: Dict[str, tuple] = {
    "soil_moisture": (0.0, 100.0),
    "ec": (0.0, None),
    "ph": (0.0, 14.0),
}
INPUT_INFO: Dict[str, Dict[str, str]] = {
    "weather_temp": {"label": "Hava sıcaklığı", "unit": "°C", "kind": "anlık"},
    "weather_humidity": {"label": "Bağıl nem", "unit": "%", "kind": "anlık"},
    "weather_rain": {"label": "Yağış (10 dk)", "unit": "ham birim", "kind": "anlık"},
    "irrigation_duration_minutes": {"label": "Sulama süresi (10 dk)", "unit": "dk", "kind": "anlık"},
    "hours_since_last_irrigation": {"label": "Son sulamadan beri geçen süre", "unit": "saat", "kind": "geçmiş"},
    "hours_since_last_rain": {"label": "Son yağıştan beri geçen süre", "unit": "saat", "kind": "geçmiş"},
    "zone_id": {"label": "Bölge", "unit": "", "kind": "bölge"},
}
WINDOW_PATTERNS = [
    (r"^rain_sum_past_(\d+)h$", "Son {h} saat yağış toplamı", "ham birim"),
    (r"^irr_min_past_(\d+)h$", "Son {h} saat sulama süresi toplamı", "dk"),
    (r"^temp_roll_mean_(\d+)h$", "Son {h} saat hava sıcaklığı ortalaması", "°C"),
    (r"^humidity_roll_mean_(\d+)h$", "Son {h} saat bağıl nem ortalaması", "%"),
]
# What a model does with a missing input value (taken from the pipelines in src/models/soil_state/algorithms.py).
MISSING_HANDLING_TR: Dict[str, str] = {
    "linear_regression": "eğitim medyanıyla doldurulur",
    "decision_tree": "eğitim medyanıyla doldurulur",
    "random_forest": "eğitim medyanıyla doldurulur",
    "svr": "eğitim medyanıyla doldurulur",
    "xgboost": "XGBoost'un yerleşik eksik değer dalıyla işlenir",
    "catboost": "CatBoost'ta en küçük değer olarak işlenir (nan_mode=Min)",
}


def feature_info(key: str) -> Dict[str, str]:
    if key in INPUT_INFO:
        return {"key": key, **INPUT_INFO[key]}
    for pattern, label, unit in WINDOW_PATTERNS:
        match = re.match(pattern, key)
        if match:
            return {"key": key, "label": label.format(h=match.group(1)), "unit": unit, "kind": "geçmiş"}
    return {"key": key, "label": key, "unit": "", "kind": "geçmiş"}


def target_info(key: str) -> Dict[str, str]:
    return {"key": key, "label": TARGET_LABELS[key], "short_label": TARGET_SHORT_LABELS[key], "unit": TARGET_UNITS[key]}


def _records(frame: pd.DataFrame) -> List[Dict[str, Any]]:
    return json.loads(frame.to_json(orient="records"))


def _num(value: Any, digits: int = 4) -> Optional[float]:
    if value is None:
        return None
    value = float(value)
    return round(value, digits) if math.isfinite(value) else None


# ------------------------------------------------------------------ availability


def data_ready() -> bool:
    return sf.SPLIT_METADATA_PATH.exists() and all(sf.zone_features_path(z).exists() for z in ACTIVE_ZONES)


def _unavailable(reason: str) -> Dict[str, Any]:
    return {
        "available": False,
        "data_ready": data_ready(),
        "reason": reason,
        "message": common.MISSING_MESSAGE_TR,
        "commands": common.COMMANDS,
    }


def _comparison() -> pd.DataFrame:
    return report.build_comparison(None, write=False)


def _check(algorithm: Optional[str] = None, experiment: Optional[str] = None, target: Optional[str] = None) -> None:
    common.validate_names(algorithm, experiment, target)


# ------------------------------------------------------------------ overview, dashboards, comparison


def _best_rows(table: pd.DataFrame) -> List[Dict[str, Any]]:
    rows = []
    for target in TARGETS:
        for experiment in DATASETS:
            sub = table[(table["target"] == target) & (table["experiment"] == experiment)]
            if sub.empty:
                continue
            best = sub.sort_values("reduced_val_mae").iloc[0]
            rows.append(_records(best.to_frame().T)[0])
    return rows


def _coverage(table: pd.DataFrame) -> Dict[str, int]:
    total = len(common.ALGORITHM_KEYS) * len(DATASETS) * len(TARGETS)
    return {"trained": int(len(table)), "total": total, "tested": int(table["test_mae"].notna().sum()) if len(table) else 0}


def _split_table() -> List[Dict[str, Any]]:
    if not data_ready():
        return []
    meta = sf.load_split_metadata()["datasets"]
    rows = []
    for dataset in DATASETS:
        for target in TARGETS:
            info = meta[dataset][target]
            rows.append({
                "dataset": dataset, "target": target, "target_label": TARGET_SHORT_LABELS[target], "status": info["status"],
                "train_rows": info["train_rows"], "val_rows": info["val_rows"], "test_rows": info["test_rows"],
                "train_start": info["train_start"], "train_end": info["train_end"], "val_end": info["val_end"],
                "test_start": info["test_start"], "test_end": info["test_end"],
            })
    return rows


def _model_description() -> Dict[str, Any]:
    return {
        "name": "Anlık Toprak Durumu Tahmini",
        "description": (
            "Gelecek tahmin etmez: aynı andaki toprak nemini, 0-7 cm ve 7-18 cm toprak sıcaklığını, EC ve pH değerlerini "
            "hava sıcaklığı, bağıl nem, yağış ve sulama süresinden (ve bu dört değişkenin yakın geçmişinden) kestirir. "
            "Toprak sensörü değeri ve takvim özelliği girdi değildir."
        ),
        "inputs": [feature_info(f) for f in feature_columns_for(COMBINED)],
        "targets": [target_info(t) for t in TARGETS],
        "algorithms": [{"key": k, "label": common.ALGORITHM_LABELS[k]} for k in common.ALGORITHM_KEYS],
        "experiments": DATASETS,
        "protocol": [
            "Her hedef, kendi geçerli satırlarında kronolojik %70 eğitim / %15 doğrulama / %15 test olarak bölünür; aralarında 24 saat ambargo vardır.",
            "Hiperparametreler yalnızca doğrulama MAE'sine göre ayarlanır (random_state=42); test kümesi yalnızca son modelde bir kez kullanılır.",
            f"Özellik seçimi: permütasyon önemine göre en az önemli özellik çıkarılır; doğrulama MAE ≤ {common.TOLERANCE_RATIO:.2f} × tam küme MAE kaldığı sürece eleme sürer.",
            "Referans taban: bölge başına eğitim ortalaması.",
        ],
    }


def get_overview() -> Dict[str, Any]:
    table = _comparison()
    payload = {
        "available": bool(len(table)),
        "data_ready": data_ready(),
        "model": _model_description(),
        "coverage": _coverage(table),
        "splits": _split_table(),
        "best": _best_rows(table) if len(table) else [],
        "commands": common.COMMANDS,
    }
    if not payload["available"]:
        payload.update(reason="no_models", message=common.MISSING_MESSAGE_TR)
    return payload


def get_dashboard(algorithm: str) -> Dict[str, Any]:
    _check(algorithm)
    table = _comparison()
    rows = table[table["algorithm"] == algorithm]
    base = {
        "algorithm": algorithm,
        "label": common.ALGORITHM_LABELS[algorithm],
        "targets": [target_info(t) for t in TARGETS],
        "experiments": DATASETS,
        "commands": common.COMMANDS,
    }
    if rows.empty:
        return {**base, **_unavailable("no_models_for_algorithm")}
    return {
        **base,
        "available": True,
        "rows": _records(rows),
        "coverage": {"trained": int(len(rows)), "total": len(DATASETS) * len(TARGETS), "tested": int(rows["test_mae"].notna().sum())},
    }


def _decimate(frame: pd.DataFrame, max_points: int) -> pd.DataFrame:
    if len(frame) <= max_points:
        return frame
    return frame.iloc[:: int(math.ceil(len(frame) / max_points))]


def get_detail(algorithm: str, experiment: str, target: str) -> Dict[str, Any]:
    _check(algorithm, experiment, target)
    folder = common.target_dir(algorithm, experiment, target)
    if not (folder / "metrics.json").exists():
        return {**_unavailable("model_not_trained"), "algorithm": algorithm, "experiment": experiment, "target": target}
    metrics = common.read_json(folder / "metrics.json")
    selected = metrics["features"]["selected"]
    importances = pd.read_csv(folder / "importances.csv")
    importances["selected"] = importances["feature"].isin(selected)
    importances["label"] = importances["feature"].map(lambda f: feature_info(f)["label"])
    elimination = pd.read_csv(folder / "elimination_log.csv")
    elimination["label"] = elimination["removed_feature"].map(lambda f: feature_info(f)["label"])
    validation = pd.read_csv(folder / "val_predictions.csv", parse_dates=["ts"])
    series: Dict[str, Any] = {}
    scatter_parts = []
    for zone, part in validation.groupby("zone_id"):
        sampled = _decimate(part, MAX_SERIES_POINTS)
        series[str(int(zone))] = {
            "ts": [t.strftime("%Y-%m-%d %H:%M") for t in sampled["ts"]],
            "actual": [_num(v) for v in sampled["y_true"]],
            "estimated": [_num(v) for v in sampled["y_pred_reduced"]],
        }
        scatter_parts.append(part)
    scatter = _decimate(pd.concat(scatter_parts), MAX_SCATTER_POINTS)
    tuning = pd.read_csv(folder / "tuning_results.csv").head(8)
    return {
        "available": True,
        "algorithm": algorithm,
        "label": common.ALGORITHM_LABELS[algorithm],
        "experiment": experiment,
        "target": target_info(target),
        "metrics": metrics,
        "selected_features": [feature_info(f) for f in selected],
        "removed_features": [feature_info(f) for f in metrics["features"]["removed"]],
        "importances": _records(importances),
        "elimination": _records(elimination),
        "series": series,
        "scatter": {
            "actual": [_num(v) for v in scatter["y_true"]],
            "estimated": [_num(v) for v in scatter["y_pred_reduced"]],
            "zone_id": [int(z) for z in scatter["zone_id"]],
        },
        "tuning": _records(tuning),
    }


def get_comparison() -> Dict[str, Any]:
    table = _comparison()
    if table.empty:
        return _unavailable("no_models")
    feature_summary = []
    for target in TARGETS:
        sub = table[table["target"] == target]
        if sub.empty:
            continue
        counts: Dict[str, int] = {}
        for text in sub["selected_features"]:
            for feature in str(text).split(";"):
                counts[feature] = counts.get(feature, 0) + 1
        feature_summary.append({
            **target_info(target),
            "models": int(len(sub)),
            "mean_selected": _num(sub["n_features_selected"].mean(), 2),
            "mean_full": _num(sub["n_features_full"].mean(), 2),
            "features": [
                {"feature": f, "label": feature_info(f)["label"], "count": n, "share": round(n / len(sub), 3)}
                for f, n in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
            ],
        })
    return {
        "available": True,
        "rows": _records(table),
        "best": _best_rows(table),
        "feature_summary": feature_summary,
        "coverage": _coverage(table),
        "algorithms": [{"key": k, "label": common.ALGORITHM_LABELS[k]} for k in common.ALGORITHM_KEYS],
        "experiments": DATASETS,
        "targets": [target_info(t) for t in TARGETS],
        "commands": common.COMMANDS,
    }


# ------------------------------------------------------------------ simulator


def _ranges(experiment: str) -> Dict[str, Dict[str, Optional[float]]]:
    frame = sf.load_dataset(experiment)
    out: Dict[str, Dict[str, Optional[float]]] = {}
    for feature in feature_columns_for(experiment):
        values = frame[feature].dropna()
        if values.empty:
            out[feature] = {"min": None, "p05": None, "median": None, "p95": None, "max": None}
            continue
        q = values.quantile([0.05, 0.5, 0.95])
        out[feature] = {
            "min": _num(values.min()), "p05": _num(q.loc[0.05]), "median": _num(q.loc[0.5]), "p95": _num(q.loc[0.95]), "max": _num(values.max()),
        }
    return out


def get_simulator_schema(algorithm: str, experiment: str) -> Dict[str, Any]:
    _check(algorithm, experiment)
    per_target = predict.selected_features(algorithm, experiment)
    if not per_target:
        return {**_unavailable("model_not_trained"), "algorithm": algorithm, "experiment": experiment}
    needed = predict.required_inputs(algorithm, experiment)
    ranges = _ranges(experiment) if data_ready() else {}
    fields = []
    for feature in needed:
        used_by = [t for t, feats in per_target.items() if feature in feats]
        fields.append({
            **feature_info(feature), **ranges.get(feature, {}),
            "used_by": used_by, "used_by_labels": [TARGET_SHORT_LABELS[t] for t in used_by],
        })
    return {
        "available": True,
        "algorithm": algorithm,
        "label": common.ALGORITHM_LABELS[algorithm],
        "experiment": experiment,
        "zones": list(ACTIVE_ZONES) if experiment == COMBINED else [int(experiment.split("_")[1])],
        "needs_zone": "zone_id" in needed,
        "fields": fields,
        "targets": [
            {**target_info(t), "features": per_target.get(t, []), "trained": t in per_target} for t in TARGETS
        ],
        "data_ready": data_ready(),
    }


def get_scenario(experiment: str, zone: Optional[int] = None, timestamp: Optional[str] = None, seed: Optional[int] = None) -> Dict[str, Any]:
    """Feature values of a historical moment (chosen or random) to prefill the simulator, with the observed soil state."""
    _check(None, experiment)
    if not data_ready():
        return _unavailable("data_not_prepared")
    frame = sf.load_dataset(experiment)
    if zone is not None:
        if zone not in ACTIVE_ZONES:
            raise ValueError(f"Bilinmeyen bölge: {zone}")
        frame = frame[frame["zone_id"] == zone]
        if frame.empty:
            raise ValueError(f"{experiment} deneyinde bölge {zone} için veri yok.")
    if timestamp:
        moment = pd.Timestamp(timestamp)
        index = (frame["ts"] - moment).abs().idxmin()
        row = frame.loc[index]
        if abs(row["ts"] - moment) > pd.Timedelta(hours=1):
            raise ValueError("Seçilen zamana yakın (±1 saat) kayıt bulunamadı.")
    else:
        row = frame.iloc[int(np.random.default_rng(seed).integers(len(frame)))]
    ts = pd.Timestamp(row["ts"])
    features = feature_columns_for(experiment)
    split = {}
    for target in TARGETS:
        try:
            split[target] = sf.split_label(experiment, target, ts)
        except KeyError:
            continue
    return {
        "available": True,
        "experiment": experiment,
        "timestamp": ts.strftime("%Y-%m-%d %H:%M"),
        "zone_id": int(row["zone_id"]),
        "inputs": {f: _num(row[f]) for f in features},
        "actual": {t: _num(row[f"target_{t}"]) for t in TARGETS},
        "split": split,
    }


def _bounded(target: str, value: float) -> tuple:
    low, high = PHYSICAL_BOUNDS.get(target, (None, None))
    bounded = value
    if low is not None:
        bounded = max(low, bounded)
    if high is not None:
        bounded = min(high, bounded)
    return bounded, bool(bounded != value)


def simulate(algorithm: str, experiment: str, inputs: Dict[str, Optional[float]], zone_id: Optional[int] = None) -> Dict[str, Any]:
    """Estimate all five soil-state targets from the given feature values (missing values are imputed by the models)."""
    _check(algorithm, experiment)
    allowed = feature_columns_for(experiment)
    unknown = sorted(set(inputs) - set(allowed))
    if unknown:
        raise ValueError(f"Bu deney için tanımsız girdi(ler): {', '.join(unknown)}")
    row = {f: np.nan for f in allowed}
    for key, value in inputs.items():
        if value is None:
            continue
        number = float(value)
        if not math.isfinite(number):
            raise ValueError(f"'{key}' geçerli bir sayı olmalıdır.")
        row[key] = number
    if "zone_id" in allowed:
        zone = zone_id if zone_id is not None else (None if pd.isna(row["zone_id"]) else int(row["zone_id"]))
        if zone not in ACTIVE_ZONES:
            raise ValueError("Birleşik model için geçerli bir bölge (1, 2, 4 veya 5) seçilmelidir.")
        row["zone_id"] = int(zone)
    frame = pd.DataFrame([row])
    ranges = _ranges(experiment) if data_ready() else {}
    estimates, warnings = [], []
    for target in TARGETS:
        if not predict.model_exists(algorithm, experiment, target):
            estimates.append({**target_info(target), "available": False})
            continue
        loaded = predict.load(algorithm, experiment, target)
        raw = float(loaded.predict(frame)[0])
        value, bounded = _bounded(target, raw)
        missing = [f for f in loaded.features if pd.isna(row[f])]
        outside = [
            f for f in loaded.features
            if f != "zone_id" and pd.notna(row[f]) and ranges.get(f, {}).get("min") is not None
            and not ranges[f]["min"] <= row[f] <= ranges[f]["max"]
        ]
        estimates.append({
            **target_info(target), "available": True, "value": _num(value), "raw_value": _num(raw), "bounded": bounded,
            "features": loaded.features, "missing_inputs": missing, "out_of_range": outside,
        })
        if missing:
            warnings.append(f"{TARGET_SHORT_LABELS[target]}: eksik girdi(ler) eğitim medyanıyla doldurulur: {', '.join(feature_info(f)['label'] for f in missing)}.")
        if outside:
            warnings.append(f"{TARGET_SHORT_LABELS[target]}: gözlenen veri aralığının dışındaki girdi(ler): {', '.join(feature_info(f)['label'] for f in outside)}; tahmin güvenilmez olabilir.")
        if bounded:
            warnings.append(f"{TARGET_SHORT_LABELS[target]}: ham tahmin ({raw:.2f}) fiziksel sınırlara kırpıldı.")
    if not any(e["available"] for e in estimates):
        raise FileNotFoundError("Bu algoritma ve deney için eğitilmiş model bulunamadı. " + common.MISSING_MESSAGE_TR)
    return {
        "available": True,
        "algorithm": algorithm,
        "label": common.ALGORITHM_LABELS[algorithm],
        "experiment": experiment,
        "estimates": estimates,
        "warnings": warnings,
        "inputs_used": {k: _num(v) for k, v in row.items()},
    }


# ------------------------------------------------------------------ historical estimation


def _split_labels(experiment: str, target: str, ts: pd.Series) -> List[str]:
    info = sf.get_split_info(experiment, target)
    train_end, val_floor = pd.Timestamp(info["train_end"]), pd.Timestamp(info["val_floor"])
    val_end, test_floor = pd.Timestamp(info["val_end"]), pd.Timestamp(info["test_floor"])
    return list(np.select(
        [ts <= train_end, ts <= val_floor, ts <= val_end, ts <= test_floor], ["train", "embargo", "val", "embargo"], default="test"
    ))


def get_historical(algorithm: str, experiment: str, zone: int, date: str) -> Dict[str, Any]:
    """Estimated vs observed soil state of one zone on one day (every row labelled train / val / test / embargo)."""
    _check(algorithm, experiment)
    if zone not in ACTIVE_ZONES:
        raise ValueError(f"Bilinmeyen bölge: {zone}")
    if experiment not in (f"zone_{zone}", COMBINED):
        raise ValueError(f"Bölge {zone} için deney 'zone_{zone}' veya '{COMBINED}' olmalıdır.")
    if not data_ready():
        return {**_unavailable("data_not_prepared"), "algorithm": algorithm, "experiment": experiment}
    try:
        day = pd.Timestamp(date).normalize()
    except ValueError as exc:
        raise ValueError(f"Geçersiz tarih: {date}") from exc
    frame = sf.load_dataset(f"zone_{zone}")
    rows = frame[(frame["ts"] >= day) & (frame["ts"] < day + pd.Timedelta(days=1))].reset_index(drop=True)
    if rows.empty:
        raise ValueError(f"{date} tarihinde bölge {zone} için kayıt yok.")
    targets_out: Dict[str, Any] = {}
    summary: Dict[str, Any] = {}
    for target in TARGETS:
        if not predict.model_exists(algorithm, experiment, target):
            targets_out[target] = {**target_info(target), "available": False}
            continue
        loaded = predict.load(algorithm, experiment, target)
        estimated = loaded.predict(rows)
        actual = rows[f"target_{target}"].to_numpy(dtype=np.float64)
        labels = _split_labels(experiment, target, rows["ts"])
        valid = np.isfinite(actual)
        errors = np.abs(actual[valid] - estimated[valid])
        targets_out[target] = {
            **target_info(target),
            "available": True,
            "ts": [t.strftime("%H:%M") for t in rows["ts"]],
            "actual": [_num(v) for v in actual],
            "estimated": [_num(v) for v in estimated],
            "split": labels,
            "features": loaded.features,
        }
        counts = {name: int(labels.count(name)) for name in ("train", "embargo", "val", "test")}
        dominant = max(counts, key=counts.get)
        summary[target] = {
            "rows": int(len(rows)),
            "rows_with_actual": int(valid.sum()),
            "mae": _num(errors.mean()) if errors.size else None,
            "rmse": _num(float(np.sqrt(np.mean(errors ** 2)))) if errors.size else None,
            "partitions": counts,
            "dominant_split": dominant,
        }
    if not summary:
        raise FileNotFoundError("Bu algoritma ve deney için eğitilmiş model bulunamadı. " + common.MISSING_MESSAGE_TR)
    return {
        "available": True,
        "algorithm": algorithm,
        "label": common.ALGORITHM_LABELS[algorithm],
        "experiment": experiment,
        "zone": zone,
        "date": day.strftime("%Y-%m-%d"),
        "targets": targets_out,
        "summary": summary,
        "note": "Eğitim döneminde kalan günlerde tahminler iyimserdir; doğrulama ve test günleri modelin görmediği verilerdir.",
    }
