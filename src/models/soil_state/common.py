"""Shared paths, constants and small helpers of the soil-state (Phase 8) trainers, evaluation and web service."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.data.soil_state_features import COMBINED, DATASETS, TARGETS
from src.models.linear_regression import compute_regression_metrics

ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = ROOT / "reports/phase_8/soil_state"
REPORT_PATH = ROOT / "reports/phase_8_soil_state_report.md"

RANDOM_STATE = 42
TOLERANCE_RATIO = 1.01  # a reduced feature set is accepted if its validation MAE <= 1.01 x the full-set MAE
IMPORTANCE_REPEATS = 5
RETUNE_TOP_K = 3  # the brief re-tune on the reduced set tries the full-set best plus the next best configurations

ALGORITHM_KEYS: List[str] = ["linear_regression", "decision_tree", "random_forest", "svr", "xgboost", "catboost"]
ALGORITHM_LABELS: Dict[str, str] = {
    "linear_regression": "Doğrusal Regresyon",
    "decision_tree": "Karar Ağacı",
    "random_forest": "Rastgele Orman",
    "svr": "Destek Vektör Regresyonu (SVR)",
    "xgboost": "XGBoost",
    "catboost": "CatBoost",
}
EXPERIMENTS: List[str] = list(DATASETS)

COMMANDS: List[str] = [
    "python -m src.data.prepare_soil_state_data",
    "python -m src.data.eda_phase_5_soil_state",
    "python -m src.models.soil_state.train --algorithm random_forest --experiments combined_all_zones --targets soil_moisture",
    "python -m src.models.soil_state.train",
    "python -m src.models.soil_state.evaluate_test",
]
MISSING_MESSAGE_TR = (
    "Anlık Toprak Durumu modeli için eğitilmiş çıktılar henüz yok. Sırayla çalıştırın: "
    f"`{COMMANDS[0]}` → `{COMMANDS[3]}` → `{COMMANDS[4]}` (ayrıntı: README, \"Anlık Toprak Durumu Modeli\")."
)


def resolve_root(out_root: Optional[Path] = None) -> Path:
    return Path(out_root) if out_root is not None else OUT_DIR


def target_dir(algorithm: str, experiment: str, target: str, out_root: Optional[Path] = None) -> Path:
    return resolve_root(out_root) / algorithm / "experiments" / experiment / target


def validate_names(algorithm: Optional[str] = None, experiment: Optional[str] = None, target: Optional[str] = None) -> None:
    if algorithm is not None and algorithm not in ALGORITHM_KEYS:
        raise ValueError(f"Unknown algorithm '{algorithm}'. Choose from {ALGORITHM_KEYS}.")
    if experiment is not None and experiment not in EXPERIMENTS:
        raise ValueError(f"Unknown experiment '{experiment}'. Choose from {EXPERIMENTS}.")
    if target is not None and target not in TARGETS:
        raise ValueError(f"Unknown target '{target}'. Choose from {list(TARGETS)}.")


def read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=_json_default)
        handle.write("\n")


def regression_metrics(y_true: Any, y_pred: Any) -> Dict[str, float]:
    return compute_regression_metrics(np.asarray(y_true, dtype=np.float64), np.asarray(y_pred, dtype=np.float64))


def train_mean_baseline(y_train: pd.Series, zone_train: pd.Series, zone_eval: pd.Series) -> np.ndarray:
    """Per-zone training-mean prediction (the overall training mean for a zone that is absent from training)."""
    means = y_train.groupby(zone_train.to_numpy()).mean()
    overall = float(y_train.mean())
    return zone_eval.map(means).fillna(overall).to_numpy(dtype=np.float64)


def stride_index(n_rows: int, max_rows: Optional[int]) -> np.ndarray:
    """Deterministic, time-ordered subsample (every k-th row) used to bound the cost of expensive searches."""
    if max_rows is None or n_rows <= max_rows:
        return np.arange(n_rows)
    step = int(np.ceil(n_rows / max_rows))
    return np.arange(0, n_rows, step)


def completed(algorithm: str, experiment: str, target: str, out_root: Optional[Path] = None) -> bool:
    folder = target_dir(algorithm, experiment, target, out_root)
    return (folder / "metrics.json").exists() and (folder / "selected_features.json").exists()


def iter_combinations(
    algorithms: Optional[List[str]] = None, experiments: Optional[List[str]] = None, targets: Optional[List[str]] = None
):
    for algorithm in algorithms or ALGORITHM_KEYS:
        for experiment in experiments or EXPERIMENTS:
            for target in targets or list(TARGETS):
                yield algorithm, experiment, target


__all__ = [
    "ALGORITHM_KEYS", "ALGORITHM_LABELS", "COMBINED", "COMMANDS", "EXPERIMENTS", "IMPORTANCE_REPEATS", "MISSING_MESSAGE_TR",
    "OUT_DIR", "RANDOM_STATE", "REPORT_PATH", "RETUNE_TOP_K", "TARGETS", "TOLERANCE_RATIO",
    "completed", "iter_combinations", "read_json", "regression_metrics", "resolve_root", "stride_index", "target_dir",
    "train_mean_baseline", "validate_names", "write_json",
]
