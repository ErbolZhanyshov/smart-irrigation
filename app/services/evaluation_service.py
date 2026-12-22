"""Persistence baseline and one-time test-set results for the 24-hour soil-moisture models.

The tables are produced by ``python -m src.models.evaluation`` and live under reports/evaluation/.
Committed training outputs are never modified; the values are joined to the comparison views here.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from app.services.ml_labels import DATASET_DISPLAY_LABELS, EC_MODE_LABELS

ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = ROOT / "reports/evaluation"
BASELINE_CSV = EVAL_DIR / "persistence_baseline.csv"
TEST_EVAL_CSV = EVAL_DIR / "test_set_evaluation.csv"
TEST_EVAL_META = EVAL_DIR / "test_set_evaluation_meta.json"
REGENERATE_COMMAND = "python -m src.models.evaluation all"
MISSING_MESSAGE = (
    "Test değerlendirmesi henüz çalıştırılmadı. Önce tüm model dosyalarını "
    "`python -m src.models.restore_artifacts` ile oluşturun, ardından "
    f"`{REGENERATE_COMMAND}` komutunu çalıştırın."
)


def _round(value: Any, digits: int = 4) -> float:
    return round(float(value), digits)


def load_persistence_baseline() -> Optional[pd.DataFrame]:
    return pd.read_csv(BASELINE_CSV) if BASELINE_CSV.exists() else None


def attach_persistence(rows: List[Dict[str, Any]], sample: str) -> List[Dict[str, Any]]:
    """Add val_{mae,rmse,r2}_persistence to comparison rows; a no-op while the baseline table is absent.

    ``sample`` is "full" (whole validation split) or "lstm_common" (rows the LSTM can predict).
    """
    table = load_persistence_baseline()
    if table is None:
        return rows
    lookup = table[(table["split"] == "val") & (table["sample"] == sample)].set_index("dataset")
    for row in rows:
        dataset = row.get("dataset")
        if dataset in lookup.index:
            for metric in ("mae", "rmse", "r2"):
                row[f"val_{metric}_persistence"] = _round(lookup.at[dataset, metric])
    return rows


def _persistence_rows(table: pd.DataFrame) -> List[Dict[str, Any]]:
    return [
        {
            "dataset": str(r["dataset"]),
            "dataset_label": DATASET_DISPLAY_LABELS.get(str(r["dataset"]), str(r["dataset"])),
            "split": str(r["split"]),
            "sample": str(r["sample"]),
            "rows": int(r["rows"]),
            "mae": _round(r["mae"]),
            "rmse": _round(r["rmse"]),
            "r2": _round(r["r2"]),
        }
        for _, r in table.iterrows()
    ]


def _model_rows(table: pd.DataFrame) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for _, r in table.iterrows():
        dataset, ec_mode = str(r["dataset"]), str(r["ec_mode"])
        test_mae, persistence_test_mae = float(r["test_mae"]), float(r["persistence_test_mae"])
        val_mae, persistence_val_mae = float(r["val_mae"]), float(r["persistence_val_mae"])
        item: Dict[str, Any] = {
            "algorithm": str(r["algorithm"]),
            "algorithm_label": str(r["algorithm_label"]),
            "experiment": str(r["experiment"]),
            "dataset": dataset,
            "dataset_label": DATASET_DISPLAY_LABELS.get(dataset, dataset),
            "ec_mode": ec_mode,
            "ec_label": EC_MODE_LABELS.get(ec_mode, ec_mode),
            "test_rows": int(r["test_rows"]),
            "beats_persistence_val": val_mae < persistence_val_mae,
            "beats_persistence_test": test_mae < persistence_test_mae,
        }
        for column in (
            "val_mae", "val_rmse", "val_r2", "test_mae", "test_rmse", "test_r2",
            "persistence_val_mae", "persistence_val_rmse", "persistence_val_r2",
            "persistence_test_mae", "persistence_test_rmse", "persistence_test_r2",
        ):
            item[column] = _round(r[column])
        rows.append(item)
    return rows


def get_evaluation_data() -> Dict[str, Any]:
    """Return the persistence baseline and the one-time test evaluation for /api/ml/evaluation."""
    baseline = load_persistence_baseline()
    test_table = pd.read_csv(TEST_EVAL_CSV) if TEST_EVAL_CSV.exists() else None
    meta = json.loads(TEST_EVAL_META.read_text(encoding="utf-8")) if TEST_EVAL_META.exists() else None
    available = baseline is not None and test_table is not None
    return {
        "available": available,
        "message": None if available else MISSING_MESSAGE,
        "regenerate_command": REGENERATE_COMMAND,
        "persistence": _persistence_rows(baseline) if baseline is not None else [],
        "models": _model_rows(test_table) if test_table is not None else [],
        "meta": meta,
    }
