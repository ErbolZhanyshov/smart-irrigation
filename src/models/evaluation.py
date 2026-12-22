"""Evaluation additions for the 24-hour soil-moisture models (Phase 6 and Phase 7).

1. Persistence baseline: "moisture in 24 h = moisture now". It needs no training and shows how
   much of each model's score is explained by the slow dynamics of the series alone.
2. One-time test-set evaluation: every saved final model is loaded and scored on `test.csv`
   exactly once. Tuning and model selection stay on the validation split; the evaluation
   refuses to run again unless `--force` is passed so the test split cannot become a tuning set.

Everything is written to NEW files under reports/evaluation/; the committed training outputs
(metrics, predictions, comparison CSVs) are never modified. The web service joins these tables
to the comparison views at read time.

Outputs (reports/evaluation/):
    persistence_baseline.csv         validation / test persistence metrics per dataset
    *_comparison.csv                 comparison tables with validation persistence on matching samples
    test_set_evaluation.csv          one row per algorithm x experiment (validation and test metrics)
    test_set_evaluation_meta.json    provenance of the single test evaluation

Usage:
    python -m src.models.evaluation baseline   # persistence baseline table
    python -m src.models.evaluation test       # one-time test-set evaluation
    python -m src.models.evaluation all
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from catboost import CatBoostRegressor

from src.data.lstm_sequence import build_sequences_from_arrays
from src.models.catboost import OUT_DIR as CB_OUT_DIR, prepare_catboost_inputs
from src.models.decision_tree import OUT_DIR as DT_OUT_DIR
from src.models.linear_regression import (
    DATASETS,
    OUT_DIR as LR_OUT_DIR,
    REG_DATA_DIR,
    ROOT,
    TARGET_COL,
    compute_regression_metrics,
)
from src.models.lstm import LSTMRegressor, OUT_DIR as LSTM_OUT_DIR
from src.models.random_forest import OUT_DIR as RF_OUT_DIR
from src.models.svr import OUT_DIR as SVR_OUT_DIR
from src.models.xgboost import OUT_DIR as XGB_OUT_DIR

EVAL_DIR = ROOT / "reports/evaluation"
BASELINE_CSV = EVAL_DIR / "persistence_baseline.csv"
TEST_EVAL_CSV = EVAL_DIR / "test_set_evaluation.csv"
TEST_EVAL_META = EVAL_DIR / "test_set_evaluation_meta.json"


@dataclass(frozen=True)
class Algorithm:
    key: str
    label: str
    root: Path
    kind: str  # "sklearn" | "catboost" | "lstm"


ALGORITHMS: Tuple[Algorithm, ...] = (
    Algorithm("linear_regression", "Linear Regression", LR_OUT_DIR, "sklearn"),
    Algorithm("decision_tree", "Decision Tree", DT_OUT_DIR, "sklearn"),
    Algorithm("random_forest", "Random Forest", RF_OUT_DIR, "sklearn"),
    Algorithm("svr", "SVR", SVR_OUT_DIR, "sklearn"),
    Algorithm("xgboost", "XGBoost", XGB_OUT_DIR, "sklearn"),
    Algorithm("catboost", "CatBoost", CB_OUT_DIR, "catboost"),
    Algorithm("lstm", "LSTM", LSTM_OUT_DIR, "lstm"),
)


def _round_metrics(m: Dict[str, float]) -> Dict[str, float]:
    return {k: round(float(v), 4) for k, v in m.items()}


def _load_split(dataset: str, split: str) -> pd.DataFrame:
    return pd.read_csv(REG_DATA_DIR / dataset / f"{split}.csv", parse_dates=["ts"])


def _persistence(y_true: np.ndarray, current: np.ndarray) -> Dict[str, float]:
    return _round_metrics(compute_regression_metrics(y_true, current))


def _lstm_keys(dataset: str, split: str = "val") -> pd.DataFrame:
    """(ts, zone_id) keys of the sequences the LSTM can predict (committed validation predictions)."""
    pred = pd.read_csv(LSTM_OUT_DIR / "experiments" / f"{dataset}_with_ec" / f"{split}_predictions.csv", parse_dates=["ts"])
    return pred[["ts", "zone_id"]].drop_duplicates()


def build_persistence_baseline() -> pd.DataFrame:
    """Persistence metrics per dataset: validation (full and LSTM common sample) and test (full)."""
    records: List[Dict[str, Any]] = []
    for dataset in DATASETS:
        for split in ("val", "test"):
            df = _load_split(dataset, split)
            samples = {"full": df}
            if split == "val":
                samples["lstm_common"] = df.merge(_lstm_keys(dataset), on=["ts", "zone_id"], how="inner")
            for sample, part in samples.items():
                part = part.dropna(subset=["soil_moisture", TARGET_COL])
                metrics = _persistence(part[TARGET_COL].to_numpy(dtype=float), part["soil_moisture"].to_numpy(dtype=float))
                records.append({"dataset": dataset, "split": split, "sample": sample, "rows": int(len(part)), **metrics})
    return pd.DataFrame(records)


def write_persistence_baseline() -> pd.DataFrame:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    table = build_persistence_baseline()
    table.to_csv(BASELINE_CSV, index=False)
    write_comparisons(table, EVAL_DIR)
    return table


def write_comparisons(baseline: pd.DataFrame, destination: Path) -> None:
    """Export the forecast comparisons without rewriting the original training reports."""
    validation = baseline.loc[baseline["split"] == "val"]
    for algorithm in ALGORITHMS:
        for path in sorted(algorithm.root.glob("*_comparison.csv")):
            comparison = pd.read_csv(path)
            common = "common_val_rows" in comparison
            sample = "lstm_common" if common else "full"
            row_count = "common_val_rows" if common else "val_rows"
            reference = validation.loc[validation["sample"] == sample].set_index("dataset")
            aligned = reference.loc[comparison["dataset"]]
            if not np.array_equal(comparison[row_count].to_numpy(), aligned["rows"].to_numpy()):
                raise ValueError(f"{path.name}: validation rows do not match the {sample} persistence sample")
            for metric in ("mae", "rmse", "r2"):
                comparison[f"val_{metric}_persistence"] = aligned[metric].to_numpy()
            comparison.to_csv(destination / path.name, index=False)


# ---------------------------------------------------------------- one-time test-set evaluation


def _predict_sklearn(exp_dir: Path, X_test: pd.DataFrame) -> np.ndarray:
    pipeline = joblib.load(exp_dir / "pipeline.joblib")
    return np.asarray(pipeline.predict(X_test), dtype=np.float64)


def _predict_catboost(exp_dir: Path, X_test: pd.DataFrame) -> np.ndarray:
    model = CatBoostRegressor()
    model.load_model(str(exp_dir / "model.cbm"))
    X_cb, _, _ = prepare_catboost_inputs(X_test, X_test)
    return np.asarray(model.predict(X_cb), dtype=np.float64)


def _predict_lstm(exp_dir: Path, feature_cols: List[str], test_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    bundle = joblib.load(exp_dir / "preprocessor.joblib")
    checkpoint = torch.load(exp_dir / "model.pt", map_location="cpu", weights_only=True)
    model = LSTMRegressor(checkpoint["input_size"], checkpoint["hidden_size"], checkpoint["num_layers"], checkpoint["dropout"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    X_t = bundle["feature_preprocessor"].transform(test_df[feature_cols])
    X_seq, y_seq, meta, _ = build_sequences_from_arrays(
        test_df[["ts", "zone_id"]], X_t, test_df[TARGET_COL].to_numpy(dtype=np.float64), lookback=int(checkpoint["lookback"])
    )
    with torch.no_grad():
        scaled = model(torch.from_numpy(X_seq)).numpy()
    pred = bundle["target_scaler"].inverse_transform(scaled.reshape(-1, 1)).ravel()
    return y_seq, pred, meta


def _missing_artifacts() -> List[Path]:
    required = {"sklearn": ("pipeline.joblib",), "catboost": ("model.cbm",), "lstm": ("model.pt", "preprocessor.joblib")}
    missing: List[Path] = []
    for algo in ALGORITHMS:
        for exp_dir in sorted(p for p in (algo.root / "experiments").iterdir() if p.is_dir()):
            missing.extend(exp_dir / name for name in required[algo.kind] if not (exp_dir / name).exists())
    return missing


def evaluate_on_test(algo: Algorithm, experiment: str, baseline: pd.DataFrame) -> Dict[str, Any]:
    """Score one saved final model on its dataset's test split (read-only; nothing is tuned)."""
    exp_dir = algo.root / "experiments" / experiment
    with open(exp_dir / "metrics.json") as f:
        saved = json.load(f)
    with open(exp_dir / "feature_names.json") as f:
        feature_cols = list(json.load(f)["input_features"])
    dataset = saved["dataset"]
    test_df = _load_split(dataset, "test")
    if _load_split(dataset, "val")["ts"].max() >= test_df["ts"].min():
        raise ValueError(f"Chronological violation in {dataset}: validation ends after the test split starts.")

    if algo.kind == "lstm":
        y_true, y_pred, meta = _predict_lstm(exp_dir, feature_cols, test_df)
        aligned = meta.merge(test_df[["ts", "zone_id", "soil_moisture"]], on=["ts", "zone_id"], how="left")
        if len(aligned) != len(meta):
            raise ValueError(f"LSTM sequence keys are not unique in the {dataset} test split.")
        current_sm = aligned["soil_moisture"].to_numpy(dtype=float)
    else:
        y_true = test_df[TARGET_COL].to_numpy(dtype=np.float64)
        X_test = test_df[feature_cols]
        y_pred = _predict_catboost(exp_dir, X_test) if algo.kind == "catboost" else _predict_sklearn(exp_dir, X_test)
        current_sm = test_df["soil_moisture"].to_numpy(dtype=float)

    test_metrics = _round_metrics(compute_regression_metrics(y_true, y_pred))
    persist = _persistence(y_true, current_sm)
    val_sample = "lstm_common" if algo.kind == "lstm" else "full"
    val_ref = baseline[(baseline["dataset"] == dataset) & (baseline["split"] == "val") & (baseline["sample"] == val_sample)].iloc[0]
    return {
        "algorithm": algo.key,
        "algorithm_label": algo.label,
        "experiment": experiment,
        "dataset": dataset,
        "ec_mode": saved["ec_mode"],
        "test_rows": int(len(y_true)),
        "val_mae": saved["val_mae"],
        "val_rmse": saved["val_rmse"],
        "val_r2": saved["val_r2"],
        "test_mae": test_metrics["mae"],
        "test_rmse": test_metrics["rmse"],
        "test_r2": test_metrics["r2"],
        "persistence_val_mae": float(val_ref["mae"]),
        "persistence_val_rmse": float(val_ref["rmse"]),
        "persistence_val_r2": float(val_ref["r2"]),
        "persistence_test_mae": persist["mae"],
        "persistence_test_rmse": persist["rmse"],
        "persistence_test_r2": persist["r2"],
    }


def run_test_set_evaluation(force: bool = False) -> pd.DataFrame:
    """Evaluate every saved final model on the test split once and write the results."""
    if TEST_EVAL_CSV.exists() and not force:
        raise FileExistsError(
            f"{TEST_EVAL_CSV.name} already exists in {TEST_EVAL_CSV.parent}: the test split has been evaluated. "
            "Re-evaluating after seeing test scores invites tuning on the test set; pass --force only "
            "after retraining everything from scratch."
        )
    missing = _missing_artifacts()
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} saved model artifact(s) are missing (first: {missing[0].relative_to(ROOT)}). "
            "Run `python -m src.models.restore_artifacts` or retrain with `python -m src.models.train_all`."
        )
    baseline = write_persistence_baseline()
    records: List[Dict[str, Any]] = []
    for algo in ALGORITHMS:
        experiments = sorted(p.name for p in (algo.root / "experiments").iterdir() if p.is_dir())
        records.extend(evaluate_on_test(algo, exp, baseline) for exp in experiments)
    result = pd.DataFrame(records)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(TEST_EVAL_CSV, index=False)
    with open(TEST_EVAL_META, "w", encoding="utf-8") as f:
        json.dump(
            {
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "split": "test.csv (chronological, after the second 24 h embargo)",
                "protocol": "final saved models only; hyperparameters tuned on the validation split only (MAE for SVR/XGBoost/CatBoost/LSTM, RMSE for Decision Tree/Random Forest, Linear Regression untuned)",
                "models_evaluated": int(len(result)),
                "algorithms": [a.key for a in ALGORITHMS],
            },
            f,
            indent=2,
        )
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["baseline", "test", "all"])
    parser.add_argument("--force", action="store_true", help="re-run the test evaluation even though results exist")
    args = parser.parse_args(argv)

    if args.command in ("baseline", "all"):
        print(write_persistence_baseline().to_string(index=False))
    if args.command in ("test", "all"):
        result = run_test_set_evaluation(force=args.force)
        print(result[["algorithm", "experiment", "test_rows", "val_mae", "test_mae", "persistence_test_mae"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
