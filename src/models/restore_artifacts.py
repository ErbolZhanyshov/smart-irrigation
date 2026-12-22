"""Rebuild git-ignored inference artifacts (`*.joblib`) from the committed reports and data.

`*.joblib` files are excluded from git, so a fresh clone has the reports, metrics and the
committed CatBoost / LSTM weights but not the fitted sklearn pipelines or the LSTM
preprocessor. Both can be re-derived deterministically, without re-tuning:

  * Linear Regression, Decision Tree, Random Forest, SVR, XGBoost: refit the pipeline on
    `train.csv` with the committed `best_hyperparameters.json` and `feature_names.json`.
  * LSTM: refit the feature preprocessor on `train.csv` and the target scaler on the
    training sequences of the committed lookback (the network weights `model.pt` are kept).

Every rebuilt artifact is verified by reproducing the committed `val_predictions.csv`
(rtol = atol = 1e-6 for sklearn pipelines, 1e-4 for the float32 LSTM) before it is written;
on a mismatch the experiment is reported as `mismatch_not_written` and nothing is saved.

Usage:
    python -m src.models.restore_artifacts                          # rebuild every missing artifact
    python -m src.models.restore_artifacts --only xgboost,lstm      # subset
    python -m src.models.restore_artifacts --overwrite              # also replace existing files
    python -m src.models.restore_artifacts --verify-only            # verify without writing

Full retraining (new tuning, new metrics) is `python -m src.models.train_all`.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from src.data.lstm_sequence import build_sequences_from_arrays
from src.models.decision_tree import OUT_DIR as DT_OUT_DIR, build_decision_tree_pipeline
from src.models.linear_regression import (
    DATASETS,
    OUT_DIR as LR_OUT_DIR,
    build_linear_regression_pipeline,
    get_experiment_feature_cols,
    load_feature_lists,
    load_train_val_data,
)
from src.models.lstm import EC_MODE, OUT_DIR as LSTM_OUT_DIR, LSTMRegressor
from src.models.random_forest import OUT_DIR as RF_OUT_DIR, build_random_forest_pipeline
from src.models.svr import OUT_DIR as SVR_OUT_DIR, build_svr_pipeline, build_svr_preprocessor
from src.models.xgboost import OUT_DIR as XGB_OUT_DIR, build_xgb_pipeline

SKLEARN_TOLERANCE = 1e-6
LSTM_TOLERANCE = 1e-4


@dataclass(frozen=True)
class PipelineFamily:
    """One sklearn-family algorithm whose `pipeline.joblib` can be refitted from committed files."""

    key: str
    root: Path
    build: Callable[..., Any]
    has_hyperparameters: bool


PIPELINE_FAMILIES: Dict[str, PipelineFamily] = {
    family.key: family
    for family in (
        PipelineFamily("linear_regression", LR_OUT_DIR, build_linear_regression_pipeline, False),
        PipelineFamily("decision_tree", DT_OUT_DIR, build_decision_tree_pipeline, True),
        PipelineFamily("random_forest", RF_OUT_DIR, build_random_forest_pipeline, True),
        PipelineFamily("svr", SVR_OUT_DIR, build_svr_pipeline, True),
        PipelineFamily("xgboost", XGB_OUT_DIR, build_xgb_pipeline, True),
    )
}


def rebuild_pipeline(
    family: PipelineFamily,
    experiment: str,
    root: Optional[Path] = None,
    write: bool = True,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Refit one `pipeline.joblib` from committed hyperparameters and verify it."""
    exp_dir = (root or family.root) / "experiments" / experiment
    target_path = exp_dir / "pipeline.joblib"
    record: Dict[str, Any] = {"algorithm": family.key, "experiment": experiment, "status": "skipped_exists"}
    if write and target_path.exists() and not overwrite:
        return record

    with open(exp_dir / "metrics.json") as f:
        dataset = json.load(f)["dataset"]
    with open(exp_dir / "feature_names.json") as f:
        feature_cols = list(json.load(f)["input_features"])
    params: Dict[str, Any] = {}
    if family.has_hyperparameters:
        with open(exp_dir / "best_hyperparameters.json") as f:
            params = dict(json.load(f)["best_hyperparameters"])

    _, X_train, y_train, _, X_val, _ = load_train_val_data(dataset, feature_cols)
    pipeline = family.build(feature_cols, **params)
    pipeline.fit(X_train, y_train.to_numpy(dtype=np.float64))

    rebuilt = pipeline.predict(X_val).astype(np.float64)
    saved = pd.read_csv(exp_dir / "val_predictions.csv")["y_pred"].to_numpy(dtype=np.float64)
    if rebuilt.shape != saved.shape:
        raise RuntimeError(f"{family.key}/{experiment}: rebuilt {rebuilt.shape[0]} rows, committed {saved.shape[0]}.")
    max_abs_diff = float(np.max(np.abs(rebuilt - saved)))
    record["max_abs_prediction_diff"] = max_abs_diff
    if not np.allclose(rebuilt, saved, rtol=SKLEARN_TOLERANCE, atol=SKLEARN_TOLERANCE):
        record["status"] = "mismatch_not_written"
        return record

    if write:
        joblib.dump(pipeline, target_path)
        record["status"] = "written"
    else:
        record["status"] = "verified"
    return record


def restore_pipelines(
    keys: Sequence[str],
    write: bool = True,
    overwrite: bool = False,
    roots: Optional[Dict[str, Path]] = None,
) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for key in keys:
        family = PIPELINE_FAMILIES[key]
        root = (roots or {}).get(key, family.root)
        experiments = sorted(p.name for p in (root / "experiments").iterdir() if p.is_dir())
        records.extend(rebuild_pipeline(family, exp, root=root, write=write, overwrite=overwrite) for exp in experiments)
    return records


def rebuild_lstm_preprocessor(
    dataset_name: str,
    root: Path = LSTM_OUT_DIR,
    write: bool = True,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Rebuild and verify `preprocessor.joblib` for one LSTM experiment."""
    exp_name = f"{dataset_name}_{EC_MODE}"
    exp_dir = root / "experiments" / exp_name
    target_path = exp_dir / "preprocessor.joblib"
    record: Dict[str, Any] = {"algorithm": "lstm", "experiment": exp_name, "status": "skipped_exists"}
    if write and target_path.exists() and not overwrite:
        return record

    with open(exp_dir / "best_hyperparameters.json") as f:
        lookback = int(json.load(f)["best_hyperparameters"]["lookback"])

    feature_cols = get_experiment_feature_cols(dataset_name, EC_MODE, load_feature_lists())
    train_meta, X_train, y_train, val_meta, X_val, y_val = load_train_val_data(dataset_name, feature_cols)

    feature_preprocessor = build_svr_preprocessor(feature_cols)
    X_train_t = feature_preprocessor.fit_transform(X_train)
    X_val_t = feature_preprocessor.transform(X_val)

    _, y_train_seq, _, _ = build_sequences_from_arrays(
        train_meta, X_train_t, y_train.to_numpy(dtype=np.float64), lookback=lookback
    )
    target_scaler = StandardScaler().fit(y_train_seq.reshape(-1, 1))

    checkpoint = torch.load(exp_dir / "model.pt", map_location="cpu", weights_only=True)
    model = LSTMRegressor(
        checkpoint["input_size"], checkpoint["hidden_size"], checkpoint["num_layers"], checkpoint["dropout"]
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    X_val_seq, _, _, _ = build_sequences_from_arrays(
        val_meta, X_val_t, y_val.to_numpy(dtype=np.float64), lookback=int(checkpoint["lookback"])
    )
    with torch.no_grad():
        scaled = model(torch.from_numpy(X_val_seq)).numpy()
    rebuilt = target_scaler.inverse_transform(scaled.reshape(-1, 1)).ravel()
    saved = pd.read_csv(exp_dir / "val_predictions.csv")["y_pred"].to_numpy(dtype=np.float64)

    if rebuilt.shape != saved.shape:
        raise RuntimeError(f"{exp_name}: rebuilt {rebuilt.shape[0]} validation sequences, committed {saved.shape[0]}.")
    max_abs_diff = float(np.max(np.abs(rebuilt - saved)))
    record.update({"max_abs_prediction_diff": max_abs_diff, "lookback": lookback})
    if max_abs_diff > LSTM_TOLERANCE:
        record["status"] = "mismatch_not_written"
        return record

    if write:
        joblib.dump({"feature_preprocessor": feature_preprocessor, "target_scaler": target_scaler}, target_path)
        record["status"] = "written"
    else:
        record["status"] = "verified"
    return record


def restore_lstm_preprocessors(
    root: Path = LSTM_OUT_DIR, write: bool = True, overwrite: bool = False
) -> List[Dict[str, Any]]:
    return [rebuild_lstm_preprocessor(ds, root=root, write=write, overwrite=overwrite) for ds in DATASETS]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", help=f"comma-separated subset of: {', '.join([*PIPELINE_FAMILIES, 'lstm'])}")
    parser.add_argument("--overwrite", action="store_true", help="replace existing joblib files")
    parser.add_argument("--verify-only", action="store_true", help="verify the rebuild without writing files")
    args = parser.parse_args(argv)

    available = [*PIPELINE_FAMILIES, "lstm"]
    selected = [k.strip() for k in args.only.split(",")] if args.only else available
    unknown = [k for k in selected if k not in available]
    if unknown:
        parser.error(f"unknown algorithm(s): {', '.join(unknown)}")

    write = not args.verify_only
    records = restore_pipelines([k for k in selected if k in PIPELINE_FAMILIES], write=write, overwrite=args.overwrite)
    if "lstm" in selected:
        records.extend(restore_lstm_preprocessors(write=write, overwrite=args.overwrite))

    for rec in records:
        diff = rec.get("max_abs_prediction_diff")
        suffix = f"  max|pred diff|={diff:.2e}" if diff is not None else ""
        print(f"{rec['algorithm']:<18} {rec['experiment']:<30} {rec['status']}{suffix}")
    return 1 if any(rec["status"] == "mismatch_not_written" for rec in records) else 0


if __name__ == "__main__":
    raise SystemExit(main())
