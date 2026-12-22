"""Rebuild the git-ignored soil-state model files (model.joblib) from the committed metrics, without tuning.

For every trained combination the reduced model is refit on the training rows with the stored feature list and
hyperparameters, and written ONLY if its validation predictions reproduce the committed `val_predictions.csv`.
A combination that does not reproduce is reported as `mismatch_not_written` (retrain it with
`python -m src.models.soil_state.train --force ...`). CatBoost models (`model.cbm`) are committed and need no restore.

    python -m src.models.soil_state.restore [--algorithm a,b] [--experiments e1,e2] [--targets t1,t2] [--overwrite]
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.data.soil_state_features import load_train_val
from src.models.soil_state import common
from src.models.soil_state.algorithms import get_spec, save_model

ATOL = 1e-4
RTOL = 1e-4


def restore_one(algorithm: str, experiment: str, target: str, out_root: Optional[Path] = None, overwrite: bool = False) -> Dict[str, Any]:
    common.validate_names(algorithm, experiment, target)
    folder = common.target_dir(algorithm, experiment, target, out_root)
    spec = get_spec(algorithm)
    result: Dict[str, Any] = {"algorithm": algorithm, "experiment": experiment, "target": target}
    if not (folder / "metrics.json").exists() or not (folder / "selected_features.json").exists():
        return {**result, "status": "not_trained"}
    if (folder / spec.artifact).exists() and not overwrite:
        return {**result, "status": "exists"}

    selected = common.read_json(folder / "selected_features.json")
    params = selected["hyperparameters"]
    features: List[str] = selected["selected_features"]
    (X_tr, y_tr, _), (X_va, y_va, _) = load_train_val(experiment, target)
    model = spec.build(features, params).fit(X_tr[features], y_tr)
    prediction = np.asarray(model.predict(X_va[features]), dtype=np.float64)
    expected = pd.read_csv(folder / "val_predictions.csv")["y_pred_reduced"].to_numpy(dtype=np.float64)
    if len(expected) != len(prediction):
        return {**result, "status": "mismatch_not_written", "detail": f"{len(prediction)} validation rows vs {len(expected)} committed"}
    worst = float(np.max(np.abs(prediction - expected)))
    result["max_abs_diff"] = worst
    if not np.allclose(prediction, expected, atol=ATOL, rtol=RTOL):
        return {**result, "status": "mismatch_not_written"}
    save_model(spec, model, folder)
    return {**result, "status": "restored"}


def restore(
    algorithms: Optional[List[str]] = None,
    experiments: Optional[List[str]] = None,
    targets: Optional[List[str]] = None,
    out_root: Optional[Path] = None,
    overwrite: bool = False,
) -> List[Dict[str, Any]]:
    return [
        restore_one(a, e, t, out_root, overwrite)
        for a, e, t in common.iter_combinations(algorithms, experiments, targets)
    ]


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algorithm", help="comma-separated subset of algorithms")
    parser.add_argument("--experiments", help="comma-separated subset of experiments")
    parser.add_argument("--targets", help="comma-separated subset of targets")
    parser.add_argument("--overwrite", action="store_true", help="refit even if the model file exists")
    args = parser.parse_args(argv)
    split = lambda value: [v.strip() for v in value.split(",") if v.strip()] if value else None  # noqa: E731
    results = restore(split(args.algorithm), split(args.experiments), split(args.targets), overwrite=args.overwrite)
    counts: Dict[str, int] = {}
    for item in results:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
        if item["status"] == "mismatch_not_written":
            print(f"mismatch_not_written: {item['algorithm']}/{item['experiment']}/{item['target']} {item.get('detail', '')}")
    print("restore summary:", counts)
    return 1 if counts.get("mismatch_not_written") else 0


if __name__ == "__main__":
    raise SystemExit(main())
