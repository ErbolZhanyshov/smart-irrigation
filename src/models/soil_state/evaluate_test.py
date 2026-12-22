"""One-time test-set evaluation of the FINAL reduced soil-state models.

Tuning, feature selection and re-tuning only ever see the validation split. This module is the only place
(besides the tests) that reads the test split. Every (algorithm, experiment, target) is evaluated exactly once:
the result is stored in its `metrics.json` under "test", and a model that already has a test result is skipped
unless `--force` is given (only legitimate after the model was retrained from scratch).

Models whose artifact is missing are listed as pending (run `python -m src.models.soil_state.restore` or train
them first) and can be evaluated later without touching the ones already scored.

    python -m src.models.soil_state.evaluate_test [--algorithm a,b] [--experiments e1,e2] [--targets t1,t2] [--force]
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.data.soil_state_features import get_split_info, load_test
from src.models.soil_state import common, predict, report


def _baseline_predictions(experiment: str, target: str, zones: pd.Series) -> np.ndarray:
    info = get_split_info(experiment, target)
    means = {int(z): float(v) for z, v in info["train_mean_by_zone"].items()}
    return zones.map(means).fillna(float(info["train_mean"])).to_numpy(dtype=np.float64)


def evaluate_one(algorithm: str, experiment: str, target: str, out_root: Optional[Path] = None, force: bool = False) -> Dict[str, Any]:
    common.validate_names(algorithm, experiment, target)
    folder = common.target_dir(algorithm, experiment, target, out_root)
    result = {"algorithm": algorithm, "experiment": experiment, "target": target}
    if not (folder / "metrics.json").exists():
        return {**result, "status": "not_trained"}
    metrics = common.read_json(folder / "metrics.json")
    if metrics.get("test") is not None and not force:
        return {**result, "status": "already_evaluated"}
    if not predict.model_exists(algorithm, experiment, target, out_root):
        return {**result, "status": "pending_missing_artifact"}

    loaded = predict.load(algorithm, experiment, target, out_root)
    X_test, y_test, meta = load_test(experiment, target, feature_cols=loaded.features)
    estimate = loaded.predict(X_test)
    baseline = _baseline_predictions(experiment, target, meta["zone_id"])
    test = common.regression_metrics(y_test, estimate)
    base = common.regression_metrics(y_test, baseline)
    metrics["test"] = {
        **test,
        "baseline_mae": base["mae"],
        "baseline_rmse": base["rmse"],
        "baseline_r2": base["r2"],
        "rows": int(len(y_test)),
        "test_start": pd.Timestamp(meta["ts"].min()).isoformat(),
        "test_end": pd.Timestamp(meta["ts"].max()).isoformat(),
        "features_used": loaded.features,
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    common.write_json(folder / "metrics.json", metrics)
    return {**result, "status": "evaluated", "mae": test["mae"], "baseline_mae": base["mae"]}


def evaluate_all(
    algorithms: Optional[List[str]] = None,
    experiments: Optional[List[str]] = None,
    targets: Optional[List[str]] = None,
    out_root: Optional[Path] = None,
    force: bool = False,
) -> List[Dict[str, Any]]:
    results = [
        evaluate_one(a, e, t, out_root, force) for a, e, t in common.iter_combinations(algorithms, experiments, targets)
    ]
    if any(r["status"] == "evaluated" for r in results):
        report.build_comparison(out_root)
    return results


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algorithm", help="comma-separated subset of algorithms")
    parser.add_argument("--experiments", help="comma-separated subset of experiments")
    parser.add_argument("--targets", help="comma-separated subset of targets")
    parser.add_argument("--force", action="store_true", help="re-score models that already have a test result (after retraining)")
    args = parser.parse_args(argv)
    split = lambda value: [v.strip() for v in value.split(",") if v.strip()] if value else None  # noqa: E731
    results = evaluate_all(split(args.algorithm), split(args.experiments), split(args.targets), force=args.force)
    counts: Dict[str, int] = {}
    for item in results:
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    print("test-set evaluation summary:", counts)
    if counts.get("evaluated"):
        print("comparison.csv now has the test metrics; add them to the Turkish report with: python -m src.models.soil_state.report")
    pending = [r for r in results if r["status"] == "pending_missing_artifact"]
    if pending:
        print(f"{len(pending)} model(s) have no model file yet: run `python -m src.models.soil_state.restore` or train them, then re-run this command.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
