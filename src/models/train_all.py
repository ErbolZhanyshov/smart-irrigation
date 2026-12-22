"""Retrain every model from scratch, in dependency order, and refresh the evaluation tables.

The seven 24-hour soil-moisture trainers (Phase 6 and 7) must run in this order: every later
comparison CSV extends the earlier one (the LSTM comparison reads the six-model comparison).

    python -m src.models.train_all --list
    python -m src.models.train_all                         # everything (long: tuning of RF/SVR/CatBoost/LSTM)
    python -m src.models.train_all --only random_forest,svr
    python -m src.models.train_all --skip-evaluation

Retraining overwrites the committed reports under reports/phase_6 and reports/phase_7. To rebuild only
missing forecast joblib files from the committed hyperparameters (no tuning), use
`python -m src.models.restore_artifacts` instead.

After a full retrain the one-time test-set evaluation is repeated (`--force` is legitimate here because
every model was refit from scratch); a partial retrain only refreshes the persistence baseline.
"""
from __future__ import annotations

import argparse
import importlib
import time
from typing import Optional, Sequence

import pandas as pd

TRAINERS = (
    ("linear_regression", "src.models.linear_regression"),
    ("decision_tree", "src.models.decision_tree"),
    ("random_forest", "src.models.random_forest"),
    ("svr", "src.models.svr"),
    ("xgboost", "src.models.xgboost"),
    ("catboost", "src.models.catboost"),
    ("lstm", "src.models.lstm"),
)

COMPARISON_BUILDERS = {
    "decision_tree": "build_lr_vs_dt_comparison",
    "random_forest": "build_three_models_comparison",
    "svr": "build_four_models_comparison",
    "xgboost": "build_five_models_comparison",
    "catboost": "build_six_models_comparison",
    "lstm": "build_seven_models_comparisons",
}


def refresh_comparison(key: str) -> None:
    """Refresh a downstream table from saved metrics without fitting the model again."""
    module = importlib.import_module(dict(TRAINERS)[key])
    summary = pd.read_csv(module.OUT_DIR / "metrics_summary.csv")
    getattr(module, COMPARISON_BUILDERS[key])(summary)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="list the trainers and exit")
    parser.add_argument("--only", help="comma-separated subset of trainers (always run in dependency order)")
    parser.add_argument("--skip-evaluation", action="store_true", help="do not refresh reports/evaluation/")
    args = parser.parse_args(argv)

    keys = [key for key, _ in TRAINERS]
    if args.list:
        print("\n".join(keys))
        return 0

    selected = keys if not args.only else [k.strip() for k in args.only.split(",") if k.strip()]
    if not selected:
        parser.error("--only must name at least one trainer")
    unknown = sorted(set(selected) - set(keys))
    if unknown:
        parser.error(f"unknown trainer(s): {', '.join(unknown)}; choose from {', '.join(keys)}")

    changed = False
    for key, module_name in TRAINERS:
        if key not in selected:
            if changed:
                refresh_comparison(key)
            continue
        print(f"=== {key}: training ===", flush=True)
        started = time.perf_counter()
        importlib.import_module(module_name).run_all_experiments()
        changed = True
        print(f"=== {key}: done in {time.perf_counter() - started:.0f} s ===", flush=True)

    if not args.skip_evaluation:
        from src.models import evaluation

        if set(selected) == set(keys):
            evaluation.run_test_set_evaluation(force=True)
        else:
            evaluation.write_persistence_baseline()
            print("Partial retrain: comparison tables refreshed. No test models were scored.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
