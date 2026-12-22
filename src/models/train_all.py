"""Retrain every model from scratch, in dependency order, and refresh the evaluation tables.

The seven 24-hour soil-moisture trainers (Phase 6 and 7) must run in this order: every later
comparison CSV extends the earlier one (the LSTM comparison reads the six-model comparison).

    python -m src.models.train_all --list
    python -m src.models.train_all                         # everything (long: tuning of RF/SVR/CatBoost/LSTM)
    python -m src.models.train_all --only random_forest,svr
    python -m src.models.train_all --skip-evaluation

Retraining overwrites the committed reports under reports/phase_6 and reports/phase_7. To rebuild only
the git-ignored joblib files from the committed hyperparameters (no tuning), use
`python -m src.models.restore_artifacts` instead.

After a full retrain the one-time test-set evaluation is repeated (`--force` is legitimate here because
every model was refit from scratch); a partial retrain only refreshes the persistence baseline.
"""
from __future__ import annotations

import argparse
import importlib
import time
from typing import Optional, Sequence

TRAINERS = (
    ("linear_regression", "src.models.linear_regression"),
    ("decision_tree", "src.models.decision_tree"),
    ("random_forest", "src.models.random_forest"),
    ("svr", "src.models.svr"),
    ("xgboost", "src.models.xgboost"),
    ("catboost", "src.models.catboost"),
    ("lstm", "src.models.lstm"),
)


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
    unknown = sorted(set(selected) - set(keys))
    if unknown:
        parser.error(f"unknown trainer(s): {', '.join(unknown)}; choose from {', '.join(keys)}")

    for key, module_name in TRAINERS:
        if key not in selected:
            continue
        print(f"=== {key}: training ===", flush=True)
        started = time.perf_counter()
        importlib.import_module(module_name).run_all_experiments()
        print(f"=== {key}: done in {time.perf_counter() - started:.0f} s ===", flush=True)

    if not args.skip_evaluation:
        from src.models import evaluation

        evaluation.write_persistence_baseline()
        if set(selected) == set(keys):
            evaluation.run_test_set_evaluation(force=True)
        else:
            print("Partial retrain: after every model is retrained run `python -m src.models.evaluation test --force`.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
