"""Train the soil-state models (tuning + feature selection + final fit) for every algorithm x experiment x target.

Examples:
    python -m src.models.soil_state.train --list                      # the plan, no training
    # benchmark one representative combination (measures the cost of tuning + selection) before the full matrix:
    python -m src.models.soil_state.train --algorithm random_forest --experiments combined_all_zones --targets soil_moisture
    python -m src.models.soil_state.train                             # all 6 x 5 x 5 = 150 combinations (resumable)
    python -m src.models.soil_state.train --algorithm svr --svr-max-rows 5000

Finished combinations are skipped, so an interrupted run can simply be started again (`--force` retrains).
The test split is never read here; use `python -m src.models.soil_state.evaluate_test` afterwards.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Sequence

from src.data.soil_state_features import feature_columns_for
from src.models.soil_state import common, report, trainer
from src.models.soil_state.algorithms import get_spec


def _split(value: Optional[str], allowed: Sequence[str], parser: argparse.ArgumentParser, name: str) -> Optional[List[str]]:
    if not value:
        return None
    items = [v.strip() for v in value.split(",") if v.strip()]
    unknown = sorted(set(items) - set(allowed))
    if unknown:
        parser.error(f"unknown {name}: {', '.join(unknown)}; choose from {', '.join(allowed)}")
    return items


def print_plan(algorithms: List[str], experiments: List[str], targets: List[str]) -> None:
    print(f"{'algorithm':18s} {'configs':>7s} {'search rows':>12s}   fits per combination (upper bound)")
    n_features = len(feature_columns_for("zone_1"))
    for algorithm in algorithms:
        spec = get_spec(algorithm)
        configs = len(spec.candidates())
        bound = configs + 1 + n_features + common.RETUNE_TOP_K + 1 + 2
        cap = "all" if spec.max_search_rows is None else f"<= {spec.max_search_rows}"
        print(f"{algorithm:18s} {configs:7d} {cap:>12s}   {bound}  (tuning {configs} + importance 1 + elimination <= {n_features - 1} + re-tune <= {common.RETUNE_TOP_K + 1} + final 2)")
    combos = len(algorithms) * len(experiments) * len(targets)
    print(f"{combos} combinations: {len(algorithms)} algorithms x {len(experiments)} experiments x {len(targets)} targets")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algorithm", help="comma-separated subset of: " + ", ".join(common.ALGORITHM_KEYS))
    parser.add_argument("--experiments", help="comma-separated subset of: " + ", ".join(common.EXPERIMENTS))
    parser.add_argument("--targets", help="comma-separated subset of: " + ", ".join(common.TARGETS))
    parser.add_argument("--force", action="store_true", help="retrain combinations that are already finished")
    parser.add_argument("--svr-max-rows", type=int, default=None, help="rows used by the SVR search/elimination (default 8000; final fit uses all)")
    parser.add_argument("--list", action="store_true", help="print the plan and exit")
    parser.add_argument("--no-report", action="store_true", help="do not rewrite comparison.csv and the Turkish report")
    args = parser.parse_args(argv)

    algorithms = _split(args.algorithm, common.ALGORITHM_KEYS, parser, "algorithm")
    experiments = _split(args.experiments, common.EXPERIMENTS, parser, "experiment")
    targets = _split(args.targets, list(common.TARGETS), parser, "target")
    if args.list:
        print_plan(algorithms or common.ALGORITHM_KEYS, experiments or common.EXPERIMENTS, targets or list(common.TARGETS))
        return 0

    summary = trainer.run(algorithms, experiments, targets, force=args.force, svr_max_rows=args.svr_max_rows)
    print("training summary:", {k: v for k, v in summary.items() if k != "failed"}, f"failed={len(summary['failed'])}")
    for item in summary["failed"]:
        print("  FAILED", item)
    if not args.no_report:
        comparison = report.build_comparison()
        if len(comparison):
            report.write_report(comparison, common.REPORT_PATH)
            print(f"comparison.csv ({len(comparison)} models) and {Path(common.REPORT_PATH).name} updated")
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
