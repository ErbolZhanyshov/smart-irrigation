"""Tune, select features for and train one soil-state model (algorithm x experiment x target).

Procedure (validation split only; the test split is never read here):
  1. tune the hyperparameters of the algorithm on ALL candidate features (selection metric: validation MAE);
  2. rank the features by permutation importance on the validation split with the tuned full model;
  3. backward elimination: remove the least important feature, refit with the tuned hyperparameters and keep
     the removal while validation MAE <= 1.01 x the full-set MAE; stop at the first removal that breaks the limit;
  4. brief re-tune on the reduced set (full-set best plus the next best configurations);
  5. final fits on every training row (full set and reduced set), saved model = the reduced one.
"""
from __future__ import annotations

import json
import os
import time
import traceback
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.data.soil_state_features import COMBINED, TARGETS, get_split_info, load_train_val
from src.models.soil_state.algorithms import AlgorithmSpec, get_spec, model_feature_names, save_model
from src.models.soil_state.common import (
    ALGORITHM_KEYS,
    EXPERIMENTS,
    IMPORTANCE_REPEATS,
    RANDOM_STATE,
    RETUNE_TOP_K,
    TOLERANCE_RATIO,
    completed,
    iter_combinations,
    regression_metrics,
    resolve_root,
    stride_index,
    target_dir,
    train_mean_baseline,
    validate_names,
    write_json,
)
from src.models.soil_state.selection import backward_elimination, permutation_importance, restore_until_within_tolerance


def _score_candidate(spec: AlgorithmSpec, features: List[str], index: int, params: Dict[str, Any],
                     X_fit: pd.DataFrame, y_fit: pd.Series, X_val: pd.DataFrame, y_val: pd.Series) -> Dict[str, Any]:
    started = time.perf_counter()
    model = spec.build(features, params).fit(X_fit[features], y_fit)
    val = regression_metrics(y_val, model.predict(X_val[features]))
    train = regression_metrics(y_fit, model.predict(X_fit[features]))
    return {
        "config_index": index,
        "params": json.dumps(params, sort_keys=True),
        "val_mae": val["mae"],
        "val_rmse": val["rmse"],
        "val_r2": val["r2"],
        "train_mae": train["mae"],
        "fit_seconds": round(time.perf_counter() - started, 3),
    }


def tune(spec: AlgorithmSpec, candidates: Sequence[Dict[str, Any]], features: List[str], X_fit: pd.DataFrame,
         y_fit: pd.Series, X_val: pd.DataFrame, y_val: pd.Series) -> pd.DataFrame:
    jobs = max(1, min(len(candidates), os.cpu_count() or 1)) if spec.parallel_candidates else 1
    if jobs > 1:
        rows = Parallel(n_jobs=jobs)(
            delayed(_score_candidate)(spec, features, i, p, X_fit, y_fit, X_val, y_val) for i, p in enumerate(candidates)
        )
    else:
        rows = [_score_candidate(spec, features, i, p, X_fit, y_fit, X_val, y_val) for i, p in enumerate(candidates)]
    return pd.DataFrame(rows).sort_values(["val_mae", "config_index"]).reset_index(drop=True)


def _unique_params(configs: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen, out = set(), []
    for config in configs:
        key = json.dumps(config, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(config)
    return out


def train_one(
    algorithm: str,
    experiment: str,
    target: str,
    out_root: Optional[Path] = None,
    spec: Optional[AlgorithmSpec] = None,
    max_search_rows: Optional[int] = None,
    n_repeats: int = IMPORTANCE_REPEATS,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Train and save one model; returns its metrics dictionary (also written to metrics.json)."""
    validate_names(algorithm, experiment, target)
    spec = spec or get_spec(algorithm)
    if max_search_rows is not None:
        spec = replace(spec, max_search_rows=max_search_rows)
    split = get_split_info(experiment, target)
    if split["status"] != "ok":
        raise RuntimeError(f"{experiment}/{target}: {split['status']} (see split_metadata.json)")

    started = time.perf_counter()
    timing: Dict[str, float] = {}
    n_fits = {"tuning": 0, "elimination": 0, "retune": 0, "final": 0}
    (X_tr, y_tr, m_tr), (X_va, y_va, m_va) = load_train_val(experiment, target)
    features = list(X_tr.columns)
    candidates = spec.candidates()
    search_idx = stride_index(len(X_tr), spec.max_search_rows)
    X_s, y_s = X_tr.iloc[search_idx], y_tr.iloc[search_idx]
    subsampled = len(search_idx) < len(X_tr)
    if verbose:
        print(f"  [{algorithm}/{experiment}/{target}] train={len(X_tr)} (search {len(X_s)}) val={len(X_va)} "
              f"features={len(features)} configs={len(candidates)}", flush=True)

    def canonical(selection: Sequence[str]) -> List[str]:
        chosen = set(selection)
        return [f for f in features if f in chosen]

    # 1. tuning on every candidate feature
    t0 = time.perf_counter()
    tuning = tune(spec, candidates, features, X_s, y_s, X_va, y_va)
    n_fits["tuning"] = len(candidates)
    best_row = tuning.iloc[0]
    best_params: Dict[str, Any] = json.loads(best_row["params"])
    full_mae_search = float(best_row["val_mae"])
    timing["tuning"] = time.perf_counter() - t0

    # 2. permutation importance of the tuned full model (validation split)
    t0 = time.perf_counter()
    full_model_search = spec.build(features, best_params).fit(X_s[features], y_s)
    importances = permutation_importance(full_model_search, X_va[features], y_va, n_repeats=n_repeats, random_state=RANDOM_STATE)
    ranked = importances["feature"].tolist()
    timing["importance"] = time.perf_counter() - t0

    # 3. backward elimination with the tuned hyperparameters
    t0 = time.perf_counter()
    cache: Dict[Tuple[str, Tuple[str, ...]], float] = {}

    def evaluate(selection: Sequence[str], params: Dict[str, Any], phase: str) -> float:
        cols = canonical(selection)
        key = (json.dumps(params, sort_keys=True), tuple(cols))
        if key not in cache:
            model = spec.build(cols, params).fit(X_s[cols], y_s)
            cache[key] = regression_metrics(y_va, model.predict(X_va[cols]))["mae"]
            n_fits[phase] += 1
        return cache[key]

    cache[(json.dumps(best_params, sort_keys=True), tuple(features))] = full_mae_search
    selected, removed, elimination_log = backward_elimination(
        lambda cols: evaluate(cols, best_params, "elimination"), ranked, full_mae_search, TOLERANCE_RATIO
    )
    selected = canonical(selected)
    timing["elimination"] = time.perf_counter() - t0

    # 4. brief re-tune on the reduced set
    t0 = time.perf_counter()
    reduced_params = best_params
    if removed:
        top = [json.loads(p) for p in tuning["params"].head(RETUNE_TOP_K).tolist()]
        retune_configs = _unique_params([best_params, *top])
        scores = [evaluate(selected, params, "retune") for params in retune_configs]
        reduced_params = retune_configs[int(np.argmin(scores))]
    timing["retune"] = time.perf_counter() - t0

    # 5. final fits on every training row; the reduced set must still satisfy the tolerance in this regime
    t0 = time.perf_counter()
    final_cache: Dict[Tuple[str, Tuple[str, ...]], Tuple[Any, np.ndarray]] = {}

    def final_fit(selection: Sequence[str], params: Dict[str, Any]) -> Tuple[Any, np.ndarray]:
        cols = canonical(selection)
        key = (json.dumps(params, sort_keys=True), tuple(cols))
        if key not in final_cache:
            model = spec.build(cols, params).fit(X_tr[cols], y_tr)
            n_fits["final"] += 1
            final_cache[key] = (model, np.asarray(model.predict(X_va[cols]), dtype=np.float64))
        return final_cache[key]

    full_model, full_pred = final_fit(features, best_params)
    full_mae = regression_metrics(y_va, full_pred)["mae"]
    if removed:
        def reduced_mae(cols: Sequence[str]) -> float:
            # Restoring every feature gives the full model back, so the complete set is judged with the full model's own
            # parameters; this keeps "the full set always satisfies the tolerance" true after the re-tune.
            params = best_params if len(cols) == len(features) else reduced_params
            return regression_metrics(y_va, final_fit(cols, params)[1])["mae"]

        selected, pending, _ = restore_until_within_tolerance(reduced_mae, selected, removed, full_mae, TOLERANCE_RATIO)
        selected = canonical(selected)
        removed = [f for f in removed if f in pending]
        if not removed:
            reduced_params = best_params
    reduced_model, reduced_pred = final_fit(selected, reduced_params)
    timing["final_fit"] = time.perf_counter() - t0
    timing["total"] = time.perf_counter() - started

    full_metrics = {"train": regression_metrics(y_tr, full_model.predict(X_tr[features])), "val": regression_metrics(y_va, full_pred)}
    reduced_metrics = {"train": regression_metrics(y_tr, reduced_model.predict(X_tr[selected])), "val": regression_metrics(y_va, reduced_pred)}
    baseline_pred = train_mean_baseline(y_tr, m_tr["zone_id"], m_va["zone_id"])
    baseline_val = regression_metrics(y_va, baseline_pred)
    ratio = reduced_metrics["val"]["mae"] / full_metrics["val"]["mae"] if full_metrics["val"]["mae"] > 0 else float("nan")
    by_zone = {}
    if experiment == COMBINED:
        for zone, index in m_va.groupby("zone_id").groups.items():
            by_zone[str(int(zone))] = {
                "val_rows": int(len(index)),
                "reduced_mae": float(np.mean(np.abs(y_va.iloc[index].to_numpy() - reduced_pred[index]))),
                "baseline_mae": float(np.mean(np.abs(y_va.iloc[index].to_numpy() - baseline_pred[index]))),
            }

    metrics = {
        "algorithm": algorithm,
        "experiment": experiment,
        "target": target,
        "target_column": TARGETS[target],
        "selection_metric": "val_mae",
        "random_state": RANDOM_STATE,
        "tolerance_ratio": TOLERANCE_RATIO,
        "artifact": spec.artifact,
        "rows": {
            "train": int(len(X_tr)),
            "search": int(len(X_s)),
            "search_is_subsample": bool(subsampled),
            "val": int(len(X_va)),
            "train_start": split["train_start"],
            "train_end": split["train_end"],
            "val_start": split["val_start"],
            "val_end": split["val_end"],
        },
        "features": {"full": features, "selected": selected, "removed": removed, "n_full": len(features), "n_selected": len(selected)},
        "hyperparameters": {"full": best_params, "reduced": reduced_params},
        "full": full_metrics,
        "reduced": reduced_metrics,
        "val_mae_ratio_reduced_to_full": ratio,
        "baseline": {"type": "per_zone_train_mean", "val": baseline_val},
        "val_by_zone": by_zone,
        "n_fits": n_fits,
        "timing_seconds": {k: round(v, 2) for k, v in timing.items()},
        "test": None,  # filled once by src.models.soil_state.evaluate_test
    }

    folder = target_dir(algorithm, experiment, target, out_root)
    folder.mkdir(parents=True, exist_ok=True)
    save_model(spec, reduced_model, folder)
    write_json(folder / "selected_features.json", {
        "algorithm": algorithm,
        "experiment": experiment,
        "target": target,
        "selected_features": selected,
        "removed_features": removed,
        "full_features": features,
        "tolerance_ratio": TOLERANCE_RATIO,
        "full_val_mae": full_metrics["val"]["mae"],
        "reduced_val_mae": reduced_metrics["val"]["mae"],
        "hyperparameters": reduced_params,
    })
    elimination_log.to_csv(folder / "elimination_log.csv", index=False)
    importances.to_csv(folder / "importances.csv", index=False)
    tuning.to_csv(folder / "tuning_results.csv", index=False)
    pd.DataFrame({
        "ts": m_va["ts"], "zone_id": m_va["zone_id"], "y_true": y_va.to_numpy(),
        "y_pred_full": full_pred, "y_pred_reduced": reduced_pred,
    }).to_csv(folder / "val_predictions.csv", index=False, float_format="%.5f")
    write_json(folder / "metrics.json", metrics)
    if verbose:
        print(f"  -> {len(selected)}/{len(features)} features, val MAE full {full_metrics['val']['mae']:.4f} "
              f"reduced {reduced_metrics['val']['mae']:.4f} (baseline {baseline_val['mae']:.4f}), {timing['total']:.0f} s", flush=True)
    return metrics


def run(
    algorithms: Optional[List[str]] = None,
    experiments: Optional[List[str]] = None,
    targets: Optional[List[str]] = None,
    out_root: Optional[Path] = None,
    force: bool = False,
    svr_max_rows: Optional[int] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train every requested combination; finished combinations are skipped (resume) unless `force`."""
    done, skipped, failed = 0, 0, []
    started = time.perf_counter()
    combos = list(iter_combinations(algorithms, experiments, targets))
    for index, (algorithm, experiment, target) in enumerate(combos, start=1):
        if not force and completed(algorithm, experiment, target, out_root):
            skipped += 1
            continue
        if verbose:
            print(f"[{index}/{len(combos)}] {algorithm} / {experiment} / {target}", flush=True)
        try:
            train_one(algorithm, experiment, target, out_root=out_root, verbose=verbose,
                      max_search_rows=svr_max_rows if algorithm == "svr" else None)
            done += 1
        except Exception as exc:  # keep a multi-hour run alive; failures are listed at the end
            failed.append({"algorithm": algorithm, "experiment": experiment, "target": target, "error": f"{type(exc).__name__}: {exc}"})
            if verbose:
                traceback.print_exc()
    summary = {"trained": done, "skipped": skipped, "failed": failed, "seconds": round(time.perf_counter() - started, 1)}
    if failed:
        write_json(resolve_root(out_root) / "failures.json", {"failed": failed})
    return summary
