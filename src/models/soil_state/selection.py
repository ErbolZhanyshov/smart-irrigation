"""Feature selection of the soil-state models: permutation importance and backward elimination.

Both steps use the VALIDATION split only. Selection works on the original input features (no PCA or other
projections), and any feature, including the four current inputs and zone_id, may be dropped.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from src.models.soil_state.common import IMPORTANCE_REPEATS, RANDOM_STATE, TOLERANCE_RATIO


def permutation_importance(
    model: Any,
    X_val: pd.DataFrame,
    y_val: Any,
    n_repeats: int = IMPORTANCE_REPEATS,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    """Increase of the validation MAE when one feature column is shuffled (mean and std over the repeats).

    A feature the fitted model ignores has an importance of about 0 (or slightly negative by chance)."""
    y = np.asarray(y_val, dtype=np.float64)
    rng = np.random.default_rng(random_state)
    baseline = float(np.mean(np.abs(y - np.asarray(model.predict(X_val), dtype=np.float64))))
    work = X_val.copy()
    rows = []
    for column in X_val.columns:
        original = work[column].to_numpy().copy()
        deltas = []
        for _ in range(n_repeats):
            work[column] = rng.permutation(original)
            predictions = np.asarray(model.predict(work), dtype=np.float64)
            deltas.append(float(np.mean(np.abs(y - predictions))) - baseline)
        work[column] = original
        rows.append({"feature": column, "importance_mean": float(np.mean(deltas)), "importance_std": float(np.std(deltas))})
    table = pd.DataFrame(rows).sort_values(["importance_mean", "feature"], ascending=[False, True]).reset_index(drop=True)
    table.insert(0, "rank", np.arange(1, len(table) + 1))
    table["baseline_val_mae"] = baseline
    return table


def backward_elimination(
    evaluate: Callable[[List[str]], float],
    ranked_features: Sequence[str],
    full_mae: float,
    tolerance: float = TOLERANCE_RATIO,
) -> Tuple[List[str], List[str], pd.DataFrame]:
    """Remove features from the least to the most important one while the validation MAE stays within tolerance.

    `ranked_features` is ordered from the most to the least important feature (computed once, on the tuned full
    model). Each step refits through `evaluate(features) -> validation MAE` with the tuned hyperparameters, keeps
    the removal if `mae <= tolerance * full_mae`, and stops at the FIRST removal that breaks the limit. At least one
    feature always remains. Returns (selected features in the original rank order, removed features in removal
    order, log table)."""
    selected = list(ranked_features)
    removed: List[str] = []
    limit = tolerance * full_mae
    rows = []
    for step, feature in enumerate(reversed(list(ranked_features)), start=1):
        if len(selected) <= 1:
            break
        candidate = [f for f in selected if f != feature]
        mae = float(evaluate(candidate))
        accepted = bool(mae <= limit)
        rows.append({
            "step": step,
            "removed_feature": feature,
            "n_features_after": len(candidate),
            "val_mae": mae,
            "ratio_to_full": mae / full_mae if full_mae > 0 else np.nan,
            "limit_mae": limit,
            "accepted": accepted,
        })
        if not accepted:
            break
        selected = candidate
        removed.append(feature)
    log = pd.DataFrame(rows, columns=["step", "removed_feature", "n_features_after", "val_mae", "ratio_to_full", "limit_mae", "accepted"])
    return selected, removed, log


def restore_until_within_tolerance(
    evaluate: Callable[[List[str]], float],
    selected: Sequence[str],
    removed: Sequence[str],
    full_mae: float,
    tolerance: float = TOLERANCE_RATIO,
) -> Tuple[List[str], List[str], Dict[str, float]]:
    """Guarantee the final claim `reduced MAE <= tolerance * full MAE` for the regime used to fit the final models.

    If the final (all-rows) fit of the selected set is outside the limit, the most recently removed feature is added
    back, one at a time, until the limit holds. `evaluate` must score the COMPLETE feature set with the full model's
    own parameters, so that the full set satisfies the limit by definition and the loop always ends within it."""
    kept = list(selected)
    pending = list(removed)
    mae = float(evaluate(kept))
    while mae > tolerance * full_mae and pending:
        kept.append(pending.pop())
        mae = float(evaluate(kept))
    return kept, pending, {"val_mae": mae}
