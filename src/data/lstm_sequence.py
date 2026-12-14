"""Temporal sequence preparation for Phase 7 LSTM Regression.

Strict rules:
  - Groups by `zone_id` and sorts chronologically by `ts` so sequences never cross zone boundaries.
  - Verifies actual timestamp intervals inside every lookback window; never assumes consecutive
    CSV rows represent fixed 10-minute intervals.
  - Rejects any sequence containing a step gap > MAX_STEP_GAP_MINUTES (30 min) or non-positive dt,
    or a total window span > (lookback - 1) * MAX_SPAN_PER_STEP_MINUTES (15 min).
  - Never interpolates or fabricates missing observations.
  - Train sequences are built strictly from train.csv; validation sequences strictly from val.csv,
    preserving the 24-hour embargo and preventing any overlap or data leakage.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

MAX_STEP_GAP_MINUTES = 30.0
MAX_SPAN_PER_STEP_MINUTES = 15.0


def build_sequences_from_arrays(
    meta_df: pd.DataFrame,
    X_transformed: np.ndarray,
    y_values: np.ndarray,
    lookback: int,
    max_step_gap_min: float = MAX_STEP_GAP_MINUTES,
    max_span_per_step_min: float = MAX_SPAN_PER_STEP_MINUTES,
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame, Dict[str, Any]]:
    """Build verified temporal sequences from transformed feature matrix and metadata.

    Parameters
    ----------
    meta_df : DataFrame containing at least `ts` (datetime64) and `zone_id` columns,
        row-aligned with `X_transformed` and `y_values`.
    X_transformed : 2D numpy array of shape (n_rows, n_features) already transformed
        using training-only imputer/scaler/encoder.
    y_values : 1D numpy array of shape (n_rows,) containing original-scale targets.
    lookback : Number of historical observations per sequence (e.g., 6, 12, 24).
    """
    if lookback < 2:
        raise ValueError("lookback must be >= 2")
    if len(meta_df) != len(X_transformed) or len(meta_df) != len(y_values):
        raise ValueError("meta_df, X_transformed, and y_values must have identical lengths")

    work = meta_df[["ts", "zone_id"]].copy().reset_index(drop=True)
    work["ts"] = pd.to_datetime(work["ts"])
    work["_row_idx"] = np.arange(len(work))

    max_span_min = (lookback - 1) * max_span_per_step_min
    seq_X: List[np.ndarray] = []
    seq_y: List[float] = []
    seq_meta: List[Dict[str, Any]] = []

    rejected_edge = 0
    rejected_gap = 0

    for zid, grp in work.groupby("zone_id", sort=True):
        grp_sorted = grp.sort_values("ts").reset_index(drop=True)
        ts_series = grp_sorted["ts"]
        dt_min = ts_series.diff().dt.total_seconds() / 60.0
        orig_indices = grp_sorted["_row_idx"].to_numpy()

        for i in range(len(grp_sorted)):
            if i < lookback - 1:
                rejected_edge += 1
                continue

            start = i - lookback + 1
            step_dts = dt_min.iloc[start + 1 : i + 1].to_numpy(dtype=np.float64)
            span_min = float((ts_series.iloc[i] - ts_series.iloc[start]).total_seconds() / 60.0)

            if np.any(np.isnan(step_dts)) or np.any(step_dts <= 0.0) or np.any(step_dts > max_step_gap_min) or span_min > max_span_min:
                rejected_gap += 1
                continue

            win_idx = orig_indices[start : i + 1]
            seq_X.append(X_transformed[win_idx])
            seq_y.append(float(y_values[orig_indices[i]]))
            seq_meta.append({"ts": ts_series.iloc[i], "zone_id": int(zid)})

    n_features = X_transformed.shape[1]
    if seq_X:
        X_seq = np.asarray(seq_X, dtype=np.float32)
        y_seq = np.asarray(seq_y, dtype=np.float64)
        out_meta = pd.DataFrame(seq_meta)
    else:
        X_seq = np.empty((0, lookback, n_features), dtype=np.float32)
        y_seq = np.empty((0,), dtype=np.float64)
        out_meta = pd.DataFrame(columns=["ts", "zone_id"])

    stats = {
        "total_rows": int(len(work)),
        "lookback": int(lookback),
        "approx_window_hours": round((lookback * 10.0) / 60.0, 2),
        "max_step_gap_min": float(max_step_gap_min),
        "max_span_min": float(max_span_min),
        "kept_sequences": int(len(X_seq)),
        "rejected_edge_rows": int(rejected_edge),
        "rejected_gap_sequences": int(rejected_gap),
        "retention_pct": round(100.0 * len(X_seq) / max(1, len(work)), 2),
    }
    return X_seq, y_seq, out_meta, stats
