"""Phase 7: LSTM Deep Learning Regression for 24-hour soil moisture prediction.

Strict rules:
  - Uses PyTorch (torch.nn.LSTM) for real sequence-to-one regression.
  - Runs ONLY the 5 EC-included experiments (zone_1, zone_2, zone_4, zone_5, combined_all_zones).
  - Fits all feature imputers, scalers, encoders, and target scalers ONLY on training data.
  - Builds temporal sequences strictly within each split and within each zone, verifying
    actual timestamp intervals and rejecting sequences with large temporal gaps.
  - Tunes hyperparameters and early stopping strictly on validation MAE (test.csv is NEVER touched).
  - Inverse-transforms predictions back to original soil moisture (%) scale before metric calculation.
  - Produces both original-sample comparison and strict common-sample 7-algorithm comparison.
"""
from __future__ import annotations

import copy
import itertools
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from src.data.lstm_sequence import (
    MAX_SPAN_PER_STEP_MINUTES,
    MAX_STEP_GAP_MINUTES,
    build_sequences_from_arrays,
)
from src.models.linear_regression import (
    DATASETS,
    TARGET_COL,
    get_experiment_feature_cols,
    load_feature_lists,
    load_train_val_data,
)
from src.models.svr import build_svr_preprocessor

ROOT = Path(__file__).resolve().parents[2]
PHASE6_DIR = ROOT / "reports/phase_6"
OUT_DIR = ROOT / "reports/phase_7/lstm"

EC_MODE = "with_ec"
RANDOM_SEED = 42
MAX_EPOCHS = 40
EARLY_STOPPING_PATIENCE = 8


def set_reproducible_seed(seed: int = RANDOM_SEED) -> None:
    """Set Python, NumPy, and PyTorch seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _build_param_candidates(dataset_name: str) -> List[Dict[str, Any]]:
    """Controlled 12-configuration search space covering lookback, units, and learning rate."""
    batch_size = 128 if dataset_name == "combined_all_zones" else 64
    candidates: List[Dict[str, Any]] = []
    for lookback, hidden_size, lr in itertools.product(
        [6, 12, 24],
        [32, 64],
        [0.001, 0.003],
    ):
        candidates.append({
            "lookback": int(lookback),
            "hidden_size": int(hidden_size),
            "num_layers": 1,
            "dropout": 0.2,
            "learning_rate": float(lr),
            "batch_size": batch_size,
            "max_epochs": MAX_EPOCHS,
            "patience": EARLY_STOPPING_PATIENCE,
        })
    return candidates


class LSTMRegressor(nn.Module):
    """PyTorch LSTM sequence-to-one regression model."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 1, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        return self.fc(self.dropout(last_hidden)).squeeze(-1)


def compute_lstm_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, MSE, RMSE, and R2 Score in original target scale."""
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2}


def _train_single_lstm(
    X_tr_seq: np.ndarray,
    y_tr_orig: np.ndarray,
    X_va_seq: np.ndarray,
    y_va_orig: np.ndarray,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Train one LSTM configuration with training-only target scaling and validation early stopping."""
    set_reproducible_seed(RANDOM_SEED)

    target_scaler = StandardScaler()
    y_tr_sc = target_scaler.fit_transform(y_tr_orig.reshape(-1, 1)).ravel().astype(np.float32)
    y_va_sc = target_scaler.transform(y_va_orig.reshape(-1, 1)).ravel().astype(np.float32)

    train_ds = TensorDataset(torch.from_numpy(X_tr_seq), torch.from_numpy(y_tr_sc))
    g = torch.Generator().manual_seed(RANDOM_SEED)
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, generator=g)

    X_va_tensor = torch.from_numpy(X_va_seq)
    y_va_sc_tensor = torch.from_numpy(y_va_sc)

    model = LSTMRegressor(
        input_size=X_tr_seq.shape[2],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        dropout=cfg["dropout"],
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
    criterion = nn.L1Loss()

    best_val_mae = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0
    history: List[Dict[str, Any]] = []

    t_fit_start = time.perf_counter()
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred_b = model(xb)
            loss = criterion(pred_b, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            va_pred_sc = model(X_va_tensor)
            va_loss_sc = float(criterion(va_pred_sc, y_va_sc_tensor).item())
            va_pred_orig = target_scaler.inverse_transform(
                va_pred_sc.numpy().reshape(-1, 1)
            ).ravel().astype(np.float64)
            vm = compute_lstm_metrics(y_va_orig, va_pred_orig)

        history.append({
            "epoch": epoch,
            "train_loss_scaled": round(float(np.mean(train_losses)), 5),
            "val_loss_scaled": round(va_loss_sc, 5),
            "val_mae": round(vm["mae"], 4),
            "val_rmse": round(vm["rmse"], 4),
        })

        if vm["mae"] < best_val_mae - 1e-5:
            best_val_mae = vm["mae"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg["patience"]:
                break

    fit_seconds = time.perf_counter() - t_fit_start
    epochs_completed = len(history)

    model.load_state_dict(best_state)
    model.eval()

    # Evaluate final best-weight predictions
    X_tr_tensor = torch.from_numpy(X_tr_seq)
    with torch.no_grad():
        tr_pred_sc = model(X_tr_tensor).numpy()
        t_pred_start = time.perf_counter()
        va_pred_sc = model(X_va_tensor).numpy()
        predict_seconds = time.perf_counter() - t_pred_start

    tr_pred_orig = target_scaler.inverse_transform(tr_pred_sc.reshape(-1, 1)).ravel().astype(np.float64)
    va_pred_orig = target_scaler.inverse_transform(va_pred_sc.reshape(-1, 1)).ravel().astype(np.float64)

    train_metrics = compute_lstm_metrics(y_tr_orig, tr_pred_orig)
    val_metrics = compute_lstm_metrics(y_va_orig, va_pred_orig)

    return {
        "model": model,
        "target_scaler": target_scaler,
        "history": history,
        "best_epoch": best_epoch,
        "epochs_completed": epochs_completed,
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "val_pred_orig": va_pred_orig,
    }


def tune_and_train_experiment(
    dataset_name: str,
    feature_lists: Dict[str, List[str]],
    save_root: Path = OUT_DIR,
    param_candidates: List[Dict[str, Any]] | None = None,
) -> Dict[str, Any]:
    """Tune LSTM on validation MAE and save all artifacts for one EC-included experiment."""
    candidates = param_candidates or _build_param_candidates(dataset_name)
    exp_name = f"{dataset_name}_{EC_MODE}"
    feature_cols = get_experiment_feature_cols(dataset_name, EC_MODE, feature_lists)
    train_meta, X_train, y_train, val_meta, X_val, y_val = load_train_val_data(dataset_name, feature_cols)

    # Fit feature preprocessing strictly on training data
    preprocessor = build_svr_preprocessor(feature_cols)
    X_train_t = preprocessor.fit_transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    transformed_names = [str(n) for n in preprocessor.get_feature_names_out()]

    y_train_np = y_train.to_numpy(dtype=np.float64)
    y_val_np = y_val.to_numpy(dtype=np.float64)

    # Cache sequence construction per lookback
    seq_cache: Dict[int, Dict[str, Any]] = {}
    for lb in sorted({int(c["lookback"]) for c in candidates}):
        X_tr_seq, y_tr_seq, tr_seq_meta, tr_stats = build_sequences_from_arrays(
            train_meta, X_train_t, y_train_np, lookback=lb
        )
        X_va_seq, y_va_seq, va_seq_meta, va_stats = build_sequences_from_arrays(
            val_meta, X_val_t, y_val_np, lookback=lb
        )
        seq_cache[lb] = {
            "X_tr": X_tr_seq,
            "y_tr": y_tr_seq,
            "tr_meta": tr_seq_meta,
            "tr_stats": tr_stats,
            "X_va": X_va_seq,
            "y_va": y_va_seq,
            "va_meta": va_seq_meta,
            "va_stats": va_stats,
        }

    tuning_rows = []
    best_val_mae = float("inf")
    best_cfg: Dict[str, Any] = {}
    best_run: Dict[str, Any] = {}

    t_tune_start = time.perf_counter()
    for cfg in candidates:
        lb = int(cfg["lookback"])
        sc = seq_cache[lb]
        run = _train_single_lstm(sc["X_tr"], sc["y_tr"], sc["X_va"], sc["y_va"], cfg)
        tm = run["train_metrics"]
        vm = run["val_metrics"]
        tuning_rows.append({
            "lookback": lb,
            "hidden_size": int(cfg["hidden_size"]),
            "num_layers": int(cfg["num_layers"]),
            "dropout": float(cfg["dropout"]),
            "learning_rate": float(cfg["learning_rate"]),
            "batch_size": int(cfg["batch_size"]),
            "best_epoch": int(run["best_epoch"]),
            "epochs_completed": int(run["epochs_completed"]),
            "fit_seconds": round(run["fit_seconds"], 3),
            "predict_seconds": round(run["predict_seconds"], 5),
            "train_sequences": int(sc["tr_stats"]["kept_sequences"]),
            "val_sequences": int(sc["va_stats"]["kept_sequences"]),
            "train_mae": round(tm["mae"], 4),
            "train_mse": round(tm["mse"], 4),
            "train_rmse": round(tm["rmse"], 4),
            "train_r2": round(tm["r2"], 4),
            "val_mae": round(vm["mae"], 4),
            "val_mse": round(vm["mse"], 4),
            "val_rmse": round(vm["rmse"], 4),
            "val_r2": round(vm["r2"], 4),
        })
        if vm["mae"] < best_val_mae:
            best_val_mae = vm["mae"]
            best_cfg = dict(cfg)
            best_run = run

    tuning_total_seconds = time.perf_counter() - t_tune_start

    best_lb = int(best_cfg["lookback"])
    best_sc = seq_cache[best_lb]
    va_seq_meta = best_sc["va_meta"]
    y_va_seq = best_sc["y_va"]
    y_va_pred = best_run["val_pred_orig"]

    val_pred_df = pd.DataFrame({
        "ts": va_seq_meta["ts"].values,
        "zone_id": va_seq_meta["zone_id"].values,
        "y_true": y_va_seq,
        "y_pred": y_va_pred,
        "residual": y_va_seq - y_va_pred,
    })

    exp_dir = save_root / "experiments" / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)

    val_pred_df.to_csv(exp_dir / "val_predictions.csv", index=False)
    pd.DataFrame(tuning_rows).sort_values("val_mae").to_csv(exp_dir / "tuning_results.csv", index=False)
    pd.DataFrame(best_run["history"]).to_csv(exp_dir / "training_history.csv", index=False)

    joblib.dump(
        {"feature_preprocessor": preprocessor, "target_scaler": best_run["target_scaler"]},
        exp_dir / "preprocessor.joblib",
    )
    torch.save(
        {
            "state_dict": best_run["model"].state_dict(),
            "input_size": int(best_sc["X_tr"].shape[2]),
            "hidden_size": int(best_cfg["hidden_size"]),
            "num_layers": int(best_cfg["num_layers"]),
            "dropout": float(best_cfg["dropout"]),
            "lookback": best_lb,
        },
        exp_dir / "model.pt",
    )

    with open(exp_dir / "feature_names.json", "w") as f:
        json.dump(
            {"input_features": feature_cols, "transformed_features": transformed_names},
            f,
            indent=2,
        )

    seq_summary = {
        "experiment": exp_name,
        "selected_lookback": best_lb,
        "max_step_gap_min": MAX_STEP_GAP_MINUTES,
        "max_span_per_step_min": MAX_SPAN_PER_STEP_MINUTES,
        "by_lookback": {
            str(lb): {"train": seq_cache[lb]["tr_stats"], "val": seq_cache[lb]["va_stats"]}
            for lb in sorted(seq_cache.keys())
        },
    }
    with open(exp_dir / "sequence_summary.json", "w") as f:
        json.dump(seq_summary, f, indent=2)

    best_config = {
        "experiment": exp_name,
        "dataset": dataset_name,
        "ec_mode": EC_MODE,
        "target": TARGET_COL,
        "model_class": "src.models.lstm.LSTMRegressor (PyTorch)",
        "random_seed": RANDOM_SEED,
        "selection_metric": "val_mae",
        "best_hyperparameters": best_cfg,
        "best_epoch": int(best_run["best_epoch"]),
        "epochs_completed": int(best_run["epochs_completed"]),
        "best_fit_seconds": round(best_run["fit_seconds"], 3),
        "best_predict_seconds": round(best_run["predict_seconds"], 5),
        "tuning_total_seconds": round(tuning_total_seconds, 3),
    }
    with open(exp_dir / "best_hyperparameters.json", "w") as f:
        json.dump(best_config, f, indent=2)

    tm = best_run["train_metrics"]
    vm = best_run["val_metrics"]
    tr_st = best_sc["tr_stats"]
    va_st = best_sc["va_stats"]

    metrics_record = {
        "experiment": exp_name,
        "dataset": dataset_name,
        "ec_mode": EC_MODE,
        "target": TARGET_COL,
        "train_rows_raw": int(tr_st["total_rows"]),
        "val_rows_raw": int(va_st["total_rows"]),
        "train_sequences": int(tr_st["kept_sequences"]),
        "val_sequences": int(va_st["kept_sequences"]),
        "train_rejected_gaps": int(tr_st["rejected_gap_sequences"]),
        "val_rejected_gaps": int(va_st["rejected_gap_sequences"]),
        "n_input_features": int(len(feature_cols)),
        "n_transformed_features": int(len(transformed_names)),
        "best_lookback": best_lb,
        "best_hidden_size": int(best_cfg["hidden_size"]),
        "best_learning_rate": float(best_cfg["learning_rate"]),
        "best_dropout": float(best_cfg["dropout"]),
        "best_batch_size": int(best_cfg["batch_size"]),
        "best_epoch": int(best_run["best_epoch"]),
        "epochs_completed": int(best_run["epochs_completed"]),
        "best_fit_seconds": round(best_run["fit_seconds"], 3),
        "best_predict_seconds": round(best_run["predict_seconds"], 5),
        "tuning_total_seconds": round(tuning_total_seconds, 3),
        "train_mae": round(tm["mae"], 4),
        "train_mse": round(tm["mse"], 4),
        "train_rmse": round(tm["rmse"], 4),
        "train_r2": round(tm["r2"], 4),
        "val_mae": round(vm["mae"], 4),
        "val_mse": round(vm["mse"], 4),
        "val_rmse": round(vm["rmse"], 4),
        "val_r2": round(vm["r2"], 4),
    }
    with open(exp_dir / "metrics.json", "w") as f:
        json.dump(metrics_record, f, indent=2)

    return metrics_record


def build_seven_models_comparisons(lstm_summary: pd.DataFrame, save_root: Path = OUT_DIR) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Create both (A) original-sample comparison and (B) strict common-sample 7-algorithm comparison."""
    six_comp = pd.read_csv(PHASE6_DIR / "catboost/six_models_comparison.csv")
    orig_df = six_comp.merge(
        lstm_summary[[
            "experiment", "val_rows_raw", "val_sequences", "val_rejected_gaps",
            "best_lookback", "best_hidden_size", "best_learning_rate",
            "val_mae", "val_mse", "val_rmse", "val_r2",
        ]].rename(
            columns={
                "val_sequences": "val_rows_lstm",
                "val_mae": "val_mae_lstm",
                "val_mse": "val_mse_lstm",
                "val_rmse": "val_rmse_lstm",
                "val_r2": "val_r2_lstm",
            }
        ),
        on="experiment",
    )
    orig_df.to_csv(save_root / "seven_models_comparison.csv", index=False)

    # Common-sample comparison: intersect (ts, zone_id) across all 7 models' val_predictions.csv
    algos = [
        ("lr", "linear_regression"),
        ("dt", "decision_tree"),
        ("rf", "random_forest"),
        ("svr", "svr"),
        ("xgb", "xgboost"),
        ("cb", "catboost"),
    ]
    common_rows = []
    for _, lrow in lstm_summary.iterrows():
        exp = str(lrow["experiment"])
        ds = str(lrow["dataset"])
        lstm_pred = pd.read_csv(save_root / "experiments" / exp / "val_predictions.csv")
        lstm_pred["ts_str"] = pd.to_datetime(lstm_pred["ts"]).astype(str)
        common_keys = lstm_pred[["ts_str", "zone_id", "y_true"]].copy()

        loaded = {"lstm": lstm_pred}
        for k, folder in algos:
            dfp = pd.read_csv(PHASE6_DIR / folder / "experiments" / exp / "val_predictions.csv")
            dfp["ts_str"] = pd.to_datetime(dfp["ts"]).astype(str)
            loaded[k] = dfp
            common_keys = common_keys.merge(dfp[["ts_str", "zone_id"]], on=["ts_str", "zone_id"], how="inner")

        common_keys = common_keys.drop_duplicates(subset=["ts_str", "zone_id"]).sort_values(["zone_id", "ts_str"]).reset_index(drop=True)
        n_orig = int(lrow["val_rows_raw"])
        n_common = int(len(common_keys))

        rec: Dict[str, Any] = {
            "experiment": exp,
            "dataset": ds,
            "ec_mode": EC_MODE,
            "original_val_rows": n_orig,
            "common_val_rows": n_common,
            "excluded_val_rows": n_orig - n_common,
        }
        for k in ["lr", "dt", "rf", "svr", "xgb", "cb", "lstm"]:
            merged_k = common_keys[["ts_str", "zone_id"]].merge(
                loaded[k][["ts_str", "zone_id", "y_true", "y_pred"]],
                on=["ts_str", "zone_id"],
                how="inner",
            )
            if len(merged_k) != n_common:
                raise ValueError(f"Common sample alignment mismatch for {k} in {exp}")
            if not np.allclose(merged_k["y_true"].to_numpy(), common_keys["y_true"].to_numpy(), atol=1e-8):
                raise ValueError(f"Target mismatch for {k} in {exp}")
            m = compute_lstm_metrics(merged_k["y_true"].to_numpy(), merged_k["y_pred"].to_numpy())
            rec[f"val_mae_{k}"] = round(m["mae"], 4)
            rec[f"val_mse_{k}"] = round(m["mse"], 4)
            rec[f"val_rmse_{k}"] = round(m["rmse"], 4)
            rec[f"val_r2_{k}"] = round(m["r2"], 4)
        common_rows.append(rec)

    common_df = pd.DataFrame(common_rows)
    common_df.to_csv(save_root / "seven_models_common_samples_comparison.csv", index=False)
    return orig_df, common_df


def run_all_experiments(save_root: Path = OUT_DIR) -> pd.DataFrame:
    """Run all 5 EC-included LSTM experiments and save 7-model comparisons."""
    save_root.mkdir(parents=True, exist_ok=True)
    feature_lists = load_feature_lists()
    records = []
    for ds in DATASETS:
        print(f"Running {ds}_{EC_MODE}...", flush=True)
        rec = tune_and_train_experiment(ds, feature_lists, save_root=save_root)
        print(
            f"  Done {ds}_{EC_MODE}: lb={rec['best_lookback']} h={rec['best_hidden_size']} "
            f"lr={rec['best_learning_rate']} ep={rec['best_epoch']}/{rec['epochs_completed']} | "
            f"val_mae={rec['val_mae']:.4f}, val_rmse={rec['val_rmse']:.4f}, val_r2={rec['val_r2']:.4f} "
            f"(tune={rec['tuning_total_seconds']:.1f}s)",
            flush=True,
        )
        records.append(rec)
    summary = pd.DataFrame(records)
    summary.to_csv(save_root / "metrics_summary.csv", index=False)
    build_seven_models_comparisons(summary, save_root=save_root)
    return summary


if __name__ == "__main__":
    df_sum = run_all_experiments()
    print(df_sum.to_string(index=False))
