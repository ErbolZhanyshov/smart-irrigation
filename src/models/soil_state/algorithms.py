"""Algorithm registry of the soil-state models: estimator builders, hyperparameter grids and model I/O.

The builders and search grids of the 24-hour trainers are reused (same preprocessing, same grids); only
the SVR grid is expressed in units of the target's standard deviation because the five targets have very
different scales (pH ~0.5, EC ~100, moisture ~25).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.preprocessing import StandardScaler

from src.models.soil_state.common import ALGORITHM_KEYS, ALGORITHM_LABELS, RANDOM_STATE

SVR_MAX_SEARCH_ROWS = 8000  # SVR is O(n^2..n^3): tuning and elimination refits use a stride subsample, final fits use every row

SVR_CANDIDATES: List[Dict[str, Any]] = [
    {"kernel": "linear", "C": 1.0, "epsilon": 0.05},
    {"kernel": "linear", "C": 1.0, "epsilon": 0.2},
    {"kernel": "rbf", "C": 1.0, "epsilon": 0.05, "gamma": "scale"},
    {"kernel": "rbf", "C": 1.0, "epsilon": 0.2, "gamma": "scale"},
    {"kernel": "rbf", "C": 10.0, "epsilon": 0.05, "gamma": "scale"},
    {"kernel": "rbf", "C": 10.0, "epsilon": 0.2, "gamma": "scale"},
    {"kernel": "rbf", "C": 50.0, "epsilon": 0.05, "gamma": "scale"},
    {"kernel": "rbf", "C": 50.0, "epsilon": 0.2, "gamma": "scale"},
    {"kernel": "rbf", "C": 10.0, "epsilon": 0.05, "gamma": 0.01},
    {"kernel": "rbf", "C": 50.0, "epsilon": 0.05, "gamma": 0.01},
    {"kernel": "rbf", "C": 10.0, "epsilon": 0.05, "gamma": 0.05},
    {"kernel": "rbf", "C": 100.0, "epsilon": 0.1, "gamma": 0.01},
]


class CatBoostSoilRegressor(BaseEstimator, RegressorMixin):
    """scikit-learn style wrapper: zone_id becomes a categorical feature, numeric NaNs stay native (nan_mode='Min')."""

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        self.params = params

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X.copy()
        if "zone_id" in frame.columns:
            frame["zone_id"] = frame["zone_id"].fillna(-1).astype(int).astype(str)
        return frame

    def fit(self, X: pd.DataFrame, y: Any) -> "CatBoostSoilRegressor":
        from catboost import CatBoostRegressor

        frame = self._prepare(X)
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        self.model_ = CatBoostRegressor(
            **(self.params or {}),
            random_seed=RANDOM_STATE,
            nan_mode="Min",
            verbose=0,
            allow_writing_files=False,
            thread_count=-1,
        )
        self.model_.fit(frame, np.asarray(y, dtype=np.float64), cat_features=["zone_id"] if "zone_id" in frame.columns else [])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.model_.predict(self._prepare(X[list(self.feature_names_in_)])), dtype=np.float64)

    def save(self, path: Path) -> None:
        self.model_.save_model(str(path))

    @classmethod
    def load(cls, path: Path, feature_names: List[str]) -> "CatBoostSoilRegressor":
        from catboost import CatBoostRegressor

        estimator = cls()
        estimator.model_ = CatBoostRegressor()
        estimator.model_.load_model(str(path))
        estimator.feature_names_in_ = np.asarray(list(feature_names), dtype=object)
        return estimator


# ------------------------------------------------------------------ candidate grids


def _linear_candidates() -> List[Dict[str, Any]]:
    return [{}]


def _decision_tree_candidates() -> List[Dict[str, Any]]:
    from src.models.decision_tree import PARAM_GRID

    keys = list(PARAM_GRID)
    return [dict(zip(keys, values)) for values in itertools.product(*(PARAM_GRID[k] for k in keys))]


def _random_forest_candidates() -> List[Dict[str, Any]]:
    from src.models.random_forest import PARAM_GRID

    keys = list(PARAM_GRID)
    return [dict(zip(keys, values)) for values in itertools.product(*(PARAM_GRID[k] for k in keys))]


def _svr_candidates() -> List[Dict[str, Any]]:
    return [dict(c) for c in SVR_CANDIDATES]


def _xgboost_candidates() -> List[Dict[str, Any]]:
    from src.models.xgboost import PARAM_CANDIDATES

    return [dict(c) for c in PARAM_CANDIDATES]


def _catboost_candidates() -> List[Dict[str, Any]]:
    from src.models.catboost import PARAM_CANDIDATES

    return [dict(c) for c in PARAM_CANDIDATES]


# ------------------------------------------------------------------ estimator builders (unfitted, DataFrame in)


def _build_linear(features: List[str], params: Dict[str, Any]):
    from src.models.linear_regression import build_linear_regression_pipeline

    return build_linear_regression_pipeline(features)


def _build_decision_tree(features: List[str], params: Dict[str, Any]):
    from src.models.decision_tree import build_decision_tree_pipeline

    return build_decision_tree_pipeline(features, **params)


def _build_random_forest(features: List[str], params: Dict[str, Any]):
    from src.models.random_forest import build_random_forest_pipeline

    return build_random_forest_pipeline(features, **params)


def _build_svr(features: List[str], params: Dict[str, Any]):
    from src.models.svr import build_svr_pipeline

    return TransformedTargetRegressor(regressor=build_svr_pipeline(features, **params), transformer=StandardScaler())


def _build_xgboost(features: List[str], params: Dict[str, Any]):
    from src.models.xgboost import build_xgb_pipeline

    return build_xgb_pipeline(features, **params)


def _build_catboost(features: List[str], params: Dict[str, Any]):
    return CatBoostSoilRegressor(params)


@dataclass(frozen=True)
class AlgorithmSpec:
    key: str
    label: str
    artifact: str  # model.joblib (git-ignored, rebuilt by `restore`) or model.cbm (CatBoost native format)
    candidates: Callable[[], List[Dict[str, Any]]]
    build: Callable[[List[str], Dict[str, Any]], Any]
    max_search_rows: Optional[int] = None
    parallel_candidates: bool = False  # SVR is single-threaded, so independent candidates run in parallel processes


REGISTRY: Dict[str, AlgorithmSpec] = {
    "linear_regression": AlgorithmSpec("linear_regression", ALGORITHM_LABELS["linear_regression"], "model.joblib", _linear_candidates, _build_linear),
    "decision_tree": AlgorithmSpec("decision_tree", ALGORITHM_LABELS["decision_tree"], "model.joblib", _decision_tree_candidates, _build_decision_tree),
    "random_forest": AlgorithmSpec("random_forest", ALGORITHM_LABELS["random_forest"], "model.joblib", _random_forest_candidates, _build_random_forest),
    "svr": AlgorithmSpec(
        "svr", ALGORITHM_LABELS["svr"], "model.joblib", _svr_candidates, _build_svr,
        max_search_rows=SVR_MAX_SEARCH_ROWS, parallel_candidates=True,
    ),
    "xgboost": AlgorithmSpec("xgboost", ALGORITHM_LABELS["xgboost"], "model.joblib", _xgboost_candidates, _build_xgboost),
    "catboost": AlgorithmSpec("catboost", ALGORITHM_LABELS["catboost"], "model.cbm", _catboost_candidates, _build_catboost),
}
assert list(REGISTRY) == ALGORITHM_KEYS


def get_spec(algorithm: str) -> AlgorithmSpec:
    try:
        return REGISTRY[algorithm]
    except KeyError as exc:
        raise ValueError(f"Unknown algorithm '{algorithm}'. Choose from {ALGORITHM_KEYS}.") from exc


# ------------------------------------------------------------------ model I/O


def save_model(spec: AlgorithmSpec, model: Any, folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / spec.artifact
    if spec.artifact.endswith(".cbm"):
        model.save(path)
    else:
        joblib.dump(model, path)
    return path


def load_model(spec: AlgorithmSpec, folder: Path, features: List[str]) -> Any:
    path = folder / spec.artifact
    if not path.exists():
        raise FileNotFoundError(path)
    if spec.artifact.endswith(".cbm"):
        return CatBoostSoilRegressor.load(path, features)
    return joblib.load(path)


def model_feature_names(model: Any) -> List[str]:
    """Names of the input columns the fitted model expects (pipelines, target-transformed pipelines, CatBoost wrapper)."""
    inner = getattr(model, "regressor_", model)
    names = getattr(inner, "feature_names_in_", None)
    if names is None:
        names = getattr(model, "feature_names_in_", None)
    if names is None:
        raise ValueError("The model does not expose feature_names_in_.")
    return [str(n) for n in names]
