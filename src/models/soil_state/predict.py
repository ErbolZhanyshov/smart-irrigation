"""Load saved soil-state models and predict (used by the web service; src never imports app)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.data.soil_state_features import TARGETS
from src.models.soil_state import common
from src.models.soil_state.algorithms import get_spec, load_model, model_feature_names

_CACHE: Dict[tuple, "LoadedModel"] = {}


@dataclass
class LoadedModel:
    algorithm: str
    experiment: str
    target: str
    features: List[str]
    model: Any

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        missing = [f for f in self.features if f not in frame.columns]
        if missing:
            raise ValueError(f"Missing input features for {self.algorithm}/{self.experiment}/{self.target}: {missing}")
        return np.asarray(self.model.predict(frame[self.features]), dtype=np.float64)


def model_folder(algorithm: str, experiment: str, target: str, out_root: Optional[Path] = None) -> Path:
    common.validate_names(algorithm, experiment, target)
    return common.target_dir(algorithm, experiment, target, out_root)


def model_exists(algorithm: str, experiment: str, target: str, out_root: Optional[Path] = None) -> bool:
    folder = model_folder(algorithm, experiment, target, out_root)
    return (folder / "selected_features.json").exists() and (folder / get_spec(algorithm).artifact).exists()


def load(algorithm: str, experiment: str, target: str, out_root: Optional[Path] = None) -> LoadedModel:
    """Reduced model of one (algorithm, experiment, target); raises FileNotFoundError if it was not trained or restored."""
    folder = model_folder(algorithm, experiment, target, out_root)
    spec = get_spec(algorithm)
    artifact = folder / spec.artifact
    if not (folder / "selected_features.json").exists():
        raise FileNotFoundError(folder / "selected_features.json")
    if not artifact.exists():
        raise FileNotFoundError(artifact)
    key = (str(folder), artifact.stat().st_mtime_ns)
    if key not in _CACHE:
        features = common.read_json(folder / "selected_features.json")["selected_features"]
        model = load_model(spec, folder, features)
        if model_feature_names(model) != features:
            raise ValueError(f"{artifact} expects {model_feature_names(model)} but selected_features.json lists {features}")
        _CACHE[key] = LoadedModel(algorithm, experiment, target, features, model)
    return _CACHE[key]


def selected_features(algorithm: str, experiment: str, out_root: Optional[Path] = None) -> Dict[str, List[str]]:
    """Selected input features of every target of one (algorithm, experiment) that has been trained."""
    out: Dict[str, List[str]] = {}
    for target in TARGETS:
        path = model_folder(algorithm, experiment, target, out_root) / "selected_features.json"
        if path.exists():
            out[target] = common.read_json(path)["selected_features"]
    return out


def required_inputs(algorithm: str, experiment: str, out_root: Optional[Path] = None) -> List[str]:
    """Union of the features any target of this model needs (what the simulator has to ask for), in a stable order."""
    from src.data.soil_state_features import feature_columns_for

    needed = {f for features in selected_features(algorithm, experiment, out_root).values() for f in features}
    return [f for f in feature_columns_for(experiment) if f in needed]


def predict_targets(
    algorithm: str, experiment: str, frame: pd.DataFrame, out_root: Optional[Path] = None, targets: Optional[List[str]] = None
) -> Dict[str, np.ndarray]:
    """Estimates of every requested (default: every trained) target for the rows of `frame`."""
    predictions: Dict[str, np.ndarray] = {}
    for target in targets or list(TARGETS):
        if model_exists(algorithm, experiment, target, out_root):
            predictions[target] = load(algorithm, experiment, target, out_root).predict(frame)
    return predictions


def clear_cache() -> None:
    _CACHE.clear()
