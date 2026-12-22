"""Pytest configuration to prevent macOS OpenMP thread contention across torch and xgboost."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import pytest


@pytest.fixture(scope="module")
def soil_state_dir(tmp_path_factory):
    """Soil-state datasets prepared into a temporary directory (nothing is written to the repository)."""
    from src.data import prepare_soil_state_data as prep
    from src.data import soil_state_features as sf

    out = tmp_path_factory.mktemp("soil_state_data")
    patch = pytest.MonkeyPatch()
    for module in (sf, prep):
        patch.setattr(module, "SOIL_STATE_DIR", out)
        patch.setattr(module, "SPLIT_METADATA_PATH", out / "split_metadata.json")
    prep.main()
    yield out
    patch.undo()
