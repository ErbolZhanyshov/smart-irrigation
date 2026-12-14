"""Pytest configuration to prevent macOS OpenMP thread contention across torch and xgboost."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
