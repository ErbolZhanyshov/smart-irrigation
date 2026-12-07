# Smart Irrigation System

Clean restart: data preparation is done; **no machine learning has been implemented yet**.

## Layout
- `data/raw/` – original zone CSVs (1, 2, 4, 5), never modified. Zone 3 was excluded (kept in `data/archive/excluded_zone_3/`).
- `data/processed/` – `zone_X_cleaned.csv` (inputs, all valid rows; zones keep natural sizes: 9,531 / 11,929 / 12,676 / 11,814) and `zone_X_targets.csv` (future targets, 1:1 with the cleaned rows via `ts`).
- `src/preprocessing/build_processed_datasets.py` – reproducible cleaning, quality flags, timestamp-based target calculation (no downsampling).
- `src/{data,clustering,classification,regression}/`, `notebooks/`, `models/`, `app/` – empty, ready for new work.
- `reports/` – `project_reset_report.md`, per-zone cleaning logs, `processing_summary.json`.

## Rules for modelling
- X = columns of `zone_X_cleaned.csv` only (past/current information). y = columns from `zone_X_targets.csv`.
- 24 h targets use real timestamps (tolerance ±10 min, `target_ts_24h` gives the matched time); NaN means no valid future observation.
- Never use `legacy_*` columns as features; do not train on `irrigation_min_next_24h_UNVERIFIED` until verified.
- Split chronologically (train earlier, test later) with a >= 24 h buffer; never shuffle.

Rebuild: `python src/preprocessing/build_processed_datasets.py`; test: `pytest tests`.
