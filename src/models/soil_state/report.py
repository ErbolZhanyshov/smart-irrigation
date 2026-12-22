"""Comparison table and Turkish report of the soil-state models, generated from the saved metrics only.

    python -m src.models.soil_state.report            # rewrites comparison.csv and reports/phase_8_soil_state_report.md
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.data.soil_state_features import TARGET_LABELS, TARGETS
from src.models.soil_state import common

COMPARISON_COLUMNS = [
    "algorithm", "algorithm_label", "experiment", "target", "target_label", "train_rows", "val_rows", "search_is_subsample",
    "n_features_full", "n_features_selected", "selected_features", "removed_features",
    "full_val_mae", "reduced_val_mae", "mae_ratio", "reduced_val_rmse", "reduced_val_r2", "reduced_train_mae",
    "baseline_val_mae", "improvement_vs_baseline_pct",
    "test_mae", "test_rmse", "test_r2", "baseline_test_mae", "test_improvement_pct", "test_rows", "total_seconds",
]


def _row(metrics: Dict[str, Any]) -> Dict[str, Any]:
    features, reduced, full = metrics["features"], metrics["reduced"], metrics["full"]
    baseline = metrics["baseline"]["val"]["mae"]
    test = metrics.get("test") or {}
    reduced_mae = reduced["val"]["mae"]
    row = {
        "algorithm": metrics["algorithm"],
        "algorithm_label": common.ALGORITHM_LABELS[metrics["algorithm"]],
        "experiment": metrics["experiment"],
        "target": metrics["target"],
        "target_label": TARGET_LABELS[metrics["target"]],
        "train_rows": metrics["rows"]["train"],
        "val_rows": metrics["rows"]["val"],
        "search_is_subsample": metrics["rows"]["search_is_subsample"],
        "n_features_full": features["n_full"],
        "n_features_selected": features["n_selected"],
        "selected_features": ";".join(features["selected"]),
        "removed_features": ";".join(features["removed"]),
        "full_val_mae": full["val"]["mae"],
        "reduced_val_mae": reduced_mae,
        "mae_ratio": metrics["val_mae_ratio_reduced_to_full"],
        "reduced_val_rmse": reduced["val"]["rmse"],
        "reduced_val_r2": reduced["val"]["r2"],
        "reduced_train_mae": reduced["train"]["mae"],
        "baseline_val_mae": baseline,
        "improvement_vs_baseline_pct": 100.0 * (baseline - reduced_mae) / baseline if baseline > 0 else np.nan,
        "test_mae": test.get("mae", np.nan),
        "test_rmse": test.get("rmse", np.nan),
        "test_r2": test.get("r2", np.nan),
        "baseline_test_mae": test.get("baseline_mae", np.nan),
        "test_improvement_pct": (
            100.0 * (test["baseline_mae"] - test["mae"]) / test["baseline_mae"] if test and test.get("baseline_mae", 0) > 0 else np.nan
        ),
        "test_rows": test.get("rows", np.nan),
        "total_seconds": metrics["timing_seconds"]["total"],
    }
    return row


def load_all_metrics(out_root: Optional[Path] = None) -> List[Dict[str, Any]]:
    metrics = []
    for algorithm, experiment, target in common.iter_combinations():
        path = common.target_dir(algorithm, experiment, target, out_root) / "metrics.json"
        if path.exists():
            metrics.append(common.read_json(path))
    return metrics


def build_comparison(out_root: Optional[Path] = None, write: bool = True) -> pd.DataFrame:
    """One row per trained (algorithm, experiment, target); written to <out_root>/comparison.csv."""
    rows = [_row(m) for m in load_all_metrics(out_root)]
    table = pd.DataFrame(rows, columns=COMPARISON_COLUMNS)
    if write and len(table):
        path = common.resolve_root(out_root) / "comparison.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False, float_format="%.6f")
    return table


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return "–"
    return f"{float(value):.{digits}f}"


def _table(headers: List[str], rows: List[List[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def write_report(comparison: pd.DataFrame, path: Path) -> None:
    if comparison.empty:
        raise ValueError("No trained models found; run `python -m src.models.soil_state.train` first.")
    n_total = len(common.ALGORITHM_KEYS) * len(common.EXPERIMENTS) * len(TARGETS)
    n_tested = int(comparison["test_mae"].notna().sum())
    lines: List[str] = ["# Aşama 8 — Anlık Toprak Durumu Tahmini: Model Raporu\n"]
    lines.append(
        "Bu rapor `python -m src.models.soil_state.report` ile kayıtlı metriklerden üretilir; elle düzenlenmez. "
        f"Eğitilmiş kombinasyon: **{len(comparison)} / {n_total}**; test kümesiyle değerlendirilmiş: **{n_tested}**.\n"
    )
    lines.append("## 1. Amaç ve yöntem\n")
    lines.append(
        "Model **gelecek tahmin etmez**: aynı andaki toprak nemi, 0-7 cm ve 7-18 cm toprak sıcaklığı, EC ve pH değerlerini "
        "hava sıcaklığı, bağıl nem, yağış, sulama süresi ve bunların yakın geçmişinden (yalnızca bu dört değişkenden türetilen "
        "özellikler) kestirir. Toprak sensörü değeri ve takvim özelliği girdi değildir; `zone_id` yalnızca birleşik deneyde vardır.\n"
    )
    lines.append(
        "- **Bölme:** her hedef kendi geçerli satırlarında kronolojik %70 / %15 / %15 (aralarında 24 saat ambargo).\n"
        "- **Ayar:** her algoritma doğrulama MAE'sine göre ayarlanır (`random_state=42`).\n"
        "- **Özellik seçimi:** doğrulama kümesinde permütasyon önemi → en az önemli özellikten başlayarak geriye doğru eleme; "
        f"eleme, doğrulama MAE ≤ {common.TOLERANCE_RATIO:.2f} × tam küme MAE olduğu sürece sürer ve bu sınırı bozan ilk elemede durur. "
        "Seçilen küme kısa bir yeniden ayardan sonra tüm eğitim satırlarıyla yeniden eğitilir. Orijinal özellikler seçilir (PCA yok).\n"
        "- **Test:** yalnızca son indirgenmiş model, tek sefer (`evaluate_test`).\n"
        "- **Taban:** bölge başına eğitim ortalaması.\n"
    )
    if bool(comparison["search_is_subsample"].any()):
        lines.append("- **SVR:** arama ve eleme adımları eğitim satırlarının düzenli aralıklı alt örneğiyle yapılır; son model tüm satırlarla eğitilir.\n")

    lines.append("## 2. Hedef ve deney başına en iyi algoritma\n")
    lines.append("En iyi algoritma yalnızca **doğrulama MAE**'sine göre seçilir; test sütunları seçimde kullanılmaz.\n")
    rows = []
    for target in TARGETS:
        for experiment in common.EXPERIMENTS:
            sub = comparison[(comparison["target"] == target) & (comparison["experiment"] == experiment)]
            if sub.empty:
                continue
            best = sub.sort_values("reduced_val_mae").iloc[0]
            rows.append([
                TARGET_LABELS[target], experiment, best["algorithm_label"], f"{int(best['n_features_selected'])}/{int(best['n_features_full'])}",
                _fmt(best["reduced_val_mae"]), _fmt(best["full_val_mae"]), _fmt(best["baseline_val_mae"]),
                _fmt(best["improvement_vs_baseline_pct"], 1), _fmt(best["test_mae"]), _fmt(best["baseline_test_mae"]),
            ])
    lines.append(_table(
        ["Hedef", "Deney", "En iyi algoritma", "Özellik", "Doğr. MAE (indirgenmiş)", "Doğr. MAE (tam)", "Taban MAE", "Tabana göre %", "Test MAE", "Test taban MAE"], rows
    ))

    lines.append("\n\n## 3. Seçilen özellikler\n")
    rows = []
    for target in TARGETS:
        sub = comparison[comparison["target"] == target]
        if sub.empty:
            continue
        counts: Dict[str, int] = {}
        for text in sub["selected_features"]:
            for feature in str(text).split(";"):
                counts[feature] = counts.get(feature, 0) + 1
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
        rows.append([
            TARGET_LABELS[target], _fmt(sub["n_features_selected"].mean(), 1), _fmt(sub["n_features_full"].mean(), 1),
            ", ".join(f"{name} ({n}/{len(sub)})" for name, n in top),
        ])
    lines.append(_table(["Hedef", "Ort. seçilen özellik", "Ort. aday özellik", "En sık seçilen özellikler (model sayısı)"], rows))

    lines.append("\n\n## 4. Tabanı geçemeyen modeller\n")
    worse = comparison[comparison["improvement_vs_baseline_pct"] <= 0]
    if worse.empty:
        lines.append("Her model doğrulama MAE'sinde bölge-eğitim-ortalaması tabanından daha iyidir.\n")
    else:
        lines.append(f"{len(worse)} modelin doğrulama MAE'si taban ortalamadan daha iyi değildir (bunlara güvenilmemelidir):\n")
        lines.append(_table(
            ["Hedef", "Deney", "Algoritma", "Doğr. MAE", "Taban MAE"],
            [[r["target_label"], r["experiment"], r["algorithm_label"], _fmt(r["reduced_val_mae"]), _fmt(r["baseline_val_mae"])] for _, r in worse.iterrows()],
        ))

    lines.append("\n\n## 5. Dosyalar\n")
    lines.append(
        "- `reports/phase_8/soil_state/comparison.csv`: tüm kombinasyonlar (doğrulama ve varsa test metrikleri, seçilen özellikler).\n"
        "- `reports/phase_8/soil_state/<algoritma>/experiments/<deney>/<hedef>/`: `selected_features.json`, `elimination_log.csv`, "
        "`importances.csv`, `tuning_results.csv`, `val_predictions.csv`, `metrics.json`, model dosyası (`model.joblib` git dışıdır; "
        "`python -m src.models.soil_state.restore` ile yeniden üretilir, CatBoost `model.cbm` olarak saklanır).\n"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", type=Path, default=common.REPORT_PATH, help="Turkish markdown report path")
    args = parser.parse_args(argv)
    comparison = build_comparison()
    write_report(comparison, args.report)
    print(f"{len(comparison)} models in comparison.csv; report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
