"""Tests for EDA Aşama 5 (soil-state model). The whole analysis runs once into a temporary directory."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import eda_phase_5_soil_state as eda
from src.data.soil_state_features import COMBINED, CURRENT_INPUTS, DEFAULT_WINDOWS, EDA_WINDOWS, TARGETS, get_feature_columns

ROOT = Path(__file__).resolve().parents[1]
REPORT_HEADINGS = [
    "## 1. Amaç ve kapsam", "## 2. Betimsel istatistikler", "## 3. Eksik veri", "## 4. Dağılımlar",
    "## 5. Özellik–hedef ilişkileri", "## 6. Gecikmeli tepki", "## 7. Geçmiş pencerelerinin uzunluğu",
    "## 8. Aday özellikler arası artıklık", "## 9. Bölge farkları", "## 10. Sonuçlar",
]


@pytest.fixture(scope="module")
def eda_run(tmp_path_factory):
    base = tmp_path_factory.mktemp("eda_phase_5")
    out_dir, report = base / "phase_5", base / "eda_phase_5_report.md"
    summary = eda.run_eda(out_dir, report, mi_rows=600)
    return {"out": out_dir, "report": report, "summary": summary}


def table(run, name):
    return pd.read_csv(run["out"] / run["summary"]["files"][name])


def test_all_outputs_are_written(eda_run):
    out = eda_run["out"]
    for name in eda_run["summary"]["files"].values():
        assert (out / name).stat().st_size > 0, name
    assert (out / "eda_phase_5_summary.json").exists()
    assert len(eda_run["summary"]["figures"]) == 9
    for figure in eda_run["summary"]["figures"]:
        assert (out / "figures" / figure).stat().st_size > 5000, figure


def test_summary_json_is_valid_and_describes_the_design(eda_run):
    stored = json.loads((eda_run["out"] / "eda_phase_5_summary.json").read_text(encoding="utf-8"))
    assert stored["zones"] == [1, 2, 4, 5]
    assert list(stored["targets"]) == list(TARGETS)
    assert stored["planned_features"] == get_feature_columns(False, DEFAULT_WINDOWS)
    assert set(CURRENT_INPUTS) <= set(stored["candidate_features"])
    assert set(stored["conclusions"]["targets"]) == set(TARGETS)
    assert stored["conclusions"]["conclusions_tr"], "Turkish conclusions are required"
    for key, info in stored["conclusions"]["targets"].items():
        assert info["strength"] in {"güçlü", "orta", "zayıf"}, key


def test_report_is_turkish_complete_and_markdown_safe(eda_run):
    text = eda_run["report"].read_text(encoding="utf-8")
    for heading in REPORT_HEADINGS:
        assert heading in text, heading
    assert "file:///" not in text and "/home/" not in text and "/Users/" not in text
    for figure in eda_run["summary"]["figures"]:
        assert figure in text, figure
    widths, block = [], []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            assert "|ρ|" not in line, "a literal |ρ| would add table columns"
            block.append(line.count("|"))
        elif block:
            widths.append(set(block))
            block = []
    assert widths and all(len(w) == 1 for w in widths), f"ragged markdown table: {widths}"
    assert "Öneri" in text and "DEFAULT_WINDOWS" in text


def test_descriptive_statistics_cover_every_zone_input_and_target(eda_run):
    desc = table(eda_run, "descriptive")
    assert set(desc["dataset"]) == {"zone_1", "zone_2", "zone_4", "zone_5", COMBINED}
    for column in CURRENT_INPUTS + list(TARGETS):
        assert column in set(desc["variable"]), column
    assert (desc.loc[desc["n_valid"] > 0, "min"] <= desc.loc[desc["n_valid"] > 0, "max"]).all()


def test_missingness_reproduces_the_known_late_season_ec_gaps(eda_run):
    miss = table(eda_run, "missingness")
    ec = miss[miss["target"] == "ec"].set_index("zone")
    assert ec.loc[2, "missing_pct"] > 5 and ec.loc[5, "missing_pct"] > 1
    assert ec.loc[1, "missing_pct"] < ec.loc[2, "missing_pct"]
    assert (ec[["train_rows", "val_rows", "test_rows"]] >= eda.MIN_PAIRS).all().all()
    monthly = table(eda_run, "missingness_by_month")
    z2 = monthly[(monthly["zone"] == 2) & (monthly["target"] == "ec")].set_index("month")
    assert z2.loc["2025-09", "valid_rows"] == 0 and z2.loc["2025-08", "valid_rows"] > 0


def test_rain_and_irrigation_are_zero_inflated(eda_run):
    zero = table(eda_run, "zero_inflation")
    assert (zero["zero_share_pct"] > 80).all()
    assert ((zero["days_with_event_pct"] > 0) & (zero["days_with_event_pct"] < 100)).all()


def test_associations_are_bounded_complete_and_use_training_rows_only(eda_run):
    assoc = table(eda_run, "associations")
    features = set(eda.candidate_features())
    assert set(assoc["feature"]) == features
    assert len(assoc) == 5 * len(TARGETS) * len(features)
    for column in ("pearson", "spearman"):
        assert assoc[column].dropna().abs().le(1.0).all()
    assert assoc["mutual_info"].dropna().ge(0).all()
    frames = eda.load_frames()
    for dataset, target in (("zone_1", "soil_moisture"), (COMBINED, "ec"), ("zone_2", "ph")):
        train = eda.train_partition(frames[dataset], target)
        full_valid = int(frames[dataset][f"target_{target}"].notna().sum())
        n = assoc[(assoc["dataset"] == dataset) & (assoc["target"] == target) & (assoc["feature"] == "weather_temp")]["n"].iloc[0]
        assert n <= len(train) < full_valid


def test_soil_temperature_follows_air_temperature(eda_run):
    assoc = table(eda_run, "associations")
    combined = assoc[assoc["dataset"] == COMBINED].set_index(["target", "feature"])
    assert combined.loc[("soil_temp_0_7cm", "weather_temp"), "spearman"] > 0.8
    assert combined.loc[("soil_temp_0_7cm", "temp_roll_mean_3h"), "spearman"] > combined.loc[("soil_temp_0_7cm", "temp_roll_mean_24h"), "spearman"]
    assert combined.loc[("soil_temp_7_18cm", "temp_roll_mean_24h"), "spearman"] > 0.5
    strengths = eda_run["summary"]["conclusions"]["targets"]
    assert strengths["soil_temp_0_7cm"]["strength"] == "güçlü"
    assert strengths["soil_temp_0_7cm"]["mean_best_abs_spearman_by_zone"] > strengths["ph"]["mean_best_abs_spearman_by_zone"]


def test_temperature_lag_search_is_bounded_to_physical_delays(eda_run):
    best = table(eda_run, "temperature_best_lag")
    assert len(best) == 8 and best["best_lag_hours"].between(0, eda.BEST_LAG_SEARCH_HOURS).all()
    lags = table(eda_run, "temperature_lag")
    assert lags["lag_hours"].min() == 0 and lags["lag_hours"].max() == eda.LAG_HOURS[-1]
    shallow = best[best["target"] == "soil_temp_0_7cm"]
    assert (shallow["r_at_best_lag"] >= shallow["r_at_lag_0"]).all()


def test_window_recommendations_follow_the_documented_rules(eda_run):
    recs = table(eda_run, "window_recommendations")
    assert not recs.empty
    justified = (recs["gain"] >= eda.WINDOW_GAIN_THRESHOLD) & (recs["zones_better"] >= 3)
    assert (recs["justified"] == justified).all()
    assert (recs["recommended"] == (justified & (recs["best_extra_window_h"] <= eda.MAX_RECOMMENDED_WINDOW_H))).all()
    for family, rows in recs.groupby("family"):
        planned, _ = eda.FAMILY_WINDOWS[family]
        assert rows["best_planned_window_h"].isin(planned).all()
        assert not rows["best_extra_window_h"].isin(planned).any()
    shallow = recs[recs["target"] == "soil_temp_0_7cm"].set_index("family")
    for family, hours in (("irr_min_past", 8), ("temp_roll_mean", 3), ("humidity_roll_mean", 3)):
        assert shallow.at[family, "recommended"] and shallow.at[family, "best_extra_window_h"] == hours
    conclusions = eda_run["summary"]["conclusions"]
    assert len(conclusions["justified_window_changes"]) == int(recs["justified"].sum())
    assert len(conclusions["recommended_window_changes"]) == int(recs["recommended"].sum())
    assert all(c["best_extra_window_h"] > eda.MAX_RECOMMENDED_WINDOW_H for c in conclusions["rejected_long_window_changes"])


def test_recommended_windows_extend_but_never_replace_the_current_ones(eda_run):
    conclusions = eda_run["summary"]["conclusions"]
    current, recommended = conclusions["current_history_windows"], conclusions["recommended_history_windows"]
    assert current == {
        "rain_sum_hours": list(DEFAULT_WINDOWS.rain_sum_hours),
        "irrigation_sum_hours": list(DEFAULT_WINDOWS.irrigation_sum_hours),
        "weather_mean_hours": list(DEFAULT_WINDOWS.weather_mean_hours),
    }
    for family, windows in recommended.items():
        assert set(current[family]) <= set(windows)
        assert max(windows) <= eda.MAX_RECOMMENDED_WINDOW_H
    assert 3 in recommended["weather_mean_hours"], "a 3 h mean tracks the shallow soil temperature far better than a 24 h mean"


def test_long_windows_behave_like_a_season_clock(eda_run):
    season = table(eda_run, "seasonal_proxy").set_index("feature")["abs_spearman_with_time"]
    assert season.between(0, 1).all()
    assert season["rain_sum_past_168h"] > season["rain_sum_past_1h"] + 0.3
    assert season["humidity_roll_mean_72h"] > season["humidity_roll_mean_3h"] + 0.2


def test_event_response_uses_isolated_events(eda_run):
    events = table(eda_run, "event_response")
    summary = table(eda_run, "event_summary")
    assert not events.empty and not summary.empty
    assert set(events["event"]) == {"sulama", "yağış"}
    assert events["offset_min"].min() == min(eda.OFFSETS_MIN) and events["offset_min"].max() == max(eda.OFFSETS_MIN)
    for info in eda_run["summary"]["conclusions"]["moisture_event_response"].values():
        assert 0 <= info["zones_with_positive_peak"] <= info["zones"] == 4


def test_redundancy_tables_flag_collinear_features(eda_run):
    vif = table(eda_run, "vif")
    assert (vif["vif"].dropna() >= 1.0).all()
    assert set(vif["feature"]) <= set(eda.candidate_features())
    assert set(vif[vif["feature_set"] == "planned"]["feature"]) == set(get_feature_columns(False, DEFAULT_WINDOWS))
    corr = table(eda_run, "correlation_matrix")
    assert set(corr["method"]) == {"pearson", "spearman"} and corr["correlation"].abs().le(1.0).all()
    off_diagonal = corr[corr["feature_a"] != corr["feature_b"]]
    assert off_diagonal["correlation"].abs().max() > 0.8


def test_zone_differences_and_shared_signals(eda_run):
    diff = table(eda_run, "zone_differences")
    assert set(diff["target"]) == set(TARGETS)
    assert diff["eta_squared_zone"].between(0, 1).all()
    eta = diff.drop_duplicates("target").set_index("target")["eta_squared_zone"]
    assert eta["ph"] > 0.3 and eta["soil_temp_0_7cm"] < 0.1
    shared = table(eda_run, "shared_signal")
    identical = shared.groupby("variable")["identical_share"].min()
    for variable in ("weather_temp", "weather_humidity", "weather_rain", "soil_temp_0_7cm", "soil_temp_7_18cm"):
        assert identical[variable] > 0.99, f"{variable} is a site-level signal shared by all zones"
    assert identical["soil_moisture"] < 0.1 and identical["ec"] < 0.1


def test_decision_analyses_never_read_the_validation_or_test_periods():
    source = (ROOT / "src/data/eda_phase_5_soil_state.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not names & {"load_test", "load_train_val"}
    assert 'partition(frame, f"target_{key}", target_bounds(frame, key))["train"]' in source.replace("\n", " ")


def test_eda_windows_extend_the_planned_windows():
    assert set(DEFAULT_WINDOWS.rain_sum_hours) < set(EDA_WINDOWS.rain_sum_hours)
    assert set(DEFAULT_WINDOWS.irrigation_sum_hours) < set(EDA_WINDOWS.irrigation_sum_hours)
    assert set(DEFAULT_WINDOWS.weather_mean_hours) < set(EDA_WINDOWS.weather_mean_hours)
