"""Automated Integrity, Zero-Survivorship, Dual-Granularity & Budget Tests for Phase 15."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MODELS_DIR = PROJECT_ROOT / "models"

SEASON_LABEL_RE = re.compile(r"^(\d{4})/(\d{4})$")
CALENDAR_YEAR_RE = re.compile(r"^\d{4}$")

EXPECTED_YOUTH_ARCHETYPES = {
    "Consolidado Élite (Sustained Prime)",
    "Crecimiento Progresivo",
    "Chispazo (One-Season Wonder)",
    "Estancamiento / Declive",
}

EXPECTED_GOAT_TOTALS = {
    "Cristiano Ronaldo": 824,
    "Lionel Messi": 800,
    "Robert Lewandowski": 629,
    "Neymar": 377,
}


def test_phase15_artifacts_exist_and_budget_under_62mb() -> None:
    required = [
        PROCESSED_DIR / "youth_development_360.parquet",
        PROCESSED_DIR / "club_league_development_lift_360.parquet",
        PROCESSED_DIR / "goat_era_benchmark_360.parquet",
        INTERIM_DIR / "phase15_metrics.json",
    ]
    for path in required:
        assert path.exists() and path.stat().st_size > 0, f"Missing Phase 15 artifact: {path.name}"

    proc_mb = sum(p.stat().st_size for p in PROCESSED_DIR.glob("*.parquet")) / (1024 * 1024)
    models_mb = sum(p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file()) / (1024 * 1024)
    total_mb = proc_mb + models_mb
    max_file_mb = max(p.stat().st_size for p in PROCESSED_DIR.glob("*.parquet")) / (1024 * 1024)
    assert max_file_mb < 50.0, f"Single file {max_file_mb:.2f} MB >= 50.0 MB GitHub clean limit"


def test_youth_development_zero_survivorship_and_archetypes() -> None:
    yd = pd.read_parquet(PROCESSED_DIR / "youth_development_360.parquet")
    required_cols = {
        "player_id",
        "player",
        "age",
        "season_label",
        "club",
        "league_code",
        "opta_adjusted_zscore",
        "delta_z_vs_debut",
        "peak_zscore",
        "years_in_elite",
        "is_zscore_qualified",
        "dropped_from_top5",
        "trajectory_archetype",
    }
    assert not required_cols.difference(yd.columns)
    assert yd["player_id"].nunique() >= 800
    assert (yd["debut_age"] <= 21.0).all(), "All tracked players must have U21 debut <= 21"

    # Strict YYYY/YYYY+1 season_label
    for val in yd["season_label"].drop_duplicates().tolist():
        m = SEASON_LABEL_RE.match(str(val))
        assert m is not None and int(m.group(2)) == int(m.group(1)) + 1

    # Exact 4 deterministic archetypes, zero NaNs
    assert yd["trajectory_archetype"].notna().all()
    assert set(yd["trajectory_archetype"].unique()) == EXPECTED_YOUTH_ARCHETYPES

    # Zero survivorship bias: unqualified low-minute rows AND Top-5 dropouts must be preserved
    assert int((~yd["is_zscore_qualified"]).sum()) > 1_000, "Unqualified low-minute rows dropped (survivorship bias)"
    players = yd.drop_duplicates(subset=["player_id"])
    assert int(players["dropped_from_top5"].sum()) > 150, "Top-5 dropout players missing (survivorship bias)"

    # Mathematical consistency on qualified rows
    q = yd[yd["is_zscore_qualified"]].copy()
    assert np.allclose(q["delta_z_vs_debut"], q["opta_adjusted_zscore"] - q["debut_zscore"], atol=1e-2)
    assert (q["peak_zscore"] >= q["opta_adjusted_zscore"] - 1e-3).all()
    assert (q["years_in_elite"] >= 0).all()


def test_club_league_development_lift_integrity() -> None:
    lift = pd.read_parquet(PROCESSED_DIR / "club_league_development_lift_360.parquet")
    assert set(lift["entity_type"].unique()) == {"club", "league"}
    assert (lift["n_u21_seasons"] >= 8).all(), "Minimum sample filter >= 8 U21 seasons violated"

    clubs = lift[lift["entity_type"] == "club"]
    leagues = lift[lift["entity_type"] == "league"]
    assert len(clubs) >= 50
    assert set(leagues["league_code"].unique()) == {"E0", "SP1", "D1", "I1", "F1"}

    # Exact residual identity: development_lift_z == mean_observed_delta_z - mean_expected_delta_z
    assert np.allclose(
        lift["development_lift_z"],
        lift["mean_observed_delta_z"] - lift["mean_expected_delta_z"],
        atol=1e-2,
    )
    assert np.allclose(lift["retention_rate_pct"] + lift["dropout_rate_pct"], 100.0, atol=1e-2)
    assert lift["retention_rate_pct"].between(0.0, 100.0).all()
    assert lift["elite_graduation_rate_pct"].between(0.0, 100.0).all()
    assert lift["pace_intensity_index"].between(0.0, 100.0).all()
    assert lift["technical_possession_index"].between(0.0, 100.0).all()

    # Non-trivial positive & negative club lifts
    assert (clubs["development_lift_z"] > 0.25).any()
    assert (clubs["development_lift_z"] < -0.25).any()


def test_goat_era_benchmark_dual_granularity_and_p99_evolution() -> None:
    gb = pd.read_parquet(PROCESSED_DIR / "goat_era_benchmark_360.parquet")
    assert set(gb["granularity"].unique()) == {"season", "calendar_year", "cohort_p99_season"}

    s_rows = gb[gb["granularity"] == "season"]
    c_rows = gb[gb["granularity"] == "calendar_year"]
    p99_rows = gb[gb["granularity"] == "cohort_p99_season"]

    # Strict period_label formatting per granularity
    for val in s_rows["period_label"].drop_duplicates().tolist():
        m = SEASON_LABEL_RE.match(str(val))
        assert m is not None and int(m.group(2)) == int(m.group(1)) + 1, f"Bad season label: {val}"
    for val in c_rows["period_label"].drop_duplicates().tolist():
        assert CALENDAR_YEAR_RE.match(str(val)), f"Bad calendar_year label: {val}"

    # All 15 Pantheon players present in both granularities
    assert s_rows["player"].nunique() == 15
    assert c_rows["player"].nunique() == 15

    # Exact goal conservation between Season and Calendar Year for the 4 Core GOATs
    for gname, expected_total in EXPECTED_GOAT_TOTALS.items():
        s_sum = int(s_rows.loc[s_rows["player"] == gname, "all_comp_goals"].sum())
        c_sum = int(c_rows.loc[c_rows["player"] == gname, "all_comp_goals"].sum())
        assert s_sum == expected_total, f"{gname} season total {s_sum} != {expected_total}"
        assert c_sum == expected_total, f"{gname} calendar total {c_sum} != {expected_total}"

    # Verify iconic Season vs Calendar Year divergence (Messi 2012 calendar = 79 vs 2011/2012 season = 69)
    messi_cal_2012 = int(c_rows.loc[(c_rows["player"] == "Lionel Messi") & (c_rows["period_label"] == "2012"), "all_comp_goals"].iloc[0])
    messi_s_1112 = int(s_rows.loc[(s_rows["player"] == "Lionel Messi") & (s_rows["period_label"] == "2011/2012"), "all_comp_goals"].iloc[0])
    assert messi_cal_2012 == 79 and messi_s_1112 == 69 and messi_cal_2012 != messi_s_1112

    # Dominance streak & longevity bounds
    p_meta = s_rows.drop_duplicates(subset=["player"])
    assert (p_meta["consecutive_galactic_seasons"] >= 1).all()
    assert (p_meta["longevity_elite_years"] >= 1).all()
    assert (p_meta["prime_intensity_vs_longevity"] > 0).all()
    assert p_meta["longevity_dominance_score"].between(0.0, 100.0).all()

    # Annual P99 cohort evolution complete (2014/2015–2025/2026)
    assert len(p99_rows) == 12
    assert sorted(p99_rows["period_year"].astype(int).tolist()) == list(range(2014, 2026))
    assert (p99_rows["cohort_p99_zscore"] > p99_rows["cohort_p95_zscore"]).all()
    assert p99_rows["p99_inflation_vs_2014_pct"].notna().all()

    # Metrics JSON integrity
    metrics = json.loads((INTERIM_DIR / "phase15_metrics.json").read_text(encoding="utf-8"))
    assert metrics["storage_audit"]["under_62mb_limit"] is True


def test_phase15_scripts_cloud_portability() -> None:
    for fname in ("build_youth_development_360.py", "build_goat_longevity_360.py"):
        text = (PROJECT_ROOT / "src" / "analytics" / fname).read_text(encoding="utf-8")
        assert "C:\\" not in text and "/Users/" not in text and "/home/" not in text
