"""Phase 24 Automated Tests: 4x4 Tactical Matchup Matrix, Ranked 6-Market Predictions & 2026/27 Stars Tracker.

All unit/mode tests run strictly offline without consuming external API quota.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analytics.build_active_stars_tracker import run_active_stars_tracker
from src.analytics.build_tactical_matchup_matrix import TACTICAL_STYLES
from src.ingestion.paths import APP_ASSETS_DIR, MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT
from src.models.predict_upcoming_ranked import run_upcoming_predictions


# ---------------------------------------------------------------------------
# 1. Storage Standard & Artifact Existence
# ---------------------------------------------------------------------------

def test_no_processed_file_exceeds_50mb_and_phase24_artifacts_exist() -> None:
    required = [
        PROCESSED_DIR / "tactical_style_matchup_4x4.parquet",
        PROCESSED_DIR / "live_upcoming_predictions.parquet",
        PROCESSED_DIR / "live_stars_tracker_2627.parquet",
        APP_ASSETS_DIR / "tactical_matchup_summary.json",
    ]
    for path in required:
        assert path.exists() and path.stat().st_size > 0, f"Missing Phase 24 artifact: {path.name}"

    for p in PROCESSED_DIR.glob("*.parquet"):
        size_mb = p.stat().st_size / (1024 * 1024)
        assert size_mb < 50.0, f"File {p.name} ({size_mb:.2f} MB) violates <50.0 MB GitHub clean limit"


def test_no_hardcoded_os_paths_in_phase24_scripts() -> None:
    for rel in (
        "src/analytics/build_tactical_matchup_matrix.py",
        "src/models/predict_upcoming_ranked.py",
        "src/analytics/build_active_stars_tracker.py",
    ):
        text = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        assert "C:\\" not in text and "/Users/" not in text and "/home/" not in text, f"Hardcoded OS path in {rel}"


# ---------------------------------------------------------------------------
# 2. 4x4 Tactical Style Matchup Matrix Validation
# ---------------------------------------------------------------------------

def test_tactical_matchup_matrix_4x4_complete_and_calibrated() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "tactical_style_matchup_4x4.parquet")
    summary = json.loads((APP_ASSETS_DIR / "tactical_matchup_summary.json").read_text(encoding="utf-8"))

    assert len(df) == 16, f"Expected 16 pairs (4x4), got {len(df)}"
    assert set(df["style_a"].unique()) == set(TACTICAL_STYLES)
    assert set(df["style_b"].unique()) == set(TACTICAL_STYLES)
    assert not df.duplicated(subset=["style_a", "style_b"]).any()
    assert (df["n_matches"] > 0).all(), "Every 4x4 tactical cell must have historical matches"

    # Anti-leakage: strictly prior completed seasons (<= 2025)
    assert summary["training_seasons_max"] <= 2025
    assert summary["total_profiled_matches"] > 15_000
    assert summary["pairs_count"] == 16
    assert len(summary["clearest_neutralization_cases"]) >= 3

    # Exact simplex sum for 1X2 rates
    s_1x2 = df["win_rate_a"].astype("float64") + df["draw_rate"].astype("float64") + df["win_rate_b"].astype("float64")
    assert np.allclose(s_1x2.to_numpy(), 1.0, atol=1e-5), "win_rate_a + draw_rate + win_rate_b must sum to 1.0"

    assert df["over25_rate"].between(0.0, 1.0).all()
    assert df["btts_rate"].between(0.0, 1.0).all()
    assert df["avg_total_goals"].between(1.5, 4.5).all()
    assert df["goals_multiplier_a"].between(0.80, 1.25).all()
    assert df["goals_multiplier_b"].between(0.80, 1.25).all()
    assert df["tactical_insight_es"].str.len().min() > 20
    assert df["tactical_insight_en"].str.len().min() > 20


# ---------------------------------------------------------------------------
# 3. Multi-Market Upcoming Ranked Predictions Validation
# ---------------------------------------------------------------------------

def test_upcoming_predictions_exact_probability_identities_and_strict_ranking() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "live_upcoming_predictions.parquet")
    assert len(df) > 0, "Expected populated upcoming predictions"

    # Exact 1X2 sum == 1.0
    s_1x2 = df["prob_1"].astype("float64") + df["prob_x"].astype("float64") + df["prob_2"].astype("float64")
    assert np.allclose(s_1x2.to_numpy(), 1.0, atol=1e-5), "P(1) + P(X) + P(2) must equal 1.0"

    # Exact Over/Under 2.5 sum == 1.0
    s_ou = df["prob_over25"].astype("float64") + df["prob_under25"].astype("float64")
    assert np.allclose(s_ou.to_numpy(), 1.0, atol=1e-5), "P(Over 2.5) + P(Under 2.5) must equal 1.0"

    # Exact BTTS sum == 1.0
    s_btts = df["prob_btts_yes"].astype("float64") + df["prob_btts_no"].astype("float64")
    assert np.allclose(s_btts.to_numpy(), 1.0, atol=1e-5), "P(BTTS Yes) + P(BTTS No) must equal 1.0"

    # Double Chance identities
    assert np.allclose(df["prob_1x"].astype("float64"), (df["prob_1"] + df["prob_x"]).astype("float64"), atol=1e-4)
    assert np.allclose(df["prob_x2"].astype("float64"), (df["prob_x"] + df["prob_2"]).astype("float64"), atol=1e-4)

    # Strictly descending market ordering top1 >= top2 >= top3 and all 6 ranks in market_ranking_json
    assert (df["top1_prob"] >= df["top2_prob"] - 1e-6).all(), "top1_prob must be >= top2_prob"
    assert (df["top2_prob"] >= df["top3_prob"] - 1e-6).all(), "top2_prob must be >= top3_prob"

    for raw_json in df["market_ranking_json"].tolist():
        ranked = json.loads(raw_json)
        assert len(ranked) == 6, f"Expected 6 ranked markets, got {len(ranked)}"
        probs = [float(item["prob"]) for item in ranked]
        ranks = [int(item["rank"]) for item in ranked]
        assert ranks == [1, 2, 3, 4, 5, 6]
        assert all(probs[i] >= probs[i + 1] - 1e-6 for i in range(5)), f"Markets not descending: {probs}"

    # Tactical styles & insights & zero Pinnacle usage
    assert set(df["style_home"].unique()).issubset(set(TACTICAL_STYLES))
    assert set(df["style_away"].unique()).issubset(set(TACTICAL_STYLES))
    assert df["tactical_insight_es"].str.len().min() > 25
    assert df["tactical_insight_en"].str.len().min() > 25
    assert not df["odds_source"].astype(str).str.contains("pinnacle", case=False, na=False).any()


def test_short_tournament_mode_activation_and_calibration(tmp_path: Path) -> None:
    # Copy lightweight required inputs into tmp_path and inject a UCL knockout fixture
    proc_tmp = tmp_path / "processed"
    proc_tmp.mkdir(parents=True, exist_ok=True)
    for fname in (
        "team_elo_current.parquet",
        "club_seasons_360.parquet",
        "tactical_style_matchup_4x4.parquet",
        "live_recent_results_2627.parquet",
    ):
        (proc_tmp / fname).write_bytes((PROCESSED_DIR / fname).read_bytes())

    pd.DataFrame([
        {
            "match_date": "2027-02-18",
            "kickoff_utc": "2027-02-18T20:00:00Z",
            "league_code": "UCL",
            "league_name": "UEFA Champions League",
            "stage": "round-of-16",
            "round_label": "Round of 16 · Leg 1",
            "home_team_id": "ENG_manchester_city",
            "away_team_id": "ESP_real_madrid",
            "home_team_name": "Manchester City",
            "away_team_name": "Real Madrid",
            "bzzoiro_home_team_id": 12,
            "bzzoiro_away_team_id": 57,
            "bzzoiro_home_logo_url": "https://sports.bzzoiro.com/img/team/12/?bg=transparent",
            "bzzoiro_away_logo_url": "https://sports.bzzoiro.com/img/team/57/?bg=transparent",
            "odds_consensus_H": 1.95,
            "odds_consensus_D": 3.60,
            "odds_consensus_A": 3.80,
            "prob_consensus_H": 0.486,
            "prob_consensus_D": 0.264,
            "prob_consensus_A": 0.250,
            "odds_source": "fd_avg",
            "home_lineup_status": "predicted",
            "away_lineup_status": "predicted",
            "home_formation": "4-3-3",
            "away_formation": "4-3-3",
        }
    ]).to_parquet(proc_tmp / "live_upcoming_fixtures.parquet", index=False)

    df_auto = run_upcoming_predictions(short_tournament_mode=None, processed_dir=proc_tmp, models_dir=MODELS_DIR)
    assert bool(df_auto.loc[0, "is_short_tournament_mode"]) is True, "UCL round-of-16 must auto-enable Short Tournament Mode"
    assert "Modo Torneo Corto" in str(df_auto.loc[0, "tactical_insight_es"])
    assert (df_auto["prob_1"] + df_auto["prob_x"] + df_auto["prob_2"]).iloc[0] == pytest.approx(1.0, abs=1e-5)

    df_std = run_upcoming_predictions(short_tournament_mode=False, processed_dir=proc_tmp, models_dir=MODELS_DIR)
    assert bool(df_std.loc[0, "is_short_tournament_mode"]) is False
    assert df_auto.loc[0, "prob_1"] != df_std.loc[0, "prob_1"], "Short Tournament Mode must adjust probability weighting"


# ---------------------------------------------------------------------------
# 4. Active Stars Tracker 2026/27 Validation (Live Artifact + Offline Fallback)
# ---------------------------------------------------------------------------

def test_active_stars_tracker_2627_integrity_and_offline_mode(tmp_path: Path) -> None:
    df = pd.read_parquet(PROCESSED_DIR / "live_stars_tracker_2627.parquet")
    assert len(df) >= 30, f"Expected >= 30 tracked players (5 featured + Top-25), got {len(df)}"
    assert df["player_id"].is_unique

    names = set(df["player_name"].astype(str))
    for star in ("Cristiano Ronaldo", "Lionel Messi", "Kylian Mbappé", "Erling Haaland", "Lamine Yamal"):
        assert star in names, f"Featured star missing from tracker: {star}"

    cr7 = df[df["player_name"] == "Cristiano Ronaldo"].iloc[0]
    assert cr7["league_code"] == "KSA"
    assert 41.5 <= float(cr7["age_as_of_2026_12_26"]) <= 42.2

    messi = df[df["player_name"] == "Lionel Messi"].iloc[0]
    assert messi["league_code"] == "USA"
    assert 39.0 <= float(messi["age_as_of_2026_12_26"]) <= 40.0

    yamal = df[df["player_name"] == "Lamine Yamal"].iloc[0]
    assert 19.0 <= float(yamal["age_as_of_2026_12_26"]) <= 20.0

    assert (df["goals"] >= 0).all()
    assert (df["assists"] >= 0).all()
    assert (df["minutes"] >= 0).all()
    assert (df["projected_goals_season"] >= df["goals"] - 0.1).all()

    # Verify offline mode succeeds cleanly with zero HTTP calls
    proc_tmp = tmp_path / "processed"
    proc_tmp.mkdir(parents=True, exist_ok=True)
    for fname in ("player_seasons_universal_360.parquet", "dim_players.parquet", "live_recent_results_2627.parquet"):
        (proc_tmp / fname).write_bytes((PROCESSED_DIR / fname).read_bytes())

    df_off = run_active_stars_tracker(as_of_date=date(2026, 12, 26), top_n=25, offline=True, processed_dir=proc_tmp)
    assert len(df_off) == 30
    assert (df_off["data_source"] == "universal_baseline_offline").all()
