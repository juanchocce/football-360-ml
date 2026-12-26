"""Automated Integrity, Anti-Conflict & Storage Budget Tests for Phase 10 (Lakehouse v3.0)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.ingestion.paths import resolve_matches_canonical_path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_DIR = PROJECT_ROOT / "config"


def test_phase10_artifacts_and_storage_under_85mb() -> None:
    required = [
        PROCESSED_DIR / "dim_players.parquet",
        PROCESSED_DIR / "league_dna_360.parquet",
        PROCESSED_DIR / "goat_all_goals_360.parquet",
        PROCESSED_DIR / "player_seasons_360.parquet",
        PROCESSED_DIR / "player_career_360.parquet",
        PROCESSED_DIR / "player_transfers_impact.parquet",
        PROCESSED_DIR / "player_shot_dna.parquet",
        resolve_matches_canonical_path(),
        CONFIG_DIR / "opta_league_ratings.json",
        INTERIM_DIR / "opta_league_ratings_complete.json",
        INTERIM_DIR / "phase10_metrics.json",
        PROJECT_ROOT / "docs" / "METODOLOGIA_Y_CONTEXTO_HISTORICO.md",
    ]
    for path in required:
        assert path.exists() and path.stat().st_size > 0, f"Missing required Phase 10 artifact: {path.name}"

    proc_mb = sum(p.stat().st_size for p in PROCESSED_DIR.glob("*.parquet")) / (1024 * 1024)
    models_mb = sum(p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file()) / (1024 * 1024)
    assert (proc_mb + models_mb) <= 85.0, f"Combined storage {proc_mb + models_mb:.2f} MB > 85.0 MB"


def test_matches_canonical_big_five_backfill_and_opta_complete() -> None:
    mc = pd.read_parquet(resolve_matches_canonical_path(), columns=["match_id", "source_group", "season_start_year"])
    assert mc["match_id"].is_unique, "Duplicate match_id in repaired matches_canonical.parquet"
    assert len(mc) >= 302_662, f"Expected >= 302,662 matches after +868 Big Five backfill, got {len(mc)}"
    assert int((mc["source_group"] == "big_five_backfill").sum()) == 868

    opta = json.loads((INTERIM_DIR / "opta_league_ratings_complete.json").read_text(encoding="utf-8"))
    active = opta["active_leagues"]
    assert len(active) == 38
    for lg in ("CHN", "EC", "SC1", "SC2", "SC3"):
        assert active[lg]["is_imputed"] is True
        assert active[lg]["overall"] is not None and 55.0 <= active[lg]["overall"] <= 92.0


def test_dim_players_no_sc1_collision_and_clean_positions() -> None:
    dp = pd.read_parquet(PROCESSED_DIR / "dim_players.parquet")
    assert len(dp) > 50_000
    assert dp["player_id"].is_unique, "Canonical player_id must be unique"
    assert set(dp["primary_position"].unique()).issubset({"GK", "DF", "MF", "FW"})
    assert "SC1" not in set(dp["tm_league_code"].dropna().unique()), "Transfermarkt SC1 collision detected!"

    # Verify future transfers (>2026) were discarded
    tr_tm = pd.read_parquet(INTERIM_DIR / "tm_transfers_clean.parquet", columns=["season_start_year"])
    assert int(tr_tm["season_start_year"].max()) <= 2026


def test_player_v3_zero_goal_duplication_zscores_and_shot_bounds() -> None:
    ps = pd.read_parquet(PROCESSED_DIR / "player_seasons_360.parquet")
    pa = pd.read_parquet(PROCESSED_DIR / "player_appearances_top5.parquet", columns=["season_start_year", "goals"])

    # Full 2014-2025 coverage without 2017-2023 goal duplication
    seasons = sorted(ps["season_start_year"].unique().astype(int).tolist())
    assert seasons == list(range(2014, 2026)), f"Expected 2014..2025 seasons, got {seasons}"
    assert int(ps[ps["season_start_year"].isin([2014, 2015, 2016])].shape[0]) == 7_962

    ps_goals_17_23 = int(ps[ps["season_start_year"].between(2017, 2023)]["goals"].sum())
    pa_goals_17_23 = int(pa[pa["season_start_year"].between(2017, 2023)]["goals"].sum())
    assert ps_goals_17_23 == pa_goals_17_23, f"Goal duplication/drift in 2017-2023: {ps_goals_17_23} vs {pa_goals_17_23}"

    # Valid position Z-Scores & Opta-adjusted Z-Scores
    q = ps[ps["is_zscore_qualified"]]
    assert len(q) > 15_000
    assert q["position_zscore"].notna().all()
    assert q["position_zscore"].between(-4.0, 5.0).all()
    assert q["opta_adjusted_zscore"].notna().all()
    assert (ps["clutch_weighted_goals"] >= 0.0).all()
    assert ps["season_rank_global"].dropna().min() == 1
    assert ps["season_rank_position"].dropna().min() == 1
    assert set(ps["primary_position"].unique()).issubset({"GK", "DF", "MF", "FW"})

    # Shot coordinates strictly within [0, 1] after /1000 rescaling
    dna = pd.read_parquet(PROCESSED_DIR / "player_shot_dna.parquet")
    assert dna["avg_shot_x"].between(0.0, 1.0).all()
    assert dna["avg_shot_y"].between(0.0, 1.0).all()
    assert int(dna[dna["entity_type"] == "player"]["total_shots"].sum()) > 500_000


def test_league_dna_360_indices_and_hhi() -> None:
    dna = pd.read_parquet(PROCESSED_DIR / "league_dna_360.parquet")
    assert dna["league_code"].nunique() == 38
    assert dna["opta_rating"].notna().all()
    assert dna["factor_vs_epl"].between(0.65, 1.05).all()
    assert dna["hhi_normalized"].dropna().between(0.0, 1.0).all()

    for col in (
        "physical_friction_index",
        "pace_intensity_index",
        "tactical_defensive_index",
        "technical_possession_index",
    ):
        assert dna[col].notna().all(), f"NaN in {col}"
        assert dna[col].between(0.0, 100.0).all(), f"Out-of-bounds [0, 100] in {col}"


def test_goat_all_goals_360_integrity() -> None:
    goat = pd.read_parquet(PROCESSED_DIR / "goat_all_goals_360.parquet")
    assert len(goat) == 2_630, f"Expected 2,630 GOAT club goals, got {len(goat)}"
    counts = goat["player"].value_counts().to_dict()
    assert counts == {
        "Cristiano Ronaldo": 824,
        "Lionel Messi": 800,
        "Robert Lewandowski": 629,
        "Neymar": 377,
    }
    assert (goat["season_label"] == "Dec-13").sum() == 0
    bad_assists = goat["assist_player"].dropna().str.lower().isin({"not applicable", "not reported", "penalty"})
    assert bad_assists.sum() == 0, "Uncleaned placeholder strings remain in assist_player"
    assert goat["opta_league_factor"].between(0.5, 1.1).all()
    assert goat["is_clutch_goal"].sum() > 1_000
