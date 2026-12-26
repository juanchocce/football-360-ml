"""Strict Anti-Leakage & Integrity Tests for Phase 2 Features."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.features.build_features_360 import (
    build_long_team_panel,
    compute_team_causal_features,
    compute_top5_xg_and_squad_features,
)
from src.ingestion.paths import resolve_matches_canonical_path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"


def test_total_processed_weight_under_100mb() -> None:
    parquets = list(PROCESSED_DIR.glob("*.parquet"))
    total_mb = sum(p.stat().st_size for p in parquets) / (1024 * 1024)
    assert total_mb < 100.0, f"data/processed/ total weight {total_mb:.2f} MB exceeds 100 MB"


def test_first_match_of_every_team_has_nan_ewm() -> None:
    df = pd.read_parquet(INTERIM_DIR / "features_global_360.parquet")
    # Build team-match chronological debut index
    h_dates = df[["match_id", "match_date", "home_team_id", "H_gf_ewm5", "H_ga_ewm5", "H_gf_ewm10", "H_ppg_ewm5"]].rename(
        columns={"home_team_id": "team_id", "H_gf_ewm5": "gf_ewm5", "H_ga_ewm5": "ga_ewm5", "H_gf_ewm10": "gf_ewm10", "H_ppg_ewm5": "ppg_ewm5"}
    )
    a_dates = df[["match_id", "match_date", "away_team_id", "A_gf_ewm5", "A_ga_ewm5", "A_gf_ewm10", "A_ppg_ewm5"]].rename(
        columns={"away_team_id": "team_id", "A_gf_ewm5": "gf_ewm5", "A_ga_ewm5": "ga_ewm5", "A_gf_ewm10": "gf_ewm10", "A_ppg_ewm5": "ppg_ewm5"}
    )
    stacked = pd.concat([h_dates, a_dates], ignore_index=True).sort_values(["team_id", "match_date", "match_id"])
    first_matches = stacked.drop_duplicates(subset=["team_id"], keep="first")

    for col in ("gf_ewm5", "ga_ewm5", "gf_ewm10", "ppg_ewm5"):
        assert first_matches[col].isna().all(), f"Leakage detected: debut match has non-NaN {col}"

    t5 = pd.read_parquet(INTERIM_DIR / "features_top5_xg_360.parquet")
    assert t5["H_starters_retention_prev"].notna().mean() > 0.90, "Expected >90% coverage on H_starters_retention_prev"


def test_perturbing_final_match_outcomes_leaves_causal_features_identical() -> None:
    matches = pd.read_parquet(resolve_matches_canonical_path())
    team_xg = pd.read_parquet(PROCESSED_DIR / "team_xg_logs.parquet")
    apps = pd.read_parquet(PROCESSED_DIR / "player_appearances_top5.parquet")

    # Select Arsenal in EPL (2017-2025) for fast deterministic perturbation verification
    target_team = "ENG_arsenal"
    sub_matches = matches[
        (matches["home_team_id"] == target_team) | (matches["away_team_id"] == target_team)
    ].sort_values(["match_date", "match_id"]).reset_index(drop=True)
    sub_ids = set(sub_matches["match_id"])
    sub_xg = team_xg[team_xg["match_id"].isin(sub_ids)].copy()
    sub_apps = apps[apps["match_id"].isin(sub_ids)].copy()

    # Baseline computation
    p_base = compute_team_causal_features(build_long_team_panel(sub_matches, sub_xg))
    t5_base = compute_top5_xg_and_squad_features(p_base, sub_apps)

    # Perturb the VERY LAST match outcomes (goals, shots, xG, minutes)
    last_mid = sub_matches.iloc[-1]["match_id"]
    pert_matches = sub_matches.copy()
    pert_matches.loc[pert_matches["match_id"] == last_mid, ["home_goals", "away_goals"]] = 99
    pert_matches.loc[pert_matches["match_id"] == last_mid, ["hs", "as_shots", "hst", "ast", "hc", "ac"]] = 88.0

    pert_xg = sub_xg.copy()
    pert_xg.loc[pert_xg["match_id"] == last_mid, ["xg", "xga", "npxg", "npxga", "ppda", "deep", "deep_allowed"]] = 9.9

    pert_apps = sub_apps.copy()
    pert_apps.loc[pert_apps["match_id"] == last_mid, ["minutes", "xg"]] = 999

    p_pert = compute_team_causal_features(build_long_team_panel(pert_matches, pert_xg))
    t5_pert = compute_top5_xg_and_squad_features(p_pert, pert_apps)

    causal_cols_global = [
        "rest_days", "matches_last_14d",
        "season_pts_pre", "season_gd_pre", "season_ppg_pre", "season_progress",
        "gf_ewm5", "ga_ewm5", "gf_ewm10", "ga_ewm10", "ppg_ewm5",
        "shots_ewm5", "sot_ewm5", "conv_ratio_ewm5", "corners_ewm5", "cards_ewm5",
        "venue_gf_ewm5", "venue_ga_ewm5", "venue_ppg_ewm5",
    ]
    base_last_g = p_base[(p_base["team_id"] == target_team) & (p_base["match_id"] == last_mid)][causal_cols_global].reset_index(drop=True)
    pert_last_g = p_pert[(p_pert["team_id"] == target_team) & (p_pert["match_id"] == last_mid)][causal_cols_global].reset_index(drop=True)
    assert_frame_equal(base_last_g, pert_last_g)

    # Also test Top-5 xG & squad stability on Arsenal's last 2025/26 xG match
    last_t5_mid = t5_base[t5_base["team_id"] == target_team].iloc[-1]["match_id"]
    pert_matches_t5 = sub_matches.copy()
    pert_matches_t5.loc[pert_matches_t5["match_id"] == last_t5_mid, ["home_goals", "away_goals"]] = 99
    pert_xg_t5 = sub_xg.copy()
    pert_xg_t5.loc[pert_xg_t5["match_id"] == last_t5_mid, ["xg", "xga", "npxg", "npxga", "ppda", "deep"]] = 9.9
    pert_apps_t5 = sub_apps.copy()
    pert_apps_t5.loc[pert_apps_t5["match_id"] == last_t5_mid, ["minutes", "xg"]] = 999

    p_pert2 = compute_team_causal_features(build_long_team_panel(pert_matches_t5, pert_xg_t5))
    t5_pert2 = compute_top5_xg_and_squad_features(p_pert2, pert_apps_t5)

    causal_cols_t5 = [
        "xg_ewm5", "xga_ewm5", "npxg_ewm5", "npxgd_ewm5",
        "ppda_ewm5", "deep_ewm5", "luck_index_5",
        "squad_minutes_hhi_5", "top2_players_xg_share_5", "starters_retention_prev",
    ]
    base_last_t5 = t5_base[(t5_base["team_id"] == target_team) & (t5_base["match_id"] == last_t5_mid)][causal_cols_t5].reset_index(drop=True)
    pert_last_t5 = t5_pert2[(t5_pert2["team_id"] == target_team) & (t5_pert2["match_id"] == last_t5_mid)][causal_cols_t5].reset_index(drop=True)
    assert_frame_equal(base_last_t5, pert_last_t5)


def test_no_hardcoded_os_paths_in_features() -> None:
    for py_file in (PROJECT_ROOT / "src" / "features").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "C:\\" not in text and "/Users/" not in text and "/home/" not in text
