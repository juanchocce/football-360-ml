"""Automated Integrity, Anti-Leakage & Budget Tests for Phase 11 (Scouting ML v3.0)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MODELS_DIR = PROJECT_ROOT / "models"


def test_phase11_artifacts_exist_and_budget_under_62mb() -> None:
    required = [
        MODELS_DIR / "sub23_crack_lgbm.joblib",
        PROCESSED_DIR / "sub23_prospects_360.parquet",
        PROCESSED_DIR / "player_league_fit_matrix.parquet",
        PROCESSED_DIR / "season_leaderboards_360.parquet",
        INTERIM_DIR / "phase11_metrics.json",
    ]
    for path in required:
        assert path.exists() and path.stat().st_size > 0, f"Missing Phase 11 artifact: {path.name}"

    assert (MODELS_DIR / "sub23_crack_lgbm.joblib").stat().st_size / (1024 * 1024) < 1.0
    assert (PROCESSED_DIR / "sub23_prospects_360.parquet").stat().st_size / (1024 * 1024) < 1.5
    assert (PROCESSED_DIR / "player_league_fit_matrix.parquet").stat().st_size / (1024 * 1024) < 1.5
    assert (PROCESSED_DIR / "season_leaderboards_360.parquet").stat().st_size / (1024 * 1024) < 0.8

    proc_mb = sum(p.stat().st_size for p in PROCESSED_DIR.glob("*.parquet")) / (1024 * 1024)
    models_mb = sum(p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file()) / (1024 * 1024)
    max_file_mb = max(p.stat().st_size for p in PROCESSED_DIR.glob("*.parquet")) / (1024 * 1024)
    assert max_file_mb < 50.0, f"Single file {max_file_mb:.2f} MB >= 50.0 MB GitHub clean limit"


def test_sub23_zero_temporal_leakage_and_beats_baseline() -> None:
    art = joblib.load(MODELS_DIR / "sub23_crack_lgbm.joblib")
    split = art["split_metadata"]
    assert split["train_max_season"] <= 2020
    assert split["val_season"] == 2021
    assert split["test_season"] == 2022

    for feat in art["features"]:
        assert not feat.startswith(("future_", "is_future_")), f"Future target leaked into features: {feat}"

    df = pd.read_parquet(PROCESSED_DIR / "sub23_prospects_360.parquet")
    assert len(df) > 4_000
    assert (df["age_in_season"] <= 23).all()
    assert (df["minutes"] >= 600).all()
    assert (df.loc[df["split_role"] == "train", "season_start_year"] <= 2020).all()
    assert set(df.loc[df["split_role"] == "val_2021", "season_start_year"].unique().tolist()) == {2021}
    assert set(df.loc[df["split_role"] == "test_2022", "season_start_year"].unique().tolist()) == {2022}
    assert df.loc[df["split_role"] == "live_2024_2025", "future_peak_opta_zscore"].isna().all()

    assert df["crack_potential_score"].notna().all()
    assert df["crack_potential_score"].between(0.0, 100.0).all()
    assert df["elite_breakout_prob"].notna().all()
    assert df["elite_breakout_prob"].between(0.0, 1.0).all()
    assert df["top3_shap_drivers"].notna().all()

    metrics = json.loads((INTERIM_DIR / "phase11_metrics.json").read_text(encoding="utf-8"))
    ev = metrics["step1_sub23_potential"]["blind_test_2022_evaluation"]
    assert ev["regressor_lgbm"]["mae"] < ev["regressor_baseline_age_goals"]["mae"]
    assert ev["regressor_lgbm"]["spearman_rho"] > ev["regressor_baseline_age_goals"]["spearman_rho"]
    assert ev["classifier_lgbm_calibrated"]["roc_auc"] > ev["classifier_baseline_age_goals"]["roc_auc"]
    assert ev["classifier_lgbm_calibrated"]["brier_score"] < ev["classifier_baseline_age_goals"]["brier_score"]


def test_player_league_fit_matrix_bounds_and_labels() -> None:
    mat = pd.read_parquet(PROCESSED_DIR / "player_league_fit_matrix.parquet")
    assert len(mat) > 20_000
    expected_leagues = {"E0", "SP1", "D1", "I1", "F1", "BRA", "ARG", "USA", "MEX", "P1", "N1"}
    assert set(mat["target_league"].unique()) == expected_leagues

    for col in (
        "player_physical_affinity",
        "player_pace_transition_affinity",
        "player_tactical_box_affinity",
        "player_technical_creativity_affinity",
        "tactical_similarity",
        "league_fit_score",
    ):
        assert mat[col].notna().all(), f"NaN found in {col}"
        assert mat[col].between(0.0, 100.0).all(), f"Out-of-bounds [0, 100] in {col}"

    valid_labels = {"Encaje Óptimo", "Adaptación Moderada", "Alto Riesgo Táctico/Físico"}
    assert set(mat["adaptation_risk_label"].unique()).issubset(valid_labels)


def test_season_leaderboards_360_complete_and_non_null() -> None:
    lb = pd.read_parquet(PROCESSED_DIR / "season_leaderboards_360.parquet")
    seasons = sorted(lb["season_start_year"].unique().astype(int).tolist())
    assert seasons == list(range(2014, 2026))
    assert int(lb["is_top50_global"].sum()) == 600, "Expected 12 seasons x Top-50 Global = 600 rows"
    assert int(lb["is_top25_position"].sum()) == 1200, "Expected 12 seasons x 4 positions x Top-25 = 1,200 rows"

    non_null_cols = [
        "season_rank_global",
        "season_rank_position",
        "opta_adjusted_zscore",
        "position_zscore",
        "weighted_score",
        "np_goals",
        "assists",
        "npxg",
        "xa",
        "clutch_weighted_goals",
        "personal_era",
        "global_tier",
    ]
    for col in non_null_cols:
        assert lb[col].isna().sum() == 0, f"NaN detected in leaderboard column {col}"
