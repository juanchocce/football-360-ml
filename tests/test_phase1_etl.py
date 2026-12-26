"""Automated integrity & anti-leakage tests for Phase 1 ETL & Elo outputs."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


from src.ingestion.paths import resolve_matches_canonical_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"


def test_processed_total_weight_under_100mb() -> None:
    parquets = list(PROCESSED_DIR.glob("*.parquet"))
    assert len(parquets) >= 4, "Expected canonical parquet artifacts in data/processed/"
    total_mb = sum(p.stat().st_size for p in parquets) / (1024 * 1024)
    assert total_mb < 100.0, f"data/processed/ weight {total_mb:.2f} MB exceeds 100 MB"


def test_matches_canonical_schema_and_non_nulls() -> None:
    df = pd.read_parquet(resolve_matches_canonical_path())
    assert len(df) > 300_000, f"Unexpectedly low match count: {len(df)}"
    assert df["match_id"].is_unique, "Duplicate match_id detected!"
    for col in ("match_id", "match_date", "home_team_id", "away_team_id", "home_goals", "away_goals", "ftr", "elo_home_pre", "elo_away_pre", "elo_diff_pre"):
        assert df[col].isna().sum() == 0, f"Null values found in critical column {col}"


def test_devigged_and_elo_probabilities_sum_to_one() -> None:
    df = pd.read_parquet(resolve_matches_canonical_path())

    # 3-way closing odds
    m_close = df["prob_close_H"].notna()
    assert m_close.any()
    s_close = df.loc[m_close, ["prob_close_H", "prob_close_D", "prob_close_A"]].sum(axis=1)
    assert np.allclose(s_close.to_numpy(), 1.0, atol=1e-6), "prob_close_H/D/A must sum to 1.0"

    # 3-way opening Pinnacle odds
    m_open = df["prob_open_H"].notna()
    assert m_open.any()
    s_open = df.loc[m_open, ["prob_open_H", "prob_open_D", "prob_open_A"]].sum(axis=1)
    assert np.allclose(s_open.to_numpy(), 1.0, atol=1e-6), "prob_open_H/D/A must sum to 1.0"

    # 2-way Over/Under 2.5 closing odds
    m_ou = df["prob_over25_close"].notna()
    assert m_ou.any()
    s_ou = df.loc[m_ou, ["prob_over25_close", "prob_under25_close"]].sum(axis=1)
    assert np.allclose(s_ou.to_numpy(), 1.0, atol=1e-6), "prob_over25/under25 must sum to 1.0"

    # Elo 3-way probabilities
    s_elo = df[["elo_prob_H", "elo_prob_D", "elo_prob_A"]].sum(axis=1)
    assert np.allclose(s_elo.to_numpy(), 1.0, atol=1e-6), "elo_prob_H/D/A must sum to 1.0"


def test_xgtables_join_integrity_and_secondary_tables() -> None:
    matches = pd.read_parquet(resolve_matches_canonical_path())
    top5 = matches[(matches["is_top5_eu"]) & (matches["season_start_year"].between(2017, 2025))]
    join_rate = float(top5["xg_fixture_id"].notna().mean() * 100.0)
    assert join_rate >= 99.5, f"Top-5 xgtables join rate {join_rate:.2f}% < 99.5%"

    team_logs = pd.read_parquet(PROCESSED_DIR / "team_xg_logs.parquet")
    assert len(team_logs) == 32_222, f"Expected 32,222 team_xg_logs rows, got {len(team_logs)}"
    assert team_logs["match_id"].isna().sum() == 0, "Unlinked match_id in team_xg_logs.parquet"
    assert team_logs["team_id"].isna().sum() == 0, "Unresolved team_id in team_xg_logs.parquet"

    apps = pd.read_parquet(PROCESSED_DIR / "player_appearances_top5.parquet")
    assert len(apps) == 478_431, f"Expected 478,431 appearances rows, got {len(apps)}"
    assert apps["match_id"].isna().sum() == 0, "Unlinked match_id in player_appearances_top5.parquet"


def test_no_hardcoded_os_paths_in_src() -> None:
    for py_file in (PROJECT_ROOT / "src").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "C:\\" not in text and "/Users/" not in text and "/home/" not in text, (
            f"Hardcoded OS path detected in {py_file.relative_to(PROJECT_ROOT)}"
        )
