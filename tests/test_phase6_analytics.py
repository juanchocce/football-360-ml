"""Automated Integrity & Storage Budget Tests for Phase 6 (360 Analytics Engine)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MODELS_DIR = PROJECT_ROOT / "models"

PHASE6_FILES = [
    "player_seasons_360.parquet",
    "player_career_360.parquet",
    "player_transfers_impact.parquet",
    "player_shot_dna.parquet",
    "club_seasons_360.parquet",
    "club_career_360.parquet",
    "league_thresholds_360.parquet",
]

VALID_PERSONAL_ERAS = {
    "Prime Personal",
    "Nivel Alto",
    "Regular",
    "Temporada Baja",
    "Muestra Insuficiente",
}
VALID_GLOBAL_TIERS = {
    "Galactico",
    "Estrella",
    "Titular Top",
    "Regular",
    "Bajo",
    "Muestra Insuficiente",
}
VALID_CLUB_ERAS = {
    "Era Prime / Dinastia",
    "Competitivo / Copas",
    "Media Tabla",
    "Crisis / Descenso",
}


def test_phase6_artifacts_exist_and_budget_under_65mb() -> None:
    for fname in PHASE6_FILES:
        fpath = PROCESSED_DIR / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing Phase 6 parquet: {fname}"

    # Heavy training matrices must live in data/interim/, NOT data/processed/
    assert not (PROCESSED_DIR / "features_global_360.parquet").exists()
    assert not (PROCESSED_DIR / "features_top5_xg_360.parquet").exists()
    assert (INTERIM_DIR / "features_global_360.parquet").exists()
    assert (INTERIM_DIR / "features_top5_xg_360.parquet").exists()
    assert (INTERIM_DIR / "phase6_metrics.json").exists()

    proc_mb = sum(p.stat().st_size for p in PROCESSED_DIR.glob("*.parquet")) / (1024 * 1024)
    models_mb = sum(p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file()) / (1024 * 1024)
    assert (proc_mb + models_mb) < 65.0, f"Combined storage {proc_mb + models_mb:.2f} MB >= 65 MB"


def test_player_360_scoring_eras_and_radar_bounds() -> None:
    ps = pd.read_parquet(PROCESSED_DIR / "player_seasons_360.parquet")
    pc = pd.read_parquet(PROCESSED_DIR / "player_career_360.parquet")

    assert len(ps) > 20_000
    assert len(pc) > 5_000
    assert set(ps["personal_era"].unique()).issubset(VALID_PERSONAL_ERAS)
    assert set(ps["global_tier"].unique()).issubset(VALID_GLOBAL_TIERS)
    assert ps["league_weight"].between(1.85, 2.00).all()
    assert ps["weighted_score"].notna().all()

    radar_cols = [
        "radar_goles",
        "radar_asistencias",
        "radar_peligro_npxg",
        "radar_creatividad_xa",
        "radar_construccion",
        "radar_definicion",
    ]
    for col in radar_cols:
        assert pc[col].notna().all(), f"NaN found in {col}"
        assert pc[col].between(0.0, 100.0).all(), f"Out-of-range values in {col}"


def test_transfers_and_shot_dna_mathematical_integrity() -> None:
    tr = pd.read_parquet(PROCESSED_DIR / "player_transfers_impact.parquet")
    dna = pd.read_parquet(PROCESSED_DIR / "player_shot_dna.parquet")

    assert len(tr) > 1_000
    assert (tr["to_season"] == tr["from_season"] + 1).all()
    assert (tr["from_team_id"] != tr["to_team_id"]).all()
    assert np.allclose(tr["score_delta"], tr["score_after"] - tr["score_before"], atol=1e-2)

    assert set(dna["entity_type"].unique()) == {"player", "team"}
    zone_sum = dna["pct_six_yard_box"] + dna["pct_penalty_area"] + dna["pct_outside_box"]
    type_sum = dna["pct_right_foot"] + dna["pct_left_foot"] + dna["pct_head"] + dna["pct_other_body"]
    assert np.allclose(zone_sum, 1.0, atol=1e-2), "Shot zone proportions do not sum to 1"
    assert np.allclose(type_sum, 1.0, atol=1e-2), "Shot type proportions do not sum to 1"


def test_club_and_league_thresholds_coherence() -> None:
    cs = pd.read_parquet(PROCESSED_DIR / "club_seasons_360.parquet")
    cc = pd.read_parquet(PROCESSED_DIR / "club_career_360.parquet")
    lt = pd.read_parquet(PROCESSED_DIR / "league_thresholds_360.parquet")

    assert len(cs) > 15_000
    assert len(cc) == 1323
    assert len(lt) > 800

    assert ((cs["wins"] + cs["draws"] + cs["losses"]) == cs["matches_played"]).all()
    assert ((3 * cs["wins"] + cs["draws"]) == cs["points"]).all()
    assert ((cs["gf"] - cs["ga"]) == cs["gd"]).all()
    assert set(cs["club_era"].unique()).issubset(VALID_CLUB_ERAS)

    assert ((cc["total_wins"] + cc["total_draws"] + cc["total_losses"]) == cc["total_matches"]).all()
    assert (cc["peak_elo"] > 1000.0).all()

    assert (lt["champion_points"] >= lt["runner_up_points"]).all()
    assert (lt["runner_up_points"] >= lt["top4_cutoff_points"]).all()
    assert (lt["top4_cutoff_points"] >= lt["relegation_cutoff_points"]).all()
    assert (lt["competitiveness_index"] >= 0.0).all()


def test_no_hardcoded_os_paths_in_analytics_src() -> None:
    for py_file in (PROJECT_ROOT / "src" / "analytics").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "C:\\" not in text and "/Users/" not in text and "/home/" not in text
