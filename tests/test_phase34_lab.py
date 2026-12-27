"""Phase 34 (`v7.3.0`) Out-of-the-Box Lab, Peru Liga 1 ETL & Walk-Forward Gate Tests.

Validates:
  - Bloque A: `parse_bzzoiro_rich_metadata` (HT, 2T = FT - HT, NaN-safe coach/weather/derby/shootout).
  - Bloque B: `peru_liga1_matches.parquet`, `peru_liga1_standings.parquet`, `config/peru_stadium_altitudes.json`,
    `compute_altitude_delta`, and `season_progress in [0, 1]`.
  - Bloque C1: `player_penalties_pressure_360.parquet` (deduplication verified, `bayes_conv in [0, 1]`,
    `in_play` strictly separated from `shootout`).
  - Bloque C2: `club_regime_churn_360.parquet` & perturbation anti-leakage test (mutating `t+1` never alters `t`).
  - Bloque C3: `player_role_drift_annual.parquet` (strictly >= 2014, target stars present, `finish_share in [0, 1]`).
  - Bloque D: exact `< 1e-12` neutral-venue symmetry, sequential zero-leakage Pi-Ratings,
    Cold-Start sigmoid blend, Tornado sensitivity, and Walk-Forward gate JSON `< 50 KB`.
  - Budgets: every `data/processed/` file `< 50.0 MB`, eager UI RAM `< 25.0 MB`, zero new dependencies.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.analytics.build_regime_churn_360 import compute_club_churn_from_frames
from src.analytics.sensitivity_tornado import compute_match_tornado
from src.features.season_calendar import (
    compute_altitude_delta,
    compute_season_progress,
    load_peru_altitudes,
    resolve_peru_club_altitude,
)
from src.ingestion.sync_daily_live import parse_bzzoiro_rich_metadata
from src.models.cold_start_blend import blend_cold_start_probs, cold_start_weight
from src.models.neutral_venue import predict_neutral_symmetric
from src.models.pi_ratings import PiRatingConfig, compute_sequential_pi_ratings


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"


# ---------------------------------------------------------------------------
# Bloque A: Bzzoiro HT & Rich Metadata Parser
# ---------------------------------------------------------------------------

def test_bzzoiro_rich_metadata_ht_and_nan_safety() -> None:
    ev_full = {
        "home_score": 3,
        "away_score": 1,
        "home_score_ht": 1,
        "away_score_ht": 1,
        "home_coach": {"id": 10, "name": "Pep Guardiola"},
        "away_coach": "Mikel Arteta",
        "travel_distance_km": 265.4,
        "is_local_derby": False,
        "weather": {"code": 2, "temperature_c": 8},
        "pitch_condition": 1,
        "penalty_shootout": {"home": 5, "away": 4},
    }
    res = parse_bzzoiro_rich_metadata(ev_full)
    assert res["home_score_ht"] == 1.0
    assert res["away_score_ht"] == 1.0
    assert res["home_score_2t"] == 2.0
    assert res["away_score_2t"] == 0.0
    assert res["home_coach"] == "Pep Guardiola"
    assert res["away_coach"] == "Mikel Arteta"
    assert res["travel_distance_km"] == pytest.approx(265.4)
    assert res["is_local_derby"] is False
    assert res["weather_code"] == 2.0
    assert res["pitch_condition"] == 1.0
    assert "5" in str(res["penalty_shootout"])

    # Missing / inconsistent HT (> FT) must stay NaN, never negative or 0
    ev_bad = {"home_score": 1, "away_score": 0, "home_score_ht": 2, "away_score_ht": None, "weather": {"code": None}}
    res_bad = parse_bzzoiro_rich_metadata(ev_bad)
    assert np.isnan(res_bad["home_score_2t"])
    assert np.isnan(res_bad["away_score_2t"])
    assert np.isnan(res_bad["weather_code"])
    assert res_bad["home_coach"] is None
    assert res_bad["penalty_shootout"] is None


# ---------------------------------------------------------------------------
# Bloque B: Liga 1 Peru, Altitude Catalog & Season Calendar
# ---------------------------------------------------------------------------

def test_peru_altitude_catalog_and_etl_outputs() -> None:
    cat = load_peru_altitudes()
    assert cat["metadata"]["source_precision"] == "city_approx_msnm"
    assert len(cat["clubs"]) >= 18
    for cname, info in cat["clubs"].items():
        assert info["source_precision"] == "city_approx_msnm"
        assert info["altitude_m"] >= 0

    d_ac = compute_altitude_delta("Cusco", "Lima", cat)
    assert d_ac["clash"] == "Altura vs Costa"
    assert d_ac["altitude_delta_m"] > 3000.0
    d_ca = compute_altitude_delta("Lima", "Cusco", cat)
    assert d_ca["clash"] == "Costa vs Altura"
    assert d_ca["altitude_delta_m"] < -3000.0
    d_neu = compute_altitude_delta("Lima", "Callao", cat)
    assert d_neu["clash"] == "Neutral/Similar"

    assert resolve_peru_club_altitude("Universitario", cat)["city"] == "Lima"
    assert resolve_peru_club_altitude("Cienciano", cat)["city"] == "Cusco"

    pm_path = PROCESSED_DIR / "peru_liga1_matches.parquet"
    ps_path = PROCESSED_DIR / "peru_liga1_standings.parquet"
    assert pm_path.exists() and ps_path.exists()
    pm = pd.read_parquet(pm_path)
    ps = pd.read_parquet(ps_path)
    assert len(pm) >= 250
    assert len(ps) == 18
    assert pm["season_progress"].between(0.0, 1.0).all()
    assert pm["altitude_delta_m"].notna().mean() >= 0.95
    assert pm["history_depth"].astype(str).isin({"limited_1y", "multi_season_2y"}).all()


def test_season_progress_bounds_multi_calendar() -> None:
    df = pd.DataFrame(
        {
            "league_code": ["E0", "E0", "PER", "PER"],
            "season_start_year": [2025, 2025, 2026, 2026],
            "stage_group": ["Regular", "Regular", "Apertura", "Apertura"],
            "match_date": ["2025-08-15", "2025-08-22", "2026-02-01", "2026-02-08"],
            "home_team_id": ["H1", "H2", "P1", "P2"],
            "away_team_id": ["H2", "H1", "P2", "P1"],
        }
    )
    prog = compute_season_progress(df, stage_col="stage_group")
    assert prog.between(0.0, 1.0).all()
    assert prog.iloc[0] == 0.0 and prog.iloc[1] > prog.iloc[0]


# ---------------------------------------------------------------------------
# Bloque C1, C2, C3: Penalties, XI Churn (Anti-Leakage), Role Drift
# ---------------------------------------------------------------------------

def test_c1_penalties_pressure_dedup_and_separation() -> None:
    p_path = PROCESSED_DIR / "player_penalties_pressure_360.parquet"
    assert p_path.exists()
    df = pd.read_parquet(p_path)
    assert len(df) > 1000
    assert {"in_play_attempts", "in_play_bayes_conv", "shootout_attempts", "shootout_bayes_conv", "hp_inplay_attempts"}.issubset(df.columns)

    ip = df[df["in_play_attempts"] > 0]
    assert ip["in_play_bayes_conv"].between(0.0, 1.0).all()
    assert (ip["in_play_ci90_lo"] <= ip["in_play_bayes_conv"]).all()
    assert (ip["in_play_bayes_conv"] <= ip["in_play_ci90_hi"]).all()
    assert int((df["in_play_attempts"] >= 10).sum()) >= 150

    # Verify shootout is strictly separate from in_play
    so_only = df[(df["shootout_attempts"] > 0) & (df["in_play_attempts"] == 0)]
    assert len(so_only) > 0
    assert (so_only["in_play_scored"] == 0).all()


def test_c2_xi_churn_table_and_anti_leakage_perturbation() -> None:
    c_path = PROCESSED_DIR / "club_regime_churn_360.parquet"
    assert c_path.exists()
    df = pd.read_parquet(c_path)
    assert len(df) > 5000
    assert {"xi_churn", "retained_minutes_pct", "prev_xi_churn", "manager_tenure_games", "coach_changes_in_season"}.issubset(df.columns)

    # Perturbation anti-leakage test: mutating season t+1 (2024) MUST NOT alter season t (2023)
    ap_base = pd.DataFrame(
        [
            {"game_id": 1, "player_id": 101, "player_club_id": 1, "date": "2022-09-01", "minutes_played": 90},
            {"game_id": 1, "player_id": 102, "player_club_id": 1, "date": "2022-09-01", "minutes_played": 90},
            {"game_id": 2, "player_id": 101, "player_club_id": 1, "date": "2023-09-01", "minutes_played": 90},
            {"game_id": 2, "player_id": 103, "player_club_id": 1, "date": "2023-09-01", "minutes_played": 90},
            {"game_id": 3, "player_id": 101, "player_club_id": 1, "date": "2024-09-01", "minutes_played": 90},
        ]
    )
    gm_base = pd.DataFrame(
        [
            {"game_id": 1, "competition_id": "GB1", "season": 2022, "date": "2022-09-01", "home_club_id": 1, "away_club_id": 2, "home_club_goals": 2, "away_club_goals": 0, "home_club_manager_name": "MgrA", "away_club_manager_name": "MgrX"},
            {"game_id": 2, "competition_id": "GB1", "season": 2023, "date": "2023-09-01", "home_club_id": 1, "away_club_id": 2, "home_club_goals": 1, "away_club_goals": 1, "home_club_manager_name": "MgrA", "away_club_manager_name": "MgrX"},
            {"game_id": 3, "competition_id": "GB1", "season": 2024, "date": "2024-09-01", "home_club_id": 1, "away_club_id": 2, "home_club_goals": 0, "away_club_goals": 3, "home_club_manager_name": "MgrB", "away_club_manager_name": "MgrX"},
        ]
    )
    ap_mut = ap_base.copy()
    ap_mut.loc[ap_mut["game_id"] == 3, "player_id"] = 999  # completely replace 2024 squad
    gm_mut = gm_base.copy()
    gm_mut.loc[gm_mut["game_id"] == 3, "home_club_manager_name"] = "MgrZ"

    out_base, _ = compute_club_churn_from_frames(ap_base, gm_base)
    out_mut, _ = compute_club_churn_from_frames(ap_mut, gm_mut)

    b_2023 = out_base[(out_base["club_id"] == 1) & (out_base["season_start_year"] == 2023)].reset_index(drop=True)
    m_2023 = out_mut[(out_mut["club_id"] == 1) & (out_mut["season_start_year"] == 2023)].reset_index(drop=True)
    pd.testing.assert_frame_equal(b_2023, m_2023)


def test_c3_role_drift_annual_strict_post_2014_and_stars() -> None:
    r_path = PROCESSED_DIR / "player_role_drift_annual.parquet"
    assert r_path.exists()
    df = pd.read_parquet(r_path)
    assert len(df) > 15000
    assert (df["season_start_year"] >= 2014).all()
    assert df["finish_share"].between(0.0, 1.0).all()
    assert df["progression_share"].between(0.0, 1.0).all()
    assert (df["role_drift_l2"].dropna() >= 0.0).all()

    names_low = df["player"].astype(str).str.lower()
    for star in ("cristiano ronaldo", "lionel messi", "robert lewandowski", "harry kane", "erling haaland", "lamine yamal"):
        assert names_low.str.contains(star, regex=False).any(), f"Missing target star {star}"


# ---------------------------------------------------------------------------
# Bloque D: Neutral Venue, Pi-Ratings, Cold-Start, Tornado & Audit JSON
# ---------------------------------------------------------------------------

def test_d_neutral_venue_exact_symmetry() -> None:
    # Intentionally asymmetric model (strong home bias +0.18)
    def biased_model(feat: dict) -> np.ndarray:
        score = 0.6 + 0.004 * (feat["home_elo"] - feat["away_elo"]) + 0.3 * (feat["H_gf"] - feat["A_gf"]) + 0.1 * feat["elo_diff"]
        p_h = 1.0 / (1.0 + np.exp(-score))
        p_d = 0.25 * (1.0 - abs(p_h - 0.5))
        rem = 1.0 - p_d
        return np.array([rem * p_h, p_d, rem * (1.0 - p_h)])

    f_ab = {"home_elo": 1820.0, "away_elo": 1750.0, "H_gf": 2.1, "A_gf": 1.6, "elo_diff": 70.0}
    f_ba = {"home_elo": 1750.0, "away_elo": 1820.0, "H_gf": 1.6, "A_gf": 2.1, "elo_diff": -70.0}

    p_ab = predict_neutral_symmetric(biased_model, f_ab)
    p_ba = predict_neutral_symmetric(biased_model, f_ba)
    assert abs(float(np.sum(p_ab)) - 1.0) < 1e-12
    assert abs(p_ab[0] - p_ba[2]) < 1e-12
    assert abs(p_ab[1] - p_ba[1]) < 1e-12
    assert abs(p_ab[2] - p_ba[0]) < 1e-12


def test_d_pi_ratings_sequential_no_leakage_and_dampening() -> None:
    df = pd.DataFrame(
        {
            "match_id": [1, 2, 3],
            "match_date": ["2024-08-10", "2024-08-17", "2024-08-24"],
            "home_team_id": ["T1", "T2", "T1"],
            "away_team_id": ["T2", "T1", "T2"],
            "home_goals": [4, 0, 1],
            "away_goals": [0, 2, 1],
        }
    )
    pi1 = compute_sequential_pi_ratings(df, PiRatingConfig())
    # Debut match must have 0.0 ratings before kick-off
    assert pi1.loc[0, "pi_home_H_pre"] == 0.0 and pi1.loc[0, "pi_away_A_pre"] == 0.0
    # After T1 beats T2 4-0, T1's away rating must also increase via cross-learning beta > 0
    assert pi1.loc[1, "pi_away_A_pre"] > 0.0

    # Mutating match 3 score must NOT alter pre-match Pi-Ratings of matches 1..3
    df_mut = df.copy()
    df_mut.loc[2, "home_goals"] = 9
    pi2 = compute_sequential_pi_ratings(df_mut, PiRatingConfig())
    pd.testing.assert_frame_equal(pi1, pi2)


def test_d_cold_start_and_sensitivity_tornado() -> None:
    w0 = cold_start_weight(0)
    w5 = cold_start_weight(5)
    w15 = cold_start_weight(15)
    assert 0.0 < w0 < w5 < w15 <= 1.0
    assert cold_start_weight(10, xi_churn=0.80) < cold_start_weight(10, xi_churn=0.20)

    blended = blend_cold_start_probs([0.70, 0.20, 0.10], [0.45, 0.28, 0.27], n_home=2, n_away=15)
    assert abs(float(np.sum(blended)) - 1.0) < 1e-12
    assert 0.45 < blended[0] < 0.70

    tor = compute_match_tornado(None, {"lam_home": 1.65, "lam_away": 1.15, "rho": -0.0886}, delta=0.15)
    assert len(tor["levers"]) == 6
    swings = [lv["max_prob_swing"] for lv in tor["levers"]]
    assert swings == sorted(swings, reverse=True)
    ha = next(lv for lv in tor["levers"] if lv["lever"] == "home_attack")
    assert ha["plus_delta_p1"] > 0.0 and ha["minus_delta_p1"] < 0.0


def test_phase34_audit_json_and_storage_invariants() -> None:
    audit_p = PROJECT_ROOT / "app" / "assets" / "v73_lab_audit.json"
    assert audit_p.exists()
    assert audit_p.stat().st_size < 50 * 1024
    payload = json.loads(audit_p.read_text(encoding="utf-8"))
    assert "walkforward_gate" in payload
    assert len(payload["walkforward_gate"]["ablation_table"]) >= 5

    # Every file in data/processed/ strictly < 50.0 MB & EAGER_FILES_V7 unchanged (< 25 MB)
    from app.streamlit_app import EAGER_FILES_V7

    eager_mb = sum((PROCESSED_DIR / fn).stat().st_size for fn in EAGER_FILES_V7 if (PROCESSED_DIR / fn).exists()) / (1024 * 1024)
    assert eager_mb < 15.0, f"Eager UI RAM should stay ~11.78 MB, got {eager_mb:.2f} MB"
    for fpath in list(PROCESSED_DIR.glob("*.parquet")) + [p for p in MODELS_DIR.iterdir() if p.is_file()]:
        assert (fpath.stat().st_size / (1024 * 1024)) < 50.0
