"""Phase 28 Automated Verification Tests (100% Offline / Mocked APIs):
1. club_star_dependency_360.parquet (Gini/HHI, contrast Barcelona 11/12 & PSG 21/22 vs RM 16/17 & PSG 25/26).
2. player_teammate_synergy_360.parquet (Top-5 partners, shared minutes, ecosystem support & adaptability).
3. player_club_fit_matrix.parquet (5/10/15y/Histórico windows, honest style_data_basis).
4. club_style_vulnerability_360.parquet (per-club record vs 4 tactical styles).
5. Closed-Loop Predictions Ledger (emit -> settle -> hit-rate/Brier/Log-Loss), Canonical Append,
   Sequential Elo Update, and Quota-Guarded Resumable xG Backfiller (mocked).
6. Storage Budget (< 50 MB/file, <= 45 MB combined Cloud budget) & Cloud Portability.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ingestion.backfill_2627_xg import run_backfill_2627_xg
from src.ingestion.sync_daily_live import append_closed_results_to_canonical, update_team_elo_sequentially
from src.models.predict_upcoming_ranked import (
    MARKET_MODEL_VERSION,
    append_predictions_to_ledger,
    settle_predictions_ledger,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"


def test_club_star_dependency_and_real_squad_contrasts() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "club_star_dependency_360.parquet")
    assert len(df) >= 2_500
    valid_labels = {
        "Dependencia Extrema de Estrella",
        "Bicefalia / Tridente",
        "Bloque Equilibrado",
        "Equipo 100% Colectivo",
    }
    assert set(df["dependency_label"].astype(str).unique()).issubset(valid_labels)
    assert df["gini_ga"].between(0.0, 1.0).all()
    assert df["hhi_ga"].between(0.0, 1.0).all()
    assert df["top1_ga_share"].between(0.0, 100.0).all()

    def _get(kw: str, ssn: int) -> pd.Series:
        m = df[df["team_name"].astype(str).str.contains(kw, case=False, na=False) & (df["season_start_year"] == ssn)]
        assert len(m) >= 1, f"Missing contrast case {kw} {ssn}"
        return m.iloc[0]

    barca11 = _get("Barcelona", 2011)
    psg21 = _get("Paris Saint Germain", 2021)
    rm16 = _get("Real Madrid", 2016)
    psg25 = _get("Paris Saint Germain", 2025)

    assert barca11["dependency_label"] == "Dependencia Extrema de Estrella"
    assert float(barca11["top1_ga_share"]) > float(rm16["top1_ga_share"]) + 15.0
    assert float(psg21["gini_ga"]) > float(psg25["gini_ga"]) + 0.15
    assert psg25["dependency_label"] == "Equipo 100% Colectivo"


def test_player_teammate_synergy_and_adaptability() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "player_teammate_synergy_360.parquet")
    assert len(df) >= 20_000
    assert df["top5_partners"].notna().mean() >= 0.99
    assert (df["top1_partner_shared_min"] > 0).all()
    assert int(df["teammate_avg_xa_90"].notna().sum()) >= 15_000
    valid_adapt = df["ecosystem_adaptability_index"].dropna()
    assert len(valid_adapt) >= 10_000
    assert valid_adapt.between(0.0, 100.0).all()


def test_player_club_fit_windows_and_honest_style_basis() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "player_club_fit_matrix.parquet")
    assert len(df) >= 50_000
    assert set(df["window_label"].astype(str).unique()) == {"5 años", "10 años", "15 años", "Histórico"}
    assert set(df["style_data_basis"].astype(str).unique()) == {"optical_xg_ppda", "historical_gf_ga_proxy"}
    assert df["club_fit_score"].between(0.0, 100.0).all()

    # Honesty check: 15 años & Histórico MUST strictly be historical_gf_ga_proxy (never fake optical)
    for long_win in ("15 años", "Histórico"):
        sub = df[df["window_label"] == long_win]
        assert (sub["style_data_basis"] == "historical_gf_ga_proxy").all(), (
            f"Window {long_win} falsely labeled as optical_xg_ppda!"
        )
    # 5 años & 10 años must include real optical Top-5 clubs
    for short_win in ("5 años", "10 años"):
        sub = df[df["window_label"] == short_win]
        assert int((sub["style_data_basis"] == "optical_xg_ppda").sum()) > 10_000


def test_club_style_vulnerability_360_integrity() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "club_style_vulnerability_360.parquet")
    assert len(df) >= 400
    assert df["team_id"].nunique() >= 100
    assert set(df["opponent_style"].astype(str).unique()) == {
        "Posesión Dominante",
        "Gegenpressing Vertical",
        "Bloque Bajo Contragolpeador",
        "Juego Directo Físico",
    }
    rate_sum = df["win_rate"] + df["draw_rate"] + df["loss_rate"]
    assert np.allclose(rate_sum.to_numpy(), 1.0, atol=1e-2)
    for club in ("Real Madrid", "Barcelona", "Liverpool", "Inter", "Bayern Munich"):
        assert df["team_name"].astype(str).str.contains(club, case=False, na=False).any(), f"Missing club {club}"


def test_closed_loop_ledger_canonical_append_and_elo_update_offline(tmp_path: Path) -> None:
    ledger_path = tmp_path / "predictions_ledger.parquet"

    # 1. Emit 2 pre-match predictions
    preds = pd.DataFrame([
        {
            "match_date": "2026-12-26",
            "kickoff_utc": "2026-12-26T15:00:00Z",
            "league_code": "E0",
            "home_team_id": "ENG_arsenal",
            "away_team_id": "ENG_chelsea",
            "home_team_name": "Arsenal",
            "away_team_name": "Chelsea",
            "prob_1": 0.60, "prob_x": 0.25, "prob_2": 0.15,
            "prob_1x": 0.85, "prob_x2": 0.40,
            "prob_over25": 0.55, "prob_under25": 0.45,
            "prob_btts_yes": 0.52, "prob_btts_no": 0.48,
            "top1_market_label": "Doble Oportunidad 1X",
            "top1_prob": 0.85,
            "market_ranking_json": json.dumps([{"rank": 1, "market_key": "1X", "prob": 0.85}]),
            "predicted_at_utc": "2026-12-26T10:00:00Z",
        },
        {
            "match_date": "2026-12-26",
            "kickoff_utc": "2026-12-26T17:30:00Z",
            "league_code": "E0",
            "home_team_id": "ENG_liverpool",
            "away_team_id": "ENG_everton",
            "home_team_name": "Liverpool",
            "away_team_name": "Everton",
            "prob_1": 0.70, "prob_x": 0.20, "prob_2": 0.10,
            "prob_1x": 0.90, "prob_x2": 0.30,
            "prob_over25": 0.62, "prob_under25": 0.38,
            "prob_btts_yes": 0.50, "prob_btts_no": 0.50,
            "top1_market_label": "Local (1)",
            "top1_prob": 0.70,
            "market_ranking_json": json.dumps([{"rank": 1, "market_key": "1", "prob": 0.70}]),
            "predicted_at_utc": "2026-12-26T10:00:00Z",
        },
    ])
    l1 = append_predictions_to_ledger(preds, ledger_path)
    assert len(l1) == 2
    assert (l1["status"] == "pending").all()

    # 2. Settle against finished outcomes (Arsenal 2-1 Chelsea -> 1X HIT; Liverpool 0-1 Everton -> 1 MISS)
    recent = pd.DataFrame([
        {
            "match_date": "2026-12-26",
            "league_code": "E0",
            "home_team_id": "ENG_arsenal",
            "away_team_id": "ENG_chelsea",
            "home_team_name": "Arsenal",
            "away_team_name": "Chelsea",
            "home_goals": 2.0,
            "away_goals": 1.0,
            "home_xg": 2.1,
            "away_xg": 0.9,
            "home_ppda": 8.5,
            "away_ppda": 11.2,
            "prob_close_H": 0.58,
            "prob_close_D": 0.25,
            "prob_close_A": 0.17,
            "odds_source": "fd_avg",
        },
        {
            "match_date": "2026-12-26",
            "league_code": "E0",
            "home_team_id": "ENG_liverpool",
            "away_team_id": "ENG_everton",
            "home_team_name": "Liverpool",
            "away_team_name": "Everton",
            "home_goals": 0.0,
            "away_goals": 1.0,
            "home_xg": 1.8,
            "away_xg": 0.7,
            "home_ppda": 7.9,
            "away_ppda": 14.0,
            "prob_close_H": 0.68,
            "prob_close_D": 0.20,
            "prob_close_A": 0.12,
            "odds_source": "fd_avg",
        },
    ])
    l2, stats = settle_predictions_ledger(recent, ledger_path)
    assert stats["settled_now"] == 2
    assert stats["hit_rate_pct"] == 50.0
    assert (l2["status"] == "settled").all()
    assert l2["brier_score"].notna().all() and l2["log_loss"].notna().all()

    # Re-appending pre-match predictions MUST NOT overwrite already-settled rows
    l3 = append_predictions_to_ledger(preds, ledger_path)
    assert len(l3) == 2
    assert (l3["status"] == "settled").all()

    # 3. Canonical append + deduplication
    mc_path = tmp_path / "matches_canonical.parquet"
    pd.DataFrame([
        {
            "source_group": "fd_uk", "league_code": "E0", "season_start_year": 2026,
            "is_top5_eu": True, "match_date": pd.Timestamp("2026-12-20", tz="UTC"),
            "home_team_id": "ENG_arsenal", "away_team_id": "ENG_everton",
            "home_team_name": "Arsenal", "away_team_name": "Everton",
            "home_goals": 1, "away_goals": 0, "ftr": "H", "match_id": "M0",
            "home_xg": np.nan, "away_xg": np.nan, "home_ppda": np.nan, "away_ppda": np.nan,
            "has_xg": False, "prob_close_H": 0.6, "prob_close_D": 0.25, "prob_close_A": 0.15,
            "odds_source_close": "fd_avg",
        }
    ]).to_parquet(mc_path, index=False)

    res_app1 = append_closed_results_to_canonical(recent, mc_path)
    assert res_app1["appended"] == 2
    res_app2 = append_closed_results_to_canonical(recent, mc_path)
    assert res_app2["appended"] == 0
    mc_after = pd.read_parquet(mc_path)
    assert len(mc_after) == 3 and mc_after["match_id"].is_unique

    # 4. Sequential Elo update + idempotency
    elo_path = tmp_path / "team_elo_current.parquet"
    pd.DataFrame([
        {"team_id": "ENG_arsenal", "elo_current": 1750.0, "last_league_code": "E0", "last_season_start_year": 2026, "last_match_date": pd.Timestamp("2026-12-20", tz="UTC"), "matches_played": 16},
        {"team_id": "ENG_chelsea", "elo_current": 1680.0, "last_league_code": "E0", "last_season_start_year": 2026, "last_match_date": pd.Timestamp("2026-12-20", tz="UTC"), "matches_played": 16},
        {"team_id": "ENG_liverpool", "elo_current": 1780.0, "last_league_code": "E0", "last_season_start_year": 2026, "last_match_date": pd.Timestamp("2026-12-20", tz="UTC"), "matches_played": 16},
        {"team_id": "ENG_everton", "elo_current": 1560.0, "last_league_code": "E0", "last_season_start_year": 2026, "last_match_date": pd.Timestamp("2026-12-20", tz="UTC"), "matches_played": 16},
    ]).to_parquet(elo_path, index=False)

    u1 = update_team_elo_sequentially(recent, elo_path)
    assert u1 == 2
    elo_after = pd.read_parquet(elo_path).set_index("team_id")["elo_current"]
    assert float(elo_after["ENG_arsenal"]) > 1750.0
    assert float(elo_after["ENG_everton"]) > 1560.0
    assert float(elo_after["ENG_liverpool"]) < 1780.0
    # Idempotency check: re-running same recent results updates 0 matches
    u2 = update_team_elo_sequentially(recent, elo_path)
    assert u2 == 0


def test_backfill_2627_xg_quota_guard_and_resumable_checkpoint(tmp_path: Path, monkeypatch: Any) -> None:
    from src.ingestion.sync_daily_live import LEAGUE_BY_CODE

    monkeypatch.setenv("PITCHAPI_API_KEY", "test_mock_key")
    epl_pitch_id = LEAGUE_BY_CODE["E0"].pitchapi_league_id
    mc_path = tmp_path / "mc.parquet"
    ckpt_path = tmp_path / "ckpt.json"

    pd.DataFrame([
        {
            "match_id": "M1", "league_code": "E0", "season_start_year": 2026,
            "match_date": pd.Timestamp("2026-08-22", tz="UTC"),
            "home_team_id": "ENG_arsenal", "away_team_id": "ENG_chelsea",
            "home_xg": np.nan, "away_xg": np.nan, "home_ppda": np.nan, "away_ppda": np.nan, "has_xg": False,
        },
        {
            "match_id": "M2", "league_code": "E0", "season_start_year": 2026,
            "match_date": pd.Timestamp("2026-08-29", tz="UTC"),
            "home_team_id": "ENG_liverpool", "away_team_id": "ENG_everton",
            "home_xg": np.nan, "away_xg": np.nan, "home_ppda": np.nan, "away_ppda": np.nan, "has_xg": False,
        },
    ]).to_parquet(mc_path, index=False)

    class _FakeResp:
        def __init__(self, payload: dict[str, Any]) -> None:
            self.status_code = 200
            self._payload = payload
            self.headers = {"X-Quota-Limit": "15000", "X-Quota-Remaining": "14990"}

        def json(self) -> dict[str, Any]:
            return self._payload

    calls: list[str] = []

    class _FakeSession:
        def get(self, url: str, **kwargs: Any) -> _FakeResp:
            calls.append(url)
            if "/v1/date/2026-08-22" in url:
                return _FakeResp({"data": {"matches": [{"id": "pm1", "league": {"id": epl_pitch_id}, "home_team": {"id": "t1", "name": "Arsenal"}, "away_team": {"id": "t2", "name": "Chelsea"}}]}})
            if "/v1/date/2026-08-29" in url:
                return _FakeResp({"data": {"matches": [{"id": "pm2", "league": {"id": epl_pitch_id}, "home_team": {"id": "t3", "name": "Liverpool"}, "away_team": {"id": "t4", "name": "Everton"}}]}})
            if "pm1/advanced" in url:
                return _FakeResp({"data": {"teams": [{"team": {"id": "t1"}, "defending": {"ppda": 8.4}}, {"team": {"id": "t2"}, "defending": {"ppda": 11.7}}]}})
            if "pm1/shots" in url:
                return _FakeResp({"data": {"periods": [{"shots": [{"team_id": "t1", "expected_goals": 1.45, "x": 92, "y": 34}, {"team_id": "t2", "expected_goals": 0.85, "x": 85, "y": 30}]}]}})
            if "pm2/advanced" in url:
                return _FakeResp({"data": {"teams": [{"team": {"id": "t3"}, "defending": {"ppda": 7.8}}, {"team": {"id": "t4"}, "defending": {"ppda": 13.2}}]}})
            if "pm2/shots" in url:
                return _FakeResp({"data": {"periods": [{"shots": [{"team_id": "t3", "expected_goals": 2.10, "x": 94, "y": 35}, {"team_id": "t4", "expected_goals": 0.55, "x": 82, "y": 32}]}]}})
            return _FakeResp({})

    # Run 1 with hard cap = 3 requests (1 date + 2 match calls -> completes ONLY 2026-08-22!)
    r1 = run_backfill_2627_xg(max_requests=3, checkpoint_path=ckpt_path, matches_canonical_path=mc_path, session=_FakeSession())  # type: ignore[arg-type]
    assert r1["requests_used_this_run"] == 3
    assert r1["stopped_by_guard"] is True
    assert r1["rows_applied_to_canonical"] == 1
    assert r1["missing_top5_2627_after"] == 1

    # Run 2 resumes from checkpoint: skips 2026-08-22, fetches ONLY 2026-08-29!
    calls.clear()
    r2 = run_backfill_2627_xg(max_requests=5, checkpoint_path=ckpt_path, matches_canonical_path=mc_path, session=_FakeSession())  # type: ignore[arg-type]
    assert not any("2026-08-22" in u for u in calls), "Checkpoint failed to skip completed date!"
    assert r2["missing_top5_2627_after"] == 0


def test_phase28_storage_budget_and_cloud_portability() -> None:
    parquets = list(PROCESSED_DIR.glob("*.parquet"))
    max_mb = max(p.stat().st_size for p in parquets) / (1024 * 1024)
    proc_mb = sum(p.stat().st_size for p in parquets) / (1024 * 1024)
    mod_mb = sum(p.stat().st_size for p in MODELS_DIR.rglob("*") if p.is_file()) / (1024 * 1024)

    assert max_mb < 50.0, f"Max file {max_mb:.2f} MB >= 50 MB"
    assert (proc_mb + mod_mb) <= 45.0, f"Combined Cloud budget {proc_mb + mod_mb:.2f} MB > 45.0 MB"

    for rel in (
        "src/analytics/build_star_dependency_and_synergy.py",
        "src/analytics/build_club_fit_and_matchups.py",
        "src/ingestion/backfill_2627_xg.py",
    ):
        txt = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        assert "C:\\" not in txt and "/Users/" not in txt and "/home/" not in txt
