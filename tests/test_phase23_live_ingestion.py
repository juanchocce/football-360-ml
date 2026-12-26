"""Phase 23 Automated Security, Cloud Budget, Crosswalk & Mocked Live Ingestion Tests.

All HTTP calls in unit/integration tests are strictly mocked — ZERO external API quota is consumed.
"""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.ingestion.paths import APP_ASSETS_DIR, INTERIM_DIR, MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT, resolve_matches_canonical_path
from src.ingestion.sync_daily_live import (
    BZZOIRO_BASE_URL,
    ESPN_HOSTS,
    FD_BASE_URL,
    PITCH_BASE_URL,
    espn_get_single_day_scoreboard,
    rescale_pitchapi_shot_coords,
    run_incremental_sync,
    safe_float,
    select_fd_benchmark_odds,
)


# ---------------------------------------------------------------------------
# 1. Security, Token Hygiene & Cloud Budget Tests
# ---------------------------------------------------------------------------

def test_gitignore_and_secret_hygiene() -> None:
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert "API/" in gitignore, "API/ must be excluded in .gitignore"
    assert ".env" in gitignore, ".env must be excluded in .gitignore"
    assert "!.env.example" in gitignore, ".env.example must be explicitly un-ignored"

    env_example = PROJECT_ROOT / ".env.example"
    assert env_example.exists(), ".env.example template must exist"
    ex_text = env_example.read_text(encoding="utf-8")
    assert "PITCHAPI_API_KEY=" in ex_text
    assert "BZZOIRO_API_TOKEN=" in ex_text
    # Ensure no real PitchAPI live token or 40-char hex Bzzoiro token is leaked in .env.example or status JSON
    assert not re.search(r"pk_live_[A-Za-z0-9_-]{20,}", ex_text), "Real PitchAPI key detected in .env.example!"
    assert not re.search(r"[0-9a-f]{40}", ex_text), "Real Bzzoiro hex token detected in .env.example!"

    status_path = APP_ASSETS_DIR / "live_sync_status.json"
    assert status_path.exists(), "app/assets/live_sync_status.json must exist"
    status_text = status_path.read_text(encoding="utf-8")
    assert not re.search(r"pk_live_[A-Za-z0-9_-]{20,}", status_text), "PitchAPI key leaked in live_sync_status.json!"
    assert not re.search(r"[0-9a-f]{40}", status_text), "Bzzoiro token leaked in live_sync_status.json!"

    # Ensure zero hardcoded secrets or OS paths in Phase 23 modules
    for rel in (
        "src/ingestion/paths.py",
        "src/ingestion/reingest_2627_base.py",
        "src/ingestion/build_id_crosswalk.py",
        "src/ingestion/sync_daily_live.py",
    ):
        code = (PROJECT_ROOT / rel).read_text(encoding="utf-8")
        assert "C:\\" not in code and "/Users/" not in code and "/home/" not in code
        assert not re.search(r"pk_live_[A-Za-z0-9_-]{20,}", code), f"Hardcoded PitchAPI key in {rel}"
        assert not re.search(r"[0-9a-f]{40}", code), f"Hardcoded Bzzoiro token in {rel}"


def test_cloud_budget_under_45mb_and_canonical_relocated() -> None:
    assert not (PROCESSED_DIR / "matches_canonical.parquet").exists(), (
        "matches_canonical.parquet must be relocated out of data/processed/ to free cloud budget"
    )
    mc_path = resolve_matches_canonical_path()
    assert mc_path.exists() and mc_path.parent == INTERIM_DIR

    proc_mb = sum(p.stat().st_size for p in PROCESSED_DIR.glob("*.parquet")) / (1024 * 1024)
    models_mb = sum(p.stat().st_size for p in MODELS_DIR.rglob("*") if p.is_file()) / (1024 * 1024)
    total_mb = proc_mb + models_mb
    assert total_mb <= 45.0, f"Cloud budget data/processed/ + models/ is {total_mb:.2f} MB > 45.00 MB"


# ---------------------------------------------------------------------------
# 2. Re-ingestion 2026/27 & Crosswalk Integrity Tests
# ---------------------------------------------------------------------------

def test_reingested_2627_canonical_matches_and_no_pinnacle_post_cutoff() -> None:
    mc = pd.read_parquet(
        resolve_matches_canonical_path(),
        columns=["match_id", "match_date", "home_team_id", "away_team_id", "season_start_year", "odds_source_close"],
    )
    assert len(mc) >= 303_000, f"Expected >= 303,000 matches after 2026/27 re-ingestion, got {len(mc)}"
    assert mc["match_id"].is_unique
    max_dt = pd.to_datetime(mc["match_date"], utc=True).max()
    assert max_dt >= pd.Timestamp("2026-12-20", tz="UTC"), f"Expected max_date >= 2026-12-20, got {max_dt}"

    # Verify newly added December 2026 rows never use Pinnacle as closing benchmark
    dec26 = mc[pd.to_datetime(mc["match_date"], utc=True) >= pd.Timestamp("2026-12-05", tz="UTC")]
    assert len(dec26) > 400, f"Expected > 400 newly ingested Dec 2026 rows, got {len(dec26)}"
    pin_used = dec26["odds_source_close"].astype(str).str.contains("pinnacle", case=False, na=False).sum()
    assert int(pin_used) == 0, f"Pinnacle must be ignored post-2025-07-23, found {pin_used} rows"


def test_id_crosswalk_parquet_coverage_and_format() -> None:
    xw_path = PROCESSED_DIR / "id_crosswalk.parquet"
    assert xw_path.exists() and xw_path.stat().st_size > 0
    xw = pd.read_parquet(xw_path)

    expected_leagues = {"E0", "SP1", "I1", "D1", "F1", "UCL", "KSA", "PER", "USA", "BRA"}
    assert expected_leagues.issubset(set(xw["league_code"].unique())), (
        f"Missing target leagues: {expected_leagues - set(xw['league_code'].unique())}"
    )

    assert xw["pitchapi_team_id"].notna().mean() >= 0.95
    assert xw["bzzoiro_team_id"].notna().mean() >= 0.95
    assert xw["espn_team_id"].notna().mean() >= 0.95

    pitch_ids = xw["pitchapi_team_id"].dropna().astype(str)
    assert pitch_ids.str.startswith("t_").all(), "PitchAPI team IDs must carry t_ prefix"

    logos = xw["bzzoiro_logo_url"].dropna().astype(str)
    assert logos.str.match(r"^https://sports\.bzzoiro\.com/img/team/\d+/\?bg=transparent$").all()


# ---------------------------------------------------------------------------
# 3. Unit Tests for Anti-Block, Coordinate Scaling, Null Semantics & Odds Rules
# ---------------------------------------------------------------------------

def test_pitchapi_coordinate_rescaling_and_null_as_nan() -> None:
    assert rescale_pitchapi_shot_coords(105.0, 68.0) == (1.0, 1.0)
    assert rescale_pitchapi_shot_coords(52.5, 34.0) == (0.5, 0.5)

    nx, ny = rescale_pitchapi_shot_coords(None, 34.0)
    assert math.isnan(nx) and ny == 0.5

    assert math.isnan(safe_float(None))
    assert math.isnan(safe_float(""))
    assert math.isnan(safe_float("null"))
    assert safe_float(0.0) == 0.0


def test_football_data_post_2025_07_23_ignores_pinnacle() -> None:
    row = {
        "PSCH": "1.20", "PSCD": "6.00", "PSCA": "12.00",  # Stale Pinnacle (must be ignored!)
        "AvgCH": "2.00", "AvgCD": "3.50", "AvgCA": "3.80",
        "BFECH": "2.04", "BFECD": "3.55", "BFECA": "3.90",
        "MaxCH": "2.10", "MaxCD": "3.60", "MaxCA": "4.00",
    }
    res = select_fd_benchmark_odds(row, match_date=pd.Timestamp("2026-12-26", tz="UTC"))
    assert res["odds_source"] == "fd_avg"
    assert res["odds_consensus_H"] == pytest.approx(2.00)
    assert (res["prob_consensus_H"] + res["prob_consensus_D"] + res["prob_consensus_A"]) == pytest.approx(1.0, abs=1e-6)

    # Without Avg, must fall back to BFE (still ignoring Pinnacle!)
    row_no_avg = {k: v for k, v in row.items() if not k.startswith("Avg")}
    res2 = select_fd_benchmark_odds(row_no_avg, match_date=pd.Timestamp("2026-12-26", tz="UTC"))
    assert res2["odds_source"] == "fd_bfe"
    assert res2["odds_consensus_H"] == pytest.approx(2.04)


class _MockResponse:
    def __init__(self, status_code: int = 200, json_data: Any = None, text: str = "", headers: dict[str, str] | None = None):
        self.status_code = status_code
        self._json_data = json_data
        self.text = text if text else (json.dumps(json_data) if json_data is not None else "")
        self.content = self.text.encode("utf-8")
        self.headers = headers or {}

    def json(self) -> Any:
        return self._json_data


class _MockSession:
    def __init__(self, responder):
        self.responder = responder
        self.headers: dict[str, str] = {"User-Agent": "python-requests/2.34.2"}
        self.calls: list[tuple[str, dict[str, Any] | None, dict[str, str] | None]] = []

    def get(self, url: str, params: dict[str, Any] | None = None, headers: dict[str, str] | None = None, timeout: int = 15):
        self.calls.append((url, params, headers))
        return self.responder(url, params or {}, headers or {}, dict(self.headers))


def test_espn_single_day_enforcement_no_chrome_ua_and_403_fallback() -> None:
    # 1) Reject date ranges immediately
    with pytest.raises(ValueError, match="single-day YYYYMMDD"):
        espn_get_single_day_scoreboard("ksa.1", "20261220-20261225")

    # 2) Simulate 403 on site.api.espn.com -> automatic fallback to site.web.api.espn.com
    #    and verify Chrome User-Agent is stripped
    def responder(url: str, params: dict[str, Any], headers: dict[str, str], sess_headers: dict[str, str]):
        assert "chrome" not in sess_headers.get("User-Agent", "").lower()
        assert params.get("dates") == "20261226"
        if url.startswith(ESPN_HOSTS[0]):
            return _MockResponse(status_code=403)
        if url.startswith(ESPN_HOSTS[1]):
            return _MockResponse(status_code=200, json_data={"events": []})
        return _MockResponse(status_code=500)

    sess = _MockSession(responder)
    sess.headers["User-Agent"] = "Mozilla/5.0 Chrome/120.0"
    telemetry = {"espn": {"calls_made": 0, "host_used": None, "fallback_triggered": False}}
    data = espn_get_single_day_scoreboard("ksa.1", "20261226", session=sess, telemetry=telemetry)
    assert data == {"events": []}
    assert telemetry["espn"]["fallback_triggered"] is True
    assert telemetry["espn"]["host_used"] == ESPN_HOSTS[1]
    assert telemetry["espn"]["calls_made"] == 2


# ---------------------------------------------------------------------------
# 4. End-to-End Mocked Incremental Sync + 30-min Cooldown Test
# ---------------------------------------------------------------------------

def test_run_incremental_sync_mocked_and_cooldown(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PITCHAPI_API_KEY", "test_pitch_key")
    monkeypatch.setenv("BZZOIRO_API_TOKEN", "test_bzz_token")

    proc_dir = tmp_path / "processed"
    ast_dir = tmp_path / "assets"
    proc_dir.mkdir(parents=True, exist_ok=True)
    ast_dir.mkdir(parents=True, exist_ok=True)

    # Minimal crosswalk & local canonical max date (2026-12-24 -> yesterday 2026-12-25 is 1-day delta)
    pd.DataFrame([
        {
            "canonical_team_id": "ENG_arsenal", "canonical_team_name": "Arsenal",
            "country_code": "ENG", "league_code": "E0", "league_name": "Premier League",
            "is_top5_eu": True, "fd_league_code": "E0", "fd_team_name": "Arsenal",
            "pitchapi_league_id": "l_4WFCIZ", "pitchapi_season": "2026/2027",
            "pitchapi_team_id": "t_ars001", "pitchapi_team_name": "Arsenal",
            "bzzoiro_league_id": 1, "bzzoiro_team_id": 18, "bzzoiro_team_name": "Arsenal",
            "bzzoiro_logo_url": "https://sports.bzzoiro.com/img/team/18/?bg=transparent",
            "espn_league_slug": "eng.1", "espn_team_id": "359", "espn_team_slug": "eng.arsenal", "espn_team_name": "Arsenal",
            "match_confidence": "high",
        },
        {
            "canonical_team_id": "ENG_chelsea", "canonical_team_name": "Chelsea",
            "country_code": "ENG", "league_code": "E0", "league_name": "Premier League",
            "is_top5_eu": True, "fd_league_code": "E0", "fd_team_name": "Chelsea",
            "pitchapi_league_id": "l_4WFCIZ", "pitchapi_season": "2026/2027",
            "pitchapi_team_id": "t_che002", "pitchapi_team_name": "Chelsea",
            "bzzoiro_league_id": 1, "bzzoiro_team_id": 22, "bzzoiro_team_name": "Chelsea",
            "bzzoiro_logo_url": "https://sports.bzzoiro.com/img/team/22/?bg=transparent",
            "espn_league_slug": "eng.1", "espn_team_id": "363", "espn_team_slug": "eng.chelsea", "espn_team_name": "Chelsea",
            "match_confidence": "high",
        },
    ]).to_parquet(proc_dir / "id_crosswalk.parquet", index=False)

    mc_mock = tmp_path / "matches_canonical.parquet"
    pd.DataFrame({"match_date": [pd.Timestamp("2026-12-24", tz="UTC")]}).to_parquet(mc_mock, index=False)

    def responder(url: str, params: dict[str, Any], headers: dict[str, str], sess_headers: dict[str, str]):
        # PitchAPI mocks
        if url.startswith(f"{PITCH_BASE_URL}/v1/date/2026-12-25") and params.get("status") == "played":
            assert headers.get("X-API-KEY") == "test_pitch_key"
            return _MockResponse(
                200,
                {
                    "data": {
                        "matches": [{
                            "id": "m_past01",
                            "league": {"id": "l_4WFCIZ", "name": "Premier League"},
                            "home_team": {"id": "t_ars001", "name": "Arsenal"},
                            "away_team": {"id": "t_che002", "name": "Chelsea"},
                            "time_utc": "2026-12-25T15:00:00Z",
                            "status": "finished",
                            "score_home": 2,
                            "score_away": 1,
                        }]
                    }
                },
                headers={"X-Quota-Limit": "15000", "X-Quota-Remaining": "14990"},
            )
        if url == f"{PITCH_BASE_URL}/v1/matches/m_past01/advanced":
            return _MockResponse(200, {
                "data": {
                    "teams": [
                        {
                            "team": {"id": "t_ars001"},
                            "possession_value": {"xt_total": 1.45, "vaep_total": 2.10},
                            "defending": {"ppda": 9.5},
                            "territory": {"field_tilt": 61.2},
                        },
                        {
                            "team": {"id": "t_che002"},
                            "possession_value": {"xt_total": None, "vaep_total": 0.85},  # null must stay NaN!
                            "defending": {"ppda": 13.4},
                            "territory": {"field_tilt": 38.8},
                        },
                    ]
                }
            })
        if url == f"{PITCH_BASE_URL}/v1/matches/m_past01/shots":
            return _MockResponse(200, {
                "data": {
                    "periods": [{
                        "period": "FirstHalf",
                        "shots": [
                            {"team_id": "t_ars001", "x": 94.5, "y": 34.0, "expected_goals": 0.76},
                            {"team_id": "t_che002", "x": 84.0, "y": 17.0, "expected_goals": 0.12},
                        ],
                    }]
                }
            })
        if url.startswith(f"{PITCH_BASE_URL}/v1/date/2026-12-26") and params.get("status") == "upcoming":
            return _MockResponse(200, {
                "data": {
                    "matches": [{
                        "id": "m_up0001",
                        "league": {"id": "l_4WFCIZ", "name": "Premier League"},
                        "home_team": {"id": "t_ars001", "name": "Arsenal"},
                        "away_team": {"id": "t_che002", "name": "Chelsea"},
                        "time_utc": "2026-12-26T17:30:00Z",
                        "status": "not_started",
                        "score_home": None,
                        "score_away": None,
                    }]
                }
            })
        if url == f"{PITCH_BASE_URL}/v1/matches/m_up0001/lineups":
            return _MockResponse(200, {
                "data": {
                    "home": {"formation": "4-3-3", "confirmed": False, "starters": [{"name": "Bukayo Saka"}]},
                    "away": {"formation": "4-2-3-1", "confirmed": True, "starters": [{"name": "Cole Palmer"}]},
                }
            })
        if url.startswith(PITCH_BASE_URL):
            return _MockResponse(200, {"data": {"matches": []}})

        # Bzzoiro v2 mocks (verify Token header & 403 /odds/best/ fallback)
        if url.startswith(BZZOIRO_BASE_URL):
            assert headers.get("Authorization") == "Token test_bzz_token"
            if "/odds/best/" in url:
                return _MockResponse(403, {"code": "bookmakers_not_entitled"})
            if "/standings/" in url:
                return _MockResponse(200, {"season": {"name": "Premier League 26/27"}, "standings": [{"team_id": 18}]})
            if "/events/99001/odds/" in url:
                return _MockResponse(200, {"odds": {"home_win": 1.85, "draw": 3.60, "away_win": 4.20}})
            if "/events/" in url:
                return _MockResponse(200, {
                    "results": [{
                        "id": 99001, "league_id": 1, "home_team_id": 18, "home_team": "Arsenal",
                        "away_team_id": 22, "away_team": "Chelsea",
                        "event_date": "2026-12-26T17:30:00+00:00", "status": "notstarted",
                        "stage": "regular-season", "round_label": "Regular season · Matchday 18",
                    }]
                })
            return _MockResponse(200, {"results": []})

        # Football-Data mocks
        if url == f"{FD_BASE_URL}/fixtures.csv":
            csv_txt = (
                "Div,Date,Time,HomeTeam,AwayTeam,PSH,PSD,PSA,AvgH,AvgD,AvgA,MaxH,MaxD,MaxA,BFEH,BFED,BFEA\n"
                "E0,26/12/2026,17:30,Arsenal,Chelsea,1.10,9.00,15.00,1.82,3.65,4.30,1.90,3.80,4.50,1.86,3.75,4.40\n"
            )
            return _MockResponse(200, text=csv_txt)
        if url.startswith(FD_BASE_URL):
            return _MockResponse(200, text="Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR\n")

        # ESPN & ClubElo mocks
        if "espn.com" in url:
            assert "-" not in str(params.get("dates", ""))
            return _MockResponse(200, {"events": []})
        if "clubelo.com" in url:
            return _MockResponse(200, text="Rank,Club,Country,Level,Elo,From,To\n1,Arsenal,ENG,1,1995.2,2026-12-25,2026-12-25\n")
        return _MockResponse(404)

    mock_sess = _MockSession(responder)
    now_t0 = datetime(2026, 12, 26, 12, 0, 0, tzinfo=timezone.utc)
    res1 = run_incremental_sync(
        days_ahead=3,
        force=False,
        now_utc=now_t0,
        session=mock_sess,  # type: ignore[arg-type]
        processed_dir=proc_dir,
        assets_dir=ast_dir,
        matches_canonical_path=mc_mock,
    )
    assert res1["status"] == "ok"
    assert res1["skipped_due_to_cooldown"] is False
    assert res1["recent_results_count"] == 1
    assert res1["upcoming_fixtures_count"] == 1
    assert res1["quota"]["bzzoiro"]["odds_mode"] == "consensus_fallback_free_tier"
    assert res1["quota"]["clubelo"]["status"] == "ok"

    recent_df = pd.read_parquet(proc_dir / "live_recent_results_2627.parquet")
    assert len(recent_df) == 1
    assert recent_df.loc[0, "home_xg"] == pytest.approx(0.76)
    assert recent_df.loc[0, "home_xt"] == pytest.approx(1.45)
    assert pd.isna(recent_df.loc[0, "away_xt"]), "Null xT from PitchAPI must remain NaN, never 0"
    assert recent_df.loc[0, "home_avg_shot_x_norm"] == pytest.approx(94.5 / 105.0, abs=1e-4)
    assert recent_df.loc[0, "home_avg_shot_y_norm"] == pytest.approx(34.0 / 68.0, abs=1e-4)

    upcoming_df = pd.read_parquet(proc_dir / "live_upcoming_fixtures.parquet")
    assert len(upcoming_df) == 1
    assert upcoming_df.loc[0, "odds_source"] == "fd_avg"
    assert upcoming_df.loc[0, "odds_consensus_H"] == pytest.approx(1.82)
    assert upcoming_df.loc[0, "odds_bzzoiro_H"] == pytest.approx(1.85)
    assert upcoming_df.loc[0, "home_lineup_status"] == "predicted"
    assert upcoming_df.loc[0, "away_lineup_status"] == "confirmed"
    assert int(upcoming_df.loc[0, "bzzoiro_home_team_id"]) == 18
    assert upcoming_df.loc[0, "bzzoiro_home_logo_url"] == "https://sports.bzzoiro.com/img/team/18/?bg=transparent"

    # Cooldown check: 10 minutes later with force=False must make ZERO HTTP calls
    calls_before = len(mock_sess.calls)
    res2 = run_incremental_sync(
        days_ahead=3,
        force=False,
        now_utc=datetime(2026, 12, 26, 12, 10, 0, tzinfo=timezone.utc),
        session=mock_sess,  # type: ignore[arg-type]
        processed_dir=proc_dir,
        assets_dir=ast_dir,
        matches_canonical_path=mc_mock,
    )
    assert res2["skipped_due_to_cooldown"] is True
    assert len(mock_sess.calls) == calls_before, "Cooldown must prevent any HTTP calls!"

    # Force bypasses cooldown
    res3 = run_incremental_sync(
        days_ahead=3,
        force=True,
        now_utc=datetime(2026, 12, 26, 12, 10, 0, tzinfo=timezone.utc),
        session=mock_sess,  # type: ignore[arg-type]
        processed_dir=proc_dir,
        assets_dir=ast_dir,
        matches_canonical_path=mc_mock,
    )
    assert res3["skipped_due_to_cooldown"] is False
    assert len(mock_sess.calls) > calls_before


# ---------------------------------------------------------------------------
# 5. Real December 2026 Synced Output Artifacts Verification
# ---------------------------------------------------------------------------

def test_real_december_2026_live_artifacts_valid() -> None:
    recent_p = PROCESSED_DIR / "live_recent_results_2627.parquet"
    upcoming_p = PROCESSED_DIR / "live_upcoming_fixtures.parquet"
    status_p = APP_ASSETS_DIR / "live_sync_status.json"

    assert recent_p.exists() and upcoming_p.exists() and status_p.exists()

    recent = pd.read_parquet(recent_p)
    upcoming = pd.read_parquet(upcoming_p)
    status = json.loads(status_p.read_text(encoding="utf-8"))

    assert status["status"] == "ok"
    assert status["cooldown_minutes"] == 30
    assert len(upcoming) > 0, "Expected populated upcoming fixtures for Dec 2026 / Jan 2027"

    # Shot coordinates strictly in [0, 1] wherever non-null
    for col in ("home_avg_shot_x_norm", "home_avg_shot_y_norm", "away_avg_shot_x_norm", "away_avg_shot_y_norm"):
        if col in recent.columns:
            valid = recent[col].dropna()
            if not valid.empty:
                assert valid.between(0.0, 1.0).all(), f"Out-of-bounds shot coordinate in {col}"

    # Upcoming consensus probabilities strictly sum to 1.0 wherever populated
    has_prob = upcoming["prob_consensus_H"].notna()
    if has_prob.any():
        sums = upcoming.loc[has_prob, ["prob_consensus_H", "prob_consensus_D", "prob_consensus_A"]].sum(axis=1)
        assert np.allclose(sums.to_numpy(), 1.0, atol=1e-5)
