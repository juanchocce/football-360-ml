"""Incremental Multi-API Live Sync Pipeline (`src/ingestion/sync_daily_live.py`).

Executable CLI and importable module (`run_incremental_sync(days_ahead=7, force=False)`).
Enforces:
- 30-minute cooldown guard (unless `force=True`)
- API keys strictly loaded from `.env` or `os.getenv()` (never hardcoded or logged)
- PitchAPI: shot coordinates rescaled `x/105.0, y/68.0` -> `[0, 1]`; `null` kept as `NaN` (never `0`);
  `status=played` for past delta up to yesterday UTC and `status=upcoming` for next `days_ahead` days
- Bzzoiro v2: `Authorization: Token <TOKEN>`, `stage` filtering on cups/UCL (`league-phase`, `knockout`),
  standings fetch, and `/odds/best/` with automatic Free-tier fallback to `/events/{id}/odds/` on HTTP 403
- ESPN Hidden API: strictly single-day `?dates=YYYYMMDD` (NEVER date ranges), NO Chrome User-Agent,
  automatic 403 fallback (`site.api.espn.com` -> `site.web.api.espn.com` -> `partners.api.espn.com`)
- Football-Data: post-2025-07-23 ignores Pinnacle as benchmark and uses `Avg` / `BFE` / `Max`
- ClubElo daily rating fetch with non-fatal timeout fallback

Outputs:
- `data/processed/live_recent_results_2627.parquet`
- `data/processed/live_upcoming_fixtures.parquet`
- `app/assets/live_sync_status.json`
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

# Allow direct execution via `python src/ingestion/sync_daily_live.py`
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from src.features.elo_engine import HOME_ADVANTAGE_ELO, INITIAL_TIER_ELO, davidson_3way_probs, goal_margin_multiplier, k_factor_for_league
from src.ingestion.build_id_crosswalk import (
    ESPN_HOSTS,
    TARGET_LEAGUES,
    LeagueSpec,
    simplify_club_name,
)
from src.ingestion.entity_resolution import normalize_text
from src.ingestion.paths import (
    APP_ASSETS_DIR,
    INTERIM_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    resolve_matches_canonical_path,
)


COOLDOWN_MINUTES = 30
PITCH_LENGTH_M = 105.0
PITCH_WIDTH_M = 68.0
PINNACLE_CUTOFF_UTC = pd.Timestamp("2025-07-23", tz="UTC")

PITCH_BASE_URL = "https://api.pitchapi.dev"
BZZOIRO_BASE_URL = "https://sports.bzzoiro.com/api/v2"
FD_BASE_URL = "https://www.football-data.co.uk"
CLUBELO_BASE_URL = "http://api.clubelo.com"

UCL_ALLOWED_STAGES: tuple[str, ...] = (
    "league-phase",
    "knockout",
    "playoff-round",
    "round-of-16",
    "quarterfinals",
    "semifinals",
    "final",
)

LEAGUE_BY_CODE: dict[str, LeagueSpec] = {lg.league_code: lg for lg in TARGET_LEAGUES}
LEAGUE_BY_PITCH_ID: dict[str, LeagueSpec] = {lg.pitchapi_league_id: lg for lg in TARGET_LEAGUES}
LEAGUE_BY_BZZ_ID: dict[int, LeagueSpec] = {lg.bzzoiro_league_id: lg for lg in TARGET_LEAGUES}
LEAGUE_BY_ESPN_SLUG: dict[str, LeagueSpec] = {lg.espn_league_slug: lg for lg in TARGET_LEAGUES}


# ---------------------------------------------------------------------------
# Strict numeric, coordinate, odds & anti-block helpers
# ---------------------------------------------------------------------------

def safe_float(val: Any) -> float:
    """Convert numeric value to float preserving None/empty as NaN (NEVER 0)."""
    if val is None:
        return float("nan")
    if isinstance(val, (int, float, np.number)):
        f = float(val)
        return f if np.isfinite(f) else float("nan")
    s = str(val).strip()
    if s == "" or s.lower() in {"none", "null", "nan", "na"}:
        return float("nan")
    try:
        f = float(s)
        return f if np.isfinite(f) else float("nan")
    except ValueError:
        return float("nan")


def rescale_pitchapi_shot_coords(x: Any, y: Any) -> tuple[float, float]:
    """Rescale PitchAPI shot coordinates from 105x68m pitch to [0, 1] preserving NaN."""
    fx = safe_float(x)
    fy = safe_float(y)
    nx = float(np.clip(fx / PITCH_LENGTH_M, 0.0, 1.0)) if np.isfinite(fx) else float("nan")
    ny = float(np.clip(fy / PITCH_WIDTH_M, 0.0, 1.0)) if np.isfinite(fy) else float("nan")
    return nx, ny


def devig_3way_scalars(oh: Any, od: Any, oa: Any) -> tuple[float, float, float]:
    """Devig a 3-way decimal odds triplet to probabilities summing to 1.0 (or NaNs)."""
    h, d, a = safe_float(oh), safe_float(od), safe_float(oa)
    if not (np.isfinite(h) and np.isfinite(d) and np.isfinite(a)):
        return float("nan"), float("nan"), float("nan")
    if h <= 1.0 or d <= 1.0 or a <= 1.0:
        return float("nan"), float("nan"), float("nan")
    ih, id_, ia = 1.0 / h, 1.0 / d, 1.0 / a
    ov = ih + id_ + ia
    if ov <= 0.0:
        return float("nan"), float("nan"), float("nan")
    return ih / ov, id_ / ov, ia / ov


def select_fd_benchmark_odds(row: dict[str, Any] | pd.Series, match_date: pd.Timestamp | None = None) -> dict[str, Any]:
    """Extract benchmark odds from Football-Data row ignoring Pinnacle post-2025-07-23.

    Priority post-2025-07-23: Avg -> BFE -> Max (NEVER Pinnacle PS*/P*).
    """
    use_post_pinnacle = True
    if match_date is not None and pd.notna(match_date):
        dt = pd.Timestamp(match_date)
        if dt.tzinfo is None:
            dt = dt.tz_localize("UTC")
        use_post_pinnacle = dt >= PINNACLE_CUTOFF_UTC

    def _triplet(cols: tuple[str, str, str]) -> tuple[float, float, float]:
        vals = tuple(safe_float(row.get(c)) for c in cols)
        if all(np.isfinite(v) and v > 1.0 for v in vals):
            return vals  # type: ignore[return-value]
        return float("nan"), float("nan"), float("nan")

    avg_c = _triplet(("AvgCH", "AvgCD", "AvgCA"))
    avg_o = _triplet(("AvgH", "AvgD", "AvgA"))
    bfe_c = _triplet(("BFECH", "BFECD", "BFECA"))
    bfe_o = _triplet(("BFEH", "BFED", "BFEA"))
    max_c = _triplet(("MaxCH", "MaxCD", "MaxCA"))
    max_o = _triplet(("MaxH", "MaxD", "MaxA"))

    avg_use = avg_c if np.isfinite(avg_c[0]) else avg_o
    bfe_use = bfe_c if np.isfinite(bfe_c[0]) else bfe_o
    max_use = max_c if np.isfinite(max_c[0]) else max_o

    source = None
    chosen = (float("nan"), float("nan"), float("nan"))
    if not use_post_pinnacle:
        pin_c = _triplet(("PSCH", "PSCD", "PSCA"))
        if np.isfinite(pin_c[0]):
            chosen = pin_c
            source = "pinnacle_close"

    if source is None:
        if np.isfinite(avg_use[0]):
            chosen = avg_use
            source = "fd_avg"
        elif np.isfinite(bfe_use[0]):
            chosen = bfe_use
            source = "fd_bfe"
        elif np.isfinite(max_use[0]):
            chosen = max_use
            source = "fd_max"

    ph, pd_, pa = devig_3way_scalars(*chosen)
    return {
        "odds_avg_H": avg_use[0],
        "odds_avg_D": avg_use[1],
        "odds_avg_A": avg_use[2],
        "odds_bfe_H": bfe_use[0],
        "odds_bfe_D": bfe_use[1],
        "odds_bfe_A": bfe_use[2],
        "odds_max_H": max_use[0],
        "odds_max_D": max_use[1],
        "odds_max_A": max_use[2],
        "odds_consensus_H": chosen[0],
        "odds_consensus_D": chosen[1],
        "odds_consensus_A": chosen[2],
        "prob_consensus_H": ph,
        "prob_consensus_D": pd_,
        "prob_consensus_A": pa,
        "odds_source": source,
    }


def _assert_single_day_espn_date(date_str: str) -> str:
    """Enforce ESPN rule: strictly single-day YYYYMMDD (never ranges like YYYYMMDD-YYYYMMDD)."""
    if "-" in date_str or not re.fullmatch(r"\d{8}", date_str):
        raise ValueError(f"ESPN query must be single-day YYYYMMDD (no ranges allowed), got: {date_str!r}")
    return date_str


def espn_get_single_day_scoreboard(
    league_slug: str,
    date_yyyymmdd: str,
    session: requests.Session | None = None,
    telemetry: dict[str, Any] | None = None,
    timeout: int = 18,
) -> dict[str, Any] | None:
    """Query ESPN Hidden API for ONE single day without Chrome User-Agent and with 403 host fallback."""
    day_param = _assert_single_day_espn_date(date_yyyymmdd)
    sess = session or requests.Session()

    # Enforce NO Chrome User-Agent header
    ua = str(sess.headers.get("User-Agent", ""))
    if "chrome" in ua.lower() or "mozilla" in ua.lower():
        sess.headers["User-Agent"] = "python-requests/football-360-ml"

    path = f"/apis/site/v2/sports/soccer/{league_slug}/scoreboard"
    for idx, host in enumerate(ESPN_HOSTS):
        url = f"{host}{path}"
        if telemetry is not None:
            telemetry["espn"]["calls_made"] += 1
        try:
            resp = sess.get(url, params={"dates": day_param}, timeout=timeout)
            if resp.status_code == 200:
                if telemetry is not None:
                    telemetry["espn"]["host_used"] = host
                    if idx > 0:
                        telemetry["espn"]["fallback_triggered"] = True
                return resp.json()
            if resp.status_code == 403:
                if telemetry is not None:
                    telemetry["espn"]["fallback_triggered"] = True
                continue
            return None
        except requests.RequestException:
            if telemetry is not None and idx < len(ESPN_HOSTS) - 1:
                telemetry["espn"]["fallback_triggered"] = True
            continue
    return None


# ---------------------------------------------------------------------------
# Crosswalk resolver
# ---------------------------------------------------------------------------

class CrosswalkResolver:
    """Fast multi-provider club ID lookup backed by data/processed/id_crosswalk.parquet."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.copy() if df is not None else pd.DataFrame()
        self.by_pitch_id: dict[str, dict[str, Any]] = {}
        self.by_bzz_id: dict[int, dict[str, Any]] = {}
        self.by_espn_id: dict[str, dict[str, Any]] = {}
        self.by_league_name: dict[tuple[str, str], dict[str, Any]] = {}
        self.by_global_name: dict[str, dict[str, Any]] = {}

        if self.df.empty:
            return

        for rec in self.df.to_dict(orient="records"):
            pid = rec.get("pitchapi_team_id")
            if pd.notna(pid) and str(pid).strip():
                self.by_pitch_id[str(pid).strip()] = rec
            bid = rec.get("bzzoiro_team_id")
            if pd.notna(bid):
                self.by_bzz_id[int(bid)] = rec
            eid = rec.get("espn_team_id")
            if pd.notna(eid) and str(eid).strip():
                self.by_espn_id[str(eid).strip()] = rec

            lg = str(rec.get("league_code", ""))
            for col in ("canonical_team_name", "fd_team_name", "pitchapi_team_name", "bzzoiro_team_name", "espn_team_name"):
                val = rec.get(col)
                if pd.notna(val) and str(val).strip():
                    sk = simplify_club_name(str(val))
                    nk = normalize_text(str(val))
                    self.by_league_name.setdefault((lg, sk), rec)
                    self.by_league_name.setdefault((lg, nk), rec)
                    self.by_global_name.setdefault(sk, rec)
                    self.by_global_name.setdefault(nk, rec)

    def resolve(
        self,
        league_code: str,
        team_name: str,
        pitchapi_team_id: str | None = None,
        bzzoiro_team_id: int | None = None,
        espn_team_id: str | None = None,
    ) -> dict[str, Any]:
        hit = None
        if pitchapi_team_id and str(pitchapi_team_id) in self.by_pitch_id:
            hit = self.by_pitch_id[str(pitchapi_team_id)]
        elif bzzoiro_team_id is not None and int(bzzoiro_team_id) in self.by_bzz_id:
            hit = self.by_bzz_id[int(bzzoiro_team_id)]
        elif espn_team_id and str(espn_team_id) in self.by_espn_id:
            hit = self.by_espn_id[str(espn_team_id)]
        else:
            sk = simplify_club_name(team_name)
            nk = normalize_text(team_name)
            hit = (
                self.by_league_name.get((league_code, sk))
                or self.by_league_name.get((league_code, nk))
                or self.by_global_name.get(sk)
                or self.by_global_name.get(nk)
            )

        if hit is not None:
            bzz_id = int(hit["bzzoiro_team_id"]) if pd.notna(hit.get("bzzoiro_team_id")) else bzzoiro_team_id
            return {
                "canonical_team_id": str(hit["canonical_team_id"]),
                "canonical_team_name": str(hit["canonical_team_name"]),
                "pitchapi_team_id": str(hit["pitchapi_team_id"]) if pd.notna(hit.get("pitchapi_team_id")) else pitchapi_team_id,
                "bzzoiro_team_id": bzz_id,
                "bzzoiro_logo_url": f"https://sports.bzzoiro.com/img/team/{int(bzz_id)}/?bg=transparent" if bzz_id is not None else None,
                "espn_team_id": str(hit["espn_team_id"]) if pd.notna(hit.get("espn_team_id")) else espn_team_id,
            }

        ccode = LEAGUE_BY_CODE[league_code].country_code if league_code in LEAGUE_BY_CODE else "INT"
        slug = re.sub(r"[^a-z0-9]+", "_", normalize_text(team_name)).strip("_")
        bzz_id = int(bzzoiro_team_id) if bzzoiro_team_id is not None else None
        return {
            "canonical_team_id": f"{ccode}_{slug}",
            "canonical_team_name": str(team_name).strip(),
            "pitchapi_team_id": pitchapi_team_id,
            "bzzoiro_team_id": bzz_id,
            "bzzoiro_logo_url": f"https://sports.bzzoiro.com/img/team/{bzz_id}/?bg=transparent" if bzz_id is not None else None,
            "espn_team_id": espn_team_id,
        }


def make_match_dedup_key(match_date_str: str, home_team_id: str, away_team_id: str, home_name: str, away_name: str) -> str:
    ymd = str(match_date_str)[:10]
    hk = home_team_id if home_team_id else simplify_club_name(home_name)
    ak = away_team_id if away_team_id else simplify_club_name(away_name)
    return f"{ymd}|{hk}|{ak}"


# ---------------------------------------------------------------------------
# Provider fetchers
# ---------------------------------------------------------------------------

def _update_pitchapi_quota(resp: requests.Response, telemetry: dict[str, Any]) -> None:
    lim = resp.headers.get("X-Quota-Limit")
    rem = resp.headers.get("X-Quota-Remaining")
    rst = resp.headers.get("X-Quota-Reset")
    if lim is not None:
        telemetry["pitchapi"]["quota_limit"] = int(lim) if str(lim).isdigit() else lim
    if rem is not None:
        telemetry["pitchapi"]["quota_remaining"] = int(rem) if str(rem).isdigit() else rem
    if rst is not None:
        telemetry["pitchapi"]["quota_reset"] = rst


def parse_bzzoiro_rich_metadata(ev: dict[str, Any]) -> dict[str, Any]:
    """Extract NaN-safe half-time, 2nd-half, coach, travel, derby, weather & shootout fields from a Bzzoiro v2 event."""
    fthg = safe_float(ev.get("home_score"))
    ftag = safe_float(ev.get("away_score"))
    hthg = safe_float(ev.get("home_score_ht"))
    htag = safe_float(ev.get("away_score_ht"))

    if np.isfinite(fthg) and np.isfinite(hthg) and hthg >= 0.0 and (fthg - hthg) >= 0.0:
        h2t = float(fthg - hthg)
    else:
        h2t = float("nan")
    if np.isfinite(ftag) and np.isfinite(htag) and htag >= 0.0 and (ftag - htag) >= 0.0:
        a2t = float(ftag - htag)
    else:
        a2t = float("nan")

    def _coach_name(val: Any) -> str | None:
        if isinstance(val, dict):
            nm = val.get("name") or val.get("short_name")
            return str(nm).strip() if nm else None
        if isinstance(val, str) and val.strip():
            return val.strip()
        return None

    weather_obj = ev.get("weather")
    weather_code: float = float("nan")
    if isinstance(weather_obj, dict):
        weather_code = safe_float(weather_obj.get("code"))
    elif weather_obj is not None:
        weather_code = safe_float(weather_obj)

    pitch_cond = safe_float(ev.get("pitch_condition"))
    travel_km = safe_float(ev.get("travel_distance_km"))
    derby_raw = ev.get("is_local_derby")
    is_derby = bool(derby_raw) if isinstance(derby_raw, (bool, np.bool_)) else None

    ps_raw = ev.get("penalty_shootout")
    if isinstance(ps_raw, dict) and ps_raw:
        pen_shootout = json.dumps(ps_raw, ensure_ascii=False, sort_keys=True)
    elif isinstance(ps_raw, str) and ps_raw.strip():
        pen_shootout = ps_raw.strip()
    else:
        pen_shootout = None

    return {
        "home_score_ht": hthg,
        "away_score_ht": htag,
        "home_score_2t": h2t,
        "away_score_2t": a2t,
        "home_coach": _coach_name(ev.get("home_coach")),
        "away_coach": _coach_name(ev.get("away_coach")),
        "travel_distance_km": travel_km,
        "is_local_derby": is_derby,
        "weather_code": weather_code,
        "pitch_condition": pitch_cond,
        "penalty_shootout": pen_shootout,
    }


def _update_bzzoiro_quota(resp: requests.Response, telemetry: dict[str, Any]) -> None:
    rl = resp.headers.get("ratelimit") or resp.headers.get("RateLimit")
    pol = resp.headers.get("ratelimit-policy") or resp.headers.get("RateLimit-Policy")
    if rl:
        m = re.search(r"r=(\d+)", rl)
        if m:
            telemetry["bzzoiro"]["quota_remaining"] = int(m.group(1))
    if pol:
        m = re.search(r"q=(\d+)", pol)
        if m:
            telemetry["bzzoiro"]["quota_limit"] = int(m.group(1))


def _parse_pitchapi_advanced_and_shots(
    match_id: str,
    home_pitch_id: str | None,
    away_pitch_id: str | None,
    headers: dict[str, str],
    session: requests.Session,
    telemetry: dict[str, Any],
) -> dict[str, float]:
    """Fetch PitchAPI /advanced and /shots for one played match; rescale shots to [0, 1]; keep null as NaN."""
    metrics: dict[str, float] = {
        "home_xg": float("nan"),
        "away_xg": float("nan"),
        "home_xt": float("nan"),
        "away_xt": float("nan"),
        "home_vaep": float("nan"),
        "away_vaep": float("nan"),
        "home_ppda": float("nan"),
        "away_ppda": float("nan"),
        "home_field_tilt": float("nan"),
        "away_field_tilt": float("nan"),
        "home_avg_shot_x_norm": float("nan"),
        "home_avg_shot_y_norm": float("nan"),
        "away_avg_shot_x_norm": float("nan"),
        "away_avg_shot_y_norm": float("nan"),
    }

    # 1) /v1/matches/{id}/advanced
    try:
        telemetry["pitchapi"]["calls_made"] += 1
        r_adv = session.get(f"{PITCH_BASE_URL}/v1/matches/{match_id}/advanced", headers=headers, timeout=18)
        _update_pitchapi_quota(r_adv, telemetry)
        if r_adv.status_code == 200:
            teams = (r_adv.json().get("data") or {}).get("teams") or []
            if len(teams) >= 2:
                # PitchAPI contract: exactly two objects, home first; verify by team id if available
                h_obj, a_obj = teams[0], teams[1]
                if home_pitch_id and (teams[1].get("team") or {}).get("id") == home_pitch_id:
                    h_obj, a_obj = teams[1], teams[0]
                for prefix, obj in (("home", h_obj), ("away", a_obj)):
                    pv = obj.get("possession_value") or {}
                    dfnd = obj.get("defending") or {}
                    terr = obj.get("territory") or {}
                    metrics[f"{prefix}_xt"] = safe_float(pv.get("xt_total"))
                    metrics[f"{prefix}_vaep"] = safe_float(pv.get("vaep_total"))
                    metrics[f"{prefix}_ppda"] = safe_float(dfnd.get("ppda"))
                    metrics[f"{prefix}_field_tilt"] = safe_float(terr.get("field_tilt"))
    except requests.RequestException:
        pass

    # 2) /v1/matches/{id}/shots (xG sum + rescaled [0,1] shot coordinates)
    try:
        telemetry["pitchapi"]["calls_made"] += 1
        r_sh = session.get(f"{PITCH_BASE_URL}/v1/matches/{match_id}/shots", headers=headers, timeout=18)
        _update_pitchapi_quota(r_sh, telemetry)
        if r_sh.status_code == 200:
            periods = (r_sh.json().get("data") or {}).get("periods") or []
            shots_by_side: dict[str, list[dict[str, Any]]] = {"home": [], "away": []}
            for per in periods:
                for sh in (per.get("shots") or []):
                    tid = sh.get("team_id")
                    if home_pitch_id and tid == home_pitch_id:
                        shots_by_side["home"].append(sh)
                    elif away_pitch_id and tid == away_pitch_id:
                        shots_by_side["away"].append(sh)
            for side in ("home", "away"):
                slist = shots_by_side[side]
                if not slist:
                    continue
                xgs = [safe_float(s.get("expected_goals")) for s in slist]
                valid_xgs = [v for v in xgs if np.isfinite(v)]
                if valid_xgs:
                    metrics[f"{side}_xg"] = round(float(sum(valid_xgs)), 4)
                coords = [rescale_pitchapi_shot_coords(s.get("x"), s.get("y")) for s in slist]
                xs = [c[0] for c in coords if np.isfinite(c[0])]
                ys = [c[1] for c in coords if np.isfinite(c[1])]
                if xs:
                    metrics[f"{side}_avg_shot_x_norm"] = round(float(np.mean(xs)), 4)
                if ys:
                    metrics[f"{side}_avg_shot_y_norm"] = round(float(np.mean(ys)), 4)
    except requests.RequestException:
        pass

    return metrics


def _fetch_pitchapi_lineup_summary(
    match_id: str,
    headers: dict[str, str],
    session: requests.Session,
    telemetry: dict[str, Any],
) -> dict[str, Any]:
    out = {
        "home_lineup_status": "unavailable",
        "away_lineup_status": "unavailable",
        "home_formation": None,
        "away_formation": None,
        "home_xi_json": None,
        "away_xi_json": None,
    }
    try:
        telemetry["pitchapi"]["calls_made"] += 1
        r = session.get(f"{PITCH_BASE_URL}/v1/matches/{match_id}/lineups", headers=headers, timeout=18)
        _update_pitchapi_quota(r, telemetry)
        if r.status_code != 200:
            return out
        data = r.json().get("data") or {}
        for side in ("home", "away"):
            blk = data.get(side)
            if not isinstance(blk, dict):
                continue
            confirmed = blk.get("confirmed")
            starters = blk.get("starters") or []
            if confirmed is True:
                out[f"{side}_lineup_status"] = "confirmed"
            elif confirmed is False and starters:
                out[f"{side}_lineup_status"] = "predicted"
            out[f"{side}_formation"] = blk.get("formation")
            if starters:
                names = [str(p.get("name", "")).strip() for p in starters if isinstance(p, dict) and p.get("name")]
                out[f"{side}_xi_json"] = json.dumps(names[:11], ensure_ascii=False)
    except requests.RequestException:
        pass
    return out


def fetch_pitchapi_delta_and_upcoming(
    delta_dates: list[date],
    upcoming_dates: list[date],
    api_key: str,
    resolver: CrosswalkResolver,
    session: requests.Session,
    telemetry: dict[str, Any],
    now_utc: datetime,
    max_advanced_enrichment: int = 40,
    max_lineup_enrichment: int = 30,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch PitchAPI played delta (status=played) and upcoming fixtures (status=upcoming)."""
    if not api_key:
        return [], []

    headers = {"X-API-KEY": api_key}
    ingested_iso = now_utc.isoformat()
    recent_rows: list[dict[str, Any]] = []
    upcoming_rows: list[dict[str, Any]] = []

    # 1) Played delta up to yesterday UTC
    adv_calls_done = 0
    for d in delta_dates:
        d_str = d.strftime("%Y-%m-%d")
        try:
            telemetry["pitchapi"]["calls_made"] += 1
            resp = session.get(
                f"{PITCH_BASE_URL}/v1/date/{d_str}",
                params={"status": "played"},
                headers=headers,
                timeout=20,
            )
            _update_pitchapi_quota(resp, telemetry)
            if resp.status_code != 200:
                continue
            matches = (resp.json().get("data") or {}).get("matches") or []
        except requests.RequestException:
            continue

        for m in matches:
            lg_obj = m.get("league") or {}
            lg_pid = str(lg_obj.get("id", ""))
            spec = LEAGUE_BY_PITCH_ID.get(lg_pid)
            if spec is None:
                continue
            if str(m.get("status", "")).lower() not in {"finished", "ended", "ft", "played", "after_extra_time", "after_penalties"}:
                if m.get("score_home") is None or m.get("score_away") is None:
                    continue

            ht = m.get("home_team") or {}
            at = m.get("away_team") or {}
            h_res = resolver.resolve(spec.league_code, str(ht.get("name", "")), pitchapi_team_id=ht.get("id"))
            a_res = resolver.resolve(spec.league_code, str(at.get("name", "")), pitchapi_team_id=at.get("id"))

            adv = {
                "home_xg": float("nan"), "away_xg": float("nan"),
                "home_xt": float("nan"), "away_xt": float("nan"),
                "home_vaep": float("nan"), "away_vaep": float("nan"),
                "home_ppda": float("nan"), "away_ppda": float("nan"),
                "home_field_tilt": float("nan"), "away_field_tilt": float("nan"),
                "home_avg_shot_x_norm": float("nan"), "home_avg_shot_y_norm": float("nan"),
                "away_avg_shot_x_norm": float("nan"), "away_avg_shot_y_norm": float("nan"),
            }
            if adv_calls_done < max_advanced_enrichment and m.get("id"):
                adv = _parse_pitchapi_advanced_and_shots(
                    str(m["id"]), ht.get("id"), at.get("id"), headers, session, telemetry
                )
                adv_calls_done += 1

            kickoff = str(m.get("time_utc") or f"{d_str}T00:00:00Z")
            hg = safe_float(m.get("score_home"))
            ag = safe_float(m.get("score_away"))
            ftr = None
            if np.isfinite(hg) and np.isfinite(ag):
                ftr = "H" if hg > ag else ("A" if hg < ag else "D")

            recent_rows.append({
                "match_date": kickoff[:10],
                "kickoff_utc": kickoff,
                "league_code": spec.league_code,
                "league_name": spec.league_name,
                "stage": m.get("round_name") or ("league-phase" if spec.league_code == "UCL" else "regular-season"),
                "home_team_id": h_res["canonical_team_id"],
                "away_team_id": a_res["canonical_team_id"],
                "home_team_name": h_res["canonical_team_name"],
                "away_team_name": a_res["canonical_team_name"],
                "home_goals": hg,
                "away_goals": ag,
                "ftr": ftr,
                "pitchapi_match_id": str(m.get("id")),
                "bzzoiro_home_team_id": h_res["bzzoiro_team_id"],
                "bzzoiro_away_team_id": a_res["bzzoiro_team_id"],
                **adv,
                "prob_close_H": float("nan"),
                "prob_close_D": float("nan"),
                "prob_close_A": float("nan"),
                "odds_source": None,
                "data_source": "pitchapi",
                "ingested_at_utc": ingested_iso,
            })

    # 2) Upcoming next `days_ahead` days
    lineup_calls_done = 0
    for d in upcoming_dates:
        d_str = d.strftime("%Y-%m-%d")
        try:
            telemetry["pitchapi"]["calls_made"] += 1
            resp = session.get(
                f"{PITCH_BASE_URL}/v1/date/{d_str}",
                params={"status": "upcoming"},
                headers=headers,
                timeout=20,
            )
            _update_pitchapi_quota(resp, telemetry)
            if resp.status_code != 200:
                continue
            matches = (resp.json().get("data") or {}).get("matches") or []
        except requests.RequestException:
            continue

        for m in matches:
            lg_obj = m.get("league") or {}
            spec = LEAGUE_BY_PITCH_ID.get(str(lg_obj.get("id", "")))
            if spec is None:
                continue
            ht = m.get("home_team") or {}
            at = m.get("away_team") or {}
            h_res = resolver.resolve(spec.league_code, str(ht.get("name", "")), pitchapi_team_id=ht.get("id"))
            a_res = resolver.resolve(spec.league_code, str(at.get("name", "")), pitchapi_team_id=at.get("id"))
            kickoff = str(m.get("time_utc") or f"{d_str}T00:00:00Z")

            # Fetch predicted/confirmed lineups only within 48h window to save quota
            lu_info = {
                "home_lineup_status": "unavailable",
                "away_lineup_status": "unavailable",
                "home_formation": None,
                "away_formation": None,
                "home_xi_json": None,
                "away_xi_json": None,
            }
            try:
                ko_dt = pd.Timestamp(kickoff)
                if ko_dt.tzinfo is None:
                    ko_dt = ko_dt.tz_localize("UTC")
                hours_to_ko = (ko_dt.to_pydatetime() - now_utc).total_seconds() / 3600.0
            except Exception:
                hours_to_ko = 999.0

            if -2.0 <= hours_to_ko <= 52.0 and lineup_calls_done < max_lineup_enrichment and m.get("id"):
                lu_info = _fetch_pitchapi_lineup_summary(str(m["id"]), headers, session, telemetry)
                lineup_calls_done += 1

            upcoming_rows.append({
                "match_date": kickoff[:10],
                "kickoff_utc": kickoff,
                "league_code": spec.league_code,
                "league_name": spec.league_name,
                "stage": "league-phase" if spec.league_code == "UCL" else "regular-season",
                "round_label": None,
                "home_team_id": h_res["canonical_team_id"],
                "away_team_id": a_res["canonical_team_id"],
                "home_team_name": h_res["canonical_team_name"],
                "away_team_name": a_res["canonical_team_name"],
                "bzzoiro_home_team_id": h_res["bzzoiro_team_id"],
                "bzzoiro_away_team_id": a_res["bzzoiro_team_id"],
                "bzzoiro_home_logo_url": h_res["bzzoiro_logo_url"],
                "bzzoiro_away_logo_url": a_res["bzzoiro_logo_url"],
                "pitchapi_match_id": str(m.get("id")),
                "bzzoiro_event_id": None,
                "espn_event_id": None,
                "odds_avg_H": float("nan"), "odds_avg_D": float("nan"), "odds_avg_A": float("nan"),
                "odds_max_H": float("nan"), "odds_max_D": float("nan"), "odds_max_A": float("nan"),
                "odds_bfe_H": float("nan"), "odds_bfe_D": float("nan"), "odds_bfe_A": float("nan"),
                "odds_bzzoiro_H": float("nan"), "odds_bzzoiro_D": float("nan"), "odds_bzzoiro_A": float("nan"),
                "odds_consensus_H": float("nan"), "odds_consensus_D": float("nan"), "odds_consensus_A": float("nan"),
                "prob_consensus_H": float("nan"), "prob_consensus_D": float("nan"), "prob_consensus_A": float("nan"),
                "odds_source": None,
                **lu_info,
                "data_source": "pitchapi",
                "ingested_at_utc": ingested_iso,
            })

    return recent_rows, upcoming_rows


def fetch_bzzoiro_events_odds_and_standings(
    delta_start: date,
    yesterday_utc: date,
    today_utc: date,
    end_upcoming: date,
    token: str,
    resolver: CrosswalkResolver,
    session: requests.Session,
    telemetry: dict[str, Any],
    now_utc: datetime,
    max_event_odds_calls: int = 35,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Fetch Bzzoiro v2 finished delta, upcoming fixtures, UCL stage-filtered events, standings & odds."""
    if not token:
        return [], [], {}

    headers = {"Authorization": f"Token {token}"}
    ingested_iso = now_utc.isoformat()
    recent_rows: list[dict[str, Any]] = []
    upcoming_rows: list[dict[str, Any]] = []
    standings_summary: dict[str, Any] = {}

    # 1) Fetch standings for key target leagues (lightweight snapshot)
    for lg_code in ("E0", "SP1", "I1", "D1", "F1", "UCL", "KSA", "PER"):
        spec = LEAGUE_BY_CODE[lg_code]
        try:
            telemetry["bzzoiro"]["calls_made"] += 1
            r_st = session.get(
                f"{BZZOIRO_BASE_URL}/leagues/{spec.bzzoiro_league_id}/standings/",
                headers=headers,
                timeout=18,
            )
            _update_bzzoiro_quota(r_st, telemetry)
            if r_st.status_code == 200:
                js = r_st.json()
                raw_st = js.get("standings") or []
                standings_summary[lg_code] = {
                    "bzzoiro_league_id": spec.bzzoiro_league_id,
                    "season_name": (js.get("season") or {}).get("name"),
                    "rows": len(raw_st),
                }
        except requests.RequestException:
            continue

    # 2) Fetch events covering [delta_start, end_upcoming] with pagination
    all_events: list[dict[str, Any]] = []
    offset = 0
    for _ in range(4):
        try:
            telemetry["bzzoiro"]["calls_made"] += 1
            r_ev = session.get(
                f"{BZZOIRO_BASE_URL}/events/",
                params={
                    "date_from": delta_start.strftime("%Y-%m-%d"),
                    "date_to": end_upcoming.strftime("%Y-%m-%d"),
                    "limit": 200,
                    "offset": offset,
                },
                headers=headers,
                timeout=20,
            )
            _update_bzzoiro_quota(r_ev, telemetry)
            if r_ev.status_code != 200:
                break
            payload = r_ev.json()
            batch = payload.get("results") or []
            all_events.extend(batch)
            if not payload.get("next") or len(batch) < 200:
                break
            offset += 200
        except requests.RequestException:
            break

    # Explicitly also verify UCL stage-filtered query (`league-phase` / knockout) if UCL is in window
    ucl_spec = LEAGUE_BY_CODE["UCL"]
    try:
        telemetry["bzzoiro"]["calls_made"] += 1
        r_ucl = session.get(
            f"{BZZOIRO_BASE_URL}/events/",
            params={
                "league_id": ucl_spec.bzzoiro_league_id,
                "stage": "league-phase",
                "date_from": delta_start.strftime("%Y-%m-%d"),
                "date_to": end_upcoming.strftime("%Y-%m-%d"),
                "limit": 100,
            },
            headers=headers,
            timeout=18,
        )
        _update_bzzoiro_quota(r_ucl, telemetry)
        if r_ucl.status_code == 200:
            seen_ids = {ev.get("id") for ev in all_events}
            for ev in (r_ucl.json().get("results") or []):
                if ev.get("id") not in seen_ids:
                    all_events.append(ev)
                    seen_ids.add(ev.get("id"))
    except requests.RequestException:
        pass

    # 3) Try /odds/best/ first; on 403 bookmakers_not_entitled (Free plan), fall back to /events/{id}/odds/
    best_odds_by_event: dict[int, dict[str, float]] = {}
    odds_mode = "best"
    try:
        telemetry["bzzoiro"]["calls_made"] += 1
        r_ob = session.get(
            f"{BZZOIRO_BASE_URL}/odds/best/",
            params={
                "date_from": today_utc.strftime("%Y-%m-%d"),
                "date_to": end_upcoming.strftime("%Y-%m-%d"),
                "limit": 200,
            },
            headers=headers,
            timeout=18,
        )
        _update_bzzoiro_quota(r_ob, telemetry)
        if r_ob.status_code == 200:
            items = r_ob.json().get("results") or []
            for it in items:
                eid = it.get("event_id")
                odds_blk = it.get("odds") or it
                if eid is not None:
                    best_odds_by_event[int(eid)] = {
                        "H": safe_float(odds_blk.get("home_win") or odds_blk.get("home")),
                        "D": safe_float(odds_blk.get("draw")),
                        "A": safe_float(odds_blk.get("away_win") or odds_blk.get("away")),
                    }
        elif r_ob.status_code == 403:
            odds_mode = "consensus_fallback_free_tier"
        else:
            odds_mode = "consensus_fallback"
    except requests.RequestException:
        odds_mode = "consensus_fallback"

    telemetry["bzzoiro"]["odds_mode"] = odds_mode

    event_odds_calls = 0
    for ev in all_events:
        lid = ev.get("league_id")
        if lid is None or int(lid) not in LEAGUE_BY_BZZ_ID:
            continue
        spec = LEAGUE_BY_BZZ_ID[int(lid)]
        stage = str(ev.get("stage") or "").strip()

        # Filter UCL / cups strictly to valid competitive stages (ignore youth/qualifying noise if needed)
        if spec.league_code == "UCL" and stage and stage not in UCL_ALLOWED_STAGES and "knockout" not in stage:
            continue

        ev_date_str = str(ev.get("event_date") or "")
        if len(ev_date_str) < 10:
            continue
        ev_day = date.fromisoformat(ev_date_str[:10])
        status = str(ev.get("status") or "").lower()

        h_res = resolver.resolve(
            spec.league_code,
            str(ev.get("home_team") or ""),
            bzzoiro_team_id=int(ev["home_team_id"]) if ev.get("home_team_id") is not None else None,
        )
        a_res = resolver.resolve(
            spec.league_code,
            str(ev.get("away_team") or ""),
            bzzoiro_team_id=int(ev["away_team_id"]) if ev.get("away_team_id") is not None else None,
        )

        is_finished = status in {"finished", "ft", "ended", "after_extra_time", "after_penalties"} or (
            ev.get("home_score") is not None and ev.get("away_score") is not None and ev_day <= yesterday_utc
        )

        if is_finished and delta_start <= ev_day <= yesterday_utc:
            hg = safe_float(ev.get("home_score"))
            ag = safe_float(ev.get("away_score"))
            ftr = ("H" if hg > ag else ("A" if hg < ag else "D")) if (np.isfinite(hg) and np.isfinite(ag)) else None
            rich = parse_bzzoiro_rich_metadata(ev)
            recent_rows.append({
                "match_date": ev_date_str[:10],
                "kickoff_utc": ev_date_str,
                "league_code": spec.league_code,
                "league_name": spec.league_name,
                "stage": stage or "regular-season",
                "home_team_id": h_res["canonical_team_id"],
                "away_team_id": a_res["canonical_team_id"],
                "home_team_name": h_res["canonical_team_name"],
                "away_team_name": a_res["canonical_team_name"],
                "home_goals": hg,
                "away_goals": ag,
                "ftr": ftr,
                "home_score_ht": rich["home_score_ht"],
                "away_score_ht": rich["away_score_ht"],
                "home_score_2t": rich["home_score_2t"],
                "away_score_2t": rich["away_score_2t"],
                "home_coach": rich["home_coach"],
                "away_coach": rich["away_coach"],
                "travel_distance_km": rich["travel_distance_km"],
                "is_local_derby": rich["is_local_derby"],
                "weather_code": rich["weather_code"],
                "pitch_condition": rich["pitch_condition"],
                "penalty_shootout": rich["penalty_shootout"],
                "pitchapi_match_id": None,
                "bzzoiro_home_team_id": h_res["bzzoiro_team_id"],
                "bzzoiro_away_team_id": a_res["bzzoiro_team_id"],
                "home_xg": float("nan"), "away_xg": float("nan"),
                "home_xt": float("nan"), "away_xt": float("nan"),
                "home_vaep": float("nan"), "away_vaep": float("nan"),
                "home_ppda": float("nan"), "away_ppda": float("nan"),
                "home_field_tilt": float("nan"), "away_field_tilt": float("nan"),
                "home_avg_shot_x_norm": float("nan"), "home_avg_shot_y_norm": float("nan"),
                "away_avg_shot_x_norm": float("nan"), "away_avg_shot_y_norm": float("nan"),
                "prob_close_H": float("nan"), "prob_close_D": float("nan"), "prob_close_A": float("nan"),
                "odds_source": None,
                "data_source": "bzzoiro",
                "ingested_at_utc": ingested_iso,
            })
        elif not is_finished and today_utc <= ev_day <= end_upcoming:
            eid = int(ev["id"]) if ev.get("id") is not None else None
            oh, od, oa = float("nan"), float("nan"), float("nan")
            if eid is not None and eid in best_odds_by_event:
                oh = best_odds_by_event[eid]["H"]
                od = best_odds_by_event[eid]["D"]
                oa = best_odds_by_event[eid]["A"]
            elif eid is not None and odds_mode != "best" and event_odds_calls < max_event_odds_calls:
                try:
                    telemetry["bzzoiro"]["calls_made"] += 1
                    event_odds_calls += 1
                    r_eo = session.get(f"{BZZOIRO_BASE_URL}/events/{eid}/odds/", headers=headers, timeout=15)
                    _update_bzzoiro_quota(r_eo, telemetry)
                    if r_eo.status_code == 200:
                        oblk = r_eo.json().get("odds") or {}
                        oh = safe_float(oblk.get("home_win"))
                        od = safe_float(oblk.get("draw"))
                        oa = safe_float(oblk.get("away_win"))
                except requests.RequestException:
                    pass

            ph, pd_, pa = devig_3way_scalars(oh, od, oa)
            upcoming_rows.append({
                "match_date": ev_date_str[:10],
                "kickoff_utc": ev_date_str,
                "league_code": spec.league_code,
                "league_name": spec.league_name,
                "stage": stage or "regular-season",
                "round_label": ev.get("round_label"),
                "home_team_id": h_res["canonical_team_id"],
                "away_team_id": a_res["canonical_team_id"],
                "home_team_name": h_res["canonical_team_name"],
                "away_team_name": a_res["canonical_team_name"],
                "bzzoiro_home_team_id": h_res["bzzoiro_team_id"],
                "bzzoiro_away_team_id": a_res["bzzoiro_team_id"],
                "bzzoiro_home_logo_url": h_res["bzzoiro_logo_url"],
                "bzzoiro_away_logo_url": a_res["bzzoiro_logo_url"],
                "pitchapi_match_id": None,
                "bzzoiro_event_id": eid,
                "espn_event_id": None,
                "odds_avg_H": float("nan"), "odds_avg_D": float("nan"), "odds_avg_A": float("nan"),
                "odds_max_H": float("nan"), "odds_max_D": float("nan"), "odds_max_A": float("nan"),
                "odds_bfe_H": float("nan"), "odds_bfe_D": float("nan"), "odds_bfe_A": float("nan"),
                "odds_bzzoiro_H": oh, "odds_bzzoiro_D": od, "odds_bzzoiro_A": oa,
                "odds_consensus_H": oh, "odds_consensus_D": od, "odds_consensus_A": oa,
                "prob_consensus_H": ph, "prob_consensus_D": pd_, "prob_consensus_A": pa,
                "odds_source": f"bzzoiro_{odds_mode}" if np.isfinite(oh) else None,
                "home_lineup_status": "unavailable",
                "away_lineup_status": "unavailable",
                "home_formation": None,
                "away_formation": None,
                "home_xi_json": None,
                "away_xi_json": None,
                "data_source": "bzzoiro",
                "ingested_at_utc": ingested_iso,
            })

    return recent_rows, upcoming_rows, standings_summary


def fetch_espn_delta_and_upcoming(
    delta_dates: list[date],
    upcoming_dates: list[date],
    resolver: CrosswalkResolver,
    session: requests.Session,
    telemetry: dict[str, Any],
    now_utc: datetime,
    leagues: tuple[str, ...] = ("KSA", "UCL", "PER", "E0", "SP1", "I1", "D1", "F1"),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch ESPN single-day scoreboards (NO date ranges, NO Chrome UA, 403 fallback)."""
    ingested_iso = now_utc.isoformat()
    recent_rows: list[dict[str, Any]] = []
    upcoming_rows: list[dict[str, Any]] = []
    delta_set = set(delta_dates)
    upcoming_set = set(upcoming_dates)

    all_days = sorted(delta_set | upcoming_set)
    for lg_code in leagues:
        spec = LEAGUE_BY_CODE[lg_code]
        for d in all_days:
            payload = espn_get_single_day_scoreboard(
                spec.espn_league_slug,
                d.strftime("%Y%m%d"),
                session=session,
                telemetry=telemetry,
            )
            if not payload:
                continue
            for ev in (payload.get("events") or []):
                comps = ev.get("competitions") or []
                if not comps:
                    continue
                comp = comps[0]
                competitors = comp.get("competitors") or []
                home_c = next((c for c in competitors if c.get("homeAway") == "home"), None)
                away_c = next((c for c in competitors if c.get("homeAway") == "away"), None)
                if not home_c or not away_c:
                    continue

                ht = home_c.get("team") or {}
                at = away_c.get("team") or {}
                h_res = resolver.resolve(spec.league_code, str(ht.get("displayName") or ht.get("name") or ""), espn_team_id=ht.get("id"))
                a_res = resolver.resolve(spec.league_code, str(at.get("displayName") or at.get("name") or ""), espn_team_id=at.get("id"))

                kickoff = str(ev.get("date") or f"{d.strftime('%Y-%m-%d')}T00:00:00Z")
                st_type = ((comp.get("status") or {}).get("type") or {})
                completed = bool(st_type.get("completed", False))
                ev_day = date.fromisoformat(kickoff[:10])

                if completed and ev_day in delta_set:
                    hg = safe_float(home_c.get("score"))
                    ag = safe_float(away_c.get("score"))
                    ftr = ("H" if hg > ag else ("A" if hg < ag else "D")) if (np.isfinite(hg) and np.isfinite(ag)) else None
                    recent_rows.append({
                        "match_date": kickoff[:10],
                        "kickoff_utc": kickoff,
                        "league_code": spec.league_code,
                        "league_name": spec.league_name,
                        "stage": "league-phase" if spec.league_code == "UCL" else "regular-season",
                        "home_team_id": h_res["canonical_team_id"],
                        "away_team_id": a_res["canonical_team_id"],
                        "home_team_name": h_res["canonical_team_name"],
                        "away_team_name": a_res["canonical_team_name"],
                        "home_goals": hg,
                        "away_goals": ag,
                        "ftr": ftr,
                        "pitchapi_match_id": None,
                        "bzzoiro_home_team_id": h_res["bzzoiro_team_id"],
                        "bzzoiro_away_team_id": a_res["bzzoiro_team_id"],
                        "home_xg": float("nan"), "away_xg": float("nan"),
                        "home_xt": float("nan"), "away_xt": float("nan"),
                        "home_vaep": float("nan"), "away_vaep": float("nan"),
                        "home_ppda": float("nan"), "away_ppda": float("nan"),
                        "home_field_tilt": float("nan"), "away_field_tilt": float("nan"),
                        "home_avg_shot_x_norm": float("nan"), "home_avg_shot_y_norm": float("nan"),
                        "away_avg_shot_x_norm": float("nan"), "away_avg_shot_y_norm": float("nan"),
                        "prob_close_H": float("nan"), "prob_close_D": float("nan"), "prob_close_A": float("nan"),
                        "odds_source": None,
                        "data_source": "espn",
                        "ingested_at_utc": ingested_iso,
                    })
                elif (not completed) and ev_day in upcoming_set:
                    upcoming_rows.append({
                        "match_date": kickoff[:10],
                        "kickoff_utc": kickoff,
                        "league_code": spec.league_code,
                        "league_name": spec.league_name,
                        "stage": "league-phase" if spec.league_code == "UCL" else "regular-season",
                        "round_label": None,
                        "home_team_id": h_res["canonical_team_id"],
                        "away_team_id": a_res["canonical_team_id"],
                        "home_team_name": h_res["canonical_team_name"],
                        "away_team_name": a_res["canonical_team_name"],
                        "bzzoiro_home_team_id": h_res["bzzoiro_team_id"],
                        "bzzoiro_away_team_id": a_res["bzzoiro_team_id"],
                        "bzzoiro_home_logo_url": h_res["bzzoiro_logo_url"],
                        "bzzoiro_away_logo_url": a_res["bzzoiro_logo_url"],
                        "pitchapi_match_id": None,
                        "bzzoiro_event_id": None,
                        "espn_event_id": str(ev.get("id")) if ev.get("id") else None,
                        "odds_avg_H": float("nan"), "odds_avg_D": float("nan"), "odds_avg_A": float("nan"),
                        "odds_max_H": float("nan"), "odds_max_D": float("nan"), "odds_max_A": float("nan"),
                        "odds_bfe_H": float("nan"), "odds_bfe_D": float("nan"), "odds_bfe_A": float("nan"),
                        "odds_bzzoiro_H": float("nan"), "odds_bzzoiro_D": float("nan"), "odds_bzzoiro_A": float("nan"),
                        "odds_consensus_H": float("nan"), "odds_consensus_D": float("nan"), "odds_consensus_A": float("nan"),
                        "prob_consensus_H": float("nan"), "prob_consensus_D": float("nan"), "prob_consensus_A": float("nan"),
                        "odds_source": None,
                        "home_lineup_status": "unavailable",
                        "away_lineup_status": "unavailable",
                        "home_formation": None,
                        "away_formation": None,
                        "home_xi_json": None,
                        "away_xi_json": None,
                        "data_source": "espn",
                        "ingested_at_utc": ingested_iso,
                    })

    return recent_rows, upcoming_rows


def _read_csv_bytes(raw_bytes: bytes) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=enc, dtype=str, on_bad_lines="skip")
        except UnicodeDecodeError:
            continue
    return pd.read_csv(io.BytesIO(raw_bytes), encoding="latin-1", dtype=str, on_bad_lines="skip")


def fetch_football_data_delta_and_fixtures(
    delta_start: date,
    yesterday_utc: date,
    today_utc: date,
    end_upcoming: date,
    resolver: CrosswalkResolver,
    session: requests.Session,
    telemetry: dict[str, Any],
    now_utc: datetime,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch Football-Data.co.uk 26/27 CSV deltas + upcoming fixtures.csv (ignoring Pinnacle post-2025-07-23)."""
    ingested_iso = now_utc.isoformat()
    recent_rows: list[dict[str, Any]] = []
    upcoming_rows: list[dict[str, Any]] = []

    # 1) Top-5 EU CSVs for 26/27 season
    for div in ("E0", "SP1", "I1", "D1", "F1"):
        spec = LEAGUE_BY_CODE[div]
        url = f"{FD_BASE_URL}/mmz4281/2627/{div}.csv"
        try:
            telemetry["football_data"]["calls_made"] += 1
            resp = session.get(url, timeout=18)
            if resp.status_code != 200 or not resp.content:
                continue
            df = _read_csv_bytes(resp.content).dropna(how="all")
        except requests.RequestException:
            continue

        if df.empty or "Date" not in df.columns or "HomeTeam" not in df.columns:
            continue
        df["_dt"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed", errors="coerce", utc=True)
        for _, row in df.iterrows():
            dt = row["_dt"]
            if pd.isna(dt):
                continue
            d_val = dt.date()
            if not (delta_start <= d_val <= yesterday_utc):
                continue
            hg = safe_float(row.get("FTHG"))
            ag = safe_float(row.get("FTAG"))
            if not (np.isfinite(hg) and np.isfinite(ag)):
                continue
            h_res = resolver.resolve(div, str(row.get("HomeTeam", "")))
            a_res = resolver.resolve(div, str(row.get("AwayTeam", "")))
            odds_info = select_fd_benchmark_odds(row, match_date=dt)
            ftr = str(row.get("FTR")).strip() if pd.notna(row.get("FTR")) and str(row.get("FTR")).strip() else (
                "H" if hg > ag else ("A" if hg < ag else "D")
            )
            recent_rows.append({
                "match_date": d_val.strftime("%Y-%m-%d"),
                "kickoff_utc": f"{d_val.strftime('%Y-%m-%d')}T{str(row.get('Time') or '00:00').strip()}:00Z",
                "league_code": div,
                "league_name": spec.league_name,
                "stage": "regular-season",
                "home_team_id": h_res["canonical_team_id"],
                "away_team_id": a_res["canonical_team_id"],
                "home_team_name": h_res["canonical_team_name"],
                "away_team_name": a_res["canonical_team_name"],
                "home_goals": hg,
                "away_goals": ag,
                "ftr": ftr,
                "pitchapi_match_id": None,
                "bzzoiro_home_team_id": h_res["bzzoiro_team_id"],
                "bzzoiro_away_team_id": a_res["bzzoiro_team_id"],
                "home_xg": float("nan"), "away_xg": float("nan"),
                "home_xt": float("nan"), "away_xt": float("nan"),
                "home_vaep": float("nan"), "away_vaep": float("nan"),
                "home_ppda": float("nan"), "away_ppda": float("nan"),
                "home_field_tilt": float("nan"), "away_field_tilt": float("nan"),
                "home_avg_shot_x_norm": float("nan"), "home_avg_shot_y_norm": float("nan"),
                "away_avg_shot_x_norm": float("nan"), "away_avg_shot_y_norm": float("nan"),
                "prob_close_H": odds_info["prob_consensus_H"],
                "prob_close_D": odds_info["prob_consensus_D"],
                "prob_close_A": odds_info["prob_consensus_A"],
                "odds_source": odds_info["odds_source"],
                "data_source": "fd_uk",
                "ingested_at_utc": ingested_iso,
            })

    # 2) Upcoming fixtures.csv
    try:
        telemetry["football_data"]["calls_made"] += 1
        r_fx = session.get(f"{FD_BASE_URL}/fixtures.csv", timeout=18)
        if r_fx.status_code == 200 and r_fx.content:
            fx = _read_csv_bytes(r_fx.content).dropna(how="all")
            if not fx.empty and "Date" in fx.columns and "HomeTeam" in fx.columns:
                fx["_dt"] = pd.to_datetime(fx["Date"], dayfirst=True, format="mixed", errors="coerce", utc=True)
                for _, row in fx.iterrows():
                    div = str(row.get("Div") or "").strip()
                    if div not in LEAGUE_BY_CODE:
                        continue
                    dt = row["_dt"]
                    if pd.isna(dt):
                        continue
                    d_val = dt.date()
                    if not (today_utc <= d_val <= end_upcoming):
                        continue
                    spec = LEAGUE_BY_CODE[div]
                    h_res = resolver.resolve(div, str(row.get("HomeTeam", "")))
                    a_res = resolver.resolve(div, str(row.get("AwayTeam", "")))
                    odds_info = select_fd_benchmark_odds(row, match_date=dt)
                    t_str = str(row.get("Time") or "00:00").strip()
                    if len(t_str) == 5:
                        ko_iso = f"{d_val.strftime('%Y-%m-%d')}T{t_str}:00Z"
                    else:
                        ko_iso = f"{d_val.strftime('%Y-%m-%d')}T00:00:00Z"
                    upcoming_rows.append({
                        "match_date": d_val.strftime("%Y-%m-%d"),
                        "kickoff_utc": ko_iso,
                        "league_code": div,
                        "league_name": spec.league_name,
                        "stage": "regular-season",
                        "round_label": None,
                        "home_team_id": h_res["canonical_team_id"],
                        "away_team_id": a_res["canonical_team_id"],
                        "home_team_name": h_res["canonical_team_name"],
                        "away_team_name": a_res["canonical_team_name"],
                        "bzzoiro_home_team_id": h_res["bzzoiro_team_id"],
                        "bzzoiro_away_team_id": a_res["bzzoiro_team_id"],
                        "bzzoiro_home_logo_url": h_res["bzzoiro_logo_url"],
                        "bzzoiro_away_logo_url": a_res["bzzoiro_logo_url"],
                        "pitchapi_match_id": None,
                        "bzzoiro_event_id": None,
                        "espn_event_id": None,
                        "odds_avg_H": odds_info["odds_avg_H"],
                        "odds_avg_D": odds_info["odds_avg_D"],
                        "odds_avg_A": odds_info["odds_avg_A"],
                        "odds_max_H": odds_info["odds_max_H"],
                        "odds_max_D": odds_info["odds_max_D"],
                        "odds_max_A": odds_info["odds_max_A"],
                        "odds_bfe_H": odds_info["odds_bfe_H"],
                        "odds_bfe_D": odds_info["odds_bfe_D"],
                        "odds_bfe_A": odds_info["odds_bfe_A"],
                        "odds_bzzoiro_H": float("nan"),
                        "odds_bzzoiro_D": float("nan"),
                        "odds_bzzoiro_A": float("nan"),
                        "odds_consensus_H": odds_info["odds_consensus_H"],
                        "odds_consensus_D": odds_info["odds_consensus_D"],
                        "odds_consensus_A": odds_info["odds_consensus_A"],
                        "prob_consensus_H": odds_info["prob_consensus_H"],
                        "prob_consensus_D": odds_info["prob_consensus_D"],
                        "prob_consensus_A": odds_info["prob_consensus_A"],
                        "odds_source": odds_info["odds_source"],
                        "home_lineup_status": "unavailable",
                        "away_lineup_status": "unavailable",
                        "home_formation": None,
                        "away_formation": None,
                        "home_xi_json": None,
                        "away_xi_json": None,
                        "data_source": "fd_uk",
                        "ingested_at_utc": ingested_iso,
                    })
    except requests.RequestException:
        pass

    return recent_rows, upcoming_rows


def fetch_clubelo_daily_snapshot(
    target_date: date,
    session: requests.Session,
    telemetry: dict[str, Any],
) -> int:
    """Fetch daily ClubElo ratings snapshot cleanly (non-fatal on timeout)."""
    url = f"{CLUBELO_BASE_URL}/{target_date.strftime('%Y-%m-%d')}"
    try:
        resp = session.get(url, timeout=8)
        if resp.status_code == 200 and "Club" in resp.text[:120]:
            df = pd.read_csv(io.StringIO(resp.text))
            telemetry["clubelo"]["status"] = "ok"
            telemetry["clubelo"]["clubs_fetched"] = int(len(df))
            telemetry["clubelo"]["snapshot_date"] = target_date.strftime("%Y-%m-%d")
            return int(len(df))
        telemetry["clubelo"]["status"] = f"http_{resp.status_code}"
        return 0
    except requests.RequestException as exc:
        telemetry["clubelo"]["status"] = f"fallback_local_elo ({type(exc).__name__})"
        return 0


# ---------------------------------------------------------------------------
# Multi-source deterministic merger
# ---------------------------------------------------------------------------

def _is_present(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, (float, np.floating)):
        return bool(np.isfinite(val))
    if isinstance(val, str):
        return val.strip() != "" and val.strip().lower() != "unavailable"
    try:
        return bool(pd.notna(val))
    except Exception:
        return True


def merge_recent_results(
    existing_df: pd.DataFrame,
    new_rows: list[dict[str, Any]],
) -> pd.DataFrame:
    """Merge multi-source recent finished matches deduplicating by (date, home_id, away_id)."""
    priority_order = {"pitchapi": 0, "fd_uk": 1, "bzzoiro": 2, "espn": 3}
    merged: dict[str, dict[str, Any]] = {}

    all_records: list[dict[str, Any]] = []
    if existing_df is not None and not existing_df.empty:
        all_records.extend(existing_df.to_dict(orient="records"))
    all_records.extend(new_rows)

    all_records.sort(key=lambda r: priority_order.get(str(r.get("data_source", "")).split("+")[0], 9))

    for rec in all_records:
        key = make_match_dedup_key(
            str(rec.get("match_date", "")),
            str(rec.get("home_team_id", "")),
            str(rec.get("away_team_id", "")),
            str(rec.get("home_team_name", "")),
            str(rec.get("away_team_name", "")),
        )
        if key not in merged:
            merged[key] = dict(rec)
            continue

        cur = merged[key]
        # Combine data_source tags deterministically
        src_parts = set(str(cur.get("data_source") or "").split("+")) | set(str(rec.get("data_source") or "").split("+"))
        src_parts.discard("")
        cur["data_source"] = "+".join(sorted(src_parts))

        for k, v in rec.items():
            if k in {"data_source", "ingested_at_utc"}:
                continue
            if not _is_present(cur.get(k)) and _is_present(v):
                cur[k] = v
        cur["ingested_at_utc"] = max(str(cur.get("ingested_at_utc") or ""), str(rec.get("ingested_at_utc") or ""))

    if not merged:
        return pd.DataFrame(columns=[
            "match_date", "kickoff_utc", "league_code", "league_name", "stage",
            "home_team_id", "away_team_id", "home_team_name", "away_team_name",
            "home_goals", "away_goals", "ftr", "pitchapi_match_id",
            "bzzoiro_home_team_id", "bzzoiro_away_team_id",
            "home_xg", "away_xg", "home_xt", "away_xt",
            "home_vaep", "away_vaep", "home_ppda", "away_ppda",
            "home_field_tilt", "away_field_tilt",
            "home_avg_shot_x_norm", "home_avg_shot_y_norm",
            "away_avg_shot_x_norm", "away_avg_shot_y_norm",
            "prob_close_H", "prob_close_D", "prob_close_A",
            "odds_source", "data_source", "ingested_at_utc",
        ])

    df = pd.DataFrame(list(merged.values()))
    df = df.sort_values(["match_date", "league_code", "home_team_id"]).reset_index(drop=True)
    for col in ("bzzoiro_home_team_id", "bzzoiro_away_team_id"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df


def merge_upcoming_fixtures(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Merge multi-source upcoming fixtures, combining PitchAPI lineups, FD Avg/BFE/Max odds, and Bzzoiro odds/IDs."""
    priority_order = {"fd_uk": 0, "pitchapi": 1, "bzzoiro": 2, "espn": 3}
    rows_sorted = sorted(rows, key=lambda r: priority_order.get(str(r.get("data_source", "")), 9))
    merged: dict[str, dict[str, Any]] = {}

    for rec in rows_sorted:
        key = make_match_dedup_key(
            str(rec.get("match_date", "")),
            str(rec.get("home_team_id", "")),
            str(rec.get("away_team_id", "")),
            str(rec.get("home_team_name", "")),
            str(rec.get("away_team_name", "")),
        )
        if key not in merged:
            merged[key] = dict(rec)
            continue

        cur = merged[key]
        src_parts = set(str(cur.get("data_source") or "").split("+")) | set(str(rec.get("data_source") or "").split("+"))
        src_parts.discard("")
        cur["data_source"] = "+".join(sorted(src_parts))

        for k, v in rec.items():
            if k in {"data_source", "ingested_at_utc"}:
                continue
            if not _is_present(cur.get(k)) and _is_present(v):
                cur[k] = v

        # Prefer FD Avg/BFE/Max consensus; blend/fallback to Bzzoiro consensus if FD odds missing
        if not np.isfinite(safe_float(cur.get("odds_consensus_H"))) and np.isfinite(safe_float(cur.get("odds_bzzoiro_H"))):
            cur["odds_consensus_H"] = cur["odds_bzzoiro_H"]
            cur["odds_consensus_D"] = cur["odds_bzzoiro_D"]
            cur["odds_consensus_A"] = cur["odds_bzzoiro_A"]
            ph, pd_, pa = devig_3way_scalars(cur["odds_consensus_H"], cur["odds_consensus_D"], cur["odds_consensus_A"])
            cur["prob_consensus_H"], cur["prob_consensus_D"], cur["prob_consensus_A"] = ph, pd_, pa
            if not cur.get("odds_source"):
                cur["odds_source"] = "bzzoiro_consensus"

    if not merged:
        return pd.DataFrame(columns=[
            "match_date", "kickoff_utc", "league_code", "league_name", "stage", "round_label",
            "home_team_id", "away_team_id", "home_team_name", "away_team_name",
            "bzzoiro_home_team_id", "bzzoiro_away_team_id",
            "bzzoiro_home_logo_url", "bzzoiro_away_logo_url",
            "pitchapi_match_id", "bzzoiro_event_id", "espn_event_id",
            "odds_avg_H", "odds_avg_D", "odds_avg_A",
            "odds_max_H", "odds_max_D", "odds_max_A",
            "odds_bfe_H", "odds_bfe_D", "odds_bfe_A",
            "odds_bzzoiro_H", "odds_bzzoiro_D", "odds_bzzoiro_A",
            "odds_consensus_H", "odds_consensus_D", "odds_consensus_A",
            "prob_consensus_H", "prob_consensus_D", "prob_consensus_A",
            "odds_source",
            "home_lineup_status", "away_lineup_status",
            "home_formation", "away_formation", "home_xi_json", "away_xi_json",
            "data_source", "ingested_at_utc",
        ])

    df = pd.DataFrame(list(merged.values()))
    df = df.sort_values(["kickoff_utc", "league_code", "home_team_id"]).reset_index(drop=True)
    for col in ("bzzoiro_home_team_id", "bzzoiro_away_team_id", "bzzoiro_event_id"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    return df


# ---------------------------------------------------------------------------
# Local max date detection & main orchestrator
# ---------------------------------------------------------------------------

def detect_local_max_date(
    matches_canonical_path: Path | None = None,
    live_recent_path: Path | None = None,
) -> date:
    """Detect maximum played match date across local canonical and live recent tables."""
    max_dt: pd.Timestamp | None = None
    mc_path = matches_canonical_path or resolve_matches_canonical_path()
    if mc_path.exists():
        mc = pd.read_parquet(mc_path, columns=["match_date"])
        dt = pd.to_datetime(mc["match_date"], utc=True, errors="coerce").max()
        if pd.notna(dt):
            max_dt = dt

    lr_path = live_recent_path or (PROCESSED_DIR / "live_recent_results_2627.parquet")
    if lr_path.exists():
        lr = pd.read_parquet(lr_path, columns=["match_date"])
        dt2 = pd.to_datetime(lr["match_date"], utc=True, errors="coerce").max()
        if pd.notna(dt2) and (max_dt is None or dt2 > max_dt):
            max_dt = dt2

    if max_dt is None:
        return (datetime.now(timezone.utc) - timedelta(days=7)).date()
    return max_dt.date()


def check_cooldown_active(status_path: Path, now_utc: datetime, cooldown_minutes: int = COOLDOWN_MINUTES) -> tuple[bool, float | None]:
    if not status_path.exists():
        return False, None
    try:
        data = json.loads(status_path.read_text(encoding="utf-8"))
        last_str = data.get("last_sync_utc")
        if not last_str:
            return False, None
        last_dt = datetime.fromisoformat(str(last_str).replace("Z", "+00:00"))
        if last_dt.tzinfo is None:
            last_dt = last_dt.replace(tzinfo=timezone.utc)
        elapsed_min = (now_utc - last_dt).total_seconds() / 60.0
        return (elapsed_min < cooldown_minutes), round(elapsed_min, 2)
    except Exception:
        return False, None


def append_closed_results_to_canonical(
    recent_df: pd.DataFrame,
    matches_canonical_path: Path | None,
) -> dict[str, int]:
    """Safely deduplicate and append newly finished matches into matches_canonical.parquet,
    and fill missing xG/PPDA on matching 2026/27 canonical rows without corrupting schema.
    """
    if matches_canonical_path is None or not matches_canonical_path.exists() or recent_df is None or recent_df.empty:
        return {"appended": 0, "xg_updated": 0}

    mc = pd.read_parquet(matches_canonical_path)
    required = {"match_id", "match_date", "home_team_id", "away_team_id", "home_goals", "away_goals"}
    if not required.issubset(set(mc.columns)):
        return {"appended": 0, "xg_updated": 0}

    mc_dates = pd.to_datetime(mc["match_date"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
    existing_map: dict[tuple[str, str, str], int] = {
        (str(d), str(h), str(a)): int(i)
        for i, (d, h, a) in enumerate(zip(mc_dates, mc["home_team_id"].astype(str), mc["away_team_id"].astype(str)))
    }
    existing_ids = set(mc["match_id"].astype(str).tolist())

    new_rows: list[dict[str, Any]] = []
    xg_updated = 0
    mc_is_tz_aware = isinstance(mc["match_date"].dtype, pd.DatetimeTZDtype)

    for rec in recent_df.to_dict(orient="records"):
        hg, ag = safe_float(rec.get("home_goals")), safe_float(rec.get("away_goals"))
        if not (np.isfinite(hg) and np.isfinite(ag)):
            continue
        ymd = str(rec.get("match_date", ""))[:10]
        hid = str(rec.get("home_team_id", ""))
        aid = str(rec.get("away_team_id", ""))
        key = (ymd, hid, aid)

        if key in existing_map:
            row_i = existing_map[key]
            # Enrich missing xG/PPDA in-place if newly available from PitchAPI
            hxg, axg = safe_float(rec.get("home_xg")), safe_float(rec.get("away_xg"))
            if "home_xg" in mc.columns and pd.isna(mc.at[row_i, "home_xg"]) and np.isfinite(hxg) and np.isfinite(axg):
                mc.at[row_i, "home_xg"] = hxg
                mc.at[row_i, "away_xg"] = axg
                if "has_xg" in mc.columns:
                    mc.at[row_i, "has_xg"] = True
                hppda, appda = safe_float(rec.get("home_ppda")), safe_float(rec.get("away_ppda"))
                if "home_ppda" in mc.columns and np.isfinite(hppda):
                    mc.at[row_i, "home_ppda"] = hppda
                if "away_ppda" in mc.columns and np.isfinite(appda):
                    mc.at[row_i, "away_ppda"] = appda
                xg_updated += 1
            continue

        lg = str(rec.get("league_code", ""))
        mid = f"LIVE2627_{lg}_{ymd}_{hid}_{aid}"
        if mid in existing_ids:
            continue
        existing_ids.add(mid)

        dt_val = pd.Timestamp(ymd, tz="UTC") if mc_is_tz_aware else pd.Timestamp(ymd)
        ssn_yr = int(ymd[:4]) if int(ymd[5:7]) >= 7 else int(ymd[:4]) - 1
        ftr = "H" if hg > ag else ("A" if hg < ag else "D")
        hxg, axg = safe_float(rec.get("home_xg")), safe_float(rec.get("away_xg"))
        hppda, appda = safe_float(rec.get("home_ppda")), safe_float(rec.get("away_ppda"))

        # Populate strictly matching canonical columns (never injecting Pinnacle post-2025-07-23)
        odds_src = rec.get("odds_source")
        if odds_src and "pinnacle" in str(odds_src).lower():
            odds_src = "fd_avg"
        base_row: dict[str, Any] = {c: np.nan for c in mc.columns}
        base_row.update({
            "source_group": "live_closed_loop",
            "league_code": lg,
            "season_start_year": ssn_yr,
            "is_top5_eu": lg in {"E0", "SP1", "D1", "I1", "F1"},
            "match_date": dt_val,
            "home_team_id": hid,
            "away_team_id": aid,
            "home_team_name": str(rec.get("home_team_name", hid)),
            "away_team_name": str(rec.get("away_team_name", aid)),
            "home_goals": int(round(hg)),
            "away_goals": int(round(ag)),
            "ftr": ftr,
            "match_id": mid,
            "home_xg": hxg if np.isfinite(hxg) else np.nan,
            "away_xg": axg if np.isfinite(axg) else np.nan,
            "home_ppda": hppda if np.isfinite(hppda) else np.nan,
            "away_ppda": appda if np.isfinite(appda) else np.nan,
            "has_xg": bool(np.isfinite(hxg) and np.isfinite(axg)),
            "prob_close_H": safe_float(rec.get("prob_close_H")),
            "prob_close_D": safe_float(rec.get("prob_close_D")),
            "prob_close_A": safe_float(rec.get("prob_close_A")),
            "odds_source_close": odds_src,
        })
        new_rows.append({c: base_row[c] for c in mc.columns})

    if new_rows or xg_updated > 0:
        if new_rows:
            add_df = pd.DataFrame(new_rows)
            for c in mc.columns:
                if pd.api.types.is_bool_dtype(mc[c]):
                    add_df[c] = add_df[c].fillna(False).astype(bool)
            mc = pd.concat([mc, add_df], ignore_index=True)
        mc.to_parquet(matches_canonical_path, index=False, compression="zstd")

    return {"appended": len(new_rows), "xg_updated": xg_updated}


def update_team_elo_sequentially(
    recent_df: pd.DataFrame,
    elo_path: Path,
) -> int:
    """Update data/processed/team_elo_current.parquet sequentially for finished matches newer than last_match_date."""
    if not elo_path.exists() or recent_df is None or recent_df.empty:
        return 0

    elo_df = pd.read_parquet(elo_path)
    if "team_id" not in elo_df.columns or "elo_current" not in elo_df.columns:
        return 0

    elo_df = elo_df.copy()
    has_date_col = "last_match_date" in elo_df.columns
    if not has_date_col:
        elo_df["last_match_date"] = pd.Timestamp("2026-12-20", tz="UTC")

    ratings = dict(zip(elo_df["team_id"].astype(str), elo_df["elo_current"].astype(float)))
    last_dates = {
        str(tid): pd.to_datetime(dt, utc=True, errors="coerce")
        for tid, dt in zip(elo_df["team_id"].astype(str), elo_df["last_match_date"])
    }
    last_lgs = dict(zip(elo_df["team_id"].astype(str), elo_df["last_league_code"].astype(str))) if "last_league_code" in elo_df.columns else {}
    last_ssns = dict(zip(elo_df["team_id"].astype(str), elo_df["last_season_start_year"].astype(int))) if "last_season_start_year" in elo_df.columns else {}
    mp_cnts = dict(zip(elo_df["team_id"].astype(str), elo_df["matches_played"].astype(int))) if "matches_played" in elo_df.columns else {}

    rec_sorted = recent_df.sort_values(["match_date", "home_team_id"]).to_dict(orient="records")
    updated_matches = 0
    for rec in rec_sorted:
        hg, ag = safe_float(rec.get("home_goals")), safe_float(rec.get("away_goals"))
        if not (np.isfinite(hg) and np.isfinite(ag)):
            continue
        dt = pd.to_datetime(rec.get("match_date"), utc=True, errors="coerce")
        if pd.isna(dt):
            continue
        hid, aid = str(rec.get("home_team_id", "")), str(rec.get("away_team_id", ""))
        lg = str(rec.get("league_code", ""))
        # Idempotency guard: skip if BOTH teams already processed on/after this match date
        dh, da = last_dates.get(hid), last_dates.get(aid)
        if pd.notna(dh) and pd.notna(da) and dt <= dh and dt <= da:
            continue

        base_prior = INITIAL_TIER_ELO.get(lg, 1480.0)
        rh = ratings.get(hid, base_prior)
        ra = ratings.get(aid, base_prior)
        diff = (rh + HOME_ADVANTAGE_ELO) - ra
        s_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        e_h = 1.0 / (1.0 + 10.0 ** (-max(-10.0, min(10.0, diff / 400.0))))
        delta = k_factor_for_league(lg) * goal_margin_multiplier(int(round(hg)) - int(round(ag))) * (s_h - e_h)

        ratings[hid] = rh + delta
        ratings[aid] = ra - delta
        last_dates[hid] = dt
        last_dates[aid] = dt
        last_lgs[hid] = lg
        last_lgs[aid] = lg
        ssn = dt.year if dt.month >= 7 else dt.year - 1
        last_ssns[hid] = max(last_ssns.get(hid, ssn), ssn)
        last_ssns[aid] = max(last_ssns.get(aid, ssn), ssn)
        mp_cnts[hid] = mp_cnts.get(hid, 0) + 1
        mp_cnts[aid] = mp_cnts.get(aid, 0) + 1
        updated_matches += 1

    if updated_matches > 0:
        existing_set = set(elo_df["team_id"].astype(str))
        elo_df["elo_current"] = elo_df["team_id"].astype(str).map(ratings).astype("float32")
        elo_df["last_match_date"] = elo_df["team_id"].astype(str).map(last_dates)
        if "last_league_code" in elo_df.columns:
            elo_df["last_league_code"] = elo_df["team_id"].astype(str).map(last_lgs)
        if "last_season_start_year" in elo_df.columns:
            elo_df["last_season_start_year"] = elo_df["team_id"].astype(str).map(last_ssns).astype("int16")
        if "matches_played" in elo_df.columns:
            elo_df["matches_played"] = elo_df["team_id"].astype(str).map(mp_cnts).astype("int32")

        # Add any newly seen teams cleanly
        extra_rows = []
        for tid in sorted(set(ratings.keys()) - existing_set):
            row = {c: np.nan for c in elo_df.columns}
            row["team_id"] = tid
            row["elo_current"] = np.float32(ratings[tid])
            row["last_match_date"] = last_dates[tid]
            if "last_league_code" in row:
                row["last_league_code"] = last_lgs.get(tid, "INT")
            if "last_season_start_year" in row:
                row["last_season_start_year"] = last_ssns.get(tid, 2026)
            if "matches_played" in row:
                row["matches_played"] = mp_cnts.get(tid, 1)
            extra_rows.append(row)
        if extra_rows:
            elo_df = pd.concat([elo_df, pd.DataFrame(extra_rows)], ignore_index=True)

        elo_df.to_parquet(elo_path, index=False, compression="zstd", compression_level=9)
    return updated_matches


def run_incremental_sync(
    days_ahead: int = 7,
    force: bool = False,
    *,
    now_utc: datetime | None = None,
    session: requests.Session | None = None,
    processed_dir: Path | None = None,
    assets_dir: Path | None = None,
    matches_canonical_path: Path | None = None,
) -> dict[str, Any]:
    """Run incremental batch sync for played deltas up to yesterday UTC + upcoming fixtures."""
    load_dotenv(PROJECT_ROOT / ".env")

    proc_dir = processed_dir or PROCESSED_DIR
    ast_dir = assets_dir or APP_ASSETS_DIR
    proc_dir.mkdir(parents=True, exist_ok=True)
    ast_dir.mkdir(parents=True, exist_ok=True)

    status_path = ast_dir / "live_sync_status.json"
    recent_path = proc_dir / "live_recent_results_2627.parquet"
    upcoming_path = proc_dir / "live_upcoming_fixtures.parquet"
    crosswalk_path = proc_dir / "id_crosswalk.parquet"

    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)

    # Enforce 30-minute cooldown unless force=True
    if not force:
        in_cooldown, elapsed_min = check_cooldown_active(status_path, now, COOLDOWN_MINUTES)
        if in_cooldown:
            existing_status = json.loads(status_path.read_text(encoding="utf-8"))
            existing_status["skipped_due_to_cooldown"] = True
            existing_status["cooldown_elapsed_minutes"] = elapsed_min
            existing_status["last_checked_utc"] = now.isoformat()
            return existing_status

    today_utc = now.date()
    yesterday_utc = today_utc - timedelta(days=1)
    end_upcoming = today_utc + timedelta(days=max(1, int(days_ahead)))

    local_max_date = detect_local_max_date(matches_canonical_path=matches_canonical_path, live_recent_path=recent_path)
    delta_start = local_max_date + timedelta(days=1)
    # Cap delta window to max 14 days to protect daily quotas on cold start
    if delta_start < yesterday_utc - timedelta(days=14):
        delta_start = yesterday_utc - timedelta(days=14)

    delta_dates: list[date] = []
    cur_d = delta_start
    while cur_d <= yesterday_utc:
        delta_dates.append(cur_d)
        cur_d += timedelta(days=1)

    upcoming_dates: list[date] = [today_utc + timedelta(days=i) for i in range(max(1, int(days_ahead)) + 1)]

    telemetry: dict[str, Any] = {
        "pitchapi": {"calls_made": 0, "quota_limit": 15000, "quota_remaining": None, "quota_reset": None},
        "bzzoiro": {"calls_made": 0, "quota_limit": 7500, "quota_remaining": None, "odds_mode": None},
        "espn": {"calls_made": 0, "host_used": None, "fallback_triggered": False},
        "football_data": {"calls_made": 0, "pinnacle_ignored_post_2025_07_23": True},
        "clubelo": {"status": "not_run", "clubs_fetched": 0, "snapshot_date": None},
    }

    xw_df = pd.read_parquet(crosswalk_path) if crosswalk_path.exists() else pd.DataFrame()
    resolver = CrosswalkResolver(xw_df)

    pitch_key = os.getenv("PITCHAPI_API_KEY", "").strip()
    bzz_token = os.getenv("BZZOIRO_API_TOKEN", "").strip()
    http_sess = session or requests.Session()

    # 1) PitchAPI played delta (status=played) + upcoming (status=upcoming)
    p_recent, p_upcoming = fetch_pitchapi_delta_and_upcoming(
        delta_dates=delta_dates,
        upcoming_dates=upcoming_dates,
        api_key=pitch_key,
        resolver=resolver,
        session=http_sess,
        telemetry=telemetry,
        now_utc=now,
    )

    # 2) Bzzoiro v2 delta + upcoming + UCL stage-filtered + standings + odds/best (or Free consensus fallback)
    b_recent, b_upcoming, standings_summary = fetch_bzzoiro_events_odds_and_standings(
        delta_start=delta_start if delta_dates else yesterday_utc,
        yesterday_utc=yesterday_utc,
        today_utc=today_utc,
        end_upcoming=end_upcoming,
        token=bzz_token,
        resolver=resolver,
        session=http_sess,
        telemetry=telemetry,
        now_utc=now,
    )

    # 3) Football-Data.co.uk delta CSVs + upcoming fixtures.csv (Avg / BFE / Max, NO Pinnacle)
    fd_recent, fd_upcoming = fetch_football_data_delta_and_fixtures(
        delta_start=delta_start if delta_dates else yesterday_utc,
        yesterday_utc=yesterday_utc,
        today_utc=today_utc,
        end_upcoming=end_upcoming,
        resolver=resolver,
        session=http_sess,
        telemetry=telemetry,
        now_utc=now,
    )

    # 4) ESPN Hidden API (single-day ?dates=YYYYMMDD, NO Chrome UA, 403 fallback)
    espn_recent, espn_upcoming = fetch_espn_delta_and_upcoming(
        delta_dates=delta_dates,
        upcoming_dates=upcoming_dates[: min(len(upcoming_dates), 4)],
        resolver=resolver,
        session=http_sess,
        telemetry=telemetry,
        now_utc=now,
    )

    # 5) ClubElo daily snapshot (non-fatal)
    fetch_clubelo_daily_snapshot(yesterday_utc, http_sess, telemetry)

    existing_recent = pd.read_parquet(recent_path) if recent_path.exists() else pd.DataFrame()
    all_new_recent = p_recent + fd_recent + b_recent + espn_recent

    # Cold-seed fallback: if live_recent_results_2627.parquet is empty AND the strict delta window
    # (e.g. holiday dates Dec 24-25) had 0 played fixtures, seed the last 7 days up to yesterday UTC
    # so recent 2026/27 tactical analytics (xG, xT, VAEP, PPDA, field_tilt) are populated immediately.
    if existing_recent.empty and not all_new_recent:
        seed_start = yesterday_utc - timedelta(days=6)
        seed_dates = [seed_start + timedelta(days=i) for i in range(7) if (seed_start + timedelta(days=i)) not in set(delta_dates)]
        if seed_dates:
            sp_recent, _ = fetch_pitchapi_delta_and_upcoming(
                delta_dates=seed_dates,
                upcoming_dates=[],
                api_key=pitch_key,
                resolver=resolver,
                session=http_sess,
                telemetry=telemetry,
                now_utc=now,
            )
            sfd_recent, _ = fetch_football_data_delta_and_fixtures(
                delta_start=seed_start,
                yesterday_utc=yesterday_utc,
                today_utc=today_utc,
                end_upcoming=today_utc,
                resolver=resolver,
                session=http_sess,
                telemetry=telemetry,
                now_utc=now,
            )
            all_new_recent = sp_recent + sfd_recent
            delta_dates = sorted(set(delta_dates) | set(seed_dates))

    merged_recent = merge_recent_results(existing_recent, all_new_recent)
    merged_upcoming = merge_upcoming_fixtures(fd_upcoming + p_upcoming + b_upcoming + espn_upcoming)

    merged_recent.to_parquet(recent_path, index=False, compression="zstd")
    merged_upcoming.to_parquet(upcoming_path, index=False, compression="zstd")

    # Closed-Loop: settle pending predictions ledger, append closed results to canonical, update Elo sequentially
    from src.models.predict_upcoming_ranked import settle_predictions_ledger

    _, ledger_stats = settle_predictions_ledger(merged_recent, proc_dir / "predictions_ledger.parquet")
    mc_target = matches_canonical_path if matches_canonical_path is not None else resolve_matches_canonical_path()
    canon_stats = append_closed_results_to_canonical(merged_recent, mc_target)
    elo_updated = update_team_elo_sequentially(merged_recent, proc_dir / "team_elo_current.parquet")

    status_payload = {
        "status": "ok",
        "last_sync_utc": now.isoformat(),
        "cooldown_minutes": COOLDOWN_MINUTES,
        "skipped_due_to_cooldown": False,
        "days_ahead": int(days_ahead),
        "local_max_date_before": local_max_date.strftime("%Y-%m-%d"),
        "delta_window_start": delta_dates[0].strftime("%Y-%m-%d") if delta_dates else None,
        "delta_window_end": delta_dates[-1].strftime("%Y-%m-%d") if delta_dates else None,
        "upcoming_window_start": today_utc.strftime("%Y-%m-%d"),
        "upcoming_window_end": end_upcoming.strftime("%Y-%m-%d"),
        "recent_results_count": int(len(merged_recent)),
        "recent_results_with_xg": int(merged_recent["home_xg"].notna().sum()) if not merged_recent.empty else 0,
        "recent_results_with_advanced": int(merged_recent["home_xt"].notna().sum()) if not merged_recent.empty else 0,
        "upcoming_fixtures_count": int(len(merged_upcoming)),
        "upcoming_with_odds": int(merged_upcoming["odds_consensus_H"].notna().sum()) if not merged_upcoming.empty else 0,
        "upcoming_with_lineups": int(
            (merged_upcoming["home_lineup_status"].isin(["confirmed", "predicted"])).sum()
        ) if not merged_upcoming.empty else 0,
        "closed_loop": {
            "ledger_settled_now": ledger_stats.get("settled_now", 0),
            "ledger_total_settled": ledger_stats.get("total_settled", 0),
            "ledger_hit_rate_pct": ledger_stats.get("hit_rate_pct"),
            "canonical_appended": canon_stats.get("appended", 0),
            "canonical_xg_updated": canon_stats.get("xg_updated", 0),
            "elo_matches_updated": elo_updated,
        },
        "recent_parquet_kb": round(recent_path.stat().st_size / 1024.0, 2),
        "upcoming_parquet_kb": round(upcoming_path.stat().st_size / 1024.0, 2),
        "standings_synced_leagues": standings_summary,
        "quota": telemetry,
    }
    status_path.write_text(json.dumps(status_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return status_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Incremental multi-API live sync for football-360-ml.")
    parser.add_argument("--days-ahead", type=int, default=7, help="Number of days ahead for upcoming fixtures.")
    parser.add_argument("--force", action="store_true", help="Bypass the 30-minute cooldown guard.")
    args = parser.parse_args()

    result = run_incremental_sync(days_ahead=args.days_ahead, force=args.force)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
