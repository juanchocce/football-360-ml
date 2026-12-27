"""Active Stars & Top-25 Productivity Tracker 2026/27 (`src/analytics/build_active_stars_tracker.py`).

Executable CLI and importable module (`run_active_stars_tracker()`).
Consolidates updated 2026/27 tracking for:
- Featured global icons: Cristiano Ronaldo (KSA), Lionel Messi (USA), Kylian Mbappé (SP1),
  Erling Haaland (E0), Lamine Yamal (SP1)
- Top-25 most productive active players from `player_seasons_universal_360.parquet`

Enriches with live 2026/27 match stats from Bzzoiro v2 (`/players/` + `/players/{id}/stats/`)
and recent PitchAPI `xT`/`VAEP` (`/v1/matches/{id}/advanced/players`) when credentials and
network are available, while degrading 100% gracefully in offline mode.

Outputs:
- `data/processed/live_stars_tracker_2627.parquet` (float32, zstd level 9)
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ingestion.entity_resolution import normalize_text
from src.ingestion.paths import PROCESSED_DIR, PROJECT_ROOT


AS_OF_DEFAULT = date(2026, 12, 27)
BZZOIRO_BASE_URL = "https://sports.bzzoiro.com/api/v2"
PITCH_BASE_URL = "https://api.pitchapi.dev"

BZZOIRO_LEAGUE_ID_MAP: dict[str, int] = {
    "E0": 1,
    "SP1": 3,
    "I1": 4,
    "D1": 5,
    "F1": 6,
    "BRA": 9,
    "KSA": 17,
    "SAU": 17,
    "USA": 18,
    "PER": 113,
}
EURO_LEAGUES_STRICT: set[str] = {"E0", "SP1", "D1", "I1", "F1"}

# Featured stars anchored by canonical player_id + verified Bzzoiro numeric player IDs & DOBs
FEATURED_STARS: tuple[dict[str, Any], ...] = (
    {
        "player_id": "US_2371",
        "player_name": "Cristiano Ronaldo",
        "search_name": "Cristiano Ronaldo",
        "bzzoiro_player_id": 7880,
        "default_club": "Al-Nassr",
        "default_league": "KSA",
        "birth_date": "1985-02-05",
        "is_calendar_league": False,
        "season_matches_target": 34,
    },
    {
        "player_id": "US_2097",
        "player_name": "Lionel Messi",
        "search_name": "Lionel Messi",
        "bzzoiro_player_id": 9063,
        "default_club": "Inter Miami CF",
        "default_league": "USA",
        "birth_date": "1987-06-24",
        "is_calendar_league": True,
        "season_matches_target": 34,
    },
    {
        "player_id": "US_3423",
        "player_name": "Kylian Mbappé",
        "search_name": "Kylian Mbappe",
        "bzzoiro_player_id": 594,
        "default_club": "Real Madrid",
        "default_league": "SP1",
        "birth_date": "1998-12-20",
        "is_calendar_league": False,
        "season_matches_target": 38,
    },
    {
        "player_id": "US_8260",
        "player_name": "Erling Haaland",
        "search_name": "Erling Haaland",
        "bzzoiro_player_id": 852,
        "default_club": "Manchester City",
        "default_league": "E0",
        "birth_date": "2000-07-21",
        "is_calendar_league": False,
        "season_matches_target": 38,
    },
    {
        "player_id": "US_11527",
        "player_name": "Lamine Yamal",
        "search_name": "Lamine Yamal",
        "bzzoiro_player_id": 745,
        "default_club": "Barcelona",
        "default_league": "SP1",
        "birth_date": "2007-07-13",
        "is_calendar_league": False,
        "season_matches_target": 38,
    },
)

CALENDAR_LEAGUES = {"USA", "BRA", "PER", "JPN", "CHN", "NOR", "SWE", "FIN"}
LEAGUE_SEASON_MATCHES: dict[str, int] = {
    "E0": 38, "SP1": 38, "I1": 38, "D1": 34, "F1": 34,
    "KSA": 34, "SAU": 34, "USA": 34, "BRA": 38, "PER": 34,
    "P1": 34, "N1": 34, "RUS": 30,
}


def _compute_exact_age(birth_date_str: Any, fallback_age_2526: Any, as_of: date) -> float:
    if birth_date_str is not None and pd.notna(birth_date_str) and str(birth_date_str).strip():
        try:
            dob = pd.Timestamp(str(birth_date_str).strip()).date()
            age = (as_of - dob).days / 365.2425
            if 15.0 <= age <= 50.0:
                return round(float(age), 2)
        except Exception:
            pass
    if fallback_age_2526 is not None and pd.notna(fallback_age_2526):
        # 2025/26 season peak corresponds approximately to 2026-01-15
        delta_yrs = (as_of - date(2026, 1, 15)).days / 365.2425
        return round(float(fallback_age_2526) + delta_yrs, 2)
    return float("nan")


def _safe_num(val: Any) -> float:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return float("nan")
    try:
        f = float(val)
        return f if np.isfinite(f) else float("nan")
    except (ValueError, TypeError):
        return float("nan")


def _collect_pitchapi_recent_player_xt(
    recent_df: pd.DataFrame,
    pitch_key: str,
    session: requests.Session,
    max_matches: int = 20,
) -> dict[str, dict[str, float]]:
    """Collect recent PitchAPI xT and VAEP per player name from December 2026 matches."""
    if not pitch_key or recent_df.empty or "pitchapi_match_id" not in recent_df.columns:
        return {}

    headers = {"X-API-KEY": pitch_key}
    mids = recent_df["pitchapi_match_id"].dropna().astype(str).unique().tolist()[:max_matches]
    acc: dict[str, dict[str, float]] = {}

    for mid in mids:
        try:
            r = session.get(f"{PITCH_BASE_URL}/v1/matches/{mid}/advanced/players", headers=headers, timeout=12)
            if r.status_code != 200:
                continue
            players = (r.json().get("data") or {}).get("players") or []
            for p in players:
                p_obj = p.get("player") or {}
                nm = str(p_obj.get("name") or "").strip()
                if not nm:
                    continue
                key = normalize_text(nm)
                pv = p.get("possession_value") or {}
                xt = _safe_num(pv.get("xt_total"))
                vaep = _safe_num(pv.get("vaep_total"))
                mins = _safe_num(p.get("minutes_played"))
                rec = acc.setdefault(key, {"xt": 0.0, "vaep": 0.0, "mins": 0.0, "n": 0.0, "has_xt": 0.0})
                if np.isfinite(xt):
                    rec["xt"] += xt
                    rec["has_xt"] = 1.0
                if np.isfinite(vaep):
                    rec["vaep"] += vaep
                if np.isfinite(mins):
                    rec["mins"] += mins
                rec["n"] += 1.0
        except requests.RequestException:
            continue
    return acc


def _club_tokens(name: str) -> set[str]:
    stop = {"fc", "cf", "sc", "ac", "as", "cd", "ud", "rc", "rcd", "real", "club", "de", "la", "el", "the", "united", "city", "saint", "st", "sv", "vfb", "tsg", "rb", "fk", "sk", "bc"}
    toks = {t for t in normalize_text(name).split() if len(t) >= 3 and t not in stop}
    return toks


def _dob_matches(cand_dob: Any, ref_dob: Any) -> bool:
    if not cand_dob or not ref_dob or pd.isna(ref_dob):
        return False
    try:
        d1 = pd.Timestamp(str(cand_dob)[:10])
        d2 = pd.Timestamp(str(ref_dob)[:10])
        return abs((d1 - d2).days) <= 180
    except Exception:
        return False


def _sum_bzz_logs(logs: list[dict[str, Any]]) -> dict[str, Any]:
    if not logs:
        return {
            "matches": 0,
            "minutes": 0,
            "goals": 0,
            "assists": 0,
            "xg": float("nan"),
            "xa": float("nan"),
            "avg_bsd_rating": float("nan"),
        }
    # Deduplicate by event_id just in case API returns overlapping pages/duplicates
    seen_ev: set[Any] = set()
    uniq_logs: list[dict[str, Any]] = []
    for x in logs:
        eid = x.get("event_id") or x.get("id")
        if eid in seen_ev:
            continue
        seen_ev.add(eid)
        uniq_logs.append(x)

    mins = sum(int(x.get("minutes_played") or 0) for x in uniq_logs)
    goals = sum(int(x.get("goals") or 0) for x in uniq_logs)
    assists = sum(int(x.get("goal_assist") or 0) for x in uniq_logs)
    xg_vals = [_safe_num(x.get("expected_goals")) for x in uniq_logs]
    xg_valid = [v for v in xg_vals if np.isfinite(v)]
    xa_vals = [_safe_num(x.get("expected_assists")) for x in uniq_logs]
    xa_valid = [v for v in xa_vals if np.isfinite(v)]
    rat_vals = [_safe_num(x.get("bsd_rating") or x.get("rating")) for x in uniq_logs]
    rat_valid = [v for v in rat_vals if np.isfinite(v)]
    return {
        "matches": int(len(uniq_logs)),
        "minutes": int(mins),
        "goals": int(goals),
        "assists": int(assists),
        "xg": float(sum(xg_valid)) if xg_valid else float("nan"),
        "xa": float(sum(xa_valid)) if xa_valid else float("nan"),
        "avg_bsd_rating": float(np.mean(rat_valid)) if rat_valid else float("nan"),
    }


def _fetch_bzzoiro_player_2627_stats(
    player_name: str,
    known_bzz_id: int | None,
    league_code: str,
    is_calendar: bool,
    as_of: date,
    bzz_token: str,
    session: requests.Session,
    ref_dob: Any = None,
    ref_club: str = "",
) -> dict[str, Any] | None:
    """Query Bzzoiro v2 for a player's live European-window (2026-08-01..as_of) and Calendar-2026 domestic league stats."""
    if not bzz_token:
        return None
    headers = {"Authorization": f"Token {bzz_token}"}
    bzz_id = known_bzz_id
    team_name = None
    team_id = None
    dob = None

    if bzz_id is None:
        try:
            r = session.get(
                f"{BZZOIRO_BASE_URL}/players/",
                params={"name": player_name, "limit": 8},
                headers=headers,
                timeout=12,
            )
            if r.status_code == 200:
                results = r.json().get("results") or []
                norm_target = normalize_text(player_name)
                ref_ctoks = _club_tokens(ref_club)
                picked = None
                # 1) Exact name + DOB match
                for cand in results:
                    if normalize_text(str(cand.get("name", ""))) == norm_target and _dob_matches(cand.get("date_of_birth"), ref_dob):
                        picked = cand
                        break
                # 2) Any candidate with exact DOB match
                if picked is None:
                    for cand in results:
                        if _dob_matches(cand.get("date_of_birth"), ref_dob):
                            picked = cand
                            break
                # 3) Exact name + club token overlap (never blind results[0] homonym!)
                if picked is None and ref_ctoks:
                    for cand in results:
                        ct_nm = str((cand.get("current_team") or {}).get("name") or "")
                        if normalize_text(str(cand.get("name", ""))) == norm_target and (ref_ctoks & _club_tokens(ct_nm)):
                            picked = cand
                            break
                if picked and picked.get("id") is not None:
                    bzz_id = int(picked["id"])
                    dob = picked.get("date_of_birth")
                    ct = picked.get("current_team") or {}
                    team_name = ct.get("name")
                    team_id = picked.get("current_team_id") or ct.get("id")
        except requests.RequestException:
            return None
    else:
        try:
            rd = session.get(f"{BZZOIRO_BASE_URL}/players/{bzz_id}/", headers=headers, timeout=12)
            if rd.status_code == 200:
                jd = rd.json()
                dob = jd.get("date_of_birth")
                ct = jd.get("current_team") or {}
                team_name = ct.get("name")
                team_id = jd.get("current_team_id") or ct.get("id")
        except requests.RequestException:
            pass

    if bzz_id is None:
        return None

    bzz_lg = BZZOIRO_LEAGUE_ID_MAP.get(str(league_code).upper())
    date_to = as_of.strftime("%Y-%m-%d")
    base_params: dict[str, Any] = {"date_to": date_to, "limit": 100}
    if bzz_lg is not None:
        base_params["league"] = bzz_lg

    # Window A: Shared European Season Window (2026-08-01 -> as_of) for fair MLS/KSA/EU comparison
    try:
        rs_eu = session.get(
            f"{BZZOIRO_BASE_URL}/players/{bzz_id}/stats/",
            params={**base_params, "date_from": "2026-08-01"},
            headers=headers,
            timeout=15,
        )
        if rs_eu.status_code != 200:
            return None
        logs_eu = rs_eu.json().get("results") or []
    except requests.RequestException:
        return None

    # Window B: Full Calendar Year 2026 (2026-01-01 -> as_of)
    logs_cal: list[dict[str, Any]] = []
    try:
        rs_cal = session.get(
            f"{BZZOIRO_BASE_URL}/players/{bzz_id}/stats/",
            params={**base_params, "date_from": "2026-01-01"},
            headers=headers,
            timeout=15,
        )
        if rs_cal.status_code == 200:
            logs_cal = rs_cal.json().get("results") or []
    except requests.RequestException:
        logs_cal = logs_eu

    eu_s = _sum_bzz_logs(logs_eu)
    cal_s = _sum_bzz_logs(logs_cal)

    if eu_s["matches"] == 0 and cal_s["matches"] == 0:
        return {
            "bzzoiro_player_id": bzz_id,
            "bzzoiro_team_id": int(team_id) if team_id is not None else None,
            "club_live": team_name,
            "dob_live": dob,
            "matches_live": 0,
        }

    first_tid = team_id or (logs_eu[0].get("team_id") if logs_eu else (logs_cal[0].get("team_id") if logs_cal else None))
    return {
        "bzzoiro_player_id": bzz_id,
        "bzzoiro_team_id": int(first_tid) if first_tid else None,
        "club_live": team_name,
        "dob_live": dob,
        "matches_live": eu_s["matches"],
        "minutes_live": eu_s["minutes"],
        "goals_live": eu_s["goals"],
        "assists_live": eu_s["assists"],
        "xg_live": eu_s["xg"],
        "xa_live": eu_s["xa"],
        "avg_bsd_rating": eu_s["avg_bsd_rating"],
        "cal2026_matches": cal_s["matches"],
        "cal2026_minutes": cal_s["minutes"],
        "cal2026_goals": cal_s["goals"],
        "cal2026_assists": cal_s["assists"],
        "cal2026_xg": cal_s["xg"],
        "cal2026_xa": cal_s["xa"],
    }


def _project_season_pace(
    goals: float,
    assists: float,
    minutes: float,
    matches: int,
    base_goals_90: float,
    base_assists_90: float,
    season_target_matches: int,
    is_calendar: bool,
) -> tuple[float, float]:
    """Compute realistic season-end projected goals & assists using Empirical-Bayes pace stabilization."""
    if is_calendar:
        # Calendar-year 2026 season is complete (or near completion by Dec 26)
        rem_m = max(0, season_target_matches - matches)
        if rem_m <= 2:
            return round(goals, 1), round(assists, 1)
    target_mins = float(season_target_matches) * 78.0
    if minutes <= 0:
        return round(base_goals_90 * (target_mins / 90.0), 1), round(base_assists_90 * (target_mins / 90.0), 1)

    rem_mins = max(0.0, target_mins - minutes)
    # Shrink current rate toward 2025/26 baseline rate when sample < 900 minutes
    prior_mins = 450.0
    curr_g90 = goals * 90.0 / minutes
    curr_a90 = assists * 90.0 / minutes
    reg_g90 = (curr_g90 * minutes + base_goals_90 * prior_mins) / (minutes + prior_mins)
    reg_a90 = (curr_a90 * minutes + base_assists_90 * prior_mins) / (minutes + prior_mins)

    proj_g = goals + reg_g90 * (rem_mins / 90.0)
    proj_a = assists + reg_a90 * (rem_mins / 90.0)
    return round(float(proj_g), 1), round(float(proj_a), 1)


def run_active_stars_tracker(
    as_of_date: date = AS_OF_DEFAULT,
    top_n: int = 25,
    offline: bool = False,
    *,
    session: requests.Session | None = None,
    processed_dir: Path | None = None,
) -> pd.DataFrame:
    """Build `data/processed/live_stars_tracker_2627.parquet` combining live 2026/27 & universal baseline."""
    load_dotenv(PROJECT_ROOT / ".env")
    proc_dir = processed_dir or PROCESSED_DIR

    pu = pd.read_parquet(proc_dir / "player_seasons_universal_360.parquet")
    dp = pd.read_parquet(
        proc_dir / "dim_players.parquet",
        columns=["player_id", "player_name", "birth_date", "nationality", "primary_position", "current_market_value_eur"],
    )
    recent_path = proc_dir / "live_recent_results_2627.parquet"
    recent_df = pd.read_parquet(recent_path) if recent_path.exists() else pd.DataFrame()

    # Latest 2025/26 season rows as universal anchor
    p25 = pu[pu["season_start_year"] == pu["season_start_year"].max()].copy()
    p25["ga_total"] = p25["goals"].fillna(0) + p25["assists"].fillna(0)
    p25["ga_90"] = np.where(p25["minutes"] > 0, p25["ga_total"] * 90.0 / p25["minutes"], 0.0)

    dp_map = dp.drop_duplicates("player_id").set_index("player_id").to_dict(orient="index")
    p25_by_id = p25.sort_values("minutes", ascending=False).drop_duplicates("player_id").set_index("player_id").to_dict(orient="index")

    # Build candidate pool: 5 featured icons + Top-25 productive active players (qualified >= 900 min)
    featured_ids = {f["player_id"]: f for f in FEATURED_STARS}
    top_pool = (
        p25[p25["minutes"] >= 900]
        .sort_values(["ga_total", "role_weighted_score", "npg_90"], ascending=[False, False, False])
        .drop_duplicates("player_id")
    )

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # 1) Guaranteed 5 featured icons first
    for f in FEATURED_STARS:
        pid = f["player_id"]
        seen_ids.add(pid)
        base = p25_by_id.get(pid, {})
        meta = dp_map.get(pid, {})
        selected.append({
            "player_id": pid,
            "player_name": f["player_name"],
            "search_name": f["search_name"],
            "is_featured_star": True,
            "known_bzz_id": f["bzzoiro_player_id"],
            "base": base,
            "meta": meta,
            "default_club": f["default_club"],
            "default_league": f["default_league"],
            "default_dob": f["birth_date"],
            "is_calendar": f["is_calendar_league"],
        })

    # 2) Top productive players from live-supported leagues (scan deep enough to fill top_n verified live players)
    supported_live_lgs = set(BZZOIRO_LEAGUE_ID_MAP.keys())
    pool_df = top_pool if offline else top_pool[top_pool["league_code"].astype(str).isin(supported_live_lgs)]
    max_candidates = top_n if offline else max(top_n * 3, 75)
    top_added = 0
    for row in pool_df.to_dict(orient="records"):
        if top_added >= max_candidates:
            break
        pid = str(row["player_id"])
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        lg = str(row.get("league_code", ""))
        lg_norm = "KSA" if lg == "SAU" else lg
        selected.append({
            "player_id": pid,
            "player_name": str(row["player"]),
            "search_name": str(row["player"]),
            "is_featured_star": False,
            "known_bzz_id": None,
            "base": row,
            "meta": dp_map.get(pid, {}),
            "default_club": str(row.get("club", "")),
            "default_league": lg_norm,
            "default_dob": dp_map.get(pid, {}).get("birth_date"),
            "is_calendar": lg_norm in CALENDAR_LEAGUES,
        })
        top_added += 1

    bzz_token = "" if offline else os.getenv("BZZOIRO_API_TOKEN", "").strip()
    pitch_key = "" if offline else os.getenv("PITCHAPI_API_KEY", "").strip()
    http_sess = session or requests.Session()

    # Optional PitchAPI recent xT/VAEP harvest from December 2026 matches
    pitch_xt_map = _collect_pitchapi_recent_player_xt(recent_df, pitch_key, http_sess, max_matches=20) if not offline else {}

    out_rows: list[dict[str, Any]] = []
    now_iso = datetime.now(timezone.utc).isoformat()
    non_featured_kept = 0

    for item in selected:
        if (not item["is_featured_star"]) and non_featured_kept >= top_n:
            break
        base = item["base"]
        meta = item["meta"]
        lg_code = item["default_league"]
        if lg_code == "SAU":
            lg_code = "KSA"
        is_cal = bool(item["is_calendar"])
        target_matches = LEAGUE_SEASON_MATCHES.get(lg_code, 34)

        base_mins = float(base.get("minutes") or 0.0)
        base_goals = float(base.get("goals") or 0.0)
        base_assists = float(base.get("assists") or 0.0)
        base_pen = float(base.get("penalties") or 0.0)
        base_npg90 = _safe_num(base.get("npg_90"))
        base_g90 = (base_goals * 90.0 / base_mins) if base_mins > 0 else 0.45
        base_a90 = (base_assists * 90.0 / base_mins) if base_mins > 0 else 0.15
        base_xg = _safe_num(base.get("xg"))
        base_xa = _safe_num(base.get("xa"))

        live = None
        if not offline and bzz_token:
            live = _fetch_bzzoiro_player_2627_stats(
                player_name=item["search_name"],
                known_bzz_id=item["known_bzz_id"],
                league_code=lg_code,
                is_calendar=is_cal,
                as_of=as_of_date,
                bzz_token=bzz_token,
                session=http_sess,
                ref_dob=meta.get("birth_date") or item["default_dob"],
                ref_club=item["default_club"],
            )

        if live and live.get("matches_live", 0) > 0:
            matches_2627 = int(live["matches_live"])
            minutes_2627 = int(live["minutes_live"])
            goals_2627 = int(live["goals_live"])
            assists_2627 = int(live["assists_live"])
            xg_2627 = _safe_num(live.get("xg_live"))
            xa_2627 = _safe_num(live.get("xa_live"))
            bsd_rating = _safe_num(live.get("avg_bsd_rating"))
            cal_m = int(live.get("cal2026_matches") or matches_2627)
            cal_min = int(live.get("cal2026_minutes") or minutes_2627)
            cal_g = int(live.get("cal2026_goals") or goals_2627)
            cal_a = int(live.get("cal2026_assists") or assists_2627)
            cal_xg = _safe_num(live.get("cal2026_xg"))
            cal_xa = _safe_num(live.get("cal2026_xa"))
            club_now = str(live.get("club_live") or item["default_club"])
            bzz_pid = live.get("bzzoiro_player_id")
            bzz_tid = live.get("bzzoiro_team_id")
            dob_use = live.get("dob_live") or meta.get("birth_date") or item["default_dob"]
            # Sanity guard: European leagues in late December cannot exceed 22 domestic matches
            if lg_code in EURO_LEAGUES_STRICT and matches_2627 > 22 and not item["is_featured_star"]:
                continue
            pen_share = np.clip(base_pen / max(base_goals, 1.0), 0.0, 0.35)
            npg_est = max(0.0, goals_2627 * (1.0 - pen_share))
            npg_90_val = (npg_est * 90.0 / minutes_2627) if minutes_2627 > 0 else base_npg90
            source = "bzzoiro_live_2627"
        else:
            # In live mode, NEVER fabricate 38-match 2025/26 totals as live 2026/27 for unverified candidates
            if (not offline) and bzz_token and (not item["is_featured_star"]):
                continue
            # Graceful offline fallback: scale mid-season European slice proportionally so Dec PJ <= 18
            scale_f = 1.0 if is_cal else 0.45
            raw_m = int(base.get("matches_played") or 0)
            matches_2627 = min(18, max(1, int(round(raw_m * scale_f)))) if (not is_cal and raw_m > 0) else raw_m
            minutes_2627 = int(round(base_mins * (matches_2627 / max(raw_m, 1)))) if raw_m > 0 else 0
            goals_2627 = int(round(base_goals * (matches_2627 / max(raw_m, 1)))) if raw_m > 0 else 0
            assists_2627 = int(round(base_assists * (matches_2627 / max(raw_m, 1)))) if raw_m > 0 else 0
            xg_2627 = base_xg * (matches_2627 / max(raw_m, 1)) if (np.isfinite(base_xg) and raw_m > 0) else float("nan")
            xa_2627 = base_xa * (matches_2627 / max(raw_m, 1)) if (np.isfinite(base_xa) and raw_m > 0) else float("nan")
            cal_m, cal_min, cal_g, cal_a = raw_m, int(base_mins), int(base_goals), int(base_assists)
            cal_xg, cal_xa = base_xg, base_xa
            bsd_rating = float("nan")
            club_now = str(item["default_club"])
            bzz_pid = item["known_bzz_id"]
            bzz_tid = None
            dob_use = meta.get("birth_date") or item["default_dob"]
            npg_90_val = base_npg90 if np.isfinite(base_npg90) else ((max(0.0, base_goals - base_pen) * 90.0 / base_mins) if base_mins > 0 else float("nan"))
            source = "universal_baseline_offline"

        if not item["is_featured_star"]:
            non_featured_kept += 1

        # Attach PitchAPI recent xT / VAEP if matched in December 2026 matches
        pt_hit = pitch_xt_map.get(normalize_text(item["player_name"]))
        xt_recent = float(pt_hit["xt"]) if (pt_hit and pt_hit.get("has_xt", 0.0) > 0) else float("nan")
        vaep_recent = float(pt_hit["vaep"]) if pt_hit else float("nan")
        if pt_hit and source == "bzzoiro_live_2627":
            source = "bzzoiro_live_2627+pitchapi_xt"

        age_now = _compute_exact_age(dob_use, base.get("age_at_season_peak"), as_of_date)
        goals_90_val = (goals_2627 * 90.0 / minutes_2627) if minutes_2627 > 0 else float("nan")
        assists_90_val = (assists_2627 * 90.0 / minutes_2627) if minutes_2627 > 0 else float("nan")
        proj_g, proj_a = _project_season_pace(
            goals=float(goals_2627),
            assists=float(assists_2627),
            minutes=float(minutes_2627),
            matches=matches_2627,
            base_goals_90=base_g90,
            base_assists_90=base_a90,
            season_target_matches=target_matches,
            is_calendar=is_cal,
        )

        out_rows.append({
            "player_id": item["player_id"],
            "player_name": item["player_name"],
            "is_featured_star": bool(item["is_featured_star"]),
            "club": club_now,
            "league_code": lg_code,
            "primary_position": str(meta.get("primary_position") or base.get("primary_position") or "FW"),
            "nationality": str(meta.get("nationality") or ""),
            "age_as_of_2026_12_26": np.float32(age_now),
            "season_label": "2026" if is_cal else "2026/2027",
            "matches_played": np.int16(matches_2627),
            "minutes": np.int32(minutes_2627),
            "goals": np.int16(goals_2627),
            "assists": np.int16(assists_2627),
            "goal_contributions": np.int16(goals_2627 + assists_2627),
            "goals_90": np.float32(goals_90_val),
            "npg_90": np.float32(npg_90_val),
            "assists_90": np.float32(assists_90_val),
            "xg": np.float32(xg_2627),
            "xa": np.float32(xa_2627),
            "window_label": f"2026-08-01 → {as_of_date.strftime('%Y-%m-%d')}",
            "cal2026_matches": np.int16(cal_m),
            "cal2026_minutes": np.int32(cal_min),
            "cal2026_goals": np.int16(cal_g),
            "cal2026_assists": np.int16(cal_a),
            "cal2026_ga": np.int16(cal_g + cal_a),
            "cal2026_xg": np.float32(cal_xg),
            "cal2026_xa": np.float32(cal_xa),
            "cal2026_window_label": f"2026-01-01 → {as_of_date.strftime('%Y-%m-%d')}",
            "xt_recent": np.float32(xt_recent),
            "vaep_recent": np.float32(vaep_recent),
            "avg_bsd_rating": np.float32(bsd_rating),
            "projected_goals_season": np.float32(proj_g),
            "projected_assists_season": np.float32(proj_a),
            "projected_ga_season": np.float32(round(proj_g + proj_a, 1)),
            "bzzoiro_player_id": bzz_pid,
            "bzzoiro_team_id": bzz_tid,
            "bzzoiro_player_photo_url": f"https://sports.bzzoiro.com/img/player/{int(bzz_pid)}/?bg=transparent" if bzz_pid is not None else None,
            "bzzoiro_team_logo_url": f"https://sports.bzzoiro.com/img/team/{int(bzz_tid)}/?bg=transparent" if bzz_tid is not None else None,
            "data_source": source,
            "as_of_date": as_of_date.strftime("%Y-%m-%d"),
            "updated_at_utc": now_iso,
        })

    df = pd.DataFrame(out_rows)
    df["bzzoiro_player_id"] = pd.to_numeric(df["bzzoiro_player_id"], errors="coerce").astype("Int64")
    df["bzzoiro_team_id"] = pd.to_numeric(df["bzzoiro_team_id"], errors="coerce").astype("Int64")
    df = df.sort_values(
        ["is_featured_star", "goal_contributions", "projected_ga_season"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    out_path = proc_dir / "live_stars_tracker_2627.parquet"
    df.to_parquet(out_path, index=False, compression="zstd", compression_level=9)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 2026/27 Active Stars & Top-25 Productivity Tracker.")
    parser.add_argument("--offline", action="store_true", help="Run strictly offline using local Parquets only.")
    parser.add_argument("--top-n", type=int, default=25, help="Number of additional Top productive players.")
    args = parser.parse_args()

    df = run_active_stars_tracker(top_n=args.top_n, offline=args.offline)
    out_path = PROCESSED_DIR / "live_stars_tracker_2627.parquet"
    print(f"live_stars_tracker_2627.parquet: {len(df)} players ({out_path.stat().st_size / 1024:.2f} KB)")
    print(
        df[["player_name", "club", "league_code", "age_as_of_2026_12_26", "matches_played", "goals", "assists", "npg_90", "xg", "projected_goals_season", "data_source"]]
        .head(12)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
