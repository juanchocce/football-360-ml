"""Phase 39 Bloque A: Historical Backfill for Saudi Pro League (KSA 2021–2026) & Cristiano Ronaldo Al-Nassr (Real xG).

Fetches via Bzzoiro v2 with local resumable checkpoint (`data/interim/backfill_ksa_checkpoint.json`)
and polite rate-limiting/backoff:
  - Saudi Pro League (`league=17`) finished matches from 2021-07-01 to 2026-12-27 (~1,663 matches)
  - Cristiano Ronaldo (`player_id=7880`) Al-Nassr match-by-match stats in KSA (`league=17`) with real xG/xA/shots/key_passes

Outputs (strictly LAZY, < 1 MB each, NOT added to EAGER_FILES_V7):
  - `data/processed/ksa_pro_league_matches.parquet`
  - `data/processed/cr7_al_nassr_logs_360.parquet`
  - `data/interim/backfill_ksa_audit.json`
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from src.analytics.optimize_parquet_budget import save_optimized_parquet
from src.ingestion.sync_daily_live import parse_bzzoiro_rich_metadata, safe_float

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
CHECKPOINT_PATH = INTERIM_DIR / "backfill_ksa_checkpoint.json"
KSA_MATCHES_PATH = PROCESSED_DIR / "ksa_pro_league_matches.parquet"
CR7_LOGS_PATH = PROCESSED_DIR / "cr7_al_nassr_logs_360.parquet"
AUDIT_PATH = INTERIM_DIR / "backfill_ksa_audit.json"

BZZOIRO_BASE = "https://sports.bzzoiro.com/api/v2"
KSA_LEAGUE_ID = 17
CR7_BZZ_ID = 7880
TIMEOUT_S = 15


def _season_start_from_date(dt_str: str) -> int:
    yr = int(dt_str[:4])
    mo = int(dt_str[5:7])
    return yr if mo >= 7 else yr - 1


def _paginated_get(
    sess: requests.Session,
    headers: dict[str, str],
    url: str,
    params: dict[str, Any],
    max_pages: int = 25,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    cur_url: str | None = url
    cur_params: dict[str, Any] | None = params
    for _ in range(max_pages):
        if not cur_url:
            break
        resp = None
        for attempt in range(3):
            try:
                resp = sess.get(cur_url, headers=headers, params=cur_params, timeout=TIMEOUT_S)
                if resp.status_code == 429:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                break
            except requests.RequestException:
                time.sleep(1.5 * (attempt + 1))
        cur_params = None
        if resp is None or resp.status_code != 200:
            break
        j = resp.json()
        chunk = j.get("results") if isinstance(j, dict) else (j if isinstance(j, list) else [])
        if not chunk:
            break
        rows.extend(chunk)
        cur_url = j.get("next") if isinstance(j, dict) else None
        time.sleep(0.12)
    return rows


def run_backfill_ksa_and_cr7(use_checkpoint: bool = True) -> dict[str, Any]:
    load_dotenv(PROJECT_ROOT / ".env")
    token = os.getenv("BZZOIRO_API_TOKEN", "").strip()
    if not token and not (use_checkpoint and CHECKPOINT_PATH.exists()):
        raise RuntimeError("BZZOIRO_API_TOKEN not configured and no checkpoint available.")

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    ckpt: dict[str, Any] = {}
    if use_checkpoint and CHECKPOINT_PATH.exists():
        try:
            ckpt = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
        except Exception:
            ckpt = {}

    sess = requests.Session()
    headers = {"Authorization": f"Token {token}"} if token else {}

    # 1. Saudi Pro League matches 2021-07-01 .. 2026-12-27
    if "ksa_events" not in ckpt or len(ckpt.get("ksa_events") or []) < 1000:
        events = _paginated_get(
            sess,
            headers,
            f"{BZZOIRO_BASE}/events/",
            {
                "league": KSA_LEAGUE_ID,
                "status": "finished",
                "date_from": "2021-07-01",
                "date_to": "2026-12-27",
                "limit": 200,
            },
            max_pages=20,
        )
        ckpt["ksa_events"] = events
        CHECKPOINT_PATH.write_text(json.dumps(ckpt, ensure_ascii=False), encoding="utf-8")
    else:
        events = ckpt["ksa_events"]

    # 2. CR7 Al-Nassr match logs in KSA (league=17)
    if "cr7_logs" not in ckpt or len(ckpt.get("cr7_logs") or []) < 100:
        cr7_logs = _paginated_get(
            sess,
            headers,
            f"{BZZOIRO_BASE}/players/{CR7_BZZ_ID}/stats/",
            {
                "league": KSA_LEAGUE_ID,
                "date_from": "2022-12-01",
                "date_to": "2026-12-27",
                "limit": 100,
            },
            max_pages=5,
        )
        ckpt["cr7_logs"] = cr7_logs
        CHECKPOINT_PATH.write_text(json.dumps(ckpt, ensure_ascii=False), encoding="utf-8")
    else:
        cr7_logs = ckpt["cr7_logs"]

    # Build KSA matches table
    event_lookup: dict[int, dict[str, Any]] = {}
    m_rows: list[dict[str, Any]] = []
    for ev in events:
        dt_str = str(ev.get("event_date") or "")[:10]
        if len(dt_str) != 10:
            continue
        hg = safe_float(ev.get("home_score"))
        ag = safe_float(ev.get("away_score"))
        if not (np.isfinite(hg) and np.isfinite(ag)):
            continue
        h_name = str(ev.get("home_team") or "").strip()
        a_name = str(ev.get("away_team") or "").strip()
        if not h_name or not a_name:
            continue
        ev_id = int(ev["id"])
        ssn_yr = _season_start_from_date(dt_str)
        ssn_lbl = f"{ssn_yr}/{ssn_yr + 1}"
        rich = parse_bzzoiro_rich_metadata(ev)
        ftr = "H" if hg > ag else ("A" if hg < ag else "D")

        rec = {
            "bzzoiro_event_id": ev_id,
            "match_date": dt_str,
            "league_code": "KSA",
            "season_start_year": np.int16(ssn_yr),
            "season_label": ssn_lbl,
            "home_team_id": f"KSA_{ev.get('home_team_id')}",
            "away_team_id": f"KSA_{ev.get('away_team_id')}",
            "home_team_name": h_name,
            "away_team_name": a_name,
            "home_goals": np.int16(int(round(hg))),
            "away_goals": np.int16(int(round(ag))),
            "ftr": ftr,
            "hthg": np.float32(rich["home_score_ht"]),
            "htag": np.float32(rich["away_score_ht"]),
            "home_score_2t": np.float32(rich["home_score_2t"]),
            "away_score_2t": np.float32(rich["away_score_2t"]),
            "venue_id": str(ev.get("venue_id")) if ev.get("venue_id") is not None else None,
            "travel_distance_km": np.float32(rich["travel_distance_km"]),
            "is_local_derby": rich["is_local_derby"],
            "coach_home": rich["home_coach"],
            "coach_away": rich["away_coach"],
        }
        m_rows.append(rec)
        event_lookup[ev_id] = {
            "match_date": dt_str,
            "season_start_year": ssn_yr,
            "season_label": ssn_lbl,
            "home_team_id": ev.get("home_team_id"),
            "away_team_id": ev.get("away_team_id"),
            "home_team_name": h_name,
            "away_team_name": a_name,
            "home_goals": int(round(hg)),
            "away_goals": int(round(ag)),
        }

    ksa_df = (
        pd.DataFrame(m_rows)
        .drop_duplicates(subset=["bzzoiro_event_id"])
        .sort_values(["match_date", "bzzoiro_event_id"])
        .reset_index(drop=True)
    )
    ksa_size_mb, _ = save_optimized_parquet(ksa_df, KSA_MATCHES_PATH, quantize_floats=False)

    # Build CR7 Al-Nassr match-level + season-summary Parquet
    seen_ev: set[int] = set()
    c_rows: list[dict[str, Any]] = []
    for x in cr7_logs:
        ev_id = int(x.get("event_id") or 0)
        if ev_id in seen_ev:
            continue
        seen_ev.add(ev_id)
        ev_meta = event_lookup.get(ev_id, {})
        dt_str = ev_meta.get("match_date")
        ssn_yr = ev_meta.get("season_start_year")
        ssn_lbl = ev_meta.get("season_label")
        if ssn_yr is None:
            # Fallback if an event wasn't in the finished events list
            continue
        team_id = x.get("team_id")
        is_home = (team_id is not None and ev_meta.get("home_team_id") == team_id) or (
            "nassr" in str(ev_meta.get("home_team_name", "")).lower()
        )
        opponent = ev_meta.get("away_team_name") if is_home else ev_meta.get("home_team_name")
        score_str = f"{ev_meta.get('home_goals', 0)}-{ev_meta.get('away_goals', 0)}"

        mins = int(x.get("minutes_played") or 0)
        g = int(x.get("goals") or 0)
        a = int(x.get("goal_assist") or 0)
        xg = safe_float(x.get("expected_goals"))
        xa = safe_float(x.get("expected_assists"))
        shots = int(x.get("total_shots") or 0)
        sot = int(x.get("shots_on_target") or 0)
        kp = int(x.get("key_pass") or 0)
        rat = safe_float(x.get("bsd_rating") or x.get("rating"))

        c_rows.append(
            {
                "record_type": "match_log",
                "player_id": "US_2371",
                "player_name": "Cristiano Ronaldo",
                "club": "Al-Nassr",
                "league_code": "KSA",
                "bzzoiro_event_id": ev_id,
                "match_date": dt_str,
                "season_start_year": np.int16(ssn_yr),
                "season_label": str(ssn_lbl),
                "venue": "H" if is_home else "A",
                "opponent": str(opponent or ""),
                "score": score_str,
                "matches_played": np.int16(1),
                "minutes": np.int32(mins),
                "goals": np.int16(g),
                "assists": np.int16(a),
                "xg": np.float32(xg),
                "xa": np.float32(xa),
                "shots": np.int16(shots),
                "shots_on_target": np.int16(sot),
                "key_passes": np.int16(kp),
                "rating": np.float32(rat),
                "goals_90": np.float32(g * 90.0 / mins if mins > 0 else float("nan")),
                "xg_90": np.float32(xg * 90.0 / mins if (mins > 0 and np.isfinite(xg)) else float("nan")),
            }
        )

    cr7_match_df = pd.DataFrame(c_rows).sort_values(["match_date", "bzzoiro_event_id"]).reset_index(drop=True)

    # Append pre-aggregated season_summary rows (2022/23..2026/27) for fast UI consumption
    sum_rows: list[dict[str, Any]] = []
    if not cr7_match_df.empty:
        for (ssn_yr, ssn_lbl), grp in cr7_match_df.groupby(["season_start_year", "season_label"], sort=True):
            pj = int(len(grp))
            mins_t = int(grp["minutes"].sum())
            g_t = int(grp["goals"].sum())
            a_t = int(grp["assists"].sum())
            xg_t = float(grp["xg"].dropna().sum()) if grp["xg"].notna().any() else float("nan")
            xa_t = float(grp["xa"].dropna().sum()) if grp["xa"].notna().any() else float("nan")
            sum_rows.append(
                {
                    "record_type": "season_summary",
                    "player_id": "US_2371",
                    "player_name": "Cristiano Ronaldo",
                    "club": "Al-Nassr",
                    "league_code": "KSA",
                    "bzzoiro_event_id": 0,
                    "match_date": str(grp["match_date"].max()),
                    "season_start_year": np.int16(ssn_yr),
                    "season_label": str(ssn_lbl),
                    "venue": "ALL",
                    "opponent": "ALL",
                    "score": "",
                    "matches_played": np.int16(pj),
                    "minutes": np.int32(mins_t),
                    "goals": np.int16(g_t),
                    "assists": np.int16(a_t),
                    "xg": np.float32(xg_t),
                    "xa": np.float32(xa_t),
                    "shots": np.int16(int(grp["shots"].sum())),
                    "shots_on_target": np.int16(int(grp["shots_on_target"].sum())),
                    "key_passes": np.int16(int(grp["key_passes"].sum())),
                    "rating": np.float32(float(grp["rating"].dropna().mean()) if grp["rating"].notna().any() else float("nan")),
                    "goals_90": np.float32(g_t * 90.0 / mins_t if mins_t > 0 else float("nan")),
                    "xg_90": np.float32(xg_t * 90.0 / mins_t if (mins_t > 0 and np.isfinite(xg_t)) else float("nan")),
                }
            )

    cr7_full = pd.concat([cr7_match_df, pd.DataFrame(sum_rows)], ignore_index=True)
    cr7_size_mb, _ = save_optimized_parquet(cr7_full, CR7_LOGS_PATH, quantize_floats=False)

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "ksa_matches": {
            "rows": int(len(ksa_df)),
            "seasons": sorted(ksa_df["season_label"].astype(str).unique().tolist()) if not ksa_df.empty else [],
            "date_range": [str(ksa_df["match_date"].min()), str(ksa_df["match_date"].max())] if not ksa_df.empty else [],
            "ht_coverage_pct": round(float(ksa_df[["hthg", "htag"]].notna().all(axis=1).mean() * 100.0), 2) if not ksa_df.empty else 0.0,
            "travel_coverage_pct": round(float(ksa_df["travel_distance_km"].notna().mean() * 100.0), 2) if not ksa_df.empty else 0.0,
            "coach_coverage_pct": round(float(ksa_df[["coach_home", "coach_away"]].notna().all(axis=1).mean() * 100.0), 2) if not ksa_df.empty else 0.0,
            "size_kb": round(ksa_size_mb * 1024.0, 2),
        },
        "cr7_al_nassr": {
            "match_logs": int(len(cr7_match_df)),
            "seasons": [r["season_label"] for r in sum_rows],
            "total_minutes": int(cr7_match_df["minutes"].sum()) if not cr7_match_df.empty else 0,
            "total_goals": int(cr7_match_df["goals"].sum()) if not cr7_match_df.empty else 0,
            "total_assists": int(cr7_match_df["assists"].sum()) if not cr7_match_df.empty else 0,
            "total_xg": round(float(cr7_match_df["xg"].dropna().sum()), 2) if not cr7_match_df.empty else 0.0,
            "xg_non_null_pct": round(float(cr7_match_df["xg"].notna().mean() * 100.0), 2) if not cr7_match_df.empty else 0.0,
            "size_kb": round(cr7_size_mb * 1024.0, 2),
            "by_season": [
                {
                    "season": r["season_label"],
                    "pj": int(r["matches_played"]),
                    "min": int(r["minutes"]),
                    "g": int(r["goals"]),
                    "a": int(r["assists"]),
                    "xg": round(float(r["xg"]), 2) if np.isfinite(r["xg"]) else None,
                    "g_90": round(float(r["goals_90"]), 2) if np.isfinite(r["goals_90"]) else None,
                    "xg_90": round(float(r["xg_90"]), 2) if np.isfinite(r["xg_90"]) else None,
                }
                for r in sum_rows
            ],
        },
    }
    AUDIT_PATH.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


if __name__ == "__main__":
    res = run_backfill_ksa_and_cr7()
    print(json.dumps(res, indent=2, ensure_ascii=False))
