"""Phase 39 Bloque C: National-Team International Tournaments Backfill (`World Cup 2026`, `Copa América 2024`, `WCQ CONMEBOL 2023–2025`).

Budgeted HTTP backfill (strict cap <= 150 HTTP calls total) with resumable checkpoint
(`data/interim/backfill_intl_checkpoint.json`):
  1. PitchAPI (`l_1XLtP0`, season `2026`): all 104 World Cup 2026 finished matches + /advanced
     tactical stats (xT, VAEP, possession, PPDA) on knockout/final slice.
  2. Bzzoiro v2 (`league=67`, 2024-06-01..2024-08-01): all Copa América 2024 matches +
     per-match `/events/{id}/stats/` (yellow_cards, red_cards, fouls, xG, shots, possession).
  3. Bzzoiro v2 (`league=59`, 2023-09-01..2025-10-01): all CONMEBOL World Cup 2026 Qualifiers
     matches + per-match `/events/{id}/stats/` (yellow_cards, red_cards, fouls, xG, shots, possession).

Strict honesty:
  - Missing fields remain strictly NaN (NEVER fabricated as 0).
  - Exact non-null % coverage reported per tournament in `app/assets/v76_international_audit.json`.
  - Equal statistical yardstick for every national team.

Outputs (100% LAZY, < 1 MB):
  - `data/processed/international_tournaments_360.parquet`
  - `app/assets/v76_international_audit.json`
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
APP_ASSETS_DIR = PROJECT_ROOT / "app" / "assets"
CHECKPOINT_PATH = INTERIM_DIR / "backfill_intl_checkpoint.json"
OUT_PARQUET = PROCESSED_DIR / "international_tournaments_360.parquet"
OUT_AUDIT = APP_ASSETS_DIR / "v76_international_audit.json"

BZZOIRO_BASE = "https://sports.bzzoiro.com/api/v2"
PITCH_BASE = "https://api.pitchapi.dev"
MAX_HTTP_CALLS = 150
TIMEOUT_S = 15


class BudgetedSession:
    def __init__(self, max_calls: int = MAX_HTTP_CALLS) -> None:
        self.sess = requests.Session()
        self.calls = 0
        self.max_calls = max_calls

    def get_json(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        params: dict[str, Any] | None = None,
    ) -> tuple[int, Any]:
        if self.calls >= self.max_calls:
            return -1, None
        self.calls += 1
        for attempt in range(3):
            try:
                r = self.sess.get(url, headers=headers or {}, params=params or {}, timeout=TIMEOUT_S)
                if r.status_code == 429:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                if r.status_code == 200:
                    return 200, r.json()
                return r.status_code, None
            except requests.RequestException:
                time.sleep(1.2 * (attempt + 1))
        return 0, None


def _extract_bzz_stat_val(side_dict: dict[str, Any], *keys: str) -> float:
    for k in keys:
        if k in side_dict and side_dict[k] is not None:
            v = side_dict[k]
            if isinstance(v, dict):
                v = v.get("value")
            f = safe_float(v)
            if np.isfinite(f):
                return f
    return float("nan")


def _build_team_summary(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Build impartial per-national-team summary within a single tournament."""
    if df.empty:
        return []
    teams: dict[str, dict[str, Any]] = {}

    def _init_team(nm: str) -> dict[str, Any]:
        return teams.setdefault(
            nm,
            {
                "team": nm,
                "played": 0,
                "wins": 0,
                "draws": 0,
                "losses": 0,
                "gf": 0,
                "ga": 0,
                "yellow_own": [],
                "yellow_opp": [],
                "red_own": [],
                "red_opp": [],
                "fouls_own": [],
                "fouls_opp": [],
                "xg_for": [],
                "xg_against": [],
                "xt_for": [],
                "xt_against": [],
                "poss": [],
                "travel_km": [],
            },
        )

    for r in df.itertuples(index=False):
        h, a = str(r.home_team_name), str(r.away_team_name)
        hg, ag = int(r.home_goals), int(r.away_goals)
        th, ta = _init_team(h), _init_team(a)
        th["played"] += 1
        ta["played"] += 1
        th["gf"] += hg
        th["ga"] += ag
        ta["gf"] += ag
        ta["ga"] += hg
        if hg > ag:
            th["wins"] += 1
            ta["losses"] += 1
        elif hg < ag:
            ta["wins"] += 1
            th["losses"] += 1
        else:
            th["draws"] += 1
            ta["draws"] += 1

        for fld_h, fld_a, k_own, k_opp in (
            ("home_yellow", "away_yellow", "yellow_own", "yellow_opp"),
            ("home_red", "away_red", "red_own", "red_opp"),
            ("home_fouls", "away_fouls", "fouls_own", "fouls_opp"),
            ("home_xg", "away_xg", "xg_for", "xg_against"),
            ("home_xt", "away_xt", "xt_for", "xt_against"),
        ):
            vh, va = getattr(r, fld_h), getattr(r, fld_a)
            if pd.notna(vh) and pd.notna(va):
                th[k_own].append(float(vh))
                th[k_opp].append(float(va))
                ta[k_own].append(float(va))
                ta[k_opp].append(float(vh))

        if pd.notna(r.home_possession) and pd.notna(r.away_possession):
            th["poss"].append(float(r.home_possession))
            ta["poss"].append(float(r.away_possession))
        if pd.notna(r.travel_distance_km):
            ta["travel_km"].append(float(r.travel_distance_km))

    rows = []
    for nm, st_d in teams.items():
        pj = st_d["played"]
        pts = st_d["wins"] * 3 + st_d["draws"]
        y_own_m = float(np.mean(st_d["yellow_own"])) if st_d["yellow_own"] else None
        y_opp_m = float(np.mean(st_d["yellow_opp"])) if st_d["yellow_opp"] else None
        f_own_m = float(np.mean(st_d["fouls_own"])) if st_d["fouls_own"] else None
        f_opp_m = float(np.mean(st_d["fouls_opp"])) if st_d["fouls_opp"] else None
        xg_f = float(np.sum(st_d["xg_for"])) if st_d["xg_for"] else None
        xg_a = float(np.sum(st_d["xg_against"])) if st_d["xg_against"] else None
        xt_f = float(np.mean(st_d["xt_for"])) if st_d["xt_for"] else None
        poss_m = float(np.mean(st_d["poss"])) if st_d["poss"] else None
        trav_tot = float(np.sum(st_d["travel_km"])) if st_d["travel_km"] else None
        trav_avg = float(np.mean(st_d["travel_km"])) if st_d["travel_km"] else None
        rows.append(
            {
                "team": nm,
                "played": pj,
                "wins": st_d["wins"],
                "draws": st_d["draws"],
                "losses": st_d["losses"],
                "pts": pts,
                "gf": st_d["gf"],
                "ga": st_d["ga"],
                "gd": st_d["gf"] - st_d["ga"],
                "yellow_own_pg": round(y_own_m, 2) if y_own_m is not None else None,
                "yellow_opp_pg": round(y_opp_m, 2) if y_opp_m is not None else None,
                "yellow_diff_pg": round(y_opp_m - y_own_m, 2) if (y_own_m is not None and y_opp_m is not None) else None,
                "red_own_total": int(sum(st_d["red_own"])) if st_d["red_own"] else None,
                "red_opp_total": int(sum(st_d["red_opp"])) if st_d["red_opp"] else None,
                "fouls_own_pg": round(f_own_m, 2) if f_own_m is not None else None,
                "fouls_opp_pg": round(f_opp_m, 2) if f_opp_m is not None else None,
                "xg_for": round(xg_f, 2) if xg_f is not None else None,
                "xg_against": round(xg_a, 2) if xg_a is not None else None,
                "xg_diff": round(xg_f - xg_a, 2) if (xg_f is not None and xg_a is not None) else None,
                "xt_for_pg": round(xt_f, 3) if xt_f is not None else None,
                "possession_avg": round(poss_m, 1) if poss_m is not None else None,
                "travel_total_km": round(trav_tot, 1) if trav_tot is not None else None,
                "travel_avg_km": round(trav_avg, 1) if trav_avg is not None else None,
            }
        )
    rows.sort(key=lambda x: (-x["pts"], -x["gd"], -x["gf"], x["team"]))
    return rows


def run_backfill_international(use_checkpoint: bool = True) -> dict[str, Any]:
    load_dotenv(PROJECT_ROOT / ".env")
    bzz_tok = os.getenv("BZZOIRO_API_TOKEN", "").strip()
    pit_key = os.getenv("PITCHAPI_API_KEY", "").strip()
    bzz_h = {"Authorization": f"Token {bzz_tok}"} if bzz_tok else {}
    pit_h = {"X-API-KEY": pit_key} if pit_key else {}

    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    APP_ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    ckpt: dict[str, Any] = {}
    if use_checkpoint and CHECKPOINT_PATH.exists():
        try:
            ckpt = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
        except Exception:
            ckpt = {}

    cli = BudgetedSession(max_calls=MAX_HTTP_CALLS)

    # 1. PitchAPI World Cup 2026 (104 matches + 20 /advanced calls for knockout/final matches)
    if "wc2026_matches" not in ckpt:
        st, js = cli.get_json(f"{PITCH_BASE}/v1/leagues/l_1XLtP0/matches", headers=pit_h, params={"season": "2026"})
        wc_ms = (js.get("data") or {}).get("matches") or [] if st == 200 and isinstance(js, dict) else []
        ckpt["wc2026_matches"] = wc_ms
        CHECKPOINT_PATH.write_text(json.dumps(ckpt, ensure_ascii=False), encoding="utf-8")
    else:
        wc_ms = ckpt["wc2026_matches"]

    wc_adv_map: dict[str, Any] = ckpt.setdefault("wc2026_advanced", {})
    # Fetch /advanced for latest 20 WC 2026 matches (Round of 16 -> Final) within budget
    wc_sorted = sorted(wc_ms, key=lambda m: str(m.get("date") or ""), reverse=True)
    for m in wc_sorted[:20]:
        mid = str(m.get("id") or "")
        if not mid or mid in wc_adv_map:
            continue
        st, js = cli.get_json(f"{PITCH_BASE}/v1/matches/{mid}/advanced", headers=pit_h)
        if st == 200 and isinstance(js, dict):
            wc_adv_map[mid] = js.get("data") or {}
        elif st == -1:
            break
        time.sleep(0.08)
    CHECKPOINT_PATH.write_text(json.dumps(ckpt, ensure_ascii=False), encoding="utf-8")

    # 2. Bzzoiro Copa America 2024 (league=67, 2024-06-01..2024-08-01)
    if "copa2024_events" not in ckpt:
        st, js = cli.get_json(
            f"{BZZOIRO_BASE}/events/",
            headers=bzz_h,
            params={"league": 67, "status": "finished", "date_from": "2024-06-01", "date_to": "2024-08-01", "limit": 100},
        )
        ckpt["copa2024_events"] = (js.get("results") or []) if st == 200 and isinstance(js, dict) else []
        CHECKPOINT_PATH.write_text(json.dumps(ckpt, ensure_ascii=False), encoding="utf-8")
    copa_evs = ckpt["copa2024_events"]

    # 3. Bzzoiro WCQ CONMEBOL 2023-2025 (league=59, 2023-09-01..2025-10-01)
    if "wcq_conmebol_events" not in ckpt:
        wcq_all: list[dict[str, Any]] = []
        nxt: str | None = f"{BZZOIRO_BASE}/events/"
        prm: dict[str, Any] | None = {
            "league": 59,
            "status": "finished",
            "date_from": "2023-09-01",
            "date_to": "2025-10-01",
            "limit": 100,
        }
        for _ in range(3):
            if not nxt:
                break
            st, js = cli.get_json(nxt, headers=bzz_h, params=prm)
            prm = None
            if st != 200 or not isinstance(js, dict):
                break
            wcq_all.extend(js.get("results") or [])
            nxt = js.get("next")
        ckpt["wcq_conmebol_events"] = wcq_all
        CHECKPOINT_PATH.write_text(json.dumps(ckpt, ensure_ascii=False), encoding="utf-8")
    wcq_evs = ckpt["wcq_conmebol_events"]

    # 4. Per-match Bzzoiro /events/{id}/stats/ for Copa America 2024 (all 32) + WCQ CONMEBOL (up to budget <= 150)
    bzz_stats_map: dict[str, Any] = ckpt.setdefault("bzz_stats", {})
    for ev in list(copa_evs) + list(wcq_evs):
        eid = str(ev.get("id") or "")
        if not eid or eid in bzz_stats_map:
            continue
        if cli.calls >= MAX_HTTP_CALLS:
            break
        st, js = cli.get_json(f"{BZZOIRO_BASE}/events/{eid}/stats/", headers=bzz_h)
        if st == 200 and isinstance(js, dict):
            bzz_stats_map[eid] = js.get("stats") or {}
        elif st == 404:
            bzz_stats_map[eid] = {}
        elif st == -1:
            break
        time.sleep(0.06)
    CHECKPOINT_PATH.write_text(json.dumps(ckpt, ensure_ascii=False), encoding="utf-8")

    # Assemble unified international_tournaments_360 table
    rows: list[dict[str, Any]] = []

    # A) World Cup 2026 (PitchAPI)
    for m in wc_ms:
        if str(m.get("status") or "").lower() not in {"finished", "ft", "completed"}:
            continue
        dt_str = str(m.get("date") or m.get("time_utc") or "")[:10]
        hg = safe_float(m.get("score_home"))
        ag = safe_float(m.get("score_away"))
        if not (len(dt_str) == 10 and np.isfinite(hg) and np.isfinite(ag)):
            continue
        h_obj = m.get("home_team") or {}
        a_obj = m.get("away_team") or {}
        h_nm = str(h_obj.get("name") or "").strip()
        a_nm = str(a_obj.get("name") or "").strip()
        if not h_nm or not a_nm:
            continue
        mid = str(m.get("id") or "")
        adv = wc_adv_map.get(mid) or {}
        t_list = adv.get("teams") or []
        h_xt = a_xt = h_poss = a_poss = h_ppda = a_ppda = float("nan")
        for t_entry in t_list:
            tn = str((t_entry.get("team") or {}).get("name") or "").strip()
            pv = t_entry.get("possession_value") or {}
            terr = t_entry.get("territory") or {}
            defn = t_entry.get("defending") or {}
            if tn.lower() == h_nm.lower():
                h_xt = safe_float(pv.get("xt_total"))
                h_poss = safe_float(terr.get("possession_pct"))
                h_ppda = safe_float(defn.get("ppda"))
            elif tn.lower() == a_nm.lower():
                a_xt = safe_float(pv.get("xt_total"))
                a_poss = safe_float(terr.get("possession_pct"))
                a_ppda = safe_float(defn.get("ppda"))

        rows.append(
            {
                "tournament_code": "WC",
                "tournament_name": "Copa del Mundo FIFA 2026",
                "source_provider": "pitchapi",
                "event_id": mid,
                "match_date": dt_str,
                "season_label": "2026",
                "stage_name": "Knockout" if dt_str >= "2026-06-28" else "Group Stage",
                "home_team_name": h_nm,
                "away_team_name": a_nm,
                "home_goals": np.int16(int(round(hg))),
                "away_goals": np.int16(int(round(ag))),
                "ftr": "H" if hg > ag else ("A" if hg < ag else "D"),
                "hthg": np.float32(float("nan")),
                "htag": np.float32(float("nan")),
                "home_yellow": np.float32(float("nan")),
                "away_yellow": np.float32(float("nan")),
                "home_red": np.float32(float("nan")),
                "away_red": np.float32(float("nan")),
                "home_fouls": np.float32(float("nan")),
                "away_fouls": np.float32(float("nan")),
                "home_xg": np.float32(float("nan")),
                "away_xg": np.float32(float("nan")),
                "home_shots": np.float32(float("nan")),
                "away_shots": np.float32(float("nan")),
                "home_possession": np.float32(h_poss),
                "away_possession": np.float32(a_poss),
                "home_xt": np.float32(h_xt),
                "away_xt": np.float32(a_xt),
                "home_ppda": np.float32(h_ppda),
                "away_ppda": np.float32(a_ppda),
                "travel_distance_km": np.float32(float("nan")),
                "penalty_shootout": None,
                "venue_id": None,
            }
        )

    # B) Copa America 2024 & WCQ CONMEBOL (Bzzoiro v2)
    for t_code, t_name, ssn_lbl, ev_list in (
        ("COPA", "Copa América 2024", "2024", copa_evs),
        ("WCQ_CONMEBOL", "Eliminatorias CONMEBOL (2023–2025)", "2023-2025", wcq_evs),
    ):
        for ev in ev_list:
            dt_str = str(ev.get("event_date") or "")[:10]
            hg = safe_float(ev.get("home_score"))
            ag = safe_float(ev.get("away_score"))
            # Use extra_time_score when available (e.g., Argentina 1-0 Colombia Final)
            et = ev.get("extra_time_score")
            if isinstance(et, dict) and et.get("home") is not None and et.get("away") is not None:
                hg_et = safe_float(et.get("home"))
                ag_et = safe_float(et.get("away"))
                if np.isfinite(hg_et) and np.isfinite(ag_et):
                    hg, ag = hg_et, ag_et
            if not (len(dt_str) == 10 and np.isfinite(hg) and np.isfinite(ag)):
                continue
            h_nm = str(ev.get("home_team") or "").strip()
            a_nm = str(ev.get("away_team") or "").strip()
            if not h_nm or not a_nm:
                continue
            eid = str(ev.get("id") or "")
            rich = parse_bzzoiro_rich_metadata(ev)
            st_obj = bzz_stats_map.get(eid) or {}
            sh = st_obj.get("home") or {}
            sa = st_obj.get("away") or {}

            rows.append(
                {
                    "tournament_code": t_code,
                    "tournament_name": t_name,
                    "source_provider": "bzzoiro_v2",
                    "event_id": eid,
                    "match_date": dt_str,
                    "season_label": ssn_lbl,
                    "stage_name": str(ev.get("round_name") or ev.get("stage_name") or ev.get("stage") or "Regular"),
                    "home_team_name": h_nm,
                    "away_team_name": a_nm,
                    "home_goals": np.int16(int(round(hg))),
                    "away_goals": np.int16(int(round(ag))),
                    "ftr": "H" if hg > ag else ("A" if hg < ag else "D"),
                    "hthg": np.float32(rich["home_score_ht"]),
                    "htag": np.float32(rich["away_score_ht"]),
                    "home_yellow": np.float32(_extract_bzz_stat_val(sh, "yellow_cards")),
                    "away_yellow": np.float32(_extract_bzz_stat_val(sa, "yellow_cards")),
                    "home_red": np.float32(_extract_bzz_stat_val(sh, "red_cards")),
                    "away_red": np.float32(_extract_bzz_stat_val(sa, "red_cards")),
                    "home_fouls": np.float32(_extract_bzz_stat_val(sh, "fouls")),
                    "away_fouls": np.float32(_extract_bzz_stat_val(sa, "fouls")),
                    "home_xg": np.float32(_extract_bzz_stat_val(sh, "expected_goals", "xg")),
                    "away_xg": np.float32(_extract_bzz_stat_val(sa, "expected_goals", "xg")),
                    "home_shots": np.float32(_extract_bzz_stat_val(sh, "total_shots")),
                    "away_shots": np.float32(_extract_bzz_stat_val(sa, "total_shots")),
                    "home_possession": np.float32(_extract_bzz_stat_val(sh, "ball_possession")),
                    "away_possession": np.float32(_extract_bzz_stat_val(sa, "ball_possession")),
                    "home_xt": np.float32(float("nan")),
                    "away_xt": np.float32(float("nan")),
                    "home_ppda": np.float32(float("nan")),
                    "away_ppda": np.float32(float("nan")),
                    "travel_distance_km": np.float32(rich["travel_distance_km"]),
                    "penalty_shootout": rich["penalty_shootout"],
                    "venue_id": str(ev.get("venue_id")) if ev.get("venue_id") is not None else None,
                }
            )

    df = (
        pd.DataFrame(rows)
        .drop_duplicates(subset=["tournament_code", "event_id"])
        .sort_values(["tournament_code", "match_date", "event_id"])
        .reset_index(drop=True)
    )
    size_mb, _ = save_optimized_parquet(df, OUT_PARQUET, quantize_floats=False)

    # Audit JSON (< 40 KB) with exact coverage % & impartial per-team summaries
    tournaments_audit: dict[str, Any] = {}
    for t_code, grp in df.groupby("tournament_code", observed=True):
        tc = str(t_code)
        n_m = int(len(grp))
        cov = {
            "ht_pct": round(float(grp[["hthg", "htag"]].notna().all(axis=1).mean() * 100.0), 2),
            "cards_pct": round(float(grp[["home_yellow", "away_yellow"]].notna().all(axis=1).mean() * 100.0), 2),
            "fouls_pct": round(float(grp[["home_fouls", "away_fouls"]].notna().all(axis=1).mean() * 100.0), 2),
            "penalties_shootout_pct": round(float(grp["penalty_shootout"].notna().mean() * 100.0), 2),
            "travel_km_pct": round(float(grp["travel_distance_km"].notna().mean() * 100.0), 2),
            "xg_pct": round(float(grp[["home_xg", "away_xg"]].notna().all(axis=1).mean() * 100.0), 2),
            "xt_pct": round(float(grp[["home_xt", "away_xt"]].notna().all(axis=1).mean() * 100.0), 2),
            "possession_pct": round(float(grp[["home_possession", "away_possession"]].notna().all(axis=1).mean() * 100.0), 2),
        }
        tournaments_audit[tc] = {
            "tournament_name": str(grp["tournament_name"].iloc[0]),
            "source_provider": str(grp["source_provider"].iloc[0]),
            "matches": n_m,
            "date_range": [str(grp["match_date"].min()), str(grp["match_date"].max())],
            "coverage_pct": cov,
            "team_summary": _build_team_summary(grp),
        }

    audit_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "http_calls_used": cli.calls,
        "http_calls_budget": MAX_HTTP_CALLS,
        "total_matches": int(len(df)),
        "size_kb": round(size_mb * 1024.0, 2),
        "absent_sources_note": {
            "world_cup_2022": "AUSENTE (PitchAPI HTTP 403 en plan gratuito; ESPN rango multi-día HTTP 400)",
            "euro_2024": "AUSENTE (fuera del catálogo gratuito actual de PitchAPI/Bzzoiro)",
            "copa_america_2021": "AUSENTE en corte actual (disponible 2024)",
        },
        "tournaments": tournaments_audit,
    }
    OUT_AUDIT.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit_payload


if __name__ == "__main__":
    rep = run_backfill_international()
    print(f"International backfill complete: {rep['total_matches']} matches, {rep['http_calls_used']}/{rep['http_calls_budget']} HTTP calls, {rep['size_kb']} KB")
    for k, v in rep["tournaments"].items():
        print(f"  {k}: n={v['matches']} ({v['date_range']}) | cov={v['coverage_pct']}")
