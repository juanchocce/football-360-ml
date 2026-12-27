"""Isolated ETL for Liga 1 Peru (`PER`, 2026 season) with Altitude & Cold-Start Baseline.

Fetches strictly from live APIs (`Bzzoiro v2` league=113 + `ESPN Hidden API` per.1 standings)
without altering `matches_canonical.parquet` or contaminating Top-5 EU training sets.

Outputs (lightweight, < 1 MB total, NOT added to EAGER_FILES_V7):
  - `data/processed/peru_liga1_matches.parquet`
  - `data/processed/peru_liga1_standings.parquet`
  - `data/interim/peru_liga1_audit.json`
"""

from __future__ import annotations

import json
import os
import sys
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

from src.features.elo_engine import davidson_3way_probs, goal_margin_multiplier
from src.features.season_calendar import (
    compute_altitude_delta,
    compute_season_progress,
    load_peru_altitudes,
    resolve_peru_club_altitude,
)
from src.ingestion.entity_resolution import normalize_text
from src.ingestion.sync_daily_live import parse_bzzoiro_rich_metadata, safe_float
from src.models.poisson_baseline import dixon_coles_matrix_probs
from src.models.prob_metrics import multiclass_brier_score, multiclass_log_loss, ranked_probability_score


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PERU_MATCHES_PATH = PROCESSED_DIR / "peru_liga1_matches.parquet"
PERU_STANDINGS_PATH = PROCESSED_DIR / "peru_liga1_standings.parquet"
PERU_AUDIT_PATH = INTERIM_DIR / "peru_liga1_audit.json"

TIMEOUT_S = 10


def _classify_peru_stage(stage: str, round_name: str, match_date: str) -> str:
    st_l = f"{stage} {round_name}".lower()
    if any(k in st_l for k in ("final", "semi", "playoff")):
        return "Playoffs"
    # Liga 1 Peru 2026: Apertura runs Jan-Jun, Clausura runs Jul-Nov
    try:
        month = int(str(match_date)[5:7])
    except (ValueError, IndexError):
        return "Regular"
    return "Apertura" if month <= 6 else "Clausura"


def _canonicalize_peru_club(raw_name: str, cat: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Map any 2025 PitchAPI or 2026 Bzzoiro Peruvian club name to its canonical key in config/peru_stadium_altitudes.json."""
    info = resolve_peru_club_altitude(raw_name, cat)
    norm_in = normalize_text(raw_name)
    for canon_name, meta in (cat.get("clubs") or {}).items():
        cands = [canon_name] + list(meta.get("aliases") or [])
        if any(normalize_text(c) == norm_in for c in cands):
            return canon_name, info
    for canon_name, meta in (cat.get("clubs") or {}).items():
        cands = [canon_name] + list(meta.get("aliases") or [])
        if any(normalize_text(c) in norm_in or norm_in in normalize_text(c) for c in cands if len(normalize_text(c)) >= 4):
            return canon_name, info
    return raw_name.strip(), info


def _fetch_pitchapi_peru_2025(pitch_key: str, sess: requests.Session) -> list[dict[str, Any]]:
    if not pitch_key:
        return []
    try:
        r = sess.get(
            "https://api.pitchapi.dev/v1/leagues/l_3uNwVX/matches",
            headers={"X-API-KEY": pitch_key},
            params={"season": "2025"},
            timeout=15,
        )
        if r.status_code != 200:
            return []
        return (r.json().get("data") or {}).get("matches") or []
    except requests.RequestException:
        return []


def _fetch_bzzoiro_peru_events(token: str, sess: requests.Session) -> list[dict[str, Any]]:
    headers = {"Authorization": f"Token {token}"}
    events: list[dict[str, Any]] = []
    # Paginate cleanly (310 finished events fit in <= 3 pages)
    url: str | None = "https://sports.bzzoiro.com/api/v2/events/"
    params: dict[str, Any] | None = {"league": 113, "status": "finished", "page_size": 200}
    for _ in range(4):
        if not url:
            break
        r = sess.get(url, headers=headers, params=params, timeout=TIMEOUT_S)
        params = None
        if r.status_code != 200:
            break
        j = r.json()
        chunk = j.get("results") if isinstance(j, dict) else (j if isinstance(j, list) else [])
        events.extend(chunk)
        url = j.get("next") if isinstance(j, dict) else None
    return events


def _fetch_espn_peru_standings(sess: requests.Session) -> pd.DataFrame:
    r = sess.get("https://site.api.espn.com/apis/v2/sports/soccer/per.1/standings", timeout=TIMEOUT_S)
    if r.status_code != 200:
        return pd.DataFrame()
    sj = r.json()
    cat = load_peru_altitudes()
    rows: list[dict[str, Any]] = []
    for ch in sj.get("children") or []:
        stage_lbl = str(ch.get("name") or "Regular")
        for entry in (ch.get("standings") or {}).get("entries") or []:
            tm = entry.get("team") or {}
            st_map = {s.get("name"): s.get("value") for s in (entry.get("stats") or [])}
            t_name = str(tm.get("displayName") or "")
            alt_info = resolve_peru_club_altitude(t_name, cat)
            def _si(key: str) -> np.int16:
                v = safe_float(st_map.get(key))
                return np.int16(int(round(v))) if np.isfinite(v) else np.int16(0)

            rows.append(
                {
                    "season_label": "2026",
                    "stage_name": stage_lbl,
                    "rank": _si("rank"),
                    "espn_team_id": str(tm.get("id") or ""),
                    "team_name": t_name,
                    "city": alt_info.get("city"),
                    "altitude_m": np.float32(alt_info.get("altitude_m", float("nan"))),
                    "altitude_tier": str(alt_info.get("tier") or "AUSENTE"),
                    "source_precision": str(alt_info.get("source_precision") or "AUSENTE"),
                    "played": _si("gamesPlayed"),
                    "wins": _si("wins"),
                    "draws": _si("ties"),
                    "losses": _si("losses"),
                    "gf": _si("pointsFor"),
                    "ga": _si("pointsAgainst"),
                    "gd": _si("pointDifferential"),
                    "points": _si("points"),
                }
            )
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["stage_name", "rank", "points"], ascending=[True, True, False]).reset_index(drop=True)
    return df


def _evaluate_cold_start_peru_baseline(df: pd.DataFrame) -> dict[str, Any]:
    """Run strictly sequential Cold-Start Elo + Dixon-Coles baseline on Liga 1 Peru (2026)."""
    if df.empty or len(df) < 30:
        return {"status": "INSUFFICIENT_DATA", "n_matches": int(len(df))}

    work = df.sort_values(["match_date", "bzzoiro_event_id"]).reset_index(drop=True)
    elo: dict[str, float] = {}
    gf_hist: dict[str, list[float]] = {}
    ga_hist: dict[str, list[float]] = {}
    league_avg_h = 1.48
    league_avg_a = 1.05
    prior_strength = 8.0  # Strong shrinkage for cold-start 1-season dataset
    base_elo = 1400.0
    k_val = 22.0
    home_adv_base = 65.0

    probs_elo = []
    probs_dc = []
    y_true = []
    alt_clash_list = []

    for r in work.itertuples(index=False):
        h, a = str(r.home_team_name), str(r.away_team_name)
        eh = elo.get(h, base_elo)
        ea = elo.get(a, base_elo)

        # Modest altitude boost when home is high-altitude vs coastal visitor (exploratory prior)
        alt_d = float(r.altitude_delta_m) if pd.notna(r.altitude_delta_m) else 0.0
        alt_bonus = float(np.clip(alt_d / 1000.0 * 18.0, -25.0, 55.0))
        diff = (eh + home_adv_base + alt_bonus) - ea
        p_e = davidson_3way_probs(diff)
        probs_elo.append(p_e)

        # Shrunk Empirical-Bayes Poisson lambdas
        h_gf = gf_hist.get(h, [])
        h_ga = ga_hist.get(h, [])
        a_gf = gf_hist.get(a, [])
        a_ga = ga_hist.get(a, [])
        att_h = (sum(h_gf) + prior_strength * league_avg_h) / (len(h_gf) + prior_strength)
        def_h = (sum(h_ga) + prior_strength * league_avg_a) / (len(h_ga) + prior_strength)
        att_a = (sum(a_gf) + prior_strength * league_avg_a) / (len(a_gf) + prior_strength)
        def_a = (sum(a_ga) + prior_strength * league_avg_h) / (len(a_ga) + prior_strength)

        lam_h = float(np.clip(0.5 * (att_h + def_a) * (1.0 + alt_bonus / 400.0), 0.35, 3.8))
        lam_a = float(np.clip(0.5 * (att_a + def_h) * (1.0 - alt_bonus / 500.0), 0.25, 3.2))
        dc = dixon_coles_matrix_probs(np.array([lam_h]), np.array([lam_a]), rho=-0.08, max_goals=6)
        probs_dc.append(dc["probs_1x2"][0])
        y_true.append(str(r.ftr))
        alt_clash_list.append(str(r.altitude_clash))

        # Strictly post-match sequential update
        hg, ag = int(r.home_goals), int(r.away_goals)
        s_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        e_h = 1.0 / (1.0 + 10.0 ** (-max(-10.0, min(10.0, diff / 400.0))))
        delta = k_val * goal_margin_multiplier(hg - ag) * (s_h - e_h)
        elo[h] = eh + delta
        elo[a] = ea - delta
        gf_hist.setdefault(h, []).append(float(hg))
        ga_hist.setdefault(h, []).append(float(ag))
        gf_hist.setdefault(a, []).append(float(ag))
        ga_hist.setdefault(a, []).append(float(hg))

    # Evaluate strictly on post-warmup window (after first 54 matches ~3 rounds)
    warm = min(54, len(work) // 3)
    p_elo_arr = np.asarray(probs_elo[warm:], dtype=np.float64)
    p_dc_arr = np.asarray(probs_dc[warm:], dtype=np.float64)
    y_eval = np.asarray(y_true[warm:])

    # Descriptive altitude splits: total (2025+2026) and per season
    def _calc_splits(frame: pd.DataFrame) -> dict[str, Any]:
        out_sp: dict[str, Any] = {}
        for clash_lbl, grp in frame.groupby("altitude_clash", observed=True):
            n_c = int(len(grp))
            if n_c == 0:
                continue
            out_sp[str(clash_lbl)] = {
                "n": n_c,
                "home_win_pct": round(float((grp["ftr"] == "H").mean() * 100.0), 2),
                "draw_pct": round(float((grp["ftr"] == "D").mean() * 100.0), 2),
                "away_win_pct": round(float((grp["ftr"] == "A").mean() * 100.0), 2),
                "avg_total_goals": round(float((grp["home_goals"] + grp["away_goals"]).mean()), 3),
            }
        return out_sp

    alt_splits = _calc_splits(work)
    alt_splits_by_season = {
        str(yr): _calc_splits(grp)
        for yr, grp in work.groupby("season_start_year", sort=True)
    }
    n_ssns = int(work["season_start_year"].nunique())
    hist_depth = "multi_season_2y" if n_ssns >= 2 else "limited_1y"

    return {
        "n_total_matches": int(len(work)),
        "seasons_covered": sorted(work["season_label"].astype(str).unique().tolist()),
        "warmup_skipped": int(warm),
        "n_evaluated": int(len(y_eval)),
        "history_depth": hist_depth,
        "limitation_note": f"{n_ssns} season(s) (n={len(work)}): Elo & Poisson descriptive/prospective baseline only, NOT merged into global Top-5 model.",
        "cold_start_elo": {
            "log_loss": round(multiclass_log_loss(p_elo_arr, y_eval), 5),
            "rps": round(ranked_probability_score(p_elo_arr, y_eval), 5),
            "brier": round(multiclass_brier_score(p_elo_arr, y_eval), 5),
        },
        "cold_start_dixon_coles": {
            "log_loss": round(multiclass_log_loss(p_dc_arr, y_eval), 5),
            "rps": round(ranked_probability_score(p_dc_arr, y_eval), 5),
            "brier": round(multiclass_brier_score(p_dc_arr, y_eval), 5),
        },
        "altitude_empirical_splits": alt_splits,
        "altitude_empirical_splits_by_season": alt_splits_by_season,
    }


def build_peru_liga1() -> dict[str, Any]:
    load_dotenv(PROJECT_ROOT / ".env")
    token = os.getenv("BZZOIRO_API_TOKEN", "").strip()
    pitch_key = os.getenv("PITCHAPI_API_KEY", "").strip()
    if not token and not pitch_key:
        raise RuntimeError("Neither BZZOIRO_API_TOKEN nor PITCHAPI_API_KEY configured in environment.")

    sess = requests.Session()
    sess.headers["User-Agent"] = "python-requests/football-360-ml-peru-etl"
    cat = load_peru_altitudes()

    events_2026 = _fetch_bzzoiro_peru_events(token, sess) if token else []
    events_2025 = _fetch_pitchapi_peru_2025(pitch_key, sess) if pitch_key else []
    standings_df = _fetch_espn_peru_standings(sess)

    rows: list[dict[str, Any]] = []

    # 1) 2025 season from PitchAPI (l_3uNwVX)
    for idx_25, ev in enumerate(events_2025, start=1):
        if str(ev.get("status") or "").lower() not in {"finished", "ft", "completed"}:
            continue
        dt_str = str(ev.get("date") or ev.get("time_utc") or "")[:10]
        if len(dt_str) != 10:
            continue
        hg = safe_float(ev.get("score_home"))
        ag = safe_float(ev.get("score_away"))
        if not (np.isfinite(hg) and np.isfinite(ag)):
            continue
        h_raw = str((ev.get("home_team") or {}).get("name") or "").strip()
        a_raw = str((ev.get("away_team") or {}).get("name") or "").strip()
        if not h_raw or not a_raw:
            continue
        h_name, h_info = _canonicalize_peru_club(h_raw, cat)
        a_name, a_info = _canonicalize_peru_club(a_raw, cat)
        alt_d = compute_altitude_delta(h_info.get("city"), a_info.get("city"), cat)
        stage_grp = _classify_peru_stage("", "", dt_str)
        # In Liga 1 2025, Apertura ran Feb-Jul 13, Clausura Jul 18-Nov, Playoffs Dec
        if dt_str >= "2025-12-01":
            stage_grp = "Playoffs"
        elif dt_str >= "2025-07-18":
            stage_grp = "Clausura"
        else:
            stage_grp = "Apertura"
        ftr = "H" if hg > ag else ("A" if hg < ag else "D")
        h_slug = normalize_text(h_name).replace(" ", "_")
        a_slug = normalize_text(a_name).replace(" ", "_")
        rows.append(
            {
                "bzzoiro_event_id": -int(idx_25),
                "source_provider": "pitchapi_2025",
                "match_date": dt_str,
                "league_code": "PER",
                "season_start_year": np.int16(int(dt_str[:4])),
                "season_label": dt_str[:4],
                "stage_group": stage_grp,
                "round_label": None,
                "home_team_id": f"PER_{h_slug}",
                "away_team_id": f"PER_{a_slug}",
                "home_team_name": h_name,
                "away_team_name": a_name,
                "home_goals": np.int16(int(round(hg))),
                "away_goals": np.int16(int(round(ag))),
                "ftr": ftr,
                "hthg": np.float32(float("nan")),
                "htag": np.float32(float("nan")),
                "home_score_2t": np.float32(float("nan")),
                "away_score_2t": np.float32(float("nan")),
                "home_city": h_info.get("city"),
                "away_city": a_info.get("city"),
                "home_alt_m": np.float32(alt_d["home_alt_m"]),
                "away_alt_m": np.float32(alt_d["away_alt_m"]),
                "altitude_delta_m": np.float32(alt_d["altitude_delta_m"]),
                "altitude_clash": alt_d["clash"],
                "altitude_precision": alt_d["source_precision"],
                "travel_distance_km": np.float32(float("nan")),
                "is_local_derby": None,
                "coach_home": None,
                "coach_away": None,
                "weather_code": np.float32(float("nan")),
                "pitch_condition": np.float32(float("nan")),
                "penalty_shootout": None,
                "history_depth": "multi_season_2y",
            }
        )

    # 2) 2026 season from Bzzoiro v2 (league=113)
    for ev in events_2026:
        dt_str = str(ev.get("event_date") or "")[:10]
        if len(dt_str) != 10:
            continue
        hg = safe_float(ev.get("home_score"))
        ag = safe_float(ev.get("away_score"))
        if not (np.isfinite(hg) and np.isfinite(ag)):
            continue
        h_raw = str(ev.get("home_team") or "").strip()
        a_raw = str(ev.get("away_team") or "").strip()
        if not h_raw or not a_raw:
            continue

        rich = parse_bzzoiro_rich_metadata(ev)
        h_name, h_info = _canonicalize_peru_club(h_raw, cat)
        a_name, a_info = _canonicalize_peru_club(a_raw, cat)
        alt_d = compute_altitude_delta(h_info.get("city"), a_info.get("city"), cat)

        stage_raw = str(ev.get("stage") or "")
        round_raw = str(ev.get("round_name") or ev.get("round_label") or "")
        stage_grp = _classify_peru_stage(stage_raw, round_raw, dt_str)
        ftr = "H" if hg > ag else ("A" if hg < ag else "D")
        h_slug = normalize_text(h_name).replace(" ", "_")
        a_slug = normalize_text(a_name).replace(" ", "_")

        rows.append(
            {
                "bzzoiro_event_id": int(ev["id"]),
                "source_provider": "bzzoiro_2026",
                "match_date": dt_str,
                "league_code": "PER",
                "season_start_year": np.int16(int(dt_str[:4])),
                "season_label": dt_str[:4],
                "stage_group": stage_grp,
                "round_label": round_raw or None,
                "home_team_id": f"PER_{h_slug}",
                "away_team_id": f"PER_{a_slug}",
                "home_team_name": h_name,
                "away_team_name": a_name,
                "home_goals": np.int16(int(round(hg))),
                "away_goals": np.int16(int(round(ag))),
                "ftr": ftr,
                "hthg": np.float32(rich["home_score_ht"]),
                "htag": np.float32(rich["away_score_ht"]),
                "home_score_2t": np.float32(rich["home_score_2t"]),
                "away_score_2t": np.float32(rich["away_score_2t"]),
                "home_city": h_info.get("city"),
                "away_city": a_info.get("city"),
                "home_alt_m": np.float32(alt_d["home_alt_m"]),
                "away_alt_m": np.float32(alt_d["away_alt_m"]),
                "altitude_delta_m": np.float32(alt_d["altitude_delta_m"]),
                "altitude_clash": alt_d["clash"],
                "altitude_precision": alt_d["source_precision"],
                "travel_distance_km": np.float32(rich["travel_distance_km"]),
                "is_local_derby": rich["is_local_derby"],
                "coach_home": rich["home_coach"],
                "coach_away": rich["away_coach"],
                "weather_code": np.float32(rich["weather_code"]),
                "pitch_condition": np.float32(rich["pitch_condition"]),
                "penalty_shootout": rich["penalty_shootout"],
                "history_depth": "multi_season_2y",
            }
        )

    matches_df = pd.DataFrame(rows)
    if not matches_df.empty:
        matches_df["_h_norm"] = matches_df["home_team_name"].map(normalize_text)
        matches_df["_a_norm"] = matches_df["away_team_name"].map(normalize_text)
        # Strict deduplication by (match_date, home_norm, away_norm), preferring Bzzoiro (has HT)
        matches_df = (
            matches_df.sort_values(["match_date", "bzzoiro_event_id"])
            .drop_duplicates(subset=["match_date", "_h_norm", "_a_norm"], keep="last")
            .drop(columns=["_h_norm", "_a_norm"])
            .reset_index(drop=True)
        )
        n_ssns = int(matches_df["season_start_year"].nunique())
        matches_df["history_depth"] = "multi_season_2y" if n_ssns >= 2 else "limited_1y"
        matches_df["season_progress"] = compute_season_progress(matches_df, stage_col="stage_group")
        for cat_col in ("league_code", "season_label", "stage_group", "ftr", "altitude_clash", "altitude_precision", "history_depth", "source_provider"):
            matches_df[cat_col] = matches_df[cat_col].astype("category")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    matches_df.to_parquet(PERU_MATCHES_PATH, index=False, compression="zstd", compression_level=9)
    standings_df.to_parquet(PERU_STANDINGS_PATH, index=False, compression="zstd", compression_level=9)

    baseline_eval = _evaluate_cold_start_peru_baseline(matches_df)
    audit = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "matches_count": int(len(matches_df)),
        "standings_count": int(len(standings_df)),
        "unique_clubs": int(pd.concat([matches_df["home_team_name"], matches_df["away_team_name"]]).nunique()) if not matches_df.empty else 0,
        "date_min": str(matches_df["match_date"].min()) if not matches_df.empty else None,
        "date_max": str(matches_df["match_date"].max()) if not matches_df.empty else None,
        "ht_non_null_pct": round(float(matches_df["hthg"].notna().mean() * 100.0), 2) if not matches_df.empty else 0.0,
        "altitude_mapped_pct": round(float(matches_df["altitude_delta_m"].notna().mean() * 100.0), 2) if not matches_df.empty else 0.0,
        "coach_non_null_pct": round(float(matches_df["coach_home"].notna().mean() * 100.0), 2) if not matches_df.empty else 0.0,
        "travel_km_non_null_pct": round(float(matches_df["travel_distance_km"].notna().mean() * 100.0), 2) if not matches_df.empty else 0.0,
        "stage_breakdown": {str(k): int(v) for k, v in matches_df["stage_group"].value_counts().items()} if not matches_df.empty else {},
        "parquet_sizes_kb": {
            "peru_liga1_matches": round(PERU_MATCHES_PATH.stat().st_size / 1024.0, 2),
            "peru_liga1_standings": round(PERU_STANDINGS_PATH.stat().st_size / 1024.0, 2),
        },
        "cold_start_baseline": baseline_eval,
    }
    PERU_AUDIT_PATH.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


if __name__ == "__main__":
    res = build_peru_liga1()
    print(json.dumps(res, indent=2, ensure_ascii=False))
