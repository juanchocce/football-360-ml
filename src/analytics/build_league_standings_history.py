"""Phase 36 (`v7.4.1`) — Historical League Standings Builder (38 Lakehouse Leagues + Liga 1 Peru = 39 Leagues).

Generates a strictly lazy, Cloud-portable serving table:
  - data/processed/league_standings_history_360.parquet (< 2 MB, zstd-9)

Why pre-compute?
  - In Streamlit Community Cloud, `data/interim/matches_canonical.parquet` is gitignored (~35 MB).
  - Pre-computing historical league tables grouped strictly by `team_id` (eliminating name-alias
    duplicates like `Man City` vs `Manchester City`) lets View 3 explore all 39 leagues (1993–2026)
    and View 10 verify exact league positions without ever exceeding 20–24 clubs per division.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analytics.optimize_parquet_budget import save_optimized_parquet
from src.ingestion.paths import CONFIG_DIR, PROCESSED_DIR, resolve_matches_canonical_path

LEAGUE_DISPLAY_NAMES: dict[str, str] = {
    "E0": "Premier League (ENG)",
    "E1": "Championship (ENG)",
    "E2": "League One (ENG)",
    "E3": "League Two (ENG)",
    "EC": "National League (ENG)",
    "SP1": "La Liga (ESP)",
    "SP2": "La Liga 2 (ESP)",
    "D1": "Bundesliga (GER)",
    "D2": "2. Bundesliga (GER)",
    "I1": "Serie A (ITA)",
    "I2": "Serie B (ITA)",
    "F1": "Ligue 1 (FRA)",
    "F2": "Ligue 2 (FRA)",
    "N1": "Eredivisie (NED)",
    "B1": "Pro League (BEL)",
    "P1": "Primeira Liga (POR)",
    "T1": "Süper Lig (TUR)",
    "G1": "Super League (GRE)",
    "SC0": "Premiership (SCO)",
    "SC1": "Championship (SCO)",
    "SC2": "League One (SCO)",
    "SC3": "League Two (SCO)",
    "ARG": "Liga Profesional (ARG)",
    "AUT": "Bundesliga (AUT)",
    "BRA": "Brasileirão Serie A (BRA)",
    "CHN": "Super League (CHN)",
    "DNK": "Superliga (DEN)",
    "FIN": "Veikkausliiga (FIN)",
    "IRL": "Premier Division (IRL)",
    "JPN": "J1 League (JPN)",
    "MEX": "Liga MX (MEX)",
    "NOR": "Eliteserien (NOR)",
    "POL": "Ekstraklasa (POL)",
    "ROU": "Liga 1 (ROU)",
    "RUS": "Premier League (RUS)",
    "SWE": "Allsvenskan (SWE)",
    "SWZ": "Super League (SUI)",
    "USA": "MLS (USA)",
    "PER": "Liga 1 Perú (PER)",
    "KSA": "Saudi Pro League (KSA)",
}

CALENDAR_YEAR_LEAGUES = {"ARG", "BRA", "CHN", "FIN", "IRL", "JPN", "NOR", "PER", "SWE", "USA"}


def _format_season_label(league_code: str, season_start_year: int) -> str:
    if str(league_code).upper() in CALENDAR_YEAR_LEAGUES:
        return str(int(season_start_year))
    return f"{int(season_start_year)}/{int(season_start_year) + 1}"


def _compute_standings_from_matches(
    df: pd.DataFrame,
    league_code: str,
    season_start_year: int,
    stage_group: str,
) -> list[dict[str, Any]]:
    if df.empty:
        return []

    sub = df.dropna(subset=["home_goals", "away_goals"]).copy()
    if sub.empty:
        return []

    hg = sub["home_goals"].astype(int).to_numpy()
    ag = sub["away_goals"].astype(int).to_numpy()
    n_matches = len(sub)
    avg_goals = float(np.mean(hg + ag))
    home_win_pct = float(np.mean(hg > ag) * 100.0)

    # Resolve canonical display name per team_id (most frequent name in this slice)
    name_counts: dict[str, dict[str, int]] = {}
    stats: dict[str, dict[str, int]] = {}

    h_ids = sub["home_team_id"].astype(str).tolist()
    a_ids = sub["away_team_id"].astype(str).tolist()
    h_nms = sub["home_team_name"].astype(str).tolist()
    a_nms = sub["away_team_name"].astype(str).tolist()

    for hid, aid, hnm, anm, g_h, g_a in zip(h_ids, a_ids, h_nms, a_nms, hg, ag):
        for tid, tnm in ((hid, hnm), (aid, anm)):
            name_counts.setdefault(tid, {})
            name_counts[tid][tnm] = name_counts[tid].get(tnm, 0) + 1
            stats.setdefault(tid, {"pj": 0, "pg": 0, "pe": 0, "pp": 0, "gf": 0, "gc": 0, "pts": 0})
        stats[hid]["pj"] += 1
        stats[aid]["pj"] += 1
        stats[hid]["gf"] += int(g_h)
        stats[hid]["gc"] += int(g_a)
        stats[aid]["gf"] += int(g_a)
        stats[aid]["gc"] += int(g_h)
        if g_h > g_a:
            stats[hid]["pg"] += 1
            stats[hid]["pts"] += 3
            stats[aid]["pp"] += 1
        elif g_h < g_a:
            stats[aid]["pg"] += 1
            stats[aid]["pts"] += 3
            stats[hid]["pp"] += 1
        else:
            stats[hid]["pe"] += 1
            stats[aid]["pe"] += 1
            stats[hid]["pts"] += 1
            stats[aid]["pts"] += 1

    rows = []
    lg_name = LEAGUE_DISPLAY_NAMES.get(league_code, league_code)
    ssn_lbl = _format_season_label(league_code, season_start_year)
    for tid, st_v in stats.items():
        best_name = max(name_counts[tid].items(), key=lambda kv: kv[1])[0]
        gd = st_v["gf"] - st_v["gc"]
        ppg = st_v["pts"] / max(st_v["pj"], 1)
        rows.append(
            {
                "league_code": league_code,
                "league_name": lg_name,
                "season_start_year": int(season_start_year),
                "season_label": ssn_lbl,
                "stage_group": stage_group,
                "team_id": tid,
                "team_name": best_name,
                "played": int(st_v["pj"]),
                "wins": int(st_v["pg"]),
                "draws": int(st_v["pe"]),
                "losses": int(st_v["pp"]),
                "gf": int(st_v["gf"]),
                "ga": int(st_v["gc"]),
                "gd": int(gd),
                "points": int(st_v["pts"]),
                "ppg": round(float(ppg), 3),
                "season_matches": int(n_matches),
                "season_avg_goals": round(avg_goals, 3),
                "season_home_win_pct": round(home_win_pct, 2),
            }
        )

    rows.sort(key=lambda r: (-r["points"], -r["gd"], -r["gf"], r["team_name"]))
    for idx, r in enumerate(rows, start=1):
        r["rank"] = idx
    return rows


def build_league_standings_history() -> dict[str, Any]:
    """Build `data/processed/league_standings_history_360.parquet` covering all 39 leagues."""
    mc_path = resolve_matches_canonical_path()
    cols = [
        "match_date",
        "league_code",
        "season_start_year",
        "home_team_id",
        "away_team_id",
        "home_team_name",
        "away_team_name",
        "home_goals",
        "away_goals",
    ]
    mc = pd.read_parquet(mc_path, columns=cols)
    mc["match_date_str"] = pd.to_datetime(mc["match_date"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d")

    # Merge any 2026/27 recent results for domestic leagues (deduplicated strictly by date + team_ids)
    rec_path = PROCESSED_DIR / "live_recent_results_2627.parquet"
    if rec_path.exists():
        rec = pd.read_parquet(rec_path)
        valid_lgs = set(mc["league_code"].dropna().astype(str).unique().tolist())
        rec = rec[rec["league_code"].astype(str).isin(valid_lgs)].copy()
        if not rec.empty:
            dt_r = pd.to_datetime(rec["match_date"], utc=True, errors="coerce")
            rec["match_date_str"] = dt_r.dt.strftime("%Y-%m-%d")
            rec["season_start_year"] = np.where(
                rec["league_code"].astype(str).isin(CALENDAR_YEAR_LEAGUES),
                dt_r.dt.year,
                np.where(dt_r.dt.month >= 7, dt_r.dt.year, dt_r.dt.year - 1),
            )
            rec_sub = rec[cols + ["match_date_str"]].dropna(subset=["home_goals", "away_goals"])
            mc = pd.concat([mc, rec_sub], ignore_index=True)
            mc = mc.drop_duplicates(subset=["match_date_str", "league_code", "home_team_id", "away_team_id"], keep="last")

    all_rows: list[dict[str, Any]] = []
    for (lg_code, ssn_yr), grp in mc.groupby(["league_code", "season_start_year"], sort=True):
        if len(grp) < 10:
            continue
        all_rows.extend(_compute_standings_from_matches(grp, str(lg_code), int(ssn_yr), "Regular"))

    # Add Liga 1 Peru 2025 + 2026 (Todas + Apertura + Clausura + Playoffs)
    peru_path = PROCESSED_DIR / "peru_liga1_matches.parquet"
    if peru_path.exists():
        pm = pd.read_parquet(peru_path)
        if not pm.empty:
            for ssn_yr, grp in pm.groupby("season_start_year", sort=True):
                all_rows.extend(_compute_standings_from_matches(grp, "PER", int(ssn_yr), "Todas"))
                for stg in ("Apertura", "Clausura", "Playoffs"):
                    s_grp = grp[grp["stage_group"].astype(str) == stg]
                    if not s_grp.empty:
                        all_rows.extend(_compute_standings_from_matches(s_grp, "PER", int(ssn_yr), stg))

    # Add Saudi Pro League (KSA 2021/22..2026/27) -> 40th league in Explorer!
    ksa_path = PROCESSED_DIR / "ksa_pro_league_matches.parquet"
    if ksa_path.exists():
        km = pd.read_parquet(ksa_path)
        if not km.empty:
            for ssn_yr, grp in km.groupby("season_start_year", sort=True):
                if len(grp) >= 10:
                    all_rows.extend(_compute_standings_from_matches(grp, "KSA", int(ssn_yr), "Regular"))

    out_df = pd.DataFrame(all_rows)
    out_df = out_df[
        [
            "league_code",
            "league_name",
            "season_start_year",
            "season_label",
            "stage_group",
            "rank",
            "team_id",
            "team_name",
            "played",
            "wins",
            "draws",
            "losses",
            "gf",
            "ga",
            "gd",
            "points",
            "ppg",
            "season_matches",
            "season_avg_goals",
            "season_home_win_pct",
        ]
    ].sort_values(["league_code", "season_start_year", "stage_group", "rank"]).reset_index(drop=True)

    # Compact integer & float32 dtypes
    for c_i16 in ("season_start_year", "rank", "played", "wins", "draws", "losses", "gf", "ga", "gd", "points", "season_matches"):
        out_df[c_i16] = out_df[c_i16].astype("int16")
    for c_f32 in ("ppg", "season_avg_goals", "season_home_win_pct"):
        out_df[c_f32] = out_df[c_f32].astype("float32")

    out_path = PROCESSED_DIR / "league_standings_history_360.parquet"
    size_mb, _ = save_optimized_parquet(out_df, out_path)

    return {
        "artifact": str(out_path.name),
        "rows": int(len(out_df)),
        "leagues_count": int(out_df["league_code"].nunique()),
        "seasons_span": [int(out_df["season_start_year"].min()), int(out_df["season_start_year"].max())],
        "size_mb": round(size_mb, 3),
        "size_kb": round(out_path.stat().st_size / 1024.0, 2),
        "peru_stages": sorted(out_df[out_df["league_code"] == "PER"]["stage_group"].astype(str).unique().tolist()),
    }


if __name__ == "__main__":
    summary = build_league_standings_history()
    print(json.dumps(summary, indent=2, ensure_ascii=False))
