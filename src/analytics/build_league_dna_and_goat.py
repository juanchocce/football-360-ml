"""Phase 10 Step 3: League Tactical DNA (4 Indices + HHI) & GOAT Goals Laboratory.

Produces:
- data/processed/league_dna_360.parquet (38 active leagues x seasons: 4 tactical indices [0-100],
  Opta ratings, HHI competitiveness index)
- data/processed/goat_all_goals_360.parquet (2,630 verified club goals 2002-2026 for CR7, Messi,
  Lewandowski, Neymar with Opta competition factors & Clutch classification, Conflict C8 resolved)
- data/interim/phase10_metrics.json (consolidated Phase 10 summary + combined storage audit)

Strictly read-only on base_informativa/ and cloud-portable (zero hardcoded OS paths).
"""

from __future__ import annotations

import json
from src.ingestion.paths import resolve_matches_canonical_path
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analytics.build_player_360 import save_compact_parquet


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "base_informativa"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

ESD_LEAGUE_TO_CANONICAL: dict[str, str] = {
    "England Premier League": "E0",
    "France Ligue 1": "F1",
    "Spain LIGA BBVA": "SP1",
    "Italy Serie A": "I1",
    "Germany 1. Bundesliga": "D1",
    "Netherlands Eredivisie": "N1",
    "Portugal Liga ZON Sagres": "P1",
    "Poland Ekstraklasa": "POL",
    "Scotland Premier League": "SC0",
    "Belgium Jupiler League": "B1",
    "Switzerland Super League": "SWZ",
}

FBREF_LEAGUE_TO_CANONICAL: dict[str, str] = {
    "EPL": "E0",
    "La Liga": "SP1",
    "Bundesliga": "D1",
    "Serie A": "I1",
    "Ligue 1": "F1",
    "Eredivise": "N1",
    "Brasil Serie A": "BRA",
    "Segunda Division": "SP2",
}

UNDERSTAT_ALL_MAP: dict[str, str] = {
    "EPL": "E0",
    "La_Liga": "SP1",
    "Bundesliga": "D1",
    "Serie_A": "I1",
    "Ligue_1": "F1",
    "RFPL": "RUS",
}


def detect_sep(path: Path) -> str:
    with path.open("rb") as fh:
        line = fh.readline().decode("utf-8-sig", errors="replace")
    return ";" if line.count(";") > line.count(",") else ","


def _robust_scale_0_100(series: pd.Series, invert: bool = False) -> pd.Series:
    """Scale a numeric series smoothly to [0, 100] using P2..P98 winsorized bounds."""
    s = pd.to_numeric(series, errors="coerce").astype("float64")
    valid = s.dropna()
    if len(valid) == 0:
        return pd.Series(50.0, index=series.index, dtype="float64")
    lo = float(np.percentile(valid, 2))
    hi = float(np.percentile(valid, 98))
    span = max(hi - lo, 1e-6)
    scaled = ((s - lo) / span).clip(0.0, 1.0) * 100.0
    if invert:
        scaled = 100.0 - scaled
    return scaled


def load_esd_tactical_by_league() -> pd.DataFrame:
    """Extract league-year tactical averages from European Soccer Database (2008-2016 SQLite)."""
    db_path = BASE_DIR / "European Soccer Database 2008-2016" / "database.sqlite"
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    # Link each team_api_id to its league via Match table
    query = """
        WITH team_league AS (
            SELECT DISTINCT home_team_api_id AS team_api_id, L.name AS league_name
            FROM "Match" M
            JOIN "League" L ON M.league_id = L.id
        )
        SELECT
            tl.league_name,
            CAST(substr(ta.date, 1, 4) AS INTEGER) AS attr_year,
            AVG(ta.buildUpPlaySpeed) AS esd_speed,
            AVG(ta.buildUpPlayPassing) AS esd_passing_len,
            AVG(ta.chanceCreationPassing) AS esd_chance_passing,
            AVG(ta.defencePressure) AS esd_def_pressure,
            AVG(ta.defenceAggression) AS esd_def_aggression
        FROM "Team_Attributes" ta
        JOIN team_league tl ON ta.team_api_id = tl.team_api_id
        GROUP BY tl.league_name, attr_year
    """
    df = pd.read_sql_query(query, conn)
    conn.close()
    df["league_code"] = df["league_name"].map(ESD_LEAGUE_TO_CANONICAL)
    df = df.dropna(subset=["league_code"]).copy()
    # Aggregate league baseline across available ESD years (2010-2015) as well as year-matched
    df = df.rename(columns={"attr_year": "season_start_year"})
    return df[["league_code", "season_start_year", "esd_speed", "esd_passing_len", "esd_chance_passing", "esd_def_pressure", "esd_def_aggression"]]


def load_football_eventos_league_season() -> pd.DataFrame:
    """Extract per-match fouls, cards, fast-break transitions & shots from FOOTBALL EVENTOS 2011-2017."""
    ev_dir = BASE_DIR / "FOOTBALL EVENTOS 2011-2017"
    ginf = pd.read_csv(ev_dir / "ginf.csv", encoding="utf-8-sig", usecols=["id_odsp", "adv_stats", "league", "season"])
    ginf = ginf[ginf["adv_stats"].astype(str).str.upper() == "TRUE"].copy()
    ginf["season_start_year"] = pd.to_numeric(ginf["season"], errors="coerce").astype("Int64") - 1
    ginf = ginf.rename(columns={"league": "league_code"})

    ev = pd.read_csv(
        ev_dir / "events.csv",
        encoding="utf-8-sig",
        usecols=["id_odsp", "event_type", "fast_break"],
        low_memory=False,
    )
    ev = ev[ev["id_odsp"].isin(set(ginf["id_odsp"]))].copy()
    ev["is_shot"] = (ev["event_type"] == 1).astype("int32")
    ev["is_foul"] = (ev["event_type"] == 3).astype("int32")
    ev["is_card"] = ev["event_type"].isin([4, 5, 6]).astype("int32")
    ev["is_fast_break"] = pd.to_numeric(ev["fast_break"], errors="coerce").fillna(0).astype("int32")

    per_match = ev.groupby("id_odsp", as_index=False).agg(
        ev_shots=("is_shot", "sum"),
        ev_fouls=("is_foul", "sum"),
        ev_cards=("is_card", "sum"),
        ev_fast_breaks=("is_fast_break", "sum"),
    )
    merged = ginf.merge(per_match, on="id_odsp", how="inner")
    agg = (
        merged.groupby(["league_code", "season_start_year"], as_index=False)
        .agg(
            ev_matches=("id_odsp", "nunique"),
            ev_fouls_pg=("ev_fouls", "mean"),
            ev_cards_pg=("ev_cards", "mean"),
            ev_fast_breaks_pg=("ev_fast_breaks", "mean"),
            ev_shots_pg=("ev_shots", "mean"),
        )
    )
    return agg


def load_fbref_2023_league_tactical() -> pd.DataFrame:
    """Aggregate FBRef 2023/24 league-level passing, dribbles, blocks, interceptions, fouls (Conflict C5 resolved)."""
    fb_root = BASE_DIR / "Teams and players stats from FBRef" / "2023-2024"
    rows: list[dict[str, Any]] = []

    for fb_lg, lcode in FBREF_LEAGUE_TO_CANONICAL.items():
        ldir = fb_root / fb_lg
        if not ldir.exists():
            continue
        pass_cmp_pcts, prgp_90s, dribbles_90s, def_actions_90s, poss_vals = [], [], [], [], []
        for cdir in sorted([d for d in ldir.iterdir() if d.is_dir()]):
            if fb_lg == "EPL" and cdir.name == "Wolverhampton":
                continue

            # passing.csv
            p_f = cdir / "passing.csv"
            if p_f.exists():
                dfp = pd.read_csv(p_f, encoding="utf-8-sig", dtype=str)
                sq = dfp[dfp["Player"].astype(str).str.contains("Squad Total", case=False, na=False)]
                if len(sq) > 0:
                    r0 = sq.iloc[0]
                    mins90 = float(pd.to_numeric(r0.get("90s"), errors="coerce") or 34.0)
                    cmp_pct = pd.to_numeric(r0.get("Total Cmp%"), errors="coerce")
                    prgp = pd.to_numeric(r0.get("PrgP"), errors="coerce")
                    if pd.notna(cmp_pct):
                        pass_cmp_pcts.append(float(cmp_pct))
                    if pd.notna(prgp) and mins90 > 0:
                        prgp_90s.append(float(prgp) / mins90)

            # possession.csv
            pos_f = cdir / "possession.csv"
            if pos_f.exists():
                dfpos = pd.read_csv(pos_f, encoding="utf-8-sig", dtype=str)
                sq = dfpos[dfpos["Player"].astype(str).str.contains("Squad Total", case=False, na=False)]
                if len(sq) > 0:
                    r0 = sq.iloc[0]
                    mins90 = float(pd.to_numeric(r0.get("90s"), errors="coerce") or 34.0)
                    succ = pd.to_numeric(r0.get("Take-Ons Succ"), errors="coerce")
                    if pd.notna(succ) and mins90 > 0:
                        dribbles_90s.append(float(succ) / mins90)

            # defensive_actions.csv
            def_f = cdir / "defensive_actions.csv"
            if def_f.exists():
                dfd = pd.read_csv(def_f, encoding="utf-8-sig", dtype=str)
                sq = dfd[dfd["Player"].astype(str).str.contains("Squad Total", case=False, na=False)]
                if len(sq) > 0:
                    r0 = sq.iloc[0]
                    mins90 = float(pd.to_numeric(r0.get("90s"), errors="coerce") or 34.0)
                    inter = float(pd.to_numeric(r0.get("Int"), errors="coerce") or 0.0)
                    blks = float(pd.to_numeric(r0.get("Blocks Blocks"), errors="coerce") or 0.0)
                    if mins90 > 0 and (inter + blks) > 0:
                        def_actions_90s.append((inter + blks) / mins90)

            # matches.csv (Conflict C5: strip spaces from spaced headers like 'D a t e', 'P o s s')
            m_f = cdir / "matches.csv"
            if m_f.exists():
                dfm = pd.read_csv(m_f, encoding="utf-8-sig", dtype=str)
                dfm.columns = [re.sub(r"\s+", "", str(c)) for c in dfm.columns]
                if "Poss" in dfm.columns:
                    pv = pd.to_numeric(dfm["Poss"], errors="coerce").dropna()
                    if len(pv) > 0:
                        poss_vals.append(float(pv.mean()))

        rows.append({
            "league_code": lcode,
            "fbref_pass_cmp_pct": float(np.mean(pass_cmp_pcts)) if pass_cmp_pcts else np.nan,
            "fbref_prgp_per90": float(np.mean(prgp_90s)) if prgp_90s else np.nan,
            "fbref_dribbles_per90": float(np.mean(dribbles_90s)) if dribbles_90s else np.nan,
            "fbref_def_int_blk_per90": float(np.mean(def_actions_90s)) if def_actions_90s else np.nan,
            "fbref_avg_poss": float(np.mean(poss_vals)) if poss_vals else np.nan,
        })
    return pd.DataFrame(rows)


def load_understat_xg_league_season() -> pd.DataFrame:
    """Combine team_xg_logs.parquet (2017-2025 Top-5) + UNDERSTAT 2014-2023 match_info (2014-2016 Top-5 + RFPL)."""
    txg = pd.read_parquet(
        PROCESSED_DIR / "team_xg_logs.parquet",
        columns=["league_code", "season_start_year", "xg", "xga", "ppda", "deep"],
    )
    g1 = (
        txg.groupby(["league_code", "season_start_year"], as_index=False)
        .agg(
            avg_team_xg=("xg", "mean"),
            avg_team_xga=("xga", "mean"),
            avg_ppda=("ppda", "mean"),
            avg_deep=("deep", "mean"),
        )
    )

    us_dir = BASE_DIR / "UNDERSTAT 2014-2023"
    extra_frames: list[pd.DataFrame] = []
    for folder_name, lcode in UNDERSTAT_ALL_MAP.items():
        mcsv = us_dir / folder_name / "match_info.csv"
        if not mcsv.exists():
            continue
        sep = detect_sep(mcsv)
        dfm = pd.read_csv(
            mcsv,
            sep=sep,
            encoding="utf-8-sig",
            usecols=["season", "h_xg", "a_xg", "h_deep", "a_deep", "h_ppda", "a_ppda"],
            low_memory=False,
        )
        dfm["season_start_year"] = pd.to_numeric(dfm["season"], errors="coerce").astype("Int64")
        if lcode != "RUS":
            dfm = dfm[dfm["season_start_year"].isin([2014, 2015, 2016])].copy()
        else:
            dfm = dfm[dfm["season_start_year"].between(2014, 2023)].copy()
        if len(dfm) == 0:
            continue
        for c in ("h_xg", "a_xg", "h_deep", "a_deep", "h_ppda", "a_ppda"):
            dfm[c] = pd.to_numeric(dfm[c], errors="coerce")
        g_ext = (
            dfm.groupby("season_start_year", as_index=False)
            .agg(
                h_xg=("h_xg", "mean"),
                a_xg=("a_xg", "mean"),
                h_ppda=("h_ppda", "mean"),
                a_ppda=("a_ppda", "mean"),
                h_deep=("h_deep", "mean"),
                a_deep=("a_deep", "mean"),
            )
        )
        g_ext["league_code"] = lcode
        g_ext["avg_team_xg"] = 0.5 * (g_ext["h_xg"] + g_ext["a_xg"])
        g_ext["avg_team_xga"] = g_ext["avg_team_xg"]
        g_ext["avg_ppda"] = 0.5 * (g_ext["h_ppda"] + g_ext["a_ppda"])
        g_ext["avg_deep"] = 0.5 * (g_ext["h_deep"] + g_ext["a_deep"])
        extra_frames.append(g_ext[["league_code", "season_start_year", "avg_team_xg", "avg_team_xga", "avg_ppda", "avg_deep"]])

    if extra_frames:
        g2 = pd.concat(extra_frames, ignore_index=True)
        combined = pd.concat([g1, g2], ignore_index=True).drop_duplicates(
            subset=["league_code", "season_start_year"], keep="first"
        )
    else:
        combined = g1
    return combined


def build_league_dna_360() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build data/processed/league_dna_360.parquet across all 38 active leagues and seasons."""
    matches = pd.read_parquet(
        resolve_matches_canonical_path(),
        columns=[
            "league_code", "country_code", "season_start_year",
            "home_team_id", "away_team_id", "home_goals", "away_goals",
            "hs", "as_shots", "hst", "ast", "hc", "ac", "hf", "af", "hy", "ay", "hr", "ar",
        ],
    )
    opta_complete = json.loads((INTERIM_DIR / "opta_league_ratings_complete.json").read_text(encoding="utf-8"))
    opta_active = opta_complete["active_leagues"]

    matches["total_goals"] = matches["home_goals"].astype("float64") + matches["away_goals"].astype("float64")
    matches["total_shots"] = matches["hs"].astype("float64") + matches["as_shots"].astype("float64")
    matches["total_sot"] = matches["hst"].astype("float64") + matches["ast"].astype("float64")
    matches["total_fouls"] = matches["hf"].astype("float64") + matches["af"].astype("float64")
    matches["total_yellow"] = matches["hy"].astype("float64") + matches["ay"].astype("float64")
    matches["total_red"] = matches["hr"].astype("float64") + matches["ar"].astype("float64")
    matches["weighted_cards"] = matches["total_yellow"] + 2.5 * matches["total_red"]
    matches["shot_accuracy"] = np.where(matches["total_shots"] > 0, matches["total_sot"] / matches["total_shots"], np.nan)
    matches["home_win"] = (matches["home_goals"] > matches["away_goals"]).astype("float64")
    matches["draw"] = (matches["home_goals"] == matches["away_goals"]).astype("float64")

    # 1. Per (league_code, season_start_year) match aggregates
    ls_agg = (
        matches.groupby(["league_code", "country_code", "season_start_year"], as_index=False)
        .agg(
            matches_played=("total_goals", "size"),
            goals_per_match=("total_goals", "mean"),
            shots_per_match=("total_shots", "mean"),
            sot_per_match=("total_sot", "mean"),
            shot_accuracy=("shot_accuracy", "mean"),
            fouls_per_match=("total_fouls", "mean"),
            yellow_per_match=("total_yellow", "mean"),
            red_per_match=("total_red", "mean"),
            weighted_cards_per_match=("weighted_cards", "mean"),
            home_win_rate=("home_win", "mean"),
            draw_rate=("draw", "mean"),
        )
    )

    # 2. HHI Competitiveness Index per (league_code, season_start_year)
    h_pts = np.where(matches["home_goals"] > matches["away_goals"], 3, np.where(matches["home_goals"] == matches["away_goals"], 1, 0))
    a_pts = np.where(matches["away_goals"] > matches["home_goals"], 3, np.where(matches["home_goals"] == matches["away_goals"], 1, 0))
    t_pts = pd.concat([
        pd.DataFrame({"league_code": matches["league_code"], "season_start_year": matches["season_start_year"], "team_id": matches["home_team_id"], "pts": h_pts}),
        pd.DataFrame({"league_code": matches["league_code"], "season_start_year": matches["season_start_year"], "team_id": matches["away_team_id"], "pts": a_pts}),
    ], ignore_index=True)
    standings = t_pts.groupby(["league_code", "season_start_year", "team_id"], as_index=False)["pts"].sum()

    hhi_rows: list[dict[str, Any]] = []
    for (lg, ssn), grp in standings.groupby(["league_code", "season_start_year"]):
        pts_arr = grp["pts"].to_numpy(dtype="float64")
        n_teams = len(pts_arr)
        tot_pts = float(pts_arr.sum())
        if n_teams >= 2 and tot_pts > 0:
            shares = pts_arr / tot_pts
            hhi_raw = float(np.sum(shares ** 2))
            min_hhi = 1.0 / n_teams
            hhi_norm = float(np.clip((hhi_raw - min_hhi) / max(1.0 - min_hhi, 1e-9), 0.0, 1.0))
            pts_sorted = np.sort(pts_arr)[::-1]
            top4_share = float(pts_sorted[: min(4, n_teams)].sum() / tot_pts)
        else:
            hhi_raw, hhi_norm, top4_share = np.nan, np.nan, np.nan
        hhi_rows.append({
            "league_code": lg,
            "season_start_year": ssn,
            "teams_count": n_teams,
            "hhi_points": hhi_raw,
            "hhi_normalized": hhi_norm,
            "top4_points_share": top4_share,
        })
    hhi_df = pd.DataFrame(hhi_rows)
    dna = ls_agg.merge(hhi_df, on=["league_code", "season_start_year"], how="left")

    # 3. Enrich with Understat xG / PPDA / Deep, FOOTBALL EVENTOS, ESD SQLite, and FBRef 2023/24
    us_xg = load_understat_xg_league_season()
    ev_ls = load_football_eventos_league_season()
    esd_df = load_esd_tactical_by_league()
    fb_lg = load_fbref_2023_league_tactical()

    dna = dna.merge(us_xg, on=["league_code", "season_start_year"], how="left")
    dna = dna.merge(ev_ls, on=["league_code", "season_start_year"], how="left")
    dna = dna.merge(esd_df, on=["league_code", "season_start_year"], how="left")

    # League-level structural baselines from ESD & FBRef (for leagues without per-season optical stats)
    esd_base = esd_df.groupby("league_code", as_index=False)[
        ["esd_speed", "esd_passing_len", "esd_chance_passing", "esd_def_pressure", "esd_def_aggression"]
    ].mean()
    dna = dna.merge(esd_base, on="league_code", how="left", suffixes=("", "_lg_base"))
    for col in ("esd_speed", "esd_passing_len", "esd_chance_passing", "esd_def_pressure", "esd_def_aggression"):
        dna[col] = dna[col].fillna(dna[f"{col}_lg_base"])
        dna = dna.drop(columns=[f"{col}_lg_base"])

    dna = dna.merge(fb_lg, on="league_code", how="left")

    # Fill Opta metadata for all 38 active leagues
    dna["league_name"] = dna["league_code"].map(lambda c: opta_active.get(c, {}).get("league_name", c))
    dna["opta_rating"] = dna["league_code"].map(lambda c: float(opta_active[c]["overall"]) if c in opta_active else np.nan)
    dna["factor_vs_epl"] = dna["league_code"].map(lambda c: float(opta_active[c]["factor_vs_epl"]) if c in opta_active else np.nan)
    dna["is_opta_imputed"] = dna["league_code"].map(lambda c: bool(opta_active.get(c, {}).get("is_imputed", False)))

    # 4. Compute the 4 Normalized [0-100] Tactical DNA Indices using multi-source signal blending
    # Fill missing per-season fouls/cards from FOOTBALL EVENTOS where available
    fouls_eff = dna["fouls_per_match"].fillna(dna["ev_fouls_pg"])
    cards_eff = dna["weighted_cards_per_match"].fillna(dna["ev_cards_pg"])
    shots_eff = dna["shots_per_match"].fillna(dna["ev_shots_pg"])
    xga_eff = dna["avg_team_xga"].fillna(dna["goals_per_match"] * 0.5)

    def _blend_signals(weighted_series: list[tuple[pd.Series, float]]) -> pd.Series:
        num = pd.Series(0.0, index=dna.index, dtype="float64")
        den = pd.Series(0.0, index=dna.index, dtype="float64")
        for s, w in weighted_series:
            valid = s.notna()
            num = num + np.where(valid, s.fillna(0.0) * w, 0.0)
            den = den + np.where(valid, w, 0.0)
        res = np.where(den > 0, num / den, 50.0)
        return pd.Series(np.clip(res, 0.0, 100.0), index=dna.index, dtype="float64")

    # Index 1: physical_friction_index (fouls + cards + ESD aggression)
    dna["physical_friction_index"] = _blend_signals([
        (_robust_scale_0_100(fouls_eff), 0.45),
        (_robust_scale_0_100(cards_eff), 0.40),
        (_robust_scale_0_100(dna["esd_def_aggression"]), 0.15),
    ])

    # Index 2: pace_intensity_index (inverted PPDA + goals/match + shots/match + fast_breaks + ESD speed)
    dna["pace_intensity_index"] = _blend_signals([
        (_robust_scale_0_100(dna["avg_ppda"], invert=True), 0.30),
        (_robust_scale_0_100(dna["goals_per_match"]), 0.25),
        (_robust_scale_0_100(shots_eff), 0.20),
        (_robust_scale_0_100(dna["ev_fast_breaks_pg"]), 0.15),
        (_robust_scale_0_100(dna["esd_speed"]), 0.10),
    ])

    # Index 3: tactical_defensive_index (inverted xGA/goals + draw_rate + FBRef int+blocks + ESD def pressure)
    dna["tactical_defensive_index"] = _blend_signals([
        (_robust_scale_0_100(xga_eff, invert=True), 0.40),
        (_robust_scale_0_100(dna["draw_rate"]), 0.20),
        (_robust_scale_0_100(dna["fbref_def_int_blk_per90"]), 0.25),
        (_robust_scale_0_100(dna["esd_def_pressure"]), 0.15),
    ])

    # Index 4: technical_possession_index (FBRef pass% + PrgP + dribbles + shot accuracy + deep + short passing)
    dna["technical_possession_index"] = _blend_signals([
        (_robust_scale_0_100(dna["fbref_pass_cmp_pct"]), 0.25),
        (_robust_scale_0_100(dna["fbref_prgp_per90"]), 0.20),
        (_robust_scale_0_100(dna["fbref_dribbles_per90"]), 0.15),
        (_robust_scale_0_100(dna["shot_accuracy"]), 0.15),
        (_robust_scale_0_100(dna["avg_deep"]), 0.15),
        (_robust_scale_0_100(dna["esd_passing_len"], invert=True), 0.10),
    ])

    # Guarantee strictly 0..100 without NaNs on the 4 tactical indices
    for col in (
        "physical_friction_index",
        "pace_intensity_index",
        "tactical_defensive_index",
        "technical_possession_index",
    ):
        dna[col] = dna[col].fillna(50.0).clip(0.0, 100.0)

    dna["season_start_year"] = dna["season_start_year"].astype("int16")
    dna = dna.sort_values(["league_code", "season_start_year"], ascending=[True, False]).reset_index(drop=True)

    out_path = PROCESSED_DIR / "league_dna_360.parquet"
    mb = save_compact_parquet(dna, out_path)

    # Latest-season Top-5 EU DNA snapshot for summary metrics
    latest_t5 = (
        dna[dna["league_code"].isin(["E0", "SP1", "D1", "I1", "F1"])]
        .sort_values("season_start_year")
        .drop_duplicates("league_code", keep="last")[
            [
                "league_code", "season_start_year", "opta_rating", "hhi_normalized",
                "physical_friction_index", "pace_intensity_index",
                "tactical_defensive_index", "technical_possession_index",
            ]
        ]
        .to_dict(orient="records")
    )

    stats = {
        "rows": int(len(dna)),
        "cols": int(dna.shape[1]),
        "unique_leagues": int(dna["league_code"].nunique()),
        "season_min": int(dna["season_start_year"].min()),
        "season_max": int(dna["season_start_year"].max()),
        "size_mb": mb,
        "esd_rows_joined": int(dna["esd_speed"].notna().sum()),
        "fbref_rows_joined": int(dna["fbref_pass_cmp_pct"].notna().sum()),
        "eventos_rows_joined": int(dna["ev_matches"].notna().sum()),
        "latest_top5_snapshot": latest_t5,
    }
    return dna, stats


# ---------------------------------------------------------------------------
# STEP 3B: GOAT All Goals Laboratory (Conflict C8 resolved)
# ---------------------------------------------------------------------------
GOAT_COMP_FACTOR_MAP: dict[str, tuple[str, float]] = {
    "premier league": ("E0", 1.0000),
    "bundesliga": ("D1", 0.9429),
    "laliga": ("SP1", 0.9408),
    "serie a": ("I1", 0.9376),
    "ligue 1": ("F1", 0.9290),
    "série a": ("BRA", 0.9107),
    "liga portugal": ("P1", 0.8837),
    "ekstraklasa": ("POL", 0.8698),
    "mls": ("USA", 0.8687),
    "mls cup playoffs": ("USA", 0.8850),
    "saudi pro league": ("SAU", 0.8235),
    "uefa champions league": ("UCL", 1.0500),
    "europa league": ("UEL", 0.9100),
    "uefa cup": ("UEL", 0.9100),
    "europa league qualifying": ("UEL_Q", 0.8300),
    "uefa-cup qualifikation": ("UEL_Q", 0.8300),
    "uefa super cup": ("USC", 1.0200),
    "club world cup": ("CWC", 0.9200),
    "libertadores": ("LIB", 0.9000),
    "copa sudamericana": ("SUD", 0.8400),
    "recopa sudamericana": ("REC", 0.8600),
    "afc champions league": ("ACL", 0.8300),
    "afc champions league two": ("ACL2", 0.7800),
    "concacaf champions cup": ("CCC", 0.8400),
    "leagues cup": ("LCUP", 0.8500),
    "copa del rey": ("SP1_CUP", 0.9000),
    "supercopa": ("SP1_SC", 0.9600),
    "fa cup": ("E0_CUP", 0.9500),
    "efl cup": ("E0_LC", 0.9000),
    "dfb-pokal": ("D1_CUP", 0.9000),
    "dfl-supercup": ("D1_SC", 0.9500),
    "italy cup": ("I1_CUP", 0.9000),
    "supercoppa italiana": ("I1_SC", 0.9400),
    "coupe de france": ("F1_CUP", 0.8800),
    "coupe de la ligue": ("F1_LC", 0.8700),
    "trophée des champions": ("F1_SC", 0.9200),
    "copa do brasil": ("BRA_CUP", 0.8700),
    "campeonato paulista": ("BRA_EST", 0.8000),
    "paulistão a1 - fase final": ("BRA_EST", 0.8300),
    "king's cup": ("SAU_CUP", 0.8000),
    "saudi super cup": ("SAU_SC", 0.8200),
    "taca de portugal placard": ("P1_CUP", 0.8500),
    "sts polish cup": ("POL_CUP", 0.8200),
    "betclic 1 liga": ("POL2", 0.7600),
    "2ª b - grupo iii": ("ESP3", 0.7200),
}

NON_ASSIST_STRINGS = {
    "", "none", "nan", "not reported", "not applicable", "unassisted", "penalty", "solo run",
    "direct free kick", "own goal", "rebound", "-", "n/a", "no assist",
}


def parse_minute_int(val: Any) -> int:
    """Parse minute strings like '90+2', '45+1', '118' cleanly to integer."""
    s = str(val or "").strip().replace("'", "")
    m = re.match(r"^(\d+)\s*\+\s*(\d+)$", s)
    if m:
        return int(m.group(1)) + int(m.group(2))
    m2 = re.match(r"^(\d+)", s)
    return int(m2.group(1)) if m2 else 45


def build_goat_all_goals_360() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Consolidate the 2,630 verified club goals (2002-2026) of CR7, Messi, Lewandowski, and Neymar."""
    goat_dir = BASE_DIR / "Messi, Neymar, Ronaldo, Lewandowski All Goals"
    file_to_player = {
        "ronaldo.csv": "Cristiano Ronaldo",
        "messi.csv": "Lionel Messi",
        "lewandowski.csv": "Robert Lewandowski",
        "neymar.csv": "Neymar",
    }

    frames: list[pd.DataFrame] = []
    for fname, pname in file_to_player.items():
        df = pd.read_csv(goat_dir / fname, encoding="utf-8-sig", dtype=str)
        df["player"] = pname
        frames.append(df)

    raw = pd.concat(frames, ignore_index=True)

    # Clean whitespace on all text columns
    for col in ("Tournament", "Matchday", "Venue", "Club", "Opponent", "Result", "Position", "When Scored", "Goal Type", "Assist"):
        if col in raw.columns:
            raw[col] = raw[col].fillna("").astype(str).str.strip()

    # Parse dates robustly (zero 'Dec-13' Excel season corruption by deriving season strictly from Date)
    dt = pd.to_datetime(raw["Date"], errors="coerce", format="mixed")
    season_start = np.where(dt.dt.month >= 7, dt.dt.year, dt.dt.year - 1)
    season_label = [
        f"{int(y)}/{str(int(y) + 1)[-2:]}" if pd.notna(y) else "Unknown"
        for y in season_start
    ]

    # Clean Assist column (convert 'Not reported', 'Penalty', 'Solo run' -> None)
    assist_cleaned = [
        None if a.lower() in NON_ASSIST_STRINGS else a
        for a in raw["Assist"]
    ]
    is_assisted = [a is not None for a in assist_cleaned]

    # Clean Goal Type
    goal_type_clean = [
        "Unknown" if gt.lower() in ("", "not reported", "nan") else gt
        for gt in raw["Goal Type"]
    ]

    # Map competition -> canonical competition code & Opta factor
    comp_codes, opta_factors = [], []
    for comp in raw["Tournament"]:
        c_low = comp.lower().strip()
        if c_low in GOAT_COMP_FACTOR_MAP:
            code, fac = GOAT_COMP_FACTOR_MAP[c_low]
        elif "champions league" in c_low:
            code, fac = "UCL", 1.0500
        elif "super" in c_low:
            code, fac = "SCUP", 0.9200
        elif "cup" in c_low or "copa" in c_low or "coupe" in c_low or "pokal" in c_low:
            code, fac = "CUP", 0.8800
        else:
            code, fac = "OTHER", 0.8200
        comp_codes.append(code)
        opta_factors.append(fac)

    # Parse 'When Scored' + 'Venue' to tag opening / equalizer / go-ahead Clutch goals
    is_opening_list, is_equalizer_list, is_go_ahead_list, is_clutch_list = [], [], [], []
    for ws, ven in zip(raw["When Scored"], raw["Venue"]):
        m = re.match(r"^\s*(\d+)\s*[:\-]\s*(\d+)\s*$", ws)
        if not m:
            is_opening_list.append(False)
            is_equalizer_list.append(False)
            is_go_ahead_list.append(False)
            is_clutch_list.append(False)
            continue
        left_s, right_s = int(m.group(1)), int(m.group(2))
        is_home = ven.upper().startswith("H")
        team_after, opp_after = (left_s, right_s) if is_home else (right_s, left_s)
        team_before = max(0, team_after - 1)
        diff_before = team_before - opp_after
        diff_after = team_after - opp_after

        is_open = (team_before == 0) and (opp_after == 0) and (team_after == 1)
        is_eq = (diff_before == -1) and (diff_after == 0)
        is_ga = (diff_before == 0) and (diff_after == 1)
        is_opening_list.append(is_open)
        is_equalizer_list.append(is_eq)
        is_go_ahead_list.append(is_ga)
        is_clutch_list.append(is_open or is_eq or is_ga)

    minutes = [parse_minute_int(m) for m in raw["Minute"]]
    clutch_mult = [1.35 if c else 1.00 for c in is_clutch_list]
    goal_val = [round(f * cm, 4) for f, cm in zip(opta_factors, clutch_mult)]

    out = pd.DataFrame({
        "player": raw["player"].astype(str),
        "match_date": dt.dt.strftime("%Y-%m-%d"),
        "season_start_year": pd.Series(season_start, dtype="Int16"),
        "season_label": pd.Series(season_label, dtype="string"),
        "competition": raw["Tournament"].astype(str),
        "competition_code": pd.Series(comp_codes, dtype="string"),
        "matchday": raw["Matchday"].astype(str),
        "venue": raw["Venue"].astype(str),
        "club": raw["Club"].astype(str),
        "opponent": raw["Opponent"].astype(str),
        "final_result": raw["Result"].astype(str),
        "position": raw["Position"].astype(str),
        "minute": pd.Series(minutes, dtype="int16"),
        "score_when_scored": raw["When Scored"].astype(str),
        "goal_type": pd.Series(goal_type_clean, dtype="string"),
        "assist_player": pd.Series(assist_cleaned, dtype="string"),
        "is_assisted": pd.Series(is_assisted, dtype="bool"),
        "is_penalty": pd.Series([g.lower() == "penalty" for g in goal_type_clean], dtype="bool"),
        "is_opening_goal": pd.Series(is_opening_list, dtype="bool"),
        "is_equalizer": pd.Series(is_equalizer_list, dtype="bool"),
        "is_go_ahead": pd.Series(is_go_ahead_list, dtype="bool"),
        "is_clutch_goal": pd.Series(is_clutch_list, dtype="bool"),
        "opta_league_factor": pd.Series(opta_factors, dtype="float32"),
        "clutch_weighted_value": pd.Series(goal_val, dtype="float32"),
    })

    out_path = PROCESSED_DIR / "goat_all_goals_360.parquet"
    mb = save_compact_parquet(out, out_path)

    per_player = (
        out.groupby("player", as_index=False)
        .agg(
            total_goals=("minute", "size"),
            clutch_goals=("is_clutch_goal", "sum"),
            penalties=("is_penalty", "sum"),
            assisted_goals=("is_assisted", "sum"),
            avg_opta_factor=("opta_league_factor", "mean"),
            total_weighted_value=("clutch_weighted_value", "sum"),
        )
        .to_dict(orient="records")
    )
    for r in per_player:
        r["avg_opta_factor"] = round(float(r["avg_opta_factor"]), 4)
        r["total_weighted_value"] = round(float(r["total_weighted_value"]), 2)

    stats = {
        "rows": int(len(out)),
        "cols": int(out.shape[1]),
        "date_min": str(out["match_date"].min()),
        "date_max": str(out["match_date"].max()),
        "corrupted_dec13_count": int((out["season_label"] == "Dec-13").sum()),
        "unassisted_null_count": int(out["assist_player"].isna().sum()),
        "size_mb": mb,
        "by_player": per_player,
    }
    return out, stats


def compute_storage_audit() -> dict[str, Any]:
    """Audit total processed + models storage budget against <= 85.0 MB (and Phase 6/7 < 65 MB)."""
    proc_files = {
        p.name: round(p.stat().st_size / (1024 * 1024), 4)
        for p in sorted(PROCESSED_DIR.glob("*.parquet"))
    }
    proc_mb = round(sum(proc_files.values()), 2)
    models_mb = round(
        sum(p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file()) / (1024 * 1024),
        2,
    )
    total_mb = round(proc_mb + models_mb, 2)
    return {
        "processed_mb": proc_mb,
        "models_mb": models_mb,
        "total_combined_mb": total_mb,
        "phase10_limit_mb": 85.0,
        "phase6_7_compat_limit_mb": 65.0,
        "under_phase10_limit": total_mb <= 85.0,
        "under_phase6_7_limit": total_mb < 65.0,
        "parquet_sizes_mb": proc_files,
    }


def main() -> None:
    t0 = time.perf_counter()
    _, dna_stats = build_league_dna_360()
    _, goat_stats = build_goat_all_goals_360()
    storage = compute_storage_audit()

    step1 = json.loads((INTERIM_DIR / "phase10_step1_metrics.json").read_text(encoding="utf-8")) if (INTERIM_DIR / "phase10_step1_metrics.json").exists() else {}
    step2 = json.loads((INTERIM_DIR / "phase10_step2_metrics.json").read_text(encoding="utf-8")) if (INTERIM_DIR / "phase10_step2_metrics.json").exists() else {}

    consolidated = {
        "phase": "Phase 10 — Data Lakehouse Unificado v3.0 (1992-2026)",
        "step3_elapsed_seconds": round(time.perf_counter() - t0, 2),
        "storage_audit": storage,
        "step1_lakehouse_v3": step1,
        "step2_player_v3_master": step2,
        "step3_league_dna_360": dna_stats,
        "step3_goat_all_goals_360": goat_stats,
    }
    out_path = INTERIM_DIR / "phase10_metrics.json"
    out_path.write_text(json.dumps(consolidated, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Phase 10 Step 3 complete in {consolidated['step3_elapsed_seconds']}s -> {out_path.relative_to(PROJECT_ROOT)}")
    print(f"league_dna_360={dna_stats['rows']} rows ({dna_stats['unique_leagues']} leagues, {dna_stats['size_mb']} MB)")
    print(f"goat_all_goals_360={goat_stats['rows']} rows ({goat_stats['size_mb']} MB)")
    print(f"TOTAL STORAGE: processed={storage['processed_mb']} MB + models={storage['models_mb']} MB = {storage['total_combined_mb']} MB")


if __name__ == "__main__":
    main()
