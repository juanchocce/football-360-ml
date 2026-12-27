"""Phase 27: Strictly Separated Opponent Blocks (Top 5 / 6-10 / 11-15 / 16-20),
Separated Tournaments (Domestic League, UCL Group/League, UCL Knockouts, UEL/UECL,
Domestic Cups, Supercups), Exact Finals, Availability, Consistency & Clutch >=75' (G+A).

Generates:
  - data/processed/player_competitions_clutch_360.parquet (float32 + category + ZSTD-9)
  - data/interim/phase27_competitions_clutch_audit.json

Rules Enforced:
  - Read-only on base_informativa/, zero hardcoded OS paths.
  - NEVER merges opponent blocks A+B as sole output: strictly reports Top 5 (<=25%),
    6-10 (25-50%), 11-15 (50-75%), 16-20 (>75%) per 90 min.
  - Exact finals filter: round.str.strip().str.lower() == "final" (NEVER str.contains("Final")).
  - Tournament hierarchy weights: UCL KO (1.35) > UCL Group/League (1.20) > Domestic Top-5 (1.00)
    > Europa/Conference (0.90) > Domestic Cups (0.85) > Supercups (0.80).
"""

from __future__ import annotations

import json
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analytics.optimize_parquet_budget import save_optimized_parquet


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "base_informativa"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"

TM_DIR = BASE_DIR / "Football Data from Transfermarkt"

TOURNAMENT_WEIGHTS: dict[str, float] = {
    "ucl_ko": 1.35,
    "ucl_group": 1.20,
    "domestic_league": 1.00,
    "europa_conf": 0.90,
    "domestic_cup": 0.85,
    "supercup": 0.80,
}

SUPERCUP_IDS: set[str] = {
    "USC", "SUC", "SCI", "DFL", "GBCS", "FRCH", "NLSC", "BESC", "POSU", "RUSS", "KLUB", "UKRS",
}
EUROPA_CONF_IDS: set[str] = {"EL", "ELQ", "UCOL", "ECLQ"}
UCL_KNOCKOUT_TOKENS: tuple[str, ...] = (
    "last 16",
    "round of 16",
    "quarter-final",
    "semi-final",
    "intermediate stage",
    "knockout",
    "play-off",
    "playoff",
)


def classify_tm_tournament_bucket(
    comp_ids: pd.Series,
    comp_types: pd.Series,
    comp_subtypes: pd.Series,
    rounds: pd.Series,
) -> pd.Series:
    """Classify every Transfermarkt game into one of 6 strictly separated tournament buckets."""
    cid = comp_ids.astype(str).str.strip().str.upper()
    ctype = comp_types.astype(str).str.strip().str.lower()
    csub = comp_subtypes.astype(str).str.strip().str.lower()
    rnd = rounds.astype(str).str.strip().str.lower()

    is_exact_final = rnd == "final"
    is_ko_round = is_exact_final.copy()
    for tok in UCL_KNOCKOUT_TOKENS:
        is_ko_round = is_ko_round | rnd.str.contains(tok, regex=False, na=False)

    is_ucl_ko = (cid == "CL") & is_ko_round
    is_ucl_grp = (cid == "CL") & (~is_ko_round)
    is_uel = cid.isin(EUROPA_CONF_IDS) | csub.isin({"uefa_europa_league", "uefa_conference_league", "uefa_europa_league_qualifying", "uefa_conference_league_qualifying"})
    is_sup = cid.isin(SUPERCUP_IDS) | (csub == "domestic_super_cup") | (csub == "uefa_super_cup")
    is_cup = (ctype == "domestic_cup") | (csub == "domestic_cup")
    is_dom = (ctype == "domestic_league") | (csub == "first_tier")

    return pd.Series(
        np.select(
            [is_ucl_ko, is_ucl_grp, is_uel, is_sup, is_cup, is_dom],
            ["ucl_ko", "ucl_group", "europa_conf", "supercup", "domestic_cup", "domestic_league"],
            default="other",
        ),
        index=comp_ids.index,
        dtype="object",
    )


def _compute_tm_tournaments_and_clutch(
    tm_to_canon: dict[int, str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extract separated tournaments, exact finals, match consistency, and >=75' G+A clutch from TM."""
    comps = pd.read_csv(
        TM_DIR / "competitions.csv",
        usecols=["competition_id", "type", "sub_type"],
        encoding="utf-8-sig",
    )
    comp_type_map = comps.set_index("competition_id")["type"].to_dict()
    comp_sub_map = comps.set_index("competition_id")["sub_type"].to_dict()

    games = pd.read_csv(
        TM_DIR / "games.csv",
        usecols=[
            "game_id", "competition_id", "season", "round", "date",
            "home_club_id", "away_club_id", "home_club_goals", "away_club_goals",
        ],
        encoding="utf-8-sig",
        low_memory=False,
    )
    games["season"] = pd.to_numeric(games["season"], errors="coerce").astype("Int16")
    games["comp_type"] = games["competition_id"].map(comp_type_map).fillna("")
    games["comp_sub"] = games["competition_id"].map(comp_sub_map).fillna("")
    games["round_norm"] = games["round"].astype(str).str.strip().str.lower()
    games["is_exact_final"] = games["round_norm"] == "final"
    games["bucket"] = classify_tm_tournament_bucket(
        games["competition_id"], games["comp_type"], games["comp_sub"], games["round"]
    )

    game_meta = games[
        [
            "game_id", "competition_id", "season", "bucket", "is_exact_final",
            "home_club_id", "away_club_id", "home_club_goals", "away_club_goals",
        ]
    ].dropna(subset=["game_id", "season"]).drop_duplicates("game_id")

    # 1. Appearances -> separated tournament buckets + match-level consistency + defensive solidity
    apps = pd.read_csv(
        TM_DIR / "appearances.csv",
        usecols=["game_id", "player_id", "player_club_id", "minutes_played", "goals", "assists"],
        encoding="utf-8-sig",
        low_memory=False,
    )
    apps["tm_player_id"] = pd.to_numeric(apps["player_id"], errors="coerce").astype("Int32")
    apps["canon_player_id"] = apps["tm_player_id"].map(tm_to_canon)
    apps = apps.dropna(subset=["canon_player_id", "game_id"]).copy()
    apps["minutes_played"] = pd.to_numeric(apps["minutes_played"], errors="coerce").fillna(0).astype("int16")
    apps["goals"] = pd.to_numeric(apps["goals"], errors="coerce").fillna(0).astype("int16")
    apps["assists"] = pd.to_numeric(apps["assists"], errors="coerce").fillna(0).astype("int16")
    apps = apps.merge(game_meta, on="game_id", how="inner")
    apps["season_start_year"] = apps["season"].astype("int16")
    apps["ga"] = apps["goals"].astype("int32") + apps["assists"].astype("int32")

    # On-pitch defensive stats per TM player-season (for universal GK/DF solidity 2012-2025)
    apps_pos_min = apps[apps["minutes_played"] > 0].copy()
    is_home = apps_pos_min["player_club_id"] == apps_pos_min["home_club_id"]
    ga_match = np.where(
        is_home,
        pd.to_numeric(apps_pos_min["away_club_goals"], errors="coerce"),
        pd.to_numeric(apps_pos_min["home_club_goals"], errors="coerce"),
    )
    apps_pos_min["ga_on_pitch"] = ga_match * np.clip(apps_pos_min["minutes_played"].astype("float64") / 90.0, 0.0, 1.0)
    apps_pos_min["cs_q"] = (apps_pos_min["minutes_played"] >= 60).astype("int32")
    apps_pos_min["cs_hit_q"] = ((ga_match == 0) & (apps_pos_min["minutes_played"] >= 60)).astype("int32")
    apps_pos_min["cs_hit_any"] = (ga_match == 0).astype("int32")

    tm_def = (
        apps_pos_min.groupby(["canon_player_id", "season_start_year"], as_index=False)
        .agg(
            _ga_sum=("ga_on_pitch", "sum"),
            _m_sum=("minutes_played", "sum"),
            _cs_hq=("cs_hit_q", "sum"),
            _cs_q=("cs_q", "sum"),
            _cs_ha=("cs_hit_any", "sum"),
            _gms=("game_id", "count"),
        )
    )
    tm_def["tm_team_ga_90"] = np.where(tm_def["_m_sum"] > 0, tm_def["_ga_sum"] * 90.0 / tm_def["_m_sum"], np.nan)
    tm_def["tm_clean_sheet_rate"] = np.where(
        tm_def["_cs_q"] > 0,
        tm_def["_cs_hq"] / tm_def["_cs_q"],
        tm_def["_cs_ha"] / tm_def["_gms"].clip(lower=1),
    )
    tm_def = tm_def[["canon_player_id", "season_start_year", "tm_team_ga_90", "tm_clean_sheet_rate"]]

    # Match-to-match consistency (inverse variance of per-match G+A on appearances with >=30 min)
    app_c = apps[apps["minutes_played"] >= 30].copy()
    app_c["ga_match_90"] = app_c["ga"].astype("float64") * 90.0 / app_c["minutes_played"].clip(lower=30).astype("float64")
    tm_cons = (
        app_c.groupby(["canon_player_id", "season_start_year"], as_index=False)
        .agg(
            tm_games_played=("game_id", "nunique"),
            tm_ga_std=("ga_match_90", "std"),
            tm_ga_mean=("ga_match_90", "mean"),
        )
    )
    tm_cons["tm_consistency_index"] = np.where(
        tm_cons["tm_games_played"] >= 5,
        100.0 / (1.0 + tm_cons["tm_ga_std"].fillna(0.0)),
        np.nan,
    )

    # Separated tournament bucket aggregation
    b_agg = (
        apps[apps["bucket"].isin(TOURNAMENT_WEIGHTS.keys())]
        .groupby(["canon_player_id", "season_start_year", "bucket"], as_index=False)
        .agg(minutes=("minutes_played", "sum"), ga=("ga", "sum"), goals=("goals", "sum"), assists=("assists", "sum"))
    )
    piv_m = b_agg.pivot(index=["canon_player_id", "season_start_year"], columns="bucket", values="minutes").fillna(0)
    piv_ga = b_agg.pivot(index=["canon_player_id", "season_start_year"], columns="bucket", values="ga").fillna(0)

    tourn = pd.DataFrame(index=piv_m.index)
    col_map = {
        "domestic_league": "liga",
        "ucl_group": "ucl_group",
        "ucl_ko": "ucl_ko",
        "europa_conf": "uel_uecl",
        "domestic_cup": "domestic_cup",
        "supercup": "supercup",
    }
    weighted_ga_num = np.zeros(len(tourn), dtype="float64")
    weighted_min_den = np.zeros(len(tourn), dtype="float64")

    for bkey, suffix in col_map.items():
        m_arr = piv_m[bkey].to_numpy(dtype="float64") if bkey in piv_m.columns else np.zeros(len(tourn))
        ga_arr = piv_ga[bkey].to_numpy(dtype="float64") if bkey in piv_ga.columns else np.zeros(len(tourn))
        tourn[f"minutes_{suffix}"] = np.clip(m_arr, 0, 32000).astype("int16")
        tourn[f"ga_{suffix}"] = np.clip(ga_arr, 0, 32000).astype("int16")
        tourn[f"ga_90_{suffix}"] = np.where(m_arr > 0, ga_arr * 90.0 / np.where(m_arr > 0, m_arr, np.nan), np.nan)
        w = TOURNAMENT_WEIGHTS[bkey]
        weighted_ga_num += w * ga_arr
        weighted_min_den += m_arr

    tourn["tournament_hierarchy_ga_90"] = np.where(
        weighted_min_den > 0,
        weighted_ga_num * 90.0 / np.where(weighted_min_den > 0, weighted_min_den, np.nan),
        np.nan,
    )
    tourn = tourn.reset_index()
    tourn = tourn.merge(tm_cons[["canon_player_id", "season_start_year", "tm_games_played", "tm_consistency_index"]], on=["canon_player_id", "season_start_year"], how="left")

    # 2. Game Events -> Clutch >=75' Goals + Assists, Points Won Estimate & Exact Finals
    ev = pd.read_csv(
        TM_DIR / "game_events.csv",
        usecols=["game_id", "minute", "type", "club_id", "player_id", "player_assist_id"],
        encoding="utf-8-sig",
        low_memory=False,
    )
    ev = ev[ev["type"] == "Goals"].copy()
    ev["minute_num"] = pd.to_numeric(ev["minute"], errors="coerce").fillna(0)
    ev = ev.merge(game_meta, on="game_id", how="inner")
    ev["season_start_year"] = ev["season"].astype("int16")

    # Determine match score margin for scorer's club to estimate decisive clutch & points won
    h_g = pd.to_numeric(ev["home_club_goals"], errors="coerce")
    a_g = pd.to_numeric(ev["away_club_goals"], errors="coerce")
    club_is_home = ev["club_id"] == ev["home_club_id"]
    final_diff = np.where(club_is_home, h_g - a_g, a_g - h_g)
    ev["is_75plus"] = ev["minute_num"] >= 75
    # Decisive late contribution: minute >= 75 in match decided by <=1 goal (draw or 1-goal win)
    ev["is_decisive_75plus"] = ev["is_75plus"] & (np.abs(final_diff) <= 1) & (final_diff >= 0)
    # Points won contribution proxy: 2 pts for winning by 1 goal (split across goals if needed -> capped at 1.0/goal), 1 pt for draw
    ev["pts_est"] = np.where(
        (final_diff == 1) & ev["is_75plus"],
        1.5,
        np.where(
            final_diff == 1,
            0.75,
            np.where(
                (final_diff == 0) & ev["is_75plus"],
                1.0,
                np.where(final_diff == 0, 0.5, 0.0),
            ),
        ),
    )

    # Scorer side
    ev["scorer_canon"] = pd.to_numeric(ev["player_id"], errors="coerce").astype("Int32").map(tm_to_canon)
    ev["assist_canon"] = pd.to_numeric(ev["player_assist_id"], errors="coerce").astype("Int32").map(tm_to_canon)

    ev["is_ucl_final"] = ev["is_exact_final"] & (ev["competition_id"] == "CL")
    ev["is_dom_cup_final"] = ev["is_exact_final"] & (ev["bucket"] == "domestic_cup")

    sc_df = ev.dropna(subset=["scorer_canon"]).copy()
    sc_agg = (
        sc_df.groupby(["scorer_canon", "season_start_year"], as_index=False)
        .agg(
            clutch_goals_75plus=("is_75plus", "sum"),
            decisive_goals_75plus=("is_decisive_75plus", "sum"),
            tm_points_won_goals=("pts_est", "sum"),
            exact_final_goals=("is_exact_final", "sum"),
            goals_ucl_final=("is_ucl_final", "sum"),
            goals_domestic_cup_final=("is_dom_cup_final", "sum"),
        )
        .rename(columns={"scorer_canon": "canon_player_id"})
    )

    as_df = ev.dropna(subset=["assist_canon"]).copy()
    as_agg = (
        as_df.groupby(["assist_canon", "season_start_year"], as_index=False)
        .agg(
            clutch_assists_75plus=("is_75plus", "sum"),
            decisive_assists_75plus=("is_decisive_75plus", "sum"),
            tm_points_won_assists=("pts_est", "sum"),
            exact_final_assists=("is_exact_final", "sum"),
            assists_ucl_final=("is_ucl_final", "sum"),
            assists_domestic_cup_final=("is_dom_cup_final", "sum"),
        )
        .rename(columns={"assist_canon": "canon_player_id"})
    )
    as_agg["tm_points_won_assists"] = as_agg["tm_points_won_assists"] * 0.5

    clutch_tm = sc_agg.merge(as_agg, on=["canon_player_id", "season_start_year"], how="outer")
    for c in (
        "clutch_goals_75plus", "decisive_goals_75plus", "exact_final_goals", "goals_ucl_final", "goals_domestic_cup_final",
        "clutch_assists_75plus", "decisive_assists_75plus", "exact_final_assists", "assists_ucl_final", "assists_domestic_cup_final",
    ):
        clutch_tm[c] = clutch_tm[c].fillna(0).astype("int16")
    clutch_tm["tm_points_won_estimate"] = (
        clutch_tm["tm_points_won_goals"].fillna(0.0) + clutch_tm["tm_points_won_assists"].fillna(0.0)
    ).round(2)
    clutch_tm = clutch_tm.drop(columns=["tm_points_won_goals", "tm_points_won_assists"])

    return tourn, clutch_tm, tm_def


def _compute_top5_match_consistency(us_to_canon: dict[int, str]) -> pd.DataFrame:
    """Compute match-to-match consistency index from player_appearances_top5.parquet (2017-2025)."""
    pa = pd.read_parquet(
        PROCESSED_DIR / "player_appearances_top5.parquet",
        columns=["player_id", "season_start_year", "match_id", "minutes", "goals", "assists", "xg", "xa"],
    )
    pa["canon_player_id"] = pa["player_id"].map(us_to_canon)
    pa = pa.dropna(subset=["canon_player_id"])
    pa = pa[pa["minutes"] >= 30].copy()
    # Combine observed G+A + expected xG+xA per 90 for lower-noise match-by-match variance
    pa["prod_90"] = (
        0.5 * (pa["goals"].astype("float64") + pa["assists"].astype("float64"))
        + 0.5 * (pa["xg"].astype("float64") + pa["xa"].astype("float64"))
    ) * 90.0 / pa["minutes"].clip(lower=30).astype("float64")

    cons = (
        pa.groupby(["canon_player_id", "season_start_year"], as_index=False)
        .agg(
            us_games_30=("match_id", "nunique"),
            us_prod_std=("prod_90", "std"),
        )
    )
    cons["us_consistency_index"] = np.where(
        cons["us_games_30"] >= 5,
        100.0 / (1.0 + cons["us_prod_std"].fillna(0.0)),
        np.nan,
    )
    return cons[["canon_player_id", "season_start_year", "us_consistency_index"]]


def _compute_goat_pre2012_clutch() -> pd.DataFrame:
    """Rescue pre-2012 >=75' clutch goals for GOAT legends from goat_all_goals_360.parquet."""
    goat_path = PROCESSED_DIR / "goat_all_goals_360.parquet"
    if not goat_path.exists():
        return pd.DataFrame(columns=["canon_player_id", "season_start_year", "goat_goals_75plus"])
    gg = pd.read_parquet(goat_path, columns=["player", "season_start_year", "minute", "is_clutch_goal"])
    id_map = {
        "Cristiano Ronaldo": "US_2371",
        "Lionel Messi": "US_2097",
        "Robert Lewandowski": "US_227",
        "Neymar": "US_2099",
    }
    gg["canon_player_id"] = gg["player"].map(id_map)
    gg = gg.dropna(subset=["canon_player_id"]).copy()
    gg["min_num"] = pd.to_numeric(gg["minute"], errors="coerce").fillna(0)
    gg["is_75"] = gg["min_num"] >= 75
    agg = (
        gg.groupby(["canon_player_id", "season_start_year"], as_index=False)
        .agg(goat_goals_75plus=("is_75", "sum"))
    )
    agg["season_start_year"] = agg["season_start_year"].astype("int16")
    return agg


def build_competitions_and_clutch_360() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build player_competitions_clutch_360.parquet and enrich opponent_tier_splits_360 with explicit Top 5..16-20 cols."""
    t0 = time.perf_counter()

    dim = pd.read_parquet(
        PROCESSED_DIR / "dim_players.parquet",
        columns=["player_id", "understat_player_id", "tm_player_id", "player_name", "primary_position", "birth_date"],
    )
    us_to_canon = dim.dropna(subset=["understat_player_id"]).drop_duplicates("understat_player_id").set_index("understat_player_id")["player_id"].to_dict()
    tm_to_canon = dim.dropna(subset=["tm_player_id"]).drop_duplicates("tm_player_id").set_index("tm_player_id")["player_id"].to_dict()

    # Phase 36 (v7.4.1) fix: reconcile unlinked US_* <-> TM_* pairs sharing exact birth_date + >=2 normalized name tokens
    # (e.g., US_3423 "Kylian Mbappe-Lottin" <-> TM_342229 "Kylian Mbappé", birth_date=1998-12-20).
    def _name_tokens(s: Any) -> set[str]:
        txt = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii").lower()
        return set(re.sub(r"[^a-z0-9]+", " ", txt).split())

    us_unlinked = dim[dim["understat_player_id"].notna() & dim["tm_player_id"].isna() & dim["birth_date"].notna()].copy()
    tm_unlinked = dim[dim["tm_player_id"].notna() & dim["understat_player_id"].isna() & dim["birth_date"].notna()].copy()
    dob_pairs = us_unlinked.merge(tm_unlinked, on="birth_date", suffixes=("_us", "_tm"))
    remapped_tm_pids: set[str] = set()
    us_to_tm_override: dict[str, int] = {}
    for row_p in dob_pairs.to_dict(orient="records"):
        if len(_name_tokens(row_p["player_name_us"]) & _name_tokens(row_p["player_name_tm"])) >= 2:
            tm_id_i = int(row_p["tm_player_id_tm"])
            us_pid_s = str(row_p["player_id_us"])
            tm_pid_s = str(row_p["player_id_tm"])
            tm_to_canon[tm_id_i] = us_pid_s
            remapped_tm_pids.add(tm_pid_s)
            us_to_tm_override[us_pid_s] = tm_id_i

    # Load opponent_tier_splits_360 (exact per-block A=Top5, B=6-10, C=11-15, D=16-20)
    ot = pd.read_parquet(PROCESSED_DIR / "opponent_tier_splits_360.parquet")

    # Add explicit non-merged opponent block columns to opponent_tier_splits_360.parquet (preserving all Phase 19 columns)
    ot["npg_a_90_vs_top5"] = ot["npg_a_90_vs_A"].astype("float32")
    ot["npg_a_90_vs_6_10"] = ot["npg_a_90_vs_B"].astype("float32")
    ot["npg_a_90_vs_11_15"] = ot["npg_a_90_vs_C"].astype("float32")
    ot["npg_a_90_vs_16_20"] = ot["npg_a_90_vs_D"].astype("float32")
    ot_mb, _ = save_optimized_parquet(ot, PROCESSED_DIR / "opponent_tier_splits_360.parquet")

    # Extract TM tournaments, exact finals, clutch >=75' (G+A), consistency, defensive solidity
    tourn_df, clutch_tm, tm_def = _compute_tm_tournaments_and_clutch(tm_to_canon)
    us_cons = _compute_top5_match_consistency(us_to_canon)
    goat_pre = _compute_goat_pre2012_clutch()

    # Load player_seasons_360 for domestic availability & points_won_estimate (2014-2025 Top-5)
    ps = pd.read_parquet(
        PROCESSED_DIR / "player_seasons_360.parquet",
        columns=["player_id", "season_start_year", "league_code", "team_id", "matches_played", "minutes", "points_won_estimate"],
    )
    ps["canon_player_id"] = ps["player_id"].map(us_to_canon)
    ps_agg = (
        ps.dropna(subset=["canon_player_id"])
        .groupby(["canon_player_id", "season_start_year"], as_index=False)
        .agg(
            ps_matches_played=("matches_played", "sum"),
            ps_minutes=("minutes", "sum"),
            ps_points_won=("points_won_estimate", "sum"),
            ps_league=("league_code", "first"),
        )
    )

    # League max matches per season from club_seasons_360 for exact availability denominator
    cs = pd.read_parquet(
        PROCESSED_DIR / "club_seasons_360.parquet",
        columns=["league_code", "season_start_year", "matches_played"],
    )
    lg_matches_map = (
        cs.groupby(["league_code", "season_start_year"])["matches_played"]
        .median()
        .clip(lower=18, upper=46)
        .to_dict()
    )

    # Master spine: union of opponent_tier_splits_360 and TM tournaments (2002-2025)
    base = ot[
        [
            "player_id", "understat_player_id", "tm_player_id", "player",
            "season_start_year", "season_label", "league_code", "primary_position",
            "minutes_total",
            "minutes_vs_A", "npg_a_90_vs_top5",
            "minutes_vs_B", "npg_a_90_vs_6_10",
            "minutes_vs_C", "npg_a_90_vs_11_15",
            "minutes_vs_D", "npg_a_90_vs_16_20",
        ]
    ].rename(
        columns={
            "player_id": "canon_player_id",
            "minutes_vs_A": "minutes_vs_top5",
            "minutes_vs_B": "minutes_vs_6_10",
            "minutes_vs_C": "minutes_vs_11_15",
            "minutes_vs_D": "minutes_vs_16_20",
        }
    ).copy()

    base = base[~base["canon_player_id"].isin(remapped_tm_pids)].copy()
    if us_to_tm_override:
        for us_pid_s, tm_id_i in us_to_tm_override.items():
            mask_ov = (base["canon_player_id"] == us_pid_s) & base["tm_player_id"].isna()
            base.loc[mask_ov, "tm_player_id"] = tm_id_i

    df = base.merge(tourn_df, on=["canon_player_id", "season_start_year"], how="left")
    df = df.merge(clutch_tm, on=["canon_player_id", "season_start_year"], how="left")
    df = df.merge(tm_def, on=["canon_player_id", "season_start_year"], how="left")
    df = df.merge(us_cons, on=["canon_player_id", "season_start_year"], how="left")
    df = df.merge(ps_agg, on=["canon_player_id", "season_start_year"], how="left")
    df = df.merge(goat_pre, on=["canon_player_id", "season_start_year"], how="left")

    # Fill integer tournament/clutch columns cleanly with 0
    zero_int_cols = [
        "minutes_liga", "ga_liga", "minutes_ucl_group", "ga_ucl_group",
        "minutes_ucl_ko", "ga_ucl_ko", "minutes_uel_uecl", "ga_uel_uecl",
        "minutes_domestic_cup", "ga_domestic_cup", "minutes_supercup", "ga_supercup",
        "clutch_goals_75plus", "decisive_goals_75plus", "clutch_assists_75plus", "decisive_assists_75plus",
        "exact_final_goals", "exact_final_assists", "goals_ucl_final", "assists_ucl_final",
        "goals_domestic_cup_final", "assists_domestic_cup_final",
    ]
    for c in zero_int_cols:
        df[c] = df[c].fillna(0).astype("int16")

    # Rescue pre-2012 GOAT >=75' clutch goals when TM game_events has 0
    pre12_rescue = (df["season_start_year"] < 2012) & (df["clutch_goals_75plus"] == 0) & (df["goat_goals_75plus"].fillna(0) > 0)
    df.loc[pre12_rescue, "clutch_goals_75plus"] = df.loc[pre12_rescue, "goat_goals_75plus"].astype("int16")

    # Composite clutch >=75' (Goals + Assists) & per-90 rate
    df["clutch_ga_75plus"] = (df["clutch_goals_75plus"].astype("int32") + df["clutch_assists_75plus"].astype("int32")).astype("int16")
    mins_eff = np.maximum(df["minutes_total"].astype("float64"), df["ps_minutes"].fillna(0.0).astype("float64")).clip(lower=1.0)
    df["clutch_ga_75plus_90"] = (df["clutch_ga_75plus"].astype("float64") * 90.0 / mins_eff).round(3).astype("float32")

    # Unified points_won_estimate (prefer exact match-level Top-5 ps_points_won, fallback TM estimate)
    df["points_won_estimate"] = df["ps_points_won"].fillna(df["tm_points_won_estimate"]).fillna(0.0).round(2).astype("float32")

    # Availability %: league matches played / league schedule matches (capped at 100%)
    lg_denom = pd.Series(
        [lg_matches_map.get((str(lg), int(ssn)), 38.0 if str(lg) in {"E0", "SP1", "I1", "F1"} else 34.0)
         for lg, ssn in zip(df["league_code"], df["season_start_year"])],
        index=df.index,
        dtype="float64",
    )
    pj_est = df["ps_matches_played"].fillna(df["tm_games_played"]).fillna(np.ceil(df["minutes_total"] / 78.0))
    df["availability_pct"] = np.clip(pj_est.astype("float64") / lg_denom * 100.0, 0.0, 100.0).round(1).astype("float32")

    # Consistency index (prefer Top-5 xG+G+A match consistency, fallback TM G+A match consistency)
    df["consistency_index"] = df["us_consistency_index"].fillna(df["tm_consistency_index"]).round(2).astype("float32")

    # Clean final schema
    drop_aux = ["ps_matches_played", "ps_minutes", "ps_points_won", "ps_league", "tm_games_played", "tm_consistency_index", "us_consistency_index", "tm_points_won_estimate", "goat_goals_75plus"]
    df = df.drop(columns=[c for c in drop_aux if c in df.columns])
    df = df.rename(columns={"canon_player_id": "player_id"})

    for c in (
        "ga_90_liga", "ga_90_ucl_group", "ga_90_ucl_ko", "ga_90_uel_uecl",
        "ga_90_domestic_cup", "ga_90_supercup", "tournament_hierarchy_ga_90",
        "tm_team_ga_90", "tm_clean_sheet_rate",
    ):
        if c in df.columns:
            df[c] = df[c].round(3).astype("float32")

    out_path = PROCESSED_DIR / "player_competitions_clutch_360.parquet"
    size_mb, _ = save_optimized_parquet(df, out_path)

    # Validation report on CR7, Messi, Jude Bellingham 2023/24, Gareth Bale
    def _case_summary(pid_val: str, season_filter: int | None = None) -> dict[str, Any]:
        sub = df[df["player_id"] == pid_val]
        if season_filter is not None:
            sub = sub[sub["season_start_year"] == season_filter]
        if sub.empty:
            return {"found": False}
        return {
            "found": True,
            "seasons": int(len(sub)),
            "availability_pct_mean": round(float(sub["availability_pct"].mean()), 1),
            "consistency_index_mean": round(float(sub["consistency_index"].dropna().mean()), 2) if sub["consistency_index"].notna().any() else None,
            "clutch_goals_75plus": int(sub["clutch_goals_75plus"].sum()),
            "clutch_assists_75plus": int(sub["clutch_assists_75plus"].sum()),
            "clutch_ga_75plus": int(sub["clutch_ga_75plus"].sum()),
            "points_won_estimate": round(float(sub["points_won_estimate"].sum()), 2),
            "exact_final_goals": int(sub["exact_final_goals"].sum()),
            "exact_final_assists": int(sub["exact_final_assists"].sum()),
            "goals_ucl_final": int(sub["goals_ucl_final"].sum()),
            "assists_ucl_final": int(sub["assists_ucl_final"].sum()),
            "ga_ucl_ko": int(sub["ga_ucl_ko"].sum()),
            "ga_ucl_group": int(sub["ga_ucl_group"].sum()),
            "ga_liga": int(sub["ga_liga"].sum()),
            "ga_domestic_cup": int(sub["ga_domestic_cup"].sum()),
            "ga_supercup": int(sub["ga_supercup"].sum()),
            "npg_a_90_vs_top5_mean": round(float(sub["npg_a_90_vs_top5"].dropna().mean()), 3) if sub["npg_a_90_vs_top5"].notna().any() else None,
            "npg_a_90_vs_6_10_mean": round(float(sub["npg_a_90_vs_6_10"].dropna().mean()), 3) if sub["npg_a_90_vs_6_10"].notna().any() else None,
            "npg_a_90_vs_11_15_mean": round(float(sub["npg_a_90_vs_11_15"].dropna().mean()), 3) if sub["npg_a_90_vs_11_15"].notna().any() else None,
            "npg_a_90_vs_16_20_mean": round(float(sub["npg_a_90_vs_16_20"].dropna().mean()), 3) if sub["npg_a_90_vs_16_20"].notna().any() else None,
        }

    # Resolve canonical IDs for Bellingham and Bale
    bell_pid = dim.loc[dim["tm_player_id"] == 581678, "player_id"].iloc[0] if (dim["tm_player_id"] == 581678).any() else ""
    bale_pid = dim.loc[dim["tm_player_id"] == 39381, "player_id"].iloc[0] if (dim["tm_player_id"] == 39381).any() else ""

    audit = {
        "phase": 27,
        "artifact": "player_competitions_clutch_360.parquet",
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "size_mb": size_mb,
        "opponent_tier_splits_size_mb": ot_mb,
        "rows_with_ucl_ko": int((df["minutes_ucl_ko"] > 0).sum()),
        "rows_with_ucl_group": int((df["minutes_ucl_group"] > 0).sum()),
        "rows_with_uel_uecl": int((df["minutes_uel_uecl"] > 0).sum()),
        "rows_with_domestic_cup": int((df["minutes_domestic_cup"] > 0).sum()),
        "rows_with_supercup": int((df["minutes_supercup"] > 0).sum()),
        "rows_with_clutch_ga_75plus": int((df["clutch_ga_75plus"] > 0).sum()),
        "rows_with_consistency": int(df["consistency_index"].notna().sum()),
        "validation_cases": {
            "Cristiano Ronaldo (career)": _case_summary("US_2371"),
            "Lionel Messi (career)": _case_summary("US_2097"),
            "Jude Bellingham (2023/24)": _case_summary(bell_pid, season_filter=2023),
            "Gareth Bale (career)": _case_summary(bale_pid),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (INTERIM_DIR / "phase27_competitions_clutch_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return df, audit


def main() -> None:
    _, audit = build_competitions_and_clutch_360()
    print(
        f"[Phase 27 Comps & Clutch] rows={audit['rows']:,} | cols={audit['cols']} | "
        f"size={audit['size_mb']:.3f} MB | elapsed={audit['elapsed_sec']}s"
    )
    print(
        f"  UCL KO rows={audit['rows_with_ucl_ko']:,} | UCL Group={audit['rows_with_ucl_group']:,} | "
        f"UEL/UECL={audit['rows_with_uel_uecl']:,} | Cups={audit['rows_with_domestic_cup']:,} | "
        f"Supercups={audit['rows_with_supercup']:,}"
    )
    for nm, stats in audit["validation_cases"].items():
        print(f"  CASE {nm}: {stats}")


if __name__ == "__main__":
    main()
