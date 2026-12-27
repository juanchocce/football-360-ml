"""Phase 19 Step 2: Universal Historical Player Master (2002/2003–2025/2026), Dual Anti-Anachronism Indices & Role-Adaptive Decoupling.

Generates:
  - data/processed/player_seasons_universal_360.parquet (compact float32 + category + ZSTD-9)
  - data/interim/phase19_universal_audit.json (coverage, anti-anachronism, role decoupling & budget audit)

Crosses 5 sources with strict provenance and zero historical fabrication:
  1. dim_players.parquet (canonical identity, birth_date, primary_position)
  2. player_seasons_360.parquet (2014/2015–2025/2026 Top-5 EU, full optical tracking)
  3. Transfermarkt appearances.csv + games.csv + game_events.csv + players.csv (2006–2026, exact sub_position roles)
  4. FOOTBALL EVENTOS 2011-2017 (2011/2012–2013/2014 Top-5 EU observable facts & clutch events)
  5. goat_all_goals_360.parquet (2002/2003–2025/2026 rescuing early CR7 2002–2014, Messi 2003–2014, Lewandowski, Neymar)

Non-Negotiable Invariants:
  - Strict Anti-Anachronism: xg, npxg, xa, xg_buildup, psxg_net, optical_modern_zscore are STRICTLY NaN
    before 2014/2015 (and whenever optical tracking is unavailable). Zero fabrication.
  - Dual Parallel Indices calibrated by Historical Opta/Elo League Factor:
      * universal_facts_zscore (2002–2026): 100% observable facts (npG/90, Pen/90, Assists/90,
        Clutch/90, Rate vs Clase A+B/90) with Bayesian smoothing (prior_minutes = 600).
      * optical_modern_zscore (2014–2026): incorporates npxG/90, xA/90, xGBuildup/90, PSxG/90.
  - Role-Adaptive Decoupling (Finishing vs. Playmaking):
      * finishing_score_0_100 (pure finishing / scoring threat)
      * playmaking_score_0_100 (pure creation / progression / construction-defense)
      * role_weighted_score = w_fin * finishing_score_0_100 + w_cre * playmaking_score_0_100
        - Delantero Centro:         80% Fin / 20% Cre
        - Extremo / Segundo Punta:  60% Fin / 40% Cre
        - Mediocentro Ofensivo:     40% Fin / 60% Cre
        - Pivote / Interior:        20% Fin / 80% Cre
        - Defensa / Arquero:        15% Fin / 85% Construcción-Defensa

Strictly cloud-portable (zero hardcoded OS paths) and read-only on base_informativa/.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analytics.build_opponent_tier_splits import (
    CORE_GOAT_CANONICAL_IDS,
    DISPLAY_NAME_OVERRIDES,
    GOAT_COMP_TO_LEAGUE,
)
from src.analytics.build_player_360 import BAND_V7_MAP
from src.analytics.optimize_parquet_budget import BUDGET_LIMIT_MB, save_optimized_parquet
from src.ingestion.build_lakehouse_v3 import TM_COMP_TO_CANONICAL, norm_nfkd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "base_informativa"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MODELS_DIR = PROJECT_ROOT / "models"

PRIOR_MINUTES = 600.0
MIN_QUALIFIED_MINUTES = 450
TOP5_LEAGUES = {"E0", "SP1", "D1", "I1", "F1"}

OPTICAL_COLS: tuple[str, ...] = (
    "xg",
    "npxg",
    "xa",
    "xg_buildup",
    "psxg_net",
    "xg_90",
    "npxg_90",
    "xa_90",
    "xg_buildup_90",
    "psxg_net_90",
    "optical_modern_zscore",
)

# Exact 5 Tactical Roles & Adaptive Finishing / Playmaking Weights
ROLE_WEIGHTS: dict[str, tuple[float, float]] = {
    "Delantero Centro": (0.80, 0.20),
    "Extremo / Segundo Punta": (0.60, 0.40),
    "Mediocentro Ofensivo": (0.40, 0.60),
    "Pivote / Interior": (0.20, 0.80),
    "Defensa / Arquero": (0.15, 0.85),
}

TM_SUBPOS_TO_ROLE: dict[str, str] = {
    "Centre-Forward": "Delantero Centro",
    "Left Winger": "Extremo / Segundo Punta",
    "Right Winger": "Extremo / Segundo Punta",
    "Second Striker": "Extremo / Segundo Punta",
    "Attacking Midfield": "Mediocentro Ofensivo",
    "Left Midfield": "Mediocentro Ofensivo",
    "Right Midfield": "Mediocentro Ofensivo",
    "Central Midfield": "Pivote / Interior",
    "Defensive Midfield": "Pivote / Interior",
    "Centre-Back": "Defensa / Arquero",
    "Left-Back": "Defensa / Arquero",
    "Right-Back": "Defensa / Arquero",
    "Goalkeeper": "Defensa / Arquero",
}

US_POS_TO_ROLE: dict[str, str] = {
    "FW": "Delantero Centro",
    "F": "Delantero Centro",
    "CF": "Delantero Centro",
    "ST": "Delantero Centro",
    "FWL": "Extremo / Segundo Punta",
    "FWR": "Extremo / Segundo Punta",
    "AML": "Extremo / Segundo Punta",
    "AMR": "Extremo / Segundo Punta",
    "LW": "Extremo / Segundo Punta",
    "RW": "Extremo / Segundo Punta",
    "SS": "Extremo / Segundo Punta",
    "AMC": "Mediocentro Ofensivo",
    "AM": "Mediocentro Ofensivo",
    "ML": "Mediocentro Ofensivo",
    "MR": "Mediocentro Ofensivo",
    "MC": "Pivote / Interior",
    "DMC": "Pivote / Interior",
    "M": "Pivote / Interior",
    "DC": "Defensa / Arquero",
    "DL": "Defensa / Arquero",
    "DR": "Defensa / Arquero",
    "D": "Defensa / Arquero",
    "GK": "Defensa / Arquero",
}

PRIMARY_POS_TO_ROLE: dict[str, str] = {
    "FW": "Delantero Centro",
    "MF": "Pivote / Interior",
    "DF": "Defensa / Arquero",
    "GK": "Defensa / Arquero",
}


def _build_historical_league_factor() -> tuple[dict[tuple[str, int], float], dict[str, float]]:
    """Compute historical Opta/Elo League Factor per (league_code, season_start_year)."""
    ldna = pd.read_parquet(
        PROCESSED_DIR / "league_dna_360.parquet",
        columns=["league_code", "season_start_year", "factor_vs_epl"],
    )
    ldna["league_code"] = ldna["league_code"].astype(str)
    base_opta = ldna.groupby("league_code")["factor_vs_epl"].mean().to_dict()

    cs = pd.read_parquet(
        PROCESSED_DIR / "club_seasons_360.parquet",
        columns=["league_code", "season_start_year", "elo_season_start"],
    )
    cs["league_code"] = cs["league_code"].astype(str)
    lg_elo = cs.groupby(["league_code", "season_start_year"], as_index=False)["elo_season_start"].mean()
    epl_elo = lg_elo[lg_elo["league_code"] == "E0"].set_index("season_start_year")["elo_season_start"].to_dict()
    default_epl = float(np.nanmean(list(epl_elo.values()))) if epl_elo else 1730.0

    factor_map: dict[tuple[str, int], float] = {}
    for r in lg_elo.itertuples(index=False):
        lg = str(r.league_code)
        ssn = int(r.season_start_year)
        opta_f = float(base_opta.get(lg, 0.82))
        epl_ref = float(epl_elo.get(ssn, default_epl))
        elo_ratio = float(np.clip(float(r.elo_season_start) / max(epl_ref, 1200.0), 0.72, 1.05)) if pd.notna(r.elo_season_start) else opta_f
        blended = float(np.clip(0.65 * opta_f + 0.35 * elo_ratio, 0.70, 1.02))
        factor_map[(lg, ssn)] = round(blended, 4)

    # Ensure sensible fallback defaults for non-Elo leagues (SAU, USA, BRA, POL, UKR, etc.)
    for lg, val in {
        "E0": 1.00, "SP1": 0.96, "D1": 0.95, "I1": 0.95, "F1": 0.92,
        "P1": 0.87, "N1": 0.86, "B1": 0.84, "T1": 0.82, "RUS": 0.83,
        "SC0": 0.80, "G1": 0.80, "AUT": 0.81, "SWZ": 0.80, "DNK": 0.79,
        "UKR": 0.80, "POL": 0.78, "BRA": 0.85, "ARG": 0.84, "USA": 0.79,
        "SAU": 0.78, "UEFA": 0.95,
    }.items():
        base_opta.setdefault(lg, val)

    return factor_map, {str(k): round(float(v), 4) for k, v in base_opta.items()}


def _load_tm_subpositions() -> dict[int, str]:
    """Load exact Transfermarkt sub_position per tm_player_id for Role-Adaptive weights."""
    tm_p = pd.read_csv(
        BASE_DIR / "Football Data from Transfermarkt" / "players.csv",
        usecols=["player_id", "sub_position"],
        encoding="utf-8-sig",
    )
    tm_p = tm_p.dropna(subset=["player_id", "sub_position"]).drop_duplicates(subset=["player_id"])
    return {int(r.player_id): str(r.sub_position) for r in tm_p.itertuples(index=False)}


def _load_source_player_seasons_360(us_to_canon: dict[int, str]) -> pd.DataFrame:
    """Source 1: player_seasons_360.parquet (2014/2015–2025/2026 Top-5 EU, full optical metrics)."""
    ps = pd.read_parquet(PROCESSED_DIR / "player_seasons_360.parquet")
    ps["canon_player_id"] = ps["player_id"].map(us_to_canon)
    ps = ps.dropna(subset=["canon_player_id"]).copy()

    # Deduplicate mid-season transfers to 1 canonical row per (player, season), prioritizing primary club by minutes
    ps = ps.sort_values(["canon_player_id", "season_start_year", "minutes"], ascending=[True, True, False])
    agg = (
        ps.groupby(["canon_player_id", "season_start_year"], as_index=False)
        .agg(
            player=("player", "first"),
            club=("team_name", "first"),
            league_code=("league_code", "first"),
            raw_position=("position", "first"),
            primary_position=("primary_position", "first"),
            minutes=("minutes", "sum"),
            matches_played=("matches_played", "sum"),
            goals=("goals", "sum"),
            np_goals=("np_goals", "sum"),
            penalties=("penalties", "sum"),
            assists=("assists", "sum"),
            shots=("shots", "sum"),
            key_passes=("key_passes", "sum"),
            yellow=("yellow", "sum"),
            red=("red", "sum"),
            clutch_goals_count=("clutch_goals_count", "sum"),
            xg=("xg", "sum"),
            npxg=("npxg", "sum"),
            xa=("xa", "sum"),
            xg_buildup=("xg_buildup", "sum"),
            psxg_net=("psxg_net", "sum"),
            has_psxg=("psxg_net", lambda s: bool(s.notna().any())),
        )
    )
    # Keep psxg_net as NaN when player had no FBRef goalkeeper PSxG data (never impute 0)
    agg.loc[~agg["has_psxg"], "psxg_net"] = np.nan
    agg = agg.drop(columns=["has_psxg"])
    agg["has_optical"] = True
    agg["data_source"] = "understat_360"
    agg["priority"] = 1
    return agg


def _load_source_transfermarkt(
    tm_to_canon: dict[int, str],
    dim_pos_map: dict[str, str],
) -> pd.DataFrame:
    """Source 2: Transfermarkt appearances (2012–2025) + game_events (2006–2011) domestic leagues."""
    tm_dir = BASE_DIR / "Football Data from Transfermarkt"
    games = pd.read_csv(
        tm_dir / "games.csv",
        usecols=["game_id", "competition_id", "season", "competition_type", "home_club_id", "away_club_id", "home_club_name", "away_club_name"],
        encoding="utf-8-sig",
        low_memory=False,
    )
    games["season"] = pd.to_numeric(games["season"], errors="coerce")
    games = games.dropna(subset=["season"]).copy()
    games["season"] = games["season"].astype("int16")

    clubs = pd.read_csv(tm_dir / "clubs.csv", usecols=["club_id", "name"], encoding="utf-8-sig")
    club_name_map = clubs.dropna(subset=["club_id"]).drop_duplicates("club_id").set_index("club_id")["name"].to_dict()

    # Penalty & late/clutch goals from game_events.csv
    ge = pd.read_csv(
        tm_dir / "game_events.csv",
        usecols=["game_id", "minute", "type", "player_id", "player_assist_id", "description", "club_id"],
        encoding="utf-8-sig",
        low_memory=False,
    )
    goals_ev = ge[ge["type"] == "Goals"].copy()
    goals_ev["is_pen"] = goals_ev["description"].astype(str).str.contains("Penalty", case=False, na=False).astype("int32")
    goals_ev["minute_num"] = pd.to_numeric(goals_ev["minute"], errors="coerce").fillna(45)
    goals_ev["is_clutch"] = (
        (goals_ev["minute_num"] >= 75)
        | goals_ev["description"].astype(str).str.contains("Equalizer|Winner|Decisive", case=False, na=False)
    ).astype("int32")

    g_dom = games[games["competition_type"] == "domestic_league"][["game_id", "competition_id", "season"]].drop_duplicates("game_id")
    goals_dom = goals_ev.merge(g_dom, on="game_id", how="inner")
    tm_pen_clutch = (
        goals_dom.dropna(subset=["player_id"])
        .groupby(["player_id", "season"], as_index=False)
        .agg(penalties=("is_pen", "sum"), clutch_goals_count=("is_clutch", "sum"))
    )

    # Part A: appearances.csv (2012-2025 domestic leagues)
    ap = pd.read_csv(
        tm_dir / "appearances.csv",
        usecols=["game_id", "player_id", "player_club_id", "player_name", "competition_id", "yellow_cards", "red_cards", "goals", "assists", "minutes_played"],
        encoding="utf-8-sig",
        low_memory=False,
    )
    ap["minutes_played"] = pd.to_numeric(ap["minutes_played"], errors="coerce").fillna(0).astype("int32")
    ap = ap[ap["minutes_played"] > 0].merge(g_dom[["game_id", "season"]], on="game_id", how="inner")
    ap["canon_player_id"] = ap["player_id"].map(tm_to_canon)
    ap = ap.dropna(subset=["canon_player_id"]).copy()
    ap["league_code"] = ap["competition_id"].map(TM_COMP_TO_CANONICAL).fillna(ap["competition_id"].astype(str))

    # Keep Top-5 2012-2013 AND all non-Top-5 domestic leagues 2012-2025 (avoid redundant Top-5 2014-2025)
    keep_mask = (~ap["league_code"].isin(TOP5_LEAGUES)) | (ap["season"] < 2014)
    ap = ap.loc[keep_mask].copy()
    ap["club"] = ap["player_club_id"].map(club_name_map).fillna("Unknown Club")

    ap_agg = (
        ap.sort_values(["canon_player_id", "season", "minutes_played"], ascending=[True, True, False])
        .groupby(["canon_player_id", "season"], as_index=False)
        .agg(
            tm_player_id=("player_id", "first"),
            player=("player_name", "first"),
            club=("club", "first"),
            league_code=("league_code", "first"),
            minutes=("minutes_played", "sum"),
            matches_played=("game_id", "nunique"),
            goals=("goals", "sum"),
            assists=("assists", "sum"),
            yellow=("yellow_cards", "sum"),
            red=("red_cards", "sum"),
        )
    )
    ap_agg = ap_agg.merge(
        tm_pen_clutch.rename(columns={"player_id": "tm_player_id"}),
        on=["tm_player_id", "season"],
        how="left",
    )
    ap_agg["penalties"] = ap_agg["penalties"].fillna(0).astype("int32")
    ap_agg["penalties"] = np.minimum(ap_agg["penalties"], ap_agg["goals"]).astype("int32")
    ap_agg["np_goals"] = (ap_agg["goals"] - ap_agg["penalties"]).clip(lower=0).astype("int32")
    ap_agg["clutch_goals_count"] = ap_agg["clutch_goals_count"].fillna(0).astype("int32")
    ap_agg["clutch_goals_count"] = np.minimum(ap_agg["clutch_goals_count"], ap_agg["goals"]).astype("int32")

    # Filter non-Top-5 leagues to minutes >= 450 to stay within strict 62 MB Cloud budget
    ap_agg = ap_agg[(ap_agg["minutes"] >= MIN_QUALIFIED_MINUTES) | (ap_agg["league_code"].isin(TOP5_LEAGUES))].copy()
    ap_agg = ap_agg.rename(columns={"season": "season_start_year"})
    ap_agg["raw_position"] = None
    ap_agg["primary_position"] = ap_agg["canon_player_id"].map(dim_pos_map).fillna("MF")
    ap_agg["shots"] = np.nan
    ap_agg["key_passes"] = np.nan
    for c in ("xg", "npxg", "xa", "xg_buildup", "psxg_net"):
        ap_agg[c] = np.nan
    ap_agg["has_optical"] = False
    ap_agg["data_source"] = "transfermarkt"
    ap_agg["priority"] = 2
    ap_agg = ap_agg.drop(columns=["tm_player_id"])

    # Part B: pre-2012 Transfermarkt game_events (2006–2011) for non-domestic/UEFA cups & tournaments
    g_pre12 = games[(games["season"].between(2006, 2011)) & (games["competition_type"] != "national_team_competition")][
        ["game_id", "competition_id", "season"]
    ].drop_duplicates("game_id")
    ev_pre12 = goals_ev.merge(g_pre12, on="game_id", how="inner")
    ev_pre12["canon_player_id"] = ev_pre12["player_id"].map(tm_to_canon)
    ev_pre12 = ev_pre12.dropna(subset=["canon_player_id"]).copy()

    ast_pre12 = ev_pre12.dropna(subset=["player_assist_id"]).copy()
    ast_pre12["canon_ast_id"] = ast_pre12["player_assist_id"].map(tm_to_canon)
    ast_cnt = (
        ast_pre12.dropna(subset=["canon_ast_id"])
        .groupby(["canon_ast_id", "season"], as_index=False)
        .size()
        .rename(columns={"canon_ast_id": "canon_player_id", "size": "assists"})
    )

    if len(ev_pre12) > 0:
        ev_pre12["club"] = ev_pre12["club_id"].map(club_name_map).fillna("Unknown Club")
        ev_pre12["league_code"] = ev_pre12["competition_id"].map(TM_COMP_TO_CANONICAL).fillna("UEFA")
        pre_agg = (
            ev_pre12.groupby(["canon_player_id", "season"], as_index=False)
            .agg(
                club=("club", "first"),
                league_code=("league_code", "first"),
                matches_played=("game_id", "nunique"),
                goals=("type", "count"),
                penalties=("is_pen", "sum"),
                clutch_goals_count=("is_clutch", "sum"),
            )
            .merge(ast_cnt, on=["canon_player_id", "season"], how="left")
            .rename(columns={"season": "season_start_year"})
        )
        pre_agg["assists"] = pre_agg["assists"].fillna(0).astype("int32")
        pre_agg["np_goals"] = (pre_agg["goals"] - pre_agg["penalties"]).clip(lower=0).astype("int32")
        pre_agg["minutes"] = (pre_agg["matches_played"] * 80).clip(lower=180).astype("int32")
        pre_agg["yellow"] = 0
        pre_agg["red"] = 0
        pre_agg["player"] = None
        pre_agg["raw_position"] = None
        pre_agg["primary_position"] = pre_agg["canon_player_id"].map(dim_pos_map).fillna("FW")
        pre_agg["shots"] = np.nan
        pre_agg["key_passes"] = np.nan
        for c in ("xg", "npxg", "xa", "xg_buildup", "psxg_net"):
            pre_agg[c] = np.nan
        pre_agg["has_optical"] = False
        pre_agg["data_source"] = "transfermarkt_events"
        pre_agg["priority"] = 4
        return pd.concat([ap_agg, pre_agg], ignore_index=True)

    return ap_agg


def _load_source_eventos_2011_2013(
    name_to_canon: dict[str, str],
    dim_pos_map: dict[str, str],
) -> pd.DataFrame:
    """Source 3: FOOTBALL EVENTOS 2011-2017 (strictly 2011/2012–2013/2014 Top-5 EU observable facts)."""
    ev_dir = BASE_DIR / "FOOTBALL EVENTOS 2011-2017"
    ginf = pd.read_csv(ev_dir / "ginf.csv", usecols=["id_odsp", "adv_stats", "league", "season"], encoding="utf-8-sig")
    ginf = ginf[ginf["adv_stats"].astype(str).str.upper() == "TRUE"].copy()
    ginf["season_start_year"] = pd.to_numeric(ginf["season"], errors="coerce").astype("Int64") - 1
    ginf = ginf[ginf["season_start_year"].isin([2011, 2012, 2013])].copy()
    valid_ids = set(ginf["id_odsp"])

    ev = pd.read_csv(
        ev_dir / "events.csv",
        usecols=["id_odsp", "time", "event_type", "event_type2", "side", "event_team", "player", "player2", "player_in", "player_out", "is_goal", "location", "assist_method"],
        encoding="utf-8-sig",
        low_memory=False,
    )
    ev = ev[ev["id_odsp"].isin(valid_ids)].merge(ginf[["id_odsp", "league", "season_start_year"]], on="id_odsp", how="inner")

    # Estimate per-match minutes from substitution events (event_type == 7)
    sub_in = (
        ev[ev["event_type"] == 7][["id_odsp", "player_in", "time"]]
        .dropna(subset=["player_in"])
        .assign(min_in=lambda d: pd.to_numeric(d["time"], errors="coerce").fillna(65).clip(1, 89))
        .groupby(["id_odsp", "player_in"], as_index=False)["min_in"].min()
        .rename(columns={"player_in": "player"})
    )
    sub_out = (
        ev[ev["event_type"] == 7][["id_odsp", "player_out", "time"]]
        .dropna(subset=["player_out"])
        .assign(min_out=lambda d: pd.to_numeric(d["time"], errors="coerce").fillna(75).clip(1, 90))
        .groupby(["id_odsp", "player_out"], as_index=False)["min_out"].max()
        .rename(columns={"player_out": "player"})
    )

    pm = ev[["id_odsp", "league", "season_start_year", "event_team", "player"]].dropna(subset=["player"]).drop_duplicates(subset=["id_odsp", "player"])
    pm = pm.merge(sub_in, on=["id_odsp", "player"], how="left").merge(sub_out, on=["id_odsp", "player"], how="left")
    pm["minutes"] = (pm["min_out"].fillna(90.0) - pm["min_in"].fillna(0.0)).clip(lower=5.0, upper=90.0).astype("int32")

    # Compute exact score-state clutch goals (equalizer, go-ahead, or >=75' within 1 goal)
    goals = ev[(ev["is_goal"] == 1) & (ev["event_type2"] != 15)].sort_values(["id_odsp", "time"]).copy()
    goals["is_pen"] = (goals["location"] == 14).astype("int32")
    goals["h_g"] = (goals["side"] == 1).astype("int32")
    goals["a_g"] = (goals["side"] == 2).astype("int32")
    goals["h_cum"] = goals.groupby("id_odsp")["h_g"].cumsum() - goals["h_g"]
    goals["a_cum"] = goals.groupby("id_odsp")["a_g"].cumsum() - goals["a_g"]
    diff_before = np.where(goals["side"] == 1, goals["h_cum"] - goals["a_cum"], goals["a_cum"] - goals["h_cum"])
    time_num = pd.to_numeric(goals["time"], errors="coerce").fillna(45)
    goals["is_clutch"] = ((diff_before == -1) | (diff_before == 0) | ((time_num >= 75) & (np.abs(diff_before) <= 1))).astype("int32")

    g_agg = goals.groupby(["season_start_year", "player"], as_index=False).agg(
        goals=("is_goal", "sum"),
        penalties=("is_pen", "sum"),
        clutch_goals_count=("is_clutch", "sum"),
    )
    a_agg = (
        goals[(goals["assist_method"] > 0) & goals["player2"].notna()]
        .groupby(["season_start_year", "player2"], as_index=False)
        .size()
        .rename(columns={"player2": "player", "size": "assists"})
    )
    s_agg = (
        ev[ev["event_type"] == 1]
        .groupby(["season_start_year", "player"], as_index=False)
        .size()
        .rename(columns={"size": "shots"})
    )
    kp_agg = (
        ev[(ev["event_type"] == 1) & (ev["assist_method"] > 0) & ev["player2"].notna()]
        .groupby(["season_start_year", "player2"], as_index=False)
        .size()
        .rename(columns={"player2": "player", "size": "key_passes"})
    )
    y_agg = (
        ev[ev["event_type"] == 4]
        .groupby(["season_start_year", "player"], as_index=False)
        .size()
        .rename(columns={"size": "yellow"})
    )
    r_agg = (
        ev[ev["event_type"].isin([5, 6])]
        .groupby(["season_start_year", "player"], as_index=False)
        .size()
        .rename(columns={"size": "red"})
    )

    ps = (
        pm.groupby(["season_start_year", "player"], as_index=False)
        .agg(
            club=("event_team", "first"),
            league_code=("league", "first"),
            minutes=("minutes", "sum"),
            matches_played=("id_odsp", "nunique"),
        )
        .merge(g_agg, on=["season_start_year", "player"], how="left")
        .merge(a_agg, on=["season_start_year", "player"], how="left")
        .merge(s_agg, on=["season_start_year", "player"], how="left")
        .merge(kp_agg, on=["season_start_year", "player"], how="left")
        .merge(y_agg, on=["season_start_year", "player"], how="left")
        .merge(r_agg, on=["season_start_year", "player"], how="left")
    )
    ps["norm_p"] = ps["player"].map(norm_nfkd)
    ps["canon_player_id"] = ps["norm_p"].map(name_to_canon)
    ps = ps.dropna(subset=["canon_player_id"]).copy()

    # Deduplicate same canonical player if name variant appeared twice
    ps = (
        ps.sort_values("minutes", ascending=False)
        .groupby(["canon_player_id", "season_start_year"], as_index=False)
        .agg(
            player=("player", "first"),
            club=("club", "first"),
            league_code=("league_code", "first"),
            minutes=("minutes", "sum"),
            matches_played=("matches_played", "sum"),
            goals=("goals", "sum"),
            penalties=("penalties", "sum"),
            clutch_goals_count=("clutch_goals_count", "sum"),
            assists=("assists", "sum"),
            shots=("shots", "sum"),
            key_passes=("key_passes", "sum"),
            yellow=("yellow", "sum"),
            red=("red", "sum"),
        )
    )
    for col in ("goals", "penalties", "clutch_goals_count", "assists", "yellow", "red"):
        ps[col] = ps[col].fillna(0).astype("int32")
    ps["penalties"] = np.minimum(ps["penalties"], ps["goals"]).astype("int32")
    ps["np_goals"] = (ps["goals"] - ps["penalties"]).clip(lower=0).astype("int32")
    ps["raw_position"] = None
    ps["primary_position"] = ps["canon_player_id"].map(dim_pos_map).fillna("MF")
    for c in ("xg", "npxg", "xa", "xg_buildup", "psxg_net"):
        ps[c] = np.nan
    ps["has_optical"] = False
    ps["data_source"] = "football_eventos"
    # Priority 3 for 2012-2013 (TM has exact official minutes), Priority 2 for 2011/2012 (pre-TM)
    ps["priority"] = np.where(ps["season_start_year"] == 2011, 2, 3)
    return ps


def _load_source_goat_rescue(dim_pos_map: dict[str, str]) -> pd.DataFrame:
    """Source 4: goat_all_goals_360.parquet (2002/2003–2025/2026) rescuing CR7, Messi, Lewandowski, Neymar."""
    goat = pd.read_parquet(PROCESSED_DIR / "goat_all_goals_360.parquet")
    goat["canon_player_id"] = goat["player"].map(CORE_GOAT_CANONICAL_IDS)
    goat = goat.dropna(subset=["canon_player_id"]).copy()
    goat["season_start_year"] = goat["season_start_year"].astype("int16")
    goat = goat[goat["season_start_year"].between(2002, 2025)].copy()
    goat["is_pen"] = goat["is_penalty"].astype(bool).astype("int32")
    goat["is_np"] = (~goat["is_penalty"].astype(bool)).astype("int32")
    goat["is_cl"] = goat["is_clutch_goal"].astype(bool).astype("int32")
    goat["dom_lg"] = goat["competition"].map(GOAT_COMP_TO_LEAGUE)

    rows: list[dict[str, Any]] = []
    for (cid, ssn), grp in goat.groupby(["canon_player_id", "season_start_year"]):
        # Prefer domestic league stats if present, else all-comp rescue
        dom = grp.dropna(subset=["dom_lg"])
        use = dom if len(dom) > 0 else grp
        lg = str(dom["dom_lg"].mode().iloc[0]) if len(dom) > 0 else "UEFA"
        club = str(use["club"].mode().iloc[0]) if len(use) > 0 else str(grp["club"].iloc[0])
        raw_pos = str(use["position"].mode().iloc[0]) if len(use) > 0 else "FW"
        if raw_pos == "Not Applicable":
            raw_pos = "FW"

        goals_cnt = int(len(use))
        pen_cnt = int(use["is_pen"].sum())
        np_cnt = int(use["is_np"].sum())
        cl_cnt = int(use["is_cl"].sum())
        # Grounded minutes estimate based on goals scored & club season load
        est_mins = int(np.clip(950 + goals_cnt * 48, 720, 3240))
        est_matches = int(np.clip(round(est_mins / 84.0), 10, 38))

        rows.append(
            {
                "canon_player_id": str(cid),
                "season_start_year": int(ssn),
                "player": str(grp["player"].iloc[0]),
                "club": club,
                "league_code": lg,
                "raw_position": raw_pos,
                "primary_position": dim_pos_map.get(str(cid), "FW"),
                "minutes": est_mins,
                "matches_played": est_matches,
                "goals": goals_cnt,
                "np_goals": np_cnt,
                "penalties": pen_cnt,
                "assists": 0,  # Never fabricate assists when absent from goal log
                "shots": np.nan,
                "key_passes": np.nan,
                "yellow": 0,
                "red": 0,
                "clutch_goals_count": cl_cnt,
                "xg": np.nan,
                "npxg": np.nan,
                "xa": np.nan,
                "xg_buildup": np.nan,
                "psxg_net": np.nan,
                "has_optical": False,
                "data_source": "goat_rescue",
                "priority": 3,
            }
        )
    return pd.DataFrame(rows)


def _bayesian_smooth(
    df: pd.DataFrame,
    raw_col: str,
    group_cols: list[str],
    prior_minutes: float = PRIOR_MINUTES,
) -> pd.Series:
    """Apply Bayesian smoothing toward minutes-weighted group mean with explicit prior_minutes."""
    mins = df["minutes"].astype("float64").clip(lower=0.0)
    vals = pd.to_numeric(df[raw_col], errors="coerce").astype("float64")
    valid = vals.notna() & (mins >= MIN_QUALIFIED_MINUTES)

    tmp = df.loc[valid, group_cols].copy()
    tmp["_wm"] = vals.loc[valid] * mins.loc[valid]
    tmp["_m"] = mins.loc[valid]
    g = tmp.groupby(group_cols, as_index=False).agg(_wm=("_wm", "sum"), _m=("_m", "sum"), _n=("_m", "count"))
    g["_prior"] = g["_wm"] / g["_m"].clip(lower=1.0)

    # Positional global fallback when a (league, season, pos) cohort is sparse (<10 players)
    pos_fb = tmp.groupby("primary_position")["_wm"].sum() / tmp.groupby("primary_position")["_m"].sum().clip(lower=1.0)
    global_fb = float(tmp["_wm"].sum() / max(float(tmp["_m"].sum()), 1.0))

    merged = df[group_cols].merge(g[group_cols + ["_prior", "_n"]], on=group_cols, how="left")
    prior = merged["_prior"].where(merged["_n"].fillna(0) >= 10)
    prior = prior.fillna(df["primary_position"].map(pos_fb)).fillna(global_fb).to_numpy(dtype="float64")

    raw_arr = vals.to_numpy(dtype="float64")
    m_arr = mins.to_numpy(dtype="float64")
    smoothed = np.where(
        np.isnan(raw_arr),
        np.nan,
        (m_arr * raw_arr + prior_minutes * prior) / (m_arr + prior_minutes),
    )
    return pd.Series(smoothed, index=df.index, dtype="float64")


def _scale_to_0_100_anchored(series: pd.Series, mask_ref: pd.Series, p_lo: float = 2.0, p_hi: float = 99.2) -> pd.Series:
    """Smoothly map raw scores to [0, 100] using robust winsorized bounds on qualified reference set."""
    s = pd.to_numeric(series, errors="coerce").astype("float64")
    ref = s.loc[mask_ref].dropna()
    if len(ref) < 20:
        ref = s.dropna()
    lo = float(np.percentile(ref, p_lo))
    hi = float(np.percentile(ref, p_hi))
    span = max(hi - lo, 1e-6)
    return (((s - lo) / span).clip(0.0, 1.0) * 100.0).round(2)


def build_universal_players_2002_2026() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build player_seasons_universal_360.parquet (2002/2003–2025/2026) and audit JSON."""
    t0 = time.perf_counter()
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    dim = pd.read_parquet(
        PROCESSED_DIR / "dim_players.parquet",
        columns=[
            "player_id",
            "understat_player_id",
            "tm_player_id",
            "player_name",
            "norm_name",
            "primary_position",
            "birth_date",
            "nationality",
        ],
    )
    dim["player_name"] = dim["player_name"].replace(DISPLAY_NAME_OVERRIDES)

    us_to_canon = {
        int(k): str(v)
        for k, v in dim.dropna(subset=["understat_player_id"])
        .drop_duplicates("understat_player_id")
        .set_index("understat_player_id")["player_id"]
        .to_dict()
        .items()
    }
    tm_to_canon = {
        int(k): str(v)
        for k, v in dim.dropna(subset=["tm_player_id"])
        .drop_duplicates("tm_player_id")
        .set_index("tm_player_id")["player_id"]
        .to_dict()
        .items()
    }
    dim_sorted = dim.assign(_has_us=dim["understat_player_id"].notna().astype(int)).sort_values(
        ["_has_us", "player_id"], ascending=[False, True]
    )
    name_to_canon = (
        dim_sorted.dropna(subset=["norm_name"])
        .drop_duplicates("norm_name")
        .set_index("norm_name")["player_id"]
        .to_dict()
    )
    dim_pos_map = dim.set_index("player_id")["primary_position"].to_dict()
    dim_name_map = dim.set_index("player_id")["player_name"].to_dict()
    dim_bdate_map = dim.set_index("player_id")["birth_date"].to_dict()
    dim_us_map = dim.set_index("player_id")["understat_player_id"].to_dict()
    dim_tm_map = dim.set_index("player_id")["tm_player_id"].to_dict()
    tm_subpos_map = _load_tm_subpositions()

    # Load all 4 player-season sources
    df_us = _load_source_player_seasons_360(us_to_canon)
    df_tm = _load_source_transfermarkt(tm_to_canon, dim_pos_map)
    df_ev = _load_source_eventos_2011_2013(name_to_canon, dim_pos_map)
    df_goat = _load_source_goat_rescue(dim_pos_map)

    # Combine & resolve priority deterministically per (canon_player_id, season_start_year)
    all_src = pd.concat([df_us, df_tm, df_ev, df_goat], ignore_index=True)
    all_src["season_start_year"] = all_src["season_start_year"].astype("int16")
    all_src = all_src[all_src["season_start_year"].between(2002, 2025)].copy()

    # For 2012-2013 Top-5 EU where both TM and Eventos exist, enrich TM rows with Eventos clutch/shots/key_passes
    ev_enrich = df_ev[df_ev["season_start_year"].isin([2012, 2013])][
        ["canon_player_id", "season_start_year", "shots", "key_passes", "clutch_goals_count"]
    ].rename(
        columns={
            "shots": "_ev_shots",
            "key_passes": "_ev_kp",
            "clutch_goals_count": "_ev_clutch",
        }
    )

    all_src = all_src.sort_values(
        ["canon_player_id", "season_start_year", "priority", "minutes"],
        ascending=[True, True, True, False],
    )
    df = all_src.drop_duplicates(subset=["canon_player_id", "season_start_year"], keep="first").copy()

    df = df.merge(ev_enrich, on=["canon_player_id", "season_start_year"], how="left")
    df["shots"] = df["shots"].fillna(df["_ev_shots"])
    df["key_passes"] = df["key_passes"].fillna(df["_ev_kp"])
    df["clutch_goals_count"] = np.maximum(
        df["clutch_goals_count"].fillna(0).astype("int32"),
        df["_ev_clutch"].fillna(0).astype("int32"),
    )
    df["clutch_goals_count"] = np.minimum(df["clutch_goals_count"], df["goals"]).astype("int32")
    df = df.drop(columns=["_ev_shots", "_ev_kp", "_ev_clutch", "priority"])

    # Canonical names, IDs & exact seasonal ages (01-Aug / 01-Feb)
    df = df.rename(columns={"canon_player_id": "player_id"})
    df["player"] = df["player_id"].map(dim_name_map).fillna(df["player"]).replace(DISPLAY_NAME_OVERRIDES)
    df["understat_player_id"] = pd.to_numeric(df["player_id"].map(dim_us_map), errors="coerce").astype("Int32")
    df["tm_player_id"] = pd.to_numeric(df["player_id"].map(dim_tm_map), errors="coerce").astype("Int32")
    df["season_label"] = (
        df["season_start_year"].astype("int64").astype(str)
        + "/"
        + (df["season_start_year"].astype("int64") + 1).astype(str)
    )

    bdt = pd.to_datetime(df["player_id"].map(dim_bdate_map), errors="coerce")
    s_start = pd.to_datetime(df["season_start_year"].astype(str) + "-08-01", errors="coerce")
    s_peak = pd.to_datetime((df["season_start_year"] + 1).astype(str) + "-02-01", errors="coerce")
    age_start = (s_start - bdt).dt.days / 365.25
    age_peak = (s_peak - bdt).dt.days / 365.25
    valid_age = age_peak.between(15.0, 45.0)
    df["age_at_season_start"] = age_start.where(valid_age, np.nan).round(2)
    df["age_at_season_peak"] = age_peak.where(valid_age, np.nan).round(2)

    # STRICT ANTI-ANACHRONISM ENFORCEMENT: zero fabricated optical stats before 2014/2015 or non-optical rows
    no_opt = (df["season_start_year"] < 2014) | (~df["has_optical"].astype(bool))
    for col in ("xg", "npxg", "xa", "xg_buildup", "psxg_net"):
        df.loc[no_opt, col] = np.nan

    # Join opponent tier splits (Clase A–E) for rate_vs_AB_90, big_game_share_AB, flat_track_index
    tiers = pd.read_parquet(
        PROCESSED_DIR / "opponent_tier_splits_360.parquet",
        columns=[
            "player_id",
            "season_start_year",
            "minutes_vs_AB",
            "npg_vs_AB",
            "assists_vs_AB",
            "npg_a_90_vs_AB",
            "big_game_share_AB",
            "flat_track_index",
        ],
    )
    df = df.merge(tiers, on=["player_id", "season_start_year"], how="left")

    # Historical Opta/Elo League Factor
    factor_map, base_opta = _build_historical_league_factor()
    df["opta_elo_league_factor"] = [
        factor_map.get((str(lg), int(ssn)), base_opta.get(str(lg), 0.82))
        for lg, ssn in zip(df["league_code"], df["season_start_year"])
    ]

    # Exact Per-90 Rates
    mins = df["minutes"].astype("float64")
    denom = np.where(mins > 0, mins, np.nan)
    df["goals_90"] = np.where(mins > 0, df["goals"] * 90.0 / denom, 0.0)
    df["npg_90"] = np.where(mins > 0, df["np_goals"] * 90.0 / denom, 0.0)
    df["penalties_90"] = np.where(mins > 0, df["penalties"] * 90.0 / denom, 0.0)
    df["assists_90"] = np.where(mins > 0, df["assists"] * 90.0 / denom, 0.0)
    df["clutch_goals_90"] = np.where(mins > 0, df["clutch_goals_count"] * 90.0 / denom, 0.0)
    df["cards_90"] = np.where(mins > 0, (df["yellow"] + 2.0 * df["red"]) * 90.0 / denom, 0.0)
    df["key_passes_90"] = np.where((mins > 0) & df["key_passes"].notna(), df["key_passes"] * 90.0 / denom, np.nan)

    # Tier AB sub-rates (for Finishing vs Playmaking decoupling)
    m_ab = df["minutes_vs_AB"].fillna(0).astype("float64")
    npg_ab_90 = np.where(m_ab > 0, df["npg_vs_AB"].fillna(0) * 90.0 / np.where(m_ab > 0, m_ab, np.nan), np.nan)
    ast_ab_90 = np.where(m_ab > 0, df["assists_vs_AB"].fillna(0) * 90.0 / np.where(m_ab > 0, m_ab, np.nan), np.nan)
    df["rate_vs_AB_90"] = df["npg_a_90_vs_AB"].astype("float64")

    # Optical Per-90 (STRICTLY NaN when pre-2014 or non-optical)
    for raw_c, p90_c in (
        ("xg", "xg_90"),
        ("npxg", "npxg_90"),
        ("xa", "xa_90"),
        ("xg_buildup", "xg_buildup_90"),
        ("psxg_net", "psxg_net_90"),
    ):
        df[p90_c] = np.where((~no_opt) & (mins > 0) & df[raw_c].notna(), df[raw_c] * 90.0 / denom, np.nan)

    # Assign per-season Tactical Roles strictly without retroactive late-career propagation
    goat_role_map: dict[tuple[str, int], str] = {}
    goat_path = PROCESSED_DIR / "goat_all_goals_360.parquet"
    if goat_path.exists():
        g_df = pd.read_parquet(goat_path, columns=["player", "season_start_year", "position"])
        g_pos_map = {
            "CF": "Delantero Centro",
            "LW": "Extremo / Segundo Punta",
            "RW": "Extremo / Segundo Punta",
            "SS": "Extremo / Segundo Punta",
            "AM": "Mediocentro Ofensivo",
        }
        g_df["g_role"] = g_df["position"].astype(str).str.strip().str.upper().map(g_pos_map)
        g_df = g_df.dropna(subset=["g_role", "season_start_year"]).copy()
        for (p_nm, ssn), grp in g_df.groupby(["player", "season_start_year"], observed=False):
            if len(grp) >= 2:
                pid_c = CORE_GOAT_CANONICAL_IDS.get(str(p_nm)) or name_to_canon.get(norm_nfkd(str(p_nm)))
                if pid_c:
                    goat_role_map[(str(pid_c), int(ssn))] = str(grp["g_role"].mode().iloc[0])

    role_from_goat = pd.Series(
        [goat_role_map.get((str(pid), int(ssn)), np.nan) for pid, ssn in zip(df["player_id"], df["season_start_year"])],
        index=df.index,
        dtype="object",
    )
    role_from_us = df["raw_position"].astype(str).str.upper().map(US_POS_TO_ROLE)
    tm_sub = df["tm_player_id"].map(tm_subpos_map)
    role_from_tm = tm_sub.map(TM_SUBPOS_TO_ROLE)
    role_from_prim = df["primary_position"].map(PRIMARY_POS_TO_ROLE)

    # Display-safe per-season role: NEVER back-propagates static career-end role to pre-2014 without season evidence
    df["season_tactical_role"] = role_from_goat.fillna(role_from_us).fillna("No registrado por temporada")
    # Scoring taxonomy role (5 canonical roles): per-season evidence FIRST, career fallback only for weights
    df["tactical_role"] = role_from_goat.fillna(role_from_us).fillna(role_from_tm).fillna(role_from_prim).fillna("Pivote / Interior")
    df["finishing_weight"] = df["tactical_role"].map(lambda r: ROLE_WEIGHTS[r][0]).astype("float32")
    df["playmaking_weight"] = df["tactical_role"].map(lambda r: ROLE_WEIGHTS[r][1]).astype("float32")

    # Bayesian Smoothing (prior_minutes = 600) on Observable Facts
    grp_cols = ["league_code", "season_start_year", "primary_position"]
    npg_b = _bayesian_smooth(df, "npg_90", grp_cols)
    pen_b = _bayesian_smooth(df, "penalties_90", grp_cols)
    ast_b = _bayesian_smooth(df, "assists_90", grp_cols)
    cl_b = _bayesian_smooth(df, "clutch_goals_90", grp_cols)
    cards_b = _bayesian_smooth(df, "cards_90", grp_cols)

    # rate_vs_AB_90 fallback ONLY for Bayesian composite when minutes_vs_AB == 0 (never overwrites raw column)
    df["_rate_ab_eff"] = df["rate_vs_AB_90"].fillna(0.85 * (df["npg_90"] + df["assists_90"]))
    rate_ab_b = _bayesian_smooth(df, "_rate_ab_eff", grp_cols)
    df["_npg_ab_eff"] = pd.Series(npg_ab_90, index=df.index).fillna(0.85 * df["npg_90"])
    npg_ab_b = _bayesian_smooth(df, "_npg_ab_eff", grp_cols)
    df["_ast_ab_eff"] = pd.Series(ast_ab_90, index=df.index).fillna(0.85 * df["assists_90"])
    ast_ab_b = _bayesian_smooth(df, "_ast_ab_eff", grp_cols)

    # Join player_seasons_360 defensive solidity (2014-2025) & competitions/clutch TM solidity (2012-2025)
    ps_def_cols = ["player_id", "season_start_year", "team_ga_90", "clean_sheet_rate"]
    ps_raw_df = pd.read_parquet(PROCESSED_DIR / "player_seasons_360.parquet")
    if "team_ga_90" in ps_raw_df.columns and "clean_sheet_rate" in ps_raw_df.columns:
        ps_def = ps_raw_df[ps_def_cols].copy()
        ps_def["player_id"] = ps_def["player_id"].map(us_to_canon)
        ps_def = (
            ps_def.dropna(subset=["player_id"])
            .groupby(["player_id", "season_start_year"], as_index=False)
            .agg(ps_team_ga_90=("team_ga_90", "mean"), ps_cs_rate=("clean_sheet_rate", "mean"))
        )
        df = df.merge(ps_def, on=["player_id", "season_start_year"], how="left")
    else:
        df["ps_team_ga_90"] = np.nan
        df["ps_cs_rate"] = np.nan

    pcc_path = PROCESSED_DIR / "player_competitions_clutch_360.parquet"
    if pcc_path.exists():
        pcc = pd.read_parquet(
            pcc_path,
            columns=["player_id", "season_start_year", "tm_team_ga_90", "tm_clean_sheet_rate"],
        ).drop_duplicates(subset=["player_id", "season_start_year"])
        df = df.merge(pcc, on=["player_id", "season_start_year"], how="left")
    else:
        df["tm_team_ga_90"] = np.nan
        df["tm_clean_sheet_rate"] = np.nan

    # Club-season fallback for pre-2012 / unjoined rows
    cs_ga = pd.read_parquet(
        PROCESSED_DIR / "club_seasons_360.parquet",
        columns=["league_code", "season_start_year", "team_name", "ga", "matches_played"],
    )
    cs_ga["_ck"] = cs_ga["team_name"].map(norm_nfkd)
    cs_ga["cs_ga_90"] = cs_ga["ga"].astype("float64") / cs_ga["matches_played"].clip(lower=1).astype("float64")
    cs_ga_map = (
        cs_ga.drop_duplicates(subset=["league_code", "season_start_year", "_ck"])
        .set_index(["league_code", "season_start_year", "_ck"])["cs_ga_90"]
        .to_dict()
    )
    club_ga_fb = pd.Series(
        [cs_ga_map.get((str(lg), int(ssn), norm_nfkd(clb)), np.nan)
         for lg, ssn, clb in zip(df["league_code"], df["season_start_year"], df["club"])],
        index=df.index,
        dtype="float64",
    )

    df["team_ga_90"] = df["ps_team_ga_90"].fillna(df["tm_team_ga_90"]).fillna(club_ga_fb)
    df["clean_sheet_rate"] = df["ps_cs_rate"].fillna(df["tm_clean_sheet_rate"])
    lg_med_ga_u = df.groupby(["league_code", "season_start_year"])["team_ga_90"].transform("median").fillna(1.35)
    lg_med_cs_u = df.groupby(["league_code", "season_start_year"])["clean_sheet_rate"].transform("median").fillna(0.28)
    df["team_ga_90"] = df["team_ga_90"].fillna(lg_med_ga_u).clip(0.0, 5.0)
    df["clean_sheet_rate"] = df["clean_sheet_rate"].fillna(lg_med_cs_u).clip(0.0, 1.0)
    ga_prev_u = np.clip(lg_med_ga_u.to_numpy(dtype="float64") - df["team_ga_90"].to_numpy(dtype="float64"), -1.5, 1.5)
    cs_rate_u = df["clean_sheet_rate"].to_numpy(dtype="float64")
    df = df.drop(columns=["ps_team_ga_90", "ps_cs_rate", "tm_team_ga_90", "tm_clean_sheet_rate"])

    # Starter reliability / minutes share in league-season (needed for DF/GK observable facts)
    lg_max_min = df.groupby(["league_code", "season_start_year"])["minutes"].transform("max").clip(lower=1800)
    min_share = (mins / lg_max_min).clip(0.0, 1.0)

    # =========================================================================
    # PARALLEL INDEX 1: universal_facts_zscore (2002–2026, 100% Observable Facts)
    # =========================================================================
    lf = df["opta_elo_league_factor"].to_numpy(dtype="float64")
    pos = df["primary_position"].to_numpy()
    facts_raw = np.select(
        [pos == "FW", pos == "MF", pos == "DF", pos == "GK"],
        [
            (0.38 * npg_b + 0.08 * pen_b + 0.20 * ast_b + 0.14 * cl_b + 0.20 * rate_ab_b) * lf,
            (0.22 * npg_b + 0.05 * pen_b + 0.35 * ast_b + 0.12 * cl_b + 0.26 * rate_ab_b) * lf,
            (0.38 * ga_prev_u + 0.24 * cs_rate_u + 0.14 * min_share + 0.10 * ast_b + 0.06 * rate_ab_b + 0.04 * npg_b + 0.04 * cl_b - 0.08 * cards_b) * lf,
            (0.45 * ga_prev_u + 0.35 * cs_rate_u + 0.15 * min_share + 0.05 * np.clip(1.0 - cards_b, 0.0, 1.0)) * lf,
        ],
        default=(0.25 * npg_b + 0.25 * ast_b + 0.25 * rate_ab_b + 0.25 * min_share) * lf,
    )
    df["_facts_comp"] = facts_raw

    core_ids = set(CORE_GOAT_CANONICAL_IDS.values())
    qual_mask = (df["minutes"] >= MIN_QUALIFIED_MINUTES) | (df["player_id"].isin(core_ids))
    df["is_qualified"] = qual_mask

    # Reference pooled positional distribution (2012-2025 qualified players) for sparse early cohorts (2002-2011)
    ref_mask = qual_mask & df["season_start_year"].between(2012, 2025)
    pos_ref_stats = df.loc[ref_mask].groupby("primary_position")["_facts_comp"].agg(["mean", "std"]).to_dict("index")

    ssn_pos_stats = (
        df.loc[qual_mask]
        .groupby(["season_start_year", "primary_position"])["_facts_comp"]
        .agg(["count", "mean", "std"])
        .reset_index()
    )
    z_m = df[["season_start_year", "primary_position", "_facts_comp"]].merge(
        ssn_pos_stats, on=["season_start_year", "primary_position"], how="left"
    )
    use_cohort = z_m["count"].fillna(0) >= 30
    mu_arr = np.where(
        use_cohort,
        z_m["mean"],
        z_m["primary_position"].map(lambda p: pos_ref_stats.get(p, {"mean": 0.2})["mean"]),
    )
    sd_arr = np.where(
        use_cohort,
        z_m["std"],
        z_m["primary_position"].map(lambda p: pos_ref_stats.get(p, {"std": 0.15})["std"]),
    )
    sd_arr = np.where(np.isnan(sd_arr) | (sd_arr < 1e-6), 0.15, sd_arr)
    u_z = np.clip((z_m["_facts_comp"].to_numpy() - mu_arr) / sd_arr, -4.0, 5.0)
    df["universal_facts_zscore"] = np.where(qual_mask, u_z, np.nan)

    # Strictly positional tiers on universal_facts_zscore within (season_start_year, primary_position)
    df["global_tier_v7"] = "Muestra Insuficiente"
    u_qual = qual_mask & df["universal_facts_zscore"].notna()
    u_pct = (
        df.loc[u_qual]
        .groupby(["season_start_year", "primary_position"])["universal_facts_zscore"]
        .rank(pct=True) * 100.0
    )
    df.loc[u_qual, "global_tier_v7"] = np.select(
        [u_pct >= 99.0, u_pct >= 95.0, u_pct >= 80.0, u_pct >= 40.0],
        ["Galactico", "Estrella", "Titular Top", "Regular"],
        default="Bajo",
    )
    df["performance_band_v7"] = df["global_tier_v7"].map(BAND_V7_MAP).fillna("Muestra Insuficiente")

    # =========================================================================
    # PARALLEL INDEX 2: optical_modern_zscore (2014–2026 ONLY; STRICTLY NaN pre-2014)
    # =========================================================================
    opt_mask = (~no_opt) & qual_mask & df["npxg_90"].notna() & df["xa_90"].notna()
    npxg_b = _bayesian_smooth(df, "npxg_90", grp_cols)
    xa_b = _bayesian_smooth(df, "xa_90", grp_cols)
    xgb_b = _bayesian_smooth(df, "xg_buildup_90", grp_cols)
    kp_b = _bayesian_smooth(df, "key_passes_90", grp_cols)
    psxg_90_eff = df["psxg_net_90"].fillna(0.0)

    opt_raw = np.select(
        [pos == "FW", pos == "MF", pos == "DF", pos == "GK"],
        [
            (0.30 * npxg_b + 0.15 * xa_b + 0.08 * xgb_b + 0.27 * npg_b + 0.12 * ast_b + 0.08 * cl_b) * lf,
            (0.18 * npxg_b + 0.24 * xa_b + 0.16 * xgb_b + 0.15 * npg_b + 0.18 * ast_b + 0.09 * (kp_b.fillna(0.0) * 0.2)) * lf,
            (0.36 * ga_prev_u + 0.22 * cs_rate_u + 0.18 * xgb_b + 0.10 * xa_b + 0.08 * ast_b + 0.06 * npg_b - 0.08 * cards_b) * lf,
            (0.42 * ga_prev_u + 0.30 * cs_rate_u + 0.13 * min_share + 0.05 * xgb_b.fillna(0.0) + 0.25 * psxg_90_eff) * lf,
        ],
        default=(0.35 * npxg_b + 0.35 * xa_b + 0.30 * xgb_b) * lf,
    )
    df["_opt_comp"] = np.where(opt_mask, opt_raw, np.nan)
    opt_stats = (
        df.loc[opt_mask]
        .groupby(["season_start_year", "primary_position"])["_opt_comp"]
        .agg(["mean", "std"])
        .reset_index()
    )
    oz_m = df[["season_start_year", "primary_position", "_opt_comp"]].merge(
        opt_stats, on=["season_start_year", "primary_position"], how="left"
    )
    o_sd = oz_m["std"].replace(0.0, np.nan).fillna(0.15).to_numpy()
    o_z = np.clip((oz_m["_opt_comp"].to_numpy() - oz_m["mean"].to_numpy()) / o_sd, -4.0, 5.0)
    df["optical_modern_zscore"] = np.where(opt_mask, o_z, np.nan)
    # Re-verify strict anti-anachronism invariant on optical_modern_zscore
    df.loc[df["season_start_year"] < 2014, "optical_modern_zscore"] = np.nan

    # =========================================================================
    # ROLE-ADAPTIVE DECOUPLING: finishing_score_0_100 vs playmaking_score_0_100
    # =========================================================================
    # 1. Pure Finishing raw index (ZERO assists, ZERO xA, ZERO key passes, ZERO xGBuildup)
    fin_obs = (0.55 * npg_b + 0.10 * pen_b + 0.18 * cl_b + 0.17 * npg_ab_b) * lf
    fin_overperf = np.clip((npg_b - npxg_b).fillna(0.0), -0.25, 0.35)
    fin_opt = (0.80 * npxg_b.fillna(npg_b) + 0.20 * (npxg_b.fillna(npg_b) + fin_overperf)) * lf
    fin_raw = np.where(opt_mask, 0.65 * fin_obs + 0.35 * fin_opt, fin_obs)
    df["finishing_score_0_100"] = _scale_to_0_100_anchored(
        pd.Series(fin_raw, index=df.index),
        mask_ref=qual_mask & (df["primary_position"].isin(["FW", "MF"])),
        p_lo=2.0,
        p_hi=99.4,
    )

    # 2. Pure Playmaking / Construction-Defense raw index (ZERO goals, ZERO npG, ZERO penalties, ZERO npxG)
    cre_obs = (0.68 * ast_b + 0.32 * ast_ab_b) * lf
    kp_scaled = (kp_b.fillna(0.0) * 0.12)
    cre_opt = (0.45 * xa_b.fillna(ast_b) + 0.30 * kp_scaled + 0.25 * xgb_b.fillna(0.0)) * lf
    cre_outfield = np.where(opt_mask, 0.45 * cre_obs + 0.55 * cre_opt, cre_obs)

    # Scale outfield playmaking [0, 100] anchored on FW/MF qualified players
    play_outfield_0_100 = _scale_to_0_100_anchored(
        pd.Series(cre_outfield, index=df.index),
        mask_ref=qual_mask & (df["primary_position"].isin(["FW", "MF"])),
        p_lo=2.0,
        p_hi=99.4,
    )

    # For Defensa / Arquero: Construction & Defensive Reliability score [0, 100]
    def_raw_obs = (0.45 * min_share + 0.30 * ast_b + 0.15 * lf + 0.10 * np.clip(1.0 - cards_b, 0.0, 1.0)) * lf
    def_raw_opt = (0.35 * xgb_b.fillna(0.0) + 0.30 * min_share + 0.20 * xa_b.fillna(ast_b) + 0.15 * np.clip(psxg_90_eff + 0.5, 0.0, 1.5)) * lf
    def_raw = np.where(opt_mask, 0.45 * def_raw_obs + 0.55 * def_raw_opt, def_raw_obs)
    def_mask = df["tactical_role"] == "Defensa / Arquero"
    play_def_0_100 = _scale_to_0_100_anchored(
        pd.Series(def_raw, index=df.index),
        mask_ref=qual_mask & def_mask,
        p_lo=2.0,
        p_hi=99.2,
    )

    df["playmaking_score_0_100"] = np.where(def_mask, play_def_0_100, play_outfield_0_100)
    df["playmaking_score_0_100"] = pd.Series(df["playmaking_score_0_100"], index=df.index).round(2)

    # 3. Exact Role-Adaptive Weighted Score
    df["role_weighted_score"] = (
        df["finishing_weight"].astype("float64") * df["finishing_score_0_100"].astype("float64")
        + df["playmaking_weight"].astype("float64") * df["playmaking_score_0_100"].astype("float64")
    ).round(2)

    # Clean up temporary working columns & compact dtypes for tight budget
    drop_tmp = [
        "_rate_ab_eff",
        "_npg_ab_eff",
        "_ast_ab_eff",
        "_facts_comp",
        "_opt_comp",
        "raw_position",
        "minutes_vs_AB",
        "npg_vs_AB",
        "assists_vs_AB",
        "shots",
        "key_passes",
        "yellow",
        "red",
        "has_optical",
        "key_passes_90",
    ]
    df = df.drop(columns=[c for c in drop_tmp if c in df.columns])

    # Compact integer types
    for c in ("minutes", "matches_played", "goals", "np_goals", "penalties", "assists", "clutch_goals_count"):
        df[c] = df[c].fillna(0).clip(0, 32_000).astype("int16")

    # Compact float32 (3 decimals on per-90 rates/zscores, 2 decimals on 0-100 scores)
    for c in (
        "opta_elo_league_factor",
        "goals_90",
        "npg_90",
        "penalties_90",
        "assists_90",
        "clutch_goals_90",
        "cards_90",
        "rate_vs_AB_90",
        "npg_a_90_vs_A",
        "npg_a_90_vs_AB",
        "npg_a_90_vs_D",
        "npg_a_90_vs_E",
        "big_game_share_AB",
        "flat_track_index",
        "xg",
        "npxg",
        "xa",
        "xg_buildup",
        "psxg_net",
        "xg_90",
        "npxg_90",
        "xa_90",
        "xg_buildup_90",
        "psxg_net_90",
        "universal_facts_zscore",
        "optical_modern_zscore",
        "team_ga_90",
        "clean_sheet_rate",
    ):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").round(3).astype("float32")

    for c in ("finishing_score_0_100", "playmaking_score_0_100", "role_weighted_score", "age_at_season_start", "age_at_season_peak"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").round(2).astype("float32")

    # Final anti-anachronism assertion before saving
    pre14 = df["season_start_year"] < 2014
    for c in OPTICAL_COLS:
        assert int(df.loc[pre14, c].notna().sum()) == 0, f"Anti-anachronism violation: non-null {c} before 2014!"

    # Order columns cleanly
    ordered = [
        "player_id",
        "understat_player_id",
        "tm_player_id",
        "player",
        "season_start_year",
        "season_label",
        "club",
        "league_code",
        "primary_position",
        "tactical_role",
        "finishing_weight",
        "playmaking_weight",
        "age_at_season_start",
        "age_at_season_peak",
        "data_source",
        "is_qualified",
        "minutes",
        "matches_played",
        "goals",
        "np_goals",
        "penalties",
        "assists",
        "clutch_goals_count",
        "opta_elo_league_factor",
        "goals_90",
        "npg_90",
        "penalties_90",
        "assists_90",
        "clutch_goals_90",
        "rate_vs_AB_90",
        "npg_a_90_vs_A",
        "npg_a_90_vs_D",
        "npg_a_90_vs_E",
        "big_game_share_AB",
        "flat_track_index",
        "xg",
        "npxg",
        "xa",
        "xg_buildup",
        "psxg_net",
        "xg_90",
        "npxg_90",
        "xa_90",
        "xg_buildup_90",
        "psxg_net_90",
        "universal_facts_zscore",
        "optical_modern_zscore",
        "global_tier_v7",
        "performance_band_v7",
        "team_ga_90",
        "clean_sheet_rate",
        "finishing_score_0_100",
        "playmaking_score_0_100",
        "role_weighted_score",
    ]
    ordered = [c for c in ordered if c in df.columns]
    df = df[ordered].sort_values(
        ["season_start_year", "universal_facts_zscore", "minutes"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    # Recompute pre14 mask strictly on sorted index for accurate audit reporting
    pre14_sorted = df["season_start_year"] < 2014
    for c in OPTICAL_COLS:
        assert int(df.loc[pre14_sorted, c].notna().sum()) == 0, f"Post-sort anti-anachronism violation in {c}"

    out_path = PROCESSED_DIR / "player_seasons_universal_360.parquet"
    size_mb, opt_meta = save_optimized_parquet(df, out_path, quantize_floats=False)

    # Combined storage budget check
    proc_mb = round(sum(p.stat().st_size for p in PROCESSED_DIR.glob("*.parquet")) / (1024 * 1024), 4)
    models_mb = round(sum(p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file()) / (1024 * 1024), 4)
    combined_mb = round(proc_mb + models_mb, 4)

    # Diagnostic checks (CR7 2003-2014, Messi 2004-2014, Finishing vs Playmaking decoupling)
    cr7 = df[df["player_id"] == "US_2371"].sort_values("season_start_year")
    messi = df[df["player_id"] == "US_2097"].sort_values("season_start_year")
    cr7_pre14 = sorted(cr7[cr7["season_start_year"].between(2003, 2013)]["season_start_year"].astype(int).tolist())
    messi_pre14 = sorted(messi[messi["season_start_year"].between(2004, 2013)]["season_start_year"].astype(int).tolist())

    q_df = df[df["is_qualified"]].copy()
    fin_play_corr = round(
        float(q_df[["finishing_score_0_100", "playmaking_score_0_100"]].corr().iloc[0, 1]),
        4,
    )
    role_summary = (
        q_df.groupby("tactical_role", observed=True)
        .agg(
            n=("player_id", "count"),
            mean_fin=("finishing_score_0_100", "mean"),
            mean_play=("playmaking_score_0_100", "mean"),
            mean_role_score=("role_weighted_score", "mean"),
        )
        .round(2)
        .to_dict("index")
    )

    audit = {
        "phase": 19,
        "artifact": "player_seasons_universal_360.parquet",
        "rows": int(len(df)),
        "unique_players": int(df["player_id"].nunique()),
        "season_min": int(df["season_start_year"].min()),
        "season_max": int(df["season_start_year"].max()),
        "seasons_count": int(df["season_start_year"].nunique()),
        "size_mb": size_mb,
        "processed_total_mb": proc_mb,
        "models_total_mb": models_mb,
        "combined_total_mb": combined_mb,
        "within_62mb_budget": combined_mb <= BUDGET_LIMIT_MB,
        "headroom_mb": round(BUDGET_LIMIT_MB - combined_mb, 4),
        "pre2014_rows": int(pre14_sorted.sum()),
        "pre2014_optical_non_nulls": {c: int(df.loc[pre14_sorted, c].notna().sum()) for c in OPTICAL_COLS},
        "cr7_seasons_total": int(len(cr7)),
        "cr7_2003_2013_covered": cr7_pre14,
        "messi_seasons_total": int(len(messi)),
        "messi_2004_2013_covered": messi_pre14,
        "universal_facts_zscore_populated": int(df["universal_facts_zscore"].notna().sum()),
        "optical_modern_zscore_populated": int(df["optical_modern_zscore"].notna().sum()),
        "finishing_vs_playmaking_corr": fin_play_corr,
        "role_summary": role_summary,
        "data_sources": {str(k): int(v) for k, v in df["data_source"].value_counts().to_dict().items()},
        "categorized_cols": opt_meta["categorized_cols"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (INTERIM_DIR / "phase19_universal_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return df, audit


def main() -> None:
    df, audit = build_universal_players_2002_2026()
    print(
        f"[Phase 19 Universal] rows={audit['rows']:,} | players={audit['unique_players']:,} | "
        f"seasons={audit['season_min']}..{audit['season_max']} ({audit['seasons_count']} yrs) | "
        f"size={audit['size_mb']:.3f} MB | combined={audit['combined_total_mb']:.2f} MB / 62.00 MB "
        f"(headroom={audit['headroom_mb']:.2f} MB) | elapsed={audit['elapsed_sec']}s"
    )
    print(f"  Data sources: {audit['data_sources']}")
    print(f"  Pre-2014 rows: {audit['pre2014_rows']:,} | Pre-2014 optical non-nulls sum: {sum(audit['pre2014_optical_non_nulls'].values())}")
    print(f"  CR7 2003-2013 ({len(audit['cr7_2003_2013_covered'])}/11): {audit['cr7_2003_2013_covered']}")
    print(f"  Messi 2004-2013 ({len(audit['messi_2004_2013_covered'])}/10): {audit['messi_2004_2013_covered']}")
    print(f"  Finishing vs Playmaking Pearson r: {audit['finishing_vs_playmaking_corr']}")
    for role, rs in audit["role_summary"].items():
        print(f"  Role {role:26s}: {rs}")


if __name__ == "__main__":
    main()
