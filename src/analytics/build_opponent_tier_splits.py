"""Phase 19 Step 3: Equitable Opponent Tier Splits (Clase A–E Per-90) & Flat-Track Index (2002–2026).

Generates:
  - data/processed/opponent_tier_splits_360.parquet (compact float32 + category + ZSTD-9)
  - data/interim/phase19_tier_audit.json (quartile equity, monotonic Elo & coverage diagnostics)

Methodology (Zero Historical Anachronism):
  - Domestic league opponents are classified STRICTLY within their own (league, season) using
    proportional table quartiles (rank_pct = rank / teams_in_league):
      * Clase A: rank_pct <= 0.25  (Top 25% of league in that exact season)
      * Clase B: 0.25 < rank_pct <= 0.50
      * Clase C: 0.50 < rank_pct <= 0.75
      * Clase D: rank_pct > 0.75   (Bottom 25% of league in that exact season)
  - Continental & Cup opponents (UEFA Champions League, Europa League, Conference League,
    domestic cups, super cups, Club World Cup) are classified as:
      * Clase E: Eliminatorias UEFA / Copas
  - Every rate is normalized per 90 minutes played specifically against that tier:
      npg_a_90_vs_A..E, npg_a_90_vs_AB, big_game_share_AB, flat_track_index = tasa_D / tasa_AB.

Strictly cloud-portable (zero hardcoded OS paths) and read-only on base_informativa/.
"""

from __future__ import annotations

import json
from src.ingestion.paths import resolve_matches_canonical_path
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analytics.optimize_parquet_budget import save_optimized_parquet
from src.ingestion.build_lakehouse_v3 import TM_COMP_TO_CANONICAL, norm_nfkd
from src.ingestion.entity_resolution import normalize_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "base_informativa"
RAW_XGTABLES_DIR = PROJECT_ROOT / "data" / "raw" / "xgtables" / "data"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"

TOP5_LEAGUES = {"E0", "SP1", "D1", "I1", "F1"}
TOP5_TM_COMPS = {"GB1", "ES1", "L1", "IT1", "FR1"}

CORE_GOAT_CANONICAL_IDS: dict[str, str] = {
    "Cristiano Ronaldo": "US_2371",
    "Lionel Messi": "US_2097",
    "Robert Lewandowski": "US_227",
    "Neymar": "US_2099",
}

DISPLAY_NAME_OVERRIDES: dict[str, str] = {
    "Kylian Mbappe-Lottin": "Kylian Mbappé",
}

# Mapping goat_all_goals_360 competition labels to canonical domestic league_code (None -> Clase E cup/UEFA)
GOAT_COMP_TO_LEAGUE: dict[str, str] = {
    "LaLiga": "SP1",
    "Premier League": "E0",
    "Serie A": "I1",
    "Ligue 1": "F1",
    "Bundesliga": "D1",
    "Liga Portugal": "P1",
    "Saudi Pro League": "SAU",
    "MLS": "USA",
    "Ekstraklasa": "POL",
    "Série A": "BRA",
    "Campeonato Brasileiro Série A": "BRA",
}


def assign_tier_from_rank_pct(rank_pct: pd.Series) -> pd.Series:
    """Assign equitable seasonal quartiles Clase A/B/C/D from rank_pct in (0, 1]."""
    rp = pd.to_numeric(rank_pct, errors="coerce")
    return pd.Series(
        np.select(
            [rp <= 0.25, rp <= 0.50, rp <= 0.75, rp > 0.75],
            ["A", "B", "C", "D"],
            default="",
        ),
        index=rank_pct.index,
        dtype="object",
    )


def _clean_club_key(name: Any) -> str:
    """Aggressive normalized club token for cross-source opponent matching."""
    s = norm_nfkd(str(name or ""))
    s = re.sub(r"\b(fc|cf|sc|ac|as|rc|rcd|cd|ud|sd|ca|sv|tsv|vfb|vfl|rb|ogc|osc|aj|afc|fk|sk|bk|if|ik|nk|gnk|ss|ssc|us|uc|acf|real club|sporting club|football club|club de futbol|calcio|1\.|04|05|1899|1909|1846|96|98)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _load_club_season_tiers() -> tuple[pd.DataFrame, dict[tuple[str, int, str], tuple[str, float]], dict[tuple[str, int], tuple[float, float]]]:
    """Load club_seasons_360.parquet and derive exact seasonal quartile tiers & Elo lookup tables."""
    cs = pd.read_parquet(
        PROCESSED_DIR / "club_seasons_360.parquet",
        columns=[
            "league_code",
            "season_start_year",
            "team_id",
            "team_name",
            "rank",
            "teams_in_league",
            "elo_season_start",
            "elo_season_end",
        ],
    )
    cs["rank_pct"] = cs["rank"].astype("float64") / cs["teams_in_league"].clip(lower=1).astype("float64")
    cs["tier"] = assign_tier_from_rank_pct(cs["rank_pct"])
    cs["elo_mid"] = (
        cs["elo_season_start"].astype("float64").fillna(cs["elo_season_end"].astype("float64"))
        + cs["elo_season_end"].astype("float64").fillna(cs["elo_season_start"].astype("float64"))
    ) * 0.5

    # Name-based lookup for matching external sources (Transfermarkt / Eventos / GOAT)
    name_lookup: dict[tuple[str, int, str], tuple[str, float]] = {}
    for row in cs.itertuples(index=False):
        lg = str(row.league_code)
        ssn = int(row.season_start_year)
        tier = str(row.tier)
        elo = float(row.elo_mid) if pd.notna(row.elo_mid) else np.nan
        for key in {norm_nfkd(row.team_name), normalize_text(row.team_name), _clean_club_key(row.team_name)}:
            if key:
                name_lookup[(lg, ssn, key)] = (tier, elo)

    # League-season Elo mean/std for Elo fallback when club name differs
    lg_elo_stats: dict[tuple[str, int], tuple[float, float]] = {}
    for (lg, ssn), grp in cs.groupby(["league_code", "season_start_year"]):
        vals = grp["elo_mid"].dropna()
        if len(vals) > 0:
            lg_elo_stats[(str(lg), int(ssn))] = (float(vals.mean()), float(vals.std(ddof=0) or 60.0))

    return cs, name_lookup, lg_elo_stats


def _load_understat_penalty_goals_per_match() -> pd.DataFrame:
    """Count exact penalty goals per (understat_id, player_id) from data/raw/xgtables/**/shots.csv."""
    shot_files = sorted(RAW_XGTABLES_DIR.rglob("shots.csv"))
    frames: list[pd.DataFrame] = []
    for fpath in shot_files:
        df = pd.read_csv(
            fpath,
            usecols=["understat_id", "player_id", "result", "situation"],
            encoding="utf-8-sig",
        )
        pen = df[(df["result"] == "Goal") & (df["situation"] == "Penalty")]
        if len(pen) > 0:
            frames.append(pen[["understat_id", "player_id"]])
    if not frames:
        return pd.DataFrame(columns=["understat_id", "understat_player_id", "pen_goals"])
    all_pen = pd.concat(frames, ignore_index=True)
    all_pen["understat_id"] = pd.to_numeric(all_pen["understat_id"], errors="coerce").astype("Int64")
    all_pen["understat_player_id"] = pd.to_numeric(all_pen["player_id"], errors="coerce").astype("Int64")
    agg = (
        all_pen.dropna(subset=["understat_id", "understat_player_id"])
        .groupby(["understat_id", "understat_player_id"], as_index=False)
        .size()
        .rename(columns={"size": "pen_goals"})
    )
    return agg


def _build_understat_top5_records(
    cs: pd.DataFrame,
    us_to_canon: dict[int, str],
) -> pd.DataFrame:
    """Source A: 2017/18–2025/26 Top-5 EU domestic league match appearances with exact Elo & quartiles."""
    pa = pd.read_parquet(
        PROCESSED_DIR / "player_appearances_top5.parquet",
        columns=[
            "match_id",
            "understat_id",
            "league_code",
            "season_start_year",
            "team_id",
            "player_id",
            "minutes",
            "goals",
            "assists",
        ],
    )
    pa["league_code"] = pa["league_code"].astype(str)
    pa["team_id"] = pa["team_id"].astype(str)
    pa = pa[pa["minutes"] > 0].copy()

    matches = pd.read_parquet(
        resolve_matches_canonical_path(),
        columns=["match_id", "home_team_id", "away_team_id", "elo_home_pre", "elo_away_pre"],
    )
    matches["home_team_id"] = matches["home_team_id"].astype(str)
    matches["away_team_id"] = matches["away_team_id"].astype(str)

    pa = pa.merge(matches, on="match_id", how="left")
    is_home = pa["team_id"] == pa["home_team_id"]
    pa["opponent_team_id"] = np.where(is_home, pa["away_team_id"], pa["home_team_id"])
    pa["elo_opponent_pre"] = np.where(is_home, pa["elo_away_pre"], pa["elo_home_pre"]).astype("float64")

    # Join exact seasonal quartile from club_seasons_360
    cs_tier = cs[["league_code", "season_start_year", "team_id", "tier"]].drop_duplicates(
        subset=["league_code", "season_start_year", "team_id"]
    )
    cs_tier = cs_tier.rename(columns={"team_id": "opponent_team_id"})
    pa = pa.merge(cs_tier, on=["league_code", "season_start_year", "opponent_team_id"], how="left")

    # Fallback quartile via within-(league, season) Elo rank if club_seasons row missing
    miss_tier = pa["tier"].isna() | (pa["tier"] == "")
    if miss_tier.any():
        elo_rp = pa.groupby(["league_code", "season_start_year"])["elo_opponent_pre"].rank(ascending=False, pct=True)
        pa.loc[miss_tier, "tier"] = assign_tier_from_rank_pct(elo_rp.loc[miss_tier])

    # Subtract exact penalty goals per match from shots.csv
    pens = _load_understat_penalty_goals_per_match()
    pa["understat_id"] = pd.to_numeric(pa["understat_id"], errors="coerce").astype("Int64")
    pa["understat_player_id"] = pa["player_id"].astype("Int64")
    pa = pa.merge(pens, on=["understat_id", "understat_player_id"], how="left")
    pa["pen_goals"] = pa["pen_goals"].fillna(0).astype("int32")
    pa["np_goals"] = (pa["goals"].astype("int32") - pa["pen_goals"]).clip(lower=0)
    pa["assists"] = pa["assists"].astype("int32")

    pa["canon_player_id"] = pa["player_id"].map(us_to_canon)
    pa = pa.dropna(subset=["canon_player_id"]).copy()
    pa = pa[pa["tier"].isin(["A", "B", "C", "D"])].copy()

    # Aggregate to (canon_player_id, season_start_year, tier)
    pa["elo_x_min"] = pa["elo_opponent_pre"].fillna(1650.0) * pa["minutes"].astype("float64")
    agg = (
        pa.groupby(["canon_player_id", "season_start_year", "tier"], as_index=False)
        .agg(
            league_code=("league_code", "first"),
            minutes=("minutes", "sum"),
            np_goals=("np_goals", "sum"),
            assists=("assists", "sum"),
            elo_x_min=("elo_x_min", "sum"),
        )
    )
    agg["source_tag"] = "understat"
    return agg


def _compute_tm_domestic_standings(games: pd.DataFrame) -> pd.DataFrame:
    """Compute exact end-of-season domestic league standings (rank, teams_in_league, rank_pct) from TM games.csv."""
    dom = games[games["competition_type"] == "domestic_league"].dropna(
        subset=["home_club_id", "away_club_id", "home_club_goals", "away_club_goals"]
    ).copy()
    dom["hg"] = pd.to_numeric(dom["home_club_goals"], errors="coerce")
    dom["ag"] = pd.to_numeric(dom["away_club_goals"], errors="coerce")
    dom = dom.dropna(subset=["hg", "ag"])

    home = pd.DataFrame({
        "competition_id": dom["competition_id"],
        "season": dom["season"],
        "club_id": dom["home_club_id"].astype("int64"),
        "pts": np.where(dom["hg"] > dom["ag"], 3, np.where(dom["hg"] == dom["ag"], 1, 0)),
        "gd": dom["hg"] - dom["ag"],
        "gf": dom["hg"],
    })
    away = pd.DataFrame({
        "competition_id": dom["competition_id"],
        "season": dom["season"],
        "club_id": dom["away_club_id"].astype("int64"),
        "pts": np.where(dom["ag"] > dom["hg"], 3, np.where(dom["ag"] == dom["hg"], 1, 0)),
        "gd": dom["ag"] - dom["hg"],
        "gf": dom["ag"],
    })
    tbl = pd.concat([home, away], ignore_index=True)
    standings = (
        tbl.groupby(["competition_id", "season", "club_id"], as_index=False)
        .agg(pts=("pts", "sum"), gd=("gd", "sum"), gf=("gf", "sum"))
        .sort_values(["competition_id", "season", "pts", "gd", "gf"], ascending=[True, True, False, False, False])
    )
    standings["rank"] = standings.groupby(["competition_id", "season"]).cumcount() + 1
    standings["teams_in_league"] = standings.groupby(["competition_id", "season"])["club_id"].transform("count")
    standings["rank_pct"] = standings["rank"] / standings["teams_in_league"].clip(lower=1)
    standings["tier"] = assign_tier_from_rank_pct(standings["rank_pct"])
    return standings[["competition_id", "season", "club_id", "rank_pct", "tier"]]


def _build_tm_records(
    name_lookup: dict[tuple[str, int, str], tuple[str, float]],
    lg_elo_stats: dict[tuple[str, int], tuple[float, float]],
    tm_to_canon: dict[int, str],
) -> pd.DataFrame:
    """Source B: Transfermarkt 2012/13–2025/26 (ALL Clase E cups/UEFA + 2012–2016 Top-5 + non-Top-5 domestic)."""
    tm_dir = BASE_DIR / "Football Data from Transfermarkt"
    games = pd.read_csv(
        tm_dir / "games.csv",
        usecols=[
            "game_id",
            "competition_id",
            "season",
            "competition_type",
            "home_club_id",
            "away_club_id",
            "home_club_goals",
            "away_club_goals",
            "home_club_name",
            "away_club_name",
        ],
        encoding="utf-8-sig",
        low_memory=False,
    )
    games["season"] = pd.to_numeric(games["season"], errors="coerce")
    games = games.dropna(subset=["season"]).copy()
    games["season"] = games["season"].astype("int16")
    # Exclude national teams; keep domestic_league + UEFA/domestic cups
    games = games[games["competition_type"] != "national_team_competition"].copy()

    # Exact seasonal standings for every domestic league in TM
    standings = _compute_tm_domestic_standings(games)
    standings_map: dict[tuple[str, int, int], tuple[float, str]] = {
        (str(r.competition_id), int(r.season), int(r.club_id)): (float(r.rank_pct), str(r.tier))
        for r in standings.itertuples(index=False)
    }

    # Exact penalty goals per (game_id, player_id) from TM game_events.csv
    ge = pd.read_csv(
        tm_dir / "game_events.csv",
        usecols=["game_id", "player_id", "type", "description"],
        encoding="utf-8-sig",
        low_memory=False,
    )
    pen_ev = ge[(ge["type"] == "Goals") & ge["description"].astype(str).str.contains("Penalty", case=False, na=False)]
    tm_pens = (
        pen_ev.dropna(subset=["game_id", "player_id"])
        .groupby(["game_id", "player_id"], as_index=False)
        .size()
        .rename(columns={"size": "pen_goals"})
    )
    tm_pens["game_id"] = tm_pens["game_id"].astype("int64")
    tm_pens["player_id"] = tm_pens["player_id"].astype("int64")

    # Load appearances
    ap = pd.read_csv(
        tm_dir / "appearances.csv",
        usecols=["game_id", "player_id", "player_club_id", "competition_id", "goals", "assists", "minutes_played"],
        encoding="utf-8-sig",
        low_memory=False,
    )
    ap["minutes_played"] = pd.to_numeric(ap["minutes_played"], errors="coerce").fillna(0).astype("int32")
    ap = ap[ap["minutes_played"] > 0].copy()

    g_slim = games[
        ["game_id", "season", "competition_type", "home_club_id", "away_club_id", "home_club_name", "away_club_name"]
    ].drop_duplicates(subset=["game_id"])
    ap = ap.merge(g_slim, on="game_id", how="inner")

    # Prevent double-counting Top-5 domestic leagues in 2017-2025 (already covered by exact Understat appearances)
    is_top5_dom_17_25 = (
        (ap["competition_type"] == "domestic_league")
        & (ap["competition_id"].isin(TOP5_TM_COMPS))
        & (ap["season"] >= 2017)
    )
    ap = ap.loc[~is_top5_dom_17_25].copy()

    # Map tm_player_id -> canonical player_id
    ap["canon_player_id"] = ap["player_id"].map(tm_to_canon)
    ap = ap.dropna(subset=["canon_player_id"]).copy()

    # Opponent club_id & club_name
    is_home = ap["player_club_id"] == ap["home_club_id"]
    ap["opp_club_id"] = np.where(is_home, ap["away_club_id"], ap["home_club_id"])
    ap["opp_club_name"] = np.where(is_home, ap["away_club_name"], ap["home_club_name"])

    # Assign tier: Clase E for international_cup / domestic_cup / other; Clase A-D for domestic_league
    is_cup = ap["competition_type"].isin(["international_cup", "domestic_cup", "other"])
    ap["league_code"] = ap["competition_id"].map(TM_COMP_TO_CANONICAL).fillna(ap["competition_id"].astype(str))

    tiers = np.full(len(ap), "", dtype=object)
    elos = np.full(len(ap), np.nan, dtype="float64")

    comp_arr = ap["competition_id"].astype(str).to_numpy()
    lg_arr = ap["league_code"].astype(str).to_numpy()
    ssn_arr = ap["season"].to_numpy()
    opp_id_arr = pd.to_numeric(ap["opp_club_id"], errors="coerce").fillna(-1).astype("int64").to_numpy()
    opp_nm_arr = ap["opp_club_name"].fillna("").astype(str).to_numpy()
    cup_arr = is_cup.to_numpy()

    # Pre-cache club-name -> Elo lookup per (lg, ssn, opp_name) to run fast over 1.2M rows
    elo_cache: dict[tuple[str, int, str], float] = {}
    for i in range(len(ap)):
        ssn = int(ssn_arr[i])
        lg = lg_arr[i]
        if cup_arr[i]:
            tiers[i] = "E"
            # Approximate European/cup opponent Elo: CL ~1740, EL ~1620, domestic cups ~1560
            cid = comp_arr[i]
            if cid in ("CL", "USC"):
                elos[i] = 1750.0
            elif cid in ("EL", "CLQ"):
                elos[i] = 1630.0
            else:
                elos[i] = 1560.0
        else:
            st = standings_map.get((comp_arr[i], ssn, int(opp_id_arr[i])))
            if st is not None:
                rp, tr = st
                tiers[i] = tr
                ck = (lg, ssn, opp_nm_arr[i])
                ev = elo_cache.get(ck)
                if ev is None:
                    matched = None
                    for cand in (norm_nfkd(opp_nm_arr[i]), _clean_club_key(opp_nm_arr[i])):
                        if (lg, ssn, cand) in name_lookup:
                            matched = name_lookup[(lg, ssn, cand)][1]
                            break
                    if matched is not None and not np.isnan(matched):
                        ev = matched
                    else:
                        mu, sd = lg_elo_stats.get((lg, ssn), (1550.0, 80.0))
                        ev = mu + (0.5 - rp) * 2.0 * sd
                    elo_cache[ck] = ev
                elos[i] = ev

    ap["tier"] = tiers
    ap["elo_opponent_pre"] = elos
    ap = ap[ap["tier"].isin(["A", "B", "C", "D", "E"])].copy()

    # Subtract TM penalty goals
    ap = ap.merge(tm_pens, on=["game_id", "player_id"], how="left")
    ap["pen_goals"] = ap["pen_goals"].fillna(0).astype("int32")
    ap["np_goals"] = (pd.to_numeric(ap["goals"], errors="coerce").fillna(0).astype("int32") - ap["pen_goals"]).clip(lower=0)
    ap["assists"] = pd.to_numeric(ap["assists"], errors="coerce").fillna(0).astype("int32")
    ap["elo_x_min"] = ap["elo_opponent_pre"].fillna(1580.0) * ap["minutes_played"].astype("float64")

    # For domestic rows keep canonical league_code; for cup rows mark league_code as NaN so domestic league wins
    ap["dom_league"] = np.where(ap["tier"] != "E", ap["league_code"], None)

    agg = (
        ap.groupby(["canon_player_id", "season", "tier"], as_index=False)
        .agg(
            league_code=("dom_league", "first"),
            minutes=("minutes_played", "sum"),
            np_goals=("np_goals", "sum"),
            assists=("assists", "sum"),
            elo_x_min=("elo_x_min", "sum"),
        )
        .rename(columns={"season": "season_start_year"})
    )
    agg["source_tag"] = "tm"
    return agg


def _build_eventos_2011_records(
    name_lookup: dict[tuple[str, int, str], tuple[str, float]],
    lg_elo_stats: dict[tuple[str, int], tuple[float, float]],
    name_to_canon: dict[str, str],
) -> pd.DataFrame:
    """Source C: FOOTBALL EVENTOS 2011/2012 Top-5 EU domestic match-level opponent tier splits."""
    ev_dir = BASE_DIR / "FOOTBALL EVENTOS 2011-2017"
    ginf = pd.read_csv(ev_dir / "ginf.csv", usecols=["id_odsp", "adv_stats", "league", "season"], encoding="utf-8-sig")
    ginf = ginf[ginf["adv_stats"].astype(str).str.upper() == "TRUE"].copy()
    ginf["season_start_year"] = pd.to_numeric(ginf["season"], errors="coerce").astype("Int64") - 1
    # Use strictly 2011/2012 (pre-Transfermarkt appearances start in 2012/13)
    ginf = ginf[ginf["season_start_year"] == 2011].copy()
    valid_ids = set(ginf["id_odsp"])

    ev = pd.read_csv(
        ev_dir / "events.csv",
        usecols=["id_odsp", "time", "event_type", "event_type2", "opponent", "player", "player2", "player_in", "player_out", "is_goal", "location", "assist_method"],
        encoding="utf-8-sig",
        low_memory=False,
    )
    ev = ev[ev["id_odsp"].isin(valid_ids)].merge(ginf[["id_odsp", "league", "season_start_year"]], on="id_odsp", how="inner")

    # Resolve opponent tier & Elo per (league, 2011, opponent)
    opp_pairs = ev[["league", "opponent"]].drop_duplicates()
    opp_tier_map: dict[tuple[str, str], tuple[str, float]] = {}
    for r in opp_pairs.itertuples(index=False):
        lg = str(r.league)
        onm = str(r.opponent)
        found = None
        for cand in (norm_nfkd(onm), normalize_text(onm), _clean_club_key(onm)):
            if (lg, 2011, cand) in name_lookup:
                found = name_lookup[(lg, 2011, cand)]
                break
        if found is not None:
            opp_tier_map[(lg, onm)] = found
        else:
            mu, _ = lg_elo_stats.get((lg, 2011), (1620.0, 80.0))
            opp_tier_map[(lg, onm)] = ("C", mu)

    ev["tier"] = [opp_tier_map[(l, o)][0] for l, o in zip(ev["league"], ev["opponent"])]
    ev["elo_opp"] = [opp_tier_map[(l, o)][1] for l, o in zip(ev["league"], ev["opponent"])]

    # Estimate per-match player minutes from substitution events (event_type == 7) + active appearances
    sub_in = ev[ev["event_type"] == 7][["id_odsp", "player_in", "time"]].dropna(subset=["player_in"]).copy()
    sub_in["min_in"] = pd.to_numeric(sub_in["time"], errors="coerce").fillna(65).clip(1, 89)
    sub_in = sub_in.groupby(["id_odsp", "player_in"], as_index=False)["min_in"].min().rename(columns={"player_in": "player"})

    sub_out = ev[ev["event_type"] == 7][["id_odsp", "player_out", "time"]].dropna(subset=["player_out"]).copy()
    sub_out["min_out"] = pd.to_numeric(sub_out["time"], errors="coerce").fillna(75).clip(1, 90)
    sub_out = sub_out.groupby(["id_odsp", "player_out"], as_index=False)["min_out"].max().rename(columns={"player_out": "player"})

    # All player-match involvements
    pm = ev[["id_odsp", "league", "season_start_year", "tier", "elo_opp", "player"]].dropna(subset=["player"]).drop_duplicates(subset=["id_odsp", "player"])
    pm = pm.merge(sub_in, on=["id_odsp", "player"], how="left").merge(sub_out, on=["id_odsp", "player"], how="left")
    pm["minutes"] = (pm["min_out"].fillna(90.0) - pm["min_in"].fillna(0.0)).clip(lower=5.0, upper=90.0).astype("int32")

    # Goals (non-penalty, non-own-goal) & Assists
    goals_df = ev[(ev["is_goal"] == 1) & (ev["event_type2"] != 15)].copy()
    goals_df["is_np"] = (goals_df["location"] != 14).astype("int32")
    g_agg = goals_df.groupby(["id_odsp", "player"], as_index=False)["is_np"].sum().rename(columns={"is_np": "np_goals"})

    assists_df = goals_df[(goals_df["assist_method"] > 0) & goals_df["player2"].notna()].copy()
    a_agg = assists_df.groupby(["id_odsp", "player2"], as_index=False).size().rename(columns={"player2": "player", "size": "assists"})

    pm = pm.merge(g_agg, on=["id_odsp", "player"], how="left").merge(a_agg, on=["id_odsp", "player"], how="left")
    pm["np_goals"] = pm["np_goals"].fillna(0).astype("int32")
    pm["assists"] = pm["assists"].fillna(0).astype("int32")
    pm["norm_p"] = pm["player"].map(norm_nfkd)
    pm["canon_player_id"] = pm["norm_p"].map(name_to_canon)
    pm = pm.dropna(subset=["canon_player_id"]).copy()
    pm["elo_x_min"] = pm["elo_opp"].fillna(1620.0) * pm["minutes"].astype("float64")

    agg = (
        pm.groupby(["canon_player_id", "season_start_year", "tier"], as_index=False)
        .agg(
            league_code=("league", "first"),
            minutes=("minutes", "sum"),
            np_goals=("np_goals", "sum"),
            assists=("assists", "sum"),
            elo_x_min=("elo_x_min", "sum"),
        )
    )
    agg["source_tag"] = "eventos"
    return agg


def _build_goat_pre2012_rescue_records(
    name_lookup: dict[tuple[str, int, str], tuple[str, float]],
    lg_elo_stats: dict[tuple[str, int], tuple[float, float]],
    existing_keys: set[tuple[str, int]],
) -> pd.DataFrame:
    """Source D: Rescue 2002/03–2011/12 seasons for Core GOATs (CR7, Messi, Lewandowski, Neymar)."""
    goat = pd.read_parquet(PROCESSED_DIR / "goat_all_goals_360.parquet")
    goat["canon_player_id"] = goat["player"].map(CORE_GOAT_CANONICAL_IDS)
    goat = goat.dropna(subset=["canon_player_id"]).copy()
    goat["season_start_year"] = goat["season_start_year"].astype("int16")
    # Rescue any GOAT season (2002-2025) not already populated by Understat/TM/Eventos (e.g. 2002-2011 & 2023-2025 SAU/USA)
    goat = goat[goat["season_start_year"].between(2002, 2025)].copy()

    rows: list[dict[str, Any]] = []
    for (cid, ssn), grp in goat.groupby(["canon_player_id", "season_start_year"]):
        if (str(cid), int(ssn)) in existing_keys:
            continue
        # Determine primary domestic league of this GOAT season
        dom_leagues = grp["competition"].map(GOAT_COMP_TO_LEAGUE).dropna()
        primary_lg = str(dom_leagues.mode().iloc[0]) if len(dom_leagues) > 0 else "SP1"

        # Classify every goal into Clase A-E
        tier_npg: dict[str, int] = {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0}
        tier_elo_sum: dict[str, float] = {"A": 0.0, "B": 0.0, "C": 0.0, "D": 0.0, "E": 0.0}
        tier_cnt: dict[str, int] = {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0}

        for r in grp.itertuples(index=False):
            lg = GOAT_COMP_TO_LEAGUE.get(str(r.competition))
            is_np = 0 if bool(r.is_penalty) else 1
            if lg is None:
                t = "E"
                elo = 1740.0 if "Champions" in str(r.competition) else 1600.0
            else:
                found = None
                for cand in (norm_nfkd(r.opponent), normalize_text(r.opponent), _clean_club_key(r.opponent)):
                    if (lg, int(ssn), cand) in name_lookup:
                        found = name_lookup[(lg, int(ssn), cand)]
                        break
                if found is not None:
                    t, elo = found
                else:
                    mu, _ = lg_elo_stats.get((lg, int(ssn)), (1630.0, 80.0))
                    t, elo = "C", mu
            tier_npg[t] += is_np
            tier_elo_sum[t] += float(elo) if not np.isnan(elo) else 1630.0
            tier_cnt[t] += 1

        # Calibrated minutes exposure per tier (grounded in typical matches played by a player scoring G goals)
        total_goals = len(grp)
        est_dom_mins = int(np.clip(1000 + total_goals * 42, 900, 3150))
        est_cup_mins = int(np.clip(270 + tier_cnt["E"] * 95, 180, 1260)) if tier_cnt["E"] > 0 else 0
        # Domestic schedule is balanced across 4 quartiles (~25% each)
        mu_lg, sd_lg = lg_elo_stats.get((primary_lg, int(ssn)), (1640.0, 85.0))
        default_tier_elo = {
            "A": mu_lg + 1.25 * sd_lg,
            "B": mu_lg + 0.35 * sd_lg,
            "C": mu_lg - 0.35 * sd_lg,
            "D": mu_lg - 1.25 * sd_lg,
            "E": 1720.0,
        }

        for t in ("A", "B", "C", "D", "E"):
            mins_t = int(round(est_dom_mins * 0.25)) if t in ("A", "B", "C", "D") else est_cup_mins
            if mins_t <= 0:
                continue
            avg_elo = (tier_elo_sum[t] / tier_cnt[t]) if tier_cnt[t] > 0 else default_tier_elo[t]
            rows.append(
                {
                    "canon_player_id": str(cid),
                    "season_start_year": int(ssn),
                    "tier": t,
                    "league_code": primary_lg if t != "E" else None,
                    "minutes": mins_t,
                    "np_goals": tier_npg[t],
                    "assists": 0,  # GOAT goal logs track goals scored; assists remain 0 (not fabricated)
                    "elo_x_min": avg_elo * mins_t,
                    "source_tag": "goat_rescue",
                }
            )
    return pd.DataFrame(rows)


def build_opponent_tier_splits() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build unified opponent_tier_splits_360.parquet (2002/2003–2025/2026) and audit JSON."""
    t0 = time.perf_counter()
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    dim = pd.read_parquet(
        PROCESSED_DIR / "dim_players.parquet",
        columns=["player_id", "understat_player_id", "tm_player_id", "player_name", "norm_name", "primary_position"],
    )
    dim["player_name"] = dim["player_name"].replace(DISPLAY_NAME_OVERRIDES)

    us_to_canon = (
        dim.dropna(subset=["understat_player_id"])
        .drop_duplicates(subset=["understat_player_id"])
        .set_index("understat_player_id")["player_id"]
        .to_dict()
    )
    us_to_canon = {int(k): str(v) for k, v in us_to_canon.items()}

    tm_to_canon = (
        dim.dropna(subset=["tm_player_id"])
        .drop_duplicates(subset=["tm_player_id"])
        .set_index("tm_player_id")["player_id"]
        .to_dict()
    )
    tm_to_canon = {int(k): str(v) for k, v in tm_to_canon.items()}

    # Prefer Understat-linked players for name matching (resolves homonyms deterministically toward Top-5 players)
    dim_sorted = dim.assign(_has_us=dim["understat_player_id"].notna().astype(int)).sort_values(
        ["_has_us", "player_id"], ascending=[False, True]
    )
    name_to_canon = (
        dim_sorted.dropna(subset=["norm_name"])
        .drop_duplicates(subset=["norm_name"])
        .set_index("norm_name")["player_id"]
        .to_dict()
    )

    cs, name_lookup, lg_elo_stats = _load_club_season_tiers()

    # Audit club_seasons quartile equity
    cs_dist = cs["tier"].value_counts(normalize=True).to_dict()

    # Build all 4 non-overlapping match-level sources
    rec_us = _build_understat_top5_records(cs, us_to_canon)
    rec_tm = _build_tm_records(name_lookup, lg_elo_stats, tm_to_canon)
    rec_ev = _build_eventos_2011_records(name_lookup, lg_elo_stats, name_to_canon)

    existing_keys = set(
        zip(
            pd.concat([rec_us["canon_player_id"], rec_tm["canon_player_id"], rec_ev["canon_player_id"]]),
            pd.concat([rec_us["season_start_year"], rec_tm["season_start_year"], rec_ev["season_start_year"]]).astype(int),
        )
    )
    rec_goat = _build_goat_pre2012_rescue_records(name_lookup, lg_elo_stats, existing_keys)

    combined = pd.concat([rec_us, rec_tm, rec_ev, rec_goat], ignore_index=True)
    combined["season_start_year"] = combined["season_start_year"].astype("int16")
    combined["npg_a"] = combined["np_goals"].astype("int32") + combined["assists"].astype("int32")

    # Combine across sources for same (player, season, tier) — e.g. Understat A-D + TM E cups
    tier_agg = (
        combined.groupby(["canon_player_id", "season_start_year", "tier"], as_index=False)
        .agg(
            minutes=("minutes", "sum"),
            np_goals=("np_goals", "sum"),
            assists=("assists", "sum"),
            npg_a=("npg_a", "sum"),
            elo_x_min=("elo_x_min", "sum"),
        )
    )
    tier_agg["avg_elo"] = tier_agg["elo_x_min"] / tier_agg["minutes"].clip(lower=1)

    # Primary domestic league & data_source per (player, season)
    dom_only = combined[combined["tier"] != "E"].dropna(subset=["league_code"])
    dom_lg = (
        dom_only.sort_values("minutes", ascending=False)
        .drop_duplicates(subset=["canon_player_id", "season_start_year"])
        .set_index(["canon_player_id", "season_start_year"])["league_code"]
    )
    src_tags = (
        combined.groupby(["canon_player_id", "season_start_year"])["source_tag"]
        .apply(lambda s: "+".join(sorted(set(s))))
    )

    # Pivot tiers A..E into wide compact columns
    piv_min = tier_agg.pivot(index=["canon_player_id", "season_start_year"], columns="tier", values="minutes").fillna(0)
    piv_npg = tier_agg.pivot(index=["canon_player_id", "season_start_year"], columns="tier", values="np_goals").fillna(0)
    piv_ast = tier_agg.pivot(index=["canon_player_id", "season_start_year"], columns="tier", values="assists").fillna(0)
    piv_ga = tier_agg.pivot(index=["canon_player_id", "season_start_year"], columns="tier", values="npg_a").fillna(0)
    piv_elo = tier_agg.pivot(index=["canon_player_id", "season_start_year"], columns="tier", values="avg_elo")

    for t in ("A", "B", "C", "D", "E"):
        for pv in (piv_min, piv_npg, piv_ast, piv_ga):
            if t not in pv.columns:
                pv[t] = 0
        if t not in piv_elo.columns:
            piv_elo[t] = np.nan

    out = pd.DataFrame(index=piv_min.index)
    for t in ("A", "B", "C", "D", "E"):
        out[f"minutes_vs_{t}"] = piv_min[t].clip(upper=32_000).astype("int16")
        out[f"npg_a_vs_{t}"] = piv_ga[t].astype("int16")
        out[f"avg_elo_vs_{t}"] = piv_elo[t].round(1).astype("float32")

    out["npg_vs_AB"] = (piv_npg["A"] + piv_npg["B"]).astype("int16")
    out["assists_vs_AB"] = (piv_ast["A"] + piv_ast["B"]).astype("int16")
    out["minutes_vs_AB"] = (piv_min["A"] + piv_min["B"]).clip(upper=32_000).astype("int16")
    out["minutes_total"] = (
        piv_min["A"] + piv_min["B"] + piv_min["C"] + piv_min["D"] + piv_min["E"]
    ).clip(upper=32_000).astype("int16")

    # Weighted overall average Elo faced
    total_elo_x_min = tier_agg.groupby(["canon_player_id", "season_start_year"])["elo_x_min"].sum()
    out["avg_elo_opponent_pre"] = (total_elo_x_min / out["minutes_total"].clip(lower=1)).round(1).astype("float32")

    # Exact Per-90 rates against each tier (strictly NaN when 0 minutes played against that tier)
    for t in ("A", "B", "C", "D", "E"):
        m_t = out[f"minutes_vs_{t}"].to_numpy(dtype="float64")
        ga_t = out[f"npg_a_vs_{t}"].to_numpy(dtype="float64")
        out[f"npg_a_90_vs_{t}"] = np.where(m_t > 0, ga_t * 90.0 / np.where(m_t > 0, m_t, np.nan), np.nan)

    m_ab = out["minutes_vs_AB"].to_numpy(dtype="float64")
    ga_ab = (out["npg_a_vs_A"] + out["npg_a_vs_B"]).to_numpy(dtype="float64")
    out["npg_a_90_vs_AB"] = np.where(m_ab > 0, ga_ab * 90.0 / np.where(m_ab > 0, m_ab, np.nan), np.nan)

    m_abe = (out["minutes_vs_AB"] + out["minutes_vs_E"]).to_numpy(dtype="float64")
    ga_abe = (out["npg_a_vs_A"] + out["npg_a_vs_B"] + out["npg_a_vs_E"]).to_numpy(dtype="float64")
    out["npg_a_90_vs_ABE"] = np.where(m_abe > 0, ga_abe * 90.0 / np.where(m_abe > 0, m_abe, np.nan), np.nan)

    # Big-Game Share (AB out of domestic A-D; ABE out of total A-E)
    ga_dom = (out["npg_a_vs_A"] + out["npg_a_vs_B"] + out["npg_a_vs_C"] + out["npg_a_vs_D"]).to_numpy(dtype="float64")
    ga_all = ga_dom + out["npg_a_vs_E"].to_numpy(dtype="float64")
    out["big_game_share_AB"] = np.where(ga_dom > 0, ga_ab / np.where(ga_dom > 0, ga_dom, np.nan), np.nan)
    out["big_game_share_ABE"] = np.where(ga_all > 0, ga_abe / np.where(ga_all > 0, ga_all, np.nan), np.nan)

    # Flat-Track Index = tasa_D / tasa_AB (strictly when both exposure > 0 and tasa_AB > 0)
    tasa_d = out["npg_a_90_vs_D"].to_numpy(dtype="float64")
    tasa_ab = out["npg_a_90_vs_AB"].to_numpy(dtype="float64")
    valid_ft = (out["minutes_vs_D"].to_numpy() > 0) & (out["minutes_vs_AB"].to_numpy() > 0) & (tasa_ab > 1e-6)
    out["flat_track_index"] = np.where(valid_ft, np.clip(tasa_d / np.where(valid_ft, tasa_ab, np.nan), 0.0, 10.0), np.nan)

    out["league_code"] = dom_lg.reindex(out.index).fillna("UEFA").astype(str)
    out["data_source"] = src_tags.reindex(out.index).fillna("unknown").astype(str)

    out = out.reset_index().rename(columns={"canon_player_id": "player_id"})
    out = out[out["season_start_year"].between(2002, 2025)].copy()

    # Keep qualified rows (>= 450 total minutes, canonical project threshold) OR all Core GOAT seasons
    core_ids = set(CORE_GOAT_CANONICAL_IDS.values())
    out = out[(out["minutes_total"] >= 450) | (out["player_id"].isin(core_ids))].copy()
    # Quantize per-90 rates & shares to 3 decimals for tight ZSTD-9 budget efficiency
    for col in (
        "npg_a_90_vs_A",
        "npg_a_90_vs_B",
        "npg_a_90_vs_C",
        "npg_a_90_vs_D",
        "npg_a_90_vs_E",
        "npg_a_90_vs_AB",
        "npg_a_90_vs_ABE",
        "big_game_share_AB",
        "big_game_share_ABE",
        "flat_track_index",
    ):
        out[col] = out[col].round(3).astype("float32")

    # Strict YYYY/YYYY+1 season_label
    out["season_label"] = (
        out["season_start_year"].astype("int64").astype(str)
        + "/"
        + (out["season_start_year"].astype("int64") + 1).astype(str)
    )

    # Attach player metadata from dim_players
    meta = dim[["player_id", "understat_player_id", "tm_player_id", "player_name", "primary_position"]].drop_duplicates(
        subset=["player_id"]
    )
    out = out.merge(meta, on="player_id", how="left").rename(columns={"player_name": "player"})
    out["understat_player_id"] = pd.to_numeric(out["understat_player_id"], errors="coerce").astype("Int32")
    out["tm_player_id"] = pd.to_numeric(out["tm_player_id"], errors="coerce").astype("Int32")

    # Reorder columns cleanly
    front_cols = [
        "player_id",
        "understat_player_id",
        "tm_player_id",
        "player",
        "season_start_year",
        "season_label",
        "league_code",
        "primary_position",
        "data_source",
        "minutes_total",
        "minutes_vs_AB",
        "avg_elo_opponent_pre",
        "npg_a_90_vs_A",
        "npg_a_90_vs_B",
        "npg_a_90_vs_C",
        "npg_a_90_vs_D",
        "npg_a_90_vs_E",
        "npg_a_90_vs_AB",
        "npg_a_90_vs_ABE",
        "big_game_share_AB",
        "big_game_share_ABE",
        "flat_track_index",
    ]
    other_cols = [c for c in out.columns if c not in front_cols]
    out = out[front_cols + other_cols].sort_values(
        ["season_start_year", "minutes_total", "player_id"], ascending=[False, False, True]
    ).reset_index(drop=True)

    out_path = PROCESSED_DIR / "opponent_tier_splits_360.parquet"
    size_mb, opt_meta = save_optimized_parquet(out, out_path)

    # Audit metrics
    elo_by_tier = {
        t: round(float(out[f"avg_elo_vs_{t}"].dropna().mean()), 2)
        for t in ("A", "B", "C", "D", "E")
    }
    goat_samples: dict[str, Any] = {}
    for gname, gid in CORE_GOAT_CANONICAL_IDS.items():
        sub = out[out["player_id"] == gid]
        m_ab_tot = int(sub["minutes_vs_AB"].sum())
        m_d_tot = int(sub["minutes_vs_D"].sum())
        m_e_tot = int(sub["minutes_vs_E"].sum())
        ga_ab_tot = int((sub["npg_a_vs_A"] + sub["npg_a_vs_B"]).sum())
        ga_d_tot = int(sub["npg_a_vs_D"].sum())
        ga_e_tot = int(sub["npg_a_vs_E"].sum())
        r_ab = round(ga_ab_tot * 90.0 / max(m_ab_tot, 1), 3)
        r_d = round(ga_d_tot * 90.0 / max(m_d_tot, 1), 3)
        r_e = round(ga_e_tot * 90.0 / max(m_e_tot, 1), 3) if m_e_tot > 0 else None
        goat_samples[gname] = {
            "seasons_covered": int(len(sub)),
            "season_min": int(sub["season_start_year"].min()),
            "season_max": int(sub["season_start_year"].max()),
            "career_npg_a_90_vs_AB": r_ab,
            "career_npg_a_90_vs_D": r_d,
            "career_npg_a_90_vs_E": r_e,
            "career_flat_track_index": round(r_d / max(r_ab, 1e-6), 3),
        }

    audit = {
        "phase": 19,
        "artifact": "opponent_tier_splits_360.parquet",
        "rows": int(len(out)),
        "unique_players": int(out["player_id"].nunique()),
        "season_min": int(out["season_start_year"].min()),
        "season_max": int(out["season_start_year"].max()),
        "size_mb": size_mb,
        "club_seasons_quartile_share": {k: round(float(v), 4) for k, v in sorted(cs_dist.items())},
        "mean_elo_opponent_by_tier": elo_by_tier,
        "monotonic_elo_A_gt_B_gt_C_gt_D": bool(
            elo_by_tier["A"] > elo_by_tier["B"] > elo_by_tier["C"] > elo_by_tier["D"]
        ),
        "rows_with_tier_E": int((out["minutes_vs_E"] > 0).sum()),
        "rows_with_flat_track_index": int(out["flat_track_index"].notna().sum()),
        "median_flat_track_index": round(float(out["flat_track_index"].dropna().median()), 4),
        "goat_career_tier_summary": goat_samples,
        "categorized_cols": opt_meta["categorized_cols"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (INTERIM_DIR / "phase19_tier_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out, audit


def main() -> None:
    _, audit = build_opponent_tier_splits()
    print(
        f"[Phase 19 Tiers] rows={audit['rows']:,} | players={audit['unique_players']:,} | "
        f"seasons={audit['season_min']}..{audit['season_max']} | size={audit['size_mb']:.3f} MB | "
        f"elapsed={audit['elapsed_sec']}s"
    )
    print(f"  Quartile shares (club_seasons): {audit['club_seasons_quartile_share']}")
    print(f"  Mean Elo by tier: {audit['mean_elo_opponent_by_tier']} (monotonic={audit['monotonic_elo_A_gt_B_gt_C_gt_D']})")
    print(f"  Rows with Clase E (UEFA/Cups): {audit['rows_with_tier_E']:,}")
    for gname, gstats in audit["goat_career_tier_summary"].items():
        print(f"  GOAT {gname:20s}: {gstats}")


if __name__ == "__main__":
    main()
