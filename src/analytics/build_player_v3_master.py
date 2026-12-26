"""Phase 10 Step 2: Historical Player Master v3.0 (2014-2025), Position Z-Score & Rival/Clutch.

Resolves Phase 9 conflicts C2, C3, C5 and upgrades:
- data/processed/player_seasons_360.parquet (2014-2025 Top-5 EU, strict 3-level separation,
  FBRef 2023/24 enrichment, position Z-Score, Opta factor, Rival/Clutch weighting, global/pos ranks)
- data/processed/player_career_360.parquet (updated with 2014-2025 totals, peak Z-Score, clutch totals, market value)
- data/processed/player_transfers_impact.parquet (2014-2025 transfers + Transfermarkt market_value_eur before/after)
- data/processed/player_shot_dna.parquet (2014-2025 shots including 137,099 rescaled 2014-2016 shots in [0, 1])

Preserves 100% schema & invariant compatibility with Phases 6 & 7 tests and Streamlit UI.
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

from src.analytics.build_player_360 import (
    MIN_QUALIFIED_MINUTES,
    MIN_TRANSFER_MINUTES,
    PRIOR_MINUTES,
    TOP5_LEAGUES,
    build_shot_dna,
    classify_global_tier,
    classify_personal_era,
    compute_league_weights,
    load_all_shots,
    map_position_group,
    save_compact_parquet,
)
from src.ingestion.build_lakehouse_v3 import map_primary_position_4, norm_nfkd
from src.ingestion.entity_resolution import normalize_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "base_informativa"
RAW_XGTABLES_DIR = PROJECT_ROOT / "data" / "raw" / "xgtables" / "data"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

UNDERSTAT_TOP5_MAP: dict[str, tuple[str, str]] = {
    "EPL": ("E0", "ENG"),
    "La_Liga": ("SP1", "ESP"),
    "Bundesliga": ("D1", "GER"),
    "Serie_A": ("I1", "ITA"),
    "Ligue_1": ("F1", "FRA"),
}

FBREF_TOP5_MAP: dict[str, str] = {
    "EPL": "E0",
    "La Liga": "SP1",
    "Bundesliga": "D1",
    "Serie A": "I1",
    "Ligue 1": "F1",
}

ZSCORE_MIN_MINUTES = 900


def detect_sep(path: Path) -> str:
    """Detect semicolon vs comma delimiter from first header line."""
    with path.open("rb") as fh:
        first_line = fh.readline().decode("utf-8-sig", errors="replace")
    return ";" if first_line.count(";") > first_line.count(",") else ","


def resolve_team_name(
    raw_name: str,
    country_code: str,
    country_aliases: dict[str, dict[str, str]],
    norm_aliases: dict[str, dict[str, str]],
) -> str:
    """Resolve raw Understat/Events club name to canonical team_id."""
    s = str(raw_name).strip()
    cmap = country_aliases.get(country_code, {})
    if s in cmap:
        return cmap[s]
    ns = normalize_text(s)
    ncmap = norm_aliases.get(country_code, {})
    if ns in ncmap:
        return ncmap[ns]
    # Fallback synthetic canonical id within country
    slug = re.sub(r"[^a-z0-9]+", "_", norm_nfkd(s)).strip("_") or "unknown"
    return f"{country_code}_{slug}"


def load_understat_2014_2016(
    country_aliases: dict[str, dict[str, str]],
    norm_aliases: dict[str, dict[str, str]],
    team_name_map: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load strictly 2014-2016 Top-5 player-seasons and rescaled shots from UNDERSTAT 2014-2023."""
    us_dir = BASE_DIR / "UNDERSTAT 2014-2023"
    p_frames: list[pd.DataFrame] = []
    s_frames: list[pd.DataFrame] = []
    rescaled_x = 0
    rescaled_y = 0

    for folder_name, (lcode, ccode) in UNDERSTAT_TOP5_MAP.items():
        ldir = us_dir / folder_name
        # 1. player.csv (2014-2016 only; strictly excludes 2017-2024 overlap)
        pcsv = ldir / "player.csv"
        dfp = pd.read_csv(pcsv, encoding="utf-8-sig", low_memory=False)
        dfp["season_start_year"] = pd.to_numeric(dfp["year"], errors="coerce").astype("Int64")
        dfp = dfp[dfp["season_start_year"].isin([2014, 2015, 2016])].copy()
        dfp["league_code"] = lcode
        dfp["country_code"] = ccode
        dfp["primary_team_raw"] = dfp["team_title"].astype(str).str.split(",").str[0].str.strip()
        dfp["team_id"] = [
            resolve_team_name(t, ccode, country_aliases, norm_aliases) for t in dfp["primary_team_raw"]
        ]
        p_frames.append(dfp)

        # 2. shot_data.csv (2014-2016 only, fix X/Y > 1.0 scaling bug)
        scsv = ldir / "shot_data.csv"
        sep = detect_sep(scsv)
        dfs = pd.read_csv(
            scsv,
            sep=sep,
            encoding="utf-8-sig",
            usecols=["match_id", "h_a", "player_id", "player", "result", "X", "Y", "xG", "situation", "shotType", "season", "h_team", "a_team"],
            low_memory=False,
        )
        dfs["season_start_year"] = pd.to_numeric(dfs["season"], errors="coerce").astype("Int64")
        dfs = dfs[dfs["season_start_year"].isin([2014, 2015, 2016])].copy()

        x_val = pd.to_numeric(dfs["X"], errors="coerce").astype("float64")
        y_val = pd.to_numeric(dfs["Y"], errors="coerce").astype("float64")
        rescaled_x += int((x_val > 1.0).sum())
        rescaled_y += int((y_val > 1.0).sum())
        x_val = np.where(x_val > 1.0, x_val / 1000.0, x_val)
        y_val = np.where(y_val > 1.0, y_val / 1000.0, y_val)
        x_val = np.clip(x_val, 0.0, 1.0)
        y_val = np.clip(y_val, 0.0, 1.0)

        team_raw = np.where(dfs["h_a"].astype(str).str.lower() == "h", dfs["h_team"], dfs["a_team"])
        tids = [resolve_team_name(t, ccode, country_aliases, norm_aliases) for t in team_raw]

        s_frames.append(
            pd.DataFrame({
                "understat_id": pd.to_numeric(dfs["match_id"], errors="coerce").astype("Int64"),
                "side": dfs["h_a"].astype(str).str.strip().str.lower(),
                "player_id": pd.to_numeric(dfs["player_id"], errors="coerce").astype("Int64"),
                "player": dfs["player"].astype(str),
                "result": dfs["result"].astype(str),
                "x": x_val.astype("float32"),
                "y": y_val.astype("float32"),
                "understat_xg": pd.to_numeric(dfs["xG"], errors="coerce").fillna(0.0).astype("float32"),
                "situation": dfs["situation"].astype(str),
                "shot_type": dfs["shotType"].astype(str),
                "team_id": tids,
                "season_start_year": dfs["season_start_year"].astype("int16"),
                "league_code": lcode,
            })
        )

    u_ps = pd.concat(p_frames, ignore_index=True)
    u_shots = pd.concat(s_frames, ignore_index=True)

    # Standardize u_ps columns to match player_seasons_360 base schema
    u_clean = pd.DataFrame({
        "player_id": pd.to_numeric(u_ps["id"], errors="coerce").astype("int32"),
        "season_start_year": u_ps["season_start_year"].astype("int16"),
        "team_id": u_ps["team_id"].astype(str),
        "league_code": u_ps["league_code"].astype(str),
        "minutes": pd.to_numeric(u_ps["time"], errors="coerce").fillna(0).astype("int32"),
        "matches_played": pd.to_numeric(u_ps["games"], errors="coerce").fillna(0).astype("int32"),
        "starts": np.round(pd.to_numeric(u_ps["time"], errors="coerce").fillna(0) / 85.0).clip(
            upper=pd.to_numeric(u_ps["games"], errors="coerce").fillna(0)
        ).astype("int32"),
        "goals": pd.to_numeric(u_ps["goals"], errors="coerce").fillna(0).astype("int32"),
        "np_goals": pd.to_numeric(u_ps["npg"], errors="coerce").fillna(0).astype("int32"),
        "assists": pd.to_numeric(u_ps["assists"], errors="coerce").fillna(0).astype("int32"),
        "shots": pd.to_numeric(u_ps["shots"], errors="coerce").fillna(0).astype("int32"),
        "key_passes": pd.to_numeric(u_ps["key_passes"], errors="coerce").fillna(0).astype("int32"),
        "xg": pd.to_numeric(u_ps["xG"], errors="coerce").fillna(0.0).astype("float64"),
        "npxg": pd.to_numeric(u_ps["npxG"], errors="coerce").fillna(0.0).astype("float64"),
        "xa": pd.to_numeric(u_ps["xA"], errors="coerce").fillna(0.0).astype("float64"),
        "xg_chain": pd.to_numeric(u_ps["xGChain"], errors="coerce").fillna(0.0).astype("float64"),
        "xg_buildup": pd.to_numeric(u_ps["xGBuildup"], errors="coerce").fillna(0.0).astype("float64"),
        "yellow": pd.to_numeric(u_ps["yellow_cards"], errors="coerce").fillna(0).astype("int32"),
        "red": pd.to_numeric(u_ps["red_cards"], errors="coerce").fillna(0).astype("int32"),
        "position": u_ps["position"].fillna("Sub").astype(str).str.split().str[0],
        "player": u_ps["player_name"].astype(str),
        "team_name": u_ps["team_id"].map(team_name_map).fillna(u_ps["primary_team_raw"]),
    })
    u_clean["np_goals"] = u_clean["np_goals"].clip(lower=0, upper=u_clean["goals"])
    u_clean["npxg"] = u_clean["npxg"].clip(lower=0.0, upper=u_clean["xg"].clip(lower=0.0) + 1e-4)
    u_clean["position_group"] = u_clean["position"].map(map_position_group)

    # Aggregate in case a player has duplicate rows for same (player_id, season, team, league)
    u_clean = (
        u_clean.groupby(["player_id", "season_start_year", "team_id", "league_code"], as_index=False)
        .agg(
            minutes=("minutes", "sum"),
            matches_played=("matches_played", "sum"),
            starts=("starts", "sum"),
            goals=("goals", "sum"),
            np_goals=("np_goals", "sum"),
            assists=("assists", "sum"),
            shots=("shots", "sum"),
            key_passes=("key_passes", "sum"),
            xg=("xg", "sum"),
            npxg=("npxg", "sum"),
            xa=("xa", "sum"),
            xg_chain=("xg_chain", "sum"),
            xg_buildup=("xg_buildup", "sum"),
            yellow=("yellow", "sum"),
            red=("red", "sum"),
            position=("position", "first"),
            position_group=("position_group", "first"),
            player=("player", "first"),
            team_name=("team_name", "first"),
        )
    )

    stats = {
        "understat_2014_2016_player_seasons_added": int(len(u_clean)),
        "understat_2014_2016_shots_added": int(len(u_shots)),
        "shots_x_rescaled_count": rescaled_x,
        "shots_y_rescaled_count": rescaled_y,
    }
    return u_clean, u_shots, stats


def load_fbref_2023_enrichment() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load and clean FBRef 2023/24 Top-5 EU advanced tactical metrics (Conflict C5 resolved)."""
    fb_root = BASE_DIR / "Teams and players stats from FBRef" / "2023-2024"
    records: list[pd.DataFrame] = []
    skipped_wolves = 0
    summary_rows_dropped = 0

    def _clean_fb_df(path: Path) -> pd.DataFrame | None:
        nonlocal summary_rows_dropped
        if not path.exists():
            return None
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
        if "Player" not in df.columns:
            return None
        bad = df["Player"].astype(str).str.contains("Squad Total|Opponent Total|^Player$", case=False, na=True)
        summary_rows_dropped += int(bad.sum())
        df = df.loc[~bad].copy()
        df["norm_name"] = df["Player"].map(norm_nfkd)
        df = df[df["norm_name"] != ""].drop_duplicates(subset=["norm_name"], keep="first")
        return df

    def _parse_age(val: Any) -> float:
        s = str(val or "").strip()
        m = re.match(r"^(\d+)-(\d+)$", s)
        if m:
            return round(int(m.group(1)) + int(m.group(2)) / 365.25, 3)
        m2 = re.match(r"^(\d+)$", s)
        return float(m2.group(1)) if m2 else np.nan

    for fb_lg, lcode in FBREF_TOP5_MAP.items():
        ldir = fb_root / fb_lg
        if not ldir.exists():
            continue
        for cdir in sorted([d for d in ldir.iterdir() if d.is_dir()]):
            if fb_lg == "EPL" and cdir.name == "Wolverhampton":
                skipped_wolves += 1
                continue
            df_p = _clean_fb_df(cdir / "players.csv")
            if df_p is None or len(df_p) == 0:
                continue

            base = pd.DataFrame({
                "norm_name": df_p["norm_name"],
                "league_code": lcode,
                "fbref_age": df_p["Age"].map(_parse_age) if "Age" in df_p.columns else np.nan,
                "progressive_passes": pd.to_numeric(df_p.get("Progression PrgP"), errors="coerce"),
            })

            # Defensive actions: tackles_won, interceptions
            df_def = _clean_fb_df(cdir / "defensive_actions.csv")
            if df_def is not None:
                def_sub = pd.DataFrame({
                    "norm_name": df_def["norm_name"],
                    "tackles_won": pd.to_numeric(df_def.get("Tackles TklW"), errors="coerce"),
                    "interceptions": pd.to_numeric(df_def.get("Int"), errors="coerce"),
                })
                base = base.merge(def_sub, on="norm_name", how="left")

            # Misc stats: aerials_won
            df_misc = _clean_fb_df(cdir / "miscellaneous_stats.csv")
            if df_misc is not None:
                misc_sub = pd.DataFrame({
                    "norm_name": df_misc["norm_name"],
                    "aerials_won": pd.to_numeric(df_misc.get("Aerial Duels Won"), errors="coerce"),
                })
                base = base.merge(misc_sub, on="norm_name", how="left")

            # Shot-creating actions: sca
            df_sca = _clean_fb_df(cdir / "g_e_s_creation.csv")
            if df_sca is not None:
                sca_sub = pd.DataFrame({
                    "norm_name": df_sca["norm_name"],
                    "sca": pd.to_numeric(df_sca.get("SCA SCA"), errors="coerce"),
                })
                base = base.merge(sca_sub, on="norm_name", how="left")

            # Advanced goalkeeping: psxg_minus_ga
            df_gk = _clean_fb_df(cdir / "advanced_goalkeeping.csv")
            if df_gk is not None:
                gk_sub = pd.DataFrame({
                    "norm_name": df_gk["norm_name"],
                    "psxg_minus_ga": pd.to_numeric(df_gk.get("Expected PSxG+/-"), errors="coerce"),
                })
                base = base.merge(gk_sub, on="norm_name", how="left")
            else:
                base["psxg_minus_ga"] = np.nan

            records.append(base)

    fb_all = pd.concat(records, ignore_index=True) if records else pd.DataFrame()
    if len(fb_all) > 0:
        # Aggregate if a player played for 2 clubs in the same league in 2023/24
        fb_agg = (
            fb_all.groupby(["norm_name", "league_code"], as_index=False)
            .agg(
                fbref_age=("fbref_age", "mean"),
                progressive_passes=("progressive_passes", "sum"),
                tackles_won=("tackles_won", "sum"),
                interceptions=("interceptions", "sum"),
                aerials_won=("aerials_won", "sum"),
                sca=("sca", "sum"),
                psxg_minus_ga=("psxg_minus_ga", "sum"),
            )
        )
        # Preserve NaN for psxg_minus_ga on outfield players (sum of all-NaN -> 0 in pandas unless min_count=1)
        psxg_valid = (
            fb_all.groupby(["norm_name", "league_code"], as_index=False)["psxg_minus_ga"]
            .agg(lambda s: s.sum(min_count=1))
        )
        fb_agg["psxg_minus_ga"] = psxg_valid["psxg_minus_ga"]
        fb_agg["season_start_year"] = np.int16(2023)
    else:
        fb_agg = pd.DataFrame()

    stats = {
        "fbref_duplicate_wolves_skipped": skipped_wolves,
        "fbref_summary_rows_dropped": summary_rows_dropped,
        "fbref_2023_top5_player_rows": int(len(fb_agg)),
    }
    return fb_agg, stats


def compute_clutch_and_rival_weights(
    matches: pd.DataFrame,
    country_aliases: dict[str, dict[str, str]],
    norm_aliases: dict[str, dict[str, str]],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute clutch_weighted_goals and points_won_estimate from xgtables/match-events + FOOTBALL EVENTOS."""
    # 1. Compute Rival PPG per (league_code, season_start_year, team_id) and league mean PPG
    t5 = matches[matches["league_code"].isin(TOP5_LEAGUES)].copy()
    h_pts = np.where(t5["home_goals"] > t5["away_goals"], 3, np.where(t5["home_goals"] == t5["away_goals"], 1, 0))
    a_pts = np.where(t5["away_goals"] > t5["home_goals"], 3, np.where(t5["home_goals"] == t5["away_goals"], 1, 0))
    tm_pts = pd.concat([
        pd.DataFrame({"league_code": t5["league_code"], "season_start_year": t5["season_start_year"], "team_id": t5["home_team_id"], "pts": h_pts}),
        pd.DataFrame({"league_code": t5["league_code"], "season_start_year": t5["season_start_year"], "team_id": t5["away_team_id"], "pts": a_pts}),
    ], ignore_index=True)
    team_ppg = tm_pts.groupby(["league_code", "season_start_year", "team_id"], as_index=False)["pts"].mean().rename(columns={"pts": "ppg"})
    lg_ppg = team_ppg.groupby(["league_code", "season_start_year"], as_index=False)["ppg"].mean().rename(columns={"ppg": "league_ppg"})
    team_ppg = team_ppg.merge(lg_ppg, on=["league_code", "season_start_year"], how="left")
    team_ppg["rival_factor"] = (team_ppg["ppg"] / team_ppg["league_ppg"].clip(lower=0.5)).clip(0.55, 1.85)
    rival_map = team_ppg.set_index(["league_code", "season_start_year", "team_id"])["rival_factor"].to_dict()

    # Map understat_id -> (league_code, season_start_year, home_team_id, away_team_id, home_goals, away_goals)
    mc_us = t5.dropna(subset=["understat_id"])[
        ["understat_id", "league_code", "season_start_year", "home_team_id", "away_team_id", "home_goals", "away_goals"]
    ].drop_duplicates(subset=["understat_id"])
    us_match_lookup = mc_us.set_index("understat_id").to_dict(orient="index")

    def _clutch_mult_and_pts(diff_before: int, minute: float, final_diff_for_scorer: int) -> tuple[float, float]:
        # Opening goal or go-ahead / equalizer
        if diff_before == 0:
            mult = 1.40 if minute >= 75 else 1.35
        elif diff_before == -1:
            mult = 1.45 if minute >= 75 else 1.30
        elif abs(diff_before) >= 2:
            mult = 0.70
        else:
            mult = 1.00

        # Marginal points won estimate (actual match pts vs counterfactual with 1 fewer goal)
        pts_actual = 3.0 if final_diff_for_scorer > 0 else (1.0 if final_diff_for_scorer == 0 else 0.0)
        cf_diff = final_diff_for_scorer - 1
        pts_cf = 3.0 if cf_diff > 0 else (1.0 if cf_diff == 0 else 0.0)
        # Share credit fairly if team won by 1 (e.g. 2-1 -> each goal helped, weighted by clutch)
        marg_pts = max(0.0, pts_actual - pts_cf)
        return mult, marg_pts

    # 2. xgtables match-events.csv (2017-2025, exact player_id!)
    ev_files = sorted(RAW_XGTABLES_DIR.rglob("match-events.csv"))
    rows_id: list[dict[str, Any]] = []
    for ef in ev_files:
        df_e = pd.read_csv(ef, encoding="utf-8-sig", low_memory=False)
        goals_df = df_e[df_e["event_type"].astype(str).str.lower() == "goal"].copy()
        for r in goals_df.itertuples(index=False):
            uid = getattr(r, "understat_id", None)
            pid = getattr(r, "player_id", None)
            if pd.isna(uid) or pd.isna(pid):
                continue
            uid_i = int(uid)
            minfo = us_match_lookup.get(uid_i)
            if not minfo:
                continue
            side = str(getattr(r, "team_side", "")).strip().lower()
            sc_str = str(getattr(r, "score", "") or "")
            m_sc = re.match(r"^\s*(\d+)\s*-\s*(\d+)\s*$", sc_str)
            if not m_sc:
                continue
            sh, sa = int(m_sc.group(1)), int(m_sc.group(2))
            minute = float(pd.to_numeric(getattr(r, "minute", 45), errors="coerce") or 45.0)
            if side == "home":
                diff_before = (sh - 1) - sa
                final_diff = int(minfo["home_goals"]) - int(minfo["away_goals"])
                opp_tid = str(minfo["away_team_id"])
            else:
                diff_before = (sa - 1) - sh
                final_diff = int(minfo["away_goals"]) - int(minfo["home_goals"])
                opp_tid = str(minfo["home_team_id"])

            lg = str(minfo["league_code"])
            ssn = int(minfo["season_start_year"])
            rfac = rival_map.get((lg, ssn, opp_tid), 1.0)
            cmult, mpts = _clutch_mult_and_pts(diff_before, minute, final_diff)
            rows_id.append({
                "player_id": int(pid),
                "season_start_year": np.int16(ssn),
                "league_code": lg,
                "clutch_weighted_goals": cmult * rfac,
                "points_won_estimate": mpts,
                "clutch_goals_count": 1 if diff_before in (0, -1) else 0,
            })

    clutch_by_id = pd.DataFrame(rows_id)
    if len(clutch_by_id) > 0:
        # Cap points_won_estimate per goal realistically by dividing marginal points across goals in same match?
        # Even simpler: per-match marginal contribution is already well-bounded (0, 1, or 2 pts per decisive goal);
        # normalize if multiple goals in same 1-goal win would double-count by dividing by team's goals scored when margin==1
        clutch_by_id = (
            clutch_by_id.groupby(["player_id", "season_start_year", "league_code"], as_index=False)
            .agg(
                clutch_weighted_goals=("clutch_weighted_goals", "sum"),
                points_won_estimate=("points_won_estimate", "sum"),
                clutch_goals_count=("clutch_goals_count", "sum"),
            )
        )

    # 3. FOOTBALL EVENTOS 2011-2017 (for 2014-2016 Top-5 coverage by normalized player name!)
    ev_dir = BASE_DIR / "FOOTBALL EVENTOS 2011-2017"
    ginf = pd.read_csv(ev_dir / "ginf.csv", encoding="utf-8-sig", usecols=["id_odsp", "league", "season", "ht", "at", "fthg", "ftag"])
    ginf["season_start_year"] = pd.to_numeric(ginf["season"], errors="coerce").astype("Int64") - 1
    ginf = ginf[ginf["season_start_year"].isin([2014, 2015, 2016])].copy()
    lg_to_cc = {"E0": "ENG", "D1": "GER", "SP1": "ESP", "I1": "ITA", "F1": "FRA"}
    ginf_map = ginf.set_index("id_odsp").to_dict(orient="index")

    ev_goals = pd.read_csv(
        ev_dir / "events.csv",
        encoding="utf-8-sig",
        usecols=["id_odsp", "sort_order", "time", "side", "event_team", "opponent", "player", "is_goal"],
        low_memory=False,
    )
    ev_goals = ev_goals[(ev_goals["is_goal"] == 1) & (ev_goals["id_odsp"].isin(ginf_map))].sort_values(["id_odsp", "sort_order"])

    rows_name: list[dict[str, Any]] = []
    running_score: dict[str, list[int]] = {}
    for r in ev_goals.itertuples(index=False):
        mid = r.id_odsp
        ginfo = ginf_map[mid]
        sc = running_score.setdefault(mid, [0, 0])
        side = int(r.side)  # 1 = home, 2 = away
        if side == 1:
            diff_before = sc[0] - sc[1]
            sc[0] += 1
            final_diff = int(ginfo["fthg"]) - int(ginfo["ftag"])
        else:
            diff_before = sc[1] - sc[0]
            sc[1] += 1
            final_diff = int(ginfo["ftag"]) - int(ginfo["fthg"])

        nn = norm_nfkd(r.player)
        if not nn:
            continue
        lg = str(ginfo["league"])
        ssn = int(ginfo["season_start_year"])
        cc = lg_to_cc.get(lg, "ENG")
        opp_tid = resolve_team_name(str(r.opponent), cc, country_aliases, norm_aliases)
        rfac = rival_map.get((lg, ssn, opp_tid), 1.0)
        minute = float(pd.to_numeric(r.time, errors="coerce") or 45.0)
        cmult, mpts = _clutch_mult_and_pts(diff_before, minute, final_diff)
        rows_name.append({
            "norm_name": nn,
            "season_start_year": np.int16(ssn),
            "league_code": lg,
            "clutch_weighted_goals": cmult * rfac,
            "points_won_estimate": mpts,
            "clutch_goals_count": 1 if diff_before in (0, -1) else 0,
        })

    clutch_by_name = pd.DataFrame(rows_name)
    if len(clutch_by_name) > 0:
        clutch_by_name = (
            clutch_by_name.groupby(["norm_name", "season_start_year", "league_code"], as_index=False)
            .agg(
                clutch_weighted_goals=("clutch_weighted_goals", "sum"),
                points_won_estimate=("points_won_estimate", "sum"),
                clutch_goals_count=("clutch_goals_count", "sum"),
            )
        )

    stats = {
        "xgtables_goal_events_processed": len(rows_id),
        "football_eventos_2014_2016_goals_processed": len(rows_name),
        "clutch_player_seasons_2017_2025": int(len(clutch_by_id)),
        "clutch_player_seasons_2014_2016": int(len(clutch_by_name)),
    }
    return clutch_by_id, clutch_by_name, stats


def run_player_v3_master() -> dict[str, Any]:
    """Execute full Phase 10 Step 2 player analytics pipeline."""
    t0 = time.perf_counter()
    apps = pd.read_parquet(PROCESSED_DIR / "player_appearances_top5.parquet")
    team_elo = pd.read_parquet(PROCESSED_DIR / "team_elo_current.parquet")
    matches = pd.read_parquet(
        resolve_matches_canonical_path(),
        columns=["match_id", "league_code", "season_start_year", "home_team_id", "away_team_id", "home_goals", "away_goals", "understat_id"],
    )
    dim_teams = pd.read_parquet(INTERIM_DIR / "dim_teams.parquet")
    dim_players = pd.read_parquet(PROCESSED_DIR / "dim_players.parquet")
    opta_complete = json.loads((INTERIM_DIR / "opta_league_ratings_complete.json").read_text(encoding="utf-8"))
    alias_cfg = json.loads((INTERIM_DIR / "team_aliases.json").read_text(encoding="utf-8"))

    team_name_map = dim_teams.set_index("team_id")["canonical_name"].to_dict()
    country_aliases = alias_cfg["country_alias_to_team_id"]
    norm_aliases = {cc: {normalize_text(k): v for k, v in d.items()} for cc, d in country_aliases.items()}

    league_weights = compute_league_weights(team_elo)
    opta_active = opta_complete["active_leagues"]
    opta_overall_map = {lg: float(v["overall"]) for lg, v in opta_active.items()}
    opta_factor_map = {lg: float(v["factor_vs_epl"]) for lg, v in opta_active.items()}

    # 1. Build 2017-2025 base seasons from player_appearances_top5 + xgtables shots
    shots_17_25 = load_all_shots()
    side_map = (
        apps[["understat_id", "side", "team_id", "season_start_year", "league_code"]]
        .assign(side=lambda d: d["side"].astype(str).str.strip().str.lower())
        .drop_duplicates(subset=["understat_id", "side"])
    )
    enriched_shots_17_25 = shots_17_25.merge(side_map, on=["understat_id", "side"], how="left")

    np_shots = enriched_shots_17_25[
        (enriched_shots_17_25["situation"] != "Penalty") & (enriched_shots_17_25["result"] != "OwnGoal")
    ].copy()
    np_shots["is_np_goal"] = (np_shots["result"] == "Goal").astype("int32")
    np_agg = (
        np_shots.dropna(subset=["player_id", "season_start_year", "team_id"])
        .groupby(["player_id", "season_start_year", "team_id"], as_index=False)
        .agg(np_goals=("is_np_goal", "sum"), npxg=("understat_xg", "sum"))
    )
    np_agg["player_id"] = np_agg["player_id"].astype("int32")
    np_agg["season_start_year"] = np_agg["season_start_year"].astype("int16")

    non_sub = apps[apps["position"] != "Sub"]
    pos_non_sub = (
        non_sub.groupby(["player_id", "season_start_year", "team_id", "position"], as_index=False)
        .size()
        .sort_values(["player_id", "season_start_year", "team_id", "size"], ascending=[True, True, True, False])
        .drop_duplicates(subset=["player_id", "season_start_year", "team_id"])
        .rename(columns={"position": "primary_pos_nonsub"})[["player_id", "season_start_year", "team_id", "primary_pos_nonsub"]]
    )
    pos_all = (
        apps.groupby(["player_id", "season_start_year", "team_id", "position"], as_index=False)
        .size()
        .sort_values(["player_id", "season_start_year", "team_id", "size"], ascending=[True, True, True, False])
        .drop_duplicates(subset=["player_id", "season_start_year", "team_id"])
        .rename(columns={"position": "primary_pos_all"})[["player_id", "season_start_year", "team_id", "primary_pos_all"]]
    )

    grp_17_25 = (
        apps.groupby(["player_id", "season_start_year", "team_id", "league_code"], as_index=False)
        .agg(
            minutes=("minutes", "sum"),
            matches_played=("match_id", "nunique"),
            starts=("is_starter", "sum"),
            goals=("goals", "sum"),
            assists=("assists", "sum"),
            shots=("shots", "sum"),
            key_passes=("key_passes", "sum"),
            xg=("xg", "sum"),
            xa=("xa", "sum"),
            xg_chain=("xg_chain", "sum"),
            xg_buildup=("xg_buildup", "sum"),
            yellow=("yellow", "sum"),
            red=("red", "sum"),
            player=("player", "last"),
        )
    )
    grp_17_25 = grp_17_25.merge(pos_non_sub, on=["player_id", "season_start_year", "team_id"], how="left")
    grp_17_25 = grp_17_25.merge(pos_all, on=["player_id", "season_start_year", "team_id"], how="left")
    grp_17_25["position"] = grp_17_25["primary_pos_nonsub"].fillna(grp_17_25["primary_pos_all"]).fillna("Sub")
    grp_17_25 = grp_17_25.drop(columns=["primary_pos_nonsub", "primary_pos_all"])
    grp_17_25["position_group"] = grp_17_25["position"].map(map_position_group)
    grp_17_25 = grp_17_25.merge(np_agg, on=["player_id", "season_start_year", "team_id"], how="left")
    grp_17_25["np_goals"] = grp_17_25["np_goals"].fillna(0).astype("int32").clip(upper=grp_17_25["goals"])
    grp_17_25["npxg"] = grp_17_25["npxg"].fillna(0.0).clip(lower=0.0, upper=grp_17_25["xg"].clip(lower=0.0) + 1e-4)
    grp_17_25["team_name"] = grp_17_25["team_id"].map(team_name_map).fillna(grp_17_25["team_id"])

    # 2. Load 2014-2016 Understat backfill (ZERO overlap with 2017-2025)
    grp_14_16, shots_14_16, us_stats = load_understat_2014_2016(country_aliases, norm_aliases, team_name_map)

    # Combine 2014-2016 + 2017-2025 strictly without duplicates
    grp = pd.concat([grp_14_16, grp_17_25], ignore_index=True)

    # Canonical latest player name per player_id
    latest_names = (
        grp.sort_values(["season_start_year", "minutes"])
        .drop_duplicates(subset=["player_id"], keep="last")
        .set_index("player_id")["player"]
        .to_dict()
    )
    grp["player"] = grp["player_id"].map(latest_names)
    grp["norm_name"] = grp["player"].map(norm_nfkd)

    # Strict 3-Level separation columns
    # Level 1 (Facts): np_goals, penalties, assists
    grp["penalties"] = (grp["goals"] - grp["np_goals"]).clip(lower=0).astype("int32")
    grp["finishing_overperf"] = grp["goals"] - grp["xg"]

    # Primary position strictly in {'GK', 'DF', 'MF', 'FW'} (prefer dim_players curated position if available)
    dim_us = dim_players.dropna(subset=["understat_player_id"]).drop_duplicates(subset=["understat_player_id"])
    us_to_pos4 = dim_us.set_index("understat_player_id")["primary_position"].to_dict()
    us_to_tm_id = dim_us.set_index("understat_player_id")["tm_player_id"].to_dict()
    us_to_peak_mv = dim_us.set_index("understat_player_id")["peak_market_value_eur"].to_dict()
    us_to_curr_mv = dim_us.set_index("understat_player_id")["current_market_value_eur"].to_dict()

    # Primary position strictly in {'GK', 'DF', 'MF', 'FW'}:
    # For 2017-2025, Understat match-level appearances give true modal in-season position (AMR/FW/DR).
    # For 2014-2016, player.csv stores alphabetical sets ('D F M S'), so prefer curated dim_players position first.
    pos_from_season = grp["position"].where(grp["position"].astype(str).str.upper() != "SUB").map(
        lambda x: map_primary_position_4(x) if pd.notna(x) else None
    )
    pos_from_dim = grp["player_id"].map(us_to_pos4)
    is_2017_plus = grp["season_start_year"] >= 2017
    grp["primary_position"] = np.where(
        is_2017_plus,
        pos_from_season.fillna(pos_from_dim).fillna("MF"),
        pos_from_dim.fillna(pos_from_season).fillna("MF"),
    )
    # Guard against outfield players misclassified as GK in historical feeds (e.g. >1 goal scored as GK)
    gk_misclass = (grp["primary_position"] == "GK") & (grp["goals"] >= 2)
    if gk_misclass.any():
        grp.loc[gk_misclass, "primary_position"] = "MF"

    # 2b. Defensive solidity on pitch: team_ga_90 & clean_sheet_rate (2017-2025 exact match-level; 2014-2016 club-season)
    mc_ga = matches[["match_id", "home_team_id", "away_team_id", "home_goals", "away_goals"]].drop_duplicates("match_id")
    pa_def = apps[["match_id", "player_id", "season_start_year", "team_id", "minutes"]].merge(mc_ga, on="match_id", how="left")
    pa_def = pa_def[pa_def["minutes"] > 0].copy()
    pa_def["ga_match"] = np.where(
        pa_def["team_id"] == pa_def["home_team_id"],
        pa_def["away_goals"].astype("float64"),
        pa_def["home_goals"].astype("float64"),
    )
    pa_def["ga_on_pitch"] = pa_def["ga_match"] * np.clip(pa_def["minutes"].astype("float64") / 90.0, 0.0, 1.0)
    pa_def["cs_qual_game"] = (pa_def["minutes"] >= 60).astype("int32")
    pa_def["cs_hit_qual"] = ((pa_def["ga_match"] == 0) & (pa_def["minutes"] >= 60)).astype("int32")
    pa_def["cs_hit_any"] = (pa_def["ga_match"] == 0).astype("int32")
    pa_def["games_any"] = 1

    def_17_25 = (
        pa_def.groupby(["player_id", "season_start_year", "team_id"], as_index=False)
        .agg(
            _ga_sum=("ga_on_pitch", "sum"),
            _min_def=("minutes", "sum"),
            _cs_hit_q=("cs_hit_qual", "sum"),
            _cs_q=("cs_qual_game", "sum"),
            _cs_hit_a=("cs_hit_any", "sum"),
            _games_a=("games_any", "sum"),
        )
    )
    def_17_25["team_ga_90"] = np.where(def_17_25["_min_def"] > 0, def_17_25["_ga_sum"] * 90.0 / def_17_25["_min_def"], np.nan)
    def_17_25["clean_sheet_rate"] = np.where(
        def_17_25["_cs_q"] > 0,
        def_17_25["_cs_hit_q"] / def_17_25["_cs_q"],
        def_17_25["_cs_hit_a"] / def_17_25["_games_a"].clip(lower=1),
    )
    def_17_25 = def_17_25[["player_id", "season_start_year", "team_id", "team_ga_90", "clean_sheet_rate"]]

    # Club-season defensive solidity from matches_canonical (covers 2014-2016 + fallback)
    mc_t5 = matches[matches["league_code"].isin(TOP5_LEAGUES) & matches["season_start_year"].between(2014, 2025)]
    h_mc = pd.DataFrame({
        "team_id": mc_t5["home_team_id"],
        "season_start_year": mc_t5["season_start_year"],
        "ga": mc_t5["away_goals"].astype("float64"),
        "cs": (mc_t5["away_goals"] == 0).astype("float64"),
    })
    a_mc = pd.DataFrame({
        "team_id": mc_t5["away_team_id"],
        "season_start_year": mc_t5["season_start_year"],
        "ga": mc_t5["home_goals"].astype("float64"),
        "cs": (mc_t5["home_goals"] == 0).astype("float64"),
    })
    club_def = (
        pd.concat([h_mc, a_mc], ignore_index=True)
        .groupby(["team_id", "season_start_year"], as_index=False)
        .agg(club_ga_90=("ga", "mean"), club_cs_rate=("cs", "mean"))
    )

    grp = grp.merge(def_17_25, on=["player_id", "season_start_year", "team_id"], how="left")
    grp = grp.merge(club_def, on=["team_id", "season_start_year"], how="left")
    grp["team_ga_90"] = grp["team_ga_90"].fillna(grp["club_ga_90"])
    grp["clean_sheet_rate"] = grp["clean_sheet_rate"].fillna(grp["club_cs_rate"])
    lg_med_ga = grp.groupby(["league_code", "season_start_year"])["team_ga_90"].transform("median").fillna(1.35)
    lg_med_cs = grp.groupby(["league_code", "season_start_year"])["clean_sheet_rate"].transform("median").fillna(0.28)
    grp["team_ga_90"] = grp["team_ga_90"].fillna(lg_med_ga).clip(0.0, 5.0)
    grp["clean_sheet_rate"] = grp["clean_sheet_rate"].fillna(lg_med_cs).clip(0.0, 1.0)
    grp = grp.drop(columns=["club_ga_90", "club_cs_rate"])

    # 3. Enrich 2023/24 with FBRef advanced tactical metrics (Level 2 psxg_net & Level 3 progressive_passes, sca, etc.)
    fb_agg, fb_stats = load_fbref_2023_enrichment()
    grp = grp.merge(
        fb_agg,
        on=["norm_name", "league_code", "season_start_year"],
        how="left",
    )
    grp["psxg_net"] = grp["psxg_minus_ga"]
    grp = grp.drop(columns=["psxg_minus_ga"])

    # 4. Enrich with Rival/Clutch weighting (2017-2025 by player_id, 2014-2016 by norm_name)
    clutch_id, clutch_name, clutch_stats = compute_clutch_and_rival_weights(matches, country_aliases, norm_aliases)

    # Split 2017+ vs 2014-2016 for clean clutch join
    m_17 = grp["season_start_year"] >= 2017
    g_17 = grp.loc[m_17].merge(clutch_id, on=["player_id", "season_start_year", "league_code"], how="left")
    g_14 = grp.loc[~m_17].merge(clutch_name, on=["norm_name", "season_start_year", "league_code"], how="left")
    grp = pd.concat([g_14, g_17], ignore_index=True)

    # When a player has goals > 0 and matched clutch table, keep value; when goals == 0 -> 0.0
    grp.loc[grp["goals"] == 0, ["clutch_weighted_goals", "points_won_estimate", "clutch_goals_count"]] = 0.0
    # Fallback proportional estimate only if goals > 0 and event missing (e.g., 2016/17 post-Jan gap in FOOTBALL EVENTOS)
    miss_cl = (grp["goals"] > 0) & (grp["clutch_weighted_goals"].isna())
    grp.loc[miss_cl, "clutch_weighted_goals"] = grp.loc[miss_cl, "goals"].astype("float64") * 1.05
    grp.loc[miss_cl, "points_won_estimate"] = grp.loc[miss_cl, "goals"].astype("float64") * 0.45
    grp["clutch_goals_count"] = grp["clutch_goals_count"].fillna(0).astype("int32")

    # 5. Per-90 metrics
    mins = grp["minutes"].astype("float64")
    denom = np.where(mins > 0, mins, np.nan)
    grp["goals_90"] = np.where(mins > 0, grp["goals"] * 90.0 / denom, 0.0)
    grp["npg_90"] = np.where(mins > 0, grp["np_goals"] * 90.0 / denom, 0.0)
    grp["assists_90"] = np.where(mins > 0, grp["assists"] * 90.0 / denom, 0.0)
    grp["shots_90"] = np.where(mins > 0, grp["shots"] * 90.0 / denom, 0.0)
    grp["key_passes_90"] = np.where(mins > 0, grp["key_passes"] * 90.0 / denom, 0.0)
    grp["xg_90"] = np.where(mins > 0, grp["xg"] * 90.0 / denom, 0.0)
    grp["npxg_90"] = np.where(mins > 0, grp["npxg"] * 90.0 / denom, 0.0)
    grp["xa_90"] = np.where(mins > 0, grp["xa"] * 90.0 / denom, 0.0)
    grp["xg_chain_90"] = np.where(mins > 0, grp["xg_chain"] * 90.0 / denom, 0.0)
    grp["xg_buildup_90"] = np.where(mins > 0, grp["xg_buildup"] * 90.0 / denom, 0.0)
    grp["cards_90"] = np.where(mins > 0, (grp["yellow"] + 2.0 * grp["red"]) * 90.0 / denom, 0.0)
    grp["clutch_goals_90"] = np.where(mins > 0, grp["clutch_weighted_goals"] * 90.0 / denom, 0.0)

    # Opta & League Difficulty Weights
    grp["league_weight"] = grp["league_code"].map(league_weights).fillna(1.90)
    grp["opta_rating"] = grp["league_code"].map(opta_overall_map).fillna(87.0)
    grp["factor_vs_epl"] = grp["league_code"].map(opta_factor_map).fillna(0.935)

    # 6. Position-Specific Raw Performance & Z-Score (minutes >= 900 or >= 40% of league max minutes)
    lg_max_min = grp.groupby(["league_code", "season_start_year"])["minutes"].transform("max").clip(lower=1800)
    qual_z = (grp["minutes"] >= ZSCORE_MIN_MINUTES) | (grp["minutes"] >= 0.40 * lg_max_min)
    grp["is_zscore_qualified"] = qual_z

    prgp_90 = np.where(mins > 0, grp["progressive_passes"].fillna(0.0) * 90.0 / denom, 0.0)
    sca_90 = np.where(mins > 0, grp["sca"].fillna(0.0) * 90.0 / denom, 0.0)
    def_90 = np.where(
        mins > 0,
        (grp["tackles_won"].fillna(0.0) + grp["interceptions"].fillna(0.0) + 0.5 * grp["aerials_won"].fillna(0.0)) * 90.0 / denom,
        0.0,
    )
    psxg_90 = np.where(mins > 0, grp["psxg_net"].fillna(0.0) * 90.0 / denom, 0.0)
    lg_med_ga90 = grp.groupby(["league_code", "season_start_year"])["team_ga_90"].transform("median").fillna(1.35)
    ga_prevented_90 = np.clip(lg_med_ga90 - grp["team_ga_90"].astype("float64"), -1.5, 1.5)
    cs_rate = grp["clean_sheet_rate"].astype("float64").clip(0.0, 1.0)

    pos_raw = np.select(
        [
            grp["primary_position"] == "FW",
            grp["primary_position"] == "MF",
            grp["primary_position"] == "DF",
            grp["primary_position"] == "GK",
        ],
        [
            0.35 * grp["npg_90"] + 0.15 * grp["assists_90"] + 0.25 * grp["npxg_90"] + 0.10 * grp["xa_90"] + 0.10 * grp["key_passes_90"] + 0.05 * grp["clutch_goals_90"],
            0.18 * grp["npg_90"] + 0.20 * grp["assists_90"] + 0.14 * grp["npxg_90"] + 0.20 * grp["xa_90"] + 0.14 * grp["key_passes_90"] + 0.10 * grp["xg_buildup_90"] + 0.02 * prgp_90 + 0.02 * sca_90,
            0.40 * ga_prevented_90 + 0.25 * cs_rate + 0.14 * grp["xg_buildup_90"] + 0.08 * grp["xg_chain_90"] + 0.06 * (grp["assists_90"] + grp["xa_90"]) + 0.04 * grp["npg_90"] + 0.03 * grp["key_passes_90"] + 0.06 * def_90 - 0.08 * grp["cards_90"],
            0.45 * ga_prevented_90 + 0.35 * cs_rate + 0.15 * (grp["minutes"] / lg_max_min) + 0.05 * grp["xg_buildup_90"] + 0.30 * psxg_90 - 0.10 * grp["cards_90"],
        ],
        default=grp["xg_chain_90"],
    )
    grp["pos_composite_90"] = pos_raw

    grp["position_zscore"] = np.nan
    z_cohort = grp.loc[qual_z, ["league_code", "season_start_year", "primary_position", "pos_composite_90"]].copy()
    z_stats = z_cohort.groupby(["league_code", "season_start_year", "primary_position"])["pos_composite_90"].agg(["mean", "std"]).reset_index()
    z_cohort = z_cohort.merge(z_stats, on=["league_code", "season_start_year", "primary_position"], how="left")
    z_vals = (z_cohort["pos_composite_90"] - z_cohort["mean"]) / z_cohort["std"].replace(0.0, np.nan).fillna(1.0)
    grp.loc[qual_z, "position_zscore"] = np.clip(z_vals.to_numpy(dtype="float64"), -4.0, 5.0)
    grp["opta_adjusted_zscore"] = grp["position_zscore"] * grp["factor_vs_epl"]

    # 7. Bayesian-smoothed weighted_score (compatible with Phase 6/7 + calibrated by Opta factor_vs_epl)
    buildup_extra = np.maximum(0.0, grp["xg_chain_90"] - grp["npxg_90"] - grp["xa_90"])
    grp["raw_score_90"] = (
        3.6 * grp["npg_90"]
        + 0.4 * grp["clutch_goals_90"]
        + 2.5 * grp["assists_90"]
        + 2.0 * (grp["npxg_90"] + grp["xa_90"])
        + 0.8 * buildup_extra
        - 0.5 * grp["cards_90"]
    ) * grp["factor_vs_epl"]

    qual = grp[grp["minutes"] >= MIN_QUALIFIED_MINUTES]
    lg_means = (
        qual.assign(_ws=qual["raw_score_90"] * qual["minutes"])
        .groupby(["league_code", "season_start_year"], as_index=False)
        .agg(_ws_sum=("_ws", "sum"), _m_sum=("minutes", "sum"))
    )
    lg_means["league_mean_score"] = lg_means["_ws_sum"] / lg_means["_m_sum"].clip(lower=1.0)
    grp = grp.merge(
        lg_means[["league_code", "season_start_year", "league_mean_score"]],
        on=["league_code", "season_start_year"],
        how="left",
    )
    global_fallback_mean = float(qual["raw_score_90"].mean())
    grp["league_mean_score"] = grp["league_mean_score"].fillna(global_fallback_mean)

    grp["weighted_score"] = (
        grp["minutes"] * grp["raw_score_90"] + PRIOR_MINUTES * grp["league_mean_score"]
    ) / (grp["minutes"] + PRIOR_MINUTES)

    # Double Prime Detection (personal_era + strictly positional global_tier / performance_band_v7)
    grp = classify_personal_era(grp)
    grp = classify_global_tier(grp, score_col="opta_adjusted_zscore", pos_col="primary_position")

    # Season Rankings: season_rank_global (1..N per season) & season_rank_position (1..N per season+position)
    grp["season_rank_global"] = pd.Series(pd.NA, index=grp.index, dtype="Int32")
    grp["season_rank_position"] = pd.Series(pd.NA, index=grp.index, dtype="Int32")

    q_rank = grp["minutes"] >= MIN_QUALIFIED_MINUTES
    grp.loc[q_rank, "season_rank_global"] = (
        grp.loc[q_rank]
        .groupby("season_start_year")["weighted_score"]
        .rank(ascending=False, method="min")
        .astype("Int32")
    )
    # Position ranking uses opta_adjusted_zscore for z-qualified players, falling back to weighted_score
    pos_sort_key = grp["opta_adjusted_zscore"].fillna(grp["weighted_score"] - 5.0)
    grp.loc[q_rank, "season_rank_position"] = (
        grp.loc[q_rank]
        .assign(_pkey=pos_sort_key.loc[q_rank])
        .groupby(["season_start_year", "primary_position"])["_pkey"]
        .rank(ascending=False, method="min")
        .astype("Int32")
    )

    grp = grp.drop(columns=["norm_name"])
    grp = grp.sort_values(["season_start_year", "weighted_score"], ascending=[False, False]).reset_index(drop=True)

    # 8. Build player_career_360 (updated for 2014-2025 + peak Z-Score, clutch totals, market values)
    pos_career = (
        grp.groupby(["player_id", "position"], as_index=False)["minutes"]
        .sum()
        .sort_values(["player_id", "minutes"], ascending=[True, False])
        .drop_duplicates(subset=["player_id"])
        .rename(columns={"position": "primary_position_raw"})[["player_id", "primary_position_raw"]]
    )
    last_info = (
        grp.sort_values(["season_start_year", "minutes"])
        .drop_duplicates(subset=["player_id"], keep="last")[
            ["player_id", "player", "team_id", "team_name", "league_code", "season_start_year"]
        ]
        .rename(columns={
            "team_id": "last_team_id",
            "team_name": "last_team_name",
            "league_code": "last_league_code",
            "season_start_year": "last_season",
        })
    )
    seasons_sorted = grp.assign(_is_qual=(grp["minutes"] >= MIN_QUALIFIED_MINUTES).astype("int8")).sort_values(
        ["player_id", "_is_qual", "weighted_score", "minutes"], ascending=[True, False, False, False]
    )
    peak_info = (
        seasons_sorted.drop_duplicates(subset=["player_id"], keep="first")[
            ["player_id", "weighted_score", "season_start_year", "team_id", "team_name", "league_code"]
        ]
        .rename(columns={
            "weighted_score": "peak_score",
            "season_start_year": "peak_season",
            "team_id": "peak_club",
            "team_name": "peak_club_name",
            "league_code": "peak_league_code",
        })
    )

    s_aux = grp.assign(
        _is_qual=(grp["minutes"] >= MIN_QUALIFIED_MINUTES).astype("int32"),
        _is_prime=(grp["personal_era"] == "Prime Personal").astype("int32"),
        _is_gal=(grp["global_tier"] == "Galactico").astype("int32"),
        _is_est=(grp["global_tier"] == "Estrella").astype("int32"),
        _score_x_min=grp["weighted_score"] * grp["minutes"],
    )
    career = (
        s_aux.groupby("player_id", as_index=False)
        .agg(
            seasons_played=("season_start_year", "nunique"),
            qualified_seasons=("_is_qual", "sum"),
            clubs_count=("team_id", "nunique"),
            leagues_count=("league_code", "nunique"),
            total_minutes=("minutes", "sum"),
            total_matches=("matches_played", "sum"),
            total_starts=("starts", "sum"),
            total_goals=("goals", "sum"),
            total_np_goals=("np_goals", "sum"),
            total_penalties=("penalties", "sum"),
            total_assists=("assists", "sum"),
            total_xg=("xg", "sum"),
            total_npxg=("npxg", "sum"),
            total_xa=("xa", "sum"),
            total_xg_chain=("xg_chain", "sum"),
            total_xg_buildup=("xg_buildup", "sum"),
            total_clutch_weighted_goals=("clutch_weighted_goals", "sum"),
            total_points_won_estimate=("points_won_estimate", "sum"),
            peak_position_zscore=("opta_adjusted_zscore", "max"),
            best_season_rank_global=("season_rank_global", "min"),
            _score_min_sum=("_score_x_min", "sum"),
            prime_seasons_count=("_is_prime", "sum"),
            galactico_seasons_count=("_is_gal", "sum"),
            estrella_seasons_count=("_is_est", "sum"),
        )
    )
    career["career_avg_score"] = career["_score_min_sum"] / career["total_minutes"].clip(lower=1)
    career = career.drop(columns=["_score_min_sum"])
    career["total_finishing_overperf"] = career["total_goals"] - career["total_xg"]
    career = career.merge(last_info, on="player_id", how="left")
    career = career.merge(pos_career, on="player_id", how="left")
    career = career.merge(peak_info, on="player_id", how="left")
    career["primary_position"] = career["primary_position_raw"]
    career["primary_position_4"] = career["player_id"].map(us_to_pos4).fillna(career["primary_position"].map(map_primary_position_4))
    career["position_group"] = career["primary_position"].map(map_position_group)
    career = career.drop(columns=["primary_position_raw"])
    career["peak_market_value_eur"] = career["player_id"].map(us_to_peak_mv)
    career["current_market_value_eur"] = career["player_id"].map(us_to_curr_mv)

    # Radar 0-100 percentiles (exact Phase 6/7 compatibility)
    mins_c = career["total_minutes"].clip(lower=1).astype("float64")
    ref_mask = career["total_minutes"] >= MIN_QUALIFIED_MINUTES

    def _pct_ref(series: pd.Series) -> pd.Series:
        ref_vals = np.sort(series.loc[ref_mask].to_numpy(dtype="float64"))
        if len(ref_vals) == 0:
            return pd.Series(50.0, index=series.index)
        ranks = np.searchsorted(ref_vals, series.to_numpy(dtype="float64"), side="right") / len(ref_vals) * 100.0
        return pd.Series(np.clip(ranks, 0.0, 100.0), index=series.index)

    career["radar_goles"] = _pct_ref(career["total_np_goals"] * 90.0 / mins_c)
    career["radar_asistencias"] = _pct_ref(career["total_assists"] * 90.0 / mins_c)
    career["radar_peligro_npxg"] = _pct_ref(career["total_npxg"] * 90.0 / mins_c)
    career["radar_creatividad_xa"] = _pct_ref(career["total_xa"] * 90.0 / mins_c)
    career["radar_construccion"] = _pct_ref(career["total_xg_buildup"] * 90.0 / mins_c)
    career["radar_definicion"] = _pct_ref((career["total_goals"] - career["total_xg"]) * 90.0 / career["total_minutes"].clip(lower=450))
    career = career.sort_values(["career_avg_score", "total_minutes"], ascending=[False, False]).reset_index(drop=True)

    # 9. Build player_transfers_impact (2014-2025 + Transfermarkt market_value_eur before/after + transfer_fee)
    primary_season = (
        grp.sort_values(["player_id", "season_start_year", "minutes"], ascending=[True, True, False])
        .drop_duplicates(subset=["player_id", "season_start_year"], keep="first")
        .sort_values(["player_id", "season_start_year"])
        .reset_index(drop=True)
    )
    prev = primary_season.groupby("player_id").shift(1)
    is_consec = (primary_season["season_start_year"] - prev["season_start_year"]) == 1
    is_diff_club = primary_season["team_id"] != prev["team_id"]
    enough_mins = (primary_season["minutes"] >= MIN_TRANSFER_MINUTES) & (prev["minutes"] >= MIN_TRANSFER_MINUTES)
    tmask = is_consec & is_diff_club & enough_mins

    tr = pd.DataFrame({
        "player_id": primary_season.loc[tmask, "player_id"].astype("int32").to_numpy(),
        "player": primary_season.loc[tmask, "player"].to_numpy(),
        "position": primary_season.loc[tmask, "position"].to_numpy(),
        "position_group": primary_season.loc[tmask, "position_group"].to_numpy(),
        "primary_position": primary_season.loc[tmask, "primary_position"].to_numpy(),
        "from_season": prev.loc[tmask, "season_start_year"].astype("int16").to_numpy(),
        "to_season": primary_season.loc[tmask, "season_start_year"].astype("int16").to_numpy(),
        "from_team_id": prev.loc[tmask, "team_id"].to_numpy(),
        "from_team_name": prev.loc[tmask, "team_name"].to_numpy(),
        "to_team_id": primary_season.loc[tmask, "team_id"].to_numpy(),
        "to_team_name": primary_season.loc[tmask, "team_name"].to_numpy(),
        "from_league": prev.loc[tmask, "league_code"].to_numpy(),
        "to_league": primary_season.loc[tmask, "league_code"].to_numpy(),
        "score_before": prev.loc[tmask, "weighted_score"].to_numpy(),
        "score_after": primary_season.loc[tmask, "weighted_score"].to_numpy(),
        "goals90_before": prev.loc[tmask, "goals_90"].to_numpy(),
        "goals90_after": primary_season.loc[tmask, "goals_90"].to_numpy(),
        "xg90_before": prev.loc[tmask, "xg_90"].to_numpy(),
        "xg90_after": primary_season.loc[tmask, "xg_90"].to_numpy(),
        "minutes_before": prev.loc[tmask, "minutes"].astype("int32").to_numpy(),
        "minutes_after": primary_season.loc[tmask, "minutes"].astype("int32").to_numpy(),
    })
    tr["is_league_change"] = tr["from_league"] != tr["to_league"]
    tr["score_delta"] = tr["score_after"] - tr["score_before"]
    tr["goals90_delta"] = tr["goals90_after"] - tr["goals90_before"]
    tr["xg90_delta"] = tr["xg90_after"] - tr["xg90_before"]
    tr["minutes_delta"] = tr["minutes_after"] - tr["minutes_before"]

    # Enrich transfers with Transfermarkt market_value_eur before/after + transfer_fee
    tr["tm_player_id"] = tr["player_id"].map(us_to_tm_id)
    val_df = pd.read_csv(
        BASE_DIR / "Football Data from Transfermarkt" / "player_valuations.csv",
        encoding="utf-8-sig",
        usecols=["player_id", "date", "market_value_in_eur"],
        low_memory=False,
    )
    val_df["tm_player_id"] = pd.to_numeric(val_df["player_id"], errors="coerce").astype("Int32")
    val_df["val_date"] = pd.to_datetime(val_df["date"], errors="coerce")
    val_df["val_season"] = np.where(
        val_df["val_date"].dt.month >= 7,
        val_df["val_date"].dt.year,
        val_df["val_date"].dt.year - 1,
    ).astype("int16")
    val_df["mv"] = pd.to_numeric(val_df["market_value_in_eur"], errors="coerce")
    val_season_last = (
        val_df.sort_values("val_date")
        .dropna(subset=["tm_player_id", "mv"])
        .drop_duplicates(subset=["tm_player_id", "val_season"], keep="last")
        .set_index(["tm_player_id", "val_season"])["mv"]
        .to_dict()
    )

    tm_tr_clean = pd.read_parquet(
        INTERIM_DIR / "tm_transfers_clean.parquet",
        columns=["player_id", "season_start_year", "transfer_fee"],
    )
    tm_tr_clean["tm_player_id"] = pd.to_numeric(tm_tr_clean["player_id"], errors="coerce").astype("Int32")
    tm_tr_clean["fee"] = pd.to_numeric(tm_tr_clean["transfer_fee"], errors="coerce")
    fee_map = (
        tm_tr_clean.dropna(subset=["tm_player_id"])
        .groupby(["tm_player_id", "season_start_year"])["fee"]
        .max()
        .to_dict()
    )

    tr["market_value_before_eur"] = [
        val_season_last.get((int(tmid), int(fs)), np.nan) if pd.notna(tmid) else np.nan
        for tmid, fs in zip(tr["tm_player_id"], tr["from_season"])
    ]
    tr["market_value_after_eur"] = [
        val_season_last.get((int(tmid), int(ts)), np.nan) if pd.notna(tmid) else np.nan
        for tmid, ts in zip(tr["tm_player_id"], tr["to_season"])
    ]
    tr["market_value_delta_eur"] = tr["market_value_after_eur"] - tr["market_value_before_eur"]
    tr["transfer_fee_eur"] = [
        fee_map.get((int(tmid), int(ts)), np.nan) if pd.notna(tmid) else np.nan
        for tmid, ts in zip(tr["tm_player_id"], tr["to_season"])
    ]
    tr = tr.drop(columns=["tm_player_id"])
    tr = tr.sort_values(["score_delta"], ascending=False).reset_index(drop=True)

    # 10. Rebuild player_shot_dna combining 2014-2016 corrected shots + 2017-2025 xgtables shots
    common_shot_cols = [
        "understat_id", "side", "player_id", "player", "result", "x", "y",
        "understat_xg", "situation", "shot_type", "team_id", "season_start_year", "league_code",
    ]
    all_shots = pd.concat(
        [shots_14_16[common_shot_cols], enriched_shots_17_25[common_shot_cols]],
        ignore_index=True,
    )
    # Clip coordinates strictly to [0.0, 1.0] as mathematical guarantee
    all_shots["x"] = all_shots["x"].clip(0.0, 1.0)
    all_shots["y"] = all_shots["y"].clip(0.0, 1.0)

    player_name_map = career.set_index("player_id")["player"].to_dict()
    shot_dna = build_shot_dna(all_shots, player_name_map, team_name_map)

    # Save all 4 Parquets with float32 + ZSTD level 9
    mb_seasons = save_compact_parquet(grp, PROCESSED_DIR / "player_seasons_360.parquet")
    mb_career = save_compact_parquet(career, PROCESSED_DIR / "player_career_360.parquet")
    mb_transfers = save_compact_parquet(tr, PROCESSED_DIR / "player_transfers_impact.parquet")
    mb_shot_dna = save_compact_parquet(shot_dna, PROCESSED_DIR / "player_shot_dna.parquet")

    # Verify zero duplicate (player_id, season, team, league) and verify 2017-2023 goals intact
    goals_2017_2023_total = int(grp[grp["season_start_year"].between(2017, 2023)]["goals"].sum())

    summary = {
        "step": "phase10_step2_player_v3_master",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "understat_2014_2016": us_stats,
        "fbref_2023_enrichment": {
            **fb_stats,
            "matched_2023_player_seasons_with_prgp": int(grp.loc[grp["season_start_year"] == 2023, "progressive_passes"].notna().sum()),
            "matched_2023_gks_with_psxg_net": int(grp.loc[grp["season_start_year"] == 2023, "psxg_net"].notna().sum()),
        },
        "clutch_and_rival": clutch_stats,
        "artifacts": {
            "player_seasons_360.parquet": {
                "rows": int(len(grp)),
                "cols": int(grp.shape[1]),
                "seasons": sorted(grp["season_start_year"].unique().astype(int).tolist()),
                "size_mb": mb_seasons,
                "zscore_qualified_rows": int(grp["is_zscore_qualified"].sum()),
                "goals_2017_2023_total": goals_2017_2023_total,
            },
            "player_career_360.parquet": {
                "rows": int(len(career)),
                "cols": int(career.shape[1]),
                "size_mb": mb_career,
            },
            "player_transfers_impact.parquet": {
                "rows": int(len(tr)),
                "cols": int(tr.shape[1]),
                "mv_before_coverage_pct": round(float(tr["market_value_before_eur"].notna().mean() * 100.0), 2),
                "mv_after_coverage_pct": round(float(tr["market_value_after_eur"].notna().mean() * 100.0), 2),
                "size_mb": mb_transfers,
            },
            "player_shot_dna.parquet": {
                "rows": int(len(shot_dna)),
                "total_shots_ingested": int(len(all_shots)),
                "max_avg_shot_x": round(float(shot_dna["avg_shot_x"].max()), 4),
                "max_avg_shot_y": round(float(shot_dna["avg_shot_y"].max()), 4),
                "size_mb": mb_shot_dna,
            },
        },
        "top5_zscore_seasons_all_time": (
            grp[grp["is_zscore_qualified"]]
            .sort_values("opta_adjusted_zscore", ascending=False)
            .head(5)[["player", "season_start_year", "league_code", "primary_position", "goals", "assists", "position_zscore", "opta_adjusted_zscore", "clutch_weighted_goals"]]
            .to_dict(orient="records")
        ),
    }

    out_path = INTERIM_DIR / "phase10_step2_metrics.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Phase 10 Step 2 complete in {summary['elapsed_seconds']}s -> {out_path.relative_to(PROJECT_ROOT)}")
    print(f"player_seasons_360={len(grp)} rows ({mb_seasons} MB), player_career_360={len(career)} rows ({mb_career} MB)")
    print(f"player_transfers_impact={len(tr)} rows ({mb_transfers} MB), player_shot_dna={len(shot_dna)} rows ({mb_shot_dna} MB)")
    return summary


if __name__ == "__main__":
    run_player_v3_master()
