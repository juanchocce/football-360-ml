"""Phase 20 Step 1: Local Extrapolation — Duel Zones, Biomechanical Evolution & Resilience/On-Off Engine.

Extracts zero-external-download signals strictly from base_informativa/ (read-only) and data/processed/:
  1. data/processed/player_duel_zones_360.parquet:
     - Pitch-zone threat, fouls won in danger areas & duels won per 90 from:
       * FBRef 2023/2024 (Touches Def/Mid/Att 3rd & Att Pen, Tackles Won, Aerials Won, Take-Ons Succ, Fouls Drawn/SCA Fld, Recoveries)
       * FOOTBALL EVENTOS 2011–2017 (location 1–19 pitch zones, event_type 8 fouls won in danger zones)
     - Biomechanical attribute evolution (2007–2016: Pace, Dribbling, Finishing, Stamina peak & delta)
       from European Soccer Database SQLite (Player_Attributes).
  2. data/processed/player_resilience_onoff_360.parquet:
     - Extracted from Transfermarkt appearances.csv + games.csv + club_games.csv + game_events.csv:
       * Team Carry (on_off_ppg_delta): Club PPG when player plays >= 60 min vs. 0 min in same club-season.
       * Fatigue Decay (congestion_delta): npG+A/90 at short rest (<= 3 days, UCL/cup weeks) vs. normal rest (>= 6 days).
       * Post-Injury Recovery Delta (post_injury_recovery_delta): npG+A/90 in first 5 league matches after
         an absence of >= 4 consecutive league games vs. player's normal baseline.

Strictly cloud-portable (zero hardcoded OS paths) and budget-safe (float32 + category + ZSTD-9).
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analytics.build_opponent_tier_splits import DISPLAY_NAME_OVERRIDES
from src.analytics.optimize_parquet_budget import BUDGET_LIMIT_MB, save_optimized_parquet
from src.ingestion.build_lakehouse_v3 import norm_nfkd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "base_informativa"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MODELS_DIR = PROJECT_ROOT / "models"

FBREF_LEAGUES: tuple[str, ...] = (
    "EPL",
    "La Liga",
    "Bundesliga",
    "Serie A",
    "Ligue 1",
    "Eredivise",
    "Brasil Serie A",
    "Segunda Division",
)

# FOOTBALL EVENTOS 2011-2017 location mapping (1-18)
EV_DEF_LOCS = {2}
EV_MID_LOCS = {1, 4, 5, 17, 18}
EV_ATT_LOCS = {3, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}
EV_BOX_LOCS = {3, 9, 10, 11, 12, 13, 14}
EV_DANGER_FOUL_LOCS = {1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15}


def _load_dim_players_maps() -> tuple[pd.DataFrame, dict[str, str], dict[tuple[str, int], str], dict[int, str]]:
    """Load canonical player crosswalks from dim_players.parquet."""
    dim = pd.read_parquet(
        PROCESSED_DIR / "dim_players.parquet",
        columns=["player_id", "understat_player_id", "tm_player_id", "player_name", "norm_name", "primary_position", "birth_year"],
    )
    dim["player_name"] = dim["player_name"].replace(DISPLAY_NAME_OVERRIDES)
    dim["_has_us"] = dim["understat_player_id"].notna().astype("int8")
    dim_sorted = dim.sort_values(["_has_us", "player_id"], ascending=[False, True])

    name_to_canon = (
        dim_sorted.dropna(subset=["norm_name"])
        .drop_duplicates("norm_name")
        .set_index("norm_name")["player_id"]
        .to_dict()
    )

    name_by_to_canon: dict[tuple[str, int], str] = {}
    for r in dim_sorted.dropna(subset=["norm_name", "birth_year"]).itertuples(index=False):
        k = (str(r.norm_name), int(r.birth_year))
        if k not in name_by_to_canon:
            name_by_to_canon[k] = str(r.player_id)

    tm_to_canon = {
        int(k): str(v)
        for k, v in dim.dropna(subset=["tm_player_id"])
        .drop_duplicates("tm_player_id")
        .set_index("tm_player_id")["player_id"]
        .to_dict()
        .items()
    }
    return dim.drop(columns=["_has_us"]), name_to_canon, name_by_to_canon, tm_to_canon


def _extract_fbref_2023_zones(name_to_canon: dict[str, str]) -> pd.DataFrame:
    """Extract exact pitch-third shares, box touch share, danger fouls won & duels won/90 from FBRef 2023/24."""
    fb_root = BASE_DIR / "Teams and players stats from FBRef" / "2023-2024"
    rows: list[dict[str, Any]] = []

    def _clean(path: Path) -> pd.DataFrame | None:
        if not path.exists():
            return None
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
        if "Player" not in df.columns:
            return None
        bad = df["Player"].astype(str).str.contains("Squad Total|Opponent Total|^Player$", case=False, na=True)
        df = df.loc[~bad].copy()
        df["norm_name"] = df["Player"].map(norm_nfkd)
        return df

    def _num(series: pd.Series | None, idx: pd.Index) -> pd.Series:
        if series is None:
            return pd.Series(0.0, index=idx, dtype="float64")
        return pd.to_numeric(series, errors="coerce").fillna(0.0).astype("float64")

    for lg in FBREF_LEAGUES:
        ldir = fb_root / lg
        if not ldir.exists():
            continue
        for cdir in sorted([d for d in ldir.iterdir() if d.is_dir()]):
            # Resolve Conflict C5: skip duplicate Wolverhampton folder
            if lg == "EPL" and cdir.name == "Wolverhampton":
                continue

            pos_df = _clean(cdir / "possession.csv")
            def_df = _clean(cdir / "defensive_actions.csv")
            misc_df = _clean(cdir / "miscellaneous_stats.csv")
            sca_df = _clean(cdir / "g_e_s_creation.csv")
            if pos_df is None or len(pos_df) == 0:
                continue

            base = pd.DataFrame({
                "norm_name": pos_df["norm_name"],
                "n90": _num(pos_df.get("90s"), pos_df.index),
                "touches": _num(pos_df.get("Touches Touches"), pos_df.index),
                "def_3rd": _num(pos_df.get("Touches Def 3rd"), pos_df.index),
                "mid_3rd": _num(pos_df.get("Touches Mid 3rd"), pos_df.index),
                "att_3rd": _num(pos_df.get("Touches Att 3rd"), pos_df.index),
                "att_pen": _num(pos_df.get("Touches Att Pen"), pos_df.index),
                "takeons_succ": _num(pos_df.get("Take-Ons Succ"), pos_df.index),
                "carries_prg": _num(pos_df.get("Carries PrgC"), pos_df.index),
            }).groupby("norm_name", as_index=False).sum()

            if def_df is not None and len(def_df) > 0:
                d_sub = pd.DataFrame({
                    "norm_name": def_df["norm_name"],
                    "tkl_w": _num(def_df.get("Tackles TklW"), def_df.index),
                    "interceptions": _num(def_df.get("Int"), def_df.index),
                }).groupby("norm_name", as_index=False).sum()
                base = base.merge(d_sub, on="norm_name", how="left")
            else:
                base["tkl_w"] = 0.0
                base["interceptions"] = 0.0

            if misc_df is not None and len(misc_df) > 0:
                m_sub = pd.DataFrame({
                    "norm_name": misc_df["norm_name"],
                    "fld": _num(misc_df.get("Performance Fld"), misc_df.index),
                    "pkwon": _num(misc_df.get("Performance PKwon"), misc_df.index),
                    "recov": _num(misc_df.get("Performance Recov"), misc_df.index),
                    "aerials_won": _num(misc_df.get("Aerial Duels Won"), misc_df.index),
                }).groupby("norm_name", as_index=False).sum()
                base = base.merge(m_sub, on="norm_name", how="left")
            else:
                base["fld"] = 0.0
                base["pkwon"] = 0.0
                base["recov"] = 0.0
                base["aerials_won"] = 0.0

            if sca_df is not None and len(sca_df) > 0:
                s_sub = pd.DataFrame({
                    "norm_name": sca_df["norm_name"],
                    "sca_fld": _num(sca_df.get("SCA Types Fld"), sca_df.index),
                }).groupby("norm_name", as_index=False).sum()
                base = base.merge(s_sub, on="norm_name", how="left")
            else:
                base["sca_fld"] = 0.0

            rows.append(base)

    if not rows:
        return pd.DataFrame()

    fb = pd.concat(rows, ignore_index=True).fillna(0.0)
    fb = fb.groupby("norm_name", as_index=False).sum()
    fb["player_id"] = fb["norm_name"].map(name_to_canon)
    fb = fb.dropna(subset=["player_id"]).copy()
    fb = fb.groupby("player_id", as_index=False).sum(numeric_only=True)
    fb = fb[(fb["n90"] >= 3.0) & ((fb["def_3rd"] + fb["mid_3rd"] + fb["att_3rd"]) > 0)].copy()

    sum3 = (fb["def_3rd"] + fb["mid_3rd"] + fb["att_3rd"]).clip(lower=1.0)
    fb["fb_def_third_share"] = fb["def_3rd"] / sum3
    fb["fb_mid_third_share"] = fb["mid_3rd"] / sum3
    fb["fb_att_third_share"] = fb["att_3rd"] / sum3
    fb["fb_box_touch_share"] = (fb["att_pen"] / fb["touches"].clip(lower=1.0)).clip(0.0, 1.0)
    # Fouls won in danger areas: shot-creating fouls drawn + penalties won + attacking-third fouls drawn
    danger_fld = fb["sca_fld"] + fb["pkwon"] + 0.35 * fb["fld"] * fb["fb_att_third_share"]
    fb["fb_fouls_won_danger_90"] = danger_fld / fb["n90"].clip(lower=1.0)
    fb["fb_duels_won_90"] = (fb["tkl_w"] + fb["aerials_won"] + fb["takeons_succ"]) / fb["n90"].clip(lower=1.0)
    fb["fb_recoveries_90"] = fb["recov"] / fb["n90"].clip(lower=1.0)
    fb["fb_prog_carries_90"] = fb["carries_prg"] / fb["n90"].clip(lower=1.0)
    fb["fb_90s"] = fb["n90"]

    return fb[
        [
            "player_id",
            "fb_90s",
            "fb_def_third_share",
            "fb_mid_third_share",
            "fb_att_third_share",
            "fb_box_touch_share",
            "fb_fouls_won_danger_90",
            "fb_duels_won_90",
            "fb_recoveries_90",
            "fb_prog_carries_90",
        ]
    ]


def _extract_eventos_2011_2017_zones(name_to_canon: dict[str, str]) -> pd.DataFrame:
    """Extract location 1-19 pitch zones & danger fouls won per 90 from FOOTBALL EVENTOS 2011-2017."""
    ev_dir = BASE_DIR / "FOOTBALL EVENTOS 2011-2017"
    ev = pd.read_csv(
        ev_dir / "events.csv",
        usecols=["id_odsp", "event_type", "player", "location"],
        encoding="utf-8-sig",
        low_memory=False,
    )
    ev = ev.dropna(subset=["player"]).copy()
    ev["loc"] = pd.to_numeric(ev["location"], errors="coerce")

    # Estimate appearances (matches involved) per player for per-90 scaling
    pm_counts = ev.groupby("player")["id_odsp"].nunique().rename("ev_matches")

    loc_valid = ev[ev["loc"].isin(range(1, 19))].copy()
    loc_valid["is_def"] = loc_valid["loc"].isin(EV_DEF_LOCS).astype("int32")
    loc_valid["is_mid"] = loc_valid["loc"].isin(EV_MID_LOCS).astype("int32")
    loc_valid["is_att"] = loc_valid["loc"].isin(EV_ATT_LOCS).astype("int32")
    loc_valid["is_box"] = loc_valid["loc"].isin(EV_BOX_LOCS).astype("int32")
    loc_valid["is_foul_won"] = (loc_valid["event_type"] == 8).astype("int32")
    loc_valid["is_danger_foul"] = ((loc_valid["event_type"] == 8) & (loc_valid["loc"].isin(EV_DANGER_FOUL_LOCS))).astype("int32")
    loc_valid["is_foul_comm"] = (loc_valid["event_type"] == 3).astype("int32")

    agg = loc_valid.groupby("player", as_index=False).agg(
        ev_loc_total=("loc", "count"),
        ev_def=("is_def", "sum"),
        ev_mid=("is_mid", "sum"),
        ev_att=("is_att", "sum"),
        ev_box=("is_box", "sum"),
        ev_fouls_won=("is_foul_won", "sum"),
        ev_danger_fouls=("is_danger_foul", "sum"),
        ev_fouls_comm=("is_foul_comm", "sum"),
    )
    agg = agg.merge(pm_counts.reset_index(), on="player", how="left")
    agg["norm_name"] = agg["player"].map(norm_nfkd)
    agg["player_id"] = agg["norm_name"].map(name_to_canon)
    agg = agg.dropna(subset=["player_id"]).copy()
    agg = agg.groupby("player_id", as_index=False).sum(numeric_only=True)
    agg = agg[(agg["ev_matches"] >= 5) & (agg["ev_loc_total"] >= 15)].copy()

    sum3 = (agg["ev_def"] + agg["ev_mid"] + agg["ev_att"]).clip(lower=1.0)
    est_90s = (agg["ev_matches"] * 0.85).clip(lower=1.0)
    agg["ev_def_third_share"] = agg["ev_def"] / sum3
    agg["ev_mid_third_share"] = agg["ev_mid"] / sum3
    agg["ev_att_third_share"] = agg["ev_att"] / sum3
    agg["ev_box_touch_share"] = (agg["ev_box"] / agg["ev_loc_total"].clip(lower=1.0)).clip(0.0, 1.0)
    agg["ev_fouls_won_danger_90"] = agg["ev_danger_fouls"] / est_90s
    # Observable offensive + defensive clash duels won/contested per 90 in EVENTOS
    agg["ev_duels_won_90"] = (agg["ev_fouls_won"] + 0.5 * agg["ev_fouls_comm"]) / est_90s

    return agg[
        [
            "player_id",
            "ev_matches",
            "ev_def_third_share",
            "ev_mid_third_share",
            "ev_att_third_share",
            "ev_box_touch_share",
            "ev_fouls_won_danger_90",
            "ev_duels_won_90",
        ]
    ]


def _extract_esd_biomechanics_2007_2016(
    name_to_canon: dict[str, str],
    name_by_to_canon: dict[tuple[str, int], str],
) -> pd.DataFrame:
    """Extract biomechanical evolution (2007–2016: pace, dribbling, finishing, stamina) from ESD SQLite."""
    db_path = BASE_DIR / "European Soccer Database 2008-2016" / "database.sqlite"
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    query = """
        SELECT
            p.player_api_id,
            p.player_name,
            CAST(substr(p.birthday, 1, 4) AS INTEGER) AS birth_year,
            CAST(substr(pa.date, 1, 4) AS INTEGER) AS attr_year,
            pa.date,
            pa.sprint_speed,
            pa.acceleration,
            pa.dribbling,
            pa.agility,
            pa.finishing,
            pa.shot_power,
            pa.stamina
        FROM "Player_Attributes" pa
        JOIN "Player" p ON pa.player_api_id = p.player_api_id
        WHERE pa.sprint_speed IS NOT NULL AND pa.stamina IS NOT NULL
    """
    df = pd.read_sql_query(query, conn)
    conn.close()

    sp = pd.to_numeric(df["sprint_speed"], errors="coerce")
    ac = pd.to_numeric(df["acceleration"], errors="coerce")
    dr = pd.to_numeric(df["dribbling"], errors="coerce")
    ag = pd.to_numeric(df["agility"], errors="coerce")
    fn = pd.to_numeric(df["finishing"], errors="coerce")
    pw = pd.to_numeric(df["shot_power"], errors="coerce")
    df["pace"] = 0.5 * (sp.fillna(ac) + ac.fillna(sp))
    df["drib"] = 0.5 * (dr.fillna(ag) + ag.fillna(dr))
    df["fin"] = 0.5 * (fn.fillna(pw) + pw.fillna(fn))
    df["stam"] = pd.to_numeric(df["stamina"], errors="coerce")

    df = df.sort_values(["player_api_id", "date"])
    agg = (
        df.groupby("player_api_id", as_index=False)
        .agg(
            player_name=("player_name", "first"),
            birth_year=("birth_year", "first"),
            bio_first_year=("attr_year", "min"),
            bio_last_year=("attr_year", "max"),
            bio_pace_first=("pace", "first"),
            bio_pace_last=("pace", "last"),
            bio_pace_peak=("pace", "max"),
            bio_dribbling_first=("drib", "first"),
            bio_dribbling_last=("drib", "last"),
            bio_dribbling_peak=("drib", "max"),
            bio_finishing_first=("fin", "first"),
            bio_finishing_last=("fin", "last"),
            bio_finishing_peak=("fin", "max"),
            bio_stamina_first=("stam", "first"),
            bio_stamina_last=("stam", "last"),
            bio_stamina_peak=("stam", "max"),
        )
    )
    agg["norm_name"] = agg["player_name"].map(norm_nfkd)

    # Match strictly by (norm_name, birth_year) first to avoid homonyms, then unique norm_name fallback
    pids: list[str | None] = []
    for r in agg.itertuples(index=False):
        cid = None
        if pd.notna(r.birth_year):
            cid = name_by_to_canon.get((r.norm_name, int(r.birth_year)))
            if cid is None:
                # +/- 1 year tolerance for calendar/year-end birth date discrepancies
                cid = name_by_to_canon.get((r.norm_name, int(r.birth_year) - 1)) or name_by_to_canon.get(
                    (r.norm_name, int(r.birth_year) + 1)
                )
        if cid is None:
            cid = name_to_canon.get(r.norm_name)
        pids.append(cid)

    agg["player_id"] = pids
    agg = agg.dropna(subset=["player_id"]).copy()
    agg["bio_span_years"] = (agg["bio_last_year"] - agg["bio_first_year"]).astype("int16")
    # Keep longest-span record if duplicate ESD ID maps to same canonical player
    agg = agg.sort_values(["player_id", "bio_span_years", "bio_pace_peak"], ascending=[True, False, False]).drop_duplicates(
        "player_id"
    )

    has_span = agg["bio_span_years"] >= 2
    agg["bio_pace_delta"] = np.where(has_span, agg["bio_pace_last"] - agg["bio_pace_first"], np.nan)
    agg["bio_dribbling_delta"] = np.where(has_span, agg["bio_dribbling_last"] - agg["bio_dribbling_first"], np.nan)
    agg["bio_finishing_delta"] = np.where(has_span, agg["bio_finishing_last"] - agg["bio_finishing_first"], np.nan)
    agg["bio_stamina_delta"] = np.where(has_span, agg["bio_stamina_last"] - agg["bio_stamina_first"], np.nan)

    return agg[
        [
            "player_id",
            "bio_first_year",
            "bio_last_year",
            "bio_pace_peak",
            "bio_dribbling_peak",
            "bio_finishing_peak",
            "bio_stamina_peak",
            "bio_pace_delta",
            "bio_dribbling_delta",
            "bio_finishing_delta",
            "bio_stamina_delta",
        ]
    ]


def build_duel_zones_table(
    dim: pd.DataFrame,
    name_to_canon: dict[str, str],
    name_by_to_canon: dict[tuple[str, int], str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build compact data/processed/player_duel_zones_360.parquet."""
    fb = _extract_fbref_2023_zones(name_to_canon)
    ev = _extract_eventos_2011_2017_zones(name_to_canon)
    bio = _extract_esd_biomechanics_2007_2016(name_to_canon, name_by_to_canon)

    # Outer merge FBRef + EVENTOS zones, then left-join biomechanics (plus keep bio-only icons in Top-5)
    zones = pd.merge(fb, ev, on="player_id", how="outer")
    # Prefer FBRef 2023/24 (exact touch thirds) when present, else EVENTOS 2011-2017 (location 1-19)
    has_fb = zones["fb_def_third_share"].notna()
    has_ev = zones["ev_def_third_share"].notna()

    zones["def_third_share"] = np.where(has_fb, zones["fb_def_third_share"], zones["ev_def_third_share"])
    zones["mid_third_share"] = np.where(has_fb, zones["fb_mid_third_share"], zones["ev_mid_third_share"])
    zones["att_third_share"] = np.where(has_fb, zones["fb_att_third_share"], zones["ev_att_third_share"])
    # Re-normalize strictly to sum == 1.000
    s3 = (zones["def_third_share"] + zones["mid_third_share"] + zones["att_third_share"]).clip(lower=1e-6)
    zones["def_third_share"] = zones["def_third_share"] / s3
    zones["mid_third_share"] = zones["mid_third_share"] / s3
    zones["att_third_share"] = zones["att_third_share"] / s3

    zones["box_touch_share"] = np.where(has_fb, zones["fb_box_touch_share"], zones["ev_box_touch_share"])
    zones["fouls_won_danger_90"] = np.where(has_fb, zones["fb_fouls_won_danger_90"], zones["ev_fouls_won_danger_90"])
    zones["duels_won_90"] = np.where(has_fb, zones["fb_duels_won_90"], zones["ev_duels_won_90"])
    zones["recoveries_90"] = zones["fb_recoveries_90"]
    zones["prog_carries_90"] = zones["fb_prog_carries_90"]
    zones["zone_source"] = np.where(
        has_fb & has_ev,
        "fbref+eventos",
        np.where(has_fb, "fbref_2023", "eventos_2011_2017"),
    )

    out = zones[
        [
            "player_id",
            "zone_source",
            "def_third_share",
            "mid_third_share",
            "att_third_share",
            "box_touch_share",
            "fouls_won_danger_90",
            "duels_won_90",
            "recoveries_90",
            "prog_carries_90",
        ]
    ].merge(bio, on="player_id", how="left")

    # Dominant clash zone label
    dom_idx = np.argmax(
        out[["def_third_share", "mid_third_share", "att_third_share"]].to_numpy(),
        axis=1,
    )
    out["dominant_zone"] = np.select(
        [dom_idx == 0, dom_idx == 1, dom_idx == 2],
        ["Tercio Defensivo", "Zona de Creación (Medio)", "Último Tercio / Área"],
        default="Zona de Creación (Medio)",
    )

    # Attach player display metadata
    meta = dim[["player_id", "understat_player_id", "player_name", "primary_position"]].drop_duplicates("player_id")
    out = out.merge(meta, on="player_id", how="left").rename(columns={"player_name": "player"})
    out["understat_player_id"] = pd.to_numeric(out["understat_player_id"], errors="coerce").astype("Int32")

    # Compact dtypes
    for c in (
        "def_third_share",
        "mid_third_share",
        "att_third_share",
        "box_touch_share",
        "fouls_won_danger_90",
        "duels_won_90",
        "recoveries_90",
        "prog_carries_90",
    ):
        out[c] = pd.to_numeric(out[c], errors="coerce").round(3).astype("float32")

    for c in (
        "bio_pace_peak",
        "bio_dribbling_peak",
        "bio_finishing_peak",
        "bio_stamina_peak",
        "bio_pace_delta",
        "bio_dribbling_delta",
        "bio_finishing_delta",
        "bio_stamina_delta",
    ):
        out[c] = pd.to_numeric(out[c], errors="coerce").round(1).astype("float32")

    for c in ("bio_first_year", "bio_last_year"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("Int16")

    ordered = [
        "player_id",
        "understat_player_id",
        "player",
        "primary_position",
        "zone_source",
        "dominant_zone",
        "def_third_share",
        "mid_third_share",
        "att_third_share",
        "box_touch_share",
        "fouls_won_danger_90",
        "duels_won_90",
        "recoveries_90",
        "prog_carries_90",
        "bio_first_year",
        "bio_last_year",
        "bio_pace_peak",
        "bio_dribbling_peak",
        "bio_finishing_peak",
        "bio_stamina_peak",
        "bio_pace_delta",
        "bio_dribbling_delta",
        "bio_finishing_delta",
        "bio_stamina_delta",
    ]
    out = out[ordered].sort_values(["duels_won_90", "player_id"], ascending=[False, True]).reset_index(drop=True)

    path = PROCESSED_DIR / "player_duel_zones_360.parquet"
    size_mb, _ = save_optimized_parquet(out, path, quantize_floats=False)

    audit = {
        "artifact": "player_duel_zones_360.parquet",
        "rows": int(len(out)),
        "size_mb": size_mb,
        "zone_sources": {str(k): int(v) for k, v in out["zone_source"].value_counts().to_dict().items()},
        "players_with_biomechanics": int(out["bio_pace_peak"].notna().sum()),
        "players_with_bio_evolution_delta": int(out["bio_pace_delta"].notna().sum()),
        "dominant_zone_counts": {str(k): int(v) for k, v in out["dominant_zone"].value_counts().to_dict().items()},
    }
    return out, audit


def build_resilience_onoff_table(
    dim: pd.DataFrame,
    tm_to_canon: dict[int, str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build compact data/processed/player_resilience_onoff_360.parquet from Transfermarkt."""
    tm_dir = BASE_DIR / "Football Data from Transfermarkt"

    # 1. Load games & club_games (for exact domestic club PPG and chronological match index)
    games = pd.read_csv(
        tm_dir / "games.csv",
        usecols=["game_id", "competition_id", "season", "date", "competition_type"],
        encoding="utf-8-sig",
        low_memory=False,
    )
    games["date_dt"] = pd.to_datetime(games["date"], errors="coerce")
    games = games.dropna(subset=["date_dt", "season"]).copy()
    games["season"] = games["season"].astype("int16")
    games = games[games["competition_type"] != "national_team_competition"].copy()

    cg = pd.read_csv(
        tm_dir / "club_games.csv",
        usecols=["game_id", "club_id", "own_goals", "opponent_goals"],
        encoding="utf-8-sig",
        low_memory=False,
    )
    cg = cg.dropna(subset=["own_goals", "opponent_goals"]).copy()
    cg["pts"] = np.where(cg["own_goals"] > cg["opponent_goals"], 3.0, np.where(cg["own_goals"] == cg["opponent_goals"], 1.0, 0.0))

    # Domestic league club-season schedules (ordered match sequence per club_id, season)
    dom_games = games[games["competition_type"] == "domestic_league"][["game_id", "season", "date_dt"]].drop_duplicates("game_id")
    club_dom = cg.merge(dom_games, on="game_id", how="inner")
    club_dom = club_dom.sort_values(["club_id", "season", "date_dt", "game_id"]).reset_index(drop=True)
    club_dom["match_seq"] = club_dom.groupby(["club_id", "season"]).cumcount().astype("int16")

    # Club-season totals for vectorized On-Off PPG calculation
    cs_tot = club_dom.groupby(["club_id", "season"], as_index=False).agg(
        club_games_total=("game_id", "count"),
        club_pts_total=("pts", "sum"),
    )

    # 2. Load TM penalty goals to get exact non-penalty goals (npG)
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

    # 3. Load appearances.csv
    ap = pd.read_csv(
        tm_dir / "appearances.csv",
        usecols=["game_id", "player_id", "player_club_id", "date", "goals", "assists", "minutes_played"],
        encoding="utf-8-sig",
        low_memory=False,
    )
    ap["minutes_played"] = pd.to_numeric(ap["minutes_played"], errors="coerce").fillna(0).astype("int16")
    ap = ap[ap["minutes_played"] > 0].copy()
    ap["canon_player_id"] = ap["player_id"].map(tm_to_canon)
    ap = ap.dropna(subset=["canon_player_id"]).copy()

    ap = ap.merge(tm_pens, on=["game_id", "player_id"], how="left")
    ap["pen_goals"] = ap["pen_goals"].fillna(0).astype("int16")
    ap["np_goals"] = (pd.to_numeric(ap["goals"], errors="coerce").fillna(0).astype("int16") - ap["pen_goals"]).clip(lower=0)
    ap["assists"] = pd.to_numeric(ap["assists"], errors="coerce").fillna(0).astype("int16")
    ap["npg_a"] = (ap["np_goals"] + ap["assists"]).astype("int16")
    ap["date_dt"] = pd.to_datetime(ap["date"], errors="coerce")
    ap = ap.dropna(subset=["date_dt"]).copy()

    # =========================================================================
    # METRIC A: Team Carry (On-Off PPG Delta: >= 60 min vs 0 min in same club-season)
    # =========================================================================
    ap_dom = ap.merge(
        club_dom[["game_id", "club_id", "season", "pts", "match_seq"]],
        left_on=["game_id", "player_club_id"],
        right_on=["game_id", "club_id"],
        how="inner",
    )

    # Aggregate per (player, club, season): games played (>=1 min), games >= 60 min, pts when >= 60 min, pts when played
    ap_dom["is_on60"] = (ap_dom["minutes_played"] >= 60).astype("int16")
    ap_dom["pts_on60"] = np.where(ap_dom["is_on60"] == 1, ap_dom["pts"], 0.0)

    pcs = (
        ap_dom.groupby(["canon_player_id", "club_id", "season"], as_index=False)
        .agg(
            games_played_any=("game_id", "count"),
            pts_played_any=("pts", "sum"),
            games_on60=("is_on60", "sum"),
            pts_on60=("pts_on60", "sum"),
        )
        .merge(cs_tot, on=["club_id", "season"], how="inner")
    )
    # Strictly 0-minute matches for this club-season = total club games minus games where player appeared >0 min
    pcs["games_off0"] = (pcs["club_games_total"] - pcs["games_played_any"]).clip(lower=0)
    pcs["pts_off0"] = (pcs["club_pts_total"] - pcs["pts_played_any"]).clip(lower=0.0)

    # Require >= 4 games ON (>=60m) AND >= 4 games OFF (0m) within the SAME club-season to avoid 1-game noise
    valid_onoff = pcs[(pcs["games_on60"] >= 4) & (pcs["games_off0"] >= 4)].copy()
    valid_onoff["ppg_on"] = valid_onoff["pts_on60"] / valid_onoff["games_on60"]
    valid_onoff["ppg_off"] = valid_onoff["pts_off0"] / valid_onoff["games_off0"]
    valid_onoff["delta"] = valid_onoff["ppg_on"] - valid_onoff["ppg_off"]
    # Harmonic sample weight emphasizing balanced on/off seasons
    valid_onoff["w"] = (2.0 * valid_onoff["games_on60"] * valid_onoff["games_off0"]) / (
        valid_onoff["games_on60"] + valid_onoff["games_off0"]
    )
    valid_onoff["w_ppg_on"] = valid_onoff["w"] * valid_onoff["ppg_on"]
    valid_onoff["w_ppg_off"] = valid_onoff["w"] * valid_onoff["ppg_off"]
    valid_onoff["w_delta"] = valid_onoff["w"] * valid_onoff["delta"]

    onoff_agg = valid_onoff.groupby("canon_player_id", as_index=False).agg(
        on_games=("games_on60", "sum"),
        off_games=("games_off0", "sum"),
        onoff_seasons=("season", "nunique"),
        _w=("w", "sum"),
        _w_on=("w_ppg_on", "sum"),
        _w_off=("w_ppg_off", "sum"),
        _w_delta=("w_delta", "sum"),
    )
    onoff_agg["ppg_on_60plus"] = onoff_agg["_w_on"] / onoff_agg["_w"]
    onoff_agg["ppg_off_0min"] = onoff_agg["_w_off"] / onoff_agg["_w"]
    onoff_agg["on_off_ppg_delta"] = onoff_agg["_w_delta"] / onoff_agg["_w"]
    onoff_agg = onoff_agg[["canon_player_id", "on_games", "off_games", "onoff_seasons", "ppg_on_60plus", "ppg_off_0min", "on_off_ppg_delta"]]

    # =========================================================================
    # METRIC B: Fatigue Decay (Congestion Delta: rest <= 3 days vs >= 6 days)
    # =========================================================================
    ap_all = ap.merge(games[["game_id", "competition_type"]], on="game_id", how="inner")
    ap_all = ap_all.sort_values(["canon_player_id", "date_dt", "game_id"]).reset_index(drop=True)
    prev_dt = ap_all.groupby("canon_player_id")["date_dt"].shift(1)
    ap_all["rest_days"] = (ap_all["date_dt"] - prev_dt).dt.days

    short_r = ap_all[ap_all["rest_days"].between(1, 3)]
    norm_r = ap_all[ap_all["rest_days"].between(6, 21)]

    s_agg = short_r.groupby("canon_player_id", as_index=False).agg(
        short_rest_mins=("minutes_played", "sum"),
        short_rest_ga=("npg_a", "sum"),
        short_rest_games=("game_id", "count"),
    )
    n_agg = norm_r.groupby("canon_player_id", as_index=False).agg(
        normal_rest_mins=("minutes_played", "sum"),
        normal_rest_ga=("npg_a", "sum"),
        normal_rest_games=("game_id", "count"),
    )
    cong = s_agg.merge(n_agg, on="canon_player_id", how="inner")
    # Require >= 270 min in BOTH short-rest and normal-rest regimes
    cong = cong[(cong["short_rest_mins"] >= 270) & (cong["normal_rest_mins"] >= 270)].copy()
    cong["npg_a_90_short_rest"] = cong["short_rest_ga"] * 90.0 / cong["short_rest_mins"]
    cong["npg_a_90_normal_rest"] = cong["normal_rest_ga"] * 90.0 / cong["normal_rest_mins"]
    cong["congestion_delta"] = cong["npg_a_90_short_rest"] - cong["npg_a_90_normal_rest"]
    cong = cong[
        [
            "canon_player_id",
            "short_rest_games",
            "normal_rest_games",
            "npg_a_90_short_rest",
            "npg_a_90_normal_rest",
            "congestion_delta",
        ]
    ]

    # =========================================================================
    # METRIC C: Post-Injury Recovery Delta (first 5 games after >= 4 consecutive league absences)
    # =========================================================================
    ap_dom_s = ap_dom.sort_values(["canon_player_id", "club_id", "season", "match_seq"]).reset_index(drop=True)
    prev_seq = ap_dom_s.groupby(["canon_player_id", "club_id", "season"])["match_seq"].shift(1)
    # Gap in club match sequence >= 5 means >= 4 consecutive league games missed (e.g., seq 10 -> seq 15 missed 11,12,13,14)
    ap_dom_s["missed_streak"] = (ap_dom_s["match_seq"] - prev_seq - 1).fillna(0)
    ap_dom_s["is_return_event"] = (ap_dom_s["missed_streak"] >= 4).astype("int8")

    # Vectorized detection of the first 5 appearances starting at each return event (within same player-club-season)
    ap_dom_s["app_idx"] = ap_dom_s.groupby(["canon_player_id", "club_id", "season"]).cumcount()
    ap_dom_s["ret_idx"] = np.where(ap_dom_s["is_return_event"] == 1, ap_dom_s["app_idx"], np.nan)
    ap_dom_s["last_ret_idx"] = ap_dom_s.groupby(["canon_player_id", "club_id", "season"])["ret_idx"].ffill()
    ap_dom_s["is_post_return5"] = (
        ap_dom_s["last_ret_idx"].notna() & ((ap_dom_s["app_idx"] - ap_dom_s["last_ret_idx"]) < 5)
    )

    ret_spells = ap_dom_s.groupby("canon_player_id")["is_return_event"].sum().rename("injury_absence_spells")
    post_r = (
        ap_dom_s[ap_dom_s["is_post_return5"]]
        .groupby("canon_player_id", as_index=False)
        .agg(post_ret_mins=("minutes_played", "sum"), post_ret_ga=("npg_a", "sum"))
    )
    base_r = (
        ap_dom_s[~ap_dom_s["is_post_return5"]]
        .groupby("canon_player_id", as_index=False)
        .agg(base_mins=("minutes_played", "sum"), base_ga=("npg_a", "sum"))
    )
    rec = post_r.merge(base_r, on="canon_player_id", how="inner").merge(
        ret_spells.reset_index(), on="canon_player_id", how="left"
    )
    # Require >= 180 post-return minutes and >= 450 baseline minutes
    rec = rec[(rec["post_ret_mins"] >= 180) & (rec["base_mins"] >= 450)].copy()
    rec["npg_a_90_post_return5"] = rec["post_ret_ga"] * 90.0 / rec["post_ret_mins"]
    rec["npg_a_90_healthy_base"] = rec["base_ga"] * 90.0 / rec["base_mins"]
    rec["post_injury_recovery_delta"] = rec["npg_a_90_post_return5"] - rec["npg_a_90_healthy_base"]
    rec = rec[
        [
            "canon_player_id",
            "injury_absence_spells",
            "npg_a_90_post_return5",
            "npg_a_90_healthy_base",
            "post_injury_recovery_delta",
        ]
    ]

    # Combine all 3 resilience pillars & keep players with >= 2 pillars OR >= 15 on+off games (tight Cloud budget)
    out = onoff_agg.merge(cong, on="canon_player_id", how="outer").merge(rec, on="canon_player_id", how="outer")
    out = out.rename(columns={"canon_player_id": "player_id"})
    n_pillars = (
        out["on_off_ppg_delta"].notna().astype(int)
        + out["congestion_delta"].notna().astype(int)
        + out["post_injury_recovery_delta"].notna().astype(int)
    )
    # Keep high-signal players (>= 2 pillars, OR Understat Top-5 players) for crisp signal & 62 MB budget headroom
    us_ids = set(dim.loc[dim["understat_player_id"].notna(), "player_id"])
    keep = (n_pillars >= 2) | (out["player_id"].isin(us_ids))
    out = out.loc[keep].copy()

    meta = dim[["player_id", "understat_player_id", "player_name", "primary_position"]].drop_duplicates("player_id")
    out = out.merge(meta, on="player_id", how="left").rename(columns={"player_name": "player"})
    out["understat_player_id"] = pd.to_numeric(out["understat_player_id"], errors="coerce").astype("Int32")

    # Resilience profile archetype
    out["resilience_profile"] = np.select(
        [
            (out["on_off_ppg_delta"].fillna(0) >= 0.25) & (out["congestion_delta"].fillna(0) >= -0.05),
            out["on_off_ppg_delta"].fillna(0) >= 0.25,
            out["congestion_delta"].fillna(0) <= -0.15,
            out["post_injury_recovery_delta"].fillna(0) >= 0.05,
        ],
        [
            "Motor Indispensable (Carry + Ironman)",
            "Team Carry Decisivo",
            "Sensible a Congestión",
            "Recuperación Rápida Post-Lesión",
        ],
        default="Rendimiento Estable",
    )

    for c in ("on_games", "off_games", "onoff_seasons", "short_rest_games", "normal_rest_games", "injury_absence_spells"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("Int16")

    for c in (
        "ppg_on_60plus",
        "ppg_off_0min",
        "on_off_ppg_delta",
        "npg_a_90_short_rest",
        "npg_a_90_normal_rest",
        "congestion_delta",
        "npg_a_90_post_return5",
        "npg_a_90_healthy_base",
        "post_injury_recovery_delta",
    ):
        out[c] = pd.to_numeric(out[c], errors="coerce").round(3).astype("float32")

    ordered = [
        "player_id",
        "understat_player_id",
        "player",
        "primary_position",
        "resilience_profile",
        "on_games",
        "off_games",
        "onoff_seasons",
        "ppg_on_60plus",
        "ppg_off_0min",
        "on_off_ppg_delta",
        "short_rest_games",
        "normal_rest_games",
        "npg_a_90_short_rest",
        "npg_a_90_normal_rest",
        "congestion_delta",
        "injury_absence_spells",
        "npg_a_90_post_return5",
        "npg_a_90_healthy_base",
        "post_injury_recovery_delta",
    ]
    out = out[ordered].sort_values(["on_off_ppg_delta", "player_id"], ascending=[False, True], na_position="last").reset_index(drop=True)

    path = PROCESSED_DIR / "player_resilience_onoff_360.parquet"
    size_mb, _ = save_optimized_parquet(out, path, quantize_floats=False)

    audit = {
        "artifact": "player_resilience_onoff_360.parquet",
        "rows": int(len(out)),
        "size_mb": size_mb,
        "players_with_onoff": int(out["on_off_ppg_delta"].notna().sum()),
        "players_with_congestion": int(out["congestion_delta"].notna().sum()),
        "players_with_post_injury": int(out["post_injury_recovery_delta"].notna().sum()),
        "median_on_off_ppg_delta": round(float(out["on_off_ppg_delta"].dropna().median()), 4),
        "median_congestion_delta": round(float(out["congestion_delta"].dropna().median()), 4),
        "median_post_injury_delta": round(float(out["post_injury_recovery_delta"].dropna().median()), 4),
        "profile_counts": {str(k): int(v) for k, v in out["resilience_profile"].value_counts().to_dict().items()},
    }
    return out, audit


def main() -> None:
    t0 = time.perf_counter()
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    dim, name_to_canon, name_by_to_canon, tm_to_canon = _load_dim_players_maps()

    dz, dz_audit = build_duel_zones_table(dim, name_to_canon, name_by_to_canon)
    ro, ro_audit = build_resilience_onoff_table(dim, tm_to_canon)

    proc_mb = round(sum(p.stat().st_size for p in PROCESSED_DIR.glob("*.parquet")) / (1024 * 1024), 4)
    models_mb = round(sum(p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file()) / (1024 * 1024), 4)
    combined_mb = round(proc_mb + models_mb, 4)

    summary = {
        "phase": 20,
        "step": "build_duel_zones_and_carry_360",
        "duel_zones": dz_audit,
        "resilience_onoff": ro_audit,
        "processed_total_mb": proc_mb,
        "models_total_mb": models_mb,
        "combined_total_mb": combined_mb,
        "within_62mb_budget": combined_mb <= BUDGET_LIMIT_MB,
        "headroom_mb": round(BUDGET_LIMIT_MB - combined_mb, 4),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (INTERIM_DIR / "phase20_extrapolation_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"[Phase 20 Extrapolation] duel_zones={dz_audit['rows']:,} ({dz_audit['size_mb']:.3f} MB) | "
        f"resilience={ro_audit['rows']:,} ({ro_audit['size_mb']:.3f} MB) | "
        f"combined={combined_mb:.2f} MB / {BUDGET_LIMIT_MB:.2f} MB (headroom={summary['headroom_mb']:.2f} MB) | "
        f"elapsed={summary['elapsed_sec']}s"
    )
    print(f"  Duel Zones sources: {dz_audit['zone_sources']} | biomechanics={dz_audit['players_with_biomechanics']:,} (deltas={dz_audit['players_with_bio_evolution_delta']:,})")
    print(f"  Resilience pillars: on_off={ro_audit['players_with_onoff']:,} | congestion={ro_audit['players_with_congestion']:,} | post_injury={ro_audit['players_with_post_injury']:,}")


if __name__ == "__main__":
    main()
