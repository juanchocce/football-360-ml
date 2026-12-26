"""Phase 14 Step 1: Longitudinal v4.0 Temporal Granularity, Exact Seasonal Age & Club Seasons 360.

Implements:
1. Exact `birth_date` enrichment in `dim_players.parquet` from Transfermarkt + ESD (read-only),
   with deterministic homonym birth-date collision detection & repair against Top-5 career spans.
2. Exact age computation (`age_at_season_start` at Aug 1 of season_start_year,
   `age_at_season_peak` at Feb 1 of season_start_year + 1), strict `season_label` ("YYYY/YYYY+1"),
   and explicit v4.0 5-band performance labels (`Galáctico`, `Estrella`, `Titular Top`,
   `Nivel Medio`, `Nivel Bajo`) across `player_seasons_360.parquet` and `season_leaderboards_360.parquet`.
3. Consolidated `club_seasons_360.parquet` (1993/1994–2025/2026+) preserving all Phase 6 invariants,
   adding Home vs Away differentials, backfilled 2014–2016 + 2017–2025 xG/xGA/PPDA/deep/xPts
   (strictly preserving NaN before 2014), Elo trajectory deltas, top standout players per club-season,
   and `is_prime_dynasty`.
4. Explicit dual temporal granularity across season tables (`season_label` = "YYYY/YYYY+1") and
   exact-date event tables (`calendar_year` = YYYY strictly 1 Jan – 31 Dec in `goat_all_goals_360.parquet`).

Strictly cloud-portable (zero hardcoded OS paths), read-only on `base_informativa/`,
float32 quantized to 4 decimals + ZSTD level 9 compression.
"""

from __future__ import annotations

import json
from src.ingestion.paths import resolve_matches_canonical_path
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analytics.build_club_league_360 import build_team_match_panel
from src.analytics.build_player_360 import save_compact_parquet
from src.analytics.build_player_v3_master import UNDERSTAT_TOP5_MAP, resolve_team_name
from src.ingestion.build_lakehouse_v3 import norm_nfkd
from src.ingestion.entity_resolution import normalize_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "base_informativa"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

BAND_V4_MAP: dict[str, str] = {
    "Galactico": "Galáctico",
    "Estrella": "Estrella",
    "Titular Top": "Titular Top",
    "Regular": "Nivel Medio",
    "Bajo": "Nivel Bajo",
    "Muestra Insuficiente": "Muestra Insuficiente",
}


def format_season_label(series: pd.Series) -> pd.Series:
    """Format integer season_start_year strictly as 'YYYY/YYYY+1'."""
    y = pd.to_numeric(series, errors="raise").astype("int64")
    return y.astype(str) + "/" + (y + 1).astype(str)


def compute_exact_seasonal_ages(
    season_start_year: pd.Series,
    birth_date_iso: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Compute age_at_season_start (Aug 1 of y) and age_at_season_peak (Feb 1 of y+1)."""
    y = pd.to_numeric(season_start_year, errors="coerce").astype("Int64")
    bd = pd.to_datetime(birth_date_iso, errors="coerce")
    aug1 = pd.to_datetime(y.astype(str) + "-08-01", errors="coerce")
    feb1 = pd.to_datetime((y + 1).astype(str) + "-02-01", errors="coerce")

    age_start = ((aug1 - bd).dt.days / 365.25).astype("float32")
    age_peak = ((feb1 - bd).dt.days / 365.25).astype("float32")
    return age_start, age_peak


def enrich_dim_players_birth_date(
    ps_seasons: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Populate exact `birth_date` in dim_players.parquet and fix homonym age collisions."""
    dp = pd.read_parquet(PROCESSED_DIR / "dim_players.parquet")

    # 1. Primary source: Transfermarkt players.csv (read-only)
    tm = pd.read_csv(
        BASE_DIR / "Football Data from Transfermarkt" / "players.csv",
        usecols=["player_id", "name", "date_of_birth", "current_club_name", "highest_market_value_in_eur"],
        encoding="utf-8-sig",
        low_memory=False,
    )
    tm["tm_player_id"] = pd.to_numeric(tm["player_id"], errors="coerce").astype("Int32")
    tm["bd"] = pd.to_datetime(tm["date_of_birth"], errors="coerce")
    tm["norm_name"] = tm["name"].astype(str).map(norm_nfkd)
    tm_valid = tm.dropna(subset=["tm_player_id", "bd"]).drop_duplicates(subset=["tm_player_id"])
    tm_id_to_bd = tm_valid.set_index("tm_player_id")["bd"].to_dict()

    bd_series = dp["tm_player_id"].map(tm_id_to_bd)
    from_tm_count = int(bd_series.notna().sum())

    # 2. Secondary source: European Soccer Database Player.birthday (unique norm_name only)
    from_esd_count = 0
    esd_path = BASE_DIR / "European Soccer Database 2008-2016" / "database.sqlite"
    if esd_path.exists():
        conn = sqlite3.connect(esd_path)
        try:
            esd_df = pd.read_sql("SELECT player_name, birthday FROM Player WHERE birthday IS NOT NULL", conn)
        finally:
            conn.close()
        esd_df["norm_name"] = esd_df["player_name"].astype(str).map(norm_nfkd)
        esd_df["bd"] = pd.to_datetime(esd_df["birthday"], errors="coerce")
        esd_uniq = esd_df.dropna(subset=["bd"]).drop_duplicates(subset=["norm_name"], keep=False)
        esd_map = esd_uniq.set_index("norm_name")["bd"].to_dict()

        missing_mask = bd_series.isna()
        cand_esd = dp.loc[missing_mask, "norm_name"].map(esd_map)
        # Validate against existing birth_year if present
        existing_by = dp.loc[missing_mask, "birth_year"]
        by_ok = existing_by.isna() | (cand_esd.dt.year.sub(existing_by.astype("float64")).abs() <= 1)
        valid_esd = cand_esd.where(by_ok)
        from_esd_count = int(valid_esd.notna().sum())
        bd_series.loc[missing_mask] = valid_esd

    # 3. Deterministic homonym birth-date sanity check against Understat Top-5 career spans
    us_spans = (
        ps_seasons.groupby("player_id", as_index=False)
        .agg(
            min_season=("season_start_year", "min"),
            max_season=("season_start_year", "max"),
            clubs=("team_name", lambda s: set(normalize_text(x) for x in s.dropna().unique())),
        )
        .set_index("player_id")
    )

    # Index Transfermarkt candidates by norm_name for collision repair
    tm_by_name: dict[str, list[tuple[pd.Timestamp, str, float]]] = {}
    for row in tm_valid.itertuples(index=False):
        club_n = normalize_text(str(row.current_club_name)) if pd.notna(row.current_club_name) else ""
        mv = float(row.highest_market_value_in_eur) if pd.notna(row.highest_market_value_in_eur) else 0.0
        tm_by_name.setdefault(row.norm_name, []).append((row.bd, club_n, mv))

    homonym_detected = 0
    homonym_repaired = 0
    homonym_nullified = 0
    repaired_examples: list[dict[str, Any]] = []

    us_mask = dp["understat_player_id"].notna()
    for idx in dp.index[us_mask]:
        us_id = int(dp.at[idx, "understat_player_id"])
        if us_id not in us_spans.index:
            continue
        bd_val = bd_series.at[idx]
        if pd.isna(bd_val):
            continue
        min_s = int(us_spans.at[us_id, "min_season"])
        max_s = int(us_spans.at[us_id, "max_season"])
        clubs = us_spans.at[us_id, "clubs"]

        debut_peak = (pd.Timestamp(year=min_s + 1, month=2, day=1) - bd_val).days / 365.25
        last_peak = (pd.Timestamp(year=max_s + 1, month=2, day=1) - bd_val).days / 365.25

        if debut_peak < 15.0 or last_peak > 45.0:
            homonym_detected += 1
            nname = str(dp.at[idx, "norm_name"])
            cands = tm_by_name.get(nname, [])
            valid_cands = []
            for c_bd, c_club, c_mv in cands:
                d_pk = (pd.Timestamp(year=min_s + 1, month=2, day=1) - c_bd).days / 365.25
                l_pk = (pd.Timestamp(year=max_s + 1, month=2, day=1) - c_bd).days / 365.25
                if 15.0 <= d_pk <= 40.0 and l_pk <= 45.0:
                    club_match = int(bool(c_club) and any(c_club in cl or cl in c_club for cl in clubs))
                    valid_cands.append((club_match, c_mv, c_bd))

            if len(valid_cands) == 1 or (len(valid_cands) > 1 and max(x[0] for x in valid_cands) == 1):
                valid_cands.sort(key=lambda x: (x[0], x[1]), reverse=True)
                best_bd = valid_cands[0][2]
                bd_series.at[idx] = best_bd
                dp.at[idx, "birth_year"] = np.int16(best_bd.year)
                homonym_repaired += 1
                repaired_examples.append(
                    {
                        "player_name": str(dp.at[idx, "player_name"]),
                        "old_birth_date": bd_val.strftime("%Y-%m-%d"),
                        "new_birth_date": best_bd.strftime("%Y-%m-%d"),
                        "action": "repaired",
                    }
                )
            else:
                bd_series.at[idx] = pd.NaT
                dp.at[idx, "birth_year"] = pd.NA
                homonym_nullified += 1
                repaired_examples.append(
                    {
                        "player_name": str(dp.at[idx, "player_name"]),
                        "old_birth_date": bd_val.strftime("%Y-%m-%d"),
                        "new_birth_date": None,
                        "action": "nullified_ambiguous_homonym",
                    }
                )

    dp["birth_date"] = bd_series.dt.strftime("%Y-%m-%d")
    dp.loc[bd_series.isna(), "birth_date"] = None

    # Fill missing birth_year when exact birth_date exists
    has_bd_no_by = bd_series.notna() & dp["birth_year"].isna()
    dp.loc[has_bd_no_by, "birth_year"] = bd_series.loc[has_bd_no_by].dt.year.astype("Int16")

    dim_mb = save_compact_parquet(dp, PROCESSED_DIR / "dim_players.parquet")
    stats = {
        "dim_players_rows": int(len(dp)),
        "dim_players_size_mb": dim_mb,
        "birth_date_from_tm": from_tm_count,
        "birth_date_from_esd": from_esd_count,
        "birth_date_total_non_null": int(dp["birth_date"].notna().sum()),
        "birth_date_coverage_pct": round(float(dp["birth_date"].notna().mean() * 100.0), 2),
        "homonym_collisions_detected": homonym_detected,
        "homonym_collisions_repaired": homonym_repaired,
        "homonym_collisions_nullified": homonym_nullified,
        "homonym_audit_log": repaired_examples,
    }
    return dp, stats


def enrich_player_seasons_and_leaderboards(
    dim_players: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Cross-join birth_date, seasonal ages, season_label and 5-band v4 labels."""
    dp_us = (
        dim_players.dropna(subset=["understat_player_id"])
        .drop_duplicates(subset=["understat_player_id"])
        .set_index("understat_player_id")
    )
    us_to_bd = dp_us["birth_date"].to_dict()

    # 1. player_seasons_360.parquet
    ps = pd.read_parquet(PROCESSED_DIR / "player_seasons_360.parquet")
    ps["season_label"] = format_season_label(ps["season_start_year"])
    ps["birth_date"] = ps["player_id"].map(us_to_bd)
    age_s, age_p = compute_exact_seasonal_ages(ps["season_start_year"], ps["birth_date"])
    ps["age_at_season_start"] = age_s
    ps["age_at_season_peak"] = age_p
    ps["performance_band_v4"] = ps["global_tier"].map(BAND_V4_MAP).fillna("Muestra Insuficiente")
    ps["performance_band_v7"] = ps["performance_band_v4"]
    ps["npxg_xa_90"] = (ps["npxg_90"].astype("float64") + ps["xa_90"].astype("float64")).astype("float32")
    ps["npg_a_90"] = (ps["npg_90"].astype("float64") + ps["assists_90"].astype("float64")).astype("float32")

    ps_mb = save_compact_parquet(ps, PROCESSED_DIR / "player_seasons_360.parquet")

    # 2. season_leaderboards_360.parquet
    lb = pd.read_parquet(PROCESSED_DIR / "season_leaderboards_360.parquet")
    lb["season_label"] = format_season_label(lb["season_start_year"])
    lb["birth_date"] = lb["player_id"].map(us_to_bd)
    lb_age_s, lb_age_p = compute_exact_seasonal_ages(lb["season_start_year"], lb["birth_date"])
    lb["age_at_season_start"] = lb_age_s
    lb["age_at_season_peak"] = lb_age_p
    # Keep age_in_season consistent with repaired exact birth_date (null where homonym nullified)
    lb["age_in_season"] = np.floor(lb["age_at_season_peak"]).astype("float32")
    lb["performance_band_v4"] = lb["global_tier"].map(BAND_V4_MAP).fillna("Nivel Medio")
    lb["performance_band_v7"] = lb["performance_band_v4"]
    lb["npxg_xa_90"] = (lb["npxg_90"].astype("float64") + lb["xa_90"].astype("float64")).astype("float32")
    lb["npg_a_90"] = (lb["npg_90"].astype("float64") + lb["assists_90"].astype("float64")).astype("float32")

    lb_mb = save_compact_parquet(lb, PROCESSED_DIR / "season_leaderboards_360.parquet")

    ps_q = ps[ps["is_zscore_qualified"]]
    stats = {
        "player_seasons_360": {
            "rows": int(len(ps)),
            "cols": int(ps.shape[1]),
            "size_mb": ps_mb,
            "birth_date_coverage_pct": round(float(ps["birth_date"].notna().mean() * 100.0), 2),
            "qualified_birth_date_coverage_pct": round(float(ps_q["birth_date"].notna().mean() * 100.0), 2),
            "age_at_season_start_min": round(float(ps["age_at_season_start"].min()), 2),
            "age_at_season_start_max": round(float(ps["age_at_season_start"].max()), 2),
            "age_at_season_peak_min": round(float(ps["age_at_season_peak"].min()), 2),
            "age_at_season_peak_max": round(float(ps["age_at_season_peak"].max()), 2),
            "qualified_age_start_min": round(float(ps_q["age_at_season_start"].min()), 2),
            "qualified_age_peak_max": round(float(ps_q["age_at_season_peak"].max()), 2),
            "performance_band_v4_counts": ps["performance_band_v4"].value_counts().to_dict(),
        },
        "season_leaderboards_360": {
            "rows": int(len(lb)),
            "cols": int(lb.shape[1]),
            "size_mb": lb_mb,
            "birth_date_coverage_pct": round(float(lb["birth_date"].notna().mean() * 100.0), 2),
            "age_at_season_start_min": round(float(lb["age_at_season_start"].min()), 2),
            "age_at_season_peak_max": round(float(lb["age_at_season_peak"].max()), 2),
            "performance_band_v4_counts": lb["performance_band_v4"].value_counts().to_dict(),
        },
    }
    return ps, lb, stats


def load_understat_team_xg_2014_2016(
    country_aliases: dict[str, dict[str, str]],
    norm_aliases: dict[str, dict[str, str]],
) -> pd.DataFrame:
    """Backfill Top-5 EU team-season xG, xGA, npxGD, PPDA, deep, xPts for 2014–2016 from Understat."""
    us_dir = BASE_DIR / "UNDERSTAT 2014-2023"
    frames: list[pd.DataFrame] = []

    for folder_name, (lcode, ccode) in UNDERSTAT_TOP5_MAP.items():
        fpath = us_dir / folder_name / "season.csv"
        if not fpath.exists():
            continue
        df = pd.read_csv(fpath, encoding="utf-8-sig", low_memory=False)
        df["season_start_year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
        df = df[df["season_start_year"].isin([2014, 2015, 2016])].copy()
        if df.empty:
            continue

        df["league_code"] = lcode
        df["team_id"] = [
            resolve_team_name(str(t), ccode, country_aliases, norm_aliases) for t in df["title"]
        ]
        for col in ("xG", "xGA", "npxGD", "deep", "deep_allowed", "xpts", "ppda.att", "ppda.def", "ppda_allowed.att", "ppda_allowed.def"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # Match-level PPDA = ppda.att / ppda.def (protecting against div by 0)
        df["ppda"] = np.where(df["ppda.def"] > 0, df["ppda.att"] / df["ppda.def"], np.nan)
        df["ppda_allowed"] = np.where(
            df["ppda_allowed.def"] > 0, df["ppda_allowed.att"] / df["ppda_allowed.def"], np.nan
        )

        agg = (
            df.groupby(["league_code", "season_start_year", "team_id"], as_index=False)
            .agg(
                xg_for=("xG", "sum"),
                xg_against=("xGA", "sum"),
                npxgd=("npxGD", "sum"),
                ppda_avg=("ppda", "mean"),
                ppda_allowed_avg=("ppda_allowed", "mean"),
                deep_avg=("deep", "mean"),
                deep_allowed_avg=("deep_allowed", "mean"),
                xpts=("xpts", "sum"),
            )
        )
        frames.append(agg)

    if not frames:
        return pd.DataFrame(
            columns=[
                "league_code", "season_start_year", "team_id",
                "xg_for", "xg_against", "npxgd", "ppda_avg",
                "ppda_allowed_avg", "deep_avg", "deep_allowed_avg", "xpts",
            ]
        )
    out = pd.concat(frames, ignore_index=True)
    out["season_start_year"] = out["season_start_year"].astype("int16")
    return out


def build_enriched_club_seasons_360(
    ps: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rebuild and enrich club_seasons_360.parquet (1993/1994–2025/2026+) preserving Phase 6 invariants."""
    matches = pd.read_parquet(
        resolve_matches_canonical_path(),
        columns=[
            "match_id", "match_date", "league_code", "country_code", "season_start_year",
            "home_team_id", "away_team_id", "home_goals", "away_goals",
            "elo_home_pre", "elo_away_pre",
        ],
    )
    team_xg = pd.read_parquet(PROCESSED_DIR / "team_xg_logs.parquet")
    dim_teams = pd.read_parquet(INTERIM_DIR / "dim_teams.parquet")
    alias_cfg = json.loads((INTERIM_DIR / "team_aliases.json").read_text(encoding="utf-8"))

    team_name_map = dim_teams.set_index("team_id")["canonical_name"].to_dict()
    country_aliases = alias_cfg["country_alias_to_team_id"]
    norm_aliases = {cc: {normalize_text(k): v for k, v in d.items()} for cc, d in country_aliases.items()}

    # 1. Core standings & Elo trajectory (100% consistent with Phase 6)
    panel = build_team_match_panel(matches)
    cs = (
        panel.groupby(["league_code", "country_code", "season_start_year", "team_id"], as_index=False)
        .agg(
            matches_played=("match_id", "count"),
            wins=("win", "sum"),
            draws=("draw", "sum"),
            losses=("loss", "sum"),
            gf=("gf", "sum"),
            ga=("ga", "sum"),
            points=("pts", "sum"),
            elo_season_start=("elo_pre", "first"),
            elo_season_end=("elo_pre", "last"),
            elo_season_peak=("elo_pre", "max"),
        )
    )
    cs["gd"] = cs["gf"] - cs["ga"]
    mp_clip = cs["matches_played"].clip(lower=1)
    cs["ppg"] = cs["points"] / mp_clip
    cs["win_rate"] = cs["wins"] / mp_clip
    cs["gf_per_match"] = cs["gf"] / mp_clip
    cs["ga_per_match"] = cs["ga"] / mp_clip
    cs["gd_per_match"] = cs["gd"] / mp_clip
    cs["elo_season_delta"] = cs["elo_season_end"] - cs["elo_season_start"]
    cs["team_name"] = cs["team_id"].map(team_name_map).fillna(cs["team_id"])
    cs["season_label"] = format_season_label(cs["season_start_year"])

    cs = cs.sort_values(
        ["league_code", "season_start_year", "points", "gd", "gf", "wins", "team_id"],
        ascending=[True, True, False, False, False, False, True],
    ).reset_index(drop=True)
    cs["rank"] = cs.groupby(["league_code", "season_start_year"]).cumcount() + 1
    cs["teams_in_league"] = cs.groupby(["league_code", "season_start_year"])["team_id"].transform("count")

    # 2. Home vs Away differential directly from matches_canonical
    hm = matches.assign(
        h_pts=(3 * (matches["home_goals"] > matches["away_goals"]).astype("int16")
               + (matches["home_goals"] == matches["away_goals"]).astype("int16"))
    )
    home_agg = (
        hm.groupby(["league_code", "season_start_year", "home_team_id"], as_index=False)
        .agg(
            home_matches=("match_id", "count"),
            home_points=("h_pts", "sum"),
            home_gf=("home_goals", "sum"),
            home_ga=("away_goals", "sum"),
        )
        .rename(columns={"home_team_id": "team_id"})
    )
    am = matches.assign(
        a_pts=(3 * (matches["away_goals"] > matches["home_goals"]).astype("int16")
               + (matches["away_goals"] == matches["home_goals"]).astype("int16"))
    )
    away_agg = (
        am.groupby(["league_code", "season_start_year", "away_team_id"], as_index=False)
        .agg(
            away_matches=("match_id", "count"),
            away_points=("a_pts", "sum"),
            away_gf=("away_goals", "sum"),
            away_ga=("home_goals", "sum"),
        )
        .rename(columns={"away_team_id": "team_id"})
    )
    cs = cs.merge(home_agg, on=["league_code", "season_start_year", "team_id"], how="left")
    cs = cs.merge(away_agg, on=["league_code", "season_start_year", "team_id"], how="left")

    for c in ("home_matches", "away_matches", "home_points", "away_points", "home_gf", "home_ga", "away_gf", "away_ga"):
        cs[c] = cs[c].fillna(0).astype("int16")

    cs["home_ppg"] = np.where(cs["home_matches"] > 0, cs["home_points"] / cs["home_matches"], np.nan)
    cs["away_ppg"] = np.where(cs["away_matches"] > 0, cs["away_points"] / cs["away_matches"], np.nan)
    cs["home_away_ppg_diff"] = cs["home_ppg"] - cs["away_ppg"]
    cs["home_gf_pg"] = np.where(cs["home_matches"] > 0, cs["home_gf"] / cs["home_matches"], np.nan)
    cs["away_gf_pg"] = np.where(cs["away_matches"] > 0, cs["away_gf"] / cs["away_matches"], np.nan)
    cs["home_ga_pg"] = np.where(cs["home_matches"] > 0, cs["home_ga"] / cs["home_matches"], np.nan)
    cs["away_ga_pg"] = np.where(cs["away_matches"] > 0, cs["away_ga"] / cs["away_matches"], np.nan)
    cs = cs.drop(columns=["home_gf", "home_ga", "away_gf", "away_ga"])

    # 3. Combine Top-5 EU xG/PPDA/deep (2014–2016 Understat backfill + 2017–2025 team_xg_logs)
    xg_17_25 = (
        team_xg.groupby(["league_code", "season_start_year", "team_id"], as_index=False)
        .agg(
            xg_for=("xg", "sum"),
            xg_against=("xga", "sum"),
            npxgd=("npxgd", "sum"),
            ppda_avg=("ppda", "mean"),
            ppda_allowed_avg=("ppda_allowed", "mean"),
            deep_avg=("deep", "mean"),
            deep_allowed_avg=("deep_allowed", "mean"),
            xpts=("xpts", "sum"),
        )
    )
    xg_14_16 = load_understat_team_xg_2014_2016(country_aliases, norm_aliases)
    xg_all = pd.concat([xg_14_16, xg_17_25], ignore_index=True)
    xg_all = xg_all.drop_duplicates(subset=["league_code", "season_start_year", "team_id"], keep="last")

    cs = cs.merge(xg_all, on=["league_code", "season_start_year", "team_id"], how="left")

    # Enforce strict NaN before 2014
    pre2014 = cs["season_start_year"] < 2014
    for c in ("xg_for", "xg_against", "npxgd", "ppda_avg", "ppda_allowed_avg", "deep_avg", "deep_allowed_avg", "xpts"):
        cs.loc[pre2014, c] = np.nan

    cs["xg_for_pg"] = np.where(cs["xg_for"].notna(), cs["xg_for"] / mp_clip, np.nan)
    cs["xg_against_pg"] = np.where(cs["xg_against"].notna(), cs["xg_against"] / mp_clip, np.nan)
    cs["xg_diff_pg"] = cs["xg_for_pg"] - cs["xg_against_pg"]
    cs["xg_overperf"] = cs["gf"] - cs["xg_for"]

    # 4. Club Era & Prime Dynasty flag (100% compatible with Phase 6 VALID_CLUB_ERAS)
    cs["own_ppg_pct"] = cs.groupby("team_id")["ppg"].rank(pct=True)
    denom = (cs["teams_in_league"] - 1).clip(lower=1)
    cs["league_rank_pct"] = 1.0 - (cs["rank"] - 1) / denom
    comp = 0.5 * cs["own_ppg_pct"] + 0.5 * cs["league_rank_pct"]

    is_prime = (
        (cs["rank"] == 1)
        | ((cs["league_rank_pct"] >= 0.80) & (cs["own_ppg_pct"] >= 0.70))
        | (comp >= 0.82)
    )
    is_comp = (~is_prime) & ((cs["league_rank_pct"] >= 0.58) | (comp >= 0.60))
    is_mid = (~is_prime) & (~is_comp) & ((cs["league_rank_pct"] >= 0.22) & (comp >= 0.30))

    cs["club_era"] = np.select(
        [is_prime, is_comp, is_mid],
        ["Era Prime / Dinastia", "Competitivo / Copas", "Media Tabla"],
        default="Crisis / Descenso",
    )
    cs["is_prime_dynasty"] = cs["club_era"] == "Era Prime / Dinastia"

    # 5. Standout players of the club-season from player_seasons_360
    ps_rank = ps.sort_values(
        ["league_code", "season_start_year", "team_id", "weighted_score", "minutes"],
        ascending=[True, True, True, False, False],
    )
    top_rows: list[dict[str, Any]] = []
    for (lg, ssn, tid), grp in ps_rank.groupby(["league_code", "season_start_year", "team_id"], sort=False):
        qgrp = grp[grp["minutes"] >= 450]
        use = qgrp if len(qgrp) > 0 else grp
        top3 = use.head(3)
        labels = [
            f"{r.player} ({r.primary_position}, {int(r.goals)}G+{int(r.assists)}A)"
            for r in top3.itertuples(index=False)
        ]
        max_z = float(grp["opta_adjusted_zscore"].max()) if grp["opta_adjusted_zscore"].notna().any() else np.nan
        top_rows.append(
            {
                "league_code": lg,
                "season_start_year": int(ssn),
                "team_id": tid,
                "top_player_name": str(top3.iloc[0]["player"]),
                "top_players_season": " · ".join(labels),
                "top_player_zscore": max_z,
            }
        )
    top_df = pd.DataFrame(top_rows)
    top_df["season_start_year"] = top_df["season_start_year"].astype("int16")
    cs = cs.merge(top_df, on=["league_code", "season_start_year", "team_id"], how="left")

    cs_mb = save_compact_parquet(cs, PROCESSED_DIR / "club_seasons_360.parquet")

    stats = {
        "rows": int(len(cs)),
        "cols": int(cs.shape[1]),
        "size_mb": cs_mb,
        "season_min": int(cs["season_start_year"].min()),
        "season_max": int(cs["season_start_year"].max()),
        "xg_non_null_rows": int(cs["xg_for"].notna().sum()),
        "xg_2014_2016_backfilled_rows": int(cs[cs["season_start_year"].between(2014, 2016)]["xg_for"].notna().sum()),
        "xg_pre_2014_non_null_rows": int(cs[cs["season_start_year"] < 2014]["xg_for"].notna().sum()),
        "ppda_pre_2014_non_null_rows": int(cs[cs["season_start_year"] < 2014]["ppda_avg"].notna().sum()),
        "standout_players_covered_rows": int(cs["top_players_season"].notna().sum()),
        "prime_dynasty_rows": int(cs["is_prime_dynasty"].sum()),
    }
    return cs, stats


def standardize_other_temporal_tables() -> dict[str, Any]:
    """Ensure strict 'YYYY/YYYY+1' season_label on all season tables and calendar_year on exact-date events."""
    summary: dict[str, Any] = {}

    # Season-level tables
    for fname in ("league_dna_360.parquet", "league_thresholds_360.parquet", "sub23_prospects_360.parquet"):
        fpath = PROCESSED_DIR / fname
        df = pd.read_parquet(fpath)
        df["season_label"] = format_season_label(df["season_start_year"])
        mb = save_compact_parquet(df, fpath)
        summary[fname] = {"rows": int(len(df)), "cols": int(df.shape[1]), "size_mb": mb}

    # Exact-date event table: goat_all_goals_360.parquet
    goat_path = PROCESSED_DIR / "goat_all_goals_360.parquet"
    goat = pd.read_parquet(goat_path)
    goat["season_label"] = format_season_label(goat["season_start_year"])
    goat_dt = pd.to_datetime(goat["match_date"], errors="raise")
    goat["calendar_year"] = goat_dt.dt.year.astype("int16")
    goat_mb = save_compact_parquet(goat, goat_path)
    summary["goat_all_goals_360.parquet"] = {
        "rows": int(len(goat)),
        "cols": int(goat.shape[1]),
        "size_mb": goat_mb,
        "calendar_year_min": int(goat["calendar_year"].min()),
        "calendar_year_max": int(goat["calendar_year"].max()),
    }
    return summary


def run_step1_enrichment() -> dict[str, Any]:
    """Execute full Phase 14 Step 1 pipeline."""
    t0 = time.perf_counter()
    ps_raw = pd.read_parquet(
        PROCESSED_DIR / "player_seasons_360.parquet",
        columns=["player_id", "season_start_year", "team_name"],
    )
    dim_players, dp_stats = enrich_dim_players_birth_date(ps_raw)
    ps, _, player_stats = enrich_player_seasons_and_leaderboards(dim_players)
    _, club_stats = build_enriched_club_seasons_360(ps)
    other_stats = standardize_other_temporal_tables()

    proc_mb = sum(p.stat().st_size for p in PROCESSED_DIR.glob("*.parquet")) / (1024 * 1024)
    models_mb = sum(p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file()) / (1024 * 1024)

    result = {
        "step": "Phase 14 Step 1 — Temporal Granularity, Exact Seasonal Age & Club Seasons 360",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "dim_players": dp_stats,
        "players": player_stats,
        "club_seasons_360": club_stats,
        "other_temporal_tables": other_stats,
        "storage_snapshot_mb": {
            "processed_mb": round(proc_mb, 2),
            "models_mb": round(models_mb, 2),
            "combined_mb": round(proc_mb + models_mb, 2),
        },
    }
    out_path = INTERIM_DIR / "phase14_step1_metrics.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_step1_enrichment()
    st = res["storage_snapshot_mb"]
    print(
        f"Phase 14 Step 1 complete in {res['elapsed_seconds']}s | "
        f"Combined storage: {st['combined_mb']} MB "
        f"(processed={st['processed_mb']} + models={st['models_mb']})"
    )
    print(
        f"dim_players birth_date={res['dim_players']['birth_date_coverage_pct']}% | "
        f"homonyms detected={res['dim_players']['homonym_collisions_detected']} "
        f"(repaired={res['dim_players']['homonym_collisions_repaired']}, "
        f"nullified={res['dim_players']['homonym_collisions_nullified']})"
    )
    print(
        f"club_seasons_360: {res['club_seasons_360']['rows']} rows, "
        f"xG rows={res['club_seasons_360']['xg_non_null_rows']} "
        f"(2014-2016 backfilled={res['club_seasons_360']['xg_2014_2016_backfilled_rows']}, "
        f"pre-2014 non-null={res['club_seasons_360']['xg_pre_2014_non_null_rows']})"
    )
