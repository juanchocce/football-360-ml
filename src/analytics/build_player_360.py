"""Phase 6A: Player 360, Weighted Bayesian Scoring, Prime Eras, Transfers & Shot DNA.

Generates 4 compact ZSTD-compressed Parquets in data/processed/:
  1. player_seasons_360.parquet
  2. player_career_360.parquet
  3. player_transfers_impact.parquet
  4. player_shot_dna.parquet

Strictly cloud-portable (zero hardcoded OS paths) and read-only on base_informativa/.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_XGTABLES_DIR = PROJECT_ROOT / "data" / "raw" / "xgtables" / "data"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TOP5_LEAGUES = ("E0", "SP1", "D1", "I1", "F1")
PRIOR_MINUTES = 600.0
MIN_QUALIFIED_MINUTES = 450
MIN_TRANSFER_MINUTES = 270


def save_compact_parquet(df: pd.DataFrame, path: Path) -> float:
    """Quantize float columns to float32 (4 decimals) and save with ZSTD level 9."""
    out = df.copy()
    for col in out.select_dtypes(include=["float64", "float32"]).columns:
        out[col] = out[col].round(4).astype("float32")
    for col in out.select_dtypes(include=["int64"]).columns:
        cmin, cmax = out[col].min(), out[col].max()
        if pd.notna(cmin) and pd.notna(cmax) and -2_147_483_648 <= cmin and cmax <= 2_147_483_647:
            out[col] = out[col].astype("int32")
    out.to_parquet(path, index=False, engine="pyarrow", compression="zstd", compression_level=9)
    return round(path.stat().st_size / (1024 * 1024), 4)


def map_position_group(pos: str) -> str:
    p = str(pos).upper()
    if p == "GK":
        return "GK"
    if p.startswith(("D", "WB")):
        return "DEF"
    if p.startswith(("F", "ST", "CF", "LW", "RW", "SS")):
        return "FWD"
    if p.startswith(("M", "AM", "DM", "CM", "LM", "RM")):
        return "MID"
    return "OTHER"


def compute_league_weights(team_elo: pd.DataFrame) -> dict[str, float]:
    """Compute ESM/Elo-based league difficulty weights in [1.85, 2.00] for Top-5 EU."""
    t5 = team_elo[team_elo["last_league_code"].isin(TOP5_LEAGUES)]
    means = t5.groupby("last_league_code")["elo_current"].mean().to_dict()
    if not means:
        return {lg: 1.95 for lg in TOP5_LEAGUES}
    lo = min(means.values())
    hi = max(means.values())
    span = max(hi - lo, 1e-6)
    weights: dict[str, float] = {}
    for lg in TOP5_LEAGUES:
        val = means.get(lg, lo)
        weights[lg] = round(1.85 + 0.15 * ((val - lo) / span), 4)
    return weights


def load_all_shots() -> pd.DataFrame:
    """Load all 45 Understat shots.csv files from data/raw/xgtables/data/."""
    shot_files = sorted(RAW_XGTABLES_DIR.rglob("shots.csv"))
    usecols = [
        "understat_id",
        "side",
        "player_id",
        "player",
        "result",
        "x",
        "y",
        "understat_xg",
        "situation",
        "shot_type",
    ]
    frames = []
    for fpath in shot_files:
        df = pd.read_csv(fpath, usecols=usecols, encoding="utf-8-sig")
        frames.append(df)
    shots = pd.concat(frames, ignore_index=True)
    shots["understat_id"] = pd.to_numeric(shots["understat_id"], errors="coerce").astype("Int64")
    shots["player_id"] = pd.to_numeric(shots["player_id"], errors="coerce").astype("Int64")
    shots["x"] = pd.to_numeric(shots["x"], errors="coerce").astype("float32")
    shots["y"] = pd.to_numeric(shots["y"], errors="coerce").astype("float32")
    shots["understat_xg"] = pd.to_numeric(shots["understat_xg"], errors="coerce").fillna(0.0).astype("float32")
    shots["side"] = shots["side"].astype(str).str.strip().str.lower()
    return shots


def classify_personal_era(df: pd.DataFrame) -> pd.DataFrame:
    """Assign personal_zscore and personal_era for qualified seasons (minutes >= 450)."""
    out = df.copy()
    out["personal_zscore"] = np.nan
    out["personal_era"] = "Muestra Insuficiente"

    qual_mask = out["minutes"] >= MIN_QUALIFIED_MINUTES
    qual = out.loc[qual_mask, ["player_id", "weighted_score"]].copy()

    stats = qual.groupby("player_id")["weighted_score"].agg(["count", "mean", "std", "max"]).reset_index()
    qual = qual.merge(stats, on="player_id", how="left")

    z = np.where(
        (qual["count"] >= 3) & (qual["std"].fillna(0.0) > 1e-6),
        (qual["weighted_score"] - qual["mean"]) / qual["std"].replace(0.0, np.nan),
        np.nan,
    )
    rel = qual["weighted_score"] / qual["max"].clip(lower=1e-6)

    eras = []
    for cnt, z_val, r_val in zip(qual["count"].to_numpy(), z, rel.to_numpy()):
        if cnt >= 3 and np.isfinite(z_val):
            if z_val >= 1.0:
                eras.append("Prime Personal")
            elif z_val >= 0.25:
                eras.append("Nivel Alto")
            elif z_val >= -0.5:
                eras.append("Regular")
            else:
                eras.append("Temporada Baja")
        else:
            if r_val >= 0.95:
                eras.append("Prime Personal")
            elif r_val >= 0.85:
                eras.append("Nivel Alto")
            elif r_val >= 0.70:
                eras.append("Regular")
            else:
                eras.append("Temporada Baja")

    out.loc[qual_mask, "personal_zscore"] = z
    out.loc[qual_mask, "personal_era"] = eras
    return out


BAND_V7_MAP: dict[str, str] = {
    "Galactico": "Galáctico",
    "Estrella": "Estrella",
    "Titular Top": "Titular Top",
    "Regular": "Nivel Medio",
    "Bajo": "Nivel Bajo",
    "Muestra Insuficiente": "Muestra Insuficiente",
}

_POS_GROUP_TO_4: dict[str, str] = {
    "GK": "GK",
    "DEF": "DF",
    "DF": "DF",
    "MID": "MF",
    "MF": "MF",
    "FWD": "FW",
    "FW": "FW",
}


def classify_global_tier(
    df: pd.DataFrame,
    score_col: str | None = None,
    pos_col: str | None = None,
) -> pd.DataFrame:
    """Assign strictly positional seasonal percentile rank, global_tier & performance_band_v7.

    NEVER mixes positions when computing P99/P95/P80/P40 tiers: every cutoff is evaluated
    strictly within `(season_start_year, primary_position)`.
    """
    out = df.copy()
    out["global_pct"] = np.nan
    out["global_tier"] = "Muestra Insuficiente"

    # Resolve positional grouping column strictly to 4 positions (GK/DF/MF/FW)
    if pos_col and pos_col in out.columns:
        pos_series = out[pos_col].astype(str)
    elif "primary_position" in out.columns:
        pos_series = out["primary_position"].astype(str)
    elif "position_group" in out.columns:
        pos_series = out["position_group"].astype(str).map(_POS_GROUP_TO_4).fillna("MF")
    else:
        pos_series = pd.Series("MF", index=out.index)

    # Resolve ranking metric and qualification mask
    if score_col and score_col in out.columns:
        scol = score_col
        base_qual = out["is_zscore_qualified"].astype(bool) if "is_zscore_qualified" in out.columns else (out["minutes"] >= MIN_QUALIFIED_MINUTES)
        qual_mask = base_qual & out[scol].notna()
    elif "opta_adjusted_zscore" in out.columns and out["opta_adjusted_zscore"].notna().any():
        scol = "opta_adjusted_zscore"
        base_qual = out["is_zscore_qualified"].astype(bool) if "is_zscore_qualified" in out.columns else (out["minutes"] >= MIN_QUALIFIED_MINUTES)
        qual_mask = base_qual & out[scol].notna()
    else:
        scol = "weighted_score"
        qual_mask = (out["minutes"] >= MIN_QUALIFIED_MINUTES) & out[scol].notna()

    tmp = pd.DataFrame({
        "_ssn": out.loc[qual_mask, "season_start_year"],
        "_pos": pos_series.loc[qual_mask],
        "_val": out.loc[qual_mask, scol].astype("float64"),
    })
    pct = tmp.groupby(["_ssn", "_pos"])["_val"].rank(pct=True) * 100.0
    out.loc[qual_mask, "global_pct"] = pct

    tiers = np.select(
        [pct >= 99.0, pct >= 95.0, pct >= 80.0, pct >= 40.0],
        ["Galactico", "Estrella", "Titular Top", "Regular"],
        default="Bajo",
    )
    out.loc[qual_mask, "global_tier"] = tiers
    out["performance_band_v7"] = out["global_tier"].map(BAND_V7_MAP).fillna("Muestra Insuficiente")
    out["performance_band_v4"] = out["performance_band_v7"]
    return out


def build_player_seasons(
    apps: pd.DataFrame,
    shots: pd.DataFrame,
    team_name_map: dict[str, str],
    league_weights: dict[str, float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build player_seasons_360 and return (player_seasons, enriched_shots)."""
    # Canonical most-recent name per player_id
    latest_names = (
        apps.sort_values(["season_start_year", "understat_id"])
        .drop_duplicates(subset=["player_id"], keep="last")
        .set_index("player_id")["player"]
        .to_dict()
    )

    # Map (understat_id, side) -> (team_id, season_start_year, league_code)
    side_map = (
        apps[["understat_id", "side", "team_id", "season_start_year", "league_code"]]
        .assign(side=lambda d: d["side"].astype(str).str.strip().str.lower())
        .drop_duplicates(subset=["understat_id", "side"])
    )
    enriched_shots = shots.merge(side_map, on=["understat_id", "side"], how="left")

    # Non-penalty goals & npxG per (player_id, season_start_year, team_id)
    np_shots = enriched_shots[
        (enriched_shots["situation"] != "Penalty") & (enriched_shots["result"] != "OwnGoal")
    ].copy()
    np_shots["is_np_goal"] = (np_shots["result"] == "Goal").astype("int32")
    np_agg = (
        np_shots.dropna(subset=["player_id", "season_start_year", "team_id"])
        .groupby(["player_id", "season_start_year", "team_id"], as_index=False)
        .agg(np_goals=("is_np_goal", "sum"), npxg=("understat_xg", "sum"))
    )
    np_agg["player_id"] = np_agg["player_id"].astype("int32")
    np_agg["season_start_year"] = np_agg["season_start_year"].astype("int16")

    # Primary position per (player_id, season_start_year, team_id) preferring non-Sub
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

    grp = (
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
        )
    )
    grp = grp.merge(pos_non_sub, on=["player_id", "season_start_year", "team_id"], how="left")
    grp = grp.merge(pos_all, on=["player_id", "season_start_year", "team_id"], how="left")
    grp["position"] = grp["primary_pos_nonsub"].fillna(grp["primary_pos_all"]).fillna("Sub")
    grp = grp.drop(columns=["primary_pos_nonsub", "primary_pos_all"])
    grp["position_group"] = grp["position"].map(map_position_group)

    grp = grp.merge(np_agg, on=["player_id", "season_start_year", "team_id"], how="left")
    grp["np_goals"] = grp["np_goals"].fillna(0).astype("int32").clip(upper=grp["goals"])
    grp["npxg"] = grp["npxg"].fillna(0.0).clip(lower=0.0, upper=grp["xg"].clip(lower=0.0) + 1e-4)

    grp["player"] = grp["player_id"].map(latest_names)
    grp["team_name"] = grp["team_id"].map(team_name_map).fillna(grp["team_id"])
    grp["finishing_overperf"] = grp["goals"] - grp["xg"]

    # Per-90 metrics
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

    grp["league_weight"] = grp["league_code"].map(league_weights).fillna(1.90)

    # Football 360 Player Score (weighted & Bayesian smoothed)
    buildup_extra = np.maximum(0.0, grp["xg_chain_90"] - grp["npxg_90"] - grp["xa_90"])
    grp["raw_score_90"] = (
        4.0 * grp["npg_90"]
        + 2.5 * grp["assists_90"]
        + 2.0 * (grp["npxg_90"] + grp["xa_90"])
        + 0.8 * buildup_extra
        - 0.5 * grp["cards_90"]
    ) * (grp["league_weight"] / 2.0)

    # League-season minutes-weighted mean score across qualified players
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

    grp = classify_personal_era(grp)
    grp = classify_global_tier(grp)
    grp = grp.sort_values(["season_start_year", "weighted_score"], ascending=[False, False]).reset_index(drop=True)
    return grp, enriched_shots


def build_player_career(seasons: pd.DataFrame) -> pd.DataFrame:
    """Build consolidated player_career_360 with 0-100 radar percentiles."""
    # Primary career position (minutes-weighted mode)
    pos_career = (
        seasons.groupby(["player_id", "position"], as_index=False)["minutes"]
        .sum()
        .sort_values(["player_id", "minutes"], ascending=[True, False])
        .drop_duplicates(subset=["player_id"])
        .rename(columns={"position": "primary_position"})[["player_id", "primary_position"]]
    )

    # Last club & season
    last_info = (
        seasons.sort_values(["season_start_year", "minutes"])
        .drop_duplicates(subset=["player_id"], keep="last")[
            ["player_id", "player", "team_id", "team_name", "league_code", "season_start_year"]
        ]
        .rename(
            columns={
                "team_id": "last_team_id",
                "team_name": "last_team_name",
                "league_code": "last_league_code",
                "season_start_year": "last_season",
            }
        )
    )

    # Peak season (prefer qualified seasons when available)
    seasons_sorted = seasons.assign(
        _is_qual=(seasons["minutes"] >= MIN_QUALIFIED_MINUTES).astype("int8")
    ).sort_values(["player_id", "_is_qual", "weighted_score", "minutes"], ascending=[True, False, False, False])
    peak_info = (
        seasons_sorted.drop_duplicates(subset=["player_id"], keep="first")[
            ["player_id", "weighted_score", "season_start_year", "team_id", "team_name", "league_code"]
        ]
        .rename(
            columns={
                "weighted_score": "peak_score",
                "season_start_year": "peak_season",
                "team_id": "peak_club",
                "team_name": "peak_club_name",
                "league_code": "peak_league_code",
            }
        )
    )

    # Career aggregates
    s_aux = seasons.assign(
        _is_qual=(seasons["minutes"] >= MIN_QUALIFIED_MINUTES).astype("int32"),
        _is_prime=(seasons["personal_era"] == "Prime Personal").astype("int32"),
        _is_gal=(seasons["global_tier"] == "Galactico").astype("int32"),
        _is_est=(seasons["global_tier"] == "Estrella").astype("int32"),
        _score_x_min=seasons["weighted_score"] * seasons["minutes"],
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
            total_assists=("assists", "sum"),
            total_xg=("xg", "sum"),
            total_npxg=("npxg", "sum"),
            total_xa=("xa", "sum"),
            total_xg_chain=("xg_chain", "sum"),
            total_xg_buildup=("xg_buildup", "sum"),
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
    career["position_group"] = career["primary_position"].map(map_position_group)

    # Career per-90 rates for radar percentiles
    mins_c = career["total_minutes"].clip(lower=1).astype("float64")
    c_npg90 = career["total_np_goals"] * 90.0 / mins_c
    c_ast90 = career["total_assists"] * 90.0 / mins_c
    c_npxg90 = career["total_npxg"] * 90.0 / mins_c
    c_xa90 = career["total_xa"] * 90.0 / mins_c
    c_build90 = career["total_xg_buildup"] * 90.0 / mins_c
    c_fin90 = (career["total_goals"] - career["total_xg"]) * 90.0 / career["total_minutes"].clip(lower=450)

    # Compute 0-100 radar percentiles against the reference cohort (total_minutes >= 450)
    ref_mask = career["total_minutes"] >= MIN_QUALIFIED_MINUTES

    def _pct_against_ref(series: pd.Series) -> pd.Series:
        ref_vals = np.sort(series.loc[ref_mask].to_numpy(dtype="float64"))
        if len(ref_vals) == 0:
            return pd.Series(50.0, index=series.index)
        ranks = np.searchsorted(ref_vals, series.to_numpy(dtype="float64"), side="right") / len(ref_vals) * 100.0
        return pd.Series(np.clip(ranks, 0.0, 100.0), index=series.index)

    career["radar_goles"] = _pct_against_ref(c_npg90)
    career["radar_asistencias"] = _pct_against_ref(c_ast90)
    career["radar_peligro_npxg"] = _pct_against_ref(c_npxg90)
    career["radar_creatividad_xa"] = _pct_against_ref(c_xa90)
    career["radar_construccion"] = _pct_against_ref(c_build90)
    career["radar_definicion"] = _pct_against_ref(c_fin90)

    career = career.sort_values(["career_avg_score", "total_minutes"], ascending=[False, False]).reset_index(drop=True)
    return career


def build_transfers_impact(seasons: pd.DataFrame) -> pd.DataFrame:
    """Detect consecutive season club transfers (season_t-1 -> season_t) and measure performance deltas."""
    # Select primary club per (player_id, season_start_year) by max minutes
    primary_season = (
        seasons.sort_values(["player_id", "season_start_year", "minutes"], ascending=[True, True, False])
        .drop_duplicates(subset=["player_id", "season_start_year"], keep="first")
        .sort_values(["player_id", "season_start_year"])
        .reset_index(drop=True)
    )

    prev = primary_season.groupby("player_id").shift(1)
    is_consec = (primary_season["season_start_year"] - prev["season_start_year"]) == 1
    is_diff_club = primary_season["team_id"] != prev["team_id"]
    enough_mins = (primary_season["minutes"] >= MIN_TRANSFER_MINUTES) & (prev["minutes"] >= MIN_TRANSFER_MINUTES)
    mask = is_consec & is_diff_club & enough_mins

    tr = pd.DataFrame(
        {
            "player_id": primary_season.loc[mask, "player_id"].astype("int32").to_numpy(),
            "player": primary_season.loc[mask, "player"].to_numpy(),
            "position": primary_season.loc[mask, "position"].to_numpy(),
            "position_group": primary_season.loc[mask, "position_group"].to_numpy(),
            "from_season": prev.loc[mask, "season_start_year"].astype("int16").to_numpy(),
            "to_season": primary_season.loc[mask, "season_start_year"].astype("int16").to_numpy(),
            "from_team_id": prev.loc[mask, "team_id"].to_numpy(),
            "from_team_name": prev.loc[mask, "team_name"].to_numpy(),
            "to_team_id": primary_season.loc[mask, "team_id"].to_numpy(),
            "to_team_name": primary_season.loc[mask, "team_name"].to_numpy(),
            "from_league": prev.loc[mask, "league_code"].to_numpy(),
            "to_league": primary_season.loc[mask, "league_code"].to_numpy(),
            "score_before": prev.loc[mask, "weighted_score"].to_numpy(),
            "score_after": primary_season.loc[mask, "weighted_score"].to_numpy(),
            "goals90_before": prev.loc[mask, "goals_90"].to_numpy(),
            "goals90_after": primary_season.loc[mask, "goals_90"].to_numpy(),
            "xg90_before": prev.loc[mask, "xg_90"].to_numpy(),
            "xg90_after": primary_season.loc[mask, "xg_90"].to_numpy(),
            "minutes_before": prev.loc[mask, "minutes"].astype("int32").to_numpy(),
            "minutes_after": primary_season.loc[mask, "minutes"].astype("int32").to_numpy(),
        }
    )
    tr["is_league_change"] = tr["from_league"] != tr["to_league"]
    tr["score_delta"] = tr["score_after"] - tr["score_before"]
    tr["goals90_delta"] = tr["goals90_after"] - tr["goals90_before"]
    tr["xg90_delta"] = tr["xg90_after"] - tr["xg90_before"]
    tr["minutes_delta"] = tr["minutes_after"] - tr["minutes_before"]
    tr = tr.sort_values(["score_delta"], ascending=False).reset_index(drop=True)
    return tr


def build_shot_dna(
    enriched_shots: pd.DataFrame,
    player_name_map: dict[int, str],
    team_name_map: dict[str, str],
) -> pd.DataFrame:
    """Aggregate spatial Shot DNA & shot types by player_id and by team_id."""
    s = enriched_shots[enriched_shots["result"] != "OwnGoal"].copy()
    s["is_goal"] = (s["result"] == "Goal").astype("int32")
    s["z_six_yard"] = (s["x"] >= 0.94).astype("int32")
    s["z_pen_area"] = ((s["x"] >= 0.83) & (s["x"] < 0.94)).astype("int32")
    s["z_outside"] = (s["x"] < 0.83).astype("int32")
    s["t_right"] = (s["shot_type"] == "RightFoot").astype("int32")
    s["t_left"] = (s["shot_type"] == "LeftFoot").astype("int32")
    s["t_head"] = (s["shot_type"] == "Head").astype("int32")
    s["t_other"] = (~s["shot_type"].isin(["RightFoot", "LeftFoot", "Head"])).astype("int32")

    def _agg_level(df_in: pd.DataFrame, key_col: str, entity_type: str) -> pd.DataFrame:
        g = (
            df_in.dropna(subset=[key_col])
            .groupby(key_col, as_index=False)
            .agg(
                total_shots=("is_goal", "size"),
                total_goals=("is_goal", "sum"),
                total_understat_xg=("understat_xg", "sum"),
                avg_shot_x=("x", "mean"),
                avg_shot_y=("y", "mean"),
                _six=("z_six_yard", "sum"),
                _pen=("z_pen_area", "sum"),
                _out=("z_outside", "sum"),
                _rf=("t_right", "sum"),
                _lf=("t_left", "sum"),
                _hd=("t_head", "sum"),
                _ot=("t_other", "sum"),
            )
        )
        n = g["total_shots"].clip(lower=1).astype("float64")
        g["entity_type"] = entity_type
        if entity_type == "player":
            g["entity_id"] = g[key_col].astype("int64").astype(str)
            g["entity_name"] = g[key_col].astype("int64").map(player_name_map).fillna(g["entity_id"])
        else:
            g["entity_id"] = g[key_col].astype(str)
            g["entity_name"] = g["entity_id"].map(team_name_map).fillna(g["entity_id"])

        g["pct_six_yard_box"] = g["_six"] / n
        g["pct_penalty_area"] = g["_pen"] / n
        g["pct_outside_box"] = g["_out"] / n
        g["pct_right_foot"] = g["_rf"] / n
        g["pct_left_foot"] = g["_lf"] / n
        g["pct_head"] = g["_hd"] / n
        g["pct_other_body"] = g["_ot"] / n
        g["avg_xg_per_shot"] = g["total_understat_xg"] / n
        g["clinical_efficiency"] = g["total_goals"] - g["total_understat_xg"]

        cols = [
            "entity_type",
            "entity_id",
            "entity_name",
            "total_shots",
            "total_goals",
            "total_understat_xg",
            "avg_xg_per_shot",
            "clinical_efficiency",
            "avg_shot_x",
            "avg_shot_y",
            "pct_six_yard_box",
            "pct_penalty_area",
            "pct_outside_box",
            "pct_right_foot",
            "pct_left_foot",
            "pct_head",
            "pct_other_body",
        ]
        return g[cols]

    p_dna = _agg_level(s, "player_id", "player")
    t_dna = _agg_level(s, "team_id", "team")
    combined = pd.concat([p_dna, t_dna], ignore_index=True)
    return combined.sort_values(["entity_type", "total_shots"], ascending=[True, False]).reset_index(drop=True)


def run_player_360() -> dict[str, Any]:
    """Execute full Phase 6A pipeline and return compact summary dictionary."""
    apps = pd.read_parquet(PROCESSED_DIR / "player_appearances_top5.parquet")
    team_elo = pd.read_parquet(PROCESSED_DIR / "team_elo_current.parquet")
    dim_teams = pd.read_parquet(INTERIM_DIR / "dim_teams.parquet")
    team_name_map = dim_teams.set_index("team_id")["canonical_name"].to_dict()

    league_weights = compute_league_weights(team_elo)
    shots = load_all_shots()

    player_seasons, enriched_shots = build_player_seasons(apps, shots, team_name_map, league_weights)
    player_career = build_player_career(player_seasons)
    transfers = build_transfers_impact(player_seasons)

    player_name_map = player_career.set_index("player_id")["player"].to_dict()
    shot_dna = build_shot_dna(enriched_shots, player_name_map, team_name_map)

    mb_seasons = save_compact_parquet(player_seasons, PROCESSED_DIR / "player_seasons_360.parquet")
    mb_career = save_compact_parquet(player_career, PROCESSED_DIR / "player_career_360.parquet")
    mb_transfers = save_compact_parquet(transfers, PROCESSED_DIR / "player_transfers_impact.parquet")
    mb_shot_dna = save_compact_parquet(shot_dna, PROCESSED_DIR / "player_shot_dna.parquet")

    # Top-10 historical career leaders (minimum 2,500 minutes for robust ranking)
    top10_career = (
        player_career[player_career["total_minutes"] >= 2500]
        .head(10)[
            [
                "player",
                "primary_position",
                "last_team_name",
                "seasons_played",
                "total_minutes",
                "total_goals",
                "total_assists",
                "career_avg_score",
                "peak_score",
                "peak_season",
                "galactico_seasons_count",
            ]
        ]
        .to_dict(orient="records")
    )
    for r in top10_career:
        r["career_avg_score"] = round(float(r["career_avg_score"]), 4)
        r["peak_score"] = round(float(r["peak_score"]), 4)

    # Top-5 transfer improvements & drops (minimum 600 min before & after)
    robust_tr = transfers[(transfers["minutes_before"] >= 600) & (transfers["minutes_after"] >= 600)]
    tr_cols = [
        "player",
        "from_team_name",
        "to_team_name",
        "from_league",
        "to_league",
        "from_season",
        "to_season",
        "is_league_change",
        "score_before",
        "score_after",
        "score_delta",
    ]
    top5_tr_up = robust_tr.head(5)[tr_cols].to_dict(orient="records")
    top5_tr_down = robust_tr.tail(5).sort_values("score_delta", ascending=True)[tr_cols].to_dict(orient="records")
    for grp_list in (top5_tr_up, top5_tr_down):
        for r in grp_list:
            for k in ("score_before", "score_after", "score_delta"):
                r[k] = round(float(r[k]), 4)

    return {
        "league_weights_top5": league_weights,
        "raw_shots_loaded": int(len(shots)),
        "artifacts": {
            "player_seasons_360.parquet": {"rows": int(len(player_seasons)), "cols": int(player_seasons.shape[1]), "size_mb": mb_seasons},
            "player_career_360.parquet": {"rows": int(len(player_career)), "cols": int(player_career.shape[1]), "size_mb": mb_career},
            "player_transfers_impact.parquet": {"rows": int(len(transfers)), "cols": int(transfers.shape[1]), "size_mb": mb_transfers},
            "player_shot_dna.parquet": {
                "rows": int(len(shot_dna)),
                "player_rows": int((shot_dna["entity_type"] == "player").sum()),
                "team_rows": int((shot_dna["entity_type"] == "team").sum()),
                "cols": int(shot_dna.shape[1]),
                "size_mb": mb_shot_dna,
            },
        },
        "global_tier_distribution": player_seasons["global_tier"].value_counts().to_dict(),
        "personal_era_distribution": player_seasons["personal_era"].value_counts().to_dict(),
        "top10_players_career_min2500": top10_career,
        "top5_transfer_upgrades_min600": top5_tr_up,
        "top5_transfer_drops_min600": top5_tr_down,
    }


if __name__ == "__main__":
    summary = run_player_360()
    out_path = INTERIM_DIR / "phase6a_player_metrics.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Phase 6A complete. Summary saved to {out_path}")
