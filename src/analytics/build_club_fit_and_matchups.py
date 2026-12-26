"""Phase 28 Step 2: Player <-> Club Compatibility Engine (Club Fit in 5/10/15y/Historical Windows)
& Per-Club Tactical Style Vulnerability Matrix (club_style_vulnerability_360.parquet).

Generates:
  - data/processed/player_club_fit_matrix.parquet (4 windows: 5 años, 10 años, 15 años, Histórico)
  - data/processed/club_style_vulnerability_360.parquet (per-club record vs 4 tactical styles)
  - data/interim/phase28_step2_clubfit_audit.json

Honesty & Portability Rules:
  - Tags every club-window explicitly with `style_data_basis` in {"optical_xg_ppda", "historical_gf_ga_proxy"}.
  - Uses exponential decay (half-life = 2.0 seasons) prioritizing the last 2 seasons (current manager style).
  - Enriches pre-2014 club proxy profiles with European Soccer Database (2008-2016) `Team_Attributes` (read-only).
  - Zero hardcoded OS paths; float32 + category + ZSTD-9.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analytics.build_league_compatibility import _blend_axes, _pct_scale_0_100, build_player_tactical_vectors
from src.analytics.build_tactical_matchup_matrix import TACTICAL_STYLES
from src.analytics.optimize_parquet_budget import save_optimized_parquet
from src.ingestion.build_lakehouse_v3 import norm_nfkd
from src.ingestion.paths import resolve_matches_canonical_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "base_informativa"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"

WINDOWS: dict[str, tuple[int, int]] = {
    "5 años": (2021, 2025),
    "10 años": (2016, 2025),
    "15 años": (2011, 2025),
    "Histórico": (1993, 2025),
}

FEATURED_PLAYER_NEEDLES: tuple[str, ...] = (
    "Cristiano Ronaldo", "Lionel Messi", "Kylian Mbappe", "Erling Haaland",
    "Lamine Yamal", "Jude Bellingham", "Pedri", "Florian Wirtz",
    "Cole Palmer", "Bukayo Saka", "Mohamed Salah", "Harry Kane",
    "Vinícius", "Rodri", "ter Stegen", "Virgil van Dijk", "Robert Lewandowski", "Neymar",
)


def _load_esd_team_attributes() -> pd.DataFrame:
    """Load historical Team_Attributes (2008-2016) from European Soccer Database SQLite (strictly read-only)."""
    esd_dir = BASE_DIR / "European Soccer Database 2008-2016"
    sql_files = list(esd_dir.glob("*.sqlite")) if esd_dir.exists() else []
    if not sql_files:
        return pd.DataFrame(columns=["norm_team", "season_start_year", "esd_speed", "esd_passing", "esd_chance", "esd_pressure", "esd_aggression"])

    con = sqlite3.connect(f"file:{sql_files[0]}?mode=ro", uri=True)
    try:
        q = """
        SELECT t.team_long_name, a.date,
               a.buildUpPlaySpeed, a.buildUpPlayPassing,
               a.chanceCreationPassing, a.defencePressure, a.defenceAggression
        FROM Team_Attributes a
        JOIN Team t ON a.team_api_id = t.team_api_id
        """
        df = pd.read_sql_query(q, con)
    finally:
        con.close()

    df["dt"] = pd.to_datetime(df["date"], errors="coerce")
    df["season_start_year"] = np.where(df["dt"].dt.month >= 7, df["dt"].dt.year, df["dt"].dt.year - 1).astype("int16")
    df["norm_team"] = df["team_long_name"].map(norm_nfkd)
    agg = (
        df.groupby(["norm_team", "season_start_year"], as_index=False)
        .agg(
            esd_speed=("buildUpPlaySpeed", "mean"),
            esd_passing=("buildUpPlayPassing", "mean"),
            esd_chance=("chanceCreationPassing", "mean"),
            esd_pressure=("defencePressure", "mean"),
            esd_aggression=("defenceAggression", "mean"),
        )
    )
    return agg


def _build_club_window_profiles(
    cs: pd.DataFrame,
    dep: pd.DataFrame,
    elo_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compute exponentially-weighted 4D tactical profiles per club across all 4 windows."""
    esd = _load_esd_team_attributes()
    df = cs[cs["season_start_year"] <= 2025].copy()
    df["norm_team"] = df["team_name"].map(norm_nfkd)
    df = df.merge(esd, on=["norm_team", "season_start_year"], how="left")

    mp = df["matches_played"].clip(lower=1).astype("float64")
    df["gf_pg"] = df["gf"].astype("float64") / mp
    df["ga_pg"] = df["ga"].astype("float64") / mp
    df["gd_pg"] = df["gf_pg"] - df["ga_pg"]
    df["tot_g_pg"] = df["gf_pg"] + df["ga_pg"]
    df["has_optical"] = df["xg_for"].notna() & df["ppda_avg"].notna()

    opt_ref = df[df["has_optical"]].copy()
    opt_ref["xg_for_pg"] = opt_ref["xg_for"].astype("float64") / opt_ref["matches_played"].clip(lower=1).astype("float64")
    opt_ref["xg_ag_pg"] = opt_ref["xg_against"].astype("float64") / opt_ref["matches_played"].clip(lower=1).astype("float64")
    opt_ref["xg_tot_pg"] = opt_ref["xg_for_pg"] + opt_ref["xg_ag_pg"]
    df["xg_for_pg"] = df["xg_for"].astype("float64") / mp
    df["xg_ag_pg"] = df["xg_against"].astype("float64") / mp
    df["xg_tot_pg"] = df["xg_for_pg"] + df["xg_ag_pg"]

    # Optical 4D axes (2014-2025 Top-5 EU)
    df["opt_physical"] = _blend_axes(
        [
            (_pct_scale_0_100(df["ppda_avg"], opt_ref["ppda_avg"]), 0.45),
            (_pct_scale_0_100(df["deep_avg"], opt_ref["deep_avg"], invert=True), 0.30),
            (_pct_scale_0_100(df["xg_ag_pg"], opt_ref["xg_ag_pg"]), 0.25),
        ],
        df.index,
    )
    df["opt_pace"] = _blend_axes(
        [
            (_pct_scale_0_100(df["xg_tot_pg"], opt_ref["xg_tot_pg"]), 0.55),
            (_pct_scale_0_100(df["ppda_avg"], opt_ref["ppda_avg"], invert=True), 0.45),
        ],
        df.index,
    )
    df["opt_tactical"] = _blend_axes(
        [
            (_pct_scale_0_100(df["xg_for_pg"], opt_ref["xg_for_pg"]), 0.45),
            (_pct_scale_0_100(df["xg_ag_pg"], opt_ref["xg_ag_pg"], invert=True), 0.35),
            (_pct_scale_0_100(df["deep_avg"], opt_ref["deep_avg"]), 0.20),
        ],
        df.index,
    )
    df["opt_technical"] = _blend_axes(
        [
            (_pct_scale_0_100(df["ppda_allowed_avg"], opt_ref["ppda_allowed_avg"]), 0.45),
            (_pct_scale_0_100(df["deep_avg"], opt_ref["deep_avg"]), 0.35),
            (_pct_scale_0_100(df["xg_for_pg"], opt_ref["xg_for_pg"]), 0.20),
        ],
        df.index,
    )

    # Historical GF/GA/PPG + ESD Team_Attributes proxy 4D axes (1993-2025)
    df["prx_physical"] = _blend_axes(
        [
            (_pct_scale_0_100(df["esd_aggression"], df["esd_aggression"]), 0.45),
            (_pct_scale_0_100(df["ga_pg"], df["ga_pg"], invert=True), 0.30),
            (_pct_scale_0_100(df["gf_pg"], df["gf_pg"], invert=True), 0.25),
        ],
        df.index,
    )
    df["prx_pace"] = _blend_axes(
        [
            (_pct_scale_0_100(df["tot_g_pg"], df["tot_g_pg"]), 0.60),
            (_pct_scale_0_100(df["esd_speed"], df["esd_speed"]), 0.40),
        ],
        df.index,
    )
    df["prx_tactical"] = _blend_axes(
        [
            (_pct_scale_0_100(df["ppg"], df["ppg"]), 0.45),
            (_pct_scale_0_100(df["ga_pg"], df["ga_pg"], invert=True), 0.30),
            (_pct_scale_0_100(df["esd_pressure"], df["esd_pressure"]), 0.25),
        ],
        df.index,
    )
    df["prx_technical"] = _blend_axes(
        [
            (_pct_scale_0_100(df["gd_pg"], df["gd_pg"]), 0.45),
            (_pct_scale_0_100(df["gf_pg"], df["gf_pg"]), 0.30),
            (_pct_scale_0_100(df["esd_chance"], df["esd_chance"]), 0.25),
        ],
        df.index,
    )

    for ax in ("physical", "pace", "tactical", "technical"):
        df[f"ax_{ax}"] = np.where(df["has_optical"], df[f"opt_{ax}"], df[f"prx_{ax}"])

    # Select active target clubs (~105 clubs: all Top-5 EU 2024/25-2025/26 clubs + top Elo non-Top-5)
    recent_t5 = set(df[(df["season_start_year"] >= 2024) & (df["league_code"].isin(["E0", "SP1", "D1", "I1", "F1"]))]["team_id"].unique())
    elo_top = (
        elo_df[elo_df["last_season_start_year"] >= 2024]
        .sort_values("elo_current", ascending=False)
        .head(120)["team_id"]
        .tolist()
    )
    target_tids = sorted(recent_t5 | set(elo_top[:30]))
    elo_map = elo_df.set_index("team_id")["elo_current"].to_dict()
    dep_latest = (
        dep.sort_values("season_start_year")
        .drop_duplicates("team_id", keep="last")
        .set_index("team_id")[["top1_ga_share", "gini_ga", "dependency_label"]]
        .to_dict("index")
    )

    # Compute exponentially-weighted profiles per (club, window)
    # Half-life = 2.0 seasons => last 2 seasons carry highest weight (current DT identity)
    decay_lambda = np.log(2.0) / 2.0
    sub_all = df[df["team_id"].isin(target_tids)].copy()

    prof_rows: list[dict[str, Any]] = []
    for win_name, (y0, y1) in WINDOWS.items():
        wdf = sub_all[sub_all["season_start_year"].between(y0, y1)].copy()
        for tid, grp in wdf.groupby("team_id", sort=False):
            grp = grp.sort_values("season_start_year")
            max_y = int(grp["season_start_year"].max())
            age_yrs = max_y - grp["season_start_year"].to_numpy(dtype="float64")
            wts = np.exp(-decay_lambda * age_yrs)
            wts = wts / np.maximum(wts.sum(), 1e-9)

            opt_weight_share = float(np.sum(wts * grp["has_optical"].to_numpy(dtype="float64")))
            # Honest style_data_basis tag: 5y/10y optical Top-5 -> optical_xg_ppda; 15y/Histórico or non-Top-5 -> historical_gf_ga_proxy
            is_strict_optical = (y0 >= 2014) and (opt_weight_share >= 0.50) and (int(grp["has_optical"].sum()) >= 2)
            basis = "optical_xg_ppda" if is_strict_optical else "historical_gf_ga_proxy"

            phys = float(np.sum(wts * grp["ax_physical"].to_numpy(dtype="float64")))
            pace = float(np.sum(wts * grp["ax_pace"].to_numpy(dtype="float64")))
            tact = float(np.sum(wts * grp["ax_tactical"].to_numpy(dtype="float64")))
            tech = float(np.sum(wts * grp["ax_technical"].to_numpy(dtype="float64")))

            tac_sub = grp[grp["cluster_label"].isin(TACTICAL_STYLES)]
            cur_style = str(tac_sub["cluster_label"].iloc[-1]) if len(tac_sub) > 0 else "Perfil Histórico (GF/GA)"
            dmeta = dep_latest.get(str(tid), {})

            prof_rows.append({
                "team_id": str(tid),
                "team_name": str(grp["team_name"].iloc[-1]),
                "league_code": str(grp["league_code"].iloc[-1]),
                "window_label": win_name,
                "seasons_in_window": int(len(grp)),
                "optical_seasons_in_window": int(grp["has_optical"].sum()),
                "style_data_basis": basis,
                "club_current_style": cur_style,
                "club_elo": float(elo_map.get(str(tid), grp["elo_season_peak"].iloc[-1])),
                "club_physical_index": round(phys, 2),
                "club_pace_transition_index": round(pace, 2),
                "club_tactical_box_index": round(tact, 2),
                "club_technical_possession_index": round(tech, 2),
                "club_top1_ga_share": float(dmeta.get("top1_ga_share", 22.0)),
                "club_dependency_label": str(dmeta.get("dependency_label", "Bloque Equilibrado")),
            })
    return pd.DataFrame(prof_rows)


def build_player_club_fit_matrix() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build player_club_fit_matrix.parquet across 4 temporal windows (5/10/15/Histórico)."""
    ps = pd.read_parquet(PROCESSED_DIR / "player_seasons_360.parquet")
    shot_dna = pd.read_parquet(PROCESSED_DIR / "player_shot_dna.parquet")
    dim = pd.read_parquet(PROCESSED_DIR / "dim_players.parquet")
    cs = pd.read_parquet(PROCESSED_DIR / "club_seasons_360.parquet")
    dep = pd.read_parquet(PROCESSED_DIR / "club_star_dependency_360.parquet")
    elo = pd.read_parquet(PROCESSED_DIR / "team_elo_current.parquet")

    pvec = build_player_tactical_vectors(ps, shot_dna, dim)
    club_profs = _build_club_window_profiles(cs, dep, elo)

    # Latest active player vector (2023-2025, >=600 min) + forced featured stars
    active_p = (
        pvec[(pvec["season_start_year"] >= 2023) & (pvec["minutes"] >= 600)]
        .sort_values(["player_id", "season_start_year", "minutes"], ascending=[True, False, False])
        .drop_duplicates("player_id", keep="first")
    )
    # Include latest career vector for featured legends even if last Top-5 season was earlier (e.g. CR7, Messi, Neymar)
    feat_mask = pvec["player"].astype(str).apply(lambda s: any(n.lower() in s.lower() for n in FEATURED_PLAYER_NEEDLES))
    feat_p = (
        pvec[feat_mask]
        .sort_values(["player_id", "season_start_year", "minutes"], ascending=[True, False, False])
        .drop_duplicates("player_id", keep="first")
    )
    top_active = active_p.sort_values(["opta_adjusted_zscore", "weighted_score"], ascending=[False, False]).head(300)
    players_sel = pd.concat([feat_p, top_active], ignore_index=True).drop_duplicates("player_id", keep="first").reset_index(drop=True)

    # Vectorized Cartesian product: players_sel x club_profs
    p_cols = [
        "player_id", "player", "primary_position", "team_id", "team_name", "league_code",
        "opta_adjusted_zscore", "weighted_score",
        "player_physical_affinity", "player_pace_transition_affinity",
        "player_tactical_box_affinity", "player_technical_creativity_affinity",
    ]
    P = players_sel[p_cols].rename(
        columns={"team_id": "current_team_id", "team_name": "current_team_name", "league_code": "origin_league"}
    )
    P["_k"] = 1
    C = club_profs.copy()
    C["_k"] = 1
    mat = P.merge(C, on="_k").drop(columns=["_k"])

    # Cosine similarity + L1 tactical alignment in 4D
    pv = mat[[
        "player_physical_affinity", "player_pace_transition_affinity",
        "player_tactical_box_affinity", "player_technical_creativity_affinity",
    ]].to_numpy(dtype="float64")
    cv = mat[[
        "club_physical_index", "club_pace_transition_index",
        "club_tactical_box_index", "club_technical_possession_index",
    ]].to_numpy(dtype="float64")

    dot = np.sum(pv * cv, axis=1)
    norm_p = np.linalg.norm(pv, axis=1).clip(min=1e-6)
    norm_c = np.linalg.norm(cv, axis=1).clip(min=1e-6)
    cos_sim = np.clip(dot / (norm_p * norm_c), 0.0, 1.0) * 100.0
    l1_sim = np.clip(100.0 - np.mean(np.abs(pv - cv), axis=1), 0.0, 100.0)
    tactical_sim = 0.55 * cos_sim + 0.45 * l1_sim

    # Level / Elo compatibility: elite clubs (>1750 Elo) require high opta_z; mid clubs welcome solid players
    p_z = mat["opta_adjusted_zscore"].fillna(0.0).to_numpy(dtype="float64")
    c_elo = mat["club_elo"].fillna(1600.0).to_numpy(dtype="float64")
    expected_z_for_club = np.clip((c_elo - 1550.0) / 220.0, -0.5, 2.2)
    level_gap = p_z - expected_z_for_club  # positive = player exceeds club threshold
    level_score = np.clip(72.0 + 18.0 * level_gap, 15.0, 100.0)

    # Squad dependency synergy bonus: creators/elite stars thrive in star-led or balanced squads; penalty for mismatch
    dep_share = mat["club_top1_ga_share"].fillna(22.0).to_numpy(dtype="float64")
    pos_arr = mat["primary_position"].astype(str).to_numpy()
    is_star = p_z >= 1.5
    dep_synergy = np.where(
        (pos_arr == "MF") & (dep_share >= 28.0),
        4.0,  # creators amplify star-led squads
        np.where(
            (~is_star) & (dep_share <= 20.0),
            3.5,  # collective squads elevate balanced starters
            np.where(is_star & (dep_share >= 22.0), 2.5, 0.0),
        ),
    )

    club_fit = np.clip(0.58 * tactical_sim + 0.36 * level_score + dep_synergy, 0.0, 100.0)

    mat["tactical_similarity"] = np.round(tactical_sim, 1).astype("float32")
    mat["level_fit_score"] = np.round(level_score, 1).astype("float32")
    mat["club_fit_score"] = np.round(club_fit, 1).astype("float32")
    mat["adaptation_risk_label"] = np.select(
        [mat["club_fit_score"] >= 75.0, mat["club_fit_score"] >= 58.0],
        ["Encaje Óptimo", "Adaptación Moderada"],
        default="Alto Riesgo Táctico/Nivel",
    )

    keep = [
        "player_id", "player", "primary_position", "current_team_name", "origin_league",
        "team_id", "team_name", "league_code", "window_label", "style_data_basis",
        "seasons_in_window", "club_current_style", "club_dependency_label", "club_elo",
        "tactical_similarity", "level_fit_score", "club_fit_score", "adaptation_risk_label",
    ]
    out = mat[keep].sort_values(["player_id", "window_label", "club_fit_score"], ascending=[True, True, False]).reset_index(drop=True)
    out["club_elo"] = out["club_elo"].round(0).astype("float32")
    out["seasons_in_window"] = out["seasons_in_window"].astype("int16")

    out_path = PROCESSED_DIR / "player_club_fit_matrix.parquet"
    size_mb, _ = save_optimized_parquet(out, out_path, quantize_floats=False)

    stats = {
        "artifact": "player_club_fit_matrix.parquet",
        "rows": int(len(out)),
        "unique_players": int(out["player_id"].nunique()),
        "unique_target_clubs": int(out["team_id"].nunique()),
        "windows": out["window_label"].value_counts().to_dict(),
        "style_data_basis_by_window": pd.crosstab(out["window_label"], out["style_data_basis"]).to_dict(),
        "size_mb": size_mb,
    }
    return out, stats


def build_club_style_vulnerability() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build club_style_vulnerability_360.parquet: per-club historical performance vs each of the 4 tactical styles."""
    mc = pd.read_parquet(
        resolve_matches_canonical_path(),
        columns=[
            "match_id", "league_code", "season_start_year",
            "home_team_id", "away_team_id", "home_team_name", "away_team_name",
            "home_goals", "away_goals", "ftr", "home_xg", "away_xg",
            "elo_prob_H", "elo_prob_D", "elo_prob_A",
        ],
    )
    cs = pd.read_parquet(
        PROCESSED_DIR / "club_seasons_360.parquet",
        columns=["team_id", "team_name", "league_code", "season_start_year", "cluster_id", "cluster_label"],
    )
    cs_valid = cs[
        (cs["season_start_year"] <= 2025)
        & cs["cluster_id"].notna()
        & cs["cluster_label"].astype(str).isin(TACTICAL_STYLES)
    ].drop_duplicates(subset=["team_id", "season_start_year"])

    latest_style = (
        cs_valid.sort_values("season_start_year")
        .drop_duplicates("team_id", keep="last")
        .set_index("team_id")["cluster_label"]
        .to_dict()
    )
    style_map = cs_valid[["team_id", "season_start_year", "cluster_label"]]

    mc_h = mc[mc["season_start_year"].between(2014, 2025)].copy()
    mc_h = mc_h.merge(
        style_map.rename(columns={"team_id": "home_team_id", "cluster_label": "home_style"}),
        on=["home_team_id", "season_start_year"],
        how="inner",
    ).merge(
        style_map.rename(columns={"team_id": "away_team_id", "cluster_label": "away_style"}),
        on=["away_team_id", "season_start_year"],
        how="inner",
    )

    # Unpivot into club perspective (both Home and Away matches against opponent_style)
    h_side = pd.DataFrame({
        "team_id": mc_h["home_team_id"],
        "team_name": mc_h["home_team_name"],
        "league_code": mc_h["league_code"],
        "opponent_style": mc_h["away_style"],
        "win": (mc_h["ftr"] == "H").astype("float64"),
        "draw": (mc_h["ftr"] == "D").astype("float64"),
        "loss": (mc_h["ftr"] == "A").astype("float64"),
        "gf": mc_h["home_goals"].astype("float64"),
        "ga": mc_h["away_goals"].astype("float64"),
        "xg_diff": mc_h["home_xg"].astype("float64") - mc_h["away_xg"].astype("float64"),
        "elo_exp_win": mc_h["elo_prob_H"].astype("float64"),
    })
    a_side = pd.DataFrame({
        "team_id": mc_h["away_team_id"],
        "team_name": mc_h["away_team_name"],
        "league_code": mc_h["league_code"],
        "opponent_style": mc_h["home_style"],
        "win": (mc_h["ftr"] == "A").astype("float64"),
        "draw": (mc_h["ftr"] == "D").astype("float64"),
        "loss": (mc_h["ftr"] == "H").astype("float64"),
        "gf": mc_h["away_goals"].astype("float64"),
        "ga": mc_h["home_goals"].astype("float64"),
        "xg_diff": mc_h["away_xg"].astype("float64") - mc_h["home_xg"].astype("float64"),
        "elo_exp_win": mc_h["elo_prob_A"].astype("float64"),
    })
    unpiv = pd.concat([h_side, a_side], ignore_index=True)
    unpiv["pts"] = 3.0 * unpiv["win"] + 1.0 * unpiv["draw"]

    agg = (
        unpiv.groupby(["team_id", "opponent_style"], as_index=False)
        .agg(
            team_name=("team_name", "last"),
            league_code=("league_code", "last"),
            n_matches=("win", "count"),
            wins=("win", "sum"),
            draws=("draw", "sum"),
            losses=("loss", "sum"),
            win_rate=("win", "mean"),
            draw_rate=("draw", "mean"),
            loss_rate=("loss", "mean"),
            ppg=("pts", "mean"),
            avg_gf=("gf", "mean"),
            avg_ga=("ga", "mean"),
            avg_xg_diff=("xg_diff", "mean"),
            elo_expected_win_rate=("elo_exp_win", "mean"),
        )
    )
    agg = agg[agg["n_matches"] >= 3].copy()
    agg["elo_adjusted_edge"] = (agg["win_rate"] - agg["elo_expected_win_rate"]) * 100.0
    agg["club_current_style"] = agg["team_id"].map(latest_style).fillna("Sin estilo")
    agg["verdict_label"] = np.select(
        [agg["elo_adjusted_edge"] >= 3.0, agg["elo_adjusted_edge"] <= -3.0],
        ["Estilo Dominado (+)", "Estilo Kriptonita (-)"],
        default="Cruce Equilibrado",
    )

    for c in ("wins", "draws", "losses", "n_matches"):
        agg[c] = agg[c].astype("int16")
    for c in ("win_rate", "draw_rate", "loss_rate", "ppg", "avg_gf", "avg_ga", "avg_xg_diff", "elo_expected_win_rate", "elo_adjusted_edge"):
        agg[c] = agg[c].round(3).astype("float32")

    agg = agg.sort_values(["team_name", "elo_adjusted_edge"], ascending=[True, False]).reset_index(drop=True)
    out_path = PROCESSED_DIR / "club_style_vulnerability_360.parquet"
    size_mb, _ = save_optimized_parquet(agg, out_path, quantize_floats=False)

    # Sample flagship clubs
    sample_clubs = {}
    for kw in ("Real Madrid", "Barcelona", "Liverpool", "Manchester City", "Inter", "Bayern Munich"):
        sub = agg[agg["team_name"].astype(str).str.contains(kw, case=False, na=False)]
        if not sub.empty:
            best = sub.sort_values("elo_adjusted_edge", ascending=False).iloc[0]
            worst = sub.sort_values("elo_adjusted_edge", ascending=True).iloc[0]
            sample_clubs[kw] = {
                "best_style": f"{best['opponent_style']} (edge={float(best['elo_adjusted_edge']):+.1f}pp, PPG={float(best['ppg']):.2f}, n={int(best['n_matches'])})",
                "kryptonite_style": f"{worst['opponent_style']} (edge={float(worst['elo_adjusted_edge']):+.1f}pp, PPG={float(worst['ppg']):.2f}, n={int(worst['n_matches'])})",
            }

    stats = {
        "artifact": "club_style_vulnerability_360.parquet",
        "rows": int(len(agg)),
        "unique_clubs": int(agg["team_id"].nunique()),
        "size_mb": size_mb,
        "flagship_clubs": sample_clubs,
    }
    return agg, stats


def main() -> None:
    t0 = time.perf_counter()
    _, cf_stats = build_player_club_fit_matrix()
    _, vul_stats = build_club_style_vulnerability()
    summary = {
        "phase": 28,
        "step": "club_fit_and_style_vulnerability",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "player_club_fit_matrix": cf_stats,
        "club_style_vulnerability": vul_stats,
    }
    (INTERIM_DIR / "phase28_step2_clubfit_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Phase 28 Step 2] Complete in {summary['elapsed_sec']}s")
    print(f"  player_club_fit_matrix: {cf_stats['rows']:,} rows ({cf_stats['size_mb']:.3f} MB) | players={cf_stats['unique_players']}, clubs={cf_stats['unique_target_clubs']}")
    print(f"  style_data_basis_by_window: {cf_stats['style_data_basis_by_window']}")
    print(f"  club_style_vulnerability: {vul_stats['rows']:,} rows ({vul_stats['size_mb']:.3f} MB) | clubs={vul_stats['unique_clubs']}")
    for k, v in vul_stats["flagship_clubs"].items():
        print(f"    {k:16s}: BEST={v['best_style']} | WORST={v['kryptonite_style']}")


if __name__ == "__main__":
    main()
