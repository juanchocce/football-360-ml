"""Phase 11 Step 2: Tactical Compatibility Engine Player <-> Target League (League Fit Score).

Builds:
- 4-axis tactical affinity vector [0-100] per player homologous to league_dna_360.parquet:
    1) player_physical_affinity
    2) player_pace_transition_affinity
    3) player_tactical_box_affinity
    4) player_technical_creativity_affinity
- Deterministic league_fit_score [0-100] combining tactical alignment, Opta competitive gap,
  and physical friction shock penalty.
- Empirical validation on real inter-league transfers (player_transfers_impact.parquet,
  is_league_change == True) using strictly pre-transfer (from_season) player profiles,
  Spearman correlation and Mann-Whitney U tests (High Fit >= 75 vs Low Fit < 55).
- Precomputed matrix data/processed/player_league_fit_matrix.parquet (< 1.5 MB) for active
  players (2023-2025, minutes >= 600) across 11 major target leagues.

Strictly cloud-portable (zero hardcoded OS paths).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from src.analytics.build_player_360 import save_compact_parquet


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"

TARGET_LEAGUES: list[str] = ["E0", "SP1", "D1", "I1", "F1", "BRA", "ARG", "USA", "MEX", "P1", "N1"]


def _pct_scale_0_100(series: pd.Series, ref_series: pd.Series | None = None, invert: bool = False) -> pd.Series:
    """Winsorized P2..P98 scaling to [0, 100]."""
    s = pd.to_numeric(series, errors="coerce").astype("float64")
    ref = pd.to_numeric(ref_series if ref_series is not None else series, errors="coerce").dropna()
    if len(ref) == 0:
        return pd.Series(50.0, index=series.index, dtype="float64")
    lo = float(np.percentile(ref, 2))
    hi = float(np.percentile(ref, 98))
    span = max(hi - lo, 1e-6)
    out = ((s - lo) / span).clip(0.0, 1.0) * 100.0
    if invert:
        out = 100.0 - out
    return out


def _blend_axes(parts: list[tuple[pd.Series, float]], index: pd.Index) -> pd.Series:
    num = pd.Series(0.0, index=index, dtype="float64")
    den = pd.Series(0.0, index=index, dtype="float64")
    for s, w in parts:
        valid = s.notna()
        num = num + np.where(valid, s.fillna(0.0) * w, 0.0)
        den = den + np.where(valid, w, 0.0)
    res = np.where(den > 0, num / den, 50.0)
    return pd.Series(np.clip(res, 0.0, 100.0), index=index, dtype="float64")


def build_player_tactical_vectors(
    ps: pd.DataFrame,
    shot_dna: pd.DataFrame,
    dim_players: pd.DataFrame,
) -> pd.DataFrame:
    """Compute 4-axis tactical affinity vector [0-100] for every (player_id, season_start_year)."""
    # Consolidate dual-club seasons to 1 primary row per (player_id, season_start_year)
    ps_sorted = ps.sort_values(["player_id", "season_start_year", "minutes"], ascending=[True, True, False])
    base = ps_sorted.drop_duplicates(subset=["player_id", "season_start_year"], keep="first").copy()

    # Join Shot DNA (player entity) & height_cm from dim_players
    p_dna = shot_dna[shot_dna["entity_type"] == "player"].copy()
    p_dna["player_id"] = pd.to_numeric(p_dna["entity_id"], errors="coerce").astype("Int32")
    p_dna = p_dna.dropna(subset=["player_id"]).drop_duplicates(subset=["player_id"])
    p_dna["clin_eff_norm"] = p_dna["clinical_efficiency"] / np.sqrt(p_dna["total_shots"].clip(lower=10).astype("float64"))

    dp_us = (
        dim_players.dropna(subset=["understat_player_id"])
        .drop_duplicates(subset=["understat_player_id"])[["understat_player_id", "height_cm"]]
        .rename(columns={"understat_player_id": "player_id"})
    )

    df = base.merge(
        p_dna[["player_id", "pct_head", "pct_six_yard_box", "pct_penalty_area", "pct_outside_box", "avg_xg_per_shot", "clin_eff_norm"]],
        on="player_id",
        how="left",
    ).merge(dp_us, on="player_id", how="left")

    mins = df["minutes"].astype("float64").clip(lower=1.0)
    df["mins_per_match"] = df["minutes"].astype("float64") / df["matches_played"].clip(lower=1).astype("float64")
    df["starts_ratio"] = df["starts"].astype("float64") / df["matches_played"].clip(lower=1).astype("float64")
    df["prgp_90"] = np.where(df["progressive_passes"].notna(), df["progressive_passes"] * 90.0 / mins, np.nan)
    df["aerial_tkl_90"] = np.where(
        df["aerials_won"].notna() | df["tackles_won"].notna(),
        (df["aerials_won"].fillna(0.0) + df["tackles_won"].fillna(0.0)) * 90.0 / mins,
        np.nan,
    )
    df["direct_threat_90"] = df["npxg_90"] + df["npg_90"]
    df["box_share"] = df["pct_six_yard_box"].fillna(0.0) + 0.55 * df["pct_penalty_area"].fillna(0.0)
    df.loc[df["pct_six_yard_box"].isna(), "box_share"] = np.nan

    qual_ref = df[df["minutes"] >= 600]

    # Axis 1: player_physical_affinity (duels/aerial/head shots/height/durability/low cards)
    df["player_physical_affinity"] = _blend_axes(
        [
            (_pct_scale_0_100(df["pct_head"], qual_ref["pct_head"]), 0.25),
            (_pct_scale_0_100(df["height_cm"], qual_ref["height_cm"]), 0.20),
            (_pct_scale_0_100(df["mins_per_match"], qual_ref["mins_per_match"]), 0.20),
            (_pct_scale_0_100(df["cards_90"], qual_ref["cards_90"], invert=True), 0.15),
            (_pct_scale_0_100(df["aerial_tkl_90"], qual_ref["aerial_tkl_90"]), 0.20),
        ],
        df.index,
    )

    # Axis 2: player_pace_transition_affinity (direct threat npxg+npg, shots/90, shot quality, starts ratio)
    df["player_pace_transition_affinity"] = _blend_axes(
        [
            (_pct_scale_0_100(df["direct_threat_90"], qual_ref["direct_threat_90"]), 0.40),
            (_pct_scale_0_100(df["shots_90"], qual_ref["shots_90"]), 0.25),
            (_pct_scale_0_100(df["avg_xg_per_shot"], qual_ref["avg_xg_per_shot"]), 0.20),
            (_pct_scale_0_100(df["starts_ratio"], qual_ref["starts_ratio"]), 0.15),
        ],
        df.index,
    )

    # Axis 3: player_tactical_box_affinity (clinical efficiency, six-yard/box presence, clutch goals/90)
    df["player_tactical_box_affinity"] = _blend_axes(
        [
            (_pct_scale_0_100(df["clin_eff_norm"], qual_ref["clin_eff_norm"]), 0.35),
            (_pct_scale_0_100(df["box_share"], qual_ref["box_share"]), 0.35),
            (_pct_scale_0_100(df["clutch_goals_90"], qual_ref["clutch_goals_90"]), 0.30),
        ],
        df.index,
    )

    # Axis 4: player_technical_creativity_affinity (xA/90, key_passes/90, xGChain/90, PrgP/90, outside_box)
    df["player_technical_creativity_affinity"] = _blend_axes(
        [
            (_pct_scale_0_100(df["xa_90"], qual_ref["xa_90"]), 0.28),
            (_pct_scale_0_100(df["key_passes_90"], qual_ref["key_passes_90"]), 0.22),
            (_pct_scale_0_100(df["xg_chain_90"], qual_ref["xg_chain_90"]), 0.25),
            (_pct_scale_0_100(df["prgp_90"], qual_ref["prgp_90"]), 0.15),
            (_pct_scale_0_100(df["pct_outside_box"], qual_ref["pct_outside_box"]), 0.10),
        ],
        df.index,
    )

    # Player overall level percentile [0-100] (used to buffer Opta competitive step-up)
    df["player_level_pct"] = _pct_scale_0_100(df["weighted_score"], qual_ref["weighted_score"])
    return df


def compute_league_reference_profiles(ldna: pd.DataFrame) -> pd.DataFrame:
    """Compute recent 3-season stable tactical DNA profile per league (2023-2025/2026)."""
    recent = ldna[ldna["season_start_year"] >= 2023].copy()
    prof = (
        recent.groupby("league_code", as_index=False)
        .agg(
            league_name=("league_name", "first"),
            opta_rating=("opta_rating", "mean"),
            factor_vs_epl=("factor_vs_epl", "mean"),
            hhi_normalized=("hhi_normalized", "mean"),
            physical_friction_index=("physical_friction_index", "mean"),
            pace_intensity_index=("pace_intensity_index", "mean"),
            tactical_defensive_index=("tactical_defensive_index", "mean"),
            technical_possession_index=("technical_possession_index", "mean"),
        )
    )
    return prof


def compute_fit_score_vectorized(
    p_phys: np.ndarray,
    p_pace: np.ndarray,
    p_tact: np.ndarray,
    p_tech: np.ndarray,
    p_level: np.ndarray,
    orig_opta: np.ndarray,
    orig_phys: np.ndarray,
    dest_opta: np.ndarray,
    dest_phys: np.ndarray,
    dest_pace: np.ndarray,
    dest_tact: np.ndarray,
    dest_tech: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute deterministic League Fit Score [0-100], tactical similarity, Opta gap, & physical shock."""
    # 1. Tactical alignment (0-100): high when player excels on target league's demanding axes
    # Deficit penalty: penalize when target league demands MORE of an axis than the player supplies
    def_phys = np.maximum(0.0, dest_phys - p_phys)
    def_pace = np.maximum(0.0, dest_pace - p_pace)
    def_tact = np.maximum(0.0, dest_tact - p_tact)
    def_tech = np.maximum(0.0, dest_tech - p_tech)

    # Cosine/L1 balance + weighted deficit on target league's profile
    l_sum = np.maximum(dest_phys + dest_pace + dest_tact + dest_tech, 1.0)
    w_phys = dest_phys / l_sum
    w_pace = dest_pace / l_sum
    w_tact = dest_tact / l_sum
    w_tech = dest_tech / l_sum

    weighted_deficit = w_phys * def_phys + w_pace * def_pace + w_tact * def_tact + w_tech * def_tech
    weighted_strength = w_phys * p_phys + w_pace * p_pace + w_tact * p_tact + w_tech * p_tech
    tactical_sim = np.clip(0.55 * (100.0 - 1.35 * weighted_deficit) + 0.45 * weighted_strength, 0.0, 100.0)

    # 2. Opta competitive step-up adjustment
    opta_gap = dest_opta - orig_opta
    # Step up (opta_gap > 0) is harder for lower-tier players, cushioned for elite players (p_level >= 75)
    step_up_pen = np.where(
        opta_gap > 0.0,
        opta_gap * np.clip(1.65 - 0.011 * p_level, 0.40, 1.65),
        opta_gap * 0.65,  # moving down slightly eases adaptation (negative penalty = bonus)
    )

    # 3. Physical friction shock penalty (when jumping to higher-friction league beyond player physical affinity)
    delta_phys = dest_phys - orig_phys
    phys_shock_pen = np.where(
        (delta_phys > 0.0) & (dest_phys > p_phys),
        0.22 * np.minimum(delta_phys, dest_phys - p_phys),
        0.0,
    )

    fit_score = np.clip(tactical_sim - step_up_pen - phys_shock_pen, 0.0, 100.0)
    return fit_score, tactical_sim, opta_gap, delta_phys


def classify_adaptation_risk(scores: np.ndarray) -> np.ndarray:
    return np.select(
        [scores >= 75.0, scores >= 55.0],
        ["Encaje Óptimo", "Adaptación Moderada"],
        default="Alto Riesgo Táctico/Físico",
    )


def build_league_compatibility() -> dict[str, Any]:
    """Build player_league_fit_matrix.parquet and validate empirically on inter-league transfers."""
    t0 = time.perf_counter()
    ps = pd.read_parquet(PROCESSED_DIR / "player_seasons_360.parquet")
    shot_dna = pd.read_parquet(PROCESSED_DIR / "player_shot_dna.parquet")
    dim_players = pd.read_parquet(PROCESSED_DIR / "dim_players.parquet")
    transfers = pd.read_parquet(PROCESSED_DIR / "player_transfers_impact.parquet")
    ldna = pd.read_parquet(PROCESSED_DIR / "league_dna_360.parquet")

    player_vec = build_player_tactical_vectors(ps, shot_dna, dim_players)
    lg_prof = compute_league_reference_profiles(ldna)
    lg_map = lg_prof.set_index("league_code").to_dict(orient="index")

    # -----------------------------------------------------------------------
    # 1. Empirical Validation on Real Inter-League Transfers (is_league_change == True)
    # -----------------------------------------------------------------------
    tr_chg = transfers[transfers["is_league_change"]].copy()
    vec_pre = player_vec[
        [
            "player_id", "season_start_year",
            "player_physical_affinity", "player_pace_transition_affinity",
            "player_tactical_box_affinity", "player_technical_creativity_affinity",
            "player_level_pct",
        ]
    ].rename(columns={"season_start_year": "from_season"})

    tr_eval = tr_chg.merge(vec_pre, on=["player_id", "from_season"], how="inner")

    # Also lookup historical league DNA for exact from_season / to_season where available, fallback recent ref
    ldna_ls = ldna.drop_duplicates(["league_code", "season_start_year"]).set_index(["league_code", "season_start_year"]).to_dict(orient="index")

    def _get_lg_val(lg: str, ssn: int, col: str) -> float:
        rec = ldna_ls.get((lg, int(ssn))) or lg_map.get(lg, {})
        val = rec.get(col, 50.0)
        return float(val) if pd.notna(val) else 50.0

    orig_opta = np.array([_get_lg_val(l, s, "opta_rating") for l, s in zip(tr_eval["from_league"], tr_eval["from_season"])])
    orig_phys = np.array([_get_lg_val(l, s, "physical_friction_index") for l, s in zip(tr_eval["from_league"], tr_eval["from_season"])])
    dest_opta = np.array([_get_lg_val(l, s, "opta_rating") for l, s in zip(tr_eval["to_league"], tr_eval["to_season"])])
    dest_phys = np.array([_get_lg_val(l, s, "physical_friction_index") for l, s in zip(tr_eval["to_league"], tr_eval["to_season"])])
    dest_pace = np.array([_get_lg_val(l, s, "pace_intensity_index") for l, s in zip(tr_eval["to_league"], tr_eval["to_season"])])
    dest_tact = np.array([_get_lg_val(l, s, "tactical_defensive_index") for l, s in zip(tr_eval["to_league"], tr_eval["to_season"])])
    dest_tech = np.array([_get_lg_val(l, s, "technical_possession_index") for l, s in zip(tr_eval["to_league"], tr_eval["to_season"])])

    fit_tr, sim_tr, ogap_tr, dphys_tr = compute_fit_score_vectorized(
        tr_eval["player_physical_affinity"].to_numpy(dtype="float64"),
        tr_eval["player_pace_transition_affinity"].to_numpy(dtype="float64"),
        tr_eval["player_tactical_box_affinity"].to_numpy(dtype="float64"),
        tr_eval["player_technical_creativity_affinity"].to_numpy(dtype="float64"),
        tr_eval["player_level_pct"].to_numpy(dtype="float64"),
        orig_opta, orig_phys,
        dest_opta, dest_phys, dest_pace, dest_tact, dest_tech,
    )
    tr_eval["league_fit_score"] = fit_tr
    tr_eval["tactical_similarity"] = sim_tr
    tr_eval["adaptation_risk_label"] = classify_adaptation_risk(fit_tr)

    # Statistical validation metrics (raw + Galton regression-to-mean controlled residual)
    rho_score = spearmanr(tr_eval["league_fit_score"], tr_eval["score_delta"])
    rho_after = spearmanr(tr_eval["league_fit_score"], tr_eval["score_after"])
    rho_mins = spearmanr(tr_eval["league_fit_score"], tr_eval["minutes_delta"])

    slope_rtm, int_rtm = np.polyfit(tr_eval["score_before"].to_numpy(dtype="float64"), tr_eval["score_after"].to_numpy(dtype="float64"), 1)
    tr_eval["score_after_residual"] = tr_eval["score_after"] - (slope_rtm * tr_eval["score_before"] + int_rtm)
    rho_resid = spearmanr(tr_eval["league_fit_score"], tr_eval["score_after_residual"])

    high_grp = tr_eval[tr_eval["league_fit_score"] >= 75.0]
    low_grp = tr_eval[tr_eval["league_fit_score"] < 55.0]

    mw_score = mannwhitneyu(high_grp["score_delta"], low_grp["score_delta"], alternative="two-sided") if (len(high_grp) >= 5 and len(low_grp) >= 5) else None
    mw_after = mannwhitneyu(high_grp["score_after"], low_grp["score_after"], alternative="two-sided") if (len(high_grp) >= 5 and len(low_grp) >= 5) else None
    mw_resid = mannwhitneyu(high_grp["score_after_residual"], low_grp["score_after_residual"], alternative="two-sided") if (len(high_grp) >= 5 and len(low_grp) >= 5) else None
    mw_mins = mannwhitneyu(high_grp["minutes_delta"], low_grp["minutes_delta"], alternative="two-sided") if (len(high_grp) >= 5 and len(low_grp) >= 5) else None

    # Emblematic real transfer audit
    emblematic_queries = [
        "Erling Haaland", "João Félix", "Mateo Retegui", "Gareth Bale",
        "Paco Alcácer", "Harry Kane", "Jude Bellingham", "Timo Werner",
        "Kai Havertz", "Romelu Lukaku", "Ousmane Dembélé", "Cristiano Ronaldo",
    ]
    emblematic_cases = []
    for nm in emblematic_queries:
        sub = tr_eval[tr_eval["player"] == nm].sort_values("to_season")
        for r in sub.itertuples(index=False):
            emblematic_cases.append({
                "player": r.player,
                "move": f"{r.from_team_name} ({r.from_league}) -> {r.to_team_name} ({r.to_league})",
                "to_season": int(r.to_season),
                "league_fit_score": round(float(r.league_fit_score), 2),
                "risk_label": r.adaptation_risk_label,
                "score_before": round(float(r.score_before), 3),
                "score_after": round(float(r.score_after), 3),
                "score_delta": round(float(r.score_delta), 3),
                "minutes_delta": int(r.minutes_delta),
            })

    # -----------------------------------------------------------------------
    # 2. Precomputed Matrix: Active Players (2023-2025, >= 600 min) x 11 Target Leagues
    # -----------------------------------------------------------------------
    active = (
        player_vec[(player_vec["season_start_year"].between(2023, 2025)) & (player_vec["minutes"] >= 600)]
        .sort_values(["player_id", "season_start_year"], ascending=[True, False])
        .drop_duplicates(subset=["player_id"], keep="first")
        .reset_index(drop=True)
    )

    target_df = lg_prof[lg_prof["league_code"].isin(TARGET_LEAGUES)].copy()
    target_order = {lg: i for i, lg in enumerate(TARGET_LEAGUES)}
    target_df["_ord"] = target_df["league_code"].map(target_order)
    target_df = target_df.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)

    # Vectorized Cartesian product (active players x 11 target leagues)
    n_p = len(active)
    n_l = len(target_df)

    p_idx = np.repeat(np.arange(n_p), n_l)
    l_idx = np.tile(np.arange(n_l), n_p)

    p_slice = active.iloc[p_idx].reset_index(drop=True)
    l_slice = target_df.iloc[l_idx].reset_index(drop=True)

    p_orig_opta = p_slice["league_code"].map(lambda c: float(lg_map.get(c, {}).get("opta_rating", 87.0))).to_numpy(dtype="float64")
    p_orig_phys = p_slice["league_code"].map(lambda c: float(lg_map.get(c, {}).get("physical_friction_index", 50.0))).to_numpy(dtype="float64")

    fit_m, sim_m, ogap_m, dphys_m = compute_fit_score_vectorized(
        p_slice["player_physical_affinity"].to_numpy(dtype="float64"),
        p_slice["player_pace_transition_affinity"].to_numpy(dtype="float64"),
        p_slice["player_tactical_box_affinity"].to_numpy(dtype="float64"),
        p_slice["player_technical_creativity_affinity"].to_numpy(dtype="float64"),
        p_slice["player_level_pct"].to_numpy(dtype="float64"),
        p_orig_opta,
        p_orig_phys,
        l_slice["opta_rating"].to_numpy(dtype="float64"),
        l_slice["physical_friction_index"].to_numpy(dtype="float64"),
        l_slice["pace_intensity_index"].to_numpy(dtype="float64"),
        l_slice["tactical_defensive_index"].to_numpy(dtype="float64"),
        l_slice["technical_possession_index"].to_numpy(dtype="float64"),
    )

    matrix = pd.DataFrame({
        "player_id": p_slice["player_id"].astype("int32"),
        "player": p_slice["player"].astype(str),
        "primary_position": p_slice["primary_position"].astype(str),
        "current_team_name": p_slice["team_name"].astype(str),
        "origin_league": p_slice["league_code"].astype(str),
        "last_season": p_slice["season_start_year"].astype("int16"),
        "minutes": p_slice["minutes"].astype("int32"),
        "weighted_score": p_slice["weighted_score"].astype("float32"),
        "player_physical_affinity": p_slice["player_physical_affinity"].astype("float32"),
        "player_pace_transition_affinity": p_slice["player_pace_transition_affinity"].astype("float32"),
        "player_tactical_box_affinity": p_slice["player_tactical_box_affinity"].astype("float32"),
        "player_technical_creativity_affinity": p_slice["player_technical_creativity_affinity"].astype("float32"),
        "target_league": l_slice["league_code"].astype(str),
        "target_league_name": l_slice["league_name"].astype(str),
        "target_opta_rating": l_slice["opta_rating"].astype("float32"),
        "opta_gap": ogap_m.astype("float32"),
        "delta_physical_friction": dphys_m.astype("float32"),
        "tactical_similarity": sim_m.astype("float32"),
        "league_fit_score": fit_m.astype("float32"),
        "adaptation_risk_label": classify_adaptation_risk(fit_m),
        "is_current_league": (p_slice["league_code"].to_numpy() == l_slice["league_code"].to_numpy()),
    })

    out_path = PROCESSED_DIR / "player_league_fit_matrix.parquet"
    mb = save_compact_parquet(matrix, out_path)

    summary = {
        "step": "phase11_step2_league_compatibility",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "matrix_artifact": {
            "file": "player_league_fit_matrix.parquet",
            "active_players_2023_2025": int(n_p),
            "target_leagues": TARGET_LEAGUES,
            "rows": int(len(matrix)),
            "cols": int(matrix.shape[1]),
            "size_mb": mb,
            "risk_distribution": matrix["adaptation_risk_label"].value_counts().to_dict(),
        },
        "empirical_transfer_validation": {
            "inter_league_transfers_evaluated": int(len(tr_eval)),
            "spearman_fit_vs_score_delta": {"rho": round(float(rho_score.statistic), 4), "p_value": round(float(rho_score.pvalue), 6)},
            "spearman_fit_vs_score_after": {"rho": round(float(rho_after.statistic), 4), "p_value": round(float(rho_after.pvalue), 6)},
            "spearman_fit_vs_rtm_residual": {"rho": round(float(rho_resid.statistic), 4), "p_value": round(float(rho_resid.pvalue), 6)},
            "spearman_fit_vs_minutes_delta": {"rho": round(float(rho_mins.statistic), 4), "p_value": round(float(rho_mins.pvalue), 6)},
            "high_fit_ge_75_count": int(len(high_grp)),
            "low_fit_lt_55_count": int(len(low_grp)),
            "high_fit_mean_score_after": round(float(high_grp["score_after"].mean()), 4) if len(high_grp) > 0 else None,
            "low_fit_mean_score_after": round(float(low_grp["score_after"].mean()), 4) if len(low_grp) > 0 else None,
            "high_fit_mean_rtm_residual": round(float(high_grp["score_after_residual"].mean()), 4) if len(high_grp) > 0 else None,
            "low_fit_mean_rtm_residual": round(float(low_grp["score_after_residual"].mean()), 4) if len(low_grp) > 0 else None,
            "high_fit_mean_score_delta": round(float(high_grp["score_delta"].mean()), 4) if len(high_grp) > 0 else None,
            "low_fit_mean_score_delta": round(float(low_grp["score_delta"].mean()), 4) if len(low_grp) > 0 else None,
            "high_fit_mean_minutes_delta": round(float(high_grp["minutes_delta"].mean()), 1) if len(high_grp) > 0 else None,
            "low_fit_mean_minutes_delta": round(float(low_grp["minutes_delta"].mean()), 1) if len(low_grp) > 0 else None,
            "mann_whitney_score_delta_p": round(float(mw_score.pvalue), 6) if mw_score else None,
            "mann_whitney_score_after_p": round(float(mw_after.pvalue), 6) if mw_after else None,
            "mann_whitney_rtm_residual_p": round(float(mw_resid.pvalue), 6) if mw_resid else None,
            "mann_whitney_minutes_delta_p": round(float(mw_mins.pvalue), 6) if mw_mins else None,
        },
        "emblematic_transfers_audit": emblematic_cases,
    }

    out_json = INTERIM_DIR / "phase11_step2_compat_metrics.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Phase 11 Step 2 complete in {summary['elapsed_seconds']}s -> {out_path.name} ({len(matrix)} rows, {mb} MB)")
    print(f"Transfer validation (n={len(tr_eval)}): rho(fit, score_after)={rho_after.statistic:.4f}, rho(fit, score_delta)={rho_score.statistic:.4f}, rho(fit, mins_delta)={rho_mins.statistic:.4f}")
    return summary


if __name__ == "__main__":
    build_league_compatibility()
