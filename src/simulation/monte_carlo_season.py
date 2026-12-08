"""Vectorized Monte Carlo Season Simulator (10,000 iterations, Dixon-Coles 0..6 x 0..6).

Simulates full Out-of-Time test seasons (2024 and 2025) across:
Top-5 EU (E0, SP1, D1, I1, F1) + ARG + BRA using models/poisson_global.joblib.

Outputs:
- data/processed/mc_season_simulations.parquet (< 0.5 MB)
- data/interim/mc_metrics.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import poisson

from src.models.common import INTERIM_DIR, MODELS_DIR, PROCESSED_DIR


TARGET_LEAGUES = ["E0", "SP1", "D1", "I1", "F1", "ARG", "BRA"]
TARGET_SEASONS = [2024, 2025]
N_SIMS = 10_000
SEED = 42


def compute_dixon_coles_cdfs(
    lam_h: np.ndarray, lam_a: np.ndarray, rho: float, max_goals: int = 6
) -> np.ndarray:
    """Return (N_matches, 49) cumulative probabilities for 0..6 x 0..6 exact scorelines."""
    lam_h = np.clip(np.asarray(lam_h, dtype=np.float64), 0.05, 6.0)
    lam_a = np.clip(np.asarray(lam_a, dtype=np.float64), 0.05, 6.0)

    goals = np.arange(max_goals + 1)
    pmf_h = poisson.pmf(goals[None, :], lam_h[:, None])
    pmf_a = poisson.pmf(goals[None, :], lam_a[:, None])
    grid = pmf_h[:, :, None] * pmf_a[:, None, :]

    grid[:, 0, 0] *= np.clip(1.0 - lam_h * lam_a * rho, 0.05, 3.0)
    grid[:, 1, 0] *= np.clip(1.0 + lam_a * rho, 0.05, 3.0)
    grid[:, 0, 1] *= np.clip(1.0 + lam_h * rho, 0.05, 3.0)
    grid[:, 1, 1] *= np.clip(1.0 - rho, 0.05, 3.0)

    grid = np.clip(grid, 0.0, None)
    grid /= grid.sum(axis=(1, 2), keepdims=True)

    flat = grid.reshape(len(lam_h), -1)
    cdfs = np.cumsum(flat, axis=1)
    cdfs[:, -1] = 1.0
    return cdfs


def simulate_league_season(
    df_ls: pd.DataFrame,
    artifact: dict[str, Any],
    rng: np.random.Generator,
    n_sims: int = N_SIMS,
) -> pd.DataFrame:
    """Simulate a single (league_code, season_start_year) n_sims times."""
    X = df_ls[artifact["features"]]
    lam_h = artifact["model_home"].predict(X)
    lam_a = artifact["model_away"].predict(X)
    rho = float(artifact["dixon_coles_rho"])
    cdfs = compute_dixon_coles_cdfs(lam_h, lam_a, rho, max_goals=6)

    teams = sorted(set(df_ls["home_team_id"].astype(str)) | set(df_ls["away_team_id"].astype(str)))
    team_to_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    n_matches = len(df_ls)

    # Map display names
    name_map: dict[str, str] = {}
    for tid, tname in zip(df_ls["home_team_id"].astype(str), df_ls["home_team_name"].astype(str)):
        name_map[tid] = tname
    for tid, tname in zip(df_ls["away_team_id"].astype(str), df_ls["away_team_name"].astype(str)):
        name_map.setdefault(tid, tname)

    h_idx = df_ls["home_team_id"].astype(str).map(team_to_idx).to_numpy(dtype=np.int32)
    a_idx = df_ls["away_team_id"].astype(str).map(team_to_idx).to_numpy(dtype=np.int32)

    # Actual standings
    act_pts = np.zeros(n_teams, dtype=np.int32)
    act_gf = np.zeros(n_teams, dtype=np.int32)
    act_ga = np.zeros(n_teams, dtype=np.int32)
    act_mp = np.zeros(n_teams, dtype=np.int32)

    hg_real = df_ls["home_goals"].to_numpy(dtype=np.int32)
    ag_real = df_ls["away_goals"].to_numpy(dtype=np.int32)
    for m in range(n_matches):
        hi, ai = h_idx[m], a_idx[m]
        hg, ag = hg_real[m], ag_real[m]
        act_mp[hi] += 1
        act_mp[ai] += 1
        act_gf[hi] += hg
        act_ga[hi] += ag
        act_gf[ai] += ag
        act_ga[ai] += hg
        if hg > ag:
            act_pts[hi] += 3
        elif hg == ag:
            act_pts[hi] += 1
            act_pts[ai] += 1
        else:
            act_pts[ai] += 3

    act_gd = act_gf - act_ga
    act_score = act_pts * 10_000 + act_gd * 100 + act_gf
    act_order = np.argsort(-act_score)
    act_rank = np.empty(n_teams, dtype=np.int16)
    act_rank[act_order] = np.arange(1, n_teams + 1, dtype=np.int16)

    # Monte Carlo accumulation arrays: (n_teams, n_sims)
    sim_pts = np.zeros((n_teams, n_sims), dtype=np.int16)
    sim_gf = np.zeros((n_teams, n_sims), dtype=np.int16)
    sim_ga = np.zeros((n_teams, n_sims), dtype=np.int16)

    for m in range(n_matches):
        u = rng.random(n_sims)
        code = np.searchsorted(cdfs[m], u, side="right")
        code = np.minimum(code, 48)
        hg = (code // 7).astype(np.int16)
        ag = (code % 7).astype(np.int16)

        hi, ai = h_idx[m], a_idx[m]
        sim_gf[hi] += hg
        sim_ga[hi] += ag
        sim_gf[ai] += ag
        sim_ga[ai] += hg

        h_win = hg > ag
        draw = hg == ag
        a_win = hg < ag
        sim_pts[hi] += np.where(h_win, 3, np.where(draw, 1, 0)).astype(np.int16)
        sim_pts[ai] += np.where(a_win, 3, np.where(draw, 1, 0)).astype(np.int16)

    sim_gd = sim_gf - sim_ga
    # Strict tie-breaking score per simulation: (pts, gd, gf, tiny random tiebreak)
    tiebreak = rng.uniform(0.0, 1e-4, size=(n_teams, n_sims))
    rank_score = sim_pts.astype(np.float64) * 10_000.0 + sim_gd.astype(np.float64) * 100.0 + sim_gf.astype(np.float64) + tiebreak

    # Rank 1..n_teams per simulation (1 = champion)
    order = np.argsort(-rank_score, axis=0)
    ranks = np.empty_like(order, dtype=np.int16)
    col_idx = np.arange(n_sims)[None, :]
    ranks[order, col_idx] = np.arange(1, n_teams + 1, dtype=np.int16)[:, None]

    prob_title = (ranks == 1).mean(axis=1)
    prob_top4 = (ranks <= 4).mean(axis=1)
    prob_relegation = (ranks > (n_teams - 3)).mean(axis=1)

    pts_mean = sim_pts.mean(axis=1)
    pts_p10 = np.percentile(sim_pts, 10, axis=1)
    pts_p50 = np.percentile(sim_pts, 50, axis=1)
    pts_p90 = np.percentile(sim_pts, 90, axis=1)

    league_code = str(df_ls["league_code"].iloc[0])
    season_yr = int(df_ls["season_start_year"].iloc[0])

    out = pd.DataFrame({
        "league_code": league_code,
        "season_start_year": np.int16(season_yr),
        "n_teams": np.int16(n_teams),
        "team_id": teams,
        "team_name": [name_map.get(t, t) for t in teams],
        "matches_played": act_mp.astype(np.int16),
        "actual_rank": act_rank,
        "actual_pts": act_pts.astype(np.int16),
        "actual_gf": act_gf.astype(np.int16),
        "actual_ga": act_ga.astype(np.int16),
        "pts_mean": np.round(pts_mean, 4).astype(np.float32),
        "pts_p10": np.round(pts_p10, 4).astype(np.float32),
        "pts_p50": np.round(pts_p50, 4).astype(np.float32),
        "pts_p90": np.round(pts_p90, 4).astype(np.float32),
        "gf_mean": np.round(sim_gf.mean(axis=1), 4).astype(np.float32),
        "ga_mean": np.round(sim_ga.mean(axis=1), 4).astype(np.float32),
        "prob_title": prob_title.astype(np.float64),
        "prob_top4": np.round(prob_top4, 4).astype(np.float32),
        "prob_relegation": np.round(prob_relegation, 4).astype(np.float32),
        "pts_diff_actual_minus_exp": np.round(act_pts - pts_mean, 4).astype(np.float32),
    })
    return out.sort_values(["actual_rank", "team_id"]).reset_index(drop=True)


def main() -> None:
    t0 = time.perf_counter()
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    artifact = joblib.load(MODELS_DIR / "poisson_global.joblib")
    feat_df = pd.read_parquet(PROCESSED_DIR / "features_global_360.parquet")
    names_df = pd.read_parquet(
        PROCESSED_DIR / "test_predictions_2024_2026.parquet",
        columns=["match_id", "home_team_name", "away_team_name"],
    )

    sub = feat_df[
        feat_df["league_code"].isin(TARGET_LEAGUES)
        & feat_df["season_start_year"].isin(TARGET_SEASONS)
    ].merge(names_df, on="match_id", how="left")

    rng = np.random.default_rng(SEED)
    results = []
    league_summary = []

    for lg in TARGET_LEAGUES:
        for ssn in TARGET_SEASONS:
            df_ls = sub[(sub["league_code"] == lg) & (sub["season_start_year"] == ssn)].reset_index(drop=True)
            if df_ls.empty:
                continue
            sim_df = simulate_league_season(df_ls, artifact, rng, n_sims=N_SIMS)
            title_sum = float(sim_df["prob_title"].sum())
            assert abs(title_sum - 1.0) < 1e-6, f"Title prob sum {title_sum} != 1.0 for {lg} {ssn}"

            mae_pts = float(np.abs(sim_df["actual_pts"] - sim_df["pts_mean"]).mean())
            actual_champ = sim_df.loc[sim_df["actual_rank"] == 1].iloc[0]
            fav_champ = sim_df.sort_values("prob_title", ascending=False).iloc[0]
            league_summary.append({
                "league_code": lg,
                "season_start_year": ssn,
                "n_teams": int(len(sim_df)),
                "n_matches": int(len(df_ls)),
                "mae_points": round(mae_pts, 3),
                "actual_champion": str(actual_champ["team_name"]),
                "actual_champ_prob_title": round(float(actual_champ["prob_title"]), 4),
                "predicted_favorite": str(fav_champ["team_name"]),
                "predicted_favorite_prob_title": round(float(fav_champ["prob_title"]), 4),
            })
            results.append(sim_df)

    mc_all = pd.concat(results, ignore_index=True)
    out_path = PROCESSED_DIR / "mc_season_simulations.parquet"
    mc_all.to_parquet(out_path, index=False, compression="zstd", compression_level=9)

    overall_mae = round(float(np.abs(mc_all["actual_pts"] - mc_all["pts_mean"]).mean()), 3)
    top5_only = mc_all[mc_all["league_code"].isin(["E0", "SP1", "D1", "I1", "F1"])]
    top5_mae = round(float(np.abs(top5_only["actual_pts"] - top5_only["pts_mean"]).mean()), 3)

    metrics = {
        "n_sims_per_season": N_SIMS,
        "league_seasons_simulated": len(league_summary),
        "total_team_season_rows": int(len(mc_all)),
        "overall_points_mae": overall_mae,
        "top5_eu_points_mae": top5_mae,
        "parquet_size_mb": round(out_path.stat().st_size / (1024 * 1024), 4),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "by_league_season": league_summary,
    }
    (INTERIM_DIR / "mc_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Monte Carlo complete ({len(league_summary)} league-seasons, {N_SIMS} sims each) -> {out_path.name} ({metrics['parquet_size_mb']} MB)")
    print(f"Overall Points MAE: {overall_mae} | Top-5 EU Points MAE: {top5_mae} | Elapsed: {metrics['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
