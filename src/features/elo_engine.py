"""Sequential Anti-Leakage Historical Elo Engine (1993-2026).

Processes matches_canonical.parquet strictly chronologically and records
pre-match Elo ratings and Davidson 3-way probabilities BEFORE observing outcomes.
Validates final active club ratings against the Clubelo snapshot (ranking.txt).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TOP5_EU = {"E0", "D1", "SP1", "I1", "F1"}
LOWER_DIVS = {"E1", "E2", "E3", "EC", "D2", "SP2", "I2", "F2", "SC1", "SC2", "SC3"}

INITIAL_TIER_ELO: dict[str, float] = {
    "E0": 1560.0, "SP1": 1560.0, "D1": 1550.0, "I1": 1550.0, "F1": 1530.0,
    "N1": 1500.0, "P1": 1500.0, "B1": 1490.0, "T1": 1490.0, "G1": 1480.0, "SC0": 1480.0,
    "E1": 1440.0, "E2": 1370.0, "E3": 1310.0, "EC": 1260.0,
    "D2": 1430.0, "SP2": 1430.0, "I2": 1430.0, "F2": 1410.0,
    "SC1": 1360.0, "SC2": 1290.0, "SC3": 1230.0,
}

HOME_ADVANTAGE_ELO = 65.0
DAVIDSON_NU = 0.72
SEASON_CARRYOVER = 0.85


def k_factor_for_league(league_code: str) -> float:
    if league_code in TOP5_EU:
        return 24.0
    if league_code in LOWER_DIVS:
        return 18.0
    return 20.0


def goal_margin_multiplier(goal_diff: int) -> float:
    g = abs(goal_diff)
    if g <= 1:
        return 1.0
    if g == 2:
        return 1.5
    return (11.0 + g) / 8.0


def davidson_3way_probs(elo_diff_with_adv: float, nu: float = DAVIDSON_NU) -> tuple[float, float, float]:
    """Compute calibrated 3-way probabilities summing to 1.0 using Davidson model."""
    d = max(-10.0, min(10.0, elo_diff_with_adv / 400.0))
    w_h = 10.0 ** (0.5 * d)
    w_a = 10.0 ** (-0.5 * d)
    z = w_h + nu + w_a
    return w_h / z, nu / z, w_a / z


def run_elo_engine(matches_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run strictly sequential Elo across all matches sorted by (match_date, match_id)."""
    df = matches_df.sort_values(["match_date", "match_id"]).reset_index(drop=True)
    n = len(df)

    elo_home_pre = np.empty(n, dtype=np.float32)
    elo_away_pre = np.empty(n, dtype=np.float32)
    elo_diff_pre = np.empty(n, dtype=np.float32)
    elo_prob_h = np.empty(n, dtype=np.float64)
    elo_prob_d = np.empty(n, dtype=np.float64)
    elo_prob_a = np.empty(n, dtype=np.float64)

    ratings: dict[str, float] = {}
    last_season: dict[str, int] = {}
    last_league: dict[str, str] = {}
    last_played_date: dict[str, pd.Timestamp] = {}
    matches_played_count: dict[str, int] = defaultdict(int)

    # Track running league mean Elo per season for carryover target
    league_team_elos: dict[str, dict[str, float]] = defaultdict(dict)

    leagues_arr = df["league_code"].astype(str).to_numpy()
    seasons_arr = df["season_start_year"].to_numpy()
    dates_arr = df["match_date"].to_numpy()
    home_arr = df["home_team_id"].astype(str).to_numpy()
    away_arr = df["away_team_id"].astype(str).to_numpy()
    hg_arr = df["home_goals"].to_numpy()
    ag_arr = df["away_goals"].to_numpy()

    def ensure_team_ready(tid: str, league: str, season: int) -> float:
        base_prior = INITIAL_TIER_ELO.get(league, 1480.0)
        if tid not in ratings:
            ratings[tid] = base_prior
            last_season[tid] = int(season)
            last_league[tid] = league
            return ratings[tid]

        if int(season) > last_season[tid]:
            lg_pool = league_team_elos.get(league)
            anchor = float(np.mean(list(lg_pool.values()))) if lg_pool else base_prior
            ratings[tid] = SEASON_CARRYOVER * ratings[tid] + (1.0 - SEASON_CARRYOVER) * anchor
            last_season[tid] = int(season)
            last_league[tid] = league
        return ratings[tid]

    for i in range(n):
        lg = leagues_arr[i]
        ssn = int(seasons_arr[i])
        hid = home_arr[i]
        aid = away_arr[i]

        r_h = ensure_team_ready(hid, lg, ssn)
        r_a = ensure_team_ready(aid, lg, ssn)

        diff = (r_h + HOME_ADVANTAGE_ELO) - r_a
        p_h, p_d, p_a = davidson_3way_probs(diff)

        # Record strictly PRE-MATCH features
        elo_home_pre[i] = r_h
        elo_away_pre[i] = r_a
        elo_diff_pre[i] = diff
        elo_prob_h[i] = p_h
        elo_prob_d[i] = p_d
        elo_prob_a[i] = p_a

        # Post-match update
        hg = int(hg_arr[i])
        ag = int(ag_arr[i])
        s_h = 1.0 if hg > ag else (0.5 if hg == ag else 0.0)
        e_h = 1.0 / (1.0 + math.pow(10.0, -max(-10.0, min(10.0, diff / 400.0))))
        k = k_factor_for_league(lg)
        mult = goal_margin_multiplier(hg - ag)
        delta = k * mult * (s_h - e_h)

        ratings[hid] = r_h + delta
        ratings[aid] = r_a - delta
        league_team_elos[lg][hid] = ratings[hid]
        league_team_elos[lg][aid] = ratings[aid]
        last_played_date[hid] = pd.Timestamp(dates_arr[i])
        last_played_date[aid] = pd.Timestamp(dates_arr[i])
        matches_played_count[hid] += 1
        matches_played_count[aid] += 1

    df["elo_home_pre"] = elo_home_pre
    df["elo_away_pre"] = elo_away_pre
    df["elo_diff_pre"] = elo_diff_pre
    df["elo_prob_H"] = elo_prob_h
    df["elo_prob_D"] = elo_prob_d
    df["elo_prob_A"] = elo_prob_a

    # Build current team Elo snapshot table
    current_rows = [
        {
            "team_id": tid,
            "elo_current": round(float(val), 2),
            "last_league_code": last_league[tid],
            "last_season_start_year": int(last_season[tid]),
            "last_match_date": last_played_date[tid],
            "matches_played": int(matches_played_count[tid]),
        }
        for tid, val in ratings.items()
    ]
    current_df = pd.DataFrame(current_rows).sort_values("elo_current", ascending=False).reset_index(drop=True)
    return df, current_df


def validate_against_clubelo(current_df: pd.DataFrame) -> dict[str, Any]:
    """Cross-validate final active team Elo ratings against Clubelo snapshot."""
    dim_df = pd.read_parquet(INTERIM_DIR / "dim_teams.parquet")
    merged = current_df.merge(
        dim_df[["team_id", "country_code", "canonical_name", "clubelo_elo_snapshot"]],
        on="team_id",
        how="inner",
    )
    active = merged[(merged["last_season_start_year"] >= 2025) & (merged["clubelo_elo_snapshot"].notna())].copy()

    def corr_stats(sub: pd.DataFrame) -> dict[str, Any]:
        if len(sub) < 5:
            return {"n": int(len(sub)), "pearson_r": None, "spearman_rho": None}
        pr, p_p = pearsonr(sub["elo_current"], sub["clubelo_elo_snapshot"])
        sr, s_p = spearmanr(sub["elo_current"], sub["clubelo_elo_snapshot"])
        return {
            "n": int(len(sub)),
            "pearson_r": round(float(pr), 4),
            "pearson_pvalue": float(p_p),
            "spearman_rho": round(float(sr), 4),
            "spearman_pvalue": float(s_p),
        }

    top5_active = active[active["last_league_code"].isin(TOP5_EU)]
    top10_preview = (
        active.sort_values("elo_current", ascending=False)
        .head(10)[["team_id", "canonical_name", "last_league_code", "elo_current", "clubelo_elo_snapshot"]]
        .to_dict(orient="records")
    )

    return {
        "active_clubs_matched_to_clubelo": corr_stats(active),
        "top5_eu_active_clubs": corr_stats(top5_active),
        "top10_active_preview": top10_preview,
    }


def main() -> None:
    matches_path = PROCESSED_DIR / "matches_canonical.parquet"
    matches_df = pd.read_parquet(matches_path)

    enriched_df, current_df = run_elo_engine(matches_df)
    enriched_df.to_parquet(matches_path, index=False, compression="zstd")

    current_path = PROCESSED_DIR / "team_elo_current.parquet"
    current_df.to_parquet(current_path, index=False, compression="zstd")

    val_metrics = validate_against_clubelo(current_df)
    val_metrics["matches_processed"] = int(len(enriched_df))
    val_metrics["matches_canonical_mb"] = round(matches_path.stat().st_size / (1024 * 1024), 2)
    val_metrics["team_elo_current_mb"] = round(current_path.stat().st_size / (1024 * 1024), 2)

    # Check Elo 3-way Brier & Log-loss sanity on all matches
    y_h = (enriched_df["ftr"] == "H").astype(float)
    y_d = (enriched_df["ftr"] == "D").astype(float)
    y_a = (enriched_df["ftr"] == "A").astype(float)
    brier = float(
        ((enriched_df["elo_prob_H"] - y_h) ** 2
         + (enriched_df["elo_prob_D"] - y_d) ** 2
         + (enriched_df["elo_prob_A"] - y_a) ** 2).mean()
    )
    eps = 1e-15
    p_true = np.where(
        y_h == 1.0, enriched_df["elo_prob_H"],
        np.where(y_d == 1.0, enriched_df["elo_prob_D"], enriched_df["elo_prob_A"]),
    )
    logloss = float(-np.log(np.clip(p_true, eps, 1.0)).mean())
    val_metrics["elo_historical_brier"] = round(brier, 4)
    val_metrics["elo_historical_logloss"] = round(logloss, 4)

    (INTERIM_DIR / "elo_validation.json").write_text(
        json.dumps(val_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Elo engine complete on {len(enriched_df)} matches | Brier={brier:.4f}, LogLoss={logloss:.4f}")
    print(f"Active Clubelo correlation: {val_metrics['active_clubs_matched_to_clubelo']}")
    print(f"Top-5 EU correlation: {val_metrics['top5_eu_active_clubs']}")


if __name__ == "__main__":
    main()
