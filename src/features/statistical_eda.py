"""Formal Non-Parametric Statistical EDA & Hypothesis Testing (Phase 2).

Tests 5 core sports analytics hypotheses using Mann-Whitney U, Spearman rho,
and Chi-square tests (without normality assumptions).

Outputs:
- data/interim/eda_hypotheses.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, mannwhitneyu, spearmanr


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def test_h1_fatigue(df: pd.DataFrame) -> dict[str, Any]:
    """H1: Impact of rest_days_diff >= 3 vs <= -3 and vs balanced on home win rate & goal diff."""
    sub = df.dropna(subset=["rest_days_diff", "home_goals", "away_goals"]).copy()
    sub["gd"] = sub["home_goals"] - sub["away_goals"]
    sub["is_home_win"] = (sub["ftr"] == "H").astype(int)

    rest_adv = sub[sub["rest_days_diff"] >= 3.0]
    rest_dis = sub[sub["rest_days_diff"] <= -3.0]
    balanced = sub[sub["rest_days_diff"].abs() < 3.0]

    u_stat, u_p = mannwhitneyu(rest_adv["gd"], rest_dis["gd"], alternative="two-sided")
    ct = np.array([
        [int(rest_adv["is_home_win"].sum()), int((1 - rest_adv["is_home_win"]).sum())],
        [int(rest_dis["is_home_win"].sum()), int((1 - rest_dis["is_home_win"]).sum())],
    ])
    chi2_stat, chi2_p, _, _ = chi2_contingency(ct)
    rho, rho_p = spearmanr(sub["rest_days_diff"], sub["gd"])

    # Controlled check: similar pre-match Elo (|elo_home_pre - elo_away_pre| <= 75)
    bal_elo = sub[(sub["elo_home_pre"] - sub["elo_away_pre"]).abs() <= 75.0]
    bal_adv = bal_elo[bal_elo["rest_days_diff"] >= 3.0]
    bal_dis = bal_elo[bal_elo["rest_days_diff"] <= -3.0]
    u_bal, u_bal_p = mannwhitneyu(bal_adv["gd"], bal_dis["gd"], alternative="two-sided")

    return {
        "n_total": int(len(sub)),
        "rest_adv_home_ge3": {
            "n": int(len(rest_adv)),
            "home_win_rate_pct": round(float(rest_adv["is_home_win"].mean() * 100), 2),
            "mean_goal_diff": round(float(rest_adv["gd"].mean()), 4),
        },
        "balanced_rest_lt3": {
            "n": int(len(balanced)),
            "home_win_rate_pct": round(float(balanced["is_home_win"].mean() * 100), 2),
            "mean_goal_diff": round(float(balanced["gd"].mean()), 4),
        },
        "rest_disadv_home_le_neg3": {
            "n": int(len(rest_dis)),
            "home_win_rate_pct": round(float(rest_dis["is_home_win"].mean() * 100), 2),
            "mean_goal_diff": round(float(rest_dis["gd"].mean()), 4),
        },
        "mann_whitney_u_adv_vs_dis": {"u_stat": float(u_stat), "p_value": float(u_p)},
        "chi2_home_win_adv_vs_dis": {"chi2": float(chi2_stat), "p_value": float(chi2_p)},
        "spearman_rest_diff_vs_gd": {"rho": round(float(rho), 5), "p_value": float(rho_p)},
        "elo_balanced_control": {
            "n_adv": int(len(bal_adv)),
            "n_dis": int(len(bal_dis)),
            "adv_home_win_pct": round(float(bal_adv["is_home_win"].mean() * 100), 2),
            "dis_home_win_pct": round(float(bal_dis["is_home_win"].mean() * 100), 2),
            "adv_mean_gd": round(float(bal_adv["gd"].mean()), 4),
            "dis_mean_gd": round(float(bal_dis["gd"].mean()), 4),
            "mann_whitney_p": float(u_bal_p),
        },
    }


def test_h2_xg_regression(t5: pd.DataFrame) -> dict[str, Any]:
    """H2: Mean reversion / luck regression for teams with high positive (xG - Goals) over prev 5."""
    # Build team-match level from Top-5 xG dataset
    h_view = pd.DataFrame({
        "xg_ewm5": t5["H_xg_ewm5"],
        "gf_ewm5": t5["H_gf_ewm5"],
        "actual_gf": t5["home_goals"].astype(float),
        "actual_xg": t5["home_xg"].astype(float),
        "pts": np.where(t5["ftr"] == "H", 3.0, np.where(t5["ftr"] == "D", 1.0, 0.0)),
    })
    a_view = pd.DataFrame({
        "xg_ewm5": t5["A_xg_ewm5"],
        "gf_ewm5": t5["A_gf_ewm5"],
        "actual_gf": t5["away_goals"].astype(float),
        "actual_xg": t5["away_xg"].astype(float),
        "pts": np.where(t5["ftr"] == "A", 3.0, np.where(t5["ftr"] == "D", 1.0, 0.0)),
    })
    tm = pd.concat([h_view, a_view], ignore_index=True).dropna(subset=["xg_ewm5", "gf_ewm5", "actual_gf", "actual_xg"])
    tm["underperf_5"] = tm["xg_ewm5"] - tm["gf_ewm5"]  # > 0 means unlucky (scored < xG)
    tm["next_finishing_delta"] = tm["actual_gf"] - tm["actual_xg"]
    tm["next_scoring_vs_prev5"] = tm["actual_gf"] - tm["gf_ewm5"]

    unlucky = tm[tm["underperf_5"] >= 0.40]
    neutral = tm[tm["underperf_5"].abs() < 0.40]
    lucky = tm[tm["underperf_5"] <= -0.40]

    u_finish, p_finish = mannwhitneyu(unlucky["next_finishing_delta"], lucky["next_finishing_delta"], alternative="two-sided")
    u_step, p_step = mannwhitneyu(unlucky["next_scoring_vs_prev5"], lucky["next_scoring_vs_prev5"], alternative="two-sided")
    rho_fin, p_rho_fin = spearmanr(tm["underperf_5"], tm["next_finishing_delta"])
    rho_step, p_rho_step = spearmanr(tm["underperf_5"], tm["next_scoring_vs_prev5"])

    return {
        "n_team_matches": int(len(tm)),
        "unlucky_xg_minus_gf_ge_040": {
            "n": int(len(unlucky)),
            "prev_gf_ewm5_mean": round(float(unlucky["gf_ewm5"].mean()), 4),
            "prev_xg_ewm5_mean": round(float(unlucky["xg_ewm5"].mean()), 4),
            "next_actual_gf_mean": round(float(unlucky["actual_gf"].mean()), 4),
            "next_actual_xg_mean": round(float(unlucky["actual_xg"].mean()), 4),
            "next_finishing_delta_mean": round(float(unlucky["next_finishing_delta"].mean()), 4),
            "next_pts_mean": round(float(unlucky["pts"].mean()), 4),
        },
        "neutral": {
            "n": int(len(neutral)),
            "next_actual_gf_mean": round(float(neutral["actual_gf"].mean()), 4),
            "next_finishing_delta_mean": round(float(neutral["next_finishing_delta"].mean()), 4),
            "next_pts_mean": round(float(neutral["pts"].mean()), 4),
        },
        "lucky_xg_minus_gf_le_neg040": {
            "n": int(len(lucky)),
            "prev_gf_ewm5_mean": round(float(lucky["gf_ewm5"].mean()), 4),
            "prev_xg_ewm5_mean": round(float(lucky["xg_ewm5"].mean()), 4),
            "next_actual_gf_mean": round(float(lucky["actual_gf"].mean()), 4),
            "next_actual_xg_mean": round(float(lucky["actual_xg"].mean()), 4),
            "next_finishing_delta_mean": round(float(lucky["next_finishing_delta"].mean()), 4),
            "next_pts_mean": round(float(lucky["pts"].mean()), 4),
        },
        "mann_whitney_next_finishing_delta": {"u_stat": float(u_finish), "p_value": float(p_finish)},
        "mann_whitney_next_scoring_vs_prev5": {"u_stat": float(u_step), "p_value": float(p_step)},
        "spearman_underperf_vs_next_finishing_delta": {"rho": round(float(rho_fin), 5), "p_value": float(p_rho_fin)},
        "spearman_underperf_vs_scoring_step": {"rho": round(float(rho_step), 5), "p_value": float(p_rho_step)},
    }


def test_h3_market_efficiency(df: pd.DataFrame) -> dict[str, Any]:
    """H3: Calibration & simulated ROI of high public_bias_H favorites vs sharp_move_H."""
    sub = df.dropna(subset=["prob_open_H", "prob_close_H", "public_bias_H", "sharp_move_H"]).copy()
    sub["is_home_win"] = (sub["ftr"] == "H").astype(int)

    # Simulate unit stake at Pinnacle opening fair odds vs average recreational odds (~5% vig on avg)
    # Fair ROI using devigged prob_open_H as baseline; realistic market ROI applying 1.025 Pinnacle overround
    sub["roi_open_pin_vig"] = np.where(sub["is_home_win"] == 1, (1.0 / (sub["prob_open_H"] * 1.025)) - 1.0, -1.0)
    sub["roi_close_pin_vig"] = np.where(sub["is_home_win"] == 1, (1.0 / (sub["prob_close_H"] * 1.025)) - 1.0, -1.0)

    # Popular home favorites (prob_open_H >= 0.50) with high recreational public bias (>= 0.015)
    favs = sub[sub["prob_open_H"] >= 0.50]
    high_bias = favs[favs["public_bias_H"] >= 0.015]
    low_bias = favs[favs["public_bias_H"] <= -0.005]

    # Sharp line moves toward Home (>= +0.03) vs away from Home (<= -0.03)
    sharp_up = sub[sub["sharp_move_H"] >= 0.03]
    sharp_down = sub[sub["sharp_move_H"] <= -0.03]

    ct_bias = np.array([
        [int(high_bias["is_home_win"].sum()), int((1 - high_bias["is_home_win"]).sum())],
        [int(low_bias["is_home_win"].sum()), int((1 - low_bias["is_home_win"]).sum())],
    ])
    chi2_b, p_b, _, _ = chi2_contingency(ct_bias)

    ct_sharp = np.array([
        [int(sharp_up["is_home_win"].sum()), int((1 - sharp_up["is_home_win"]).sum())],
        [int(sharp_down["is_home_win"].sum()), int((1 - sharp_down["is_home_win"]).sum())],
    ])
    chi2_s, p_s, _, _ = chi2_contingency(ct_sharp)
    u_s, pu_s = mannwhitneyu(sharp_up["roi_open_pin_vig"], sharp_down["roi_open_pin_vig"], alternative="two-sided")
    rho_sm, prho_sm = spearmanr(sub["sharp_move_H"], sub["is_home_win"] - sub["prob_open_H"])

    return {
        "n_with_open_close_bias": int(len(sub)),
        "popular_favorites_high_public_bias_ge_015": {
            "n": int(len(high_bias)),
            "actual_home_win_pct": round(float(high_bias["is_home_win"].mean() * 100), 2),
            "avg_bookie_implied_pct": round(float(high_bias["prob_avg_open_H"].mean() * 100), 2),
            "pinnacle_open_implied_pct": round(float(high_bias["prob_open_H"].mean() * 100), 2),
            "calibration_gap_vs_avg_pct": round(float((high_bias["is_home_win"].mean() - high_bias["prob_avg_open_H"].mean()) * 100), 2),
            "sim_roi_open_pin_pct": round(float(high_bias["roi_open_pin_vig"].mean() * 100), 2),
        },
        "favorites_low_or_neg_public_bias": {
            "n": int(len(low_bias)),
            "actual_home_win_pct": round(float(low_bias["is_home_win"].mean() * 100), 2),
            "pinnacle_open_implied_pct": round(float(low_bias["prob_open_H"].mean() * 100), 2),
            "sim_roi_open_pin_pct": round(float(low_bias["roi_open_pin_vig"].mean() * 100), 2),
        },
        "chi2_high_vs_low_public_bias": {"chi2": float(chi2_b), "p_value": float(p_b)},
        "sharp_move_up_ge_03": {
            "n": int(len(sharp_up)),
            "actual_home_win_pct": round(float(sharp_up["is_home_win"].mean() * 100), 2),
            "pinnacle_open_implied_pct": round(float(sharp_up["prob_open_H"].mean() * 100), 2),
            "pinnacle_close_implied_pct": round(float(sharp_up["prob_close_H"].mean() * 100), 2),
            "sim_roi_at_open_pct": round(float(sharp_up["roi_open_pin_vig"].mean() * 100), 2),
            "sim_roi_at_close_pct": round(float(sharp_up["roi_close_pin_vig"].mean() * 100), 2),
        },
        "sharp_move_down_le_neg03": {
            "n": int(len(sharp_down)),
            "actual_home_win_pct": round(float(sharp_down["is_home_win"].mean() * 100), 2),
            "pinnacle_open_implied_pct": round(float(sharp_down["prob_open_H"].mean() * 100), 2),
            "pinnacle_close_implied_pct": round(float(sharp_down["prob_close_H"].mean() * 100), 2),
            "sim_roi_at_open_pct": round(float(sharp_down["roi_open_pin_vig"].mean() * 100), 2),
        },
        "chi2_sharp_up_vs_down": {"chi2": float(chi2_s), "p_value": float(p_s)},
        "mann_whitney_roi_sharp_up_vs_down": {"u_stat": float(u_s), "p_value": float(pu_s)},
        "spearman_sharp_move_vs_residual": {"rho": round(float(rho_sm), 5), "p_value": float(prho_sm)},
    }


def test_h4_covid_home_advantage(df: pd.DataFrame) -> dict[str, Any]:
    """H4: Structural shift in home advantage during COVID-19 ghost-games vs pre/post periods."""
    # Exact closed-doors window (May 2020 - May 2021) vs pre (2015-2020-03) and post (2021-08 - 2026)
    sub = df[df["match_date"] >= pd.Timestamp("2015-08-01", tz="UTC")].copy()
    sub["gd"] = sub["home_goals"] - sub["away_goals"]
    sub["is_home_win"] = (sub["ftr"] == "H").astype(int)

    pre = sub[sub["match_date"] < pd.Timestamp("2020-03-15", tz="UTC")]
    covid = sub[(sub["match_date"] >= pd.Timestamp("2020-05-01", tz="UTC")) & (sub["match_date"] <= pd.Timestamp("2021-05-31", tz="UTC"))]
    post = sub[sub["match_date"] >= pd.Timestamp("2021-08-01", tz="UTC")]

    def summarize(g: pd.DataFrame) -> dict[str, Any]:
        return {
            "n": int(len(g)),
            "home_win_rate_pct": round(float(g["is_home_win"].mean() * 100), 2),
            "draw_rate_pct": round(float((g["ftr"] == "D").mean() * 100), 2),
            "away_win_rate_pct": round(float((g["ftr"] == "A").mean() * 100), 2),
            "mean_goal_diff": round(float(g["gd"].mean()), 4),
        }

    ct_pre_cov = np.array([
        [int(pre["is_home_win"].sum()), int((1 - pre["is_home_win"]).sum())],
        [int(covid["is_home_win"].sum()), int((1 - covid["is_home_win"]).sum())],
    ])
    chi2_pc, p_pc, _, _ = chi2_contingency(ct_pre_cov)
    u_pc, pu_pc = mannwhitneyu(pre["gd"], covid["gd"], alternative="two-sided")

    # Top-5 EU breakdown
    t5 = sub[sub["is_top5_eu"]]
    t5_pre = t5[t5["match_date"] < pd.Timestamp("2020-03-15", tz="UTC")]
    t5_cov = t5[(t5["match_date"] >= pd.Timestamp("2020-05-01", tz="UTC")) & (t5["match_date"] <= pd.Timestamp("2021-05-31", tz="UTC"))]
    t5_post = t5[t5["match_date"] >= pd.Timestamp("2021-08-01", tz="UTC")]
    ct_t5 = np.array([
        [int(t5_pre["is_home_win"].sum()), int((1 - t5_pre["is_home_win"]).sum())],
        [int(t5_cov["is_home_win"].sum()), int((1 - t5_cov["is_home_win"]).sum())],
    ])
    chi2_t5, p_t5, _, _ = chi2_contingency(ct_t5)

    return {
        "global_2015_2026": {
            "pre_covid": summarize(pre),
            "covid_ghost_games_2020_05_to_2021_05": summarize(covid),
            "post_covid_2021_08_onwards": summarize(post),
            "chi2_home_win_pre_vs_covid": {"chi2": float(chi2_pc), "p_value": float(p_pc)},
            "mann_whitney_gd_pre_vs_covid": {"u_stat": float(u_pc), "p_value": float(pu_pc)},
        },
        "top5_eu_2015_2026": {
            "pre_covid": summarize(t5_pre),
            "covid_ghost_games": summarize(t5_cov),
            "post_covid": summarize(t5_post),
            "chi2_home_win_pre_vs_covid": {"chi2": float(chi2_t5), "p_value": float(p_t5)},
        },
    }


def test_h5_end_of_season(df: pd.DataFrame) -> dict[str, Any]:
    """H5: Draw rate and total goals in final 15% of season (season_progress >= 0.85)."""
    # Exclude partial ongoing 2026 season for clean end-of-season vs regular comparison
    sub = df[df["season_start_year"] <= 2025].copy()
    sub["total_goals"] = sub["home_goals"] + sub["away_goals"]
    sub["is_draw"] = (sub["ftr"] == "D").astype(int)
    sub["is_over25"] = (sub["total_goals"] >= 3).astype(int)

    late = sub[sub["season_progress"] >= 0.85]
    reg = sub[sub["season_progress"] < 0.85]

    ct_draw = np.array([
        [int(late["is_draw"].sum()), int((1 - late["is_draw"]).sum())],
        [int(reg["is_draw"].sum()), int((1 - reg["is_draw"]).sum())],
    ])
    chi2_d, p_d, _, _ = chi2_contingency(ct_draw)

    ct_o25 = np.array([
        [int(late["is_over25"].sum()), int((1 - late["is_over25"]).sum())],
        [int(reg["is_over25"].sum()), int((1 - reg["is_over25"]).sum())],
    ])
    chi2_o, p_o, _, _ = chi2_contingency(ct_o25)

    u_g, p_g = mannwhitneyu(late["total_goals"], reg["total_goals"], alternative="two-sided")

    return {
        "n_completed_seasons": int(len(sub)),
        "late_season_progress_ge_085": {
            "n": int(len(late)),
            "draw_rate_pct": round(float(late["is_draw"].mean() * 100), 2),
            "mean_total_goals": round(float(late["total_goals"].mean()), 4),
            "over25_rate_pct": round(float(late["is_over25"].mean() * 100), 2),
        },
        "regular_season_progress_lt_085": {
            "n": int(len(reg)),
            "draw_rate_pct": round(float(reg["is_draw"].mean() * 100), 2),
            "mean_total_goals": round(float(reg["total_goals"].mean()), 4),
            "over25_rate_pct": round(float(reg["is_over25"].mean() * 100), 2),
        },
        "chi2_draw_rate": {"chi2": float(chi2_d), "p_value": float(p_d)},
        "chi2_over25_rate": {"chi2": float(chi2_o), "p_value": float(p_o)},
        "mann_whitney_total_goals": {"u_stat": float(u_g), "p_value": float(p_g)},
    }


def main() -> None:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    global_df = pd.read_parquet(PROCESSED_DIR / "features_global_360.parquet")
    top5_df = pd.read_parquet(PROCESSED_DIR / "features_top5_xg_360.parquet")

    # Add season_progress from H_season_progress for H5
    global_df["season_progress"] = global_df["H_season_progress"]

    results = {
        "h1_fatigue_rest_diff": test_h1_fatigue(global_df),
        "h2_xg_mean_reversion_luck": test_h2_xg_regression(top5_df),
        "h3_market_inefficiency_public_vs_sharp": test_h3_market_efficiency(global_df),
        "h4_covid19_structural_home_advantage": test_h4_covid_home_advantage(global_df),
        "h5_end_of_season_effect": test_h5_end_of_season(global_df),
    }

    out_path = INTERIM_DIR / "eda_hypotheses.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Statistical EDA complete -> {out_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
