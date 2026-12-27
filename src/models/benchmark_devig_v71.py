"""Benchmark devigging methods and simultaneous Kelly risk controls for v7.1.0.

Evaluates multiplicative, power, Shin (1992/1993), and logarithmic devigging on
`data/processed/test_predictions_2024_2026.parquet` joined with
`data/interim/matches_canonical.parquet`, strictly enforcing the Pinnacle cutoff
(`2025-07-23`) and computing:
  - Global & split (Pre-Cutoff Pinnacle vs Post-Cutoff Market Avg vs Top-5 EU)
    Log-Loss, RPS, Brier, ECE, Market Skill Score, and MAPD vs `lgbm_global_hybrid`.
  - Stratified outcome calibration for Favorites (P > 0.55), Balanced (0.25..0.55),
    and Underdogs (P < 0.25).
  - Chronological daily-slate bankroll backtest comparing Kelly 1.0x, Kelly 0.25x
    cap 2% (v7.0.1), and Kelly 0.25x + Value Sanity Gates + Simultaneous Slate Cap (v7.1.0).

Writes compact aggregate output (< 50 KB) to `app/assets/v71_devig_risk_audit.json`.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.ingestion.paths import resolve_matches_canonical_path
from src.models.devig import VALID_DEVIG_METHODS, devig_matrix
from src.models.prob_metrics import (
    expected_calibration_error,
    mapd,
    market_skill_score,
    match_entropy_normalized,
    multiclass_brier_score,
    multiclass_log_loss,
    ranked_probability_score,
)
from src.models.risk_staking import ValueSanityConfig, backtest_risk_v71


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEST_PREDS_PATH = PROJECT_ROOT / "data" / "processed" / "test_predictions_2024_2026.parquet"
AUDIT_OUTPUT_PATH = PROJECT_ROOT / "app" / "assets" / "v71_devig_risk_audit.json"
PINNACLE_CUTOFF_DATE = "2025-07-23"


def _binary_stratum_metrics(
    p_flat: np.ndarray,
    y_flat: np.ndarray,
    p_lgbm_flat: np.ndarray,
    mask: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute calibration & scoring metrics inside an outcome probability stratum."""
    pv = np.clip(p_flat[mask], 1e-15, 1.0 - 1e-15)
    yv = y_flat[mask]
    pl = p_lgbm_flat[mask]
    n = int(pv.size)
    if n == 0:
        return {"n_outcomes": 0}

    b_logloss = float(-np.mean(yv * np.log(pv) + (1.0 - yv) * np.log(1.0 - pv)))
    b_brier = float(np.mean((pv - yv) ** 2))
    mean_p = float(np.mean(pv))
    hit_rate = float(np.mean(yv))
    bias_pp = (mean_p - hit_rate) * 100.0

    # Local binned ECE within the stratum
    edges = np.linspace(float(np.min(pv)), float(np.max(pv)), n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        if b == n_bins - 1:
            bm = (pv >= edges[b]) & (pv <= edges[b + 1])
        else:
            bm = (pv >= edges[b]) & (pv < edges[b + 1])
        cnt = int(np.sum(bm))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(pv[bm])) - float(np.mean(yv[bm])))

    lgbm_mask = np.isfinite(pl)
    mapd_val = float(np.mean(np.abs(pl[lgbm_mask] - pv[lgbm_mask]))) if np.any(lgbm_mask) else float("nan")
    lgbm_ll = (
        float(-np.mean(yv[lgbm_mask] * np.log(np.clip(pl[lgbm_mask], 1e-15, 1.0 - 1e-15)) + (1.0 - yv[lgbm_mask]) * np.log(np.clip(1.0 - pl[lgbm_mask], 1e-15, 1.0 - 1e-15))))
        if np.any(lgbm_mask)
        else float("nan")
    )

    return {
        "n_outcomes": n,
        "mean_pred_prob": round(mean_p, 5),
        "actual_hit_rate": round(hit_rate, 5),
        "calibration_bias_pp": round(bias_pp, 4),
        "binary_log_loss": round(b_logloss, 5),
        "binary_brier": round(b_brier, 5),
        "ece": round(float(ece), 5),
        "mapd_vs_lgbm": round(mapd_val, 5) if np.isfinite(mapd_val) else None,
        "lgbm_skill_logloss": round(market_skill_score(lgbm_ll, b_logloss), 5) if np.isfinite(lgbm_ll) else None,
    }


def _evaluate_subset(
    sub_df: pd.DataFrame,
    devig_probs_by_method: dict[str, np.ndarray],
    sub_idx: np.ndarray,
    y_all: np.ndarray,
    y_oh_all: np.ndarray,
    lgbm_probs_all: np.ndarray,
) -> dict[str, Any]:
    """Evaluate all 4 devig methods + LGBM hybrid on a match subset."""
    y_sub = y_all[sub_idx]
    y_oh_sub = y_oh_all[sub_idx]
    lgbm_sub = lgbm_probs_all[sub_idx]
    n_matches = int(sub_idx.size)

    lgbm_ll = multiclass_log_loss(lgbm_sub, y_sub)
    lgbm_rps = ranked_probability_score(lgbm_sub, y_sub, order=("H", "D", "A"))
    lgbm_brier = multiclass_brier_score(lgbm_sub, y_sub)
    lgbm_ece = expected_calibration_error(lgbm_sub, y_sub)

    entropies = np.array([match_entropy_normalized(row) for row in lgbm_sub], dtype=np.float64)

    methods_out: dict[str, Any] = {}
    for method in VALID_DEVIG_METHODS:
        p_mkt = devig_probs_by_method[method][sub_idx]
        m_ll = multiclass_log_loss(p_mkt, y_sub)
        m_rps = ranked_probability_score(p_mkt, y_sub, order=("H", "D", "A"))
        m_brier = multiclass_brier_score(p_mkt, y_sub)
        m_ece = expected_calibration_error(p_mkt, y_sub)

        methods_out[method] = {
            "log_loss": round(m_ll, 5),
            "rps": round(m_rps, 5),
            "brier": round(m_brier, 5),
            "ece": round(m_ece, 5),
            "lgbm_skill_logloss": round(market_skill_score(lgbm_ll, m_ll), 5),
            "lgbm_skill_rps": round(market_skill_score(lgbm_rps, m_rps), 5),
            "mapd_lgbm_vs_market": round(mapd(lgbm_sub, p_mkt), 5),
        }

    # Outcome-level stratification anchored on multiplicative probs (identical buckets across methods)
    p_ref_flat = devig_probs_by_method["multiplicative"][sub_idx].ravel()
    y_flat = y_oh_sub.ravel()
    lgbm_flat = lgbm_sub.ravel()
    strata_masks = {
        "favorites_gt_055": p_ref_flat > 0.55,
        "balanced_025_055": (p_ref_flat >= 0.25) & (p_ref_flat <= 0.55),
        "underdogs_lt_025": p_ref_flat < 0.25,
    }
    stratified: dict[str, dict[str, Any]] = {}
    for s_name, s_mask in strata_masks.items():
        stratified[s_name] = {}
        for method in VALID_DEVIG_METHODS:
            p_flat = devig_probs_by_method[method][sub_idx].ravel()
            stratified[s_name][method] = _binary_stratum_metrics(p_flat, y_flat, lgbm_flat, s_mask)

    return {
        "n_matches": n_matches,
        "mean_overround_close": round(float(sub_df["overround_close"].mean()), 5) if n_matches else None,
        "median_overround_close": round(float(sub_df["overround_close"].median()), 5) if n_matches else None,
        "lgbm_global_hybrid": {
            "log_loss": round(lgbm_ll, 5),
            "rps": round(lgbm_rps, 5),
            "brier": round(lgbm_brier, 5),
            "ece": round(lgbm_ece, 5),
            "mean_entropy_norm": round(float(np.nanmean(entropies)), 5),
        },
        "methods": methods_out,
        "stratified_outcomes": stratified,
    }


def evaluate_devig_benchmark(
    test_preds_path: Path = TEST_PREDS_PATH,
    output_path: Path | None = AUDIT_OUTPUT_PATH,
) -> dict[str, Any]:
    """Run the full v7.1.0 devigging & simultaneous Kelly benchmark."""
    preds = pd.read_parquet(test_preds_path)
    canonical_path = resolve_matches_canonical_path()
    canon_cols = [
        "match_id",
        "overround_open",
        "overround_close",
        "odds_source_close",
        "public_bias_H",
        "public_bias_D",
        "public_bias_A",
    ]
    canon = pd.read_parquet(canonical_path, columns=canon_cols)
    df = preds.merge(canon, on="match_id", how="left", validate="one_to_one")
    df["match_date"] = pd.to_datetime(df["match_date"], utc=True)

    # Enforce Pinnacle cutoff: exclude anomalous post-cutoff pinnacle_close rows (>= 2025-07-23)
    cutoff_ts = pd.Timestamp(PINNACLE_CUTOFF_DATE, tz="UTC")
    is_pre_cutoff = df["match_date"] < cutoff_ts
    is_post_cutoff_clean = (df["match_date"] >= cutoff_ts) & (df["odds_source_close"] != "pinnacle_close")
    is_post_cutoff_pinnacle_excluded = (df["match_date"] >= cutoff_ts) & (df["odds_source_close"] == "pinnacle_close")

    valid_close = (
        (is_pre_cutoff | is_post_cutoff_clean)
        & df["ftr"].isin(["H", "D", "A"])
        & df["overround_close"].notna()
        & (df["overround_close"] > 1.0)
        & df["prob_close_H"].notna()
        & df["prob_close_D"].notna()
        & df["prob_close_A"].notna()
        & df["lgbm_hybrid_prob_H"].notna()
        & df["lgbm_hybrid_prob_D"].notna()
        & df["lgbm_hybrid_prob_A"].notna()
    )

    clean_df = df.loc[valid_close].reset_index(drop=True)
    # Reconstruct exact raw closing decimal odds from stored multiplicative probs * overround_close
    p_close_mult = clean_df[["prob_close_H", "prob_close_D", "prob_close_A"]].to_numpy(dtype=np.float64)
    ovr_close = clean_df["overround_close"].to_numpy(dtype=np.float64)[:, None]
    raw_inv = p_close_mult * ovr_close
    odds_close = 1.0 / raw_inv

    devig_probs_by_method: dict[str, np.ndarray] = {}
    fallback_counts: dict[str, int] = {}
    for method in VALID_DEVIG_METHODS:
        p_mat, fb = devig_matrix(odds_close, method=method)
        devig_probs_by_method[method] = p_mat
        fallback_counts[method] = int(fb)

    y_all = clean_df["ftr"].astype(str).to_numpy()
    y_oh_all = np.column_stack([(y_all == "H").astype(np.float64), (y_all == "D").astype(np.float64), (y_all == "A").astype(np.float64)])
    lgbm_all = clean_df[["lgbm_hybrid_prob_H", "lgbm_hybrid_prob_D", "lgbm_hybrid_prob_A"]].to_numpy(dtype=np.float64)

    idx_all = np.arange(len(clean_df))
    idx_pre_pin = np.where((clean_df["match_date"] < cutoff_ts) & (clean_df["odds_source_close"] == "pinnacle_close"))[0]
    idx_post_avg = np.where((clean_df["match_date"] >= cutoff_ts) & (clean_df["odds_source_close"] == "market_avg_close"))[0]
    idx_top5 = np.where(clean_df["is_top5_eu"] == 1)[0]

    devig_report = {
        "pinnacle_cutoff_date": PINNACLE_CUTOFF_DATE,
        "total_test_rows": int(len(df)),
        "excluded_post_cutoff_pinnacle_rows": int(is_post_cutoff_pinnacle_excluded.sum()),
        "clean_evaluated_rows": int(len(clean_df)),
        "fallback_counts": fallback_counts,
        "global_clean": _evaluate_subset(clean_df, devig_probs_by_method, idx_all, y_all, y_oh_all, lgbm_all),
        "pre_cutoff_pinnacle": _evaluate_subset(clean_df.iloc[idx_pre_pin], devig_probs_by_method, idx_pre_pin, y_all, y_oh_all, lgbm_all),
        "post_cutoff_market_avg": _evaluate_subset(clean_df.iloc[idx_post_avg], devig_probs_by_method, idx_post_avg, y_all, y_oh_all, lgbm_all),
        "top5_eu_clean": _evaluate_subset(clean_df.iloc[idx_top5], devig_probs_by_method, idx_top5, y_all, y_oh_all, lgbm_all),
    }

    # Risk & Simultaneous Kelly backtest on clean open+close matches
    cfg = ValueSanityConfig()
    risk_report = backtest_risk_v71(clean_df, cfg=cfg, model_prefix="lgbm_hybrid_prob")

    payload = {
        "version": "v7.1.0",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "canonical_1x2_order": ["H", "D", "A"],
        "devig_benchmark": devig_report,
        "risk_staking_backtest": risk_report,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return payload


if __name__ == "__main__":
    result = evaluate_devig_benchmark()
    size_kb = AUDIT_OUTPUT_PATH.stat().st_size / 1024.0
    print(f"Saved {AUDIT_OUTPUT_PATH.relative_to(PROJECT_ROOT)} ({size_kb:.2f} KB)")
    g = result["devig_benchmark"]["global_clean"]
    print(f"Global clean n={g['n_matches']} | LGBM LL={g['lgbm_global_hybrid']['log_loss']} RPS={g['lgbm_global_hybrid']['rps']}")
    for m, stats in g["methods"].items():
        print(f"  {m:15s} LL={stats['log_loss']} RPS={stats['rps']} Brier={stats['brier']} ECE={stats['ece']} SkillLL={stats['lgbm_skill_logloss']} MAPD={stats['mapd_lgbm_vs_market']}")
    print("Strata (global clean):")
    for s_name, s_data in g["stratified_outcomes"].items():
        print(f"  [{s_name}]")
        for m, st in s_data.items():
            print(f"    {m:15s} n={st['n_outcomes']} mean_p={st['mean_pred_prob']} hit={st['actual_hit_rate']} bias_pp={st['calibration_bias_pp']:+.4f} LL={st['binary_log_loss']} Brier={st['binary_brier']} ECE={st['ece']}")
    print("Risk Backtest (all value candidates):")
    for row in result["risk_staking_backtest"]["all_value_candidates"]:
        print(f"  {row['strategy']:32s} bets={row['n_bets']} WR={row['win_rate']:.4f} final={row['final_bankroll']:.4f} ROI={row['roi_on_turnover_pct']:+.2f}% MaxDD={row['max_drawdown_pct']:.2f}% Sharpe={row['daily_sharpe']:.4f} MaxSlate={row['max_slate_exposure_pct']:.2f}%")
    print("Risk Backtest (public_bias > 0):")
    for row in result["risk_staking_backtest"]["public_bias_filtered"]:
        print(f"  {row['strategy']:32s} bets={row['n_bets']} WR={row['win_rate']:.4f} final={row['final_bankroll']:.4f} ROI={row['roi_on_turnover_pct']:+.2f}% MaxDD={row['max_drawdown_pct']:.2f}% Sharpe={row['daily_sharpe']:.4f} MaxSlate={row['max_slate_exposure_pct']:.2f}%")
