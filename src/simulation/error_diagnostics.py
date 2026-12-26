"""Forensic Error Diagnostics, Top-25 Upsets, Team Residuals & Cold-Start (<UNK>) Audit.

Analyzes Test Out-of-Time (2024-2026) predictions of lgbm_global_hybrid,
lgbm_top5_xg, and nn_top5_embeddings.

Outputs:
- data/processed/error_diagnostics.parquet (< 0.5 MB)
- data/interim/phase4_metrics.json (consolidated Phase 4 metrics + storage audit)
"""

from __future__ import annotations

import json
from src.ingestion.paths import resolve_matches_canonical_path
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.common import (
    INTERIM_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    encode_target,
    evaluate_predictions,
)


COLD_START_TEAMS = {
    "ENG_ipswich", "ENG_sunderland", "ESP_real_oviedo",
    "FRA_le_havre", "FRA_paris_fc",
    "GER_fc_heidenheim", "GER_holstein_kiel", "GER_st_pauli",
    "ITA_como", "ITA_pisa",
}


def compute_top25_upsets(df: pd.DataFrame) -> pd.DataFrame:
    """Identify the 25 highest individual Log-Loss upsets in Test (2024-2026)."""
    y = encode_target(df["ftr"])
    probs = df[["lgbm_hybrid_prob_H", "lgbm_hybrid_prob_D", "lgbm_hybrid_prob_A"]].to_numpy(dtype=np.float64)
    p_actual = np.clip(probs[np.arange(len(df)), y], 1e-6, 1.0)
    ind_ll = -np.log(p_actual)
    fav_prob = np.max(probs, axis=1)

    tmp = df.copy()
    tmp["individual_log_loss"] = np.round(ind_ll, 4).astype(np.float32)
    tmp["fav_prob"] = np.round(fav_prob, 4).astype(np.float32)
    tmp["actual_outcome_prob"] = np.round(p_actual, 4).astype(np.float32)
    tmp["xg_diff"] = np.round(tmp["home_xg"] - tmp["away_xg"], 4).astype(np.float32)

    upsets = (
        tmp.sort_values("individual_log_loss", ascending=False)
        .head(25)
        .reset_index(drop=True)
    )
    cols = [
        "match_id", "match_date", "league_code", "season_start_year",
        "home_team_name", "away_team_name", "home_goals", "away_goals", "ftr",
        "fav_prob", "actual_outcome_prob", "individual_log_loss",
        "lgbm_hybrid_prob_H", "lgbm_hybrid_prob_D", "lgbm_hybrid_prob_A",
        "prob_open_H", "prob_close_H", "home_xg", "away_xg", "xg_diff",
        "top3_shap_drivers",
    ]
    out = upsets[cols].copy()
    out["diagnostic_type"] = "upset_top25"
    return out


def compute_team_expected_points_residuals(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Rank most underestimated and overestimated clubs in Test (2024-2026, >= 20 matches)."""
    h_pts = np.where(df["ftr"] == "H", 3.0, np.where(df["ftr"] == "D", 1.0, 0.0))
    a_pts = np.where(df["ftr"] == "A", 3.0, np.where(df["ftr"] == "D", 1.0, 0.0))
    h_xpts = 3.0 * df["lgbm_hybrid_prob_H"].to_numpy(dtype=np.float64) + df["lgbm_hybrid_prob_D"].to_numpy(dtype=np.float64)
    a_xpts = 3.0 * df["lgbm_hybrid_prob_A"].to_numpy(dtype=np.float64) + df["lgbm_hybrid_prob_D"].to_numpy(dtype=np.float64)

    h_df = pd.DataFrame({
        "team_id": df["home_team_id"],
        "team_name": df["home_team_name"],
        "league_code": df["league_code"],
        "actual_pts": h_pts,
        "exp_pts": h_xpts,
    })
    a_df = pd.DataFrame({
        "team_id": df["away_team_id"],
        "team_name": df["away_team_name"],
        "league_code": df["league_code"],
        "actual_pts": a_pts,
        "exp_pts": a_xpts,
    })
    stacked = pd.concat([h_df, a_df], ignore_index=True)
    agg = (
        stacked.groupby(["team_id", "league_code"], as_index=False)
        .agg(
            team_name=("team_name", "first"),
            matches=("actual_pts", "count"),
            actual_pts=("actual_pts", "sum"),
            exp_pts=("exp_pts", "sum"),
        )
    )
    agg = agg[agg["matches"] >= 20].copy()
    agg["pts_diff"] = np.round(agg["actual_pts"] - agg["exp_pts"], 2).astype(np.float32)
    agg["pts_diff_per_match"] = np.round(agg["pts_diff"] / agg["matches"], 4).astype(np.float32)
    agg["exp_pts"] = np.round(agg["exp_pts"], 2).astype(np.float32)
    agg["actual_pts"] = agg["actual_pts"].astype(np.int16)
    agg["matches"] = agg["matches"].astype(np.int16)

    underest = agg.sort_values("pts_diff", ascending=False).head(15).copy()
    underest["diagnostic_type"] = "team_underestimated_top15"
    overest = agg.sort_values("pts_diff", ascending=True).head(15).copy()
    overest["diagnostic_type"] = "team_overestimated_top15"

    summary = {
        "n_teams_ge20_matches": int(len(agg)),
        "top5_underestimated": underest.head(5)[["team_name", "league_code", "matches", "actual_pts", "exp_pts", "pts_diff"]].to_dict(orient="records"),
        "top5_overestimated": overest.head(5)[["team_name", "league_code", "matches", "actual_pts", "exp_pts", "pts_diff"]].to_dict(orient="records"),
    }
    return pd.concat([underest, overest], ignore_index=True), summary


def compute_cold_start_audit(df: pd.DataFrame) -> dict[str, Any]:
    """Compare Top-5 models on matches involving <UNK> newly promoted clubs vs seen clubs."""
    t5 = df[df["lgbm_top5_prob_H"].notna()].copy()
    is_cold = t5["home_team_id"].isin(COLD_START_TEAMS) | t5["away_team_id"].isin(COLD_START_TEAMS)

    out: dict[str, Any] = {
        "n_top5_test_total": int(len(t5)),
        "n_matches_with_cold_start_team": int(is_cold.sum()),
        "n_matches_established_teams_only": int((~is_cold).sum()),
        "models": {},
    }
    model_specs = [
        ("lgbm_global_hybrid", ["lgbm_hybrid_prob_H", "lgbm_hybrid_prob_D", "lgbm_hybrid_prob_A"]),
        ("lgbm_top5_xg", ["lgbm_top5_prob_H", "lgbm_top5_prob_D", "lgbm_top5_prob_A"]),
        ("nn_top5_embeddings", ["nn_top5_prob_H", "nn_top5_prob_D", "nn_top5_prob_A"]),
    ]
    for label, cols in model_specs:
        y_cold = encode_target(t5.loc[is_cold, "ftr"])
        p_cold = t5.loc[is_cold, cols].to_numpy(dtype=np.float64)
        y_est = encode_target(t5.loc[~is_cold, "ftr"])
        p_est = t5.loc[~is_cold, cols].to_numpy(dtype=np.float64)
        m_cold = evaluate_predictions(y_cold, p_cold)
        m_est = evaluate_predictions(y_est, p_est)
        out["models"][label] = {
            "cold_start_unk": m_cold,
            "established_teams": m_est,
            "log_loss_gap_cold_minus_est": round(m_cold["log_loss"] - m_est["log_loss"], 5),
        }
    return out


def main() -> None:
    t0 = time.perf_counter()
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    preds = pd.read_parquet(PROCESSED_DIR / "test_predictions_2024_2026.parquet")
    mc_xg = pd.read_parquet(resolve_matches_canonical_path(), columns=["match_id", "home_xg", "away_xg"])
    df = preds.merge(mc_xg, on="match_id", how="left")

    upsets_df = compute_top25_upsets(df)
    team_res_df, team_summary = compute_team_expected_points_residuals(df)
    cold_start = compute_cold_start_audit(df)

    # Save compact unified diagnostic table (Top 25 upsets + Top 30 team residuals = 55 rows)
    diag_df = pd.concat([upsets_df, team_res_df], ignore_index=True)
    diag_path = PROCESSED_DIR / "error_diagnostics.parquet"
    diag_df.to_parquet(diag_path, index=False, compression="zstd", compression_level=9)

    # Consolidate Phase 4 metrics + complete storage audit
    mc_m = json.loads((INTERIM_DIR / "mc_metrics.json").read_text(encoding="utf-8"))
    pr_m = json.loads((INTERIM_DIR / "prescriptive_metrics.json").read_text(encoding="utf-8"))

    proc_files = {p.name: round(p.stat().st_size / (1024 * 1024), 4) for p in sorted(PROCESSED_DIR.glob("*.parquet"))}
    model_files = {p.name: round(p.stat().st_size / (1024 * 1024), 4) for p in sorted(MODELS_DIR.iterdir()) if p.is_file()}
    phase4_new_mb = round(
        proc_files.get("mc_season_simulations.parquet", 0.0)
        + proc_files.get("prescriptive_backtest.parquet", 0.0)
        + proc_files.get("error_diagnostics.parquet", 0.0),
        4,
    )
    total_proc_mb = round(sum(proc_files.values()), 2)
    total_models_mb = round(sum(model_files.values()), 4)
    total_combined_mb = round(total_proc_mb + total_models_mb, 2)

    top5_upsets_preview = upsets_df.head(5)[
        ["match_date", "league_code", "home_team_name", "away_team_name", "home_goals", "away_goals", "ftr", "fav_prob", "individual_log_loss", "xg_diff", "top3_shap_drivers"]
    ].copy()
    top5_upsets_preview["match_date"] = top5_upsets_preview["match_date"].astype(str).str[:10]

    phase4_summary = {
        "elapsed_seconds_diagnostics": round(time.perf_counter() - t0, 2),
        "storage_audit_mb": {
            "phase4_new_parquets_mb": phase4_new_mb,
            "data_processed_total_mb": total_proc_mb,
            "models_total_mb": total_models_mb,
            "combined_total_mb": total_combined_mb,
            "data_processed_files": proc_files,
        },
        "monte_carlo_summary": mc_m,
        "prescriptive_clv_kelly": pr_m,
        "error_diagnostics_summary": {
            "top25_upsets_mean_log_loss": round(float(upsets_df["individual_log_loss"].mean()), 4),
            "top25_upsets_max_log_loss": round(float(upsets_df["individual_log_loss"].max()), 4),
            "top5_upsets_preview": top5_upsets_preview.to_dict(orient="records"),
            "team_residuals": team_summary,
            "cold_start_unk_audit": cold_start,
            "parquet_size_mb": round(diag_path.stat().st_size / (1024 * 1024), 4),
        },
    }
    (INTERIM_DIR / "phase4_metrics.json").write_text(json.dumps(phase4_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Error diagnostics saved ({phase4_summary['error_diagnostics_summary']['parquet_size_mb']} MB)")
    print(f"Phase 4 new parquets: {phase4_new_mb} MB | Combined data/processed + models: {total_combined_mb} MB")


if __name__ == "__main__":
    main()
