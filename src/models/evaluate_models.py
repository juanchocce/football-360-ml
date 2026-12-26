"""Unified Out-of-Time Evaluation (2024-2026) & Streamlit-Ready Predictions Export.

Evaluates all Phase 3 models on blind Test (season_start_year >= 2024):
- Uniform & Train-Frequency Baselines
- Sequential Elo Baseline (elo_prob_*)
- Poisson Dixon-Coles (models/poisson_global.joblib)
- LightGBM Global Stats-Only (models/lgbm_global_stats.joblib)
- LightGBM Global Hybrid (models/lgbm_global_hybrid.joblib)
- LightGBM Top-5 xG (models/lgbm_top5_xg.joblib)
- PyTorch HybridNet (models/nn_top5_embeddings.pt)
- Pinnacle Opening & Closing Market Benchmarks

Exports:
- data/processed/test_predictions_2024_2026.parquet (< 3 MB)
- data/interim/phase3_metrics.json
"""

from __future__ import annotations

import json
from src.ingestion.paths import resolve_matches_canonical_path
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
import torch

from src.models.common import (
    INTERIM_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    encode_target,
    evaluate_predictions,
    multiclass_log_loss,
    normalize_simplex,
    temporal_split_masks,
)
from src.models.poisson_baseline import predict_poisson_artifact
from src.models.train_lgbm import (
    apply_league_encoder,
    attach_opening_overround,
    predict_calibrated_lgbm,
)
from src.models.train_neural_net import predict_nn_checkpoint


def simulate_value_roi(
    y_true: np.ndarray,
    model_probs: np.ndarray,
    market_probs: np.ndarray,
    overround: np.ndarray,
    ev_threshold: float = 0.03,
) -> dict[str, Any]:
    """Flat-stake value betting simulation against actual market odds (prob * overround)."""
    valid = (
        np.isfinite(market_probs).all(axis=1)
        & np.isfinite(overround)
        & (overround > 0.95)
        & (market_probs > 0.01).all(axis=1)
    )
    if valid.sum() == 0:
        return {"n_bets": 0, "hit_rate_pct": None, "roi_pct": None, "avg_odds": None}

    y_v = y_true[valid]
    mp = normalize_simplex(model_probs[valid])
    mk = normalize_simplex(market_probs[valid])
    ov = overround[valid][:, None]
    dec_odds = 1.0 / (mk * ov)
    ev = mp * dec_odds - 1.0

    best_cls = np.argmax(ev, axis=1)
    best_ev = ev[np.arange(len(y_v)), best_cls]
    bet_mask = best_ev >= ev_threshold
    n_bets = int(bet_mask.sum())
    if n_bets == 0:
        return {"n_bets": 0, "hit_rate_pct": None, "roi_pct": None, "avg_odds": None}

    chosen_cls = best_cls[bet_mask]
    chosen_odds = dec_odds[bet_mask, chosen_cls]
    wins = (y_v[bet_mask] == chosen_cls).astype(np.float64)
    profits = np.where(wins == 1.0, chosen_odds - 1.0, -1.0)
    return {
        "n_bets": n_bets,
        "hit_rate_pct": round(float(wins.mean() * 100.0), 2),
        "roi_pct": round(float(profits.mean() * 100.0), 2),
        "avg_odds": round(float(chosen_odds.mean()), 3),
    }


def extract_top3_shap_strings(
    artifact: dict[str, Any], df_sub: pd.DataFrame, pred_probs: np.ndarray
) -> list[str]:
    """Compute compact top-3 SHAP drivers per match for the predicted class."""
    df_local = df_sub.copy().reset_index(drop=True)
    if "league_id_cat" not in df_local.columns:
        df_local["league_id_cat"] = apply_league_encoder(df_local["league_code"], artifact["league_encoder"])
    if "overround_open" in artifact["features"] and "overround_open" not in df_local.columns:
        df_local = attach_opening_overround(df_local)

    feats = artifact["features"]
    X = df_local[feats].to_numpy(dtype=np.float32)
    explainer = shap.TreeExplainer(artifact["model"])
    raw_sv = explainer.shap_values(X)
    if isinstance(raw_sv, list):
        sv = np.stack(raw_sv, axis=-1)
    else:
        sv = np.asarray(raw_sv)
        if sv.ndim == 3 and sv.shape[0] == 3 and sv.shape[1] == len(df_local):
            sv = np.transpose(sv, (1, 2, 0))

    pred_cls = np.argmax(pred_probs, axis=1)
    out_strings: list[str] = []
    for i in range(len(df_local)):
        cls_sv = sv[i, :, pred_cls[i]]
        top3 = np.argsort(np.abs(cls_sv))[::-1][:3]
        parts = [f"{feats[j]}:{cls_sv[j]:+.3f}" for j in top3]
        out_strings.append(" | ".join(parts))
    return out_strings


def to_float32_simplex(probs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert 3-class probabilities to float32 preserving exact simplex sum == 1.0."""
    p = normalize_simplex(probs)
    p_h = p[:, 0].astype(np.float32)
    p_d = p[:, 1].astype(np.float32)
    p_a = (1.0 - p_h.astype(np.float64) - p_d.astype(np.float64)).astype(np.float32)
    return p_h, p_d, p_a


def main() -> None:
    t0 = time.perf_counter()

    # Load datasets + display names & overrounds from matches_canonical
    mc_meta = pd.read_parquet(
        resolve_matches_canonical_path(),
        columns=["match_id", "home_team_name", "away_team_name", "overround_open", "overround_close"],
    )
    global_df = pd.read_parquet(PROCESSED_DIR / "features_global_360.parquet").merge(mc_meta, on="match_id", how="left")
    top5_df = pd.read_parquet(PROCESSED_DIR / "features_top5_xg_360.parquet").merge(mc_meta, on="match_id", how="left")

    g_train_m, g_val_m, g_test_m = temporal_split_masks(global_df)
    t5_train_m, t5_val_m, t5_test_m = temporal_split_masks(top5_df)

    g_test = global_df.loc[g_test_m].reset_index(drop=True)
    t5_val = top5_df.loc[t5_val_m].reset_index(drop=True)
    t5_test = top5_df.loc[t5_test_m].reset_index(drop=True)

    y_g_train = encode_target(global_df.loc[g_train_m, "ftr"])
    y_g_test = encode_target(g_test["ftr"])
    y_t5_val = encode_target(t5_val["ftr"])
    y_t5_test = encode_target(t5_test["ftr"])

    # Load all 5 model artifacts
    art_poisson = joblib.load(MODELS_DIR / "poisson_global.joblib")
    art_lgbm_stats = joblib.load(MODELS_DIR / "lgbm_global_stats.joblib")
    art_lgbm_hyb = joblib.load(MODELS_DIR / "lgbm_global_hybrid.joblib")
    art_lgbm_t5 = joblib.load(MODELS_DIR / "lgbm_top5_xg.joblib")
    ckpt_nn_t5 = torch.load(MODELS_DIR / "nn_top5_embeddings.pt", map_location="cpu", weights_only=False)

    # ---- 1) Global Test Predictions (2024-2026) ----
    p_uniform_g = np.full((len(g_test), 3), 1.0 / 3.0, dtype=np.float64)
    freq_prior = np.bincount(y_g_train, minlength=3).astype(np.float64) / len(y_g_train)
    p_freq_g = np.tile(freq_prior, (len(g_test), 1))

    p_elo_g = normalize_simplex(g_test[["elo_prob_H", "elo_prob_D", "elo_prob_A"]].to_numpy(dtype=np.float64))
    pois_out_g = predict_poisson_artifact(art_poisson, g_test)
    p_pois_g = pois_out_g["probs_1x2"]
    p_lgbm_stats_g = predict_calibrated_lgbm(art_lgbm_stats, g_test)
    p_lgbm_hyb_g = predict_calibrated_lgbm(art_lgbm_hyb, g_test)

    # Market subsets on Global Test
    has_close_g = g_test[["prob_close_H", "prob_close_D", "prob_close_A"]].notna().all(axis=1).to_numpy()
    p_close_g = g_test[["prob_close_H", "prob_close_D", "prob_close_A"]].to_numpy(dtype=np.float64)
    ov_close_g = g_test["overround_close"].to_numpy(dtype=np.float64)

    has_open_g = g_test[["prob_open_H", "prob_open_D", "prob_open_A"]].notna().all(axis=1).to_numpy()
    p_open_g = g_test[["prob_open_H", "prob_open_D", "prob_open_A"]].to_numpy(dtype=np.float64)
    ov_open_g = g_test["overround_open"].to_numpy(dtype=np.float64)

    global_eval = {
        "full_test_2024_2026": {
            "uniform_baseline": evaluate_predictions(y_g_test, p_uniform_g),
            "frequency_baseline": evaluate_predictions(y_g_test, p_freq_g),
            "elo_sequential": evaluate_predictions(y_g_test, p_elo_g),
            "poisson_dixon_coles": evaluate_predictions(y_g_test, p_pois_g),
            "lgbm_global_stats": evaluate_predictions(y_g_test, p_lgbm_stats_g),
            "lgbm_global_hybrid": evaluate_predictions(y_g_test, p_lgbm_hyb_g),
        },
        "closing_odds_subset_comparison": {
            "n_matches": int(has_close_g.sum()),
            "elo_sequential": evaluate_predictions(y_g_test[has_close_g], p_elo_g[has_close_g]),
            "poisson_dixon_coles": evaluate_predictions(y_g_test[has_close_g], p_pois_g[has_close_g]),
            "lgbm_global_stats": evaluate_predictions(y_g_test[has_close_g], p_lgbm_stats_g[has_close_g]),
            "lgbm_global_hybrid": evaluate_predictions(y_g_test[has_close_g], p_lgbm_hyb_g[has_close_g]),
            "pinnacle_closing_benchmark": evaluate_predictions(y_g_test[has_close_g], p_close_g[has_close_g]),
        },
        "opening_odds_subset_comparison": {
            "n_matches": int(has_open_g.sum()),
            "lgbm_global_stats": evaluate_predictions(y_g_test[has_open_g], p_lgbm_stats_g[has_open_g]),
            "lgbm_global_hybrid": evaluate_predictions(y_g_test[has_open_g], p_lgbm_hyb_g[has_open_g]),
            "pinnacle_opening_benchmark": evaluate_predictions(y_g_test[has_open_g], p_open_g[has_open_g]),
            "pinnacle_closing_on_open_subset": evaluate_predictions(y_g_test[has_open_g], p_close_g[has_open_g]),
        },
        "roi_simulation_ev_ge_3pct": {
            "lgbm_stats_vs_open": simulate_value_roi(y_g_test, p_lgbm_stats_g, p_open_g, ov_open_g, 0.03),
            "lgbm_hybrid_vs_open": simulate_value_roi(y_g_test, p_lgbm_hyb_g, p_open_g, ov_open_g, 0.03),
            "lgbm_hybrid_vs_close": simulate_value_roi(y_g_test, p_lgbm_hyb_g, p_close_g, ov_close_g, 0.03),
            "poisson_vs_close": simulate_value_roi(y_g_test, p_pois_g, p_close_g, ov_close_g, 0.03),
        },
    }

    # ---- 2) Top-5 EU xG Test Predictions (2024-2025) ----
    p_elo_t5 = normalize_simplex(t5_test[["elo_prob_H", "elo_prob_D", "elo_prob_A"]].to_numpy(dtype=np.float64))
    p_pois_t5 = predict_poisson_artifact(art_poisson, t5_test)["probs_1x2"]
    p_lgbm_stats_t5 = predict_calibrated_lgbm(art_lgbm_stats, t5_test)
    p_lgbm_hyb_t5 = predict_calibrated_lgbm(art_lgbm_hyb, t5_test)
    p_lgbm_xg_t5 = predict_calibrated_lgbm(art_lgbm_t5, t5_test)
    p_nn_t5 = predict_nn_checkpoint(ckpt_nn_t5, t5_test)

    # Optimize blend weight w*lgbm_top5 + (1-w)*nn_top5 strictly on Val (2023)
    p_lgbm_val_t5 = predict_calibrated_lgbm(art_lgbm_t5, t5_val)
    p_nn_val_t5 = predict_nn_checkpoint(ckpt_nn_t5, t5_val)
    best_w, best_ens_ll = 0.5, float("inf")
    for w in np.linspace(0.0, 1.0, 21):
        ll = multiclass_log_loss(y_t5_val, w * p_lgbm_val_t5 + (1.0 - w) * p_nn_val_t5)
        if ll < best_ens_ll:
            best_ens_ll = ll
            best_w = float(w)
    p_ens_t5 = normalize_simplex(best_w * p_lgbm_xg_t5 + (1.0 - best_w) * p_nn_t5)

    p_open_t5 = t5_test[["prob_open_H", "prob_open_D", "prob_open_A"]].to_numpy(dtype=np.float64)
    p_close_t5 = t5_test[["prob_close_H", "prob_close_D", "prob_close_A"]].to_numpy(dtype=np.float64)
    ov_open_t5 = t5_test["overround_open"].to_numpy(dtype=np.float64)
    ov_close_t5 = t5_test["overround_close"].to_numpy(dtype=np.float64)
    has_mkt_t5 = np.isfinite(p_open_t5).all(axis=1) & np.isfinite(p_close_t5).all(axis=1)

    top5_eval = {
        "n_matches_2024_2025": int(len(t5_test)),
        "ensemble_val_weight_lgbm": round(best_w, 2),
        "models": {
            "elo_sequential": evaluate_predictions(y_t5_test, p_elo_t5),
            "poisson_dixon_coles": evaluate_predictions(y_t5_test, p_pois_t5),
            "lgbm_global_stats": evaluate_predictions(y_t5_test, p_lgbm_stats_t5),
            "lgbm_global_hybrid": evaluate_predictions(y_t5_test, p_lgbm_hyb_t5),
            "lgbm_top5_xg": evaluate_predictions(y_t5_test, p_lgbm_xg_t5),
            "nn_top5_embeddings": evaluate_predictions(y_t5_test, p_nn_t5),
            "ensemble_lgbm_nn_top5": evaluate_predictions(y_t5_test, p_ens_t5),
            "pinnacle_opening_benchmark": evaluate_predictions(y_t5_test[has_mkt_t5], p_open_t5[has_mkt_t5]),
            "pinnacle_closing_benchmark": evaluate_predictions(y_t5_test[has_mkt_t5], p_close_t5[has_mkt_t5]),
        },
        "roi_simulation_ev_ge_3pct": {
            "lgbm_top5_xg_vs_open": simulate_value_roi(y_t5_test, p_lgbm_xg_t5, p_open_t5, ov_open_t5, 0.03),
            "nn_top5_vs_open": simulate_value_roi(y_t5_test, p_nn_t5, p_open_t5, ov_open_t5, 0.03),
            "ensemble_top5_vs_open": simulate_value_roi(y_t5_test, p_ens_t5, p_open_t5, ov_open_t5, 0.03),
            "ensemble_top5_vs_close": simulate_value_roi(y_t5_test, p_ens_t5, p_close_t5, ov_close_t5, 0.03),
        },
    }

    # ---- 3) Export compact test_predictions_2024_2026.parquet (< 3 MB) ----
    shap_global_strs = extract_top3_shap_strings(art_lgbm_hyb, g_test, p_lgbm_hyb_g)
    shap_t5_strs = extract_top3_shap_strings(art_lgbm_t5, t5_test, p_lgbm_xg_t5)

    ph_elo, pd_elo, pa_elo = to_float32_simplex(p_elo_g)
    ph_poi, pd_poi, pa_poi = to_float32_simplex(p_pois_g)
    ph_ls, pd_ls, pa_ls = to_float32_simplex(p_lgbm_stats_g)
    ph_lh, pd_lh, pa_lh = to_float32_simplex(p_lgbm_hyb_g)

    pred_df = pd.DataFrame({
        "match_id": g_test["match_id"].astype("string"),
        "match_date": g_test["match_date"],
        "league_code": g_test["league_code"].astype("string"),
        "season_start_year": g_test["season_start_year"].astype("int16"),
        "is_top5_eu": g_test["is_top5_eu"].astype("bool"),
        "home_team_id": g_test["home_team_id"].astype("string"),
        "away_team_id": g_test["away_team_id"].astype("string"),
        "home_team_name": g_test["home_team_name"].astype("string"),
        "away_team_name": g_test["away_team_name"].astype("string"),
        "home_goals": g_test["home_goals"].astype("int16"),
        "away_goals": g_test["away_goals"].astype("int16"),
        "ftr": g_test["ftr"].astype("string"),
        "prob_open_H": g_test["prob_open_H"].astype("float32"),
        "prob_open_D": g_test["prob_open_D"].astype("float32"),
        "prob_open_A": g_test["prob_open_A"].astype("float32"),
        "prob_close_H": g_test["prob_close_H"].astype("float32"),
        "prob_close_D": g_test["prob_close_D"].astype("float32"),
        "prob_close_A": g_test["prob_close_A"].astype("float32"),
        "prob_over25_close": g_test["prob_over25_close"].astype("float32"),
        "elo_prob_H": ph_elo,
        "elo_prob_D": pd_elo,
        "elo_prob_A": pa_elo,
        "poisson_prob_H": ph_poi,
        "poisson_prob_D": pd_poi,
        "poisson_prob_A": pa_poi,
        "poisson_prob_over25": pois_out_g["prob_over25"].astype("float32"),
        "poisson_prob_btts": pois_out_g["prob_btts"].astype("float32"),
        "lgbm_stats_prob_H": ph_ls,
        "lgbm_stats_prob_D": pd_ls,
        "lgbm_stats_prob_A": pa_ls,
        "lgbm_hybrid_prob_H": ph_lh,
        "lgbm_hybrid_prob_D": pd_lh,
        "lgbm_hybrid_prob_A": pa_lh,
        "top3_shap_drivers": pd.Series(shap_global_strs, dtype="string"),
    })

    # Attach Top-5 xG + NN + Ensemble probabilities & prefer Top-5 SHAP drivers where available
    ph_t5, pd_t5, pa_t5 = to_float32_simplex(p_lgbm_xg_t5)
    ph_nn, pd_nn, pa_nn = to_float32_simplex(p_nn_t5)
    ph_en, pd_en, pa_en = to_float32_simplex(p_ens_t5)

    t5_attach = pd.DataFrame({
        "match_id": t5_test["match_id"].astype("string"),
        "lgbm_top5_prob_H": ph_t5,
        "lgbm_top5_prob_D": pd_t5,
        "lgbm_top5_prob_A": pa_t5,
        "nn_top5_prob_H": ph_nn,
        "nn_top5_prob_D": pd_nn,
        "nn_top5_prob_A": pa_nn,
        "ens_top5_prob_H": ph_en,
        "ens_top5_prob_D": pd_en,
        "ens_top5_prob_A": pa_en,
        "top5_shap_drivers": pd.Series(shap_t5_strs, dtype="string"),
    })
    pred_df = pred_df.merge(t5_attach, on="match_id", how="left")
    pred_df["top3_shap_drivers"] = pred_df["top5_shap_drivers"].fillna(pred_df["top3_shap_drivers"]).astype("string")
    pred_df = pred_df.drop(columns=["top5_shap_drivers"])

    pred_path = PROCESSED_DIR / "test_predictions_2024_2026.parquet"
    pred_df.to_parquet(pred_path, index=False, compression="zstd", compression_level=9)

    # ---- 4) Consolidate Phase 3 metrics & storage audit ----
    poisson_m = json.loads((INTERIM_DIR / "poisson_metrics.json").read_text(encoding="utf-8"))
    lgbm_m = json.loads((INTERIM_DIR / "lgbm_metrics.json").read_text(encoding="utf-8"))
    nn_m = json.loads((INTERIM_DIR / "nn_metrics.json").read_text(encoding="utf-8"))
    shap_m = json.loads((INTERIM_DIR / "shap_summary.json").read_text(encoding="utf-8"))

    proc_files = {p.name: round(p.stat().st_size / (1024 * 1024), 3) for p in sorted(PROCESSED_DIR.glob("*.parquet"))}
    model_files = {p.name: round(p.stat().st_size / (1024 * 1024), 4) for p in sorted(MODELS_DIR.iterdir()) if p.is_file()}
    total_proc_mb = round(sum(proc_files.values()), 2)
    total_models_mb = round(sum(model_files.values()), 4)
    total_combined_mb = round(total_proc_mb + total_models_mb, 2)

    phase3_summary = {
        "eval_elapsed_seconds": round(time.perf_counter() - t0, 2),
        "storage_audit_mb": {
            "data_processed_files": proc_files,
            "models_files": model_files,
            "data_processed_total_mb": total_proc_mb,
            "models_total_mb": total_models_mb,
            "combined_total_mb": total_combined_mb,
        },
        "test_predictions_parquet": {
            "rows": int(len(pred_df)),
            "cols": int(len(pred_df.columns)),
            "size_mb": round(pred_path.stat().st_size / (1024 * 1024), 3),
        },
        "global_test_evaluation": global_eval,
        "top5_xg_test_evaluation": top5_eval,
        "training_details": {
            "poisson": poisson_m,
            "lgbm": lgbm_m,
            "neural_net": nn_m,
        },
        "shap_top10_global_hybrid": shap_m["lgbm_global_hybrid"]["top20_global_features"][:10],
        "shap_top10_top5_xg": shap_m["lgbm_top5_xg"]["top20_global_features"][:10],
    }

    (INTERIM_DIR / "phase3_metrics.json").write_text(json.dumps(phase3_summary, indent=2), encoding="utf-8")
    print(f"Exported {pred_path.name}: {pred_df.shape} ({phase3_summary['test_predictions_parquet']['size_mb']} MB)")
    print(f"Storage: data/processed={total_proc_mb} MB + models={total_models_mb} MB = {total_combined_mb} MB")


if __name__ == "__main__":
    main()
