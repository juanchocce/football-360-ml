"""Architecture 2: Calibrated LightGBM (Global Stats, Global Hybrid, Top-5 xG) + SHAP.

Strict anti-leakage temporal splits:
- Train: season_start_year <= 2022
- Validation & Calibration: season_start_year == 2023
- Blind Out-of-Time Test: season_start_year >= 2024

Outputs:
- models/lgbm_global_stats.joblib
- models/lgbm_global_hybrid.joblib
- models/lgbm_top5_xg.joblib
- data/interim/lgbm_metrics.json
- data/interim/shap_summary.json
"""

from __future__ import annotations

import json
from src.ingestion.paths import resolve_matches_canonical_path
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.special import softmax
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from src.models.common import (
    CLASS_NAMES,
    INTERIM_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    assert_no_leakage_features,
    encode_target,
    evaluate_predictions,
    fit_temperature_scaling,
    multiclass_log_loss,
    normalize_simplex,
    temporal_split_masks,
)


GLOBAL_STATS_FEATURES = [
    "league_id_cat",
    "elo_home_pre", "elo_away_pre", "elo_diff_pre",
    "elo_prob_H", "elo_prob_D", "elo_prob_A",
    "H_rest_days", "A_rest_days", "rest_days_diff",
    "H_matches_last_14d", "A_matches_last_14d", "congestion_diff_14d",
    "H_season_matches_pre", "A_season_matches_pre",
    "H_season_pts_pre", "A_season_pts_pre",
    "H_season_gd_pre", "A_season_gd_pre",
    "H_season_ppg_pre", "A_season_ppg_pre", "ppg_diff_pre",
    "H_season_progress", "A_season_progress",
    "H_gf_ewm5", "H_ga_ewm5", "H_gf_ewm10", "H_ga_ewm10",
    "A_gf_ewm5", "A_ga_ewm5", "A_gf_ewm10", "A_ga_ewm10",
    "H_ppg_ewm5", "H_ppg_ewm10", "A_ppg_ewm5", "A_ppg_ewm10",
    "H_shots_ewm5", "H_sot_ewm5", "H_shots_ewm10", "H_sot_ewm10",
    "A_shots_ewm5", "A_sot_ewm5", "A_shots_ewm10", "A_sot_ewm10",
    "H_conv_ratio_ewm5", "A_conv_ratio_ewm5",
    "H_corners_ewm5", "H_corners_ewm10", "A_corners_ewm5", "A_corners_ewm10",
    "H_cards_ewm5", "H_cards_ewm10", "A_cards_ewm5", "A_cards_ewm10",
    "H_venue_gf_ewm5", "H_venue_ga_ewm5", "H_venue_ppg_ewm5",
    "A_venue_gf_ewm5", "A_venue_ga_ewm5", "A_venue_ppg_ewm5",
    "sot_ewm5_diff", "venue_ppg_diff", "gf_ewm5_diff", "ga_ewm5_diff",
    "referee_cards_avg_pre", "referee_home_win_rate_pre",
]

OPENING_MARKET_FEATURES = [
    "prob_open_H", "prob_open_D", "prob_open_A",
    "overround_open", "prob_avg_open_H",
    "public_bias_H", "public_bias_D", "public_bias_A",
]

TOP5_XG_EXTRA_FEATURES = [
    "H_xg_ewm5", "H_xga_ewm5", "H_xg_ewm10", "H_xga_ewm10",
    "A_xg_ewm5", "A_xga_ewm5", "A_xg_ewm10", "A_xga_ewm10",
    "H_npxg_ewm5", "H_npxga_ewm5", "H_npxgd_ewm5",
    "A_npxg_ewm5", "A_npxga_ewm5", "A_npxgd_ewm5",
    "H_ppda_ewm5", "H_ppda_ewm10", "A_ppda_ewm5", "A_ppda_ewm10",
    "H_deep_ewm5", "H_deep_allowed_ewm5", "A_deep_ewm5", "A_deep_allowed_ewm5",
    "H_luck_index_5", "A_luck_index_5",
    "H_squad_minutes_hhi_5", "A_squad_minutes_hhi_5",
    "H_top2_players_xg_share_5", "A_top2_players_xg_share_5",
    "H_starters_retention_prev", "A_starters_retention_prev",
    "xg_ewm5_diff", "npxgd_ewm5_diff", "ppda_ewm5_diff", "luck_index_5_diff",
]


def attach_opening_overround(df: pd.DataFrame) -> pd.DataFrame:
    """Attach strictly pre-match opening Pinnacle overround from matches_canonical.parquet."""
    mc = pd.read_parquet(resolve_matches_canonical_path(), columns=["match_id", "overround_open"])
    mc["overround_open"] = mc["overround_open"].astype("float32")
    return df.merge(mc, on="match_id", how="left")


def fit_league_encoder(train_leagues: pd.Series) -> dict[str, int]:
    uniq = sorted(train_leagues.astype(str).unique().tolist())
    return {lg: idx for idx, lg in enumerate(uniq)}


def apply_league_encoder(series: pd.Series, mapping: dict[str, int]) -> np.ndarray:
    return series.astype(str).map(mapping).fillna(-1).astype(np.int16).to_numpy()


def calibrate_multiclass_val(
    raw_logits_val: np.ndarray,
    raw_probs_val: np.ndarray,
    y_val: np.ndarray,
) -> dict[str, Any]:
    """Compare raw, temperature scaling, sigmoid (Platt), and isotonic calibration strictly on Val (2023)."""
    candidates: dict[str, tuple[float, dict[str, Any]]] = {}

    # 1) Raw
    ll_raw = multiclass_log_loss(y_val, raw_probs_val)
    candidates["raw"] = (ll_raw, {"method": "raw"})

    # 2) Temperature Scaling on logits
    temp = fit_temperature_scaling(raw_logits_val, y_val)
    p_temp = softmax(raw_logits_val / temp, axis=1)
    candidates["temperature"] = (multiclass_log_loss(y_val, p_temp), {"method": "temperature", "temperature": temp})

    # 3) Multiclass Sigmoid (Logistic recalibration on logits)
    lr = LogisticRegression(C=10.0, max_iter=500)
    lr.fit(raw_logits_val, y_val)
    p_sig = lr.predict_proba(raw_logits_val)
    candidates["sigmoid"] = (multiclass_log_loss(y_val, p_sig), {"method": "sigmoid", "calibrator": lr})

    # 4) One-vs-Rest Isotonic Regression + renormalization
    iso_models = []
    iso_probs = np.zeros_like(raw_probs_val, dtype=np.float64)
    for c in range(3):
        iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
        iso.fit(raw_probs_val[:, c], (y_val == c).astype(np.float64))
        iso_probs[:, c] = iso.predict(raw_probs_val[:, c])
        iso_models.append(iso)
    iso_probs = normalize_simplex(iso_probs)
    candidates["isotonic"] = (multiclass_log_loss(y_val, iso_probs), {"method": "isotonic", "calibrators": iso_models})

    best_name = min(candidates, key=lambda k: candidates[k][0])
    best_cfg = candidates[best_name][1]
    best_cfg["val_candidates_log_loss"] = {k: round(v[0], 5) for k, v in candidates.items()}
    return best_cfg


def predict_calibrated_lgbm(artifact: dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    df_local = df.copy()
    if "league_id_cat" not in df_local.columns:
        df_local["league_id_cat"] = apply_league_encoder(df_local["league_code"], artifact["league_encoder"])
    if "overround_open" in artifact["features"] and "overround_open" not in df_local.columns:
        df_local = attach_opening_overround(df_local)

    X = df_local[artifact["features"]].to_numpy(dtype=np.float32)
    model: lgb.LGBMClassifier = artifact["model"]
    raw_logits = model.predict(X, raw_score=True)
    raw_probs = model.predict_proba(X)

    cal = artifact["calibration"]
    method = cal["method"]
    if method == "temperature":
        return normalize_simplex(softmax(raw_logits / float(cal["temperature"]), axis=1))
    if method == "sigmoid":
        return normalize_simplex(cal["calibrator"].predict_proba(raw_logits))
    if method == "isotonic":
        p = np.column_stack([cal["calibrators"][c].predict(raw_probs[:, c]) for c in range(3)])
        return normalize_simplex(p)
    return normalize_simplex(raw_probs)


def train_one_lgbm(
    df: pd.DataFrame,
    features: list[str],
    model_name: str,
    save_path: Path,
    min_child_samples: int = 50,
    n_estimators: int = 350,
) -> tuple[dict[str, Any], dict[str, Any]]:
    assert_no_leakage_features(features)
    train_mask, val_mask, test_mask = temporal_split_masks(df)
    y = encode_target(df["ftr"])

    league_enc = fit_league_encoder(df.loc[train_mask, "league_code"])
    df = df.copy()
    df["league_id_cat"] = apply_league_encoder(df["league_code"], league_enc)

    X_train = df.loc[train_mask, features].to_numpy(dtype=np.float32)
    y_train = y[train_mask]
    X_val = df.loc[val_mask, features].to_numpy(dtype=np.float32)
    y_val = y[val_mask]
    X_test = df.loc[test_mask, features].to_numpy(dtype=np.float32)
    y_test = y[test_mask]

    clf = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        max_depth=5,
        num_leaves=23,
        n_estimators=n_estimators,
        learning_rate=0.04,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        min_child_samples=min_child_samples,
        reg_alpha=0.5,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    clf.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )

    val_logits = clf.predict(X_val, raw_score=True)
    val_raw_probs = clf.predict_proba(X_val)
    cal_cfg = calibrate_multiclass_val(val_logits, val_raw_probs, y_val)

    artifact = {
        "name": model_name,
        "features": features,
        "league_encoder": league_enc,
        "model": clf,
        "calibration": cal_cfg,
        "best_iteration": int(clf.best_iteration_ or n_estimators),
    }
    joblib.dump(artifact, save_path, compress=("xz", 3))

    splits_metrics = {}
    for sname, mask in [("train", train_mask), ("val", val_mask), ("test", test_mask)]:
        p = predict_calibrated_lgbm(artifact, df.loc[mask])
        splits_metrics[sname] = evaluate_predictions(y[mask], p)

    info = {
        "name": model_name,
        "n_features": len(features),
        "features": features,
        "best_iteration": artifact["best_iteration"],
        "calibration_method": cal_cfg["method"],
        "val_calibration_candidates_log_loss": cal_cfg["val_candidates_log_loss"],
        "artifact_mb": round(save_path.stat().st_size / (1024 * 1024), 4),
        "splits": splits_metrics,
    }
    return artifact, info


def compute_shap_report(
    artifact: dict[str, Any],
    df_test: pd.DataFrame,
    max_rows: int = 4000,
) -> dict[str, Any]:
    """Compute global mean |SHAP| ranking and 5 witness test cases using TreeExplainer."""
    df_local = df_test.copy().reset_index(drop=True)
    if "league_id_cat" not in df_local.columns:
        df_local["league_id_cat"] = apply_league_encoder(df_local["league_code"], artifact["league_encoder"])
    if "overround_open" in artifact["features"] and "overround_open" not in df_local.columns:
        df_local = attach_opening_overround(df_local)

    if len(df_local) > max_rows:
        rng = np.random.default_rng(42)
        idx = np.sort(rng.choice(len(df_local), size=max_rows, replace=False))
        df_sub = df_local.iloc[idx].reset_index(drop=True)
    else:
        df_sub = df_local

    features = artifact["features"]
    X_sub = df_sub[features].to_numpy(dtype=np.float32)
    explainer = shap.TreeExplainer(artifact["model"])
    shap_vals = explainer.shap_values(X_sub)

    # Normalize SHAP array shape across shap versions: want (N, F, 3)
    if isinstance(shap_vals, list):
        sv = np.stack(shap_vals, axis=-1)
    else:
        sv = np.asarray(shap_vals)
        if sv.ndim == 3 and sv.shape[0] == 3 and sv.shape[1] == len(df_sub):
            sv = np.transpose(sv, (1, 2, 0))

    # Global importance: mean(|SHAP|) across samples and classes
    global_imp = np.mean(np.abs(sv), axis=(0, 2))
    ranking = sorted(
        [{"feature": f, "mean_abs_shap": round(float(v), 5)} for f, v in zip(features, global_imp)],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )

    # Select 5 witness cases (confident home win, draw, away upset, high-luck regression, close coinflip)
    probs = predict_calibrated_lgbm(artifact, df_sub)
    witness_indices = []
    if len(df_sub) >= 5:
        witness_indices.append(int(np.argmax(probs[:, 0])))  # Strongest Home favorite
        witness_indices.append(int(np.argmax(probs[:, 2])))  # Strongest Away favorite
        witness_indices.append(int(np.argmax(probs[:, 1])))  # Highest Draw probability
        upsets = np.where((probs[:, 0] >= 0.60) & (df_sub["ftr"].to_numpy() == "A"))[0]
        witness_indices.append(int(upsets[0]) if len(upsets) > 0 else int(len(df_sub) // 2))
        if "luck_index_5_diff" in df_sub.columns and df_sub["luck_index_5_diff"].notna().any():
            witness_indices.append(int(df_sub["luck_index_5_diff"].abs().idxmax()))
        else:
            witness_indices.append(int(np.argmin(np.abs(probs[:, 0] - probs[:, 2]))))

    witness_cases = []
    for wi in dict.fromkeys(witness_indices):
        row = df_sub.iloc[wi]
        pred_cls = int(np.argmax(probs[wi]))
        cls_sv = sv[wi, :, pred_cls]
        top_idx = np.argsort(np.abs(cls_sv))[::-1][:5]
        witness_cases.append({
            "match_id": str(row["match_id"]),
            "league_code": str(row["league_code"]),
            "match_date": str(row["match_date"])[:10],
            "actual_score": f"{int(row['home_goals'])}-{int(row['away_goals'])} ({row['ftr']})",
            "pred_probs_H_D_A": [round(float(x), 4) for x in probs[wi]],
            "predicted_class": CLASS_NAMES[pred_cls],
            "top5_shap_drivers_for_pred_class": [
                {
                    "feature": features[fi],
                    "value": None if pd.isna(X_sub[wi, fi]) else round(float(X_sub[wi, fi]), 4),
                    "shap_value": round(float(cls_sv[fi]), 4),
                }
                for fi in top_idx
            ],
        })

    return {
        "model": artifact["name"],
        "n_explained": int(len(df_sub)),
        "top20_global_features": ranking[:20],
        "witness_cases": witness_cases,
    }


def main() -> None:
    t0 = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    global_df = attach_opening_overround(pd.read_parquet(PROCESSED_DIR / "features_global_360.parquet"))
    top5_df = attach_opening_overround(pd.read_parquet(PROCESSED_DIR / "features_top5_xg_360.parquet"))

    # Track A1: Global Stats-Only
    art_g_stats, info_g_stats = train_one_lgbm(
        global_df, GLOBAL_STATS_FEATURES, "lgbm_global_stats",
        MODELS_DIR / "lgbm_global_stats.joblib", min_child_samples=60, n_estimators=350,
    )
    print(f"Track A1 (Global Stats) Test: {info_g_stats['splits']['test']} ({info_g_stats['artifact_mb']} MB)")

    # Track A2: Global Hybrid (Stats + Opening Market)
    hybrid_features = GLOBAL_STATS_FEATURES + OPENING_MARKET_FEATURES
    art_g_hyb, info_g_hyb = train_one_lgbm(
        global_df, hybrid_features, "lgbm_global_hybrid",
        MODELS_DIR / "lgbm_global_hybrid.joblib", min_child_samples=60, n_estimators=350,
    )
    print(f"Track A2 (Global Hybrid) Test: {info_g_hyb['splits']['test']} ({info_g_hyb['artifact_mb']} MB)")

    # Track B: Top-5 EU Advanced xG + Tactical + Squad + Opening Market
    top5_features = GLOBAL_STATS_FEATURES + OPENING_MARKET_FEATURES + TOP5_XG_EXTRA_FEATURES
    art_t5, info_t5 = train_one_lgbm(
        top5_df, top5_features, "lgbm_top5_xg",
        MODELS_DIR / "lgbm_top5_xg.joblib", min_child_samples=35, n_estimators=350,
    )
    print(f"Track B (Top-5 xG) Test: {info_t5['splits']['test']} ({info_t5['artifact_mb']} MB)")

    # SHAP summaries on blind Test sets (2024-2026)
    _, _, g_test_mask = temporal_split_masks(global_df)
    _, _, t5_test_mask = temporal_split_masks(top5_df)

    shap_global_hyb = compute_shap_report(art_g_hyb, global_df.loc[g_test_mask], max_rows=3500)
    shap_top5_xg = compute_shap_report(art_t5, top5_df.loc[t5_test_mask], max_rows=4000)

    shap_payload = {
        "lgbm_global_hybrid": shap_global_hyb,
        "lgbm_top5_xg": shap_top5_xg,
    }
    (INTERIM_DIR / "shap_summary.json").write_text(json.dumps(shap_payload, indent=2), encoding="utf-8")

    metrics_payload = {
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "models": {
            "lgbm_global_stats": info_g_stats,
            "lgbm_global_hybrid": info_g_hyb,
            "lgbm_top5_xg": info_t5,
        },
    }
    (INTERIM_DIR / "lgbm_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"All 3 LightGBM models + SHAP complete in {metrics_payload['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
