"""Phase 11 Step 1: Supervised U-23 Potential Predictor (Crack Score — LightGBM + SHAP).

Strict Anti-Leakage Temporal Design:
- Every input feature comes strictly from season t (or causal growth t minus t-1), age <= 23, minutes >= 600.
- Targets are observed strictly in the future window [t+1, t+3] (qualified seasons with >= 900 min):
    * future_peak_opta_zscore: max opta_adjusted_zscore in [t+1..t+3]
    * is_future_elite: 1 if global_tier in {'Galactico', 'Estrella'} OR opta_adjusted_zscore >= 1.65 in [t+1..t+3]
- Strict Out-of-Time Split:
    * Train: season_start_year <= 2020
    * Validation / Calibration: season_start_year == 2021
    * Blind Out-of-Time Test: season_start_year == 2022 (validated against real 2023-2025 peaks)
    * Prospective Live Scoring: season_start_year in {2024, 2025} (plus 2023 scored prospectively)

Outputs:
- models/sub23_crack_lgbm.joblib (< 1.0 MB, xz-3 compressed)
- data/processed/sub23_prospects_360.parquet (< 1.5 MB, float32 + zstd-9)
- data/interim/phase11_step1_sub23_metrics.json
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, roc_auc_score


warnings.filterwarnings("ignore", category=UserWarning)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MODELS_DIR = PROJECT_ROOT / "models"

POS_MAP = {"GK": 0, "DF": 1, "MF": 2, "FW": 3}

FEATURES_SUB23: list[str] = [
    "age_in_season",
    "minutes",
    "starts_ratio",
    "availability_pct",
    "npg_90",
    "assists_90",
    "npxg_90",
    "xa_90",
    "xg_chain_90",
    "finishing_overperf_90",
    "clutch_goals_90",
    "clutch_ga_75plus_90",
    "points_won_estimate",
    "team_ga_90",
    "position_zscore",
    "opta_adjusted_zscore",
    "weighted_score",
    "yoy_score_growth",
    "opta_league_rating",
    "primary_position_cat",
]

FEATURE_LABELS_ES: dict[str, str] = {
    "age_in_season": "Edad",
    "minutes": "Minutos",
    "starts_ratio": "Titularidad%",
    "availability_pct": "Disponibilidad%",
    "npg_90": "Goles sin Pen/90",
    "assists_90": "Asistencias/90",
    "npxg_90": "npxG/90",
    "xa_90": "xA/90",
    "xg_chain_90": "xGChain/90",
    "finishing_overperf_90": "Definición/90",
    "clutch_goals_90": "Clutch/90",
    "clutch_ga_75plus_90": "Clutch G+A ≥75'/90",
    "points_won_estimate": "Pts Ganados",
    "team_ga_90": "Solidez Def. (GA/90)",
    "position_zscore": "Z-Score Pos.",
    "opta_adjusted_zscore": "Z-Score Opta",
    "weighted_score": "Score Bayesiano",
    "yoy_score_growth": "Crecimiento YoY",
    "opta_league_rating": "Nivel Opta Liga",
    "primary_position_cat": "Posición",
}


def save_compact_parquet(df: pd.DataFrame, path: Path) -> float:
    out = df.copy()
    for col in out.select_dtypes(include=["float64", "float32"]).columns:
        out[col] = out[col].round(4).astype("float32")
    out.to_parquet(path, index=False, engine="pyarrow", compression="zstd", compression_level=9)
    return round(path.stat().st_size / (1024 * 1024), 4)


def build_longitudinal_sub23_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build player-season longitudinal panel and extract U-23 cohort (age <= 23, min >= 600)."""
    ps = pd.read_parquet(PROCESSED_DIR / "player_seasons_360.parquet")
    dp = pd.read_parquet(
        PROCESSED_DIR / "dim_players.parquet",
        columns=["player_id", "understat_player_id", "birth_year", "nationality", "peak_market_value_eur", "current_market_value_eur"],
    )
    ldna = pd.read_parquet(
        PROCESSED_DIR / "league_dna_360.parquet",
        columns=["league_code", "season_start_year", "opta_rating", "factor_vs_epl"],
    )

    # Deduplicate mid-season dual-club rows to 1 consolidated row per (player_id, season_start_year)
    ps_sorted = ps.sort_values(["player_id", "season_start_year", "minutes"], ascending=[True, True, False])
    meta_cols = [
        "player_id", "season_start_year", "player", "team_id", "team_name", "league_code",
        "position", "primary_position", "position_zscore", "opta_adjusted_zscore",
        "weighted_score", "global_tier", "personal_era", "opta_rating", "factor_vs_epl", "fbref_age",
    ]
    if "performance_band_v7" in ps_sorted.columns:
        meta_cols.append("performance_band_v7")
    if "team_ga_90" in ps_sorted.columns:
        meta_cols.append("team_ga_90")
    primary_meta = ps_sorted.drop_duplicates(subset=["player_id", "season_start_year"], keep="first")[meta_cols]
    if "performance_band_v7" not in primary_meta.columns:
        primary_meta["performance_band_v7"] = primary_meta["global_tier"]
    if "team_ga_90" not in primary_meta.columns:
        primary_meta["team_ga_90"] = np.nan
    agg_sums = (
        ps.groupby(["player_id", "season_start_year"], as_index=False)
        .agg(
            minutes=("minutes", "sum"),
            matches_played=("matches_played", "sum"),
            starts=("starts", "sum"),
            goals=("goals", "sum"),
            np_goals=("np_goals", "sum"),
            assists=("assists", "sum"),
            xg=("xg", "sum"),
            npxg=("npxg", "sum"),
            xa=("xa", "sum"),
            xg_chain=("xg_chain", "sum"),
            clutch_weighted_goals=("clutch_weighted_goals", "sum"),
            points_won_estimate=("points_won_estimate", "sum"),
        )
    )
    panel = agg_sums.merge(primary_meta, on=["player_id", "season_start_year"], how="left")

    # Join birth_year & market value from dim_players (fallback from fbref_age in 2023 if missing)
    dp_us = dp.dropna(subset=["understat_player_id"]).drop_duplicates(subset=["understat_player_id"]).rename(
        columns={"player_id": "canon_player_id", "understat_player_id": "player_id"}
    )
    panel = panel.merge(dp_us, on="player_id", how="left")

    # Join Phase 27 availability_pct & clutch_ga_75plus_90 from player_competitions_clutch_360
    pcc_path = PROCESSED_DIR / "player_competitions_clutch_360.parquet"
    if pcc_path.exists():
        pcc = pd.read_parquet(
            pcc_path,
            columns=["player_id", "season_start_year", "availability_pct", "clutch_ga_75plus_90"],
        ).drop_duplicates(subset=["player_id", "season_start_year"]).rename(columns={"player_id": "canon_player_id"})
        panel = panel.merge(pcc, on=["canon_player_id", "season_start_year"], how="left")
    else:
        panel["availability_pct"] = np.nan
        panel["clutch_ga_75plus_90"] = np.nan

    # Fallback availability_pct from matches_played / league_schedule if unjoined
    sched = np.where(panel["league_code"].isin(["D1", "F1"]), 34.0, 38.0)
    panel["availability_pct"] = panel["availability_pct"].fillna(
        np.clip(panel["matches_played"].astype("float64") / sched * 100.0, 0.0, 100.0)
    )
    panel["clutch_ga_75plus_90"] = panel["clutch_ga_75plus_90"].fillna(0.0)
    panel["team_ga_90"] = panel["team_ga_90"].fillna(1.35)
    inferred_by = (
        panel.dropna(subset=["fbref_age"])
        .assign(_by=lambda d: np.round(d["season_start_year"] - d["fbref_age"]))
        .groupby("player_id")["_by"]
        .median()
        .to_dict()
    )
    miss_by = panel["birth_year"].isna()
    panel.loc[miss_by, "birth_year"] = panel.loc[miss_by, "player_id"].map(inferred_by)

    # Enrich opta_league_rating from league_dna_360 (exact match on league+season, fallback player_seasons)
    ldna_map = ldna.drop_duplicates(["league_code", "season_start_year"]).set_index(["league_code", "season_start_year"])["opta_rating"].to_dict()
    panel["opta_league_rating"] = [
        ldna_map.get((lg, int(ssn)), r)
        for lg, ssn, r in zip(panel["league_code"], panel["season_start_year"], panel["opta_rating"])
    ]

    # Causal YoY score growth: weighted_score(t) - weighted_score(t-1) strictly for consecutive seasons
    panel = panel.sort_values(["player_id", "season_start_year"]).reset_index(drop=True)
    prev_season = panel.groupby("player_id")["season_start_year"].shift(1)
    prev_score = panel.groupby("player_id")["weighted_score"].shift(1)
    panel["yoy_score_growth"] = np.where(
        (panel["season_start_year"] - prev_season) == 1,
        panel["weighted_score"] - prev_score,
        np.nan,
    )

    # Per-90 features strictly at season t
    mins = panel["minutes"].astype("float64").clip(lower=1.0)
    panel["age_in_season"] = panel["season_start_year"].astype("float64") - panel["birth_year"].astype("float64")
    panel["starts_ratio"] = (panel["starts"].astype("float64") / panel["matches_played"].clip(lower=1).astype("float64")).clip(0.0, 1.0)
    panel["goals_90"] = panel["goals"] * 90.0 / mins
    panel["npg_90"] = panel["np_goals"] * 90.0 / mins
    panel["assists_90"] = panel["assists"] * 90.0 / mins
    panel["npxg_90"] = panel["npxg"] * 90.0 / mins
    panel["xa_90"] = panel["xa"] * 90.0 / mins
    panel["xg_chain_90"] = panel["xg_chain"] * 90.0 / mins
    panel["finishing_overperf_90"] = (panel["goals"] - panel["xg"]) * 90.0 / mins
    panel["clutch_goals_90"] = panel["clutch_weighted_goals"] * 90.0 / mins
    panel["primary_position_cat"] = panel["primary_position"].map(POS_MAP).fillna(2).astype("int8")

    # Compute future targets in [t+1 .. t+3] ONLY for t <= 2022 (strictly requiring >= 900 min in future peak season)
    qual_future = panel[panel["minutes"] >= 900][
        ["player_id", "season_start_year", "opta_adjusted_zscore", "global_tier", "performance_band_v7", "weighted_score"]
    ].copy()
    future_by_pid: dict[int, list[tuple[int, float, str, str]]] = {}
    for r in qual_future.itertuples(index=False):
        z_val = float(r.opta_adjusted_zscore) if pd.notna(r.opta_adjusted_zscore) else np.nan
        future_by_pid.setdefault(int(r.player_id), []).append(
            (int(r.season_start_year), z_val, str(r.global_tier), str(r.performance_band_v7))
        )

    sub23 = panel[
        (panel["age_in_season"].notna())
        & (panel["age_in_season"] >= 15)
        & (panel["age_in_season"] <= 23)
        & (panel["minutes"] >= 600)
    ].copy().reset_index(drop=True)

    f_peak_z: list[float] = []
    f_elite: list[float] = []
    f_peak_season: list[Any] = []
    f_peak_tier: list[Any] = []

    for r in sub23.itertuples(index=False):
        t = int(r.season_start_year)
        if t > 2022:
            f_peak_z.append(np.nan)
            f_elite.append(np.nan)
            f_peak_season.append(pd.NA)
            f_peak_tier.append(None)
            continue
        cands = [
            (s, z, tr, b7)
            for (s, z, tr, b7) in future_by_pid.get(int(r.player_id), [])
            if (t + 1) <= s <= (t + 3) and pd.notna(z)
        ]
        if not cands:
            f_peak_z.append(np.nan)
            f_elite.append(0.0)
            f_peak_season.append(pd.NA)
            f_peak_tier.append("Sin Calificación Top-5 (>=900m)")
        else:
            best_s, best_z, best_tr, best_b7 = max(cands, key=lambda x: x[1])
            reached_elite = any(
                (b7 in ("Galáctico", "Estrella")) or (tr in ("Galactico", "Estrella")) or (z >= 1.65)
                for (_, z, tr, b7) in cands
            )
            f_peak_z.append(best_z)
            f_elite.append(1.0 if reached_elite else 0.0)
            f_peak_season.append(best_s)
            f_peak_tier.append(best_b7)

    sub23["future_peak_opta_zscore"] = f_peak_z
    sub23["is_future_elite"] = f_elite
    sub23["future_peak_season"] = pd.Series(f_peak_season, dtype="Int16")
    sub23["future_peak_tier"] = pd.Series(f_peak_tier, dtype="string")

    sub23["split_role"] = np.select(
        [
            sub23["season_start_year"] <= 2020,
            sub23["season_start_year"] == 2021,
            sub23["season_start_year"] == 2022,
            sub23["season_start_year"] == 2023,
        ],
        ["train", "val_2021", "test_2022", "prospective_2023"],
        default="live_2024_2025",
    )
    return sub23, panel


def format_top3_shap(shap_matrix: np.ndarray, feature_names: list[str]) -> list[str]:
    """Format top-3 SHAP drivers per player-season as concise human-readable string."""
    drivers: list[str] = []
    for row in shap_matrix:
        order = np.argsort(np.abs(row))[::-1][:3]
        parts = []
        for idx in order:
            fname = feature_names[idx]
            label = FEATURE_LABELS_ES.get(fname, fname)
            val = float(row[idx])
            sign = "+" if val >= 0 else ""
            parts.append(f"{label} ({sign}{val:.2f})")
        drivers.append(" | ".join(parts))
    return drivers


def train_and_evaluate_sub23() -> dict[str, Any]:
    """Train LightGBM regressor & calibrated classifier with strict temporal split and SHAP."""
    t0 = time.perf_counter()
    sub23, _ = build_longitudinal_sub23_dataset()

    # Strict temporal masks (ZERO leakage)
    m_train = sub23["season_start_year"] <= 2020
    m_val = sub23["season_start_year"] == 2021
    m_test = sub23["season_start_year"] == 2022

    assert int(sub23.loc[m_train, "season_start_year"].max()) <= 2020
    assert set(sub23.loc[m_val, "season_start_year"].unique().tolist()) == {2021}
    assert set(sub23.loc[m_test, "season_start_year"].unique().tolist()) == {2022}

    # --- 1. Regression Model: future_peak_opta_zscore (trained/evaluated on observed future peaks) ---
    m_tr_reg = m_train & sub23["future_peak_opta_zscore"].notna()
    m_va_reg = m_val & sub23["future_peak_opta_zscore"].notna()
    m_te_reg = m_test & sub23["future_peak_opta_zscore"].notna()

    X_tr_reg = sub23.loc[m_tr_reg, FEATURES_SUB23]
    y_tr_reg = sub23.loc[m_tr_reg, "future_peak_opta_zscore"].to_numpy(dtype="float64")
    X_va_reg = sub23.loc[m_va_reg, FEATURES_SUB23]
    y_va_reg = sub23.loc[m_va_reg, "future_peak_opta_zscore"].to_numpy(dtype="float64")
    X_te_reg = sub23.loc[m_te_reg, FEATURES_SUB23]
    y_te_reg = sub23.loc[m_te_reg, "future_peak_opta_zscore"].to_numpy(dtype="float64")

    reg = lgb.LGBMRegressor(
        objective="regression",
        max_depth=4,
        num_leaves=15,
        n_estimators=200,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=25,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=42,
        verbose=-1,
    )
    reg.fit(
        X_tr_reg,
        y_tr_reg,
        eval_set=[(X_va_reg, y_va_reg)],
        categorical_feature=["primary_position_cat"],
        callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
    )

    pred_va_reg = reg.predict(X_va_reg)
    pred_te_reg = reg.predict(X_te_reg)

    # Simple Baseline Regressor (age_in_season + goals_90 only)
    base_reg = LinearRegression()
    base_reg.fit(sub23.loc[m_tr_reg, ["age_in_season", "goals_90"]].fillna(0.0), y_tr_reg)
    pred_te_base_reg = base_reg.predict(sub23.loc[m_te_reg, ["age_in_season", "goals_90"]].fillna(0.0))

    mae_lgbm = float(mean_absolute_error(y_te_reg, pred_te_reg))
    rho_lgbm = float(spearmanr(y_te_reg, pred_te_reg).statistic)
    mae_base = float(mean_absolute_error(y_te_reg, pred_te_base_reg))
    rho_base = float(spearmanr(y_te_reg, pred_te_base_reg).statistic)

    # --- 2. Classification Model: is_future_elite (all cohort rows, zero survivorship bias) ---
    X_tr_cls = sub23.loc[m_train, FEATURES_SUB23]
    y_tr_cls = sub23.loc[m_train, "is_future_elite"].astype(int).to_numpy()
    X_va_cls = sub23.loc[m_val, FEATURES_SUB23]
    y_va_cls = sub23.loc[m_val, "is_future_elite"].astype(int).to_numpy()
    X_te_cls = sub23.loc[m_test, FEATURES_SUB23]
    y_te_cls = sub23.loc[m_test, "is_future_elite"].astype(int).to_numpy()

    cls = lgb.LGBMClassifier(
        objective="binary",
        max_depth=4,
        num_leaves=15,
        n_estimators=200,
        learning_rate=0.04,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=25,
        reg_alpha=1.0,
        reg_lambda=2.0,
        random_state=42,
        verbose=-1,
    )
    cls.fit(
        X_tr_cls,
        y_tr_cls,
        eval_set=[(X_va_cls, y_va_cls)],
        categorical_feature=["primary_position_cat"],
        callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
    )

    raw_va_prob = cls.predict_proba(X_va_cls)[:, 1]
    raw_te_prob = cls.predict_proba(X_te_cls)[:, 1]

    # Compare Platt (sigmoid) vs Isotonic calibration strictly on Val (2021)
    platt = LogisticRegression(C=1.0, max_iter=500)
    platt.fit(raw_va_prob.reshape(-1, 1), y_va_cls)
    platt_va = platt.predict_proba(raw_va_prob.reshape(-1, 1))[:, 1]
    brier_platt_va = float(brier_score_loss(y_va_cls, platt_va))

    iso = IsotonicRegression(y_min=0.005, y_max=0.995, out_of_bounds="clip")
    iso.fit(raw_va_prob, y_va_cls)
    iso_va = iso.predict(raw_va_prob)
    brier_iso_va = float(brier_score_loss(y_va_cls, iso_va))

    # Prefer smooth Platt sigmoid when Brier is close (avoids step-function ties in rankings), else Isotonic
    if brier_iso_va + 0.002 < brier_platt_va:
        calibrator_type = "isotonic"
        calibrator: Any = iso
        cal_te_prob = np.clip(iso.predict(raw_te_prob), 0.001, 0.999)
    else:
        calibrator_type = "platt_sigmoid"
        calibrator = platt
        cal_te_prob = np.clip(platt.predict_proba(raw_te_prob.reshape(-1, 1))[:, 1], 0.001, 0.999)

    # Simple Baseline Classifier (age_in_season + goals_90 only)
    base_cls = LogisticRegression(max_iter=500)
    base_cls.fit(sub23.loc[m_train, ["age_in_season", "goals_90"]].fillna(0.0), y_tr_cls)
    pred_te_base_cls = base_cls.predict_proba(sub23.loc[m_test, ["age_in_season", "goals_90"]].fillna(0.0))[:, 1]

    roc_lgbm = float(roc_auc_score(y_te_cls, cal_te_prob))
    pr_lgbm = float(average_precision_score(y_te_cls, cal_te_prob))
    brier_lgbm = float(brier_score_loss(y_te_cls, cal_te_prob))
    roc_base = float(roc_auc_score(y_te_cls, pred_te_base_cls))
    pr_base = float(average_precision_score(y_te_cls, pred_te_base_cls))
    brier_base = float(brier_score_loss(y_te_cls, pred_te_base_cls))

    # --- 3. Score ALL U-23 cohorts (2014-2025) & Normalize Crack Potential Score [0-100] ---
    X_all = sub23[FEATURES_SUB23]
    all_proj_z = reg.predict(X_all)
    all_raw_p = cls.predict_proba(X_all)[:, 1]
    if calibrator_type == "isotonic":
        all_cal_p = np.clip(calibrator.predict(all_raw_p), 0.001, 0.999)
    else:
        all_cal_p = np.clip(calibrator.predict_proba(all_raw_p.reshape(-1, 1))[:, 1], 0.001, 0.999)

    # Fit 0-100 scaling bounds strictly on Train+Val predictions (P1..P99.5) to prevent test leakage
    tv_proj = all_proj_z[(m_train | m_val).to_numpy()]
    z_lo = float(np.percentile(tv_proj, 1.0))
    z_hi = float(np.percentile(tv_proj, 99.5))
    crack_score_0_100 = np.clip((all_proj_z - z_lo) / max(z_hi - z_lo, 1e-6), 0.0, 1.0) * 100.0

    # Exact SHAP via TreeExplainer on Regressor
    explainer = shap.TreeExplainer(reg)
    shap_vals = explainer.shap_values(X_all)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[0]
    shap_arr = np.asarray(shap_vals, dtype="float64")
    top3_drivers = format_top3_shap(shap_arr, FEATURES_SUB23)

    global_shap = sorted(
        [
            {"feature": f, "label": FEATURE_LABELS_ES.get(f, f), "mean_abs_shap": round(float(np.mean(np.abs(shap_arr[:, i]))), 5)}
            for i, f in enumerate(FEATURES_SUB23)
        ],
        key=lambda x: x["mean_abs_shap"],
        reverse=True,
    )

    sub23["projected_peak_zscore"] = all_proj_z
    sub23["crack_potential_score"] = crack_score_0_100
    sub23["elite_breakout_prob"] = all_cal_p
    sub23["top3_shap_drivers"] = top3_drivers
    sub23["potential_tier"] = np.select(
        [
            sub23["crack_potential_score"] >= 85.0,
            sub23["crack_potential_score"] >= 70.0,
            sub23["crack_potential_score"] >= 50.0,
        ],
        ["Generacional / Crack", "Alto Potencial Élite", "Titular Proyectable"],
        default="Desarrollo / Rotación",
    )

    # Strict YYYY/YYYY+1 season_label required by Phase 14 temporal invariants
    sub23["season_label"] = (
        sub23["season_start_year"].astype("int64").astype(str)
        + "/"
        + (sub23["season_start_year"].astype("int64") + 1).astype(str)
    )

    # Select curated analytical columns for compact Parquet (< 1.5 MB)
    out_cols = [
        "player_id", "player", "season_start_year", "season_label", "split_role", "team_id", "team_name", "league_code",
        "nationality", "birth_year", "age_in_season", "primary_position", "position",
        "minutes", "matches_played", "starts_ratio", "availability_pct", "goals", "np_goals", "assists",
        "npg_90", "assists_90", "npxg_90", "xa_90", "xg_chain_90", "clutch_goals_90", "clutch_ga_75plus_90", "team_ga_90",
        "position_zscore", "opta_adjusted_zscore", "weighted_score", "yoy_score_growth",
        "opta_league_rating", "current_market_value_eur", "peak_market_value_eur",
        "projected_peak_zscore", "crack_potential_score", "elite_breakout_prob",
        "potential_tier", "top3_shap_drivers",
        "future_peak_opta_zscore", "is_future_elite", "future_peak_season", "future_peak_tier",
    ]
    prospects_df = sub23[out_cols].sort_values(
        ["season_start_year", "crack_potential_score"], ascending=[False, False]
    ).reset_index(drop=True)

    # Save model artifact (< 1.0 MB) and Parquet (< 1.5 MB)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "sub23_crack_lgbm.joblib"
    artifact = {
        "model_name": "sub23_crack_lgbm",
        "features": FEATURES_SUB23,
        "regressor": reg,
        "classifier": cls,
        "calibrator_type": calibrator_type,
        "calibrator": calibrator,
        "score_norm_bounds": {"z_lo": z_lo, "z_hi": z_hi},
        "split_metadata": {
            "train_max_season": 2020,
            "val_season": 2021,
            "test_season": 2022,
            "live_seasons": [2024, 2025],
            "age_max": 23,
            "min_minutes_cohort": 600,
            "min_minutes_future_target": 900,
        },
        "test_2022_metrics": {
            "mae": round(mae_lgbm, 4),
            "spearman_rho": round(rho_lgbm, 4),
            "roc_auc": round(roc_lgbm, 4),
            "pr_auc": round(pr_lgbm, 4),
            "brier_score": round(brier_lgbm, 4),
        },
    }
    joblib.dump(artifact, model_path, compress=("xz", 3))
    model_mb = round(model_path.stat().st_size / (1024 * 1024), 4)

    parquet_path = PROCESSED_DIR / "sub23_prospects_360.parquet"
    parquet_mb = save_compact_parquet(prospects_df, parquet_path)

    # Top-15 live U-23 prospects (2024-2025, latest season per player)
    live_24_25 = (
        prospects_df[prospects_df["season_start_year"].isin([2024, 2025])]
        .sort_values(["season_start_year", "crack_potential_score"], ascending=[False, False])
        .drop_duplicates(subset=["player_id"], keep="first")
        .sort_values("crack_potential_score", ascending=False)
        .head(15)
    )
    top15_live = [
        {
            "player": r.player,
            "season": int(r.season_start_year),
            "age": int(r.age_in_season),
            "pos": r.primary_position,
            "club": r.team_name,
            "league": r.league_code,
            "minutes": int(r.minutes),
            "crack_score": round(float(r.crack_potential_score), 2),
            "elite_prob_pct": round(float(r.elite_breakout_prob) * 100.0, 1),
            "top3_shap": r.top3_shap_drivers,
        }
        for r in live_24_25.itertuples(index=False)
    ]

    # Iconic historical validation cases (Mbappé, Haaland, Bellingham, Vinícius, Pedri)
    iconic_names = ("Kylian Mbappé", "Erling Haaland", "Jude Bellingham", "Vinícius Júnior", "Pedri", "Lamine Yamal", "Bukayo Saka", "Phil Foden")
    hist_cases = []
    for nm in iconic_names:
        sub_nm = prospects_df[(prospects_df["player"] == nm) & (prospects_df["season_start_year"] <= 2022)].sort_values("season_start_year")
        if len(sub_nm) > 0:
            r0 = sub_nm.iloc[0]
            hist_cases.append({
                "player": r0.player,
                "cohort_season": int(r0.season_start_year),
                "split": r0.split_role,
                "age": int(r0.age_in_season),
                "crack_score": round(float(r0.crack_potential_score), 2),
                "elite_prob_pct": round(float(r0.elite_breakout_prob) * 100.0, 1),
                "projected_peak_z": round(float(r0.projected_peak_zscore), 3),
                "actual_future_peak_z": round(float(r0.future_peak_opta_zscore), 3) if pd.notna(r0.future_peak_opta_zscore) else None,
                "actual_elite": int(r0.is_future_elite) if pd.notna(r0.is_future_elite) else None,
            })

    summary = {
        "step": "phase11_step1_sub23_potential",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "cohort_counts": {
            "total_rows_2014_2025": int(len(prospects_df)),
            "train_le_2020": int(m_train.sum()),
            "train_reg_observed": int(m_tr_reg.sum()),
            "val_2021": int(m_val.sum()),
            "val_reg_observed": int(m_va_reg.sum()),
            "test_2022": int(m_test.sum()),
            "test_2022_reg_observed": int(m_te_reg.sum()),
            "test_2022_elite_positives": int(y_te_cls.sum()),
            "live_2024_2025_rows": int(prospects_df["season_start_year"].isin([2024, 2025]).sum()),
        },
        "calibration": {
            "selected": calibrator_type,
            "val_2021_brier_platt": round(brier_platt_va, 5),
            "val_2021_brier_isotonic": round(brier_iso_va, 5),
        },
        "blind_test_2022_evaluation": {
            "regressor_lgbm": {"mae": round(mae_lgbm, 4), "spearman_rho": round(rho_lgbm, 4), "best_iteration": int(reg.best_iteration_ or reg.n_estimators)},
            "regressor_baseline_age_goals": {"mae": round(mae_base, 4), "spearman_rho": round(rho_base, 4)},
            "classifier_lgbm_calibrated": {"roc_auc": round(roc_lgbm, 4), "pr_auc": round(pr_lgbm, 4), "brier_score": round(brier_lgbm, 4), "best_iteration": int(cls.best_iteration_ or cls.n_estimators)},
            "classifier_baseline_age_goals": {"roc_auc": round(roc_base, 4), "pr_auc": round(pr_base, 4), "brier_score": round(brier_base, 4)},
        },
        "global_shap_top10": global_shap[:10],
        "artifacts": {
            "sub23_crack_lgbm.joblib": {"size_mb": model_mb},
            "sub23_prospects_360.parquet": {"rows": int(len(prospects_df)), "cols": int(prospects_df.shape[1]), "size_mb": parquet_mb},
        },
        "iconic_historical_validations": hist_cases,
        "top15_live_prospects_2024_2025": top15_live,
    }

    out_json = INTERIM_DIR / "phase11_step1_sub23_metrics.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    p11_path = INTERIM_DIR / "phase11_metrics.json"
    if p11_path.exists():
        p11_data = json.loads(p11_path.read_text(encoding="utf-8"))
        p11_data["step1_sub23_potential"] = summary
        p11_path.write_text(json.dumps(p11_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Phase 11 Step 1 complete in {summary['elapsed_seconds']}s")
    print(f"Blind Test 2022 -> MAE={mae_lgbm:.4f} (base {mae_base:.4f}), rho={rho_lgbm:.4f} (base {rho_base:.4f}), ROC-AUC={roc_lgbm:.4f} (base {roc_base:.4f}), PR-AUC={pr_lgbm:.4f}, Brier={brier_lgbm:.4f}")
    print(f"Artifacts: model={model_mb} MB, prospects={parquet_mb} MB ({len(prospects_df)} rows)")
    return summary


if __name__ == "__main__":
    train_and_evaluate_sub23()
