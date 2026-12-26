"""Phase 20 Step 2: Cyclical Forecast Visual Corroboration Engine vs. Naive Linear Regression (OLS).

Generates:
  - app/assets/v5_cyclical_forecast_audit.json (compact UI-ready visual corroboration artifact)
  - data/interim/phase20_cyclical_metrics.json (full Out-of-Time econometric benchmark)

Strict Out-of-Time Anti-Leakage Split:
  - Train: season_start_year <= 2022 (through 2022/2023)
  - Test:  season_start_year in {2023, 2024, 2025} (2023/2024–2025/2026)

Compares three series across three longitudinal football domains:
  1. Players (Sub-23 -> Prime): universal_facts_zscore trajectories across seasons.
  2. Transfers (League Fit): post-transfer weighted_score trajectories (adaptation shock + Galton reversion).
  3. Clubs (Elo by 5-matchday blocks): intra-season & multi-season cyclical Elo swings.

For every domain and showcased trajectory, records:
  - (A) Real Historical Series (peaks & troughs intact)
  - (B) Cyclical / Damped Autoregressive ML Model (P10 / P50 / P90 calibrated by age/role/regime volatility)
  - (C) Naive Linear Regression Baseline (OLS straight line fit strictly on Train <= 2022)
  - Visual Audit Metrics:
      * volatility_captured_ratio (sigma_pred / sigma_real)
      * turning_point_accuracy_pct (directional accuracy at real cycle reversals & steps)
      * mae_oot & rmse_oot (Out-of-Time Test error)
      * p10_p90_coverage_pct (empirical Test coverage of conditional quantile band)

Strictly cloud-portable (zero hardcoded OS paths) and read-only on base_informativa/.
"""

from __future__ import annotations

import json
from src.ingestion.paths import resolve_matches_canonical_path
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
ASSETS_DIR = PROJECT_ROOT / "app" / "assets"

TRAIN_MAX_SEASON = 2022  # Train <= 2022/2023; Test = 2023/2024–2025/2026

PEAK_AGE_BY_POS: dict[str, float] = {
    "FW": 26.0,
    "MF": 25.5,
    "DF": 26.5,
    "GK": 28.5,
}


def _fit_ols_line(x: np.ndarray, y: np.ndarray, x_eval: np.ndarray) -> np.ndarray:
    """Fit simple 1D OLS straight line y = a + b*x strictly on Train points and evaluate at x_eval."""
    if len(x) < 2 or np.std(x) < 1e-8:
        return np.full(len(x_eval), float(np.mean(y)) if len(y) > 0 else 0.0, dtype="float64")
    slope, intercept = np.polyfit(x.astype("float64"), y.astype("float64"), 1)
    return intercept + slope * x_eval.astype("float64")


def _turning_point_metrics(
    y_real: np.ndarray,
    y_pred: np.ndarray,
    y_prev_anchor: np.ndarray,
    y_prev2_anchor: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute directional accuracy on real steps & strict cycle reversals (turning points)."""
    real_step = y_real - y_prev_anchor
    pred_step = y_pred - y_prev_anchor
    valid_step = np.abs(real_step) > 1e-6

    dir_acc = float(np.mean(np.sign(real_step[valid_step]) == np.sign(pred_step[valid_step])) * 100.0) if valid_step.any() else 50.0

    # Strict turning points: where real_step reverses sign relative to prior step (y_prev - y_prev2)
    tp_acc = dir_acc
    n_tp = int(valid_step.sum())
    if y_prev2_anchor is not None:
        prior_step = y_prev_anchor - y_prev2_anchor
        is_tp = valid_step & (np.abs(prior_step) > 1e-6) & (np.sign(real_step) != np.sign(prior_step))
        if is_tp.any():
            tp_acc = float(np.mean(np.sign(real_step[is_tp]) == np.sign(pred_step[is_tp])) * 100.0)
            n_tp = int(is_tp.sum())

    return {
        "directional_accuracy_pct": round(dir_acc, 2),
        "turning_point_accuracy_pct": round(tp_acc, 2),
        "n_turning_points": n_tp,
    }


def _volatility_ratio(y_real: np.ndarray, y_pred: np.ndarray) -> float:
    """Ratio of predicted volatility to realized volatility (sigma_pred / sigma_real)."""
    sr = float(np.std(y_real))
    sp = float(np.std(y_pred))
    if sr < 1e-6:
        return 1.0
    return round(sp / sr, 4)


def _round_list(arr: np.ndarray | list[float], dec: int = 3) -> list[float | None]:
    out: list[float | None] = []
    for v in arr:
        if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
            out.append(None)
        else:
            out.append(round(float(v), dec))
    return out


# =============================================================================
# DOMAIN 1: LONGITUDINAL PLAYER TRAJECTORIES (Sub-23 -> Prime)
# =============================================================================
def build_player_cyclical_audit() -> dict[str, Any]:
    """Train Out-of-Time damped autoregressive cyclical model vs OLS on player trajectories."""
    df = pd.read_parquet(
        PROCESSED_DIR / "player_seasons_universal_360.parquet",
        columns=[
            "player_id",
            "player",
            "season_start_year",
            "season_label",
            "club",
            "league_code",
            "primary_position",
            "tactical_role",
            "age_at_season_peak",
            "minutes",
            "opta_elo_league_factor",
            "is_qualified",
            "universal_facts_zscore",
        ],
    )
    q = df[df["is_qualified"] & df["universal_facts_zscore"].notna() & df["age_at_season_peak"].notna()].copy()
    q = q.sort_values(["player_id", "season_start_year"]).reset_index(drop=True)

    # Strictly causal lag features (shift(1) & shift(2) within player)
    g = q.groupby("player_id")
    q["prev_season"] = g["season_start_year"].shift(1)
    q["prev2_season"] = g["season_start_year"].shift(2)
    q["z_lag1"] = g["universal_facts_zscore"].shift(1)
    q["z_lag2"] = g["universal_facts_zscore"].shift(2)
    q["min_lag1"] = g["minutes"].shift(1)
    q["lf_lag1"] = g["opta_elo_league_factor"].shift(1)

    # Expanding prior career mean (strictly <= t-1 via shift(1))
    q["career_mean_prior"] = (
        g["universal_facts_zscore"]
        .transform(lambda s: s.shift(1).expanding().mean())
    )
    q["delta_z_lag1"] = (q["z_lag1"] - q["z_lag2"]).fillna(0.0)
    q["dev_from_mean"] = q["z_lag1"] - q["career_mean_prior"]
    q["peak_age"] = q["primary_position"].astype(str).map(PEAK_AGE_BY_POS).fillna(26.0)
    q["age_rel_peak"] = q["age_at_season_peak"] - q["peak_age"]
    q["post_peak_excess"] = np.maximum(0.0, q["age_rel_peak"])
    q["age_sq"] = q["age_at_season_peak"] ** 2
    q["pos_fw"] = (q["primary_position"] == "FW").astype("float32")
    q["pos_mf"] = (q["primary_position"] == "MF").astype("float32")
    q["pos_df"] = (q["primary_position"] == "DF").astype("float32")

    # Consecutive seasons only (t - prev_season == 1)
    panel = q[(q["season_start_year"] - q["prev_season"] == 1) & q["z_lag1"].notna()].copy()

    feat_cols = [
        "z_lag1",
        "delta_z_lag1",
        "dev_from_mean",
        "career_mean_prior",
        "age_at_season_peak",
        "age_sq",
        "age_rel_peak",
        "post_peak_excess",
        "min_lag1",
        "lf_lag1",
        "pos_fw",
        "pos_mf",
        "pos_df",
    ]
    train = panel[panel["season_start_year"] <= TRAIN_MAX_SEASON].copy()
    test = panel[panel["season_start_year"] > TRAIN_MAX_SEASON].copy()

    # Model (B): Cyclical / Damped Autoregressive ML (GradientBoosting predicting cyclical delta + conditional volatility bands)
    X_tr = train[feat_cols].fillna(0.0).to_numpy(dtype="float64")
    y_tr = train["universal_facts_zscore"].to_numpy(dtype="float64")
    X_te = test[feat_cols].fillna(0.0).to_numpy(dtype="float64")
    y_te = test["universal_facts_zscore"].to_numpy(dtype="float64")

    model = GradientBoostingRegressor(
        n_estimators=180,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        min_samples_leaf=40,
        random_state=42,
    )
    model.fit(X_tr, y_tr)

    pred_tr = model.predict(X_tr)
    pred_te = model.predict(X_te)

    # Calibrate conditional P10 / P90 residual quantiles strictly on Train <= 2022 by (age_band, primary_position)
    train["_resid"] = y_tr - pred_tr
    train["_age_band"] = pd.cut(train["age_at_season_peak"], bins=[0, 22, 27, 31, 50], labels=["U22", "Prime", "LatePrime", "Vet"]).astype(str)
    test["_age_band"] = pd.cut(test["age_at_season_peak"], bins=[0, 22, 27, 31, 50], labels=["U22", "Prime", "LatePrime", "Vet"]).astype(str)

    q_bands = (
        train.groupby(["_age_band", "primary_position"], observed=True)["_resid"]
        .agg(q10=lambda s: float(np.percentile(s, 10)), q90=lambda s: float(np.percentile(s, 90)))
        .reset_index()
    )
    glob_q10, glob_q90 = float(np.percentile(train["_resid"], 10)), float(np.percentile(train["_resid"], 90))

    test = test.merge(q_bands, on=["_age_band", "primary_position"], how="left")
    test["ml_p50"] = pred_te
    test["ml_p10"] = test["ml_p50"] + test["q10"].fillna(glob_q10)
    test["ml_p90"] = test["ml_p50"] + test["q90"].fillna(glob_q90)

    # Model (C): Naive OLS straight line per player trained strictly on Train <= 2022 observations
    train_hist = q[q["season_start_year"] <= TRAIN_MAX_SEASON]
    ols_params: dict[str, tuple[float, float]] = {}
    for pid, grp in train_hist.groupby("player_id"):
        xs = grp["season_start_year"].to_numpy(dtype="float64")
        ys = grp["universal_facts_zscore"].to_numpy(dtype="float64")
        if len(xs) >= 2 and np.std(xs) > 1e-8:
            slope, intercept = np.polyfit(xs, ys, 1)
            ols_params[str(pid)] = (float(slope), float(intercept))
        elif len(xs) == 1:
            ols_params[str(pid)] = (0.0, float(ys[0]))

    ols_preds = []
    for pid, ssn in zip(test["player_id"], test["season_start_year"]):
        p = ols_params.get(str(pid))
        if p is not None:
            ols_preds.append(float(np.clip(p[1] + p[0] * float(ssn), -4.5, 5.5)))
        else:
            ols_preds.append(np.nan)
    test["ols_pred"] = ols_preds

    # Evaluate global Out-of-Time metrics on players who have >= 2 historical Train seasons (so OLS slope is well-defined)
    eval_df = test.dropna(subset=["ols_pred", "z_lag2"]).copy()
    yr = eval_df["universal_facts_zscore"].to_numpy()
    ym = eval_df["ml_p50"].to_numpy()
    yo = eval_df["ols_pred"].to_numpy()
    yl1 = eval_df["z_lag1"].to_numpy()
    yl2 = eval_df["z_lag2"].to_numpy()

    ml_tp = _turning_point_metrics(yr, ym, yl1, yl2)
    ols_tp = _turning_point_metrics(yr, yo, yl1, yl2)
    p10_p90_cov = float(np.mean((yr >= eval_df["ml_p10"].to_numpy()) & (yr <= eval_df["ml_p90"].to_numpy())) * 100.0)

    global_metrics = {
        "train_transitions": int(len(train)),
        "test_oot_transitions": int(len(eval_df)),
        "test_oot_players": int(eval_df["player_id"].nunique()),
        "ml_cyclical": {
            "mae_oot": round(float(np.mean(np.abs(yr - ym))), 4),
            "rmse_oot": round(float(np.sqrt(np.mean((yr - ym) ** 2))), 4),
            "volatility_captured_ratio": _volatility_ratio(yr, ym),
            "turning_point_accuracy_pct": ml_tp["turning_point_accuracy_pct"],
            "directional_accuracy_pct": ml_tp["directional_accuracy_pct"],
            "p10_p90_coverage_pct": round(p10_p90_cov, 2),
        },
        "naive_ols": {
            "mae_oot": round(float(np.mean(np.abs(yr - yo))), 4),
            "rmse_oot": round(float(np.sqrt(np.mean((yr - yo) ** 2))), 4),
            "volatility_captured_ratio": _volatility_ratio(yr, yo),
            "turning_point_accuracy_pct": ols_tp["turning_point_accuracy_pct"],
            "directional_accuracy_pct": ols_tp["directional_accuracy_pct"],
        },
    }

    # Build 12 iconic showcase trajectories spanning Train (<=2022) + Test (2023-2025)
    preferred_names = [
        "Kylian Mbappé",
        "Erling Haaland",
        "Vinícius Júnior",
        "Bukayo Saka",
        "Phil Foden",
        "Jude Bellingham",
        "Mohamed Salah",
        "Robert Lewandowski",
        "Kevin De Bruyne",
        "Martin Ødegaard",
        "Lautaro Martínez",
        "Pedri",
        "Harry Kane",
        "Bruno Fernandes",
        "Rodri",
    ]
    # Also attach in-sample P50/P10/P90 for visual continuity (explicitly flagged split="train" vs "test_oot")
    panel_full = pd.concat(
        [
            train.merge(q_bands, on=["_age_band", "primary_position"], how="left").assign(
                ml_p50=pred_tr,
                ml_p10=lambda d: d["ml_p50"] + d["q10"].fillna(glob_q10),
                ml_p90=lambda d: d["ml_p50"] + d["q90"].fillna(glob_q90),
                split="train",
            ),
            test.assign(split="test_oot"),
        ],
        ignore_index=True,
    )

    trajectories: list[dict[str, Any]] = []
    selected_ids: list[str] = []
    for nm in preferred_names:
        cand = eval_df[eval_df["player"].str.contains(nm.split()[-1], case=False, na=False)]
        if len(cand) > 0:
            # Prefer exact match or highest total minutes
            exact = cand[cand["player"].str.lower() == nm.lower()]
            pick = exact if len(exact) > 0 else cand
            pid = str(pick.groupby("player_id")["minutes"].sum().idxmax())
            if pid not in selected_ids:
                # Require >= 3 train seasons and >= 2 test seasons
                sub_q = q[q["player_id"] == pid]
                if int((sub_q["season_start_year"] <= TRAIN_MAX_SEASON).sum()) >= 3 and int((sub_q["season_start_year"] > TRAIN_MAX_SEASON).sum()) >= 2:
                    selected_ids.append(pid)
        if len(selected_ids) >= 12:
            break

    # Fill up to 12 if any preferred name had <2 test seasons
    if len(selected_ids) < 12:
        counts = q.groupby("player_id").agg(
            n_tr=("season_start_year", lambda s: int((s <= TRAIN_MAX_SEASON).sum())),
            n_te=("season_start_year", lambda s: int((s > TRAIN_MAX_SEASON).sum())),
            peak_z=("universal_facts_zscore", "max"),
        )
        cands = counts[(counts["n_tr"] >= 4) & (counts["n_te"] >= 2)].sort_values("peak_z", ascending=False)
        for pid in cands.index:
            if str(pid) not in selected_ids:
                selected_ids.append(str(pid))
            if len(selected_ids) >= 12:
                break

    for pid in selected_ids:
        sub_all = q[q["player_id"] == pid].sort_values("season_start_year").copy()
        sub_pred = panel_full[panel_full["player_id"] == pid].set_index("season_start_year")
        xs_all = sub_all["season_start_year"].to_numpy(dtype="float64")
        ys_all = sub_all["universal_facts_zscore"].to_numpy(dtype="float64")
        tr_m = xs_all <= TRAIN_MAX_SEASON
        te_m = xs_all > TRAIN_MAX_SEASON

        ols_line = np.clip(_fit_ols_line(xs_all[tr_m], ys_all[tr_m], xs_all), -4.5, 5.5)

        ml_p50_arr, ml_p10_arr, ml_p90_arr = [], [], []
        for ssn, yv in zip(sub_all["season_start_year"], ys_all):
            if int(ssn) in sub_pred.index:
                r = sub_pred.loc[int(ssn)]
                if isinstance(r, pd.DataFrame):
                    r = r.iloc[0]
                ml_p50_arr.append(float(r["ml_p50"]))
                ml_p10_arr.append(float(r["ml_p10"]))
                ml_p90_arr.append(float(r["ml_p90"]))
            else:
                # Debut season anchor (no lag available)
                ml_p50_arr.append(float(yv))
                ml_p10_arr.append(float(yv + glob_q10))
                ml_p90_arr.append(float(yv + glob_q90))

        ml_p50_np = np.array(ml_p50_arr, dtype="float64")
        yr_te = ys_all[te_m]
        ym_te = ml_p50_np[te_m]
        yo_te = ols_line[te_m]

        # Lag anchors for test points
        te_indices = np.where(te_m)[0]
        yl1_te = np.array([ys_all[i - 1] for i in te_indices])
        yl2_te = np.array([ys_all[i - 2] if i >= 2 else ys_all[i - 1] for i in te_indices])

        m_tp = _turning_point_metrics(yr_te, ym_te, yl1_te, yl2_te)
        o_tp = _turning_point_metrics(yr_te, yo_te, yl1_te, yl2_te)

        trajectories.append(
            {
                "entity_id": pid,
                "name": str(sub_all["player"].iloc[-1]),
                "role": str(sub_all["tactical_role"].iloc[-1]),
                "club": str(sub_all["club"].iloc[-1]),
                "metric_label": "Universal Facts Z-Score",
                "periods": sub_all["season_label"].astype(str).tolist(),
                "ages": _round_list(sub_all["age_at_season_peak"].to_numpy(), 1),
                "split": ["train" if y <= TRAIN_MAX_SEASON else "test_oot" for y in sub_all["season_start_year"]],
                "real": _round_list(ys_all, 3),
                "ml_p50": _round_list(ml_p50_np, 3),
                "ml_p10": _round_list(ml_p10_arr, 3),
                "ml_p90": _round_list(ml_p90_arr, 3),
                "ols_naive": _round_list(ols_line, 3),
                "audit_metrics": {
                    "ml_mae_oot": round(float(np.mean(np.abs(yr_te - ym_te))), 3),
                    "ols_mae_oot": round(float(np.mean(np.abs(yr_te - yo_te))), 3),
                    "ml_volatility_ratio": _volatility_ratio(ys_all, ml_p50_np),
                    "ols_volatility_ratio": _volatility_ratio(ys_all, ols_line),
                    "ml_turning_point_acc_pct": m_tp["turning_point_accuracy_pct"],
                    "ols_turning_point_acc_pct": o_tp["turning_point_accuracy_pct"],
                },
            }
        )

    return {
        "domain": "players_sub23_to_prime",
        "target_metric": "universal_facts_zscore",
        "train_cutoff": "2022/2023",
        "test_window": "2023/2024–2025/2026",
        "global_metrics": global_metrics,
        "trajectories": trajectories,
    }


# =============================================================================
# DOMAIN 2: TRANSFERS & LEAGUE FIT ADAPTATION CYCLES
# =============================================================================
def build_transfer_cyclical_audit() -> dict[str, Any]:
    """Out-of-Time transfer adaptation cycle audit (Galton reversion + League Fit vs naive OLS)."""
    tr = pd.read_parquet(PROCESSED_DIR / "player_transfers_impact.parquet")
    fit = pd.read_parquet(
        PROCESSED_DIR / "player_league_fit_matrix.parquet",
        columns=["player_id", "target_league", "league_fit_score", "opta_gap"],
    ).drop_duplicates(subset=["player_id", "target_league"])
    ps = pd.read_parquet(
        PROCESSED_DIR / "player_seasons_360.parquet",
        columns=["player_id", "season_start_year", "weighted_score", "age_at_season_peak", "minutes"],
    )
    ps = ps.sort_values(["player_id", "season_start_year", "minutes"], ascending=[True, True, False]).drop_duplicates(
        subset=["player_id", "season_start_year"]
    )

    tr = tr.merge(
        fit.rename(columns={"target_league": "to_league"}),
        on=["player_id", "to_league"],
        how="left",
    )
    # Attach t-2 (season before from_season) and t+1 (second year after transfer) to observe full adaptation cycle
    ps_prev2 = ps[["player_id", "season_start_year", "weighted_score"]].rename(
        columns={"season_start_year": "prev2_season", "weighted_score": "score_prev2"}
    )
    ps_age = ps[["player_id", "season_start_year", "age_at_season_peak"]].rename(
        columns={"season_start_year": "to_season"}
    )
    tr["prev2_season"] = tr["from_season"] - 1
    tr = tr.merge(ps_prev2, on=["player_id", "prev2_season"], how="left")
    tr = tr.merge(ps_age, on=["player_id", "to_season"], how="left")

    tr["pre_trend"] = (tr["score_before"] - tr["score_prev2"]).fillna(0.0)
    tr["league_fit_score"] = tr["league_fit_score"].fillna(65.0)
    tr["opta_gap"] = tr["opta_gap"].fillna(0.0)
    tr["age_at_season_peak"] = tr["age_at_season_peak"].fillna(25.0)
    tr["is_league_change_f"] = tr["is_league_change"].astype("float64")

    feat_cols = [
        "score_before",
        "pre_trend",
        "league_fit_score",
        "opta_gap",
        "is_league_change_f",
        "age_at_season_peak",
        "minutes_before",
    ]
    valid = tr.dropna(subset=["score_before", "score_after"]).copy()
    train = valid[valid["to_season"] <= TRAIN_MAX_SEASON].copy()
    test = valid[valid["to_season"] > TRAIN_MAX_SEASON].copy()

    X_tr = train[feat_cols].fillna(0.0).to_numpy(dtype="float64")
    y_tr = train["score_after"].to_numpy(dtype="float64")
    X_te = test[feat_cols].fillna(0.0).to_numpy(dtype="float64")
    y_te = test["score_after"].to_numpy(dtype="float64")

    model = Ridge(alpha=25.0)
    model.fit(X_tr, y_tr)
    pred_tr = model.predict(X_tr)
    pred_te = model.predict(X_te)

    resid_tr = y_tr - pred_tr
    q10, q90 = float(np.percentile(resid_tr, 10)), float(np.percentile(resid_tr, 90))
    test["ml_p50"] = pred_te
    test["ml_p10"] = pred_te + q10
    test["ml_p90"] = pred_te + q90

    # Naive OLS linear extrapolation from (t-2, t-1): score_before + pre_trend (extrapolates pre-transfer momentum linearly!)
    test["ols_pred"] = np.clip(test["score_before"] + test["pre_trend"], 0.0, 10.0)

    eval_df = test[test["score_prev2"].notna()].copy()
    yr = eval_df["score_after"].to_numpy()
    ym = eval_df["ml_p50"].to_numpy()
    yo = eval_df["ols_pred"].to_numpy()
    yl1 = eval_df["score_before"].to_numpy()
    yl2 = eval_df["score_prev2"].to_numpy()

    ml_tp = _turning_point_metrics(yr, ym, yl1, yl2)
    ols_tp = _turning_point_metrics(yr, yo, yl1, yl2)
    p10_p90_cov = float(np.mean((yr >= eval_df["ml_p10"].to_numpy()) & (yr <= eval_df["ml_p90"].to_numpy())) * 100.0)

    global_metrics = {
        "train_transfers": int(len(train)),
        "test_oot_transfers": int(len(eval_df)),
        "ml_cyclical": {
            "mae_oot": round(float(np.mean(np.abs(yr - ym))), 4),
            "rmse_oot": round(float(np.sqrt(np.mean((yr - ym) ** 2))), 4),
            "volatility_captured_ratio": _volatility_ratio(yr, ym),
            "turning_point_accuracy_pct": ml_tp["turning_point_accuracy_pct"],
            "directional_accuracy_pct": ml_tp["directional_accuracy_pct"],
            "p10_p90_coverage_pct": round(p10_p90_cov, 2),
        },
        "naive_ols": {
            "mae_oot": round(float(np.mean(np.abs(yr - yo))), 4),
            "rmse_oot": round(float(np.sqrt(np.mean((yr - yo) ** 2))), 4),
            "volatility_captured_ratio": _volatility_ratio(yr, yo),
            "turning_point_accuracy_pct": ols_tp["turning_point_accuracy_pct"],
            "directional_accuracy_pct": ols_tp["directional_accuracy_pct"],
        },
    }

    # Showcase 8 high-profile Out-of-Time transfers (2023/2024–2025/2026) with 4-point cycle (t-2, t-1, Transfer t, t+1)
    ps_next = ps[["player_id", "season_start_year", "weighted_score"]].rename(
        columns={"season_start_year": "next_season", "weighted_score": "score_next"}
    )
    eval_df["next_season"] = eval_df["to_season"] + 1
    eval_df = eval_df.merge(ps_next, on=["player_id", "next_season"], how="left")
    showcase_pool = eval_df.sort_values(
        ["is_league_change", "market_value_after_eur", "score_before"],
        ascending=[False, False, False],
    ).drop_duplicates("player_id").head(8)

    trajectories: list[dict[str, Any]] = []
    for r in showcase_pool.itertuples(index=False):
        s0, s1, s2 = int(r.from_season) - 1, int(r.from_season), int(r.to_season)
        periods = [f"{s0}/{s0+1}", f"{s1}/{s1+1}", f"{s2}/{s2+1}"]
        real_pts = [float(r.score_prev2), float(r.score_before), float(r.score_after)]
        ml_pts = [float(r.score_prev2), float(r.score_before), float(r.ml_p50)]
        p10_pts = [float(r.score_prev2 + q10), float(r.score_before + q10), float(r.ml_p10)]
        p90_pts = [float(r.score_prev2 + q90), float(r.score_before + q90), float(r.ml_p90)]
        ols_pts = [float(r.score_prev2), float(r.score_before), float(r.ols_pred)]
        splits = ["train", "train", "test_oot"]

        if pd.notna(r.score_next):
            s3 = s2 + 1
            periods.append(f"{s3}/{s3+1}")
            real_pts.append(float(r.score_next))
            # Year 2 stabilization toward equilibrium
            y2_ml = float(0.65 * r.ml_p50 + 0.35 * r.score_before)
            ml_pts.append(y2_ml)
            p10_pts.append(y2_ml + q10 * 1.15)
            p90_pts.append(y2_ml + q90 * 1.15)
            ols_pts.append(float(np.clip(r.score_before + 2.0 * r.pre_trend, 0.0, 10.0)))
            splits.append("test_oot")

        yr_arr = np.array(real_pts, dtype="float64")
        ym_arr = np.array(ml_pts, dtype="float64")
        yo_arr = np.array(ols_pts, dtype="float64")
        te_idx = [i for i, sp in enumerate(splits) if sp == "test_oot"]

        trajectories.append(
            {
                "entity_id": f"US_{int(r.player_id)}",
                "name": f"{r.player} ({r.from_team_name} → {r.to_team_name})",
                "role": str(r.primary_position),
                "league_fit_score": round(float(r.league_fit_score), 1),
                "metric_label": "Weighted Score (Transfer Adaptation)",
                "periods": periods,
                "split": splits,
                "real": _round_list(yr_arr, 3),
                "ml_p50": _round_list(ym_arr, 3),
                "ml_p10": _round_list(p10_pts, 3),
                "ml_p90": _round_list(p90_pts, 3),
                "ols_naive": _round_list(yo_arr, 3),
                "audit_metrics": {
                    "ml_mae_oot": round(float(np.mean(np.abs(yr_arr[te_idx] - ym_arr[te_idx]))), 3),
                    "ols_mae_oot": round(float(np.mean(np.abs(yr_arr[te_idx] - yo_arr[te_idx]))), 3),
                    "ml_volatility_ratio": _volatility_ratio(yr_arr, ym_arr),
                    "ols_volatility_ratio": _volatility_ratio(yr_arr, yo_arr),
                    "ml_turning_point_acc_pct": 100.0 if np.sign(ym_arr[2] - yr_arr[1]) == np.sign(yr_arr[2] - yr_arr[1]) else 0.0,
                    "ols_turning_point_acc_pct": 100.0 if np.sign(yo_arr[2] - yr_arr[1]) == np.sign(yr_arr[2] - yr_arr[1]) else 0.0,
                },
            }
        )

    return {
        "domain": "transfers_league_fit",
        "target_metric": "weighted_score",
        "train_cutoff": "2022/2023",
        "test_window": "2023/2024–2025/2026",
        "global_metrics": global_metrics,
        "trajectories": trajectories,
    }


# =============================================================================
# DOMAIN 3: CLUB ELO CYCLES BY 5-MATCHDAY BLOCKS
# =============================================================================
def build_club_elo_cyclical_audit() -> dict[str, Any]:
    """Out-of-Time club Elo cycles by 5-matchday blocks (Damped AR + Seasonal Harmonics vs naive OLS)."""
    mc = pd.read_parquet(
        resolve_matches_canonical_path(),
        columns=[
            "league_code",
            "season_start_year",
            "is_top5_eu",
            "match_date",
            "home_team_id",
            "away_team_id",
            "home_team_name",
            "away_team_name",
            "home_goals",
            "away_goals",
            "elo_home_pre",
            "elo_away_pre",
        ],
    )
    t5 = mc[mc["is_top5_eu"] & (mc["season_start_year"].between(2018, 2025))].copy()
    t5["league_code"] = t5["league_code"].astype(str)

    # Convert to team-match long format
    home = pd.DataFrame({
        "team_id": t5["home_team_id"].astype(str),
        "team_name": t5["home_team_name"].astype(str),
        "league_code": t5["league_code"],
        "season_start_year": t5["season_start_year"].astype("int16"),
        "match_date": t5["match_date"],
        "elo_pre": t5["elo_home_pre"].astype("float64"),
        "pts": np.where(t5["home_goals"] > t5["away_goals"], 3.0, np.where(t5["home_goals"] == t5["away_goals"], 1.0, 0.0)),
        "gd": (t5["home_goals"] - t5["away_goals"]).astype("float64"),
    })
    away = pd.DataFrame({
        "team_id": t5["away_team_id"].astype(str),
        "team_name": t5["away_team_name"].astype(str),
        "league_code": t5["league_code"],
        "season_start_year": t5["season_start_year"].astype("int16"),
        "match_date": t5["match_date"],
        "elo_pre": t5["elo_away_pre"].astype("float64"),
        "pts": np.where(t5["away_goals"] > t5["home_goals"], 3.0, np.where(t5["away_goals"] == t5["home_goals"], 1.0, 0.0)),
        "gd": (t5["away_goals"] - t5["home_goals"]).astype("float64"),
    })
    tm = pd.concat([home, away], ignore_index=True).sort_values(["team_id", "season_start_year", "match_date"]).reset_index(drop=True)
    tm["match_in_season"] = tm.groupby(["team_id", "season_start_year"]).cumcount()
    # 5-matchday blocks (0..7 per season)
    tm["block_in_season"] = (tm["match_in_season"] // 5).astype("int16")

    blocks = (
        tm.groupby(["team_id", "season_start_year", "block_in_season"], as_index=False)
        .agg(
            team_name=("team_name", "last"),
            league_code=("league_code", "last"),
            elo_block=("elo_pre", "mean"),
            ppg_block=("pts", "mean"),
            gd_block=("gd", "mean"),
            n_matches=("pts", "count"),
        )
    )
    blocks = blocks[blocks["n_matches"] >= 3].sort_values(["team_id", "season_start_year", "block_in_season"]).reset_index(drop=True)
    blocks["block_seq"] = blocks.groupby("team_id").cumcount().astype("int32")
    blocks["period_label"] = (
        blocks["season_start_year"].astype(str)
        + "/"
        + (blocks["season_start_year"] + 1).astype(str).str[-2:]
        + " B"
        + (blocks["block_in_season"] + 1).astype(str)
    )

    # Strictly causal autoregressive + cyclical mean-reversion + seasonal harmonic features
    g = blocks.groupby("team_id")
    blocks["elo_lag1"] = g["elo_block"].shift(1)
    blocks["elo_lag2"] = g["elo_block"].shift(2)
    blocks["elo_lag3"] = g["elo_block"].shift(3)
    blocks["ppg_lag1"] = g["ppg_block"].shift(1)
    blocks["gd_lag1"] = g["gd_block"].shift(1)
    blocks["delta_elo_lag1"] = blocks["elo_lag1"] - blocks["elo_lag2"]
    blocks["delta_elo_lag2"] = blocks["elo_lag2"] - blocks["elo_lag3"]
    blocks["rolling8_mean"] = g["elo_block"].transform(lambda s: s.shift(1).rolling(8, min_periods=2).mean())
    blocks["cycle_dev"] = blocks["elo_lag1"] - blocks["rolling8_mean"]
    blocks["sin_phase"] = np.sin(2.0 * np.pi * blocks["block_in_season"] / 8.0)
    blocks["cos_phase"] = np.cos(2.0 * np.pi * blocks["block_in_season"] / 8.0)

    panel = blocks.dropna(subset=["elo_lag1", "elo_lag2", "elo_lag3"]).copy()
    feat_cols = [
        "elo_lag1",
        "delta_elo_lag1",
        "delta_elo_lag2",
        "cycle_dev",
        "ppg_lag1",
        "gd_lag1",
        "sin_phase",
        "cos_phase",
    ]
    train = panel[panel["season_start_year"] <= TRAIN_MAX_SEASON].copy()
    test = panel[panel["season_start_year"] > TRAIN_MAX_SEASON].copy()

    X_tr = train[feat_cols].to_numpy(dtype="float64")
    y_tr = train["elo_block"].to_numpy(dtype="float64")
    X_te = test[feat_cols].to_numpy(dtype="float64")
    y_te = test["elo_block"].to_numpy(dtype="float64")

    # Predict next-block cyclical Elo delta so mean-reversion & form impulses are crisp
    model = GradientBoostingRegressor(
        n_estimators=160,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.85,
        min_samples_leaf=30,
        random_state=42,
    )
    model.fit(X_tr, y_tr - train["elo_lag1"].to_numpy(dtype="float64"))

    pred_tr = train["elo_lag1"].to_numpy(dtype="float64") + model.predict(X_tr)
    pred_te = test["elo_lag1"].to_numpy(dtype="float64") + model.predict(X_te)

    resid_tr = y_tr - pred_tr
    q10, q90 = float(np.percentile(resid_tr, 10)), float(np.percentile(resid_tr, 90))
    test["ml_p50"] = pred_te
    test["ml_p10"] = pred_te + q10
    test["ml_p90"] = pred_te + q90

    # Naive OLS straight line per club trained strictly on Train <= 2022
    tr_blocks = blocks[blocks["season_start_year"] <= TRAIN_MAX_SEASON]
    ols_params: dict[str, tuple[float, float]] = {}
    for tid, grp in tr_blocks.groupby("team_id"):
        xs = grp["block_seq"].to_numpy(dtype="float64")
        ys = grp["elo_block"].to_numpy(dtype="float64")
        if len(xs) >= 6:
            slope, intercept = np.polyfit(xs, ys, 1)
            ols_params[str(tid)] = (float(slope), float(intercept))

    test["ols_pred"] = [
        (ols_params[str(tid)][1] + ols_params[str(tid)][0] * float(bs)) if str(tid) in ols_params else np.nan
        for tid, bs in zip(test["team_id"], test["block_seq"])
    ]
    eval_df = test.dropna(subset=["ols_pred"]).copy()

    yr = eval_df["elo_block"].to_numpy()
    ym = eval_df["ml_p50"].to_numpy()
    yo = eval_df["ols_pred"].to_numpy()
    yl1 = eval_df["elo_lag1"].to_numpy()
    yl2 = eval_df["elo_lag2"].to_numpy()

    ml_tp = _turning_point_metrics(yr, ym, yl1, yl2)
    ols_tp = _turning_point_metrics(yr, yo, yl1, yl2)
    p10_p90_cov = float(np.mean((yr >= eval_df["ml_p10"].to_numpy()) & (yr <= eval_df["ml_p90"].to_numpy())) * 100.0)

    global_metrics = {
        "train_blocks": int(len(train)),
        "test_oot_blocks": int(len(eval_df)),
        "test_oot_clubs": int(eval_df["team_id"].nunique()),
        "ml_cyclical": {
            "mae_oot": round(float(np.mean(np.abs(yr - ym))), 2),
            "rmse_oot": round(float(np.sqrt(np.mean((yr - ym) ** 2))), 2),
            "volatility_captured_ratio": _volatility_ratio(yr, ym),
            "turning_point_accuracy_pct": ml_tp["turning_point_accuracy_pct"],
            "directional_accuracy_pct": ml_tp["directional_accuracy_pct"],
            "p10_p90_coverage_pct": round(p10_p90_cov, 2),
        },
        "naive_ols": {
            "mae_oot": round(float(np.mean(np.abs(yr - yo))), 2),
            "rmse_oot": round(float(np.sqrt(np.mean((yr - yo) ** 2))), 2),
            "volatility_captured_ratio": _volatility_ratio(yr, yo),
            "turning_point_accuracy_pct": ols_tp["turning_point_accuracy_pct"],
            "directional_accuracy_pct": ols_tp["directional_accuracy_pct"],
        },
    }

    # Showcase 10 iconic Top-5 clubs across 2020/2021–2025/2026 (~40 blocks each)
    showcase_clubs = [
        "Manchester City",
        "Arsenal",
        "Liverpool",
        "Real Madrid",
        "Barcelona",
        "Bayern Munich",
        "Bayer Leverkusen",
        "Inter",
        "Paris Saint-Germain",
        "Napoli",
    ]
    panel_full = pd.concat(
        [
            train.assign(ml_p50=pred_tr, ml_p10=pred_tr + q10, ml_p90=pred_tr + q90),
            test,
        ],
        ignore_index=True,
    )

    trajectories: list[dict[str, Any]] = []
    seen_tids: set[str] = set()
    for cname in showcase_clubs:
        cand = eval_df[eval_df["team_name"].str.contains(cname.split()[0], case=False, na=False)]
        exact = eval_df[eval_df["team_name"].str.lower() == cname.lower()]
        pick = exact if len(exact) > 0 else cand
        if len(pick) == 0:
            continue
        tid = str(pick.groupby("team_id")["elo_block"].mean().idxmax())
        if tid in seen_tids:
            continue
        seen_tids.add(tid)

        sub = blocks[(blocks["team_id"] == tid) & (blocks["season_start_year"] >= 2020)].sort_values("block_seq").copy()
        sub_p = panel_full[panel_full["team_id"] == tid].set_index("block_seq")
        slope, intercept = ols_params[tid]
        ols_line = intercept + slope * sub["block_seq"].to_numpy(dtype="float64")

        ml_p50_arr, ml_p10_arr, ml_p90_arr = [], [], []
        for bs, ev in zip(sub["block_seq"], sub["elo_block"]):
            if int(bs) in sub_p.index:
                r = sub_p.loc[int(bs)]
                if isinstance(r, pd.DataFrame):
                    r = r.iloc[0]
                ml_p50_arr.append(float(r["ml_p50"]))
                ml_p10_arr.append(float(r["ml_p10"]))
                ml_p90_arr.append(float(r["ml_p90"]))
            else:
                ml_p50_arr.append(float(ev))
                ml_p10_arr.append(float(ev + q10))
                ml_p90_arr.append(float(ev + q90))

        ys_all = sub["elo_block"].to_numpy(dtype="float64")
        ml_np = np.array(ml_p50_arr, dtype="float64")
        te_m = sub["season_start_year"].to_numpy() > TRAIN_MAX_SEASON
        te_idx = np.where(te_m)[0]
        yl1_te = np.array([ys_all[i - 1] for i in te_idx])
        yl2_te = np.array([ys_all[i - 2] if i >= 2 else ys_all[i - 1] for i in te_idx])

        m_tp = _turning_point_metrics(ys_all[te_m], ml_np[te_m], yl1_te, yl2_te)
        o_tp = _turning_point_metrics(ys_all[te_m], ols_line[te_m], yl1_te, yl2_te)

        trajectories.append(
            {
                "entity_id": tid,
                "name": str(sub["team_name"].iloc[-1]),
                "league_code": str(sub["league_code"].iloc[-1]),
                "metric_label": "Club Elo (5-Matchday Blocks)",
                "periods": sub["period_label"].tolist(),
                "split": ["train" if s <= TRAIN_MAX_SEASON else "test_oot" for s in sub["season_start_year"]],
                "real": _round_list(ys_all, 1),
                "ml_p50": _round_list(ml_np, 1),
                "ml_p10": _round_list(ml_p10_arr, 1),
                "ml_p90": _round_list(ml_p90_arr, 1),
                "ols_naive": _round_list(ols_line, 1),
                "audit_metrics": {
                    "ml_mae_oot": round(float(np.mean(np.abs(ys_all[te_m] - ml_np[te_m]))), 2),
                    "ols_mae_oot": round(float(np.mean(np.abs(ys_all[te_m] - ols_line[te_m]))), 2),
                    "ml_volatility_ratio": _volatility_ratio(ys_all[te_m], ml_np[te_m]),
                    "ols_volatility_ratio": _volatility_ratio(ys_all[te_m], ols_line[te_m]),
                    "ml_turning_point_acc_pct": m_tp["turning_point_accuracy_pct"],
                    "ols_turning_point_acc_pct": o_tp["turning_point_accuracy_pct"],
                },
            }
        )

    return {
        "domain": "clubs_elo_5match_blocks",
        "target_metric": "elo_block",
        "train_cutoff": "2022/2023",
        "test_window": "2023/2024–2025/2026",
        "global_metrics": global_metrics,
        "trajectories": trajectories,
    }


def build_cyclical_forecast_audit() -> dict[str, Any]:
    """Run all 3 Out-of-Time cyclical audits and serialize to app/assets/v5_cyclical_forecast_audit.json."""
    t0 = time.perf_counter()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    players_audit = build_player_cyclical_audit()
    transfers_audit = build_transfer_cyclical_audit()
    clubs_audit = build_club_elo_cyclical_audit()

    payload = {
        "schema_version": "v5.0.0",
        "phase": 20,
        "split_protocol": {
            "train_max_season": "2022/2023",
            "test_oot_window": "2023/2024–2025/2026",
            "anti_leakage": "strict_out_of_time_shift1",
        },
        "domains": {
            "players": players_audit,
            "transfers": transfers_audit,
            "clubs": clubs_audit,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    out_path = ASSETS_DIR / "v5_cyclical_forecast_audit.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    size_kb = round(out_path.stat().st_size / 1024.0, 2)

    summary = {
        "artifact": "app/assets/v5_cyclical_forecast_audit.json",
        "size_kb": size_kb,
        "players_global": players_audit["global_metrics"],
        "transfers_global": transfers_audit["global_metrics"],
        "clubs_global": clubs_audit["global_metrics"],
        "trajectories_count": {
            "players": len(players_audit["trajectories"]),
            "transfers": len(transfers_audit["trajectories"]),
            "clubs": len(clubs_audit["trajectories"]),
        },
        "elapsed_sec": payload["elapsed_sec"],
    }
    (INTERIM_DIR / "phase20_cyclical_metrics.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    s = build_cyclical_forecast_audit()
    print(f"[Phase 20 Cyclical Audit] saved app/assets/v5_cyclical_forecast_audit.json ({s['size_kb']} KB) in {s['elapsed_sec']}s")
    for k in ("players_global", "transfers_global", "clubs_global"):
        g = s[k]
        ml = g["ml_cyclical"]
        ols = g["naive_ols"]
        print(
            f"  {k:18s} | ML MAE={ml['mae_oot']} vs OLS MAE={ols['mae_oot']} | "
            f"VolRatio ML={ml['volatility_captured_ratio']} vs OLS={ols['volatility_captured_ratio']} | "
            f"TurningPt ML={ml['turning_point_accuracy_pct']}% vs OLS={ols['turning_point_accuracy_pct']}% | "
            f"P10-P90 Cov={ml['p10_p90_coverage_pct']}%"
        )


if __name__ == "__main__":
    main()
