"""Architecture 1: Dual-Target Poisson Regression + Dixon-Coles Baseline.

Predicts expected goals (lambda_home, lambda_away) on Train (<= 2022),
calibrates Dixon-Coles low-score correlation rho on Val (2023), and derives
calibrated 1X2 (H/D/A), Over/Under 2.5, and BTTS probabilities from the
0..6 x 0..6 exact-score probability matrix.

Saves compact artifact: models/poisson_global.joblib
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import poisson
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.models.common import (
    INTERIM_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    assert_no_leakage_features,
    encode_target,
    evaluate_predictions,
    multiclass_log_loss,
    normalize_simplex,
    temporal_split_masks,
)


POISSON_FEATURES = [
    "elo_diff_pre",
    "H_gf_ewm5",
    "H_ga_ewm5",
    "A_gf_ewm5",
    "A_ga_ewm5",
    "H_venue_ppg_ewm5",
    "A_venue_ppg_ewm5",
    "H_season_ppg_pre",
    "A_season_ppg_pre",
]


def dixon_coles_matrix_probs(
    lam_h: np.ndarray, lam_a: np.ndarray, rho: float, max_goals: int = 6
) -> dict[str, np.ndarray]:
    """Compute 1X2, Over/Under 2.5, and BTTS probabilities from 0..6 x 0..6 Dixon-Coles grid."""
    lam_h = np.clip(np.asarray(lam_h, dtype=np.float64), 0.05, 6.0)
    lam_a = np.clip(np.asarray(lam_a, dtype=np.float64), 0.05, 6.0)

    goals = np.arange(max_goals + 1)
    # Shapes: (N, 7)
    pmf_h = poisson.pmf(goals[None, :], lam_h[:, None])
    pmf_a = poisson.pmf(goals[None, :], lam_a[:, None])
    # Outer product per match: (N, 7, 7)
    grid = pmf_h[:, :, None] * pmf_a[:, None, :]

    # Dixon-Coles low-score correlation adjustment tau(x, y)
    tau_00 = np.clip(1.0 - lam_h * lam_a * rho, 0.05, 3.0)
    tau_10 = np.clip(1.0 + lam_a * rho, 0.05, 3.0)
    tau_01 = np.clip(1.0 + lam_h * rho, 0.05, 3.0)
    tau_11 = np.clip(1.0 - rho, 0.05, 3.0)

    grid[:, 0, 0] *= tau_00
    grid[:, 1, 0] *= tau_10
    grid[:, 0, 1] *= tau_01
    grid[:, 1, 1] *= tau_11

    # Renormalize each 7x7 score matrix to sum to 1.0
    grid = np.clip(grid, 0.0, None)
    grid /= grid.sum(axis=(1, 2), keepdims=True)

    # Derive 1X2, O/U 2.5, BTTS
    i_idx, j_idx = np.meshgrid(goals, goals, indexing="ij")
    p_h = grid[:, i_idx > j_idx].sum(axis=1)
    p_d = grid[:, i_idx == j_idx].sum(axis=1)
    p_a = grid[:, i_idx < j_idx].sum(axis=1)
    probs_1x2 = normalize_simplex(np.column_stack([p_h, p_d, p_a]))

    p_over25 = np.clip(grid[:, (i_idx + j_idx) >= 3].sum(axis=1), 1e-6, 1.0 - 1e-6)
    p_btts = np.clip(grid[:, (i_idx >= 1) & (j_idx >= 1)].sum(axis=1), 1e-6, 1.0 - 1e-6)

    return {
        "probs_1x2": probs_1x2,
        "prob_over25": p_over25,
        "prob_under25": 1.0 - p_over25,
        "prob_btts": p_btts,
        "lam_home": lam_h,
        "lam_away": lam_a,
    }


def predict_poisson_artifact(artifact: dict[str, Any], df: pd.DataFrame) -> dict[str, np.ndarray]:
    X = df[artifact["features"]]
    lam_h = artifact["model_home"].predict(X)
    lam_a = artifact["model_away"].predict(X)
    return dixon_coles_matrix_probs(lam_h, lam_a, rho=float(artifact["dixon_coles_rho"]))


def main() -> None:
    t0 = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    assert_no_leakage_features(POISSON_FEATURES)
    df = pd.read_parquet(PROCESSED_DIR / "features_global_360.parquet")
    train_mask, val_mask, test_mask = temporal_split_masks(df)
    y_1x2 = encode_target(df["ftr"])

    X_train = df.loc[train_mask, POISSON_FEATURES]
    y_hg_train = df.loc[train_mask, "home_goals"].to_numpy(dtype=np.float64)
    y_ag_train = df.loc[train_mask, "away_goals"].to_numpy(dtype=np.float64)

    def make_poisson_pipe() -> Pipeline:
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("reg", PoissonRegressor(alpha=1e-2, max_iter=500)),
        ])

    model_home = make_poisson_pipe().fit(X_train, y_hg_train)
    model_away = make_poisson_pipe().fit(X_train, y_ag_train)

    # Calibrate Dixon-Coles rho strictly on Val (2023)
    X_val = df.loc[val_mask, POISSON_FEATURES]
    y_val = y_1x2[val_mask]
    lam_h_val = model_home.predict(X_val)
    lam_a_val = model_away.predict(X_val)

    def val_loss(rho_cand: float) -> float:
        out = dixon_coles_matrix_probs(lam_h_val, lam_a_val, rho=rho_cand)
        return multiclass_log_loss(y_val, out["probs_1x2"])

    opt = minimize_scalar(val_loss, bounds=(-0.25, 0.25), method="bounded")
    best_rho = float(opt.x)

    artifact = {
        "name": "poisson_dixon_coles_global",
        "features": POISSON_FEATURES,
        "model_home": model_home,
        "model_away": model_away,
        "dixon_coles_rho": best_rho,
        "max_goals": 6,
    }
    out_path = MODELS_DIR / "poisson_global.joblib"
    joblib.dump(artifact, out_path, compress=3)

    # Evaluate across Train / Val / Test
    splits_eval = {}
    for split_name, mask in [("train", train_mask), ("val", val_mask), ("test", test_mask)]:
        preds = predict_poisson_artifact(artifact, df.loc[mask])
        metrics = evaluate_predictions(y_1x2[mask], preds["probs_1x2"])
        # Over 2.5 Brier & LogLoss
        y_o25 = ((df.loc[mask, "home_goals"] + df.loc[mask, "away_goals"]) >= 3).to_numpy(dtype=np.float64)
        p_o25 = preds["prob_over25"]
        metrics["over25_log_loss"] = round(
            float(-np.mean(y_o25 * np.log(p_o25) + (1.0 - y_o25) * np.log(1.0 - p_o25))), 5
        )
        metrics["over25_brier"] = round(float(np.mean((p_o25 - y_o25) ** 2)), 5)
        splits_eval[split_name] = metrics

    summary = {
        "model": "poisson_dixon_coles_global",
        "features": POISSON_FEATURES,
        "dixon_coles_rho": round(best_rho, 5),
        "artifact_mb": round(out_path.stat().st_size / (1024 * 1024), 4),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "splits": splits_eval,
    }
    (INTERIM_DIR / "poisson_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Poisson Dixon-Coles saved ({summary['artifact_mb']} MB, rho={best_rho:.4f})")
    print("Val:", splits_eval["val"], "| Test:", splits_eval["test"])


if __name__ == "__main__":
    main()
