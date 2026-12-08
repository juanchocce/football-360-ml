"""Shared constants, anti-leakage guards, temporal splits, and calibration metrics for Phase 3."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import softmax


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MODELS_DIR = PROJECT_ROOT / "models"

CLASS_NAMES = ["H", "D", "A"]
CLASS_TO_IDX = {"H": 0, "D": 1, "A": 2}

FORBIDDEN_FEATURE_COLS: frozenset[str] = frozenset({
    # Targets & post-match outcomes
    "home_goals", "away_goals", "ftr",
    "hthg", "htag", "htr",
    "hs", "as_shots", "hst", "ast",
    "hc", "ac", "hf", "af", "hy", "ay", "hr", "ar",
    "home_xg", "away_xg", "home_npxg", "away_npxg",
    "home_ppda", "away_ppda", "home_deep", "away_deep",
    "xg_totals_unreliable", "has_xg", "xg_fixture_id", "understat_id",
    # Closing odds & post-opening line movements (strictly forbidden in pre-match X)
    "prob_close_H", "prob_close_D", "prob_close_A", "overround_close", "odds_source_close",
    "sharp_move_H", "sharp_move_D", "sharp_move_A",
    "prob_over25_close", "prob_under25_close", "overround_ou25_close", "odds_source_ou25",
    # Non-feature identifiers / raw names
    "match_id", "match_date", "home_team_id", "away_team_id",
    "home_team_name", "away_team_name", "referee", "source_group", "kickoff_time",
})


def assert_no_leakage_features(feature_cols: Iterable[str]) -> None:
    """Fail immediately if any forbidden post-match or closing-market column enters X."""
    bad = sorted(set(feature_cols) & FORBIDDEN_FEATURE_COLS)
    if bad:
        raise ValueError(f"LEAKAGE DETECTED! Forbidden columns in feature list: {bad}")


def temporal_split_masks(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strict chronological season splits: Train <= 2022, Val == 2023, Test >= 2024."""
    seasons = df["season_start_year"].to_numpy()
    train_mask = seasons <= 2022
    val_mask = seasons == 2023
    test_mask = seasons >= 2024
    return train_mask, val_mask, test_mask


def encode_target(ftr_series: pd.Series) -> np.ndarray:
    return ftr_series.map(CLASS_TO_IDX).to_numpy(dtype=np.int64)


def normalize_simplex(probs: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return p / p.sum(axis=1, keepdims=True)


def multiclass_log_loss(y_true: np.ndarray, probs: np.ndarray, eps: float = 1e-15) -> float:
    p = normalize_simplex(probs, eps=eps)
    p_true = p[np.arange(len(y_true)), y_true]
    return float(-np.mean(np.log(np.clip(p_true, eps, 1.0))))


def multiclass_brier(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = normalize_simplex(probs)
    y_oh = np.zeros_like(p)
    y_oh[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((p - y_oh) ** 2, axis=1)))


def multiclass_accuracy(y_true: np.ndarray, probs: np.ndarray) -> float:
    return float(np.mean(np.argmax(probs, axis=1) == y_true))


def multiclass_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Top-label Expected Calibration Error (ECE) on predicted max-class confidence."""
    p = normalize_simplex(probs)
    conf = np.max(p, axis=1)
    pred = np.argmax(p, axis=1)
    acc = (pred == y_true).astype(np.float64)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def fit_temperature_scaling(val_logits: np.ndarray, y_val: np.ndarray) -> float:
    """Optimize positive scalar temperature T minimizing NLL on Validation set."""
    def nll(temp: float) -> float:
        p = softmax(val_logits / temp, axis=1)
        return multiclass_log_loss(y_val, p)

    res = minimize_scalar(nll, bounds=(0.25, 4.0), method="bounded")
    return float(res.x)


def evaluate_predictions(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    p = normalize_simplex(probs)
    return {
        "n": int(len(y_true)),
        "log_loss": round(multiclass_log_loss(y_true, p), 5),
        "brier": round(multiclass_brier(y_true, p), 5),
        "accuracy": round(multiclass_accuracy(y_true, p), 5),
        "ece": round(multiclass_ece(y_true, p), 5),
    }
