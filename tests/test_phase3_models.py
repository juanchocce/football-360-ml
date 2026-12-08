"""Automated integrity, calibration, storage budget, and anti-leakage tests for Phase 3."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.models.common import (
    INTERIM_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    assert_no_leakage_features,
)


EXPECTED_MODELS = [
    "poisson_global.joblib",
    "lgbm_global_stats.joblib",
    "lgbm_global_hybrid.joblib",
    "lgbm_top5_xg.joblib",
    "nn_top5_embeddings.pt",
]


def test_model_artifacts_exist_and_storage_under_100mb() -> None:
    for fname in EXPECTED_MODELS:
        assert (MODELS_DIR / fname).exists(), f"Missing model artifact: {fname}"

    models_mb = sum(p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file()) / (1024 * 1024)
    proc_mb = sum(p.stat().st_size for p in PROCESSED_DIR.glob("*.parquet")) / (1024 * 1024)
    pred_mb = (PROCESSED_DIR / "test_predictions_2024_2026.parquet").stat().st_size / (1024 * 1024)

    assert models_mb < 4.0, f"models/ size {models_mb:.2f} MB exceeds 4.0 MB budget"
    assert pred_mb < 3.0, f"test_predictions_2024_2026.parquet size {pred_mb:.2f} MB exceeds 3.0 MB"
    assert (models_mb + proc_mb) < 100.0, f"Combined data/processed + models ({models_mb + proc_mb:.2f} MB) >= 100 MB"


def test_zero_leakage_in_serialized_feature_lists() -> None:
    for jname in ("poisson_global.joblib", "lgbm_global_stats.joblib", "lgbm_global_hybrid.joblib", "lgbm_top5_xg.joblib"):
        art = joblib.load(MODELS_DIR / jname)
        assert_no_leakage_features(art["features"])

    ckpt = torch.load(MODELS_DIR / "nn_top5_embeddings.pt", map_location="cpu", weights_only=False)
    assert_no_leakage_features(ckpt["features"])


def test_test_predictions_parquet_simplex_and_non_null() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "test_predictions_2024_2026.parquet")
    assert len(df) > 30_000
    assert df["match_id"].is_unique
    assert (df["season_start_year"] >= 2024).all(), "Out-of-Time test predictions must be >= 2024 only"
    assert df["top3_shap_drivers"].isna().sum() == 0

    global_triplets = [
        ("elo_prob_H", "elo_prob_D", "elo_prob_A"),
        ("poisson_prob_H", "poisson_prob_D", "poisson_prob_A"),
        ("lgbm_stats_prob_H", "lgbm_stats_prob_D", "lgbm_stats_prob_A"),
        ("lgbm_hybrid_prob_H", "lgbm_hybrid_prob_D", "lgbm_hybrid_prob_A"),
    ]
    for cols in global_triplets:
        sub = df[list(cols)]
        assert sub.isna().sum().sum() == 0, f"NaN values in {cols}"
        sums = sub.sum(axis=1).to_numpy()
        assert np.allclose(sums, 1.0, atol=1e-5), f"Probabilities in {cols} do not sum to 1.0"

    top5_triplets = [
        ("lgbm_top5_prob_H", "lgbm_top5_prob_D", "lgbm_top5_prob_A"),
        ("nn_top5_prob_H", "nn_top5_prob_D", "nn_top5_prob_A"),
        ("ens_top5_prob_H", "ens_top5_prob_D", "ens_top5_prob_A"),
    ]
    for cols in top5_triplets:
        m = df[cols[0]].notna()
        assert m.sum() == 3504, f"Expected 3,504 Top-5 test predictions for {cols}, got {m.sum()}"
        sums = df.loc[m, list(cols)].sum(axis=1).to_numpy()
        assert np.allclose(sums, 1.0, atol=1e-5), f"Probabilities in {cols} do not sum to 1.0"


def test_models_beat_uniform_and_frequency_baselines() -> None:
    metrics = json.loads((INTERIM_DIR / "phase3_metrics.json").read_text(encoding="utf-8"))
    g = metrics["global_test_evaluation"]["full_test_2024_2026"]
    unif_ll = g["uniform_baseline"]["log_loss"]
    freq_ll = g["frequency_baseline"]["log_loss"]
    for mname in ("poisson_dixon_coles", "lgbm_global_stats", "lgbm_global_hybrid"):
        assert g[mname]["log_loss"] < freq_ll < unif_ll, f"{mname} did not beat baselines"

    t5 = metrics["top5_xg_test_evaluation"]["models"]
    for mname in ("lgbm_top5_xg", "nn_top5_embeddings", "ensemble_lgbm_nn_top5"):
        assert t5[mname]["log_loss"] < freq_ll < unif_ll, f"{mname} did not beat baselines"


def test_no_hardcoded_os_paths_in_models_src() -> None:
    for py_file in (PROJECT_ROOT / "src" / "models").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "C:\\" not in text and "/Users/" not in text and "/home/" not in text
