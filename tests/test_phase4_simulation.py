"""Automated verification tests for Phase 4 simulation, CLV/Kelly, and diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.common import INTERIM_DIR, MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT


PHASE4_PARQUETS = [
    "mc_season_simulations.parquet",
    "prescriptive_backtest.parquet",
    "error_diagnostics.parquet",
]


def test_phase4_artifacts_exist_and_storage_under_100mb() -> None:
    for fname in PHASE4_PARQUETS:
        assert (PROCESSED_DIR / fname).exists(), f"Missing Phase 4 parquet: {fname}"

    new_mb = sum((PROCESSED_DIR / f).stat().st_size for f in PHASE4_PARQUETS) / (1024 * 1024)
    proc_mb = sum(p.stat().st_size for p in PROCESSED_DIR.glob("*.parquet")) / (1024 * 1024)
    models_mb = sum(p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file()) / (1024 * 1024)

    assert new_mb < 2.5, f"Phase 4 new parquets ({new_mb:.3f} MB) exceed 2.5 MB budget"
    assert (proc_mb + models_mb) < 100.0, f"Combined data/processed + models ({proc_mb + models_mb:.2f} MB) >= 100 MB"


def test_monte_carlo_title_probabilities_sum_to_one() -> None:
    mc = pd.read_parquet(PROCESSED_DIR / "mc_season_simulations.parquet")
    assert len(mc) > 200
    assert (mc["season_start_year"].isin([2024, 2025])).all()
    sums = mc.groupby(["league_code", "season_start_year"])["prob_title"].sum()
    assert np.allclose(sums.to_numpy(), 1.0, atol=1e-5), f"Title prob sums deviate from 1.0: {sums.to_dict()}"
    assert (mc["prob_top4"].between(0.0, 1.0)).all()
    assert (mc["prob_relegation"].between(0.0, 1.0)).all()


def test_prescriptive_max_drawdown_valid_range() -> None:
    bt = pd.read_parquet(PROCESSED_DIR / "prescriptive_backtest.parquet")
    assert len(bt) > 50
    assert bt["strategy"].nunique() == 3
    assert (bt["drawdown_pct"].between(0.0, 100.0)).all()
    assert (bt["bankroll"] >= 0.0).all()

    metrics = json.loads((INTERIM_DIR / "phase4_metrics.json").read_text(encoding="utf-8"))
    for s in metrics["prescriptive_clv_kelly"]["capital_strategies"]:
        assert 0.0 <= s["max_drawdown_pct"] <= 100.0


def test_error_diagnostics_populated() -> None:
    diag = pd.read_parquet(PROCESSED_DIR / "error_diagnostics.parquet")
    assert (diag["diagnostic_type"] == "upset_top25").sum() == 25
    assert (diag["diagnostic_type"] == "team_underestimated_top15").sum() == 15
    assert (diag["diagnostic_type"] == "team_overestimated_top15").sum() == 15


def test_no_hardcoded_os_paths_in_simulation_src() -> None:
    for py_file in (PROJECT_ROOT / "src" / "simulation").rglob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "C:\\" not in text and "/Users/" not in text and "/home/" not in text
