"""Automated Integrity, Spatial/Biomechanics, On-Off/Resilience, Out-of-Time Cyclical Audit & 62 MB Budget Tests for Phase 20."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "app" / "assets"


def test_phase20_artifacts_and_strict_62mb_budget() -> None:
    required = [
        PROCESSED_DIR / "player_duel_zones_360.parquet",
        PROCESSED_DIR / "player_resilience_onoff_360.parquet",
        ASSETS_DIR / "v5_cyclical_forecast_audit.json",
        INTERIM_DIR / "phase20_extrapolation_audit.json",
        INTERIM_DIR / "phase20_cyclical_metrics.json",
    ]
    for path in required:
        assert path.exists() and path.stat().st_size > 0, f"Missing Phase 20 artifact: {path.name}"

    # Compact UI JSON asset (< 500 KB)
    json_kb = (ASSETS_DIR / "v5_cyclical_forecast_audit.json").stat().st_size / 1024.0
    assert json_kb < 500.0, f"v5_cyclical_forecast_audit.json too large: {json_kb:.1f} KB"

    # Combined data/processed/ + models/ <= 62.00 MB
    parquets = list(PROCESSED_DIR.glob("*.parquet"))
    proc_mb = sum(p.stat().st_size for p in parquets) / (1024 * 1024)
    models_mb = sum(p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file()) / (1024 * 1024)
    total_mb = proc_mb + models_mb
    max_file_mb = max(p.stat().st_size for p in parquets) / (1024 * 1024)

    assert total_mb <= 62.0, f"Combined data/processed/ + models/ storage {total_mb:.2f} MB > 62.00 MB"
    assert max_file_mb < 40.0, f"Single Parquet file {max_file_mb:.2f} MB >= 40.0 MB"

    # Cloud portability: zero hardcoded OS paths in Phase 20 scripts
    for script in ("build_duel_zones_and_carry_360.py", "build_cyclical_forecast_audit.py"):
        txt = (PROJECT_ROOT / "src" / "analytics" / script).read_text(encoding="utf-8")
        assert "C:\\" not in txt and "/Users/" not in txt and "/home/" not in txt, f"Hardcoded OS path in {script}"


def test_player_duel_zones_360_shares_biomechanics_and_bounds() -> None:
    dz = pd.read_parquet(PROCESSED_DIR / "player_duel_zones_360.parquet")

    assert len(dz) >= 5_000, f"Unexpectedly few duel-zone players: {len(dz)}"
    assert dz["player_id"].is_unique, "Duplicate player_id in player_duel_zones_360.parquet"
    assert {"fbref_2023", "eventos_2011_2017", "fbref+eventos"}.issubset(set(dz["zone_source"].astype(str).unique()))

    # Pitch thirds strictly in [0, 1] and sum to 1.0
    for col in ("def_third_share", "mid_third_share", "att_third_share", "box_touch_share"):
        assert dz[col].notna().all(), f"NaN found in {col}"
        assert dz[col].between(0.0, 1.0).all(), f"Out of [0, 1] in {col}"

    s3 = dz["def_third_share"] + dz["mid_third_share"] + dz["att_third_share"]
    assert np.allclose(s3.to_numpy(), 1.0, atol=1e-2), "Pitch third shares do not sum to 1.0"
    assert (dz["fouls_won_danger_90"] >= 0.0).all()
    assert (dz["duels_won_90"] >= 0.0).all()

    # Spatial realism: FW operate higher up the pitch than DF
    fw = dz[dz["primary_position"] == "FW"]
    df_pos = dz[dz["primary_position"] == "DF"]
    assert float(fw["att_third_share"].mean()) > float(df_pos["att_third_share"].mean()) + 0.20
    assert float(fw["box_touch_share"].mean()) > float(df_pos["box_touch_share"].mean()) + 0.08
    assert float(df_pos["def_third_share"].mean()) > float(fw["def_third_share"].mean()) + 0.20

    # Biomechanical evolution (ESD 2007-2016)
    bio_valid = dz[dz["bio_pace_peak"].notna()]
    assert len(bio_valid) >= 2_500, f"Too few players with ESD biomechanics: {len(bio_valid)}"
    for col in ("bio_pace_peak", "bio_dribbling_peak", "bio_finishing_peak", "bio_stamina_peak"):
        assert bio_valid[col].between(1.0, 100.0).all(), f"Out-of-bounds biomechanical peak in {col}"
    assert int(bio_valid["bio_first_year"].min()) == 2007
    assert int(bio_valid["bio_last_year"].max()) == 2016
    assert int(dz["bio_pace_delta"].notna().sum()) >= 2_000


def test_player_resilience_onoff_360_integrity_and_identities() -> None:
    ro = pd.read_parquet(PROCESSED_DIR / "player_resilience_onoff_360.parquet")

    assert len(ro) >= 8_000, f"Unexpectedly few resilience players: {len(ro)}"
    assert ro["player_id"].is_unique, "Duplicate player_id in player_resilience_onoff_360.parquet"
    assert ro["resilience_profile"].notna().all()
    assert ro["resilience_profile"].nunique() >= 4

    # All 3 resilience pillars heavily populated
    onoff = ro[ro["on_off_ppg_delta"].notna()]
    cong = ro[ro["congestion_delta"].notna()]
    rec = ro[ro["post_injury_recovery_delta"].notna()]
    assert len(onoff) >= 8_000
    assert len(cong) >= 6_000
    assert len(rec) >= 6_000

    # Exact mathematical identities across all 3 pillars
    assert onoff["ppg_on_60plus"].between(0.0, 3.0).all()
    assert onoff["ppg_off_0min"].between(0.0, 3.0).all()
    assert np.allclose(
        onoff["on_off_ppg_delta"].to_numpy(),
        (onoff["ppg_on_60plus"] - onoff["ppg_off_0min"]).to_numpy(),
        atol=2e-3,
    )
    assert np.allclose(
        cong["congestion_delta"].to_numpy(),
        (cong["npg_a_90_short_rest"] - cong["npg_a_90_normal_rest"]).to_numpy(),
        atol=2e-3,
    )
    assert np.allclose(
        rec["post_injury_recovery_delta"].to_numpy(),
        (rec["npg_a_90_post_return5"] - rec["npg_a_90_healthy_base"]).to_numpy(),
        atol=2e-3,
    )


def test_v5_cyclical_forecast_audit_oot_beats_naive_ols() -> None:
    payload = json.loads((ASSETS_DIR / "v5_cyclical_forecast_audit.json").read_text(encoding="utf-8"))

    assert payload["split_protocol"]["train_max_season"] == "2022/2023"
    assert payload["split_protocol"]["test_oot_window"] == "2023/2024–2025/2026"
    assert set(payload["domains"].keys()) == {"players", "transfers", "clubs"}

    for dkey in ("players", "transfers", "clubs"):
        dom = payload["domains"][dkey]
        gm = dom["global_metrics"]
        ml = gm["ml_cyclical"]
        ols = gm["naive_ols"]

        # Out-of-Time Cyclical ML beats Naive OLS on MAE AND Turning-Point Accuracy
        assert ml["mae_oot"] < ols["mae_oot"], (
            f"[{dkey}] Cyclical ML MAE ({ml['mae_oot']}) did not beat Naive OLS ({ols['mae_oot']})"
        )
        assert ml["turning_point_accuracy_pct"] > ols["turning_point_accuracy_pct"], (
            f"[{dkey}] Cyclical ML Turning-Point Acc ({ml['turning_point_accuracy_pct']}%) "
            f"did not beat Naive OLS ({ols['turning_point_accuracy_pct']}%)"
        )
        assert 60.0 <= ml["p10_p90_coverage_pct"] <= 95.0, (
            f"[{dkey}] Uncalibrated P10-P90 coverage: {ml['p10_p90_coverage_pct']}%"
        )
        assert ml["volatility_captured_ratio"] > 0.25, (
            f"[{dkey}] Cyclical ML volatility ratio collapsed: {ml['volatility_captured_ratio']}"
        )

        # Every showcased trajectory has consistent lengths, strict P10 <= P50 <= P90, and train+test_oot splits
        trajs = dom["trajectories"]
        assert len(trajs) >= 8, f"[{dkey}] Expected >= 8 showcased trajectories, got {len(trajs)}"
        for tr in trajs:
            n = len(tr["periods"])
            assert n >= 3
            for k in ("split", "real", "ml_p50", "ml_p10", "ml_p90", "ols_naive"):
                assert len(tr[k]) == n, f"[{dkey}] Length mismatch in {tr['name']} field {k}"
            assert "train" in tr["split"] and "test_oot" in tr["split"]
            p10 = np.array(tr["ml_p10"], dtype=float)
            p50 = np.array(tr["ml_p50"], dtype=float)
            p90 = np.array(tr["ml_p90"], dtype=float)
            assert (p10 <= p50 + 1e-6).all() and (p50 <= p90 + 1e-6).all(), f"[{dkey}] Inverted quantile bands in {tr['name']}"
            am = tr["audit_metrics"]
            for mk in ("ml_mae_oot", "ols_mae_oot", "ml_volatility_ratio", "ols_volatility_ratio", "ml_turning_point_acc_pct", "ols_turning_point_acc_pct"):
                assert mk in am and am[mk] is not None
