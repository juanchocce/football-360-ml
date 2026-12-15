"""Automated Integrity, Anti-Anachronism, Equitable Quartile, Decoupling & 62 MB Budget Tests for Phase 19."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MODELS_DIR = PROJECT_ROOT / "models"

SEASON_LABEL_RE = re.compile(r"^(\d{4})/(\d{4})$")

OPTICAL_COLS: tuple[str, ...] = (
    "xg",
    "npxg",
    "xa",
    "xg_buildup",
    "psxg_net",
    "xg_90",
    "npxg_90",
    "xa_90",
    "xg_buildup_90",
    "psxg_net_90",
    "optical_modern_zscore",
)

EXPECTED_ROLE_WEIGHTS: dict[str, tuple[float, float]] = {
    "Delantero Centro": (0.80, 0.20),
    "Extremo / Segundo Punta": (0.60, 0.40),
    "Mediocentro Ofensivo": (0.40, 0.60),
    "Pivote / Interior": (0.20, 0.80),
    "Defensa / Arquero": (0.15, 0.85),
}


def test_phase19_artifacts_and_strict_62mb_budget() -> None:
    required = [
        PROCESSED_DIR / "player_seasons_universal_360.parquet",
        PROCESSED_DIR / "opponent_tier_splits_360.parquet",
        INTERIM_DIR / "phase19_budget.json",
        INTERIM_DIR / "phase19_tier_audit.json",
        INTERIM_DIR / "phase19_universal_audit.json",
    ]
    for path in required:
        assert path.exists() and path.stat().st_size > 0, f"Missing Phase 19 artifact: {path.name}"

    budget = json.loads((INTERIM_DIR / "phase19_budget.json").read_text(encoding="utf-8"))
    assert budget["total_saved_mb"] >= 1.5, f"Expected >= 1.5 MB savings from Parquet optimization, got {budget['total_saved_mb']}"

    parquets = list(PROCESSED_DIR.glob("*.parquet"))
    proc_mb = sum(p.stat().st_size for p in parquets) / (1024 * 1024)
    models_mb = sum(p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file()) / (1024 * 1024)
    total_mb = proc_mb + models_mb
    max_file_mb = max(p.stat().st_size for p in parquets) / (1024 * 1024)

    assert total_mb <= 62.0, f"Combined data/processed/ + models/ storage {total_mb:.2f} MB > 62.00 MB"
    assert max_file_mb < 40.0, f"Single Parquet file {max_file_mb:.2f} MB >= 40.0 MB"


def test_universal_players_coverage_2002_2026_and_goat_early_eras() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "player_seasons_universal_360.parquet")

    # Full 24-season span 2002/2003–2025/2026
    seasons = sorted(df["season_start_year"].unique().astype(int).tolist())
    assert seasons == list(range(2002, 2026)), f"Expected complete 2002..2025 coverage, got {seasons}"
    assert len(df) >= 60_000, f"Unexpectedly low universal player-seasons count: {len(df)}"
    assert not df.duplicated(subset=["player_id", "season_start_year"]).any(), "Duplicate (player_id, season_start_year) detected"

    # Strict YYYY/YYYY+1 season_label on 100% of rows
    expected_lbl = (
        df["season_start_year"].astype("int64").astype(str)
        + "/"
        + (df["season_start_year"].astype("int64") + 1).astype(str)
    )
    assert (df["season_label"].astype(str) == expected_lbl).all(), "Malformed season_label in player_seasons_universal_360"
    for val in df["season_label"].drop_duplicates().tolist():
        m = SEASON_LABEL_RE.match(str(val))
        assert m is not None and int(m.group(2)) == int(m.group(1)) + 1

    # Dual granularity preserved on exact-date event table (goat_all_goals_360)
    goat = pd.read_parquet(PROCESSED_DIR / "goat_all_goals_360.parquet", columns=["match_date", "calendar_year", "season_label"])
    assert (goat["calendar_year"].astype(int) == pd.to_datetime(goat["match_date"]).dt.year).all()

    # CR7 unbroken 2003–2014 coverage (2003/2004..2014/2015) & Messi unbroken 2004–2014 coverage
    cr7 = df[df["player_id"] == "US_2371"]
    messi = df[df["player_id"] == "US_2097"]
    cr7_years = set(cr7["season_start_year"].astype(int).tolist())
    messi_years = set(messi["season_start_year"].astype(int).tolist())
    assert set(range(2003, 2015)).issubset(cr7_years), f"Missing CR7 2003-2014 seasons: {set(range(2003, 2015)) - cr7_years}"
    assert set(range(2004, 2015)).issubset(messi_years), f"Missing Messi 2004-2014 seasons: {set(range(2004, 2015)) - messi_years}"

    # Authentic elite universal_facts_zscore for CR7 & Messi prime pre-2014 seasons
    assert cr7.loc[cr7["season_start_year"].between(2007, 2013), "universal_facts_zscore"].notna().all()
    assert float(cr7.loc[cr7["season_start_year"] == 2011, "universal_facts_zscore"].iloc[0]) >= 3.0
    assert float(messi.loc[messi["season_start_year"] == 2011, "universal_facts_zscore"].iloc[0]) >= 3.5

    # Realistic seasonal ages (15 <= age <= 45)
    valid_ages = df["age_at_season_peak"].dropna()
    assert valid_ages.between(15.0, 45.0).all(), f"Age out of bounds: [{valid_ages.min()}, {valid_ages.max()}]"


def test_strict_anti_anachronism_pre2014_optical_nan() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "player_seasons_universal_360.parquet")
    pre14 = df["season_start_year"] < 2014
    assert int(pre14.sum()) > 10_000, "Expected > 10,000 pre-2014 historical player-seasons"

    # ZERO non-null optical columns before 2014/2015 (strictly NaN, never imputed as 0)
    for col in OPTICAL_COLS:
        assert col in df.columns, f"Missing optical column {col}"
        non_nulls = int(df.loc[pre14, col].notna().sum())
        assert non_nulls == 0, f"Anti-anachronism violation: {non_nulls} non-null values in {col} before 2014/2015!"

    # Post-2014 optical_modern_zscore populated & aligned with universal_facts_zscore
    both = df[(df["season_start_year"] >= 2014) & df["optical_modern_zscore"].notna() & df["universal_facts_zscore"].notna()]
    assert len(both) >= 15_000, f"Expected >= 15,000 modern rows with both parallel indices, got {len(both)}"
    corr_dual = float(both[["universal_facts_zscore", "optical_modern_zscore"]].corr().iloc[0, 1])
    assert corr_dual >= 0.55, f"Dual parallel indices correlation too weak: r={corr_dual:.3f}"


def test_opponent_tier_splits_equitable_quartiles_and_flat_track() -> None:
    ts = pd.read_parquet(PROCESSED_DIR / "opponent_tier_splits_360.parquet")
    audit = json.loads((INTERIM_DIR / "phase19_tier_audit.json").read_text(encoding="utf-8"))

    assert len(ts) >= 50_000
    assert not ts.duplicated(subset=["player_id", "season_start_year"]).any()
    assert int(ts["season_start_year"].min()) == 2002
    assert int(ts["season_start_year"].max()) == 2025

    # Strict YYYY/YYYY+1 season_label
    expected_lbl = (
        ts["season_start_year"].astype("int64").astype(str)
        + "/"
        + (ts["season_start_year"].astype("int64") + 1).astype(str)
    )
    assert (ts["season_label"].astype(str) == expected_lbl).all()

    # Equitable seasonal quartiles (Clase A, B, C, D each ~25% within [20%, 30%])
    q_shares = audit["club_seasons_quartile_share"]
    assert set(q_shares.keys()) == {"A", "B", "C", "D"}
    for tier, share in q_shares.items():
        assert 0.20 <= share <= 0.30, f"Inequitable quartile share for Clase {tier}: {share:.4f}"
    assert abs(sum(q_shares.values()) - 1.0) < 1e-3

    # Strict monotonic opponent Elo ordering: Clase A > Clase B > Clase C > Clase D
    elo_a = float(ts["avg_elo_vs_A"].dropna().mean())
    elo_b = float(ts["avg_elo_vs_B"].dropna().mean())
    elo_c = float(ts["avg_elo_vs_C"].dropna().mean())
    elo_d = float(ts["avg_elo_vs_D"].dropna().mean())
    assert elo_a > elo_b > elo_c > elo_d, f"Non-monotonic tier Elo: A={elo_a}, B={elo_b}, C={elo_c}, D={elo_d}"

    # Clase E (UEFA Knockouts / Cups) heavily populated
    assert int((ts["minutes_vs_E"] > 0).sum()) >= 30_000

    # Exact Per-90 & Flat-Track identities
    assert (ts["minutes_vs_AB"] == (ts["minutes_vs_A"] + ts["minutes_vs_B"])).all()
    has_a = ts["minutes_vs_A"] > 0
    calc_a90 = ts.loc[has_a, "npg_a_vs_A"] * 90.0 / ts.loc[has_a, "minutes_vs_A"]
    assert np.allclose(ts.loc[has_a, "npg_a_90_vs_A"].to_numpy(), calc_a90.to_numpy(), atol=1e-2)
    assert ts.loc[~has_a, "npg_a_90_vs_A"].isna().all(), "Zero-exposure tier must be NaN, not 0.0"

    assert ts["big_game_share_AB"].dropna().between(0.0, 1.0).all()

    # Verify exact flat_track_index == tasa_D / tasa_AB on unclipped rows
    ft_sub = ts[(ts["flat_track_index"].notna()) & (ts["flat_track_index"] < 9.99) & (ts["minutes_vs_D"] > 0) & (ts["minutes_vs_AB"] > 0)]
    assert len(ft_sub) >= 10_000
    exact_d = ft_sub["npg_a_vs_D"].astype("float64") * 90.0 / ft_sub["minutes_vs_D"].astype("float64")
    exact_ab = (ft_sub["npg_a_vs_A"] + ft_sub["npg_a_vs_B"]).astype("float64") * 90.0 / ft_sub["minutes_vs_AB"].astype("float64")
    expected_ft = exact_d / exact_ab
    assert np.allclose(ft_sub["flat_track_index"].to_numpy(), expected_ft.to_numpy(), atol=2e-3)


def test_role_adaptive_finishing_playmaking_decoupling() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "player_seasons_universal_360.parquet")
    q = df[df["is_qualified"]].copy()

    # Exact 5 tactical roles and exact adaptive weights
    assert set(q["tactical_role"].astype(str).unique()) == set(EXPECTED_ROLE_WEIGHTS.keys())
    for role, (w_fin, w_cre) in EXPECTED_ROLE_WEIGHTS.items():
        sub = q[q["tactical_role"] == role]
        assert len(sub) >= 3_000, f"Too few qualified rows for role {role}: {len(sub)}"
        assert np.allclose(sub["finishing_weight"].to_numpy(), w_fin, atol=1e-4)
        assert np.allclose(sub["playmaking_weight"].to_numpy(), w_cre, atol=1e-4)
        assert np.allclose(sub["finishing_weight"] + sub["playmaking_weight"], 1.0, atol=1e-4)

    # Bounds [0, 100] and exact linear combination identity
    assert q["finishing_score_0_100"].between(0.0, 100.0).all()
    assert q["playmaking_score_0_100"].between(0.0, 100.0).all()
    assert q["role_weighted_score"].between(0.0, 100.0).all()

    expected_rw = (
        q["finishing_weight"] * q["finishing_score_0_100"]
        + q["playmaking_weight"] * q["playmaking_score_0_100"]
    )
    assert np.allclose(q["role_weighted_score"].to_numpy(), expected_rw.to_numpy(), atol=0.05)

    # Genuine decoupling (not collinear clones) & semantically valid role separation
    corr_fp = float(q[["finishing_score_0_100", "playmaking_score_0_100"]].corr().iloc[0, 1])
    assert abs(corr_fp) < 0.75, f"Finishing & Playmaking should be decoupled, got r={corr_fp:.3f}"

    role_means = q.groupby("tactical_role", observed=True)[["finishing_score_0_100", "playmaking_score_0_100"]].mean()
    assert (
        role_means.loc["Delantero Centro", "finishing_score_0_100"]
        > role_means.loc["Extremo / Segundo Punta", "finishing_score_0_100"]
        > role_means.loc["Mediocentro Ofensivo", "finishing_score_0_100"]
        > role_means.loc["Pivote / Interior", "finishing_score_0_100"]
        > role_means.loc["Defensa / Arquero", "finishing_score_0_100"]
    ), f"Finishing hierarchy across roles violated:\n{role_means}"

    # Pure #9 strikers score higher in Finishing than Playmaking; #10/#8 midfielders score higher in Playmaking
    assert role_means.loc["Delantero Centro", "finishing_score_0_100"] > role_means.loc["Delantero Centro", "playmaking_score_0_100"]
    assert role_means.loc["Mediocentro Ofensivo", "playmaking_score_0_100"] > role_means.loc["Mediocentro Ofensivo", "finishing_score_0_100"]
    assert role_means.loc["Pivote / Interior", "playmaking_score_0_100"] > role_means.loc["Pivote / Interior", "finishing_score_0_100"]
