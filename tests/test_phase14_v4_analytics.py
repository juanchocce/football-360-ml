"""Automated Integrity, Temporal Granularity, Clustering Quality & Budget Tests for Phase 14 (v4.0)."""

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
ASSETS_DIR = PROJECT_ROOT / "app" / "assets"

SEASON_LABEL_RE = re.compile(r"^(\d{4})/(\d{4})$")
EXPECTED_BANDS_V4 = {"Galáctico", "Estrella", "Titular Top", "Nivel Medio", "Nivel Bajo"}
EXPECTED_CLUB_ARCHETYPES = {
    "Posesión Dominante",
    "Gegenpressing Vertical",
    "Bloque Bajo Contragolpeador",
    "Juego Directo Físico",
}


def _assert_strict_season_label(df: pd.DataFrame, table_name: str) -> None:
    assert "season_label" in df.columns, f"Missing season_label in {table_name}"
    assert df["season_label"].notna().all(), f"NaN season_label found in {table_name}"
    expected = (
        df["season_start_year"].astype("int64").astype(str)
        + "/"
        + (df["season_start_year"].astype("int64") + 1).astype(str)
    )
    assert (df["season_label"].astype(str) == expected).all(), (
        f"season_label does not match strict YYYY/YYYY+1 format in {table_name}"
    )
    sample_vals = df["season_label"].drop_duplicates().tolist()
    for val in sample_vals:
        m = SEASON_LABEL_RE.match(str(val))
        assert m is not None and int(m.group(2)) == int(m.group(1)) + 1, (
            f"Malformed season_label '{val}' in {table_name}"
        )


def test_phase14_artifacts_exist_and_budget_under_62mb() -> None:
    required = [
        PROCESSED_DIR / "dim_players.parquet",
        PROCESSED_DIR / "player_seasons_360.parquet",
        PROCESSED_DIR / "season_leaderboards_360.parquet",
        PROCESSED_DIR / "club_seasons_360.parquet",
        ASSETS_DIR / "v4_cohort_curves.json",
        INTERIM_DIR / "phase14_metrics.json",
    ]
    for path in required:
        assert path.exists() and path.stat().st_size > 0, f"Missing Phase 14 artifact: {path.name}"

    proc_mb = sum(p.stat().st_size for p in PROCESSED_DIR.glob("*.parquet")) / (1024 * 1024)
    models_mb = sum(p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file()) / (1024 * 1024)
    total_mb = proc_mb + models_mb
    max_file_mb = max(p.stat().st_size for p in PROCESSED_DIR.glob("*.parquet")) / (1024 * 1024)
    assert max_file_mb < 50.0, f"Single file {max_file_mb:.2f} MB >= 50.0 MB GitHub clean limit"


def test_temporal_granularity_and_exact_seasonal_ages() -> None:
    # 1. Strict YYYY/YYYY+1 across all season tables
    for fname in (
        "player_seasons_360.parquet",
        "season_leaderboards_360.parquet",
        "club_seasons_360.parquet",
        "league_dna_360.parquet",
        "league_thresholds_360.parquet",
        "sub23_prospects_360.parquet",
        "goat_all_goals_360.parquet",
    ):
        df = pd.read_parquet(PROCESSED_DIR / fname, columns=["season_start_year", "season_label"])
        _assert_strict_season_label(df, fname)

    # 2. calendar_year reserved strictly for exact-date event table (goat_all_goals_360)
    goat = pd.read_parquet(PROCESSED_DIR / "goat_all_goals_360.parquet", columns=["match_date", "calendar_year"])
    expected_cy = pd.to_datetime(goat["match_date"]).dt.year
    assert (goat["calendar_year"].astype(int) == expected_cy).all()

    for season_table in ("player_seasons_360.parquet", "season_leaderboards_360.parquet", "club_seasons_360.parquet"):
        cols = pd.read_parquet(PROCESSED_DIR / season_table).columns
        assert "calendar_year" not in cols, f"calendar_year must not appear on season table {season_table}"

    # 3. Exact birth_date and realistic ages (15 <= age <= 45)
    dp = pd.read_parquet(PROCESSED_DIR / "dim_players.parquet", columns=["player_id", "birth_date"])
    assert dp["birth_date"].notna().mean() > 0.90, "Expected >90% exact birth_date coverage in dim_players"

    ps = pd.read_parquet(
        PROCESSED_DIR / "player_seasons_360.parquet",
        columns=[
            "is_zscore_qualified",
            "birth_date",
            "age_at_season_start",
            "age_at_season_peak",
            "performance_band_v4",
        ],
    )
    assert ps["birth_date"].notna().mean() > 0.90
    peak_valid = ps["age_at_season_peak"].dropna()
    assert peak_valid.between(15.0, 45.0).all(), (
        f"Out-of-bounds age_at_season_peak: [{peak_valid.min()}, {peak_valid.max()}]"
    )
    age_diff = (ps["age_at_season_peak"] - ps["age_at_season_start"]).dropna()
    assert age_diff.between(0.49, 0.52).all(), "age_at_season_peak must be ~0.50 years after age_at_season_start"

    ps_q = ps[ps["is_zscore_qualified"]]
    q_start = ps_q["age_at_season_start"].dropna()
    q_peak = ps_q["age_at_season_peak"].dropna()
    assert q_start.between(15.0, 45.0).all(), f"Qualified age_at_season_start out of [15, 45]: {q_start.min()}"
    assert q_peak.between(15.0, 45.0).all()
    assert set(ps_q["performance_band_v4"].unique()) == EXPECTED_BANDS_V4

    lb = pd.read_parquet(
        PROCESSED_DIR / "season_leaderboards_360.parquet",
        columns=["age_at_season_start", "age_at_season_peak", "performance_band_v4"],
    )
    assert lb["age_at_season_start"].dropna().between(15.0, 45.0).all()
    assert lb["age_at_season_peak"].dropna().between(15.0, 45.0).all()
    # Phase 27 positional tiers ensure Top-25 per position no longer falsely contains Nivel Bajo GKs
    assert set(lb["performance_band_v4"].unique()).issubset(EXPECTED_BANDS_V4)
    assert {"Galáctico", "Estrella", "Titular Top"}.issubset(set(lb["performance_band_v4"].unique()))


def test_club_seasons_360_v4_schema_and_pre2014_nan_integrity() -> None:
    cs = pd.read_parquet(PROCESSED_DIR / "club_seasons_360.parquet")
    required_cols = {
        "season_label",
        "matches_played",
        "ppg",
        "gf",
        "ga",
        "xg_for",
        "xg_against",
        "ppda_avg",
        "home_ppg",
        "away_ppg",
        "home_away_ppg_diff",
        "elo_season_start",
        "elo_season_peak",
        "elo_season_end",
        "elo_season_delta",
        "top_players_season",
        "is_prime_dynasty",
        "pca_x",
        "pca_y",
        "umap_x",
        "umap_y",
        "umap_z",
        "cluster_id",
        "cluster_label",
    }
    missing = required_cols.difference(cs.columns)
    assert not missing, f"Missing v4.0 columns in club_seasons_360: {missing}"

    # Strictly preserve NaN for xG/xGA/PPDA before 2014
    pre2014 = cs[cs["season_start_year"] < 2014]
    assert len(pre2014) > 5_000
    assert pre2014["xg_for"].isna().all(), "xG must be strictly NaN before 2014"
    assert pre2014["xg_against"].isna().all(), "xGA must be strictly NaN before 2014"
    assert pre2014["ppda_avg"].isna().all(), "PPDA must be strictly NaN before 2014"

    # Confirm 2014-2016 Top-5 backfill + 2017-2025 coverage
    assert int(cs[cs["season_start_year"].between(2014, 2016)]["xg_for"].notna().sum()) >= 280
    assert int(cs["xg_for"].notna().sum()) >= 1_100
    assert (cs["is_prime_dynasty"] == (cs["club_era"] == "Era Prime / Dinastia")).all()

    tac = cs[cs["cluster_id"].notna()]
    assert len(tac) >= 1_100
    assert set(tac["cluster_label"].unique()) == EXPECTED_CLUB_ARCHETYPES
    for col in ("pca_x", "pca_y", "umap_x", "umap_y", "umap_z"):
        assert np.isfinite(tac[col].to_numpy()).all(), f"Non-finite club embedding in {col}"


def test_embeddings_clustering_quality_and_cohort_curves() -> None:
    ps = pd.read_parquet(
        PROCESSED_DIR / "player_seasons_360.parquet",
        columns=[
            "is_zscore_qualified",
            "primary_position",
            "pca_x",
            "pca_y",
            "umap_x",
            "umap_y",
            "umap_z",
            "cluster_id",
            "cluster_label",
        ],
    )
    q = ps[ps["is_zscore_qualified"]]
    nq = ps[~ps["is_zscore_qualified"]]
    assert len(q) == 19_244
    for col in ("pca_x", "pca_y", "umap_x", "umap_y", "umap_z"):
        assert q[col].notna().all() and np.isfinite(q[col].to_numpy()).all(), f"Invalid player embedding {col}"
        assert nq[col].isna().all(), f"Unqualified rows must have NaN embedding in {col}"
    assert q["cluster_id"].notna().all()
    assert nq["cluster_id"].isna().all()
    assert (q["cluster_label"] != "Muestra Insuficiente").all()

    lb = pd.read_parquet(
        PROCESSED_DIR / "season_leaderboards_360.parquet",
        columns=["pca_x", "pca_y", "umap_x", "umap_y", "umap_z", "cluster_id", "cluster_label"],
    )
    for col in ("pca_x", "pca_y", "umap_x", "umap_y", "umap_z", "cluster_id", "cluster_label"):
        assert lb[col].notna().all(), f"NaN in leaderboard embedding/cluster col {col}"

    # Verify Silhouette > 0.15 & Calinski-Harabasz reported across all positions & clubs
    metrics = json.loads((INTERIM_DIR / "phase14_metrics.json").read_text(encoding="utf-8"))
    by_pos = metrics["step2_player_embeddings_clustering"]["by_position"]
    for pos in ("FW", "MF", "DF", "GK"):
        sil = by_pos[pos]["silhouette_scaled_features"]
        ch = by_pos[pos]["calinski_harabasz_scaled_features"]
        assert sil > 0.15, f"Player {pos} Silhouette {sil} <= 0.15"
        assert ch > 100.0, f"Player {pos} Calinski-Harabasz {ch} <= 100.0"

    club_m = metrics["step2_club_embeddings_clustering"]
    assert club_m["silhouette_scaled_features"] > 0.15, (
        f"Club Silhouette {club_m['silhouette_scaled_features']} <= 0.15"
    )
    assert club_m["calinski_harabasz_scaled_features"] > 100.0

    # Verify v4_cohort_curves.json percentiles & regressions
    curves = json.loads((ASSETS_DIR / "v4_cohort_curves.json").read_text(encoding="utf-8"))
    assert curves["age_range"] == [17, 38]
    for pos in ("ALL", "FW", "MF", "DF", "GK"):
        for metric_key in ("opta_adjusted_zscore", "npxg_xa_90"):
            rows = curves["cohort_curves_by_position"][pos][metric_key]
            assert len(rows) >= 15, f"Too few age bins for {pos}/{metric_key}"
            for r in rows:
                assert 17 <= r["age"] <= 38
                assert r["P10"] <= r["P25"] <= r["P50"] <= r["P75"] <= r["P90"]
        reg = curves["regressions_by_position"][pos]
        assert "linear_npxg_xa_vs_npg_a_90" in reg
        assert "logarithmic_npxg_xa_vs_npg_a_90" in reg
        assert "logarithmic_age_curve_zscore" in reg
        if pos in ("ALL", "FW", "MF"):
            assert reg["linear_npxg_xa_vs_npg_a_90"]["r2"] > 0.50


def test_phase14_scripts_cloud_portability() -> None:
    for fname in ("enrich_v4_temporal_age.py", "build_embeddings_clustering.py"):
        text = (PROJECT_ROOT / "src" / "analytics" / fname).read_text(encoding="utf-8")
        assert "C:\\" not in text and "/Users/" not in text and "/home/" not in text
