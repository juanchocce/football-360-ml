"""Phase 27 Automated Verification Tests:
1. Strictly Positional Tiers (GK/DF/MF/FW) & Defensive Solidity (team_ga_90, clean_sheet_rate).
2. Separated Opponent Blocks (Top 5 / 6-10 / 11-15 / 16-20) & Separated Tournaments (Liga / UCL Liga / UCL KO / UEL-UECL / Cups / Supercups) + Exact Finals.
3. Availability, Consistency & Clutch >=75' (G+A) Validation (CR7, Messi, Bellingham 23/24, Gareth Bale).
4. Recalibrated Sub-23 Crack LightGBM Model (Positional Targets, Lamine Yamal, Positional Balance).
5. Storage Budget (< 50 MB/file, < 65 MB combined) & Cloud Portability.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MODELS_DIR = PROJECT_ROOT / "models"


def test_phase27_strictly_positional_tiers_and_defensive_solidity() -> None:
    ps = pd.read_parquet(PROCESSED_DIR / "player_seasons_360.parquet")
    q = ps[ps["is_zscore_qualified"]].copy()

    # Defensive solidity columns populated and bounded
    assert "team_ga_90" in ps.columns and "clean_sheet_rate" in ps.columns
    assert ps["team_ga_90"].notna().mean() >= 0.99
    assert ps["clean_sheet_rate"].notna().mean() >= 0.99
    assert ps["team_ga_90"].between(0.0, 5.0).all()
    assert ps["clean_sheet_rate"].between(0.0, 1.0).all()

    # Strictly positional tiers in performance_band_v7 & performance_band_v4
    assert "performance_band_v7" in ps.columns
    assert (ps["performance_band_v7"] == ps["performance_band_v4"]).all()

    ct = pd.crosstab(q["performance_band_v7"], q["primary_position"])
    ct_pct = pd.crosstab(q["performance_band_v7"], q["primary_position"], normalize="columns") * 100.0

    for pos in ("GK", "DF", "MF", "FW"):
        assert int(ct.loc["Galáctico", pos]) > 0, f"Zero Galáctico players for {pos}!"
        assert int(ct.loc["Estrella", pos]) > 0, f"Zero Estrella players for {pos}!"
        assert 0.5 <= float(ct_pct.loc["Galáctico", pos]) <= 2.5, f"Galáctico share out of range for {pos}: {ct_pct.loc['Galáctico', pos]:.2f}%"
        assert 2.5 <= float(ct_pct.loc["Estrella", pos]) <= 5.5, f"Estrella share out of range for {pos}: {ct_pct.loc['Estrella', pos]:.2f}%"

    # Ter Stegen 2017/18 and 2022/23 must be Galáctico or Estrella (never Nivel Bajo)
    ts_df = ps[ps["player"].astype(str).str.contains("ter Stegen", case=False, na=False)]
    for ssn in (2017, 2022):
        row = ts_df[ts_df["season_start_year"] == ssn]
        assert len(row) == 1
        assert row.iloc[0]["performance_band_v7"] in {"Galáctico", "Estrella"}, (
            f"Ter Stegen {ssn}/{ssn+1} misclassified as {row.iloc[0]['performance_band_v7']}"
        )

    # Universal 2002-2026 also carries strictly positional tiers
    pu = pd.read_parquet(PROCESSED_DIR / "player_seasons_universal_360.parquet")
    assert "performance_band_v7" in pu.columns
    assert "team_ga_90" in pu.columns and "clean_sheet_rate" in pu.columns
    pu_q = pu[pu["is_qualified"].astype(bool) & pu["universal_facts_zscore"].notna()]
    ct_u = pd.crosstab(pu_q["performance_band_v7"], pu_q["primary_position"])
    for pos in ("GK", "DF", "MF", "FW"):
        assert int(ct_u.loc["Galáctico", pos]) > 0, f"Zero Universal Galáctico for {pos}!"
        assert int(ct_u.loc["Estrella", pos]) > 0, f"Zero Universal Estrella for {pos}!"


def test_phase27_separated_opponents_tournaments_and_exact_finals() -> None:
    pcc_path = PROCESSED_DIR / "player_competitions_clutch_360.parquet"
    assert pcc_path.exists() and pcc_path.stat().st_size > 0
    df = pd.read_parquet(pcc_path)
    ot = pd.read_parquet(PROCESSED_DIR / "opponent_tier_splits_360.parquet")

    # Separated opponent blocks exist in BOTH tables (never merged A+B as sole output)
    for col in ("npg_a_90_vs_top5", "npg_a_90_vs_6_10", "npg_a_90_vs_11_15", "npg_a_90_vs_16_20"):
        assert col in df.columns, f"Missing {col} in player_competitions_clutch_360"
        assert col in ot.columns, f"Missing {col} in opponent_tier_splits_360"

    assert np.allclose(
        ot["npg_a_90_vs_top5"].fillna(-1).to_numpy(),
        ot["npg_a_90_vs_A"].fillna(-1).to_numpy(),
        atol=1e-4,
    )
    assert np.allclose(
        ot["npg_a_90_vs_6_10"].fillna(-1).to_numpy(),
        ot["npg_a_90_vs_B"].fillna(-1).to_numpy(),
        atol=1e-4,
    )

    # All 6 separated tournament buckets populated
    for col in (
        "minutes_liga",
        "minutes_ucl_group",
        "minutes_ucl_ko",
        "minutes_uel_uecl",
        "minutes_domestic_cup",
        "minutes_supercup",
    ):
        assert col in df.columns
        assert int((df[col] > 0).sum()) > 100, f"Tournament bucket {col} unexpectedly sparse"
    assert df["tournament_hierarchy_ga_90"].notna().sum() > 20_000

    # Exact finals check (NEVER inflates with Quarter-Finals / Semi-Finals)
    cr7 = df[df["player_id"] == "US_2371"]
    assert 1 <= int(cr7["goals_ucl_final"].sum()) <= 5, (
        f"CR7 exact UCL final goals out of realistic range (likely matched QF/SF): {cr7['goals_ucl_final'].sum()}"
    )

    audit = json.loads((INTERIM_DIR / "phase27_competitions_clutch_audit.json").read_text(encoding="utf-8"))
    bale = audit["validation_cases"]["Gareth Bale (career)"]
    assert bale["found"] is True
    assert 2 <= bale["goals_ucl_final"] <= 4, f"Gareth Bale exact UCL final goals unexpected: {bale['goals_ucl_final']}"


def test_phase27_availability_consistency_and_clutch_bellingham() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "player_competitions_clutch_360.parquet")

    assert df["availability_pct"].between(0.0, 100.0).all()
    valid_cons = df["consistency_index"].dropna()
    assert len(valid_cons) > 20_000
    assert valid_cons.between(0.0, 100.0).all()
    assert ((df["clutch_goals_75plus"] + df["clutch_assists_75plus"]) == df["clutch_ga_75plus"]).all()

    # Jude Bellingham 2023/24 Real Madrid clutch validation (goals + assists >=75')
    audit = json.loads((INTERIM_DIR / "phase27_competitions_clutch_audit.json").read_text(encoding="utf-8"))
    bell = audit["validation_cases"]["Jude Bellingham (2023/24)"]
    assert bell["found"] is True
    assert bell["clutch_goals_75plus"] >= 5, f"Expected >=5 clutch goals >=75' for Bellingham 23/24, got {bell['clutch_goals_75plus']}"
    assert bell["clutch_assists_75plus"] >= 3, f"Expected >=3 clutch assists >=75' for Bellingham 23/24, got {bell['clutch_assists_75plus']}"
    assert bell["clutch_ga_75plus"] >= 8
    assert bell["points_won_estimate"] >= 10.0

    cr7 = audit["validation_cases"]["Cristiano Ronaldo (career)"]
    messi = audit["validation_cases"]["Lionel Messi (career)"]
    assert cr7["clutch_goals_75plus"] >= 100 and cr7["clutch_assists_75plus"] >= 25
    assert messi["clutch_goals_75plus"] >= 100 and messi["clutch_assists_75plus"] >= 50


def test_phase27_sub23_recalibrated_positional_balance_and_yamal() -> None:
    art = joblib.load(MODELS_DIR / "sub23_crack_lgbm.joblib")
    for req_feat in ("availability_pct", "clutch_ga_75plus_90", "team_ga_90"):
        assert req_feat in art["features"], f"Missing Phase 27 feature {req_feat} in sub23_crack_lgbm"

    df = pd.read_parquet(PROCESSED_DIR / "sub23_prospects_360.parquet")
    live = df[df["split_role"] == "live_2024_2025"].copy()

    # All 4 positions represented in live cohort & healthy diversity in Top-50
    assert set(live["primary_position"].unique()) == {"FW", "MF", "DF", "GK"}
    top50_pos = live.sort_values("crack_potential_score", ascending=False).head(50)["primary_position"].value_counts()
    assert len(top50_pos) >= 3, f"Top-50 live U-23 lacks positional diversity: {top50_pos.to_dict()}"
    for pos in ("FW", "MF", "DF"):
        assert int(top50_pos.get(pos, 0)) > 0, f"Zero {pos} in Top-50 live U-23 prospects"

    # Lamine Yamal verified in live 2024-2025 cohort
    yamal = live[live["player"].astype(str).str.contains("Lamine Yamal", case=False, na=False)]
    assert len(yamal) >= 1, "Lamine Yamal missing from live_2024_2025 sub23_prospects_360!"
    assert float(yamal["crack_potential_score"].max()) >= 70.0
    assert float(yamal["elite_breakout_prob"].max()) >= 0.70


def test_phase27_storage_budget_and_cloud_portability() -> None:
    parquets = list(PROCESSED_DIR.glob("*.parquet"))
    max_mb = max(p.stat().st_size for p in parquets) / (1024 * 1024)
    proc_mb = sum(p.stat().st_size for p in parquets) / (1024 * 1024)
    mod_mb = sum(p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file()) / (1024 * 1024)
    assert max_mb < 50.0, f"Single file {max_mb:.2f} MB >= 50 MB limit"
    assert (proc_mb + mod_mb) < 65.0, f"Combined storage {proc_mb + mod_mb:.2f} MB >= 65 MB limit"

    src_text = (PROJECT_ROOT / "src" / "analytics" / "build_competitions_and_clutch_360.py").read_text(encoding="utf-8")
    assert "C:\\" not in src_text and "/Users/" not in src_text and "/home/" not in src_text
