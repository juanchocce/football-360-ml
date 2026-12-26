"""Phase 11 Step 3: Consolidated Top-50 Global & Top-25 Position Season Leaderboards (2014-2025).

Produces:
- data/processed/season_leaderboards_360.parquet (< 0.8 MB, float32 + zstd-9)
- data/interim/phase11_metrics.json (consolidated Phase 11 metrics & combined storage audit <= 62.0 MB)

Strictly cloud-portable (zero hardcoded OS paths) and read-only on base_informativa/.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analytics.build_player_360 import save_compact_parquet


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "base_informativa"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MODELS_DIR = PROJECT_ROOT / "models"


def build_season_leaderboards() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build Top-50 Global and Top-25 per Position (FW, MF, DF, GK) per season (2014-2025)."""
    ps = pd.read_parquet(PROCESSED_DIR / "player_seasons_360.parquet")
    dp = pd.read_parquet(
        PROCESSED_DIR / "dim_players.parquet",
        columns=["understat_player_id", "tm_player_id", "nationality", "birth_year", "peak_market_value_eur", "current_market_value_eur"],
    )

    # Deduplicate mid-season dual-club rows to 1 qualified entry per (player_id, season_start_year)
    qual = ps[ps["is_zscore_qualified"]].copy()
    qual = qual.sort_values(["player_id", "season_start_year", "minutes"], ascending=[True, True, False])
    qual = qual.drop_duplicates(subset=["player_id", "season_start_year"], keep="first").reset_index(drop=True)

    # Clean deterministic dense rankings on the qualified cohort (zero NaNs in ranks & Z-scores)
    qual["leaderboard_rank_global"] = (
        qual.groupby("season_start_year")["weighted_score"]
        .rank(ascending=False, method="first")
        .astype("int32")
    )
    qual["leaderboard_rank_position"] = (
        qual.groupby(["season_start_year", "primary_position"])["opta_adjusted_zscore"]
        .rank(ascending=False, method="first")
        .astype("int32")
    )

    qual["is_top50_global"] = qual["leaderboard_rank_global"] <= 50
    qual["is_top25_position"] = qual["leaderboard_rank_position"] <= 25

    lb = qual[qual["is_top50_global"] | qual["is_top25_position"]].copy()

    # Join season-matched market value from Transfermarkt player_valuations.csv (fallback dim_players peak/current)
    dp_us = dp.dropna(subset=["understat_player_id"]).drop_duplicates(subset=["understat_player_id"])
    us_to_tm = dp_us.set_index("understat_player_id")["tm_player_id"].to_dict()
    us_to_nat = dp_us.set_index("understat_player_id")["nationality"].to_dict()
    us_to_by = dp_us.set_index("understat_player_id")["birth_year"].to_dict()
    us_to_peak_mv = dp_us.set_index("understat_player_id")["peak_market_value_eur"].to_dict()

    val_df = pd.read_csv(
        BASE_DIR / "Football Data from Transfermarkt" / "player_valuations.csv",
        encoding="utf-8-sig",
        usecols=["player_id", "date", "market_value_in_eur"],
        low_memory=False,
    )
    val_df["tm_player_id"] = pd.to_numeric(val_df["player_id"], errors="coerce").astype("Int32")
    val_df["val_date"] = pd.to_datetime(val_df["date"], errors="coerce")
    val_df["val_season"] = np.where(
        val_df["val_date"].dt.month >= 7,
        val_df["val_date"].dt.year,
        val_df["val_date"].dt.year - 1,
    ).astype("int16")
    val_df["mv"] = pd.to_numeric(val_df["market_value_in_eur"], errors="coerce")
    val_map = (
        val_df.sort_values("val_date")
        .dropna(subset=["tm_player_id", "mv"])
        .drop_duplicates(subset=["tm_player_id", "val_season"], keep="last")
        .set_index(["tm_player_id", "val_season"])["mv"]
        .to_dict()
    )

    tm_ids = lb["player_id"].map(us_to_tm)
    mv_vals = []
    for pid, tmid, ssn in zip(lb["player_id"], tm_ids, lb["season_start_year"]):
        v = val_map.get((int(tmid), int(ssn)), np.nan) if pd.notna(tmid) else np.nan
        if pd.isna(v):
            v = us_to_peak_mv.get(int(pid), np.nan)
        mv_vals.append(v)

    lb["market_value_eur"] = pd.Series(mv_vals, index=lb.index, dtype="float32")
    lb["nationality"] = lb["player_id"].map(us_to_nat)
    lb["birth_year"] = lb["player_id"].map(us_to_by)
    lb["age_in_season"] = (lb["season_start_year"].astype("float32") - lb["birth_year"].astype("float32")).astype("float32")

    # Ensure clean canonical column names (season_rank_global / season_rank_position match leaderboard ranks cleanly)
    lb["season_rank_global"] = lb["leaderboard_rank_global"]
    lb["season_rank_position"] = lb["leaderboard_rank_position"]

    keep_cols = [
        "season_start_year", "player_id", "player", "nationality", "age_in_season",
        "team_id", "team_name", "league_code", "primary_position", "position",
        "minutes", "matches_played", "starts",
        "season_rank_global", "season_rank_position", "is_top50_global", "is_top25_position",
        "opta_adjusted_zscore", "position_zscore", "weighted_score", "opta_rating", "factor_vs_epl",
        "goals", "np_goals", "penalties", "assists", "xg", "npxg", "xa", "xg_chain",
        "npg_90", "assists_90", "npxg_90", "xa_90",
        "clutch_weighted_goals", "points_won_estimate",
        "personal_era", "global_tier", "performance_band_v7", "market_value_eur",
    ]
    out = lb[keep_cols].sort_values(
        ["season_start_year", "season_rank_global"], ascending=[False, True]
    ).reset_index(drop=True)

    out_path = PROCESSED_DIR / "season_leaderboards_360.parquet"
    mb = save_compact_parquet(out, out_path)

    # Top-1 global per season snapshot
    top1_by_season = [
        {
            "season": int(r.season_start_year),
            "player": r.player,
            "club": r.team_name,
            "league": r.league_code,
            "pos": r.primary_position,
            "weighted_score": round(float(r.weighted_score), 3),
            "opta_zscore": round(float(r.opta_adjusted_zscore), 3),
            "np_goals": int(r.np_goals),
            "assists": int(r.assists),
        }
        for r in out[out["season_rank_global"] == 1].sort_values("season_start_year", ascending=False).itertuples(index=False)
    ]

    stats = {
        "file": "season_leaderboards_360.parquet",
        "rows": int(len(out)),
        "cols": int(out.shape[1]),
        "seasons": sorted(out["season_start_year"].unique().astype(int).tolist()),
        "top50_global_rows": int(out["is_top50_global"].sum()),
        "top25_position_rows": int(out["is_top25_position"].sum()),
        "market_value_coverage_pct": round(float(out["market_value_eur"].notna().mean() * 100.0), 2),
        "size_mb": mb,
        "season_no1_global": top1_by_season,
    }
    return out, stats


def audit_combined_storage() -> dict[str, Any]:
    proc_files = {p.name: round(p.stat().st_size / (1024 * 1024), 4) for p in sorted(PROCESSED_DIR.glob("*.parquet"))}
    mod_files = {p.name: round(p.stat().st_size / (1024 * 1024), 4) for p in sorted(MODELS_DIR.iterdir()) if p.is_file()}
    proc_mb = round(sum(proc_files.values()), 2)
    mod_mb = round(sum(mod_files.values()), 2)
    total_mb = round(proc_mb + mod_mb, 2)
    phase11_added_mb = round(
        mod_files.get("sub23_crack_lgbm.joblib", 0.0)
        + proc_files.get("sub23_prospects_360.parquet", 0.0)
        + proc_files.get("player_league_fit_matrix.parquet", 0.0)
        + proc_files.get("season_leaderboards_360.parquet", 0.0),
        4,
    )
    return {
        "processed_mb": proc_mb,
        "models_mb": mod_mb,
        "total_combined_mb": total_mb,
        "phase11_new_artifacts_mb": phase11_added_mb,
        "phase11_limit_mb": 62.0,
        "under_62mb_limit": total_mb <= 62.0,
        "models_files_mb": mod_files,
        "phase11_parquets_mb": {
            k: proc_files.get(k, 0.0)
            for k in ("sub23_prospects_360.parquet", "player_league_fit_matrix.parquet", "season_leaderboards_360.parquet")
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    _, lb_stats = build_season_leaderboards()
    storage = audit_combined_storage()

    s1_path = INTERIM_DIR / "phase11_step1_sub23_metrics.json"
    s2_path = INTERIM_DIR / "phase11_step2_compat_metrics.json"
    step1 = json.loads(s1_path.read_text(encoding="utf-8")) if s1_path.exists() else {}
    step2 = json.loads(s2_path.read_text(encoding="utf-8")) if s2_path.exists() else {}

    consolidated = {
        "phase": "Phase 11 — Sub-23 Crack Score (LightGBM + SHAP), League Fit Score & Season Leaderboards",
        "step3_elapsed_seconds": round(time.perf_counter() - t0, 2),
        "storage_audit": storage,
        "step1_sub23_potential": step1,
        "step2_league_compatibility": step2,
        "step3_season_leaderboards": lb_stats,
    }
    out_path = INTERIM_DIR / "phase11_metrics.json"
    out_path.write_text(json.dumps(consolidated, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Phase 11 Step 3 complete in {consolidated['step3_elapsed_seconds']}s -> {out_path.relative_to(PROJECT_ROOT)}")
    print(f"season_leaderboards_360={lb_stats['rows']} rows ({lb_stats['size_mb']} MB)")
    print(f"PHASE 11 NEW ARTIFACTS: {storage['phase11_new_artifacts_mb']} MB | TOTAL STORAGE: {storage['total_combined_mb']} MB (<= 62.0 MB: {storage['under_62mb_limit']})")


if __name__ == "__main__":
    main()
