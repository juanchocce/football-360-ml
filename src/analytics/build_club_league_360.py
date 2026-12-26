"""Phase 6B: Historical Club Trajectories, Prime Eras & League Thresholds (1993-2026).

Generates 3 compact ZSTD-compressed Parquets in data/processed/:
  1. club_seasons_360.parquet
  2. club_career_360.parquet
  3. league_thresholds_360.parquet

And writes the unified Phase 6 summary to data/interim/phase6_metrics.json.
"""

from __future__ import annotations

import json
from src.ingestion.paths import resolve_matches_canonical_path
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analytics.build_player_360 import (
    INTERIM_DIR,
    PROCESSED_DIR,
    PROJECT_ROOT,
    save_compact_parquet,
)


MODELS_DIR = PROJECT_ROOT / "models"


def build_team_match_panel(matches: pd.DataFrame) -> pd.DataFrame:
    """Unpivot matches_canonical into chronological team-match rows."""
    h = pd.DataFrame(
        {
            "match_id": matches["match_id"].to_numpy(),
            "match_date": matches["match_date"].to_numpy(),
            "league_code": matches["league_code"].to_numpy(),
            "country_code": matches["country_code"].to_numpy(),
            "season_start_year": matches["season_start_year"].to_numpy(),
            "team_id": matches["home_team_id"].to_numpy(),
            "gf": matches["home_goals"].to_numpy(),
            "ga": matches["away_goals"].to_numpy(),
            "elo_pre": matches["elo_home_pre"].to_numpy(),
        }
    )
    a = pd.DataFrame(
        {
            "match_id": matches["match_id"].to_numpy(),
            "match_date": matches["match_date"].to_numpy(),
            "league_code": matches["league_code"].to_numpy(),
            "country_code": matches["country_code"].to_numpy(),
            "season_start_year": matches["season_start_year"].to_numpy(),
            "team_id": matches["away_team_id"].to_numpy(),
            "gf": matches["away_goals"].to_numpy(),
            "ga": matches["home_goals"].to_numpy(),
            "elo_pre": matches["elo_away_pre"].to_numpy(),
        }
    )
    panel = pd.concat([h, a], ignore_index=True)
    panel["win"] = (panel["gf"] > panel["ga"]).astype("int16")
    panel["draw"] = (panel["gf"] == panel["ga"]).astype("int16")
    panel["loss"] = (panel["gf"] < panel["ga"]).astype("int16")
    panel["pts"] = (3 * panel["win"] + panel["draw"]).astype("int16")
    panel = panel.sort_values(["team_id", "match_date", "match_id"]).reset_index(drop=True)
    return panel


def build_club_seasons(
    panel: pd.DataFrame,
    team_xg: pd.DataFrame,
    team_name_map: dict[str, str],
) -> pd.DataFrame:
    """Reconstruct complete historical standings and classify club_era per season."""
    cs = (
        panel.groupby(["league_code", "country_code", "season_start_year", "team_id"], as_index=False)
        .agg(
            matches_played=("match_id", "count"),
            wins=("win", "sum"),
            draws=("draw", "sum"),
            losses=("loss", "sum"),
            gf=("gf", "sum"),
            ga=("ga", "sum"),
            points=("pts", "sum"),
            elo_season_start=("elo_pre", "first"),
            elo_season_end=("elo_pre", "last"),
            elo_season_peak=("elo_pre", "max"),
        )
    )
    cs["gd"] = cs["gf"] - cs["ga"]
    cs["ppg"] = cs["points"] / cs["matches_played"].clip(lower=1)
    cs["win_rate"] = cs["wins"] / cs["matches_played"].clip(lower=1)
    cs["team_name"] = cs["team_id"].map(team_name_map).fillna(cs["team_id"])

    # Reconstruct league standings per (league_code, season_start_year)
    cs = cs.sort_values(
        ["league_code", "season_start_year", "points", "gd", "gf", "wins", "team_id"],
        ascending=[True, True, False, False, False, False, True],
    ).reset_index(drop=True)
    cs["rank"] = cs.groupby(["league_code", "season_start_year"]).cumcount() + 1
    cs["teams_in_league"] = cs.groupby(["league_code", "season_start_year"])["team_id"].transform("count")

    # Left-join Top-5 xG metrics
    xg_agg = (
        team_xg.groupby(["league_code", "season_start_year", "team_id"], as_index=False)
        .agg(
            xg_for=("xg", "sum"),
            xg_against=("xga", "sum"),
            npxgd=("npxgd", "sum"),
            ppda_avg=("ppda", "mean"),
        )
    )
    cs = cs.merge(xg_agg, on=["league_code", "season_start_year", "team_id"], how="left")

    # Club Era classification combining club historical PPG percentile + league rank percentile
    cs["own_ppg_pct"] = cs.groupby("team_id")["ppg"].rank(pct=True)
    denom = (cs["teams_in_league"] - 1).clip(lower=1)
    cs["league_rank_pct"] = 1.0 - (cs["rank"] - 1) / denom
    comp = 0.5 * cs["own_ppg_pct"] + 0.5 * cs["league_rank_pct"]

    is_prime = (
        (cs["rank"] == 1)
        | ((cs["league_rank_pct"] >= 0.80) & (cs["own_ppg_pct"] >= 0.70))
        | (comp >= 0.82)
    )
    is_comp = (~is_prime) & ((cs["league_rank_pct"] >= 0.58) | (comp >= 0.60))
    is_mid = (~is_prime) & (~is_comp) & ((cs["league_rank_pct"] >= 0.22) & (comp >= 0.30))

    cs["club_era"] = np.select(
        [is_prime, is_comp, is_mid],
        ["Era Prime / Dinastia", "Competitivo / Copas", "Media Tabla"],
        default="Crisis / Descenso",
    )
    return cs


def build_club_career(panel: pd.DataFrame, club_seasons: pd.DataFrame, team_name_map: dict[str, str]) -> pd.DataFrame:
    """Build consolidated all-time profile across all 1,323 clubs."""
    # Exact match-level peak Elo and date
    peak_elo_rows = (
        panel.sort_values(["team_id", "elo_pre", "match_date"], ascending=[True, False, True])
        .drop_duplicates(subset=["team_id"], keep="first")[["team_id", "elo_pre", "match_date"]]
        .rename(columns={"elo_pre": "peak_elo", "match_date": "peak_elo_date"})
    )
    peak_elo_rows["peak_elo_date"] = pd.to_datetime(peak_elo_rows["peak_elo_date"]).dt.strftime("%Y-%m-%d")

    # Primary league (most matches played)
    prim_lg = (
        club_seasons.groupby(["team_id", "league_code", "country_code"], as_index=False)["matches_played"]
        .sum()
        .sort_values(["team_id", "matches_played"], ascending=[True, False])
        .drop_duplicates(subset=["team_id"])
        .rename(columns={"league_code": "primary_league"})[["team_id", "primary_league", "country_code"]]
    )

    # Best season (prefer full campaigns with >= 15 matches)
    cs_best = (
        club_seasons.assign(_full=(club_seasons["matches_played"] >= 15).astype("int8"))
        .sort_values(["team_id", "_full", "ppg", "points"], ascending=[True, False, False, False])
        .drop_duplicates(subset=["team_id"], keep="first")[
            ["team_id", "season_start_year", "league_code", "ppg"]
        ]
        .rename(
            columns={
                "season_start_year": "best_season",
                "league_code": "best_season_league",
                "ppg": "best_season_ppg",
            }
        )
    )

    cs_aux = club_seasons.assign(
        _is_title=((club_seasons["rank"] == 1) & (club_seasons["matches_played"] >= 15)).astype("int32"),
        _is_top4=((club_seasons["rank"] <= 4) & (club_seasons["matches_played"] >= 15)).astype("int32"),
        _is_prime=(club_seasons["club_era"] == "Era Prime / Dinastia").astype("int32"),
    )
    career = (
        cs_aux.groupby("team_id", as_index=False)
        .agg(
            first_season=("season_start_year", "min"),
            last_season=("season_start_year", "max"),
            seasons_active=("season_start_year", "nunique"),
            leagues_played=("league_code", "nunique"),
            total_matches=("matches_played", "sum"),
            total_wins=("wins", "sum"),
            total_draws=("draws", "sum"),
            total_losses=("losses", "sum"),
            total_gf=("gf", "sum"),
            total_ga=("ga", "sum"),
            total_points=("points", "sum"),
            titles_or_first_place_count=("_is_title", "sum"),
            top4_count=("_is_top4", "sum"),
            prime_seasons_count=("_is_prime", "sum"),
        )
    )
    career["total_gd"] = career["total_gf"] - career["total_ga"]
    career["all_time_ppg"] = career["total_points"] / career["total_matches"].clip(lower=1)
    career["all_time_win_rate"] = career["total_wins"] / career["total_matches"].clip(lower=1)
    career["team_name"] = career["team_id"].map(team_name_map).fillna(career["team_id"])

    career = career.merge(prim_lg, on="team_id", how="left")
    career = career.merge(peak_elo_rows, on="team_id", how="left")
    career = career.merge(cs_best, on="team_id", how="left")
    career = career.sort_values(["peak_elo", "all_time_ppg"], ascending=[False, False]).reset_index(drop=True)
    return career


def build_league_thresholds(club_seasons: pd.DataFrame) -> pd.DataFrame:
    """Compute historical title, European & relegation cutoffs per complete league-season."""
    rows: list[dict[str, Any]] = []
    for (lg, cc, ssn), grp in club_seasons.groupby(["league_code", "country_code", "season_start_year"]):
        n_teams = int(len(grp))
        med_mp = float(grp["matches_played"].median())
        # Filter to completed / near-completed full league campaigns
        if n_teams < 8 or med_mp < 18:
            continue

        g = grp.sort_values("rank").reset_index(drop=True)
        champ = g.iloc[0]
        runner = g.iloc[1]
        top4_idx = min(3, n_teams - 1)
        top6_idx = min(5, n_teams - 1)
        rel_safe_idx = max(0, n_teams - 4) if n_teams >= 16 else max(0, n_teams - 3)

        rows.append(
            {
                "league_code": lg,
                "country_code": cc,
                "season_start_year": int(ssn),
                "teams_in_league": n_teams,
                "matches_per_team_median": round(med_mp, 1),
                "champion_team_id": str(champ["team_id"]),
                "champion_team_name": str(champ["team_name"]),
                "champion_points": int(champ["points"]),
                "champion_ppg": float(champ["ppg"]),
                "champion_wins": int(champ["wins"]),
                "champion_losses": int(champ["losses"]),
                "champion_gd": int(champ["gd"]),
                "runner_up_team_name": str(runner["team_name"]),
                "runner_up_points": int(runner["points"]),
                "title_margin": int(champ["points"] - runner["points"]),
                "top4_cutoff_points": int(g.iloc[top4_idx]["points"]),
                "top6_cutoff_points": int(g.iloc[top6_idx]["points"]),
                "relegation_cutoff_points": int(g.iloc[rel_safe_idx]["points"]),
                "competitiveness_index": float(g["points"].std(ddof=0)),
            }
        )

    th = pd.DataFrame(rows)
    th = th.sort_values(["league_code", "season_start_year"], ascending=[True, False]).reset_index(drop=True)
    return th


def run_club_league_360() -> dict[str, Any]:
    """Execute Phase 6B and emit unified data/interim/phase6_metrics.json."""
    matches = pd.read_parquet(resolve_matches_canonical_path())
    team_xg = pd.read_parquet(PROCESSED_DIR / "team_xg_logs.parquet")
    dim_teams = pd.read_parquet(INTERIM_DIR / "dim_teams.parquet")
    team_name_map = dim_teams.set_index("team_id")["canonical_name"].to_dict()

    panel = build_team_match_panel(matches)
    club_seasons = build_club_seasons(panel, team_xg, team_name_map)
    club_career = build_club_career(panel, club_seasons, team_name_map)
    league_thresholds = build_league_thresholds(club_seasons)

    mb_cs = save_compact_parquet(club_seasons, PROCESSED_DIR / "club_seasons_360.parquet")
    mb_cc = save_compact_parquet(club_career, PROCESSED_DIR / "club_career_360.parquet")
    mb_lt = save_compact_parquet(league_thresholds, PROCESSED_DIR / "league_thresholds_360.parquet")

    # Top-10 dynasties by peak Elo
    top10_clubs = (
        club_career.head(10)[
            [
                "team_name",
                "primary_league",
                "seasons_active",
                "total_matches",
                "all_time_ppg",
                "peak_elo",
                "peak_elo_date",
                "titles_or_first_place_count",
                "prime_seasons_count",
            ]
        ]
        .to_dict(orient="records")
    )
    for r in top10_clubs:
        r["all_time_ppg"] = round(float(r["all_time_ppg"]), 4)
        r["peak_elo"] = round(float(r["peak_elo"]), 2)

    # Top-10 most demanding Top-5 EU title campaigns (by champion_points then champion_ppg)
    top5_th = league_thresholds[league_thresholds["league_code"].isin(["E0", "SP1", "D1", "I1", "F1"])]
    top10_hardest = (
        top5_th.sort_values(["champion_points", "champion_ppg"], ascending=[False, False])
        .head(10)[
            [
                "league_code",
                "season_start_year",
                "champion_team_name",
                "champion_points",
                "champion_ppg",
                "champion_wins",
                "champion_losses",
                "runner_up_team_name",
                "runner_up_points",
                "top4_cutoff_points",
                "relegation_cutoff_points",
                "competitiveness_index",
            ]
        ]
        .to_dict(orient="records")
    )
    for r in top10_hardest:
        r["champion_ppg"] = round(float(r["champion_ppg"]), 4)
        r["competitiveness_index"] = round(float(r["competitiveness_index"]), 2)

    # Merge Phase 6A player metrics + storage audit
    p6a_path = INTERIM_DIR / "phase6a_player_metrics.json"
    p6a = json.loads(p6a_path.read_text(encoding="utf-8")) if p6a_path.exists() else {}

    proc_files = {
        p.name: round(p.stat().st_size / (1024 * 1024), 4)
        for p in sorted(PROCESSED_DIR.glob("*.parquet"))
    }
    proc_mb = round(sum(proc_files.values()), 4)
    models_mb = round(
        sum(p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file()) / (1024 * 1024),
        4,
    )

    unified = {
        "storage_audit": {
            "processed_parquets_mb": proc_mb,
            "models_mb": models_mb,
            "combined_tracked_mb": round(proc_mb + models_mb, 4),
            "budget_limit_mb": 65.0,
            "within_budget": (proc_mb + models_mb) < 65.0,
            "processed_breakdown_mb": proc_files,
        },
        "phase6a_players": p6a,
        "phase6b_clubs_leagues": {
            "artifacts": {
                "club_seasons_360.parquet": {"rows": int(len(club_seasons)), "cols": int(club_seasons.shape[1]), "size_mb": mb_cs},
                "club_career_360.parquet": {"rows": int(len(club_career)), "cols": int(club_career.shape[1]), "size_mb": mb_cc},
                "league_thresholds_360.parquet": {"rows": int(len(league_thresholds)), "cols": int(league_thresholds.shape[1]), "size_mb": mb_lt},
            },
            "club_era_distribution": club_seasons["club_era"].value_counts().to_dict(),
            "top10_club_dynasties_by_peak_elo": top10_clubs,
            "top10_most_demanding_top5_seasons": top10_hardest,
        },
    }

    out_path = INTERIM_DIR / "phase6_metrics.json"
    out_path.write_text(json.dumps(unified, indent=2, ensure_ascii=False), encoding="utf-8")
    return unified


if __name__ == "__main__":
    res = run_club_league_360()
    print(
        f"Phase 6B complete. Combined data/processed/ + models/ = "
        f"{res['storage_audit']['combined_tracked_mb']} MB (< 65 MB: {res['storage_audit']['within_budget']})"
    )
