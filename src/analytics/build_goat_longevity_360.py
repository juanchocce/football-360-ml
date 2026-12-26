"""Phase 15 Step 2: GOAT Longevity Benchmark, Dual Temporal Granularity & P99 Cohort Inflation (2002–2026).

Generates:
  - data/processed/goat_era_benchmark_360.parquet (compact float32 + ZSTD-9)
  - data/interim/phase15_metrics.json (consolidated Phase 15 metrics & storage audit <= 62.0 MB)

Explicit dual temporal granularity:
  - granularity == "season"        -> Por Temporada ("YYYY/YYYY+1")
  - granularity == "calendar_year" -> Por Año Calendario ("YYYY", strictly 1 Jan – 31 Dec)
  - granularity == "cohort_p99_season" -> Annual Top-5 EU P99 threshold evolution (2014/2015–2025/2026)

Strictly cloud-portable (zero hardcoded OS paths) and read-only on base_informativa/.
"""

from __future__ import annotations

import json
from src.ingestion.paths import resolve_matches_canonical_path
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analytics.build_player_360 import save_compact_parquet


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MODELS_DIR = PROJECT_ROOT / "models"

CORE_GOAT_IDS: dict[str, int] = {
    "Cristiano Ronaldo": 2371,
    "Lionel Messi": 2097,
    "Robert Lewandowski": 227,
    "Neymar": 2099,
}

DISPLAY_NAME_OVERRIDES: dict[str, str] = {
    "Kylian Mbappe-Lottin": "Kylian Mbappé",
}


def _max_consecutive_years(years: list[int]) -> int:
    """Return longest contiguous streak of consecutive integer years."""
    uniq = sorted(set(int(y) for y in years))
    if not uniq:
        return 0
    best = 1
    cur = 1
    for i in range(1, len(uniq)):
        if uniq[i] == uniq[i - 1] + 1:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 1
    return best


def _consolidate_top5_player_seasons(ps: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate mid-season transfers to 1 canonical Top-5 row per (player_id, season_start_year)."""
    ps_s = ps.sort_values(["player_id", "season_start_year", "minutes"], ascending=[True, True, False])
    agg = (
        ps_s.groupby(["player_id", "season_start_year"], as_index=False)
        .agg(
            player=("player", "first"),
            season_label=("season_label", "first"),
            club=("team_name", "first"),
            league_code=("league_code", "first"),
            primary_position=("primary_position", "first"),
            age_at_season_start=("age_at_season_start", "first"),
            minutes=("minutes", "sum"),
            matches_played=("matches_played", "sum"),
            league_goals=("goals", "sum"),
            league_np_goals=("np_goals", "sum"),
            league_assists=("assists", "sum"),
            npxg=("npxg", "sum"),
            xa=("xa", "sum"),
            npxg_xa_90=("npxg_xa_90", "first"),
            opta_adjusted_zscore=("opta_adjusted_zscore", "first"),
            weighted_score=("weighted_score", "first"),
            is_zscore_qualified=("is_zscore_qualified", "max"),
            global_tier=("global_tier", "first"),
            performance_band_v4=("performance_band_v4", "first"),
        )
    )
    agg["player"] = agg["player"].replace(DISPLAY_NAME_OVERRIDES)
    agg["is_zscore_qualified"] = agg["is_zscore_qualified"].astype(bool)
    return agg


def _compute_annual_p99_evolution(ps_agg: pd.DataFrame) -> pd.DataFrame:
    """Compute annual Top-5 EU P99/P95 cohort thresholds & inflation vs 2014/2015."""
    qual = ps_agg[ps_agg["is_zscore_qualified"]].copy()
    rows: list[dict[str, Any]] = []
    for (ssn, slbl), grp in qual.groupby(["season_start_year", "season_label"]):
        rows.append(
            {
                "season_start_year": int(ssn),
                "season_label": str(slbl),
                "cohort_n_qualified": int(len(grp)),
                "cohort_p99_zscore": float(np.percentile(grp["opta_adjusted_zscore"].dropna(), 99)),
                "cohort_p95_zscore": float(np.percentile(grp["opta_adjusted_zscore"].dropna(), 95)),
                "cohort_p99_weighted_score": float(np.percentile(grp["weighted_score"].dropna(), 99)),
                "cohort_p99_goals": float(np.percentile(grp["league_goals"].dropna(), 99)),
                "cohort_p99_npxg_xa_90": float(np.percentile(grp["npxg_xa_90"].dropna(), 99)),
            }
        )
    p99 = pd.DataFrame(rows).sort_values("season_start_year").reset_index(drop=True)
    base_ws = float(p99.loc[p99["season_start_year"] == 2014, "cohort_p99_weighted_score"].iloc[0])
    base_z = float(p99.loc[p99["season_start_year"] == 2014, "cohort_p99_zscore"].iloc[0])
    p99["p99_inflation_vs_2014_pct"] = (p99["cohort_p99_weighted_score"] / base_ws - 1.0) * 100.0
    p99["p99_zscore_inflation_vs_2014_pct"] = (p99["cohort_p99_zscore"] / base_z - 1.0) * 100.0
    return p99


def _select_top15_pantheon(ps_agg: pd.DataFrame) -> list[tuple[int, str]]:
    """Select the 4 Core GOATs + remaining Top-15 historical era icons (15 players total)."""
    qual = ps_agg[ps_agg["is_zscore_qualified"]].copy()
    ranking = (
        qual.groupby(["player_id", "player"], as_index=False)
        .agg(
            galactico=("global_tier", lambda s: int((s == "Galactico").sum())),
            estrella=("global_tier", lambda s: int((s == "Estrella").sum())),
            elite=("opta_adjusted_zscore", lambda s: int((s >= 1.5).sum())),
            mean_z=("opta_adjusted_zscore", "mean"),
        )
        .sort_values(["galactico", "estrella", "elite", "mean_z"], ascending=[False, False, False, False])
        .reset_index(drop=True)
    )

    selected: list[tuple[int, str]] = []
    seen: set[int] = set()
    # Guarantee all 4 Core GOATs are included first
    for gname, gid in CORE_GOAT_IDS.items():
        selected.append((gid, gname))
        seen.add(gid)

    # Fill up to exact Top-15 from the historical ranking
    for r in ranking.itertuples(index=False):
        if len(selected) >= 15:
            break
        pid = int(r.player_id)
        if pid not in seen:
            selected.append((pid, str(r.player)))
            seen.add(pid)
    return selected


def build_goat_era_benchmark() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build consolidated goat_era_benchmark_360.parquet with strict dual granularity."""
    ps = pd.read_parquet(PROCESSED_DIR / "player_seasons_360.parquet")
    goat = pd.read_parquet(PROCESSED_DIR / "goat_all_goals_360.parquet")
    pa = pd.read_parquet(
        PROCESSED_DIR / "player_appearances_top5.parquet",
        columns=["match_id", "player_id", "season_start_year", "minutes", "goals", "assists", "xg", "xa"],
    )
    matches = pd.read_parquet(
        resolve_matches_canonical_path(),
        columns=["match_id", "match_date"],
    )

    ps_agg = _consolidate_top5_player_seasons(ps)
    p99_df = _compute_annual_p99_evolution(ps_agg)
    p99_map = p99_df.set_index("season_start_year").to_dict(orient="index")

    pantheon = _select_top15_pantheon(ps_agg)
    pantheon_ids = {pid for pid, _ in pantheon}
    id_to_name = {pid: name for pid, name in pantheon}
    core_goat_id_set = set(CORE_GOAT_IDS.values())

    # 1. GOAT all-competitions goals (2002–2026) aggregated strictly by Season AND strictly by Calendar Year
    goat["player_id"] = goat["player"].map(CORE_GOAT_IDS).astype("int32")
    goat["is_ucl"] = (goat["competition"] == "UEFA Champions League").astype("int16")
    goat["is_np"] = (~goat["is_penalty"].astype(bool)).astype("int16")
    goat["is_domestic_league"] = (
        ~goat["competition"].str.contains("Champions League|Europa|Copa|Cup|Super|Club World|Troph|Pokal|DFB|Community|EFL|FA ", case=False, na=False)
    ).astype("int16")

    goat_by_season = (
        goat.groupby(["player_id", "player", "season_start_year", "season_label"], as_index=False)
        .agg(
            all_comp_goals=("minute", "count"),
            all_comp_np_goals=("is_np", "sum"),
            all_comp_clutch_goals=("is_clutch_goal", "sum"),
            all_comp_ucl_goals=("is_ucl", "sum"),
            all_comp_domestic_goals=("is_domestic_league", "sum"),
            all_comp_opta_goals=("opta_league_factor", "sum"),
            all_comp_clutch_value=("clutch_weighted_value", "sum"),
            primary_club_goat=("club", lambda s: s.mode().iloc[0] if len(s) > 0 else ""),
        )
    )

    goat_by_cal = (
        goat.groupby(["player_id", "player", "calendar_year"], as_index=False)
        .agg(
            all_comp_goals=("minute", "count"),
            all_comp_np_goals=("is_np", "sum"),
            all_comp_clutch_goals=("is_clutch_goal", "sum"),
            all_comp_ucl_goals=("is_ucl", "sum"),
            all_comp_domestic_goals=("is_domestic_league", "sum"),
            all_comp_opta_goals=("opta_league_factor", "sum"),
            all_comp_clutch_value=("clutch_weighted_value", "sum"),
            primary_club_goat=("club", lambda s: s.mode().iloc[0] if len(s) > 0 else ""),
        )
    )

    # 2. Exact 1 Jan – 31 Dec Top-5 league totals (2017–2026) for all Top-15 players via player_appearances_top5
    pa_pan = pa[pa["player_id"].isin(pantheon_ids)].merge(matches, on="match_id", how="left")
    pa_pan["calendar_year"] = pd.to_datetime(pa_pan["match_date"], errors="coerce").dt.year.astype("Int16")
    pa_cal = (
        pa_pan.dropna(subset=["calendar_year"])
        .groupby(["player_id", "calendar_year"], as_index=False)
        .agg(
            minutes=("minutes", "sum"),
            matches_played=("match_id", "nunique"),
            league_goals=("goals", "sum"),
            league_assists=("assists", "sum"),
            xg_cal=("xg", "sum"),
            xa_cal=("xa", "sum"),
        )
    )

    # 3. Build SEASON rows (granularity == "season") for all 15 players
    ps_pan = ps_agg[ps_agg["player_id"].isin(pantheon_ids)].copy()
    ps_pan["player"] = ps_pan["player_id"].map(id_to_name)

    season_frames = pd.merge(
        goat_by_season,
        ps_pan,
        on=["player_id", "player", "season_start_year", "season_label"],
        how="outer",
    )
    season_frames["granularity"] = "season"
    season_frames["period_year"] = season_frames["season_start_year"].astype("int16")
    season_frames["period_label"] = season_frames["season_label"].astype(str)
    season_frames["club"] = season_frames["club"].fillna(season_frames["primary_club_goat"])
    season_frames["is_core_goat"] = season_frames["player_id"].isin(core_goat_id_set)

    # Attach annual P99 cohort thresholds to seasonal rows (2014/2015–2025/2026)
    for col in (
        "cohort_n_qualified",
        "cohort_p99_zscore",
        "cohort_p95_zscore",
        "cohort_p99_weighted_score",
        "cohort_p99_goals",
        "cohort_p99_npxg_xa_90",
        "p99_inflation_vs_2014_pct",
    ):
        season_frames[col] = season_frames["period_year"].map(
            {yr: vals[col] for yr, vals in p99_map.items()}
        )
    season_frames["margin_above_p99_zscore"] = (
        season_frames["opta_adjusted_zscore"] - season_frames["cohort_p99_zscore"]
    )

    # 4. Build CALENDAR YEAR rows (granularity == "calendar_year") for all 15 players
    pa_cal["player"] = pa_cal["player_id"].map(id_to_name)
    cal_frames = pd.merge(
        goat_by_cal,
        pa_cal,
        on=["player_id", "player", "calendar_year"],
        how="outer",
    )
    cal_frames["granularity"] = "calendar_year"
    cal_frames["period_year"] = cal_frames["calendar_year"].astype("int16")
    cal_frames["period_label"] = cal_frames["calendar_year"].astype(int).astype(str)
    cal_frames["club"] = cal_frames["primary_club_goat"].fillna("")
    cal_frames["is_core_goat"] = cal_frames["player_id"].isin(core_goat_id_set)
    cal_frames["npxg"] = np.nan
    cal_frames["xa"] = cal_frames["xa_cal"]
    cal_frames["opta_adjusted_zscore"] = np.nan
    cal_frames["weighted_score"] = np.nan
    cal_frames["global_tier"] = None
    cal_frames["performance_band_v4"] = None
    cal_frames["league_code"] = None
    cal_frames["league_np_goals"] = np.nan
    cal_frames["age_at_season_start"] = np.nan
    for col in (
        "cohort_n_qualified",
        "cohort_p99_zscore",
        "cohort_p95_zscore",
        "cohort_p99_weighted_score",
        "cohort_p99_goals",
        "cohort_p99_npxg_xa_90",
        "p99_inflation_vs_2014_pct",
        "margin_above_p99_zscore",
    ):
        cal_frames[col] = np.nan

    # 5. Compute player-level Dominance Streak & Prime Intensity vs Longevity summaries
    player_summaries: dict[int, dict[str, Any]] = {}
    summary_records: list[dict[str, Any]] = []

    for pid, pname in pantheon:
        s_sub = season_frames[season_frames["player_id"] == pid].sort_values("period_year")
        c_sub = cal_frames[cal_frames["player_id"] == pid].sort_values("period_year")

        # Top-5 Understat era streaks (2014–2025)
        gal_years_t5 = s_sub.loc[s_sub["global_tier"] == "Galactico", "period_year"].tolist()
        top_tier_years_t5 = s_sub.loc[s_sub["global_tier"].isin(["Galactico", "Estrella"]), "period_year"].tolist()

        # Full-era 2002–2026 elite seasons: Top-5 Galactico/Estrella OR >=25 club goals in GOAT log
        full_gal_mask = (s_sub["global_tier"] == "Galactico") | (s_sub["all_comp_goals"].fillna(0) >= 25)
        full_elite_mask = (
            s_sub["global_tier"].isin(["Galactico", "Estrella"])
            | (s_sub["all_comp_goals"].fillna(0) >= 20)
        )
        full_gal_years = s_sub.loc[full_gal_mask, "period_year"].tolist()
        full_elite_years = s_sub.loc[full_elite_mask, "period_year"].tolist()

        consec_gal_t5 = _max_consecutive_years(gal_years_t5)
        consec_gal_all = _max_consecutive_years(full_gal_years)
        consec_top_tier = _max_consecutive_years(top_tier_years_t5)
        longevity_yrs = int(len(set(full_elite_years)))

        z_vals = sorted(s_sub["opta_adjusted_zscore"].dropna().tolist(), reverse=True)
        peak_1yr_z = float(z_vals[0]) if z_vals else np.nan
        peak_3yr_z = float(np.mean(z_vals[:3])) if z_vals else np.nan

        # Goals peak by season vs calendar year
        goal_col_s = s_sub["all_comp_goals"].fillna(s_sub["league_goals"])
        goal_col_c = c_sub["all_comp_goals"].fillna(c_sub["league_goals"])
        peak_s_goals = int(goal_col_s.max()) if goal_col_s.notna().any() else 0
        peak_s_lbl = str(s_sub.loc[goal_col_s.idxmax(), "period_label"]) if goal_col_s.notna().any() else ""
        peak_c_goals = int(goal_col_c.max()) if goal_col_c.notna().any() else 0
        peak_c_lbl = str(c_sub.loc[goal_col_c.idxmax(), "period_label"]) if goal_col_c.notna().any() else ""

        # Prime intensity vs longevity ratio & archetype
        intensity_longevity_ratio = (
            float(peak_3yr_z / max(longevity_yrs / 5.0, 0.5)) if np.isfinite(peak_3yr_z) else np.nan
        )
        if longevity_yrs >= 10:
            dom_arch = "Dinastía Sostenida (10+ años)"
        elif longevity_yrs >= 6:
            dom_arch = "Élite Prolongada (6–9 años)"
        else:
            dom_arch = "Pico Explosivo Acotado (1–5 años)"

        # Composite 0–100 longevity dominance index
        norm_z = min(max((peak_3yr_z if np.isfinite(peak_3yr_z) else 2.0) / 4.5, 0.0), 1.0)
        norm_long = min(longevity_yrs / 18.0, 1.0)
        norm_streak = min(consec_gal_all / 13.0, 1.0)
        dom_score = round((0.40 * norm_z + 0.35 * norm_long + 0.25 * norm_streak) * 100.0, 2)

        meta = {
            "consecutive_galactic_seasons": int(consec_gal_all),
            "consecutive_galactic_seasons_top5": int(consec_gal_t5),
            "consecutive_top_tier_seasons": int(consec_top_tier),
            "longevity_elite_years": longevity_yrs,
            "peak_1yr_zscore": round(peak_1yr_z, 4) if np.isfinite(peak_1yr_z) else np.nan,
            "peak_3yr_intensity": round(peak_3yr_z, 4) if np.isfinite(peak_3yr_z) else np.nan,
            "prime_intensity_vs_longevity": round(intensity_longevity_ratio, 4) if np.isfinite(intensity_longevity_ratio) else np.nan,
            "longevity_dominance_score": dom_score,
            "dominance_archetype": dom_arch,
            "peak_season_goals": peak_s_goals,
            "peak_season_label": peak_s_lbl,
            "peak_calendar_year_goals": peak_c_goals,
            "peak_calendar_year_label": peak_c_lbl,
        }
        player_summaries[pid] = meta
        summary_records.append(
            {
                "player_id": pid,
                "player": pname,
                "is_core_goat": pid in core_goat_id_set,
                **meta,
            }
        )

    # 6. Combine season rows + calendar_year rows + cohort_p99_season rows
    common_cols = [
        "granularity", "player_id", "player", "is_core_goat",
        "period_year", "period_label", "club", "league_code", "age_at_season_start",
        "minutes", "matches_played",
        "all_comp_goals", "all_comp_np_goals", "all_comp_clutch_goals",
        "all_comp_ucl_goals", "all_comp_domestic_goals",
        "all_comp_opta_goals", "all_comp_clutch_value",
        "league_goals", "league_np_goals", "league_assists", "npxg", "xa",
        "opta_adjusted_zscore", "weighted_score", "global_tier", "performance_band_v4",
        "cohort_n_qualified", "cohort_p99_zscore", "cohort_p95_zscore",
        "cohort_p99_weighted_score", "cohort_p99_goals", "cohort_p99_npxg_xa_90",
        "p99_inflation_vs_2014_pct", "margin_above_p99_zscore",
    ]
    for col in common_cols:
        if col not in season_frames.columns:
            season_frames[col] = np.nan
        if col not in cal_frames.columns:
            cal_frames[col] = np.nan

    # Dedicated cohort P99 evolution rows (12 seasons 2014/2015–2025/2026)
    p99_rows = p99_df.copy()
    p99_rows["granularity"] = "cohort_p99_season"
    p99_rows["player_id"] = np.int32(-1)
    p99_rows["player"] = "TOP5_COHORT_P99"
    p99_rows["is_core_goat"] = False
    p99_rows["period_year"] = p99_rows["season_start_year"].astype("int16")
    p99_rows["period_label"] = p99_rows["season_label"].astype(str)
    for col in common_cols:
        if col not in p99_rows.columns:
            p99_rows[col] = np.nan

    out = pd.concat(
        [season_frames[common_cols], cal_frames[common_cols], p99_rows[common_cols]],
        ignore_index=True,
    )

    # Attach player-level longevity/dominance columns
    for col in (
        "consecutive_galactic_seasons",
        "consecutive_galactic_seasons_top5",
        "consecutive_top_tier_seasons",
        "longevity_elite_years",
        "peak_1yr_zscore",
        "peak_3yr_intensity",
        "prime_intensity_vs_longevity",
        "longevity_dominance_score",
        "dominance_archetype",
        "peak_season_goals",
        "peak_season_label",
        "peak_calendar_year_goals",
        "peak_calendar_year_label",
    ):
        out[col] = out["player_id"].map({pid: m[col] for pid, m in player_summaries.items()})

    out["player_id"] = out["player_id"].astype("int32")
    out["period_year"] = out["period_year"].astype("int16")
    out = out.sort_values(["granularity", "player", "period_year"]).reset_index(drop=True)

    mb = save_compact_parquet(out, PROCESSED_DIR / "goat_era_benchmark_360.parquet")

    # Verify exact goal conservation between season and calendar_year for the 4 core GOATs
    conservation: dict[str, dict[str, int]] = {}
    for gname, gid in CORE_GOAT_IDS.items():
        s_tot = int(out[(out["granularity"] == "season") & (out["player_id"] == gid)]["all_comp_goals"].sum())
        c_tot = int(out[(out["granularity"] == "calendar_year") & (out["player_id"] == gid)]["all_comp_goals"].sum())
        conservation[gname] = {"season_total": s_tot, "calendar_year_total": c_tot, "diff": s_tot - c_tot}

    summary_records.sort(key=lambda r: r["longevity_dominance_score"], reverse=True)
    stats = {
        "file": "goat_era_benchmark_360.parquet",
        "rows": int(len(out)),
        "cols": int(out.shape[1]),
        "size_mb": mb,
        "granularity_counts": out["granularity"].value_counts().to_dict(),
        "pantheon_players_count": len(pantheon),
        "goat_goal_conservation_season_vs_calendar": conservation,
        "pantheon_longevity_ranking": summary_records,
        "p99_cohort_evolution": p99_df.round(4).to_dict(orient="records"),
    }
    return out, stats


def audit_combined_storage() -> dict[str, Any]:
    """Audit combined MiB storage of data/processed/ + models/ against strict 62.0 MB budget."""
    proc_files = {
        p.name: round(p.stat().st_size / (1024 * 1024), 4)
        for p in sorted(PROCESSED_DIR.glob("*.parquet"))
    }
    mod_files = {
        p.name: round(p.stat().st_size / (1024 * 1024), 4)
        for p in sorted(MODELS_DIR.iterdir())
        if p.is_file()
    }
    proc_mb = round(sum(proc_files.values()), 2)
    mod_mb = round(sum(mod_files.values()), 2)
    total_mb = round(proc_mb + mod_mb, 2)
    phase15_added_mb = round(
        proc_files.get("youth_development_360.parquet", 0.0)
        + proc_files.get("club_league_development_lift_360.parquet", 0.0)
        + proc_files.get("goat_era_benchmark_360.parquet", 0.0),
        4,
    )
    return {
        "processed_mb": proc_mb,
        "models_mb": mod_mb,
        "total_combined_mb": total_mb,
        "phase15_new_artifacts_mb": phase15_added_mb,
        "budget_limit_mb": 62.0,
        "remaining_headroom_mb": round(62.0 - total_mb, 2),
        "under_62mb_limit": total_mb <= 62.0,
        "phase15_parquets_mb": {
            k: proc_files.get(k, 0.0)
            for k in (
                "youth_development_360.parquet",
                "club_league_development_lift_360.parquet",
                "goat_era_benchmark_360.parquet",
            )
        },
    }


def main() -> None:
    t0 = time.perf_counter()
    _, goat_stats = build_goat_era_benchmark()
    storage = audit_combined_storage()

    s1_path = INTERIM_DIR / "phase15_step1_youth_metrics.json"
    step1 = json.loads(s1_path.read_text(encoding="utf-8")) if s1_path.exists() else {}

    consolidated = {
        "phase": "Phase 15 — Youth-to-Prime Longitudinal Engine, Club/League Development Lift & GOAT Longevity Benchmark",
        "step2_elapsed_seconds": round(time.perf_counter() - t0, 2),
        "storage_audit": storage,
        "step1_youth_and_lift": step1,
        "step2_goat_longevity_benchmark": goat_stats,
    }
    out_path = INTERIM_DIR / "phase15_metrics.json"
    out_path.write_text(json.dumps(consolidated, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Phase 15 Step 2 complete in {consolidated['step2_elapsed_seconds']}s -> "
        f"{out_path.relative_to(PROJECT_ROOT)}"
    )
    print(
        f"goat_era_benchmark_360={goat_stats['rows']} rows ({goat_stats['size_mb']} MB) | "
        f"granularities={goat_stats['granularity_counts']}"
    )
    print("GOAT goal conservation:", goat_stats["goat_goal_conservation_season_vs_calendar"])
    print("Top 6 Pantheon Longevity Ranking:")
    for r in goat_stats["pantheon_longevity_ranking"][:6]:
        print(
            f"  {r['player']}: score={r['longevity_dominance_score']}, "
            f"streak={r['consecutive_galactic_seasons']}y (T5={r['consecutive_galactic_seasons_top5']}y), "
            f"elite_yrs={r['longevity_elite_years']}, peak3y_Z={r['peak_3yr_intensity']}, "
            f"peak_season={r['peak_season_goals']} ({r['peak_season_label']}), "
            f"peak_cal={r['peak_calendar_year_goals']} ({r['peak_calendar_year_label']}), "
            f"[{r['dominance_archetype']}]"
        )
    print(
        f"TOTAL COMBINED STORAGE: {storage['total_combined_mb']} MB / 62.0 MB "
        f"(Phase 15 added +{storage['phase15_new_artifacts_mb']} MB, headroom={storage['remaining_headroom_mb']} MB)"
    )


if __name__ == "__main__":
    main()
