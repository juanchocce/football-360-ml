"""Phase 15 Step 1: Longitudinal Youth-to-Prime Trajectories & Club/League Development Lift.

Generates 2 compact ZSTD-9 Parquets in data/processed/:
  1. youth_development_360.parquet
  2. club_league_development_lift_360.parquet

Zero survivorship bias:
- Tracks ALL players with >=1 qualified Top-5 season at age_at_season_start <= 21
  across all their subsequent seasons (including unqualified <900 min rows and
  explicitly penalizing Top-5 dropouts/demotions in the t+1..t+2 Development Lift model).

Strictly cloud-portable (zero hardcoded OS paths) and read-only on base_informativa/.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.analytics.build_player_360 import save_compact_parquet


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MODELS_DIR = PROJECT_ROOT / "models"

MIN_ENTITY_U21_SAMPLES = 8
EB_PRIOR_M = 5.0
ELITE_Z_THRESHOLD = 1.0
GRADUATION_ELITE_Z = 1.25

ARCHETYPE_LABELS = (
    "Consolidado Élite (Sustained Prime)",
    "Crecimiento Progresivo",
    "Chispazo (One-Season Wonder)",
    "Estancamiento / Declive",
)


def _consolidate_player_seasons(ps: pd.DataFrame) -> pd.DataFrame:
    """Consolidate dual-club mid-season rows to 1 canonical row per (player_id, season_start_year)."""
    ps_s = ps.sort_values(["player_id", "season_start_year", "minutes"], ascending=[True, True, False])
    agg = (
        ps_s.groupby(["player_id", "season_start_year"], as_index=False)
        .agg(
            player=("player", "first"),
            primary_position=("primary_position", "first"),
            birth_date=("birth_date", "first"),
            season_label=("season_label", "first"),
            age=("age_at_season_start", "first"),
            age_at_season_peak=("age_at_season_peak", "first"),
            club=("team_name", "first"),
            team_id=("team_id", "first"),
            league_code=("league_code", "first"),
            minutes=("minutes", "sum"),
            matches_played=("matches_played", "sum"),
            goals=("goals", "sum"),
            assists=("assists", "sum"),
            npxg_xa_90=("npxg_xa_90", "first"),
            npg_a_90=("npg_a_90", "first"),
            is_zscore_qualified=("is_zscore_qualified", "max"),
            opta_adjusted_zscore=("opta_adjusted_zscore", "first"),
            weighted_score=("weighted_score", "first"),
            global_tier=("global_tier", "first"),
            performance_band_v4=("performance_band_v4", "first"),
            cluster_label=("cluster_label", "first"),
        )
    )
    agg["is_zscore_qualified"] = agg["is_zscore_qualified"].astype(bool)
    return agg


def _classify_trajectory_archetype(
    debut_season: int,
    debut_z: float,
    peak_z: float,
    years_in_elite: int,
    post_qual_count: int,
    post_best_z: float | None,
    post_mean_z: float | None,
    last_qual_z: float,
    dropped_from_top5: bool,
) -> str:
    """Deterministic 4-archetype classification with zero survivorship bias."""
    # 1. Consolidado Élite (Sustained Prime)
    if (years_in_elite >= 3 and peak_z >= 1.25) or (
        debut_season >= 2022 and years_in_elite >= 2 and peak_z >= 1.50
    ):
        return "Consolidado Élite (Sustained Prime)"

    # 2. Chispazo (One-Season Wonder): clear isolated high peak followed by sharp drop or Top-5 exit
    has_isolated_spike = (years_in_elite <= 1 and peak_z >= 0.75) or (
        years_in_elite == 2 and peak_z >= 1.25 and last_qual_z <= peak_z - 1.0
    )
    if debut_season <= 2024 and has_isolated_spike:
        sharp_drop = (
            (post_qual_count == 0 and dropped_from_top5)
            or (post_mean_z is not None and (peak_z - post_mean_z) >= 0.75)
            or ((peak_z - last_qual_z) >= 0.85)
        )
        if sharp_drop:
            return "Chispazo (One-Season Wonder)"

    # 3. Crecimiento Progresivo: meaningful sustained improvement after debut (or strong 2025 debut)
    if post_qual_count >= 1 and post_best_z is not None:
        improvement = post_best_z - debut_z
        not_collapsed = (last_qual_z >= debut_z - 0.15) or (years_in_elite >= 2)
        if (improvement >= 0.35 and not_collapsed and not dropped_from_top5) or (
            years_in_elite >= 2 and not dropped_from_top5
        ):
            return "Crecimiento Progresivo"
    elif debut_season == 2025 and debut_z >= 0.35:
        return "Crecimiento Progresivo"

    # 4. Estancamiento / Declive (including players who lost minutes or dropped out of Top-5)
    return "Estancamiento / Declive"


def build_youth_development_table(ps_agg: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build full year-by-year Youth-to-Prime table for all qualified U21 players."""
    u21_qual = ps_agg[(ps_agg["is_zscore_qualified"]) & (ps_agg["age"] <= 21.0)].copy()
    first_u21 = (
        u21_qual.sort_values(["player_id", "season_start_year"])
        .drop_duplicates(subset=["player_id"], keep="first")
        .set_index("player_id")
    )

    cohort_ids = set(first_u21.index.tolist())
    traj = ps_agg[ps_agg["player_id"].isin(cohort_ids)].copy()
    traj = traj.sort_values(["player_id", "season_start_year"]).reset_index(drop=True)

    # Compute player-level longitudinal summaries (zero survivorship bias)
    player_meta: list[dict[str, Any]] = []
    for pid, grp in traj.groupby("player_id", sort=False):
        f_row = first_u21.loc[pid]
        debut_s = int(f_row["season_start_year"])
        debut_lbl = str(f_row["season_label"])
        debut_age = float(f_row["age"])
        debut_z = float(f_row["opta_adjusted_zscore"])
        has_followup = debut_s <= 2024

        q_grp = grp[grp["is_zscore_qualified"]].sort_values("season_start_year")
        post_q = q_grp[q_grp["season_start_year"] > debut_s]

        peak_idx = q_grp["opta_adjusted_zscore"].idxmax()
        peak_z = float(q_grp.at[peak_idx, "opta_adjusted_zscore"])
        peak_age = float(q_grp.at[peak_idx, "age"])
        years_in_elite = int((q_grp["opta_adjusted_zscore"] >= ELITE_Z_THRESHOLD).sum())
        years_in_top_tier = int(q_grp["performance_band_v4"].isin(["Galáctico", "Estrella"]).sum())

        last_any_season = int(grp["season_start_year"].max())
        last_qual_season = int(q_grp["season_start_year"].max())
        last_qual_z = float(q_grp.iloc[-1]["opta_adjusted_zscore"])
        last_age = float(grp["age"].max())

        # Dropped from Top-5: had at least 2 unobserved seasons before 2025/26 while still < 31 yrs old
        dropped_from_top5 = bool(has_followup and last_any_season <= 2023 and last_age < 31.0)
        lost_starter_role = bool(has_followup and last_qual_season <= 2023 and not dropped_from_top5)

        post_qual_count = int(len(post_q))
        post_best_z = float(post_q["opta_adjusted_zscore"].max()) if post_qual_count > 0 else None
        post_mean_z = float(post_q["opta_adjusted_zscore"].mean()) if post_qual_count > 0 else None

        archetype = _classify_trajectory_archetype(
            debut_season=debut_s,
            debut_z=debut_z,
            peak_z=peak_z,
            years_in_elite=years_in_elite,
            post_qual_count=post_qual_count,
            post_best_z=post_best_z,
            post_mean_z=post_mean_z,
            last_qual_z=last_qual_z,
            dropped_from_top5=dropped_from_top5 or lost_starter_role,
        )

        player_meta.append(
            {
                "player_id": int(pid),
                "debut_u21_season": debut_s,
                "debut_u21_season_label": debut_lbl,
                "debut_age": debut_age,
                "debut_zscore": debut_z,
                "has_followup_window": has_followup,
                "peak_zscore": peak_z,
                "peak_age": peak_age,
                "years_in_elite": years_in_elite,
                "years_in_top_tier": years_in_top_tier,
                "total_qualified_seasons": int(len(q_grp)),
                "post_debut_qualified_seasons": post_qual_count,
                "post_debut_best_zscore": post_best_z if post_best_z is not None else np.nan,
                "dropped_from_top5": dropped_from_top5,
                "trajectory_archetype": archetype,
            }
        )

    meta_df = pd.DataFrame(player_meta)
    meta_df["debut_u21_season"] = meta_df["debut_u21_season"].astype("int16")
    for c in ("years_in_elite", "years_in_top_tier", "total_qualified_seasons", "post_debut_qualified_seasons"):
        meta_df[c] = meta_df[c].astype("int16")

    out = traj.merge(meta_df, on="player_id", how="left")
    out["years_since_debut"] = (out["season_start_year"] - out["debut_u21_season"]).astype("int16")
    out["delta_z_vs_debut"] = np.where(
        out["opta_adjusted_zscore"].notna(),
        out["opta_adjusted_zscore"] - out["debut_zscore"],
        np.nan,
    ).astype("float32")

    out_cols = [
        "player_id", "player", "primary_position", "birth_date",
        "season_start_year", "season_label", "age", "age_at_season_peak",
        "club", "team_id", "league_code",
        "debut_u21_season", "debut_u21_season_label", "debut_age", "years_since_debut", "has_followup_window",
        "minutes", "matches_played", "goals", "assists", "npxg_xa_90", "npg_a_90",
        "is_zscore_qualified", "opta_adjusted_zscore", "weighted_score", "performance_band_v4", "cluster_label",
        "debut_zscore", "delta_z_vs_debut", "peak_zscore", "peak_age",
        "years_in_elite", "years_in_top_tier", "total_qualified_seasons", "post_debut_qualified_seasons",
        "post_debut_best_zscore", "dropped_from_top5", "trajectory_archetype",
    ]
    out = out[out_cols].sort_values(["player_id", "season_start_year"]).reset_index(drop=True)
    mb = save_compact_parquet(out, PROCESSED_DIR / "youth_development_360.parquet")

    # Compact summary stats (especially on the 2014/15-2024/25 zero-survivorship cohort)
    meta_24 = meta_df[meta_df["has_followup_window"]]
    examples_by_arch: dict[str, list[str]] = {}
    for arch in ARCHETYPE_LABELS:
        sub = meta_24[meta_24["trajectory_archetype"] == arch].merge(
            out[["player_id", "player"]].drop_duplicates(), on="player_id", how="left"
        )
        top_ex = sub.sort_values(["peak_zscore", "years_in_elite"], ascending=[False, False]).head(4)
        examples_by_arch[arch] = [
            f"{r.player} (debut {r.debut_u21_season_label}, peak Z={r.peak_zscore:.2f}, elite={r.years_in_elite}y)"
            for r in top_ex.itertuples(index=False)
        ]

    stats = {
        "file": "youth_development_360.parquet",
        "rows": int(len(out)),
        "cols": int(out.shape[1]),
        "size_mb": mb,
        "unique_u21_players_total": int(len(meta_df)),
        "unique_u21_players_2014_2024_with_followup": int(len(meta_24)),
        "unqualified_low_minute_rows_preserved": int((~out["is_zscore_qualified"]).sum()),
        "dropped_from_top5_players_2014_2024": int(meta_24["dropped_from_top5"].sum()),
        "dropped_from_top5_pct": round(float(meta_24["dropped_from_top5"].mean() * 100.0), 2),
        "archetype_counts_all_players": meta_df["trajectory_archetype"].value_counts().to_dict(),
        "archetype_counts_2014_2024": meta_24["trajectory_archetype"].value_counts().to_dict(),
        "archetype_exemplars": examples_by_arch,
    }
    return out, stats


def build_development_lift_table(ps_agg: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit baseline youth growth model on (age, pos, initial_z) and aggregate Club & League Lift."""
    ldna = pd.read_parquet(PROCESSED_DIR / "league_dna_360.parquet")
    cs = pd.read_parquet(PROCESSED_DIR / "club_seasons_360.parquet")

    # Positional 10th percentile floor for dropout / loss-of-starter-role (zero survivorship bias)
    qual_all = ps_agg[ps_agg["is_zscore_qualified"]]
    pos_p10 = qual_all.groupby("primary_position")["opta_adjusted_zscore"].quantile(0.10).to_dict()
    q_lookup = qual_all.set_index(["player_id", "season_start_year"])["opta_adjusted_zscore"].to_dict()

    u21 = ps_agg[
        (ps_agg["is_zscore_qualified"])
        & (ps_agg["age"] <= 21.0)
        & (ps_agg["season_start_year"].between(2014, 2024))
    ].copy()

    next_z_adj: list[float] = []
    retained_flag: list[int] = []
    graduated_elite: list[int] = []

    for r in u21.itertuples(index=False):
        cands = [q_lookup.get((r.player_id, r.season_start_year + step)) for step in (1, 2)]
        cands = [float(v) for v in cands if v is not None and np.isfinite(v)]
        if cands:
            best_next = max(cands)
            next_z_adj.append(best_next)
            retained_flag.append(1)
            graduated_elite.append(1 if best_next >= GRADUATION_ELITE_Z else 0)
        else:
            floor = min(float(r.opta_adjusted_zscore) - 0.50, float(pos_p10.get(r.primary_position, -1.10)))
            next_z_adj.append(floor)
            retained_flag.append(0)
            graduated_elite.append(0)

    u21["next_z_adjusted"] = np.array(next_z_adj, dtype="float64")
    u21["retained_next2y"] = np.array(retained_flag, dtype="int8")
    u21["graduated_elite"] = np.array(graduated_elite, dtype="int8")
    u21["observed_delta_z"] = u21["next_z_adjusted"] - u21["opta_adjusted_zscore"].astype("float64")

    # Baseline expectation model: f(age_at_season_start, age^2, primary_position, initial_zscore, age*initial_z)
    X_pos = pd.get_dummies(u21["primary_position"], prefix="pos", dtype="float64")
    X = X_pos.copy()
    X["age"] = u21["age"].to_numpy(dtype="float64")
    X["age_sq"] = X["age"] ** 2
    X["initial_z"] = u21["opta_adjusted_zscore"].to_numpy(dtype="float64")
    X["age_x_z"] = X["age"] * X["initial_z"]

    y = u21["observed_delta_z"].to_numpy(dtype="float64")
    model = Ridge(alpha=10.0)
    model.fit(X, y)
    u21["expected_delta_z"] = model.predict(X)
    u21["residual_lift_z"] = u21["observed_delta_z"] - u21["expected_delta_z"]
    r2_base = float(model.score(X, y))

    # League tactical DNA averages over 2014-2024
    ldna_t5 = ldna[(ldna["league_code"].isin(["E0", "SP1", "D1", "I1", "F1"])) & (ldna["season_start_year"].between(2014, 2024))]
    lg_dna_map = (
        ldna_t5.groupby("league_code", as_index=False)
        .agg(
            league_name=("league_name", "first"),
            pace_intensity_index=("pace_intensity_index", "mean"),
            technical_possession_index=("technical_possession_index", "mean"),
            physical_friction_index=("physical_friction_index", "mean"),
            tactical_defensive_index=("tactical_defensive_index", "mean"),
        )
        .set_index("league_code")
    )

    # Club tactical averages over 2014-2024
    cs_t5 = cs[(cs["league_code"].isin(["E0", "SP1", "D1", "I1", "F1"])) & (cs["season_start_year"].between(2014, 2024))]
    club_tac = (
        cs_t5.groupby(["team_id", "league_code"], as_index=False)
        .agg(
            avg_ppda=("ppda_avg", "mean"),
            avg_deep=("deep_avg", "mean"),
            avg_xg_diff_pg=("xg_diff_pg", "mean"),
            dominant_club_archetype=("cluster_label", lambda s: s.mode().iloc[0] if len(s.dropna()) > 0 else "N/A"),
        )
        .set_index(["team_id", "league_code"])
    )
    lg_tac = (
        cs_t5.groupby("league_code", as_index=False)
        .agg(
            avg_ppda=("ppda_avg", "mean"),
            avg_deep=("deep_avg", "mean"),
            avg_xg_diff_pg=("xg_diff_pg", "mean"),
            dominant_club_archetype=("cluster_label", lambda s: s.mode().iloc[0] if len(s.dropna()) > 0 else "N/A"),
        )
        .set_index("league_code")
    )

    rows: list[dict[str, Any]] = []

    # 1. Club-level Development Lift (minimum >= 8 U21 player-seasons)
    for (tid, cname, lcode), grp in u21.groupby(["team_id", "club", "league_code"]):
        n = int(len(grp))
        if n < MIN_ENTITY_U21_SAMPLES:
            continue
        mean_lift = float(grp["residual_lift_z"].mean())
        se_lift = float(grp["residual_lift_z"].std(ddof=1) / np.sqrt(n))
        eb_lift = float((n * mean_lift) / (n + EB_PRIOR_M))

        top_grads = (
            grp.sort_values(["next_z_adjusted", "residual_lift_z"], ascending=[False, False])
            .drop_duplicates(subset=["player_id"])
            .head(3)
        )
        grad_str = " · ".join(f"{r.player} ({r.season_label})" for r in top_grads.itertuples(index=False))

        dna_row = lg_dna_map.loc[lcode]
        tac_key = (tid, lcode)
        avg_ppda = float(club_tac.at[tac_key, "avg_ppda"]) if tac_key in club_tac.index else np.nan
        avg_deep = float(club_tac.at[tac_key, "avg_deep"]) if tac_key in club_tac.index else np.nan
        avg_xgd = float(club_tac.at[tac_key, "avg_xg_diff_pg"]) if tac_key in club_tac.index else np.nan
        dom_arch = str(club_tac.at[tac_key, "dominant_club_archetype"]) if tac_key in club_tac.index else "N/A"

        rows.append(
            {
                "entity_type": "club",
                "entity_id": str(tid),
                "entity_name": str(cname),
                "league_code": str(lcode),
                "n_u21_seasons": n,
                "unique_u21_players": int(grp["player_id"].nunique()),
                "development_lift_z": mean_lift,
                "development_lift_eb_z": eb_lift,
                "lift_se": se_lift,
                "mean_observed_delta_z": float(grp["observed_delta_z"].mean()),
                "mean_expected_delta_z": float(grp["expected_delta_z"].mean()),
                "avg_initial_zscore": float(grp["opta_adjusted_zscore"].mean()),
                "avg_debut_age": float(grp["age"].mean()),
                "retention_rate_pct": float(grp["retained_next2y"].mean() * 100.0),
                "dropout_rate_pct": float((1.0 - grp["retained_next2y"].mean()) * 100.0),
                "elite_graduation_rate_pct": float(grp["graduated_elite"].mean() * 100.0),
                "pace_intensity_index": float(dna_row["pace_intensity_index"]),
                "technical_possession_index": float(dna_row["technical_possession_index"]),
                "physical_friction_index": float(dna_row["physical_friction_index"]),
                "tactical_defensive_index": float(dna_row["tactical_defensive_index"]),
                "avg_ppda": avg_ppda,
                "avg_deep": avg_deep,
                "avg_xg_diff_pg": avg_xgd,
                "dominant_club_archetype": dom_arch,
                "top_u21_graduates": grad_str,
            }
        )

    # 2. League-level Development Lift (all 5 Top-5 EU leagues, n >= 8)
    for lcode, grp in u21.groupby("league_code"):
        n = int(len(grp))
        if n < MIN_ENTITY_U21_SAMPLES:
            continue
        mean_lift = float(grp["residual_lift_z"].mean())
        se_lift = float(grp["residual_lift_z"].std(ddof=1) / np.sqrt(n))
        eb_lift = float((n * mean_lift) / (n + EB_PRIOR_M))

        top_grads = (
            grp.sort_values(["next_z_adjusted", "residual_lift_z"], ascending=[False, False])
            .drop_duplicates(subset=["player_id"])
            .head(3)
        )
        grad_str = " · ".join(f"{r.player} ({r.season_label})" for r in top_grads.itertuples(index=False))

        dna_row = lg_dna_map.loc[lcode]
        t_row = lg_tac.loc[lcode]
        rows.append(
            {
                "entity_type": "league",
                "entity_id": str(lcode),
                "entity_name": str(dna_row["league_name"]),
                "league_code": str(lcode),
                "n_u21_seasons": n,
                "unique_u21_players": int(grp["player_id"].nunique()),
                "development_lift_z": mean_lift,
                "development_lift_eb_z": eb_lift,
                "lift_se": se_lift,
                "mean_observed_delta_z": float(grp["observed_delta_z"].mean()),
                "mean_expected_delta_z": float(grp["expected_delta_z"].mean()),
                "avg_initial_zscore": float(grp["opta_adjusted_zscore"].mean()),
                "avg_debut_age": float(grp["age"].mean()),
                "retention_rate_pct": float(grp["retained_next2y"].mean() * 100.0),
                "dropout_rate_pct": float((1.0 - grp["retained_next2y"].mean()) * 100.0),
                "elite_graduation_rate_pct": float(grp["graduated_elite"].mean() * 100.0),
                "pace_intensity_index": float(dna_row["pace_intensity_index"]),
                "technical_possession_index": float(dna_row["technical_possession_index"]),
                "physical_friction_index": float(dna_row["physical_friction_index"]),
                "tactical_defensive_index": float(dna_row["tactical_defensive_index"]),
                "avg_ppda": float(t_row["avg_ppda"]),
                "avg_deep": float(t_row["avg_deep"]),
                "avg_xg_diff_pg": float(t_row["avg_xg_diff_pg"]),
                "dominant_club_archetype": str(t_row["dominant_club_archetype"]),
                "top_u21_graduates": grad_str,
            }
        )

    lift_df = pd.DataFrame(rows)
    lift_df = lift_df.sort_values(
        ["entity_type", "development_lift_z"], ascending=[True, False]
    ).reset_index(drop=True)
    mb = save_compact_parquet(lift_df, PROCESSED_DIR / "club_league_development_lift_360.parquet")

    clubs_df = lift_df[lift_df["entity_type"] == "club"]
    leagues_df = lift_df[lift_df["entity_type"] == "league"]

    # Correlations between club development_lift_z and tactical dimensions
    corr_club_tactics: dict[str, float] = {}
    for col in ("pace_intensity_index", "technical_possession_index", "avg_ppda", "avg_deep", "avg_xg_diff_pg"):
        sub = clubs_df[["development_lift_z", col]].dropna()
        corr_club_tactics[col] = round(float(sub["development_lift_z"].corr(sub[col])), 4) if len(sub) >= 5 else 0.0

    lift_by_club_style = (
        clubs_df.groupby("dominant_club_archetype")["development_lift_z"]
        .agg(["count", "mean"])
        .round(4)
        .to_dict(orient="index")
    )

    stats = {
        "file": "club_league_development_lift_360.parquet",
        "rows": int(len(lift_df)),
        "cols": int(lift_df.shape[1]),
        "size_mb": mb,
        "u21_observations_modeled": int(len(u21)),
        "overall_retention_rate_pct": round(float(u21["retained_next2y"].mean() * 100.0), 2),
        "baseline_model_r2": round(r2_base, 4),
        "baseline_model_coefficients": {
            col: round(float(coef), 5) for col, coef in zip(X.columns, model.coef_)
        },
        "clubs_qualified_count": int(len(clubs_df)),
        "leagues_qualified_count": int(len(leagues_df)),
        "top10_clubs": clubs_df.head(10)[
            ["entity_name", "league_code", "n_u21_seasons", "development_lift_z", "development_lift_eb_z", "retention_rate_pct", "dominant_club_archetype"]
        ].round(4).to_dict(orient="records"),
        "bottom5_clubs": clubs_df.tail(5)[
            ["entity_name", "league_code", "n_u21_seasons", "development_lift_z", "retention_rate_pct"]
        ].round(4).to_dict(orient="records"),
        "leagues_ranking": leagues_df[
            ["entity_name", "league_code", "n_u21_seasons", "development_lift_z", "retention_rate_pct", "pace_intensity_index", "technical_possession_index"]
        ].round(4).to_dict(orient="records"),
        "tactical_correlations_with_club_lift": corr_club_tactics,
        "club_lift_by_tactical_archetype": lift_by_club_style,
    }
    return lift_df, stats


def run_youth_development_pipeline() -> dict[str, Any]:
    """Run full Phase 15 Step 1 Youth-to-Prime & Club/League Development Lift pipeline."""
    t0 = time.perf_counter()
    ps = pd.read_parquet(PROCESSED_DIR / "player_seasons_360.parquet")
    ps_agg = _consolidate_player_seasons(ps)

    _, youth_stats = build_youth_development_table(ps_agg)
    _, lift_stats = build_development_lift_table(ps_agg)

    result = {
        "step": "Phase 15 Step 1 — Youth-to-Prime Trajectories & Club/League Development Lift",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "youth_development_360": youth_stats,
        "club_league_development_lift_360": lift_stats,
    }
    out_path = INTERIM_DIR / "phase15_step1_youth_metrics.json"
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = run_youth_development_pipeline()
    y = res["youth_development_360"]
    l = res["club_league_development_lift_360"]
    print(
        f"Phase 15 Step 1 complete in {res['elapsed_seconds']}s | "
        f"youth_development_360={y['rows']} rows ({y['size_mb']} MB, {y['unique_u21_players_total']} players) | "
        f"development_lift={l['rows']} rows ({l['size_mb']} MB, {l['clubs_qualified_count']} clubs + {l['leagues_qualified_count']} leagues)"
    )
    print("Archetypes (2014-2024):", y["archetype_counts_2014_2024"])
    print("Top 5 clubs:", [(c["entity_name"], c["league_code"], c["development_lift_z"]) for c in l["top10_clubs"][:5]])
    print("Leagues:", [(g["league_code"], g["development_lift_z"]) for g in l["leagues_ranking"]])
    print("Tactical correlations:", l["tactical_correlations_with_club_lift"])
