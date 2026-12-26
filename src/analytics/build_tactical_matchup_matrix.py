"""Build Empirical 4x4 Tactical Style Matchup Matrix (`src/analytics/build_tactical_matchup_matrix.py`).

Crosses historical matches from `matches_canonical.parquet` (via `resolve_matches_canonical_path()`)
with the 4 tactical archetypes in `data/processed/club_seasons_360.parquet`:
- Posesión Dominante
- Gegenpressing Vertical
- Bloque Bajo Contragolpeador
- Juego Directo Físico

Strictly uses completed prior historical seasons (`season_start_year <= 2025`) to prevent any
leakage into 2026/27 live predictions, and computes Empirical-Bayes shrunk tactical multipliers
plus Elo-controlled neutralization metrics.

Outputs:
- `data/processed/tactical_style_matchup_4x4.parquet` (float32, zstd level 9)
- `app/assets/tactical_matchup_summary.json`
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ingestion.paths import APP_ASSETS_DIR, PROCESSED_DIR, resolve_matches_canonical_path


TACTICAL_STYLES: tuple[str, ...] = (
    "Posesión Dominante",
    "Gegenpressing Vertical",
    "Bloque Bajo Contragolpeador",
    "Juego Directo Físico",
)

STYLE_EN_MAP: dict[str, str] = {
    "Posesión Dominante": "Dominant Possession",
    "Gegenpressing Vertical": "Vertical Gegenpressing",
    "Bloque Bajo Contragolpeador": "Low-Block Counterattack",
    "Juego Directo Físico": "Direct Physical Play",
}

SHRINKAGE_PRIOR_N = 25.0


def _build_pair_insight(
    style_a: str,
    style_b: str,
    n_matches: int,
    goals_delta: float,
    draw_delta_pp: float,
    elo_neutralization_pp: float,
    avg_xg_diff_a: float,
) -> tuple[str, str]:
    """Generate concise, data-grounded tactical matchup explanation in ES and EN."""
    style_a_en = STYLE_EN_MAP.get(style_a, style_a)
    style_b_en = STYLE_EN_MAP.get(style_b, style_b)

    g_verb_es = "eleva" if goals_delta >= 0 else "reduce"
    g_verb_en = "raises" if goals_delta >= 0 else "reduces"
    g_abs = abs(goals_delta)

    d_verb_es = "eleva" if draw_delta_pp >= 0 else "reduce"
    d_verb_en = "raises" if draw_delta_pp >= 0 else "lowers"
    d_abs = abs(draw_delta_pp)

    if elo_neutralization_pp <= -1.5:
        edge_es = f"{style_b} neutraliza al local ({elo_neutralization_pp:+.1f} pp vs Elo)"
        edge_en = f"{style_b_en} neutralizes the host ({elo_neutralization_pp:+.1f} pp vs Elo)"
    elif elo_neutralization_pp >= 1.5:
        edge_es = f"{style_a} domina el cruce ({elo_neutralization_pp:+.1f} pp vs Elo)"
        edge_en = f"{style_a_en} dominates the matchup ({elo_neutralization_pp:+.1f} pp vs Elo)"
    else:
        edge_es = f"cruce tácticamente equilibrado (xG diff local {avg_xg_diff_a:+.2f})"
        edge_en = f"tactically balanced clash (home xG diff {avg_xg_diff_a:+.2f})"

    es = (
        f"{style_a} vs {style_b} (n={n_matches}): históricamente {g_verb_es} {g_abs:.2f} goles esperados, "
        f"{d_verb_es} el empate en {d_abs:.1f} pp y {edge_es}."
    )
    en = (
        f"{style_a_en} vs {style_b_en} (n={n_matches}): historically {g_verb_en} expected goals by {g_abs:.2f}, "
        f"{d_verb_en} draw rate by {d_abs:.1f} pp and shows {edge_en}."
    )
    return es, en


def build_tactical_matchup_matrix(max_training_season: int = 2025) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the 16-cell (4x4) empirical tactical matchup matrix strictly on historical seasons."""
    mc_path = resolve_matches_canonical_path()
    cs_path = PROCESSED_DIR / "club_seasons_360.parquet"

    mc = pd.read_parquet(
        mc_path,
        columns=[
            "match_id",
            "league_code",
            "season_start_year",
            "match_date",
            "home_team_id",
            "away_team_id",
            "home_team_name",
            "away_team_name",
            "home_goals",
            "away_goals",
            "ftr",
            "home_xg",
            "away_xg",
            "elo_prob_H",
            "elo_prob_D",
            "elo_prob_A",
        ],
    )
    cs = pd.read_parquet(
        cs_path,
        columns=["team_id", "season_start_year", "team_name", "cluster_id", "cluster_label", "ppg"],
    )

    # Strictly prior completed seasons with valid 4-style classification (anti-leakage for 2026/27)
    cs_valid = cs[
        (cs["season_start_year"] <= max_training_season)
        & (cs["cluster_id"].notna())
        & (cs["cluster_label"].astype(str).isin(TACTICAL_STYLES))
    ].drop_duplicates(subset=["team_id", "season_start_year"]).copy()

    h_style = cs_valid[["team_id", "season_start_year", "cluster_label"]].rename(
        columns={"team_id": "home_team_id", "cluster_label": "style_a"}
    )
    a_style = cs_valid[["team_id", "season_start_year", "cluster_label"]].rename(
        columns={"team_id": "away_team_id", "cluster_label": "style_b"}
    )

    mc_hist = mc[mc["season_start_year"] <= max_training_season].copy()
    joined = (
        mc_hist.merge(h_style, on=["home_team_id", "season_start_year"], how="inner")
        .merge(a_style, on=["away_team_id", "season_start_year"], how="inner")
    )

    joined["total_goals"] = joined["home_goals"].astype("float64") + joined["away_goals"].astype("float64")
    joined["is_win_a"] = (joined["ftr"] == "H").astype("float64")
    joined["is_draw"] = (joined["ftr"] == "D").astype("float64")
    joined["is_win_b"] = (joined["ftr"] == "A").astype("float64")
    joined["is_over25"] = (joined["total_goals"] >= 3.0).astype("float64")
    joined["is_btts"] = ((joined["home_goals"] >= 1) & (joined["away_goals"] >= 1)).astype("float64")
    joined["xg_diff_a"] = joined["home_xg"].astype("float64") - joined["away_xg"].astype("float64")
    joined["ppg_a_match"] = np.where(joined["ftr"] == "H", 3.0, np.where(joined["ftr"] == "D", 1.0, 0.0))
    joined["ppg_b_match"] = np.where(joined["ftr"] == "A", 3.0, np.where(joined["ftr"] == "D", 1.0, 0.0))
    joined["win_a_vs_elo"] = joined["is_win_a"] - joined["elo_prob_H"].astype("float64")
    joined["draw_vs_elo"] = joined["is_draw"] - joined["elo_prob_D"].astype("float64")
    joined["win_b_vs_elo"] = joined["is_win_b"] - joined["elo_prob_A"].astype("float64")

    # Global empirical baselines across all tactically profiled matches
    g_total_goals = float(joined["total_goals"].mean())
    g_home_goals = float(joined["home_goals"].mean())
    g_away_goals = float(joined["away_goals"].mean())
    g_draw_rate = float(joined["is_draw"].mean())
    g_over25_rate = float(joined["is_over25"].mean())
    g_btts_rate = float(joined["is_btts"].mean())

    # Marginal style scoring / conceding averages (for clean interaction multipliers)
    marg_home_gf = joined.groupby("style_a")["home_goals"].mean().to_dict()
    marg_away_ga = joined.groupby("style_b")["home_goals"].mean().to_dict()
    marg_away_gf = joined.groupby("style_b")["away_goals"].mean().to_dict()
    marg_home_ga = joined.groupby("style_a")["away_goals"].mean().to_dict()

    rows: list[dict[str, Any]] = []
    for sa in TACTICAL_STYLES:
        for sb in TACTICAL_STYLES:
            sub = joined[(joined["style_a"] == sa) & (joined["style_b"] == sb)]
            n = int(len(sub))
            if n == 0:
                continue

            win_a = float(sub["is_win_a"].mean())
            draw_r = float(sub["is_draw"].mean())
            win_b = float(sub["is_win_b"].mean())
            # Exact simplex guard
            tot_p = win_a + draw_r + win_b
            win_a, draw_r, win_b = win_a / tot_p, draw_r / tot_p, win_b / tot_p

            ppg_a = float(sub["ppg_a_match"].mean())
            ppg_b = float(sub["ppg_b_match"].mean())
            avg_ga = float(sub["home_goals"].mean())
            avg_gb = float(sub["away_goals"].mean())
            avg_tot = float(sub["total_goals"].mean())
            avg_xga = float(sub["home_xg"].dropna().mean()) if sub["home_xg"].notna().any() else float("nan")
            avg_xgb = float(sub["away_xg"].dropna().mean()) if sub["away_xg"].notna().any() else float("nan")
            avg_xg_diff = float(sub["xg_diff_a"].dropna().mean()) if sub["xg_diff_a"].notna().any() else float("nan")
            o25 = float(sub["is_over25"].mean())
            btts = float(sub["is_btts"].mean())

            # Pure interaction multiplier controlling for marginal team offense/defense of each style
            exp_ga_marg = (marg_home_gf[sa] * marg_away_ga[sb]) / max(g_home_goals, 0.1)
            exp_gb_marg = (marg_away_gf[sb] * marg_home_ga[sa]) / max(g_away_goals, 0.1)
            raw_mult_a = avg_ga / max(exp_ga_marg, 0.1)
            raw_mult_b = avg_gb / max(exp_gb_marg, 0.1)

            # Empirical Bayes shrinkage toward 1.0 (neutral interaction) for stability
            eb_w = n / (n + SHRINKAGE_PRIOR_N)
            mult_a = float(np.clip(1.0 + eb_w * (raw_mult_a - 1.0), 0.85, 1.18))
            mult_b = float(np.clip(1.0 + eb_w * (raw_mult_b - 1.0), 0.85, 1.18))

            goals_delta = avg_tot - g_total_goals
            draw_delta = draw_r - g_draw_rate
            o25_delta = o25 - g_over25_rate
            btts_delta = btts - g_btts_rate
            win_a_vs_elo = float(sub["win_a_vs_elo"].mean())
            draw_vs_elo = float(sub["draw_vs_elo"].mean())
            win_b_vs_elo = float(sub["win_b_vs_elo"].mean())

            ins_es, ins_en = _build_pair_insight(
                style_a=sa,
                style_b=sb,
                n_matches=n,
                goals_delta=goals_delta,
                draw_delta_pp=draw_delta * 100.0,
                elo_neutralization_pp=win_a_vs_elo * 100.0,
                avg_xg_diff_a=avg_xg_diff if np.isfinite(avg_xg_diff) else 0.0,
            )

            # Representative iconic clubs for this pair
            top_a_clubs = sub["home_team_name"].value_counts().head(3).index.tolist()
            top_b_clubs = sub["away_team_name"].value_counts().head(3).index.tolist()

            rows.append({
                "style_a": sa,
                "style_b": sb,
                "style_a_en": STYLE_EN_MAP[sa],
                "style_b_en": STYLE_EN_MAP[sb],
                "n_matches": np.int32(n),
                "win_rate_a": np.float32(win_a),
                "draw_rate": np.float32(draw_r),
                "win_rate_b": np.float32(win_b),
                "ppg_a": np.float32(ppg_a),
                "ppg_b": np.float32(ppg_b),
                "avg_goals_a": np.float32(avg_ga),
                "avg_goals_b": np.float32(avg_gb),
                "avg_total_goals": np.float32(avg_tot),
                "avg_xg_a": np.float32(avg_xga),
                "avg_xg_b": np.float32(avg_xgb),
                "avg_xg_diff_a": np.float32(avg_xg_diff),
                "over25_rate": np.float32(o25),
                "btts_rate": np.float32(btts),
                "goals_delta_vs_baseline": np.float32(goals_delta),
                "draw_delta_vs_baseline": np.float32(draw_delta),
                "over25_delta_vs_baseline": np.float32(o25_delta),
                "btts_delta_vs_baseline": np.float32(btts_delta),
                "goals_multiplier_a": np.float32(mult_a),
                "goals_multiplier_b": np.float32(mult_b),
                "win_rate_a_lift_vs_elo": np.float32(win_a_vs_elo),
                "draw_rate_lift_vs_elo": np.float32(draw_vs_elo),
                "win_rate_b_lift_vs_elo": np.float32(win_b_vs_elo),
                "sample_clubs_a": ", ".join(top_a_clubs),
                "sample_clubs_b": ", ".join(top_b_clubs),
                "tactical_insight_es": ins_es,
                "tactical_insight_en": ins_en,
            })

    matrix_df = pd.DataFrame(rows)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    APP_ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    out_parquet = PROCESSED_DIR / "tactical_style_matchup_4x4.parquet"
    matrix_df.to_parquet(out_parquet, index=False, compression="zstd", compression_level=9)

    # Identify clearest historical neutralization cases (where away style outperforms Elo or suppresses goals/host win)
    neut_df = matrix_df.sort_values("win_rate_a_lift_vs_elo", ascending=True).head(4)
    dom_df = matrix_df.sort_values("win_rate_a_lift_vs_elo", ascending=False).head(4)
    low_goal_df = matrix_df.sort_values("goals_delta_vs_baseline", ascending=True).head(3)
    high_goal_df = matrix_df.sort_values("goals_delta_vs_baseline", ascending=False).head(3)

    def _compact_records(df_sub: pd.DataFrame) -> list[dict[str, Any]]:
        out = []
        for rec in df_sub.to_dict(orient="records"):
            out.append({
                "style_a": rec["style_a"],
                "style_b": rec["style_b"],
                "style_a_en": rec["style_a_en"],
                "style_b_en": rec["style_b_en"],
                "n_matches": int(rec["n_matches"]),
                "win_rate_a": round(float(rec["win_rate_a"]), 4),
                "draw_rate": round(float(rec["draw_rate"]), 4),
                "win_rate_b": round(float(rec["win_rate_b"]), 4),
                "ppg_a": round(float(rec["ppg_a"]), 3),
                "avg_total_goals": round(float(rec["avg_total_goals"]), 3),
                "avg_xg_diff_a": round(float(rec["avg_xg_diff_a"]), 3) if np.isfinite(rec["avg_xg_diff_a"]) else None,
                "over25_rate": round(float(rec["over25_rate"]), 4),
                "btts_rate": round(float(rec["btts_rate"]), 4),
                "goals_delta_vs_baseline": round(float(rec["goals_delta_vs_baseline"]), 3),
                "win_rate_a_lift_vs_elo_pp": round(float(rec["win_rate_a_lift_vs_elo"]) * 100.0, 2),
                "tactical_insight_es": rec["tactical_insight_es"],
                "tactical_insight_en": rec["tactical_insight_en"],
            })
        return out

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "training_seasons_min": int(joined["season_start_year"].min()),
        "training_seasons_max": int(joined["season_start_year"].max()),
        "total_profiled_matches": int(len(joined)),
        "pairs_count": int(len(matrix_df)),
        "global_baseline": {
            "avg_total_goals": round(g_total_goals, 4),
            "avg_home_goals": round(g_home_goals, 4),
            "avg_away_goals": round(g_away_goals, 4),
            "draw_rate": round(g_draw_rate, 4),
            "over25_rate": round(g_over25_rate, 4),
            "btts_rate": round(g_btts_rate, 4),
        },
        "clearest_neutralization_cases": _compact_records(neut_df),
        "clearest_host_dominance_cases": _compact_records(dom_df),
        "lowest_scoring_clashes": _compact_records(low_goal_df),
        "highest_scoring_clashes": _compact_records(high_goal_df),
        "parquet_size_kb": round(out_parquet.stat().st_size / 1024.0, 2),
    }

    summary_path = APP_ASSETS_DIR / "tactical_matchup_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return matrix_df, summary


def main() -> None:
    matrix_df, summary = build_tactical_matchup_matrix()
    print(f"tactical_style_matchup_4x4.parquet: {len(matrix_df)} pairs ({summary['parquet_size_kb']} KB)")
    print(f"Profiled matches: {summary['total_profiled_matches']} ({summary['training_seasons_min']}-{summary['training_seasons_max']})")
    print("Global baseline:", summary["global_baseline"])
    print("Top neutralization case:", summary["clearest_neutralization_cases"][0]["tactical_insight_es"])


if __name__ == "__main__":
    main()
