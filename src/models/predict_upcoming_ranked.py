"""Multi-Market Upcoming Match Predictor & Ranker (`src/models/predict_upcoming_ranked.py`).

Executable CLI and importable module (`run_upcoming_predictions()`).
Combines:
- `models/poisson_global.joblib` (bivariate Dixon-Coles scoreline model)
- `data/processed/team_elo_current.parquet` (sequential anti-leakage Elo + home advantage)
- `data/processed/tactical_style_matchup_4x4.parquet` (empirical 4x4 tactical style clash multipliers)
- `data/processed/club_seasons_360.parquet` (historical club tactical archetypes)
- `data/processed/live_recent_results_2627.parquet` (recent 2026/27 form & PitchAPI tactical metrics)
- `data/processed/live_upcoming_fixtures.parquet` (next 7 days schedule, consensus odds, lineups & logos)

Supports Short Tournament Mode (`is_short_tournament_mode`): auto-activated on knockout/cup
stages (or forced via argument), placing higher weight on recent 5-match form and 4x4 tactical
matchup dynamics relative to season-long averages.

Outputs:
- `data/processed/live_upcoming_predictions.parquet` (float32, zstd level 9)
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.analytics.build_tactical_matchup_matrix import STYLE_EN_MAP, TACTICAL_STYLES
from src.features.elo_engine import HOME_ADVANTAGE_ELO, INITIAL_TIER_ELO, davidson_3way_probs
from src.ingestion.paths import MODELS_DIR, PROCESSED_DIR, resolve_matches_canonical_path
from src.models.poisson_baseline import POISSON_FEATURES, dixon_coles_matrix_probs


MARKET_MODEL_VERSION = "v7.0_dc_elo_4x4"

LEDGER_COLUMNS: list[str] = [
    "match_date", "kickoff_utc", "league_code",
    "home_team_id", "away_team_id", "home_team_name", "away_team_name",
    "market_model_version", "predicted_at_utc",
    "prob_1", "prob_x", "prob_2", "prob_1x", "prob_x2",
    "prob_over25", "prob_under25", "prob_btts_yes", "prob_btts_no",
    "top1_market_key", "top1_market_label", "top1_prob",
    "status", "settled_at_utc",
    "actual_home_goals", "actual_away_goals", "actual_result",
    "top1_hit", "brier_score", "log_loss",
]


def evaluate_market_hit(market_key: str, hg: int, ag: int) -> bool:
    """Evaluate whether a predicted market_key won given actual score (hg, ag)."""
    mk = str(market_key or "").strip().upper()
    if mk == "1":
        return hg > ag
    if mk == "X":
        return hg == ag
    if mk == "2":
        return hg < ag
    if mk == "1X":
        return hg >= ag
    if mk == "X2":
        return hg <= ag
    if mk == "O25":
        return (hg + ag) >= 3
    if mk == "U25":
        return (hg + ag) <= 2
    if mk == "BTTS_YES":
        return (hg >= 1) and (ag >= 1)
    if mk == "BTTS_NO":
        return (hg == 0) or (ag == 0)
    return False


def append_predictions_to_ledger(
    preds_df: pd.DataFrame,
    ledger_path: Path,
    model_version: str = MARKET_MODEL_VERSION,
) -> pd.DataFrame:
    """Append pre-match prediction snapshots to append-only predictions_ledger.parquet without overwriting settled rows."""
    existing = pd.read_parquet(ledger_path) if ledger_path.exists() else pd.DataFrame(columns=LEDGER_COLUMNS)
    if preds_df.empty:
        if not ledger_path.exists():
            existing.to_parquet(ledger_path, index=False, compression="zstd", compression_level=9)
        return existing

    new_rows: list[dict[str, Any]] = []
    for rec in preds_df.to_dict(orient="records"):
        top1_key = "1"
        try:
            ranked = json.loads(str(rec.get("market_ranking_json") or "[]"))
            if ranked:
                top1_key = str(ranked[0].get("market_key", "1"))
        except Exception:
            pass
        new_rows.append({
            "match_date": str(rec.get("match_date", ""))[:10],
            "kickoff_utc": str(rec.get("kickoff_utc", "")),
            "league_code": str(rec.get("league_code", "")),
            "home_team_id": str(rec.get("home_team_id", "")),
            "away_team_id": str(rec.get("away_team_id", "")),
            "home_team_name": str(rec.get("home_team_name", "")),
            "away_team_name": str(rec.get("away_team_name", "")),
            "market_model_version": str(model_version),
            "predicted_at_utc": str(rec.get("predicted_at_utc", datetime.now(timezone.utc).isoformat())),
            "prob_1": np.float32(rec.get("prob_1", np.nan)),
            "prob_x": np.float32(rec.get("prob_x", np.nan)),
            "prob_2": np.float32(rec.get("prob_2", np.nan)),
            "prob_1x": np.float32(rec.get("prob_1x", np.nan)),
            "prob_x2": np.float32(rec.get("prob_x2", np.nan)),
            "prob_over25": np.float32(rec.get("prob_over25", np.nan)),
            "prob_under25": np.float32(rec.get("prob_under25", np.nan)),
            "prob_btts_yes": np.float32(rec.get("prob_btts_yes", np.nan)),
            "prob_btts_no": np.float32(rec.get("prob_btts_no", np.nan)),
            "top1_market_key": top1_key,
            "top1_market_label": str(rec.get("top1_market_label", "")),
            "top1_prob": np.float32(rec.get("top1_prob", np.nan)),
            "status": "pending",
            "settled_at_utc": None,
            "actual_home_goals": np.float32(np.nan),
            "actual_away_goals": np.float32(np.nan),
            "actual_result": None,
            "top1_hit": pd.NA,
            "brier_score": np.float32(np.nan),
            "log_loss": np.float32(np.nan),
        })

    new_df = pd.DataFrame(new_rows)
    dedup_cols = ["match_date", "home_team_name", "away_team_name", "market_model_version"]
    if existing.empty:
        combined = new_df[LEDGER_COLUMNS].drop_duplicates(subset=dedup_cols, keep="last").reset_index(drop=True)
    else:
        # Preserve already-settled rows verbatim; update pending rows with latest pre-match snapshot
        settled = existing[existing["status"] == "settled"].copy()
        settled_keys = set(zip(settled["match_date"], settled["home_team_name"], settled["away_team_name"], settled["market_model_version"]))
        pending_old = existing[existing["status"] != "settled"].copy()
        new_filtered = new_df[
            ~new_df.apply(lambda r: (r["match_date"], r["home_team_name"], r["away_team_name"], r["market_model_version"]) in settled_keys, axis=1)
        ]
        pending_merged = pd.concat([pending_old, new_filtered], ignore_index=True).drop_duplicates(subset=dedup_cols, keep="last")
        combined = pd.concat([settled, pending_merged], ignore_index=True)
        combined = combined[LEDGER_COLUMNS].sort_values(["match_date", "league_code", "home_team_name"]).reset_index(drop=True)

    combined["top1_hit"] = combined["top1_hit"].astype("boolean")
    combined.to_parquet(ledger_path, index=False, compression="zstd", compression_level=9)
    return combined


def settle_predictions_ledger(
    recent_results_df: pd.DataFrame,
    ledger_path: Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Settle pending predictions in predictions_ledger.parquet against finished match outcomes."""
    if not ledger_path.exists():
        return pd.DataFrame(columns=LEDGER_COLUMNS), {"settled_now": 0, "total_settled": 0, "hit_rate_pct": None}
    ledger = pd.read_parquet(ledger_path)
    if ledger.empty or recent_results_df is None or recent_results_df.empty:
        tot_s = int((ledger["status"] == "settled").sum()) if not ledger.empty else 0
        return ledger, {"settled_now": 0, "total_settled": tot_s, "hit_rate_pct": None}

    # Build lookup by (match_date, home_team_id, away_team_id) and fallback (match_date, home_team_name, away_team_name)
    res_by_id: dict[tuple[str, str, str], tuple[int, int, str]] = {}
    res_by_name: dict[tuple[str, str, str], tuple[int, int, str]] = {}
    for rec in recent_results_df.to_dict(orient="records"):
        hg, ag = rec.get("home_goals"), rec.get("away_goals")
        if pd.isna(hg) or pd.isna(ag):
            continue
        hgi, agi = int(round(float(hg))), int(round(float(ag)))
        ftr = "H" if hgi > agi else ("A" if hgi < agi else "D")
        ymd = str(rec.get("match_date", ""))[:10]
        res_by_id[(ymd, str(rec.get("home_team_id", "")), str(rec.get("away_team_id", "")))] = (hgi, agi, ftr)
        res_by_name[(ymd, str(rec.get("home_team_name", "")).strip().lower(), str(rec.get("away_team_name", "")).strip().lower())] = (hgi, agi, ftr)

    now_iso = datetime.now(timezone.utc).isoformat()
    settled_now = 0
    ledger = ledger.copy()
    ledger["top1_hit"] = ledger["top1_hit"].astype("boolean")

    for idx, row in ledger.iterrows():
        if str(row.get("status")) == "settled":
            continue
        ymd = str(row["match_date"])[:10]
        hit = res_by_id.get((ymd, str(row["home_team_id"]), str(row["away_team_id"])))
        if hit is None:
            hit = res_by_name.get((ymd, str(row["home_team_name"]).strip().lower(), str(row["away_team_name"]).strip().lower()))
        if hit is None:
            continue
        hgi, agi, ftr = hit
        p1, px, p2 = float(row["prob_1"]), float(row["prob_x"]), float(row["prob_2"])
        yh, yd, ya = (1.0 if ftr == "H" else 0.0), (1.0 if ftr == "D" else 0.0), (1.0 if ftr == "A" else 0.0)
        brier = (p1 - yh) ** 2 + (px - yd) ** 2 + (p2 - ya) ** 2
        p_act = p1 if ftr == "H" else (px if ftr == "D" else p2)
        ll = -float(np.log(max(min(p_act, 1.0), 1e-6)))
        t1_hit = evaluate_market_hit(str(row["top1_market_key"]), hgi, agi)

        ledger.at[idx, "status"] = "settled"
        ledger.at[idx, "settled_at_utc"] = now_iso
        ledger.at[idx, "actual_home_goals"] = np.float32(hgi)
        ledger.at[idx, "actual_away_goals"] = np.float32(agi)
        ledger.at[idx, "actual_result"] = ftr
        ledger.at[idx, "top1_hit"] = t1_hit
        ledger.at[idx, "brier_score"] = np.float32(round(brier, 4))
        ledger.at[idx, "log_loss"] = np.float32(round(ll, 4))
        settled_now += 1

    ledger.to_parquet(ledger_path, index=False, compression="zstd", compression_level=9)
    s_df = ledger[ledger["status"] == "settled"]
    stats = {
        "settled_now": settled_now,
        "total_settled": int(len(s_df)),
        "total_pending": int((ledger["status"] != "settled").sum()),
        "hit_rate_pct": round(float(s_df["top1_hit"].astype(float).mean() * 100.0), 1) if len(s_df) > 0 else None,
        "mean_brier": round(float(s_df["brier_score"].mean()), 4) if len(s_df) > 0 else None,
        "mean_log_loss": round(float(s_df["log_loss"].mean()), 4) if len(s_df) > 0 else None,
    }
    return ledger, stats


KNOCKOUT_STAGE_TOKENS = (
    "knockout",
    "playoff",
    "round-of-",
    "quarterfinal",
    "semifinal",
    "final",
    "cup",
    "eliminat",
)

LEAGUE_DEFAULT_ELO: dict[str, float] = {
    **INITIAL_TIER_ELO,
    "UCL": 1680.0,
    "KSA": 1490.0,
    "PER": 1390.0,
    "USA": 1460.0,
    "BRA": 1530.0,
}


def _detect_short_tournament_mode(stage: Any, league_code: str, override: bool | None) -> bool:
    if override is not None:
        return bool(override)
    s = str(stage or "").strip().lower()
    if any(tok in s for tok in KNOCKOUT_STAGE_TOKENS):
        return True
    if league_code == "UCL" and s and s != "league-phase":
        return True
    return False


def _build_team_causal_form_lookup(
    matches_canonical_path: Path | None,
    recent_df: pd.DataFrame,
) -> dict[str, dict[str, float]]:
    """Build strictly pre-fixture team rolling stats (ewm5 goals, venue PPG, season PPG, recent xG)."""
    rows: list[dict[str, Any]] = []

    mc_path = matches_canonical_path or resolve_matches_canonical_path()
    if mc_path.exists():
        mc = pd.read_parquet(
            mc_path,
            columns=[
                "match_date",
                "season_start_year",
                "home_team_id",
                "away_team_id",
                "home_goals",
                "away_goals",
                "ftr",
            ],
        )
        mc = mc[mc["season_start_year"] >= 2025].copy()
        mc["match_date"] = pd.to_datetime(mc["match_date"], utc=True, errors="coerce")
        for r in mc.itertuples(index=False):
            if pd.isna(r.match_date):
                continue
            hg = float(r.home_goals)
            ag = float(r.away_goals)
            pts_h = 3.0 if hg > ag else (1.0 if hg == ag else 0.0)
            pts_a = 3.0 if ag > hg else (1.0 if ag == hg else 0.0)
            rows.append({"team_id": str(r.home_team_id), "date": r.match_date, "season": int(r.season_start_year), "is_home": 1, "gf": hg, "ga": ag, "pts": pts_h, "xg": np.nan, "xga": np.nan, "ppda": np.nan, "field_tilt": np.nan})
            rows.append({"team_id": str(r.away_team_id), "date": r.match_date, "season": int(r.season_start_year), "is_home": 0, "gf": ag, "ga": hg, "pts": pts_a, "xg": np.nan, "xga": np.nan, "ppda": np.nan, "field_tilt": np.nan})

    if recent_df is not None and not recent_df.empty:
        for rec in recent_df.to_dict(orient="records"):
            dt = pd.to_datetime(rec.get("match_date"), utc=True, errors="coerce")
            hg = rec.get("home_goals")
            ag = rec.get("away_goals")
            if pd.isna(dt) or pd.isna(hg) or pd.isna(ag):
                continue
            hg_f, ag_f = float(hg), float(ag)
            pts_h = 3.0 if hg_f > ag_f else (1.0 if hg_f == ag_f else 0.0)
            pts_a = 3.0 if ag_f > hg_f else (1.0 if ag_f == hg_f else 0.0)
            h_xg = float(rec["home_xg"]) if pd.notna(rec.get("home_xg")) else np.nan
            a_xg = float(rec["away_xg"]) if pd.notna(rec.get("away_xg")) else np.nan
            h_ppda = float(rec["home_ppda"]) if pd.notna(rec.get("home_ppda")) else np.nan
            a_ppda = float(rec["away_ppda"]) if pd.notna(rec.get("away_ppda")) else np.nan
            h_ft = float(rec["home_field_tilt"]) if pd.notna(rec.get("home_field_tilt")) else np.nan
            a_ft = float(rec["away_field_tilt"]) if pd.notna(rec.get("away_field_tilt")) else np.nan
            rows.append({"team_id": str(rec["home_team_id"]), "date": dt, "season": 2026, "is_home": 1, "gf": hg_f, "ga": ag_f, "pts": pts_h, "xg": h_xg, "xga": a_xg, "ppda": h_ppda, "field_tilt": h_ft})
            rows.append({"team_id": str(rec["away_team_id"]), "date": dt, "season": 2026, "is_home": 0, "gf": ag_f, "ga": hg_f, "pts": pts_a, "xg": a_xg, "xga": h_xg, "ppda": a_ppda, "field_tilt": a_ft})

    if not rows:
        return {}

    panel = pd.DataFrame(rows).sort_values(["team_id", "date"]).drop_duplicates(subset=["team_id", "date", "is_home"], keep="last")
    lookup: dict[str, dict[str, float]] = {}

    for tid, grp in panel.groupby("team_id", sort=False):
        gf_ewm5 = float(grp["gf"].ewm(span=5, adjust=False).mean().iloc[-1])
        ga_ewm5 = float(grp["ga"].ewm(span=5, adjust=False).mean().iloc[-1])
        pts_ewm5 = float(grp["pts"].ewm(span=5, adjust=False).mean().iloc[-1])

        h_grp = grp[grp["is_home"] == 1]
        a_grp = grp[grp["is_home"] == 0]
        home_ppg_ewm5 = float(h_grp["pts"].ewm(span=5, adjust=False).mean().iloc[-1]) if not h_grp.empty else pts_ewm5
        away_ppg_ewm5 = float(a_grp["pts"].ewm(span=5, adjust=False).mean().iloc[-1]) if not a_grp.empty else pts_ewm5

        max_s = int(grp["season"].max())
        s_grp = grp[grp["season"] == max_s]
        season_ppg = float(s_grp["pts"].mean()) if not s_grp.empty else pts_ewm5
        season_gf = float(s_grp["gf"].mean()) if not s_grp.empty else gf_ewm5
        season_ga = float(s_grp["ga"].mean()) if not s_grp.empty else ga_ewm5

        recent5 = grp.tail(5)
        recent_xg = float(recent5["xg"].dropna().mean()) if recent5["xg"].notna().any() else float("nan")
        recent_xga = float(recent5["xga"].dropna().mean()) if recent5["xga"].notna().any() else float("nan")
        recent_ppda = float(recent5["ppda"].dropna().mean()) if recent5["ppda"].notna().any() else float("nan")
        recent_ft = float(recent5["field_tilt"].dropna().mean()) if recent5["field_tilt"].notna().any() else float("nan")

        lookup[str(tid)] = {
            "gf_ewm5": gf_ewm5,
            "ga_ewm5": ga_ewm5,
            "pts_ewm5": pts_ewm5,
            "home_ppg_ewm5": home_ppg_ewm5,
            "away_ppg_ewm5": away_ppg_ewm5,
            "season_ppg": season_ppg,
            "season_gf": season_gf,
            "season_ga": season_ga,
            "recent_xg": recent_xg,
            "recent_xga": recent_xga,
            "recent_ppda": recent_ppda,
            "recent_field_tilt": recent_ft,
            "recent_n": float(len(recent5)),
        }
    return lookup


def _build_team_style_lookup(club_seasons_df: pd.DataFrame) -> dict[str, str]:
    """Map each team_id to its most recent completed historical tactical archetype (<= 2025)."""
    valid = club_seasons_df[
        (club_seasons_df["season_start_year"] <= 2025)
        & (club_seasons_df["cluster_id"].notna())
        & (club_seasons_df["cluster_label"].astype(str).isin(TACTICAL_STYLES))
    ].sort_values(["team_id", "season_start_year"])
    latest = valid.drop_duplicates(subset=["team_id"], keep="last")
    return dict(zip(latest["team_id"].astype(str), latest["cluster_label"].astype(str)))


def _infer_tactical_style(
    team_id: str,
    elo_val: float,
    form: dict[str, float],
    hist_style_map: dict[str, str],
) -> tuple[str, bool]:
    """Return (style_label, is_inferred) using historical club archetype or recent PitchAPI/Elo profile."""
    if team_id in hist_style_map:
        return hist_style_map[team_id], False

    ppda = form.get("recent_ppda", float("nan"))
    ft = form.get("recent_field_tilt", float("nan"))
    if np.isfinite(ft) and np.isfinite(ppda):
        if ft >= 58.0:
            return "Posesión Dominante", True
        if ppda <= 11.0:
            return "Gegenpressing Vertical", True
        if ft <= 44.0:
            return "Bloque Bajo Contragolpeador", True
        return "Juego Directo Físico", True

    gf = form.get("season_gf", 1.35)
    ga = form.get("season_ga", 1.35)
    if elo_val >= 1700.0 and gf >= 1.75:
        return "Posesión Dominante", True
    if gf >= 1.55 and ga >= 1.25:
        return "Gegenpressing Vertical", True
    if ga <= 1.20 and gf <= 1.45:
        return "Bloque Bajo Contragolpeador", True
    return "Juego Directo Físico", True


def _format_tactical_explanation(
    style_h: str,
    style_a: str,
    cell: dict[str, Any],
    is_short: bool,
    top1_label_es: str,
    top1_prob: float,
) -> tuple[str, str]:
    style_h_en = STYLE_EN_MAP.get(style_h, style_h)
    style_a_en = STYLE_EN_MAP.get(style_a, style_a)
    g_delta = float(cell["goals_delta_vs_baseline"])
    d_delta_pp = float(cell["draw_delta_vs_baseline"]) * 100.0
    n_hist = int(cell["n_matches"])
    g_word_es = "eleva" if g_delta >= 0 else "reduce"
    g_word_en = "raises" if g_delta >= 0 else "reduces"
    d_word_es = "eleva" if d_delta_pp >= 0 else "reduce"
    d_word_en = "raises" if d_delta_pp >= 0 else "lowers"
    mode_es = " [Modo Torneo Corto: mayor peso a forma 5P y choque táctico]" if is_short else ""
    mode_en = " [Short Tournament Mode: elevated weight on 5-match form & style clash]" if is_short else ""

    es = (
        f"{style_h} vs {style_a} (n={n_hist}): históricamente {g_word_es} {abs(g_delta):.2f} goles esperados "
        f"y {d_word_es} el empate en {abs(d_delta_pp):.1f} pp. Mercado #1: {top1_label_es} ({top1_prob*100:.1f}%).{mode_es}"
    )
    en = (
        f"{style_h_en} vs {style_a_en} (n={n_hist}): historically {g_word_en} expected goals by {abs(g_delta):.2f} "
        f"and {d_word_en} draw rate by {abs(d_delta_pp):.1f} pp. Top market: {top1_label_es} ({top1_prob*100:.1f}%).{mode_en}"
    )
    return es, en


def run_upcoming_predictions(
    short_tournament_mode: bool | None = None,
    *,
    processed_dir: Path | None = None,
    models_dir: Path | None = None,
    matches_canonical_path: Path | None = None,
) -> pd.DataFrame:
    """Predict and rank 6 markets (highest to lowest probability) for every upcoming fixture."""
    proc_dir = processed_dir or PROCESSED_DIR
    mod_dir = models_dir or MODELS_DIR

    upcoming_path = proc_dir / "live_upcoming_fixtures.parquet"
    recent_path = proc_dir / "live_recent_results_2627.parquet"
    elo_path = proc_dir / "team_elo_current.parquet"
    cs_path = proc_dir / "club_seasons_360.parquet"
    matrix_path = proc_dir / "tactical_style_matchup_4x4.parquet"
    poisson_path = mod_dir / "poisson_global.joblib"

    upcoming = pd.read_parquet(upcoming_path)
    recent = pd.read_parquet(recent_path) if recent_path.exists() else pd.DataFrame()
    elo_df = pd.read_parquet(elo_path)
    cs_df = pd.read_parquet(cs_path)
    matrix_df = pd.read_parquet(matrix_path)
    poisson_art = joblib.load(poisson_path)

    elo_map = dict(zip(elo_df["team_id"].astype(str), elo_df["elo_current"].astype(float)))
    hist_style_map = _build_team_style_lookup(cs_df)
    form_lookup = _build_team_causal_form_lookup(matches_canonical_path, recent)

    cell_lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for rec in matrix_df.to_dict(orient="records"):
        cell_lookup[(str(rec["style_a"]), str(rec["style_b"]))] = rec

    default_cell = {
        "n_matches": 0,
        "goals_multiplier_a": 1.0,
        "goals_multiplier_b": 1.0,
        "goals_delta_vs_baseline": 0.0,
        "draw_delta_vs_baseline": 0.0,
        "win_rate_a_lift_vs_elo": 0.0,
    }

    if upcoming.empty:
        out_empty = pd.DataFrame(columns=[
            "match_date", "kickoff_utc", "league_code", "league_name", "stage",
            "home_team_id", "away_team_id", "home_team_name", "away_team_name",
            "is_short_tournament_mode", "elo_home", "elo_away", "elo_diff_with_adv",
            "style_home", "style_away", "style_home_inferred", "style_away_inferred",
            "lam_home", "lam_away",
            "prob_1", "prob_x", "prob_2", "prob_1x", "prob_x2",
            "prob_over25", "prob_under25", "prob_btts_yes", "prob_btts_no",
            "top1_market_label", "top1_prob", "top2_market_label", "top2_prob",
            "top3_market_label", "top3_prob", "market_ranking_json",
            "best_1x2_value_side", "edge_vs_market_pct", "odds_source",
            "tactical_insight_es", "tactical_insight_en",
            "bzzoiro_home_team_id", "bzzoiro_away_team_id",
            "bzzoiro_home_logo_url", "bzzoiro_away_logo_url",
            "home_lineup_status", "away_lineup_status", "predicted_at_utc",
        ])
        out_empty.to_parquet(proc_dir / "live_upcoming_predictions.parquet", index=False, compression="zstd", compression_level=9)
        return out_empty

    # 1) Build exact 9-feature matrix for models/poisson_global.joblib
    feat_rows: list[dict[str, float]] = []
    meta_rows: list[dict[str, Any]] = []

    for rec in upcoming.to_dict(orient="records"):
        lg = str(rec.get("league_code", ""))
        hid = str(rec.get("home_team_id", ""))
        aid = str(rec.get("away_team_id", ""))
        stage = rec.get("stage")
        is_short = _detect_short_tournament_mode(stage, lg, short_tournament_mode)

        base_elo = LEAGUE_DEFAULT_ELO.get(lg, 1480.0)
        elo_h = float(elo_map.get(hid, base_elo))
        elo_a = float(elo_map.get(aid, base_elo))
        home_adv = HOME_ADVANTAGE_ELO * (0.75 if is_short else 1.0)
        elo_diff = (elo_h + home_adv) - elo_a

        fh = form_lookup.get(hid, {})
        fa = form_lookup.get(aid, {})

        # Blend recent 5-match form vs season average depending on Short Tournament Mode
        w_rec = 0.70 if is_short else 0.35
        h_gf = w_rec * fh.get("gf_ewm5", 1.35) + (1.0 - w_rec) * fh.get("season_gf", 1.35)
        h_ga = w_rec * fh.get("ga_ewm5", 1.25) + (1.0 - w_rec) * fh.get("season_ga", 1.25)
        a_gf = w_rec * fa.get("gf_ewm5", 1.20) + (1.0 - w_rec) * fa.get("season_gf", 1.20)
        a_ga = w_rec * fa.get("ga_ewm5", 1.35) + (1.0 - w_rec) * fa.get("season_ga", 1.35)

        h_vppg = fh.get("home_ppg_ewm5", 1.45)
        a_vppg = fa.get("away_ppg_ewm5", 1.20)
        h_sppg = w_rec * fh.get("pts_ewm5", 1.35) + (1.0 - w_rec) * fh.get("season_ppg", 1.35)
        a_sppg = w_rec * fa.get("pts_ewm5", 1.30) + (1.0 - w_rec) * fa.get("season_ppg", 1.30)

        style_h, inf_h = _infer_tactical_style(hid, elo_h, fh, hist_style_map)
        style_a, inf_a = _infer_tactical_style(aid, elo_a, fa, hist_style_map)

        feat_rows.append({
            "elo_diff_pre": elo_diff,
            "H_gf_ewm5": h_gf,
            "H_ga_ewm5": h_ga,
            "A_gf_ewm5": a_gf,
            "A_ga_ewm5": a_ga,
            "H_venue_ppg_ewm5": h_vppg,
            "A_venue_ppg_ewm5": a_vppg,
            "H_season_ppg_pre": h_sppg,
            "A_season_ppg_pre": a_sppg,
        })
        meta_rows.append({
            "rec": rec,
            "is_short": is_short,
            "elo_h": elo_h,
            "elo_a": elo_a,
            "elo_diff": elo_diff,
            "style_h": style_h,
            "style_a": style_a,
            "inf_h": inf_h,
            "inf_a": inf_a,
            "fh": fh,
            "fa": fa,
        })

    X_df = pd.DataFrame(feat_rows)[POISSON_FEATURES]
    lam_h_raw = np.asarray(poisson_art["model_home"].predict(X_df), dtype=np.float64)
    lam_a_raw = np.asarray(poisson_art["model_away"].predict(X_df), dtype=np.float64)
    rho_base = float(poisson_art.get("dixon_coles_rho", -0.0886))
    max_goals = int(poisson_art.get("max_goals", 6))

    pred_iso = datetime.now(timezone.utc).isoformat()
    out_rows: list[dict[str, Any]] = []

    for idx, meta in enumerate(meta_rows):
        rec = meta["rec"]
        is_short = meta["is_short"]
        style_h = meta["style_h"]
        style_a = meta["style_a"]
        cell = cell_lookup.get((style_h, style_a), default_cell)

        # Apply empirical 4x4 tactical matchup multipliers (stronger in Short Tournament Mode)
        w_tactic = 1.00 if is_short else 0.65
        mult_a = 1.0 + w_tactic * (float(cell["goals_multiplier_a"]) - 1.0)
        mult_b = 1.0 + w_tactic * (float(cell["goals_multiplier_b"]) - 1.0)

        lam_h = float(np.clip(lam_h_raw[idx] * mult_a, 0.15, 4.50))
        lam_a = float(np.clip(lam_a_raw[idx] * mult_b, 0.15, 4.50))

        # Slight recent xG momentum nudge if recent PitchAPI xG is available
        h_rxg = meta["fh"].get("recent_xg", float("nan"))
        a_rxg = meta["fa"].get("recent_xg", float("nan"))
        xg_w = 0.20 if is_short else 0.10
        if np.isfinite(h_rxg) and h_rxg > 0.1:
            lam_h = float(np.clip((1.0 - xg_w) * lam_h + xg_w * h_rxg, 0.15, 4.50))
        if np.isfinite(a_rxg) and a_rxg > 0.1:
            lam_a = float(np.clip((1.0 - xg_w) * lam_a + xg_w * a_rxg, 0.15, 4.50))

        rho_eff = rho_base - (0.03 if is_short else 0.0)
        dc = dixon_coles_matrix_probs(np.array([lam_h]), np.array([lam_a]), rho=rho_eff, max_goals=max_goals)

        p1_dc, px_dc, p2_dc = dc["probs_1x2"][0]
        p1_elo, px_elo, p2_elo = davidson_3way_probs(meta["elo_diff"])

        # Calibrated ensemble: Dixon-Coles (with 4x4 style clash) + Elo-Davidson
        w_elo = 0.15 if is_short else 0.20
        p1 = (1.0 - w_elo) * float(p1_dc) + w_elo * float(p1_elo)
        px = (1.0 - w_elo) * float(px_dc) + w_elo * float(px_elo)
        p2 = (1.0 - w_elo) * float(p2_dc) + w_elo * float(p2_elo)
        s123 = p1 + px + p2
        p1, px, p2 = p1 / s123, px / s123, p2 / s123

        p_1x = float(np.clip(p1 + px, 0.0, 1.0))
        p_x2 = float(np.clip(px + p2, 0.0, 1.0))
        p_o25 = float(dc["prob_over25"][0])
        p_u25 = float(1.0 - p_o25)
        p_btts_yes = float(dc["prob_btts"][0])
        p_btts_no = float(1.0 - p_btts_yes)

        # Build the 6 actionable markets and rank strictly descending by probability
        dc_label, dc_label_en, dc_prob, dc_key = (
            ("Doble Oportunidad 1X", "Double Chance 1X", p_1x, "1X")
            if p_1x >= p_x2
            else ("Doble Oportunidad X2", "Double Chance X2", p_x2, "X2")
        )
        ou_label, ou_label_en, ou_prob, ou_key = (
            ("Over 2.5 Goles", "Over 2.5 Goals", p_o25, "O25")
            if p_o25 >= p_u25
            else ("Under 2.5 Goles", "Under 2.5 Goals", p_u25, "U25")
        )
        btts_label, btts_label_en, btts_prob, btts_key = (
            ("BTTS Sí (Ambos Anotan)", "BTTS Yes", p_btts_yes, "BTTS_YES")
            if p_btts_yes >= p_btts_no
            else ("BTTS No", "BTTS No", p_btts_no, "BTTS_NO")
        )

        six_markets = [
            {"market_key": "1", "label_es": "Local (1)", "label_en": "Home Win (1)", "prob": round(p1, 6)},
            {"market_key": "X", "label_es": "Empate (X)", "label_en": "Draw (X)", "prob": round(px, 6)},
            {"market_key": "2", "label_es": "Visita (2)", "label_en": "Away Win (2)", "prob": round(p2, 6)},
            {"market_key": dc_key, "label_es": dc_label, "label_en": dc_label_en, "prob": round(dc_prob, 6)},
            {"market_key": ou_key, "label_es": ou_label, "label_en": ou_label_en, "prob": round(ou_prob, 6)},
            {"market_key": btts_key, "label_es": btts_label, "label_en": btts_label_en, "prob": round(btts_prob, 6)},
        ]
        ranked = sorted(six_markets, key=lambda m: (-m["prob"], m["market_key"]))
        for rank_i, m_item in enumerate(ranked, start=1):
            m_item["rank"] = rank_i

        # Compute edge vs consensus market (Avg / BFE / Max / Bzzoiro — NEVER Pinnacle)
        mkt_h = rec.get("prob_consensus_H")
        mkt_d = rec.get("prob_consensus_D")
        mkt_a = rec.get("prob_consensus_A")
        best_val_side = None
        edge_pct = float("nan")
        if pd.notna(mkt_h) and pd.notna(mkt_d) and pd.notna(mkt_a):
            edges = {
                "Local (1)": (p1 - float(mkt_h)) * 100.0,
                "Empate (X)": (px - float(mkt_d)) * 100.0,
                "Visita (2)": (p2 - float(mkt_a)) * 100.0,
            }
            best_val_side = max(edges, key=edges.get)
            edge_pct = round(float(edges[best_val_side]), 2)

        ins_es, ins_en = _format_tactical_explanation(
            style_h=style_h,
            style_a=style_a,
            cell=cell,
            is_short=is_short,
            top1_label_es=ranked[0]["label_es"],
            top1_prob=ranked[0]["prob"],
        )

        out_rows.append({
            "match_date": str(rec.get("match_date", "")),
            "kickoff_utc": str(rec.get("kickoff_utc", "")),
            "league_code": str(rec.get("league_code", "")),
            "league_name": str(rec.get("league_name", "")),
            "stage": str(rec.get("stage") or "regular-season"),
            "round_label": rec.get("round_label"),
            "home_team_id": str(rec.get("home_team_id", "")),
            "away_team_id": str(rec.get("away_team_id", "")),
            "home_team_name": str(rec.get("home_team_name", "")),
            "away_team_name": str(rec.get("away_team_name", "")),
            "is_short_tournament_mode": bool(is_short),
            "elo_home": np.float32(meta["elo_h"]),
            "elo_away": np.float32(meta["elo_a"]),
            "elo_diff_with_adv": np.float32(meta["elo_diff"]),
            "style_home": style_h,
            "style_away": style_a,
            "style_home_inferred": bool(meta["inf_h"]),
            "style_away_inferred": bool(meta["inf_a"]),
            "lam_home": np.float32(lam_h),
            "lam_away": np.float32(lam_a),
            "prob_1": np.float32(p1),
            "prob_x": np.float32(px),
            "prob_2": np.float32(p2),
            "prob_1x": np.float32(p_1x),
            "prob_x2": np.float32(p_x2),
            "prob_over25": np.float32(p_o25),
            "prob_under25": np.float32(p_u25),
            "prob_btts_yes": np.float32(p_btts_yes),
            "prob_btts_no": np.float32(p_btts_no),
            "top1_market_label": ranked[0]["label_es"],
            "top1_prob": np.float32(ranked[0]["prob"]),
            "top2_market_label": ranked[1]["label_es"],
            "top2_prob": np.float32(ranked[1]["prob"]),
            "top3_market_label": ranked[2]["label_es"],
            "top3_prob": np.float32(ranked[2]["prob"]),
            "market_ranking_json": json.dumps(ranked, ensure_ascii=False),
            "best_1x2_value_side": best_val_side,
            "edge_vs_market_pct": np.float32(edge_pct),
            "odds_consensus_H": np.float32(rec.get("odds_consensus_H")) if pd.notna(rec.get("odds_consensus_H")) else np.float32(np.nan),
            "odds_consensus_D": np.float32(rec.get("odds_consensus_D")) if pd.notna(rec.get("odds_consensus_D")) else np.float32(np.nan),
            "odds_consensus_A": np.float32(rec.get("odds_consensus_A")) if pd.notna(rec.get("odds_consensus_A")) else np.float32(np.nan),
            "odds_source": rec.get("odds_source"),
            "tactical_insight_es": ins_es,
            "tactical_insight_en": ins_en,
            "bzzoiro_home_team_id": rec.get("bzzoiro_home_team_id"),
            "bzzoiro_away_team_id": rec.get("bzzoiro_away_team_id"),
            "bzzoiro_home_logo_url": rec.get("bzzoiro_home_logo_url"),
            "bzzoiro_away_logo_url": rec.get("bzzoiro_away_logo_url"),
            "home_lineup_status": rec.get("home_lineup_status"),
            "away_lineup_status": rec.get("away_lineup_status"),
            "home_formation": rec.get("home_formation"),
            "away_formation": rec.get("away_formation"),
            "predicted_at_utc": pred_iso,
        })

    out_df = pd.DataFrame(out_rows)
    for col in ("bzzoiro_home_team_id", "bzzoiro_away_team_id"):
        out_df[col] = pd.to_numeric(out_df[col], errors="coerce").astype("Int64")

    out_path = proc_dir / "live_upcoming_predictions.parquet"
    out_df.to_parquet(out_path, index=False, compression="zstd", compression_level=9)
    # Closed-Loop: append pre-match snapshot into append-only predictions_ledger.parquet
    append_predictions_to_ledger(out_df, proc_dir / "predictions_ledger.parquet")
    return out_df


def compute_v71_quant_enrichment(
    df: pd.DataFrame,
    *,
    devig_method: str = "power",
    cfg: Any | None = None,
) -> pd.DataFrame:
    """Non-invasive v7.1/v7.2 quantitative enrichment for ledger or live predictions.

    Computes backward-compatible analytics columns without mutating existing
    Parquet schemas:
      - `rps`: Ranked Probability Score (NaN for unsettled rows without `actual_ftr`/`ftr`)
      - `match_entropy_norm`: Normalized Shannon entropy in [0, 1] for `[prob_1, prob_x, prob_2]`
      - `devig_method`: Effective devigging method applied to consensus odds (`power`/`shin`/fallback/`none`)
      - `prob_mkt_devig_H/D/A`: Non-linearly devigged market probabilities (NaN when odds missing)
      - `sanity_gate_status`: `ELIGIBLE`, explicit gate rejection reason, or `NO_ODDS`
    """
    from src.models.devig import devig_compare
    from src.models.prob_metrics import match_entropy_normalized, ranked_probability_score_per_match
    from src.models.risk_staking import ValueSanityConfig, apply_value_sanity_gates

    out = df.copy()
    if out.empty:
        out["rps"] = pd.Series(dtype="float64")
        out["match_entropy_norm"] = pd.Series(dtype="float64")
        out["devig_method"] = pd.Series(dtype="string")
        out["prob_mkt_devig_H"] = pd.Series(dtype="float64")
        out["prob_mkt_devig_D"] = pd.Series(dtype="float64")
        out["prob_mkt_devig_A"] = pd.Series(dtype="float64")
        out["sanity_gate_status"] = pd.Series(dtype="string")
        return out

    sanity_cfg = cfg if isinstance(cfg, ValueSanityConfig) else ValueSanityConfig()
    n = len(out)

    p1 = pd.to_numeric(out["prob_1"], errors="coerce").to_numpy(dtype=np.float64) if "prob_1" in out.columns else np.full(n, np.nan)
    px = pd.to_numeric(out["prob_x"], errors="coerce").to_numpy(dtype=np.float64) if "prob_x" in out.columns else np.full(n, np.nan)
    p2 = pd.to_numeric(out["prob_2"], errors="coerce").to_numpy(dtype=np.float64) if "prob_2" in out.columns else np.full(n, np.nan)
    probs_1x2 = np.column_stack([p1, px, p2])

    # 1) Normalized 1X2 match entropy
    entropies = np.array([match_entropy_normalized(row) for row in probs_1x2], dtype=np.float64)

    # 2) RPS for settled rows (safe NaN when outcome column absent or unsettled)
    rps_vals = np.full(n, np.nan, dtype=np.float64)
    outcome_col = "actual_ftr" if "actual_ftr" in out.columns else ("ftr" if "ftr" in out.columns else None)
    if outcome_col is not None:
        outcomes_raw = out[outcome_col].astype("string").str.strip().str.upper()
        valid_out = outcomes_raw.isin(["H", "D", "A", "1", "X", "2"]).to_numpy()
        if np.any(valid_out):
            rps_vals[valid_out] = ranked_probability_score_per_match(
                probs_1x2[valid_out],
                outcomes_raw.to_numpy()[valid_out],
                order=("H", "D", "A"),
            )

    # 3) Non-linear devigging + Value Sanity Gate status on consensus 1X2 odds
    has_odds = all(c in out.columns for c in ("odds_consensus_H", "odds_consensus_D", "odds_consensus_A"))
    devig_used = ["none"] * n
    gate_status = ["NO_ODDS"] * n
    mkt_devig = np.full((n, 3), np.nan, dtype=np.float64)

    if has_odds:
        oh = pd.to_numeric(out["odds_consensus_H"], errors="coerce").to_numpy(dtype=np.float64)
        od = pd.to_numeric(out["odds_consensus_D"], errors="coerce").to_numpy(dtype=np.float64)
        oa = pd.to_numeric(out["odds_consensus_A"], errors="coerce").to_numpy(dtype=np.float64)
        for i in range(n):
            if not (np.isfinite(oh[i]) and np.isfinite(od[i]) and np.isfinite(oa[i]) and oh[i] > 1.0 and od[i] > 1.0 and oa[i] > 1.0):
                continue
            dv = devig_compare([oh[i], od[i], oa[i]], method=devig_method)
            devig_used[i] = str(dv["method_used"])
            mkt_p = dv["probs"]
            if not np.all(np.isfinite(probs_1x2[i])) or not np.all(np.isfinite(mkt_p)):
                gate_status[i] = "INVALID_INPUT"
                continue
            mkt_devig[i] = mkt_p
            edges = probs_1x2[i] - mkt_p
            best_k = int(np.argmax(edges))
            odds_vec = (oh[i], od[i], oa[i])
            g = apply_value_sanity_gates(
                float(probs_1x2[i, best_k]),
                float(odds_vec[best_k]),
                float(mkt_p[best_k]),
                sanity_cfg,
            )
            gate_status[i] = "ELIGIBLE" if g["eligible"] else str(g["rejection_reason"])

    out["rps"] = rps_vals
    out["match_entropy_norm"] = entropies
    out["devig_method"] = pd.Series(devig_used, index=out.index, dtype="string")
    out["prob_mkt_devig_H"] = mkt_devig[:, 0]
    out["prob_mkt_devig_D"] = mkt_devig[:, 1]
    out["prob_mkt_devig_A"] = mkt_devig[:, 2]
    out["sanity_gate_status"] = pd.Series(gate_status, index=out.index, dtype="string")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict and rank 6 markets for upcoming fixtures.")
    parser.add_argument(
        "--short-tournament",
        action="store_true",
        help="Force Short Tournament Mode (higher weight on recent 5-match form & 4x4 style clash).",
    )
    args = parser.parse_args()

    df = run_upcoming_predictions(short_tournament_mode=True if args.short_tournament else None)
    out_path = PROCESSED_DIR / "live_upcoming_predictions.parquet"
    print(f"live_upcoming_predictions.parquet: {len(df)} fixtures ({out_path.stat().st_size / 1024:.2f} KB)")
    if not df.empty:
        print(
            df[["match_date", "league_code", "home_team_name", "away_team_name", "top1_market_label", "top1_prob", "edge_vs_market_pct"]]
            .head(8)
            .to_string(index=False)
        )


if __name__ == "__main__":
    main()
