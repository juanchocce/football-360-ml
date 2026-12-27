"""Multi-calendar `season_progress` normalization and Peru altitude delta utilities.

Separates football competition calendars cleanly:
  1. European split-year leagues (`YYYY/YYYY+1`): H1 (`progress < 0.5`) vs H2 (`progress >= 0.5`).
  2. Calendar-year leagues (`USA`, `BRA`, `NOR`, `SWE`, `FIN`, `IRL`, `JPN`, `CHN`, `PER`): `YYYY`.
  3. Short-tournament split leagues (`ARG`, `MEX`, `COL`, `PER`): `Apertura` / `Clausura` / `Playoffs`.

All `season_progress` values are computed causally (games already played before match `t`
divided by expected games in stage) and clipped strictly into `[0.0, 1.0]`.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PERU_ALTITUDES_PATH = PROJECT_ROOT / "config" / "peru_stadium_altitudes.json"

CALENDAR_YEAR_LEAGUES = {"USA", "BRA", "PER", "NOR", "SWE", "FIN", "IRL", "JPN", "CHN"}
SHORT_TOURNAMENT_LEAGUES = {"ARG", "MEX", "COL", "PER"}
TOP5_EU_LEAGUES = {"E0", "SP1", "I1", "D1", "F1"}


def _norm_key(text: str) -> str:
    s = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode("ascii")
    return " ".join(s.lower().strip().split())


def load_peru_altitudes(path: Path = PERU_ALTITUDES_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_peru_club_altitude(club_name: str, catalog: dict[str, Any] | None = None) -> dict[str, Any]:
    cat = catalog or load_peru_altitudes()
    key = _norm_key(club_name)
    for cname, info in (cat.get("clubs") or {}).items():
        if _norm_key(cname) == key or key in {_norm_key(a) for a in info.get("aliases", [])}:
            return {"club": cname, **info}
    # Substring fallback
    for cname, info in (cat.get("clubs") or {}).items():
        if key and (key in _norm_key(cname) or _norm_key(cname) in key):
            return {"club": cname, **info}
    return {"club": club_name, "city": None, "altitude_m": float("nan"), "tier": "AUSENTE", "source_precision": "AUSENTE"}


def compute_altitude_delta(
    home_city: str | None,
    away_city: str | None,
    catalog: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute home minus away altitude delta (m.s.n.m.) and clash label.

    Classifications:
      - `Altura vs Costa`: home >= 1,500 m and away < 500 m (home plays in altitude vs coastal visitor)
      - `Costa vs Altura`: home < 500 m and away >= 1,500 m
      - `Neutral/Similar`: otherwise (both altitude, both coast, or < 1,000 m difference)
    """
    cat = catalog or load_peru_altitudes()
    cities = cat.get("cities") or {}
    city_map = {_norm_key(k): v for k, v in cities.items()}

    h_info = city_map.get(_norm_key(home_city or ""))
    a_info = city_map.get(_norm_key(away_city or ""))
    if h_info is None or a_info is None:
        return {
            "home_alt_m": float("nan"),
            "away_alt_m": float("nan"),
            "altitude_delta_m": float("nan"),
            "clash": "AUSENTE",
            "source_precision": "AUSENTE",
        }

    h_alt = float(h_info["altitude_m"])
    a_alt = float(a_info["altitude_m"])
    delta = h_alt - a_alt
    if h_alt >= 1500.0 and a_alt < 500.0:
        clash = "Altura vs Costa"
    elif h_alt < 500.0 and a_alt >= 1500.0:
        clash = "Costa vs Altura"
    else:
        clash = "Neutral/Similar"

    return {
        "home_alt_m": h_alt,
        "away_alt_m": a_alt,
        "altitude_delta_m": delta,
        "clash": clash,
        "source_precision": "city_approx_msnm",
    }


def infer_calendar_type(league_code: str) -> str:
    lg = str(league_code or "").upper()
    if lg in SHORT_TOURNAMENT_LEAGUES:
        return "short_tournament"
    if lg in CALENDAR_YEAR_LEAGUES:
        return "calendar_year"
    return "european_split_year"


def compute_season_progress(
    df: pd.DataFrame,
    *,
    league_col: str = "league_code",
    season_col: str = "season_start_year",
    stage_col: str | None = None,
    date_col: str = "match_date",
    home_col: str = "home_team_id",
    away_col: str = "away_team_id",
) -> pd.Series:
    """Compute causal `season_progress = games_played_in_stage / expected_games_in_stage` in [0, 1].

    Uses strictly prior matches per team within `(league, season, stage)` so match `t`
    never leaks future calendar length beyond expected stage size.
    """
    if df.empty:
        return pd.Series(dtype="float32")

    work = df.copy()
    work["_orig_idx"] = np.arange(len(work))
    work["_dt"] = pd.to_datetime(work[date_col], utc=True, errors="coerce")
    if stage_col and stage_col in work.columns:
        work["_stage"] = work[stage_col].fillna("Regular").astype(str)
    else:
        # For short-tournament leagues without explicit stage column, split by calendar half (H1 Jan-Jun / H2 Jul-Dec)
        is_short = work[league_col].astype(str).str.upper().isin(SHORT_TOURNAMENT_LEAGUES)
        month = work["_dt"].dt.month.fillna(1)
        work["_stage"] = np.where(is_short, np.where(month <= 6, "Apertura_H1", "Clausura_H2"), "Regular")

    work = work.sort_values([league_col, season_col, "_stage", "_dt", "_orig_idx"]).reset_index(drop=True)

    # Estimate expected games per team in stage from team count N -> 2*(N-1) for double round-robin, (N-1) for single short stage
    progress = np.full(len(work), np.nan, dtype=np.float64)
    for (lg, ssn, stg), grp in work.groupby([league_col, season_col, "_stage"], sort=False):
        teams = set(grp[home_col].astype(str)).union(set(grp[away_col].astype(str)))
        n_teams = max(2, len(teams))
        is_short_lg = str(lg).upper() in SHORT_TOURNAMENT_LEAGUES
        if "playoff" in str(stg).lower() or "final" in str(stg).lower() or "semi" in str(stg).lower():
            expected_games = max(2, len(grp) * 2 // n_teams)
        elif is_short_lg:
            expected_games = max(10, n_teams - 1)
        else:
            expected_games = max(18, 2 * (n_teams - 1))

        played_cnt: dict[str, int] = {}
        for row in grp.itertuples(index=True):
            h = str(getattr(row, home_col))
            a = str(getattr(row, away_col))
            gp_h = played_cnt.get(h, 0)
            gp_a = played_cnt.get(a, 0)
            avg_gp = 0.5 * (gp_h + gp_a)
            progress[row.Index] = float(np.clip(avg_gp / float(expected_games), 0.0, 1.0))
            played_cnt[h] = gp_h + 1
            played_cnt[a] = gp_a + 1

    out = pd.Series(progress, index=work["_orig_idx"], dtype="float32").sort_index()
    out.index = df.index
    return out


def audit_season_progress_halves(matches_canonical_path: Path) -> dict[str, Any]:
    """Compare `season_progress < 0.5` vs `>= 0.5` across USA, BRA, ARG, MEX vs Top-5 EU."""
    cols = [
        "match_id", "match_date", "league_code", "season_start_year",
        "home_team_id", "away_team_id", "home_goals", "away_goals", "ftr",
        "elo_prob_H", "elo_prob_D", "elo_prob_A",
    ]
    mc = pd.read_parquet(matches_canonical_path, columns=cols)
    target_lgs = ["USA", "BRA", "ARG", "MEX", "E0", "SP1", "I1", "D1", "F1"]
    sub = mc[
        mc["league_code"].isin(target_lgs)
        & mc["ftr"].isin(["H", "D", "A"])
        & mc["elo_prob_H"].notna()
        & mc["home_goals"].notna()
        & mc["away_goals"].notna()
    ].copy()

    sub["season_progress"] = compute_season_progress(sub)
    sub["total_goals"] = sub["home_goals"].astype(float) + sub["away_goals"].astype(float)
    sub["is_home_win"] = (sub["ftr"] == "H").astype(float)
    sub["actual_home_pts"] = np.where(sub["ftr"] == "H", 3.0, np.where(sub["ftr"] == "D", 1.0, 0.0))
    sub["exp_home_pts"] = 3.0 * sub["elo_prob_H"].astype(float) + 1.0 * sub["elo_prob_D"].astype(float)
    sub["elo_home_pts_resid"] = sub["actual_home_pts"] - sub["exp_home_pts"]

    def _summarize(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
        if a.size < 10 or b.size < 10:
            return {"n_first": int(a.size), "n_second": int(b.size)}
        pooled = np.sqrt(((a.size - 1) * np.var(a, ddof=1) + (b.size - 1) * np.var(b, ddof=1)) / (a.size + b.size - 2))
        d = float((np.mean(a) - np.mean(b)) / pooled) if pooled > 1e-12 else 0.0
        tp = float(stats.ttest_ind(a, b, equal_var=False).pvalue)
        up = float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)
        return {
            "n_first_half": int(a.size),
            "n_second_half": int(b.size),
            "mean_first": round(float(np.mean(a)), 4),
            "mean_second": round(float(np.mean(b)), 4),
            "diff": round(float(np.mean(a) - np.mean(b)), 4),
            "cohens_d": round(d, 4),
            "welch_p": float(f"{tp:.3e}"),
            "mannwhitney_p": float(f"{up:.3e}"),
        }

    results: dict[str, Any] = {}
    for label, lg_list in [
        ("Top5_EU", ["E0", "SP1", "I1", "D1", "F1"]),
        ("USA", ["USA"]),
        ("BRA", ["BRA"]),
        ("ARG", ["ARG"]),
        ("MEX", ["MEX"]),
    ]:
        g = sub[sub["league_code"].isin(lg_list)]
        h1 = g[g["season_progress"] < 0.5]
        h2 = g[g["season_progress"] >= 0.5]
        results[label] = {
            "calendar_type": infer_calendar_type(lg_list[0]) if len(lg_list) == 1 else "european_split_year",
            "elo_home_pts_resid": _summarize(h1["elo_home_pts_resid"].to_numpy(), h2["elo_home_pts_resid"].to_numpy()),
            "total_goals": _summarize(h1["total_goals"].to_numpy(), h2["total_goals"].to_numpy()),
            "home_win_rate": _summarize(h1["is_home_win"].to_numpy(), h2["is_home_win"].to_numpy()),
        }
    return results
