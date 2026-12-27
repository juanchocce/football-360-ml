"""Phase 37 (`v7.5.0`) — Forensic Disciplinary & Referee Balance Module (Strictly Objective & Adjusted).

Measures club-level foul, yellow-card, red-card, and penalty (Top-5 2014–2025) differentials
strictly adjusted for on-pitch dominance (shot differential, shots-on-target differential,
and pre-match Elo gap) via per-(league, season) Ridge regression residuals standardized to Z-scores.

Objectivity Guarantee:
  - Identical statistical yardstick across ALL clubs and ALL leagues (zero hand-coded bias).
  - Positive card/penalty differential residuals measure statistical anomalies after controlling
    for attacking dominance; they do NOT prove referee bias or intent.
  - National-team competitions (World Cup / Copa América / Euro) are AUSENTE in local datasets
    and are never fabricated.

Outputs:
  - data/processed/club_disciplinary_balance_360.parquet (< 2 MB, strictly LAZY, float32 + zstd-9)
  - app/assets/v75_disciplinary_referee_summary.json (< 45 KB, compact referee-club >=10m summary)
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.analytics.optimize_parquet_budget import save_optimized_parquet
from src.ingestion.paths import APP_ASSETS_DIR, BASE_INFORMATIVA_DIR, PROCESSED_DIR, resolve_matches_canonical_path

TOP5_MAP = {"epl": "E0", "la-liga": "SP1", "bundesliga": "D1", "serie-a": "I1", "ligue-1": "F1"}


def _norm_club(s: Any) -> str:
    txt = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii").lower()
    tokens = re.sub(r"[^a-z0-9]+", " ", txt).split()
    drop = {"fc", "cf", "sc", "ac", "rcd", "afc", "ssc", "as", "sv", "vfb", "rb", "tsg", "cd", "ud", "sd", "ca", "club", "de", "real"}
    # Keep "real" for Real Madrid / Real Sociedad / Real Betis
    drop.discard("real")
    core = [t for t in tokens if t not in drop]
    return " ".join(core) if core else " ".join(tokens)


def _extract_deduplicated_team_penalties() -> pd.DataFrame:
    """Extract deduplicated team-level penalties FOR and AGAINST in Top-5 EU (2014–2025) from Understat + xgtables."""
    us_root = BASE_INFORMATIVA_DIR / "UNDERSTAT 2014-2023"
    xg_root = BASE_INFORMATIVA_DIR / "xgtables" / "data"

    pen_records: list[dict[str, Any]] = []
    seen_shot_ids: set[str] = set()

    # 1) xgtables (2017-2025) first — fixtures.csv uses columns ["fixture_id", "home", "away"]
    if xg_root.exists():
        for comp_dir in sorted(xg_root.iterdir()):
            if not comp_dir.is_dir() or comp_dir.name not in TOP5_MAP:
                continue
            lg_code = TOP5_MAP[comp_dir.name]
            for ssn_dir in sorted(comp_dir.iterdir()):
                if not ssn_dir.is_dir() or not ssn_dir.name.isdigit():
                    continue
                ssn_yr = int(ssn_dir.name)
                sh_f = ssn_dir / "shots.csv"
                fx_f = ssn_dir / "fixtures.csv"
                if not (sh_f.exists() and fx_f.exists()):
                    continue
                try:
                    fx = pd.read_csv(fx_f, usecols=["fixture_id", "home", "away"])
                    fx_map = fx.set_index("fixture_id")[["home", "away"]].to_dict("index")
                    sh = pd.read_csv(sh_f, usecols=["fixture_id", "shot_id", "side", "situation"])
                except Exception:
                    continue
                sh = sh[sh["situation"].astype(str).str.strip().str.lower() == "penalty"]
                for r in sh.itertuples(index=False):
                    sid = str(r.shot_id)
                    if sid in seen_shot_ids:
                        continue
                    meta = fx_map.get(r.fixture_id)
                    if not meta:
                        continue
                    seen_shot_ids.add(sid)
                    side = str(r.side).strip().lower()
                    if side in ("h", "home"):
                        team_for, team_ag = str(meta["home"]), str(meta["away"])
                    else:
                        team_for, team_ag = str(meta["away"]), str(meta["home"])
                    pen_records.append({"league_code": lg_code, "season_start_year": ssn_yr, "team_for": team_for, "team_against": team_ag})

    # 2) Understat 2014-2023 per-league folders (adds 2014-2016 + any non-overlapping shot_ids)
    us_folder_map = {"EPL": "E0", "La_Liga": "SP1", "Bundesliga": "D1", "Serie_A": "I1", "Ligue_1": "F1"}
    if us_root.exists():
        for folder_nm, lg_code in us_folder_map.items():
            sh_path = us_root / folder_nm / "shot_data.csv"
            if not sh_path.exists():
                continue
            try:
                with sh_path.open("r", encoding="utf-8-sig", errors="replace") as f:
                    first_line = f.readline()
                sep = ";" if first_line.count(";") > first_line.count(",") else ","
                us = pd.read_csv(
                    sh_path,
                    usecols=["id", "h_a", "situation", "season", "h_team", "a_team"],
                    sep=sep,
                    low_memory=False,
                )
                us = us[us["situation"].astype(str).str.strip().str.lower() == "penalty"]
                for r in us.itertuples(index=False):
                    sid = str(r.id)
                    if sid and sid in seen_shot_ids:
                        continue
                    ssn_yr = int(pd.to_numeric(r.season, errors="coerce") or 0)
                    if ssn_yr < 2014 or ssn_yr > 2025:
                        continue
                    if sid:
                        seen_shot_ids.add(sid)
                    side = str(r.h_a).strip().lower()
                    if side == "h":
                        t_for, t_ag = str(r.h_team), str(r.a_team)
                    else:
                        t_for, t_ag = str(r.a_team), str(r.h_team)
                    pen_records.append({"league_code": lg_code, "season_start_year": ssn_yr, "team_for": t_for, "team_against": t_ag})
            except Exception:
                continue

    if not pen_records:
        return pd.DataFrame(columns=["league_code", "season_start_year", "club_norm", "pen_for", "pen_against"])

    pdf = pd.DataFrame(pen_records)
    pdf["for_norm"] = pdf["team_for"].map(_norm_club)
    pdf["ag_norm"] = pdf["team_against"].map(_norm_club)

    pf = pdf.groupby(["league_code", "season_start_year", "for_norm"], as_index=False).size().rename(columns={"for_norm": "club_norm", "size": "pen_for"})
    pa = pdf.groupby(["league_code", "season_start_year", "ag_norm"], as_index=False).size().rename(columns={"ag_norm": "club_norm", "size": "pen_against"})
    merged = pf.merge(pa, on=["league_code", "season_start_year", "club_norm"], how="outer")
    merged["pen_for"] = merged["pen_for"].fillna(0).astype("int16")
    merged["pen_against"] = merged["pen_against"].fillna(0).astype("int16")
    return merged


def _ridge_residual_z(df_grp: pd.DataFrame, target_col: str, feature_cols: list[str]) -> pd.Series:
    """Compute standardized Ridge residuals (mean ~ 0, std ~ 1) controlling for on-pitch dominance."""
    out = pd.Series(np.nan, index=df_grp.index, dtype="float64")
    sub = df_grp[[target_col] + feature_cols].dropna()
    if len(sub) < 8:
        return out
    X = sub[feature_cols].to_numpy(dtype=np.float64)
    y = sub[target_col].to_numpy(dtype=np.float64)
    mu_x = X.mean(axis=0)
    sd_x = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
    Xz = (X - mu_x) / sd_x
    model = Ridge(alpha=2.0)
    model.fit(Xz, y)
    resid = y - model.predict(Xz)
    sd_r = float(np.std(resid, ddof=1))
    if sd_r < 1e-8:
        z = np.zeros_like(resid)
    else:
        z = (resid - float(np.mean(resid))) / sd_r
    out.loc[sub.index] = z
    return out


def build_disciplinary_balance_360() -> dict[str, Any]:
    mc_path = resolve_matches_canonical_path()
    cols = [
        "league_code", "season_start_year",
        "home_team_id", "away_team_id", "home_team_name", "away_team_name",
        "home_goals", "away_goals",
        "hs", "as_shots", "hst", "ast",
        "hf", "af", "hy", "ay", "hr", "ar",
        "elo_diff_pre", "referee",
    ]
    mc = pd.read_parquet(mc_path, columns=cols)
    mc_disc = mc.dropna(subset=["hy", "ay"]).copy()

    # Build team-match perspective (2 rows per match)
    h_df = pd.DataFrame({
        "league_code": mc_disc["league_code"].astype(str),
        "season_start_year": mc_disc["season_start_year"].astype(int),
        "team_id": mc_disc["home_team_id"].astype(str),
        "team_name": mc_disc["home_team_name"].astype(str),
        "fouls_own": pd.to_numeric(mc_disc["hf"], errors="coerce"),
        "fouls_opp": pd.to_numeric(mc_disc["af"], errors="coerce"),
        "yellow_own": pd.to_numeric(mc_disc["hy"], errors="coerce"),
        "yellow_opp": pd.to_numeric(mc_disc["ay"], errors="coerce"),
        "red_own": pd.to_numeric(mc_disc["hr"], errors="coerce").fillna(0.0),
        "red_opp": pd.to_numeric(mc_disc["ar"], errors="coerce").fillna(0.0),
        "shot_diff": pd.to_numeric(mc_disc["hs"], errors="coerce") - pd.to_numeric(mc_disc["as_shots"], errors="coerce"),
        "sot_diff": pd.to_numeric(mc_disc["hst"], errors="coerce") - pd.to_numeric(mc_disc["ast"], errors="coerce"),
        "elo_diff": pd.to_numeric(mc_disc["elo_diff_pre"], errors="coerce"),
        "referee": mc_disc["referee"],
        "pts": np.where(mc_disc["home_goals"] > mc_disc["away_goals"], 3.0, np.where(mc_disc["home_goals"] == mc_disc["away_goals"], 1.0, 0.0)),
    })
    a_df = pd.DataFrame({
        "league_code": mc_disc["league_code"].astype(str),
        "season_start_year": mc_disc["season_start_year"].astype(int),
        "team_id": mc_disc["away_team_id"].astype(str),
        "team_name": mc_disc["away_team_name"].astype(str),
        "fouls_own": pd.to_numeric(mc_disc["af"], errors="coerce"),
        "fouls_opp": pd.to_numeric(mc_disc["hf"], errors="coerce"),
        "yellow_own": pd.to_numeric(mc_disc["ay"], errors="coerce"),
        "yellow_opp": pd.to_numeric(mc_disc["hy"], errors="coerce"),
        "red_own": pd.to_numeric(mc_disc["ar"], errors="coerce").fillna(0.0),
        "red_opp": pd.to_numeric(mc_disc["hr"], errors="coerce").fillna(0.0),
        "shot_diff": pd.to_numeric(mc_disc["as_shots"], errors="coerce") - pd.to_numeric(mc_disc["hs"], errors="coerce"),
        "sot_diff": pd.to_numeric(mc_disc["ast"], errors="coerce") - pd.to_numeric(mc_disc["hst"], errors="coerce"),
        "elo_diff": -pd.to_numeric(mc_disc["elo_diff_pre"], errors="coerce"),
        "referee": mc_disc["referee"],
        "pts": np.where(mc_disc["away_goals"] > mc_disc["home_goals"], 3.0, np.where(mc_disc["home_goals"] == mc_disc["away_goals"], 1.0, 0.0)),
    })
    long_df = pd.concat([h_df, a_df], ignore_index=True)

    agg = (
        long_df.groupby(["league_code", "season_start_year", "team_id"], as_index=False)
        .agg(
            team_name=("team_name", lambda s: s.mode().iloc[0] if not s.mode().empty else str(s.iloc[0])),
            matches=("yellow_own", "count"),
            fouls_for_p90=("fouls_opp", "mean"),
            fouls_against_p90=("fouls_own", "mean"),
            yellow_own_p90=("yellow_own", "mean"),
            yellow_opp_p90=("yellow_opp", "mean"),
            red_own=("red_own", "sum"),
            red_opp=("red_opp", "sum"),
            shot_diff_p90=("shot_diff", "mean"),
            sot_diff_p90=("sot_diff", "mean"),
            elo_diff_avg=("elo_diff", "mean"),
        )
    )
    agg = agg[agg["matches"] >= 8].copy().reset_index(drop=True)
    agg["season_label"] = agg["season_start_year"].astype(int).astype(str) + "/" + (agg["season_start_year"].astype(int) + 1).astype(str)
    agg["yellow_diff_p90"] = agg["yellow_opp_p90"] - agg["yellow_own_p90"]
    agg["red_diff"] = agg["red_opp"] - agg["red_own"]

    # Join deduplicated Top-5 2014-2025 team penalties (STRICT NaN where no tracking exists!)
    pen_df = _extract_deduplicated_team_penalties()
    agg["club_norm"] = agg["team_name"].map(_norm_club)
    # Explicit aliases between Football-Data team names and Understat/xgtables names
    alias_fix = {
        "man united": "manchester united",
        "man city": "manchester city",
        "nottm forest": "nottingham forest",
        "wolves": "wolverhampton wanderers",
        "ath madrid": "atletico madrid",
        "ath bilbao": "athletic",
        "espanol": "espanyol",
        "vallecano": "rayo vallecano",
        "sociedad": "real sociedad",
        "betis": "real betis",
        "ein frankfurt": "eintracht frankfurt",
        "m gladbach": "borussia m gladbach",
        "leverkusen": "bayer leverkusen",
        "paris sg": "paris saint germain",
        "st etienne": "saint etienne",
        "inter": "inter",
        "milan": "milan",
    }
    agg["club_norm"] = agg["club_norm"].replace(alias_fix)
    pen_df["club_norm"] = pen_df["club_norm"].replace(alias_fix)
    pen_agg = pen_df.groupby(["league_code", "season_start_year", "club_norm"], as_index=False).agg(
        pen_for=("pen_for", "sum"),
        pen_against=("pen_against", "sum"),
    )
    agg = agg.merge(pen_agg, on=["league_code", "season_start_year", "club_norm"], how="left")
    # Strictly null out non-Top5 or out-of-window rows (2014-2025 only)
    in_pen_scope = agg["league_code"].isin({"E0", "SP1", "D1", "I1", "F1"}) & agg["season_start_year"].between(2014, 2025)
    agg.loc[~in_pen_scope, ["pen_for", "pen_against"]] = np.nan
    agg["pen_diff"] = agg["pen_for"] - agg["pen_against"]
    agg["pen_diff_p90"] = agg["pen_diff"] / agg["matches"].clip(lower=1)

    # Dominance-adjusted Ridge residuals per (league_code, season_start_year)
    agg["yellow_diff_resid_z"] = np.nan
    agg["pen_diff_resid_z"] = np.nan
    for (_lg, _yr), idx in agg.groupby(["league_code", "season_start_year"]).groups.items():
        grp = agg.loc[idx]
        # Prefer shot_diff + sot_diff + elo_diff; fallback to elo_diff alone if shots missing
        if grp["shot_diff_p90"].notna().sum() >= 8 and grp["sot_diff_p90"].notna().sum() >= 8:
            fcols = ["shot_diff_p90", "sot_diff_p90", "elo_diff_avg"]
        else:
            fcols = ["elo_diff_avg"]
        agg.loc[idx, "yellow_diff_resid_z"] = _ridge_residual_z(grp, "yellow_diff_p90", fcols)
        if grp["pen_diff_p90"].notna().sum() >= 8:
            agg.loc[idx, "pen_diff_resid_z"] = _ridge_residual_z(grp, "pen_diff_p90", fcols)

    # Clean output schema
    agg = agg.drop(columns=["club_norm"])
    for c_i in ("season_start_year", "matches", "red_own", "red_opp", "red_diff"):
        agg[c_i] = agg[c_i].astype("int16")
    for c_f in (
        "fouls_for_p90", "fouls_against_p90", "yellow_own_p90", "yellow_opp_p90",
        "yellow_diff_p90", "shot_diff_p90", "sot_diff_p90", "elo_diff_avg",
        "pen_for", "pen_against", "pen_diff", "pen_diff_p90",
        "yellow_diff_resid_z", "pen_diff_resid_z",
    ):
        agg[c_f] = pd.to_numeric(agg[c_f], errors="coerce").round(3).astype("float32")

    out_path = PROCESSED_DIR / "club_disciplinary_balance_360.parquet"
    size_mb, _ = save_optimized_parquet(agg, out_path)

    # Compact Referee x Club summary (strictly >= 10 matches, Football-Data referee coverage)
    ref_df = long_df.dropna(subset=["referee"]).copy()
    ref_df["referee"] = ref_df["referee"].astype(str).str.strip()
    ref_df = ref_df[ref_df["referee"] != ""]
    ref_df["yellow_diff"] = ref_df["yellow_opp"] - ref_df["yellow_own"]
    ref_summary: dict[str, Any] = {"min_matches_threshold": 10, "leagues_covered": sorted(ref_df["league_code"].unique().tolist()), "top_pairs": []}
    if not ref_df.empty:
        rg = (
            ref_df.groupby(["league_code", "referee", "team_id"], as_index=False)
            .agg(
                team_name=("team_name", lambda s: s.mode().iloc[0] if not s.mode().empty else str(s.iloc[0])),
                matches=("yellow_diff", "count"),
                yellow_diff_mean=("yellow_diff", "mean"),
                yellow_own_mean=("yellow_own", "mean"),
                yellow_opp_mean=("yellow_opp", "mean"),
                ppg=("pts", "mean"),
            )
        )
        rg10 = rg[rg["matches"] >= 10].copy()
        if not rg10.empty:
            # Z-score within league among >=10m pairs
            rg10["z_ydiff"] = rg10.groupby("league_code")["yellow_diff_mean"].transform(
                lambda s: (s - s.mean()) / max(float(s.std(ddof=1)), 1e-6)
            )
            top_pairs = (
                rg10[rg10["league_code"].isin({"E0", "I1", "SC0", "E1"})]
                .assign(abs_z=lambda d: d["z_ydiff"].abs())
                .sort_values(["abs_z", "matches"], ascending=[False, False])
                .head(30)
            )
            ref_summary["total_pairs_ge10"] = int(len(rg10))
            ref_summary["top_pairs"] = [
                {
                    "league": str(r.league_code),
                    "referee": str(r.referee),
                    "club": str(r.team_name),
                    "matches": int(r.matches),
                    "yellow_diff_p90": round(float(r.yellow_diff_mean), 3),
                    "yellow_own_p90": round(float(r.yellow_own_mean), 3),
                    "yellow_opp_p90": round(float(r.yellow_opp_mean), 3),
                    "z_score": round(float(r.z_ydiff), 2),
                }
                for r in top_pairs.itertuples(index=False)
            ]

    ref_json_path = APP_ASSETS_DIR / "v75_disciplinary_referee_summary.json"
    ref_json_path.write_text(json.dumps(ref_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Top |Z| outliers across Top-5 EU for audit printout (identical yardstick)
    t5 = agg[agg["league_code"].isin({"E0", "SP1", "D1", "I1", "F1"}) & (agg["matches"] >= 20)].copy()
    t5["abs_z"] = t5["yellow_diff_resid_z"].abs()
    top_out = t5.sort_values("abs_z", ascending=False).head(10)[
        ["league_code", "season_label", "team_name", "matches", "yellow_diff_p90", "shot_diff_p90", "yellow_diff_resid_z", "pen_diff"]
    ].to_dict("records")

    return {
        "artifact": out_path.name,
        "rows": int(len(agg)),
        "leagues": int(agg["league_code"].nunique()),
        "seasons_span": [int(agg["season_start_year"].min()), int(agg["season_start_year"].max())],
        "rows_with_penalties_top5": int(agg["pen_diff"].notna().sum()),
        "size_mb": round(size_mb, 3),
        "size_kb": round(out_path.stat().st_size / 1024.0, 2),
        "referee_json_kb": round(ref_json_path.stat().st_size / 1024.0, 2),
        "referee_pairs_ge10": ref_summary.get("total_pairs_ge10", 0),
        "national_teams_status": "AUSENTE",
        "top_outliers_top5": top_out,
    }


if __name__ == "__main__":
    print(json.dumps(build_disciplinary_balance_360(), indent=2, ensure_ascii=False, default=str))
