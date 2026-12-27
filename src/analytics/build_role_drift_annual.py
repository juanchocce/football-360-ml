"""Bloque C3: Annual Positional Role Drift (2014-2025) with Orthogonal Vector Decomposition.

Annualizes shot geometry (`avg_shot_dist_m`, `pct_shots_in_box`, `pct_headers`) from
STRICTLY READ-ONLY `base_informativa/` (`UNDERSTAT 2014-2023` + `xgtables 2017-2025`,
deduplicated cleanly by `shot_id`) and joins with `data/processed/player_seasons_360.parquet`
(`np_xg_per90`, `xa_per90`, `key_passes_per90`, `xg_buildup_per90`, `xg_chain_per90`, `primary_position`).

Design invariants:
  - Orthogonal decomposition (`finish_share`, `progression_share`, `role_drift_l2`) NEVER
    blindly sums `G+A`.
  - Strictly `NaN` pre-2014 (no optical fabrication); rows span `2014–2025`.
  - Unbiased empirical `Liga vs UCL KO vs Finales` audit for target stars using `goat_all_goals_360.parquet`
    and `opponent_tier_splits_360.parquet`.

Outputs:
  - `data/processed/player_role_drift_annual.parquet` (< 2 MB)
  - `data/interim/phase34_role_drift_audit.json`
"""

from __future__ import annotations

import json
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd


BASE_DIR = PROJECT_ROOT / "base_informativa"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
OUT_PARQUET = PROCESSED_DIR / "player_role_drift_annual.parquet"
OUT_AUDIT = INTERIM_DIR / "phase34_role_drift_audit.json"

PITCH_LEN_M = 105.0
PITCH_WID_M = 68.0


def _norm_name(s: Any) -> str:
    txt = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii")
    return " ".join(txt.lower().strip().split())


def _rescale_understat_coord(arr: pd.Series) -> np.ndarray:
    """Fix known x1000 scale artifacts in UNDERSTAT 2014-2023 shot_data.csv (Playbook #19)."""
    v = pd.to_numeric(arr, errors="coerce").to_numpy(dtype=np.float64, copy=True)
    # Valid Understat coordinates lie in [0, 1]; values > 1.5 are x1000 artifacts
    over = np.isfinite(v) & (v > 1.5)
    v[over] = v[over] / 1000.0
    # Guard extreme residual corruptions
    bad = ~np.isfinite(v) | (v < 0.0) | (v > 1.0)
    v[bad] = np.nan
    return v


def _load_annual_shot_geometry() -> tuple[pd.DataFrame, dict[str, int]]:
    frames: list[pd.DataFrame] = []
    us_dir = BASE_DIR / "UNDERSTAT 2014-2023"
    n_us = 0
    if us_dir.exists():
        for csv_p in sorted(us_dir.rglob("shot_data.csv")):
            with csv_p.open("r", encoding="utf-8-sig", errors="replace") as fh:
                first_ln = fh.readline()
            delim = ";" if first_ln.count(";") > first_ln.count(",") else ","
            df = pd.read_csv(csv_p, sep=delim, usecols=lambda c: c in {"id", "X", "Y", "player", "player_id", "season", "shotType", "situation"}, low_memory=False)
            if df.empty or "X" not in df.columns:
                continue
            x = _rescale_understat_coord(df["X"])
            y = _rescale_understat_coord(df["Y"])
            part = pd.DataFrame(
                {
                    "shot_id": pd.to_numeric(df.get("id"), errors="coerce"),
                    "season_start_year": pd.to_numeric(df.get("season"), errors="coerce").astype("Int64"),
                    "player_id_raw": pd.to_numeric(df.get("player_id"), errors="coerce").astype("Int64"),
                    "player_key": df.get("player").map(_norm_name),
                    "x": x,
                    "y": y,
                    "is_header": (df.get("shotType").astype(str).str.lower() == "head").astype(np.int8),
                    "is_penalty": (df.get("situation").astype(str).str.lower() == "penalty").astype(np.int8),
                }
            )
            n_us += len(part)
            frames.append(part)

    xg_dir = BASE_DIR / "xgtables" / "data"
    n_xg = 0
    if xg_dir.exists():
        for csv_p in sorted(xg_dir.rglob("shots.csv")):
            df = pd.read_csv(csv_p, usecols=lambda c: c in {"shot_id", "x", "y", "player", "player_id", "season", "shot_type", "situation"}, low_memory=False)
            if df.empty or "x" not in df.columns:
                continue
            x = _rescale_understat_coord(df["x"])
            y = _rescale_understat_coord(df["y"])
            part = pd.DataFrame(
                {
                    "shot_id": pd.to_numeric(df.get("shot_id"), errors="coerce"),
                    "season_start_year": pd.to_numeric(df.get("season"), errors="coerce").astype("Int64"),
                    "player_id_raw": pd.to_numeric(df.get("player_id"), errors="coerce").astype("Int64"),
                    "player_key": df.get("player").map(_norm_name),
                    "x": x,
                    "y": y,
                    "is_header": (df.get("shot_type").astype(str).str.lower() == "head").astype(np.int8),
                    "is_penalty": (df.get("situation").astype(str).str.lower() == "penalty").astype(np.int8),
                }
            )
            n_xg += len(part)
            frames.append(part)

    all_shots = pd.concat(frames, ignore_index=True)
    has_sid = all_shots["shot_id"].notna()
    all_shots = pd.concat(
        [
            all_shots.loc[has_sid].drop_duplicates(subset=["shot_id"], keep="last"),
            all_shots.loc[~has_sid],
        ],
        ignore_index=True,
    )
    # Exclude penalties from spatial open-play shot geometry so penalty spot (0.885, 0.5) doesn't distort distance
    np_shots = all_shots[(all_shots["is_penalty"] == 0) & all_shots["x"].notna() & all_shots["y"].notna() & all_shots["season_start_year"].notna()].copy()

    dx_m = (1.0 - np_shots["x"].to_numpy(dtype=np.float64)) * PITCH_LEN_M
    dy_m = (np_shots["y"].to_numpy(dtype=np.float64) - 0.5) * PITCH_WID_M
    np_shots["dist_m"] = np.hypot(dx_m, dy_m)
    # Penalty box in normalized Understat coords: x >= 0.83 and 0.21 <= y <= 0.79
    np_shots["in_box"] = ((np_shots["x"] >= 0.83) & (np_shots["y"] >= 0.21) & (np_shots["y"] <= 0.79)).astype(np.int8)

    agg = (
        np_shots.groupby(["player_key", "season_start_year"], as_index=False)
        .agg(
            np_shots_spatial=("dist_m", "size"),
            avg_shot_dist_m=("dist_m", "mean"),
            avg_shot_x_norm=("x", "mean"),
            pct_shots_in_box=("in_box", "mean"),
            pct_headers=("is_header", "mean"),
        )
    )
    return agg, {"understat_shots_raw": n_us, "xgtables_shots_raw": n_xg, "dedup_non_penalty_shots": int(len(np_shots))}


def build_role_drift_annual() -> dict[str, Any]:
    ps = pd.read_parquet(PROCESSED_DIR / "player_seasons_360.parquet")
    # Collapse multi-club seasons within same year into weighted annual player profile (2014-2025)
    ps["player_key"] = ps["player"].map(_norm_name)
    ps = ps[ps["season_start_year"] >= 2014].copy()

    # Aggregate raw counts per (player_id, season_start_year)
    ann = (
        ps.groupby(["player_id", "player_key", "season_start_year"], as_index=False)
        .agg(
            player=("player", "first"),
            primary_position=("primary_position", "first"),
            league_code=("league_code", "first"),
            team_name=("team_name", "first"),
            age_at_season_peak=("age_at_season_peak", "mean"),
            minutes=("minutes", "sum"),
            shots=("shots", "sum"),
            npxg=("npxg", "sum"),
            xa=("xa", "sum"),
            key_passes=("key_passes", "sum"),
            xg_buildup=("xg_buildup", "sum"),
            xg_chain=("xg_chain", "sum"),
        )
    )
    ann = ann[ann["minutes"] >= 270].copy()  # At least 3 full 90s for stable per-90 vector
    min90 = np.maximum(ann["minutes"].to_numpy(dtype=np.float64) / 90.0, 1e-6)
    ann["np_xg_per90"] = (ann["npxg"].to_numpy(dtype=np.float64) / min90).astype("float32")
    ann["xa_per90"] = (ann["xa"].to_numpy(dtype=np.float64) / min90).astype("float32")
    ann["key_passes_per90"] = (ann["key_passes"].to_numpy(dtype=np.float64) / min90).astype("float32")
    ann["xg_buildup_per90"] = (ann["xg_buildup"].to_numpy(dtype=np.float64) / min90).astype("float32")
    ann["xg_chain_per90"] = (ann["xg_chain"].to_numpy(dtype=np.float64) / min90).astype("float32")

    shot_geom, shot_meta = _load_annual_shot_geometry()
    ann["season_start_year"] = ann["season_start_year"].astype("int32")
    shot_geom["season_start_year"] = shot_geom["season_start_year"].astype("int32")
    ann = ann.merge(shot_geom, on=["player_key", "season_start_year"], how="left")

    # Orthogonal vector decomposition (strictly separated, NEVER summing G+A!)
    eps = 1e-6
    ann["finish_share"] = np.clip(ann["np_xg_per90"] / (ann["np_xg_per90"] + ann["xa_per90"] + eps), 0.0, 1.0).astype("float32")
    ann["progression_share"] = np.clip(ann["xg_buildup_per90"] / (ann["xg_chain_per90"] + eps), 0.0, 1.0).astype("float32")

    # Compute role_drift_l2 vs player's own optical debut season (and vs t-3)
    ann = ann.sort_values(["player_id", "season_start_year"]).reset_index(drop=True)
    # 4D normalized tactical vector in [0, 1]
    v0 = ann["finish_share"].to_numpy(dtype=np.float64)
    v1 = ann["progression_share"].to_numpy(dtype=np.float64)
    v2 = ann["pct_shots_in_box"].fillna(ann["pct_shots_in_box"].median()).to_numpy(dtype=np.float64)
    v3 = np.clip(ann["avg_shot_dist_m"].fillna(ann["avg_shot_dist_m"].median()).to_numpy(dtype=np.float64) / 30.0, 0.0, 1.0)
    vec = np.column_stack([v0, v1, v2, v3])

    drift_debut = np.full(len(ann), np.nan, dtype=np.float64)
    drift_3y = np.full(len(ann), np.nan, dtype=np.float64)
    for _, grp in ann.groupby("player_id", sort=False):
        idxs = grp.index.to_numpy()
        yrs = grp["season_start_year"].to_numpy()
        base_v = vec[idxs[0]]
        yr_to_vec = {int(y): vec[i] for y, i in zip(yrs, idxs)}
        for y, i in zip(yrs, idxs):
            drift_debut[i] = float(np.linalg.norm(vec[i] - base_v))
            prev_v = yr_to_vec.get(int(y) - 3)
            if prev_v is not None:
                drift_3y[i] = float(np.linalg.norm(vec[i] - prev_v))

    ann["role_drift_l2"] = drift_debut.astype("float32")
    ann["role_drift_l2_3y"] = drift_3y.astype("float32")

    keep_cols = [
        "player_id", "player", "primary_position", "league_code", "team_name",
        "season_start_year", "age_at_season_peak", "minutes", "shots", "np_shots_spatial",
        "avg_shot_dist_m", "avg_shot_x_norm", "pct_shots_in_box", "pct_headers",
        "np_xg_per90", "xa_per90", "key_passes_per90", "xg_buildup_per90", "xg_chain_per90",
        "finish_share", "progression_share", "role_drift_l2", "role_drift_l2_3y",
    ]
    out_df = ann[keep_cols].copy()
    for c in ("avg_shot_dist_m", "avg_shot_x_norm", "pct_shots_in_box", "pct_headers", "age_at_season_peak"):
        out_df[c] = out_df[c].astype("float32")
    for c in ("primary_position", "league_code"):
        out_df[c] = out_df[c].astype("category")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(OUT_PARQUET, index=False, compression="zstd", compression_level=9)

    # Verify 7 target stars + unbiased Liga vs UCL KO vs Finals empirical profile
    stars = [
        "Cristiano Ronaldo", "Lionel Messi", "Robert Lewandowski",
        "Harry Kane", "Kylian Mbappé", "Erling Haaland", "Lamine Yamal",
    ]
    star_profiles: dict[str, Any] = {}
    name_low = out_df["player"].map(_norm_name)
    for st_name in stars:
        needle = _norm_name(st_name)
        sub = out_df[name_low.str.contains(needle, regex=False)].sort_values("season_start_year")
        if sub.empty:
            star_profiles[st_name] = {"status": "AUSENTE"}
            continue
        first_r = sub.iloc[0]
        last_r = sub.iloc[-1]
        star_profiles[st_name] = {
            "seasons_count": int(len(sub)),
            "year_min": int(first_r["season_start_year"]),
            "year_max": int(last_r["season_start_year"]),
            "debut_finish_share": round(float(first_r["finish_share"]), 3),
            "latest_finish_share": round(float(last_r["finish_share"]), 3),
            "debut_prog_share": round(float(first_r["progression_share"]), 3),
            "latest_prog_share": round(float(last_r["progression_share"]), 3),
            "debut_shot_dist_m": round(float(first_r["avg_shot_dist_m"]), 2) if pd.notna(first_r["avg_shot_dist_m"]) else None,
            "latest_shot_dist_m": round(float(last_r["avg_shot_dist_m"]), 2) if pd.notna(last_r["avg_shot_dist_m"]) else None,
            "debut_in_box_pct": round(float(first_r["pct_shots_in_box"]) * 100.0, 1) if pd.notna(first_r["pct_shots_in_box"]) else None,
            "latest_in_box_pct": round(float(last_r["pct_shots_in_box"]) * 100.0, 1) if pd.notna(last_r["pct_shots_in_box"]) else None,
            "max_role_drift_l2": round(float(sub["role_drift_l2"].max()), 3),
        }

    # Unbiased empirical Liga vs UCL KO vs Finales from goat_all_goals_360 + opponent_tier_splits_360
    comp_profile: dict[str, Any] = {}
    goat_p = PROCESSED_DIR / "goat_all_goals_360.parquet"
    if goat_p.exists():
        gt = pd.read_parquet(goat_p)
        gt_low = gt["player"].map(_norm_name)
        for st_name in ("Cristiano Ronaldo", "Lionel Messi", "Robert Lewandowski"):
            gs = gt[gt_low.str.contains(_norm_name(st_name), regex=False)]
            if gs.empty:
                continue
            md_l = gs["matchday"].fillna("").astype(str).str.lower()
            comp_l = gs["competition"].fillna("").astype(str).str.lower()
            is_ucl = comp_l.str.contains("champions league", regex=False)
            is_final = md_l.str.strip() == "final"
            is_ucl_ko = is_ucl & md_l.str.contains("last 16|round of 16|quarter|semi|final", regex=True)
            is_league = comp_l.str.contains("laliga|premier league|serie a|bundesliga|ligue 1|saudi|mls|ekstraklasa", regex=True)
            comp_profile[st_name] = {
                "total_club_goals_dataset": int(len(gs)),
                "league_goals": int(is_league.sum()),
                "ucl_total_goals": int(is_ucl.sum()),
                "ucl_ko_goals": int(is_ucl_ko.sum()),
                "finals_exact_goals": int(is_final.sum()),
                "clutch_goals_share_pct": round(float(gs["is_clutch_goal"].mean() * 100.0), 1),
            }

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rows": int(len(out_df)),
        "unique_players": int(out_df["player_id"].nunique()),
        "season_min": int(out_df["season_start_year"].min()),
        "season_max": int(out_df["season_start_year"].max()),
        "pre_2014_rows": int((out_df["season_start_year"] < 2014).sum()),
        "spatial_coverage_pct": round(float(out_df["avg_shot_dist_m"].notna().mean() * 100.0), 2),
        "shot_ingestion_meta": shot_meta,
        "parquet_size_kb": round(OUT_PARQUET.stat().st_size / 1024.0, 2),
        "star_role_drift": star_profiles,
        "empirical_liga_ucl_finals": comp_profile,
    }
    OUT_AUDIT.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


if __name__ == "__main__":
    res = build_role_drift_annual()
    print(json.dumps(res, indent=2, ensure_ascii=False))
