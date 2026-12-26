"""Phase 28 Step 1: Club Star Dependency vs Collective Team (Gini/HHI) & Player Teammate Synergy.

Generates:
  - data/processed/club_star_dependency_360.parquet (2011-2026 club-seasons, Gini/HHI/Top1-2 shares)
  - data/processed/player_teammate_synergy_360.parquet (2012-2025 Top-5 on-pitch partners, support profile & ecosystem adaptability)
  - data/interim/phase28_step1_synergy_audit.json

Strictly read-only on base_informativa/, zero hardcoded OS paths, float32 + category + ZSTD-9.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analytics.optimize_parquet_budget import save_optimized_parquet
from src.ingestion.build_lakehouse_v3 import norm_nfkd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "base_informativa"
TM_DIR = BASE_DIR / "Football Data from Transfermarkt"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"


def _gini(vals: np.ndarray) -> float:
    x = np.asarray(vals, dtype="float64")
    x = x[x >= 0.0]
    if len(x) == 0 or x.sum() <= 0.0:
        return 0.0
    x = np.sort(x)
    n = len(x)
    idx = np.arange(1, n + 1, dtype="float64")
    return float((2.0 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1.0) / n)


def _hhi(vals: np.ndarray) -> float:
    x = np.asarray(vals, dtype="float64")
    x = x[x >= 0.0]
    s = x.sum()
    if s <= 0.0:
        return 0.0
    shares = x / s
    return float(np.sum(shares * shares))


def classify_star_dependency(top1_g_share: float, top1_ga_share: float, top2_ga_share: float, gini_ga: float) -> str:
    """Classify club-season offensive concentration into 4 intuitive Spanish archetypes."""
    if top1_ga_share >= 35.0 or top1_g_share >= 42.0:
        return "Dependencia Extrema de Estrella"
    if top2_ga_share >= 40.0 or top1_ga_share >= 25.0 or gini_ga >= 0.70:
        return "Bicefalia / Tridente"
    if top1_ga_share >= 16.0 or gini_ga >= 0.56:
        return "Bloque Equilibrado"
    return "Equipo 100% Colectivo"


def build_club_star_dependency() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build club_star_dependency_360.parquet (2011-2025/26) with Gini, HHI & Top1/Top2 shares."""
    ps = pd.read_parquet(
        PROCESSED_DIR / "player_seasons_360.parquet",
        columns=["player_id", "player", "team_id", "team_name", "league_code", "season_start_year", "season_label", "minutes", "goals", "assists", "xg"],
    )
    pu = pd.read_parquet(
        PROCESSED_DIR / "player_seasons_universal_360.parquet",
        columns=["player_id", "player", "club", "league_code", "season_start_year", "season_label", "minutes", "goals", "assists"],
    )
    cs = pd.read_parquet(
        PROCESSED_DIR / "club_seasons_360.parquet",
        columns=["team_id", "team_name", "league_code", "season_start_year", "cluster_label", "ppg", "elo_season_peak"],
    )
    cs_name_to_tid = (
        cs.assign(_ck=cs["team_name"].map(norm_nfkd))
        .drop_duplicates(subset=["league_code", "_ck"])
        .set_index(["league_code", "_ck"])["team_id"]
        .to_dict()
    )
    cs_meta = cs.drop_duplicates(subset=["team_id", "season_start_year"]).set_index(["team_id", "season_start_year"])

    rows: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int]] = set()

    # 1. Primary optical source (2014-2025 Top-5 EU from player_seasons_360)
    for (tid, ssn), grp in ps.groupby(["team_id", "season_start_year"], sort=False):
        if len(grp) < 10:
            continue
        tot_g = float(grp["goals"].sum())
        tot_a = float(grp["assists"].sum())
        tot_ga = tot_g + tot_a
        if tot_g < 15.0 or tot_ga <= 0.0:
            continue
        tot_xg = float(grp["xg"].sum())
        sg = grp.assign(_ga=grp["goals"].astype("float64") + grp["assists"].astype("float64")).sort_values(
            ["_ga", "goals", "minutes"], ascending=[False, False, False]
        )
        top1 = sg.iloc[0]
        top2 = sg.iloc[1] if len(sg) > 1 else top1

        t1_g_sh = float(grp["goals"].max() / tot_g * 100.0)
        t1_ga_sh = float(top1["_ga"] / tot_ga * 100.0)
        t2_ga_sh = float(sg.head(2)["_ga"].sum() / tot_ga * 100.0)
        t1_xg_sh = float(grp["xg"].max() / tot_xg * 100.0) if tot_xg > 1.0 else np.nan
        g_val = _gini(sg["_ga"].to_numpy())
        h_val = _hhi(sg["_ga"].to_numpy())

        label = classify_star_dependency(t1_g_sh, t1_ga_sh, t2_ga_sh, g_val)
        c_row = cs_meta.loc[(tid, int(ssn))] if (tid, int(ssn)) in cs_meta.index else None

        rows.append({
            "team_id": str(tid),
            "team_name": str(grp["team_name"].iloc[0]),
            "league_code": str(grp["league_code"].iloc[0]),
            "season_start_year": int(ssn),
            "season_label": str(grp["season_label"].iloc[0]),
            "data_source": "optical_360",
            "n_players": int(len(grp)),
            "total_goals": int(tot_g),
            "total_assists": int(tot_a),
            "total_ga": int(tot_ga),
            "total_xg": round(tot_xg, 2),
            "top1_player": str(top1["player"]),
            "top1_ga": int(top1["_ga"]),
            "top2_player": str(top2["player"]),
            "top1_goals_share": round(t1_g_sh, 2),
            "top1_ga_share": round(t1_ga_sh, 2),
            "top2_ga_share": round(t2_ga_sh, 2),
            "top1_xg_share": round(t1_xg_sh, 2) if pd.notna(t1_xg_sh) else np.nan,
            "gini_ga": round(g_val, 3),
            "hhi_ga": round(h_val, 3),
            "dependency_label": label,
            "club_style_label": str(c_row["cluster_label"]) if c_row is not None and pd.notna(c_row["cluster_label"]) else "Sin xG Top-5",
            "ppg": round(float(c_row["ppg"]), 2) if c_row is not None and pd.notna(c_row["ppg"]) else np.nan,
        })
        seen_keys.add((str(tid), int(ssn)))
        seen_keys.add((norm_nfkd(str(grp["team_name"].iloc[0])), int(ssn)))

    # 2. Secondary universal source (2011-2025 non-Top-5 & pre-2014 clubs, strictly NaN xG pre-2014)
    pu_sub = pu[pu["season_start_year"] >= 2011].copy()
    for (clb, lg, ssn), grp in pu_sub.groupby(["club", "league_code", "season_start_year"], sort=False, observed=True):
        if len(grp) < 10:
            continue
        ck = norm_nfkd(str(clb))
        tid = cs_name_to_tid.get((str(lg), ck), f"{lg}_{ck[:24]}")
        if (str(tid), int(ssn)) in seen_keys or (ck, int(ssn)) in seen_keys:
            continue
        tot_g = float(grp["goals"].sum())
        tot_a = float(grp["assists"].sum())
        tot_ga = tot_g + tot_a
        if tot_g < 15.0 or tot_ga <= 0.0:
            continue
        sg = grp.assign(_ga=grp["goals"].astype("float64") + grp["assists"].astype("float64")).sort_values(
            ["_ga", "goals", "minutes"], ascending=[False, False, False]
        )
        top1 = sg.iloc[0]
        top2 = sg.iloc[1] if len(sg) > 1 else top1

        t1_g_sh = float(grp["goals"].max() / tot_g * 100.0)
        t1_ga_sh = float(top1["_ga"] / tot_ga * 100.0)
        t2_ga_sh = float(sg.head(2)["_ga"].sum() / tot_ga * 100.0)
        g_val = _gini(sg["_ga"].to_numpy())
        h_val = _hhi(sg["_ga"].to_numpy())
        label = classify_star_dependency(t1_g_sh, t1_ga_sh, t2_ga_sh, g_val)
        c_row = cs_meta.loc[(str(tid), int(ssn))] if (str(tid), int(ssn)) in cs_meta.index else None

        rows.append({
            "team_id": str(tid),
            "team_name": str(clb),
            "league_code": str(lg),
            "season_start_year": int(ssn),
            "season_label": str(grp["season_label"].iloc[0]),
            "data_source": "universal_facts",
            "n_players": int(len(grp)),
            "total_goals": int(tot_g),
            "total_assists": int(tot_a),
            "total_ga": int(tot_ga),
            "total_xg": np.nan,
            "top1_player": str(top1["player"]),
            "top1_ga": int(top1["_ga"]),
            "top2_player": str(top2["player"]),
            "top1_goals_share": round(t1_g_sh, 2),
            "top1_ga_share": round(t1_ga_sh, 2),
            "top2_ga_share": round(t2_ga_sh, 2),
            "top1_xg_share": np.nan,
            "gini_ga": round(g_val, 3),
            "hhi_ga": round(h_val, 3),
            "dependency_label": label,
            "club_style_label": str(c_row["cluster_label"]) if c_row is not None and pd.notna(c_row["cluster_label"]) else "Histórico / Sin xG",
            "ppg": round(float(c_row["ppg"]), 2) if c_row is not None and pd.notna(c_row["ppg"]) else np.nan,
        })
        seen_keys.add((str(tid), int(ssn)))
        seen_keys.add((ck, int(ssn)))

    df = pd.DataFrame(rows).sort_values(["season_start_year", "league_code", "team_name"], ascending=[False, True, True]).reset_index(drop=True)
    out_path = PROCESSED_DIR / "club_star_dependency_360.parquet"
    size_mb, _ = save_optimized_parquet(df, out_path)

    # Verify canonical contrast cases
    def _find_case(kw: str, ssn: int) -> dict[str, Any]:
        m = df[df["team_name"].astype(str).str.contains(kw, case=False, na=False) & (df["season_start_year"] == ssn)]
        if m.empty:
            return {"found": False}
        r = m.iloc[0]
        return {
            "found": True,
            "team_name": str(r["team_name"]),
            "season": str(r["season_label"]),
            "top1_player": str(r["top1_player"]),
            "top1_goals_share": float(r["top1_goals_share"]),
            "top1_ga_share": float(r["top1_ga_share"]),
            "top2_ga_share": float(r["top2_ga_share"]),
            "gini_ga": float(r["gini_ga"]),
            "hhi_ga": float(r["hhi_ga"]),
            "dependency_label": str(r["dependency_label"]),
        }

    stats = {
        "artifact": "club_star_dependency_360.parquet",
        "rows": int(len(df)),
        "unique_clubs": int(df["team_id"].nunique()),
        "season_min": int(df["season_start_year"].min()),
        "season_max": int(df["season_start_year"].max()),
        "size_mb": size_mb,
        "label_distribution": df["dependency_label"].value_counts().to_dict(),
        "contrast_cases": {
            "Barcelona_2011_12": _find_case("Barcelona", 2011),
            "Barcelona_2014_15": _find_case("Barcelona", 2014),
            "Real_Madrid_2016_17": _find_case("Real Madrid", 2016),
            "PSG_2021_22": _find_case("Paris Saint Germain", 2021),
            "Man_City_2022_23": _find_case("Manchester City", 2022),
            "PSG_2024_25": _find_case("Paris Saint Germain", 2024),
            "PSG_2025_26": _find_case("Paris Saint Germain", 2025),
        },
    }
    return df, stats


def _extract_top5_partners_from_panel(
    panel: pd.DataFrame,
    match_col: str,
    team_col: str,
    player_col: str,
    min_col: str,
) -> pd.DataFrame:
    """Compute exact shared on-pitch minutes per (player, partner, season) via per-season vectorized self-join."""
    chunks: list[pd.DataFrame] = []
    for ssn, grp in panel.groupby("season_start_year", sort=True):
        g = grp[[match_col, team_col, player_col, min_col]].copy()
        g = g[g[min_col] > 0]
        # Pairwise join inside each (match, team)
        pairs = g.merge(g, on=[match_col, team_col], suffixes=("_a", "_b"))
        pairs = pairs[pairs[f"{player_col}_a"] != pairs[f"{player_col}_b"]]
        if pairs.empty:
            continue
        pairs["shared_min"] = np.minimum(pairs[f"{min_col}_a"].to_numpy(), pairs[f"{min_col}_b"].to_numpy())
        agg = (
            pairs.groupby([f"{player_col}_a", f"{player_col}_b"], as_index=False)
            .agg(shared_min=("shared_min", "sum"), shared_matches=(match_col, "nunique"))
        )
        agg["season_start_year"] = int(ssn)
        chunks.append(agg.rename(columns={f"{player_col}_a": "player_id", f"{player_col}_b": "partner_id"}))
    if not chunks:
        return pd.DataFrame(columns=["player_id", "partner_id", "season_start_year", "shared_min", "shared_matches"])
    return pd.concat(chunks, ignore_index=True)


def build_player_teammate_synergy() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build player_teammate_synergy_360.parquet: Top-5 partners, ecosystem support profile & adaptability."""
    dim = pd.read_parquet(
        PROCESSED_DIR / "dim_players.parquet",
        columns=["player_id", "understat_player_id", "tm_player_id", "player_name", "primary_position"],
    )
    us_to_canon = dim.dropna(subset=["understat_player_id"]).drop_duplicates("understat_player_id").set_index("understat_player_id")["player_id"].to_dict()
    tm_to_canon = dim.dropna(subset=["tm_player_id"]).drop_duplicates("tm_player_id").set_index("tm_player_id")["player_id"].to_dict()
    canon_to_name = dim.drop_duplicates("player_id").set_index("player_id")["player_name"].to_dict()
    canon_to_pos = dim.drop_duplicates("player_id").set_index("player_id")["primary_position"].to_dict()

    ps = pd.read_parquet(
        PROCESSED_DIR / "player_seasons_360.parquet",
        columns=[
            "player_id", "player", "season_start_year", "season_label", "team_id", "team_name", "league_code",
            "primary_position", "minutes", "is_zscore_qualified", "opta_adjusted_zscore",
            "npg_90", "xa_90", "xg_buildup_90",
        ],
    )
    ps["canon_player_id"] = ps["player_id"].map(us_to_canon)
    cs = pd.read_parquet(
        PROCESSED_DIR / "club_seasons_360.parquet",
        columns=["team_id", "season_start_year", "ppda_avg", "cluster_label"],
    ).drop_duplicates(subset=["team_id", "season_start_year"])

    # 1. Understat Top-5 EU exact match-level partners (2017-2025, 478k rows)
    pa = pd.read_parquet(
        PROCESSED_DIR / "player_appearances_top5.parquet",
        columns=["match_id", "team_id", "player_id", "season_start_year", "minutes"],
    )
    pa["canon_player_id"] = pa["player_id"].map(us_to_canon)
    pa = pa.dropna(subset=["canon_player_id"]).copy()
    pairs_us = _extract_top5_partners_from_panel(pa, "match_id", "team_id", "canon_player_id", "minutes")
    pairs_us["source"] = "understat_top5"

    # 2. Transfermarkt appearances for 2012-2016 Top-5 EU (fills pre-2017 seamlessly!)
    tm_games = pd.read_csv(
        TM_DIR / "games.csv",
        usecols=["game_id", "competition_id", "season"],
        encoding="utf-8-sig",
        low_memory=False,
    )
    tm_games = tm_games[
        tm_games["competition_id"].isin({"GB1", "ES1", "L1", "IT1", "FR1", "CL"})
        & tm_games["season"].between(2012, 2016)
    ].copy()
    tm_apps = pd.read_csv(
        TM_DIR / "appearances.csv",
        usecols=["game_id", "player_club_id", "player_id", "minutes_played"],
        encoding="utf-8-sig",
        low_memory=False,
    )
    tm_apps = tm_apps.merge(tm_games[["game_id", "season"]], on="game_id", how="inner")
    tm_apps["canon_player_id"] = pd.to_numeric(tm_apps["player_id"], errors="coerce").astype("Int32").map(tm_to_canon)
    tm_apps = tm_apps.dropna(subset=["canon_player_id"]).copy()
    tm_apps["season_start_year"] = tm_apps["season"].astype("int16")
    tm_apps["minutes_played"] = pd.to_numeric(tm_apps["minutes_played"], errors="coerce").fillna(0).astype("int16")
    pairs_tm = _extract_top5_partners_from_panel(tm_apps, "game_id", "player_club_id", "canon_player_id", "minutes_played")
    pairs_tm["source"] = "transfermarkt_2012_2016"

    all_pairs = pd.concat([pairs_us, pairs_tm], ignore_index=True)
    # Deduplicate keeping highest shared_min if any overlap
    all_pairs = (
        all_pairs.sort_values("shared_min", ascending=False)
        .drop_duplicates(subset=["player_id", "partner_id", "season_start_year"], keep="first")
    )

    # Partner tactical stats lookup from player_seasons_360 (2014-2025)
    p_stats = (
        ps.dropna(subset=["canon_player_id"])
        .sort_values("minutes", ascending=False)
        .drop_duplicates(subset=["canon_player_id", "season_start_year"], keep="first")[
            ["canon_player_id", "season_start_year", "npg_90", "xa_90", "xg_buildup_90"]
        ]
        .rename(columns={"canon_player_id": "partner_id"})
    )
    all_pairs = all_pairs.merge(p_stats, on=["partner_id", "season_start_year"], how="left")

    # Compute weighted teammate support profile per (player_id, season_start_year)
    all_pairs["_w_xa"] = all_pairs["xa_90"].fillna(0.0) * all_pairs["shared_min"]
    all_pairs["_w_xgb"] = all_pairs["xg_buildup_90"].fillna(0.0) * all_pairs["shared_min"]
    all_pairs["_w_npg"] = all_pairs["npg_90"].fillna(0.0) * all_pairs["shared_min"]
    all_pairs["_w_valid"] = np.where(all_pairs["xa_90"].notna(), all_pairs["shared_min"], 0.0)

    eco_agg = (
        all_pairs.groupby(["player_id", "season_start_year"], as_index=False)
        .agg(
            total_partners_count=("partner_id", "nunique"),
            _sum_xa=("_w_xa", "sum"),
            _sum_xgb=("_w_xgb", "sum"),
            _sum_npg=("_w_npg", "sum"),
            _sum_w=("_w_valid", "sum"),
            source=("source", "first"),
        )
    )
    eco_agg["teammate_avg_xa_90"] = np.where(eco_agg["_sum_w"] > 0, eco_agg["_sum_xa"] / eco_agg["_sum_w"], np.nan)
    eco_agg["teammate_avg_xg_buildup_90"] = np.where(eco_agg["_sum_w"] > 0, eco_agg["_sum_xgb"] / eco_agg["_sum_w"], np.nan)
    eco_agg["teammate_avg_npg_90"] = np.where(eco_agg["_sum_w"] > 0, eco_agg["_sum_npg"] / eco_agg["_sum_w"], np.nan)
    eco_agg = eco_agg.drop(columns=["_sum_xa", "_sum_xgb", "_sum_npg", "_sum_w"])

    # Extract Top-5 partners string + Top-1 partner per (player_id, season_start_year)
    all_pairs["partner_name"] = all_pairs["partner_id"].map(canon_to_name).fillna(all_pairs["partner_id"])
    top5_df = (
        all_pairs.sort_values(["player_id", "season_start_year", "shared_min"], ascending=[True, True, False])
        .groupby(["player_id", "season_start_year"], sort=False)
        .head(5)
    )
    top5_df["_fmt"] = top5_df["partner_name"].astype(str) + " (" + top5_df["shared_min"].astype(int).astype(str) + "m)"
    top5_str = (
        top5_df.groupby(["player_id", "season_start_year"], as_index=False)
        .agg(
            top5_partners=("_fmt", lambda s: " | ".join(s.tolist())),
            top1_partner_name=("partner_name", "first"),
            top1_partner_shared_min=("shared_min", "first"),
        )
    )

    syn = eco_agg.merge(top5_str, on=["player_id", "season_start_year"], how="left")

    # Attach club context & player performance from player_seasons_360 + club_seasons_360
    ps_main = (
        ps.dropna(subset=["canon_player_id"])
        .sort_values("minutes", ascending=False)
        .drop_duplicates(subset=["canon_player_id", "season_start_year"], keep="first")
        .merge(cs, on=["team_id", "season_start_year"], how="left")
    )
    syn = syn.merge(
        ps_main[
            [
                "canon_player_id", "season_start_year", "team_id", "team_name", "league_code",
                "minutes", "opta_adjusted_zscore", "ppda_avg", "cluster_label",
            ]
        ].rename(columns={"canon_player_id": "player_id", "cluster_label": "club_style_label", "ppda_avg": "club_ppda_avg"}),
        on=["player_id", "season_start_year"],
        how="left",
    )

    # 3. Ecosystem Adaptability Index across club/style switches (computed strictly on qualified seasons)
    qual_ps = ps_main[ps_main["is_zscore_qualified"].astype(bool) & ps_main["opta_adjusted_zscore"].notna()].sort_values(
        ["canon_player_id", "season_start_year"]
    )
    adapt_rows: list[dict[str, Any]] = []
    for pid, grp in qual_ps.groupby("canon_player_id", sort=False):
        n_clubs = int(grp["team_id"].nunique())
        n_styles = int(grp["cluster_label"].dropna().nunique())
        if n_clubs < 2:
            adapt_rows.append({
                "player_id": pid,
                "clubs_tested_count": n_clubs,
                "styles_tested_count": n_styles,
                "style_transfer_z_delta": np.nan,
                "ecosystem_adaptability_index": np.nan,
            })
            continue
        # Measure Z delta on every club change
        prev_tid = grp["team_id"].shift(1)
        prev_z = grp["opta_adjusted_zscore"].shift(1)
        changed = (grp["team_id"] != prev_tid) & prev_tid.notna()
        deltas = (grp.loc[changed, "opta_adjusted_zscore"] - prev_z.loc[changed]).dropna()
        mean_delta = float(deltas.mean()) if len(deltas) > 0 else 0.0
        club_means = grp.groupby("team_id")["opta_adjusted_zscore"].mean()
        std_across_clubs = float(club_means.std(ddof=0)) if len(club_means) >= 2 else 0.0
        # 50 = neutral retention; higher when player improves/sustains level across different clubs/styles
        adapt_idx = float(np.clip(55.0 + 22.0 * mean_delta - 18.0 * std_across_clubs + 4.0 * min(n_styles, 4), 0.0, 100.0))
        adapt_rows.append({
            "player_id": pid,
            "clubs_tested_count": n_clubs,
            "styles_tested_count": n_styles,
            "style_transfer_z_delta": round(mean_delta, 3),
            "ecosystem_adaptability_index": round(adapt_idx, 1),
        })
    adapt_df = pd.DataFrame(adapt_rows)
    syn = syn.merge(adapt_df, on="player_id", how="left")

    # Metadata & filter to meaningful seasons (>= 270 min or >= 5 partners) to stay compact
    syn["player"] = syn["player_id"].map(canon_to_name).fillna(syn["player_id"])
    syn["primary_position"] = syn["player_id"].map(canon_to_pos).fillna("MF")
    syn["season_label"] = (
        syn["season_start_year"].astype("int64").astype(str)
        + "/"
        + (syn["season_start_year"].astype("int64") + 1).astype(str)
    )
    syn = syn[(syn["top1_partner_shared_min"].fillna(0) >= 270) | (syn["minutes"].fillna(0) >= 450)].copy()

    # Compact types
    for c in ("teammate_avg_xa_90", "teammate_avg_xg_buildup_90", "teammate_avg_npg_90", "club_ppda_avg", "opta_adjusted_zscore", "style_transfer_z_delta", "ecosystem_adaptability_index"):
        if c in syn.columns:
            syn[c] = pd.to_numeric(syn[c], errors="coerce").round(3).astype("float32")
    for c in ("total_partners_count", "top1_partner_shared_min", "clubs_tested_count", "styles_tested_count"):
        if c in syn.columns:
            syn[c] = pd.to_numeric(syn[c], errors="coerce").fillna(0).clip(0, 32000).astype("int16")

    syn = syn.sort_values(["season_start_year", "top1_partner_shared_min"], ascending=[False, False]).reset_index(drop=True)
    out_path = PROCESSED_DIR / "player_teammate_synergy_360.parquet"
    size_mb, _ = save_optimized_parquet(syn, out_path, quantize_floats=False)

    stats = {
        "artifact": "player_teammate_synergy_360.parquet",
        "rows": int(len(syn)),
        "unique_players": int(syn["player_id"].nunique()),
        "season_min": int(syn["season_start_year"].min()),
        "season_max": int(syn["season_start_year"].max()),
        "rows_with_adaptability_index": int(syn["ecosystem_adaptability_index"].notna().sum()),
        "size_mb": size_mb,
    }
    return syn, stats


def main() -> None:
    t0 = time.perf_counter()
    _, dep_stats = build_club_star_dependency()
    _, syn_stats = build_player_teammate_synergy()
    summary = {
        "phase": 28,
        "step": "star_dependency_and_teammate_synergy",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "club_star_dependency": dep_stats,
        "player_teammate_synergy": syn_stats,
    }
    (INTERIM_DIR / "phase28_step1_synergy_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Phase 28 Step 1] Complete in {summary['elapsed_sec']}s")
    print(f"  club_star_dependency_360: {dep_stats['rows']:,} rows ({dep_stats['size_mb']:.3f} MB) | labels={dep_stats['label_distribution']}")
    for k, v in dep_stats["contrast_cases"].items():
        print(f"    {k:22s}: {v}")
    print(f"  player_teammate_synergy_360: {syn_stats['rows']:,} rows ({syn_stats['size_mb']:.3f} MB) | adapt_rows={syn_stats['rows_with_adaptability_index']:,}")


if __name__ == "__main__":
    main()
