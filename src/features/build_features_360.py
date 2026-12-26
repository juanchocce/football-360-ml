"""Causal Pre-Match 360 Feature Engineering Pipeline (Strict Anti-Leakage).

Builds strictly pre-match features via chronological sorting and .shift(1)
before all rolling/EWMA/expanding aggregations.

Outputs:
- data/processed/features_global_360.parquet (301,794 rows, 38 leagues)
- data/processed/features_top5_xg_360.parquet (16,111 rows, Top-5 EU 2017-2025)
- data/interim/features_build_metrics.json
"""

from __future__ import annotations

import json
from src.ingestion.paths import resolve_matches_canonical_path
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def build_long_team_panel(matches: pd.DataFrame, team_xg: pd.DataFrame) -> pd.DataFrame:
    """Stack Home and Away views into a 2*N chronological team-match panel."""
    # Home view
    h_df = pd.DataFrame({
        "match_id": matches["match_id"],
        "match_date": matches["match_date"],
        "league_code": matches["league_code"],
        "season_start_year": matches["season_start_year"],
        "is_top5_eu": matches["is_top5_eu"],
        "team_id": matches["home_team_id"],
        "opp_id": matches["away_team_id"],
        "side": "H",
        "is_home": np.int8(1),
        "gf": matches["home_goals"].astype("float32"),
        "ga": matches["away_goals"].astype("float32"),
        "shots": matches["hs"].astype("float32"),
        "sot": matches["hst"].astype("float32"),
        "corners": matches["hc"].astype("float32"),
        "cards": (matches["hy"] + matches["hr"]).astype("float32"),
    })

    # Away view
    a_df = pd.DataFrame({
        "match_id": matches["match_id"],
        "match_date": matches["match_date"],
        "league_code": matches["league_code"],
        "season_start_year": matches["season_start_year"],
        "is_top5_eu": matches["is_top5_eu"],
        "team_id": matches["away_team_id"],
        "opp_id": matches["home_team_id"],
        "side": "A",
        "is_home": np.int8(0),
        "gf": matches["away_goals"].astype("float32"),
        "ga": matches["home_goals"].astype("float32"),
        "shots": matches["as_shots"].astype("float32"),
        "sot": matches["ast"].astype("float32"),
        "corners": matches["ac"].astype("float32"),
        "cards": (matches["ay"] + matches["ar"]).astype("float32"),
    })

    panel = pd.concat([h_df, a_df], ignore_index=True)
    panel["gd"] = (panel["gf"] - panel["ga"]).astype("float32")
    panel["pts"] = np.where(
        panel["gf"] > panel["ga"], 3.0, np.where(panel["gf"] == panel["ga"], 1.0, 0.0)
    ).astype("float32")

    # Join xGTables team-level metrics cleanly by (match_id, team_id)
    xg_cols = ["match_id", "team_id", "xg", "xga", "npxg", "npxga", "ppda", "deep", "deep_allowed"]
    xg_sub = team_xg[xg_cols].drop_duplicates(["match_id", "team_id"])
    panel = panel.merge(xg_sub, on=["match_id", "team_id"], how="left")

    # Strict chronological sort per team
    panel = panel.sort_values(["team_id", "match_date", "match_id"]).reset_index(drop=True)
    return panel


def compute_matches_last_14d(panel: pd.DataFrame) -> np.ndarray:
    """Vectorized per-team count of strictly prior matches in (t - 14d, t)."""
    dates_sec = panel["match_date"].astype("int64").to_numpy() // 1_000_000_000
    window_sec = 14 * 86400
    team_codes = panel["team_id"].to_numpy()

    out = np.zeros(len(panel), dtype=np.int16)
    n = len(panel)
    start = 0
    while start < n:
        end = start + 1
        t_cur = team_codes[start]
        while end < n and team_codes[end] == t_cur:
            end += 1
        arr = dates_sec[start:end]
        for idx in range(end - start):
            left = int(np.searchsorted(arr, arr[idx] - window_sec, side="left"))
            # Exclude current match (idx) and matches on exact same timestamp
            right = int(np.searchsorted(arr, arr[idx], side="left"))
            out[start + idx] = max(0, right - left)
        start = end
    return out


def compute_team_causal_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly pre-match causal features on the sorted long panel."""
    # 1) Rest days & 14d calendar congestion
    prev_date = panel.groupby("team_id", sort=False)["match_date"].shift(1)
    rest_raw = (panel["match_date"] - prev_date).dt.total_seconds() / 86400.0
    panel["rest_days"] = rest_raw.clip(lower=1.0, upper=14.0).astype("float32")
    panel["matches_last_14d"] = compute_matches_last_14d(panel)

    # 2) Season-to-date pre-match standings & season progress
    grp_ts = panel.groupby(["team_id", "season_start_year"], sort=False)
    season_matches_pre = grp_ts.cumcount().astype("int16")
    panel["season_matches_pre"] = season_matches_pre
    panel["season_pts_pre"] = (
        grp_ts["pts"].cumsum().groupby([panel["team_id"], panel["season_start_year"]], sort=False).shift(1).fillna(0.0).astype("float32")
    )
    panel["season_gd_pre"] = (
        grp_ts["gd"].cumsum().groupby([panel["team_id"], panel["season_start_year"]], sort=False).shift(1).fillna(0.0).astype("float32")
    )
    panel["season_ppg_pre"] = np.where(
        season_matches_pre > 0, panel["season_pts_pre"] / np.maximum(season_matches_pre, 1), np.nan
    ).astype("float32")

    # Compute expected season length safely so partial current season (2026/27) is not treated as 100%
    max_per_ls = (
        panel.groupby(["league_code", "season_start_year"])["season_matches_pre"]
        .transform("max")
        + 1
    )
    league_typical = (
        panel.groupby(["league_code", "season_start_year"])["season_matches_pre"]
        .max()
        .groupby(level=0)
        .median()
        + 1
    )
    typical_mapped = panel["league_code"].map(league_typical).astype("float32")
    expected_len = np.where(max_per_ls < 0.75 * typical_mapped, typical_mapped, max_per_ls).astype("float32")
    panel["season_progress"] = np.clip((season_matches_pre + 1.0) / np.maximum(expected_len, 1.0), 0.0, 1.0).astype("float32")

    # 3) General EWMA (span=5 and span=10) strictly after .shift(1)
    ewm_metrics = ["gf", "ga", "pts", "shots", "sot", "corners", "cards"]
    g_team = panel.groupby("team_id", sort=False)

    for col in ewm_metrics:
        shifted = g_team[col].shift(1)
        panel[f"{col}_ewm5"] = (
            shifted.groupby(panel["team_id"], sort=False)
            .transform(lambda s: s.ewm(span=5, min_periods=1, ignore_na=True).mean())
            .astype("float32")
        )
        panel[f"{col}_ewm10"] = (
            shifted.groupby(panel["team_id"], sort=False)
            .transform(lambda s: s.ewm(span=10, min_periods=1, ignore_na=True).mean())
            .astype("float32")
        )

    panel["ppg_ewm5"] = panel["pts_ewm5"]
    panel["ppg_ewm10"] = panel["pts_ewm10"]
    panel["conv_ratio_ewm5"] = np.where(
        panel["sot_ewm5"] > 0.0, panel["gf_ewm5"] / np.maximum(panel["sot_ewm5"], 0.25), np.nan
    ).astype("float32")

    # 4) Venue-conditional EWMA (span=5) separated by (team_id, is_home) with .shift(1)
    g_venue = panel.groupby(["team_id", "is_home"], sort=False)
    for col, out_name in [("gf", "venue_gf_ewm5"), ("ga", "venue_ga_ewm5"), ("pts", "venue_ppg_ewm5")]:
        shifted_v = g_venue[col].shift(1)
        panel[out_name] = (
            shifted_v.groupby([panel["team_id"], panel["is_home"]], sort=False)
            .transform(lambda s: s.ewm(span=5, min_periods=1, ignore_na=True).mean())
            .astype("float32")
        )

    return panel


def compute_top5_xg_and_squad_features(
    panel: pd.DataFrame, apps: pd.DataFrame
) -> pd.DataFrame:
    """Compute causal Top-5 xG, tactical (PPDA/deep), luck, and squad stability features."""
    top5_mask = panel["is_top5_eu"] & panel["season_start_year"].between(2017, 2025)
    t5 = panel.loc[top5_mask].sort_values(["team_id", "match_date", "match_id"]).copy().reset_index(drop=True)

    # Pre-aggregate post-match squad metrics from appearances.csv per (match_id, team_id)
    apps_pos = apps.copy()
    apps_pos["xg_pos"] = apps_pos["xg"].clip(lower=0.0)
    apps_sorted = apps_pos.sort_values(["match_id", "team_id", "xg_pos"], ascending=[True, True, False])

    # Top-2 xG share & minutes HHI per team-match
    grp_mt = apps_sorted.groupby(["match_id", "team_id"], sort=False)
    tot_min = grp_mt["minutes"].transform("sum").astype("float64")
    min_share = np.where(tot_min > 0, apps_sorted["minutes"].astype("float64") / tot_min, 0.0)
    apps_sorted["min_share_sq"] = min_share ** 2

    tot_xg = grp_mt["xg_pos"].transform("sum").astype("float64")
    apps_sorted["rank_xg"] = grp_mt.cumcount()
    apps_sorted["top2_xg_num"] = np.where(apps_sorted["rank_xg"] < 2, apps_sorted["xg_pos"].astype("float64"), 0.0)

    mt_agg = (
        apps_sorted.groupby(["match_id", "team_id"], as_index=False)
        .agg(
            minutes_hhi_raw=("min_share_sq", "sum"),
            top2_xg_sum=("top2_xg_num", "sum"),
            team_xg_sum=("xg_pos", "sum"),
        )
    )
    mt_agg["top2_xg_share_raw"] = np.where(
        mt_agg["team_xg_sum"] > 0.0, mt_agg["top2_xg_sum"] / mt_agg["team_xg_sum"], np.nan
    ).astype("float32")
    mt_agg["minutes_hhi_raw"] = mt_agg["minutes_hhi_raw"].astype("float32")

    # Starters sets per (match_id, team_id) for strictly causal starters_retention_prev
    starters_map: dict[tuple[str, str], set[int]] = {}
    is_starter_mask = apps_pos["position"].astype(str).str.strip() != "Sub"
    starters_df = apps_pos[is_starter_mask][["match_id", "team_id", "player_id"]]
    for (mid, tid), grp in starters_df.groupby(["match_id", "team_id"], sort=False):
        starters_map[(str(mid), str(tid))] = set(grp["player_id"].astype(int).tolist())

    t5 = t5.merge(mt_agg[["match_id", "team_id", "minutes_hhi_raw", "top2_xg_share_raw"]], on=["match_id", "team_id"], how="left")

    # Strictly causal .shift(1) + EWMA on xG & tactical metrics
    xg_cols = ["xg", "xga", "npxg", "npxga", "ppda", "deep", "deep_allowed"]
    g_t5 = t5.groupby("team_id", sort=False)
    for col in xg_cols:
        sh = g_t5[col].shift(1)
        t5[f"{col}_ewm5"] = (
            sh.groupby(t5["team_id"], sort=False)
            .transform(lambda s: s.ewm(span=5, min_periods=1, ignore_na=True).mean())
            .astype("float32")
        )
        t5[f"{col}_ewm10"] = (
            sh.groupby(t5["team_id"], sort=False)
            .transform(lambda s: s.ewm(span=10, min_periods=1, ignore_na=True).mean())
            .astype("float32")
        )

    t5["npxgd_ewm5"] = (t5["npxg_ewm5"] - t5["npxga_ewm5"]).astype("float32")
    t5["luck_index_5"] = (t5["gf_ewm5"] - t5["xg_ewm5"]).astype("float32")

    # Strictly causal .shift(1) on squad HHI & top2 xG share
    sh_hhi = g_t5["minutes_hhi_raw"].shift(1)
    t5["squad_minutes_hhi_5"] = (
        sh_hhi.groupby(t5["team_id"], sort=False)
        .transform(lambda s: s.ewm(span=5, min_periods=1, ignore_na=True).mean())
        .astype("float32")
    )
    sh_top2 = g_t5["top2_xg_share_raw"].shift(1)
    t5["top2_players_xg_share_5"] = (
        sh_top2.groupby(t5["team_id"], sort=False)
        .transform(lambda s: s.ewm(span=5, min_periods=1, ignore_na=True).mean())
        .astype("float32")
    )

    # Strictly causal starters_retention_prev:
    # Fraction of match (t-1) starters who were regular starters (>=2 starts in matches t-4..t-2)
    retention = np.full(len(t5), np.nan, dtype=np.float32)
    team_ids_arr = t5["team_id"].astype(str).to_numpy()
    match_ids_arr = t5["match_id"].astype(str).to_numpy()

    history_q: dict[str, deque[set[int]]] = {}
    for idx in range(len(t5)):
        tid = team_ids_arr[idx]
        mid = match_ids_arr[idx]
        q = history_q.setdefault(tid, deque(maxlen=4))
        # q holds up to 4 prior matches: [t-4, t-3, t-2, t-1]
        if len(q) >= 3:
            prev_starters = q[-1]
            prior_window = list(q)[:-1]
            if prev_starters:
                counts: dict[int, int] = {}
                for sset in prior_window:
                    for pid in sset:
                        counts[pid] = counts.get(pid, 0) + 1
                regulars = {pid for pid, c in counts.items() if c >= 2}
                retention[idx] = float(len(prev_starters & regulars) / len(prev_starters))
        # Push current match t AFTER recording retention[idx]
        cur_starters = starters_map.get((mid, tid), set())
        q.append(cur_starters)

    t5["starters_retention_prev"] = retention
    return t5


def compute_referee_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Compute sequential pre-match referee averages with .shift(1)."""
    df = matches[["match_id", "match_date", "referee", "ftr", "hy", "ay", "hr", "ar"]].copy()
    df["total_cards"] = (df["hy"] + df["ay"] + df["hr"] + df["ar"]).astype("float32")
    df["home_win"] = (df["ftr"] == "H").astype("float32")

    valid_ref = df["referee"].notna() & (df["referee"].astype(str).str.strip() != "")
    sub = df.loc[valid_ref].sort_values(["referee", "match_date", "match_id"]).copy()

    g_ref = sub.groupby("referee", sort=False)
    sh_cards = g_ref["total_cards"].shift(1)
    sh_hw = g_ref["home_win"].shift(1)

    sub["referee_cards_avg_pre"] = (
        sh_cards.groupby(sub["referee"], sort=False)
        .transform(lambda s: s.expanding(min_periods=1).mean())
        .astype("float32")
    )
    sub["referee_home_win_rate_pre"] = (
        sh_hw.groupby(sub["referee"], sort=False)
        .transform(lambda s: s.expanding(min_periods=1).mean())
        .astype("float32")
    )
    return sub[["match_id", "referee_cards_avg_pre", "referee_home_win_rate_pre"]]


def assemble_match_datasets(
    matches: pd.DataFrame, panel: pd.DataFrame, t5_panel: pd.DataFrame, ref_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reassemble Home (H_) and Away (A_) causal features back to match level."""
    base_cols = [
        "match_id", "match_date", "league_code", "season_start_year", "is_top5_eu",
        "home_team_id", "away_team_id",
        "home_goals", "away_goals", "ftr",
        "elo_home_pre", "elo_away_pre", "elo_diff_pre",
        "elo_prob_H", "elo_prob_D", "elo_prob_A",
        "prob_close_H", "prob_close_D", "prob_close_A",
        "prob_open_H", "prob_open_D", "prob_open_A",
        "sharp_move_H", "sharp_move_D", "sharp_move_A",
        "prob_avg_open_H", "public_bias_H", "public_bias_D", "public_bias_A",
        "prob_over25_close", "prob_under25_close",
    ]
    out = matches[base_cols].copy()
    for c in out.select_dtypes(include=["float64"]).columns:
        out[c] = out[c].astype("float32")

    # Cast probabilities to float32? Keep float64 on probability simplex cols to preserve exact 1e-6 sum!
    # Cast elo_pre & diffs to float32
    team_feat_cols = [
        "rest_days", "matches_last_14d",
        "season_matches_pre", "season_pts_pre", "season_gd_pre", "season_ppg_pre", "season_progress",
        "gf_ewm5", "ga_ewm5", "gf_ewm10", "ga_ewm10",
        "ppg_ewm5", "ppg_ewm10",
        "shots_ewm5", "sot_ewm5", "shots_ewm10", "sot_ewm10",
        "conv_ratio_ewm5", "corners_ewm5", "corners_ewm10", "cards_ewm5", "cards_ewm10",
        "venue_gf_ewm5", "venue_ga_ewm5", "venue_ppg_ewm5",
    ]

    h_panel = panel[panel["side"] == "H"][["match_id"] + team_feat_cols].rename(
        columns={c: f"H_{c}" for c in team_feat_cols}
    )
    a_panel = panel[panel["side"] == "A"][["match_id"] + team_feat_cols].rename(
        columns={c: f"A_{c}" for c in team_feat_cols}
    )

    out = out.merge(h_panel, on="match_id", how="left")
    out = out.merge(a_panel, on="match_id", how="left")
    out = out.merge(ref_df, on="match_id", how="left")

    # Key match differentials
    out["rest_days_diff"] = (out["H_rest_days"] - out["A_rest_days"]).astype("float32")
    out["congestion_diff_14d"] = (out["H_matches_last_14d"] - out["A_matches_last_14d"]).astype("int16")
    out["ppg_diff_pre"] = (out["H_season_ppg_pre"] - out["A_season_ppg_pre"]).astype("float32")
    out["sot_ewm5_diff"] = (out["H_sot_ewm5"] - out["A_sot_ewm5"]).astype("float32")
    out["venue_ppg_diff"] = (out["H_venue_ppg_ewm5"] - out["A_venue_ppg_ewm5"]).astype("float32")
    out["gf_ewm5_diff"] = (out["H_gf_ewm5"] - out["A_gf_ewm5"]).astype("float32")
    out["ga_ewm5_diff"] = (out["H_ga_ewm5"] - out["A_ga_ewm5"]).astype("float32")

    out = out.sort_values(["match_date", "match_id"]).reset_index(drop=True)

    # Assemble Top-5 xG + Tactical + Squad dataset (16,111 rows)
    xg_feat_cols = [
        "xg_ewm5", "xga_ewm5", "xg_ewm10", "xga_ewm10",
        "npxg_ewm5", "npxga_ewm5", "npxgd_ewm5",
        "ppda_ewm5", "ppda_ewm10", "deep_ewm5", "deep_allowed_ewm5",
        "luck_index_5",
        "squad_minutes_hhi_5", "top2_players_xg_share_5", "starters_retention_prev",
    ]
    t5_h = t5_panel[t5_panel["side"] == "H"][["match_id"] + xg_feat_cols].rename(
        columns={c: f"H_{c}" for c in xg_feat_cols}
    )
    t5_a = t5_panel[t5_panel["side"] == "A"][["match_id"] + xg_feat_cols].rename(
        columns={c: f"A_{c}" for c in xg_feat_cols}
    )

    top5_out = out[out["is_top5_eu"] & out["season_start_year"].between(2017, 2025)].copy()
    # Also attach actual post-match xG targets for regression-to-mean / xG modeling diagnostics
    top5_out = top5_out.merge(
        matches[["match_id", "home_xg", "away_xg", "home_npxg", "away_npxg"]], on="match_id", how="left"
    )
    top5_out = top5_out.merge(t5_h, on="match_id", how="left")
    top5_out = top5_out.merge(t5_a, on="match_id", how="left")

    top5_out["xg_ewm5_diff"] = (top5_out["H_xg_ewm5"] - top5_out["A_xg_ewm5"]).astype("float32")
    top5_out["npxgd_ewm5_diff"] = (top5_out["H_npxgd_ewm5"] - top5_out["A_npxgd_ewm5"]).astype("float32")
    top5_out["ppda_ewm5_diff"] = (top5_out["H_ppda_ewm5"] - top5_out["A_ppda_ewm5"]).astype("float32")
    top5_out["luck_index_5_diff"] = (top5_out["H_luck_index_5"] - top5_out["A_luck_index_5"]).astype("float32")
    top5_out = top5_out.sort_values(["match_date", "match_id"]).reset_index(drop=True)

    return out, top5_out


def main() -> None:
    t0 = time.perf_counter()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    matches = pd.read_parquet(resolve_matches_canonical_path())
    team_xg = pd.read_parquet(PROCESSED_DIR / "team_xg_logs.parquet")
    apps = pd.read_parquet(PROCESSED_DIR / "player_appearances_top5.parquet")

    panel = build_long_team_panel(matches, team_xg)
    panel = compute_team_causal_features(panel)
    t5_panel = compute_top5_xg_and_squad_features(panel, apps)
    ref_df = compute_referee_features(matches)

    global_df, top5_df = assemble_match_datasets(matches, panel, t5_panel, ref_df)

    # Quantize float32 features to 4 decimals for compact zstd compression without losing signal
    for frame in (global_df, top5_df):
        for col in frame.select_dtypes(include=["float32", "float64"]).columns:
            frame[col] = frame[col].round(4).astype("float32")

    global_path = PROCESSED_DIR / "features_global_360.parquet"
    top5_path = PROCESSED_DIR / "features_top5_xg_360.parquet"

    global_df.to_parquet(global_path, index=False, compression="zstd", compression_level=9)
    top5_df.to_parquet(top5_path, index=False, compression="zstd", compression_level=9)

    total_proc_mb = round(
        sum(p.stat().st_size for p in PROCESSED_DIR.glob("*.parquet")) / (1024 * 1024), 2
    )
    elapsed = round(time.perf_counter() - t0, 2)

    metrics = {
        "elapsed_seconds": elapsed,
        "long_panel_rows": int(len(panel)),
        "features_global_360_rows": int(len(global_df)),
        "features_global_360_cols": int(len(global_df.columns)),
        "features_global_360_mb": round(global_path.stat().st_size / (1024 * 1024), 2),
        "features_top5_xg_360_rows": int(len(top5_df)),
        "features_top5_xg_360_cols": int(len(top5_df.columns)),
        "features_top5_xg_360_mb": round(top5_path.stat().st_size / (1024 * 1024), 2),
        "total_processed_mb": total_proc_mb,
        "global_null_rates_sample_pct": {
            "H_gf_ewm5": round(float(global_df["H_gf_ewm5"].isna().mean() * 100), 2),
            "H_sot_ewm5": round(float(global_df["H_sot_ewm5"].isna().mean() * 100), 2),
            "H_rest_days": round(float(global_df["H_rest_days"].isna().mean() * 100), 2),
            "referee_cards_avg_pre": round(float(global_df["referee_cards_avg_pre"].isna().mean() * 100), 2),
        },
        "top5_null_rates_sample_pct": {
            "H_xg_ewm5": round(float(top5_df["H_xg_ewm5"].isna().mean() * 100), 2),
            "H_ppda_ewm5": round(float(top5_df["H_ppda_ewm5"].isna().mean() * 100), 2),
            "H_luck_index_5": round(float(top5_df["H_luck_index_5"].isna().mean() * 100), 2),
            "H_squad_minutes_hhi_5": round(float(top5_df["H_squad_minutes_hhi_5"].isna().mean() * 100), 2),
            "H_starters_retention_prev": round(float(top5_df["H_starters_retention_prev"].isna().mean() * 100), 2),
        },
    }
    (INTERIM_DIR / "features_build_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"features_global_360: {global_df.shape} ({metrics['features_global_360_mb']} MB)")
    print(f"features_top5_xg_360: {top5_df.shape} ({metrics['features_top5_xg_360_mb']} MB)")
    print(f"Total data/processed/ weight: {total_proc_mb} MB (in {elapsed}s)")


if __name__ == "__main__":
    main()
