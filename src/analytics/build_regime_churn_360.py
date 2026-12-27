"""Bloque C2: Squad Rotation (`XI Churn`), Transfers & Mid-Season Manager Changes (2005-2025).

Reads STRICTLY READ-ONLY from `base_informativa/Football Data from Transfermarkt/`:
  - `appearances.csv`, `games.csv`, `clubs.csv`, `transfers.csv`

Anti-Leakage Guarantees:
  - All lagged predictive features (`prev_xi_churn`, `prev_retained_minutes_pct`,
    `prev_season_coach_changes`, `manager_tenure_games_pre`) use strictly prior seasons
    or matches via `.shift(1)` after sorting by `["club_id", "season_start_year"]`.
  - Mutating season `t+1` NEVER alters any feature of season `t`.

Outputs:
  - `data/processed/club_regime_churn_360.parquet` (< 1 MB)
  - `data/interim/phase34_churn_audit.json`
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from scipy import stats


BASE_TM_DIR = PROJECT_ROOT / "base_informativa" / "Football Data from Transfermarkt"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
OUT_PARQUET = PROCESSED_DIR / "club_regime_churn_360.parquet"
OUT_AUDIT = INTERIM_DIR / "phase34_churn_audit.json"


def _parse_transfer_season_year(val: Any) -> int | None:
    s = str(val or "").strip()
    m = re.match(r"^(\d{2})/(\d{2})$", s)
    if not m:
        return None
    yy = int(m.group(1))
    return 1900 + yy if yy >= 80 else 2000 + yy


def compute_club_churn_from_frames(
    appearances_df: pd.DataFrame,
    games_df: pd.DataFrame,
    transfers_df: pd.DataFrame | None = None,
    clubs_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Pure, testable builder for club-season XI churn, manager tenure, and causal lags."""
    # 1) Appearances -> per (club_id, season_start_year, player_id) minutes
    ap = appearances_df.copy()
    ap["dt"] = pd.to_datetime(ap["date"], errors="coerce")
    ap = ap.dropna(subset=["dt", "player_club_id", "player_id"])
    ap["season_start_year"] = np.where(ap["dt"].dt.month >= 7, ap["dt"].dt.year, ap["dt"].dt.year - 1).astype(int)
    ap["club_id"] = pd.to_numeric(ap["player_club_id"], errors="coerce").astype("Int64")
    ap["minutes_played"] = pd.to_numeric(ap["minutes_played"], errors="coerce").fillna(0.0)
    ap = ap.dropna(subset=["club_id"])

    pm = ap.groupby(["club_id", "season_start_year", "player_id"], as_index=False)["minutes_played"].sum()

    # Build roster minutes dict per (club_id, season) — strictly causal t vs t-1 only
    roster_by_cs: dict[tuple[int, int], dict[int, float]] = {}
    for (cid, ssn), grp in pm.groupby(["club_id", "season_start_year"], sort=True):
        roster_by_cs[(int(cid), int(ssn))] = dict(zip(grp["player_id"].astype(int), grp["minutes_played"].astype(float)))

    churn_rows: list[dict[str, Any]] = []
    for (cid, ssn), cur_map in sorted(roster_by_cs.items()):
        tot_cur = float(sum(cur_map.values()))
        prev_map = roster_by_cs.get((cid, ssn - 1))
        if prev_map and tot_cur > 0.0:
            prev_players = set(prev_map.keys())
            cur_players = set(cur_map.keys())
            tot_prev = float(sum(prev_map.values()))
            # Share of season t minutes played by players present in t-1
            retained_cur_share = sum(m for pid, m in cur_map.items() if pid in prev_players) / tot_cur
            # Share of season t-1 minutes whose players remained in season t
            retained_prev_share = sum(m for pid, m in prev_map.items() if pid in cur_players) / max(tot_prev, 1.0)
            new_players_min_share = 1.0 - retained_cur_share
            xi_churn = 1.0 - retained_prev_share
        else:
            retained_prev_share = float("nan")
            new_players_min_share = float("nan")
            xi_churn = float("nan")
        churn_rows.append(
            {
                "club_id": cid,
                "season_start_year": ssn,
                "squad_players_used": len(cur_map),
                "total_minutes": round(tot_cur, 1),
                "retained_minutes_pct": retained_prev_share,
                "xi_churn": xi_churn,
                "new_players_min_share": new_players_min_share,
            }
        )
    churn_df = pd.DataFrame(churn_rows)

    # 2) Games -> manager changes in season, causal manager tenure entering season, and PPG/first-10-games test
    gm = games_df.copy()
    gm["dt"] = pd.to_datetime(gm["date"], errors="coerce")
    gm = gm.dropna(subset=["dt", "home_club_id", "away_club_id"]).sort_values(["dt", "game_id"]).reset_index(drop=True)
    gm["season_start_year"] = pd.to_numeric(gm["season"], errors="coerce")
    fallback_ssn = pd.Series(np.where(gm["dt"].dt.month >= 7, gm["dt"].dt.year, gm["dt"].dt.year - 1), index=gm.index)
    gm["season_start_year"] = gm["season_start_year"].fillna(fallback_ssn).astype(int)

    h_rows = pd.DataFrame(
        {
            "game_id": gm["game_id"],
            "dt": gm["dt"],
            "season_start_year": gm["season_start_year"],
            "competition_id": gm.get("competition_id"),
            "club_id": pd.to_numeric(gm["home_club_id"], errors="coerce").astype("Int64"),
            "manager": gm["home_club_manager_name"].astype("string").str.strip(),
            "gf": pd.to_numeric(gm.get("home_club_goals"), errors="coerce"),
            "ga": pd.to_numeric(gm.get("away_club_goals"), errors="coerce"),
        }
    )
    a_rows = pd.DataFrame(
        {
            "game_id": gm["game_id"],
            "dt": gm["dt"],
            "season_start_year": gm["season_start_year"],
            "competition_id": gm.get("competition_id"),
            "club_id": pd.to_numeric(gm["away_club_id"], errors="coerce").astype("Int64"),
            "manager": gm["away_club_manager_name"].astype("string").str.strip(),
            "gf": pd.to_numeric(gm.get("away_club_goals"), errors="coerce"),
            "ga": pd.to_numeric(gm.get("home_club_goals"), errors="coerce"),
        }
    )
    team_games = pd.concat([h_rows, a_rows], ignore_index=True).dropna(subset=["club_id"])
    team_games["pts"] = np.where(team_games["gf"] > team_games["ga"], 3.0, np.where(team_games["gf"] == team_games["ga"], 1.0, 0.0))
    team_games = team_games.sort_values(["club_id", "dt", "game_id"]).reset_index(drop=True)

    # Track causal manager tenure & mid-season manager changes
    mgr_rows: list[dict[str, Any]] = []
    pre_change_ppg_list: list[float] = []
    post_change_ppg_list: list[float] = []
    first10_ppg_by_cs: dict[tuple[int, int], float] = {}

    for cid, cgrp in team_games.groupby("club_id", sort=False):
        cid_i = int(cid)
        cur_mgr: str | None = None
        cur_tenure = 0

        for ssn, sgrp in cgrp.groupby("season_start_year", sort=True):
            ssn_i = int(ssn)
            s_valid = sgrp.dropna(subset=["gf", "ga"]).reset_index(drop=True)
            if len(s_valid) >= 10:
                first10_ppg_by_cs[(cid_i, ssn_i)] = float(s_valid["pts"].iloc[:10].mean())

            # Causal tenure entering season t (strictly prior games!)
            mgr_series = sgrp["manager"].dropna()
            first_mgr = str(mgr_series.iloc[0]) if len(mgr_series) > 0 else None
            tenure_entering = cur_tenure if (first_mgr is not None and first_mgr == cur_mgr) else 0

            # Count mid-season transitions
            changes = 0
            last_in_ssn: str | None = None
            change_indices: list[int] = []
            for idx_r, row_g in enumerate(sgrp.itertuples(index=False)):
                m_val = str(row_g.manager) if pd.notna(row_g.manager) and str(row_g.manager).strip() else None
                if m_val is not None:
                    if last_in_ssn is not None and m_val != last_in_ssn:
                        changes += 1
                        change_indices.append(idx_r)
                    last_in_ssn = m_val
                    if m_val == cur_mgr:
                        cur_tenure += 1
                    else:
                        cur_mgr = m_val
                        cur_tenure = 1

            # Mid-season manager change bounce/drop test: 10 games before vs 10 games after first change
            if change_indices:
                c_idx = change_indices[0]
                if c_idx >= 6 and (len(sgrp) - c_idx) >= 6:
                    pre_slice = sgrp.iloc[max(0, c_idx - 10) : c_idx]["pts"].dropna()
                    post_slice = sgrp.iloc[c_idx : min(len(sgrp), c_idx + 10)]["pts"].dropna()
                    if len(pre_slice) >= 5 and len(post_slice) >= 5:
                        pre_change_ppg_list.append(float(pre_slice.mean()))
                        post_change_ppg_list.append(float(post_slice.mean()))

            mgr_rows.append(
                {
                    "club_id": cid_i,
                    "season_start_year": ssn_i,
                    "games_in_season": int(len(sgrp)),
                    "season_ppg": float(s_valid["pts"].mean()) if len(s_valid) > 0 else float("nan"),
                    "first10_ppg": first10_ppg_by_cs.get((cid_i, ssn_i), float("nan")),
                    "coach_changes_in_season": int(changes),
                    "had_midseason_coach_change": int(changes >= 1),
                    "manager_tenure_games": int(tenure_entering),
                    "primary_manager": str(mgr_series.mode().iloc[0]) if len(mgr_series) > 0 else None,
                }
            )

    mgr_df = pd.DataFrame(mgr_rows)

    # 3) Merge churn + manager tables and apply strict .shift(1) for causal predictive features
    full = mgr_df.merge(churn_df, on=["club_id", "season_start_year"], how="outer")

    # 4) Optional transfers incoming fee share (flagging null rate explicitly)
    fee_null_pct = float("nan")
    if transfers_df is not None and not transfers_df.empty and "to_club_id" in transfers_df.columns:
        tr = transfers_df.copy()
        fee_null_pct = round(float(tr["transfer_fee"].isna().mean() * 100.0), 2) if "transfer_fee" in tr.columns else 100.0
        tr["season_start_year"] = tr["transfer_season"].map(_parse_transfer_season_year)
        tr["club_id"] = pd.to_numeric(tr["to_club_id"], errors="coerce").astype("Int64")
        tr = tr.dropna(subset=["club_id", "season_start_year"])
        tr["season_start_year"] = tr["season_start_year"].astype(int)
        tr["transfer_fee"] = pd.to_numeric(tr.get("transfer_fee"), errors="coerce")
        tr_agg = (
            tr.groupby(["club_id", "season_start_year"], as_index=False)
            .agg(
                incoming_transfers_cnt=("player_id", "size"),
                incoming_fee_known_cnt=("transfer_fee", lambda s: int(s.notna().sum())),
                incoming_fee_eur=("transfer_fee", "sum"),
            )
        )
        tr_agg["avg_incoming_fee_share"] = np.where(
            tr_agg["incoming_transfers_cnt"] > 0,
            tr_agg["incoming_fee_known_cnt"] / tr_agg["incoming_transfers_cnt"],
            np.nan,
        )
        full = full.merge(tr_agg, on=["club_id", "season_start_year"], how="left")

    if clubs_df is not None and not clubs_df.empty and "club_id" in clubs_df.columns:
        c_sub = clubs_df[["club_id", "name", "domestic_competition_id"]].drop_duplicates(subset=["club_id"])
        full = full.merge(c_sub.rename(columns={"name": "club_name"}), on="club_id", how="left")
    else:
        full["club_name"] = None
        full["domestic_competition_id"] = None

    # Sort strictly by [club_id, season_start_year] BEFORE .shift(1)
    full = full.sort_values(["club_id", "season_start_year"]).reset_index(drop=True)
    grp_c = full.groupby("club_id", sort=False)
    full["prev_xi_churn"] = grp_c["xi_churn"].shift(1)
    full["prev_retained_minutes_pct"] = grp_c["retained_minutes_pct"].shift(1)
    full["prev_season_coach_changes"] = grp_c["coach_changes_in_season"].shift(1)
    full["prev_season_ppg"] = grp_c["season_ppg"].shift(1)

    # Statistical tests (zero speculation!)
    # Test A: High XI Churn (top quartile >= P75) vs Low XI Churn (bottom quartile <= P25) on first-10-games PPG delta vs prev_season_ppg
    eval_c = full.dropna(subset=["xi_churn", "first10_ppg", "prev_season_ppg"]).copy()
    eval_c["first10_ppg_delta"] = eval_c["first10_ppg"] - eval_c["prev_season_ppg"]
    eval_c["abs_ppg_shock"] = eval_c["first10_ppg_delta"].abs()

    stat_summary: dict[str, Any] = {"transfer_fee_null_pct_raw": fee_null_pct}
    if len(eval_c) >= 40:
        q75 = float(eval_c["xi_churn"].quantile(0.75))
        q25 = float(eval_c["xi_churn"].quantile(0.25))
        hi = eval_c[eval_c["xi_churn"] >= q75]
        lo = eval_c[eval_c["xi_churn"] <= q25]
        r_pear, p_pear = stats.pearsonr(eval_c["xi_churn"], eval_c["first10_ppg_delta"])
        r_shock, p_shock = stats.pearsonr(eval_c["xi_churn"], eval_c["abs_ppg_shock"])
        t_delta = stats.ttest_ind(hi["first10_ppg_delta"], lo["first10_ppg_delta"], equal_var=False)
        t_shock = stats.ttest_ind(hi["abs_ppg_shock"], lo["abs_ppg_shock"], equal_var=False)
        stat_summary["xi_churn_vs_first10_ppg"] = {
            "n_club_seasons": int(len(eval_c)),
            "q25_churn": round(q25, 4),
            "q75_churn": round(q75, 4),
            "hi_churn_mean_first10_ppg_delta": round(float(hi["first10_ppg_delta"].mean()), 4),
            "lo_churn_mean_first10_ppg_delta": round(float(lo["first10_ppg_delta"].mean()), 4),
            "welch_p_delta": float(f"{float(t_delta.pvalue):.3e}"),
            "pearson_r_delta": round(float(r_pear), 4),
            "pearson_p_delta": float(f"{float(p_pear):.3e}"),
            "hi_churn_mean_abs_shock": round(float(hi["abs_ppg_shock"].mean()), 4),
            "lo_churn_mean_abs_shock": round(float(lo["abs_ppg_shock"].mean()), 4),
            "welch_p_abs_shock": float(f"{float(t_shock.pvalue):.3e}"),
            "pearson_r_abs_shock": round(float(r_shock), 4),
        }

    # Test B: Mid-season manager change: 10 games after vs 10 games before (paired t-test)
    if len(pre_change_ppg_list) >= 10:
        pre_a = np.asarray(pre_change_ppg_list, dtype=np.float64)
        post_a = np.asarray(post_change_ppg_list, dtype=np.float64)
        diff_a = post_a - pre_a
        t_pair = stats.ttest_rel(post_a, pre_a)
        stat_summary["midseason_coach_change_10g_window"] = {
            "n_changes_evaluated": int(len(pre_a)),
            "mean_ppg_before_10g": round(float(np.mean(pre_a)), 4),
            "mean_ppg_after_10g": round(float(np.mean(post_a)), 4),
            "mean_bounce_ppg": round(float(np.mean(diff_a)), 4),
            "cohens_d_paired": round(float(np.mean(diff_a) / max(float(np.std(diff_a, ddof=1)), 1e-9)), 4),
            "paired_t_p": float(f"{float(t_pair.pvalue):.3e}"),
            "note": "Includes regression-to-the-mean since managers are predominantly sacked after cold streaks.",
        }

    # Downcast cleanly to float32 / int32
    for c in (
        "total_minutes", "retained_minutes_pct", "xi_churn", "new_players_min_share",
        "season_ppg", "first10_ppg", "incoming_fee_eur", "avg_incoming_fee_share",
        "prev_xi_churn", "prev_retained_minutes_pct", "prev_season_coach_changes", "prev_season_ppg",
    ):
        if c in full.columns:
            full[c] = pd.to_numeric(full[c], errors="coerce").astype("float32")
    for c in ("club_id", "season_start_year"):
        full[c] = full[c].astype("int32")

    return full, stat_summary


def build_regime_churn_360() -> dict[str, Any]:
    ap = pd.read_csv(
        BASE_TM_DIR / "appearances.csv",
        usecols=["game_id", "player_id", "player_club_id", "date", "minutes_played"],
        low_memory=False,
    )
    gm = pd.read_csv(
        BASE_TM_DIR / "games.csv",
        usecols=[
            "game_id", "competition_id", "season", "date",
            "home_club_id", "away_club_id",
            "home_club_goals", "away_club_goals",
            "home_club_manager_name", "away_club_manager_name",
        ],
        low_memory=False,
    )
    tr = pd.read_csv(BASE_TM_DIR / "transfers.csv", usecols=["player_id", "transfer_season", "to_club_id", "transfer_fee"], low_memory=False)
    cl = pd.read_csv(BASE_TM_DIR / "clubs.csv", usecols=["club_id", "name", "domestic_competition_id"], low_memory=False)

    full, stat_summary = compute_club_churn_from_frames(ap, gm, tr, cl)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    full.to_parquet(OUT_PARQUET, index=False, compression="zstd", compression_level=9)

    audit = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rows_club_seasons": int(len(full)),
        "unique_clubs": int(full["club_id"].nunique()),
        "season_min": int(full["season_start_year"].min()),
        "season_max": int(full["season_start_year"].max()),
        "xi_churn_non_null_rows": int(full["xi_churn"].notna().sum()),
        "xi_churn_mean": round(float(full["xi_churn"].dropna().mean()), 4),
        "xi_churn_median": round(float(full["xi_churn"].dropna().median()), 4),
        "midseason_coach_changes_club_seasons": int((full["had_midseason_coach_change"] == 1).sum()),
        "parquet_size_kb": round(OUT_PARQUET.stat().st_size / 1024.0, 2),
        "statistical_tests": stat_summary,
    }
    OUT_AUDIT.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    return audit


if __name__ == "__main__":
    res = build_regime_churn_360()
    print(json.dumps(res, indent=2, ensure_ascii=False))
