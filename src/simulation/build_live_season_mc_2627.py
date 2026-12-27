"""Phase 37 (`v7.5.0`) — Live 2026/27 Season Monte Carlo Simulator (10,000 Iterations -> May 2027).

Starts from EXACT accumulated points, goals, and played fixtures up to cutoff_date (2026-12-26+),
builds the remaining double round-robin schedule for active European 2026/27 leagues, and simulates
10,000 vectorized Dixon-Coles outcomes using `models/poisson_global.joblib` + `team_elo_current.parquet`.

Explicitly excludes finished 2026 calendar-year leagues (PER, BRA, USA, NOR, SWE, CHN, FIN, IRL, JPN, ARG, MEX).

Outputs:
  - data/processed/mc_live_2627_simulations.parquet (< 1 MB, strictly LAZY, float32 + zstd-9)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.analytics.optimize_parquet_budget import save_optimized_parquet
from src.ingestion.paths import MODELS_DIR, PROCESSED_DIR, resolve_matches_canonical_path
from src.simulation.monte_carlo_season import compute_dixon_coles_cdfs

ACTIVE_2627_LEAGUES: dict[str, dict[str, int]] = {
    "E0": {"top_n": 4, "releg_n": 3},
    "SP1": {"top_n": 4, "releg_n": 3},
    "D1": {"top_n": 4, "releg_n": 3},
    "I1": {"top_n": 4, "releg_n": 3},
    "F1": {"top_n": 4, "releg_n": 3},
    "N1": {"top_n": 3, "releg_n": 3},
    "P1": {"top_n": 3, "releg_n": 3},
    "B1": {"top_n": 4, "releg_n": 3},
    "T1": {"top_n": 4, "releg_n": 3},
}

EXCLUDED_FINISHED_2026_LEAGUES: tuple[str, ...] = (
    "PER", "BRA", "USA", "NOR", "SWE", "CHN", "FIN", "IRL", "JPN", "ARG", "MEX",
)

N_SIMS = 10_000
SEED = 202627


def _build_team_form_stats(df_played: pd.DataFrame) -> dict[str, dict[str, float]]:
    h_rows = pd.DataFrame({
        "team_id": df_played["home_team_id"].astype(str),
        "match_date": df_played["match_date_dt"],
        "is_home": 1,
        "gf": df_played["home_goals"].astype(float),
        "ga": df_played["away_goals"].astype(float),
        "pts": np.where(df_played["home_goals"] > df_played["away_goals"], 3.0, np.where(df_played["home_goals"] == df_played["away_goals"], 1.0, 0.0)),
    })
    a_rows = pd.DataFrame({
        "team_id": df_played["away_team_id"].astype(str),
        "match_date": df_played["match_date_dt"],
        "is_home": 0,
        "gf": df_played["away_goals"].astype(float),
        "ga": df_played["home_goals"].astype(float),
        "pts": np.where(df_played["away_goals"] > df_played["home_goals"], 3.0, np.where(df_played["home_goals"] == df_played["away_goals"], 1.0, 0.0)),
    })
    logs = pd.concat([h_rows, a_rows], ignore_index=True).sort_values(["team_id", "match_date"])
    out: dict[str, dict[str, float]] = {}
    for tid, g in logs.groupby("team_id", sort=False):
        t5 = g.tail(5)
        th = g[g["is_home"] == 1].tail(5)
        ta = g[g["is_home"] == 0].tail(5)
        out[str(tid)] = {
            "gf_ewm5": float(t5["gf"].mean()) if len(t5) else 1.35,
            "ga_ewm5": float(t5["ga"].mean()) if len(t5) else 1.35,
            "home_ppg_5": float(th["pts"].mean()) if len(th) else 1.50,
            "away_ppg_5": float(ta["pts"].mean()) if len(ta) else 1.15,
            "season_ppg": float(g["pts"].mean()) if len(g) else 1.35,
        }
    return out


def simulate_live_league_2627(
    lg_code: str,
    df_played: pd.DataFrame,
    elo_map: dict[str, float],
    poisson_art: dict[str, Any],
    rng: np.random.Generator,
    n_sims: int = N_SIMS,
) -> pd.DataFrame:
    teams = sorted(set(df_played["home_team_id"].astype(str)) | set(df_played["away_team_id"].astype(str)))
    n_teams = len(teams)
    if n_teams < 10:
        return pd.DataFrame()
    team_to_idx = {t: i for i, t in enumerate(teams)}

    # Canonical most-frequent display name per team_id
    name_counts: dict[str, dict[str, int]] = {}
    for hid, aid, hnm, anm in zip(
        df_played["home_team_id"].astype(str),
        df_played["away_team_id"].astype(str),
        df_played["home_team_name"].astype(str),
        df_played["away_team_name"].astype(str),
    ):
        name_counts.setdefault(hid, {})
        name_counts[hid][hnm] = name_counts[hid].get(hnm, 0) + 1
        name_counts.setdefault(aid, {})
        name_counts[aid][anm] = name_counts[aid].get(anm, 0) + 1
    name_map = {tid: max(cnts.items(), key=lambda kv: kv[1])[0] for tid, cnts in name_counts.items()}

    # Exact accumulated real table up to cutoff_date
    cur_pts = np.zeros(n_teams, dtype=np.int32)
    cur_gf = np.zeros(n_teams, dtype=np.int32)
    cur_ga = np.zeros(n_teams, dtype=np.int32)
    cur_mp = np.zeros(n_teams, dtype=np.int32)
    played_pairs: set[tuple[str, str]] = set()

    for r in df_played.itertuples(index=False):
        hid, aid = str(r.home_team_id), str(r.away_team_id)
        hi, ai = team_to_idx[hid], team_to_idx[aid]
        hg, ag = int(r.home_goals), int(r.away_goals)
        played_pairs.add((hid, aid))
        cur_mp[hi] += 1
        cur_mp[ai] += 1
        cur_gf[hi] += hg
        cur_ga[hi] += ag
        cur_gf[ai] += ag
        cur_ga[ai] += hg
        if hg > ag:
            cur_pts[hi] += 3
        elif hg == ag:
            cur_pts[hi] += 1
            cur_pts[ai] += 1
        else:
            cur_pts[ai] += 3

    # Build remaining double round-robin schedule (all ordered pairs (h, a) not yet played)
    rem_fixtures: list[tuple[str, str]] = [
        (h, a) for h in teams for a in teams if h != a and (h, a) not in played_pairs
    ]
    rem_count = np.zeros(n_teams, dtype=np.int32)
    for h, a in rem_fixtures:
        rem_count[team_to_idx[h]] += 1
        rem_count[team_to_idx[a]] += 1

    sim_pts = np.broadcast_to(cur_pts[:, None], (n_teams, n_sims)).astype(np.int16).copy()
    sim_gf = np.broadcast_to(cur_gf[:, None], (n_teams, n_sims)).astype(np.int16).copy()
    sim_ga = np.broadcast_to(cur_ga[:, None], (n_teams, n_sims)).astype(np.int16).copy()

    if rem_fixtures:
        form_map = _build_team_form_stats(df_played)
        lg_elo_med = float(np.median([elo_map.get(t, 1500.0) for t in teams]))
        feat_rows = []
        h_idx_arr = np.empty(len(rem_fixtures), dtype=np.int32)
        a_idx_arr = np.empty(len(rem_fixtures), dtype=np.int32)

        for k, (h, a) in enumerate(rem_fixtures):
            h_idx_arr[k] = team_to_idx[h]
            a_idx_arr[k] = team_to_idx[a]
            eh = float(elo_map.get(h, lg_elo_med))
            ea = float(elo_map.get(a, lg_elo_med))
            fh = form_map.get(h, {})
            fa = form_map.get(a, {})
            feat_rows.append({
                "elo_diff_pre": eh + 65.0 - ea,
                "H_gf_ewm5": fh.get("gf_ewm5", 1.35),
                "H_ga_ewm5": fh.get("ga_ewm5", 1.30),
                "A_gf_ewm5": fa.get("gf_ewm5", 1.25),
                "A_ga_ewm5": fa.get("ga_ewm5", 1.35),
                "H_venue_ppg_ewm5": fh.get("home_ppg_5", 1.50),
                "A_venue_ppg_ewm5": fa.get("away_ppg_5", 1.15),
                "H_season_ppg_pre": fh.get("season_ppg", 1.35),
                "A_season_ppg_pre": fa.get("season_ppg", 1.35),
            })

        X_rem = pd.DataFrame(feat_rows)[poisson_art["features"]]
        lam_h = poisson_art["model_home"].predict(X_rem)
        lam_a = poisson_art["model_away"].predict(X_rem)
        rho = float(poisson_art.get("dixon_coles_rho", -0.0886))
        cdfs = compute_dixon_coles_cdfs(lam_h, lam_a, rho, max_goals=6)

        for m in range(len(rem_fixtures)):
            u = rng.random(n_sims)
            code = np.minimum(np.searchsorted(cdfs[m], u, side="right"), 48)
            hg = (code // 7).astype(np.int16)
            ag = (code % 7).astype(np.int16)
            hi, ai = h_idx_arr[m], a_idx_arr[m]
            sim_gf[hi] += hg
            sim_ga[hi] += ag
            sim_gf[ai] += ag
            sim_ga[ai] += hg
            h_win = hg > ag
            draw = hg == ag
            a_win = hg < ag
            sim_pts[hi] += np.where(h_win, 3, np.where(draw, 1, 0)).astype(np.int16)
            sim_pts[ai] += np.where(a_win, 3, np.where(draw, 1, 0)).astype(np.int16)

    # Vectorized ranking per simulation (tiebreak: pts -> gd -> gf -> tiny jitter)
    sim_gd = sim_gf.astype(np.int32) - sim_ga.astype(np.int32)
    tie_jitter = rng.random((n_teams, n_sims)) * 0.01
    score_mat = sim_pts.astype(np.float64) * 10_000.0 + sim_gd * 100.0 + sim_gf + tie_jitter
    order = np.argsort(-score_mat, axis=0)
    ranks = np.empty_like(order, dtype=np.int16)
    ranks[order, np.arange(n_sims)[None, :]] = np.arange(1, n_teams + 1, dtype=np.int16)[:, None]

    cfg = ACTIVE_2627_LEAGUES.get(lg_code, {"top_n": 4, "releg_n": 3})
    top_n = cfg["top_n"]
    releg_cut = n_teams - cfg["releg_n"] + 1
    cutoff_str = pd.to_datetime(df_played["match_date_dt"]).max().strftime("%Y-%m-%d")

    rows = []
    for i, tid in enumerate(teams):
        pts_i = sim_pts[i].astype(np.float64)
        rk_i = ranks[i]
        rows.append({
            "league_code": lg_code,
            "season_start_year": np.int16(2026),
            "season_label": "2026/2027",
            "team_id": tid,
            "team_name": name_map[tid],
            "current_pts": np.int16(cur_pts[i]),
            "current_gd": np.int16(cur_gf[i] - cur_ga[i]),
            "played": np.int16(cur_mp[i]),
            "remaining_games": np.int16(rem_count[i]),
            "proj_pts_mean": np.float32(round(float(np.mean(pts_i)), 2)),
            "proj_pts_p10": np.float32(round(float(np.percentile(pts_i, 10)), 1)),
            "proj_pts_p50": np.float32(round(float(np.percentile(pts_i, 50)), 1)),
            "proj_pts_p90": np.float32(round(float(np.percentile(pts_i, 90)), 1)),
            "p_title": np.float32(round(float(np.mean(rk_i == 1)), 4)),
            "p_top4": np.float32(round(float(np.mean(rk_i <= top_n)), 4)),
            "p_relegation": np.float32(round(float(np.mean(rk_i >= releg_cut)), 4)),
            "n_sims": np.int32(n_sims),
            "cutoff_date": cutoff_str,
        })

    return pd.DataFrame(rows).sort_values(["proj_pts_mean", "current_pts"], ascending=[False, False]).reset_index(drop=True)


def build_live_season_mc_2627(n_sims: int = N_SIMS, seed: int = SEED) -> dict[str, Any]:
    t0 = time.perf_counter()
    mc_path = resolve_matches_canonical_path()
    out_path = PROCESSED_DIR / "mc_live_2627_simulations.parquet"

    if not mc_path.exists():
        # Clean-runner safe degradation in GitHub Actions where data/interim/ is gitignored
        return {
            "status": "skipped_missing_canonical",
            "reason": f"{mc_path.name} not present in clean runner; keeping committed {out_path.name}",
            "existing_artifact": out_path.exists(),
        }

    cols = [
        "match_date", "league_code", "season_start_year",
        "home_team_id", "away_team_id", "home_team_name", "away_team_name",
        "home_goals", "away_goals",
    ]
    mc = pd.read_parquet(mc_path, columns=cols)
    mc = mc[(mc["season_start_year"] == 2026) & (mc["league_code"].isin(ACTIVE_2627_LEAGUES.keys()))].copy()
    mc["match_date_dt"] = pd.to_datetime(mc["match_date"], utc=True, errors="coerce")

    # Merge any newer 2026/27 played fixtures from live_recent_results_2627.parquet
    # Strictly reconcile live team_ids to the league's canonical 2026/27 team catalog (prevents e.g. ECU_barcelona in SP1)
    rec_path = PROCESSED_DIR / "live_recent_results_2627.parquet"
    if rec_path.exists():
        rec = pd.read_parquet(rec_path)
        rec = rec[rec["league_code"].isin(ACTIVE_2627_LEAGUES.keys())].copy()
        if not rec.empty:
            rec["match_date_dt"] = pd.to_datetime(rec["match_date"], utc=True, errors="coerce")
            rec["season_start_year"] = np.where(rec["match_date_dt"].dt.month >= 7, rec["match_date_dt"].dt.year, rec["match_date_dt"].dt.year - 1)
            rec = rec[rec["season_start_year"] == 2026].dropna(subset=["home_goals", "away_goals"]).copy()
            if not rec.empty:
                valid_ids_by_lg: dict[str, set[str]] = {}
                name_to_id_by_lg: dict[str, dict[str, str]] = {}
                for lg_k, g_k in mc.groupby("league_code"):
                    ids_k = set(g_k["home_team_id"].astype(str)) | set(g_k["away_team_id"].astype(str))
                    valid_ids_by_lg[str(lg_k)] = ids_k
                    nm_map: dict[str, str] = {}
                    for tid_c, tnm_c in zip(g_k["home_team_id"].astype(str), g_k["home_team_name"].astype(str)):
                        nm_map[tnm_c.strip().lower()] = tid_c
                    for tid_c, tnm_c in zip(g_k["away_team_id"].astype(str), g_k["away_team_name"].astype(str)):
                        nm_map.setdefault(tnm_c.strip().lower(), tid_c)
                    name_to_id_by_lg[str(lg_k)] = nm_map

                def _fix_live_tid(lg_v: str, tid_v: str, tnm_v: str) -> str | None:
                    vset = valid_ids_by_lg.get(lg_v, set())
                    if tid_v in vset:
                        return tid_v
                    # Fallback by exact lowercase name or suffix after country prefix
                    nm_k = tnm_v.strip().lower()
                    if nm_k in name_to_id_by_lg.get(lg_v, {}):
                        return name_to_id_by_lg[lg_v][nm_k]
                    slug = tid_v.split("_", 1)[-1].lower()
                    for cand in vset:
                        if cand.split("_", 1)[-1].lower() == slug:
                            return cand
                    return None

                rec["home_team_id"] = [_fix_live_tid(str(l), str(t), str(n)) for l, t, n in zip(rec["league_code"], rec["home_team_id"], rec["home_team_name"])]
                rec["away_team_id"] = [_fix_live_tid(str(l), str(t), str(n)) for l, t, n in zip(rec["league_code"], rec["away_team_id"], rec["away_team_name"])]
                rec = rec.dropna(subset=["home_team_id", "away_team_id"])
                if not rec.empty:
                    mc = pd.concat([mc, rec[cols + ["match_date_dt"]]], ignore_index=True)

    mc = mc.dropna(subset=["home_goals", "away_goals", "match_date_dt"]).copy()
    mc["match_date_str"] = mc["match_date_dt"].dt.strftime("%Y-%m-%d")
    mc = mc.drop_duplicates(subset=["league_code", "home_team_id", "away_team_id"], keep="last")

    elo_df = pd.read_parquet(PROCESSED_DIR / "team_elo_current.parquet")
    elo_map = dict(zip(elo_df["team_id"].astype(str), elo_df["elo_current"].astype(float)))
    poisson_art = joblib.load(MODELS_DIR / "poisson_global.joblib")

    rng = np.random.default_rng(seed)
    frames: list[pd.DataFrame] = []
    for lg in ACTIVE_2627_LEAGUES:
        df_lg = mc[mc["league_code"] == lg].copy()
        if len(df_lg) < 40:
            continue
        res_lg = simulate_live_league_2627(lg, df_lg, elo_map, poisson_art, rng, n_sims=n_sims)
        if not res_lg.empty:
            frames.append(res_lg)

    full_df = pd.concat(frames, ignore_index=True)
    size_mb, _ = save_optimized_parquet(full_df, out_path)
    elapsed = time.perf_counter() - t0

    return {
        "status": "ok",
        "artifact": out_path.name,
        "leagues": sorted(full_df["league_code"].astype(str).unique().tolist()),
        "excluded_finished_2026_leagues": list(EXCLUDED_FINISHED_2026_LEAGUES),
        "rows": int(len(full_df)),
        "cutoff_date": str(full_df["cutoff_date"].max()),
        "size_mb": round(size_mb, 3),
        "size_kb": round(out_path.stat().st_size / 1024.0, 2),
        "elapsed_sec": round(elapsed, 2),
    }


if __name__ == "__main__":
    print(json.dumps(build_live_season_mc_2627(), indent=2, ensure_ascii=False))
