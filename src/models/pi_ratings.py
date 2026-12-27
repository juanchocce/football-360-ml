"""Sequential Pi-Ratings (Constantinou & Fenton, 2013) with separate Home/Away strength.

Mathematical formulation adapted cleanly in pure NumPy/Pandas with MIT-compatible
attribution to `penaltyblog/ratings/pi.py` (Martin Eastwood) and:
  - Constantinou, A. C., & Fenton, N. E. (2013). Determining the level of ability
    of football teams by dynamic ratings based on the relative discrepancies in
    scores between adversaries. Journal of Quantitative Analysis in Sports.

Features:
  - Separate Home (`R_H`) and Away (`R_A`) ratings per club.
  - Rational blowout dampening `error / (1 + k * |error|)` preventing single
    lopsided scorelines from destabilizing ratings.
  - Cross-learning rate `beta` transferring a fraction of home learning to away
    rating (and vice-versa).
  - Strictly sequential over `(match_date, match_id)`: pre-match ratings are
    recorded BEFORE updating with match outcomes (zero leakage).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PiRatingConfig:
    """Hyperparameters for sequential Pi-Ratings."""

    alpha: float = 0.045  # Primary learning rate for venue rating
    beta: float = 0.35    # Cross-venue learning fraction (0..1)
    damp_k: float = 0.35  # Blowout dampening k in error / (1 + k * |error|)
    home_prior: float = 0.15  # Slight baseline home goal-diff prior


def compute_sequential_pi_ratings(
    df: pd.DataFrame,
    cfg: PiRatingConfig | None = None,
    *,
    date_col: str = "match_date",
    id_col: str = "match_id",
    home_col: str = "home_team_id",
    away_col: str = "away_team_id",
    hg_col: str = "home_goals",
    ag_col: str = "away_goals",
) -> pd.DataFrame:
    """Compute strictly pre-match sequential Pi-Ratings for every row in `df`.

    Returns a DataFrame aligned to `df.index` containing:
      - `pi_home_H_pre`, `pi_home_A_pre`: Home team's pre-match Home/Away Pi-Ratings
      - `pi_away_H_pre`, `pi_away_A_pre`: Away team's pre-match Home/Away Pi-Ratings
      - `pi_diff_pre`: `pi_home_H_pre - pi_away_A_pre`
      - `pi_expected_gd_pre`: `pi_diff_pre + cfg.home_prior`
    """
    c = cfg or PiRatingConfig()
    if df.empty:
        return pd.DataFrame(
            columns=["pi_home_H_pre", "pi_home_A_pre", "pi_away_H_pre", "pi_away_A_pre", "pi_diff_pre", "pi_expected_gd_pre"]
        )

    work = df[[date_col, id_col, home_col, away_col, hg_col, ag_col]].copy()
    work["_orig_pos"] = np.arange(len(work))
    work["_dt"] = pd.to_datetime(work[date_col], utc=True, errors="coerce")
    work = work.sort_values(["_dt", id_col, "_orig_pos"]).reset_index(drop=True)

    n = len(work)
    h_H = np.zeros(n, dtype=np.float32)
    h_A = np.zeros(n, dtype=np.float32)
    a_H = np.zeros(n, dtype=np.float32)
    a_A = np.zeros(n, dtype=np.float32)
    diff_arr = np.zeros(n, dtype=np.float32)
    exp_gd_arr = np.zeros(n, dtype=np.float32)

    ratings_H: dict[str, float] = {}
    ratings_A: dict[str, float] = {}

    alpha = float(c.alpha)
    beta = float(c.beta)
    damp_k = float(c.damp_k)
    h_prior = float(c.home_prior)

    h_ids = work[home_col].astype(str).to_numpy()
    a_ids = work[away_col].astype(str).to_numpy()
    hgs = pd.to_numeric(work[hg_col], errors="coerce").to_numpy(dtype=np.float64)
    ags = pd.to_numeric(work[ag_col], errors="coerce").to_numpy(dtype=np.float64)

    for i in range(n):
        ht = h_ids[i]
        at = a_ids[i]
        r_hh = ratings_H.get(ht, 0.0)
        r_ha = ratings_A.get(ht, 0.0)
        r_ah = ratings_H.get(at, 0.0)
        r_aa = ratings_A.get(at, 0.0)

        h_H[i] = r_hh
        h_A[i] = r_ha
        a_H[i] = r_ah
        a_A[i] = r_aa
        d_pre = r_hh - r_aa
        diff_arr[i] = d_pre
        exp_gd = d_pre + h_prior
        exp_gd_arr[i] = exp_gd

        hg = hgs[i]
        ag = ags[i]
        if np.isfinite(hg) and np.isfinite(ag):
            obs_gd = hg - ag
            err = obs_gd - exp_gd
            # Rational blowout dampening: error / (1 + k * |error|)
            damp_err = err / (1.0 + damp_k * abs(err))
            step = alpha * damp_err
            ratings_H[ht] = r_hh + step
            ratings_A[ht] = r_ha + beta * step
            ratings_A[at] = r_aa - step
            ratings_H[at] = r_ah - beta * step

    out = pd.DataFrame(
        {
            "pi_home_H_pre": h_H,
            "pi_home_A_pre": h_A,
            "pi_away_H_pre": a_H,
            "pi_away_A_pre": a_A,
            "pi_diff_pre": diff_arr,
            "pi_expected_gd_pre": exp_gd_arr,
        },
        index=work["_orig_pos"],
    ).sort_index()
    out.index = df.index
    return out
