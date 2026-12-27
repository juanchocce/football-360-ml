"""Smooth Cold-Start Sigmoid Blending for newly promoted or high-churn clubs.

Adapted conceptually from `Mondial-Xboost` cold-start blending: smoothly
interpolates between a club's historical model probability/rating and a
conservative market/league prior when sample size is small (`< 10` matches)
or squad turnover (`xi_churn`) is extreme.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def cold_start_weight(
    n_matches: float | np.ndarray,
    *,
    xi_churn: float | np.ndarray | None = None,
    midpoint: float = 5.0,
    scale: float = 2.0,
    churn_threshold: float = 0.50,
    churn_penalty: float = 0.35,
) -> float | np.ndarray:
    """Compute trust weight `w in (0, 1]` on historical model vs. cold-start prior.

    - When `n_matches >= 10` and `xi_churn <= 0.50`, weight approaches `1.0`.
    - When `n_matches == 0` (cold-start debut/promoted club), weight drops smoothly
      toward `sigmoid(-midpoint / scale)`.
    - When `xi_churn > churn_threshold`, trust is further attenuated proportionally.
    """
    n_arr = np.asarray(n_matches, dtype=np.float64)
    z = np.clip((n_arr - midpoint) / max(scale, 1e-6), -40.0, 40.0)
    w = 1.0 / (1.0 + np.exp(-z))
    # Saturate smoothly near 1.0 for mature clubs (>= 15 matches)
    w = np.where(n_arr >= 15.0, 1.0, w)

    if xi_churn is not None:
        ch = np.asarray(xi_churn, dtype=np.float64)
        excess = np.where(np.isfinite(ch), np.maximum(0.0, ch - churn_threshold), 0.0)
        attenuation = np.clip(1.0 - churn_penalty * (excess / max(1.0 - churn_threshold, 1e-6)), 0.35, 1.0)
        w = w * attenuation

    if np.ndim(n_matches) == 0 and (xi_churn is None or np.ndim(xi_churn) == 0):
        return float(w)
    return w


def blend_cold_start_probs(
    p_model: Sequence[float] | np.ndarray,
    p_prior: Sequence[float] | np.ndarray,
    n_home: float | np.ndarray,
    n_away: float | np.ndarray,
    *,
    churn_home: float | np.ndarray | None = None,
    churn_away: float | np.ndarray | None = None,
    midpoint: float = 5.0,
    scale: float = 2.0,
) -> np.ndarray:
    """Blend 1X2 model probabilities with a prior using the bottleneck (min) team trust weight."""
    pm = np.asarray(p_model, dtype=np.float64)
    pp = np.asarray(p_prior, dtype=np.float64)
    if pm.shape != pp.shape:
        raise ValueError(f"Shape mismatch: p_model {pm.shape} vs p_prior {pp.shape}")

    wh = cold_start_weight(n_home, xi_churn=churn_home, midpoint=midpoint, scale=scale)
    wa = cold_start_weight(n_away, xi_churn=churn_away, midpoint=midpoint, scale=scale)
    w = np.minimum(wh, wa)

    if pm.ndim == 2:
        w_col = np.asarray(w, dtype=np.float64)[:, None]
        blended = w_col * pm + (1.0 - w_col) * pp
        row_sums = np.sum(blended, axis=1, keepdims=True)
        return np.where(row_sums > 0.0, blended / row_sums, np.nan)

    blended = float(w) * pm + (1.0 - float(w)) * pp
    s = float(np.sum(blended))
    return blended / s if s > 0.0 else np.full_like(blended, np.nan)
