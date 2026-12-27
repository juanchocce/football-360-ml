"""Pure NumPy/SciPy bookmaker overround removal (devigging) utilities.

Mathematical formulations for multiplicative, power, Shin (1992/1993), and
logarithmic (odds-ratio / logit-shift) methods are adapted cleanly from the
MIT-licensed `penaltyblog` reference implementation (Martin Eastwood,
`penaltyblog/implied/implied.py`) and standard sports-betting literature:
  - Shin, H. S. (1992, 1993). Measuring the Incidence of Insider Trading in a
    Market for State-Contingent Claims. Economic Journal.
  - Clarke, S., Kovalchik, S., & Ingram, M. (2017). Adjusting bookmaker's odds
    to allow for overround. American Journal of Sports Science.

Zero external dependencies beyond `numpy` and `scipy`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.optimize import brentq


VALID_DEVIG_METHODS = ("multiplicative", "power", "shin", "logarithmic")


def _validate_odds(odds: Sequence[float] | np.ndarray) -> tuple[np.ndarray, bool]:
    """Validate decimal odds vector (> 1.0, finite, length >= 2)."""
    arr = np.asarray(odds, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        return arr, False
    if not np.all(np.isfinite(arr)) or np.any(arr <= 1.0):
        return arr, False
    return arr, True


def _normalize_exact(probs: np.ndarray) -> np.ndarray:
    """Clip tiny numerical drift and normalize so probabilities sum exactly to 1.0."""
    p = np.asarray(probs, dtype=np.float64)
    if not np.all(np.isfinite(p)) or np.any(p < 0.0):
        return np.full_like(p, np.nan, dtype=np.float64)
    total = float(np.sum(p))
    if total <= 0.0 or not np.isfinite(total):
        return np.full_like(p, np.nan, dtype=np.float64)
    p = p / total
    # Absorb floating-point ULP residual into the largest probability component
    residual = 1.0 - float(np.sum(p))
    if residual != 0.0:
        idx = int(np.argmax(p))
        p[idx] = p[idx] + residual
    return p


def devig_multiplicative(odds: Sequence[float] | np.ndarray) -> np.ndarray:
    """Proportional (multiplicative) normalization: p_i = (1 / O_i) / sum(1 / O_j)."""
    arr, ok = _validate_odds(odds)
    if not ok:
        return np.full(arr.shape if arr.ndim == 1 else (0,), np.nan, dtype=np.float64)
    inv = 1.0 / arr
    return _normalize_exact(inv)


def _devig_power_impl(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Solve sum(O_i^(-k)) = 1 for k > 0 via Brent's method."""
    inv = 1.0 / arr
    overround = float(np.sum(inv))
    if overround <= 1.0 + 1e-12:
        # No positive bookmaker margin to remove non-linearly
        return _normalize_exact(inv), True

    def objective(k: float) -> float:
        return float(np.sum(np.power(inv, k)) - 1.0)

    # At k = 1.0, sum(inv^1) = overround > 1.0. As k -> +inf, sum(inv^k) -> 0 < 1.0.
    lo = 1.0
    hi = 2.0
    while hi < 1e6 and objective(hi) > 0.0:
        hi *= 2.0

    if objective(hi) > 0.0:
        return _normalize_exact(inv), True

    try:
        k_star = float(brentq(objective, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200))
        probs = np.power(inv, k_star)
        if not np.all(np.isfinite(probs)) or np.any(probs <= 0.0):
            return _normalize_exact(inv), True
        return _normalize_exact(probs), False
    except (ValueError, RuntimeError):
        return _normalize_exact(inv), True


def devig_power(odds: Sequence[float] | np.ndarray) -> np.ndarray:
    """Power method devigging solving sum(O_i^(-k)) = 1.

    Removes proportionally more implied probability from longshots/underdogs
    than multiplicative devigging, correcting the favourite-longshot bias.
    Falls back safely to multiplicative when overround <= 1.0 or non-convergent.
    """
    arr, ok = _validate_odds(odds)
    if not ok:
        return np.full(arr.shape if arr.ndim == 1 else (0,), np.nan, dtype=np.float64)
    probs, _ = _devig_power_impl(arr)
    return probs


def _shin_probs_from_z(inv: np.ndarray, overround: float, z: float) -> np.ndarray:
    """Evaluate Shin (1992/1993) implied probabilities for insider fraction z."""
    disc = z * z + 4.0 * (1.0 - z) * (inv * inv) / overround
    return (np.sqrt(np.maximum(disc, 0.0)) - z) / (2.0 * (1.0 - z))


def _devig_shin_impl(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Solve Shin's insider-trading model for z in (0, 0.5) on 2-way or N-way markets."""
    inv = 1.0 / arr
    overround = float(np.sum(inv))
    if overround <= 1.0 + 1e-12:
        return _normalize_exact(inv), True

    # Exact closed-form check for 2-way markets matches the root equation on (0, 0.5),
    # and the general N-way equation works seamlessly for 2-way and 3-way (1X2) markets.
    def objective(z: float) -> float:
        return float(np.sum(_shin_probs_from_z(inv, overround, z)) - 1.0)

    z_lo = 1e-12
    z_hi = 0.5 - 1e-12
    f_lo = objective(z_lo)
    f_hi = objective(z_hi)

    if not (np.isfinite(f_lo) and np.isfinite(f_hi)):
        return _normalize_exact(inv), True

    # For valid positive overround (S > 1), f(0+) = sqrt(S) - 1 > 0.
    # If f(0.5-) >= 0, the required insider share is >= 0.5 (extreme/degenerate vig).
    if f_lo <= 0.0 or f_hi >= 0.0:
        return _normalize_exact(inv), True

    try:
        z_star = float(brentq(objective, z_lo, z_hi, xtol=1e-12, rtol=1e-12, maxiter=200))
        probs = _shin_probs_from_z(inv, overround, z_star)
        if not np.all(np.isfinite(probs)) or np.any(probs <= 0.0):
            return _normalize_exact(inv), True
        return _normalize_exact(probs), False
    except (ValueError, RuntimeError):
        return _normalize_exact(inv), True


def devig_shin(odds: Sequence[float] | np.ndarray) -> np.ndarray:
    """Shin (1992/1993) devigging for 2-way and 3-way (1X2) markets.

    Solves for insider-trading proportion z in (0, 0.5) such that Shin implied
    probabilities sum to 1.0. Falls back to multiplicative when overround <= 1.0
    or if no root exists in (0, 0.5).
    """
    arr, ok = _validate_odds(odds)
    if not ok:
        return np.full(arr.shape if arr.ndim == 1 else (0,), np.nan, dtype=np.float64)
    probs, _ = _devig_shin_impl(arr)
    return probs


def _devig_logarithmic_impl(arr: np.ndarray) -> tuple[np.ndarray, bool]:
    """Solve sum(sigmoid(logit(1 / O_i) - c)) = 1 for constant shift c in log-odds space."""
    inv = 1.0 / arr
    overround = float(np.sum(inv))
    if overround <= 1.0 + 1e-12:
        return _normalize_exact(inv), True

    # Odds > 1.0 guarantees inv in (0, 1); guard against numerical underflow near 0/1
    inv_clipped = np.clip(inv, 1e-15, 1.0 - 1e-15)
    logits = np.log(inv_clipped / (1.0 - inv_clipped))

    def sigmoid_shifted(c: float) -> np.ndarray:
        x = logits - c
        # Numerically stable logistic sigmoid
        return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))

    def objective(c: float) -> float:
        return float(np.sum(sigmoid_shifted(c)) - 1.0)

    # At c = 0, sum(sigmoid(logits)) = overround > 1.0. As c -> +inf, sum -> 0 < 1.0.
    lo = 0.0
    hi = 1.0
    while hi < 100.0 and objective(hi) > 0.0:
        hi *= 2.0

    if objective(hi) > 0.0:
        return _normalize_exact(inv), True

    try:
        c_star = float(brentq(objective, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200))
        probs = sigmoid_shifted(c_star)
        if not np.all(np.isfinite(probs)) or np.any(probs <= 0.0):
            return _normalize_exact(inv), True
        return _normalize_exact(probs), False
    except (ValueError, RuntimeError):
        return _normalize_exact(inv), True


def devig_logarithmic(odds: Sequence[float] | np.ndarray) -> np.ndarray:
    """Logarithmic (logit-shift / odds-ratio) devigging via Brent root-finding.

    Finds constant c > 0 in log-odds space such that sum(sigmoid(logit(1/O_i) - c)) = 1.
    Falls back cleanly to multiplicative when overround <= 1.0 or non-convergent.
    """
    arr, ok = _validate_odds(odds)
    if not ok:
        return np.full(arr.shape if arr.ndim == 1 else (0,), np.nan, dtype=np.float64)
    probs, _ = _devig_logarithmic_impl(arr)
    return probs


def devig_compare(odds: Sequence[float] | np.ndarray, method: str = "shin") -> dict[str, Any]:
    """Devig decimal odds with full diagnostic metadata.

    Returns:
        dict with keys:
          - `overround`: float (sum of raw implied probabilities; NaN if invalid)
          - `probs`: np.ndarray (fair probabilities summing exactly to 1.0; NaN if invalid)
          - `fair_odds`: np.ndarray (1.0 / probs; NaN if invalid)
          - `method_used`: str (requested method, or 'multiplicative' on fallback, or 'invalid')
          - `fallback_triggered`: bool
    """
    method_norm = str(method).strip().lower()
    if method_norm not in VALID_DEVIG_METHODS:
        raise ValueError(f"Unsupported devig method '{method}'. Expected one of {VALID_DEVIG_METHODS}.")

    arr, ok = _validate_odds(odds)
    if not ok:
        nan_vec = np.full(arr.shape if arr.ndim == 1 else (0,), np.nan, dtype=np.float64)
        return {
            "overround": float("nan"),
            "probs": nan_vec,
            "fair_odds": nan_vec.copy(),
            "method_used": "invalid",
            "fallback_triggered": True,
        }

    overround = float(np.sum(1.0 / arr))
    if method_norm == "multiplicative":
        probs = _normalize_exact(1.0 / arr)
        fallback = False
        used = "multiplicative"
    elif method_norm == "power":
        probs, fallback = _devig_power_impl(arr)
        used = "multiplicative" if fallback else "power"
    elif method_norm == "shin":
        probs, fallback = _devig_shin_impl(arr)
        used = "multiplicative" if fallback else "shin"
    else:
        probs, fallback = _devig_logarithmic_impl(arr)
        used = "multiplicative" if fallback else "logarithmic"

    with np.errstate(divide="ignore", invalid="ignore"):
        fair_odds = np.where(probs > 0.0, 1.0 / probs, np.nan)

    return {
        "overround": overround,
        "probs": probs,
        "fair_odds": fair_odds,
        "method_used": used,
        "fallback_triggered": bool(fallback),
    }


def devig_matrix(odds_matrix: np.ndarray, method: str = "shin") -> tuple[np.ndarray, int]:
    """Apply devigging row-wise to an (N, K) decimal odds array.

    Returns:
        (probs_matrix, fallback_count)
    """
    method_norm = str(method).strip().lower()
    if method_norm not in VALID_DEVIG_METHODS:
        raise ValueError(f"Unsupported devig method '{method}'. Expected one of {VALID_DEVIG_METHODS}.")

    arr = np.asarray(odds_matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"odds_matrix must be 2D with >= 2 columns, got shape {arr.shape}.")

    if method_norm == "multiplicative":
        valid = np.all(np.isfinite(arr) & (arr > 1.0), axis=1)
        out = np.full_like(arr, np.nan, dtype=np.float64)
        if np.any(valid):
            inv = 1.0 / arr[valid]
            out[valid] = inv / np.sum(inv, axis=1, keepdims=True)
        return out, int(np.sum(~valid))

    out = np.full_like(arr, np.nan, dtype=np.float64)
    fallbacks = 0
    for i in range(arr.shape[0]):
        res = devig_compare(arr[i], method=method_norm)
        out[i] = res["probs"]
        if res["fallback_triggered"]:
            fallbacks += 1
    return out, fallbacks
