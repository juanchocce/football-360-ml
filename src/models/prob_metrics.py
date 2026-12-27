"""Executive probabilistic evaluation metrics for 1X2 football forecasting.

Canonical 1X2 outcome ordering throughout `football-360-ml` is strictly:
    index 0 = Home win ("H" / "1")
    index 1 = Draw     ("D" / "X")
    index 2 = Away win ("A" / "2")

Notice that Ranked Probability Score (RPS) depends on this ordinal structure
(`H < D < A` along the goal-difference axis): permuting columns changes RPS.
All functions validate or explicitly document this canonical order.

References:
  - Constantinou, A. C., & Fenton, N. E. (2012). Solving the problem of
    inadequate scoring rules for assessing probabilistic football forecast
    models. Journal of Quantitative Analysis in Sports.
  - ProphitBet skill/MAPD reporting (`src/core/metrics/utils.py:42-100`).
  - PrediccionMundial normalized entropy (`src/prediccion_mundial/metrics.py:79-83`).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


CANONICAL_1X2_ORDERS: tuple[tuple[str, str, str], ...] = (
    ("H", "D", "A"),
    ("1", "X", "2"),
)

_LABEL_TO_INDEX: dict[str, int] = {
    "H": 0,
    "1": 0,
    "HOME": 0,
    "D": 1,
    "X": 1,
    "DRAW": 1,
    "A": 2,
    "2": 2,
    "AWAY": 2,
}


def _validate_canonical_order(order: Sequence[str]) -> None:
    norm = tuple(str(x).strip().upper() for x in order)
    if norm not in CANONICAL_1X2_ORDERS:
        raise ValueError(
            f"Invalid 1X2 column order {order!r}. Ranked Probability Score requires "
            f"canonical ordinal ordering ('H', 'D', 'A') or ('1', 'X', '2')."
        )


def _encode_y_true_1x2(y_true: Sequence | np.ndarray, n_samples: int) -> np.ndarray:
    """Convert y_true (indices 0/1/2, labels H/D/A or 1/X/2, or one-hot) to one-hot (N, 3)."""
    arr = np.asarray(y_true)
    if arr.ndim == 2 and arr.shape == (n_samples, 3):
        return arr.astype(np.float64)

    if arr.ndim != 1 or arr.shape[0] != n_samples:
        raise ValueError(f"y_true shape {arr.shape} incompatible with n_samples={n_samples}.")

    one_hot = np.zeros((n_samples, 3), dtype=np.float64)
    if np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating):
        idx = arr.astype(np.int64)
        if np.any((idx < 0) | (idx > 2)):
            raise ValueError("Integer y_true indices must lie in {0, 1, 2} corresponding to [H, D, A].")
        one_hot[np.arange(n_samples), idx] = 1.0
        return one_hot

    for i, val in enumerate(arr):
        key = str(val).strip().upper()
        if key not in _LABEL_TO_INDEX:
            raise ValueError(f"Unknown 1X2 outcome label {val!r} at index {i}.")
        one_hot[i, _LABEL_TO_INDEX[key]] = 1.0
    return one_hot


def ranked_probability_score_per_match(
    probs_1x2: np.ndarray | Sequence[Sequence[float]],
    y_true: np.ndarray | Sequence,
    order: Sequence[str] = ("H", "D", "A"),
) -> np.ndarray:
    """Compute per-match Ranked Probability Score (RPS) in canonical [H, D, A] order.

    Formula for K = 3 ordinal outcomes [H, D, A]:
        RPS = (1 / 2) * [ (p_H - y_H)^2 + ((p_H + p_D) - (y_H + y_D))^2 ]

    Lower is better; range is [0.0, 1.0].
    """
    _validate_canonical_order(order)
    p = np.asarray(probs_1x2, dtype=np.float64)
    single = p.ndim == 1
    if single:
        p = p.reshape(1, -1)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError(f"probs_1x2 must have shape (N, 3) for [H, D, A], got {p.shape}.")

    y_arr = np.asarray(y_true)
    if single and y_arr.ndim == 0:
        y_arr = y_arr.reshape(1)
    y_oh = _encode_y_true_1x2(y_arr, p.shape[0])

    # Normalize defensively to handle tiny floating-point rounding drift
    row_sums = np.sum(p, axis=1, keepdims=True)
    valid = np.all(np.isfinite(p) & (p >= 0.0), axis=1) & (row_sums[:, 0] > 0.0)
    rps = np.full(p.shape[0], np.nan, dtype=np.float64)
    if np.any(valid):
        pv = p[valid] / row_sums[valid]
        yv = y_oh[valid]
        cdf_p = np.cumsum(pv, axis=1)[:, :-1]  # [p_H, p_H + p_D]
        cdf_y = np.cumsum(yv, axis=1)[:, :-1]  # [y_H, y_H + y_D]
        rps[valid] = np.mean((cdf_p - cdf_y) ** 2, axis=1)
    return rps


def ranked_probability_score(
    probs_1x2: np.ndarray | Sequence[Sequence[float]],
    y_true: np.ndarray | Sequence,
    order: Sequence[str] = ("H", "D", "A"),
) -> float:
    """Compute mean Ranked Probability Score (RPS) across matches in [H, D, A] order."""
    per_match = ranked_probability_score_per_match(probs_1x2, y_true, order=order)
    finite = per_match[np.isfinite(per_match)]
    if finite.size == 0:
        return float("nan")
    return float(np.mean(finite))


def market_skill_score(model_loss: float, market_loss: float) -> float:
    """Relative skill score vs. market benchmark: 1 - (model_loss / market_loss).

    Positive values indicate outperformance over the market baseline; negative
    values indicate the market baseline is sharper. Returns NaN when
    `market_loss <= 0` or inputs are non-finite.
    """
    m_loss = float(model_loss)
    b_loss = float(market_loss)
    if not (np.isfinite(m_loss) and np.isfinite(b_loss)) or b_loss <= 0.0:
        return float("nan")
    return float(1.0 - (m_loss / b_loss))


def mapd(p_model: np.ndarray | Sequence[float], p_market: np.ndarray | Sequence[float]) -> float:
    """Mean Absolute Probability Difference (MAPD) between model and market probabilities."""
    pm = np.asarray(p_model, dtype=np.float64)
    pk = np.asarray(p_market, dtype=np.float64)
    if pm.shape != pk.shape:
        raise ValueError(f"Shape mismatch in mapd: {pm.shape} vs {pk.shape}.")
    mask = np.isfinite(pm) & np.isfinite(pk)
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs(pm[mask] - pk[mask])))


def match_entropy_normalized(probs: Sequence[float] | np.ndarray) -> float:
    """Normalized Shannon entropy H(p) / ln(K) in [0.0, 1.0].

    - Uniform distribution [1/K, ..., 1/K] -> 1.0 (maximum uncertainty)
    - Deterministic distribution [1, 0, ..., 0] -> 0.0 (zero uncertainty)
    """
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2:
        return float("nan")
    if not np.all(np.isfinite(arr)) or np.any(arr < -1e-12):
        return float("nan")
    arr = np.maximum(arr, 0.0)
    total = float(np.sum(arr))
    if total <= 0.0:
        return float("nan")
    p = arr / total
    pos = p[p > 0.0]
    entropy = -float(np.sum(pos * np.log(pos)))
    norm = entropy / float(np.log(arr.size))
    return float(np.clip(norm, 0.0, 1.0))


def multiclass_log_loss(
    probs: np.ndarray,
    y_true: np.ndarray | Sequence,
    eps: float = 1e-15,
) -> float:
    """Multiclass log-loss for canonical [H, D, A] probabilities."""
    p = np.asarray(probs, dtype=np.float64)
    y_oh = _encode_y_true_1x2(y_true, p.shape[0])
    valid = np.all(np.isfinite(p) & (p >= 0.0), axis=1) & (np.sum(p, axis=1) > 0.0)
    if not np.any(valid):
        return float("nan")
    pv = p[valid]
    pv = pv / np.sum(pv, axis=1, keepdims=True)
    pv = np.clip(pv, eps, 1.0 - eps)
    return float(-np.mean(np.sum(y_oh[valid] * np.log(pv), axis=1)))


def multiclass_brier_score(probs: np.ndarray, y_true: np.ndarray | Sequence) -> float:
    """Multiclass Brier score: mean over matches of sum_k (p_k - y_k)^2."""
    p = np.asarray(probs, dtype=np.float64)
    y_oh = _encode_y_true_1x2(y_true, p.shape[0])
    valid = np.all(np.isfinite(p) & (p >= 0.0), axis=1) & (np.sum(p, axis=1) > 0.0)
    if not np.any(valid):
        return float("nan")
    pv = p[valid] / np.sum(p[valid], axis=1, keepdims=True)
    return float(np.mean(np.sum((pv - y_oh[valid]) ** 2, axis=1)))


def expected_calibration_error(
    probs: np.ndarray,
    y_true: np.ndarray | Sequence,
    n_bins: int = 15,
) -> float:
    """Class-wise flattened Expected Calibration Error (ECE) over all (match, outcome) pairs."""
    p = np.asarray(probs, dtype=np.float64)
    y_oh = _encode_y_true_1x2(y_true, p.shape[0])
    valid = np.all(np.isfinite(p) & (p >= 0.0), axis=1) & (np.sum(p, axis=1) > 0.0)
    if not np.any(valid):
        return float("nan")
    pv = (p[valid] / np.sum(p[valid], axis=1, keepdims=True)).ravel()
    yv = y_oh[valid].ravel()
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = float(pv.size)
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (pv >= edges[b]) & (pv <= edges[b + 1])
        else:
            mask = (pv >= edges[b]) & (pv < edges[b + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n_total) * abs(float(np.mean(pv[mask])) - float(np.mean(yv[mask])))
    return float(ece)
