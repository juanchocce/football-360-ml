"""Exact Neutral-Venue Symmetrization for 1X2 Match Forecasting.

Adapted from `prediccion-mundial-2026`: eliminates arbitrary home/away slot
asymmetry on neutral grounds (World Cup, Finals, Neutral Playoffs) by
evaluating both `(A vs B)` and `(B vs A swapped)` and averaging:
    P(A) = (P1_H + P2_A) / 2
    P(X) = (P1_D + P2_D) / 2
    P(B) = (P1_A + P2_H) / 2

Guarantees exact numerical symmetry `|P(A vs B)[0] - P(B vs A)[2]| < 1e-12`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np


def swap_home_away_features(
    feat_row: Mapping[str, Any],
    swap_pairs: list[tuple[str, str]] | None = None,
    negate_keys: list[str] | None = None,
) -> dict[str, Any]:
    """Swap paired Home/Away feature keys and negate antisymmetric difference features."""
    swapped = dict(feat_row)
    keys = set(swapped.keys())

    if swap_pairs is not None:
        pairs = swap_pairs
    else:
        pairs = []
        visited: set[str] = set()
        for k in sorted(keys):
            if k in visited:
                continue
            cand = None
            if k.startswith("H_") and ("A_" + k[2:]) in keys:
                cand = "A_" + k[2:]
            elif k.startswith("home_") and ("away_" + k[5:]) in keys:
                cand = "away_" + k[5:]
            elif "_home" in k and k.replace("_home", "_away") in keys:
                cand = k.replace("_home", "_away")
            if cand is not None and cand != k:
                pairs.append((k, cand))
                visited.add(k)
                visited.add(cand)

    for k_h, k_a in pairs:
        if k_h in swapped and k_a in swapped:
            swapped[k_h], swapped[k_a] = swapped[k_a], swapped[k_h]

    neg_set = set(negate_keys) if negate_keys is not None else {
        k for k in keys if "diff" in k.lower() and isinstance(swapped.get(k), (int, float, np.number))
    }
    for nk in neg_set:
        val = swapped.get(nk)
        if val is not None and isinstance(val, (int, float, np.number)) and np.isfinite(float(val)):
            swapped[nk] = -float(val)

    return swapped


def predict_neutral_symmetric(
    predict_fn: Callable[[dict[str, Any]], np.ndarray | list[float] | tuple[float, float, float]],
    feat_row: Mapping[str, Any],
    *,
    swap_pairs: list[tuple[str, str]] | None = None,
    negate_keys: list[str] | None = None,
) -> np.ndarray:
    """Return exact neutral-venue symmetrized [P(A wins), P(Draw), P(B wins)]."""
    fwd = dict(feat_row)
    rev = swap_home_away_features(feat_row, swap_pairs=swap_pairs, negate_keys=negate_keys)

    p1 = np.asarray(predict_fn(fwd), dtype=np.float64).ravel()
    p2 = np.asarray(predict_fn(rev), dtype=np.float64).ravel()
    if p1.size != 3 or p2.size != 3:
        raise ValueError(f"predict_fn must return 3 probabilities [H, D, A], got {p1.size} and {p2.size}.")

    p1 = p1 / float(np.sum(p1))
    p2 = p2 / float(np.sum(p2))

    sym = np.array(
        [
            0.5 * (p1[0] + p2[2]),
            0.5 * (p1[1] + p2[1]),
            0.5 * (p1[2] + p2[0]),
        ],
        dtype=np.float64,
    )
    sym = sym / float(np.sum(sym))
    return sym
