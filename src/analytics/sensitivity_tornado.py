"""Match-Level Sensitivity Analysis (Tornado Perturbation Engine).

Adapted conceptually from `PrediccionMundial` sensitivity analysis: perturbs
each core match lever by `±delta` (default `±15%`) — Home Attack, Home Defense,
Away Attack, Away Defense, Home Advantage, and Dixon-Coles `rho` — and returns
exact shifts in `P(1)`, `P(X)`, `P(2)` and total expected goals (`xG`), sorted
descending by impact magnitude for Tornado chart rendering in UI (Fase 35).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from src.models.poisson_baseline import dixon_coles_matrix_probs


POISSON_FEATURES = [
    "elo_diff_pre",
    "H_gf_ewm5",
    "H_ga_ewm5",
    "A_gf_ewm5",
    "A_ga_ewm5",
    "H_venue_ppg_ewm5",
    "A_venue_ppg_ewm5",
    "H_season_ppg_pre",
    "A_season_ppg_pre",
]


def _eval_dc_state(lam_h: float, lam_a: float, rho: float, max_goals: int = 6) -> dict[str, float]:
    lh = float(np.clip(lam_h, 0.10, 5.50))
    la = float(np.clip(lam_a, 0.10, 5.50))
    dc = dixon_coles_matrix_probs(np.array([lh]), np.array([la]), rho=float(rho), max_goals=max_goals)
    p1, px, p2 = dc["probs_1x2"][0]
    return {
        "p1": float(p1),
        "px": float(px),
        "p2": float(p2),
        "expected_goals": float(lh + la),
        "prob_over25": float(dc["prob_over25"][0]),
    }


def compute_match_tornado(
    poisson_model: Mapping[str, Any] | None,
    match_ctx: Mapping[str, Any],
    *,
    delta: float = 0.15,
    max_goals: int = 6,
) -> dict[str, Any]:
    """Compute ±delta Tornado sensitivity for a single match context.

    `match_ctx` may provide either:
      - pre-computed `lam_home`, `lam_away` (and optional `rho`, `home_adv_elo`), OR
      - the 9 `POISSON_FEATURES` evaluated through `poisson_model['model_home']` / `['model_away']`.
    """
    d = float(delta)
    if not (0.01 <= d <= 0.50):
        raise ValueError(f"delta must lie in [0.01, 0.50], got {d}")

    rho_base = float(
        match_ctx.get(
            "rho",
            poisson_model.get("dixon_coles_rho", -0.0886) if isinstance(poisson_model, Mapping) else -0.0886,
        )
    )
    home_adv_base = float(match_ctx.get("home_adv_elo", 65.0))

    if "lam_home" in match_ctx and "lam_away" in match_ctx:
        lam_h0 = float(match_ctx["lam_home"])
        lam_a0 = float(match_ctx["lam_away"])
        use_glm = False
    elif poisson_model is not None and all(k in match_ctx for k in POISSON_FEATURES):
        x0 = pd.DataFrame([{k: float(match_ctx[k]) for k in POISSON_FEATURES}])
        lam_h0 = float(poisson_model["model_home"].predict(x0)[0])
        lam_a0 = float(poisson_model["model_away"].predict(x0)[0])
        use_glm = True
    else:
        raise ValueError("match_ctx must supply either ('lam_home', 'lam_away') or all 9 POISSON_FEATURES with poisson_model.")

    base = _eval_dc_state(lam_h0, lam_a0, rho_base, max_goals=max_goals)

    # Home advantage sensitivity: ±delta shift in home_adv_elo (~ ±10 Elo pts at default 65*0.15)
    # Using empirical Elo->goal-rate elasticity (~0.0022 log-goals per Elo pt) when direct lambdas used
    elo_shift = max(10.0, abs(home_adv_base) * d)
    if use_glm and poisson_model is not None:
        x_hi = pd.DataFrame([{k: float(match_ctx[k]) + (elo_shift if k == "elo_diff_pre" else 0.0) for k in POISSON_FEATURES}])
        x_lo = pd.DataFrame([{k: float(match_ctx[k]) - (elo_shift if k == "elo_diff_pre" else 0.0) for k in POISSON_FEATURES}])
        ha_hi = _eval_dc_state(float(poisson_model["model_home"].predict(x_hi)[0]), float(poisson_model["model_away"].predict(x_hi)[0]), rho_base, max_goals)
        ha_lo = _eval_dc_state(float(poisson_model["model_home"].predict(x_lo)[0]), float(poisson_model["model_away"].predict(x_lo)[0]), rho_base, max_goals)
    else:
        fac = float(np.exp(0.0022 * elo_shift))
        ha_hi = _eval_dc_state(lam_h0 * fac, lam_a0 / fac, rho_base, max_goals)
        ha_lo = _eval_dc_state(lam_h0 / fac, lam_a0 * fac, rho_base, max_goals)

    # Stronger defense REDUCES opponent expected goals: +delta defense -> opponent lambda / (1 + d)
    lever_states = [
        (
            "home_attack",
            "Ataque Local",
            "Home Attack",
            _eval_dc_state(lam_h0 * (1.0 + d), lam_a0, rho_base, max_goals),
            _eval_dc_state(lam_h0 * (1.0 - d), lam_a0, rho_base, max_goals),
        ),
        (
            "home_defense",
            "Defensa Local",
            "Home Defense",
            _eval_dc_state(lam_h0, lam_a0 / (1.0 + d), rho_base, max_goals),
            _eval_dc_state(lam_h0, lam_a0 / (1.0 - d), rho_base, max_goals),
        ),
        (
            "away_attack",
            "Ataque Visitante",
            "Away Attack",
            _eval_dc_state(lam_h0, lam_a0 * (1.0 + d), rho_base, max_goals),
            _eval_dc_state(lam_h0, lam_a0 * (1.0 - d), rho_base, max_goals),
        ),
        (
            "away_defense",
            "Defensa Visitante",
            "Away Defense",
            _eval_dc_state(lam_h0 / (1.0 + d), lam_a0, rho_base, max_goals),
            _eval_dc_state(lam_h0 / (1.0 - d), lam_a0, rho_base, max_goals),
        ),
        (
            "home_adv",
            "Ventaja Localía",
            "Home Advantage",
            ha_hi,
            ha_lo,
        ),
        (
            "dixon_coles_rho",
            "Correlación Empates (ρ)",
            "Low-Score Correlation (ρ)",
            _eval_dc_state(lam_h0, lam_a0, rho_base * (1.0 + d), max_goals),
            _eval_dc_state(lam_h0, lam_a0, rho_base * (1.0 - d), max_goals),
        ),
    ]

    bars: list[dict[str, Any]] = []
    for key, lbl_es, lbl_en, st_plus, st_minus in lever_states:
        dp1_p = st_plus["p1"] - base["p1"]
        dp1_m = st_minus["p1"] - base["p1"]
        dpx_p = st_plus["px"] - base["px"]
        dpx_m = st_minus["px"] - base["px"]
        dp2_p = st_plus["p2"] - base["p2"]
        dp2_m = st_minus["p2"] - base["p2"]
        dxg_p = st_plus["expected_goals"] - base["expected_goals"]
        dxg_m = st_minus["expected_goals"] - base["expected_goals"]
        swing = max(abs(dp1_p), abs(dp1_m), abs(dp2_p), abs(dp2_m))
        bars.append(
            {
                "lever": key,
                "label_es": lbl_es,
                "label_en": lbl_en,
                "delta_pct": round(d * 100.0, 1),
                "plus_delta_p1": round(dp1_p, 5),
                "minus_delta_p1": round(dp1_m, 5),
                "plus_delta_px": round(dpx_p, 5),
                "minus_delta_px": round(dpx_m, 5),
                "plus_delta_p2": round(dp2_p, 5),
                "minus_delta_p2": round(dp2_m, 5),
                "plus_delta_xg": round(dxg_p, 4),
                "minus_delta_xg": round(dxg_m, 4),
                "max_prob_swing": round(swing, 5),
            }
        )

    bars.sort(key=lambda r: -r["max_prob_swing"])
    return {
        "delta": d,
        "base": {k: round(v, 5) for k, v in base.items()},
        "levers": bars,
    }
