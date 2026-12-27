"""Risk-controlled value betting gates and simultaneous multi-match Kelly staking.

Combines:
  1. Value Sanity Gates (adapted from `football-prediction-bot` value detector):
     filters out noise edges (< 5%), suspicious model errors (> 30%), thin/extreme
     odds outside [1.10, 20.0], and extreme probabilities outside [2%, 98%].
  2. Simultaneous Multi-Match Fractional Kelly via `scipy.optimize.minimize(..., method='SLSQP')`
     (adapted from MIT-licensed `penaltyblog/betting/kelly.py`) with strict
     per-bet cap (`max_single_stake`) and per-slate exposure cap (`max_slate_exposure`).
  3. Portfolio risk telemetry (`total_exposure`, `expected_log_growth`, `expected_ev`,
     `sharpe_ratio`, `var_95`, `max_possible_loss`) and chronological slate backtest.

Zero external dependencies beyond `numpy`, `scipy`, and `pandas`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src.models.devig import devig_matrix


@dataclass(frozen=True)
class ValueSanityConfig:
    """Configuration for value sanity gates and simultaneous slate Kelly sizing."""

    min_edge: float = 0.05
    max_edge: float = 0.30
    min_odds: float = 1.10
    max_odds: float = 20.0
    min_prob: float = 0.02
    max_prob: float = 0.98
    kelly_fraction: float = 0.25
    max_single_stake: float = 0.02
    max_slate_exposure: float = 0.12


def apply_value_sanity_gates(
    p_model: float,
    odds: float,
    p_market_devig: float,
    cfg: ValueSanityConfig | None = None,
) -> dict[str, Any]:
    """Evaluate a candidate value bet against sanity gates before staking.

    Rejection reasons:
      - `INVALID_INPUT`: NaN/inf, odds <= 1.0, or probabilities outside [0, 1]
      - `ODDS_OUT_OF_RANGE`: odds outside [cfg.min_odds, cfg.max_odds]
      - `PROB_EXTREME`: p_model outside [cfg.min_prob, cfg.max_prob]
      - `EDGE_TOO_LOW`: edge < cfg.min_edge or expected value <= 0
      - `EDGE_SUSPICIOUS_HIGH`: edge > cfg.max_edge (likely model/data error)
    """
    c = cfg or ValueSanityConfig()
    pm = float(p_model)
    od = float(odds)
    pk = float(p_market_devig)

    if (
        not (np.isfinite(pm) and np.isfinite(od) and np.isfinite(pk))
        or od <= 1.0
        or pm < 0.0
        or pm > 1.0
        or pk < 0.0
        or pk > 1.0
    ):
        return {
            "eligible": False,
            "rejection_reason": "INVALID_INPUT",
            "edge": float("nan"),
            "ev": float("nan"),
            "raw_kelly": 0.0,
            "capped_kelly": 0.0,
        }

    edge = pm - pk
    ev = pm * od - 1.0
    raw_kelly = max(0.0, ev / (od - 1.0))
    capped_kelly = min(c.max_single_stake, c.kelly_fraction * raw_kelly)

    if od < c.min_odds or od > c.max_odds:
        reason: str | None = "ODDS_OUT_OF_RANGE"
    elif pm < c.min_prob or pm > c.max_prob:
        reason = "PROB_EXTREME"
    elif edge < c.min_edge or ev <= 0.0:
        reason = "EDGE_TOO_LOW"
    elif edge > c.max_edge:
        reason = "EDGE_SUSPICIOUS_HIGH"
    else:
        reason = None

    return {
        "eligible": reason is None,
        "rejection_reason": reason,
        "edge": float(edge),
        "ev": float(ev),
        "raw_kelly": float(raw_kelly),
        "capped_kelly": float(capped_kelly if reason is None else 0.0),
    }


def _independent_fractional_kelly_fallback(
    probs: np.ndarray,
    odds: np.ndarray,
    cfg: ValueSanityConfig,
) -> np.ndarray:
    """Conservative fallback: independent fractional Kelly clipped and scaled to slate cap."""
    b = odds - 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.where((b > 0.0) & np.isfinite(probs) & np.isfinite(odds), (probs * odds - 1.0) / b, 0.0)
    stakes = np.clip(cfg.kelly_fraction * np.maximum(raw, 0.0), 0.0, cfg.max_single_stake)
    total = float(np.sum(stakes))
    if total > cfg.max_slate_exposure and total > 0.0:
        stakes = stakes * (cfg.max_slate_exposure / total)
    return stakes


def _build_outcome_scenarios(
    probs: np.ndarray,
    odds: np.ndarray,
    max_exact_events: int = 12,
    mc_samples: int = 8192,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Build (returns_matrix, scenario_weights, mode) for independent simultaneous matches.

    For m <= max_exact_events (2^12 = 4096 states), enumerates the exact binary
    state space. For m > max_exact_events, uses deterministic fixed-seed
    stratified-style independent Bernoulli Monte Carlo draws.
    """
    m = probs.size
    b = odds - 1.0
    if m <= max_exact_events:
        n_states = 1 << m
        state_idx = np.arange(n_states, dtype=np.uint32)[:, None]
        bits = ((state_idx >> np.arange(m, dtype=np.uint32)[None, :]) & 1).astype(np.float64)
        # Per-state returns: +b_i on win, -1 on loss
        returns = bits * b[None, :] - (1.0 - bits)
        # Exact state probabilities assuming independent matches
        win_p = np.where(bits == 1.0, probs[None, :], 1.0 - probs[None, :])
        weights = np.prod(win_p, axis=1)
        weights = weights / np.sum(weights)
        return returns, weights, "exact"

    rng = np.random.default_rng(seed)
    u = rng.random((mc_samples, m))
    wins = (u < probs[None, :]).astype(np.float64)
    returns = wins * b[None, :] - (1.0 - wins)
    weights = np.full(mc_samples, 1.0 / mc_samples, dtype=np.float64)
    return returns, weights, "mc_fixed_seed"


def compute_portfolio_risk_metrics(
    stakes: Sequence[float] | np.ndarray,
    probs: Sequence[float] | np.ndarray,
    odds: Sequence[float] | np.ndarray,
    *,
    max_exact_events: int = 12,
    mc_samples: int = 20000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute portfolio-level risk metrics for a simultaneous slate of bets.

    Returns:
      - `total_exposure`: sum of stakes as fraction of bankroll
      - `expected_log_growth`: E[ln(1 + R)]
      - `expected_ev`: E[R] = sum_i f_i * (p_i * O_i - 1)
      - `sharpe_ratio`: E[R] / Std(R) (0.0 if Std(R) == 0)
      - `var_95`: 95% Value-at-Risk as positive bankroll loss fraction
      - `max_possible_loss`: worst-case loss fraction (= total_exposure for non-negative stakes)
    """
    f = np.asarray(stakes, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    o = np.asarray(odds, dtype=np.float64)

    if f.size == 0 or not (f.shape == p.shape == o.shape):
        return {
            "total_exposure": 0.0,
            "expected_log_growth": 0.0,
            "expected_ev": 0.0,
            "sharpe_ratio": 0.0,
            "var_95": 0.0,
            "max_possible_loss": 0.0,
        }

    f = np.maximum(np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    total_exposure = float(np.sum(f))
    if total_exposure <= 1e-15:
        return {
            "total_exposure": 0.0,
            "expected_log_growth": 0.0,
            "expected_ev": 0.0,
            "sharpe_ratio": 0.0,
            "var_95": 0.0,
            "max_possible_loss": 0.0,
        }

    # Restrict scenario evaluation to strictly positive stakes for speed and exactness
    active = f > 1e-12
    fa, pa, oa = f[active], p[active], o[active]

    # Analytic mean and variance for independent bets
    ev_per_bet = pa * oa - 1.0
    expected_ev = float(np.sum(fa * ev_per_bet))
    var_per_bet = (fa * oa) ** 2 * pa * (1.0 - pa)
    std_ret = float(np.sqrt(np.sum(var_per_bet)))
    sharpe = float(expected_ev / std_ret) if std_ret > 1e-12 else 0.0

    returns_mat, weights, _ = _build_outcome_scenarios(
        pa, oa, max_exact_events=max_exact_events, mc_samples=mc_samples, seed=seed
    )
    port_ret = returns_mat @ fa
    wealth = np.maximum(1.0 + port_ret, 1e-15)
    expected_log_growth = float(np.sum(weights * np.log(wealth)))

    # Weighted 5th percentile of portfolio returns -> VaR 95% as positive loss
    order_idx = np.argsort(port_ret)
    sorted_ret = port_ret[order_idx]
    cum_w = np.cumsum(weights[order_idx])
    q05_idx = int(np.searchsorted(cum_w, 0.05, side="left"))
    q05_idx = min(q05_idx, sorted_ret.size - 1)
    q05 = float(sorted_ret[q05_idx])
    var_95 = float(max(0.0, -q05))

    return {
        "total_exposure": total_exposure,
        "expected_log_growth": expected_log_growth,
        "expected_ev": expected_ev,
        "sharpe_ratio": sharpe,
        "var_95": var_95,
        "max_possible_loss": total_exposure,
    }


def multiple_simultaneous_kelly(
    outcomes_probs: Sequence[float] | np.ndarray,
    odds: Sequence[float] | np.ndarray,
    cfg: ValueSanityConfig | None = None,
    *,
    max_exact_events: int = 12,
    mc_samples: int = 8192,
    seed: int = 42,
) -> dict[str, Any]:
    """Optimize simultaneous multi-match fractional Kelly stakes using SLSQP.

    Maximizes expected fractional log-utility:
        U(f) = E[ ln(1 + (1 / kelly_fraction) * R @ f) ]
    subject to:
        0 <= f_i <= cfg.max_single_stake   for all i
        sum_i f_i <= cfg.max_slate_exposure

    Notice that maximizing E[ln(1 + (1/lambda) * R @ f)] yields exact
    `lambda`-fractional Kelly for a single bet and exact joint risk-averse
    simultaneous allocation across concurrent matches without over-betting
    correlated slate exposure. Falls back cleanly to scaled independent
    fractional Kelly if SLSQP fails to converge.
    """
    c = cfg or ValueSanityConfig()
    p = np.asarray(outcomes_probs, dtype=np.float64)
    o = np.asarray(odds, dtype=np.float64)

    if p.ndim != 1 or o.ndim != 1 or p.size != o.size:
        raise ValueError(f"outcomes_probs and odds must be 1D arrays of equal length, got {p.shape} vs {o.shape}.")

    n = p.size
    if n == 0:
        return {
            "stakes": np.zeros(0, dtype=np.float64),
            "total_exposure": 0.0,
            "converged": True,
            "fallback_triggered": False,
            "scenario_mode": "empty",
            "risk_metrics": compute_portfolio_risk_metrics([], [], []),
        }

    valid_mask = np.isfinite(p) & np.isfinite(o) & (p > 0.0) & (p < 1.0) & (o > 1.0) & (p * o > 1.0)
    stakes_full = np.zeros(n, dtype=np.float64)
    if not np.any(valid_mask) or c.kelly_fraction <= 0.0 or c.max_single_stake <= 0.0 or c.max_slate_exposure <= 0.0:
        return {
            "stakes": stakes_full,
            "total_exposure": 0.0,
            "converged": True,
            "fallback_triggered": False,
            "scenario_mode": "no_positive_ev",
            "risk_metrics": compute_portfolio_risk_metrics(stakes_full, np.nan_to_num(p), np.nan_to_num(o, nan=1.01)),
        }

    idx_active = np.where(valid_mask)[0]
    pa = p[idx_active]
    oa = o[idx_active]
    m = pa.size
    lam = float(c.kelly_fraction)
    # Effective cap inside log(1 + R @ (f/lam)) must stay strictly < 0.99 to keep wealth > 0
    max_sum_safe = min(c.max_slate_exposure, 0.95 * lam)
    max_single_safe = min(c.max_single_stake, max_sum_safe)

    # For very large slates (> 25 positive-EV bets), optimize in priority batches of 12
    # sorted by expected value to keep SLSQP deterministic, fast, and exact.
    fallback_triggered = False
    converged = True
    scenario_mode = "exact"

    if m > 25:
        order_ev = np.argsort(-(pa * oa - 1.0))
        remaining_cap = max_sum_safe
        alloc_active = np.zeros(m, dtype=np.float64)
        for start in range(0, m, 12):
            if remaining_cap <= 1e-9:
                break
            batch_idx = order_ev[start : start + 12]
            batch_cfg = ValueSanityConfig(
                min_edge=c.min_edge,
                max_edge=c.max_edge,
                min_odds=c.min_odds,
                max_odds=c.max_odds,
                min_prob=c.min_prob,
                max_prob=c.max_prob,
                kelly_fraction=c.kelly_fraction,
                max_single_stake=min(max_single_safe, remaining_cap),
                max_slate_exposure=remaining_cap,
            )
            sub_res = multiple_simultaneous_kelly(
                pa[batch_idx],
                oa[batch_idx],
                batch_cfg,
                max_exact_events=max_exact_events,
                mc_samples=mc_samples,
                seed=seed + start,
            )
            alloc_active[batch_idx] = sub_res["stakes"]
            remaining_cap = max(0.0, remaining_cap - float(np.sum(sub_res["stakes"])))
            fallback_triggered = fallback_triggered or bool(sub_res["fallback_triggered"])
            converged = converged and bool(sub_res["converged"])
        scenario_mode = "batched_exact"
        stakes_full[idx_active] = alloc_active
    else:
        returns_mat, weights, scenario_mode = _build_outcome_scenarios(
            pa, oa, max_exact_events=max_exact_events, mc_samples=mc_samples, seed=seed
        )
        inv_lam = 1.0 / lam

        def neg_expected_log_utility(f_vec: np.ndarray) -> float:
            wealth = 1.0 + inv_lam * (returns_mat @ f_vec)
            if np.any(wealth <= 1e-12):
                return 1e9
            return -float(np.sum(weights * np.log(wealth)))

        def neg_grad(f_vec: np.ndarray) -> np.ndarray:
            wealth = 1.0 + inv_lam * (returns_mat @ f_vec)
            if np.any(wealth <= 1e-12):
                return np.zeros_like(f_vec)
            coeff = weights / wealth
            return -inv_lam * (returns_mat.T @ coeff)

        x0 = _independent_fractional_kelly_fallback(
            pa,
            oa,
            ValueSanityConfig(
                kelly_fraction=c.kelly_fraction,
                max_single_stake=max_single_safe,
                max_slate_exposure=max_sum_safe,
            ),
        )
        # Slightly shrink initial guess so it starts strictly inside feasible interior
        x0 = np.clip(x0 * 0.85, 0.0, max_single_safe)
        bounds = [(0.0, max_single_safe) for _ in range(m)]
        constraints = [
            {
                "type": "ineq",
                "fun": lambda f_vec: max_sum_safe - float(np.sum(f_vec)),
                "jac": lambda f_vec: -np.ones(m, dtype=np.float64),
            }
        ]

        res = minimize(
            neg_expected_log_utility,
            x0=x0,
            jac=neg_grad,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-10, "maxiter": 250, "disp": False},
        )

        if res.success and np.all(np.isfinite(res.x)):
            opt_stakes = np.clip(res.x, 0.0, max_single_safe)
            total_opt = float(np.sum(opt_stakes))
            if total_opt > max_sum_safe + 1e-12:
                opt_stakes = opt_stakes * (max_sum_safe / total_opt)
            stakes_full[idx_active] = opt_stakes
            converged = True
            fallback_triggered = False
        else:
            stakes_full[idx_active] = _independent_fractional_kelly_fallback(pa, oa, c)
            converged = False
            fallback_triggered = True

    # Final hard invariants
    stakes_full = np.clip(stakes_full, 0.0, c.max_single_stake)
    total_exp = float(np.sum(stakes_full))
    if total_exp > c.max_slate_exposure + 1e-12:
        stakes_full = stakes_full * (c.max_slate_exposure / total_exp)
        total_exp = float(np.sum(stakes_full))

    risk_metrics = compute_portfolio_risk_metrics(
        stakes_full,
        np.where(valid_mask, p, 0.5),
        np.where(valid_mask, o, 2.0),
        max_exact_events=max_exact_events,
        mc_samples=max(mc_samples, 10000),
        seed=seed,
    )

    return {
        "stakes": stakes_full,
        "total_exposure": total_exp,
        "converged": converged,
        "fallback_triggered": fallback_triggered,
        "scenario_mode": scenario_mode,
        "risk_metrics": risk_metrics,
    }


def _simulate_bankroll_strategy(
    df_eval: pd.DataFrame,
    strategy: str,
    cfg: ValueSanityConfig,
    require_public_bias: bool = False,
) -> dict[str, Any]:
    """Run chronological daily-slate bankroll simulation for a staking strategy."""
    bankroll = 1.0
    peak = 1.0
    max_dd = 0.0
    total_staked = 0.0
    total_pnl = 0.0
    n_bets = 0
    n_wins = 0
    n_slates = 0
    n_rejected_sanity = 0
    rejection_counts: dict[str, int] = {}
    daily_returns: list[float] = []
    slate_exposures: list[float] = []
    clv_values: list[float] = []

    outcomes = ("H", "D", "A")
    # Group chronologically by match_date (simultaneous daily slate)
    for _, grp in df_eval.groupby("match_date", sort=True):
        cand_probs: list[float] = []
        cand_odds: list[float] = []
        cand_won: list[bool] = []
        cand_clv: list[float] = []
        cand_edges: list[float] = []

        for row in grp.itertuples(index=False):
            # Pick best single outcome per match (avoid mutually exclusive multi-bets on same match)
            best_choice: tuple[float, float, float, bool, float] | None = None
            for idx_out, out_code in enumerate(outcomes):
                pm = float(getattr(row, f"p_model_{out_code}"))
                pk_open_mult = float(getattr(row, f"p_open_mult_{out_code}"))
                pk_open_shin = float(getattr(row, f"p_open_shin_{out_code}"))
                pk_close = float(getattr(row, f"p_close_{out_code}"))
                od = float(getattr(row, f"odds_open_{out_code}"))
                pb = float(getattr(row, f"public_bias_{out_code}"))

                if require_public_bias and not (np.isfinite(pb) and pb > 0.0):
                    continue
                if not (np.isfinite(pm) and np.isfinite(od) and od > 1.0):
                    continue

                if strategy == "kelly_0_25x_sanity_simultaneous":
                    gate = apply_value_sanity_gates(pm, od, pk_open_shin, cfg)
                    if not gate["eligible"]:
                        reason = str(gate["rejection_reason"])
                        if reason != "EDGE_TOO_LOW":
                            n_rejected_sanity += 1
                            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
                        continue
                    edge = gate["edge"]
                else:
                    edge = pm - pk_open_mult
                    ev = pm * od - 1.0
                    if edge < cfg.min_edge or ev <= 0.0:
                        continue

                if best_choice is None or edge > best_choice[0]:
                    won = str(row.ftr) == out_code
                    clv = (pk_close - pk_open_mult) if np.isfinite(pk_close) else float("nan")
                    best_choice = (edge, pm, od, won, clv)

            if best_choice is not None:
                edge, pm, od, won, clv = best_choice
                cand_edges.append(edge)
                cand_probs.append(pm)
                cand_odds.append(od)
                cand_won.append(won)
                cand_clv.append(clv)

        if not cand_probs:
            continue

        p_arr = np.asarray(cand_probs, dtype=np.float64)
        o_arr = np.asarray(cand_odds, dtype=np.float64)

        if strategy == "kelly_1_0x":
            raw_k = np.maximum((p_arr * o_arr - 1.0) / (o_arr - 1.0), 0.0)
            # Full Kelly 1.0x (only prevent instantaneous sum > 0.99 bankruptcy arithmetic)
            s_tot = float(np.sum(raw_k))
            stakes = raw_k * (0.95 / s_tot) if s_tot > 0.95 else raw_k
        elif strategy == "kelly_0_25x_cap2pct":
            raw_k = np.maximum((p_arr * o_arr - 1.0) / (o_arr - 1.0), 0.0)
            stakes = np.clip(cfg.kelly_fraction * raw_k, 0.0, cfg.max_single_stake)
            s_tot = float(np.sum(stakes))
            if s_tot > 0.95:
                stakes = stakes * (0.95 / s_tot)
        elif strategy == "kelly_0_25x_sanity_simultaneous":
            res_k = multiple_simultaneous_kelly(p_arr, o_arr, cfg)
            stakes = res_k["stakes"]
        else:
            raise ValueError(f"Unknown strategy {strategy!r}")

        active_mask = stakes > 1e-9
        if not np.any(active_mask):
            continue

        n_slates += 1
        slate_exp = float(np.sum(stakes[active_mask]))
        slate_exposures.append(slate_exp)

        slate_pnl_frac = 0.0
        for f_i, o_i, won_i, clv_i in zip(
            stakes[active_mask],
            o_arr[active_mask],
            np.asarray(cand_won)[active_mask],
            np.asarray(cand_clv)[active_mask],
        ):
            bet_amt = bankroll * float(f_i)
            total_staked += bet_amt
            pnl = bet_amt * (float(o_i) - 1.0) if bool(won_i) else -bet_amt
            total_pnl += pnl
            slate_pnl_frac += float(f_i) * (float(o_i) - 1.0) if bool(won_i) else -float(f_i)
            n_bets += 1
            if bool(won_i):
                n_wins += 1
            if np.isfinite(clv_i):
                clv_values.append(float(clv_i))

        bankroll = max(1e-6, bankroll * (1.0 + slate_pnl_frac))
        daily_returns.append(slate_pnl_frac)
        peak = max(peak, bankroll)
        dd = (peak - bankroll) / peak if peak > 0.0 else 0.0
        max_dd = max(max_dd, dd)

    ret_arr = np.asarray(daily_returns, dtype=np.float64)
    sharpe_daily = (
        float(np.mean(ret_arr) / np.std(ret_arr, ddof=1))
        if ret_arr.size >= 2 and float(np.std(ret_arr, ddof=1)) > 1e-12
        else 0.0
    )
    var95_daily = float(max(0.0, -np.percentile(ret_arr, 5))) if ret_arr.size > 0 else 0.0
    roi_turnover = float(total_pnl / total_staked) if total_staked > 0.0 else 0.0

    return {
        "strategy": strategy,
        "require_public_bias": bool(require_public_bias),
        "n_bets": int(n_bets),
        "n_slates": int(n_slates),
        "win_rate": round(float(n_wins / n_bets), 5) if n_bets > 0 else 0.0,
        "final_bankroll": round(float(bankroll), 5),
        "bankroll_return_pct": round(float((bankroll - 1.0) * 100.0), 3),
        "roi_on_turnover_pct": round(float(roi_turnover * 100.0), 3),
        "max_drawdown_pct": round(float(max_dd * 100.0), 3),
        "daily_sharpe": round(sharpe_daily, 4),
        "daily_var_95_pct": round(var95_daily * 100.0, 3),
        "avg_slate_exposure_pct": round(float(np.mean(slate_exposures) * 100.0), 3) if slate_exposures else 0.0,
        "max_slate_exposure_pct": round(float(np.max(slate_exposures) * 100.0), 3) if slate_exposures else 0.0,
        "mean_clv_pp": round(float(np.mean(clv_values) * 100.0), 4) if clv_values else None,
        "n_rejected_non_edge_sanity": int(n_rejected_sanity),
        "sanity_rejections": rejection_counts,
    }


def backtest_risk_v71(
    df_matches: pd.DataFrame,
    cfg: ValueSanityConfig | None = None,
    *,
    model_prefix: str = "lgbm_hybrid_prob",
) -> dict[str, Any]:
    """Compare Kelly 1.0x vs Kelly 0.25x cap 2% vs Kelly 0.25x + Sanity Gates + Simultaneous Cap.

    Expects `df_matches` with:
      - `match_date`, `ftr`
      - `{model_prefix}_H/D/A`
      - `prob_open_H/D/A`, `overround_open`
      - `prob_close_H/D/A`
      - optional `public_bias_H/D/A`
    """
    c = cfg or ValueSanityConfig()
    req = [
        "match_date",
        "ftr",
        f"{model_prefix}_H",
        f"{model_prefix}_D",
        f"{model_prefix}_A",
        "prob_open_H",
        "prob_open_D",
        "prob_open_A",
        "overround_open",
    ]
    missing = [col for col in req if col not in df_matches.columns]
    if missing:
        raise ValueError(f"backtest_risk_v71 missing required columns: {missing}")

    work = df_matches.copy()
    mask = (
        work["ftr"].isin(["H", "D", "A"])
        & work["overround_open"].notna()
        & (work["overround_open"] > 1.0)
        & work["prob_open_H"].notna()
        & work["prob_open_D"].notna()
        & work["prob_open_A"].notna()
        & work[f"{model_prefix}_H"].notna()
        & work[f"{model_prefix}_D"].notna()
        & work[f"{model_prefix}_A"].notna()
    )
    work = work.loc[mask].sort_values(["match_date"]).reset_index(drop=True)

    # Reconstruct raw decimal opening odds from multiplicatively-devigged probs * overround_open
    open_probs = work[["prob_open_H", "prob_open_D", "prob_open_A"]].to_numpy(dtype=np.float64)
    ovr_open = work["overround_open"].to_numpy(dtype=np.float64)[:, None]
    raw_inv = open_probs * ovr_open
    with np.errstate(divide="ignore", invalid="ignore"):
        odds_open = np.where(raw_inv > 0.0, 1.0 / raw_inv, np.nan)

    shin_open, shin_fb = devig_matrix(odds_open, method="shin")

    eval_df = pd.DataFrame(
        {
            "match_date": pd.to_datetime(work["match_date"]).dt.strftime("%Y-%m-%d"),
            "ftr": work["ftr"].astype(str),
            "p_model_H": work[f"{model_prefix}_H"].to_numpy(dtype=np.float64),
            "p_model_D": work[f"{model_prefix}_D"].to_numpy(dtype=np.float64),
            "p_model_A": work[f"{model_prefix}_A"].to_numpy(dtype=np.float64),
            "p_open_mult_H": open_probs[:, 0],
            "p_open_mult_D": open_probs[:, 1],
            "p_open_mult_A": open_probs[:, 2],
            "p_open_shin_H": shin_open[:, 0],
            "p_open_shin_D": shin_open[:, 1],
            "p_open_shin_A": shin_open[:, 2],
            "odds_open_H": odds_open[:, 0],
            "odds_open_D": odds_open[:, 1],
            "odds_open_A": odds_open[:, 2],
            "p_close_H": work["prob_close_H"].to_numpy(dtype=np.float64) if "prob_close_H" in work.columns else np.nan,
            "p_close_D": work["prob_close_D"].to_numpy(dtype=np.float64) if "prob_close_D" in work.columns else np.nan,
            "p_close_A": work["prob_close_A"].to_numpy(dtype=np.float64) if "prob_close_A" in work.columns else np.nan,
            "public_bias_H": work["public_bias_H"].to_numpy(dtype=np.float64) if "public_bias_H" in work.columns else 1.0,
            "public_bias_D": work["public_bias_D"].to_numpy(dtype=np.float64) if "public_bias_D" in work.columns else 1.0,
            "public_bias_A": work["public_bias_A"].to_numpy(dtype=np.float64) if "public_bias_A" in work.columns else 1.0,
        }
    )

    strategies = (
        "kelly_1_0x",
        "kelly_0_25x_cap2pct",
        "kelly_0_25x_sanity_simultaneous",
    )

    all_edge_results = [
        _simulate_bankroll_strategy(eval_df, s, c, require_public_bias=False) for s in strategies
    ]
    public_bias_results = (
        [_simulate_bankroll_strategy(eval_df, s, c, require_public_bias=True) for s in strategies]
        if "public_bias_H" in work.columns
        else []
    )

    return {
        "n_evaluated_matches": int(len(eval_df)),
        "shin_open_fallbacks": int(shin_fb),
        "date_min": str(eval_df["match_date"].min()) if len(eval_df) else None,
        "date_max": str(eval_df["match_date"].max()) if len(eval_df) else None,
        "config": {
            "min_edge": c.min_edge,
            "max_edge": c.max_edge,
            "min_odds": c.min_odds,
            "max_odds": c.max_odds,
            "min_prob": c.min_prob,
            "max_prob": c.max_prob,
            "kelly_fraction": c.kelly_fraction,
            "max_single_stake": c.max_single_stake,
            "max_slate_exposure": c.max_slate_exposure,
        },
        "all_value_candidates": all_edge_results,
        "public_bias_filtered": public_bias_results,
    }
