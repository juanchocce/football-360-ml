"""Phase 32 (`v7.1.0`) unit & invariant tests for pure quant modules.

Covers:
  - `src/models/devig.py`: exact sum=1.0, monotonicity, favourite-longshot bias
    correction (Shin & Power penalize underdogs proportionally more than
    multiplicative), edge cases (<= 1.0, NaN/inf, overround <= 1.0, extreme
    underdogs 15.0+).
  - `src/models/prob_metrics.py`: canonical [H, D, A] RPS accuracy & order
    enforcement, market_skill_score, MAPD, match_entropy_normalized (uniform=1,
    deterministic=0).
  - `src/models/risk_staking.py`: Value Sanity Gates rejections (>30% edge,
    odds > 20, prob < 2%), simultaneous SLSQP Kelly bounds (`<= max_single_stake`,
    `<= max_slate_exposure`, non-negative), RiskMetrics invariants.
  - Non-invasive `compute_v71_quant_enrichment` adapter in
    `src/models/predict_upcoming_ranked.py`.
  - Phase 32 artifact & budget invariants (`data/processed/` max file < 50 MB,
    `app/assets/v71_devig_risk_audit.json` < 50 KB, zero new dependencies).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.devig import (
    VALID_DEVIG_METHODS,
    devig_compare,
    devig_logarithmic,
    devig_matrix,
    devig_multiplicative,
    devig_power,
    devig_shin,
)
from src.models.predict_upcoming_ranked import compute_v71_quant_enrichment
from src.models.prob_metrics import (
    mapd,
    market_skill_score,
    match_entropy_normalized,
    ranked_probability_score,
)
from src.models.risk_staking import (
    ValueSanityConfig,
    apply_value_sanity_gates,
    compute_portfolio_risk_metrics,
    multiple_simultaneous_kelly,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Devigging tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "odds",
    [
        [1.35, 5.20, 9.50],
        [1.90, 1.95],
        [2.40, 3.20, 3.10],
        [1.12, 9.00, 22.00],
        [1.06, 14.00, 45.00],
    ],
)
@pytest.mark.parametrize("method", VALID_DEVIG_METHODS)
def test_devig_sum_one_and_monotonicity(odds: list[float], method: str) -> None:
    res = devig_compare(odds, method=method)
    p = res["probs"]
    assert np.all(np.isfinite(p))
    assert np.all((p > 0.0) & (p < 1.0))
    assert abs(float(np.sum(p)) - 1.0) <= 1e-12
    assert res["overround"] > 1.0
    assert res["fallback_triggered"] is False
    assert res["method_used"] == method
    # Strict inverse monotonicity with decimal odds
    order_odds = np.argsort(odds)
    sorted_probs = p[order_odds]
    assert np.all(np.diff(sorted_probs) <= 1e-12)
    # Fair odds consistency
    assert np.allclose(res["fair_odds"], 1.0 / p, rtol=1e-12)


def test_devig_shin_and_power_penalize_underdog_more_than_multiplicative() -> None:
    # Classic skewed 1X2 market with favourite-longshot bias (~5.2% overround)
    odds = [1.30, 5.50, 10.00]
    p_mult = devig_multiplicative(odds)
    p_pow = devig_power(odds)
    p_shin = devig_shin(odds)
    p_log = devig_logarithmic(odds)

    # Underdog (index 2, odds=10.0) must get strictly LESS probability under Power & Shin than Multiplicative
    assert p_pow[2] < p_mult[2]
    assert p_shin[2] < p_mult[2]
    assert p_log[2] < p_mult[2]
    # Heavy favorite (index 0, odds=1.30) must get strictly MORE probability under Power & Shin
    assert p_pow[0] > p_mult[0]
    assert p_shin[0] > p_mult[0]
    assert p_log[0] > p_mult[0]

    # Relative proportional reduction on underdog > relative reduction on favorite
    raw_inv = 1.0 / np.asarray(odds, dtype=np.float64)
    for p_nl in (p_pow, p_shin):
        dog_drop_rel = (raw_inv[2] - p_nl[2]) / raw_inv[2]
        fav_drop_rel = (raw_inv[0] - p_nl[0]) / raw_inv[0]
        assert dog_drop_rel > fav_drop_rel


@pytest.mark.parametrize(
    "bad_odds",
    [
        [1.0, 2.5, 3.0],
        [0.95, 2.5, 3.0],
        [-1.5, 2.5, 3.0],
        [np.nan, 2.5, 3.0],
        [np.inf, 2.5, 3.0],
        [2.0],
    ],
)
@pytest.mark.parametrize("method", VALID_DEVIG_METHODS)
def test_devig_edge_cases_invalid_odds(bad_odds: list[float], method: str) -> None:
    res = devig_compare(bad_odds, method=method)
    assert res["method_used"] == "invalid"
    assert res["fallback_triggered"] is True
    assert np.isnan(res["overround"])
    assert np.all(np.isnan(res["probs"]))


def test_devig_edge_case_zero_or_negative_overround_falls_back_safely() -> None:
    # Arbitrage / zero-vig market: 1/2.1 + 1/2.1 = 0.9524 < 1.0
    arb_odds = [2.10, 2.10]
    for method in ("power", "shin", "logarithmic"):
        res = devig_compare(arb_odds, method=method)
        assert res["fallback_triggered"] is True
        assert res["method_used"] == "multiplicative"
        assert np.allclose(res["probs"], [0.5, 0.5], atol=1e-12)


def test_devig_matrix_consistency() -> None:
    mat = np.array([[1.50, 4.20, 6.50], [2.20, 3.30, 3.40], [1.0, 3.0, 4.0]])
    probs, fb = devig_matrix(mat, method="shin")
    assert probs.shape == (3, 3)
    assert fb == 1
    assert np.allclose(np.sum(probs[:2], axis=1), 1.0, atol=1e-12)
    assert np.all(np.isnan(probs[2]))


# ---------------------------------------------------------------------------
# 2. Probabilistic metrics tests
# ---------------------------------------------------------------------------

def test_ranked_probability_score_exact_and_ordinal() -> None:
    # Perfect prediction -> RPS = 0
    assert ranked_probability_score([1.0, 0.0, 0.0], ["H"]) == pytest.approx(0.0, abs=1e-12)
    assert ranked_probability_score([0.0, 1.0, 0.0], ["D"]) == pytest.approx(0.0, abs=1e-12)
    assert ranked_probability_score([0.0, 0.0, 1.0], ["A"]) == pytest.approx(0.0, abs=1e-12)

    # Worst-case opposite extreme (predict H=1 when A happens) -> RPS = 1.0
    assert ranked_probability_score([1.0, 0.0, 0.0], ["A"]) == pytest.approx(1.0, abs=1e-12)

    # Ordinal property: predicting Draw when Home wins (RPS=0.5) is penalized LESS than predicting Away when Home wins (RPS=1.0)
    rps_draw_err = ranked_probability_score([0.0, 1.0, 0.0], ["H"])
    rps_away_err = ranked_probability_score([0.0, 0.0, 1.0], ["H"])
    assert rps_draw_err == pytest.approx(0.5, abs=1e-12)
    assert rps_away_err == pytest.approx(1.0, abs=1e-12)
    assert rps_draw_err < rps_away_err

    # Canonical [1, X, 2] alias accepted; non-canonical order raises ValueError
    assert ranked_probability_score([0.5, 0.3, 0.2], ["1"], order=("1", "X", "2")) == pytest.approx(
        0.5 * ((0.5 - 1.0) ** 2 + (0.8 - 1.0) ** 2), abs=1e-12
    )
    with pytest.raises(ValueError):
        ranked_probability_score([0.5, 0.3, 0.2], ["H"], order=("H", "A", "D"))


def test_market_skill_score_mapd_and_entropy() -> None:
    assert market_skill_score(0.95, 1.00) == pytest.approx(0.05, abs=1e-12)
    assert market_skill_score(1.05, 1.00) == pytest.approx(-0.05, abs=1e-12)
    assert np.isnan(market_skill_score(0.95, 0.0))
    assert np.isnan(market_skill_score(0.95, -0.5))

    pm = np.array([[0.50, 0.30, 0.20], [0.20, 0.30, 0.50]])
    pk = np.array([[0.40, 0.30, 0.30], [0.25, 0.25, 0.50]])
    # abs diffs: [0.1, 0.0, 0.1, 0.05, 0.05, 0.0] -> mean = 0.3 / 6 = 0.05
    assert mapd(pm, pk) == pytest.approx(0.05, abs=1e-12)

    assert match_entropy_normalized([1 / 3, 1 / 3, 1 / 3]) == pytest.approx(1.0, abs=1e-12)
    assert match_entropy_normalized([1.0, 0.0, 0.0]) == pytest.approx(0.0, abs=1e-12)
    assert match_entropy_normalized([0.0, 1.0, 0.0]) == pytest.approx(0.0, abs=1e-12)
    mid_ent = match_entropy_normalized([0.60, 0.25, 0.15])
    assert 0.0 < mid_ent < 1.0


# ---------------------------------------------------------------------------
# 3. Value Sanity Gates & Simultaneous Kelly tests
# ---------------------------------------------------------------------------

def test_value_sanity_gates_blocks_extremes_and_accepts_clean_edge() -> None:
    cfg = ValueSanityConfig()

    # Valid clean edge (+8% edge, odds 2.10, prob 55%)
    ok = apply_value_sanity_gates(p_model=0.55, odds=2.10, p_market_devig=0.47, cfg=cfg)
    assert ok["eligible"] is True
    assert ok["rejection_reason"] is None
    assert 0.0 < ok["capped_kelly"] <= cfg.max_single_stake

    # Edge > 30% -> blocked as suspicious model error
    hi_edge = apply_value_sanity_gates(p_model=0.80, odds=2.20, p_market_devig=0.45, cfg=cfg)
    assert hi_edge["eligible"] is False
    assert hi_edge["rejection_reason"] == "EDGE_SUSPICIOUS_HIGH"

    # Odds > 20.0 -> blocked
    hi_odds = apply_value_sanity_gates(p_model=0.12, odds=25.0, p_market_devig=0.04, cfg=cfg)
    assert hi_odds["eligible"] is False
    assert hi_odds["rejection_reason"] == "ODDS_OUT_OF_RANGE"

    # Prob < 2% -> blocked
    lo_prob = apply_value_sanity_gates(p_model=0.015, odds=18.0, p_market_devig=0.005, cfg=cfg)
    assert lo_prob["eligible"] is False
    assert lo_prob["rejection_reason"] == "PROB_EXTREME"

    # Edge < 5% -> blocked
    lo_edge = apply_value_sanity_gates(p_model=0.52, odds=2.05, p_market_devig=0.49, cfg=cfg)
    assert lo_edge["eligible"] is False
    assert lo_edge["rejection_reason"] == "EDGE_TOO_LOW"


def test_multiple_simultaneous_kelly_respects_caps_and_nonnegativity() -> None:
    cfg = ValueSanityConfig(kelly_fraction=0.25, max_single_stake=0.02, max_slate_exposure=0.12)

    # 8 positive-EV simultaneous matches -> would sum > 0.12 uncapped (8 * 0.02 = 0.16)
    probs = [0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.58, 0.52]
    odds = [2.10, 2.25, 2.50, 2.75, 3.10, 3.50, 2.05, 2.30]
    res = multiple_simultaneous_kelly(probs, odds, cfg)
    stakes = res["stakes"]

    assert stakes.shape == (8,)
    assert np.all(stakes >= 0.0)
    assert np.all(stakes <= cfg.max_single_stake + 1e-12)
    assert float(np.sum(stakes)) <= cfg.max_slate_exposure + 1e-12
    assert res["total_exposure"] == pytest.approx(float(np.sum(stakes)), abs=1e-12)

    rm = res["risk_metrics"]
    assert rm["expected_ev"] > 0.0
    assert rm["expected_log_growth"] > 0.0
    assert rm["sharpe_ratio"] > 0.0
    assert 0.0 <= rm["var_95"] <= rm["max_possible_loss"] + 1e-12

    # Mixed negative-EV bets must receive zero stake
    res_neg = multiple_simultaneous_kelly([0.30, 0.55], [2.00, 2.20], cfg)
    assert res_neg["stakes"][0] == pytest.approx(0.0, abs=1e-12)
    assert res_neg["stakes"][1] > 0.0


def test_portfolio_risk_metrics_empty_and_single() -> None:
    empty_rm = compute_portfolio_risk_metrics([], [], [])
    assert empty_rm["total_exposure"] == 0.0
    assert empty_rm["var_95"] == 0.0

    single_rm = compute_portfolio_risk_metrics([0.02], [0.55], [2.10])
    assert single_rm["total_exposure"] == pytest.approx(0.02, abs=1e-12)
    assert single_rm["expected_ev"] == pytest.approx(0.02 * (0.55 * 2.10 - 1.0), abs=1e-12)
    assert single_rm["max_possible_loss"] == pytest.approx(0.02, abs=1e-12)


# ---------------------------------------------------------------------------
# 4. Non-invasive scoring adapter & Phase 32 budget invariants
# ---------------------------------------------------------------------------

def test_compute_v71_quant_enrichment_backward_compatible() -> None:
    df = pd.DataFrame(
        [
            {
                "prob_1": 0.58,
                "prob_x": 0.24,
                "prob_2": 0.18,
                "odds_consensus_H": 2.05,
                "odds_consensus_D": 3.40,
                "odds_consensus_A": 4.10,
                "actual_ftr": "H",
            },
            {
                "prob_1": 0.40,
                "prob_x": 0.30,
                "prob_2": 0.30,
                "odds_consensus_H": np.nan,
                "odds_consensus_D": np.nan,
                "odds_consensus_A": np.nan,
                "actual_ftr": None,
            },
        ]
    )
    enriched = compute_v71_quant_enrichment(df, devig_method="shin")
    assert {"rps", "match_entropy_norm", "devig_method", "sanity_gate_status"}.issubset(enriched.columns)
    assert np.isfinite(enriched.loc[0, "rps"])
    assert np.isnan(enriched.loc[1, "rps"])
    assert 0.0 < enriched.loc[0, "match_entropy_norm"] < 1.0
    assert enriched.loc[0, "devig_method"] == "shin"
    assert enriched.loc[0, "sanity_gate_status"] == "ELIGIBLE"
    assert enriched.loc[1, "devig_method"] == "none"
    assert enriched.loc[1, "sanity_gate_status"] == "NO_ODDS"


def test_phase32_disk_budget_and_zero_new_dependencies() -> None:
    # Every file in data/processed/ strictly < 50 MB
    proc_dir = PROJECT_ROOT / "data" / "processed"
    for p in proc_dir.glob("*"):
        if p.is_file():
            size_mb = p.stat().st_size / (1024 * 1024)
            assert size_mb < 50.0, f"{p.name} exceeds 50 MB cap: {size_mb:.2f} MB"

    # Compact audit JSON exists and is strictly < 50 KB
    audit_json = PROJECT_ROOT / "app" / "assets" / "v71_devig_risk_audit.json"
    assert audit_json.exists()
    assert audit_json.stat().st_size < 50 * 1024
    payload = json.loads(audit_json.read_text(encoding="utf-8"))
    assert payload["version"] == "v7.1.0"
    assert "devig_benchmark" in payload
    assert "risk_staking_backtest" in payload

    # Zero penaltyblog or unauthorized new dependencies in requirements.txt
    reqs = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "penaltyblog" not in reqs
    assert "pymc" not in reqs
    assert "nautilus" not in reqs
