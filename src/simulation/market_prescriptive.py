"""Prescriptive Market Engine: Closing Line Value (CLV) & Fractional Kelly Backtest.

Evaluates strictly on blind Out-of-Time Test (2024-2026) subset with Pinnacle
opening and closing odds (n = 10,601 matches).

Outputs:
- data/processed/prescriptive_backtest.parquet (< 1.0 MB)
- data/interim/prescriptive_metrics.json
"""

from __future__ import annotations

import json
from src.ingestion.paths import resolve_matches_canonical_path
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.common import CLASS_NAMES, INTERIM_DIR, PROCESSED_DIR, encode_target


CLV_THRESHOLDS = [0.02, 0.04, 0.06]
BASE_BANKROLL = 100.0


def evaluate_clv_table(
    df: pd.DataFrame,
    model_prefix: str,
    model_label: str,
) -> list[dict[str, Any]]:
    """Measure CLV beat-close rate, mean CLV %, and opening ROI across thresholds."""
    p_cols = [f"{model_prefix}_H", f"{model_prefix}_D", f"{model_prefix}_A"]
    sub = df.dropna(subset=p_cols + ["prob_open_H", "prob_close_H", "overround_open"]).copy()
    if sub.empty:
        return []

    y = encode_target(sub["ftr"])
    pm = sub[p_cols].to_numpy(dtype=np.float64)
    po = sub[["prob_open_H", "prob_open_D", "prob_open_A"]].to_numpy(dtype=np.float64)
    pc = sub[["prob_close_H", "prob_close_D", "prob_close_A"]].to_numpy(dtype=np.float64)
    ov_o = sub["overround_open"].to_numpy(dtype=np.float64)[:, None]
    odds_o = 1.0 / (po * ov_o)

    diff = pm - po
    rows = []
    for thr in CLV_THRESHOLDS:
        # Evaluate all (match, outcome) signals exceeding threshold
        sig_mask = diff > thr
        n_sig = int(sig_mask.sum())
        if n_sig == 0:
            rows.append({
                "model": model_label, "threshold": thr, "n_signals": 0,
                "beat_close_rate_pct": None, "mean_clv_pct": None, "open_roi_pct": None,
            })
            continue

        m_idx, c_idx = np.where(sig_mask)
        beat_close = (pc[m_idx, c_idx] > po[m_idx, c_idx]).astype(np.float64)
        clv_rel = (pc[m_idx, c_idx] / np.clip(po[m_idx, c_idx], 1e-6, 1.0) - 1.0) * 100.0
        wins = (y[m_idx] == c_idx).astype(np.float64)
        profits = np.where(wins == 1.0, odds_o[m_idx, c_idx] - 1.0, -1.0)

        rows.append({
            "model": model_label,
            "threshold": thr,
            "n_signals": n_sig,
            "beat_close_rate_pct": round(float(beat_close.mean() * 100.0), 2),
            "mean_clv_pct": round(float(clv_rel.mean()), 3),
            "open_hit_rate_pct": round(float(wins.mean() * 100.0), 2),
            "open_roi_pct": round(float(profits.mean() * 100.0), 2),
        })
    return rows


def run_capital_strategy(
    df: pd.DataFrame,
    strategy_name: str,
    mode: str,
    ev_threshold: float = 0.02,
    require_public_bias_pos: bool = False,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Simulate chronological bankroll evolution (base 100 units) on lgbm_global_hybrid."""
    sub = df.sort_values(["match_date", "match_id"]).reset_index(drop=True)
    y = encode_target(sub["ftr"])
    pm = sub[["lgbm_hybrid_prob_H", "lgbm_hybrid_prob_D", "lgbm_hybrid_prob_A"]].to_numpy(dtype=np.float64)
    po = sub[["prob_open_H", "prob_open_D", "prob_open_A"]].to_numpy(dtype=np.float64)
    pc = sub[["prob_close_H", "prob_close_D", "prob_close_A"]].to_numpy(dtype=np.float64)
    pb = sub[["public_bias_H", "public_bias_D", "public_bias_A"]].to_numpy(dtype=np.float64)
    ov = sub["overround_open"].to_numpy(dtype=np.float64)[:, None]
    odds = 1.0 / (po * ov)
    ev = pm * odds - 1.0

    dates = sub["match_date"].to_numpy()
    leagues = sub["league_code"].astype(str).to_numpy()

    bankroll = BASE_BANKROLL
    peak = BASE_BANKROLL
    max_dd = 0.0

    bet_records = []
    returns_per_bet = []
    hits = []
    clvs = []

    for i in range(len(sub)):
        # Pick highest-EV outcome for this match
        c = int(np.argmax(ev[i]))
        if ev[i, c] < ev_threshold:
            continue
        if require_public_bias_pos:
            if not np.isfinite(pb[i, c]) or pb[i, c] <= 0.0:
                continue

        o = float(odds[i, c])
        p = float(pm[i, c])
        if o <= 1.01 or bankroll <= 0.01:
            continue

        kelly_f = max(0.0, (p * o - 1.0) / (o - 1.0))
        if mode == "flat_1pct":
            frac = 0.01
        elif mode == "full_kelly":
            frac = min(kelly_f, 0.99)
        elif mode == "frac_kelly_025_cap2":
            frac = min(0.25 * kelly_f, 0.02)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        stake = bankroll * frac
        won = int(y[i] == c)
        pnl = stake * (o - 1.0) if won == 1 else -stake
        prev_b = bankroll
        bankroll = max(0.0, bankroll + pnl)
        ret = pnl / prev_b if prev_b > 0 else 0.0

        peak = max(peak, bankroll)
        dd = ((peak - bankroll) / peak) * 100.0 if peak > 0 else 0.0
        max_dd = max(max_dd, dd)

        clv_i = ((pc[i, c] / po[i, c]) - 1.0) * 100.0
        returns_per_bet.append(ret)
        hits.append(won)
        clvs.append(clv_i)

        bet_records.append({
            "match_date": dates[i],
            "league_code": leagues[i],
            "strategy": strategy_name,
            "bet_num": len(bet_records) + 1,
            "outcome": CLASS_NAMES[c],
            "stake_frac": round(frac, 4),
            "odds_open": round(o, 4),
            "won": np.int8(won),
            "clv_pct": round(clv_i, 4),
            "bankroll": round(bankroll, 4),
            "drawdown_pct": round(dd, 4),
        })

    n_bets = len(bet_records)
    ret_arr = np.asarray(returns_per_bet, dtype=np.float64)
    sharpe = (
        float((ret_arr.mean() / ret_arr.std(ddof=1)) * np.sqrt(min(n_bets, 250)))
        if n_bets > 2 and ret_arr.std(ddof=1) > 1e-12
        else 0.0
    )

    summary = {
        "strategy": strategy_name,
        "n_bets": n_bets,
        "initial_bankroll": BASE_BANKROLL,
        "final_bankroll": round(bankroll, 2),
        "total_return_pct": round(((bankroll / BASE_BANKROLL) - 1.0) * 100.0, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe_ratio": round(sharpe, 3),
        "hit_rate_pct": round(float(np.mean(hits) * 100.0), 2) if hits else None,
        "mean_clv_pct": round(float(np.mean(clvs)), 3) if clvs else None,
    }
    curve_df = pd.DataFrame(bet_records)
    # Compact daily end-of-day bankroll curve to keep Parquet ultra-small (< 0.2 MB)
    if not curve_df.empty:
        curve_df["date_day"] = pd.to_datetime(curve_df["match_date"], utc=True).dt.floor("D")
        daily = (
            curve_df.groupby(["strategy", "date_day"], as_index=False)
            .agg(
                bets_day=("bet_num", "count"),
                cum_bets=("bet_num", "max"),
                wins_day=("won", "sum"),
                mean_clv_day=("clv_pct", "mean"),
                bankroll=("bankroll", "last"),
                drawdown_pct=("drawdown_pct", "max"),
            )
        )
        for c in ("mean_clv_day", "bankroll", "drawdown_pct"):
            daily[c] = daily[c].round(4).astype(np.float32)
        daily["bets_day"] = daily["bets_day"].astype(np.int16)
        daily["cum_bets"] = daily["cum_bets"].astype(np.int32)
        daily["wins_day"] = daily["wins_day"].astype(np.int16)
    else:
        daily = pd.DataFrame()
    return daily, summary


def main() -> None:
    t0 = time.perf_counter()
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    preds = pd.read_parquet(PROCESSED_DIR / "test_predictions_2024_2026.parquet")
    mc = pd.read_parquet(resolve_matches_canonical_path(), columns=["match_id", "overround_open", "overround_close"])
    feats = pd.read_parquet(
        PROCESSED_DIR / "features_global_360.parquet",
        columns=["match_id", "public_bias_H", "public_bias_D", "public_bias_A"],
    )

    df = preds.merge(mc, on="match_id", how="left").merge(feats, on="match_id", how="left")
    valid_mkt = (
        df[["prob_open_H", "prob_open_D", "prob_open_A", "prob_close_H", "prob_close_D", "prob_close_A", "overround_open"]]
        .notna()
        .all(axis=1)
    )
    sub = df.loc[valid_mkt].reset_index(drop=True)

    # 1) CLV Analysis
    clv_rows = []
    clv_rows.extend(evaluate_clv_table(sub, "lgbm_hybrid_prob", "lgbm_global_hybrid"))
    clv_rows.extend(evaluate_clv_table(sub, "lgbm_stats_prob", "lgbm_global_stats"))
    clv_rows.extend(evaluate_clv_table(sub, "lgbm_top5_prob", "lgbm_top5_xg"))

    # 2) 3 Capital Management Strategies
    curves = []
    strat_summaries = []
    configs = [
        ("Flat Stake (1%)", "flat_1pct", 0.02, False),
        ("Full Kelly (1.0x)", "full_kelly", 0.02, False),
        ("Fractional Kelly (0.25x, cap 2%) + Public Bias>0", "frac_kelly_025_cap2", 0.02, True),
    ]
    for label, mode, thr, pb_flag in configs:
        daily_df, summary = run_capital_strategy(sub, label, mode, ev_threshold=thr, require_public_bias_pos=pb_flag)
        curves.append(daily_df)
        strat_summaries.append(summary)

    backtest_df = pd.concat([c for c in curves if not c.empty], ignore_index=True)
    out_path = PROCESSED_DIR / "prescriptive_backtest.parquet"
    backtest_df.to_parquet(out_path, index=False, compression="zstd", compression_level=9)

    metrics = {
        "n_matches_open_and_close": int(len(sub)),
        "clv_analysis": clv_rows,
        "capital_strategies": strat_summaries,
        "backtest_daily_rows": int(len(backtest_df)),
        "parquet_size_mb": round(out_path.stat().st_size / (1024 * 1024), 4),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (INTERIM_DIR / "prescriptive_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Prescriptive backtest complete (n={len(sub)}) -> {out_path.name} ({metrics['parquet_size_mb']} MB)")
    for s in strat_summaries:
        print(f"  {s['strategy']}: final={s['final_bankroll']} ({s['total_return_pct']}%), MaxDD={s['max_drawdown_pct']}%, Sharpe={s['sharpe_ratio']}, CLV={s['mean_clv_pct']}%")


if __name__ == "__main__":
    main()
