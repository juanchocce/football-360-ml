# Model Cards & Out-of-Time Evaluation — `football-360-ml` (Phase 3)

> **Validation Protocol:** Strict chronological Out-of-Time split by `season_start_year` (`Train <= 2022`, `Val / Calibration == 2023`, `Blind Test >= 2024`).  
> **Anti-Leakage Guarantee:** Zero post-match outcomes (`home_goals`, `away_goals`, `hs..ar`, `home_xg..away_deep`) and zero closing-line / line-movement signals (`prob_close_*`, `sharp_move_*`) enter feature matrices `X`. All scalers, imputers, encoders, and calibrators are fitted exclusively on `Train` / `Val`.

---

## 1. Model Portfolio Overview

| Architecture | Artifact (`models/`) | Size (MB) | Scope & Features | Calibration (`Val 2023`) |
| :--- | :--- | ---: | :--- | :--- |
| **1. Poisson + Dixon-Coles** | `poisson_global.joblib` | `0.0017` | Global 38 leagues (`9` causal features; $0..6 \times 0..6$ grid, $\rho = -0.0886$) | Dixon-Coles $\rho$ optimized on Val |
| **2A. LightGBM Global Stats** | `lgbm_global_stats.joblib` | `0.6037` | Global 38 leagues (`66` pure sports/Elo/EWMA features, `197` trees) | Isotonic (`Val LL: 1.01049`) |
| **2B. LightGBM Global Hybrid** | `lgbm_global_hybrid.joblib` | `0.6166` | Global 38 leagues (`74` features: Stats + Opening Market, `201` trees) | Isotonic (`Val LL: 1.00307`) |
| **2C. LightGBM Top-5 xG** | `lgbm_top5_xg.joblib` | `0.2592` | Top-5 EU `2017–2025` (`108` features: Stats + Open Market + xG/PPDA/Squad, `88` trees) | Isotonic (`Val LL: 0.93633`) |
| **3. PyTorch HybridNet** | `nn_top5_embeddings.pt` | `0.1681` | Top-5 EU `2017–2025` (`107` num features + Team/League Entity Embeddings, `40,035` params) | Temperature Scaling ($T = 1.0504$) |
| **4. LightGBM Sub-23 Crack Score** *(Phase 11)* | `sub23_crack_lgbm.joblib` | `0.1108` | U-23 Top-5 EU (`17` causal features in `t`, predicting peak Opta Z-Score & Elite breakout in `t+1..t+3`) | Isotonic (`Val 2021 Brier: 0.07257`) |
| **Total `models/`** | **6 artifacts** | **`1.7601`** | Combined `data/processed/ (55.48 MB) + models/ (1.76 MB)` = **`57.24 MB` (`<= 62 MB`)** | — |

---

## 2. Blind Out-of-Time Test Results (`2024–2026`)

### 2.1 Global Scope (`31,034` Matches across 38 Leagues, `2024/25–2026/27`)

| Model / Benchmark | Log-Loss ↓ | Brier Score ↓ | Accuracy ↑ | ECE ↓ | Notes |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Uniform Baseline (`1/3, 1/3, 1/3`) | 1.09861 | 0.66667 | 43.92% | 0.10586 | Reference floor |
| Train Frequency Baseline | 1.07386 | 0.64959 | 43.92% | 0.01223 | Historical H/D/A prior |
| Sequential Elo (`elo_prob_*`) | 1.02489 | 0.61452 | 49.00% | 0.01167 | Phase 1 Davidson 3-way Elo |
| **Poisson Dixon-Coles** | **1.02309** | **0.61338** | **48.93%** | **0.00456** | Best global ECE; also outputs O/U 2.5 (`LL 0.68637`) & BTTS |
| **LightGBM Global Stats-Only** | **1.02259** | **0.61199** | **49.00%** | **0.01214** | Best pure-sports model (zero market odds) |
| **LightGBM Global Hybrid** | **1.01377** | **0.60665** | **49.84%** | **0.01145** | Best overall Global model (`-0.0088` LL vs Stats-Only) |
| *Pinnacle Closing Benchmark* | *1.00105* | *0.59845* | *50.58%* | *0.01029* | *Closing-line market ceiling (includes post-open sharp money)* |

**Apples-to-Apples on Matches with Opening Pinnacle Odds (`n = 10,601`):**
- `lgbm_global_stats`: Log-Loss `1.01951` | Brier `0.60991` | Accuracy `48.85%` | ECE `0.01088`
- `lgbm_global_hybrid`: Log-Loss **`1.00510`** | Brier **`0.60073`** | Accuracy **`50.14%`** | **ECE `0.00833`** *(lower calibration error than Pinnacle Opening `0.01417`)*
- `pinnacle_opening_benchmark`: Log-Loss `1.00174` | Brier `0.59915` | Accuracy `50.16%` | ECE `0.01417`
- `pinnacle_closing_on_open_subset`: Log-Loss `0.99903` | Brier `0.59725` | Accuracy `50.59%` | ECE `0.00607`

### 2.2 Top-5 European Leagues xG Scope (`3,504` Matches, `2024/25–2025/26`)

| Model / Benchmark | n | Log-Loss ↓ | Brier Score ↓ | Accuracy ↑ | ECE ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Sequential Elo (`elo_prob_*`) | 3,504 | 0.99584 | 0.59413 | 51.97% | 0.02329 |
| Poisson Dixon-Coles | 3,504 | 0.99511 | 0.59372 | 52.14% | 0.01887 |
| LightGBM Global Stats-Only | 3,504 | 0.99082 | 0.59024 | 52.65% | 0.02533 |
| **LightGBM Global Hybrid** | **3,504** | **0.97412** | **0.57863** | **53.45%** | **0.01584** |
| **LightGBM Top-5 xG** | **3,504** | **0.98898** | **0.58548** | **53.17%** | **0.01346** |
| **PyTorch HybridNet (Entity Embeddings)** | **3,504** | **0.99038** | **0.59027** | **52.94%** | **0.03082** |
| *Pinnacle Opening Benchmark* | *2,654* | *0.96343* | *0.57279* | *53.73%* | *0.01740* |
| *Pinnacle Closing Benchmark* | *2,654* | *0.96189* | *0.57171* | *54.41%* | *0.02299* |

---

## 3. Interpretability (Global SHAP Top Drivers on Test `2024–2026`)

| Rank | `lgbm_global_hybrid` (`mean |SHAP|`) | `lgbm_top5_xg` (`mean |SHAP|`) |
| :---: | :--- | :--- |
| 1 | `prob_avg_open_H` (`0.07302`) | `prob_avg_open_H` (`0.11149`) |
| 2 | `elo_prob_H` (`0.05518`) | `prob_open_A` (`0.08943`) |
| 3 | `elo_diff_pre` (`0.05030`) | `prob_open_H` (`0.06205`) |
| 4 | `elo_prob_A` (`0.03948`) | `prob_open_D` (`0.03880`) |
| 5 | `elo_prob_D` (`0.03115`) | `public_bias_A` (`0.01377`) |
| 6 | `league_id_cat` (`0.01974`) | `elo_away_pre` (`0.01299`) |
| 7 | `congestion_diff_14d` (`0.01311`) | `H_ga_ewm5` (`0.01280`) |
| 8 | `elo_home_pre` (`0.01148`) | `A_top2_players_xg_share_5` (`0.01231`) |
| 9 | `prob_open_D` (`0.00894`) | `npxgd_ewm5_diff` (`0.01152`) |
| 10 | `H_venue_ga_ewm5` (`0.00690`) | `H_corners_ewm5` (`0.01080`) |

---

## 4. Simulated Market ROI (`EV >= 3%`, Flat Stake) & Scientific Limitations

| Strategy (Blind Test `2024–2026`) | Bets | Hit Rate | Avg Odds | Simulated ROI |
| :--- | ---: | ---: | ---: | ---: |
| `lgbm_global_stats` vs Pinnacle Open | 7,884 | 28.96% | 3.818 | `-10.00%` |
| `lgbm_global_hybrid` vs Pinnacle Open | 4,826 | 33.11% | 3.581 | `-3.77%` |
| `lgbm_global_hybrid` vs Pinnacle Close | 20,899 | 29.76% | 3.822 | `-6.42%` |
| `lgbm_top5_xg` vs Pinnacle Open | 2,363 | 35.59% | 3.415 | `-4.49%` |
| `nn_top5_embeddings` vs Pinnacle Open | 2,252 | 31.75% | 4.132 | `-12.80%` |

> [!WARNING]
> **Explicit Scientific Limitations:**
> 1. **Efficient Market Ceiling:** None of the models achieve positive flat-stake ROI against vig-adjusted Pinnacle opening or closing lines (`-3.77%` to `-12.80%`). Public historical statistics and opening odds alone cannot overcome bookmaker margin (~`2.5%`) and sharp late-breaking team news (injuries, confirmed starting XIs 60 minutes before kickoff, weather, tactical leaks).
> 2. **Sample Size vs. Dimensionality Trade-Off:** On Top-5 EU (`2024–2025`), `lgbm_global_hybrid` (`258,272` train rows, `74` features -> Test LL **`0.97412`**) outperformed both specialized Top-5 models (`lgbm_top5_xg` `0.98898` and `nn_top5_embeddings` `0.99038`, trained on only `10,855` rows with `108` features). Furthermore, non-parametric isotonic calibration fitted on `1,752` validation rows (`Val LL 0.93633 -> Test LL 0.98898`) exhibited mild validation optimism compared to scalar Temperature Scaling ($T = 1.0504$).
> 3. **Cold-Start Promoted Teams (`<UNK>`):** In `FootballHybridNet`, `10` newly promoted clubs in `2024–2025` (`ENG_ipswich`, `ENG_sunderland`, `ESP_real_oviedo`, `FRA_le_havre`, `FRA_paris_fc`, `GER_fc_heidenheim`, `GER_holstein_kiel`, `GER_st_pauli`, `ITA_como`, `ITA_pisa`) gracefully fallback to `<UNK>` embedding index `0`, relying entirely on their numerical Elo/xG features.
> 4. **Recommended Usage:** Use these calibrated probabilities for **tactical analytics, expected league-table Monte Carlo simulation, odds-discrepancy diagnostics, and explainable match profiling** — NOT as an automated betting bot.

---

## 5. Model Card: `sub23_crack_lgbm.joblib` — U-23 Potential Predictor (`Crack Score`, Phase 11)

- **Artifact:** `models/sub23_crack_lgbm.joblib` (`0.1108 MB`, `xz` level 3) | Serving table: `data/processed/sub23_prospects_360.parquet` (`5,481` player-seasons, `0.4228 MB`).
- **Cohort & Strict Anti-Leakage Temporal Split:** Top-5 EU players with `age_in_season <= 23` and `minutes >= 600` (`17` strictly causal features at season `t`, including `yoy_score_growth` from `t - 1`).
  - `Train`: `2014–2020` (`3,192` cohort rows; `2,611` with observed future peak `>= 900 min`)
  - `Validation / Calibration`: `2021` (`442` rows; Isotonic calibration selected: `Val Brier 0.07257` vs Platt `0.08031`)
  - `Blind Out-of-Time Test`: `2022` (`431` rows, `352` with observed `2023–2025` peaks, `77` future Elite breakouts)
  - `Prospective Live Scoring`: `2024–2025` (`957` rows)

| Task (Blind Out-of-Time Test `t == 2022` vs Real `2023–2025`) | `sub23_crack_lgbm` | Age + Goals Baseline | Improvement |
| :--- | ---: | ---: | ---: |
| **Peak Opta Z-Score Regression — MAE ↓** | **0.6235** | 0.7793 | **`-20.0%`** |
| **Peak Opta Z-Score Regression — Spearman $\rho$ ↑** | **0.5911** | 0.2714 | **`+0.3197`** |
| **Elite Breakout Classification — ROC-AUC ↑** | **0.8467** | 0.7547 | **`+0.0920`** |
| **Elite Breakout Classification — PR-AUC ↑** | **0.5431** | 0.4213 | **`+0.1218`** |
| **Elite Breakout Classification — Brier Score ↓** | **0.1072** | 0.1291 | **`-0.0219`** |

- **Top-5 Global SHAP Drivers (`TreeExplainer`, `mean |SHAP|`):** `opta_adjusted_zscore` (`0.1779`), `position_zscore` (`0.1602`), `xa_90` (`0.1443`), `xg_chain_90` (`0.1168`), `primary_position` (`0.0605`), `minutes` (`0.0580`), `yoy_score_growth` (`0.0398`), `age_in_season` (`0.0314`).
- **Known Limitations:** Cohort is restricted to U-23 players with `>= 600` Top-5 EU league minutes (excludes South American / second-tier prospects prior to Top-5 debut); catastrophic injuries or club managerial changes remain unobservable exogenous shocks.
