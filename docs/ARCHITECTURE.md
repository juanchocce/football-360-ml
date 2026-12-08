# Architecture & Canonical Data Schema — `football-360-ml`

> **Phase 1–11 Status:** Verified canonical ETL, Entity Resolution, Market Devigging, Sequential Anti-Leakage Elo, Causal 360 Features, Multi-Architecture ML/DL Modeling, Monte Carlo Simulation, CLV/Kelly Prescriptive Backtest, Forensic Diagnostics, Phase 6–7 360 Analytics Engine & 9-View UI, Phase 9–10 Unified Data Lakehouse v3.0 (1992–2026), and **Phase 11 Supervised Scouting ML (`sub23_crack_lgbm.joblib` + SHAP), Player ↔ League Tactical Compatibility Matrix & Top-50 Season Leaderboards**.  
> **Total Combined Tracked Storage:** `data/processed/` (`55.48 MB`, 21 Parquet tables) + `models/` (`1.76 MB`, 6 artifacts) = **`57.24 MB`** (`<= 62.0 MB` Phase 11 cloud budget and `< 65.0 MB` v2.0 compat gate). Heavy training matrices (`features_global_360.parquet` and `features_top5_xg_360.parquet`) remain decoupled in `data/interim/` (Git-ignored).

---

## 1. End-to-End Phase 1 Pipeline Architecture

```mermaid
flowchart LR
    RAW_FD["data/raw/Football-Data\n(711 EU CSVs + 16 XLSX sheets)"] --> ER["entity_resolution.py\nNFKD + Aliases + Date Pairing"]
    RAW_XG["data/raw/xgtables\n(45 Top-5 EU seasons)"] --> ER
    RAW_ELO["data/raw/clubelo\n(ranking.txt: 1,757 clubs)"] --> ER

    ER --> DIM["data/interim/dim_teams.parquet\n(2,362 canonical clubs)"]
    ER --> ALIAS["data/interim/team_aliases.json"]

    RAW_FD --> ETL["build_canonical_matches.py\nDevigging + xG Left Join"]
    RAW_XG --> ETL
    ALIAS --> ETL

    ETL --> MC["data/processed/matches_canonical.parquet\n(301,794 rows x 69 cols | 34.63 MB)"]
    ETL --> TXG["data/processed/team_xg_logs.parquet\n(32,222 rows x 32 cols | 2.27 MB)"]
    ETL --> APP["data/processed/player_appearances_top5.parquet\n(478,431 rows x 25 cols | 8.57 MB)"]

    MC --> ELO["elo_engine.py\nSequential Anti-Leakage Elo (1993-2026)"]
    ELO --> MC
    ELO --> ELO_CUR["data/processed/team_elo_current.parquet\n(1,323 rows x 6 cols | 0.03 MB)"]
    ELO_CUR --> VAL["Clubelo Snapshot Calibration\nTop-5 EU r=0.9020, rho=0.9183"]
```

---

## 2. Canonical Parquet Artifacts & Schemas

### 2.1 `data/interim/dim_teams.parquet` (`2,362` rows × `13` cols | `0.11 MB`)
Master club catalog unifying `Football-Data` (`1,323` clubs), `xgtables` (`153` Top-5 clubs), and `Clubelo` (`1,719` canonical entries; `716` cross-matched to Football-Data/xGTables clubs).

| Column | Arrow Type | Description |
| :--- | :--- | :--- |
| `team_id` | `large_string` | Deterministic club key (`{COUNTRY}_{slug}`, e.g. `ENG_manchester_united`) |
| `country_code` | `large_string` | 3-letter country/sheet scope (`ENG`, `ESP`, `GER`, `ITA`, `FRA`, `ARG`, `BRA`, ...) |
| `canonical_key` | `large_string` | Normalized NFKD canonical key |
| `canonical_name` | `large_string` | Preferred human-readable display name |
| `leagues` | `large_string` | Pipe-delimited leagues/divisions observed |
| `fd_aliases` / `xg_aliases` / `clubelo_aliases` | `large_string` | Pipe-delimited source aliases |
| `in_football_data` / `in_xg_tables` / `in_clubelo` | `bool` | Source presence flags |
| `clubelo_elo_snapshot` / `clubelo_golo_snapshot` | `double` | Snapshot Elo & Golo from `clubelo/ranking.txt` |

### 2.2 `data/processed/matches_canonical.parquet` (`301,794` rows × `69` cols | `34.63 MB`)
Unified match-level dataset across `38` leagues (`22` EU divisions + `16` global leagues), `1993-07-23` to `2026-12-04`.

> [!IMPORTANT]
> **Anti-Leakage Boundary:** Columns are strictly separated into **pre-match inputs** (metadata, opening odds, sequential `*_pre` Elo features) vs. **post-match outcomes & closing market signals** (`home_goals`, `away_goals`, `ftr`, `hs`/`hst`/`hc`/`hf`/`hy`/`hr`, `home_xg`/`away_xg`/`ppda`/`deep`, `prob_close_*`). Feature pipelines in Phase 2 MUST shift all post-match variables via `.shift(1)` chronologically per team.

| Group | Columns (Arrow Types) | Leakage / Availability Notes |
| :--- | :--- | :--- |
| **Identifiers & Context** | `match_id` (`large_string`, unique PK), `source_group` (`large_string`), `league_code` (`large_string`), `country_code` (`large_string`), `season_start_year` (`int16`), `is_top5_eu` (`bool`), `match_date` (`timestamp[us, tz=UTC]`), `kickoff_time` (`large_string`), `home_team_id` / `away_team_id` / `home_team_name` / `away_team_name` (`large_string`) | Pre-match known (`match_id` = `{league_code}_{YYYYMMDD}_{home_team_id}_{away_team_id}`) |
| **Post-Match Outcomes & Stats** | `home_goals` / `away_goals` (`int16`), `ftr` (`large_string`), `hthg` / `htag` (`float`), `htr` (`large_string`), `hs` / `as_shots` / `hst` / `ast` / `hc` / `ac` / `hf` / `af` / `hy` / `ay` / `hr` / `ar` (`float`), `referee` (`large_string`) | Strictly post-match (`0` nulls on `home_goals`/`away_goals`/`ftr`) |
| **Closing Devigged Market** | `prob_close_H` / `prob_close_D` / `prob_close_A` / `overround_close` (`double`), `odds_source_close` (`large_string`), `prob_over25_close` / `prob_under25_close` / `overround_ou25_close` (`double`), `odds_source_ou25` (`large_string`) | Closing odds (`PSCH` -> `AvgCH` -> `B365CH`; `57.43%` 1X2 coverage, `18.62%` O/U 2.5 coverage) |
| **Opening & Sharp Signals** | `prob_open_H` / `prob_open_D` / `prob_open_A` / `overround_open` (`double`), `sharp_move_H` / `sharp_move_D` / `sharp_move_A` (`double`), `prob_avg_open_H` (`double`), `public_bias_H` / `public_bias_D` / `public_bias_A` (`double`) | Opening Pinnacle (`33.76%` coverage); `sharp_move_*` uses closing minus opening |
| **xGTables Enrichment** | `xg_fixture_id` (`large_string`), `understat_id` (`int64`), `home_xg` / `away_xg` / `home_npxg` / `away_npxg` / `home_ppda` / `away_ppda` / `home_deep` / `away_deep` (`float`), `xg_totals_unreliable` / `has_xg` (`bool`) | Post-match xG (`16,111/16,111` Top-5 `2017–2025` joined; `16,107` non-null xG) |
| **Sequential Pre-Match Elo** | `elo_home_pre` / `elo_away_pre` / `elo_diff_pre` (`float`), `elo_prob_H` / `elo_prob_D` / `elo_prob_A` (`double`) | Strictly pre-match (`0` nulls; Davidson 3-way probabilities sum to `1.0`) |

### 2.3 `data/processed/team_xg_logs.parquet` (`32,222` rows × `32` cols | `2.27 MB`)
Team-match tactical & xG log for Top-5 EU leagues (`2017/18`–`2025/26`), enriched with canonical `match_id`, `team_id`, and pre-aggregated squad-minute metrics from `appearances.csv`.
- **Key columns:** `match_id`, `fixture_id`, `understat_id`, `league_code`, `country_code`, `season_start_year`, `match_date`, `team_id`, `club_raw`, `side` (`h`/`a`), `goals_for`, `goals_against`, `result`, `pts`, `xg`, `xga`, `npxg`, `npxga`, `xpts`, `npxgd`, `ppda`, `ppda_allowed`, `deep`, `deep_allowed`, `totals_unreliable`, `squad_players_used`, `starters_count`, `total_minutes`, `squad_xg_sum`, `squad_xa_sum`, `squad_xg_chain_sum`, `squad_xg_buildup_sum`.

### 2.4 `data/processed/player_appearances_top5.parquet` (`478,431` rows × `25` cols | `8.57 MB`)
Player-match appearances sourced strictly from `appearances.csv` (never mixed with `player-match-histories.csv`).
- **Key columns:** `match_id`, `fixture_id`, `understat_id`, `league_code`, `season_start_year`, `team_id`, `understat_team_id`, `player_id`, `player`, `side`, `position`, `position_order`, `is_starter`, `minutes`, `goals`, `own_goals`, `shots`, `key_passes`, `assists`, `xg`, `xa`, `xg_chain`, `xg_buildup`, `yellow`, `red`.

### 2.5 `data/processed/team_elo_current.parquet` (`1,323` rows × `6` cols | `0.03 MB`)
Latest post-match sequential Elo snapshot per club across all `Football-Data` leagues (`team_id`, `elo_current`, `last_league_code`, `last_season_start_year`, `last_match_date`, `matches_played`).

### 2.6 `data/interim/features_global_360.parquet` (`301,794` rows × `90` cols | `38.70 MB` — Training Only, Git-Ignored)
Model-ready pre-match feature matrix across all `38` leagues (`1993–2026`), serialized in `float32`/`int16` (`zstd` level 9) with strict `.shift(1)` anti-leakage guarantees.

| Group | Columns (Arrow Types) | Leakage / Construction |
| :--- | :--- | :--- |
| **Keys, Targets & Benchmarks** | `match_id` (`large_string`), `match_date` (`timestamp[us, tz=UTC]`), `league_code` (`large_string`), `season_start_year` (`int16`), `is_top5_eu` (`bool`), `home_team_id` / `away_team_id` (`large_string`), `home_goals` / `away_goals` (`int16`), `ftr` (`large_string`), `elo_home_pre` / `elo_away_pre` / `elo_diff_pre` (`float`), `elo_prob_H/D/A` (`float`), `prob_close_H/D/A` (`float`), `prob_open_H/D/A` (`float`), `sharp_move_H/D/A` (`float`), `prob_avg_open_H` (`float`), `public_bias_H/D/A` (`float`), `prob_over25_close` / `prob_under25_close` (`float`) | Targets (`home_goals`, `away_goals`, `ftr`) & closing benchmarks (`prob_close_*`, `sharp_move_*`) MUST be excluded from pre-match `X` |
| **Rest, Congestion & Season Context (`H_*` & `A_*`)** | `*_rest_days` (`float`, clipped `[1, 14]`), `*_matches_last_14d` (`int16`), `*_season_matches_pre` (`int16`), `*_season_pts_pre` / `*_season_gd_pre` / `*_season_ppg_pre` / `*_season_progress` (`float`) | Strictly pre-match (`< t`) |
| **General Form EWMA (`H_*` & `A_*`)** | `*_gf_ewm5/10`, `*_ga_ewm5/10`, `*_ppg_ewm5/10`, `*_shots_ewm5/10`, `*_sot_ewm5/10`, `*_conv_ratio_ewm5`, `*_corners_ewm5/10`, `*_cards_ewm5/10` (`float`) | Computed chronologically per `team_id` after `.shift(1)` |
| **Venue-Conditional EWMA (`H_*` & `A_*`)** | `*_venue_gf_ewm5`, `*_venue_ga_ewm5`, `*_venue_ppg_ewm5` (`float`) | Separate Home vs. Away `.shift(1)` sequences |
| **Referee & Match Differentials** | `referee_cards_avg_pre`, `referee_home_win_rate_pre`, `rest_days_diff`, `congestion_diff_14d` (`int16`), `ppg_diff_pre`, `sot_ewm5_diff`, `venue_ppg_diff`, `gf_ewm5_diff`, `ga_ewm5_diff` (`float`) | Sequential expanding `.shift(1)` per referee; Home minus Away diffs |

### 2.7 `data/interim/features_top5_xg_360.parquet` (`16,111` rows × `128` cols | `6.26 MB` — Training Only, Git-Ignored)
Top-5 European leagues (`E0`, `D1`, `SP1`, `I1`, `F1`, seasons `2017/18–2025/26`) extending all `90` columns of `features_global_360.parquet` with `38` xG, tactical, and squad-stability columns:

| Group | Additional Columns (`float`) | Notes |
| :--- | :--- | :--- |
| **Post-Match xG Targets** | `home_xg`, `away_xg`, `home_npxg`, `away_npxg` | Post-match evaluation/regression targets only |
| **Pre-Match xG & Tactical EWMA (`H_*` & `A_*`)** | `*_xg_ewm5/10`, `*_xga_ewm5/10`, `*_npxg_ewm5`, `*_npxga_ewm5`, `*_npxgd_ewm5`, `*_ppda_ewm5/10`, `*_deep_ewm5`, `*_deep_allowed_ewm5`, `*_luck_index_5` (`gf_ewm5 - xg_ewm5`) | `0.42%` null on `H_*` (debut season rows only) |
| **Squad Workload & Stability (`H_*` & `A_*`)** | `*_squad_minutes_hhi_5`, `*_top2_players_xg_share_5`, `*_starters_retention_prev` | Strictly `.shift(1)` from `appearances.csv` (`position != "Sub"`, `1.37%` null on `H_starters_retention_prev`) |
| **Top-5 xG Differentials** | `xg_ewm5_diff`, `npxgd_ewm5_diff`, `ppda_ewm5_diff`, `luck_index_5_diff` | Home minus Away pre-match tactical differentials |

### 2.8 Phase 3 & 4 Prediction, Simulation & Diagnostic Artifacts (`data/processed/`)

| Artifact | Rows × Cols | Size (MB) | Purpose & Key Columns |
| :--- | :---: | ---: | :--- |
| `test_predictions_2024_2026.parquet` | `31,034 × 43` | `2.4266` | Blind OOT test predictions (`elo`, `poisson` + O2.5/BTTS, `lgbm_stats`, `lgbm_hybrid`, `lgbm_top5`, `nn_top5`, `ens_top5`), Pinnacle open/close probs & `top3_shap_drivers` |
| `mc_season_simulations.parquet` | `290 × 20` | `0.0253` | 10,000-iteration Dixon-Coles Monte Carlo simulations for `14` league-seasons (`E0, SP1, D1, I1, F1, ARG, BRA` × `2024, 2025`): `actual_pts`, `pts_mean/p10/p50/p90`, `prob_title` (sum `== 1.0`), `prob_top4`, `prob_relegation` |
| `prescriptive_backtest.parquet` | `880 × 8` | `0.0231` | Daily chronological bankroll curves (`Flat 1%`, `Full Kelly 1.0x`, `Fractional Kelly 0.25x cap 2% + Public Bias > 0`): `strategy`, `date_day`, `cum_bets`, `mean_clv_day`, `bankroll`, `drawdown_pct` |
| `error_diagnostics.parquet` | `55 × 26` | `0.0204` | Unified forensic table (`diagnostic_type`: `upset_top25`, `team_underestimated_top15`, `team_overestimated_top15`) with `individual_log_loss`, `xg_diff`, `pts_diff`, and `top3_shap_drivers` |

### 2.9 Phase 6 & Phase 10 Lakehouse v3.0 Analytics Artifacts (`data/processed/`)

| Artifact | Rows × Cols | Size (MB) | Purpose & Key Columns |
| :--- | :---: | ---: | :--- |
| `matches_canonical.parquet` *(v3.0 repaired)* | `302,662 × 69` | `33.9383` | `38` leagues (`1993–2026`) repaired with `+868` Big Five `2002–2004` matches (`C4`) & recomputed sequential anti-leakage Elo (`zstd-9`) |
| `dim_players.parquet` *(new v3.0)* | `55,090 × 19` | `1.8288` | Master player crosswalk unifying Understat (`11,044`), Transfermarkt (`50,149`, `SC1->SC0` fixed), EPL `1992–2024` rosters (`6,807`), and deduplicated FBRef `2023/24` (`5,252`) with `primary_position` in `{GK, DF, MF, FW}` & market values |
| `player_seasons_360.parquet` *(v3.0)* | `33,223 × 64` | `3.0353` | Top-5 EU player-season-club (`2014–2025`, `+7,962` rows `2014–2016`, `0` goal duplication in `2017–2023`): strict 3-level separation (Facts / xG+PSxG / Buildup+FBRef), `position_zscore`, `opta_adjusted_zscore`, `clutch_weighted_goals`, `points_won_estimate`, `season_rank_global`, `season_rank_position`, `personal_era`, `global_tier` |
| `player_career_360.parquet` *(v3.0)* | `9,531 × 47` | `0.9010` | Consolidated player career profiles (`2014–2025`): `career_avg_score`, `peak_score`, `peak_position_zscore`, `total_clutch_weighted_goals`, `total_points_won_estimate`, `peak_market_value_eur`, and 6 normalized `0–100` radar percentiles (`radar_*`) |
| `player_transfers_impact.parquet` *(v3.0)* | `4,406 × 30` | `0.2811` | Consecutive-season club transfers (`2014–2025`): `score_delta`, `goals90_delta`, `xg90_delta`, enriched with Transfermarkt `market_value_before_eur` (`92.76%`), `market_value_after_eur` (`92.46%`), `market_value_delta_eur`, `transfer_fee_eur` |
| `player_shot_dna.parquet` *(v3.0)* | `7,825 × 17` | `0.3523` | Spatial Shot DNA aggregated from `542,462` Understat shots (`2014–2025`, incl. `137,099` rescaled `2014–2016` shots in `[0, 1]`): zone & bodypart proportions, `avg_xg_per_shot`, `clinical_efficiency` |
| `league_dna_360.parquet` *(new v3.0)* | `948 × 45` | `0.0737` | Tactical DNA across all `38` active leagues (`1993–2026`): 4 normalized `[0–100]` indices (`physical_friction_index`, `pace_intensity_index`, `tactical_defensive_index`, `technical_possession_index`), `opta_rating`, `factor_vs_epl`, and `hhi_normalized` competitiveness |
| `goat_all_goals_360.parquet` *(new v3.0)* | `2,630 × 24` | `0.0517` | Verified official club goals (`2002–2026`) for CR7 (`824`), Messi (`800`), Lewandowski (`629`), Neymar (`377`) with `opta_league_factor`, `is_clutch_goal`, `clutch_weighted_value`, and cleaned `assist_player` (`0` `"Dec-13"` / `"Not Applicable"`) |
| `club_seasons_360.parquet` | `16,984 × 27` | `0.4961` | Reconstructed full standings across `38` leagues (`1993–2026`): `rank`, `points`, `ppg`, `elo_season_start/end/peak`, Top-5 `xg_for/xg_against/npxgd/ppda_avg`, and `club_era` |
| `club_career_360.parquet` | `1,323 × 26` | `0.0910` | All-time club profiles (`1,323` clubs): `all_time_ppg`, `peak_elo`, `peak_elo_date`, `best_season`, `titles_or_first_place_count`, `top4_count`, `prime_seasons_count` |
| `league_thresholds_360.parquet` | `907 × 19` | `0.0361` | Complete league-season competitiveness & cutoffs (`1993–2026`): `champion_points/wins/losses`, `runner_up_points`, `top4_cutoff_points`, `top6_cutoff_points`, `relegation_cutoff_points`, `competitiveness_index` |

### 2.10 Phase 11 Supervised Scouting ML, League Fit & Season Leaderboards (`data/processed/` + `models/`)

| Artifact | Rows × Cols | Size (MB) | Purpose & Key Columns |
| :--- | :---: | ---: | :--- |
| `models/sub23_crack_lgbm.joblib` | `LightGBM Reg + Iso-Cal Cls` | `0.1108` | Strict OOT U-23 model (`Train <= 2020`, `Val 2021`, `Blind Test 2022`: `MAE 0.6235`, `rho 0.5911`, `ROC-AUC 0.8467`, `PR-AUC 0.5431`, `Brier 0.1072`) |
| `sub23_prospects_360.parquet` | `5,481 × 40` | `0.4228` | U-23 historical validation (`2014–2022`) + live scoring (`2024–2025`, `957` rows): `crack_potential_score` (`0–100`), `elite_breakout_prob`, `projected_peak_zscore`, `top3_shap_drivers`, `future_peak_opta_zscore` |
| `player_league_fit_matrix.parquet` | `31,581 × 21` | `0.4677` | Active players (`2,871`, `2023–2025`, `>= 600 min`) × `11` target leagues (`E0, SP1, D1, I1, F1, BRA, ARG, USA, MEX, P1, N1`): 4 tactical affinity axes, `league_fit_score` (`0–100`), `adaptation_risk_label` |
| `season_leaderboards_360.parquet` | `1,446 × 39` | `0.1270` | `12` seasons (`2014–2025`): `600` Top-50 Global rows + `1,200` Top-25 Position (`FW/MF/DF/GK`) rows with zero NaNs in ranks/Z-scores & `94.67%` Transfermarkt valuation coverage |

