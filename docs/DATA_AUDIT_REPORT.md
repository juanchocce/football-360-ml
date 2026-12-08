# Data Audit Report — `football-360-ml` (Phase 0)

> **Audit timestamp (UTC):** `2026-12-07T19:50:51Z`  
> **Source script:** [audit_base_informativa.py](file:///c:/Users/usuario/Desktop/yo/proyecto/football-360-ml/src/ingestion/audit_base_informativa.py)  
> **Compact metadata artifact:** `data/interim/audit_summary.json`

---

## 1. Executive Summary

A programmatic, read-only audit of `base_informativa/` (`314` files, `186.66 MB`) extracted and unpacked all archives into `data/raw/` (`1,441` files, `318.16 MB`, `79` `.zip` archives unpacked, `0` read errors) across three complementary data sources:

| Source | Raw Folder | Files in `data/raw/` | Primary Coverage | Temporal Span | Total Records Audited |
| :--- | :--- | ---: | :--- | :--- | ---: |
| **Football-Data** (`football-data.co.uk`) | `Football-Data/` | `715` (`711` CSV, `1` XLSX, `3` TXT) | `22` European divisions + `16` global leagues | `1993-07-23` – `2026-12-04` | `301,799` matches |
| **xGTables** (Understat archive) | `xgtables/` | `724` (`675` CSV + `45` README + `2` TXT + `2` script) | Top-5 European leagues (`9` seasons each, `45` total) | `2017-08-04` – `2026-05-24` | `1,930,025` rows (`16,111` fixtures) |
| **Clubelo** | `clubelo/` | `2` (`ranking.txt`, `paises.txt`) | Global club Elo & Golo snapshot (`95` countries list) | Snapshot (Dec 5) | `1,757` clubs |

---

## 2. Coverage by Source, League & Season

### 2.1 `Football-Data` — European Divisions (`22` Divisions, `711` CSVs)

All `34` seasonal archives (`1993-1994.zip` through `2026-2027.zip`) were unpacked cleanly. Encodings detected: `696` `utf-8-sig` and `15` `cp1252`; delimiter: `','` (`711/711`).

> [!IMPORTANT]
> Raw European CSVs contained **19,910** trailing fully-empty rows (`NaN` across every column). Dropping fully-empty rows reduces `Div`/`Date`/`HomeTeam`/`AwayTeam`/`FTHG`/`FTAG`/`FTR` null rates to **0.00%** across `21` of `22` divisions (`0.01–0.02%` in `F2`, `G1`, `T1`).

| Div | Files | Valid Rows | Empty Rows Dropped | Cols Range | Date Min | Date Max | Pinnacle Null % (`PSH` / `PSCH`) | Betfair Exch. Null % (`BFEH`) |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| `E0` (England Premier) | 34 | 12,744 | 697 | 21–132 | 1993-08-14 | 2026-12-03 | 3.20% / 3.20% | 1.75% |
| `E1` (England Champ.) | 34 | 18,016 | 1 | 21–132 | 1993-08-14 | 2026-11-29 | 3.82% / 3.66% | 2.94% |
| `E2` (England L1) | 34 | 17,842 | 2 | 28–132 | 1993-08-14 | 2026-12-01 | 5.39% / 5.11% | 1.99% |
| `E3` (England L2) | 34 | 17,726 | 183 | 28–133 | 1993-08-14 | 2026-12-01 | 5.31% / 5.08% | 2.10% |
| `EC` (England Conf.) | 22 | 11,469 | 10 | 54–124 | 2005-08-13 | 2026-11-28 | 6.07% / 4.92% | 2.29% |
| `D1` (Germany Bund. 1) | 34 | 10,069 | 1,231 | 21–131 | 1993-08-07 | 2026-11-29 | 3.66% / 3.69% | 1.96% |
| `D2` (Germany Bund. 2) | 34 | 9,800 | 1,156 | 21–131 | 1993-07-28 | 2026-11-29 | 5.25% / 5.04% | 1.96% |
| `SP1` (Spain La Liga) | 34 | 12,733 | 696 | 21–131 | 1993-09-05 | 2026-12-02 | 3.70% / 3.63% | 2.63% |
| `SP2` (Spain Segunda) | 31 | 13,360 | 265 | 16–131 | 1996-08-31 | 2026-11-30 | 5.04% / 4.59% | 4.33% |
| `I1` (Italy Serie A) | 34 | 11,664 | 1,244 | 21–131 | 1993-08-29 | 2026-11-30 | 3.59% / 3.46% | 1.75% |
| `I2` (Italy Serie B) | 30 | 11,581 | 180 | 19–131 | 1997-08-31 | 2026-11-30 | 7.94% / 5.97% | 4.40% |
| `F1` (France Ligue 1) | 34 | 11,609 | 1,182 | 21–131 | 1993-07-23 | 2026-11-29 | 3.74% / 3.57% | 2.07% |
| `F2` (France Ligue 2) | 31 | 10,786 | 525 | 16–131 | 1996-08-10 | 2026-11-23 | 5.21% / 4.83% | 3.29% |
| `N1` (Netherlands Erediv.) | 34 | 9,862 | 1,479 | 21–131 | 1993-08-14 | 2026-11-29 | 5.04% / 3.99% | 1.96% |
| `B1` (Belgium First) | 32 | 8,517 | 984 | 21–131 | 1995-08-04 | 2026-11-29 | 5.56% / 4.97% | 3.68% |
| `P1` (Portugal Liga) | 33 | 9,115 | 1,233 | 21–131 | 1994-08-20 | 2026-11-30 | 4.43% / 3.69% | 2.82% |
| `SC0` (Scotland Prem.) | 33 | 6,783 | 1,488 | 21–132 | 1994-08-13 | 2026-12-02 | 6.39% / 5.48% | 1.90% |
| `SC1` (Scotland Div 1) | 33 | 5,633 | 2,235 | 28–132 | 1994-08-13 | 2026-12-01 | 7.94% / 4.92% | 2.78% |
| `SC2` (Scotland Div 2) | 30 | 5,087 | 1,142 | 25–132 | 1997-08-05 | 2026-11-21 | 10.03% / 7.17% | 2.78% |
| `SC3` (Scotland Div 3) | 30 | 4,995 | 1,138 | 25–132 | 1997-08-05 | 2026-11-21 | 10.30% / 7.28% | 2.78% |
| `G1` (Greece Super) | 33 | 8,126 | 1,601 | 16–131 | 1994-09-24 | 2026-11-29 | 15.35% / 8.86% | 9.02% |
| `T1` (Turkey Super) | 33 | 10,018 | 1,238 | 21–131 | 1994-08-13 | 2026-11-30 | 5.36% / 4.80% | 2.34% |
| **Total Europe (`22` divs)** | **711** | **237,535** | **19,910** | **16–133** | **1993-07-23** | **2026-12-03** | — | — |

*Note: Average odds null percentages are computed across files that already contain the given odds column (`PSH`/`PSCH` started in 2012/13; `BFEH` in recent seasons).*

### 2.2 `Football-Data` — Other Leagues (`otra ligas/new_leagues_data.xlsx`, `16` Sheets)

`0.00%` nulls on `Country`, `League`, `Season`, `Date`, `Home`, `Away`, `HG`, `AG`, `Res` (except `0.02%` on `HG`/`AG`/`Res` in `BRA`). All sheets have `25` columns except `RUS` (`19` columns, omitting `BFECH`/`B365CH` suites).

| Sheet | Rows | Cols | Date Min | Date Max | `PSCH` Null % |
| :--- | ---: | ---: | :---: | :---: | ---: |
| `ARG` | 6,487 | 25 | 2012-08-03 | 2026-11-29 | 8.62% |
| `AUT` | 2,722 | 25 | 2012-07-21 | 2026-11-29 | 7.86% |
| `BRA` | 5,700 | 25 | 2012-05-19 | 2026-12-03 | 7.46% |
| `CHN` | 3,048 | 25 | 2014-03-07 | 2026-11-08 | 9.48% |
| `DNK` | 3,048 | 25 | 2012-07-13 | 2026-11-30 | 7.02% |
| `FIN` | 2,723 | 25 | 2012-04-15 | 2026-11-08 | 7.09% |
| `IRL` | 2,744 | 25 | 2012-03-02 | 2026-11-07 | 7.33% |
| `JPN` | 4,690 | 25 | 2012-03-10 | 2026-11-29 | 3.99% |
| `MEX` | 4,818 | 25 | 2012-07-21 | 2026-12-04 | 7.91% |
| `NOR` | 3,606 | 25 | 2012-03-23 | 2026-11-30 | 7.21% |
| `POL` | 4,224 | 25 | 2012-08-17 | 2026-11-30 | 7.98% |
| `ROU` | 4,318 | 25 | 2012-07-20 | 2026-11-30 | 8.52% |
| `RUS` | 3,400 | 19 | 2012-07-20 | 2026-05-17 | 5.03% |
| `SWE` | 3,624 | 25 | 2012-03-31 | 2026-11-29 | 7.12% |
| `SWZ` | 2,765 | 25 | 2012-07-13 | 2026-11-29 | 9.44% |
| `USA` | 6,347 | 25 | 2012-03-10 | 2026-12-03 | 8.62% |
| **Total (`16` sheets)** | **64,264** | **19–25** | **2012-03-02** | **2026-12-04** | — |

### 2.3 `xgtables` (Understat Archive — `5` Leagues × `9` Seasons = `45` League-Seasons)

Every league-season (`2017` through `2025`, corresponding to `2017/18`–`2025/26`) contains all `5` expected core CSVs and `10` unpacked CSVs from `details.zip` (`15` CSVs/season = `675` CSVs total; `674` `utf-8-sig`, `1` `latin-1`).

| League (`xgtables/data/`) | Seasons | CSVs | Fixtures Date Span | Max `home_xg`/`away_xg` Null % | Notes |
| :--- | :---: | ---: | :---: | :---: | :--- |
| `bundesliga` | 2017–2025 (9) | 135 | `2017-08-18` – `2026-05-16` | 0.33% (2024) | 1 missing shot map (`27930` Kiel vs Bochum) |
| `epl` | 2017–2025 (9) | 135 | `2017-08-11` – `2026-05-24` | 0.00% | Complete coverage |
| `la-liga` | 2017–2025 (9) | 135 | `2017-08-18` – `2026-05-24` | 0.26% (2019, 2025) | `totals_unreliable` flagged matches |
| `ligue-1` | 2017–2025 (9) | 135 | `2017-08-04` – `2026-05-17` | 0.33% (2025) | 2019 stopped early (`2020-03-08`, COVID-19) |
| `serie-a` | 2017–2025 (9) | 135 | `2017-08-19` – `2026-05-24` | 0.00% | Complete coverage |

**Inventory across the `15` CSV schemas (`45` files each):**

| Table | Total Rows | Cols | Key Identifiers / Metrics | Avg Null % (Critical Cols) |
| :--- | ---: | ---: | :--- | :--- |
| `appearances.csv` | 478,431 | 26 | `fixture_id`, `player_id`, `team_id`, `xg`, `xa`, `xg_chain` | `player_id`: 0.0%, `team_id`: 0.01%, `xg`: 0.0% |
| `player-match-histories.csv` | 476,019 | 20 | `fixture_id`, `profile_id`, `xG`, `npxG`, `xA` *(alt. record — do not sum with appearances)* | `date`/`xG`/`npxG`: 0.0% |
| `shots.csv` | 405,363 | 18 | `shot_id`, `fixture_id`, `x`, `y`, `understat_xg`, `result` | `player_id`/`result`: 0.0% |
| `match-events.csv` | 226,375 | 14 | `fixture_id`, `minute`, `event_type`, `player_id` | `player_id`: 0.0% |
| `player-shot-breakdowns.csv` | 172,616 | 11 | `player_id`, `dimension`, `category`, `shots`, `understat_xg` | `player_id`/`goals`: 0.0% |
| `player-positions.csv` | 67,640 | 16 | `player_id`, `position`, `minutes_played`, `understat_xg` | `player_id`: 0.0% |
| `team-match-logs.csv` | 32,222 | 25 | `fixture_id`, `club`, `xG`, `xGA`, `npxG`, `ppda_att`, `deep` | `date`: 0.0%, `xG`/`xGA`: 0.01% |
| `players.csv` | 24,612 | 21 | `player_id`, `club`, `xg`, `xa`, `npxg`, `xg_chain` | `player_id`/`xg`: 0.0% |
| `fixtures.csv` | 16,111 | 19 | `fixture_id`, `understat_id`, `date`, `home`, `away`, `home_xg`, `away_xg` | `date`: 0.0%, `home_xg`/`away_xg`: 0.03% |
| `match-statistics.csv` | 15,798 | 15 | `fixture_id`, `home_team_id`, `home_ppda`, `home_deep` | Complete (`0%` checked cols) |
| `club-shot-breakdowns.csv` | 12,081 | 9 | `club`, `dimension`, `category`, `shots`, `understat_xg` | `goals`: 0.0% |
| `formations.csv` | 1,581 | 13 | `team_id`, `formation`, `xg`, `xg_against` | `80.0%` sparse across files |
| `standings.csv` | 876 | 20 | `club`, `points`, `xg`, `xga`, `xpts`, `npxg`, `ppda` | `xg`/`npxg`: 0.94% |
| `player-profile-breakdowns.csv` | 199 | 23 | `player_id`, `dimension`, `category`, `xG` | `84.44%` sparse across files |
| `team-tactical-breakdowns.csv` | 101 | 15 | `club`, `dimension`, `category`, `xg`, `xga` | `93.33%` sparse across files |

### 2.4 `Clubelo` (`clubelo/`)

- `ranking.txt`: `1,757` clubs, `4` columns, `utf-8-sig`, tab-delimited (`\t`). Top countries: `ESP` (`75`), `ARG` (`61`), `BRA` (`55`), `ENG` (`53`), `ITA` (`45`), `GER` (`42`), `FRA` (`36`).
- `paises.txt`: `95` countries, `utf-8-sig`, `','`.
- **Structural Note:** `ranking.txt` is a **point-in-time snapshot** (not a longitudinal history). Its `Club` field concatenates `<COUNTRY_3> <RANK> <CLUB_NAME>` (e.g., `ESP 1 Barcelona`), alongside `Elo`, `+ / -(since yesterday)`, and `Golo`.

---

## 3. Unified Canonical Schema & Data Dictionary (Target for Phase 1)

| Canonical Entity / Field | `Football-Data` (EU CSVs) | `Football-Data` (`new_leagues_data.xlsx`) | `xgtables` (`fixtures.csv` / `team-match-logs.csv`) | `Clubelo` (`ranking.txt`) |
| :--- | :--- | :--- | :--- | :--- |
| `league_code` | `Div` (`E0`, `SP1`, `D1`, `I1`, `F1`, ...) | `Country` / Sheet (`ARG`, `BRA`, `MEX`, ...) | `competition` (`epl`, `la-liga`, ...) | Extracted 3-letter prefix (`ENG`, `ESP`, ...) |
| `match_date` | `Date` (`dd/mm/yy` or `dd/mm/yyyy`) + `Time` | `Date` + `Time` | `date` (`YYYY-MM-DD`) | Snapshot only (Dec 5) |
| `home_team` / `away_team` | `HomeTeam` / `AwayTeam` | `Home` / `Away` | `home` / `away` (`club` in logs) | `Club` suffix after `<COUNTRY> <RANK> ` |
| `home_goals` / `away_goals` | `FTHG` / `FTAG` | `HG` / `AG` | Parsed from `score` (`scored` / `missed`) | — |
| `result` (`H`/`D`/`A`) | `FTR` | `Res` | Derived from `score` (`result` in logs: `w`/`d`/`l`) | — |
| `home_xg` / `away_xg` | `HxG` / `AxG` (documented in `notes.txt`, rare in older CSVs) | Not present | `home_xg` / `away_xg` (plus `npxG`, `ppda`, `deep`) | — |
| `market_odds_1x2` | `PSH`/`PSD`/`PSA`, `PSCH`/`PSCD`/`PSCA`, `BFEH`/`BFED`/`BFEA`, `B365H` | `PSCH`/`PSCD`/`PSCA`, `BFECH`/`BFECD`/`BFECA`, `B365CH` | Understat win probs (`home_win_probability`, etc.) | — |
| `team_strength_elo` | — (computed longitudinally in Phase 1/2) | — | — | `Elo`, `Golo` (current calibration anchor) |

---

## 4. Data Quality & Entity Resolution Findings

1. **Entity Resolution Mismatches (Critical for Phase 1 Join)**:
   Cross-source samples from the Top-5 leagues confirm systematic naming divergences that require a deterministic alias table + normalized fuzzy validation:
   - **England (`E0` vs `epl` vs `ENG`):** `Man United` / `Man City` / `Nott'm Forest` (`Football-Data`) vs `Manchester United` / `Manchester City` / `Nottingham Forest` (`xgtables`) vs `Man City` / `Forest` (`Clubelo`).
   - **Spain (`SP1` vs `la-liga` vs `ESP`):** `Ath Bilbao` / `Ath Madrid` / `Betis` / `Espanol` / `Celta` (`Football-Data`) vs `Athletic Club` / `Atletico Madrid` / `Real Betis` / `Espanyol` / `Celta Vigo` (`xgtables`) vs `Atlético` / `Depor` (`Clubelo`).
   - **Germany (`D1` vs `bundesliga` vs `GER`):** `Ein Frankfurt` / `FC Koln` / `Dusseldorf` (`Football-Data`) vs `Eintracht Frankfurt` / `FC Cologne` / `Fortuna Duesseldorf` / `RasenBallsport Leipzig` (`xgtables`) vs `Bayern München` / `Düsseldorf` / `Frankfurt` / `Gladbach` (`Clubelo`).
   - **Italy (`I1` vs `serie-a` vs `ITA`):** `Inter` / `Milan` (`Football-Data`) vs `Inter` / `AC Milan` / `Parma Calcio 1913` (`xgtables`) vs `Internazionale` / `Milan` (`Clubelo`).
   - **France (`F1` vs `ligue-1` vs `FRA`):** `Paris SG` / `Clermont` (`Football-Data`) vs `Paris Saint Germain` / `Clermont Foot` (`xgtables`) vs `Paris SG` (`Clubelo`).

2. **Schema Drift Over Time (`Football-Data`)**:
   - Column counts evolve from `16–21` (`1993/94`) to `131–133` (`2025/26–2026/27`). Ingestion must align on a canonical union/subset with explicit type casting rather than assuming fixed column positions.
   - `15` CSVs use `cp1252` instead of `utf-8-sig` (e.g., German umlauts / Spanish accents in older files).

3. **Duplicate-Counting & Sparse Table Hazards (`xgtables`)**:
   - `player-match-histories.csv` (`476,019` rows) MUST NOT be summed with `appearances.csv` (`478,431` rows).
   - `formations.csv` (`80.0%` null), `player-profile-breakdowns.csv` (`84.44%` null), and `team-tactical-breakdowns.csv` (`93.33%` null) are too sparse for primary pipeline dependencies without fallback logic.
   - `2026/27` Understat data is not included in the `xgtables` CSV archive (archive stops at `2025/26`, i.e. `2026-05-24`), whereas `Football-Data` reaches `2026-12-04`. Phase 2 feature pipelines must gracefully handle matches without Understat xG (e.g., non-Top-5 leagues and `2026/27` matches).

4. **Clubelo Snapshot Limitation**:
   - Because `clubelo/ranking.txt` is a single snapshot (`1,757` clubs), historical pre-match Elo ratings (`1993–2026`) MUST be computed sequentially (`shift(1)`) from canonical match results in Phase 1/2, using `clubelo/ranking.txt` as an external sanity/calibration benchmark for current team ratings.
