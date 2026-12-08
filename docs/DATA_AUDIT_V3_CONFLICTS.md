# Auditoría Forense de Fuentes v3.0 y Catálogo de Conflictos (Fase 9)

**Fecha de auditoría:** `2026-12-08`  
**Script generador:** [`src/ingestion/audit_v3_expansion.py`](../src/ingestion/audit_v3_expansion.py)  
**Artefacto de resumen:** `data/interim/phase9_audit_summary.json` (ignorado por Git)  
**Catálogo Opta asociado:** [`config/opta_league_ratings.json`](../config/opta_league_ratings.json)  
**Integridad de fuente cruda:** `base_informativa/` intacta (`3,609` archivos, `1,663.087 MB` totales, solo lectura verificada por fingerprint pre/post).

---

## 1. Inventario Completo de las 10 Nuevas Fuentes

Las 10 nuevas carpetas dentro de `base_informativa/` suman **`1,476.45 MB`** crudos (`1,894 + 667 + ... = 3,341` archivos de datos/metadatos). Ninguna contenía `.zip` pendientes de descompresión.

| # | Carpeta en `base_informativa/` | Formato(s) | Archivos | Tamaño Crudo (MB) | Tablas / Archivos Principales | Filas Totales | Rango Temporal / Temporadas | Codificación / Delimitador |
|---|---|---|---|---:|---|---:|---|---|
| 1 | `Big Five European soccer leagues data 1995-2020` | `.csv`, `.txt` | 2 | 3.714 | `BIG FIVE 1995-2019.csv` (`15` cols) | 44,269 | `1995`–`2019` (`1995-07-19` a `2020-03-11`, 25 temp.) | `utf-8-sig`, `,` |
| 2 | `European Soccer Database 2008-2016` | `.sqlite`, `.txt` | 2 | 298.589 | 7 tablas (`Match` 115 cols, `Player` 7, `Player_Attributes` 42, `Team` 5, `Team_Attributes` 25, `League`, `Country`) | 222,497 (`25,979` partidos, `183,978` atr. jugador) | `2008/2009`–`2015/2016` (atr. desde `2007-02-22`) | SQLite3 (solo lectura) |
| 3 | `Football Data from Transfermarkt` | `.csv`, `.txt` | 13 | 872.464 | 12 CSVs (`game_lineups` 3.18M, `appearances` 1.89M, `game_events` 1.27M, `player_valuations` 656k, `club_games` 178k, `transfers` 175k, `games` 89k, `players` 50k, `clubs` 796, `competitions` 65, `countries` 124, `national_teams` 124) | 7,492,435 | Partidos `2006-06-09`–`2026-07-06`; Valuaciones `2000-01-20`–`2026-06-12`; Traspasos `1993`–`2030` | `utf-8-sig`, `,` |
| 4 | `FOOTBALL EVENTOS 2011-2017` | `.csv`, `.txt` | 3 | 174.445 | `ginf.csv` (`18` cols), `events.csv` (`22` cols) | `10,112` partidos / `941,009` eventos | `2011-08-05`–`2017-01-22` (temp. `2012`–`2017`) | `utf-8-sig`, `,` |
| 5 | `Historico de Premier League 1992–2024` | `.csv`, `.json` | 1,333 | 9.050 | `clubs.csv` (`51` filas) + `666` CSVs y `666` JSONs en `DATA_CSV/Season_1992..2024` | 23,926 registros plantilla (`6,807` IDs únicos) | `Season_1992`–`Season_2024` (33 temporadas) | `utf-8-sig`, `,` |
| 6 | `Lionel Messi vs Cristiano Ronaldo  - Club Goals` | `.csv`, `.txt` | 2 | 0.162 | `data.csv` (`14` cols) | 1,413 (`710` CR7, `703` Messi) | `2002-10-07`–`2023-03-18` (22 temp.) | `utf-8-sig`, `,` |
| 7 | `Messi, Neymar, Ronaldo, Lewandowski All Goals` | `.csv`, `.txt` | 5 | 0.267 | `ronaldo.csv` (`824`), `messi.csv` (`800`), `lewandowski.csv` (`629`), `neymar.csv` (`377`) (`12` cols c/u) | 2,630 | `2002-07-10`–`2026-12-01` | `utf-8-sig`, `,` |
| 8 | `Ronaldo CR7 All Goals GOAT` | `.csv`, `.txt`, `.md` | 3 | 0.099 | `ronaldo_goals_kaggle_ready.csv` (`16` cols) | 816 | `2002-07-10`–`2026-12-01` (24 temp.) | `utf-8-sig`, `,` |
| 9 | `Teams and players stats from FBRef` | `.csv`, `.ipynb`, `.py`, `.txt`, `.md` | 1,901 | 8.310 | 12 tablas/club × `157` carpetas club (`players`, `shooting`, `passing`, `pass_types`, `possession`, `defensive_actions`, `g_e_s_creation`, `miscellaneous_stats`, `playing_time`, `goalkeepers`, `advanced_goalkeeping`, `matches`) | 54,348 filas totales (incl. filas resumen/cabecera) | `2023-2024` (8 ligas: Top-5 EU, Eredivisie, Brasil Serie A, Segunda Div.) | `utf-8-sig`, `,` |
| 10 | `UNDERSTAT 2014-2023` | `.csv`, `.txt` | 31 | 109.325 | 6 ligas (`EPL`, `La_Liga`, `Bundesliga`, `Serie_A`, `Ligue_1`, `RFPL`) × 5 archivos (`player.csv`, `match_info.csv`, `match_data.csv`, `season.csv`, `shot_data.csv`) | `34,100` player-season, `20,475` match_info, `20,586` match_data, `41,744` season, `515,220` tiros | `2014`–`2023` (10 temp. completas; `player.csv` y `season.csv` incluyen inicio `2024`) | Mixto (`;` en `EPL/Bundesliga/La_Liga` para `match_*`/`shot_data`, `,` en el resto) |

### Detalle de Nulos Críticos Observados
- **`European Soccer Database (Match)`**: `45.28%` de nulos en XMLs (`goal`, `foulcommit`, `card`), `7.01%`–`7.08%` en coordenadas `X/Y`, `4.71%`–`5.99%` en IDs de alineación, `13.04%` en cuotas `B365H/D/A`. En `Team_Attributes`, `buildUpPlayDribbling` tiene `66.46%` de nulos.
- **`Transfermarkt`**: `clubs.total_market_value` tiene `100.0%` de nulos; `players.market_value_in_eur` `17.19%`; `players.contract_expiration_date` `37.03%`; `transfers.transfer_fee` `35.12%`; `transfers.market_value_in_eur` `38.91%`; `games.home_club_position` `28.53%`; `game_events.player_assist_id` `85.23%`. `appearances.csv` (`0.0%` nulos en goles, asistencias, tarjetas, minutos).
- **`FOOTBALL EVENTOS`**: `events.player` `6.48%` nulos; `events.player2` `69.04%` nulos; `events.situation` `75.65%` nulos; `events.bodypart` `75.64%` nulos; `ginf.csv` `0.0%` nulos en llaves/goles.
- **`Historico Premier League 1992–2024`**: `status` `44.9%` nulos, `joined` `17.02%`, `foot` `13.5%`, `height` `7.77%`, `signedFrom` `7.32%`, `marketValue` `6.09%`, `name/id/position` `0.0%`.
- **`UNDERSTAT 2014-2023`**: `0.0%` nulos en `player.csv`, `match_info.csv` y `season.csv`; en `Ligue_1/match_data.csv` `2.71%` nulos en `goals_h/a` y `xG_h/a`; en `shot_data.csv` `25.81%`–`27.58%` nulos en `player_assisted` (tiros sin pase previo).
- **`FBRef`**: `0.0%` nulos en CSVs (los valores faltantes vienen codificados como cadenas vacías o filas repetidas de cabecera/totales; `matches.csv` requiere normalización de columnas espaciadas).

---

## 2. Mapa de Integración al Lakehouse v3.0, Catálogo Opta y Presupuesto de Disco

### 2.1 Cobertura del Catálogo Opta Power Ranking (`config/opta_league_ratings.json`)
- **Snapshot `2026-12-08`**: `45` ligas con rating `overall` oficial y factor normalizado `factor_vs_epl = overall / 92.9`.
- **Cobertura sobre `matches_canonical.parquet` (`38` ligas activas):**
  - **`33` ligas mapeadas** (`E0: 92.9` -> `1.000`, `D1: 87.6` -> `0.943`, `SP1: 87.4` -> `0.941`, `I1: 87.1` -> `0.938`, `F1: 86.3` -> `0.929`, ..., `E3: 69.5` -> `0.748`).
  - **`5` ligas activas sin rating Opta en el snapshot:** `CHN` (`Elo medio 1452.48`), `EC` (`1142.35`), `SC1` (`1379.05`), `SC2` (`1285.77`), `SC3` (`1139.75`).
  - **`12` ligas del catálogo Opta no presentes aún en `matches_canonical`:** `COL (80.5)`, `ECU (80.5)`, `CZE (80.3)`, `CHL (79.2)`, `PRY (78.8)`, `HRV (78.6)`, `HUN (78.4)`, `URY (78.1)`, `CYP (77.3)`, `PER (76.6)`, `SAU (76.5)`, `EGY (76.2)` (varias cubiertas por `Transfermarkt/competitions.csv` como `KR1` Croacia, `TS1` Rep. Checa, `SA1` Arabia Saudita).
  - *Nota de integridad:* Las métricas `top_10`, `top_5` y las 55 ligas restantes del Top-100 Opta quedaron explícitamente en `null` en el JSON por no formar parte del snapshot entregado.

### 2.2 Presupuesto Actual vs. Proyección Lakehouse v3.0 (`<= 95 MB`)
- **Presupuesto actual verificado:** `data/processed/` (`51.74 MB`) + `models/` (`1.65 MB`) = **`53.39 MB`** (margen disponible hasta `95.00 MB`: **`41.61 MB`**).
- **Medición empírica de compresión `parquet` (`zstd` nivel 9) realizada en Fase 9:**
  - Ingestar tablas crudas transaccionales de Transfermarkt sin agregación (`appearances.csv` ≈ `21.50 MB`, `game_lineups.csv` > `30 MB`, `game_events.csv` > `12 MB`) y `events.csv` completo (`16.17 MB` con texto de comentario) **excedería el límite de `95 MB`** (`> 135 MB`).
  - Por ello, la arquitectura recomendada para Fase 10 aplica **curaduría columnar y agregación analítica**:

| Fuente | Aporte Único al Lakehouse v3.0 | Estrategia de Ingesta (Fase 10) | Peso Estimado `.parquet` (`zstd-9`) |
|---|---|---|---:|
| **Baseline v2.0** (`processed/ + models/`) | 15 tablas maestras + modelos | Se mantiene base actual | **53.39 MB** |
| **1. Big Five 1995–2019** | Backfill de `+868` partidos Top-5 EU faltantes en `2002–2004` + columnas `Round`, `GGD` | Fusión incremental en `matches_canonical.parquet` | **+0.10 MB** |
| **2. Understat 2014–2023** | Backfill `2014–2016` Top-5 EU (`5,477` partidos xG, `7,962` player-seasons, `137,099` tiros) + **toda `RFPL`/`RUS` (`2,393` partidos xG, `4,938` player-seasons, `60,718` tiros)** + coordenadas `X/Y` | Backfill xG en `matches_canonical` + `player_seasons_360` + `shot_events_compact` (`2014–2016` + `RFPL` o agregación Shot-Zone DNA sin texto) | **+3.90 MB** |
| **3. Transfermarkt** | `50,149` perfiles (`92.02%` cobertura sobre `player_career_360`), `656,301` valuaciones de mercado, `175,165` traspasos reales (`transfer_fee`), `appearances` para ligas no-Top5 (`ARG, BRA, MEX, RUS, POR, NED, BEL, TUR, SCO...`) | `player_market_valuations` (series limpias, sin URLs) + `player_transfers_tm` + `player_seasons_global_tm` (agregado de `appearances` por jugador-temporada-competición; **no** materializar `game_lineups` ni `game_events` crudos) | **+9.50 MB** |
| **4. FBref 2023–2024** | Métricas tácticas no presentes en Understat: `SCA/GCA`, pases progresivos `PrgP`, acarreos `PrgC`, presión/entradas (`Tkl+Int`), duelos aéreos, `PSxG` porteros (`8` ligas incl. `BRA`, `N1`, `SP2`) | Tabla consolidada `player_fbref_2023_tactical.parquet` (`~4,900` jugadores tras deduplicar clubes y cabeceras) | **+0.75 MB** |
| **5. European Soccer DB 2008–2016** | `Player_Attributes` EA/FIFA (`183,978` snapshots de `11,060` jugadores: `overall_rating`, `potential`, `dribbling`, `finishing`, `stamina`, etc.) + `Team_Attributes` (`1,458` estilos tácticos `2010–2015`) | `player_fifa_attributes_hist.parquet` (resumen anual/pico o serie sin redundancia) + `team_tactical_styles_esd.parquet` | **+2.50 MB** |
| **6. Football Events 2011–2017** | `941,009` micro-eventos (`shot_place`, `location`, `bodypart`, `assist_method`, `situation`, `fast_break`, faltas y tarjetas por jugador en `9,074` partidos) | Agregado jugador-temporada y partido-equipo **eliminando columna `text`** (`events_player_season_2011_2017.parquet`) | **+2.20 MB** |
| **7. Premier League 1992–2024** | `23,926` registros de plantillas históricas EPL (`1992–2024`, `6,807` IDs con `55.08%` cruce exacto con `Transfermarkt.player_id`) | `epl_historical_rosters_1992_2024.parquet` (metadatos de plantilla y edad/altura/club previo) | **+0.45 MB** |
| **8–10. GOAT Goals (3 carpetas)** | Registro gol-a-gol unificado de Messi, CR7, Neymar y Lewandowski (minuto, tipo de remate, asistente, marcador parcial) | Tabla maestra deduplicada `goat_goals_verified.parquet` | **+0.15 MB** |
| **TOTAL PROYECTADO v3.0** | — | — | **~72.94 MB** (`<= 95.00 MB`, holgura **~22 MB**) |

---

## 3. Catálogo Explícito de Errores, Solapamientos y Conflictos Detectados

A continuación se listan los **12 conflictos y errores críticos** detectados programáticamente en Fase 9, con evidencia verificada y opciones de resolución para aprobar antes de Fase 10.

### Conflicto 1 — `Historico de Premier League 1992–2024` NO contiene resultados de partidos (`1992/93` sigue ausente)
- **Evidencia:** Los `666` CSVs bajo `DATA_CSV/Season_1992..2024` tienen columnas `['position', 'foot', 'joinedOn', 'name', 'height', 'id', 'nationality', 'signedFrom', 'age', 'dateOfBirth', 'currentClub']`. `Season_1992` contiene `22` archivos de clubes (`639` jugadores), **cero marcadores o fixtures**.
- **Impacto:** `matches_canonical.parquet` sigue iniciando en `1993-07-23` (`E0` `1993/94`); no se puede backfillear la temporada inaugural `1992/93` desde esta carpeta.
- **Opciones de resolución:**
  - **Opción A (Recomendada):** Ingestar esta fuente exclusivamente como **dimensión histórica de plantillas EPL (`1992–2024`)** enlazando su campo `id` directamente con `Transfermarkt.player_id` (`55.08%` de match exacto ya verificado).
  - **Opción B:** Descartar los `.json` duplicados (`DATA_JSON`) y extraer la temporada `1992/93` de partidos desde `Football-Data.co.uk` si se provee posteriormente.

### Conflicto 2 — `UNDERSTAT 2014-2023` tiene granularidad jugador-temporada en `player.csv` (no por partido) y traslape parcial `2024`
- **Evidencia:**
  1. `player.csv` (`34,100` filas) agrega estadísticas por jugador y año (`year` `2014..2024`). **No existen registros por partido** equivalentes a `player_appearances_top5.parquet` (`478,431` filas, `2017–2025`), salvo lo reconstruible parcialmente desde `shot_data.csv` (solo jugadores que dispararon).
  2. En el rango común `2017–2023` (`19,063` pares jugador-temporada-liga emparejados): **`goals` coincide al 99.997%** (`34,084` vs `34,085`, solo **1** fila difiere: `player_id=6917`, `SP1 2023`, `3` vs `4`), **`assists` coincide 100% (`0` diferencias en `23,828` asistencias)**, `xG` difiere `> 0.05` en solo `12` filas (máx. `1.2628`), y `minutes` difiere en `30` filas.
  3. Sin embargo, `player.csv` trae **`2,137` filas parciales de `2024`** (y `388` en `RFPL`) hasta oct-2024, que chocarían con la temporada completa `2024` ya existente en `player_appearances_top5.parquet`.
- **Opciones de resolución:**
  - **Opción A (Recomendada):** Usar `UNDERSTAT 2014-2023` **exclusivamente para `2014–2016` en Top-5 EU** (`7,962` player-seasons, `5,477` partidos xG, `137,099` tiros) + **toda `RFPL`/`RUS` (`2014–2023`, `2,393` partidos xG, `4,938` player-seasons, `60,718` tiros)** + enriquecimiento de coordenadas de tiro (`shot_data.csv` `2014–2023`), preservando `xgtables` como fuente canónica `2017–2025`.
  - **Opción B:** Reemplazar `2017–2023` con `UNDERSTAT 2014-2023` en `player_seasons_360` (no recomendado porque perdería granularidad partido-a-partido `2017–2025`).

### Conflicto 3 — Error de escala `×1000` en coordenadas `X, Y` de `UNDERSTAT/shot_data.csv` y delimitadores heterogéneos
- **Evidencia:**
  1. De `515,220` tiros, **`32,054` filas tienen `X > 1.0`** (máx. `995.0`) y **`26,377` filas tienen `Y > 1.0`** (máx. `995.0`), confirmando el bug documentado en `diccionario.txt` (`0.435` guardado como `435`).
  2. `EPL`, `Bundesliga` y `La_Liga` usan delimitador `;` en `match_data.csv`, `match_info.csv` y `shot_data.csv`, mientras `Ligue_1`, `Serie_A` y `RFPL` usan `,`.
  3. `Ligue_1/match_data.csv` tiene `2.71%` de partidos sin resultado/xG (`3,726` filas en `match_data.csv` vs `3,623` en `match_info.csv` por partidos cancelados/COVID o no jugados).
- **Opciones de resolución:**
  - **Opción A (Recomendada):** Aplicar autodetección de delimitador por archivo, filtrar `isResult == True` (o `match_info.csv` válido), y normalizar `coord = np.where(coord > 1.0, coord / 1000.0, coord)` verificando `0 <= X, Y <= 1`.

### Conflicto 4 — `Big Five 1995-2019.csv`: formato de fecha no estándar, `+868` partidos extra (`2002–2004`) y truncamiento COVID (`2019/20`)
- **Evidencia:**
  1. **100% de las fechas (`44,269/44,269`) fallan `pd.to_datetime`** porque traen prefijo de día y sufijo de jornada entre paréntesis: ej. `"(Sat) 19 Aug 1995 (W1)"`. Al limpiar `\([^)]*\)`, **`0/44,269` fechas fallan** (`1995-07-19` a `2020-03-11`).
  2. El código de país usa `FR` e `IT` (en lugar de `FRA`/`ITA`), y `matches_canonical.parquet` muestra déficits históricos importantes en `2002–2004` (`F1 2002: 191 vs 380`, `F1 2003: 223 vs 380`, `D1 2003: 194 vs 306`, `I1 2003: 194 vs 306`, `SP1 2004: 268 vs 380`, `E0 2003/2004: 335 vs 380`), sumando **`+868` partidos recuperables** desde `Big Five`.
  3. En `2019/20`, `Big Five` se truncó en marzo de 2020 por COVID (`-82` en `D1`, `-92` en `E0`, `-124` en `I1`, `-110` en `SP1`), donde `matches_canonical` sí está completo.
- **Opciones de resolución:**
  - **Opción A (Recomendada):** Usar `matches_canonical` (`Football-Data`) como fuente primaria siempre que exista el partido (conserva cuotas y tiros/córners/tarjetas), e insertar desde `Big Five` únicamente los partidos no existentes por `(league_code, match_date, home_team_id, away_team_id)` — recuperando ~`868` partidos históricos de `2002–2004` y anotando `Round` para el tramo `1995–2019`.

### Conflicto 5 — `FBRef`: carpeta de club duplicada (`Wolverhampton`), columnas con espacios (`D a t e`) y filas resumen embebidas
- **Evidencia:**
  1. En `2023-2024/EPL/` hay **21 carpetas** para una liga de 20 equipos: `Wolverhampton` y `Wolverhampton Wanderers` contienen exactamente los mismos `41` registros (`w1.equals(w2) == True`).
  2. Todos los `157` archivos `matches.csv` tienen los nombres de columna separados por espacios letra a letra (`'D a t e'`, `'T i m e'`, `'x G'`, `'G F'`).
  3. Todos los CSVs de jugadores incluyen `2` filas resumen al final (`Squad Total` y `Opponent Total` -> `314` filas detectadas por tabla sobre `157` clubes).
  4. `Age` viene en formato `YY-DDD` (años-días) y `Nation` duplicado (`eng ENG`).
- **Opciones de resolución:**
  - **Opción A (Recomendada):** Deduplicar clubes por contenido/alias antes de concatenar (`Wolverhampton` -> `Wolverhampton Wanderers`), eliminar espacios en encabezados de `matches.csv` (`col.replace(" ", "")`), filtrar `Player` excluyendo `Squad Total`/`Opponent Total`/`Player`, y parsear `Age` a `float` (`YY + DDD/365.25`).

### Conflicto 6 — `Transfermarkt`: colisión de código `SC1`, fechas futuras `2027–2030` y `1,324` homónimos
- **Evidencia:**
  1. **Colisión crítica de códigos de liga:** En Transfermarkt `SC1` = *Scottish Premiership* (1ª división), mientras en `matches_canonical` `SC1` = *Scottish Championship* (2ª división) y la 1ª división escocesa es **`SC0`**. Igualmente `L1` = Bundesliga (`D1`), `GB1` = Premier League (`E0`), `ES1` = `SP1`, `IT1` = `I1`, `FR1` = `F1`, `NL1` = `N1`, `PO1` = `P1`, `BE1` = `B1`, `TR1` = `T1`, `GR1` = `G1`, `RU1` = `RUS`, `A1` = `AUT`, `C1` = `SWZ`, `DK1` = `DNK`, `PL1` = `POL`, `RO1` = `ROU`, `SE1` = `SWE`, `NO1` = `NOR`, `JAP1` = `JPN`, `ARG1` = `ARG`, `BRA1` = `BRA`, `MEX1` = `MEX`, `MLS1` = `USA`.
  2. `transfers.csv` contiene **`58` registros con `transfer_date >= 2027-01-01`** (hasta `2030-06-30`, pre-acuerdos o retornos de cesión futuros) y `96,085` traspasos con `transfer_fee == 0` (libres/cesiones) más `35.12%` nulos.
  3. `players.csv` tiene `50,149` `player_id` vs `48,825` `name` únicos (**`1,324` colisiones por homonimia**), por lo que cruzar por nombre sin desambiguar por fecha de nacimiento / club / temporada causaría joins erróneos.
  4. `clubs.csv` (`total_market_value` `100%` NULL) y solo `106/1,328` nombres normalizados coinciden exactamente con `matches_canonical` (ej. `"FC Bayern München"` vs `"Bayern Munich"`).
- **Opciones de resolución:**
  - **Opción A (Recomendada):** Definir diccionario explícito `TM_COMP_TO_CANONICAL` (mapeando `SC1 -> SC0`), filtrar `transfer_date <= cutoff_date` (o etiquetar `is_future_scheduled`), resolver homónimos usando `(normalized_name, team_alias, birth_year / season)` y nunca por nombre puro, y derivar valor de plantilla desde `player_valuations.csv`.

### Conflicto 7 — `Opta Power Ranking`: `5` ligas activas sin score Opta y ausencia de sub-escalas `top_10` / `top_5`
- **Evidencia:** De las `38` ligas activas en `matches_canonical.parquet`, `33` tienen rating Opta `overall` en el corte `2026-12-08`, pero **`CHN`, `EC`, `SC1`, `SC2`, `SC3`** no están en las 45 ligas suministradas (ni se proveyeron `top_10`, `top_5`, ni las 55 ligas restantes del Top-100).
- **Opciones de resolución:**
  - **Opción A (Recomendada):** Estimar `opta_overall_imputed` para las `5` ligas faltantes mediante regresión calibrada sobre su `team_elo_current` medio/top-5 (con bandera `is_opta_imputed = True`) en Fase 10, manteniendo el JSON fuente limpio sin valores inventados.
  - **Opción B:** Proveer manualmente los valores Opta oficiales de `CHN`, `EC`, `SC1`, `SC2`, `SC3` y `top_10`/`top_5` si se requiere exactitud oficial.

### Conflicto 8 — `GOAT Goals (3 carpetas)`: corrupción Excel (`Dec-13`), ceros falsos en asistencias y discrepancias en conteo de CR7/Messi
- **Evidencia:**
  1. `Lionel Messi vs Cristiano Ronaldo - Club Goals/data.csv` tiene la temporada `"12/13"` corrompida por Excel a **`"Dec-13"`**, se detiene en `2023-03-18` (`CR7: 710`, `Messi: 703`), y deja `460` nulos (`32.55%`) en `Goal_assist`.
  2. `Messi, Neymar, Ronaldo, Lewandowski All Goals` y `Ronaldo CR7 All Goals GOAT` dicen *"All Goals"* pero son **100% goles de clubes** (`0` goles con selecciones nacionales). Además codifican goles sin asistencia como texto (`"Not reported"`, `"Solo run"`, `"Penalty"`) dando `0%` de nulos aparentes.
  3. Conteo divergente para Cristiano Ronaldo: `824` goles en `ronaldo.csv` vs `816` en `ronaldo_goals_kaggle_ready.csv` (`8` goles de diferencia en `Al-Nassr`: `123` vs `115`, incluyendo `AFC Champions League Two` en `ronaldo.csv`). Para Messi: `messi.csv` (`800` goles) incluye `6` goles con `FC Barcelona B` y `90` con `Inter Miami CF`, mientras `dataset1` (`703`) los excluye.
  4. Ambas fuentes recientes llegan hasta `2026-12-01` (fecha coherente con corte `2026-12-08`).
- **Opciones de resolución:**
  - **Opción A (Recomendada):** Tomar `Messi, Neymar, Ronaldo, Lewandowski All Goals` como fuente maestra de goles de club (`824` CR7, `800` Messi, `629` Lewandowski, `377` Neymar), reconstruir `Season` desde `Date` (eliminando `"Dec-13"`), normalizar `Assist` convirtiendo `"Not reported"`/`"None"`/`"Solo run"`/`"Penalty"` a `NULL`, y enriquecer con `stage`/`goal_minute_bucket` de `CR7 All Goals GOAT` por `(match_date, team, opponent, goal_minute)`.

### Conflicto 9 — `FOOTBALL EVENTOS 2011-2017`: `1,038` partidos sin eventos y `69%–75%` de nulos estructurales
- **Evidencia:** `ginf.csv` lista `10,112` partidos (`2011-08-05` a `2017-01-22`), pero **`1,038` partidos (`adv_stats = FALSE`) no tienen ni un solo registro en `events.csv`** (`9,074` con eventos). En `events.csv`, `player` es nulo en `6.48%` y `player2` en `69.04%`. Además sus códigos de liga (`E0, F1, I1, SP1, D1`) coinciden con `matches_canonical`, pero su `season` usa año de fin (`2012..2017` vs nuestro `season_start_year` `2011..2016`).
- **Opciones de resolución:**
  - **Opción A (Recomendada):** Mapear `season_start_year = season - 1`, unir `ginf.csv` contra `matches_canonical` por `(league_code, date, home_team, away_team)`, y agregar `events.csv` (sin `text`) únicamente para los `9,074` partidos con `adv_stats == TRUE`.

### Conflicto 10 — `European Soccer Database 2008-2016`: XMLs faltantes (`45.28%`) y `buildUpPlayDribbling` nulo (`66.46%`)
- **Evidencia:** De `25,979` partidos en `Match`, `11,763` (`45.28%`) carecen de los blobs XML (`goal`, `foulcommit`, `card`), concentrándose las ligas secundarias. En `Team_Attributes`, `buildUpPlayDribbling` falta en `66.46%` (EA Sports introdujo el atributo después de 2014). Los `11` campeonatos ya existen en `matches_canonical`.
- **Opciones de resolución:**
  - **Opción A (Recomendada):** No duplicar `Match` ni cuotas de `ESD` (ya cubiertos por `matches_canonical`); extraer exclusivamente `Player` + `Player_Attributes` (`183,978` filas, `0.45%` nulos) y `Team_Attributes` (`1,458` filas, imputando o dejando nulo `buildUpPlayDribbling` pre-2014).

### Conflicto 11 — Fragmentación de Entity Resolution entre fuentes (`Transfermarkt` vs `Canonical` vs `FBRef` vs `ESD`)
- **Evidencia:** El cruce exacto por nombre normalizado de clubes `Transfermarkt` vs `matches_canonical` solo alcanza `106/1,328` (`7.98%`) por sufijos (`FC`, `CF`, `SC`, `United`, `1. FC`, acentos), y `ESD` alcanza `80/1,328`, aunque en jugadores `Transfermarkt` cubre **`92.02%` (`7,126/7,744`)** de `player_career_360`.
- **Opciones de resolución:**
  - **Opción A (Recomendada):** Extender `src/ingestion/entity_resolution.py` en Fase 10 con reglas de normalización de sufijos de club + match por `(fecha_partido, marcador, liga)` para alinear `games.csv`/`ginf.csv`/`BIG FIVE` contra `matches_canonical`, y crear una tabla puente `dim_player_crosswalk.parquet` uniendo `understat_id` ↔ `transfermarkt_player_id` ↔ `fbref_name` ↔ `esd_player_api_id`.

### Conflicto 12 — Presupuesto de disco (`95 MB` máx.) vs. Volumen de tablas de eventos y alineaciones (`Transfermarkt` + `Events`)
- **Evidencia:** `appearances.csv` (`189 MB` CSV -> `~21.5 MB` Parquet), `game_lineups.csv` (`397 MB` CSV -> `~35 MB` Parquet), `game_events.csv` (`171 MB` CSV) y `events.csv` (`173 MB` CSV -> `~16.2 MB` Parquet) superarían `135 MB` en conjunto, rompiendo la restricción de despliegue Streamlit (`<= 95 MB`).
- **Opciones de resolución:**
  - **Opción A (Recomendada):** Prohibir la escritura de tablas de alineaciones/comentarios crudos en `data/processed/`. Guardar solo tablas analíticas agregadas o compactas (`zstd` nivel 9) proyectando un total de **`~72.9 MB`** (`~22 MB` de margen bajo `95 MB`).
