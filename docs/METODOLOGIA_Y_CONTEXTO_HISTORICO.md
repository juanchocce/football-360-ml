# Metodología Estadística Anti-Sesgo y Contexto Histórico del Fútbol (1992–2026)

**Proyecto:** `football-360-ml` (Data Lakehouse Unificado v3.0)  
**Última actualización:** `2026-12-08`  
**Ámbito:** 38 ligas globales (`302,662` partidos `1993–2026`), `55,090` futbolistas en crosswalk maestro (`dim_players.parquet`), `33,223` jugador-temporadas Top-5 EU (`2014–2025`), `542,462` disparos espaciales (`player_shot_dna.parquet`), ADN táctico de `38` ligas (`league_dna_360.parquet`) y `2,630` goles oficiales de club en el Laboratorio GOAT (`2002–2026`).

---

## 1. Arquitectura Estadística Anti-Sesgo

El análisis comparativo entre eras, ligas y posiciones falla sistemáticamente si se mezclan métricas observadas con modelos probabilísticos, si se premian muestras pequeñas o si se compara un lateral contra un delantero centro en la misma escala. El Lakehouse v3.0 aplica **seis reglas metodológicas obligatorias**:

### 1.1 Separación Estricta en Tres Niveles de Información
1. **Nivel 1 — Hechos Reales Observables:** `goals`, `np_goals` (goles sin penalti), `penalties = max(0, goals - np_goals)`, `assists`, `yellow`, `red`, `minutes`. Los penaltis se aíslan siempre de la producción en juego abierto para evitar distorsión por jerarquía de lanzador.
2. **Nivel 2 — Probabilidades Esperadas (Datos Ópticos / Modelos xG):** `xg`, `npxg`, `xa`, `psxg_net` (`PSxG +/-` de FBRef para arqueros). **Regla de no fabricación:** cuando una temporada o liga carece de cobertura óptica (ej. `psxg_net` fuera de `2023/24` o ligas sin tracking), el campo permanece estrictamente `NaN` y nunca se imputa con `0`.
3. **Nivel 3 — Construcción, Progresión y Acciones Defensivas:** `key_passes`, `xg_chain`, `xg_buildup`, más las métricas FBRef `2023/24` (`progressive_passes`, `sca`, `tackles_won`, `interceptions`, `aerials_won`).

### 1.2 Normalización Per-90 y Filtro de Calificación
- Todas las tasas de producción se expresan **por 90 minutos** (`metric_90 = metric * 90 / minutes`) para eliminar el sesgo de disponibilidad en comparaciones de eficiencia.
- **Filtro de calificación para Z-Score:** un jugador-temporada califica si cumple `minutes >= 900` o `minutes >= 40%` del máximo de minutos de su liga-temporada (`is_zscore_qualified`). Para rankings generales y percentiles de carrera (`global_tier`, `personal_era`) se aplica un piso mínimo de `450` minutos (`MIN_QUALIFIED_MINUTES`).

### 1.3 Índice Z-Score Estandarizado por Posición (`position_zscore`) y Ajuste Opta
Para comparar justamente a jugadores de roles distintos (`GK`, `DF`, `MF`, `FW`) sin sesgo ofensivo:
1. Se calcula una métrica compuesta específica por posición (`pos_composite_90`):
   - **Delanteros (`FW`):** énfasis en `npg_90` (`0.35`), `npxg_90` (`0.25`), `assists_90` (`0.15`), `xa_90` (`0.10`), `key_passes_90` (`0.10`) y `clutch_goals_90` (`0.05`).
   - **Mediocampistas (`MF`):** balance entre creación (`assists_90` `0.20`, `xa_90` `0.20`, `key_passes_90` `0.14`), llegada (`npg_90` `0.18`, `npxg_90` `0.14`), construcción (`xg_buildup_90` `0.10`) y progresión FBRef (`progressive_passes_90`, `sca_90`).
   - **Defensores (`DF`):** peso principal en salida limpia y participación (`xg_buildup_90` `0.28`, `xg_chain_90` `0.22`), contribución ofensiva (`npg_90`, `assists_90`, `key_passes_90`), acciones defensivas FBRef (`tackles_won + interceptions + 0.5 * aerials_won`) y penalización disciplinaria (`-0.10 * cards_90`).
   - **Arqueros (`GK`):** continuidad de titularidad, construcción desde atrás (`xg_buildup_90`), salvadas por encima de lo esperado (`psxg_net_90` cuando existe) y disciplina.
2. Dentro de cada cohorte calificada `(league_code, season_start_year, primary_position)` se estandariza:
   $$z_{\text{pos}} = \operatorname{clip}\!\left(\frac{x - \mu_{l,t,p}}{\sigma_{l,t,p}},\; -4.0,\; 5.0\right)$$
3. **Ajuste de Dificultad de Liga (Opta Power Ranking, corte `2026-12-08`):**
   $$\text{factor\_vs\_epl}(l) = \frac{\text{Opta\_Overall}(l)}{92.9}, \qquad z_{\text{opta}} = z_{\text{pos}} \times \text{factor\_vs\_epl}(l)$$
   Para las `5` ligas activas ausentes en el snapshot Opta (`CHN`, `EC`, `SC1`, `SC2`, `SC3`), el score se imputa mediante regresión lineal calibrada (`Elo medio de liga -> Opta overall`) sobre las `33` ligas mapeadas, preservando `is_imputed = true` en `data/interim/opta_league_ratings_complete.json`.
4. **Regla anti-sesgo de cambio de posición histórica:** en `2017–2025` se utiliza la posición modal real jugada en cada temporada (de `player_appearances_top5.parquet`), evitando evaluar como defensa a un jugador que actuó como extremo años antes; en `2014–2016` (donde Understat almacena conjuntos alfabéticos como `"D F M S"`) se prioriza la posición curada de `dim_players.parquet`.

### 1.4 Suavizado Bayesiano (`weighted_score`) y Doble Detección de Prime
Para impedir que un suplente con `500` minutos y un pico de varianza supere a un titular de `3,200` minutos, aplicamos contracción bayesiana hacia la media de la liga-temporada ($\bar{s}_{l,t}$) con un prior de $M_0 = 600$ minutos:
$$\text{weighted\_score} = \frac{m \cdot s_{90} + M_0 \cdot \bar{s}_{l,t}}{m + M_0}$$
Sobre `weighted_score` se definen dos capas ortogonales de lectura:
- **`personal_era` (intra-carrera):** compara cada temporada del jugador contra su propia distribución histórica (`Prime Personal` si $z_{\text{personal}} \ge 1.0$, `Nivel Alto` $\ge 0.25$, `Regular` $\ge -0.5$, `Temporada Baja` $< -0.5$).
- **`global_tier` (élite inter-jugadores por temporada):** `Galactico` ($\ge P_{99}$), `Estrella` ($P_{95}\text{–}P_{99}$), `Titular Top` ($P_{80}\text{–}P_{95}$), `Regular` ($P_{40}\text{–}P_{80}$) y `Bajo` ($< P_{40}$), acompañados por `season_rank_global` y `season_rank_position`.

### 1.5 Ponderación por Jerarquía de Rival y Momento Decisivo (*Clutch*)
No todos los goles valen lo mismo: marcar el `1-0` en el minuto `82` contra el líder tiene mucho mayor valor competitivo que anotar el `5-0` frente al colista.
- **Fuerza del rival:** $\text{rival\_factor} = \operatorname{clip}\!\left(\text{PPG}_{\text{rival}} / \text{PPG}_{\text{liga}},\; 0.55,\; 1.85\right)$.
- **Multiplicador situacional (*Clutch*)** a partir del marcador previo al gol (`xgtables/match-events.csv` `2017–2025` + `FOOTBALL EVENTOS 2011–2017` `2014–2016` + marcador `When Scored` en `goat_all_goals_360.parquet`):
  - Abrir marcador (`0-0 -> 1-0`) o romper empate: `1.35×` (`1.40×` si minuto $\ge 75$).
  - Gol del empate (`-1 -> 0`): `1.30×` (`1.45×` si minuto $\ge 75$).
  - Gol con ventaja/desventaja amplia ($|\Delta_{\text{antes}}| \ge 2$): `0.70×`.
  - Resto de situaciones: `1.00×`.
- **`points_won_estimate`:** diferencia marginal entre los puntos reales obtenidos por el equipo en el partido y los puntos contrafactuales con un gol menos.

### 1.6 ADN Táctico de Ligas (4 Índices `[0–100]` + Índice HHI de Competitividad)
Cada fila `(league_code, season_start_year)` de `league_dna_360.parquet` integra `matches_canonical`, `team_xg_logs`, `UNDERSTAT 2014–2023` (incluyendo `RFPL`), `FBRef 2023/24`, `FOOTBALL EVENTOS 2011–2017` y `European Soccer Database 2008–2016`:
1. **`physical_friction_index`:** faltas/partido + tarjetas ponderadas (`amarillas + 2.5 × rojas`) + agresividad defensiva ESD.
2. **`pace_intensity_index`:** `PPDA` invertido (mayor presión alta) + goles/partido + disparos/partido + transiciones rápidas (`fast_break`) + velocidad de transición ESD.
3. **`tactical_defensive_index`:** `xGA`/goles encajados invertidos + tasa de empates + intercepciones y bloqueos FBRef + presión defensiva ESD.
4. **`technical_possession_index`:** `%` pases completados + pases progresivos + regates exitosos (FBRef) + precisión de tiro + entradas peligrosas (`deep`) + juego de pase corto ESD.
5. **Índice HHI de Competitividad:** calcula el Índice Herfindahl-Hirschman sobre las cuotas de puntos de todos los equipos de la temporada, $\text{HHI} = \sum_{i=1}^{N} (p_i / \sum p_j)^2$, y su versión normalizada independiente del número de clubes $N$:
   $$\text{HHI}_{\text{norm}} = \frac{\text{HHI} - 1/N}{1 - 1/N} \in [0, 1]$$
   Valores más cercanos a `0` indican máxima paridad competitiva; valores más altos reflejan concentración extrema de puntos en pocos candidatos al título.

---

## 2. Contexto Histórico e Hitos Reglamentarios (1992–2026)

Toda interpretación longitudinal sobre `matches_canonical.parquet` (`1993–2026`), `league_dna_360.parquet` y `goat_all_goals_360.parquet` debe tener en cuenta las rupturas estructurales del fútbol profesional en estas tres décadas:

| Periodo / Temporada | Hito Estructural o Reglamentario | Impacto Directo en los Datos y Modelos |
|---|---|---|
| **1992/93** | Fundación de la Premier League (22 equipos, 42 jornadas) y transición de la Copa de Europa a UEFA Champions League. | `Historico de Premier League 1992–2024` aporta las plantillas desde `1992/93`; `matches_canonical` comienza en `1993/94` (`Football-Data`). |
| **1994/95 – 1995/96** | Adopción global definitiva de **3 puntos por victoria** (España `1995/96`, Alemania `1995/96`, Italia `1994/95`, Francia `1994/95`). | Incentivo estructural al ataque y caída gradual de los empates `0-0`; nuestro cálculo histórico de `league_thresholds_360` y `HHI` usa escala unificada de 3 pts para comparabilidad. |
| **1995/96** | **Sentencia Bosman (dic. 1995)** + reducción de la Premier League de **22 a 20 equipos** (`462 -> 380` partidos). | Aceleración de movilidad internacional de futbolistas, concentración de talento élite en el Top-5 EU y cambio en volumen anual de partidos/goles en Inglaterra. |
| **2002/03 – 2004/05** | Expansión de **Serie A de 18 a 20 equipos (`2004/05`)**, paridad histórica `2003/04` (Porto UCL, Arsenal *Invincibles*, Valencia LaLiga, Werder Bremen Bundesliga) y brechas históricas en CSVs clásicos. | En Fase 10 se recuperaron **`+868` partidos faltantes (`2002–2004`)** desde `Big Five 1995–2019` para restaurar temporadas completas de `306`/`380` jornadas en `D1`, `E0`, `F1`, `I1` y `SP1`. |
| **2008/09 – 2016/17** | Era de consolidación del fútbol posicional y presión tras pérdida (*Gegenpressing*), dominio bicéfalo Messi–Cristiano en LaLiga y debut de tracking óptico xG (`2014/15`). | Cubierto por `European Soccer Database` (`2008–2016`), `FOOTBALL EVENTOS` (`2011–2017`) y el backfill de `UNDERSTAT 2014–2016` (`7,962` jugador-temporadas y `137,099` tiros). |
| **2018/19 – 2019/20** | **Implantación masiva del VAR** en las 5 grandes ligas (Bundesliga/Serie A `2017/18`, LaLiga/Ligue 1 `2018/19`, Premier `2019/20`). | Incremento medible en penaltis señalados (motivo crítico para separar `np_goals` de `penalties` y `npxg` de `xg`), más revisión de fueras de juego milimétricos. |
| **2019/20 – 2020/21** | **Pandemia COVID-19:** suspensión de ligas (cancelación definitiva de Ligue 1 en jornada 28), partidos a puerta cerrada y compresión del calendario. | Caída temporal de la ventaja de localía (*Home Field Advantage* / `home_win_rate`) durante `2020/21` y truncamiento en marzo de `2020` de fuentes antiguas como `Big Five 1995–2019`. |
| **2020/21 – 2026** | **Regla permanente de 5 sustituciones** (antes 3) y ampliación del tiempo añadido efectivo (post-Qatar `2022`). | Mayor intensidad física sostenida (`pace_intensity_index`), incremento en minutos de jugadores de banquillo y mayor incidencia de goles *Clutch* después del minuto `75`. |
| **2021/22** | **Abolición de la regla del gol de visitante** en competiciones UEFA. | Menor conservadurismo táctico del equipo local en eliminatorias y mayor volumen de prórrogas. |
| **2024/25 – 2026** | **Nuevo formato Liga (36 equipos, Modelo Suizo) en UEFA Champions League** y reducción de Ligue 1 a **18 equipos (`2023/24`)**. | Más partidos de alta exigencia entre clubes de élite, aumento de rotaciones domésticas y ajuste del umbral de minutos en Francia (`34` jornadas = `3,060` min máximos). |

---

## 3. Gobernanza Anti-Leakage y Resolución de Conflictos v3.0

- **Anti-leakage estricto:** el recálculo de Elo sobre los `302,662` partidos de `matches_canonical.parquet` procesa los encuentros estrictamente ordenados por `(match_date, match_id)` registrando ratings previos antes de observar el marcador.
- **Trazabilidad de conflictos resueltos (`C1..C12`):**
  - `C1`: Plantillas EPL `1992–2024` integradas en `dim_players.parquet` (`6,807` IDs, `3,749` vinculados exactos a Transfermarkt).
  - `C2 / C3`: Extensión Understat restringida a `2014–2016` (cero duplicación en `2017–2023`: `34,084` goles exactos) y reescalado `/1000` de coordenadas `X, Y > 1.0` (`[0, 1]` verificado).
  - `C4`: Parsing de fechas `(Sat) 19 Aug 1995 (W1)` + mapeo `FR->F1`/`IT->I1` + backfill exacto de `+868` partidos `2002–2004`.
  - `C5`: Exclusión de carpeta duplicada `Wolverhampton` en FBRef, limpieza de encabezados espaciados (`D a t e -> Date`), eliminación de filas `Squad Total`/`Opponent Total` y parsing `YY-DDD`.
  - `C6 / C11`: Corrección `SC1 -> SC0` en Transfermarkt (`2,117` jugadores), descarte de `58` traspasos futuros `> 2026` y desambiguación de `492` candidatos homónimos mediante `(nombre_NFKD, birth_year, club_overlap)`.
  - `C7`: Imputación lineal `Elo -> Opta` para `CHN, EC, SC1, SC2, SC3`.
  - `C8`: Limpieza de `Dec-13` y `"Not Applicable"`/`"Not reported"` en `goat_all_goals_360.parquet` (`2,630` goles oficiales).
  - `C9 / C10 / C12`: Filtrado estricto a `9,074` partidos válidos en `FOOTBALL EVENTOS`, consulta solo lectura a SQLite (`Team_Attributes`) y compresión `float32 + zstd-9` manteniendo `data/processed/ + models/` en **`56.11 MB`** (muy por debajo de `85.0 MB` y del gate previo de `65.0 MB`).
