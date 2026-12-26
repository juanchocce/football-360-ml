# Documentación Técnica Completa — `football-360-ml` (v7.0.0)

> **Autor:** Juan Miguel Chocce Puma — Systems Engineer & BI/DS Analyst  
> **Stack:** Python 3.12 · Pandas / PyArrow · LightGBM · PyTorch · UMAP / Scikit-Learn · SHAP · SciPy · Plotly · Streamlit  
> **Estado:** Producción `v7.0.0` verificada (`112/112` tests en fases 1–30, soporte bilingüe `ES`/`EN` × `Dark`/`Light` en 14 vistas limpias, `44/44/44` paridad AST, `19/19` tablas con leyenda y formateo decimal estricto, peso combinado `data/processed/ + models/` = `34.16 MB`, archivo individual máximo `5.10 MB < 50.0 MB`, runtime eager UI `11.78 MB < 25.0 MB`).

---

## 1. Visión del Producto y Principios de Ingeniería

`football-360-ml` es una plataforma predictiva, de scouting ML, análisis táctico y simulación Monte Carlo construida sobre **302,662 partidos históricos** (`1992–2026`, `38` ligas globales calibradas con **Opta Power Ranking**), **`55,090` jugadores** en catálogo maestro (`33,223` jugador-temporadas `2014–2025`, `542,462` disparos espaciales) y **`2,630` goles de club del laboratorio GOAT** (`2002–2026`).

Cinco invariantes rigen todo el repositorio:
1. **Inmutabilidad de `base_informativa/`:** Todas las fuentes crudas permanecen estrictamente de solo lectura; las copias desempaquetadas viven en `data/raw/` (ignorado por Git).
2. **Cero Data Leakage Temporal (`.shift(1)` verificado por perturbación):** Toda estadística post-partido (`goles`, `tiros`, `córneres`, `tarjetas`, `xG`, `PPDA`, `cuotas de cierre`, `sharp_move`) queda bloqueada de las matrices `X` y se agrega cronológicamente por `team_id` aplicando `.shift(1)`. Una prueba automatizada perturba goles, tiros, `xG` y minutos del último partido y verifica `assert_frame_equal` sobre las features pre-partido. En talento Sub-23 (`sub23_crack_lgbm.joblib`), toda feature de entrada pertenece a la temporada `t` y el target se mide exclusivamente en `t+1..t+3`.
3. **Validación Estricta Out-of-Time:**
   - **Partidos:** `Train (<= 2022)` · `Validation & Calibration (2023)` · `Blind Test (2024–2026, n = 31,034)`.
   - **Scouting Sub-23:** `Train (<= 2020)` · `Calibration Isotónica (2021)` · `Blind Test (2022 -> pico 2023–2025)` · `Scoring en Vivo (2024–2025)`.
4. **Portabilidad Cloud y Presupuesto Estricto (`<= 62.0 MB`):** Cero rutas absolutas de SO (`Path(__file__).resolve().parents[N]`), compresión Parquet `zstd` nivel 9 en `float32` y desacoplamiento de matrices de entrenamiento en `data/interim/` (ignorado por Git), dejando `data/processed/ (55.48 MB, 21 Parquets) + models/ (1.76 MB, 6 modelos)` = **`57.24 MB`**. La app Streamlit carga únicamente **`8.86 MB`** en tablas ligeras de servicio.
5. **Honestidad Cuantitativa:** Se reportan sin sesgo tanto los aciertos de calibración (`ECE 0.00456`, `MAE 5.35 pts` Monte Carlo, `ROC-AUC 0.8467` Sub-23, `rho = +0.6519` en League Fit) como las limitaciones reales de mercados eficientes (`ROI` negativo tras el *vig* de Pinnacle) y la regresión a la media de Galton en traspasos.

---

## 2. Resumen de Fases y Resultados Verificados

### Fase 0 — Auditoría de Fuentes v1 y Higiene Git
- **Football-Data (`711` CSVs europeos + `16` hojas `.xlsx`):** `301,799` filas brutas (`19,910` filas vacías limpiadas, `5` partidos incompletos descartados -> `301,794` partidos iniciales). Corrección de deriva `HT/AT -> HomeTeam/AwayTeam` en `G1` (`1,046` partidos recuperados).
- **xGTables (`45` carpetas liga-temporada, `675` CSVs):** `16,111` partidos Top-5 (`2017/18–2025/26`), `405,363` tiros, `478,431` apariciones.
- **Clubelo (`ranking.txt`):** `1,757` clubes parseados (incluyendo `1,001` filas empatadas sin número de rango).

### Fase 1 — Entity Resolution, Devigging y Motor Elo Anti-Leakage
- **Catálogo Maestro (`dim_teams.parquet`):** `2,362` clubes canónicos; tasa de cruce **100.00%** (`16,111 / 16,111`) entre `Football-Data` y `xgtables` en Top-5 EU.
- **Devigging de Mercado:** Probabilidades limpias (`suma == 1.0`) para apertura Pinnacle (`33.76%`), cierre Pinnacle/Avg (`57.43%`) y Over/Under 2.5 (`18.62%`).
- **Elo Secuencial (`1993–2026`):** Modelo Davidson 3-way (`H_adv = 65`, $\nu = 0.72$, `carryover = 0.85`). Validación externa vs. `Clubelo`: Top-5 EU `r = 0.9020`, `rho = 0.9183` (`n = 95`).

### Fase 2 — Features Causales 360 y Pruebas de Hipótesis (EDA)
- **Panel largo `603,588` filas:** EWMA `5/10` general y condicional por localía (`shift(1)`), `rest_days`, congestión `14d`, `season_progress`, `luck_index_5 = gf_ewm5 - xg_ewm5`, `squad_minutes_hhi_5`, `top2_players_xg_share_5` y `starters_retention_prev`.
- **5 Hipótesis Formales (`scipy.stats`):** Regresión xG confirmada ($\rho = 0.2936$), señal Sharp Move (`49.72%` vs `39.60%`, $p = 6.77 \times 10^{-69}$), caída de localía COVID-19 (`-3.36 pp`), cierre de temporada con menos empates y más goles ($p = 7.98 \times 10^{-47}$).

### Fase 3 — Modelado Progresivo Out-of-Time (`2024–2026`)
| Modelo | Ámbito Test | Log-Loss ↓ | Brier ↓ | Accuracy ↑ | ECE ↓ | Tamaño |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| Uniforme (`1/3`) | Global (`31,034`) | 1.09861 | 0.66667 | 43.92% | 0.10586 | — |
| Poisson Dixon-Coles ($\rho=-0.0886$) | Global (`31,034`) | 1.02309 | 0.61338 | 48.93% | **0.00456** | `0.0017 MB` |
| LightGBM Global Stats-Only | Global (`31,034`) | 1.02259 | 0.61199 | 49.00% | 0.01214 | `0.6037 MB` |
| **LightGBM Global Híbrido** | Global (`31,034`) | **1.01377** | **0.60665** | **49.84%** | **0.01145** | `0.6166 MB` |
| **LightGBM Global Híbrido** | **Top-5 (`3,504`)** | **0.97412** | **0.57863** | **53.45%** | **0.01584** | *(mismo)* |
| LightGBM Top-5 xG (`108` feat) | Top-5 (`3,504`) | 0.98898 | 0.58548 | 53.17% | 0.01346 | `0.2592 MB` |
| PyTorch HybridNet (`<UNK>`, $T=1.050$) | Top-5 (`3,504`) | 0.99038 | 0.59027 | 52.94% | 0.03082 | `0.1681 MB` |

### Fase 4 — Simulación Monte Carlo, CLV/Kelly y Auditoría Forense
- **Monte Carlo (`14` ligas-temporada × `10,000` sims):** `MAE = 5.346` puntos global (`9/14` favoritos #1 campeones).
- **CLV (`n = 10,601`) y Kelly:** `lgbm_global_hybrid` vence cierre `58.14–59.60%` (`+1.11% a +1.27%` CLV); `Fractional Kelly (0.25x, cap 2%) + Public Bias > 0` recorta `MaxDD` a `76.97%` (`-23 pp` frente a Full Kelly).
- **Cold-Start (`<UNK>`):** `NN LL 0.9829` en `488` partidos con recién ascendidos vs `0.9916` en clubes establecidos.

### Fases 5–7 — Base Visual Dual Light/Dark y Motor Analítico 360
- Construcción de `app/ui_theme.py` (*Executive Stadium Dark* ↔ *Editorial Pitch Light*), tablas centradas HTML (`_flat_html()`), gráficos `Plotly` 100% acoplados a `apply_stadium_plotly_layout()` y primeras `9` vistas verificadas con `AppTest`.
- **Fórmula Bayesiana *Football 360 Player Score*:** Ponderación por fuerza de liga + suavizado bayesiano (`prior_minutes = 600`) + doble escala *Prime Personal* (Z intra-carrera) y *Tier Global* (`Galáctico >= P99`).

### Fase 9 — Auditoría Forense de 10 Nuevas Fuentes y Catálogo Opta
- Creación de [`config/opta_league_ratings.json`](../config/opta_league_ratings.json) mapeando ligas activas frente a la escala Opta Power Ranking (`E0 = 92.9`, `factor_vs_epl = overall / 92.9`).
- Diagnóstico determinista de **12 conflictos estructurales (`C1..C12`)** documentados en [`docs/DATA_AUDIT_V3_CONFLICTS.md`](DATA_AUDIT_V3_CONFLICTS.md), incluyendo: colisión `SC1` en Transfermarkt (`2,117` jugadores de Premiership escocesa), `58` traspasos futuros (`2027–2030`), escalado `×1000` en coordenadas `X/Y` de `Understat 2014–2016`, encabezados espaciados y fila duplicada de Wolverhampton en `FBRef`, fechas entre paréntesis en `Big Five` y codificación `"Not Applicable"` en `844` goles sin asistencia del dataset GOAT.

### Fase 10 — Data Lakehouse Unificado v3.0 (`1992–2026`)
- **Imputación Opta y Reparación Histórica (`src/ingestion/build_lakehouse_v3.py`):** Imputación lineal por Elo medio de las `5` ligas faltantes (`CHN`, `EC`, `SC1`, `SC2`, `SC3`; `R² = 0.4463`, `MAE = 2.749`) e inserción de `+868` partidos `2002–2004` en `matches_canonical.parquet` (`302,662` filas, `33.94 MB`).
- **Crosswalk Maestro (`dim_players.parquet`):** `55,090` jugadores unificados (`89.5%` enlace Understat→Transfermarkt, `492` homónimos resueltos, `2,117` `SC1->SC0` corregidos).
- **Motor Jugadores v3.0 (`src/analytics/build_player_v3_master.py`):** `player_seasons_360.parquet` (`33,223` filas `2014–2025`, `19,244` calificadas con `position_zscore`, `opta_adjusted_zscore`, métricas **Clutch** y enriquecimiento FBRef `2023` con `prg_p`/`psxg_net`), `player_career_360.parquet` (`9,531` jugadores), `player_transfers_impact.parquet` (`4,406` traspasos, `>92%` con valor de mercado) y `player_shot_dna.parquet` (`7,825` entidades sobre **`542,462` tiros**).
- **ADN de Ligas y Laboratorio GOAT (`src/analytics/build_league_dna_and_goat.py`):** `league_dna_360.parquet` (`948` liga-temporadas en `38` ligas `1993–2026` con HHI e índices tácticos) y `goat_all_goals_360.parquet` (`2,630` goles oficiales de club `2002–2026`: Cristiano Ronaldo `824`, Lionel Messi `800`, Robert Lewandowski `629`, Neymar `377`). Metodología documentada en [`docs/METODOLOGIA_Y_CONTEXTO_HISTORICO.md`](METODOLOGIA_Y_CONTEXTO_HISTORICO.md).

### Fase 11 — Scouting ML Sub-23 (`Crack Score`), Compatibilidad de Ligas y Top-50
- **Predictor Sub-23 (`src/models/train_sub23_potential.py`):** Entrenamiento temporal estricto (`<= 2020`, `n=3,192`) + calibración isotónica (`2021`, `Brier 0.07257`) -> `models/sub23_crack_lgbm.joblib` (`0.1108 MB`) + `sub23_prospects_360.parquet` (`5,481` filas, `957` en vivo `2024–2025`, con `top3_shap_drivers`). En Blind Test `2022` (`431` filas, `77` élites reales `2023–2025`): **`ROC-AUC = 0.8467`**, **`PR-AUC = 0.5431`**, **`Brier = 0.1072`**, **`MAE = 0.6235`**, **`Spearman rho = 0.5911`**.
- **Motor Compatibilidad Táctica (`src/analytics/build_league_compatibility.py`):** `player_league_fit_matrix.parquet` (`31,581` evaluaciones = `2,871` jugadores activos × `11` ligas destino). Validación sobre `1,739` traspasos reales inter-liga: `Spearman rho(fit, score_after) = +0.6519`, High Fit (`>=75`) `2.3502` vs Low Fit (`<55`) `0.7321`, residuo ajustado Galton RTM `+0.0734` vs `-0.0610`.
- **Rankings Históricos por Temporada (`src/analytics/build_season_leaderboards.py`):** `season_leaderboards_360.parquet` (`1,446` filas `2014–2025`, `Top-50 Global` + `Top-25 Posición`, `94.67%` cobertura valor de mercado).

### Fase 12 — Plataforma Streamlit Dual de 12 Vistas (`v3.0.0`) y Gate `AppTest`
- **Contrato `ASSET_CACHE_VERSION = "v3.0.0"`:** Carga exclusiva de `17` Parquets ligeros (`8.86 MB` totales con `poisson_global.joblib`) + `app/assets/*.json` (`0.10 MB`).
- **Gate Automatizado (`tests/test_phase12_ui_v3.py`):** `46/46` tests en verde recorriendo las `12` vistas en Modo Oscuro y Modo Claro, verificando `20/20` paridad AST.

### Fase 14 — Enriquecimiento Longitudinal v4.0, Granularidad Dual y Embeddings 2D/3D Offline
- **Edad Exacta y Granularidad Dual (`src/analytics/enrich_v4_temporal_age.py`):** Cruce de `birth_date` exacto en `dim_players.parquet` (`91.84%` cobertura = `50,100` Transfermarkt + `503` ESD), auditoría y reparación de `9` colisiones de homónimos juveniles (`2` reparadas, `7` nulificadas), cálculo de `age_at_season_start` (`01-Ago`) y `age_at_season_peak` (`01-Feb`) en `player_seasons_360.parquet` (`94.19%` calificadas, rango `[15.20, 43.61]`) y `season_leaderboards_360.parquet` (`95.23%`), `5` bandas explícitas (`Galáctico`, `Estrella`, `Titular Top`, `Nivel Medio`, `Nivel Bajo`), `season_label = "YYYY/YYYY+1"` estricto en las `7` tablas estacionales y reserva exclusiva de `calendar_year = YYYY` (`1 ene – 31 dic`) en `goat_all_goals_360.parquet`.
- **Club Seasons 360 (`club_seasons_360.parquet`):** `16,984` club-temporadas (`1993/1994–2026/2027`) con backfill de `290` filas Top-5 `2014–2016` (`1,166` club-temporadas totales con `xG`/`xGA`/`PPDA`/`deep`/`xPts`, preservando estrictamente `0` no-nulos antes de `2014`), diferenciales Local vs Visitante, trayectoria Elo, jugadores destacados e `is_prime_dynasty` (`3,300` filas).
- **Clustering 2D/3D Offline y Curvas de Cohorte (`src/analytics/build_embeddings_clustering.py`):** `StandardScaler` estricto intra-posición (`FW=3,030`, `MF=7,831`, `DF=6,943`, `GK=1,440`) y en `1,166` club-temporadas tácticas antes de `PCA (2D)`, `UMAP (2D/3D)` y `K-Means`, obteniendo `15` arquetipos de jugadores + `4` estilos de club (`Silhouette = 0.2181–0.2990`, `Calinski-Harabasz = 592–2,767`, `PCA var = 61.6%–81.5%`). Curvas de percentiles (`17–38` años, `P10–P90`) y regresiones lineales (`npxG+xA` vs `npG+A`, `R² = 0.8152` per-90 / `0.8667` totales) y log-lineales de edad (`pico MF/DF = 25.2`, `GK = 28.5`) serializadas en `app/assets/v4_cohort_curves.json` (`65.24 KB`).

### Fase 15 — Desarrollo Juvenil (*Youth-to-Prime*), *Development Lift* y Longevidad GOAT
- **Trayectorias Sub-21 sin Sesgo de Supervivencia (`src/analytics/build_youth_development_360.py`):** `youth_development_360.parquet` (`5,142` filas, `889` jugadores con debut `<= 21`, `811` en `2014/15–2024/25`) preservando `1,415` filas `< 900 min` y `216` salidas de Top-5 (`26.63%`) en 4 arquetipos (*Estancamiento / Declive* `53.4%`, *Crecimiento Progresivo* `18.7%`, *Chispazo* `15.8%`, *Consolidado Élite* `12.1%`).
- **Índice *Development Lift* (`club_league_development_lift_360.parquet`):** Modelo residual `Ridge(age, age², pos, initial_z, age·initial_z)` sobre `1,166` jugador-temporadas Sub-21 (penalizando salidas con piso `P10` posicional; retención `80.36%`) para `57` clubes (`n >= 8`) y `5` ligas (`D1 +0.1001`, `SP1 +0.0741`). Ordenamiento táctico monótono: *Posesión Dominante* (`+0.4935`) > *Gegenpressing Vertical* (`+0.1046`) > *Bloque Bajo* (`-0.0635`) > *Juego Directo* (`-0.1293`); correlación `avg_deep r = +0.5524`, `avg_ppda r = -0.3222`.
- **Benchmark GOAT Dual (`src/analytics/build_goat_longevity_360.py`):** `goat_era_benchmark_360.parquet` (`386` filas, `15` leyendas `2002–2026`) con conservación exacta `Temporada` vs `Año Calendario` (`CR7=824`, `Messi=800`, `Lewandowski=629`, `Neymar=377`, `diff=0`), *Dominance Streak* (`14–15` años consecutivos) e inflación anual del umbral `P99` (`+17.0%` en `weighted_score` `2014/15–2024/25`).

### Fases 16–17 — Rediseño UI/UX `v4.0.0` (14 Vistas) y Gate QA `60/60`
- **Embudo Pedagógico de 14 Vistas (`app/streamlit_app.py` + `app/views_v4_explore.py`):** Reorganización *Simple → Complejo* (**I. Descriptivo V1–V4**, **II. Diagnóstico V5–V8**, **III. Predictivo V9–V12**, **IV. Prescriptivo y Auditoría V13–V14**) con `ASSET_CACHE_VERSION = "v4.0.0"`, carga runtime ligera de **`10.57 MB`** (`20` Parquets + `poisson_global.joblib`) y **`34/34` (`100%`)** paridad AST en `apply_stadium_plotly_layout()` cubriendo 2D, 3D (`go.Scatter3d`, `go.Surface`), Polar Pizza (`go.Barpolar`/`go.Scatterpolar`), Ternary (`go.Scatterternary`), Ridgeline y Bland-Altman.
- **Suite Integral (`tests/test_phase16_ui_v4.py` + Fases 1–15):** **`60/60` tests en verde**, verificando las `14` vistas en Modo Oscuro y Modo Claro, `0` HTML escapado, `0` archivos prohibidos rastreados por Git, `0` rutas absolutas del SO, archivo máximo `33.94 MB < 40 MB` y peso combinado `59.06 MB <= 62.0 MB`.

### Fase 18 — Resiliencia Streamlit Community Cloud y Fichas Auto-Explicativas (`render_chart_guide`)
- Blindaje de importaciones en producción (`app/__init__.py`, inyección de `ROOT_DIR`/`APP_DIR` en `sys.path`, guardas `importlib.reload()` + fallback `ImportError`) e integración de fichas `render_chart_guide` (`🎯 Por qué`, `⚙️ Cómo leerla`, `💡 Qué descubrimos`) bajo cada gráfico con triple paridad AST `100%`.

### Fase 19 — Unificación Histórica Universal (`2002–2026`), Rivales `Clase A–E` Per-90 y Desacoplamiento Role-Adaptive
- **Optimización Parquet (`src/analytics/optimize_parquet_budget.py`):** Liberó **`3.88 MB`** (`59.06 -> 55.17 MB`) aplicando `category` a códigos de baja cardinalidad + `float32` + `zstd-9`, preservando probabilidades simplex (`atol=1e-6`) y texto concatenado en tooltips UI.
- **Unificación Universal (`src/analytics/build_universal_players_2002_2026.py` → `player_seasons_universal_360.parquet`, `3.21 MB`):** `76,559` jugador-temporadas (`21,581` jugadores, `24` temporadas `2002/2003–2025/2026`, cobertura continua de CR7 `2003–2014` y Messi `2004–2014`). Doble índice paralelo calibrado por `Opta/Elo League Factor`: `universal_facts_zscore` (`2002–2026`, suavizado bayesiano `prior_minutes = 600`) y `optical_modern_zscore` (`2014–2026`, estrictamente **`0` no-nulos** en las `12,517` filas pre-2014; alineación `r = 0.8842`). Desacoplamiento ortogonal `finishing_score_0_100` vs. `playmaking_score_0_100` (`r = -0.0311`) con pesos adaptativos por 5 roles (`80/20`, `60/40`, `40/60`, `20/80`, `15/85`).
- **Segmentación Equitativa de Rivales (`src/analytics/build_opponent_tier_splits.py` → `opponent_tier_splits_360.parquet`, `2.81 MB`):** `70,773` filas (`19,900` jugadores) clasificando rivales por cuartiles proporcionales dentro de su liga-temporada (`Clase A 23.5%`, `B 26.3%`, `C 23.7%`, `D 26.5%`, Elo monótono `1632.1 > 1533.6 > 1483.7 > 1437.9`) + `Clase E` UEFA/Copas (`48,847` filas), con tasas `npg_a_90_vs_A..E`, `big_game_share_AB` y `flat_track_index = tasa_D / tasa_AB`.

### Fase 20 — Extrapolación Local (`0` Descargas) y Motor de Corroboración Cíclica Out-of-Time vs. `OLS`
- **Zonas de Choque, Biomecánica y Resiliencia (`src/analytics/build_duel_zones_and_carry_360.py`):**
  - `player_duel_zones_360.parquet` (`6,075` jugadores, `0.24 MB`): tercios de campo (`def/mid/att_third_share == 1.0`), `box_touch_share`, `fouls_won_danger_90`, `duels_won_90` (`FBRef 2023/24` + `FOOTBALL EVENTOS 2011–2017`) y evolución biomecánica `2007–2016` (`European Soccer Database`, `3,088` jugadores).
  - `player_resilience_onoff_360.parquet` (`14,475` jugadores, `0.48 MB`): `on_off_ppg_delta` (`14,367`), `congestion_delta <= 3d vs >= 6d` (`10,022`) y `post_injury_recovery_delta` (`10,416`).
- **Corroboración Cíclica Out-of-Time (`src/analytics/build_cyclical_forecast_audit.py` → `app/assets/v5_cyclical_forecast_audit.json`, `104.5 KB`):** Split `Train <= 2022/2023`, `Test 2023/2024–2025/2026`. ML Cíclico (`P10/P50/P90`) vence a `OLS` en Jugadores (`MAE 0.693 vs 1.231`, `TP 83.6% vs 68.8%`, `Cov 78.0%`), Fichajes (`MAE 0.363 vs 0.708`, `TP 87.9% vs 0.0%`, `Cov 80.4%`) y Clubes Elo (`MAE 13.22 vs 69.43`, `VolRatio 0.991`, `TP 71.4% vs 60.6%`, `Cov 77.4%`).

### Fases 21–22 — Arquitectura Bilingüe (`ES`/`EN`), UI `v5.0.0` y Gate QA `75/75`
- **Motor i18n Zero-Bloat:** Catálogos simétricos `app/assets/i18n_es.json` e `i18n_en.json` + helper `tr(key, lang)` en `app/ui_theme.py` + selector compacto `🌐 Español` / `🌐 English` en sidebar.
- **UI v5.0 (`ASSET_CACHE_VERSION = "v5.0.0"`, `app/views_v5_addons.py`):** Conmutador `Histórico 2002–2026 vs Óptico 2014–2026` en Vistas 2 y 7 (carga bajo demanda vía PyArrow *predicate pushdown* `~18.5 KB` RAM), gráficos de Corroboración Cíclica vs `OLS` en Vistas 9, 10 y 13, triple paridad AST **`39/39/39` (`100%`)**, runtime eager **`11.29 MB < 15.0 MB`**, presupuesto total **`61.91 MB <= 62.00 MB`** y **`75/75`** tests en verde (`AppTest` `ES` + `EN` en Dark y Light en las 14 vistas).

### Fases 23–25 — Ingesta Incremental Multi-API `2026/27`, Matriz Táctica `4×4`, Rankeador `#1→#6` y Release `v6.0.0`
- **Seguridad, Liberación Cloud y Re-ingesta `2026/27` (Fase 23):** Exclusión de `API/` y `.env` en `.gitignore` + `.env.example` limpio; relocalización de `matches_canonical.parquet` (`34.79 MB`) a `data/interim/` vía `src/ingestion/paths.py:resolve_matches_canonical_path()` reduciendo `data/processed/ + models/` a **`28.15 MB`** (`máx 5.10 MB < 50 MB`). Re-ingesta de `2026-2027.zip` y `new_leagues_data.xlsx` (+`721` partidos hasta `2026-12-23`, `303,383` totales, `0` uso de Pinnacle post-`23/07/2025`). Crosswalk maestro `data/processed/id_crosswalk.parquet` (`218` registros, `10` competiciones, cobertura `99.54%` PitchAPI / `99.08%` Bzzoiro / `99.54%` ESPN) y pipeline incremental `src/ingestion/sync_daily_live.py` con *cooldown* de 30 min, reescalado de coordenadas `x/105.0, y/68.0 -> [0, 1]` y fallback `403` en ESPN/Bzzoiro (`live_recent_results_2627.parquet`: `40` partidos, `39/40` con `xG`/`xT`/`VAEP`/`PPDA`/`field_tilt`; `live_upcoming_fixtures.parquet`: `51` partidos, `35` con cuotas consenso y `10` con alineaciones).
- **Motor Empírico de Choque de Estilos `4×4`, Rankeador Multi-Mercado y Estrellas `2026/27` (Fase 24):** `src/analytics/build_tactical_matchup_matrix.py` genera `tactical_style_matchup_4x4.parquet` (`16` pares sobre `21,439` partidos `2014–2025`) y `app/assets/tactical_matchup_summary.json`. `src/models/predict_upcoming_ranked.py` combina `poisson_global.joblib` + `team_elo_current.parquet` + choque `4×4` + **Modo Torneo Corto** generando `live_upcoming_predictions.parquet` (`51` partidos, 6 mercados ordenados `#1→#6`, `P(1)+P(X)+P(2)==1.0`, `P(O2.5)+P(U2.5)==1.0`, `edge_vs_market_pct` sin Pinnacle). `src/analytics/build_active_stars_tracker.py` consolida `live_stars_tracker_2627.parquet` (`30` jugadores: CR7 `KSA`, Messi `USA`, Mbappé `SP1`, Haaland `E0`, Lamine Yamal `SP1` y Top-25 con fallback offline).
- **UI `v6.0.0` (15 Vistas) y Gate QA `94/94` (Fase 25):** `ASSET_CACHE_VERSION = "v6.0.0"`, nueva Vista 13 (`app/views_v6_live.py`) con filtros de liga, toggle `🏆 Modo Torneo Corto`, escudos vía proxy Bzzoiro, barras horizontales `#1→#6`, Heatmap `4×4`, tablero de estrellas `2026/27` y botón seguro bajo demanda `🔄 Actualizar Datos (Delta)` en el sidebar (cero llamadas API al abrir). Triple paridad AST **`44/44/44` (`100%`)**, arranque Cloud limpio sin `PYTHONPATH`, auditoría `git ls-files` limpia y **`94/94`** tests en verde (`AppTest` 15 vistas × 4 modos).

### Fases 26–30 — Reingeniería `v7.0.0`: Tiers Posicionales, Rivales/Torneos Separados, Club Fit, Sinergia, Closed-Loop y UI Limpia de 14 Vistas
- **Auditoría Forense Integral `v6.0` (Fase 26):** Diagnóstico exhaustivo en solo lectura identificando sesgo de tiers globales sobre `GK`/`DF`, bug visual Fullscreen en Light Mode (`paper_bgcolor` transparente sobre `base="dark"`), ruido decimal `float32` en tablas HTML, outliers de bajo volumen (`Deniz Undav`), fusión de rivales `A+B` y vistas sobrecargadas/duplicadas.
- **Tiers Estrictamente Posicionales, Competencias/Rivales Separados, Clutch `>=75'` y Sub-23 Recalibrado (Fase 27):** Incorporación de solidez defensiva real (`team_ga_90`, `clean_sheet_rate`) y cálculo estricto de `performance_band_v7` dentro de `(season_start_year, primary_position)` garantizando `~1%` `Galáctico` y `~4%` `Estrella` en `GK`, `DF`, `MF` y `FW`. Nuevo módulo `src/analytics/build_competitions_and_clutch_360.py` (`player_competitions_clutch_360.parquet`, `70,773` filas, `2.65 MB`) separando `Top 5 / 6–10 / 11–15 / 16–20`, torneos (`Liga`, `UCL Grupos`, `UCL KO`, `Europa/Conf.`, `Copas`, `Supercopas` con coincidencia exacta `round == "final"`), `availability_pct`, `consistency_index` y `clutch_goals_75plus + clutch_assists_75plus`. Recalibración temporal de `sub23_crack_lgbm.joblib` (`0.145 MB`) balanceando `FW/MF/DF/GK` con `#1 Lamine Yamal`.
- **Dependencia de Estrella (`Gini/HHI`), Ecosistema de Socios, `Club Fit` (`5/10/15/Hist`), Vulnerabilidad por Club y `Closed-Loop` (Fase 28):**
  - `src/analytics/build_star_dependency_and_synergy.py` -> `club_star_dependency_360.parquet` (`3,364` filas, `0.13 MB`) y `player_teammate_synergy_360.parquet` (`30,270` filas, `1.48 MB`).
  - `src/analytics/build_club_fit_and_matchups.py` -> `player_club_fit_matrix.parquet` (`165,168` filas en 4 ventanas con `style_data_basis` honesto, `0.98 MB`) y `club_style_vulnerability_360.parquet` (`641` filas sobre `165` clubes, `0.04 MB`).
  - Arquitectura `Closed-Loop` en `src/models/predict_upcoming_ranked.py` + `src/ingestion/sync_daily_live.py` (`predictions_ledger.parquet`, `0.02 MB`, append-only con liquidación automática y actualización secuencial de `team_elo_current.parquet`) + `src/ingestion/backfill_2627_xg.py` con guardia `--max-requests`.
- **Refactorización UI/UX `v7.0.0` (14 Vistas) y Gate QA Final (Fases 29–30):** `ASSET_CACHE_VERSION = "v7.0.0"`, fix definitivo de Fullscreen en Light Mode (fondos Plotly opacos + CSS `:fullscreen`/`::backdrop`/`stFullScreenFrame`/`stElementToolbar`/`.modebar-btn`), formateador numérico estricto sin ruido `float32`, filtro de volumen `>=1,800 min` en outliers, lenguaje humano claro ES/EN, defaults obligatorios (**Cristiano Ronaldo** y **Lamine Yamal**), paridad AST `44/44/44`, `19/19` tablas con leyenda, runtime `11.78 MB < 25.0 MB` y **`112/112`** tests en verde (`tests/test_phase29_v7_ui.py`).

---

## 3. Ejecución Local y Pruebas

```bash
# Instalar dependencias
pip install -r requirements.txt

# Ejecutar suite completa de verificación (Fases 1 a 30 -> 112/112 PASSED)
python -m pytest -v

# Iniciar aplicación web interactiva Streamlit (14 vistas bilingües ES/EN Dual Light/Dark)
streamlit run app/streamlit_app.py
```
