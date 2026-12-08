# Documentación Técnica Completa — `football-360-ml` (v3.0)

> **Autor:** Juan Miguel Chocce Puma — Systems Engineer & BI/DS Analyst  
> **Stack:** Python 3.12 · Pandas / PyArrow · LightGBM · PyTorch · SHAP · SciPy · Plotly · Streamlit  
> **Estado:** Producción v3.0 verificada (`46/46` tests en fases 1–12, presupuesto rastreado `data/processed/ + models/` = `57.24 MB <= 62.0 MB`, runtime UI `8.86 MB`).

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
- **12 Vistas Pedagógicas:** (1) Guía Ejecutiva y Arquitectura v3.0, (2) Simulador de Partido en Vivo, (3) Laboratorio de Modelos y SHAP, (4) Monte Carlo 10k, (5) Mercado CLV y Kelly, (6) Auditoría Forense y Docs (incluyendo Metodología v3.0 y Conflictos `C1..C12`), (7) Scouting Jugadores 1v1, Prime y Top-50 (`2014–2025`), (8) Dinastías de Clubes `1993–2026`, (9) Exigencia de Ligas y Termómetro de Fichajes, (10) Radar de Promesas Sub-23 (`ML + SHAP`), (11) Compatibilidad de Fichajes y ADN de Ligas y (12) Laboratorio GOAT y Leyendas de Club (`2,630` goles).
- **Gate Automatizado (`tests/test_phase12_ui_v3.py`):** **`46/46` tests en verde** recorriendo las `12` vistas en Modo Oscuro y Modo Claro, verificando **`20/20`** paridad AST entre `st.plotly_chart()` y `apply_stadium_plotly_layout()`, `0` colores claros hardcodeados, `0` bloques HTML escapados y `0` warnings/errores.

---

## 3. Ejecución Local y Pruebas

```bash
# Instalar dependencias
pip install -r requirements.txt

# Ejecutar suite completa de verificación (Fases 1 a 12 -> 46/46 PASSED)
python -m pytest -v

# Iniciar aplicación web interactiva Streamlit (12 vistas Dual Light/Dark)
streamlit run app/streamlit_app.py
```
