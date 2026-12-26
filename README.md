# ⚽ football-360-ml (v6.0.0)

**Plataforma Bilingüe (`🌐 Español` ↔ `🌐 English`) End-to-End de Data Lakehouse Universal (`1993–2026`), Ingesta Incremental Multi-API (`2026/27`), Motor Empírico de Choque de Estilos `4×4`, Rankeador Multi-Mercado (`#1→#6`), Scouting ML (`Clase A–E`), Seguimiento Activo de Estrellas `2026/27` y Corroboración Cíclica Out-of-Time** construida en **Python + Streamlit** sobre **303,383 partidos (`1992–2026`, `38` ligas Opta)**, **`76,559` jugador-temporadas universales (`2002/2003–2025/2026`, `21,581` jugadores)**, **`70,773` splits de rivales `Clase A–E` Per-90**, **`16,984` club-temporadas**, **`542,462` disparos espaciales** y **`2,630` goles oficiales GOAT (`2002–2026`)**, bajo arquitectura estricta **Anti-Data-Leakage (`.shift(1)`)**, carga runtime ligera (**`11.6 MB < 25 MB`**) y cero archivos `>= 50 MB` (`máx 5.10 MB`).

---

## Resumen Ejecutivo (v6.0.0)

- **Ingesta Incremental Multi-API (`src/ingestion/sync_daily_live.py`) + Crosswalk Maestro (`id_crosswalk.parquet`):**
  - Crosswalk unificado de **10 competiciones activas** (`Top-5 EU`, `UCL`, `KSA ksa.1`, `PER per.1`, `USA`, `BRA`, `218` registros / `198` clubes únicos) mapeando `canonical_team_id`, `Football-Data`, prefijos `t_` de **PitchAPI** (`99.54%`), IDs numéricos y escudos transparentes de **Bzzoiro v2** (`99.08%`) y slugs **ESPN** (`99.54%`).
  - Pipeline batch incremental `run_incremental_sync(days_ahead=7, force=False)` con *cooldown* de 30 min, reescalado de coordenadas de tiro PitchAPI `x/105.0, y/68.0 -> [0, 1]` preservando `null` como `NaN`, descarte estricto de Pinnacle post-`23/07/2025` (`Avg`/`BFE`/`Max`/Bzzoiro), consultas ESPN de 1 solo día sin UA de Chrome con fallback `403`, y **cero llamadas a APIs al abrir la app** (botón seguro bajo demanda `🔄 Actualizar Datos (Delta)` en el sidebar).
- **Motor Empírico de Choque de Estilos Tácticos `4×4` (`tactical_style_matchup_4x4.parquet`):** Cruce estrictamente histórico (`2014–2025`, `21,439` partidos perfilados) entre los 4 arquetipos tácticos (`Posesión Dominante`, `Gegenpressing Vertical`, `Bloque Bajo Contragolpeador`, `Juego Directo Físico`) cuantificando tasas 1X2, goles esperados, neutralización controlada por Elo y multiplicadores Empirical-Bayes.
- **Rankeador Multi-Mercado de Próximos Partidos + Modo Torneo Corto (`live_upcoming_predictions.parquet`):** Combina `models/poisson_global.joblib` (Dixon-Coles bivariado) + `team_elo_current.parquet` + matriz `4×4` + forma reciente (`live_recent_results_2627.parquet`), ordenando los **6 mercados** (`1`, `X`, `2`, `1X/X2`, `Over/Under 2.5`, `BTTS`) del `#1` (más probable) al `#6`, con `edge_vs_market_pct` frente a consenso `Avg`/Bzzoiro y toggle **`🏆 Modo Torneo Corto / Eliminatoria`**.
- **Seguimiento Activo de Estrellas `2026/27` (`live_stars_tracker_2627.parquet`):** Monitoreo actualizado al `2026-12-26` de Cristiano Ronaldo (`KSA`), Lionel Messi (`USA`), Kylian Mbappé (`SP1`), Erling Haaland (`E0`), Lamine Yamal (`SP1`) y el Top-25 de mayor producción, con goles, asistencias, `npG/90`, `xG`/`xT`, edad exacta y ritmo proyectado de temporada (con fallback offline).
- **Histórico Universal Anti-Anacronismo (`2002/2003–2025/2026`), Rivales `Clase A–E` Per-90, Extrapolación Local y Corroboración Cíclica vs. `OLS`:** `player_seasons_universal_360.parquet` (`76,559` filas, `0` valores ópticos fabricados pre-2014), `opponent_tier_splits_360.parquet` (`70,773` filas), `player_duel_zones_360.parquet` (`6,075`), `player_resilience_onoff_360.parquet` (`14,475`) y auditoría cíclica Out-of-Time (`71%–88%` acierto en puntos de giro vs. `0%–69%` OLS).
- **Aplicación Streamlit Bilingüe (`ES`/`EN`) Dual-Theme de 15 Vistas (`v6.0.0`):** Triple paridad AST **`100%`** (`44/44/44` `st.plotly_chart == apply_stadium_plotly_layout == render_chart_guide`), carga runtime ligera **`~11.6 MB < 25.0 MB`**, archivo individual máximo **`5.10 MB < 50.0 MB`** y **`28.15 MB`** combinados en `data/processed/ + models/`.

---

## Arquitectura End-to-End (v6.0.0)

```mermaid
flowchart LR
    L1["1. Lakehouse Universal & Delta 26/27\n303,383 partidos · 38 ligas Opta\nCrosswalk 10 ligas (Pitch/Bzz/ESPN)\nDelta 26/27 + Agenda 7d (0 llamadas al abrir)"] --> L2["2. Diagnóstico, Choque 4×4 & Estrellas\nMatriz Táctica 4×4 (21,439 partidos)\nRivales A–E · Zonas Choque · On-Off\nUMAP 2D/3D · Youth Lift · Stars 26/27"]
    L2 --> L3["3. Predictivo & Rankeador #1–#6\nDixon-Coles + Elo + Choque 4×4\nModo Torneo Corto · LightGBM+SHAP\nSub-23 Crack · League Fit · Cíclico vs OLS"]
    L3 --> L4["4. App Bilingüe ES/EN v6.0.0\n15 Vistas · 44/44/44 AST · Dual Theme\n11.6 MB Runtime · Máx 5.10 MB/archivo\n94/94 Pytest + AppTest Gate"]
```

---

## Embudo Pedagógico de 15 Vistas (Simple → Complejo)

| Bloque Pedagógico | Vistas | Visualizaciones y Capacidades Clave |
| :--- | :--- | :--- |
| **I. Exploración Descriptiva** | **V1–V4** | **V1** Guía Ejecutiva · **V2** Perfil 360° Jugador vs Duelo 1v1 (*Universal 2002–2026*, *Rivales Clase A–E*, *Zonas Choque*, *Pizza Polar*, *3D xG*) · **V3** Perfil 360° Club y Dinastías 1993–2026 (*Clúster Táctico 2D/3D*, estrellas Prime) · **V4** Rankings Top-20/25/50/100 y 5 Bandas (*Beeswarm*, *OLS `npxG+xA` vs `npG+A`*) |
| **II. Diagnóstico y Trayectorias** | **V5–V8** | **V5** Mapa de Estilos y Clustering ML (*UMAP/PCA 2D vs Cubo 3D*, *KNN*, *Ternary Plot*) · **V6** Desarrollo Juvenil (*Curvas P25–P75*, *Development Lift*) · **V7** Laboratorio GOAT (*Temporada vs Año Calendario*, *Clase A–E*, *Bump*, *Streamgraph*, *Inflación P99*) · **V8** ADN Táctico de Ligas, Exigencia y *Dumbbell Chart* (Galton) |
| **III. Modelos Predictivos** | **V9–V13** | **V9** Radar Sub-23 (*Crack Score + SHAP + Cíclico vs OLS*) · **V10** Compatibilidad de Fichajes (*League Fit* 11 ligas) · **V11** Simulador de Partido en Vivo (*Dixon-Coles 7×7*) · **V12** Laboratorio ML/DL y SHAP · **V13** **Radar de Próximos Partidos (`#1→#6`), Modo Torneo Corto, Matriz de Choque de Estilos `4×4` y Estrellas `2026/27`** |
| **IV. Prescriptivo y Auditoría** | **V14–V15** | **V14** Simulador Monte Carlo 10k (*Ridgeline Plot* + *Elo Cíclico vs OLS*) · **V15** Mercado CLV, Riesgo Kelly (*Bland-Altman* + Kelly `0.25x`) y Auditoría Forense / Docs |

---

## Resultados Verificados *Out-of-Time* y Validación Empírica

### 1. Predicción de Partidos (`Train <= 2022` · `Val 2023` · `Blind Test 2024–2026`)

| Modelo / Benchmark | Ámbito Test | Log-Loss ↓ | Brier Score ↓ | Accuracy ↑ | ECE ↓ | Tamaño |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| Uniforme (`1/3`) | Global (`31,034`) | 1.09861 | 0.66667 | 43.92% | 0.10586 | — |
| Poisson Dixon-Coles ($\rho = -0.0886$) | Global (`31,034`) | 1.02309 | 0.61338 | 48.93% | **0.00456** | `0.0017 MB` |
| **LightGBM Global Híbrido (`74` feat)** | **Global (`31,034`)** | **1.01377** | **0.60665** | **49.84%** | **0.01145** | `0.6166 MB` |
| *Pinnacle Cierre (Techo EMH)* | *Global (`31,034`)* | *1.00105* | *0.59845* | *50.58%* | *0.01029* | — |
| **LightGBM Global Híbrido** | **Top-5 EU (`3,504`)** | **0.97412** | **0.57863** | **53.45%** | **0.01584** | *(mismo)* |
| PyTorch HybridNet (`<UNK>`, $T=1.050$) | Top-5 EU (`3,504`) | 0.99038 | 0.59027 | 52.94% | 0.03082 | `0.1681 MB` |

### 2. Clustering Táctico Offline (`StandardScaler` + `PCA 2D` + `UMAP 2D/3D` + `K-Means`)

| Cohorte | Muestras | Clústeres ($k$) | Silhouette ↑ | Calinski-Harabasz ↑ | Varianza PCA (2D) |
| :--- | ---: | :---: | ---: | ---: | ---: |
| Jugadores `FW` | `3,030` | `4` | `0.2181` | `963.1` | `75.0%` |
| Jugadores `MF` | `7,831` | `4` | `0.2433` | `2,766.7` | `72.2%` |
| Jugadores `DF` | `6,943` | `4` | `0.2255` | `1,809.8` | `61.6%` |
| Jugadores `GK` | `1,440` | `3` | `0.2990` | `682.1` | `80.4%` |
| Clubes Top-5 EU (`2014–2025`) | `1,166` | `4` | `0.2395` | `592.0` | `81.5%` |

### 3. Scouting ML Sub-23, *Development Lift* y Longevidad GOAT
- **Sub-23 Crack ML (Blind Test `2022 -> 2023–2025`):** `ROC-AUC = 0.8467` (`+0.092` vs baseline), `PR-AUC = 0.5431`, `Brier = 0.1072`, `MAE = 0.6235` (`-20%`), `Spearman rho = 0.5911` (`2.18x` baseline).
- **Development Lift (`57` clubes `>= 8` muestras Sub-21, retención `80.36%`):** Lideran *Bayern Munich* (`+0.833`), *Real Madrid* (`+0.549`), *PSG* (`+0.535`), *Sassuolo* (`+0.503`) y *Hoffenheim* (`+0.410`); por liga lidera `Bundesliga D1 (+0.100)` y `La Liga SP1 (+0.074)`. Correlación del Lift con progresión territorial `avg_deep`: **`r = +0.5524`**.
- **GOAT Longevity (`2002–2026`):** `#1 Lionel Messi` (`score 97.17`, racha `14` años, `79` goles en año calendario `2012` vs `69` en `2011/2012`), `#2 Cristiano Ronaldo` (`84.86`, racha `15` años), `#3 Robert Lewandowski` (`80.95`, racha `12` años).

---

## Estructura del Repositorio (`28.15 MB` en `data/processed/ + models/`, máx `5.10 MB/archivo`)

```text
football-360-ml/
├── .env.example                     # Plantilla limpia de variables de entorno (sin secretos)
├── .streamlit/config.toml           # Tema base nativo Executive Stadium (Dark)
├── config/
│   └── opta_league_ratings.json     # Catálogo oficial Opta Power Ranking (38 ligas)
├── app/
│   ├── __init__.py                  # Paquete explícito Cloud-safe
│   ├── assets/                      # i18n_es/en.json, live_sync_status.json, tactical_matchup_summary.json, v5_cyclical_forecast_audit.json
│   ├── ui_theme.py                  # Dual Dark/Light + tr() i18n + apply_stadium_plotly_layout() + render_chart_guide()
│   ├── views_v4_explore.py          # Vistas 2–8 (22/22/22 paridad AST)
│   ├── views_v5_addons.py           # Universal 2002–2026, Rivales A–E, Zonas Choque, On-Off y Cíclico vs OLS (5/5/5 AST)
│   ├── views_v6_live.py             # Vista 13: Radar Próximos Partidos (#1–#6), Modo Torneo Corto, Matriz 4×4 y Estrellas 26/27 (5/5/5 AST)
│   └── streamlit_app.py             # Shell 15 vistas bilingüe ES/EN + Sync Delta bajo demanda + Vistas 1, 9–12, 14–15 (12/12/12 AST)
├── data/processed/                  # 33 Parquets zstd-9 (26.39 MB total; máx 5.10 MB < 50 MB)
├── models/                          # 6 artefactos entrenados (1.76 MB total)
├── src/
│   ├── ingestion/                   # paths.py, reingest_2627_base.py, build_id_crosswalk.py, sync_daily_live.py, Entity Resolution
│   ├── features/                    # Motor Elo secuencial, Features 360 shift(1) y EDA formal
│   ├── models/                      # Poisson Dixon-Coles, LightGBM+SHAP, PyTorch, Sub-23 Crack, predict_upcoming_ranked.py
│   ├── simulation/                  # Monte Carlo 10k, CLV/Kelly y Diagnóstico Forense
│   └── analytics/                   # build_tactical_matchup_matrix.py, build_active_stars_tracker.py, Universal 2002–26, Clase A–E, Cíclico vs OLS
├── docs/                            # DOCUMENTACION_TECNICA_COMPLETA.md, MODEL_CARDS.md, ARCHITECTURE.md, METODOLOGIA
├── tests/                           # Suite automatizada pytest + AppTest bilingüe ES/EN Dark/Light 15 vistas (94/94)
└── requirements.txt
```

---

## Ejecución Local, Sync Incremental y Despliegue en Streamlit Community Cloud

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. (Opcional) Configurar .env desde .env.example para sincronización incremental 2026/27
python src/ingestion/sync_daily_live.py
python src/models/predict_upcoming_ranked.py
python src/analytics/build_active_stars_tracker.py

# 3. Ejecutar suite completa de pruebas (Fases 1 a 25 -> 94/94 PASSED)
python -m pytest -v

# 4. Iniciar la aplicación web local (15 vistas bilingües ES/EN Dual Light/Dark)
streamlit run app/streamlit_app.py
```

### Despliegue Directo en Streamlit Community Cloud
1. Conecta el repositorio público **`juanchocce/football-360-ml`** en [share.streamlit.io](https://share.streamlit.io).
2. Selecciona rama **`main`** y **`Main file path: app/streamlit_app.py`**.
3. **Cero secretos obligatorios (y cero llamadas a APIs al abrir):** la plataforma arranca 100% sobre Parquets locales ligeros (**`~11.6 MB`** runtime eager `< 25 MB`, archivo individual máximo **`5.10 MB < 50 MB`**, `ASSET_CACHE_VERSION = "v6.0.0"`). Opcionalmente, agrega `PITCHAPI_API_KEY` y `BZZOIRO_API_TOKEN` en *Streamlit Secrets* para habilitar el botón bajo demanda `🔄 Actualizar Datos (Delta)` (con *cooldown* de 30 min; en Streamlit Cloud el disco es efímero durante la sesión).

---

**Autor:** Juan Miguel Chocce Puma — *Systems Engineer & BI/DS Analyst*
