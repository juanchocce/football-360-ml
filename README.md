# ⚽ football-360-ml (v3.0)

**Plataforma End-to-End de Data Lakehouse, Analítica Predictiva, Scouting ML Sub-23, Compatibilidad de Fichajes y Simulación Monte Carlo de Fútbol** construida en **Python + Streamlit** sobre **302,662 partidos (`1992–2026`, `38` ligas calibradas con Opta Power Ranking)**, **`55,090` jugadores en catálogo maestro (`33,223` jugador-temporadas `2014–2025`)**, **`542,462` disparos espaciales** y **`2,630` goles oficiales de club en el bloque GOAT (`2002–2026`)**, bajo arquitectura estricta **Anti-Data-Leakage (`.shift(1)`)** y evaluación ciega *Out-of-Time*.

---

## Resumen Ejecutivo

- **Data Lakehouse Unificado v3.0 (`1992–2026`):** Integración determinista de `10+` fuentes multi-origen (`Football-Data`, `xGTables`, `Understat 2014–2023`, `Transfermarkt`, `FBRef`, `Big Five 1995–2019`, `Clubelo`, `Football Events`, `Historico Premier League` y `GOAT Club Goals`), resolviendo `12` conflictos estructurales (`C1..C12`): recuperación de `+868` partidos en `2002–2004` (`302,662` partidos canónicos), **`55,090` jugadores** en `dim_players.parquet`, **`33,223` jugador-temporadas** (`2014–2025`), **`542,462` tiros espaciales** y calibración de las `38` ligas con **Opta Power Ranking** (`33` oficiales + `5` imputadas vía regresión Elo, `MAE = 2.75`).
- **Cero Data Leakage Verificado:** Toda estadística post-partido (`goles`, `tiros`, `córneres`, `tarjetas`, `xG`, `PPDA`, cuotas de cierre) se excluye de las matrices pre-partido `X` y se agrega cronológicamente por `team_id` aplicando `.shift(1)` (verificado por prueba de perturbación). En **Scouting ML Sub-23**, las features de entrada pertenecen estrictamente a la temporada `t` (`edad <= 23`) y el target se evalúa en el horizonte futuro `t+1..t+3`.
- **Motores Analíticos y Predictivos v3.0:**
  - **Partidos (`2024–2026`):** `LightGBM Global Híbrido` (`Log-Loss 1.01377` global y **`0.97412`** en Top-5 EU), `Poisson Dixon-Coles` (`ECE 0.00456`), `PyTorch HybridNet` (`Cold-Start <UNK>`) y simulación **Monte Carlo (`10,000` iteraciones/liga-temporada)**.
  - **Scouting ML Sub-23 (`Crack Score`):** `LightGBM + SHAP` + calibración isotónica logrando **`ROC-AUC = 0.8467`** y **`Spearman rho = 0.5911`** en test ciego `2022 -> 2023–2025` (frente a `0.7547` / `0.2714` del baseline edad+goles).
  - **Compatibilidad Jugador ↔ Liga (`League Fit Score`):** Matriz de **`31,581` evaluaciones** (`2,871` jugadores activos × `11` ligas destino) validada empíricamente sobre **`1,739` traspasos reales inter-liga** (`Spearman rho = +0.6519`, ajustada por regresión a la media de Galton).
- **Aplicación Streamlit Dual-Theme de 12 Vistas:** Tema dual en vivo (*Executive Stadium* Dark / *Editorial Pitch* Light) con paridad Plotly AST **`20/20`**, contrato de caché **`ASSET_CACHE_VERSION = "v3.0.0"`**, carga runtime ligera de **`8.86 MB`** (`17` Parquets ligeros + `poisson_global.joblib`) y huella rastreada total `data/processed/ + models/` = **`57.24 MB`** (`<= 62.0 MB`).

---

## Arquitectura End-to-End (v3.0)

```mermaid
flowchart LR
    L1["1. Ingesta & Lakehouse v3.0\n302,662 partidos · 38 ligas Opta\n55,090 jugadores · 33,223 temp.\n542,462 tiros · 2,630 goles GOAT"] --> L2["2. Motor Predictivo Out-of-Time\nPoisson Dixon-Coles · LightGBM+SHAP\nPyTorch HybridNet (<UNK>)\nSub-23 Crack Score (LGBM+SHAP)"]
    L2 --> L3["3. Simulación & Analítica 360\nMonte Carlo 10k · CLV / Kelly\nLeague DNA 360 · League Fit Score\nZ-Score Posición · Prime · Top-50"]
    L3 --> L4["4. App Streamlit Dual-Theme\n12 Vistas Pedagógicas (v3.0.0)\n8.86 MB UI · 57.24 MB Cloud\n46/46 Pytest + AppTest Gate"]
```

---

## Resultados Verificados *Out-of-Time* y Validación Empírica

### 1. Predicción de Partidos *Out-of-Time* (`Train <= 2022` · `Val == 2023` · `Blind Test 2024–2026`)

| Modelo / Benchmark | Ámbito Test | Log-Loss ↓ | Brier Score ↓ | Accuracy ↑ | ECE ↓ | Tamaño |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| Uniforme (`1/3`) | Global (`31,034`) | 1.09861 | 0.66667 | 43.92% | 0.10586 | — |
| Elo Secuencial (Davidson 3-way) | Global (`31,034`) | 1.02489 | 0.61452 | 49.00% | 0.01167 | — |
| Poisson Dixon-Coles ($\rho = -0.0886$) | Global (`31,034`) | 1.02309 | 0.61338 | 48.93% | **0.00456** | `0.0017 MB` |
| LightGBM Global Stats-Only (`66` feat) | Global (`31,034`) | 1.02259 | 0.61199 | 49.00% | 0.01214 | `0.6037 MB` |
| **LightGBM Global Híbrido (`74` feat)** | **Global (`31,034`)** | **1.01377** | **0.60665** | **49.84%** | **0.01145** | `0.6166 MB` |
| *Pinnacle Cierre (Techo de Mercado)* | *Global (`31,034`)* | *1.00105* | *0.59845* | *50.58%* | *0.01029* | — |
| **LightGBM Global Híbrido** | **Top-5 EU (`3,504`)** | **0.97412** | **0.57863** | **53.45%** | **0.01584** | *(mismo)* |
| LightGBM Top-5 xG (`108` feat) | Top-5 EU (`3,504`) | 0.98898 | 0.58548 | 53.17% | 0.01346 | `0.2592 MB` |
| PyTorch HybridNet (`<UNK>`, $T=1.050$) | Top-5 EU (`3,504`) | 0.99038 | 0.59027 | 52.94% | 0.03082 | `0.1681 MB` |
| *Pinnacle Cierre (Techo de Mercado)* | *Top-5 EU (`2,654`)* | *0.96189* | *0.57171* | *54.41%* | *0.02299* | — |

### 2. Predictor de Potencial Sub-23 (`Crack Score`) — Blind Out-of-Time Test (`2022 -> 2023–2025`)

> Split temporal estricto: `Train <= 2020` (`3,192` filas) · `Val & Calibración Isotónica 2021` (`442` filas) · `Blind Test 2022` (`431` filas, `77` explosiones Élite reales en `2023–2025`) · `Scoring en Vivo 2024–2025` (`957` promesas).

| Arquitectura | Tarea | Métrica Principal | Valor ML (LightGBM + SHAP) | Baseline (Edad + Goles) | Mejora Relativa |
| :--- | :--- | :--- | ---: | ---: | :---: |
| Clasificador Isotónico | Prob. Élite Futuro (`is_future_elite`) | **ROC-AUC ↑** | **0.8467** | 0.7547 | `+0.0920` |
| Clasificador Isotónico | Prob. Élite Futuro | **PR-AUC ↑** | **0.5431** | 0.4213 | `+28.9%` |
| Clasificador Isotónico | Calibración Probabilística | **Brier Score ↓** | **0.1072** | 0.1291 | `-17.0%` |
| Regresor LGBM (`l1`) | Pico Z-Score Futuro (`2023–2025`) | **MAE ↓** | **0.6235** | 0.7793 | `-20.0%` |
| Regresor LGBM (`l1`) | Ordenamiento de Talento | **Spearman $\rho$ ↑** | **0.5911** | 0.2714 | `2.18x` |

### 3. Validación Empírica de Compatibilidad de Fichajes (`League Fit Score`, `1,739` Traspasos Inter-Liga)

| Cohorte / Contraste (`n = 1,739` traspasos reales) | Encaje Alto (`Fit >= 75`, `n = 221`) | Encaje Bajo (`Fit < 55`, `n = 756`) | Correlación Global ($\rho$) |
| :--- | ---: | ---: | :---: |
| **Desempeño Post-Traspaso (`score_after`)** | **2.3502** | 0.7321 | **`+0.6519`** ($p < 10^{-6}$) |
| **Residuo Ajustado por Galton (RTM)** | **+0.0734** | -0.0610 | `+0.0462` ($p = 0.054$) |
| *Nota Metodológica (Regresión a la Media)* | Delta crudo `-0.3475` | Delta crudo `+0.0812` | Se evalúa junto al residuo RTM porque el grupo `Fit >= 75` parte de un nivel previo superior. |

### 4. Monte Carlo 10k, CLV/Kelly, Rankings Históricos y Laboratorio GOAT (`1992–2026`)
- **Monte Carlo (`14` ligas-temporada × `10,000` sims):** `MAE = 5.346 pts` (`9/14` favoritos #1 fueron campeones reales).
- **CLV y Kelly (`n = 10,601`):** `lgbm_global_hybrid` vence cierre **`58.1–59.6%`** (`+1.11% a +1.27%` CLV) y `Fractional Kelly (0.25x, cap 2%) + Public Bias > 0` recorta `MaxDD` en `-23 pp` (`76.97%` vs `99.99%`).
- **Scouting v3.0, Rankings y GOAT:** `33,223` jugador-temporadas (`2014–2025`), `4,406` traspasos (`> 92%` cobertura de valor de mercado), `1,446` registros en `season_leaderboards_360.parquet` (`Top-50 Global` y `Top-25 Posición` `2014–2025`), `948` liga-temporadas en `league_dna_360.parquet` (`38` ligas) y **`2,630` goles oficiales de club** en `goat_all_goals_360.parquet` (Cristiano Ronaldo `824`, Lionel Messi `800`, Robert Lewandowski `629`, Neymar `377`).

---

## Estructura del Repositorio (`57.24 MB` en `data/processed/ + models/`)

```text
football-360-ml/
├── .streamlit/config.toml           # Tema base nativo Executive Stadium (Dark)
├── config/
│   └── opta_league_ratings.json     # Catálogo oficial Opta Power Ranking (38 ligas)
├── app/
│   ├── assets/                      # Resúmenes JSON compactos (0.10 MB) para Cloud
│   ├── ui_theme.py                  # Dual Dark/Light + apply_stadium_plotly_layout() (20/20)
│   └── streamlit_app.py             # Aplicación interactiva de 12 vistas (8.86 MB runtime)
├── data/processed/                  # 21 Parquets zstd-9 (55.48 MB total; máx 33.94 MB)
├── models/                          # 6 artefactos entrenados (1.76 MB total)
├── src/
│   ├── ingestion/                   # Auditoría multi-fuente v3.0, Entity Resolution y Lakehouse
│   ├── features/                    # Motor Elo secuencial, Features 360 shift(1) y EDA formal
│   ├── models/                      # Poisson Dixon-Coles, LightGBM+SHAP, PyTorch, Sub-23 Crack Score
│   ├── simulation/                  # Monte Carlo 10k, CLV/Kelly y Diagnóstico Forense
│   └── analytics/                   # Player 360 v3, League Fit, Leaderboards Top-50, League DNA y GOAT
├── docs/                            # DOCUMENTACION_TECNICA_COMPLETA.md, MODEL_CARDS.md, ARCHITECTURE.md, METODOLOGIA
├── tests/                           # Suite automatizada pytest + AppTest (46/46 en fases 1–12)
└── requirements.txt
```

---

## Ejecución Local y Despliegue en Streamlit Community Cloud

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Ejecutar suite completa de pruebas (Fases 1 a 12 -> 46/46 PASSED)
python -m pytest -v

# 3. Iniciar la aplicación web local (12 vistas interactivas Dual Light/Dark)
streamlit run app/streamlit_app.py
```

### Despliegue Directo en Streamlit Community Cloud
1. Conecta el repositorio público **`juanchocce/football-360-ml`** en [share.streamlit.io](https://share.streamlit.io).
2. Selecciona rama **`main`** y **`Main file path: app/streamlit_app.py`**.
3. **Cero secretos ni configuración adicional:** plataforma 100% autocontenida, portable vía `pathlib.Path`, con presupuesto rastreado **`57.24 MB`** (`data/processed/ + models/`, archivo individual máximo `matches_canonical.parquet` = `33.94 MB`) y carga runtime ligera de **`8.86 MB`** (`ASSET_CACHE_VERSION = "v3.0.0"`).

---

**Autor:** Juan Miguel Chocce Puma — *Systems Engineer & BI/DS Analyst*
