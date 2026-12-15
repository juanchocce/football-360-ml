# ⚽ football-360-ml (v5.0.0)

**Plataforma Bilingüe (`🌐 Español` ↔ `🌐 English`) End-to-End de Data Lakehouse Universal (`2002–2026`), Analítica Predictiva, Scouting ML, Segmentación Equitativa de Rivales (`Clase A–E`), Extrapolación Táctica Local y Corroboración Cíclica Out-of-Time** construida en **Python + Streamlit** sobre **302,662 partidos (`1992–2026`, `38` ligas Opta)**, **`76,559` jugador-temporadas universales (`2002/2003–2025/2026`, `21,581` jugadores)**, **`70,773` splits de rivales `Clase A–E` Per-90**, **`16,984` club-temporadas**, **`542,462` disparos espaciales** y **`2,630` goles oficiales GOAT (`2002–2026`)**, bajo arquitectura estricta **Anti-Data-Leakage (`.shift(1)`)** y presupuesto Cloud **`61.91 MB <= 62.00 MB`**.

---

## Resumen Ejecutivo (v5.0.0)

- **Histórico Universal Anti-Anacronismo (`2002/2003–2025/2026`):** `player_seasons_universal_360.parquet` (`76,559` filas, `21,581` jugadores, `24` temporadas continuas rescatando carreras completas como Cristiano Ronaldo `2002–2026` y Lionel Messi `2003–2026`) con **dos escalas paralelas** calibradas por el factor histórico `Opta/Elo`:
  - `universal_facts_zscore` (`2002–2026`): 100% basado en hechos observables (`npG/90`, `Penaltis/90`, `Assists/90`, `Clutch/90`, `Rate vs Clase A+B/90`) con suavizado bayesiano (`prior_minutes = 600`).
  - `optical_modern_zscore` (`2014–2026`): incorpora `npxG/90`, `xA/90`, `xGBuildup/90` y `PSxG/90`, manteniendo **`0` valores no-nulos antes de `2014/2015`** (regla estricta de no fabricación de xG; alineación inter-escala `r = 0.8842` en `2014–2025`).
- **Desacoplamiento Role-Adaptive (`Finalización vs. Creación`):** Sub-índices ortogonales `finishing_score_0_100` vs. `playmaking_score_0_100` (`r = -0.0311`) con pesos adaptativos por 5 roles tácticos (`80/20` Delantero Centro, `60/40` Extremo/SP, `40/60` Mediapunta, `20/80` Pivote/Interior, `15/85` Defensa/Arquero).
- **Segmentación Equitativa de Rivales (`Clase A–E` Per-90):** `opponent_tier_splits_360.parquet` (`70,773` filas, `19,900` jugadores) clasificando cada rival en su propia liga-temporada mediante cuartiles proporcionales (`Clase A 23.5%`, `B 26.3%`, `C 23.7%`, `D 26.5%`, Elo monótono `1632.1 > 1533.6 > 1483.7 > 1437.9`) más `Clase E` (Eliminatorias UEFA / Copas, `48,847` filas), con tasas por 90 minutos y `Flat-Track Index = tasa_D / tasa_AB`.
- **Extrapolación Local (`0` Descargas Externas):**
  - `player_duel_zones_360.parquet` (`6,075` jugadores): zonas de choque y peligro por tercios (`def/mid/att_third_share`), toques en área, faltas ganadas en peligro/90, duelos/90 (`FBRef 2023/24` + `FOOTBALL EVENTOS 2011–2017`) y evolución biomecánica `2007–2016` (`European Soccer Database`: `3,088` jugadores).
  - `player_resilience_onoff_360.parquet` (`14,475` jugadores): **Team Carry (`On-Off PPG Delta`, `14,367`)**, **Fatiga por Congestión (`<= 3d` vs `>= 6d`, `10,022`)** y **Recuperación Post-Lesión (`5` partidos tras `>= 4` ausencias, `10,416`)**.
- **Corroboración Cíclica Out-of-Time vs. Regresión Lineal Ingenua (`OLS`):** `app/assets/v5_cyclical_forecast_audit.json` (`Train <= 2022/2023`, `Test 2023/2024–2025/2026`) demostrando que el ML cíclico (`P10/P50/P90`) supera ampliamente a una recta `OLS` en los 3 dominios:
  - **Jugadores (`Sub-23 → Prime`):** `MAE 0.693 vs 1.231` (`-43.7%`), `Turning-Point 83.6% vs 68.8%`, `Cov P10–P90 78.0%`.
  - **Fichajes (`League Fit`):** `MAE 0.363 vs 0.708` (`-48.7%`), `Turning-Point 87.9% vs 0.0%`, `Cov P10–P90 80.4%`.
  - **Clubes (`Elo` bloques de 5 jornadas):** `MAE 13.22 vs 69.43` (`-81.0%`), `VolRatio 0.991`, `Turning-Point 71.4% vs 60.6%`, `Cov P10–P90 77.4%`.
- **Aplicación Streamlit Bilingüe (`ES`/`EN`) Dual-Theme de 14 Vistas (`v5.0.0`):** Selector compacto `🌐 Español` / `🌐 English` (`i18n_es.json` / `i18n_en.json` + `tr()`), triple paridad AST **`39/39/39` (`100%`)** (`st.plotly_chart == apply_stadium_plotly_layout == render_chart_guide`), carga runtime ligera **`11.29 MB`** (`< 15.0 MB` con *predicate pushdown* PyArrow para consultas históricas) y peso total **`61.91 MB <= 62.00 MB`**.

---

## Arquitectura End-to-End (v5.0.0)

```mermaid
flowchart LR
    L1["1. Lakehouse Universal v5.0\n302,662 partidos · 38 ligas Opta\n76,559 jug-temp (2002–2026)\n70,773 splits Rivales Clase A–E"] --> L2["2. Extrapolación & Clustering\nZonas Choque · Biomecánica 07–16\nOn-Off PPG · Fatiga · Post-Lesión\nUMAP 2D/3D · Youth Lift · GOAT Dual"]
    L2 --> L3["3. Predictivo & Auditoría Cíclica\nLightGBM+SHAP · Dixon-Coles · PyTorch\nSub-23 Crack ML · League Fit 11 Ligas\nCorroboración Cíclica P10–P90 vs OLS"]
    L3 --> L4["4. App Bilingüe ES/EN v5.0.0\n14 Vistas · 39/39/39 AST · Dual Theme\n11.29 MB Runtime · 61.91 MB Cloud\n75/75 Pytest + AppTest Gate"]
```

---

## Embudo Pedagógico de 14 Vistas (Simple → Complejo)

| Bloque Pedagógico | Vistas | Visualizaciones y Capacidades Clave |
| :--- | :--- | :--- |
| **I. Exploración Descriptiva** | **V1–V4** | **V1** Guía Ejecutiva · **V2** Perfil 360° Jugador vs Duelo 1v1 (*Pizza Polar + Ghost P50/P90*, *Connected Scatterplot*, *Shot Map KDE + Superficie 3D xG*, *Lollipop Divergente*) · **V3** Perfil 360° Club y Dinastías 1993–2026 (*Clúster Táctico 2D/3D*, estrellas Prime) · **V4** Rankings Top-20/25/50/100 y 5 Bandas (*Beeswarm*, *Regresión Lineal `npxG+xA` vs `npG+A`*) |
| **II. Diagnóstico y Trayectorias** | **V5–V8** | **V5** Mapa de Estilos y Clustering ML (*UMAP/PCA 2D vs Cubo 3D*, *Buscador KNN*, *Ternary Plot*) · **V6** Desarrollo Juvenil (*Curvas de Envejecimiento P25–P75 + Regresión Log-Lineal*, 4 arquetipos, *Club/League Development Lift*) · **V7** Laboratorio GOAT (*Temporada vs Año Calendario*, *Bump Chart*, *Streamgraph*, *Rachas Galácticas*, *Inflación P99*) · **V8** ADN Táctico de Ligas, Exigencia y *Dumbbell Chart* (Efecto Galton) |
| **III. Modelos Predictivos** | **V9–V12** | **V9** Radar Sub-23 (*Crack Score + SHAP + Regresión Cuantílica Fan P10/P50/P90*) · **V10** Compatibilidad de Fichajes (*League Fit Score* 11 ligas) · **V11** Simulador de Partido en Vivo (*Dixon-Coles 7×7*) · **V12** Laboratorio de Modelos ML y SHAP (*Blind Test 31,034 partidos*) |
| **IV. Prescriptivo y Auditoría** | **V13–V14** | **V13** Simulador Monte Carlo 10k (*Ridgeline Plot* de puntos + probabilidades de tabla) · **V14** Mercado CLV, Riesgo Kelly (*Bland-Altman Plot* Modelo vs Pinnacle + Kelly Fraccional `0.25x`) y Auditoría Forense / Docs |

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

## Estructura del Repositorio (`61.91 MB` en `data/processed/ + models/`)

```text
football-360-ml/
├── .streamlit/config.toml           # Tema base nativo Executive Stadium (Dark)
├── config/
│   └── opta_league_ratings.json     # Catálogo oficial Opta Power Ranking (38 ligas)
├── app/
│   ├── __init__.py                  # Paquete explícito Cloud-safe
│   ├── assets/                      # i18n_es.json, i18n_en.json, v5_cyclical_forecast_audit.json, v4_cohort_curves.json
│   ├── ui_theme.py                  # Dual Dark/Light + tr() i18n + apply_stadium_plotly_layout() + render_chart_guide()
│   ├── views_v4_explore.py          # Vistas 2–8 (22/22/22 paridad AST)
│   ├── views_v5_addons.py           # Universal 2002–2026, Rivales A–E, Zonas Choque, On-Off y Cíclico vs OLS (5/5/5 AST)
│   └── streamlit_app.py             # Shell 14 vistas bilingüe ES/EN + Vistas 1 y 9–14 (12/12/12 AST · 11.29 MB runtime)
├── data/processed/                  # 28 Parquets zstd-9 (60.15 MB total; máx 33.94 MB < 40 MB)
├── models/                          # 6 artefactos entrenados (1.76 MB total)
├── src/
│   ├── ingestion/                   # Auditoría multi-fuente, Entity Resolution y Lakehouse v3/v4
│   ├── features/                    # Motor Elo secuencial, Features 360 shift(1) y EDA formal
│   ├── models/                      # Poisson Dixon-Coles, LightGBM+SHAP, PyTorch, Sub-23 Crack Score
│   ├── simulation/                  # Monte Carlo 10k, CLV/Kelly y Diagnóstico Forense
│   └── analytics/                   # Universal 2002–2026, Clase A–E, Zonas Choque/On-Off, Cíclico vs OLS, UMAP/Youth/GOAT
├── docs/                            # DOCUMENTACION_TECNICA_COMPLETA.md, MODEL_CARDS.md, ARCHITECTURE.md, METODOLOGIA
├── tests/                           # Suite automatizada pytest + AppTest bilingüe ES/EN Dark/Light (75/75)
└── requirements.txt
```

---

## Ejecución Local y Despliegue en Streamlit Community Cloud

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Ejecutar suite completa de pruebas (Fases 1 a 22 -> 75/75 PASSED)
python -m pytest -v

# 3. Iniciar la aplicación web local (14 vistas bilingües ES/EN Dual Light/Dark)
streamlit run app/streamlit_app.py
```

### Despliegue Directo en Streamlit Community Cloud
1. Conecta el repositorio público **`juanchocce/football-360-ml`** en [share.streamlit.io](https://share.streamlit.io).
2. Selecciona rama **`main`** y **`Main file path: app/streamlit_app.py`**.
3. **Cero secretos ni configuración adicional:** plataforma 100% autocontenida, portable vía `pathlib.Path`, con presupuesto rastreado **`61.91 MB`** (`<= 62.00 MB`, archivo individual máximo `33.94 MB < 40 MB`) y carga runtime ligera de **`11.29 MB`** (`ASSET_CACHE_VERSION = "v5.0.0"`).

---

**Autor:** Juan Miguel Chocce Puma — *Systems Engineer & BI/DS Analyst*
