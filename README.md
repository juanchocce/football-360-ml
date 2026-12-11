# ⚽ football-360-ml (v4.0.0)

**Plataforma End-to-End de Data Lakehouse, Analítica Predictiva, Scouting ML, Clustering Táctico 2D/3D, Desarrollo Juvenil (*Youth-to-Prime*) y Simulación Monte Carlo de Fútbol** construida en **Python + Streamlit** sobre **302,662 partidos (`1992–2026`, `38` ligas calibradas con Opta Power Ranking)**, **`55,090` jugadores con edad exacta por temporada (`33,223` jugador-temporadas `2014/2015–2025/2026`)**, **`16,984` club-temporadas (`1993/1994–2026/2027`)**, **`542,462` disparos espaciales** y **`2,630` goles oficiales de club GOAT (`2002–2026`)**, bajo arquitectura estricta **Anti-Data-Leakage (`.shift(1)`)** y evaluación ciega *Out-of-Time*.

---

## Resumen Ejecutivo (v4.0.0)

- **Data Lakehouse Longitudinal v4.0 (`1992–2026`):** Integración determinista de `10+` fuentes multi-origen (`Football-Data`, `xGTables`, `Understat 2014–2023`, `Transfermarkt`, `FBRef`, `Big Five 1995–2019`, `Clubelo`, `Football Events`, `Historico Premier League` y `GOAT Club Goals`), resolviendo `12` conflictos estructurales (`C1..C12`) y `9` colisiones de homónimos de fecha de nacimiento.
- **Granularidad Temporal Dual y Edad Exacta:** Exposición explícita de `season_label = "YYYY/YYYY+1"` en las `7` tablas estacionales y reserva exclusiva de `calendar_year = YYYY` (`1 ene – 31 dic`) para eventos con fecha exacta (`goat_all_goals_360.parquet`), con `age_at_season_start` (`01-Ago`) y `age_at_season_peak` (`01-Feb`) en `94.19%` de temporadas calificadas (`[15.20, 43.61]` años) y `5` bandas explícitas (`Galáctico`, `Estrella`, `Titular Top`, `Nivel Medio`, `Nivel Bajo`).
- **Clustering Táctico 2D/3D Offline (`PCA` + `UMAP` + `K-Means`):** Escalado estricto (`StandardScaler`) dentro de cada posición (`FW=3,030`, `MF=7,831`, `DF=6,943`, `GK=1,440`) y sobre `1,166` club-temporadas tácticas Top-5 EU (`2014/15–2025/26`), generando **`15` arquetipos de jugadores + `4` estilos de club** (`Silhouette = 0.2181–0.2990`, `Calinski-Harabasz = 592–2,767`, `PCA var = 61.6%–81.5%`), buscador KNN táctico y curvas de cohorte (`17–38` años) + regresiones lineales/logarítmicas (`npxG+xA` vs `npG+A`, `R² = 0.8152`) en `app/assets/v4_cohort_curves.json`.
- **Desarrollo Juvenil (*Youth-to-Prime* y *Development Lift*) sin Sesgo de Supervivencia:** Seguimiento de `889` debutantes Sub-21 (`811` en `2014/15–2024/25`, conservando `1,415` filas `< 900 min` y `216` salidas de Top-5 = `26.63%`) en 4 arquetipos, más modelo residual `Ridge` sobre `1,166` jugador-temporadas Sub-21 para `57` clubes (`n >= 8`) y `5` ligas (`Bundesliga D1 +0.1001`, `La Liga SP1 +0.0741`; *Posesión Dominante* `+0.4935` > *Gegenpressing Vertical* `+0.1046` > *Bloque Bajo* `-0.0635` > *Juego Directo* `-0.1293`).
- **Laboratorio GOAT Dual e Inflación P99 (`2002–2026`):** Conservación matemática exacta entre *Por Temporada* y *Por Año Calendario* (`CR7=824`, `Messi=800`, `Lewandowski=629`, `Neymar=377`, `diff=0`), diferenciando picos de año natural (Messi `79` en `2012` vs `69` en `2011/2012`), rachas galácticas consecutivas (`14–15` años) e inflación del umbral `P99` (`+17.0%` en `weighted_score` `2014/15–2024/25`).
- **Motores Predictivos Out-of-Time:**
  - **Partidos (`2024–2026`):** `LightGBM Global Híbrido` (`Log-Loss 1.01377` global / **`0.97412`** Top-5 EU), `Poisson Dixon-Coles` (`ECE 0.00456`), `PyTorch HybridNet` (`Cold-Start <UNK>`) y **Monte Carlo (`10,000` sims/liga)**.
  - **Scouting ML Sub-23 (`Crack Score`):** **`ROC-AUC = 0.8467`**, **`MAE = 0.6235`**, **`Spearman rho = 0.5911`** en Blind Test `2022 -> 2023–2025`.
  - **Compatibilidad Jugador ↔ Liga (`League Fit Score`):** `31,581` evaluaciones (`2,871` jugadores × `11` ligas), validado en `1,739` fichajes inter-liga (`rho = +0.6519`, ajustado por efecto Galton).
- **Aplicación Streamlit Dual-Theme de 14 Vistas (`v4.0.0`):** Embudo Pedagógico (*Descriptivo → Diagnóstico → Predictivo → Prescriptivo*), paridad Plotly AST **`34/34` (`100%`)** en 2D, 3D (`Scatter3d`/`Surface`), Polar Pizza y Ternary, carga runtime ligera de **`10.57 MB`** (`< 14 MB`) y presupuesto total `data/processed/ + models/` = **`59.06 MB <= 62.0 MB`**.

---

## Arquitectura End-to-End (v4.0.0)

```mermaid
flowchart LR
    L1["1. Lakehouse Longitudinal v4.0\n302,662 partidos · 38 ligas Opta\n55,090 jugadores (91.8% birth_date)\n16,984 club-temp · 542,462 tiros"] --> L2["2. Clustering 2D/3D & Longitudinal\nPCA + UMAP 2D/3D + K-Means (15+4)\nYouth-to-Prime & Development Lift\nGOAT Dual (Temporada vs Año Cal.)"]
    L2 --> L3["3. Motor Predictivo & Simulación\nLightGBM+SHAP · Dixon-Coles · PyTorch\nSub-23 Crack ML · League Fit 11 Ligas\nMonte Carlo 10k · CLV / Kelly"]
    L3 --> L4["4. App Streamlit Dual-Theme v4.0.0\nEmbudo Pedagógico (14 Vistas · 34 Gráficos)\n10.57 MB Runtime · 59.06 MB Cloud\n60/60 Pytest + AppTest Gate"]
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

## Estructura del Repositorio (`59.06 MB` en `data/processed/ + models/`)

```text
football-360-ml/
├── .streamlit/config.toml           # Tema base nativo Executive Stadium (Dark)
├── config/
│   └── opta_league_ratings.json     # Catálogo oficial Opta Power Ranking (38 ligas)
├── app/
│   ├── assets/                      # Resúmenes JSON + v4_cohort_curves.json (0.21 MB)
│   ├── ui_theme.py                  # Dual Dark/Light + apply_stadium_plotly_layout() (2D/3D/Polar/Ternary)
│   ├── views_v4_explore.py          # Vistas 2–8 v4.0 (22/22 paridad AST)
│   └── streamlit_app.py             # Shell 14 vistas + Vistas 1 y 9–14 (12/12 paridad AST · 10.57 MB runtime)
├── data/processed/                  # 24 Parquets zstd-9 (57.30 MB total; máx 33.94 MB < 40 MB)
├── models/                          # 6 artefactos entrenados (1.76 MB total)
├── src/
│   ├── ingestion/                   # Auditoría multi-fuente, Entity Resolution y Lakehouse v3/v4
│   ├── features/                    # Motor Elo secuencial, Features 360 shift(1) y EDA formal
│   ├── models/                      # Poisson Dixon-Coles, LightGBM+SHAP, PyTorch, Sub-23 Crack Score
│   ├── simulation/                  # Monte Carlo 10k, CLV/Kelly y Diagnóstico Forense
│   └── analytics/                   # Enriquecimiento temporal/edad, UMAP/PCA/K-Means, Youth Lift y GOAT Longevity
├── docs/                            # DOCUMENTACION_TECNICA_COMPLETA.md, MODEL_CARDS.md, ARCHITECTURE.md, METODOLOGIA
├── tests/                           # Suite automatizada pytest + AppTest (60/60 en fases 1–17)
└── requirements.txt
```

---

## Ejecución Local y Despliegue en Streamlit Community Cloud

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Ejecutar suite completa de pruebas (Fases 1 a 17 -> 60/60 PASSED)
python -m pytest -v

# 3. Iniciar la aplicación web local (14 vistas interactivas Dual Light/Dark)
streamlit run app/streamlit_app.py
```

### Despliegue Directo en Streamlit Community Cloud
1. Conecta el repositorio público **`juanchocce/football-360-ml`** en [share.streamlit.io](https://share.streamlit.io).
2. Selecciona rama **`main`** y **`Main file path: app/streamlit_app.py`**.
3. **Cero secretos ni configuración adicional:** plataforma 100% autocontenida, portable vía `pathlib.Path`, con presupuesto rastreado **`59.06 MB`** (`<= 62.0 MB`, archivo individual máximo `33.94 MB < 40 MB`) y carga runtime ligera de **`10.57 MB`** (`ASSET_CACHE_VERSION = "v4.0.0"`).

---

**Autor:** Juan Miguel Chocce Puma — *Systems Engineer & BI/DS Analyst*
