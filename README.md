# ⚽ football-360-ml (v2.0)

**Plataforma End-to-End de Analítica Predictiva, Scouting 360, Dinastías Históricas y Simulación Monte Carlo de Fútbol** construida en **Python + Streamlit** sobre **301,794 partidos (`1993–2026`, `38` ligas)**, **`7,826` jugadores y `405,363` tiros (`Top-5 EU 2017–2025`)** y **`1,323` clubes** con arquitectura estrictamente **Anti-Data-Leakage (`.shift(1)`)** y evaluación ciega *Out-of-Time* (`2024–2026`).

---

## Resumen Ejecutivo

- **Cobertura Histórica y Multi-Fuente Unificada:** `301,794` partidos (`22` divisiones europeas + `16` ligas globales `1993–2026`), `16,111` partidos Top-5 EU (`2017–2025`) con **100.00%** de cruce en *Entity Resolution* contra `xGTables` (`478,431` apariciones y `405,363` tiros), `7,826` perfiles completos de jugadores, `1,323` trayectorias históricas de clubes y calibración externa frente a `Clubelo` (`r = 0.9020`, `rho = 0.9183` en Top-5 EU).
- **Cero Data Leakage Verificado:** Toda estadística post-partido (`goles`, `tiros`, `córneres`, `tarjetas`, `xG`, `PPDA`, cuotas de cierre y movimiento de línea) se excluye de las matrices pre-partido `X` y se agrega cronológicamente por `team_id` mediante `.shift(1)`, verificado con pruebas automatizadas de perturbación (`assert_frame_equal`).
- **Aplicación Streamlit de 9 Vistas con Tema Dual (*Executive Stadium* Dark / *Editorial Pitch* Light):** Carga únicamente **`6.24 MB`** de tablas ligeras de servicio en runtime (`2.50 MB` predictivo/simulación + `3.74 MB` analítico 360 + `models/poisson_global.joblib` de `1.7 KB`), con caché versionado `ASSET_CACHE_VERSION = "v2.0.0"` y **`53.39 MB`** de huella total rastreada (`data/processed/ + models/`).

---

## Arquitectura End-to-End (v2.0)

```mermaid
flowchart LR
    RAW["Fuentes Históricas\n301,794 partidos · 38 ligas\n478,431 apariciones · 405,363 tiros"] --> F1["Fase 1: ETL & Entity Resolution\nDevigging Mercado · 100% cruce Top-5\nElo Secuencial (1993–2026)"]
    F1 --> F2["Fase 2: Features Causales shift(1)\nPanel 603,588 filas · EWMA 5/10\nxG Táctico · Squad HHI"]
    F2 --> F3["Fase 3: Modelado Out-of-Time\nPoisson Dixon-Coles · LightGBM+SHAP\nPyTorch HybridNet (<UNK>)"]
    F3 --> F4["Fase 4: Simulación & Prescriptivo\nMonte Carlo 10,000 sims\nCLV · Kelly Fraccional · Forense"]
    F1 --> F6["Fase 6: Motor Analítico 360\nScore Bayesiano + Prime + Radar 6D\nShot DNA · Dinastías · Ligas"]
    F4 & F6 --> F7["Fase 7: App Streamlit (9 Vistas)\n6.24 MB runtime · Dual Light/Dark\n33/33 AppTest & Pytest Gate"]
```

---

## Resultados Verificados y Hallazgos Clave

### 1. Evaluación Predictiva *Out-of-Time* (`Train <= 2022` · `Val == 2023` · `Blind Test 2024–2026`)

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

### 2. Monte Carlo (`10,000` sims), CLV/Kelly y Cold-Start
- **Monte Carlo (`14` ligas-temporada en `E0, SP1, D1, I1, F1, ARG, BRA`):** MAE global de puntos proyectados = **`5.346 pts`** (`9/14` campeones reales coincidieron con el favorito #1).
- **CLV y Kelly (`n = 10,601`):** `lgbm_global_hybrid` vence la línea de cierre **`58.1–59.6%`** (`+1.11% a +1.27%` CLV) y `lgbm_top5_xg` hasta **`61.05%`** (`+1.26%` CLV). `Fractional Kelly (0.25x, cap 2%) + Public Bias > 0` recorta el `Max Drawdown` en `-23 pp` frente a `Full Kelly` (`76.97%` vs `99.99%`).
- **Cold-Start (`<UNK>`):** Cero degradación en `488` partidos con recién ascendidos (`PyTorch LL 0.9829` vs `0.9916` en clubes establecidos).

### 3. Motor Analítico 360: Jugadores, Dinastías de Clubes y Ligas (`1993–2026`)
- **Top-5 Jugadores Históricos por *Football 360 Weighted Score* (`>= 2,500 min`, Top-5 `2017–2025`):**
  1. **Lionel Messi** (`4.9646`, pico `6.1427` en `2018`, `147G/83A`, `5` Galáctico)
  2. **Kylian Mbappe-Lottin** (`4.6897`, pico `6.2985` en `2018`, `232G/64A`, `9/9` Galáctico)
  3. **Erling Haaland** (`4.5884`, pico `5.4982` en `2022`, `174G/39A`, `7/7` Galáctico)
  4. **Robert Lewandowski** (`4.5195`, pico `5.8894` en `2020`, `244G/42A`, `8` Galáctico)
  5. **Sergio Agüero** (`4.2843`, pico `4.6899` en `2017`)
- **Impacto de Fichajes (`>= 600 min` antes y después):** Mayores saltos en **Mateo Retegui** (`Genoa -> Atalanta`, `+3.0534`) y **Gareth Bale** (`Real Madrid -> Tottenham`, `+2.7577`); mayor caída en **Paco Alcácer** (`Dortmund -> Villarreal`, `-2.7373`).
- **Dinastías de Clubes por `peak_elo` (`1993–2026`):** **Liverpool** (`1979.06`, `2020-02-29`), **Bayern Munich** (`1959.10`, `2014-03-29`, `23` títulos), **Manchester City** (`1946.79`, `2019-05-12`), **Barcelona** (`1933.31`, `2011-04-30`, `18` títulos), **Chelsea** (`1923.04`, `2006-01-22`).
- **Campañas Top-5 EU más exigentes (`907` temporadas completas):** **Juventus 2013/14** (`102 pts`, `33W-2L`), **Man City 2017/18** (`100 pts`), **Barcelona 2012/13** (`100 pts`), **Real Madrid 2011/12** (`100 pts` vs Barça `91 pts`) y **Man City 2018/19** (`98 pts` vs Liverpool `97 pts`, `competitiveness_index = 20.48`).

---

## Estructura del Repositorio (`53.39 MB` en `data/processed/ + models/`)

```text
football-360-ml/
├── .streamlit/config.toml           # Tema base nativo Executive Stadium (Dark)
├── app/
│   ├── assets/                      # Resúmenes JSON compactos (0.08 MB) para Cloud
│   ├── ui_theme.py                  # Dual Dark/Light + apply_stadium_plotly_layout() (incl. Polar)
│   └── streamlit_app.py             # Aplicación interactiva de 9 vistas (6.24 MB runtime)
├── data/processed/                  # 15 Parquets zstd (51.74 MB total; máx 34.63 MB)
├── models/                          # 5 artefactos entrenados (1.65 MB total)
├── src/
│   ├── ingestion/                   # Auditoría, Entity Resolution y ETL canónico
│   ├── features/                    # Motor Elo secuencial, Features 360 shift(1) y EDA formal
│   ├── models/                      # Poisson Dixon-Coles, LightGBM+SHAP, PyTorch HybridNet
│   ├── simulation/                  # Monte Carlo 10k, CLV/Kelly y Diagnóstico Forense
│   └── analytics/                   # Motor 360 Jugadores, Shot DNA, Fichajes, Clubes y Ligas
├── docs/                            # DOCUMENTACION_TECNICA_COMPLETA.md, MODEL_CARDS.md, ARCHITECTURE.md
├── tests/                           # Suite automatizada pytest + AppTest (33/33 en fases 1–7)
└── requirements.txt
```

---

## Ejecución Local y Despliegue en Streamlit Community Cloud

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Ejecutar suite completa de pruebas (ETL, anti-leakage, modelos, simulación, analítica 360 y UI AppTest)
python -m pytest -v

# 3. Iniciar la aplicación web local (9 vistas interactivas)
streamlit run app/streamlit_app.py
```

### Despliegue Directo en Streamlit Community Cloud
1. Conecta el repositorio público **`juanchocce/football-360-ml`** en [share.streamlit.io](https://share.streamlit.io).
2. Selecciona rama **`main`** y **`Main file path: app/streamlit_app.py`**.
3. **Cero secretos ni configuración adicional:** la plataforma es 100% autocontenida, portable (`pathlib.Path`), con huella Git ligera (**`53.39 MB`** en `data/processed/ + models/`) y carga runtime de **`6.24 MB`**.

---

**Autor:** Juan Miguel Chocce Puma — *Systems Engineer & BI/DS Analyst*
