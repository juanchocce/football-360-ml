# ⚽ football-360-ml

**Plataforma End-to-End de Analítica Predictiva, Modelado Probabilístico y Simulación Monte Carlo de Fútbol** construida en **Python + Streamlit** sobre **301,794 partidos históricos (`1993–2026`, `38` ligas globales)** con arquitectura estrictamente **Anti-Data-Leakage (`.shift(1)`)** y evaluación ciega *Out-of-Time* (`2024–2026`).

---

## Resumen Ejecutivo

- **Cobertura Multi-Fuente Unificada:** `301,794` partidos de `Football-Data` (`22` divisiones europeas + `16` ligas globales), `16,111` partidos Top-5 EU (`2017–2025`) con **100.00%** de cruce en *Entity Resolution* contra `xGTables` (`xG`, `npxG`, `PPDA`, `deep`, `478,431` apariciones) y validación externa frente al snapshot de `Clubelo` (`r = 0.9020`, `rho = 0.9183` en Top-5 EU).
- **Cero Data Leakage Verificado:** Toda estadística post-partido (`goles`, `tiros`, `córneres`, `tarjetas`, `xG`, cuotas de cierre y movimiento de línea) se excluye de las matrices pre-partido `X` y pasa por `.shift(1)` cronológico verificado mediante prueba automatizada de perturbación (`assert_frame_equal`).
- **Aplicación Interactiva Dual (*Executive Stadium* Dark / *Editorial Pitch* Light):** Carga únicamente **`2.50 MB`** de artefactos ligeros de servicio (`5` Parquets + `models/poisson_global.joblib` de `1.7 KB`) con simulador en vivo Dixon-Coles `0..6 × 0..6`, Escenarios en 1 Clic, Explicador Dual, SHAP, Monte Carlo (`10,000` iteraciones) y auditoría CLV/Kelly.

---

## Arquitectura End-to-End

```mermaid
flowchart LR
    RAW["Fuentes Crudas\n301,794 partidos · 38 ligas\n+ xGTables Top-5 + Clubelo"] --> F1["Fase 1: ETL & Entity Resolution\ndim_teams (2,362) · Devigging\nElo Secuencial (1993–2026)"]
    F1 --> F2["Fase 2: Features Causales 360\nPanel 603,588 filas · shift(1)\nEWMA 5/10 · xG · Squad HHI"]
    F2 --> F3["Fase 3: Modelado Out-of-Time\nPoisson Dixon-Coles · LightGBM+SHAP\nPyTorch HybridNet (Entity Emb)"]
    F3 --> F4["Fase 4: Simulación & Prescriptivo\nMonte Carlo 10,000 sims\nCLV · Kelly Fraccional · Forense"]
    F4 --> F5["Fase 5: App Streamlit Dual\n2.50 MB runtime · AppTest Gate\nExecutive Stadium / Editorial Pitch"]
```

---

## Resultados Verificados *Out-of-Time* (`Test 2024–2026`)

Evaluación estrictamente cronológica: `Train (<= 2022)` · `Validation / Calibration (2023)` · `Blind Test (2024–2026)`.

### 1. Clasificación Probabilística 1X2 (Top-5 EU `n = 3,504` y Global `n = 31,034`)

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

### 2. Simulación Monte Carlo, CLV y Auditoría Forense
- **Monte Carlo (`14` ligas-temporada × `10,000` sims en `E0, SP1, D1, I1, F1, ARG, BRA`):** MAE global de puntos proyectados = **`5.346 pts`** (`9/14` campeones reales coincidieron con el favorito #1).
- **Closing Line Value (`n = 10,601` apertura + cierre Pinnacle):** `lgbm_global_hybrid` vence la línea de cierre en **`58.1–59.6%`** (`+1.11% a +1.27%` CLV) y `lgbm_top5_xg` hasta **`61.05%`** (`+1.26%` CLV). En gestión de riesgo, `Fractional Kelly (0.25x, cap 2%) + Public Bias > 0` reduce el `Max Drawdown` en `-23 pp` frente a `Full Kelly` (`76.97%` vs `99.99%`), confirmando transparentemente la eficiencia de mercado ante el *vig* de Pinnacle (`~2.5%`).
- **Resiliencia *Cold-Start* (`<UNK>`):** Cero degradación de Log-Loss en `488` partidos con clubes recién ascendidos (`PyTorch LL 0.9829` vs `0.9916` en clubes establecidos).

---

## Estructura del Repositorio

```text
football-360-ml/
├── .streamlit/config.toml           # Tema nativo Executive Stadium (Dark)
├── app/
│   ├── ui_theme.py                  # Sistema dual Dark/Light + apply_stadium_plotly_layout()
│   └── streamlit_app.py             # Aplicación interactiva de 6 vistas (2.50 MB en runtime)
├── data/processed/                  # Parquets zstd (< 93 MB total; 5 tablas de servicio = 2.50 MB)
├── models/                          # 5 artefactos entrenados (1.65 MB total)
├── src/
│   ├── ingestion/                   # Auditoría, Entity Resolution y ETL canónico
│   ├── features/                    # Motor Elo secuencial, Features 360 shift(1) y EDA formal
│   ├── models/                      # Poisson Dixon-Coles, LightGBM+SHAP, PyTorch HybridNet
│   └── simulation/                  # Monte Carlo 10k, CLV/Kelly y Diagnóstico Forense
├── docs/                            # DOCUMENTACION_TECNICA_COMPLETA.md, MODEL_CARDS.md, ARCHITECTURE.md
├── tests/                           # Suite automatizada pytest + AppTest (fases 1 a 5)
└── requirements.txt
```

---

## Ejecución Local y Pruebas

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Ejecutar suite completa de pruebas (ETL, anti-leakage, modelos, simulación y AppTest UI)
python -m pytest -v

# 3. Iniciar la aplicación web local
streamlit run app/streamlit_app.py
```

## Despliegue en Streamlit Community Cloud

1. Conecta el repositorio `juanchocce/football-360-ml` en [share.streamlit.io](https://share.streamlit.io).
2. Selecciona rama **`main`** y **`Main file path: app/streamlit_app.py`**.
3. No se requieren secretos ni variables `.env`: la app es 100% autocontenida, portable y carga en `< 2 s` desde los Parquets ligeros de servicio (`2.50 MB`).

---

**Autor:** Juan Miguel Chocce Puma — *Systems Engineer & BI/DS Analyst*
