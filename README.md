# ⚽ football-360-ml (v7.0.0)

**Plataforma Bilingüe (`🌐 Español` ↔ `🌐 English`) End-to-End de Analítica Futbolística, Scouting Justo por Posición (`GK/DF/MF/FW`), Compatibilidad Jugador ↔ Club (`5/10/15 años/Histórico`), Dependencia de Estrella vs. Juego Colectivo (`Gini/HHI`), Choque de Estilos `4×4` por Club y Predicciones Auditadas en Ciclo Cerrado (`Closed-Loop`)** construida en **Python + Streamlit** sobre **303,383 partidos (`1992–2026`, `38` ligas Opta)**, **`76,559` jugador-temporadas universales (`2002–2026`, `21,581` jugadores)**, **`70,773` perfiles desagregados por rival y torneo**, **`30,270` redes de socios de cancha**, **`165,168` evaluaciones Jugador ↔ Club**, **`3,364` índices de dependencia de estrella**, **`542,462` disparos espaciales** y **`2,630` goles oficiales GOAT**, bajo arquitectura estricta **Anti-Data-Leakage (`.shift(1)`)**, carga runtime ligera (**`11.78 MB < 25 MB`**) y cero archivos `>= 50 MB` (`máx 5.10 MB`).

---

## Resumen Ejecutivo (v7.0.0)

- **Niveles Estrictamente por Posición (`GK/DF/MF/FW`) y Solidez Defensiva Real:** `performance_band_v7` calcula percentiles estrictamente dentro de `(temporada, posición)` (`~1% Galáctico`, `~4% Estrella`, `~15% Titular Top`) e integra goles recibidos del equipo (`team_ga_90`) y valla invicta (`clean_sheet_rate`) para porteros y defensores, eliminando el sesgo ofensivo histórico.
- **Rivales y Torneos Estrictamente Separados + Momentos Clave `>=75'` (`player_competitions_clutch_360.parquet`):** Desagregación real por bloque de rival (**`Top 5`**, **`6–10`**, **`11–15`**, **`16–20`**, nunca fusionados) y por competición (**`Liga Doméstica`**, **`UCL Fase Liga/Grupos`**, **`UCL Eliminatorias`**, **`Europa/Conference`**, **`Copas Nacionales`**, **`Supercopas`** con coincidencia exacta en finales), más `availability_pct`, `consistency_index`, `clutch_goals_75plus` + `clutch_assists_75plus` y `points_won_estimate`.
- **Motor `Club Fit` (Jugador ↔ Club en 4 Ventanas) y Vulnerabilidad Táctica por Club (`player_club_fit_matrix.parquet`, `club_style_vulnerability_360.parquet`):** Evalúa compatibilidad de fichajes a nivel club en ventanas `5 / 10 / 15 años / Histórico` (etiquetando honestamente `optical_xg_ppda` vs. `historical_gf_ga_proxy`) y responde club por club (*Real Madrid, Liverpool, Barcelona, Man City, Inter, Bayern...*) qué estilos vence y qué estilos lo neutralizan.
- **Dependencia de Estrella vs. Equipo Colectivo (`Gini/HHI`) y Ecosistema de Compañeros (`club_star_dependency_360.parquet`, `player_teammate_synergy_360.parquet`):** Cuantifica la cuota ofensiva de la figura Top-1/Top-2 (`Gini`/`HHI` por club-temporada) y reconstruye los **Top-5 socios de cancha** por minutos compartidos y el **Índice de Adaptabilidad entre Ecosistemas**.
- **Flujo `Closed-Loop` de Predicciones + Backfiller `xG/PPDA 2026/27` (`predictions_ledger.parquet`, `src/ingestion/backfill_2627_xg.py`):** Registro inmutable *append-only* pre-partido que liquida automáticamente `actual_result`, `top1_hit`, `brier_score` y `log_loss` al ingresar resultados reales vía `sync_daily_live.py`, actualizando `team_elo_current.parquet` secuencialmente.
- **UI/UX `v7.0.0` Limpia de 14 Vistas (Sin Duplicidades, Fullscreen Light/Dark Opaco y Cero Ruido `float32`):** Paridad AST **`100%` (`44/44/44`)**, **`19/19`** tablas con leyenda y formateo numérico estricto (`0` dec. enteros, `1` dec. `%`/`Edad`, `<=2` dec. resto), filtro de volumen `>=1,800 min` en outliers, lenguaje humano claro ES/EN, defaults obligatorios (**Cristiano Ronaldo** y **Lamine Yamal**), runtime eager **`11.78 MB < 25.0 MB`**, archivo máximo **`5.10 MB < 50.0 MB`** y **`34.16 MB`** combinados en `data/processed/ + models/`.

---

## Arquitectura End-to-End (v7.0.0)

```mermaid
flowchart LR
    L1["1. Lakehouse Universal & Delta 26/27\n303,383 partidos · 38 ligas Opta\nCrosswalk 10 ligas · Backfiller xG 26/27\nClosed-Loop Ledger + Elo Secuencial"] --> L2["2. Diagnóstico Posicional & Sinergia\nTiers por Posición (GK/DF/MF/FW)\nRivales Top 5..16–20 · Torneos Separados\nClutch >=75' · Gini/HHI · Top-5 Socios"]
    L2 --> L3["3. Scouting, Club Fit & Predicción\nClub Fit (5/10/15/Hist) · Choque 4×4/Club\nDixon-Coles + Elo · Sub-23 Recalibrado\nLightGBM+SHAP · Monte Carlo 10k"]
    L3 --> L4["4. App Bilingüe ES/EN v7.0.0\n14 Vistas Limpias · 44/44/44 AST\nFullscreen Light/Dark · 0 Ruido float32\n11.78 MB Runtime · 112/112 Pytest"]
```

---

## Arquitectura Limpia de 14 Vistas (`v7.0.0`)

| Bloque | Vistas | Capacidades y Visualizaciones Clave |
| :--- | :--- | :--- |
| **I. Exploración (Jugadores & Clubes)** | **V1–V5** | **V1** Inicio y Resumen Ejecutivo (KPIs dinámicos reales) · **V2** Perfil de Jugador y Comparador 1v1 (*default Cristiano Ronaldo*, rivales `Top 5..16–20`, torneos separados, Clutch `>=75'`, Top-5 socios) · **V3** Perfil de Club, Dinastías (`5/10/15/Histórico`) y Dependencia de Estrella (`Gini/HHI`) · **V4** Rankings por Posición (`Top 10/25/50/100`) y niveles justos `GK/DF/MF/FW` · **V5** Laboratorio de Leyendas (*GOAT* + referentes modernos: Bellingham 23/24, Mbappé, Haaland, Gareth Bale) |
| **II. Scouting, Estilos y Trayectorias** | **V6–V9** | **V6** Buscador de Gemelos Tácticos KNN (*100% jugadores, default Cristiano Ronaldo*, Triángulo de Rol) · **V7** Choque de Estilos Tácticos (`4×4` + Buscador por Club Específico) · **V8** Desarrollo Juvenil y Curvas de Edad `17–38` (*default Lamine Yamal*, Impulso Juvenil) · **V9** Compatibilidad de Fichajes (*Encaje por Liga* + *Encaje por Club `5/10/15/Histórico`* + *Efecto Rebote* + *ADN 4D*) |
| **III. En Vivo `2026/27` y Predicciones** | **V10–V12** | **V10** Agenda Real 7 Días (solo ligas con partidos reales, `#1–#6`, Modo Torneo Corto, escudos Bzzoiro) + Simulador Libre unificado (`4×4`) · **V11** Tracker de Estrellas `2026/27` (con leyenda obligatoria y 0 ruido decimal) · **V12** Radar de Promesas Sub-23 recalibrado (`FW/MF/DF/GK`, *default Lamine Yamal*) |
| **IV. Simulación y Auditoría Técnica** | **V13–V14** | **V13** Simulador Monte Carlo 10k + Metas Históricas de Liga (`1993–2026`) + Elo Cíclico · **V14** Auditoría Técnica unificada: Modelos ML + SHAP, Concordancia Mercado, Kelly `0.25x`, **Panel `Closed-Loop`** (`predictions_ledger.parquet`) y Visor de Docs |

---

## Resultados Verificados *Out-of-Time* y Validación Empírica

### 1. Predicción de Partidos (`Train <= 2022` · `Val 2023` · `Blind Test 2024–2026`)

| Modelo / Benchmark | Ámbito Test | Log-Loss ↓ | Brier Score ↓ | Accuracy ↑ | ECE ↓ | Tamaño |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| Uniforme (`1/3`) | Global (`31,034`) | 1.0986 | 0.6667 | 43.9% | 0.1059 | — |
| Poisson Dixon-Coles ($\rho = -0.0886$) | Global (`31,034`) | 1.0231 | 0.6134 | 48.9% | **0.0046** | `0.0017 MB` |
| **LightGBM Global Híbrido (`74` feat)** | **Global (`31,034`)** | **1.0138** | **0.6067** | **49.8%** | **0.0115** | `0.6166 MB` |
| *Cierre Mercado (Referencia)* | *Global (`31,034`)* | *1.0011* | *0.5985* | *50.6%* | *0.0103* | — |
| **LightGBM Global Híbrido** | **Top-5 EU (`3,504`)** | **0.9741** | **0.5786** | **53.5%** | **0.0158** | *(mismo)* |
| PyTorch HybridNet (`<UNK>`, $T=1.050$) | Top-5 EU (`3,504`) | 0.9904 | 0.5903 | 52.9% | 0.0308 | `0.1681 MB` |

### 2. Balance Posicional, Clutch `>=75'`, Dependencia de Estrella y Sub-23 Recalibrado (`v7.0.0`)
- **Tiers Estrictamente Posicionales (`GK/DF/MF/FW`):** Cada posición aporta `~1%` a `Galáctico` y `~4%` a `Estrella` en cada temporada (ej. Ter Stegen `2017/18 = Estrella`, `2022/23 = Galáctico`).
- **Clutch `>=75'` y Finales Exactas:** Jude Bellingham `2023/24` (`6G+5A=11` desde el min. `75'`, `+13.0` pts est.), Gareth Bale (`3G+1A` en finales exactas UCL).
- **Sub-23 Recalibrado por Posición (`sub23_prospects_360.parquet`):** Balanceado en `FW`, `MF`, `DF` y `GK` en la cohorte viva `2024–2025`, liderado por **#1 Lamine Yamal** (`Potencial 100.0`, `Prob. Élite 99.5%`).
- **Dependencia de Estrella vs. Colectivo (`club_star_dependency_360.parquet`):** Contraste cuantitativo real (`Barcelona 2011/12` y `PSG 2021/22` vs. `Real Madrid 2016/17` y `PSG 2024/25–2025/26`).

---

## Estructura del Repositorio (`34.16 MB` en `data/processed/ + models/`, máx `5.10 MB/archivo`)

```text
football-360-ml/
├── .env.example                     # Plantilla limpia de variables de entorno (sin secretos)
├── .streamlit/config.toml           # Tema base Executive Stadium (Dark)
├── config/
│   └── opta_league_ratings.json     # Catálogo oficial Opta Power Ranking (38 ligas)
├── app/
│   ├── __init__.py                  # Paquete explícito Cloud-safe
│   ├── assets/                      # i18n_es/en.json (lenguaje humano v7.0), live_sync_status.json, tactical_matchup_summary.json
│   ├── ui_theme.py                  # Dual Dark/Light + Fullscreen Light fix + formateo decimal estricto + outliers por volumen
│   ├── views_v4_explore.py          # Vistas 2, 3, 4, 5, 6, 8 (18/18/18 AST)
│   ├── views_v5_addons.py           # Pushdown PyArrow: Universal, Rivales/Torneos, Sinergia, Club Fit, Cíclico (6/6/6 AST)
│   ├── views_v6_live.py             # Vistas dedicadas 7 (4×4 + por Club), 10 (Agenda + Simulador) y 11 (Estrellas 26/27) (5/5/5 AST)
│   └── streamlit_app.py             # Shell 14 vistas ES/EN + Vistas 1, 9, 12, 13, 14 (15/15/15 AST)
├── data/processed/                  # 39 Parquets zstd-9 (32.36 MB total; máx 5.10 MB < 50 MB)
├── models/                          # 6 artefactos entrenados (1.79 MB total)
├── src/
│   ├── ingestion/                   # paths.py, sync_daily_live.py (Closed-Loop), backfill_2627_xg.py, Entity Resolution
│   ├── features/                    # Motor Elo secuencial, Features 360 shift(1) y EDA formal
│   ├── models/                      # Poisson Dixon-Coles, LightGBM+SHAP, PyTorch, Sub-23 recalibrado, predict_upcoming_ranked.py
│   ├── simulation/                  # Monte Carlo 10k, Kelly y Diagnóstico Forense
│   └── analytics/                   # build_competitions_and_clutch_360.py, build_star_dependency_and_synergy.py, build_club_fit_and_matchups.py
├── docs/                            # DOCUMENTACION_TECNICA_COMPLETA.md, MODEL_CARDS.md, ARCHITECTURE.md, METODOLOGIA
├── tests/                           # Suite automatizada pytest + AppTest v7.0 (14 vistas × 4 modos, Fullscreen, Decimales, Defaults)
└── requirements.txt
```

---

## Ejecución Local, Sync Closed-Loop y Despliegue en Streamlit Community Cloud

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. (Opcional) Configurar .env desde .env.example para sincronización incremental y liquidación Closed-Loop
python src/ingestion/sync_daily_live.py
python src/models/predict_upcoming_ranked.py
python src/analytics/build_active_stars_tracker.py

# 3. Ejecutar suite completa de pruebas (Fases 1 a 30 -> 100% PASSED)
python -m pytest -v

# 4. Iniciar la aplicación web local (14 vistas bilingües ES/EN Dual Light/Dark)
streamlit run app/streamlit_app.py
```

### Despliegue Directo en Streamlit Community Cloud
1. Conecta el repositorio público **`juanchocce/football-360-ml`** en [share.streamlit.io](https://share.streamlit.io).
2. Selecciona rama **`main`** y **`Main file path: app/streamlit_app.py`**.
3. **Cero secretos obligatorios (y cero llamadas a APIs al abrir):** la plataforma arranca 100% sobre Parquets locales ligeros (**`11.78 MB`** runtime eager `< 25 MB`, archivo individual máximo **`5.10 MB < 50 MB`**, `ASSET_CACHE_VERSION = "v7.0.0"`).

---

**Autor:** Juan Miguel Chocce Puma — *Systems Engineer & BI/DS Analyst*
