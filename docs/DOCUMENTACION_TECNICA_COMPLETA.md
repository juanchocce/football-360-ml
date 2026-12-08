# Documentación Técnica Completa — `football-360-ml`

> **Autor:** Juan Miguel Chocce Puma — Systems Engineer & BI/DS Analyst  
> **Stack:** Python 3.12 · Pandas / PyArrow · LightGBM · PyTorch · SHAP · SciPy · Plotly · Streamlit  
> **Estado:** Producción v2.0 verificada (`33/33` tests en fases 1–7, presupuesto rastreado `data/processed/ + models/` = `53.39 MB < 65 MB`, runtime UI `6.24 MB`).

---

## 1. Visión del Producto y Principios de Ingeniería

`football-360-ml` es una plataforma predictiva, táctica y de simulación Monte Carlo construida sobre **301,794 partidos históricos** (`1993–2026`, `38` ligas globales) enriquecidos con `xG` / métricas tácticas de las 5 grandes ligas europeas (`2017–2025`) y calibración externa frente a `Clubelo`.

Cinco invariantes rigen todo el repositorio:
1. **Inmutabilidad de `base_informativa/`:** Los `314` archivos fuente permanecen estrictamente de solo lectura; las copias desempaquetadas (`1,441` archivos, `79` `.zip`) viven en `data/raw/` (ignorado por Git).
2. **Cero Data Leakage Temporal (`.shift(1)` verificado por perturbación):** Toda estadística post-partido (`goles`, `tiros`, `córneres`, `tarjetas`, `xG`, `PPDA`, `cuotas de cierre`, `sharp_move`) queda bloqueada de las matrices `X` y se agrega cronológicamente por `team_id` aplicando `.shift(1)`. Una prueba automatizada perturba goles, tiros, `xG` y minutos del último partido y verifica `assert_frame_equal` sobre las features pre-partido.
3. **Validación Estricta Out-of-Time:** `Train (<= 2022)` · `Validation & Calibration (2023)` · `Blind Test (2024–2026, n = 31,034)`. Jamás se emplea `KFold` aleatorio.
4. **Portabilidad Cloud y Presupuesto `< 65 MB`:** Cero rutas absolutas de SO (`Path(__file__).resolve().parents[N]`), compresión Parquet `zstd` nivel 9 y desacoplamiento de matrices de entrenamiento (`features_global_360.parquet` `38.70 MB` y `features_top5_xg_360.parquet` `6.26 MB` en `data/interim/`, ignorado por Git), dejando el peso combinado rastreado `data/processed/ (51.74 MB) + models/ (1.65 MB)` = **`53.39 MB`**. La app Streamlit carga únicamente `6.24 MB` en tablas ligeras de servicio.
5. **Honestidad Cuantitativa:** Se reportan sin sesgo tanto las victorias técnicas (calibración `ECE 0.0083`, `MAE 5.35 pts` en Monte Carlo, `CLV +1.27%`) como el techo real de los mercados eficientes (ROI negativo tras el *vig* de Pinnacle).

---

## 2. Resumen de Fases y Resultados Verificados

### Fase 0 — Auditoría de Fuentes y Higiene Git
- **Football-Data (`711` CSVs europeos + `16` hojas `.xlsx`):** `301,799` filas brutas (`19,910` filas totalmente vacías limpiadas, `5` partidos incompletos sin goles descartados -> `301,794` partidos canónicos). Se corrigió deriva histórica `HT/AT -> HomeTeam/AwayTeam` en 5 temporadas de Grecia (`G1`, `1,046` partidos recuperados).
- **xGTables (`45` carpetas liga-temporada, `675` CSVs):** `16,111` partidos Top-5 (`2017/18–2025/26`), `405,363` tiros, `478,431` apariciones (`appearances.csv`, sin mezclar `player-match-histories.csv`).
- **Clubelo (`ranking.txt`):** `1,757` clubes parseados (incluyendo `1,001` filas empatadas sin número de rango).

### Fase 1 — Entity Resolution, Devigging y Motor Elo Anti-Leakage
- **Catálogo Maestro (`dim_teams.parquet`):** `2,362` clubes canónicos; tasa de cruce **100.00%** (`16,111 / 16,111`) entre `Football-Data` y `xgtables` en las 5 ligas Top.
- **Devigging de Mercado:** Probabilidades limpias (`suma == 1.0`) para apertura Pinnacle (`33.76%`), cierre Pinnacle/Avg (`57.43%`) y Over/Under 2.5 (`18.62%`).
- **Elo Secuencial (`1993–2026`):** Modelo Davidson 3-way (`H_adv = 65`, $\nu = 0.72$, `carryover = 0.85`). Validación externa vs. `Clubelo`: Top-5 EU `r = 0.9020`, `rho = 0.9183` (`n = 95`); global activos `r = 0.7420`, `rho = 0.7034` (`n = 546`).

### Fase 2 — Features Causales 360 y Pruebas de Hipótesis (EDA)
- **Panel largo `603,588` filas:** EWMA `5/10` general y condicional por localía (`shift(1)`), `rest_days`, congestión `14d`, `season_progress`, `luck_index_5 = gf_ewm5 - xg_ewm5`, `squad_minutes_hhi_5`, `top2_players_xg_share_5` y `starters_retention_prev` (`position != "Sub"`, `1.37%` nulos).
- **5 Hipótesis Formales (`scipy.stats`, no paramétricas):**
  - *H1 Fatiga (`rest_days_diff >= 3`):* sin efecto aislado significativo (`44.33%` vs `45.06%`, MW $p = 0.4035$).
  - *H2 Regresión xG (`n = 32,061`):* fuertemente confirmada ($\rho = 0.2936, p \approx 0$); clubes con mala suerte saltan de `0.96` a `1.39` GF/partido; clubes con suerte caen de `2.19` a `1.52`.
  - *H3 Sesgo Público vs. Sharp (`n = 100,585`):* `sharp_move_H >= +0.03` acierta `49.72%` (`+9.54%` ROI apertura) vs `39.60%` en `<= -0.03` ($\chi^2 = 307.74, p = 6.77 \times 10^{-69}$).
  - *H4 COVID-19 (`2020-05` a `2021-05`):* ventaja local cayó `-3.36 pp` global (`-5.49 pp` en Top-5, $p = 3.64 \times 10^{-6}$).
  - *H5 Fin de temporada (`season_progress >= 0.85`):* caen empates (`25.06%` vs `26.91%`) y suben goles (`2.75` vs `2.62`, Over 2.5 `51.85%` vs `48.63%`, $p = 7.98 \times 10^{-47}$).

### Fase 3 — Modelado Progresivo Out-of-Time (`2024–2026`)
| Modelo | Ámbito Test | Log-Loss ↓ | Brier ↓ | Accuracy ↑ | ECE ↓ | Tamaño |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| Uniforme (`1/3`) | Global (`31,034`) | 1.09861 | 0.66667 | 43.92% | 0.10586 | — |
| Poisson Dixon-Coles ($\rho=-0.0886$) | Global (`31,034`) | 1.02309 | 0.61338 | 48.93% | 0.00456 | `0.0017 MB` |
| LightGBM Global Stats-Only | Global (`31,034`) | 1.02259 | 0.61199 | 49.00% | 0.01214 | `0.6037 MB` |
| **LightGBM Global Híbrido** | Global (`31,034`) | **1.01377** | **0.60665** | **49.84%** | **0.01145** | `0.6166 MB` |
| **LightGBM Global Híbrido** | **Top-5 (`3,504`)** | **0.97412** | **0.57863** | **53.45%** | **0.01584** | *(mismo)* |
| LightGBM Top-5 xG (`108` feat) | Top-5 (`3,504`) | 0.98898 | 0.58548 | 53.17% | 0.01346 | `0.2592 MB` |
| PyTorch HybridNet (`<UNK>`, $T=1.050$) | Top-5 (`3,504`) | 0.99038 | 0.59027 | 52.94% | 0.03082 | `0.1681 MB` |
| *Pinnacle Cierre (Techo)* | *Top-5 (`2,654`)* | *0.96189* | *0.57171* | *54.41%* | *0.02299* | — |

### Fase 4 — Simulación Monte Carlo, CLV/Kelly y Auditoría Forense
- **Monte Carlo (`14` ligas-temporada × `10,000` sims):** `MAE = 5.346` puntos global (`5.386` Top-5 EU), `9/14` favoritos #1 fueron campeones reales.
- **CLV (`n = 10,601`):** `lgbm_global_hybrid` vence cierre `58.14–59.60%` (`+1.11% a +1.27%` CLV); `lgbm_top5_xg` `59.87–61.05%` (`+1.21% a +1.26%` CLV, `-0.44%` ROI en umbral `+6%`).
- **Gestión de Capital:** `Full Kelly (1.0x)` sufre ruina (`MaxDD 99.99%`); `Fractional Kelly (0.25x, cap 2%) + Public Bias > 0` reduce el `MaxDD` en `-23 pp` (`76.97%`, `CLV +1.378%`).
- **Cold-Start (`<UNK>`):** Cero degradación en `488` partidos con recién ascendidos (`NN LL 0.9829` vs `0.9916` en clubes establecidos).

### Fase 6 — Motor Analítico 360 (Jugadores, Fichajes, Shot DNA, Clubes y Ligas)
- **Desacoplamiento y Optimización de Presupuesto:** Relocalización de `features_*_360.parquet` (`44.96 MB`) a `data/interim/` y generación de `7` tablas analíticas compactas (`3.74 MB` totales en `float32` + `zstd` nivel 9), reduciendo `data/processed/ + models/` a **`53.39 MB < 65 MB`**.
- **Fórmula Bayesiana del *Football 360 Player Score* (`25,261` temporadas-club Top-5 EU `2017–2025`):**
  - Peso de exigencia de liga calibrado por fuerza Elo media (`E0 = 2.0000`, `I1 = 1.8884`, `SP1 = 1.8668`, `F1 = 1.8609`, `D1 = 1.8500`).
  - Puntaje base por 90 minutos: `raw_score_90 = (4.0*npg_90 + 2.5*assists_90 + 2.0*(npxg_90 + xa_90) + 0.8*max(0, xg_chain_90 - npxg_90 - xa_90) - 0.5*cards_90) * (league_weight / 2.0)`.
  - Suavizado bayesiano hacia la media liga-temporada con `prior_minutes = 600`: `weighted_score = (minutes * raw_score_90 + 600 * league_mean) / (minutes + 600)`.
- **Doble Segmentación de "Prime" (`minutes >= 450`):**
  - **Prime Personal:** Z-score intra-carrera respecto al historial propio del futbolista (`Z >= 1.0` -> `Prime Personal`, `0.25 <= Z < 1.0` -> `Nivel Alto`, `-0.5 <= Z < 0.25` -> `Regular`, `Z < -0.5` -> `Temporada Baja`).
  - **Tier Global:** Percentil estacional frente a toda la cohorte Top-5 EU (`>= P99` -> `Galáctico` [`182`], `P95–P99` -> `Estrella` [`715`], `P80–P95` -> `Titular Top` [`2,682`]).
- **Perfiles Radar 6D, Fichajes y ADN Espacial (`405,363` tiros):** `player_career_360.parquet` (`7,826` jugadores con percentiles `0–100`), `player_transfers_impact.parquet` (`3,120` traspasos consecutivos con deltas y cambio de liga) y `player_shot_dna.parquet` (`6,260` jugadores + `153` clubes por zona de remate y eficacia clínica).
- **Dinastías de Clubes y Umbrales Históricos (`1993–2026`):** `club_seasons_360.parquet` (`16,984` campañas), `club_career_360.parquet` (`1,323` clubes; máximo `peak_elo` = Liverpool `1979.06` en `2020-02-29`) y `league_thresholds_360.parquet` (`907` campañas completas con puntos/victorias/derrotas del campeón, cortes Top-4/Top-6/Descenso e índice de competitividad $\sigma$).

### Fase 7 — Aplicación Streamlit Dual de 9 Vistas y Gate `AppTest`
- **Sistema Dual Theme (`app/ui_theme.py` + `.streamlit/config.toml`):** Alternancia en vivo entre **Executive Stadium (Dark)** y **Editorial Pitch (Light)** con sobrescritura completa BaseWeb y helper obligatorio `apply_stadium_plotly_layout(fig, theme, height=...)` (incluyendo ejes radiales/angulares en gráficos `Scatterpolar`).
- **Contrato de Caché `ASSET_CACHE_VERSION = "v2.0.0"`:** Carga exclusiva de `6.24 MB` de tablas ligeras de servicio (`2.50 MB` predictivo/simulación + `3.74 MB` analítico 360) + `app/assets/*.json` (`0.08 MB`), distribuidos en `9` vistas pedagógicas: (1) Guía Ejecutiva, (2) Simulador de Partido en Vivo, (3) Laboratorio de Modelos y SHAP, (4) Monte Carlo 10k, (5) Mercado CLV y Kelly, (6) Auditoría Forense y Docs, (7) Scouting Jugadores 1v1 y Prime, (8) Dinastías de Clubes 1993–2026 y (9) Exigencia de Ligas y Termómetro de Fichajes.
- **Gate Automatizado (`tests/test_phase5_streamlit_app.py` + `tests/test_phase7_ui_360.py`):** **`33/33` tests en verde** recorriendo las `9` vistas en Modo Oscuro y Modo Claro, pulsando duelos/clásicos rápidos y validando paridad AST `15/15` entre `st.plotly_chart()` y `apply_stadium_plotly_layout()`.

---

## 3. Ejecución Local y Pruebas

```bash
# Instalar dependencias
pip install -r requirements.txt

# Ejecutar suite completa de verificación (Fases 1 a 7 -> 33/33 PASSED)
python -m pytest -v

# Iniciar aplicación web interactiva Streamlit
streamlit run app/streamlit_app.py
```
