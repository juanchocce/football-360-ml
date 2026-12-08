# Documentación Técnica Completa — `football-360-ml`

> **Autor:** Juan Miguel Chocce Puma — Systems Engineer & BI/DS Analyst  
> **Stack:** Python 3.12 · Pandas / PyArrow · LightGBM · PyTorch · SHAP · SciPy · Plotly · Streamlit  
> **Estado:** Producción verificada (`22/22` tests en fases 1–5, presupuesto combinado `94.61 MB < 100 MB`).

---

## 1. Visión del Producto y Principios de Ingeniería

`football-360-ml` es una plataforma predictiva, táctica y de simulación Monte Carlo construida sobre **301,794 partidos históricos** (`1993–2026`, `38` ligas globales) enriquecidos con `xG` / métricas tácticas de las 5 grandes ligas europeas (`2017–2025`) y calibración externa frente a `Clubelo`.

Cinco invariantes rigen todo el repositorio:
1. **Inmutabilidad de `base_informativa/`:** Los `314` archivos fuente permanecen estrictamente de solo lectura; las copias desempaquetadas (`1,441` archivos, `79` `.zip`) viven en `data/raw/` (ignorado por Git).
2. **Cero Data Leakage Temporal (`.shift(1)` verificado por perturbación):** Toda estadística post-partido (`goles`, `tiros`, `córneres`, `tarjetas`, `xG`, `PPDA`, `cuotas de cierre`, `sharp_move`) queda bloqueada de las matrices `X` y se agrega cronológicamente por `team_id` aplicando `.shift(1)`. Una prueba automatizada perturba goles, tiros, `xG` y minutos del último partido y verifica `assert_frame_equal` sobre las features pre-partido.
3. **Validación Estricta Out-of-Time:** `Train (<= 2022)` · `Validation & Calibration (2023)` · `Blind Test (2024–2026, n = 31,034)`. Jamás se emplea `KFold` aleatorio.
4. **Portabilidad Cloud y Presupuesto `< 100 MB`:** Cero rutas absolutas de SO (`Path(__file__).resolve().parents[N]`), compresión Parquet `zstd` nivel 9 y peso combinado `data/processed/ (92.96 MB) + models/ (1.65 MB)` = **`94.61 MB`**. La app Streamlit carga únicamente `2.50 MB` en tablas ligeras de servicio.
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

---

## 3. Ejecución Local y Pruebas

```bash
# Instalar dependencias
pip install -r requirements.txt

# Ejecutar suite completa de verificación (Fases 1 a 5)
python -m pytest -v

# Iniciar aplicación web interactiva Streamlit
streamlit run app/streamlit_app.py
```
