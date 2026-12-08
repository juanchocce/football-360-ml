"""football-360-ml — Interactive Predictive & Tactical Analytics Platform (Streamlit).

Architecture Constraints Enforced:
- Loads ONLY the 5 lightweight serving Parquets (2.50 MB total), poisson_global.joblib
  (0.0017 MB), data/interim/*.json, and docs/*.md. Zero heavy ETL tables loaded at runtime.
- Versioned cache contract (ASSET_CACHE_VERSION = "v1.0.0") on all cached loaders.
- Cloud-portable paths via Path(__file__).resolve().parents[1].
- Executive Stadium (Dark) / Editorial Pitch (Light) dual theme with full BaseWeb contrast
  overrides and mandatory apply_stadium_plotly_layout(fig, theme, height=...) on all charts.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import poisson

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_theme import (
    apply_stadium_plotly_layout,
    get_theme,
    inject_blueprint_css,
    render_callout_box,
    render_centered_table,
    render_chart_header,
    render_dual_explainer,
    render_footer_author,
    render_hero_banner,
    render_kpi_card,
    render_table_legend,
)

ASSET_CACHE_VERSION = "v1.0.0"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"

NAV_SECTIONS = [
    "1. Guía Ejecutiva y Arquitectura",
    "2. Simulador de Partido en Vivo",
    "3. Laboratorio de Modelos y SHAP",
    "4. Simulador Monte Carlo (10k)",
    "5. Mercado (CLV) y Riesgo Kelly",
    "6. Auditoría Forense y Docs",
]

LEAGUE_LABELS: dict[str, str] = {
    "E0": "Premier League (ING)",
    "SP1": "La Liga (ESP)",
    "D1": "Bundesliga (ALE)",
    "I1": "Serie A (ITA)",
    "F1": "Ligue 1 (FRA)",
    "ARG": "Liga Profesional (ARG)",
    "BRA": "Brasileirão Serie A (BRA)",
    "N1": "Eredivisie (NED)",
    "P1": "Primeira Liga (POR)",
    "B1": "Pro League (BEL)",
    "T1": "Süper Lig (TUR)",
    "G1": "Super League (GRE)",
    "SC0": "Premiership (SCO)",
    "MEX": "Liga MX (MEX)",
    "USA": "MLS (USA)",
}


# ---------------------------------------------------------------------------
# Versioned Cached Loaders (ONLY 2.50 MB lightweight serving artifacts)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_serving_tables(cache_version: str) -> dict[str, pd.DataFrame]:
    _ = cache_version
    return {
        "preds": pd.read_parquet(PROCESSED_DIR / "test_predictions_2024_2026.parquet"),
        "mc": pd.read_parquet(PROCESSED_DIR / "mc_season_simulations.parquet"),
        "backtest": pd.read_parquet(PROCESSED_DIR / "prescriptive_backtest.parquet"),
        "diag": pd.read_parquet(PROCESSED_DIR / "error_diagnostics.parquet"),
        "elo": pd.read_parquet(PROCESSED_DIR / "team_elo_current.parquet"),
    }


@st.cache_data(show_spinner=False)
def load_json_summaries(cache_version: str) -> dict[str, Any]:
    _ = cache_version
    out: dict[str, Any] = {}
    for key, fname in [
        ("p3", "phase3_metrics.json"),
        ("p4", "phase4_metrics.json"),
        ("shap", "shap_summary.json"),
        ("eda", "eda_hypotheses.json"),
    ]:
        fpath = INTERIM_DIR / fname
        out[key] = json.loads(fpath.read_text(encoding="utf-8")) if fpath.exists() else {}
    return out


@st.cache_resource(show_spinner=False)
def load_poisson_model(cache_version: str) -> dict[str, Any]:
    _ = cache_version
    return joblib.load(MODELS_DIR / "poisson_global.joblib")


@st.cache_data(show_spinner=False)
def build_active_club_profiles(cache_version: str) -> pd.DataFrame:
    """Derive recent 5-match form & Elo per active club solely from lightweight serving tables."""
    tables = load_serving_tables(cache_version)
    preds = tables["preds"]
    elo = tables["elo"]

    h_names = preds[["home_team_id", "home_team_name"]].rename(
        columns={"home_team_id": "team_id", "home_team_name": "team_name"}
    )
    a_names = preds[["away_team_id", "away_team_name"]].rename(
        columns={"away_team_id": "team_id", "away_team_name": "team_name"}
    )
    names_df = pd.concat([h_names, a_names], ignore_index=True).drop_duplicates("team_id")

    h_log = pd.DataFrame({
        "team_id": preds["home_team_id"],
        "match_date": preds["match_date"],
        "is_home": 1,
        "gf": preds["home_goals"].astype(float),
        "ga": preds["away_goals"].astype(float),
        "pts": np.where(preds["ftr"] == "H", 3.0, np.where(preds["ftr"] == "D", 1.0, 0.0)),
    })
    a_log = pd.DataFrame({
        "team_id": preds["away_team_id"],
        "match_date": preds["match_date"],
        "is_home": 0,
        "gf": preds["away_goals"].astype(float),
        "ga": preds["home_goals"].astype(float),
        "pts": np.where(preds["ftr"] == "A", 3.0, np.where(preds["ftr"] == "D", 1.0, 0.0)),
    })
    logs = pd.concat([h_log, a_log], ignore_index=True).sort_values(["team_id", "match_date"])

    recent_all = (
        logs.groupby("team_id", sort=False)
        .tail(5)
        .groupby("team_id", as_index=False)
        .agg(gf_ewm5=("gf", "mean"), ga_ewm5=("ga", "mean"), season_ppg=("pts", "mean"))
    )
    recent_h = (
        logs[logs["is_home"] == 1]
        .groupby("team_id", sort=False)
        .tail(5)
        .groupby("team_id", as_index=False)
        .agg(home_ppg_5=("pts", "mean"))
    )
    recent_a = (
        logs[logs["is_home"] == 0]
        .groupby("team_id", sort=False)
        .tail(5)
        .groupby("team_id", as_index=False)
        .agg(away_ppg_5=("pts", "mean"))
    )

    active = (
        elo[elo["last_season_start_year"] >= 2024]
        .merge(names_df, on="team_id", how="inner")
        .merge(recent_all, on="team_id", how="left")
        .merge(recent_h, on="team_id", how="left")
        .merge(recent_a, on="team_id", how="left")
    )
    active["label"] = active["team_name"].astype(str) + " (" + active["last_league_code"].astype(str) + ")"
    return active.sort_values("label").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def read_markdown_doc(filename: str, cache_version: str) -> str:
    _ = cache_version
    p = DOCS_DIR / filename
    return p.read_text(encoding="utf-8") if p.exists() else f"*Documento `{filename}` no encontrado.*"


def scoreline_grid_dixon_coles(lam_h: float, lam_a: float, rho: float, max_goals: int = 6) -> np.ndarray:
    """Compute normalized 7x7 Dixon-Coles exact scoreline probability matrix."""
    g = np.arange(max_goals + 1)
    pmf_h = poisson.pmf(g, max(0.05, min(6.0, lam_h)))
    pmf_a = poisson.pmf(g, max(0.05, min(6.0, lam_a)))
    mat = np.outer(pmf_h, pmf_a)
    mat[0, 0] *= max(0.05, 1.0 - lam_h * lam_a * rho)
    mat[1, 0] *= max(0.05, 1.0 + lam_a * rho)
    mat[0, 1] *= max(0.05, 1.0 + lam_h * rho)
    mat[1, 1] *= max(0.05, 1.0 - rho)
    mat = np.clip(mat, 0.0, None)
    return mat / mat.sum()


# ---------------------------------------------------------------------------
# View 1: Guía Ejecutiva y Arquitectura (Nivel 12 Años)
# ---------------------------------------------------------------------------
def render_view_guide(summaries: dict[str, Any], theme: dict[str, str]) -> None:
    _ = summaries
    render_hero_banner(
        title="football-360-ml — Plataforma Predictiva y Analítica Táctica de Fútbol",
        subtitle=(
            "Motor probabilístico auditado sobre 301,794 partidos históricos (1993–2026, 38 ligas), "
            "combinando Elo Dinámico sin fuga temporal, Expected Goals (xG), LightGBM calibrado, "
            "PyTorch con Entity Embeddings y simulación Monte Carlo de 10,000 temporadas."
        ),
        badges=[
            "301,794 Partidos · 38 Ligas",
            "Anti-Leakage shift(1) Verificado",
            "Out-of-Time Test 2024–2026",
            "Gate Automatizado AppTest",
        ],
        theme=theme,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Mejor Log-Loss Top-5", "0.9741", "vs. 0.9619 Cierre Pinnacle", "primary", "Menor es mejor (Uniforme = 1.0986)", theme)
    with c2:
        render_kpi_card("Error Monte Carlo", "5.35 pts", "9/14 campeones acertados", "home", "MAE de puntos proyectados vs. reales en 2024–2025", theme)
    with c3:
        render_kpi_card("Señal de Mercado (CLV)", "+1.27%", "59.4% vence línea cierre", "model", "Closing Line Value medio en señales >= 4% sobre apertura", theme)
    with c4:
        render_kpi_card("Presupuesto Cloud", "94.61 MB", "5 modelos = 1.65 MB", "away", "Peso combinado data/processed/ + models/ < 100 MB", theme)

    col_chart, col_story = st.columns([1.85, 1.0])
    with col_chart:
        render_chart_header(
            conclusion_title="De 301,794 partidos crudos a decisiones calibradas sin mirar el futuro",
            subtitle="Flujo arquitectónico de 5 etapas con compuerta estricta Anti-Leakage y presupuesto ligero de servicio (2.50 MB).",
            kicker="ARQUITECTURA DE INGENIERÍA",
            theme=theme,
        )
        stages_x = [1, 2, 3, 4, 5]
        stages_y = [1, 1, 1, 1, 1]
        labels = [
            "1. Ingesta & ER<br><b>301,794 partidos</b><br>100% cruce Top-5",
            "2. Features shift(1)<br><b>Elo + EWMA + xG</b><br>0 fugas futuras",
            "3. Modelos ML/DL<br><b>Poisson + LGBM + NN</b><br>1.65 MB total",
            "4. Simulación & CLV<br><b>10,000 temporadas</b><br>MAE 5.35 pts",
            "5. Producto UI<br><b>2.50 MB servicio</b><br>Explicador Dual",
        ]
        node_colors = [theme["benchmark"], theme["away"], theme["model"], theme["home"], theme["primary"]]
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=stages_x,
                y=stages_y,
                mode="lines",
                line={"color": theme["border"], "width": 4},
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=stages_x,
                y=stages_y,
                mode="markers+text",
                marker={"size": 46, "color": node_colors, "line": {"color": theme["bg_main"], "width": 3}},
                text=["F1", "F2", "F3", "F4", "F5"],
                textfont={"color": theme["bg_main"], "size": 14, "family": "Inter, sans-serif"},
                hovertext=[lbl.replace("<br>", " · ").replace("<b>", "").replace("</b>", "") for lbl in labels],
                hoverinfo="text",
                showlegend=False,
            )
        )
        for sx, lbl in zip(stages_x, labels):
            fig.add_annotation(
                x=sx, y=0.68, text=lbl, showarrow=False,
                font={"size": 11, "color": theme["text_primary"]}, align="center",
            )
        fig.update_xaxes(visible=False, range=[0.4, 5.6])
        fig.update_yaxes(visible=False, range=[0.35, 1.35])
        apply_stadium_plotly_layout(fig, theme, height=290, show_legend=False)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

    with col_story:
        render_dual_explainer(
            simple_md=(
                "**Imagina que predices el clima del próximo domingo usando solo el clima hasta el sábado.** "
                "Eso es exactamente lo que hace `football-360-ml`: ordena más de 300 mil partidos desde 1993 hasta 2026 "
                "y, antes de cada encuentro, calcula la fuerza real de cada club (Elo), su racha reciente y la calidad "
                "de sus disparos (`xG`). Nunca hace trampa mirando goles ni cuotas de cierre del futuro."
            ),
            tech_md=(
                "Pipeline determinista separado en capas: **Entity Resolution** (NFKD + alias + triangulación por fecha, "
                "`100.0%` en `16,111` cruces Top-5), panel largo de `603,588` filas con `.shift(1)` verificado por prueba "
                "de perturbación (`assert_frame_equal`), validación *Out-of-Time* (`Train <= 2022`, `Val == 2023`, "
                "`Test >= 2024`) y artefactos de inferencia servidos en `2.50 MB` (`zstd` nivel 9)."
            ),
            latex_formula=r"p_i = \frac{1 / O_i}{\sum_{j \in \{H,D,A\}} (1 / O_j)}, \qquad \text{LogLoss} = -\frac{1}{N}\sum_{n=1}^{N} \log \hat{p}_{n, y_n}",
            code_snippet=(
                "# Regla de oro anti-leakage (Fase 2)\n"
                "panel = panel.sort_values(['team_id', 'match_date', 'match_id'])\n"
                "ewm5 = panel.groupby('team_id')['gf'].shift(1).ewm(span=5).mean()"
            ),
        )

    st.markdown("### Glosario Interactivo en Contexto")
    glossary = {
        "Elo Dinámico Secuencial": "Puntuación de fuerza estilo ajedrez que sube cuando un club vence a rivales fuertes y baja al tropezar, actualizada partido a partido desde 1993 con ventaja local (+65 pts) y correlación r=0.902 contra Clubelo.",
        "Expected Goals (xG)": "Probabilidad acumulada de que los disparos de un equipo terminen en gol según posición, ángulo y tipo de jugada. Sirve para detectar si un club tuvo 'suerte' o 'mala suerte' reciente.",
        "Log-Loss (Entropía Cruzada)": "Penaliza severamente estar demasiado seguro y equivocarse (ej. dar 93% al Bayern y que pierda contra Augsburg cuesta 9.28 de Log-Loss). Menor valor = probabilidades mejor calibradas.",
        "Dixon-Coles (Matriz 0..6 x 0..6)": "Extensión de Poisson que corrige la correlación en marcadores bajos (0-0, 1-0, 0-1, 1-1) usando un parámetro rho=-0.0886 calibrado en 2023.",
        "SHAP (Explicabilidad)": "Descompone cada predicción individual mostrando cuánto sumó o restó cada variable (Elo, apertura, xG, descanso) a la probabilidad final.",
        "CLV (Closing Line Value)": "Mide si la probabilidad que elegiste en la apertura fue mejor que el precio final de cierre en Pinnacle. Un CLV positivo demuestra señal informativa real.",
        "Kelly Fraccional (0.25x)": "Fórmula de gestión de capital que reduce el tamaño de apuesta a una cuarta parte del óptimo teórico con tope de 2% para evitar la ruina por rachas de varianza.",
    }
    term = st.selectbox("Selecciona un concepto para leer su explicación práctica:", list(glossary.keys()), key="guide_glossary")
    render_callout_box(term, glossary[term], tone="primary", theme=theme)

    st.markdown("### Matriz de Madurez: ¿Cuándo SÍ y cuándo NO usar este sistema?")
    matrix_df = pd.DataFrame([
        {
            "Escenario de Uso": "Simulación de tablas de liga y riesgo de descenso",
            "Recomendación": "SÍ — Alta confiabilidad",
            "Justificación Basada en Evidencia": "MAE de 5.35 puntos en 14 temporadas Out-of-Time y 9/14 campeones acertados como favorito #1.",
        },
        {
            "Escenario de Uso": "Evaluación táctica pre-partido y detección de regresión xG",
            "Recomendación": "SÍ — Alta confiabilidad",
            "Justificación Basada en Evidencia": "Regresión a la media validada en 32,061 registros Top-5 (Spearman rho=0.294, p<1e-10) + drivers SHAP.",
        },
        {
            "Escenario de Uso": "Auditoría de calibración y discrepancias vs. cuotas de apertura",
            "Recomendación": "SÍ — Con cautela analítica",
            "Justificación Basada en Evidencia": "LightGBM Híbrido logra ECE=0.0083 y vence la línea de cierre en 59.4% de señales (CLV +1.27%).",
        },
        {
            "Escenario de Uso": "Bot automático de apuestas con dinero real contra Pinnacle",
            "Recomendación": "NO — Techo de mercado eficiente",
            "Justificación Basada en Evidencia": "El vig (~2.5%) supera el CLV histórico (+1.1%–+1.4%); sin partes médicos ni XI confirmados el ROI plano es negativo (-3.77%).",
        },
        {
            "Escenario de Uso": "Copas eliminatorias a partido único o amistosos",
            "Recomendación": "NO — Fuera de dominio",
            "Justificación Basada en Evidencia": "Entrenado exclusivamente en 38 ligas regulares domésticas (sin prórrogas, penales ni rotaciones de copa).",
        },
    ])
    render_centered_table(matrix_df, max_chars=95, theme=theme)
    render_table_legend(
        [
            ("Escenario de Uso", "Caso de negocio o consulta analítica evaluada"),
            ("Recomendación", "Dictamen operativo del equipo de ciencia de datos"),
            ("Justificación Basada en Evidencia", "Métrica real verificada en Test Out-of-Time 2024–2026"),
        ],
        theme=theme,
    )


# ---------------------------------------------------------------------------
# View 2: Simulador de Partido en Vivo + Escenarios en 1 Clic
# ---------------------------------------------------------------------------
def render_view_live_sim(tables: dict[str, pd.DataFrame], poisson_art: dict[str, Any], theme: dict[str, str]) -> None:
    clubs = build_active_club_profiles(ASSET_CACHE_VERSION)
    labels_list = clubs["label"].tolist()
    id_to_label = dict(zip(clubs["team_id"], clubs["label"]))

    def default_label(tid: str, fallback_idx: int) -> str:
        return id_to_label.get(tid, labels_list[min(fallback_idx, len(labels_list) - 1)])

    if "sel_home_club" not in st.session_state:
        st.session_state["sel_home_club"] = default_label("ENG_arsenal", 0)
    if "sel_away_club" not in st.session_state:
        st.session_state["sel_away_club"] = default_label("ENG_burnley", 1)
    if "sim_home_label" not in st.session_state:
        st.session_state["sim_home_label"] = st.session_state["sel_home_club"]
    if "sim_away_label" not in st.session_state:
        st.session_state["sim_away_label"] = st.session_state["sel_away_club"]
    if "sim_scenario_note" not in st.session_state:
        st.session_state["sim_scenario_note"] = "Escenario Base precargado: Favorito Sólido (Arsenal vs Burnley)."

    render_hero_banner(
        title="Simulador de Partido en Vivo — Inferencia Dixon-Coles 0..6 x 0..6",
        subtitle=(
            "Selecciona un escenario en 1 clic o enfrenta a cualquier par de clubes activos de las 38 ligas. "
            "Calcula en tiempo real goles esperados, 1X2, Over/Under 2.5, Ambos Anotan (BTTS) y marcador exacto."
        ),
        badges=["Inferencia Real models/poisson_global.joblib", "Dixon-Coles rho = -0.0886", "Cero Fuga Temporal"],
        theme=theme,
    )

    st.markdown("#### Escenarios en 1 Clic (Cero Esfuerzo)")
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("🟢 Favorito Sólido (Arsenal vs Burnley)", width="stretch", key="btn_scen_1"):
            h_v, a_v = default_label("ENG_arsenal", 0), default_label("ENG_burnley", 1)
            st.session_state["sel_home_club"] = h_v
            st.session_state["sel_away_club"] = a_v
            st.session_state["sim_home_label"] = h_v
            st.session_state["sim_away_label"] = a_v
            st.session_state["sim_scenario_note"] = "Escenario Base: clara asimetría de Elo y forma reciente favorable al local."
    with b2:
        if st.button("🟡 Clásico Parejo (Liverpool vs Man City)", width="stretch", key="btn_scen_2"):
            h_v, a_v = default_label("ENG_liverpool", 0), default_label("ENG_manchester_city", 1)
            st.session_state["sel_home_club"] = h_v
            st.session_state["sel_away_club"] = a_v
            st.session_state["sim_home_label"] = h_v
            st.session_state["sim_away_label"] = a_v
            st.session_state["sim_scenario_note"] = "Zona Gris / Alta Incertidumbre: choque élite donde la ventaja local inclina ligeramente la balanza."
    with b3:
        if st.button("🔴 Batacazo Histórico (Bayern 1–2 Augsburg)", width="stretch", key="btn_scen_3"):
            h_v, a_v = default_label("GER_bayern_munich", 0), default_label("GER_augsburg", 1)
            st.session_state["sel_home_club"] = h_v
            st.session_state["sel_away_club"] = a_v
            st.session_state["sim_home_label"] = h_v
            st.session_state["sim_away_label"] = a_v
            st.session_state["sim_scenario_note"] = (
                "Anomalía Real del 24/01/2026: Bayern era favorito con 93.1% y dominó en xG (+1.06), "
                "pero Augsburg ganó 1–2 (mayor Log-Loss individual del Test: 9.28)."
            )

    render_callout_box("Contexto del Escenario Activo", st.session_state["sim_scenario_note"], tone="model", theme=theme)

    s1, s2, s3 = st.columns([1.2, 1.2, 1.0])
    with s1:
        home_lbl = st.selectbox("Club Local (A → Z)", labels_list, key="sel_home_club")
    with s2:
        away_lbl = st.selectbox("Club Visitante (A → Z)", labels_list, key="sel_away_club")
    with s3:
        home_adv_elo = st.slider(
            "Ventaja Local Elo (pts)",
            min_value=-40,
            max_value=120,
            value=65,
            step=5,
            help="65 pts es la ventaja local calibrada histórica; 0 pts simula estadio neutral.",
            key="slider_home_adv",
        )

    st.session_state["sim_home_label"] = home_lbl
    st.session_state["sim_away_label"] = away_lbl

    h_row = clubs[clubs["label"] == home_lbl].iloc[0]
    a_row = clubs[clubs["label"] == away_lbl].iloc[0]

    elo_diff = float(h_row["elo_current"] + home_adv_elo - a_row["elo_current"])
    x_live = pd.DataFrame([{
        "elo_diff_pre": elo_diff,
        "H_gf_ewm5": float(h_row["gf_ewm5"]) if pd.notna(h_row["gf_ewm5"]) else 1.4,
        "H_ga_ewm5": float(h_row["ga_ewm5"]) if pd.notna(h_row["ga_ewm5"]) else 1.2,
        "A_gf_ewm5": float(a_row["gf_ewm5"]) if pd.notna(a_row["gf_ewm5"]) else 1.3,
        "A_ga_ewm5": float(a_row["ga_ewm5"]) if pd.notna(a_row["ga_ewm5"]) else 1.3,
        "H_venue_ppg_ewm5": float(h_row["home_ppg_5"]) if pd.notna(h_row["home_ppg_5"]) else 1.6,
        "A_venue_ppg_ewm5": float(a_row["away_ppg_5"]) if pd.notna(a_row["away_ppg_5"]) else 1.1,
        "H_season_ppg_pre": float(h_row["season_ppg"]) if pd.notna(h_row["season_ppg"]) else 1.4,
        "A_season_ppg_pre": float(a_row["season_ppg"]) if pd.notna(a_row["season_ppg"]) else 1.3,
    }])

    lam_h = float(poisson_art["model_home"].predict(x_live)[0])
    lam_a = float(poisson_art["model_away"].predict(x_live)[0])
    rho = float(poisson_art["dixon_coles_rho"])
    mat = scoreline_grid_dixon_coles(lam_h, lam_a, rho, max_goals=6)

    g = np.arange(7)
    ii, jj = np.meshgrid(g, g, indexing="ij")
    p_h = float(mat[ii > jj].sum())
    p_d = float(mat[ii == jj].sum())
    p_a = float(mat[ii < jj].sum())
    p_o25 = float(mat[(ii + jj) >= 3].sum())
    p_btts = float(mat[(ii >= 1) & (jj >= 1)].sum())
    best_i, best_j = np.unravel_index(int(np.argmax(mat)), mat.shape)

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card(f"Victoria {h_row['team_name']}", f"{p_h*100:.1f}%", f"Cuota justa: {1/max(p_h,1e-4):.2f}", "home", theme=theme)
    with k2:
        render_kpi_card("Empate (X)", f"{p_d*100:.1f}%", f"Cuota justa: {1/max(p_d,1e-4):.2f}", "model", theme=theme)
    with k3:
        render_kpi_card(f"Victoria {a_row['team_name']}", f"{p_a*100:.1f}%", f"Cuota justa: {1/max(p_a,1e-4):.2f}", "away", theme=theme)
    with k4:
        render_kpi_card("Goles Esperados", f"{lam_h:.2f} – {lam_a:.2f}", f"Over 2.5: {p_o25*100:.1f}%", "primary", theme=theme)
    with k5:
        render_kpi_card("Marcador Más Probable", f"{best_i} – {best_j}", f"Prob: {mat[best_i, best_j]*100:.1f}% · BTTS {p_btts*100:.0f}%", "accent", theme=theme)

    preds = tables["preds"]
    hist_matches = preds[
        (preds["home_team_id"] == h_row["team_id"]) & (preds["away_team_id"] == a_row["team_id"])
    ].sort_values("match_date", ascending=False)
    if not hist_matches.empty:
        hm = hist_matches.iloc[0]
        render_callout_box(
            title=f"Último antecedente real en Test ({str(hm['match_date'])[:10]} · {hm['league_code']})",
            body=(
                f"Marcador real: {hm['home_team_name']} {int(hm['home_goals'])}–{int(hm['away_goals'])} {hm['away_team_name']} ({hm['ftr']}) | "
                f"LightGBM Híbrido predijo H={hm['lgbm_hybrid_prob_H']*100:.1f}%, D={hm['lgbm_hybrid_prob_D']*100:.1f}%, A={hm['lgbm_hybrid_prob_A']*100:.1f}% | "
                f"Top-3 SHAP: {hm['top3_shap_drivers']}"
            ),
            tone="away",
            theme=theme,
        )

    col_chart, col_story = st.columns([1.85, 1.0])
    with col_chart:
        render_chart_header(
            conclusion_title=f"El marcador más probable es {best_i}–{best_j} ({mat[best_i, best_j]*100:.1f}%), con {lam_h+lam_a:.2f} goles totales esperados",
            subtitle=f"Matriz Dixon-Coles 0..6 x 0..6 para {h_row['team_name']} (Elo {h_row['elo_current']:.0f}) vs. {a_row['team_name']} (Elo {a_row['elo_current']:.0f}).",
            kicker="MAPA DE CALOR DE MARCADORES EXACTOS",
            theme=theme,
        )
        pct_mat = mat * 100.0
        text_mat = [[f"{pct_mat[r, c]:.1f}%" for c in range(7)] for r in range(7)]
        fig = go.Figure(
            data=go.Heatmap(
                z=pct_mat,
                x=[f"{c} gol(es)" for c in range(7)],
                y=[f"{r} gol(es)" for r in range(7)],
                text=text_mat,
                texttemplate="%{text}",
                textfont={"size": 11, "color": theme["text_primary"]},
                colorscale=[[0.0, theme["bg_card"]], [0.45, theme["away"]], [1.0, theme["home"]]],
                colorbar={"title": {"text": "Prob. (%)"}},
                hovertemplate=(
                    f"{h_row['team_name']} %{{y}} – {a_row['team_name']} %{{x}}<br>"
                    "Probabilidad: <b>%{z:.2f}%</b><extra></extra>"
                ),
            )
        )
        fig.update_xaxes(title_text=f"Goles de {a_row['team_name']} (Visitante)", side="bottom", showgrid=False)
        fig.update_yaxes(title_text=f"Goles de {h_row['team_name']} (Local)", autorange="reversed", showgrid=False)
        apply_stadium_plotly_layout(fig, theme, height=420, show_legend=False)
        st.plotly_chart(fig, width="stretch")

    with col_story:
        render_dual_explainer(
            simple_md=(
                f"El modelo estima **{lam_h:.2f} goles** para {h_row['team_name']} y **{lam_a:.2f} goles** para {a_row['team_name']}. "
                f"Cada casilla del tablero muestra la probabilidad exacta de un resultado final (por ejemplo, **{best_i}–{best_j}** "
                f"ocurre **{mat[best_i, best_j]*100:.1f}%** de las veces). Al sumar todas las casillas donde gana el local, empatan o "
                "gana el visitante, obtenemos las probabilidades limpias 1X2 sin margen de casa de apuestas."
            ),
            tech_md=(
                "Se emplean dos `PoissonRegressor` independientes ($\\lambda_H, \\lambda_A$) entrenados sobre `258,272` partidos "
                "(`<= 2022`) con `9` variables pre-partido (`elo_diff_pre`, EWMA 5 de goles y PPG condicional por localía). "
                "Luego se aplica el factor de dependencia **Dixon-Coles** ($\\rho = -0.0886$, calibrado en `Val 2023`) sobre los "
                "marcadores bajos `(0-0, 1-0, 0-1, 1-1)` para corregir la subestimación clásica de empates en Poisson independiente."
            ),
            latex_formula=r"P(X=x, Y=y) = \tau_{\lambda_H, \lambda_A}(x, y; \rho) \cdot \frac{\lambda_H^x e^{-\lambda_H}}{x!} \cdot \frac{\lambda_A^y e^{-\lambda_A}}{y!}",
            code_snippet=(
                "lam_h = model_home.predict(X_live)[0]\n"
                "lam_a = model_away.predict(X_live)[0]\n"
                "mat = np.outer(poisson.pmf(g, lam_h), poisson.pmf(g, lam_a))\n"
                "mat[0, 0] *= (1 - lam_h * lam_a * rho)  # rho = -0.0886"
            ),
        )


# ---------------------------------------------------------------------------
# View 3: Laboratorio de Modelos y Explicabilidad SHAP
# ---------------------------------------------------------------------------
def render_view_models_shap(
    tables: dict[str, pd.DataFrame], summaries: dict[str, Any], theme: dict[str, str]
) -> None:
    p3 = summaries.get("p3", {})
    g_eval = p3.get("global_test_evaluation", {}).get("full_test_2024_2026", {})
    g_close = p3.get("global_test_evaluation", {}).get("closing_odds_subset_comparison", {})
    t5_eval = p3.get("top5_xg_test_evaluation", {}).get("models", {})

    render_hero_banner(
        title="Laboratorio de Modelos — Progresión Out-of-Time (2024–2026) y SHAP",
        subtitle=(
            "Comparativa rigurosa Antes vs. Después sobre 31,034 partidos ciegos (2024–2026): "
            "desde el baseline uniforme hasta LightGBM Híbrido, PyTorch con Entity Embeddings y el techo de Pinnacle."
        ),
        badges=["Test Ciego >= 2024", "Calibración Isotónica + Temp Scaling", "SHAP TreeExplainer"],
        theme=theme,
    )

    scope_choice = st.radio(
        "Ámbito de evaluación Out-of-Time:",
        ["Top-5 Ligas Europeas (n=3,504 · incluye xG y PyTorch)", "Global 38 Ligas (n=31,034)"],
        horizontal=True,
        key="model_scope_radio",
    )

    col_chart, col_story = st.columns([1.85, 1.0])
    with col_chart:
        if "Top-5" in scope_choice:
            rows = [
                ("Uniforme (1/3)", 1.09861, theme["benchmark"]),
                ("Elo Secuencial", t5_eval.get("elo_sequential", {}).get("log_loss", 0.99584), theme["benchmark"]),
                ("Poisson Dixon-Coles", t5_eval.get("poisson_dixon_coles", {}).get("log_loss", 0.99511), theme["benchmark"]),
                ("LightGBM Global Stats", t5_eval.get("lgbm_global_stats", {}).get("log_loss", 0.99082), theme["benchmark"]),
                ("PyTorch HybridNet (Emb)", t5_eval.get("nn_top5_embeddings", {}).get("log_loss", 0.99038), theme["model"]),
                ("LightGBM Top-5 xG", t5_eval.get("lgbm_top5_xg", {}).get("log_loss", 0.98898), theme["model"]),
                ("LightGBM Global Híbrido", t5_eval.get("lgbm_global_hybrid", {}).get("log_loss", 0.97412), theme["home"]),
                ("Pinnacle Cierre (Techo)", t5_eval.get("pinnacle_closing_benchmark", {}).get("log_loss", 0.96189), theme["away"]),
            ]
            render_chart_header(
                conclusion_title="LightGBM Híbrido logra 0.974 de Log-Loss en Top-5 EU, acercándose al cierre de Pinnacle (0.962)",
                subtitle="Menor Log-Loss indica probabilidades mejor calibradas. El volumen global (258k partidos) supera a modelos hiper-especializados de 10.8k filas.",
                kicker="COMPARATIVA ANTES VS. DESPUÉS (TOP-5 EU)",
                theme=theme,
            )
        else:
            rows = [
                ("Uniforme (1/3)", g_eval.get("uniform_baseline", {}).get("log_loss", 1.09861), theme["benchmark"]),
                ("Frecuencia Histórica", g_eval.get("frequency_baseline", {}).get("log_loss", 1.07386), theme["benchmark"]),
                ("Elo Secuencial", g_eval.get("elo_sequential", {}).get("log_loss", 1.02489), theme["benchmark"]),
                ("Poisson Dixon-Coles", g_eval.get("poisson_dixon_coles", {}).get("log_loss", 1.02309), theme["benchmark"]),
                ("LightGBM Global Stats", g_eval.get("lgbm_global_stats", {}).get("log_loss", 1.02259), theme["model"]),
                ("LightGBM Global Híbrido", g_eval.get("lgbm_global_hybrid", {}).get("log_loss", 1.01377), theme["home"]),
                ("Pinnacle Cierre (Techo)", g_close.get("pinnacle_closing_benchmark", {}).get("log_loss", 1.00105), theme["away"]),
            ]
            render_chart_header(
                conclusion_title="LightGBM Híbrido reduce el Log-Loss global de 1.099 a 1.014, quedando a 0.013 del cierre de Pinnacle",
                subtitle="Evaluación estricta sobre 31,034 partidos ciegos de 38 ligas (2024–2026).",
                kicker="COMPARATIVA ANTES VS. DESPUÉS (GLOBAL 38 LIGAS)",
                theme=theme,
            )

        df_bar = pd.DataFrame(rows, columns=["Modelo", "LogLoss", "Color"])
        fig = go.Figure(
            go.Bar(
                y=df_bar["Modelo"],
                x=df_bar["LogLoss"],
                orientation="h",
                marker_color=df_bar["Color"],
                text=[f"{v:.4f}" for v in df_bar["LogLoss"]],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Log-Loss: %{x:.5f}<extra></extra>",
            )
        )
        fig.update_xaxes(title_text="Log-Loss Out-of-Time (menor es mejor)", range=[0.92, 1.14], showgrid=True)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        apply_stadium_plotly_layout(fig, theme, height=370, show_legend=False)
        st.plotly_chart(fig, width="stretch")

    with col_story:
        render_dual_explainer(
            simple_md=(
                "**¿Por qué ganó el modelo Global Híbrido (0.974) sobre los modelos exclusivos de Top-5 (0.989)?** "
                "Porque vio **24 veces más partidos** (258 mil vs. 10.8 mil). En fútbol hay mucho azar; aprender "
                "de 38 ligas evita memorizar ruido pasajero y produce probabilidades mucho más estables cuando llegan "
                "temporadas nuevas (2024–2026)."
            ),
            tech_md=(
                "En `Val (2023)` (`n=1,752` en Top-5), la regresión isotónica sobreajustó ligeramente a `lgbm_top5_xg` "
                "(`Val 0.936 -> Test 0.989`), mientras **Temperature Scaling** (`T=1.050`) en `FootballHybridNet` "
                "mantuvo una brecha mucho menor (`Val 0.971 -> Test 0.990`). En el subconjunto con apertura Pinnacle "
                "(`n=10,601`), `lgbm_global_hybrid` logra **ECE = 0.0083**, mejor calibrado que la apertura de Pinnacle (`0.0142`)."
            ),
            latex_formula=r"p_{\text{cal}} = \text{softmax}\!\left(\frac{\mathbf{z}}{T}\right), \qquad \text{ECE} = \sum_{b=1}^{B}\frac{n_b}{N}\left|\text{acc}(b)-\text{conf}(b)\right|",
        )

    c_left, c_right = st.columns(2)
    preds = tables["preds"]
    with c_left:
        render_chart_header(
            conclusion_title="Las probabilidades de LightGBM Híbrido siguen la diagonal de calibración perfecta (ECE 0.011)",
            subtitle="Frecuencia real observada vs. probabilidad predicha en 10 deciles sobre 31,034 partidos Test.",
            kicker="DIAGRAMA DE CONFIABILIDAD (CALIBRACIÓN)",
            theme=theme,
        )
        p_hyb = preds["lgbm_hybrid_prob_H"].to_numpy()
        y_h = (preds["ftr"] == "H").astype(float).to_numpy()
        bins = np.linspace(0.05, 0.95, 10)
        bx, by, bn = [], [], []
        for i in range(len(bins) - 1):
            m = (p_hyb >= bins[i]) & (p_hyb < bins[i + 1])
            if m.sum() >= 30:
                bx.append(float(p_hyb[m].mean()))
                by.append(float(y_h[m].mean()))
                bn.append(int(m.sum()))

        fig_rel = go.Figure()
        fig_rel.add_trace(
            go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines",
                line={"dash": "dash", "color": theme["benchmark"], "width": 2},
                name="Calibración perfecta",
            )
        )
        fig_rel.add_trace(
            go.Scatter(
                x=bx, y=by, mode="lines+markers",
                line={"color": theme["home"], "width": 3},
                marker={"size": 9, "color": theme["home"]},
                name="LightGBM Híbrido (Victoria Local)",
                customdata=bn,
                hovertemplate="Predicho: %{x:.1%}<br>Real: %{y:.1%}<br>Partidos: %{customdata}<extra></extra>",
            )
        )
        fig_rel.update_xaxes(title_text="Probabilidad Predicha P(Local)", range=[0.0, 1.0], showgrid=False)
        fig_rel.update_yaxes(title_text="Frecuencia Real Observada", range=[0.0, 1.0], showgrid=True)
        apply_stadium_plotly_layout(fig_rel, theme, height=340, show_legend=True)
        st.plotly_chart(fig_rel, width="stretch")

    with c_right:
        shap_model = st.radio(
            "Ranking SHAP a inspeccionar:",
            ["Global Híbrido", "Top-5 xG (incluye táctica y plantilla)"],
            horizontal=True,
            key="shap_radio",
        )
        shap_key = "shap_top10_global_hybrid" if "Global" in shap_model else "shap_top10_top5_xg"
        top_shap = pd.DataFrame(p3.get(shap_key, []))
        render_chart_header(
            conclusion_title="El consenso de apertura y la fuerza Elo lideran las decisiones; en Top-5 destacan npxGD y dependencia Top-2",
            subtitle="Importancia global media |SHAP| sobre el conjunto ciego Test 2024–2026.",
            kicker="EXPLICABILIDAD SHAP GLOBAL",
            theme=theme,
        )
        if not top_shap.empty:
            fig_s = go.Figure(
                go.Bar(
                    y=top_shap["feature"],
                    x=top_shap["mean_abs_shap"],
                    orientation="h",
                    marker_color=[theme["away"] if i < 4 else theme["model"] for i in range(len(top_shap))],
                    text=[f"{v:.4f}" for v in top_shap["mean_abs_shap"]],
                    textposition="outside",
                )
            )
            fig_s.update_xaxes(title_text="Impacto medio |SHAP|", showgrid=True)
            fig_s.update_yaxes(autorange="reversed", showgrid=False)
            apply_stadium_plotly_layout(fig_s, theme, height=340, show_legend=False)
            st.plotly_chart(fig_s, width="stretch")

    st.markdown("### Explorador de Partidos Reales Test 2024–2026 con Drivers SHAP")
    leagues_avail = sorted(preds["league_code"].dropna().unique().tolist())
    sel_lg = st.selectbox(
        "Filtrar por liga:",
        leagues_avail,
        index=leagues_avail.index("E0") if "E0" in leagues_avail else 0,
        format_func=lambda x: f"{x} — {LEAGUE_LABELS.get(x, x)}",
        key="exp_league_sel",
    )
    sub_p = preds[preds["league_code"] == sel_lg].sort_values("match_date", ascending=False).head(25)
    tbl = pd.DataFrame({
        "Fecha": sub_p["match_date"].astype(str).str[:10],
        "Partido": sub_p["home_team_name"].astype(str) + " vs " + sub_p["away_team_name"].astype(str),
        "Marcador": sub_p["home_goals"].astype(str) + "–" + sub_p["away_goals"].astype(str) + " (" + sub_p["ftr"].astype(str) + ")",
        "P(H) Híbrido": (sub_p["lgbm_hybrid_prob_H"] * 100).map(lambda v: f"{v:.1f}%"),
        "P(D) Híbrido": (sub_p["lgbm_hybrid_prob_D"] * 100).map(lambda v: f"{v:.1f}%"),
        "P(A) Híbrido": (sub_p["lgbm_hybrid_prob_A"] * 100).map(lambda v: f"{v:.1f}%"),
        "P(H) Cierre": sub_p["prob_close_H"].map(lambda v: f"{v*100:.1f}%" if pd.notna(v) else "—"),
        "Top-3 Drivers SHAP": sub_p["top3_shap_drivers"].astype(str),
    })
    render_centered_table(tbl, max_chars=44, download_filename=f"predicciones_test_{sel_lg}.csv", download_key=f"dl_p_{sel_lg}", theme=theme)
    render_table_legend(
        [
            ("Fecha", "Día del partido en UTC"),
            ("Marcador", "Resultado real y signo (H=Local, D=Empate, A=Visitante)"),
            ("P(H/D/A) Híbrido", "Probabilidad calibrada pre-partido de LightGBM Global Híbrido (%)"),
            ("P(H) Cierre", "Probabilidad implícita limpia al cierre de Pinnacle (%)"),
            ("Top-3 Drivers SHAP", "Las 3 variables con mayor aporte positivo/negativo para la clase predicha (pasa el cursor para leer completo)"),
        ],
        theme=theme,
    )


# ---------------------------------------------------------------------------
# View 4: Simulador Monte Carlo de Temporadas (10,000 iteraciones)
# ---------------------------------------------------------------------------
def render_view_monte_carlo(tables: dict[str, pd.DataFrame], summaries: dict[str, Any], theme: dict[str, str]) -> None:
    _ = summaries
    mc = tables["mc"]

    render_hero_banner(
        title="Simulador Monte Carlo de Temporadas — 10,000 Realizaciones por Liga",
        subtitle=(
            "Simulación vectorizada Dixon-Coles sobre 14 ligas-temporada completas (2024 y 2025 en Top-5 EU, ARG y BRA): "
            "9 de 14 campeones reales coincidieron con el favorito #1 proyectado (MAE global = 5.35 puntos)."
        ),
        badges=["140,000 Temporadas Simuladas", "MAE Global = 5.35 pts", "9/14 Campeones Acertados"],
        theme=theme,
    )

    c1, c2 = st.columns(2)
    leagues_mc = ["E0", "SP1", "D1", "I1", "F1", "ARG", "BRA"]
    with c1:
        sel_lg = st.selectbox(
            "Liga:",
            leagues_mc,
            index=0,
            format_func=lambda x: f"{x} — {LEAGUE_LABELS.get(x, x)}",
            key="mc_league_sel",
        )
    with c2:
        sel_ssn = st.selectbox("Temporada:", [2024, 2025], index=0, format_func=lambda y: f"{y}/{str(y+1)[-2:]}", key="mc_ssn_sel")

    sub = mc[(mc["league_code"] == sel_lg) & (mc["season_start_year"] == sel_ssn)].sort_values("pts_mean", ascending=True).reset_index(drop=True)
    mae_ls = float(np.abs(sub["actual_pts"] - sub["pts_mean"]).mean())
    champ_real = sub.loc[sub["actual_rank"] == 1].iloc[0]
    champ_fav = sub.sort_values("prob_title", ascending=False).iloc[0]

    k1, k2, k3 = st.columns(3)
    with k1:
        render_kpi_card("Campeón Real", str(champ_real["team_name"]), f"Prob. título previa: {champ_real['prob_title']*100:.1f}%", "home", theme=theme)
    with k2:
        render_kpi_card("Favorito Monte Carlo #1", str(champ_fav["team_name"]), f"Prob. título: {champ_fav['prob_title']*100:.1f}%", "away", theme=theme)
    with k3:
        render_kpi_card("Error Medio (MAE)", f"{mae_ls:.2f} pts", f"{len(sub)} clubes · 10,000 sims", "model", theme=theme)

    col_chart, col_story = st.columns([1.85, 1.0])
    with col_chart:
        render_chart_header(
            conclusion_title=f"{LEAGUE_LABELS.get(sel_lg, sel_lg)} {sel_ssn}/{str(sel_ssn+1)[-2:]}: MAE de {mae_ls:.2f} puntos entre el rango P10–P90 y la tabla real",
            subtitle="Barras grises muestran el intervalo de confianza 80% (P10–P90) de 10,000 simulaciones; puntos en color marcan el puntaje real obtenido.",
            kicker="INTERVALOS DE CONFIANZA MONTE CARLO VS. REALIDAD",
            theme=theme,
        )
        fig = go.Figure()
        for r in sub.itertuples(index=False):
            fig.add_trace(
                go.Scatter(
                    x=[r.pts_p10, r.pts_p90],
                    y=[r.team_name, r.team_name],
                    mode="lines",
                    line={"color": theme["benchmark"], "width": 7},
                    opacity=0.45,
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        fig.add_trace(
            go.Scatter(
                x=sub["pts_p50"],
                y=sub["team_name"],
                mode="markers",
                marker={"symbol": "diamond", "size": 8, "color": theme["away"]},
                name="Mediana Simulada (P50)",
                hovertemplate="<b>%{y}</b><br>Mediana P50: %{x:.1f} pts<extra></extra>",
            )
        )
        point_colors = [
            theme["home"] if d >= 6 else (theme["danger"] if d <= -6 else theme["model"])
            for d in sub["pts_diff_actual_minus_exp"]
        ]
        fig.add_trace(
            go.Scatter(
                x=sub["actual_pts"],
                y=sub["team_name"],
                mode="markers",
                marker={"size": 10, "color": point_colors, "line": {"color": theme["bg_main"], "width": 1.5}},
                name="Puntos Reales (Verde=Sobre-rindió, Rojo=Sub-rindió)",
                customdata=np.column_stack([sub["pts_mean"], sub["prob_title"] * 100]),
                hovertemplate="<b>%{y}</b><br>Real: %{x} pts<br>Esperado: %{customdata[0]:.1f} pts<br>Prob. Título: %{customdata[1]:.1f}%<extra></extra>",
            )
        )
        fig.update_xaxes(title_text="Puntos Acumulados en la Temporada", showgrid=True)
        fig.update_yaxes(showgrid=False)
        apply_stadium_plotly_layout(fig, theme, height=max(460, len(sub) * 24), show_legend=True)
        st.plotly_chart(fig, width="stretch")

    with col_story:
        render_dual_explainer(
            simple_md=(
                "Una temporada de fútbol **no tiene un solo futuro posible**: si jugáramos el mismo torneo 10,000 veces, "
                "un rebote o una lesión cambiarían la tabla. La barra gris indica el rango normal (**P10 a P90**) donde "
                "terminaría cada club 8 de cada 10 veces. Cuando el punto real cae fuera de esa barra (como **Napoli 2024** "
                "con `5.06%`, **Vélez 2024** con `9.10%` o **Botafogo 2024** con `13.39%`), estamos ante una campaña extraordinaria."
            ),
            tech_md=(
                "Cada partido se muestrea mediante transformada inversa CDF vectorizada sobre la distribución bivariada "
                "Dixon-Coles de `49` marcadores (`0..6 x 0..6`, semilla fija `42`). El desempate ordena estrictamente por "
                "`(Puntos, Diferencia de Gol, Goles a Favor)` garantizando $\\sum \\text{prob\\_title} = 1.0000$ por liga y temporada."
            ),
            latex_formula=r"\text{MAE}_{\text{pts}} = \frac{1}{M}\sum_{i=1}^{M} \left| \text{Pts}^{\text{real}}_i - \mathbb{E}[\text{Pts}^{\text{MC}}_i] \right| = 5.346",
        )

    tbl_mc = sub.sort_values("actual_rank").copy()
    tbl_show = pd.DataFrame({
        "Pos. Real": tbl_mc["actual_rank"].astype(int),
        "Equipo": tbl_mc["team_name"].astype(str),
        "Pts Reales": tbl_mc["actual_pts"].astype(int),
        "Pts Esperados": tbl_mc["pts_mean"].map(lambda v: f"{v:.1f}"),
        "Rango P10–P90": tbl_mc["pts_p10"].map(lambda v: f"{v:.0f}") + " – " + tbl_mc["pts_p90"].map(lambda v: f"{v:.0f}"),
        "Dif. (Real–Esp)": tbl_mc["pts_diff_actual_minus_exp"].map(lambda v: f"{v:+.1f}"),
        "Prob. Título": (tbl_mc["prob_title"] * 100).map(lambda v: f"{v:.1f}%"),
        "Prob. Top-4": (tbl_mc["prob_top4"] * 100).map(lambda v: f"{v:.1f}%"),
        "Prob. Descenso": (tbl_mc["prob_relegation"] * 100).map(lambda v: f"{v:.1f}%"),
    })
    render_centered_table(tbl_show, max_chars=28, download_filename=f"monte_carlo_{sel_lg}_{sel_ssn}.csv", download_key=f"dl_mc_{sel_lg}_{sel_ssn}", theme=theme)
    render_table_legend(
        [
            ("Pos. Real", "Ubicación final real en la liga"),
            ("Pts Esperados", "Promedio de puntos en 10,000 temporadas simuladas"),
            ("Rango P10–P90", "Percentil 10 (escenario pesimista) a Percentil 90 (escenario optimista)"),
            ("Dif. (Real–Esp)", "Puntos por encima (+) o debajo (-) de la expectativa estadística"),
            ("Prob. Título / Top-4 / Descenso", "Porcentaje de simulaciones en que el club terminó #1, Top-4 o últimos 3"),
        ],
        theme=theme,
    )


# ---------------------------------------------------------------------------
# View 5: Eficiencia de Mercado (CLV) y Gestión de Riesgo (Kelly)
# ---------------------------------------------------------------------------
def render_view_clv_kelly(tables: dict[str, pd.DataFrame], summaries: dict[str, Any], theme: dict[str, str]) -> None:
    bt = tables["backtest"]
    pr = summaries.get("p4", {}).get("prescriptive_clv_kelly", {})
    clv_df = pd.DataFrame(pr.get("clv_analysis", []))
    strats_df = pd.DataFrame(pr.get("capital_strategies", []))

    render_hero_banner(
        title="Eficiencia de Mercado (CLV) y Gestión Cuantitativa de Riesgo (Kelly)",
        subtitle=(
            "Evaluación honesta sobre 10,601 partidos ciegos (2024–2026) con apertura y cierre de Pinnacle: "
            "por qué capturar señal informativa (+1.27% CLV) no basta contra un margen de casa del ~2.5%."
        ),
        badges=["n = 10,601 Partidos Pinnacle", "Beat-Close hasta 61.1%", "Kelly Fraccional -23 pp MaxDD"],
        theme=theme,
    )

    render_chart_header(
        conclusion_title="LightGBM vence la línea de cierre hasta el 61.1% de las veces (+1.27% CLV), pero el vig (~2.5%) absorbe la ventaja",
        subtitle="CLV medio (%) por modelo y umbral de discrepancia sobre apertura frente a la barrera aproximada de margen de Pinnacle (~2.5%).",
        kicker="CLOSING LINE VALUE (CLV) VS. BARRERA DEL VIG",
        theme=theme,
    )
    if not clv_df.empty:
        fig_clv = go.Figure()
        model_colors = {
            "lgbm_global_hybrid": theme["away"],
            "lgbm_top5_xg": theme["home"],
            "lgbm_global_stats": theme["benchmark"],
        }
        model_labels = {
            "lgbm_global_hybrid": "LightGBM Global Híbrido",
            "lgbm_top5_xg": "LightGBM Top-5 xG",
            "lgbm_global_stats": "LightGBM Global Stats-Only",
        }
        for mkey in ["lgbm_global_hybrid", "lgbm_top5_xg", "lgbm_global_stats"]:
            msub = clv_df[clv_df["model"] == mkey]
            fig_clv.add_trace(
                go.Bar(
                    x=[f"Umbral +{int(t*100)}%" for t in msub["threshold"]],
                    y=msub["mean_clv_pct"],
                    name=model_labels[mkey],
                    marker_color=model_colors[mkey],
                    text=[f"+{v:.2f}% ({b:.0f}%)" for v, b in zip(msub["mean_clv_pct"], msub["beat_close_rate_pct"])],
                    textposition="outside",
                )
            )
        fig_clv.add_hline(
            y=2.5, line_dash="dash", line_color=theme["danger"], line_width=2,
            annotation_text="Margen aproximado Pinnacle (~2.5% overround necesario para ROI > 0)",
            annotation_position="top left",
        )
        fig_clv.update_layout(barmode="group")
        fig_clv.update_yaxes(title_text="CLV Medio (%) vs. Cierre Pinnacle", range=[0.0, 2.95], showgrid=True)
        fig_clv.update_xaxes(showgrid=False)
        apply_stadium_plotly_layout(fig_clv, theme, height=340, show_legend=True)
        st.plotly_chart(fig_clv, width="stretch")

    col_chart, col_story = st.columns([1.85, 1.0])
    with col_chart:
        render_chart_header(
            conclusion_title="Full Kelly lleva a la ruina (MaxDD 99.99%), mientras Kelly Fraccional 0.25x + Sesgo Público recorta el golpe en 23 pp",
            subtitle="Evolución cronológica de un capital inicial de 100 unidades sobre señales EV >= 2% en Test 2024–2026.",
            kicker="GESTIÓN DE CAPITAL Y DRAWDOWN",
            theme=theme,
        )
        fig_bt = go.Figure()
        strat_styles = {
            "Fractional Kelly (0.25x, cap 2%) + Public Bias>0": (theme["home"], 3.2),
            "Flat Stake (1%)": (theme["benchmark"], 2.2),
            "Full Kelly (1.0x)": (theme["danger"], 2.4),
        }
        for sname, (scol, sw) in strat_styles.items():
            ssub = bt[bt["strategy"] == sname].sort_values("date_day")
            if not ssub.empty:
                fig_bt.add_trace(
                    go.Scatter(
                        x=ssub["date_day"],
                        y=ssub["bankroll"],
                        mode="lines",
                        name=sname,
                        line={"color": scol, "width": sw},
                        hovertemplate="<b>" + sname + "</b><br>Fecha: %{x|%Y-%m-%d}<br>Capital: %{y:.2f} u<extra></extra>",
                    )
                )
        fig_bt.add_hline(y=100.0, line_dash="dot", line_color=theme["text_secondary"], opacity=0.7)
        fig_bt.update_xaxes(title_text="Fecha (Test Out-of-Time 2024–2026)", showgrid=False)
        fig_bt.update_yaxes(title_text="Capital (Base = 100 unidades)", showgrid=True)
        apply_stadium_plotly_layout(fig_bt, theme, height=390, show_legend=True)
        st.plotly_chart(fig_bt, width="stretch")

    with col_story:
        render_dual_explainer(
            simple_md=(
                "**Dos lecciones financieras reales en un solo gráfico:** primero, vencer la cuota inicial casi 6 de cada 10 veces "
                "(`CLV +1.27%`) prueba que el modelo sí detecta valor antes de que el mercado se ajuste; segundo, si la comisión "
                "de la casa (`~2.5%`) es mayor que tu ventaja, apostar sin control (`Full Kelly`) destruye el capital casi a cero (`0.01`). "
                "Usar **Kelly Fraccional (0.25x con tope 2%)** y filtrar por sesgo público eleva el CLV a `+1.38%` y frena la caída."
            ),
            tech_md=(
                "Bajo errores de estimación $\\hat{p} \\neq p$, el criterio de Kelly completo $f^* = (\\hat{p} O - 1)/(O - 1)$ "
                "sobre-apuesta sistemáticamente (*overbetting*), convirtiendo la tasa geométrica de crecimiento en negativa. "
                "El escalado fraccional $0.25 f^*$ con tope del `2%` reduce el `Max Drawdown` de `99.99%` a `76.97%` y retiene "
                "`30.28` unidades frente a `2.83` de `Flat Stake 1%`."
            ),
            latex_formula=r"\text{CLV} = \left(\frac{p_{\text{close}}}{p_{\text{open}}} - 1\right)\times 100\%, \qquad f_{\text{frac}} = \min\!\left(0.25 \cdot \frac{\hat{p} O - 1}{O - 1},\; 0.02\right)",
        )

    if not strats_df.empty:
        tbl_s = pd.DataFrame({
            "Política de Capital": strats_df["strategy"],
            "Apuestas": strats_df["n_bets"].astype(int),
            "Capital Final (u)": strats_df["final_bankroll"].map(lambda v: f"{v:.2f}"),
            "Retorno (%)": strats_df["total_return_pct"].map(lambda v: f"{v:+.2f}%"),
            "Max Drawdown": strats_df["max_drawdown_pct"].map(lambda v: f"{v:.2f}%"),
            "Sharpe": strats_df["sharpe_ratio"].map(lambda v: f"{v:.3f}"),
            "Tasa Acierto": strats_df["hit_rate_pct"].map(lambda v: f"{v:.2f}%"),
            "CLV Medio": strats_df["mean_clv_pct"].map(lambda v: f"{v:+.3f}%"),
        })
        render_centered_table(tbl_s, max_chars=48, download_filename="backtest_politicas_kelly.csv", download_key="dl_kelly", theme=theme)
        render_table_legend(
            [
                ("Capital Final (u)", "Saldo final partiendo de 100 unidades"),
                ("Max Drawdown", "Peor caída porcentual desde un pico histórico del capital"),
                ("Sharpe", "Retorno ajustado por volatilidad de las apuestas"),
                ("CLV Medio", "Ventaja promedio obtenida contra la probabilidad justa al cierre de Pinnacle"),
            ],
            theme=theme,
        )


# ---------------------------------------------------------------------------
# View 6: Auditoría Forense de Errores y Documentación Técnica Viva
# ---------------------------------------------------------------------------
def render_view_forensics_docs(
    tables: dict[str, pd.DataFrame], summaries: dict[str, Any], theme: dict[str, str]
) -> None:
    diag = tables["diag"]
    err = summaries.get("p4", {}).get("error_diagnostics_summary", {})
    cold = err.get("cold_start_unk_audit", {})

    render_hero_banner(
        title="Auditoría Forense de Errores, Cold-Start (<UNK>) y Documentación Viva",
        subtitle=(
            "Transparencia total sobre dónde falló el modelo: Top-25 sorpresas históricas, clubes más subestimados/sobreestimados, "
            "resiliencia con recién ascendidos y acceso directo a los documentos técnicos del proyecto."
        ),
        badges=["Top-25 Upsets Auditados", "800 Clubes Evaluados", "Cold-Start <UNK> Cero Degradación"],
        theme=theme,
    )

    render_chart_header(
        conclusion_title="Los mayores errores son batacazos extremos donde el favorito dominó en xG pero cayó en el marcador",
        subtitle="Top-25 partidos con mayor Log-Loss individual de LightGBM Híbrido en Test 2024–2026 (ej. Bayern 1–2 Augsburg, xG_diff +1.06).",
        kicker="TOP-25 SORPRESAS (UPSETS)",
        theme=theme,
    )
    upsets = diag[diag["diagnostic_type"] == "upset_top25"].sort_values("individual_log_loss", ascending=False)
    tbl_u = pd.DataFrame({
        "Fecha": upsets["match_date"].astype(str).str[:10],
        "Liga": upsets["league_code"].astype(str),
        "Partido": upsets["home_team_name"].astype(str) + " vs " + upsets["away_team_name"].astype(str),
        "Marcador": upsets["home_goals"].astype(int).astype(str) + "–" + upsets["away_goals"].astype(int).astype(str) + " (" + upsets["ftr"].astype(str) + ")",
        "Prob. Favorito": (upsets["fav_prob"] * 100).map(lambda v: f"{v:.1f}%"),
        "Log-Loss": upsets["individual_log_loss"].map(lambda v: f"{v:.2f}"),
        "Dif. xG (H–A)": upsets["xg_diff"].map(lambda v: f"{v:+.2f}" if pd.notna(v) else "—"),
        "Top-3 Drivers SHAP": upsets["top3_shap_drivers"].astype(str),
    })
    render_centered_table(tbl_u, max_chars=40, download_filename="top25_upsets_2024_2026.csv", download_key="dl_upsets", theme=theme)
    render_table_legend(
        [
            ("Prob. Favorito", "Confianza pre-partido asignada al equipo favorito (%)"),
            ("Log-Loss", "Penalización individual sufrida por el modelo al ocurrir la sorpresa"),
            ("Dif. xG (H–A)", "Diferencia de goles esperados reales (positivo = local creó mejores ocasiones)"),
            ("Top-3 Drivers SHAP", "Principales señales que justificaban la predicción previa (hover para texto completo)"),
        ],
        theme=theme,
    )

    c1, c2 = st.columns(2)
    with c1:
        render_chart_header(
            conclusion_title="York (+31.0 pts) y Cruzeiro (+26.2 pts) lideran los subestimados; Tottenham (-26.2 pts) lidera las decepciones Top-5",
            subtitle="Diferencia acumulada entre puntos reales y puntos esperados por LightGBM Híbrido (2024–2026, >= 20 partidos).",
            kicker="RESIDUALES POR EQUIPO",
            theme=theme,
        )
        under = diag[diag["diagnostic_type"] == "team_underestimated_top15"].head(7)
        over = diag[diag["diagnostic_type"] == "team_overestimated_top15"].head(7)
        both = pd.concat([under, over], ignore_index=True).sort_values("pts_diff")
        fig_res = go.Figure(
            go.Bar(
                y=both["team_name"].astype(str) + " (" + both["league_code"].astype(str) + ")",
                x=both["pts_diff"],
                orientation="h",
                marker_color=[theme["home"] if v > 0 else theme["danger"] for v in both["pts_diff"]],
                text=[f"{v:+.1f}" for v in both["pts_diff"]],
                textposition="outside",
            )
        )
        fig_res.update_xaxes(title_text="Puntos Reales − Puntos Esperados (2024–2026)", showgrid=True)
        fig_res.update_yaxes(showgrid=False)
        apply_stadium_plotly_layout(fig_res, theme, height=390, show_legend=False)
        st.plotly_chart(fig_res, width="stretch")

    with c2:
        render_chart_header(
            conclusion_title="Cero degradación en Cold-Start: los 10 recién ascendidos (<UNK>) muestran menor Log-Loss que los clubes establecidos",
            subtitle="488 partidos Top-5 con clubes no vistos en Train (<= 2022) frente a 3,016 partidos de equipos establecidos.",
            kicker="AUDITORÍA COLD-START (<UNK>)",
            theme=theme,
        )
        cold_models = cold.get("models", {})
        c_rows = []
        for mkey, lbl in [
            ("lgbm_global_hybrid", "LightGBM Global Híbrido"),
            ("lgbm_top5_xg", "LightGBM Top-5 xG"),
            ("nn_top5_embeddings", "PyTorch HybridNet (<UNK>)"),
        ]:
            md = cold_models.get(mkey, {})
            c_rows.append({
                "Modelo": lbl,
                "LL Cold-Start (n=488)": f"{md.get('cold_start_unk', {}).get('log_loss', 0):.5f}",
                "LL Establecidos (n=3,016)": f"{md.get('established_teams', {}).get('log_loss', 0):.5f}",
                "Brecha (Cold–Est)": f"{md.get('log_loss_gap_cold_minus_est', 0):+.5f}",
                "Acc Cold-Start": f"{md.get('cold_start_unk', {}).get('accuracy', 0)*100:.2f}%",
            })
        render_centered_table(pd.DataFrame(c_rows), max_chars=36, theme=theme)
        render_table_legend(
            [
                ("LL Cold-Start", "Log-Loss en partidos con al menos 1 club ascendido no visto en entrenamiento"),
                ("Brecha (Cold–Est)", "Valores negativos indican mejor desempeño (menor error) en recién ascendidos"),
                ("Acc Cold-Start", "Porcentaje de acierto 1X2 en partidos con equipos <UNK>"),
            ],
            theme=theme,
        )
        render_callout_box(
            title="¿Por qué rinden tan bien los modelos con recién ascendidos?",
            body=(
                "Los clubes recién ascendidos suelen partir como claros no-favoritos, reduciendo la entropía del partido, "
                "y el índice <UNK> de PyTorch delega la predicción a las variables numéricas de Elo y forma sin colapsar."
            ),
            tone="home",
            theme=theme,
        )

    st.markdown("### Visor Integrado de Documentación Técnica")
    doc_options = {
        "Documentación Técnica Completa (docs/DOCUMENTACION_TECNICA_COMPLETA.md)": "DOCUMENTACION_TECNICA_COMPLETA.md",
        "Model Cards y Evaluación Out-of-Time (docs/MODEL_CARDS.md)": "MODEL_CARDS.md",
        "Arquitectura y Esquemas Parquet (docs/ARCHITECTURE.md)": "ARCHITECTURE.md",
        "Reporte de Auditoría de Datos Fase 0 (docs/DATA_AUDIT_REPORT.md)": "DATA_AUDIT_REPORT.md",
    }
    sel_doc_label = st.selectbox("Selecciona documento técnico a consultar:", list(doc_options.keys()), key="doc_viewer_sel")
    with st.expander(f"📄 Leer {sel_doc_label}", expanded=False):
        st.markdown(read_markdown_doc(doc_options[sel_doc_label], ASSET_CACHE_VERSION))


# ---------------------------------------------------------------------------
# Main App Shell
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="football-360-ml · Analytics Blueprint",
        page_icon="⚽",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = True

    with st.sidebar:
        st.markdown("## ⚽ football-360-ml")
        toggle_label = "☀️ Modo Claro" if st.session_state["dark_mode"] else "🌙 Modo Oscuro"
        if st.button(toggle_label, width="stretch", key="btn_theme_toggle"):
            st.session_state["dark_mode"] = not st.session_state["dark_mode"]
            st.rerun()

        st.markdown("---")
        selected_section = st.radio(
            "Navegación Pedagógica:",
            NAV_SECTIONS,
            index=0,
            key="sidebar_nav_radio",
        )
        st.markdown("---")
        st.caption(
            f"Tema: `{'Executive Stadium' if st.session_state['dark_mode'] else 'Editorial Pitch'}` · "
            f"Caché: `{ASSET_CACHE_VERSION}` · Servicio: `2.50 MB`"
        )

    theme = get_theme(bool(st.session_state["dark_mode"]))
    inject_blueprint_css(theme)

    tables = load_serving_tables(ASSET_CACHE_VERSION)
    summaries = load_json_summaries(ASSET_CACHE_VERSION)
    poisson_art = load_poisson_model(ASSET_CACHE_VERSION)

    if selected_section == NAV_SECTIONS[0]:
        render_view_guide(summaries, theme)
    elif selected_section == NAV_SECTIONS[1]:
        render_view_live_sim(tables, poisson_art, theme)
    elif selected_section == NAV_SECTIONS[2]:
        render_view_models_shap(tables, summaries, theme)
    elif selected_section == NAV_SECTIONS[3]:
        render_view_monte_carlo(tables, summaries, theme)
    elif selected_section == NAV_SECTIONS[4]:
        render_view_clv_kelly(tables, summaries, theme)
    elif selected_section == NAV_SECTIONS[5]:
        render_view_forensics_docs(tables, summaries, theme)

    render_footer_author(theme)


if __name__ == "__main__":
    main()
