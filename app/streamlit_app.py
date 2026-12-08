"""football-360-ml — Interactive Predictive & Tactical Analytics Platform (Streamlit v3.0).

Architecture Constraints Enforced:
- Loads ONLY lightweight serving Parquets (8.86 MB total across ML/Sim, Analytics 360 & Scouting v3.0),
  poisson_global.joblib (0.0017 MB), compact JSON summaries, and docs/*.md. Zero heavy ETL tables loaded.
- Versioned cache contract (ASSET_CACHE_VERSION = "v3.0.0") on all cached loaders.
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

ASSET_CACHE_VERSION = "v3.0.0"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
APP_ASSETS_DIR = PROJECT_ROOT / "app" / "assets"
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
    "7. Scouting Jugadores 1v1, Prime y Top-50",
    "8. Dinastías de Clubes (1993–2026) y 1v1",
    "9. Exigencia de Ligas y Termómetro de Fichajes",
    "10. Radar de Promesas Sub-23 (ML + SHAP)",
    "11. Compatibilidad de Fichajes y ADN de Ligas",
    "12. Laboratorio GOAT y Leyendas de Club",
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
def load_analytics_360_tables(cache_version: str) -> dict[str, pd.DataFrame]:
    """Load the 12 lightweight Phase 6/10/11 analytical Parquets with safe fallbacks."""
    _ = cache_version
    specs = {
        "player_seasons": "player_seasons_360.parquet",
        "player_career": "player_career_360.parquet",
        "player_transfers": "player_transfers_impact.parquet",
        "player_shot_dna": "player_shot_dna.parquet",
        "club_seasons": "club_seasons_360.parquet",
        "club_career": "club_career_360.parquet",
        "league_thresholds": "league_thresholds_360.parquet",
        "sub23_prospects": "sub23_prospects_360.parquet",
        "league_fit_matrix": "player_league_fit_matrix.parquet",
        "season_leaderboards": "season_leaderboards_360.parquet",
        "league_dna": "league_dna_360.parquet",
        "goat_goals": "goat_all_goals_360.parquet",
    }
    out: dict[str, pd.DataFrame] = {}
    for key, fname in specs.items():
        fpath = PROCESSED_DIR / fname
        out[key] = pd.read_parquet(fpath) if fpath.exists() else pd.DataFrame()
    return out


@st.cache_data(show_spinner=False)
def load_json_summaries(cache_version: str) -> dict[str, Any]:
    _ = cache_version
    out: dict[str, Any] = {}
    for key, fname in [
        ("p3", "phase3_metrics.json"),
        ("p4", "phase4_metrics.json"),
        ("p6", "phase6_metrics.json"),
        ("p11", "phase11_metrics.json"),
        ("shap", "shap_summary.json"),
        ("eda", "eda_hypotheses.json"),
    ]:
        fpath = APP_ASSETS_DIR / fname
        if not fpath.exists():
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
        title="football-360-ml v3.0 — Plataforma Predictiva, Scouting ML y Analítica Táctica",
        subtitle=(
            "Lakehouse unificado sobre 302,662 partidos históricos (1993–2026, 38 ligas), 55,090 jugadores catalogados "
            "y 542,462 disparos espaciales, integrando Elo Dinámico, Expected Goals (xG), LightGBM + PyTorch, "
            "Monte Carlo 10k, Predictor Sub-23 (Crack Score + SHAP), Compatibilidad Táctica y Laboratorio GOAT."
        ),
        badges=[
            "302,662 Partidos · 38 Ligas",
            "55,090 Jugadores · 542,462 Tiros",
            "Sub-23 ML ROC-AUC 0.847",
            "Huella Cloud 57.24 MB (<= 62 MB)",
        ],
        theme=theme,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Mejor Log-Loss Top-5", "0.9741", "vs. 0.9619 Cierre Pinnacle", "primary", "Menor es mejor (Uniforme = 1.0986)", theme)
    with c2:
        render_kpi_card("Sub-23 Crack ML", "0.847 AUC", "Spearman rho 0.591 (Test 2022)", "home", "Blind Test 2022 vs. picos reales 2023–2025", theme)
    with c3:
        render_kpi_card("Escala Lakehouse v3.0", "55,090 / 542k", "Jugadores · Tiros · 2,630 Goles GOAT", "model", "302,662 partidos, 33,223 temp.-jugador Top-5 (2014–2025) y 1,323 clubes", theme)
    with c4:
        render_kpi_card("Presupuesto Cloud", "57.24 MB", "UI servicio = 8.86 MB (12 vistas)", "away", "Peso combinado data/processed/ + models/ <= 62 MB", theme)

    col_chart, col_story = st.columns([1.85, 1.0])
    with col_chart:
        render_chart_header(
            conclusion_title="De 302,662 partidos y 55,090 jugadores a 12 vistas predictivas y de scouting sin fuga temporal",
            subtitle="Flujo arquitectónico v3.0 de 5 etapas con resolución determinista de conflictos (C1–C12) y presupuesto ligero de servicio.",
            kicker="ARQUITECTURA DE INGENIERÍA v3.0",
            theme=theme,
        )
        stages_x = [1, 2, 3, 4, 5]
        stages_y = [1, 1, 1, 1, 1]
        labels = [
            "1. Lakehouse v3.0<br><b>302,662 partidos</b><br>55,090 jugadores",
            "2. Features shift(1)<br><b>Elo + xG + Opta</b><br>0 fugas futuras",
            "3. Modelos ML/DL<br><b>LGBM + NN + U23</b><br>1.76 MB (6 modelos)",
            "4. Simulación & Fit<br><b>10k MC · 31.6k Fit</b><br>ADN 38 ligas + GOAT",
            "5. Producto UI v3<br><b>8.86 MB servicio</b><br>12 Vistas Duales",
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
        "Metodología Anti-Sesgo y Contexto Histórico 1992–2026 (docs/METODOLOGIA_Y_CONTEXTO_HISTORICO.md)": "METODOLOGIA_Y_CONTEXTO_HISTORICO.md",
        "Auditoría Forense v3.0 y Catálogo de Conflictos C1–C12 (docs/DATA_AUDIT_V3_CONFLICTS.md)": "DATA_AUDIT_V3_CONFLICTS.md",
        "Documentación Técnica Completa (docs/DOCUMENTACION_TECNICA_COMPLETA.md)": "DOCUMENTACION_TECNICA_COMPLETA.md",
        "Model Cards y Evaluación Out-of-Time (docs/MODEL_CARDS.md)": "MODEL_CARDS.md",
        "Arquitectura y Esquemas Parquet (docs/ARCHITECTURE.md)": "ARCHITECTURE.md",
        "Reporte de Auditoría de Datos Fase 0 (docs/DATA_AUDIT_REPORT.md)": "DATA_AUDIT_REPORT.md",
    }
    sel_doc_label = st.selectbox("Selecciona documento técnico a consultar:", list(doc_options.keys()), key="doc_viewer_sel")
    with st.expander(f"📄 Leer {sel_doc_label}", expanded=False):
        st.markdown(read_markdown_doc(doc_options[sel_doc_label], ASSET_CACHE_VERSION))


# ---------------------------------------------------------------------------
# View 7: Scouting Jugadores 1v1 y Prime (Top-5 EU 2017–2025)
# ---------------------------------------------------------------------------
def _build_player_label_maps(pc: pd.DataFrame) -> tuple[list[str], dict[str, int]]:
    """Build deterministic A->Z player labels disambiguating homonyms cleanly."""
    if pc.empty:
        return [], {}
    counts = pc["player"].value_counts()
    dup_names = set(counts[counts > 1].index)
    labels: list[str] = []
    label_to_id: dict[str, int] = {}
    for row in pc.itertuples(index=False):
        name = str(row.player)
        lbl = f"{name} ({row.last_team_name})" if name in dup_names else name
        if lbl in label_to_id:
            lbl = f"{name} ({row.last_team_name} · #{row.player_id})"
        label_to_id[lbl] = int(row.player_id)
        labels.append(lbl)
    labels.sort(key=lambda s: s.casefold())
    return labels, label_to_id


def _find_player_label(labels: list[str], target_name: str) -> str:
    for lbl in labels:
        if lbl == target_name:
            return lbl
    for lbl in labels:
        if target_name.lower() in lbl.lower():
            return lbl
    return labels[0] if labels else ""


def render_view_player_scouting(analytics: dict[str, pd.DataFrame], theme: dict[str, str]) -> None:
    render_hero_banner(
        title="Scouting de Jugadores 1v1, Detección de Prime y Rankings Top-50",
        subtitle=(
            "Compara 9,531 jugadores de las 5 grandes ligas europeas (2014–2025) mediante puntaje ponderado "
            "Opta + bayesiano, Z-Score por posición, doble segmentación de Prime, ADN de 542,462 tiros "
            "y rankings históricos Top-50 Global / Top-25 por posición."
        ),
        badges=["9,531 Jugadores", "33,223 Temporadas-Club", "542,462 Tiros Understat", "Top-50 Histórico 2014–2025"],
        theme=theme,
    )

    pc = analytics.get("player_career", pd.DataFrame())
    ps = analytics.get("player_seasons", pd.DataFrame())
    dna = analytics.get("player_shot_dna", pd.DataFrame())
    if pc.empty or ps.empty:
        st.warning("Tablas analíticas de jugadores no disponibles.")
        return

    labels, label_to_id = _build_player_label_maps(pc)
    none_option = "Ninguno (Modo Individual)"
    p2_options = [none_option] + labels

    default_p1 = _find_player_label(labels, "Lionel Messi")
    default_p2 = _find_player_label(labels, "Cristiano Ronaldo")
    if "scout_p1_label" not in st.session_state or st.session_state["scout_p1_label"] not in labels:
        st.session_state["scout_p1_label"] = default_p1
    if "scout_p2_label" not in st.session_state or st.session_state["scout_p2_label"] not in p2_options:
        st.session_state["scout_p2_label"] = default_p2

    st.markdown("**Duelos Rápidos en 1 Clic:**")
    qb1, qb2, qb3 = st.columns(3)
    with qb1:
        if st.button("⚡ Messi vs. Cristiano Ronaldo", width="stretch", key="btn_duel_1"):
            st.session_state["scout_p1_label"] = _find_player_label(labels, "Lionel Messi")
            st.session_state["scout_p2_label"] = _find_player_label(labels, "Cristiano Ronaldo")
    with qb2:
        if st.button("⚡ Mbappé vs. Haaland", width="stretch", key="btn_duel_2"):
            st.session_state["scout_p1_label"] = _find_player_label(labels, "Kylian Mbappe-Lottin")
            st.session_state["scout_p2_label"] = _find_player_label(labels, "Erling Haaland")
    with qb3:
        if st.button("⚡ Salah vs. Harry Kane", width="stretch", key="btn_duel_3"):
            st.session_state["scout_p1_label"] = _find_player_label(labels, "Mohamed Salah")
            st.session_state["scout_p2_label"] = _find_player_label(labels, "Harry Kane")

    s1, s2 = st.columns(2)
    with s1:
        sel_p1 = st.selectbox("Jugador A (A → Z):", labels, key="scout_p1_label")
    with s2:
        sel_p2 = st.selectbox("Comparar con Jugador B (Opcional):", p2_options, key="scout_p2_label")

    pid1 = label_to_id[sel_p1]
    row1 = pc[pc["player_id"] == pid1].iloc[0]
    has_p2 = sel_p2 != none_option and sel_p2 in label_to_id
    pid2 = label_to_id[sel_p2] if has_p2 else None
    row2 = pc[pc["player_id"] == pid2].iloc[0] if has_p2 else None

    name1 = str(row1["player"])
    name2 = str(row2["player"]) if row2 is not None else ""

    # Comparative KPI cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        d1 = f"vs. {name2}: {row2['career_avg_score']:.2f}" if row2 is not None else f"{row1['primary_position']} · {row1['last_team_name']}"
        render_kpi_card("Career Avg Score", f"{row1['career_avg_score']:.2f}", d1, "home", "Puntaje ponderado bayesiano medio de carrera", theme)
    with k2:
        d2 = f"vs. {name2}: {row2['peak_score']:.2f} ({int(row2['peak_season'])})" if row2 is not None else f"Club pico: {row1['peak_club_name']}"
        render_kpi_card("Pico Máximo y Año", f"{row1['peak_score']:.2f} ({int(row1['peak_season'])})", d2, "model", "Mejor campaña individual ponderada", theme)
    with k3:
        d3 = (
            f"vs. {name2}: {int(row2['galactico_seasons_count'])} Gal. / {int(row2['prime_seasons_count'])} Prime"
            if row2 is not None
            else f"{int(row1['seasons_played'])} temporadas analizadas"
        )
        render_kpi_card(
            "Galáctico / Prime Personal",
            f"{int(row1['galactico_seasons_count'])} / {int(row1['prime_seasons_count'])}",
            d3,
            "primary",
            "Temporadas Top-1% europeo (Galáctico) y picos propios (Z >= 1.0)",
            theme,
        )
    with k4:
        ga1 = int(row1["total_goals"]) + int(row1["total_assists"])
        d4 = (
            f"vs. {name2}: {int(row2['total_goals']) + int(row2['total_assists'])} ({int(row2['total_goals'])}G + {int(row2['total_assists'])}A)"
            if row2 is not None
            else f"{int(row1['total_goals'])} goles + {int(row1['total_assists'])} asistencias"
        )
        render_kpi_card("Goles + Asistencias", f"{ga1}", d4, "away", "Producción ofensiva acumulada Top-5 EU (2017–2025)", theme)

    # Chart 1: Career Timeline & Prime Detection + Dual Explainer (65/35)
    col_tl, col_exp = st.columns([1.85, 1.0])
    ps1 = ps[ps["player_id"] == pid1].sort_values("season_start_year")
    ps2 = ps[ps["player_id"] == pid2].sort_values("season_start_year") if has_p2 else pd.DataFrame()

    era_symbols = {
        "Prime Personal": "star",
        "Nivel Alto": "circle",
        "Regular": "square",
        "Temporada Baja": "x",
        "Muestra Insuficiente": "circle-open",
    }
    era_sizes = {
        "Prime Personal": 15,
        "Nivel Alto": 10,
        "Regular": 9,
        "Temporada Baja": 10,
        "Muestra Insuficiente": 7,
    }

    with col_tl:
        title_tl = (
            f"{name1} alcanza pico {row1['peak_score']:.2f} ({int(row1['peak_season'])}) frente a {name2} ({row2['peak_score']:.2f})"
            if row2 is not None
            else f"Trayectoria de {name1}: pico {row1['peak_score']:.2f} en {int(row1['peak_season'])} ({int(row1['prime_seasons_count'])} campañas Prime)"
        )
        render_chart_header(
            conclusion_title=title_tl,
            subtitle="Estrellas grandes indican temporadas en Prime Personal (Z >= 1.0 respecto a su propia media histórica).",
            kicker="GRÁFICO 1 · TIMELINE DE CARRERA Y PRIME",
            theme=theme,
        )
        fig_tl = go.Figure()
        fig_tl.add_trace(
            go.Scatter(
                x=ps1["season_start_year"],
                y=ps1["weighted_score"],
                mode="lines+markers",
                name=name1,
                line={"color": theme["home"], "width": 3},
                marker={
                    "size": [era_sizes.get(e, 9) for e in ps1["personal_era"]],
                    "symbol": [era_symbols.get(e, "circle") for e in ps1["personal_era"]],
                    "color": theme["home"],
                    "line": {"color": theme["bg_main"], "width": 1.5},
                },
                customdata=np.stack(
                    [ps1["team_name"], ps1["league_code"], ps1["goals"], ps1["assists"], ps1["personal_era"], ps1["global_tier"]],
                    axis=-1,
                ),
                hovertemplate=(
                    f"<b>{name1}</b> · Temp. %{{x}}<br>"
                    "Club: %{customdata[0]} (%{customdata[1]})<br>"
                    "Score: <b>%{y:.2f}</b> · G/A: %{customdata[2]}/%{customdata[3]}<br>"
                    "Era Personal: %{customdata[4]} · Tier: %{customdata[5]}<extra></extra>"
                ),
            )
        )
        if not ps2.empty:
            fig_tl.add_trace(
                go.Scatter(
                    x=ps2["season_start_year"],
                    y=ps2["weighted_score"],
                    mode="lines+markers",
                    name=name2,
                    line={"color": theme["away"], "width": 3, "dash": "dash"},
                    marker={
                        "size": [era_sizes.get(e, 9) for e in ps2["personal_era"]],
                        "symbol": [era_symbols.get(e, "circle") for e in ps2["personal_era"]],
                        "color": theme["away"],
                        "line": {"color": theme["bg_main"], "width": 1.5},
                    },
                    customdata=np.stack(
                        [ps2["team_name"], ps2["league_code"], ps2["goals"], ps2["assists"], ps2["personal_era"], ps2["global_tier"]],
                        axis=-1,
                    ),
                    hovertemplate=(
                        f"<b>{name2}</b> · Temp. %{{x}}<br>"
                        "Club: %{customdata[0]} (%{customdata[1]})<br>"
                        "Score: <b>%{y:.2f}</b> · G/A: %{customdata[2]}/%{customdata[3]}<br>"
                        "Era Personal: %{customdata[4]} · Tier: %{customdata[5]}<extra></extra>"
                    ),
                )
            )
        fig_tl.update_xaxes(title_text="Temporada (Año de Inicio)", dtick=1)
        fig_tl.update_yaxes(title_text="Football 360 Weighted Score")
        apply_stadium_plotly_layout(fig_tl, theme, height=380)
        st.plotly_chart(fig_tl, width="stretch")

    with col_exp:
        render_dual_explainer(
            simple_md=(
                "**No todos los goles ni todos los minutos valen lo mismo.** "
                "Un suplente que marca 2 goles en 90 minutos tendría un promedio inflado si no se suavizara. "
                "Por eso combinamos goles sin penal, asistencias y peligro generado (`npxG + xA`), ajustando "
                "por la fuerza de cada liga y aplicando un freno estadístico (`prior = 600 min`) que premia "
                "el rendimiento sostenido."
            ),
            tech_md=(
                "Pesos ESM/Elo de exigencia por liga: `E0 = 2.0000`, `I1 = 1.8884`, `SP1 = 1.8668`, `F1 = 1.8609`, "
                "`D1 = 1.8500`. Solo temporadas con `minutes >= 450` califican para **Prime Personal** ($Z \\ge 1.0$ "
                "sobre la trayectoria propia) y **Tier Global** (`Galáctico >= P99`, `Estrella P95–P99`)."
            ),
            latex_formula=(
                r"\text{Score}_{\text{bayes}} = \frac{m \cdot S_{90} + 600 \cdot \bar{S}_{\text{liga}}}{m + 600}, \quad "
                r"S_{90} = \left(4\,\text{NPG}_{90} + 2.5\,\text{A}_{90} + 2(\text{npxG}_{90}+\text{xA}_{90}) + 0.8\,\text{Chain}^+ - 0.5\,\text{Cards}_{90}\right)\frac{w_{\text{liga}}}{2}"
            ),
            code_snippet=(
                "weighted_score = (minutes * raw_score_90 + 600.0 * league_mean) / (minutes + 600.0)\n"
                "z_personal = (weighted_score - player_mean) / player_std  # Z >= 1.0 -> Prime Personal"
            ),
        )

    # Row 2: Radar 6D + Shot DNA
    col_rad, col_dna = st.columns(2)
    radar_axes = ["Goles (NPG)", "Asistencias", "Peligro (npxG)", "Creatividad (xA)", "Construcción", "Definición"]
    radar_cols = [
        "radar_goles",
        "radar_asistencias",
        "radar_peligro_npxg",
        "radar_creatividad_xa",
        "radar_construccion",
        "radar_definicion",
    ]
    with col_rad:
        render_chart_header(
            conclusion_title=f"Perfil multidimensional 6D: percentiles 0–100 de {name1}" + (f" vs. {name2}" if row2 is not None else ""),
            subtitle="Cada vértice representa el percentil histórico frente a todos los jugadores calificados (>= 450 min).",
            kicker="GRÁFICO 2 · RADAR COMPARATIVO 6D",
            theme=theme,
        )
        r1_vals = [float(row1[c]) for c in radar_cols]
        fig_rad = go.Figure()
        fig_rad.add_trace(
            go.Scatterpolar(
                r=r1_vals + [r1_vals[0]],
                theta=radar_axes + [radar_axes[0]],
                fill="toself",
                fillcolor="rgba(16, 185, 129, 0.22)",
                line={"color": theme["home"], "width": 2.5},
                name=name1,
            )
        )
        if row2 is not None:
            r2_vals = [float(row2[c]) for c in radar_cols]
            fig_rad.add_trace(
                go.Scatterpolar(
                    r=r2_vals + [r2_vals[0]],
                    theta=radar_axes + [radar_axes[0]],
                    fill="toself",
                    fillcolor="rgba(59, 130, 246, 0.20)",
                    line={"color": theme["away"], "width": 2.5},
                    name=name2,
                )
            )
        apply_stadium_plotly_layout(fig_rad, theme, height=390)
        st.plotly_chart(fig_rad, width="stretch")

    with col_dna:
        dna_players = dna[dna["entity_type"] == "player"] if not dna.empty else pd.DataFrame()
        d1_row = dna_players[dna_players["entity_id"] == str(pid1)]
        d2_row = dna_players[dna_players["entity_id"] == str(pid2)] if has_p2 else pd.DataFrame()

        eff_summary = ""
        if not d1_row.empty:
            r_d1 = d1_row.iloc[0]
            eff_summary = (
                f"{name1}: {int(r_d1['total_shots'])} tiros · xG/tiro {r_d1['avg_xg_per_shot']:.3f} · "
                f"Eficacia clínica {r_d1['clinical_efficiency']:+.2f} goles"
            )
            if not d2_row.empty:
                r_d2 = d2_row.iloc[0]
                eff_summary += f" | {name2}: {r_d2['clinical_efficiency']:+.2f} goles"

        render_chart_header(
            conclusion_title="ADN Espacial de Tiros: dónde y con qué eficacia rematan",
            subtitle=eff_summary or "Proporción de disparos en Área Chica, Área Penal y Fuera del Área.",
            kicker="GRÁFICO 3 · ADN DE DISPAROS (542,462 TIROS)",
            theme=theme,
        )
        zones = ["Área Chica (x >= 0.94)", "Área Penal (0.83–0.94)", "Fuera del Área (x < 0.83)"]
        fig_dna = go.Figure()
        if not d1_row.empty:
            r_d1 = d1_row.iloc[0]
            y1 = [float(r_d1["pct_six_yard_box"]) * 100, float(r_d1["pct_penalty_area"]) * 100, float(r_d1["pct_outside_box"]) * 100]
            fig_dna.add_trace(
                go.Bar(
                    x=zones,
                    y=y1,
                    name=name1,
                    marker_color=theme["home"],
                    text=[f"{v:.1f}%" for v in y1],
                    textposition="outside",
                )
            )
        if not d2_row.empty:
            r_d2 = d2_row.iloc[0]
            y2 = [float(r_d2["pct_six_yard_box"]) * 100, float(r_d2["pct_penalty_area"]) * 100, float(r_d2["pct_outside_box"]) * 100]
            fig_dna.add_trace(
                go.Bar(
                    x=zones,
                    y=y2,
                    name=name2,
                    marker_color=theme["away"],
                    text=[f"{v:.1f}%" for v in y2],
                    textposition="outside",
                )
            )
        fig_dna.update_layout(barmode="group")
        fig_dna.update_yaxes(title_text="% del Total de Tiros", range=[0, 100])
        apply_stadium_plotly_layout(fig_dna, theme, height=390)
        st.plotly_chart(fig_dna, width="stretch")

    st.markdown(f"### Historial Temporada a Temporada — {name1}")
    tbl_ps = ps1.sort_values("season_start_year", ascending=False)[
        [
            "season_start_year",
            "team_name",
            "league_code",
            "position",
            "minutes",
            "goals",
            "assists",
            "npxg",
            "xa",
            "weighted_score",
            "personal_era",
            "global_tier",
        ]
    ].copy()
    tbl_ps.columns = [
        "Temp.",
        "Club",
        "Liga",
        "Pos.",
        "Min.",
        "Goles",
        "Asist.",
        "npxG",
        "xA",
        "Score 360",
        "Prime Personal",
        "Tier Global",
    ]
    for c_num in ("npxG", "xA", "Score 360"):
        tbl_ps[c_num] = tbl_ps[c_num].map(lambda v: f"{float(v):.2f}")
    render_centered_table(
        tbl_ps,
        max_chars=28,
        download_filename="scouting_temporadas_jugador.csv",
        download_key="dl_scout_seasons",
        theme=theme,
    )
    render_table_legend(
        [
            ("Min.", "Minutos disputados en liga (>= 450 min requerido para clasificar Prime/Tier)"),
            ("npxG / xA", "Goles esperados sin penales y asistencias esperadas (Understat)"),
            ("Score 360", "Puntaje ponderado por exigencia de liga y suavizado bayesiano (prior 600 min)"),
            ("Prime Personal", "Z-score vs. trayectoria propia del jugador (Prime >= +1.0σ)"),
            ("Tier Global", "Percentil estacional en Top-5 EU (Galáctico >= P99, Estrella P95–P99)"),
        ],
        theme=theme,
    )

    # Rankings Históricos por Temporada (Top-50 Global / Top-25 por Posición)
    lb = analytics.get("season_leaderboards", pd.DataFrame())
    if not lb.empty:
        st.markdown("---")
        st.markdown("### Rankings Históricos por Temporada (Top-50 Global / Top-25 por Posición · 2014–2025)")
        lb_c1, lb_c2 = st.columns(2)
        lb_seasons = sorted(lb["season_start_year"].dropna().astype(int).unique().tolist(), reverse=True)
        with lb_c1:
            sel_lb_ssn = st.selectbox("Temporada (2014–2025):", lb_seasons, index=0, key="lb_season_sel")
        with lb_c2:
            sel_lb_pos = st.selectbox(
                "Posición (Top-50 Global o Top-25 por Puesto):",
                ["Todas (Top-50 Global)", "FW", "MF", "DF", "GK"],
                index=0,
                key="lb_pos_sel",
            )

        sub_lb = lb[lb["season_start_year"] == sel_lb_ssn].copy()
        if sel_lb_pos == "Todas (Top-50 Global)":
            sub_lb = sub_lb[sub_lb["is_top50_global"] == True].sort_values("season_rank_global").head(50)
            rank_col = "season_rank_global"
        else:
            sub_lb = (
                sub_lb[(sub_lb["primary_position"] == sel_lb_pos) & (sub_lb["is_top25_position"] == True)]
                .sort_values("season_rank_position")
                .head(25)
            )
            rank_col = "season_rank_position"

        tbl_lb = pd.DataFrame({
            "Rank": sub_lb[rank_col].astype(int),
            "Jugador": sub_lb["player"].astype(str),
            "Club": sub_lb["team_name"].astype(str),
            "Liga": sub_lb["league_code"].astype(str),
            "Pos.": sub_lb["primary_position"].astype(str),
            "Min.": sub_lb["minutes"].astype(int),
            "Goles NP": sub_lb["np_goals"].astype(int),
            "Asist.": sub_lb["assists"].astype(int),
            "npxG": sub_lb["npxg"].map(lambda v: f"{float(v):.2f}"),
            "xA": sub_lb["xa"].map(lambda v: f"{float(v):.2f}"),
            "Clutch": sub_lb["clutch_weighted_goals"].map(lambda v: f"{float(v):.2f}"),
            "Z-Score Opta": sub_lb["opta_adjusted_zscore"].map(lambda v: f"{float(v):+.2f}"),
            "Score 360": sub_lb["weighted_score"].map(lambda v: f"{float(v):.2f}"),
            "Valor (€M)": sub_lb["market_value_eur"].map(lambda v: f"€{float(v)/1e6:.1f}M" if pd.notna(v) else "—"),
            "Tier": sub_lb["global_tier"].astype(str),
        })
        render_centered_table(
            tbl_lb,
            max_chars=24,
            download_filename=f"ranking_top50_{sel_lb_ssn}_{sel_lb_pos[:4]}.csv",
            download_key=f"dl_lb_{sel_lb_ssn}_{sel_lb_pos[:4]}",
            theme=theme,
        )
        render_table_legend(
            [
                ("Rank", "Posición oficial en el Top-50 Global (por Weighted Score) o Top-25 de Puesto (por Z-Score Opta)"),
                ("Goles NP / npxG / xA", "Goles sin penalti, goles esperados sin penalti y asistencias esperadas"),
                ("Clutch", "Goles ponderados por importancia situacional (abrir/empatar marcador) y fuerza PPG del rival"),
                ("Z-Score Opta", "Z-Score estandarizado dentro de liga-temporada-posición multiplicado por factor Opta vs. Premier"),
                ("Valor (€M)", "Valoración histórica de mercado Transfermarkt en millones de euros para la temporada"),
            ],
            theme=theme,
        )


# ---------------------------------------------------------------------------
# View 8: Dinastías de Clubes (1993–2026) y 1v1
# ---------------------------------------------------------------------------
def _build_club_label_maps(cc: pd.DataFrame) -> tuple[list[str], dict[str, str]]:
    """Build deterministic A->Z club labels across all 1,323 clubs."""
    if cc.empty:
        return [], {}
    labels: list[str] = []
    label_to_id: dict[str, str] = {}
    for row in cc.itertuples(index=False):
        lbl = f"{row.team_name} ({row.primary_league})"
        if lbl in label_to_id:
            lbl = f"{row.team_name} ({row.primary_league} · {row.country_code})"
        label_to_id[lbl] = str(row.team_id)
        labels.append(lbl)
    labels.sort(key=lambda s: s.casefold())
    return labels, label_to_id


def _find_club_label(labels: list[str], label_to_id: dict[str, str], target_id: str) -> str:
    for lbl, tid in label_to_id.items():
        if tid == target_id:
            return lbl
    return labels[0] if labels else ""


def render_view_club_dynasties(analytics: dict[str, pd.DataFrame], theme: dict[str, str]) -> None:
    render_hero_banner(
        title="Dinastías Históricas de Clubes (1993–2026) y Comparador 1v1",
        subtitle=(
            "Explora 34 años de fútbol en 1,323 clubes de 38 ligas: curvas de Elo histórico, puntos por partido, "
            "títulos y detección automática de ciclos de 'Era Prime / Dinastía' frente a crisis o descensos."
        ),
        badges=["1,323 Clubes · 38 Ligas", "16,984 Club-Temporadas", "Elo Dinámico 1993–2026", "Clasificador de Eras"],
        theme=theme,
    )

    cc = analytics.get("club_career", pd.DataFrame())
    cs = analytics.get("club_seasons", pd.DataFrame())
    if cc.empty or cs.empty:
        st.warning("Tablas históricas de clubes no disponibles.")
        return

    labels, label_to_id = _build_club_label_maps(cc)
    none_option = "Ninguno (Modo Individual)"
    c2_options = [none_option] + labels

    def_c1 = _find_club_label(labels, label_to_id, "ENG_liverpool")
    def_c2 = _find_club_label(labels, label_to_id, "ENG_manchester_city")
    if "club_a_label" not in st.session_state or st.session_state["club_a_label"] not in labels:
        st.session_state["club_a_label"] = def_c1
    if "club_b_label" not in st.session_state or st.session_state["club_b_label"] not in c2_options:
        st.session_state["club_b_label"] = def_c2

    st.markdown("**Clásicos Rápidos en 1 Clic:**")
    cb1, cb2, cb3 = st.columns(3)
    with cb1:
        if st.button("🏟️ Liverpool vs. Man City", width="stretch", key="btn_club_1"):
            st.session_state["club_a_label"] = _find_club_label(labels, label_to_id, "ENG_liverpool")
            st.session_state["club_b_label"] = _find_club_label(labels, label_to_id, "ENG_manchester_city")
    with cb2:
        if st.button("🏟️ Real Madrid vs. Barcelona", width="stretch", key="btn_club_2"):
            st.session_state["club_a_label"] = _find_club_label(labels, label_to_id, "ESP_real_madrid")
            st.session_state["club_b_label"] = _find_club_label(labels, label_to_id, "ESP_barcelona")
    with cb3:
        if st.button("🏟️ Boca Juniors vs. River Plate", width="stretch", key="btn_club_3"):
            st.session_state["club_a_label"] = _find_club_label(labels, label_to_id, "ARG_boca_juniors")
            st.session_state["club_b_label"] = _find_club_label(labels, label_to_id, "ARG_river_plate")

    sc1, sc2, sc3 = st.columns([1.2, 1.2, 0.9])
    with sc1:
        sel_c1 = st.selectbox("Club A (A → Z):", labels, key="club_a_label")
    with sc2:
        sel_c2 = st.selectbox("Comparar con Club B (Opcional):", c2_options, key="club_b_label")
    with sc3:
        metric_mode = st.selectbox(
            "Métrica del gráfico:",
            ["Elo Cierre de Temporada", "Puntos por Partido (PPG)"],
            key="club_metric_sel",
        )

    tid1 = label_to_id[sel_c1]
    row1 = cc[cc["team_id"] == tid1].iloc[0]
    has_c2 = sel_c2 != none_option and sel_c2 in label_to_id
    tid2 = label_to_id[sel_c2] if has_c2 else None
    row2 = cc[cc["team_id"] == tid2].iloc[0] if has_c2 else None

    cname1 = str(row1["team_name"])
    cname2 = str(row2["team_name"]) if row2 is not None else ""

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        d1 = f"vs. {cname2}: {row2['peak_elo']:.1f} ({row2['peak_elo_date']})" if row2 is not None else f"Fecha pico: {row1['peak_elo_date']}"
        render_kpi_card("Peak Elo Histórico", f"{row1['peak_elo']:.1f}", d1, "home", "Máximo rating Elo pre-partido alcanzado (1993–2026)", theme)
    with k2:
        d2 = f"vs. {cname2}: {row2['all_time_ppg']:.2f} PPG" if row2 is not None else f"{int(row1['total_matches']):,} partidos totales"
        render_kpi_card("All-Time PPG", f"{row1['all_time_ppg']:.2f}", d2, "primary", "Puntos por partido acumulados en toda la base histórica", theme)
    with k3:
        d3 = f"vs. {cname2}: {int(row2['titles_or_first_place_count'])} títulos" if row2 is not None else f"Top-4 en {int(row1['top4_count'])} temporadas"
        render_kpi_card("Títulos / 1er Puesto", f"{int(row1['titles_or_first_place_count'])}", d3, "model", "Campañas completas finalizadas en posición #1 de su liga", theme)
    with k4:
        d4 = f"vs. {cname2}: {int(row2['prime_seasons_count'])} eras Prime" if row2 is not None else f"Mejor campaña: {int(row1['best_season'])} ({row1['best_season_ppg']:.2f} PPG)"
        render_kpi_card("Temporadas Era Prime", f"{int(row1['prime_seasons_count'])}", d4, "away", "Campañas clasificadas como 'Era Prime / Dinastia'", theme)

    col_ch, col_st = st.columns([1.85, 1.0])
    cs1 = cs[cs["team_id"] == tid1].sort_values("season_start_year")
    cs2 = cs[cs["team_id"] == tid2].sort_values("season_start_year") if has_c2 else pd.DataFrame()
    y_col = "elo_season_end" if metric_mode == "Elo Cierre de Temporada" else "ppg"
    y_label = "Elo Cierre de Temporada" if y_col == "elo_season_end" else "Puntos por Partido (PPG)"

    with col_ch:
        ch_title = (
            f"{cname1} (pico {row1['peak_elo']:.0f} Elo) vs. {cname2} (pico {row2['peak_elo']:.0f} Elo) en perspectiva 1993–2026"
            if row2 is not None
            else f"Ciclos competitivos de {cname1}: {int(row1['prime_seasons_count'])} campañas en Era Prime / Dinastía"
        )
        render_chart_header(
            conclusion_title=ch_title,
            subtitle="Las estrellas doradas destacan temporadas clasificadas como 'Era Prime / Dinastía' según Elo, tabla y percentil propio.",
            kicker="CURVA HISTÓRICA DE DINASTÍAS (1993–2026)",
            theme=theme,
        )
        fig_c = go.Figure()
        fig_c.add_trace(
            go.Scatter(
                x=cs1["season_start_year"],
                y=cs1[y_col],
                mode="lines+markers",
                name=cname1,
                line={"color": theme["home"], "width": 3},
                marker={
                    "size": [14 if e == "Era Prime / Dinastia" else 7 for e in cs1["club_era"]],
                    "symbol": ["star" if e == "Era Prime / Dinastia" else "circle" for e in cs1["club_era"]],
                    "color": [theme["model"] if e == "Era Prime / Dinastia" else theme["home"] for e in cs1["club_era"]],
                    "line": {"color": theme["bg_main"], "width": 1},
                },
                customdata=np.stack([cs1["league_code"], cs1["rank"], cs1["points"], cs1["ppg"], cs1["club_era"]], axis=-1),
                hovertemplate=(
                    f"<b>{cname1}</b> · Temp. %{{x}} (%{{customdata[0]}})<br>"
                    f"{y_label}: <b>%{{y:.2f}}</b><br>"
                    "Posición: #%{customdata[1]} · Puntos: %{customdata[2]} (PPG %{customdata[3]:.2f})<br>"
                    "Era: %{customdata[4]}<extra></extra>"
                ),
            )
        )
        if not cs2.empty:
            fig_c.add_trace(
                go.Scatter(
                    x=cs2["season_start_year"],
                    y=cs2[y_col],
                    mode="lines+markers",
                    name=cname2,
                    line={"color": theme["away"], "width": 3, "dash": "dash"},
                    marker={
                        "size": [14 if e == "Era Prime / Dinastia" else 7 for e in cs2["club_era"]],
                        "symbol": ["star" if e == "Era Prime / Dinastia" else "circle" for e in cs2["club_era"]],
                        "color": [theme["model"] if e == "Era Prime / Dinastia" else theme["away"] for e in cs2["club_era"]],
                        "line": {"color": theme["bg_main"], "width": 1},
                    },
                    customdata=np.stack([cs2["league_code"], cs2["rank"], cs2["points"], cs2["ppg"], cs2["club_era"]], axis=-1),
                    hovertemplate=(
                        f"<b>{cname2}</b> · Temp. %{{x}} (%{{customdata[0]}})<br>"
                        f"{y_label}: <b>%{{y:.2f}}</b><br>"
                        "Posición: #%{customdata[1]} · Puntos: %{customdata[2]} (PPG %{customdata[3]:.2f})<br>"
                        "Era: %{customdata[4]}<extra></extra>"
                    ),
                )
            )
        fig_c.update_xaxes(title_text="Temporada (Año de Inicio)")
        fig_c.update_yaxes(title_text=y_label)
        apply_stadium_plotly_layout(fig_c, theme, height=400)
        st.plotly_chart(fig_c, width="stretch")

    with col_st:
        render_dual_explainer(
            simple_md=(
                "**Los grandes clubes viven ciclos de dominio y reconstrucción.** "
                "El puntaje **Elo** permite comparar la fuerza real de un equipo a través de décadas, "
                "mientras que el clasificador de **Era del Club** identifica cuándo una campaña estuvo en la cima "
                "tanto de su propia historia como de su liga (estrellas doradas)."
            ),
            tech_md=(
                "Cada temporada se evalúa mediante un índice compuesto $C = 0.5\\,P_{\\text{propio}}(\\text{PPG}) + "
                "0.5\\,P_{\\text{liga}}(\\text{rank})$. Una campaña es **Era Prime / Dinastia** si termina `#1`, "
                "o cumple $P_{\\text{liga}} \\ge 0.80 \\land P_{\\text{propio}} \\ge 0.70$, o $C \\ge 0.82$. "
                "Los 10 mayores picos Elo verificados incluyen Liverpool (`1979.1`, feb-2020), Bayern (`1959.1`, mar-2014) "
                "y Man City (`1946.8`, may-2019)."
            ),
            latex_formula=r"C_{c,t} = 0.5 \cdot \text{Pct}_{\text{hist}}(\text{PPG}_{c,t}) + 0.5 \cdot \left(1 - \frac{\text{rank}_{c,t} - 1}{N_{\text{liga}} - 1}\right)",
            code_snippet=(
                "is_prime = (rank == 1) | ((league_rank_pct >= 0.80) & (own_ppg_pct >= 0.70)) | (comp >= 0.82)"
            ),
        )

    st.markdown(f"### Historial de Temporadas — {cname1}")
    tbl_cs = cs1.sort_values("season_start_year", ascending=False)[
        [
            "season_start_year",
            "league_code",
            "rank",
            "matches_played",
            "wins",
            "draws",
            "losses",
            "gd",
            "points",
            "ppg",
            "elo_season_end",
            "club_era",
        ]
    ].copy()
    tbl_cs.columns = ["Temp.", "Liga", "Pos.", "PJ", "G", "E", "P", "DG", "Pts", "PPG", "Elo Cierre", "Era del Club"]
    tbl_cs["PPG"] = tbl_cs["PPG"].map(lambda v: f"{float(v):.2f}")
    tbl_cs["Elo Cierre"] = tbl_cs["Elo Cierre"].map(lambda v: f"{float(v):.1f}")
    render_centered_table(
        tbl_cs,
        max_chars=26,
        download_filename="historial_club_360.csv",
        download_key="dl_club_seasons",
        theme=theme,
    )
    render_table_legend(
        [
            ("Pos.", "Posición final reconstruida por puntos, diferencia de goles y goles a favor"),
            ("PJ / G / E / P", "Partidos jugados, ganados, empatados y perdidos"),
            ("DG / Pts / PPG", "Diferencia de goles, puntos totales y puntos por partido"),
            ("Elo Cierre", "Rating Elo dinámico al cierre de esa campaña"),
            ("Era del Club", "Segmentación automática: Era Prime / Dinastia, Competitivo / Copas, Media Tabla o Crisis / Descenso"),
        ],
        theme=theme,
    )


# ---------------------------------------------------------------------------
# View 9: Exigencia de Ligas (1993–2026) y Termómetro de Fichajes
# ---------------------------------------------------------------------------
def render_view_leagues_transfers(analytics: dict[str, pd.DataFrame], theme: dict[str, str]) -> None:
    render_hero_banner(
        title="Exigencia Histórica de Ligas y Termómetro de Fichajes",
        subtitle=(
            "Dos radares estratégicos en una sola vista: (A) cuántos puntos exige ser campeón, clasificar a Champions "
            "o salvarse del descenso en 38 ligas desde 1993; y (B) qué fichajes dispararon o desplomaron el rendimiento "
            "al cambiar de club o de liga."
        ),
        badges=["907 Temporadas Completas", "38 Ligas Globales", "3,120 Traspasos Auditados", "Delta Score + xG"],
        theme=theme,
    )

    lt = analytics.get("league_thresholds", pd.DataFrame())
    tr = analytics.get("player_transfers", pd.DataFrame())

    # ---- BLOCK A: League Thresholds ----
    st.markdown("### A. Exigencia Histórica por Liga (1993–2026)")
    if not lt.empty:
        avail_leagues = sorted(lt["league_code"].unique().tolist())
        preferred = [lg for lg in ["E0", "SP1", "D1", "I1", "F1", "ARG", "BRA", "N1", "P1"] if lg in avail_leagues]
        ordered_leagues = preferred + [lg for lg in avail_leagues if lg not in preferred]

        sel_lg = st.selectbox(
            "Selecciona liga para auditar sus umbrales históricos:",
            ordered_leagues,
            index=0,
            format_func=lambda c: LEAGUE_LABELS.get(c, c),
            key="th_league_sel",
        )
        sub_lt = lt[lt["league_code"] == sel_lg].sort_values("season_start_year")
        lg_name = LEAGUE_LABELS.get(sel_lg, sel_lg)
        peak_row = sub_lt.sort_values(["champion_points", "champion_ppg"], ascending=[False, False]).iloc[0]

        lk1, lk2, lk3, lk4 = st.columns(4)
        with lk1:
            render_kpi_card(
                "Récord Campeón",
                f"{int(peak_row['champion_points'])} pts",
                f"{peak_row['champion_team_name']} ({int(peak_row['season_start_year'])}, {int(peak_row['champion_losses'])}P)",
                "model",
                "Campaña con mayor puntaje histórico de campeón en esta liga",
                theme,
            )
        with lk2:
            render_kpi_card(
                "Media Campeón",
                f"{sub_lt['champion_points'].mean():.1f} pts",
                f"Derrotas prom.: {sub_lt['champion_losses'].mean():.1f}",
                "home",
                "Promedio de puntos y derrotas del campeón en temporadas completas",
                theme,
            )
        with lk3:
            render_kpi_card(
                "Corte Top-4 Promedio",
                f"{sub_lt['top4_cutoff_points'].mean():.1f} pts",
                f"Corte Top-6: {sub_lt['top6_cutoff_points'].mean():.1f} pts",
                "away",
                "Umbral histórico medio para zona Champions / copas internacionales",
                theme,
            )
        with lk4:
            render_kpi_card(
                "Salvación Promedio",
                f"{sub_lt['relegation_cutoff_points'].mean():.1f} pts",
                f"Dispersion σ: {sub_lt['competitiveness_index'].mean():.1f} pts",
                "danger",
                "Puntaje medio del último club salvado del descenso y desviación estándar de la tabla",
                theme,
            )

        col_lch, col_lexp = st.columns([1.85, 1.0])
        with col_lch:
            render_chart_header(
                conclusion_title=(
                    f"{lg_name}: el campeón promedia {sub_lt['champion_points'].mean():.1f} pts "
                    f"con récord de {int(peak_row['champion_points'])} pts ({peak_row['champion_team_name']} {int(peak_row['season_start_year'])})"
                ),
                subtitle="Evolución real de los cortes de Campeón, Top-4 y Salvación en cada campaña completa.",
                kicker="UMBRALES REALES DE LIGA (1993–2026)",
                theme=theme,
            )
            fig_lt = go.Figure()
            fig_lt.add_trace(
                go.Scatter(
                    x=sub_lt["season_start_year"],
                    y=sub_lt["champion_points"],
                    mode="lines+markers",
                    name="Puntos Campeón",
                    line={"color": theme["model"], "width": 3},
                    customdata=np.stack([sub_lt["champion_team_name"], sub_lt["champion_wins"], sub_lt["champion_losses"]], axis=-1),
                    hovertemplate=(
                        "Temp. %{x} · <b>%{customdata[0]}</b><br>"
                        "Campeón: <b>%{y} pts</b> (%{customdata[1]}G / %{customdata[2]}P)<extra></extra>"
                    ),
                )
            )
            fig_lt.add_trace(
                go.Scatter(
                    x=sub_lt["season_start_year"],
                    y=sub_lt["top4_cutoff_points"],
                    mode="lines+markers",
                    name="Corte Top-4 (Champions)",
                    line={"color": theme["home"], "width": 2.5},
                    hovertemplate="Temp. %{x} · Corte Top-4: <b>%{y} pts</b><extra></extra>",
                )
            )
            fig_lt.add_trace(
                go.Scatter(
                    x=sub_lt["season_start_year"],
                    y=sub_lt["relegation_cutoff_points"],
                    mode="lines+markers",
                    name="Corte Salvación Descenso",
                    line={"color": theme["danger"], "width": 2.5, "dash": "dot"},
                    hovertemplate="Temp. %{x} · Corte Salvación: <b>%{y} pts</b><extra></extra>",
                )
            )
            fig_lt.add_annotation(
                x=int(peak_row["season_start_year"]),
                y=int(peak_row["champion_points"]),
                text=f"Récord: {int(peak_row['champion_points'])} pts ({int(peak_row['champion_losses'])} derrotas)",
                showarrow=True,
                arrowhead=2,
                ay=-30,
            )
            fig_lt.update_xaxes(title_text="Temporada (Año de Inicio)")
            fig_lt.update_yaxes(title_text="Puntos Acumulados")
            apply_stadium_plotly_layout(fig_lt, theme, height=390)
            st.plotly_chart(fig_lt, width="stretch")

        with col_lexp:
            render_dual_explainer(
                simple_md=(
                    "**Ganar una liga hoy exige un margen de error mínimo.** "
                    "En torneos como Premier League, La Liga o Serie A se registraron campeones de **98 a 102 puntos** "
                    "con solo `1` o `2` derrotas en toda la temporada, elevando la brecha entre la élite y la zona "
                    "de descenso."
                ),
                tech_md=(
                    "Se incluyen únicamente campañas completas (`teams >= 8`, `median_matches >= 18`, `907` registros). "
                    "El **Índice de Competitividad** mide la desviación estándar poblacional $\\sigma_{\\text{pts}}$ de la tabla: "
                    "valores altos indican ligas polarizadas (súper-clubes vs. cola); valores bajos reflejan tablas comprimidas."
                ),
                latex_formula=r"\sigma_{\text{liga}, t} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (P_{i,t} - \bar{P}_t)^2}",
            )

    st.markdown("---")
    # ---- BLOCK B: Transfers Thermometer ----
    st.markdown("### B. Termómetro de Fichajes y Adaptación entre Ligas (Top-5 EU 2017–2025)")
    if not tr.empty:
        tr_filter = st.selectbox(
            "Filtrar tipo de traspaso:",
            ["Todos los Fichajes", "Solo Cambio de Liga", "Misma Liga"],
            key="tr_filter_sel",
        )
        sub_tr = tr[(tr["minutes_before"] >= 600) & (tr["minutes_after"] >= 600)].copy()
        if tr_filter == "Solo Cambio de Liga":
            sub_tr = sub_tr[sub_tr["is_league_change"] == True]
        elif tr_filter == "Misma Liga":
            sub_tr = sub_tr[sub_tr["is_league_change"] == False]
        if len(sub_tr) < 10:
            sub_tr = tr.copy()

        top_up = sub_tr.sort_values("score_delta", ascending=False).head(10)
        top_dn = sub_tr.sort_values("score_delta", ascending=True).head(10)
        div_df = pd.concat([top_dn, top_up], ignore_index=True).sort_values("score_delta", ascending=True)
        div_df["tr_label"] = (
            div_df["player"].astype(str)
            + " ("
            + div_df["from_team_name"].astype(str)
            + " → "
            + div_df["to_team_name"].astype(str)
            + ", "
            + div_df["to_season"].astype(str)
            + ")"
        )

        best_tr = top_up.iloc[0]
        worst_tr = top_dn.iloc[0]
        render_chart_header(
            conclusion_title=(
                f"Mayor salto: {best_tr['player']} ({best_tr['score_delta']:+.2f}) · "
                f"Mayor caída: {worst_tr['player']} ({worst_tr['score_delta']:+.2f})"
            ),
            subtitle="Top-10 mayores mejoras (verde) vs. Top-10 mayores caídas (rojo) en Weighted Score tras cambiar de club (>= 600 min antes y después).",
            kicker="TERMÓMETRO DE FICHAJES · DELTA SCORE 360",
            theme=theme,
        )
        bar_colors = [theme["home"] if float(v) >= 0 else theme["danger"] for v in div_df["score_delta"]]
        fig_tr = go.Figure(
            go.Bar(
                y=div_df["tr_label"],
                x=div_df["score_delta"],
                orientation="h",
                marker_color=bar_colors,
                text=[f"{float(v):+.2f}" for v in div_df["score_delta"]],
                textposition="outside",
                customdata=np.stack([div_df["score_before"], div_df["score_after"], div_df["from_league"], div_df["to_league"]], axis=-1),
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Ligas: %{customdata[2]} → %{customdata[3]}<br>"
                    "Score antes: %{customdata[0]:.2f} → después: %{customdata[1]:.2f}<br>"
                    "Delta: <b>%{x:+.2f}</b><extra></extra>"
                ),
            )
        )
        fig_tr.update_xaxes(title_text="Cambio en Football 360 Score (Después − Antes)")
        fig_tr.update_yaxes(title_text="")
        apply_stadium_plotly_layout(fig_tr, theme, height=540, show_legend=False)
        st.plotly_chart(fig_tr, width="stretch")

        tbl_tr = div_df.sort_values("score_delta", ascending=False)[
            [
                "player",
                "from_team_name",
                "to_team_name",
                "from_league",
                "to_league",
                "to_season",
                "score_before",
                "score_after",
                "score_delta",
                "goals90_delta",
                "xg90_delta",
            ]
        ].copy()
        tbl_tr.columns = [
            "Jugador",
            "Origen",
            "Destino",
            "Liga Orig.",
            "Liga Dest.",
            "Temp.",
            "Score Antes",
            "Score Desp.",
            "Delta Score",
            "Delta G/90",
            "Delta xG/90",
        ]
        for c_num in ("Score Antes", "Score Desp."):
            tbl_tr[c_num] = tbl_tr[c_num].map(lambda v: f"{float(v):.2f}")
        for c_num in ("Delta Score", "Delta G/90", "Delta xG/90"):
            tbl_tr[c_num] = tbl_tr[c_num].map(lambda v: f"{float(v):+.2f}")

        render_centered_table(
            tbl_tr,
            max_chars=26,
            download_filename="impacto_fichajes_360.csv",
            download_key="dl_transfers_360",
            theme=theme,
        )
        render_table_legend(
            [
                ("Score Antes / Desp.", "Football 360 Weighted Score en la temporada previa y posterior al fichaje"),
                ("Delta Score", "Variación neta de rendimiento ponderado (positivo = adaptación exitosa)"),
                ("Delta G/90 / Delta xG/90", "Cambio en goles reales y goles esperados por cada 90 minutos"),
            ],
            theme=theme,
        )


# ---------------------------------------------------------------------------
# View 10: Radar de Promesas Sub-23 (ML + SHAP)
# ---------------------------------------------------------------------------
def render_view_sub23_radar(
    analytics: dict[str, pd.DataFrame], summaries: dict[str, Any], theme: dict[str, str]
) -> None:
    render_hero_banner(
        title="Radar de Promesas Sub-23 — Predictor Supervisado LightGBM + SHAP",
        subtitle=(
            "Modelo Out-of-Time sin fuga temporal (Train <= 2020 · Val 2021 · Blind Test 2022 vs. picos reales 2023–2025) "
            "que proyecta el potencial de jugadores Sub-23 (>= 600 min) en escala Crack Score (0–100) y probabilidad calibrada de élite."
        ),
        badges=["ROC-AUC Test 0.847", "Spearman rho 0.591", "Calibración Isotónica", "SHAP TreeExplainer"],
        theme=theme,
    )

    df = analytics.get("sub23_prospects", pd.DataFrame())
    if df.empty:
        st.warning("Tabla de promesas Sub-23 no disponible.")
        return

    cohort_opts = ["Promesas en Vivo (2024–2025)", "Validación Ciega Histórica (2014–2022)"]
    pos_opts = ["Todas", "FW", "MF", "DF"]

    if "u23_cohort_sel" not in st.session_state or st.session_state["u23_cohort_sel"] not in cohort_opts:
        st.session_state["u23_cohort_sel"] = cohort_opts[0]
    if "u23_pos_sel" not in st.session_state or st.session_state["u23_pos_sel"] not in pos_opts:
        st.session_state["u23_pos_sel"] = "Todas"
    if "u23_highlight" not in st.session_state:
        st.session_state["u23_highlight"] = ["Lamine Yamal", "Arda Güler"]

    st.markdown("**Escenarios Rápidos de Scouting en 1 Clic:**")
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("⚡ Lamine Yamal vs. Arda Güler", width="stretch", key="btn_u23_1"):
            st.session_state["u23_cohort_sel"] = cohort_opts[0]
            st.session_state["u23_pos_sel"] = "Todas"
            st.session_state["u23_highlight"] = ["Lamine Yamal", "Arda Güler"]
    with b2:
        if st.button("⚡ Michael Olise vs. Bukayo Saka", width="stretch", key="btn_u23_2"):
            st.session_state["u23_cohort_sel"] = cohort_opts[0]
            st.session_state["u23_pos_sel"] = "Todas"
            st.session_state["u23_highlight"] = ["Michael Olise", "Bukayo Saka"]
    with b3:
        if st.button("⚡ Validación Histórica: Mbappé & Haaland", width="stretch", key="btn_u23_3"):
            st.session_state["u23_cohort_sel"] = cohort_opts[1]
            st.session_state["u23_pos_sel"] = "Todas"
            st.session_state["u23_highlight"] = ["Kylian Mbappe-Lottin", "Erling Haaland", "Jude Bellingham", "Vinícius Júnior"]

    f1, f2 = st.columns([1.4, 1.0])
    with f1:
        sel_cohort = st.selectbox("Cohorte de Evaluación:", cohort_opts, key="u23_cohort_sel")
    with f2:
        sel_pos = st.selectbox("Filtrar Posición:", pos_opts, key="u23_pos_sel")

    is_live = sel_cohort == cohort_opts[0]
    if is_live:
        sub = (
            df[df["season_start_year"].isin([2024, 2025])]
            .sort_values(["season_start_year", "crack_potential_score"], ascending=[False, False])
            .drop_duplicates(subset=["player_id"], keep="first")
            .copy()
        )
    else:
        sub = (
            df[df["season_start_year"] <= 2022]
            .sort_values(["crack_potential_score", "season_start_year"], ascending=[False, True])
            .drop_duplicates(subset=["player_id"], keep="first")
            .copy()
        )

    if sel_pos != "Todas":
        sub = sub[sub["primary_position"] == sel_pos].copy()

    sub = sub.sort_values("crack_potential_score", ascending=False).reset_index(drop=True)
    p11_ev = summaries.get("p11", {}).get("step1_sub23_potential", {}).get("blind_test_2022_evaluation", {})
    roc_val = p11_ev.get("classifier_lgbm_calibrated", {}).get("roc_auc", 0.8467)
    rho_val = p11_ev.get("regressor_lgbm", {}).get("spearman_rho", 0.5911)
    leader_row = sub.iloc[0] if not sub.empty else None

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("ROC-AUC Test 2022", f"{roc_val:.3f}", "vs. 0.755 Baseline Edad+Goles", "home", "Capacidad de detectar futuros cracks Élite en Test ciego", theme)
    with k2:
        render_kpi_card("Spearman rho (Pico)", f"{rho_val:.3f}", "MAE 0.624 vs. 0.779 Baseline", "primary", "Correlación de rango entre proyección y pico real t+1..t+3", theme)
    with k3:
        if leader_row is not None:
            render_kpi_card(
                "Líder de Cohorte",
                str(leader_row["player"]),
                f"Crack {float(leader_row['crack_potential_score']):.1f} · {float(leader_row['elite_breakout_prob'])*100:.1f}% Élite",
                "model",
                f"{leader_row['team_name']} ({leader_row['league_code']}) · {int(leader_row['age_in_season'])} años",
                theme,
            )
        else:
            render_kpi_card("Líder de Cohorte", "—", "Sin registros", "model", "", theme)
    with k4:
        render_kpi_card("Cohorte Evaluada", f"{len(sub):,}", sel_cohort, "away", "Jugadores únicos Sub-23 con >= 600 min en Top-5 EU", theme)

    col_chart, col_story = st.columns([1.85, 1.0])
    with col_chart:
        render_chart_header(
            conclusion_title=(
                "Los perfiles con alto Z-Score Opta y creación (xA/90, xGChain/90) concentran >85% de probabilidad Élite"
                if is_live
                else "El modelo proyectó en 2018–2020 los picos élite de Haaland (91.5), Foden, Pedri y Vinícius antes de su explosión"
            ),
            subtitle="Mapa de dispersión: Crack Potential Score (0–100) vs. Probabilidad Calibrada Élite (%), tamaño por minutos jugados.",
            kicker="RADAR SUB-23 · POTENCIAL VS. PROBABILIDAD CALIBRADA",
            theme=theme,
        )
        pos_colors = {"FW": theme["danger"], "MF": theme["primary"], "DF": theme["away"], "GK": theme["benchmark"]}
        fig_u23 = go.Figure()
        plot_df = sub.head(250).copy()
        highlights = set(st.session_state.get("u23_highlight", []))

        for pcode in ("FW", "MF", "DF", "GK"):
            psub = plot_df[plot_df["primary_position"] == pcode]
            if psub.empty:
                continue
            sizes = np.clip(psub["minutes"].astype(float) / 140.0, 7.0, 22.0)
            fig_u23.add_trace(
                go.Scatter(
                    x=psub["crack_potential_score"],
                    y=psub["elite_breakout_prob"] * 100.0,
                    mode="markers",
                    name=f"Posición {pcode}",
                    marker={
                        "size": sizes,
                        "color": pos_colors.get(pcode, theme["model"]),
                        "opacity": 0.78,
                        "line": {"color": theme["bg_main"], "width": 1.0},
                    },
                    customdata=np.stack(
                        [
                            psub["player"],
                            psub["team_name"],
                            psub["age_in_season"].astype(int),
                            psub["minutes"].astype(int),
                            psub["top3_shap_drivers"],
                        ],
                        axis=-1,
                    ),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> (%{customdata[1]}, %{customdata[2]}a)<br>"
                        "Crack Score: <b>%{x:.1f}</b> · Prob. Élite: <b>%{y:.1f}%</b><br>"
                        "Minutos: %{customdata[3]}<br>"
                        "SHAP: %{customdata[4]}<extra></extra>"
                    ),
                )
            )

        # Highlight selected preset players with crisp star callouts
        hl_df = sub[sub["player"].isin(highlights)].copy()
        if not hl_df.empty:
            fig_u23.add_trace(
                go.Scatter(
                    x=hl_df["crack_potential_score"],
                    y=hl_df["elite_breakout_prob"] * 100.0,
                    mode="markers+text",
                    name="Foco Seleccionado",
                    text=hl_df["player"],
                    textposition="top center",
                    marker={
                        "size": 16,
                        "symbol": "star",
                        "color": theme["model"],
                        "line": {"color": theme["text_primary"], "width": 1.5},
                    },
                    hoverinfo="skip",
                )
            )

        fig_u23.update_xaxes(title_text="Crack Potential Score (0–100)", range=[0, 105], showgrid=True)
        fig_u23.update_yaxes(title_text="Probabilidad Calibrada de Élite (%)", range=[0, 105], showgrid=True)
        apply_stadium_plotly_layout(fig_u23, theme, height=430, show_legend=True)
        st.plotly_chart(fig_u23, width="stretch")

    with col_story:
        render_dual_explainer(
            simple_md=(
                "En lugar de dejarnos llevar solo por los goles de un juvenil, el modelo evalúa **cuánto domina su posición "
                "respecto a rivales de la misma liga y edad**, si aporta a la creación (`xA`, `xGChain`) y qué tan rápido "
                "crece año contra año. Los puntos en la esquina superior derecha son promesas con perfil de **Estrella o Galáctico** "
                "en los próximos 3 años."
            ),
            tech_md=(
                "Split estrictamente cronológico sin fuga temporal: `Train` (`t <= 2020`, `3,192` filas), `Val / Calibración Isotónica` "
                "(`t == 2021`, `442` filas, `Brier 0.0726`) y `Blind Out-of-Time Test` (`t == 2022`, `431` filas evaluadas contra su "
                "pico real `2023–2025` con `>= 900 min`). Los jóvenes sin continuidad Top-5 se etiquetan `0` para eliminar sesgo de supervivencia."
            ),
            latex_formula=r"\text{Target}_{\text{reg}}(i,t) = \max_{s \in [t+1, t+3]} z^{\text{Opta}}_{i,s}, \qquad \hat{p}_{\text{élite}} = g_{\text{iso}}\!\left(f_{\text{LGBM}}(\mathbf{x}_{i,t})\right)",
        )

    st.markdown(f"### Top-25 Promesas Sub-23 — {sel_cohort}")
    top25 = sub.head(25).copy()
    tbl_dict: dict[str, Any] = {
        "Jugador": top25["player"].astype(str),
        "Temp.": top25["season_start_year"].astype(int),
        "Edad": top25["age_in_season"].astype(int),
        "Pos.": top25["primary_position"].astype(str),
        "Club": top25["team_name"].astype(str),
        "Liga": top25["league_code"].astype(str),
        "Min.": top25["minutes"].astype(int),
        "Crack Score": top25["crack_potential_score"].map(lambda v: f"{float(v):.1f}"),
        "Prob. Élite": (top25["elite_breakout_prob"] * 100.0).map(lambda v: f"{float(v):.1f}%"),
        "Top-3 Drivers SHAP": top25["top3_shap_drivers"].astype(str),
    }
    if not is_live:
        tbl_dict["Pico Real (t+1..t+3)"] = top25["future_peak_opta_zscore"].map(
            lambda v: f"{float(v):+.2f}σ" if pd.notna(v) else "Sin >=900m"
        )
    render_centered_table(
        pd.DataFrame(tbl_dict),
        max_chars=36,
        download_filename="promesas_sub23_top25.csv",
        download_key="dl_u23_top25",
        theme=theme,
    )
    render_table_legend(
        [
            ("Crack Score", "Proyección normalizada (0–100) del pico futuro de Z-Score Opta en horizonte t+1..t+3"),
            ("Prob. Élite", "Probabilidad calibrada isotónicamente de alcanzar nivel Estrella o Galáctico en los próximos 3 años"),
            ("Top-3 Drivers SHAP", "Principales factores individuales que impulsan o frenan la proyección del juvenil"),
        ],
        theme=theme,
    )


# ---------------------------------------------------------------------------
# View 11: Compatibilidad de Fichajes y ADN Táctico de Ligas
# ---------------------------------------------------------------------------
def render_view_league_fit_dna(
    analytics: dict[str, pd.DataFrame], summaries: dict[str, Any], theme: dict[str, str]
) -> None:
    render_hero_banner(
        title="Compatibilidad Táctica Jugador ↔ Liga Destino y ADN de Ligas (38 Ligas)",
        subtitle=(
            "Perfila el estilo táctico real de 38 ligas globales (Fricción Física, Ritmo/Intensidad, Solidez Táctica y Técnica/Posesión) "
            "y proyecta el encaje (League Fit Score 0–100) de 2,871 jugadores activos frente a 11 destinos estratégicos."
        ),
        badges=["38 Ligas ADN Táctico", "31,581 Evaluaciones Fit", "1,739 Traspasos Validados", "Spearman rho +0.652"],
        theme=theme,
    )

    ldna = analytics.get("league_dna", pd.DataFrame())
    fit_mat = analytics.get("league_fit_matrix", pd.DataFrame())

    # ---- BLOCK A: League Tactical DNA Radar ----
    st.markdown("### A. ADN Táctico de Ligas (4 Índices Normalizados 0–100 + Opta + HHI)")
    if not ldna.empty:
        recent_dna = (
            ldna[ldna["season_start_year"] >= 2023]
            .groupby("league_code", as_index=False)
            .agg(
                league_name=("league_name", "first"),
                opta_rating=("opta_rating", "mean"),
                hhi_normalized=("hhi_normalized", "mean"),
                physical_friction_index=("physical_friction_index", "mean"),
                pace_intensity_index=("pace_intensity_index", "mean"),
                tactical_defensive_index=("tactical_defensive_index", "mean"),
                technical_possession_index=("technical_possession_index", "mean"),
            )
            .sort_values("opta_rating", ascending=False)
            .reset_index(drop=True)
        )
        all_lgs = recent_dna["league_code"].tolist()
        default_lgs = [c for c in ("E0", "SP1", "BRA") if c in all_lgs]
        sel_lgs = st.multiselect(
            "Selecciona hasta 3 ligas para comparar su ADN Táctico:",
            options=all_lgs,
            default=default_lgs,
            max_selections=3,
            format_func=lambda c: f"{c} — {LEAGUE_LABELS.get(c, recent_dna.loc[recent_dna['league_code']==c, 'league_name'].iloc[0])}",
            key="dna_leagues_ms",
        )
        if not sel_lgs:
            sel_lgs = default_lgs[:1]

        sub_dna = recent_dna[recent_dna["league_code"].isin(sel_lgs)]
        kpi_cols = st.columns(max(len(sub_dna), 1))
        tones = ("home", "away", "model")
        for idx, row in enumerate(sub_dna.itertuples(index=False)):
            with kpi_cols[idx]:
                render_kpi_card(
                    f"Opta · {row.league_code}",
                    f"{float(row.opta_rating):.1f}",
                    f"HHI Competitividad: {float(row.hhi_normalized):.4f}",
                    tones[idx % 3],
                    f"{row.league_name} (menor HHI = mayor paridad por el título)",
                    theme,
                )

        col_rad, col_exp = st.columns([1.65, 1.0])
        with col_rad:
            render_chart_header(
                conclusion_title="Cada liga impone un ecosistema propio: Bundesliga y Premier lideran en ritmo, La Liga en técnica y Sudamérica en fricción",
                subtitle="Radar polar 4D (escala 0–100) combinando matches, xG/PPDA, FBRef 2023/24, Football Events y European Soccer DB.",
                kicker="ADN TÁCTICO COMPARADO (2023–2026)",
                theme=theme,
            )
            axes_lbl = ["Fricción Física", "Ritmo / Intensidad", "Solidez Táctica", "Técnica / Posesión", "Fricción Física"]
            rad_colors = [theme["home"], theme["away"], theme["model"]]
            fig_ldna = go.Figure()
            for idx, row in enumerate(sub_dna.itertuples(index=False)):
                vals = [
                    float(row.physical_friction_index),
                    float(row.pace_intensity_index),
                    float(row.tactical_defensive_index),
                    float(row.technical_possession_index),
                    float(row.physical_friction_index),
                ]
                fig_ldna.add_trace(
                    go.Scatterpolar(
                        r=vals,
                        theta=axes_lbl,
                        fill="toself",
                        opacity=0.35 if idx > 0 else 0.45,
                        name=f"{row.league_code} ({row.league_name})",
                        line={"color": rad_colors[idx % 3], "width": 2.5},
                    )
                )
            apply_stadium_plotly_layout(fig_ldna, theme, height=410, show_legend=True)
            st.plotly_chart(fig_ldna, width="stretch")

        with col_exp:
            render_dual_explainer(
                simple_md=(
                    "No basta saber si una liga es 'fuerte': importa **cómo se juega**. Un extremo técnico puede brillar en "
                    "una liga de alta posesión pero sufrir si salta a una liga con alta fricción física y transiciones rápidas. "
                    "El **Índice HHI** mide además si la liga es pareja o dominada por 1–2 clubes."
                ),
                tech_md=(
                    "Cada eje normaliza señales multi-fuente (faltas/tarjetas, `PPDA` invertido, `xGA`, `%` pases completados, "
                    "pases progresivos, regates y bloques) mediante escalado winsorizado `P2..P98` en `[0, 100]`. El índice "
                    "Herfindahl-Hirschman normalizado $\\text{HHI}_{\\text{norm}} \\in [0,1]$ corrige diferencias de 18 vs. 20 vs. 30 clubes."
                ),
                latex_formula=r"\text{HHI}_{\text{norm}} = \frac{\sum_{i=1}^{N} (p_i / P)^2 - 1/N}{1 - 1/N}",
            )

    # ---- BLOCK B: Player <-> Target League Simulator ----
    st.markdown("---")
    st.markdown("### B. Simulador de Compatibilidad Jugador ↔ Liga Destino (11 Ligas)")
    if not fit_mat.empty:
        p_names = sorted(fit_mat["player"].dropna().unique().tolist(), key=lambda s: s.casefold())
        default_fit_p = _find_player_label(p_names, "Erling Haaland")
        if "fit_player_sel" not in st.session_state or st.session_state["fit_player_sel"] not in p_names:
            st.session_state["fit_player_sel"] = default_fit_p

        st.markdown("**Simulaciones Rápidas en 1 Clic:**")
        fb1, fb2, fb3 = st.columns(3)
        with fb1:
            if st.button("⚡ Erling Haaland", width="stretch", key="btn_fit_1"):
                st.session_state["fit_player_sel"] = _find_player_label(p_names, "Erling Haaland")
        with fb2:
            if st.button("⚡ Harry Kane", width="stretch", key="btn_fit_2"):
                st.session_state["fit_player_sel"] = _find_player_label(p_names, "Harry Kane")
        with fb3:
            if st.button("⚡ Lamine Yamal", width="stretch", key="btn_fit_3"):
                st.session_state["fit_player_sel"] = _find_player_label(p_names, "Lamine Yamal")

        sel_fit_p = st.selectbox("Selecciona Jugador Activo (A → Z, >= 600 min en 2023–2025):", p_names, key="fit_player_sel")
        p_rows = fit_mat[fit_mat["player"] == sel_fit_p].sort_values("league_fit_score", ascending=True).copy()
        if not p_rows.empty:
            p_meta = p_rows.iloc[-1]
            best_dest = p_rows.iloc[-1]
            worst_dest = p_rows.iloc[0]

            val_m = summaries.get("p11", {}).get("step2_league_compatibility", {}).get("empirical_transfer_validation", {})
            rho_after = val_m.get("spearman_fit_vs_score_after", {}).get("rho", 0.6519)
            n_tr_val = val_m.get("inter_league_transfers_evaluated", 1739)

            col_bar, col_info = st.columns([1.8, 1.0])
            with col_bar:
                render_chart_header(
                    conclusion_title=(
                        f"{sel_fit_p} ({p_meta['current_team_name']} · {p_meta['origin_league']}): "
                        f"mejor encaje en {best_dest['target_league']} ({float(best_dest['league_fit_score']):.1f}/100)"
                    ),
                    subtitle=(
                        f"Verde = Encaje Óptimo (>=75) · Ámbar = Adaptación Moderada (55–74) · Rojo = Alto Riesgo (<55). "
                        f"Menor encaje: {worst_dest['target_league']} ({float(worst_dest['league_fit_score']):.1f})."
                    ),
                    kicker="SIMULADOR DE FICHAJE · LEAGUE FIT SCORE (0–100)",
                    theme=theme,
                )
                b_colors = [
                    theme["home"] if float(v) >= 75.0 else (theme["model"] if float(v) >= 55.0 else theme["danger"])
                    for v in p_rows["league_fit_score"]
                ]
                y_lbls = [
                    f"{r.target_league} · {r.target_league_name}" + (" ★ Actual" if r.is_current_league else "")
                    for r in p_rows.itertuples(index=False)
                ]
                fig_fit = go.Figure(
                    go.Bar(
                        y=y_lbls,
                        x=p_rows["league_fit_score"],
                        orientation="h",
                        marker_color=b_colors,
                        text=[f"{float(v):.1f}" for v in p_rows["league_fit_score"]],
                        textposition="outside",
                        customdata=np.stack(
                            [p_rows["tactical_similarity"], p_rows["opta_gap"], p_rows["delta_physical_friction"], p_rows["adaptation_risk_label"]],
                            axis=-1,
                        ),
                        hovertemplate=(
                            "<b>%{y}</b><br>"
                            "League Fit Score: <b>%{x:.1f}/100</b> (%{customdata[3]})<br>"
                            "Similitud Táctica: %{customdata[0]:.1f} · Brecha Opta: %{customdata[1]:+.1f}<br>"
                            "Salto Fricción Física: %{customdata[2]:+.1f}<extra></extra>"
                        ),
                    )
                )
                fig_fit.update_xaxes(title_text="League Fit Score (0–100)", range=[0, 108], showgrid=True)
                fig_fit.update_yaxes(showgrid=False)
                apply_stadium_plotly_layout(fig_fit, theme, height=420, show_legend=False)
                st.plotly_chart(fig_fit, width="stretch")

            with col_info:
                render_callout_box(
                    title=f"Validación Empírica ({n_tr_val:,} Traspasos Reales)",
                    body=(
                        f"Sobre {n_tr_val:,} cambios de liga reales (2014–2025, perfil pre-traspaso estricto), "
                        f"el League Fit Score correlaciona fuertemente con el rendimiento post-fichaje "
                        f"(Spearman rho = +{rho_after:.3f}, p < 1e-6): los fichajes de Encaje Óptimo (>= 75) "
                        f"promedian 2.35 de Score posterior frente a 0.73 en Alto Riesgo (< 55), y superan la "
                        f"expectativa ajustada por regresión a la media (+0.073 vs. -0.061)."
                    ),
                    tone="home",
                    theme=theme,
                )
                render_callout_box(
                    title=f"Perfil Táctico 4D de {sel_fit_p}",
                    body=(
                        f"Físico: {float(p_meta['player_physical_affinity']):.1f} · "
                        f"Ritmo/Transición: {float(p_meta['player_pace_transition_affinity']):.1f} · "
                        f"Área/Clutch: {float(p_meta['player_tactical_box_affinity']):.1f} · "
                        f"Técnica/Creación: {float(p_meta['player_technical_creativity_affinity']):.1f}"
                    ),
                    tone="primary",
                    theme=theme,
                )

            tbl_fit = p_rows.sort_values("league_fit_score", ascending=False)[
                [
                    "target_league", "target_league_name", "target_opta_rating",
                    "opta_gap", "delta_physical_friction", "tactical_similarity",
                    "league_fit_score", "adaptation_risk_label",
                ]
            ].copy()
            tbl_fit.columns = [
                "Liga", "Competición", "Opta Dest.", "Brecha Opta",
                "Salto Fricción", "Similitud Táctica", "League Fit", "Riesgo Adaptación",
            ]
            for c_f in ("Opta Dest.", "Similitud Táctica", "League Fit"):
                tbl_fit[c_f] = tbl_fit[c_f].map(lambda v: f"{float(v):.1f}")
            for c_s in ("Brecha Opta", "Salto Fricción"):
                tbl_fit[c_s] = tbl_fit[c_s].map(lambda v: f"{float(v):+.1f}")
            render_centered_table(
                tbl_fit,
                max_chars=28,
                download_filename="compatibilidad_liga_jugador.csv",
                download_key="dl_league_fit",
                theme=theme,
            )
            render_table_legend(
                [
                    ("Opta Dest. / Brecha Opta", "Rating Opta de la liga destino y salto de exigencia respecto a la liga actual"),
                    ("Salto Fricción", "Incremento de intensidad física (faltas/tarjetas/duelos) frente a la liga de origen"),
                    ("League Fit", "Índice compuesto 0–100: similitud táctica ajustada por salto Opta y choque físico"),
                    ("Riesgo Adaptación", "Encaje Óptimo (>=75), Adaptación Moderada (55–74), Alto Riesgo (<55)"),
                ],
                theme=theme,
            )


# ---------------------------------------------------------------------------
# View 12: Laboratorio GOAT y Leyendas de Club (2002–2026)
# ---------------------------------------------------------------------------
def render_view_goat_lab(analytics: dict[str, pd.DataFrame], theme: dict[str, str]) -> None:
    render_hero_banner(
        title="Laboratorio GOAT — 2,630 Goles Oficiales de Club (2002–2026)",
        subtitle=(
            "Auditoría gol a gol de Cristiano Ronaldo (824), Lionel Messi (800), Robert Lewandowski (629) y Neymar (377) "
            "con factor Opta por competición, detección de goles decisivos Clutch y limpieza estricta de penales y asistencias."
        ),
        badges=["2,630 Goles de Club", "2002–2026 Verificados", "Factor Opta Competitivo", "Análisis Clutch Exacto"],
        theme=theme,
    )

    goat = analytics.get("goat_goals", pd.DataFrame())
    if goat.empty:
        st.warning("Tabla del Laboratorio GOAT no disponible.")
        return

    all_players = ["Cristiano Ronaldo", "Lionel Messi", "Robert Lewandowski", "Neymar"]
    avail_players = [p for p in all_players if p in set(goat["player"].unique())]

    c_f1, c_f2 = st.columns([1.6, 1.0])
    with c_f1:
        sel_players = st.multiselect(
            "Jugadores a Comparar:",
            options=avail_players,
            default=avail_players,
            key="goat_players_ms",
        )
    with c_f2:
        comp_opts = ["Todas las Competiciones", "Ligas Domésticas", "UEFA Champions League", "Copas y Supercopas"]
        sel_comp = st.selectbox("Tipo de Competición:", comp_opts, index=0, key="goat_comp_sel")

    if not sel_players:
        sel_players = avail_players[:2]

    sub = goat[goat["player"].isin(sel_players)].copy()
    league_codes = {"E0", "SP1", "D1", "I1", "F1", "BRA", "P1", "POL", "USA", "SAU", "POL2", "ESP3"}
    if sel_comp == "Ligas Domésticas":
        sub = sub[sub["competition_code"].isin(league_codes)].copy()
    elif sel_comp == "UEFA Champions League":
        sub = sub[sub["competition_code"] == "UCL"].copy()
    elif sel_comp == "Copas y Supercopas":
        sub = sub[~sub["competition_code"].isin(league_codes | {"UCL"})].copy()

    tot_g = len(sub)
    clutch_g = int(sub["is_clutch_goal"].sum()) if tot_g > 0 else 0
    np_pct = (1.0 - float(sub["is_penalty"].mean())) * 100.0 if tot_g > 0 else 0.0
    avg_opta = float(sub["opta_league_factor"].mean()) if tot_g > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Goles Club Totales", f"{tot_g:,}", sel_comp, "home", "Goles oficiales de club filtrados (2002–2026)", theme)
    with k2:
        clutch_pct = (clutch_g / max(tot_g, 1)) * 100.0
        render_kpi_card("Goles Decisivos Clutch", f"{clutch_g:,}", f"{clutch_pct:.1f}% del total", "model", "Abrir marcador (1–0), empatar o romper empate", theme)
    with k3:
        render_kpi_card("% Goles Sin Penal", f"{np_pct:.1f}%", f"{tot_g - int(sub['is_penalty'].sum()):,} en juego abierto", "primary", "Excluye lanzamientos de penal para aislar producción abierta", theme)
    with k4:
        render_kpi_card("Factor Opta Promedio", f"{avg_opta:.4f}", "Premier = 1.000 · UCL = 1.050", "away", "Exigencia competitiva media de los torneos donde anotaron", theme)

    p_colors = {
        "Cristiano Ronaldo": theme["danger"],
        "Lionel Messi": theme["away"],
        "Robert Lewandowski": theme["home"],
        "Neymar": theme["model"],
    }

    # Chart 1: Cumulative Goals Evolution (2002-2026) + Dual Explainer
    col_ts, col_exp = st.columns([1.85, 1.0])
    with col_ts:
        render_chart_header(
            conclusion_title="Carrera acumulada de clubes (2002–2026): Cristiano Ronaldo (824) y Messi (800) sostienen dos décadas de producción histórica",
            subtitle=f"Evolución acumulada por temporada de goles oficiales de club ({sel_comp}).",
            kicker="EVOLUCIÓN ACUMULADA · 2002–2026",
            theme=theme,
        )
        fig_goat_ts = go.Figure()
        if not sub.empty:
            by_ps = (
                sub.groupby(["player", "season_start_year"], as_index=False)
                .size()
                .rename(columns={"size": "goals"})
                .sort_values(["player", "season_start_year"])
            )
            by_ps["cum_goals"] = by_ps.groupby("player")["goals"].cumsum()
            for pname in sel_players:
                psub = by_ps[by_ps["player"] == pname]
                if psub.empty:
                    continue
                fig_goat_ts.add_trace(
                    go.Scatter(
                        x=psub["season_start_year"],
                        y=psub["cum_goals"],
                        mode="lines+markers",
                        name=pname,
                        line={"color": p_colors.get(pname, theme["primary"]), "width": 3},
                        marker={"size": 6},
                        customdata=psub["goals"],
                        hovertemplate=(
                            f"<b>{pname}</b><br>"
                            "Temporada: %{x}<br>"
                            "Goles en temporada: %{customdata}<br>"
                            "Acumulado: <b>%{y}</b><extra></extra>"
                        ),
                    )
                )
        fig_goat_ts.update_xaxes(title_text="Temporada (Año de Inicio)", showgrid=False)
        fig_goat_ts.update_yaxes(title_text="Goles Oficiales de Club Acumulados", showgrid=True)
        apply_stadium_plotly_layout(fig_goat_ts, theme, height=400, show_legend=True)
        st.plotly_chart(fig_goat_ts, width="stretch")

    with col_exp:
        render_dual_explainer(
            simple_md=(
                "Comparar solo el total bruto de goles esconde **dónde** y **cuándo** se marcaron. "
                "Aquí separamos los goles que realmente abrieron el marcador o empataron un partido (**Clutch**), "
                "los penales, y ponderamos cada torneo según su dificultad real (**Opta Power Ranking**)."
            ),
            tech_md=(
                "Dataset consolidado tras resolver el Conflicto `C8`: reconstrucción de `season_label` desde `Date` "
                "(eliminando la corrupción Excel `'Dec-13'`), limpieza de `844` marcadores falsos de asistencia "
                "(`'Not Applicable'`/`'Not reported'` -> `NULL`) y clasificación exacta del marcador `When Scored` respetando localía `H/A`."
            ),
            latex_formula=r"V_{\text{gol}} = \text{OptaFactor}(\text{comp}) \times \begin{cases} 1.35 & \text{si Clutch (abrir/empatar)} \\ 1.00 & \text{resto} \end{cases}",
        )

    # Chart 2: Clutch vs Non-Clutch & Penalties Comparison
    render_chart_header(
        conclusion_title="Desglose de calidad goleadora: goles Clutch decisivos, juego abierto y penales por leyenda",
        subtitle="Separación explícita entre goles Clutch sin penal, otros goles sin penal y penales convertidos.",
        kicker="PERFIL CLUTCH Y PENALES",
        theme=theme,
    )
    fig_goat_clutch = go.Figure()
    summary_rows = []
    if not sub.empty:
        for pname in sel_players:
            psub = sub[sub["player"] == pname]
            if psub.empty:
                continue
            g_tot = len(psub)
            g_pen = int(psub["is_penalty"].sum())
            g_cl_np = int(((psub["is_clutch_goal"]) & (~psub["is_penalty"])).sum())
            g_oth_np = g_tot - g_pen - g_cl_np
            summary_rows.append({
                "Jugador": pname,
                "Goles": g_tot,
                "Clutch Total": int(psub["is_clutch_goal"].sum()),
                "% Clutch": f"{psub['is_clutch_goal'].mean()*100:.1f}%",
                "Sin Penal": g_tot - g_pen,
                "Penales": g_pen,
                "Asistidos": int(psub["is_assisted"].sum()),
                "Factor Opta": f"{psub['opta_league_factor'].mean():.4f}",
                "Valor Ponderado": f"{psub['clutch_weighted_value'].sum():.1f}",
                "_cl_np": g_cl_np,
                "_oth_np": g_oth_np,
                "_pen": g_pen,
            })

    if summary_rows:
        s_df = pd.DataFrame(summary_rows)
        fig_goat_clutch.add_trace(
            go.Bar(x=s_df["Jugador"], y=s_df["_cl_np"], name="Clutch Sin Penal", marker_color=theme["home"], text=s_df["_cl_np"], textposition="inside")
        )
        fig_goat_clutch.add_trace(
            go.Bar(x=s_df["Jugador"], y=s_df["_oth_np"], name="Juego Abierto (Resto)", marker_color=theme["away"], text=s_df["_oth_np"], textposition="inside")
        )
        fig_goat_clutch.add_trace(
            go.Bar(x=s_df["Jugador"], y=s_df["_pen"], name="Penales", marker_color=theme["model"], text=s_df["_pen"], textposition="inside")
        )
        fig_goat_clutch.update_layout(barmode="stack")
    fig_goat_clutch.update_yaxes(title_text="Goles Oficiales de Club", showgrid=True)
    fig_goat_clutch.update_xaxes(showgrid=False)
    apply_stadium_plotly_layout(fig_goat_clutch, theme, height=380, show_legend=True)
    st.plotly_chart(fig_goat_clutch, width="stretch")

    if summary_rows:
        show_df = pd.DataFrame(summary_rows).drop(columns=["_cl_np", "_oth_np", "_pen"])
        render_centered_table(
            show_df,
            max_chars=26,
            download_filename="laboratorio_goat_resumen.csv",
            download_key="dl_goat_summary",
            theme=theme,
        )
        render_table_legend(
            [
                ("Clutch Total", "Goles que abren el marcador (1–0), empatan o ponen en ventaja a su equipo"),
                ("Sin Penal / Penales", "Separación obligatoria entre producción en juego abierto y tiros desde los 11 metros"),
                ("Asistidos", "Goles con asistente real verificado (tras limpiar 'Not Applicable' y 'Not reported')"),
                ("Valor Ponderado", "Suma de goles multiplicados por Factor Opta del torneo y bonificación Clutch (1.35x)"),
            ],
            theme=theme,
        )


# ---------------------------------------------------------------------------
# Main App Shell
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="football-360-ml v3.0 · Analytics Blueprint",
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
            f"Caché: `{ASSET_CACHE_VERSION}` · Servicio: `8.86 MB`"
        )

    theme = get_theme(bool(st.session_state["dark_mode"]))
    inject_blueprint_css(theme)

    tables = load_serving_tables(ASSET_CACHE_VERSION)
    analytics = load_analytics_360_tables(ASSET_CACHE_VERSION)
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
    elif selected_section == NAV_SECTIONS[6]:
        render_view_player_scouting(analytics, theme)
    elif selected_section == NAV_SECTIONS[7]:
        render_view_club_dynasties(analytics, theme)
    elif selected_section == NAV_SECTIONS[8]:
        render_view_leagues_transfers(analytics, theme)
    elif selected_section == NAV_SECTIONS[9]:
        render_view_sub23_radar(analytics, summaries, theme)
    elif selected_section == NAV_SECTIONS[10]:
        render_view_league_fit_dna(analytics, summaries, theme)
    elif selected_section == NAV_SECTIONS[11]:
        render_view_goat_lab(analytics, theme)

    render_footer_author(theme)


if __name__ == "__main__":
    main()
