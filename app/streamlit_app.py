"""football-360-ml — Interactive Predictive, Scouting & Longitudinal Analytics Platform (Streamlit v4.0).

Architecture Constraints Enforced:
- Loads ONLY lightweight serving Parquets (10.57 MB total < 14 MB runtime budget),
  poisson_global.joblib (0.0017 MB), app/assets/*.json, and docs/*.md. Zero heavy ETL tables loaded.
- Versioned cache contract (ASSET_CACHE_VERSION = "v4.0.0") on all cached loaders.
- 14-View Pedagogical Funnel (Descriptivo -> Diagnóstico -> Predictivo -> Prescriptivo y Auditoría).
- Cloud-portable paths via Path(__file__).resolve().parents[1].
- Executive Stadium (Dark) / Editorial Pitch (Light) dual theme with 100% AST parity on
  apply_stadium_plotly_layout(fig, theme, height=...) across 2D, 3D, Polar, Surface & Ternary charts.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
for _p in (str(ROOT_DIR), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm, poisson

PROJECT_ROOT = ROOT_DIR

try:
    import app.ui_theme as _ui_theme_mod

    if not hasattr(_ui_theme_mod, "tr") or not hasattr(_ui_theme_mod, "render_chart_guide") or not hasattr(_ui_theme_mod, "add_top5_outlier_labels"):
        _ui_theme_mod = importlib.reload(_ui_theme_mod)
    from app.ui_theme import (
        add_top5_outlier_labels,
        apply_stadium_plotly_layout,
        get_theme,
        inject_blueprint_css,
        render_callout_box,
        render_centered_table,
        render_chart_guide,
        render_chart_header,
        render_dual_explainer,
        render_footer_author,
        render_hero_banner,
        render_html,
        render_kpi_card,
        render_table_legend,
        tr,
    )
except ImportError:
    import ui_theme as _ui_theme_mod

    if not hasattr(_ui_theme_mod, "tr") or not hasattr(_ui_theme_mod, "render_chart_guide") or not hasattr(_ui_theme_mod, "add_top5_outlier_labels"):
        _ui_theme_mod = importlib.reload(_ui_theme_mod)
    from ui_theme import (
        add_top5_outlier_labels,
        apply_stadium_plotly_layout,
        get_theme,
        inject_blueprint_css,
        render_callout_box,
        render_centered_table,
        render_chart_guide,
        render_chart_header,
        render_dual_explainer,
        render_footer_author,
        render_hero_banner,
        render_html,
        render_kpi_card,
        render_table_legend,
        tr,
    )

try:
    import app.views_v4_explore as _v4_explore_mod

    if not hasattr(_v4_explore_mod, "render_view_player_360"):
        _v4_explore_mod = importlib.reload(_v4_explore_mod)
    from app.views_v4_explore import (
        ARCHETYPE_PALETTE,
        DISPLAY_NAME_MAP,
        render_view_club_360,
        render_view_clustering_ml,
        render_view_goat_longevity,
        render_view_league_dna_galton,
        render_view_player_360,
        render_view_rankings_tiers,
        render_view_youth_development,
    )
except ImportError:
    import views_v4_explore as _v4_explore_mod

    if not hasattr(_v4_explore_mod, "render_view_player_360"):
        _v4_explore_mod = importlib.reload(_v4_explore_mod)
    from views_v4_explore import (
        ARCHETYPE_PALETTE,
        DISPLAY_NAME_MAP,
        render_view_club_360,
        render_view_clustering_ml,
        render_view_goat_longevity,
        render_view_league_dna_galton,
        render_view_player_360,
        render_view_rankings_tiers,
        render_view_youth_development,
    )

try:
    import app.views_v5_addons as _v5_addons_mod

    if not hasattr(_v5_addons_mod, "render_cyclical_corroboration_block"):
        _v5_addons_mod = importlib.reload(_v5_addons_mod)
    from app.views_v5_addons import render_cyclical_corroboration_block, tx
except ImportError:
    import views_v5_addons as _v5_addons_mod

    if not hasattr(_v5_addons_mod, "render_cyclical_corroboration_block"):
        _v5_addons_mod = importlib.reload(_v5_addons_mod)
    from views_v5_addons import render_cyclical_corroboration_block, tx

try:
    import app.views_v6_live as _v6_live_mod

    if not hasattr(_v6_live_mod, "render_view_live_radar_v6"):
        _v6_live_mod = importlib.reload(_v6_live_mod)
    from app.views_v6_live import render_view_live_radar_v6
except ImportError:
    import views_v6_live as _v6_live_mod

    if not hasattr(_v6_live_mod, "render_view_live_radar_v6"):
        _v6_live_mod = importlib.reload(_v6_live_mod)
    from views_v6_live import render_view_live_radar_v6

ASSET_CACHE_VERSION = "v6.0.0"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
APP_ASSETS_DIR = PROJECT_ROOT / "app" / "assets"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"

NAV_SECTIONS = [
    # I. Exploración Descriptiva
    "1. Guía Ejecutiva y Arquitectura",
    "2. Perfil 360° de Jugador y Duelo 1v1",
    "3. Perfil 360° de Club y Dinastías (1993–2026)",
    "4. Rankings Top-20/25/50 y Tiers por Temporada",
    # II. Diagnóstico y Trayectorias
    "5. Mapa de Estilos y Clustering ML (2D y 3D)",
    "6. Desarrollo Juvenil (Youth-to-Prime) y Efecto Entorno",
    "7. Laboratorio GOAT: Longevidad vs. Chispazos",
    "8. ADN Táctico de Ligas, Exigencia y Regresión de Galton",
    # III. Modelos Predictivos
    "9. Radar de Promesas Sub-23 (Crack Score + SHAP)",
    "10. Compatibilidad de Fichajes (League Fit Score)",
    "11. Simulador de Partido en Vivo",
    "12. Laboratorio de Modelos ML y SHAP",
    "13. Radar de Próximos Partidos, Choque de Estilos y Estrellas 26/27",
    # IV. Prescriptivo y Auditoría
    "14. Simulador Monte Carlo (10k)",
    "15. Mercado (CLV), Riesgo Kelly y Auditoría Forense",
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
# Versioned Cached Loaders (ONLY 10.57 MB lightweight serving Parquets < 14 MB)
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
    """Load the 15 lightweight serving analytical Parquets (8.04 MB total)."""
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
        "youth_dev": "youth_development_360.parquet",
        "dev_lift": "club_league_development_lift_360.parquet",
        "goat_bench": "goat_era_benchmark_360.parquet",
        "duel_zones": "player_duel_zones_360.parquet",
        "resilience": "player_resilience_onoff_360.parquet",
    }
    out: dict[str, pd.DataFrame] = {}
    for key, fname in specs.items():
        fpath = PROCESSED_DIR / fname
        out[key] = pd.read_parquet(fpath) if fpath.exists() else pd.DataFrame()
    return out


@st.cache_data(show_spinner=False)
def load_v6_live_tables(cache_version: str) -> dict[str, pd.DataFrame]:
    """Load the 4 lightweight v6.0 live & tactical serving Parquets (~0.12 MB total)."""
    _ = cache_version
    specs = {
        "upcoming_preds": "live_upcoming_predictions.parquet",
        "tactical_4x4": "tactical_style_matchup_4x4.parquet",
        "stars_2627": "live_stars_tracker_2627.parquet",
        "recent_2627": "live_recent_results_2627.parquet",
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
        ("p14", "phase14_metrics.json"),
        ("p15", "phase15_metrics.json"),
        ("curves", "v4_cohort_curves.json"),
        ("cyclical", "v5_cyclical_forecast_audit.json"),
        ("shap", "shap_summary.json"),
        ("eda", "eda_hypotheses.json"),
        ("live_sync", "live_sync_status.json"),
        ("tactical_4x4", "tactical_matchup_summary.json"),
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


def _find_opt(options: list[str], needle: str, fallback: int = 0) -> str:
    low = needle.lower()
    for o in options:
        if low in o.lower():
            return o
    return options[min(fallback, len(options) - 1)] if options else ""


# ---------------------------------------------------------------------------
# View 1: Guía Ejecutiva y Arquitectura (v4.0 Embudo Pedagógico 14 Vistas)
# ---------------------------------------------------------------------------
def render_view_guide(summaries: dict[str, Any], theme: dict[str, str], lang: str = "es") -> None:
    _ = summaries
    render_hero_banner(
        title=tr("v1.hero_title", lang),
        subtitle=tr("v1.hero_sub", lang),
        badges=tr("v1.badges", lang),
        theme=theme,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(tr("v1.kpi1_lbl", lang), "0.9741", tr("v1.kpi1_delta", lang), "primary", tr("v1.kpi1_tip", lang), theme)
    with c2:
        render_kpi_card(tr("v1.kpi2_lbl", lang), "0.847 AUC", tr("v1.kpi2_delta", lang), "home", tr("v1.kpi2_tip", lang), theme)
    with c3:
        render_kpi_card(tr("v1.kpi3_lbl", lang), tr("v1.kpi3_val", lang), tr("v1.kpi3_delta", lang), "model", tr("v1.kpi3_tip", lang), theme)
    with c4:
        render_kpi_card(tr("v1.kpi4_lbl", lang), tr("v1.kpi4_val", lang), tr("v1.kpi4_delta", lang), "away", tr("v1.kpi4_tip", lang), theme)

    col_chart, col_story = st.columns([1.85, 1.0])
    with col_chart:
        render_chart_header(
            conclusion_title=tr("v1.arch_title", lang),
            subtitle=tr("v1.arch_sub", lang),
            kicker=tr("v1.arch_kicker", lang),
            theme=theme,
        )
        stages_x = [1, 2, 3, 4]
        stages_y = [1, 1, 1, 1]
        labels = [
            tx("<b>I. Descriptivo (V1–V4)</b><br>Universal 2002–26 · Rivales A–E<br>Zonas Choque · On-Off", "<b>I. Descriptive (V1–V4)</b><br>Universal 2002–26 · Tiers A–E<br>Clash Zones · On-Off", lang),
            tx("<b>II. Diagnóstico (V5–V8)</b><br>UMAP 2D/3D · Youth Lift<br>GOAT Dual · Galton", "<b>II. Diagnostic (V5–V8)</b><br>UMAP 2D/3D · Youth Lift<br>GOAT Dual · Galton", lang),
            tx("<b>III. Predictivo (V9–V13)</b><br>Sub-23 ML · League Fit<br>Radar Vivo 26/27 · 4×4", "<b>III. Predictive (V9–V13)</b><br>U-23 ML · League Fit<br>26/27 Live Radar · 4×4", lang),
            tx("<b>IV. Prescriptivo (V14–V15)</b><br>Monte Carlo 10k · Elo Cíclico<br>CLV · Kelly · Forense", "<b>IV. Prescriptive (V14–V15)</b><br>Monte Carlo 10k · Cyclical Elo<br>CLV · Kelly · Forensics", lang),
        ]
        fig_arch = go.Figure()
        fig_arch.add_trace(
            go.Scatter(
                x=stages_x,
                y=stages_y,
                mode="lines+markers+text",
                text=labels,
                textposition="top center",
                textfont={"color": theme["text_primary"], "size": 11},
                line={"color": theme["primary"], "width": 4},
                marker={
                    "size": 26,
                    "color": [theme["home"], theme["away"], theme["model"], theme["danger"]],
                    "line": {"color": theme["border"], "width": 2},
                },
                hoverinfo="skip",
            )
        )
        fig_arch.update_xaxes(visible=False, range=[0.4, 4.6])
        fig_arch.update_yaxes(visible=False, range=[0.6, 1.75])
        apply_stadium_plotly_layout(fig_arch, theme, height=340, show_legend=False)
        st.plotly_chart(fig_arch, width="stretch")
        render_chart_guide(
            why_chart=tr("v1.guide_why", lang),
            what_it_does=tr("v1.guide_what", lang),
            key_finding=tr("v1.guide_find", lang),
            theme=theme,
            lang=lang,
        )

    with col_story:
        render_dual_explainer(
            simple_md=tr("v1.simple_md", lang),
            tech_md=tr("v1.tech_md", lang),
            lang=lang,
        )

    funnel_tbl = pd.DataFrame(
        [
            {
                tx("Bloque", "Stage", lang): tx("I. Exploración Descriptiva", "I. Descriptive Exploration", lang),
                tx("Vistas", "Views", lang): "V1–V4",
                tx("Visualizaciones Estrella", "Key Visualizations", lang): tx("Universal 2002–26, Rivales A–E, Zonas Choque, Pizza Polar, 3D xG, Beeswarm", "Universal 2002–26, Tiers A–E, Clash Zones, Polar Pizza, 3D xG, Beeswarm", lang),
                tx("Pregunta Clave", "Key Question", lang): tx("¿Cómo rinde vs. cada clase rival y rol?", "How do they perform per tier & role?", lang),
            },
            {
                tx("Bloque", "Stage", lang): tx("II. Diagnóstico y Trayectorias", "II. Diagnostics & Trajectories", lang),
                tx("Vistas", "Views", lang): "V5–V8",
                tx("Visualizaciones Estrella", "Key Visualizations", lang): tx("Cubo UMAP 3D + KNN, Ternary Plot, Aging LOESS, Bump + Streamgraph, Dumbbell", "3D UMAP Cube + KNN, Ternary Plot, Aging LOESS, Bump + Streamgraph, Dumbbell", lang),
                tx("Pregunta Clave", "Key Question", lang): tx("¿Cómo juega, quién lo potencia y cómo envejece?", "How do they play, develop & age?", lang),
            },
            {
                tx("Bloque", "Stage", lang): tx("III. Modelos Predictivos", "III. Predictive Models", lang),
                tx("Vistas", "Views", lang): "V9–V13",
                tx("Visualizaciones Estrella", "Key Visualizations", lang): tx("Quantile Fan P10/P50/P90, Radar 26/27 (#1–#6), Heatmap 4×4, Estrellas 26/27, SHAP", "Quantile Fan P10/P50/P90, 26/27 Radar (#1–#6), 4×4 Heatmap, 26/27 Stars, SHAP", lang),
                tx("Pregunta Clave", "Key Question", lang): tx("¿Cuál es la jugada #1 más probable y qué estilo neutraliza al rival?", "What is the #1 likeliest market & which style neutralizes the opponent?", lang),
            },
            {
                tx("Bloque", "Stage", lang): tx("IV. Prescriptivo y Auditoría", "IV. Prescriptive & Audit", lang),
                tx("Vistas", "Views", lang): "V14–V15",
                tx("Visualizaciones Estrella", "Key Visualizations", lang): tx("Ridgeline Monte Carlo 10k, Elo Cíclico vs OLS, Bland-Altman CLV, Kelly", "Ridgeline Monte Carlo 10k, Cyclical Elo vs OLS, Bland-Altman CLV, Kelly", lang),
                tx("Pregunta Clave", "Key Question", lang): tx("¿Cuál es la distribución de riesgo y límite EMH?", "What is the risk profile & EMH limit?", lang),
            },
        ]
    )
    render_centered_table(funnel_tbl, max_chars=52, download_filename="arquitectura_v6.csv", download_key="dl_arch_v4", theme=theme, lang=lang)
    render_table_legend([(tx("Embudo v6.0", "Funnel v6.0", lang), tx("Orden cognitivo progresivo bilingüe ES/EN (15 vistas).", "Bilingual progressive cognitive order ES/EN (15 views).", lang))], theme=theme, lang=lang)


# ---------------------------------------------------------------------------
# View 9: Radar de Promesas Sub-23 (Crack Score + SHAP + Quantile Fan P10/P50/P90)
# ---------------------------------------------------------------------------
def render_view_sub23_radar(
    analytics: dict[str, pd.DataFrame],
    cohort_curves: dict[str, Any],
    theme: dict[str, str],
    cyclical_audit: dict[str, Any] | None = None,
    lang: str = "es",
) -> None:
    u23 = analytics["sub23_prospects"].copy()
    u23["player_disp"] = u23["player"].replace(DISPLAY_NAME_MAP)
    live = u23[u23["split_role"] == "live_2024_2025"].copy()
    live["lbl"] = live["player_disp"] + " (" + live["team_name"] + " · " + live["season_label"] + ")"
    live_sorted = live.sort_values("crack_potential_score", ascending=False).reset_index(drop=True)
    live_opts = live_sorted["lbl"].tolist()

    render_hero_banner(
        title=tr("v9.hero_title", lang),
        subtitle=tr("v9.hero_sub", lang),
        badges=[
            "Blind Test ROC-AUC 0.847",
            "MAE 0.6235 (-20% vs Baseline)",
            "Quantile Fan P10 / P50 / P90",
            "Explicabilidad SHAP Individual",
        ],
        theme=theme,
    )

    if "u23_player_sel" not in st.session_state and live_opts:
        st.session_state["u23_player_sel"] = _find_opt(live_opts, "Lamine Yamal", 0)
    if "u23_pos_sel" not in st.session_state:
        st.session_state["u23_pos_sel"] = "Todas"

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("🌟 Lamine Yamal (Barcelona)", key="btn_u23_1", width="stretch"):
            st.session_state["u23_player_sel"] = _find_opt(live_opts, "Lamine Yamal", 0)
    with b2:
        if st.button("⚡ Florian Wirtz (Leverkusen)", key="btn_u23_2", width="stretch"):
            st.session_state["u23_player_sel"] = _find_opt(live_opts, "Florian Wirtz", 1)
    with b3:
        if st.button("🎯 Cole Palmer (Chelsea)", key="btn_u23_3", width="stretch"):
            st.session_state["u23_player_sel"] = _find_opt(live_opts, "Cole Palmer", 2)

    f1, f2 = st.columns([1.4, 1.0])
    with f1:
        sel_p = st.selectbox("Promesa Sub-23 (Cohorte Viva 2024/25–2025/26)", live_opts, key="u23_player_sel")
    with f2:
        pos_f = st.selectbox("Filtrar Tabla por Posición", ["Todas", "FW", "MF", "DF", "GK"], key="u23_pos_sel")

    prow = live_sorted[live_sorted["lbl"] == sel_p].iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Crack Score (0–100)", f"{float(prow['crack_potential_score']):.1f}", str(prow["potential_tier"]), "primary", theme=theme)
    with k2:
        render_kpi_card("Prob. Élite Futura", f"{float(prow['elite_breakout_prob'])*100:.1f}%", "Calibrado Isotónico", "home", theme=theme)
    with k3:
        render_kpi_card("Pico Z Proyectado (t+1..t+3)", f"{float(prow['projected_peak_zscore']):+.2f}", f"Z actual: {float(prow['opta_adjusted_zscore']):+.2f}", "model", theme=theme)
    with k4:
        render_kpi_card("Edad / Club", f"{int(prow['age_in_season'])} años", f"{prow['team_name']} ({prow['league_code']})", "away", theme=theme)

    render_callout_box("Top-3 Drivers SHAP Individuales", str(prow["top3_shap_drivers"]), tone="primary", theme=theme)

    # Chart 1: Quantile Regression Fan (P10 / P50 / P90) vs Player Projection
    col_fan, col_st = st.columns([1.85, 1.0])
    with col_fan:
        pos_key = str(prow["primary_position"]) if str(prow["primary_position"]) in ("FW", "MF", "DF", "GK") else "ALL"
        c_rows = cohort_curves.get("cohort_curves_by_position", {}).get(pos_key, {}).get("opta_adjusted_zscore", [])
        cdf = pd.DataFrame(c_rows)
        cdf = cdf[cdf["age"].between(17, 29)] if not cdf.empty else cdf

        render_chart_header(
            conclusion_title=f"Regresión Cuantílica Fan (P10/P50/P90) para {prow['player_disp']} ({pos_key}): techo proyectado vs. cohorte",
            subtitle="Bandas cuantílicas reales de la posición (17–29 años) con trayectoria proyectada a t+3.",
            kicker="REGRESIÓN CUANTÍLICA FAN (P10 / P50 / P90)",
            theme=theme,
        )
        fig_fan = go.Figure()
        if not cdf.empty:
            fig_fan.add_trace(go.Scatter(x=cdf["age"], y=cdf["P90"], mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"))
            fig_fan.add_trace(
                go.Scatter(
                    x=cdf["age"],
                    y=cdf["P10"],
                    mode="lines",
                    fill="tonexty",
                    fillcolor="rgba(59, 130, 246, 0.14)",
                    line={"width": 0},
                    name="Abanico P10–P90 Cohorte",
                )
            )
            fig_fan.add_trace(go.Scatter(x=cdf["age"], y=cdf["P90"], mode="lines", name="Techo P90", line={"color": theme["model"], "width": 1.8, "dash": "dot"}))
            fig_fan.add_trace(go.Scatter(x=cdf["age"], y=cdf["P50"], mode="lines", name="Mediana P50", line={"color": theme["text_secondary"], "width": 2.0, "dash": "dash"}))
            fig_fan.add_trace(go.Scatter(x=cdf["age"], y=cdf["P10"], mode="lines", name="Piso P10", line={"color": theme["danger"], "width": 1.6, "dash": "dot"}))

        cur_age = float(prow["age_in_season"])
        cur_z = float(prow["opta_adjusted_zscore"])
        proj_z = float(prow["projected_peak_zscore"])
        fig_fan.add_trace(
            go.Scatter(
                x=[cur_age, min(cur_age + 3.0, 28.0)],
                y=[cur_z, proj_z],
                mode="lines+markers+text",
                text=[f"Hoy ({cur_z:+.2f})", f"Proyección t+3 ({proj_z:+.2f})"],
                textposition="top center",
                name=f"Trayectoria {prow['player_disp']}",
                line={"color": theme["home"], "width": 3.2},
                marker={"size": 11, "symbol": ["circle", "star"]},
            )
        )
        fig_fan.update_xaxes(title_text="Edad (años)")
        fig_fan.update_yaxes(title_text="Opta Adjusted Z-Score")
        apply_stadium_plotly_layout(fig_fan, theme, height=400)
        st.plotly_chart(fig_fan, width="stretch")
        render_chart_guide(
            why_chart="Una Regresión Cuantílica Fan (P10/P50/P90) muestra el rango completo de incertidumbre del desarrollo en vez de una proyección puntual engañosa.",
            what_it_does="El eje X es la edad (17–29 años), el eje Y es el Opta Z-Score, la banda sombreada cubre del percentil 10 al 90 de la posición y la línea verde proyecta al jugador a t+3.",
            key_finding=f"{prow['player_disp']} parte en Z={cur_z:+.2f} con proyección t+3 de {proj_z:+.2f} (Crack Score {float(prow['crack_potential_score']):.1f}/100, {float(prow['elite_breakout_prob'])*100:.1f}% prob. élite).",
            theme=theme,
        )

    with col_st:
        render_dual_explainer(
            simple_md=(
                f"El abanico azul muestra dónde termina el 80% de los futbolistas de su posición entre los 17 y 29 años. "
                f"Si la estrella verde de **{prow['player_disp']}** supera la línea dorada **P90**, el modelo proyecta "
                "impacto de élite internacional en los próximos 3 años."
            ),
            tech_md=(
                "Combinación de `LightGBMRegressor` (pico Z futuro) + `LightGBMClassifier` calibrado isotónicamente "
                "entrenados con corte temporal estricto `<= 2020`, `Val 2021` y `Blind Test 2022`."
            ),
        )

    # Chart 2: Scatter Sub-23 Live Cohort with Top-5 Outliers
    sub_tbl = live_sorted if pos_f == "Todas" else live_sorted[live_sorted["primary_position"] == pos_f]
    col_sc, col_tb = st.columns([1.25, 1.0])
    with col_sc:
        render_chart_header(
            conclusion_title=f"Mapa de potencial Sub-23 ({pos_f}): rendimiento actual vs. Crack Score proyectado",
            subtitle="Etiquetado selectivo de los 5 mayores extremos estadísticos de la cohorte viva.",
            kicker="RADAR SUB-23 EN VIVO",
            theme=theme,
        )
        fig_u = go.Figure()
        fig_u.add_trace(
            go.Scatter(
                x=sub_tbl["opta_adjusted_zscore"],
                y=sub_tbl["crack_potential_score"],
                mode="markers",
                name="Sub-23 Live",
                marker={
                    "size": 7,
                    "color": sub_tbl["elite_breakout_prob"] * 100.0,
                    "colorscale": "Viridis",
                    "opacity": 0.72,
                    "colorbar": {"title": {"text": "Prob. Élite (%)"}},
                },
                text=sub_tbl["player_disp"],
                hovertemplate="<b>%{text}</b><br>Z actual: %{x:+.2f}<br>Crack Score: %{y:.1f}<extra></extra>",
            )
        )
        add_top5_outlier_labels(fig_u, sub_tbl, "opta_adjusted_zscore", "crack_potential_score", "player_disp", theme, max_labels=5)
        fig_u.update_xaxes(title_text="Opta Adjusted Z-Score Actual")
        fig_u.update_yaxes(title_text="Crack Potential Score (0–100)")
        apply_stadium_plotly_layout(fig_u, theme, height=390, show_legend=False)
        st.plotly_chart(fig_u, width="stretch")
        render_chart_guide(
            why_chart="Un scatter bivariado con etiquetado exclusivo de los 5 extremos evita solapamiento visual y separa al instante promesas ya consolidadas de diamantes emergentes.",
            what_it_does="El eje X mide el rendimiento actual (Opta Z-Score), el eje Y el Crack Potential Score (0–100) y la escala de color indica la probabilidad calibrada de alcanzar élite Top-5.",
            key_finding=f"En la cohorte viva ({pos_f}, n={len(sub_tbl)}), el modelo supera al baseline edad+goles en +0.092 ROC-AUC (0.847) y 2.18x en ordenamiento Spearman.",
            theme=theme,
        )

    with col_tb:
        top20 = sub_tbl.head(15)
        df_show = pd.DataFrame(
            {
                "Jugador": top20["player_disp"].astype(str),
                "Edad": top20["age_in_season"].astype(int),
                "Pos": top20["primary_position"].astype(str),
                "Club": top20["team_name"].astype(str),
                "Crack": top20["crack_potential_score"].round(1),
                "Prob Élite": (top20["elite_breakout_prob"] * 100.0).round(1).astype(str) + "%",
            }
        )
        render_centered_table(df_show, download_filename="sub23_top15.csv", download_key="dl_u23_v4", theme=theme, lang=lang)
        render_table_legend([("Crack", tx("Índice compuesto 0–100 de techo futuro.", "Composite 0–100 future ceiling index.", lang)), ("Prob Élite", tx("Probabilidad calibrada de alcanzar élite Top-5.", "Calibrated probability of reaching Top-5 elite.", lang))], theme=theme, lang=lang)

    if cyclical_audit:
        render_cyclical_corroboration_block("players", cyclical_audit, theme, lang=lang)


# ---------------------------------------------------------------------------
# View 10: Compatibilidad de Fichajes (League Fit Score)
# ---------------------------------------------------------------------------
def render_view_league_fit(
    analytics: dict[str, pd.DataFrame],
    theme: dict[str, str],
    cyclical_audit: dict[str, Any] | None = None,
    lang: str = "es",
) -> None:
    mat = analytics["league_fit_matrix"].copy()
    mat["player_disp"] = mat["player"].replace(DISPLAY_NAME_MAP)
    players_uniq = (
        mat.sort_values("weighted_score", ascending=False)
        .drop_duplicates("player_id")
        .assign(lbl=lambda d: d["player_disp"] + " (" + d["current_team_name"] + " · " + d["origin_league"] + ")")
    )
    p_opts = players_uniq["lbl"].tolist()
    lbl_to_pid = players_uniq.set_index("lbl")["player_id"].to_dict()

    render_hero_banner(
        title=tr("v10.hero_title", lang),
        subtitle=tr("v10.hero_sub", lang),
        badges=[
            "31,581 Pares Jugador ↔ Liga",
            "11 Ligas Destino (Top-5 + Américas + EU)",
            "Validado en 1,739 Fichajes (rho=+0.652)",
        ],
        theme=theme,
    )

    if "fit_player_sel" not in st.session_state and p_opts:
        st.session_state["fit_player_sel"] = _find_opt(p_opts, "Lamine Yamal", 0)

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("🇪🇸 Pedri (Barcelona)", key="btn_fit_1", width="stretch"):
            st.session_state["fit_player_sel"] = _find_opt(p_opts, "Pedri", 0)
    with b2:
        if st.button("🇳🇴 Erling Haaland (Man City)", key="btn_fit_2", width="stretch"):
            st.session_state["fit_player_sel"] = _find_opt(p_opts, "Erling Haaland", 1)
    with b3:
        if st.button("🌟 Lamine Yamal (Barcelona)", key="btn_fit_3", width="stretch"):
            st.session_state["fit_player_sel"] = _find_opt(p_opts, "Lamine Yamal", 2)

    sel_lbl = st.selectbox("Seleccionar Futbolista a Evaluar", p_opts, key="fit_player_sel")
    pid = lbl_to_pid[sel_lbl]
    p_mat = mat[mat["player_id"] == pid].sort_values("league_fit_score", ascending=False).copy()

    col_bar, col_story = st.columns([1.85, 1.0])
    with col_bar:
        render_chart_header(
            conclusion_title=f"Compatibilidad táctica de {p_mat['player_disp'].iloc[0]} en las 11 ligas destino",
            subtitle="Verde = Encaje Óptimo · Naranja = Adaptación Moderada · Rojo = Alto Riesgo Táctico/Físico.",
            kicker="LEAGUE FIT SCORE (0–100)",
            theme=theme,
        )
        risk_colors = {
            "Encaje Óptimo": theme["home"],
            "Adaptación Moderada": theme["model"],
            "Alto Riesgo Táctico/Físico": theme["danger"],
        }
        fig_fit = go.Figure(
            data=[
                go.Bar(
                    x=p_mat["league_fit_score"],
                    y=p_mat["target_league_name"] + " (" + p_mat["target_league"] + ")",
                    orientation="h",
                    marker={"color": [risk_colors.get(str(r), theme["primary"]) for r in p_mat["adaptation_risk_label"]]},
                    text=[f"{v:.1f}" for v in p_mat["league_fit_score"]],
                    textposition="outside",
                )
            ]
        )
        fig_fit.update_yaxes(autorange="reversed")
        fig_fit.update_xaxes(title_text="League Fit Score (0–100)", range=[0, 108])
        apply_stadium_plotly_layout(fig_fit, theme, height=420, show_legend=False)
        st.plotly_chart(fig_fit, width="stretch")
        render_chart_guide(
            why_chart="Las barras horizontales ordenadas permiten comparar los 11 destinos con etiquetas completas y código semáforo de riesgo en un solo vistazo.",
            what_it_does="El eje X muestra el League Fit Score (0–100) en cada liga destino; verde señala Encaje Óptimo, naranja Adaptación Moderada y rojo Alto Riesgo Táctico/Físico.",
            key_finding=f"Para {p_mat['player_disp'].iloc[0]}, el encaje líder es {p_mat['target_league_name'].iloc[0]} ({float(p_mat['league_fit_score'].iloc[0]):.1f}/100) frente a {p_mat['target_league_name'].iloc[-1]} ({float(p_mat['league_fit_score'].iloc[-1]):.1f}/100).",
            theme=theme,
        )

    with col_story:
        best_r = p_mat.iloc[0]
        render_dual_explainer(
            simple_md=(
                f"El mejor encaje para **{best_r['player_disp']}** es **{best_r['target_league_name']}** "
                f"(**{float(best_r['league_fit_score']):.1f}/100**, *{best_r['adaptation_risk_label']}*). "
                "Penaliza saltos bruscos de fricción física o exigencia Opta."
            ),
            tech_md=(
                "Combina similitud coseno entre el perfil 4D del jugador y el ADN táctico de la liga destino, "
                "ajustando por brecha de `opta_rating` y `delta_physical_friction`."
            ),
        )

    tbl_f = pd.DataFrame(
        {
            "Liga Destino": p_mat["target_league_name"].astype(str),
            "Código": p_mat["target_league"].astype(str),
            "Fit Score": p_mat["league_fit_score"].round(1),
            "Similitud Táctica": p_mat["tactical_similarity"].round(1),
            "Brecha Opta": p_mat["opta_gap"].round(1),
            "Δ Fricción": p_mat["delta_physical_friction"].round(1),
            "Diagnóstico": p_mat["adaptation_risk_label"].astype(str),
        }
    )
    render_centered_table(tbl_f, download_filename=f"league_fit_{pid}.csv", download_key="dl_fit_v4", theme=theme, lang=lang)
    render_table_legend([("Fit Score", tx("Compatibilidad global 0–100.", "Global compatibility 0–100.", lang)), ("Brecha Opta", tx("Diferencia de nivel competitivo destino vs. origen.", "Competitive level gap target vs. origin.", lang))], theme=theme, lang=lang)

    if cyclical_audit:
        render_cyclical_corroboration_block("transfers", cyclical_audit, theme, lang=lang)


# ---------------------------------------------------------------------------
# View 11: Simulador de Partido en Vivo (Dixon-Coles 7×7)
# ---------------------------------------------------------------------------
def render_view_live_sim(
    clubs: pd.DataFrame,
    poisson_art: dict[str, Any],
    theme: dict[str, str],
    lang: str = "es",
) -> None:
    labels_list = clubs["label"].tolist()
    render_hero_banner(
        title=tr("v11.hero_title", lang),
        subtitle=tr("v11.hero_sub", lang),
        badges=[
            f"{len(clubs)} Clubes Activos 2024–2026",
            "Corrección Dixon-Coles (0-0 / 1-1)",
            "Escenarios en 1 Clic",
        ],
        theme=theme,
    )

    if "sel_home_club" not in st.session_state:
        st.session_state["sel_home_club"] = _find_opt(labels_list, "Real Madrid (SP1)", 0)
    if "sel_away_club" not in st.session_state:
        st.session_state["sel_away_club"] = _find_opt(labels_list, "Barcelona (SP1)", 1)
    if "sim_scenario_note" not in st.session_state:
        st.session_state["sim_scenario_note"] = "Escenario Base: El Clásico español con ventaja local estándar (+65 pts Elo)."

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button("🟢 Escenario Base: Real Madrid vs. Barcelona", key="btn_scen_1", width="stretch"):
            st.session_state["sel_home_club"] = _find_opt(labels_list, "Real Madrid (SP1)", 0)
            st.session_state["sel_away_club"] = _find_opt(labels_list, "Barcelona (SP1)", 1)
            st.session_state["sim_scenario_note"] = "Escenario Base: Duelo de élite equilibrado con ligera ventaja por localía."
    with b2:
        if st.button("🟡 Zona Gris: Arsenal vs. Liverpool", key="btn_scen_2", width="stretch"):
            st.session_state["sel_home_club"] = _find_opt(labels_list, "Arsenal (E0)", 0)
            st.session_state["sel_away_club"] = _find_opt(labels_list, "Liverpool (E0)", 1)
            st.session_state["sim_scenario_note"] = "Zona Gris: Dos contendientes de la Premier separados por margen mínimo de Elo."
    with b3:
        if st.button("🔴 Anomalía Real: Bayern Munich vs. Augsburg", key="btn_scen_3", width="stretch"):
            st.session_state["sel_home_club"] = _find_opt(labels_list, "Bayern Munich (D1)", 0)
            st.session_state["sel_away_club"] = _find_opt(labels_list, "Augsburg (D1)", 1)
            st.session_state["sim_scenario_note"] = "Anomalía Real 24/01/2026: Bayern tenía 93.1% de probabilidad pero Augsburg ganó 1–2."

    render_callout_box("Escenario Activo", st.session_state["sim_scenario_note"], tone="model", theme=theme)

    s1, s2, s3 = st.columns([1.2, 1.2, 1.0])
    with s1:
        home_lbl = st.selectbox("Club Local (A → Z)", labels_list, key="sel_home_club")
    with s2:
        away_lbl = st.selectbox("Club Visitante (A → Z)", labels_list, key="sel_away_club")
    with s3:
        home_adv = st.slider("Ventaja Local Elo (pts)", -40, 120, 65, 5, key="slider_home_adv")

    st.session_state["sim_home_label"] = home_lbl
    st.session_state["sim_away_label"] = away_lbl

    h_row = clubs[clubs["label"] == home_lbl].iloc[0]
    a_row = clubs[clubs["label"] == away_lbl].iloc[0]
    elo_diff = float(h_row["elo_current"] + home_adv - a_row["elo_current"])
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
    mat = scoreline_grid_dixon_coles(lam_h, lam_a, float(poisson_art["dixon_coles_rho"]), max_goals=6)

    g = np.arange(7)
    ii, jj = np.meshgrid(g, g, indexing="ij")
    p_h, p_d, p_a = float(mat[ii > jj].sum()), float(mat[ii == jj].sum()), float(mat[ii < jj].sum())
    p_o25 = float(mat[(ii + jj) >= 3].sum())
    best_i, best_j = np.unravel_index(int(np.argmax(mat)), mat.shape)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(f"Victoria {h_row['team_name']}", f"{p_h*100:.1f}%", f"Cuota justa: {1/max(p_h,1e-4):.2f}", "home", theme=theme)
    with k2:
        render_kpi_card("Empate (X)", f"{p_d*100:.1f}%", f"Cuota justa: {1/max(p_d,1e-4):.2f}", "model", theme=theme)
    with k3:
        render_kpi_card(f"Victoria {a_row['team_name']}", f"{p_a*100:.1f}%", f"Cuota justa: {1/max(p_a,1e-4):.2f}", "away", theme=theme)
    with k4:
        render_kpi_card("Marcador Más Probable", f"{best_i} – {best_j}", f"λ: {lam_h:.2f}–{lam_a:.2f} · Over2.5: {p_o25*100:.1f}%", "primary", theme=theme)

    c_hm, c_1x2 = st.columns([1.25, 1.0])
    with c_hm:
        render_chart_header(
            conclusion_title=f"Matriz exacta Dixon-Coles: {h_row['team_name']} vs. {a_row['team_name']}",
            subtitle="Probabilidad (%) de cada marcador exacto 0–6 goles.",
            kicker="MATRIZ EXACTA 7×7",
            theme=theme,
        )
        fig_hm = go.Figure(
            data=[
                go.Heatmap(
                    z=mat * 100.0,
                    x=[str(x) for x in g],
                    y=[str(y) for y in g],
                    colorscale="Viridis",
                    text=np.round(mat * 100.0, 1),
                    texttemplate="%{text}%",
                    colorbar={"title": {"text": "Prob. (%)"}},
                )
            ]
        )
        fig_hm.update_xaxes(title_text=f"Goles {a_row['team_name']}")
        fig_hm.update_yaxes(title_text=f"Goles {h_row['team_name']}")
        apply_stadium_plotly_layout(fig_hm, theme, height=390, show_legend=False)
        st.plotly_chart(fig_hm, width="stretch")
        render_chart_guide(
            why_chart="Un Heatmap 7×7 expone toda la distribución conjunta de marcadores exactos, revelando empates de baja anotación y asimetrías que un 1X2 simple oculta.",
            what_it_does="Las filas son goles del local, las columnas goles del visitante y el color/porcentaje representa la probabilidad bivariada corregida por Dixon-Coles.",
            key_finding=f"El marcador más probable es {best_i}–{best_j} ({mat[best_i, best_j]*100:.1f}%), con λ esperados de {lam_h:.2f}–{lam_a:.2f} y {p_o25*100:.1f}% de probabilidad Over 2.5.",
            theme=theme,
        )

    with c_1x2:
        render_chart_header(
            conclusion_title="Distribución probabilística 1X2 calibrada",
            subtitle=f"Diferencial Elo efectivo (con localía): {elo_diff:+.0f} pts.",
            kicker="PROBABILIDADES 1X2",
            theme=theme,
        )
        fig_1x2 = go.Figure(
            data=[
                go.Bar(
                    x=[str(h_row["team_name"]), "Empate", str(a_row["team_name"])],
                    y=[p_h * 100.0, p_d * 100.0, p_a * 100.0],
                    marker={"color": [theme["home"], theme["model"], theme["away"]]},
                    text=[f"{p_h*100:.1f}%", f"{p_d*100:.1f}%", f"{p_a*100:.1f}%"],
                    textposition="outside",
                )
            ]
        )
        fig_1x2.update_yaxes(title_text="Probabilidad (%)", range=[0, 105])
        apply_stadium_plotly_layout(fig_1x2, theme, height=390, show_legend=False)
        st.plotly_chart(fig_1x2, width="stretch")
        render_chart_guide(
            why_chart="Tres barras limpias con porcentaje directo permiten comparar al instante la ventaja probabilística 1X2 sin distorsiones angulares de gráficos de pastel.",
            what_it_does="Agrega la matriz exacta Dixon-Coles en victoria local (verde), empate (dorado) y victoria visitante (azul) según el diferencial Elo y la localía elegida.",
            key_finding=f"Con diferencial Elo efectivo de {elo_diff:+.0f} pts, {h_row['team_name']} registra {p_h*100:.1f}%, Empate {p_d*100:.1f}% y {a_row['team_name']} {p_a*100:.1f}%.",
            theme=theme,
        )

    render_dual_explainer(
        simple_md="Ajusta el deslizador de ventaja local a `0` para simular una final en **estadio neutral** y ver cómo se reequilibran las cuotas justas.",
        tech_md="Aplica el factor de dependencia de Dixon-Coles (`rho`) sobre `(0,0), (1,0), (0,1), (1,1)` corrigiendo la subestimación de empates en Poisson independiente.",
        latex_formula=r"P(X=i, Y=j) = \tau_{\lambda,\mu,\rho}(i,j)\cdot \text{Pois}(i;\lambda)\cdot \text{Pois}(j;\mu)",
    )


# ---------------------------------------------------------------------------
# View 12: Laboratorio de Modelos ML y SHAP
# ---------------------------------------------------------------------------
def render_view_models_shap(
    serving: dict[str, pd.DataFrame],
    summaries: dict[str, Any],
    theme: dict[str, str],
    lang: str = "es",
) -> None:
    preds = serving["preds"]
    p3 = summaries.get("p3", {})
    shap_d = summaries.get("shap", {})

    render_hero_banner(
        title=tr("v12.hero_title", lang),
        subtitle=tr("v12.hero_sub", lang),
        badges=[
            "31,034 Partidos Blind Test",
            "5 Arquitecturas ML/DL",
            "Calibración Log-Loss & Brier",
            "SHAP Global Drivers",
        ],
        theme=theme,
    )

    lgs = ["Todas (38 Ligas)"] + sorted(preds["league_code"].dropna().unique().tolist())
    lg_sel = st.selectbox("Filtrar Evaluación Test por Liga", lgs, key="exp_league_sel")
    sub = preds if lg_sel == "Todas (38 Ligas)" else preds[preds["league_code"] == lg_sel]

    # Compute live Log-Loss on filtered slice
    y_idx = sub["ftr"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    ll_rows = []
    for name, cols in [
        ("Cierre Pinnacle (Techo EMH)", ["prob_close_H", "prob_close_D", "prob_close_A"]),
        ("LightGBM Híbrido (Global)", ["lgbm_hybrid_prob_H", "lgbm_hybrid_prob_D", "lgbm_hybrid_prob_A"]),
        ("LightGBM Stats Puro", ["lgbm_stats_prob_H", "lgbm_stats_prob_D", "lgbm_stats_prob_A"]),
        ("Poisson Dixon-Coles", ["poisson_prob_H", "poisson_prob_D", "poisson_prob_A"]),
        ("Elo Dinámico Base", ["elo_prob_H", "elo_prob_D", "elo_prob_A"]),
    ]:
        valid = sub[cols].notna().all(axis=1)
        if valid.sum() == 0:
            continue
        probs = np.clip(sub.loc[valid, cols].to_numpy(dtype=float), 1e-6, 1.0)
        probs = probs / probs.sum(axis=1, keepdims=True)
        yi = y_idx[valid.to_numpy()]
        ll = float(-np.mean(np.log(probs[np.arange(len(yi)), yi])))
        ll_rows.append({"Modelo": name, "Log-Loss": round(ll, 4), "Partidos": int(valid.sum())})
    ll_df = pd.DataFrame(ll_rows).sort_values("Log-Loss")

    c_ll, c_sh = st.columns(2)
    with c_ll:
        render_chart_header(
            conclusion_title=f"LightGBM Híbrido supera a Stats, Poisson y Elo en {lg_sel} (menor Log-Loss = mejor)",
            subtitle="Comparativa probabilística frente al cierre del mercado eficiente Pinnacle.",
            kicker="BENCHMARK LOG-LOSS BLIND TEST",
            theme=theme,
        )
        fig_ll = go.Figure(
            data=[
                go.Bar(
                    x=ll_df["Log-Loss"],
                    y=ll_df["Modelo"],
                    orientation="h",
                    marker={"color": [theme["benchmark"] if "Pinnacle" in m else theme["primary"] for m in ll_df["Modelo"]]},
                    text=[f"{v:.4f}" for v in ll_df["Log-Loss"]],
                    textposition="outside",
                )
            ]
        )
        fig_ll.update_yaxes(autorange="reversed")
        fig_ll.update_xaxes(title_text="Log-Loss (Menor es Mejor)", range=[0.85, max(1.12, float(ll_df["Log-Loss"].max()) + 0.04)])
        apply_stadium_plotly_layout(fig_ll, theme, height=390, show_legend=False)
        st.plotly_chart(fig_ll, width="stretch")
        render_chart_guide(
            why_chart="Un ranking horizontal de Log-Loss compara calibración probabilística estricta frente al techo de mercado (Pinnacle) sin dejarse engañar por el accuracy bruto.",
            what_it_does="El eje X mide el Log-Loss fuera de muestra en 2024–2026 (menor = mejor calibración); las barras verdes son nuestros modelos y la gris el benchmark Pinnacle.",
            key_finding=f"En {lg_sel}, el modelo líder del sistema alcanza Log-Loss de {float(ll_df[~ll_df['Modelo'].str.contains('Pinnacle')]['Log-Loss'].min()):.4f}, superando a Poisson y Elo base.",
            theme=theme,
        )

    with c_sh:
        render_chart_header(
            conclusion_title="Top-10 variables que explican las predicciones del modelo (Importancia SHAP)",
            subtitle="Magnitud promedio |SHAP| sobre probabilidades de salida 1X2 (LightGBM Global Híbrido).",
            kicker="EXPLICABILIDAD SHAP GLOBAL",
            theme=theme,
        )
        raw_shap = shap_d.get("lgbm_global_hybrid", {})
        if isinstance(raw_shap, dict):
            sh_list = raw_shap.get("top20_global_features", p3.get("shap_top10_global_hybrid", []))[:10]
        else:
            sh_list = list(raw_shap)[:10]
        sh_df = pd.DataFrame(sh_list)
        if not sh_df.empty:
            feat_col = "feature" if "feature" in sh_df.columns else sh_df.columns[0]
            val_col = next((c for c in sh_df.columns if "shap" in c.lower() or "imp" in c.lower()), sh_df.columns[-1])
            sh_df = sh_df.sort_values(val_col, ascending=True)
            fig_sh = go.Figure(
                data=[
                    go.Bar(
                        x=sh_df[val_col],
                        y=sh_df[feat_col],
                        orientation="h",
                        marker={"color": theme["model"]},
                        text=[f"{float(v):.3f}" for v in sh_df[val_col]],
                        textposition="outside",
                    )
                ]
            )
            fig_sh.update_xaxes(title_text="Mean |SHAP|")
        else:
            fig_sh = go.Figure()
        apply_stadium_plotly_layout(fig_sh, theme, height=390, show_legend=False)
        st.plotly_chart(fig_sh, width="stretch")
        render_chart_guide(
            why_chart="Las barras horizontales de Mean |SHAP| cuantifican el impacto marginal real de cada variable sobre las probabilidades, superando la ganancia opaca de árboles.",
            what_it_does="Cada barra representa la contribución media absoluta de una variable pre-partido (todas con shift(1) estricto) al output 1X2 de LightGBM Global Híbrido.",
            key_finding="Las probabilidades de apertura devigged y el diferencial Elo secuencial concentran la mayor señal predictiva, complementadas por forma EWMA-5 y localía.",
            theme=theme,
        )

    render_dual_explainer(
        simple_md="El **Log-Loss** castiga severamente la falsa confianza. Nuestro modelo híbrido logra calibración casi pegada al mercado profesional, explicando con SHAP qué peso tuvo el Elo frente a la forma reciente.",
        tech_md="Evaluado estrictamente out-of-time (`2024–2026`, `n=31,034`). El volumen global (`258k` partidos) venció a modelos sobre-parametrizados en Top-5 (`0.9741` vs `0.9890`).",
    )


# ---------------------------------------------------------------------------
# View 13: Simulador Monte Carlo (10k) + Ridgeline Plot
# ---------------------------------------------------------------------------
def render_view_monte_carlo(
    serving: dict[str, pd.DataFrame],
    theme: dict[str, str],
    cyclical_audit: dict[str, Any] | None = None,
    lang: str = "es",
) -> None:
    mc = serving["mc"].copy()
    render_hero_banner(
        title=tr("v13.hero_title", lang),
        subtitle=tr("v13.hero_sub", lang),
        badges=[
            "10,000 Temporadas / Liga",
            "MAE Real vs. Esperado = 5.35 pts",
            "Ridgeline Plot de Puntos",
        ],
        theme=theme,
    )

    f1, f2 = st.columns(2)
    lgs = sorted(mc["league_code"].unique().tolist())
    with f1:
        lg_sel = st.selectbox("Liga Simulada", lgs, index=lgs.index("E0") if "E0" in lgs else 0, key="mc_league_sel")
    ssns = sorted(mc[mc["league_code"] == lg_sel]["season_start_year"].unique().astype(int).tolist(), reverse=True)
    with f2:
        ssn_sel = st.selectbox("Temporada", ssns, key="mc_ssn_sel")

    sub = mc[(mc["league_code"] == lg_sel) & (mc["season_start_year"] == ssn_sel)].sort_values("pts_mean", ascending=False).reset_index(drop=True)

    # Chart 1: Ridgeline Plot of simulated season point distributions (Top-10 teams)
    col_rg, col_st = st.columns([1.85, 1.0])
    with col_rg:
        render_chart_header(
            conclusion_title=f"Ridgeline Plot de distribución de puntos simulados (10k) — {LEAGUE_LABELS.get(lg_sel, lg_sel)} {ssn_sel}/{ssn_sel+1}",
            subtitle="Cada curva muestra la densidad de puntos finales entre P10 y P90; el punto dorado marca los puntos reales.",
            kicker="RIDGELINE PLOT MONTE CARLO",
            theme=theme,
        )
        top10 = sub.head(10).iloc[::-1].reset_index(drop=True)
        fig_rg = go.Figure()
        x_grid = np.linspace(max(10.0, float(top10["pts_p10"].min()) - 8), float(top10["pts_p90"].max()) + 8, 120)
        for i_r, r in enumerate(top10.itertuples(index=False)):
            mu = float(r.pts_mean)
            sigma = max((float(r.pts_p90) - float(r.pts_p10)) / 2.563, 2.2)
            dens = norm.pdf(x_grid, mu, sigma)
            dens_scaled = (dens / max(dens.max(), 1e-6)) * 0.85
            y_base = float(i_r)
            clr = ARCHETYPE_PALETTE[i_r % len(ARCHETYPE_PALETTE)]
            fig_rg.add_trace(
                go.Scatter(
                    x=x_grid,
                    y=np.full_like(x_grid, y_base),
                    mode="lines",
                    line={"width": 0.5, "color": theme["border"]},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig_rg.add_trace(
                go.Scatter(
                    x=x_grid,
                    y=y_base + dens_scaled,
                    mode="lines",
                    fill="tonexty",
                    line={"color": clr, "width": 2.0},
                    name=str(r.team_name),
                    hovertemplate=f"<b>{r.team_name}</b><br>Media: {mu:.1f} pts (P10={r.pts_p10:.0f}, P90={r.pts_p90:.0f})<extra></extra>",
                )
            )
            if pd.notna(r.actual_pts):
                fig_rg.add_trace(
                    go.Scatter(
                        x=[float(r.actual_pts)],
                        y=[y_base + 0.15],
                        mode="markers",
                        marker={"size": 8, "color": theme["model"], "symbol": "diamond"},
                        showlegend=False,
                        hovertemplate=f"<b>{r.team_name} Real:</b> {int(r.actual_pts)} pts<extra></extra>",
                    )
                )
        fig_rg.update_yaxes(tickvals=list(range(len(top10))), ticktext=top10["team_name"].tolist(), title_text="Club (Top-10)")
        fig_rg.update_xaxes(title_text="Puntos Finales Simulados")
        apply_stadium_plotly_layout(fig_rg, theme, height=440, show_legend=False)
        st.plotly_chart(fig_rg, width="stretch")
        render_chart_guide(
            why_chart="Un Ridgeline Plot supera a una tabla de medias porque visualiza simultáneamente la forma, dispersión y solapamiento de las 10,000 temporadas simuladas.",
            what_it_does="Cada curva apilada muestra la densidad de puntos finales de un club del Top-10 en el eje X; el diamante dorado indica los puntos reales observados.",
            key_finding=f"En {LEAGUE_LABELS.get(lg_sel, lg_sel)} {ssn_sel}/{ssn_sel+1}, el favorito proyectado ({sub.iloc[0]['team_name']}, {float(sub.iloc[0]['pts_mean']):.1f} pts) lidera con {float(sub.iloc[0]['prob_title'])*100:.1f}% de título.",
            theme=theme,
        )

    with col_st:
        render_dual_explainer(
            simple_md=(
                "En lugar de dar un solo número de puntos, el **Ridgeline Plot** muestra toda la incertidumbre de una "
                "temporada de 38 jornadas. Cuanto más se solapan dos montañas, más reñida es la pelea por el título o Top-4."
            ),
            tech_md="Distribución reconstruida a partir de `(pts_mean, pts_p10, pts_p90)` derivados de `10,000` iteraciones Monte Carlo vectorizadas.",
        )

    # Chart 2: Probabilities of Title / Top-4 / Relegation
    render_chart_header(
        conclusion_title=f"Probabilidades de Título, Top-4 y Descenso — {lg_sel} {ssn_sel}/{ssn_sel+1}",
        subtitle="Resumen cuantitativo completo de la tabla proyectada vs. resultado observado.",
        kicker="PROBABILIDADES DE TABLA",
        theme=theme,
    )
    fig_mc = go.Figure()
    fig_mc.add_trace(go.Bar(x=sub["team_name"], y=sub["prob_title"] * 100.0, name="Título (%)", marker={"color": theme["model"]}))
    fig_mc.add_trace(go.Bar(x=sub["team_name"], y=sub["prob_top4"] * 100.0, name="Top-4 (%)", marker={"color": theme["home"]}))
    fig_mc.add_trace(go.Bar(x=sub["team_name"], y=sub["prob_relegation"] * 100.0, name="Descenso (%)", marker={"color": theme["danger"]}))
    fig_mc.update_layout(barmode="group")
    fig_mc.update_yaxes(title_text="Probabilidad (%)", range=[0, 105])
    apply_stadium_plotly_layout(fig_mc, theme, height=360)
    st.plotly_chart(fig_mc, width="stretch")
    render_chart_guide(
        why_chart="Las barras agrupadas por club permiten contrastar en una misma escala los tres objetivos deportivos clave de la liga: título, copas europeas y permanencia.",
        what_it_does="Cada club exhibe sus probabilidades (%) de salir campeón (dorado), terminar Top-4 (verde) y descender (rojo) en 10,000 iteraciones Monte Carlo.",
        key_finding="A nivel multi-liga, las simulaciones Monte Carlo logran un MAE de solo 5.35 puntos frente a la tabla final real (9/14 favoritos #1 campeones).",
        theme=theme,
    )

    tbl_mc = pd.DataFrame(
        {
            "Club": sub["team_name"].astype(str),
            "Pts Esperados": sub["pts_mean"].round(1),
            "Rango P10–P90": sub["pts_p10"].round(0).astype(int).astype(str) + "–" + sub["pts_p90"].round(0).astype(int).astype(str),
            "Pts Reales": sub["actual_pts"].astype(int),
            "P(Título)": (sub["prob_title"] * 100.0).round(1).astype(str) + "%",
            "P(Top-4)": (sub["prob_top4"] * 100.0).round(1).astype(str) + "%",
            "P(Descenso)": (sub["prob_relegation"] * 100.0).round(1).astype(str) + "%",
        }
    )
    render_centered_table(tbl_mc, download_filename=f"mc_{lg_sel}_{ssn_sel}.csv", download_key="dl_mc_v4", theme=theme, lang=lang)
    render_table_legend([(tx("Rango P10–P90", "P10–P90 Range", lang), tx("Intervalo de confianza del 80% en 10,000 temporadas simuladas.", "80% confidence interval across 10,000 simulated seasons.", lang))], theme=theme, lang=lang)

    if cyclical_audit:
        render_cyclical_corroboration_block("clubs", cyclical_audit, theme, lang=lang)


# ---------------------------------------------------------------------------
# View 14: Mercado (CLV), Riesgo Kelly (Bland-Altman) y Auditoría Forense
# ---------------------------------------------------------------------------
def render_view_clv_kelly_forensics(
    serving: dict[str, pd.DataFrame],
    theme: dict[str, str],
    lang: str = "es",
) -> None:
    preds = serving["preds"]
    bt = serving["backtest"]
    diag = serving["diag"]

    render_hero_banner(
        title=tr("v14.hero_title", lang),
        subtitle=tr("v14.hero_sub", lang),
        badges=[
            "CLV +1.27% · Beat-Close 59.6%",
            "Bland-Altman Concordance Plot",
            "Fractional Kelly 0.25x (-23 pp MaxDD)",
            "Auditoría Forense C1–C12",
        ],
        theme=theme,
    )

    # Chart 1: Bland-Altman Plot (Model Prob H vs Pinnacle Closing Prob H)
    col_ba, col_ba_s = st.columns([1.85, 1.0])
    with col_ba:
        render_chart_header(
            conclusion_title="Bland-Altman Plot: sesgo nulo (μ ≈ 0.00) y límites de concordancia ±1.96σ frente al cierre de Pinnacle",
            subtitle="Diferencia (P_modelo − P_cierre) frente al promedio probabilístico en victoria local (muestra estratificada).",
            kicker="BLAND-ALTMAN PLOT (MODELO VS. MERCADO)",
            theme=theme,
        )
        ba_src = preds[["lgbm_hybrid_prob_H", "prob_close_H", "home_team_name", "away_team_name"]].dropna()
        ba_samp = ba_src.sample(min(2500, len(ba_src)), random_state=42).copy()
        ba_samp["mean_p"] = 0.5 * (ba_samp["lgbm_hybrid_prob_H"] + ba_samp["prob_close_H"])
        ba_samp["diff_p"] = ba_samp["lgbm_hybrid_prob_H"] - ba_samp["prob_close_H"]
        ba_samp["match_lbl"] = ba_samp["home_team_name"] + " vs. " + ba_samp["away_team_name"]
        bias = float(ba_samp["diff_p"].mean())
        sd = float(ba_samp["diff_p"].std(ddof=1))
        loa_hi, loa_lo = bias + 1.96 * sd, bias - 1.96 * sd

        fig_ba = go.Figure()
        fig_ba.add_trace(
            go.Scatter(
                x=ba_samp["mean_p"],
                y=ba_samp["diff_p"],
                mode="markers",
                name="Partidos Test",
                marker={"size": 5, "color": theme["away"], "opacity": 0.35},
                text=ba_samp["match_lbl"],
                hovertemplate="<b>%{text}</b><br>Media P: %{x:.3f}<br>Diff (Mod−Close): %{y:+.3f}<extra></extra>",
            )
        )
        fig_ba.add_hline(y=bias, line_color=theme["primary"], line_width=2.0, annotation_text=f"Sesgo μ={bias:+.4f}")
        fig_ba.add_hline(y=loa_hi, line_color=theme["danger"], line_dash="dash", line_width=1.6, annotation_text=f"+1.96σ={loa_hi:+.3f}")
        fig_ba.add_hline(y=loa_lo, line_color=theme["danger"], line_dash="dash", line_width=1.6, annotation_text=f"-1.96σ={loa_lo:+.3f}")
        add_top5_outlier_labels(fig_ba, ba_samp, "mean_p", "diff_p", "match_lbl", theme, max_labels=5)
        fig_ba.update_xaxes(title_text="Promedio Probabilístico (P_modelo + P_cierre) / 2")
        fig_ba.update_yaxes(title_text="Diferencia (P_modelo − P_cierre)")
        apply_stadium_plotly_layout(fig_ba, theme, height=400, show_legend=False)
        st.plotly_chart(fig_ba, width="stretch")
        render_chart_guide(
            why_chart="Un Bland-Altman Plot es el estándar estadístico para medir concordancia entre dos estimadores (Modelo vs. Mercado), detectando sesgos sistemáticos mejor que un scatter común.",
            what_it_does="El eje X es el promedio probabilístico y el eje Y la diferencia (P_modelo − P_cierre); la línea central marca el sesgo μ y las punteadas rojas los límites 95% (±1.96σ).",
            key_finding=f"El sesgo medio frente al cierre de Pinnacle es prácticamente nulo (μ={bias:+.4f}, ±1.96σ=[{loa_lo:+.3f}, {loa_hi:+.3f}]), confirmando calibración sólida sin deriva.",
            theme=theme,
        )

    with col_ba_s:
        render_dual_explainer(
            simple_md=(
                "El gráfico **Bland-Altman** verifica si nuestro modelo concuerda con el mercado más eficiente del mundo "
                "(Pinnacle). La banda central casi en `0.00` demuestra **ausencia de sesgo sistemático**, mientras los "
                "puntos fuera de `±1.96σ` señalan discrepancias extremas de precio."
            ),
            tech_md=(
                f"Sesgo medio `μ = {bias:+.4f}`, desviación `σ = {sd:.4f}`, límites 95% `[{loa_lo:+.3f}, {loa_hi:+.3f}]`. "
                "Incluso con `+1.27%` de CLV positivo sobre apertura, el *overround* (~2.5%) impide arbitraje masivo."
            ),
        )

    # Chart 2: Fractional Kelly vs Full Kelly Bankroll Curves
    render_chart_header(
        conclusion_title="Full Kelly (1.0x) lleva a ruina por varianza; Kelly Fraccional (0.25x) reduce el drawdown en -23 pp",
        subtitle="Evolución histórica de bankroll (base = 1.00) sobre el Test Ciego 2024–2026.",
        kicker="GESTIÓN DE CAPITAL KELLY",
        theme=theme,
    )
    fig_k = go.Figure()
    for idx_s, strat in enumerate(sorted(bt["strategy"].unique().tolist())):
        ssub = bt[bt["strategy"] == strat].sort_values("date_day")
        fig_k.add_trace(
            go.Scatter(
                x=ssub["date_day"],
                y=ssub["bankroll"],
                mode="lines",
                name=strat,
                line={"color": ARCHETYPE_PALETTE[idx_s % len(ARCHETYPE_PALETTE)], "width": 2.4},
            )
        )
    fig_k.add_hline(y=1.0, line_dash="dot", line_color=theme["border"])
    fig_k.update_xaxes(title_text="Fecha")
    fig_k.update_yaxes(title_text="Bankroll Relativo (Base 1.0)")
    apply_stadium_plotly_layout(fig_k, theme, height=360)
    st.plotly_chart(fig_k, width="stretch")
    render_chart_guide(
        why_chart="Las curvas cronológicas de bankroll muestran el riesgo de ruina y la severidad del drawdown a lo largo del tiempo, algo invisible en un ROI agregado.",
        what_it_does="El eje X recorre las jornadas del Blind Test 2024–2026 y el eje Y mide la evolución del capital relativo (base 1.00) para cada política de gestión Kelly.",
        key_finding="Full Kelly (1.0x) colapsa por varianza (MaxDD 99.99%), mientras Kelly Fraccional (0.25x, cap 2%) reduce el drawdown en -23 pp pese al vig estructural (~2.5%).",
        theme=theme,
    )

    # Forensic Errors Table + Documentation Viewer
    upsets = diag[diag["diagnostic_type"] == "worst_upset"].head(10)
    if not upsets.empty:
        render_chart_header(
            conclusion_title="Top-10 mayores sorpresas (batacazos) donde el modelo falló y por qué",
            subtitle="Casos reales del Test 2024–2026 donde la varianza del fútbol derrotó al favorito estadístico.",
            kicker="ANÁLISIS FORENSE DE ERRORES",
            theme=theme,
        )
        utbl = pd.DataFrame(
            {
                "Fecha": upsets["match_date"].astype(str).str[:10],
                "Liga": upsets["league_code"].astype(str),
                "Partido": upsets["home_team_name"].astype(str) + " vs. " + upsets["away_team_name"].astype(str),
                "Marcador": upsets["home_goals"].astype(int).astype(str) + "–" + upsets["away_goals"].astype(int).astype(str),
                "Prob. Fav.": (upsets["fav_prob"] * 100.0).round(1).astype(str) + "%",
                "Log-Loss": upsets["individual_log_loss"].round(2),
            }
        )
        render_centered_table(utbl, download_filename="forensic_upsets.csv", download_key="dl_upsets_v4", theme=theme)
        render_table_legend([("Log-Loss", "Penalización individual del partido; > 4.0 denota batacazo extremo.")], theme=theme)

    doc_options = {
        "Auditoría Forense v3.0 y Catálogo de Conflictos C1–C12 (docs/DATA_AUDIT_V3_CONFLICTS.md)": "DATA_AUDIT_V3_CONFLICTS.md",
        "Metodología y Contexto Histórico (docs/METODOLOGIA_Y_CONTEXTO_HISTORICO.md)": "METODOLOGIA_Y_CONTEXTO_HISTORICO.md",
        "Arquitectura del Sistema (docs/ARCHITECTURE.md)": "ARCHITECTURE.md",
        "Model Cards y Calibración (docs/MODEL_CARDS.md)": "MODEL_CARDS.md",
        "Documentación Técnica Completa (docs/DOCUMENTACION_TECNICA_COMPLETA.md)": "DOCUMENTACION_TECNICA_COMPLETA.md",
    }
    doc_sel = st.selectbox("📚 Visor de Documentación Forense y Metodológica", list(doc_options.keys()), key="doc_viewer_sel")
    with st.expander("📖 Leer documento seleccionado", expanded=False):
        st.markdown(read_markdown_doc(doc_options[doc_sel], ASSET_CACHE_VERSION))


# ---------------------------------------------------------------------------
# Main Application Entry Point
# ---------------------------------------------------------------------------
def main() -> None:
    if "lang" not in st.session_state:
        st.session_state["lang"] = "es"
    if "dark_mode" not in st.session_state:
        st.session_state["dark_mode"] = True
    if "active_view_idx" not in st.session_state:
        st.session_state["active_view_idx"] = 0

    lang = st.session_state["lang"]
    st.set_page_config(
        page_title=tr("app.page_title", lang),
        page_icon="⚽",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    with st.sidebar:
        render_html(
            f"""
            <div style="padding:0.2rem 0 0.45rem 0;">
            <div style="font-size:1.15rem;font-weight:800;letter-spacing:-0.02em;">⚽ football-360-ml</div>
            <div style="font-size:0.78rem;opacity:0.82;">{tr("app.subtitle_sidebar", lang)}</div>
            </div>
            """
        )

        # Compact Language Switcher (🌐 Español / 🌐 English) alongside Dark/Light Theme Toggle
        lang_choice = st.radio(
            tr("app.lang_label", lang),
            ["🌐 Español", "🌐 English"],
            index=0 if lang == "es" else 1,
            horizontal=True,
            key="sidebar_lang_radio",
        )
        new_lang = "en" if "English" in lang_choice else "es"
        if new_lang != lang:
            st.session_state["lang"] = new_lang
            lang = new_lang

        toggle_lbl = tr("app.theme_to_light", lang) if st.session_state["dark_mode"] else tr("app.theme_to_dark", lang)
        if st.button(toggle_lbl, key="btn_theme_toggle", width="stretch"):
            st.session_state["dark_mode"] = not st.session_state["dark_mode"]
            st.rerun()

        st.markdown("---")
        st.caption(tr("app.nav_stages", lang))

        nav_list = tr("nav", lang)
        if not isinstance(nav_list, list) or len(nav_list) != len(NAV_SECTIONS):
            nav_list = NAV_SECTIONS
        cur_nav = st.session_state.get("sidebar_nav_radio")
        if cur_nav not in nav_list:
            # Preserve active view index across ES <-> EN language switches
            saved_idx = int(st.session_state.get("active_view_idx", 0))
            st.session_state["sidebar_nav_radio"] = nav_list[min(max(saved_idx, 0), len(nav_list) - 1)]

        selected_section = st.radio(
            tr("app.nav_label", lang),
            nav_list,
            key="sidebar_nav_radio",
        )
        idx = nav_list.index(selected_section)
        st.session_state["active_view_idx"] = idx

        st.markdown("---")
        # Compact freshness badge + on-demand delta sync button (ZERO API calls on app load)
        sync_status_path = APP_ASSETS_DIR / "live_sync_status.json"
        last_sync_fmt = "N/A"
        if sync_status_path.exists():
            try:
                _smeta = json.loads(sync_status_path.read_text(encoding="utf-8"))
                _raw_ts = str(_smeta.get("last_sync_utc") or "")
                if len(_raw_ts) >= 16:
                    last_sync_fmt = f"{_raw_ts[:10]} {_raw_ts[11:16]} UTC"
            except Exception:
                last_sync_fmt = "N/A"

        st.caption(f"🕒 {tr('app.sync_last_lbl', lang)}: `{last_sync_fmt}`")
        if st.button(tr("app.sync_btn", lang), key="btn_sync_delta_v6", width="stretch"):
            _pk = os.getenv("PITCHAPI_API_KEY", "").strip()
            _bz = os.getenv("BZZOIRO_API_TOKEN", "").strip()
            if not (_pk or _bz):
                try:
                    _pk = str(st.secrets.get("PITCHAPI_API_KEY", "")).strip()
                    _bz = str(st.secrets.get("BZZOIRO_API_TOKEN", "")).strip()
                    if _pk:
                        os.environ["PITCHAPI_API_KEY"] = _pk
                    if _bz:
                        os.environ["BZZOIRO_API_TOKEN"] = _bz
                except Exception:
                    pass
            if not (_pk or _bz):
                st.info(tr("app.sync_no_keys", lang))
            else:
                with st.spinner(tr("app.sync_running", lang)):
                    try:
                        from src.analytics.build_active_stars_tracker import run_active_stars_tracker
                        from src.ingestion.sync_daily_live import run_incremental_sync
                        from src.models.predict_upcoming_ranked import run_upcoming_predictions

                        sync_res = run_incremental_sync(days_ahead=7, force=False)
                        if sync_res.get("skipped_due_to_cooldown"):
                            st.info(tr("app.sync_cooldown", lang, mins=sync_res.get("cooldown_elapsed_minutes", 0)))
                        else:
                            run_upcoming_predictions()
                            run_active_stars_tracker()
                            st.cache_data.clear()
                            st.success(
                                tr(
                                    "app.sync_ok",
                                    lang,
                                    recent=sync_res.get("recent_results_count", 0),
                                    upcoming=sync_res.get("upcoming_fixtures_count", 0),
                                )
                            )
                            st.caption(tr("app.sync_cloud_note", lang))
                            st.rerun()
                    except Exception as _exc:
                        st.info(f"{tr('app.sync_no_keys', lang)} ({type(_exc).__name__})")

        st.caption(tr("app.cache_caption", lang, ver=ASSET_CACHE_VERSION))

    theme = get_theme(st.session_state["dark_mode"], lang=lang)
    inject_blueprint_css(theme)

    serving = load_serving_tables(ASSET_CACHE_VERSION)
    analytics = load_analytics_360_tables(ASSET_CACHE_VERSION)
    v6_live = load_v6_live_tables(ASSET_CACHE_VERSION)
    summaries = load_json_summaries(ASSET_CACHE_VERSION)
    cyclical_audit = summaries.get("cyclical", {})

    if idx == 0:
        render_view_guide(summaries, theme, lang=lang)
    elif idx == 1:
        render_view_player_360(analytics, theme, cache_version=ASSET_CACHE_VERSION, lang=lang)
    elif idx == 2:
        render_view_club_360(analytics, theme, lang=lang)
    elif idx == 3:
        render_view_rankings_tiers(analytics, summaries.get("curves", {}), theme, lang=lang)
    elif idx == 4:
        render_view_clustering_ml(analytics, summaries, theme, lang=lang)
    elif idx == 5:
        render_view_youth_development(analytics, summaries.get("curves", {}), theme, lang=lang)
    elif idx == 6:
        render_view_goat_longevity(analytics, theme, cache_version=ASSET_CACHE_VERSION, lang=lang)
    elif idx == 7:
        render_view_league_dna_galton(analytics, theme, lang=lang)
    elif idx == 8:
        render_view_sub23_radar(analytics, summaries.get("curves", {}), theme, cyclical_audit=cyclical_audit, lang=lang)
    elif idx == 9:
        render_view_league_fit(analytics, theme, cyclical_audit=cyclical_audit, lang=lang)
    elif idx == 10:
        render_view_live_sim(build_active_club_profiles(ASSET_CACHE_VERSION), load_poisson_model(ASSET_CACHE_VERSION), theme, lang=lang)
    elif idx == 11:
        render_view_models_shap(serving, summaries, theme, lang=lang)
    elif idx == 12:
        render_view_live_radar_v6(v6_live, summaries, theme, lang=lang)
    elif idx == 13:
        render_view_monte_carlo(serving, theme, cyclical_audit=cyclical_audit, lang=lang)
    elif idx == 14:
        render_view_clv_kelly_forensics(serving, theme, lang=lang)

    render_footer_author(theme, lang=lang)


if __name__ == "__main__":
    main()
