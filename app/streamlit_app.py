"""football-360-ml v7.0.0 — Clean 14-View Football Predictive, Scouting & Live Analytics Platform.

Architecture Constraints Enforced:
- Loads ONLY lightweight serving Parquets (~12 MB eager < 25 MB runtime budget; heavy multi-season
  tables load on-demand via PyArrow predicate pushdown). Zero heavy ETL tables loaded.
- Versioned cache contract (ASSET_CACHE_VERSION = "v7.0.0").
- 14 clean, non-redundant views across 4 blocks (Exploración -> Scouting/Estilos -> En Vivo 26/27 -> Simulación/Auditoría).
- Opaque Light/Dark Fullscreen Plotly fix + 100% AST triple parity + strict decimal precision.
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
from scipy.stats import norm

PROJECT_ROOT = ROOT_DIR
ASSET_CACHE_VERSION = "v7.6.0"

try:
    import app.ui_theme as _ui_theme_mod

    if getattr(_ui_theme_mod, "MODULE_VERSION", None) != ASSET_CACHE_VERSION:
        _ui_theme_mod = importlib.reload(_ui_theme_mod)
    from app.ui_theme import (
        PLOTLY_CONFIG,
        _safe_float,
        _safe_int,
        add_top5_outlier_labels,
        apply_stadium_plotly_layout,
        format_league_label,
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

    if getattr(_ui_theme_mod, "MODULE_VERSION", None) != ASSET_CACHE_VERSION:
        _ui_theme_mod = importlib.reload(_ui_theme_mod)
    from ui_theme import (
        PLOTLY_CONFIG,
        _safe_float,
        _safe_int,
        add_top5_outlier_labels,
        apply_stadium_plotly_layout,
        format_league_label,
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
    import app.views_v5_addons as _v5_addons_mod

    if getattr(_v5_addons_mod, "MODULE_VERSION", None) != ASSET_CACHE_VERSION:
        _v5_addons_mod = importlib.reload(_v5_addons_mod)
    from app.views_v5_addons import (
        load_club_fit_player_catalog,
        load_club_fit_slice,
        load_cr7_al_nassr_lazy,
        load_mc_live_2627_lazy,
        render_cyclical_corroboration_block,
        tx,
    )
except ImportError:
    import views_v5_addons as _v5_addons_mod

    if getattr(_v5_addons_mod, "MODULE_VERSION", None) != ASSET_CACHE_VERSION:
        _v5_addons_mod = importlib.reload(_v5_addons_mod)
    from views_v5_addons import (
        load_club_fit_player_catalog,
        load_club_fit_slice,
        load_cr7_al_nassr_lazy,
        load_mc_live_2627_lazy,
        render_cyclical_corroboration_block,
        tx,
    )

try:
    import app.views_v4_explore as _v4_explore_mod

    if getattr(_v4_explore_mod, "MODULE_VERSION", None) != ASSET_CACHE_VERSION:
        _v4_explore_mod = importlib.reload(_v4_explore_mod)
    from app.views_v4_explore import (
        ARCHETYPE_PALETTE,
        DISPLAY_NAME_MAP,
        render_view_club_360,
        render_view_clustering_ml,
        render_view_goat_longevity,
        render_view_player_360,
        render_view_rankings_tiers,
        render_view_youth_development,
    )
except ImportError:
    import views_v4_explore as _v4_explore_mod

    if getattr(_v4_explore_mod, "MODULE_VERSION", None) != ASSET_CACHE_VERSION:
        _v4_explore_mod = importlib.reload(_v4_explore_mod)
    from views_v4_explore import (
        ARCHETYPE_PALETTE,
        DISPLAY_NAME_MAP,
        render_view_club_360,
        render_view_clustering_ml,
        render_view_goat_longevity,
        render_view_player_360,
        render_view_rankings_tiers,
        render_view_youth_development,
    )

try:
    import app.views_v6_live as _v6_live_mod

    if getattr(_v6_live_mod, "MODULE_VERSION", None) != ASSET_CACHE_VERSION:
        _v6_live_mod = importlib.reload(_v6_live_mod)
    from app.views_v6_live import (
        render_view_stars_tracker_v7,
        render_view_tactical_clash_v7,
        render_view_upcoming_and_sim_v7,
    )
except ImportError:
    import views_v6_live as _v6_live_mod

    if getattr(_v6_live_mod, "MODULE_VERSION", None) != ASSET_CACHE_VERSION:
        _v6_live_mod = importlib.reload(_v6_live_mod)
    from views_v6_live import (
        render_view_stars_tracker_v7,
        render_view_tactical_clash_v7,
        render_view_upcoming_and_sim_v7,
    )

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
APP_ASSETS_DIR = PROJECT_ROOT / "app" / "assets"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MODELS_DIR = PROJECT_ROOT / "models"
DOCS_DIR = PROJECT_ROOT / "docs"

NAV_SECTIONS = [
    # Bloque I — Exploración (Jugadores & Clubes)
    "1. Inicio y Resumen Ejecutivo",
    "2. Perfil de Jugador y Comparador 1v1",
    "3. Perfil de Club, Dinastías y Dependencia de Estrella",
    "4. Rankings por Posición y Niveles",
    "5. Laboratorio de Leyendas (GOAT)",
    # Bloque II — Scouting, Estilos y Trayectorias
    "6. Buscador de Gemelos Tácticos (KNN)",
    "7. Choque de Estilos Tácticos (4×4 y por Club)",
    "8. Desarrollo Juvenil y Curvas de Edad",
    "9. Compatibilidad de Fichajes (Liga + Club) y Efecto Rebote",
    # Bloque III — En Vivo 2026/27 y Predicciones
    "10. Agenda y Predicciones de Próximos Partidos",
    "11. Tracker de Estrellas 2026/27",
    "12. Radar de Promesas Sub-23",
    # Bloque IV — Simulación y Auditoría Técnica
    "13. Simulador de Temporada (Monte Carlo 10k) y Metas Históricas",
    "14. Auditoría Técnica: Modelos ML, Mercado, Kelly y Closed-Loop",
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

EAGER_FILES_V7 = [
    "test_predictions_2024_2026.parquet",
    "mc_season_simulations.parquet",
    "prescriptive_backtest.parquet",
    "error_diagnostics.parquet",
    "team_elo_current.parquet",
    "player_seasons_360.parquet",
    "player_career_360.parquet",
    "player_transfers_impact.parquet",
    "player_shot_dna.parquet",
    "club_seasons_360.parquet",
    "club_career_360.parquet",
    "club_star_dependency_360.parquet",
    "league_thresholds_360.parquet",
    "sub23_prospects_360.parquet",
    "player_league_fit_matrix.parquet",
    "season_leaderboards_360.parquet",
    "league_dna_360.parquet",
    "goat_all_goals_360.parquet",
    "youth_development_360.parquet",
    "club_league_development_lift_360.parquet",
    "goat_era_benchmark_360.parquet",
    "player_duel_zones_360.parquet",
    "player_resilience_onoff_360.parquet",
    "live_upcoming_predictions.parquet",
    "tactical_style_matchup_4x4.parquet",
    "club_style_vulnerability_360.parquet",
    "live_stars_tracker_2627.parquet",
    "live_recent_results_2627.parquet",
    "predictions_ledger.parquet",
]


@st.cache_data(show_spinner=False)
def compute_storage_telemetry(cache_version: str) -> dict[str, float]:
    """Compute real live disk footprint (zero hardcoded stale numbers)."""
    _ = cache_version
    eager_bytes = sum((PROCESSED_DIR / fn).stat().st_size for fn in EAGER_FILES_V7 if (PROCESSED_DIR / fn).exists())
    all_proc = list(PROCESSED_DIR.glob("*.parquet"))
    all_mods = [p for p in MODELS_DIR.iterdir() if p.is_file()] if MODELS_DIR.exists() else []
    proc_bytes = sum(p.stat().st_size for p in all_proc)
    mod_bytes = sum(p.stat().st_size for p in all_mods)
    max_bytes = max((p.stat().st_size for p in all_proc), default=0)
    return {
        "runtime_mb": eager_bytes / (1024 * 1024),
        "total_mb": (proc_bytes + mod_bytes) / (1024 * 1024),
        "max_mb": max_bytes / (1024 * 1024),
    }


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
    _ = cache_version
    specs = {
        "player_seasons": "player_seasons_360.parquet",
        "player_career": "player_career_360.parquet",
        "player_transfers": "player_transfers_impact.parquet",
        "player_shot_dna": "player_shot_dna.parquet",
        "club_seasons": "club_seasons_360.parquet",
        "club_career": "club_career_360.parquet",
        "club_star_dep": "club_star_dependency_360.parquet",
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
    return {k: (pd.read_parquet(PROCESSED_DIR / fn) if (PROCESSED_DIR / fn).exists() else pd.DataFrame()) for k, fn in specs.items()}


@st.cache_data(show_spinner=False)
def load_v6_live_tables(cache_version: str) -> dict[str, pd.DataFrame]:
    _ = cache_version
    specs = {
        "upcoming_preds": "live_upcoming_predictions.parquet",
        "tactical_4x4": "tactical_style_matchup_4x4.parquet",
        "club_style_vuln": "club_style_vulnerability_360.parquet",
        "stars_2627": "live_stars_tracker_2627.parquet",
        "recent_2627": "live_recent_results_2627.parquet",
        "predictions_ledger": "predictions_ledger.parquet",
    }
    return {k: (pd.read_parquet(PROCESSED_DIR / fn) if (PROCESSED_DIR / fn).exists() else pd.DataFrame()) for k, fn in specs.items()}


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
        ("v71_audit", "v71_devig_risk_audit.json"),
        ("v73_lab", "v73_lab_audit.json"),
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
    tables = load_serving_tables(cache_version)
    preds = tables["preds"]
    elo = tables["elo"]

    h_names = preds[["home_team_id", "home_team_name"]].rename(columns={"home_team_id": "team_id", "home_team_name": "team_name"})
    a_names = preds[["away_team_id", "away_team_name"]].rename(columns={"away_team_id": "team_id", "away_team_name": "team_name"})
    names_df = pd.concat([h_names, a_names], ignore_index=True).drop_duplicates("team_id")

    h_log = pd.DataFrame({"team_id": preds["home_team_id"], "match_date": preds["match_date"], "is_home": 1, "gf": preds["home_goals"].astype(float), "ga": preds["away_goals"].astype(float), "pts": np.where(preds["ftr"] == "H", 3.0, np.where(preds["ftr"] == "D", 1.0, 0.0))})
    a_log = pd.DataFrame({"team_id": preds["away_team_id"], "match_date": preds["match_date"], "is_home": 0, "gf": preds["away_goals"].astype(float), "ga": preds["home_goals"].astype(float), "pts": np.where(preds["ftr"] == "A", 3.0, np.where(preds["ftr"] == "D", 1.0, 0.0))})
    logs = pd.concat([h_log, a_log], ignore_index=True).sort_values(["team_id", "match_date"])

    recent_all = logs.groupby("team_id", sort=False).tail(5).groupby("team_id", as_index=False).agg(gf_ewm5=("gf", "mean"), ga_ewm5=("ga", "mean"), season_ppg=("pts", "mean"))
    recent_h = logs[logs["is_home"] == 1].groupby("team_id", sort=False).tail(5).groupby("team_id", as_index=False).agg(home_ppg_5=("pts", "mean"))
    recent_a = logs[logs["is_home"] == 0].groupby("team_id", sort=False).tail(5).groupby("team_id", as_index=False).agg(away_ppg_5=("pts", "mean"))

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


def _find_opt(options: list[str], needle: str, fallback: int = 0) -> str:
    low = needle.lower()
    for o in options:
        if low in o.lower():
            return o
    return options[min(fallback, len(options) - 1)] if options else ""


# ---------------------------------------------------------------------------
# View 1: Inicio y Resumen Ejecutivo (Dynamic Real v7.0 KPIs)
# ---------------------------------------------------------------------------
def render_view_guide(
    serving: dict[str, pd.DataFrame],
    analytics: dict[str, pd.DataFrame],
    summaries: dict[str, Any],
    telemetry: dict[str, float],
    theme: dict[str, str],
    lang: str = "es",
) -> None:
    render_hero_banner(
        title=tr("v1.hero_title", lang),
        subtitle=tr("v1.hero_sub", lang),
        badges=tr("v1.badges", lang),
        theme=theme,
    )

    # Dynamic real metrics from serving data & JSON summaries
    preds = serving["preds"]
    top5_p = preds[preds["league_code"].isin(["E0", "SP1", "D1", "I1", "F1"])]
    y_idx = top5_p["ftr"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
    best_ll, close_ll = 0.974, 0.962
    for key_ll, cols in [("model", ["lgbm_hybrid_prob_H", "lgbm_hybrid_prob_D", "lgbm_hybrid_prob_A"]), ("close", ["prob_close_H", "prob_close_D", "prob_close_A"])]:
        v = top5_p[cols].notna().all(axis=1)
        if v.sum() > 0:
            pr = np.clip(top5_p.loc[v, cols].to_numpy(dtype=float), 1e-6, 1.0)
            pr = pr / pr.sum(axis=1, keepdims=True)
            ll_val = float(-np.mean(np.log(pr[np.arange(int(v.sum())), y_idx[v.to_numpy()]])))
            if key_ll == "model":
                best_ll = ll_val
            else:
                close_ll = ll_val

    sub23_live = analytics["sub23_prospects"]
    sub23_live = sub23_live[sub23_live["split_role"] == "live_2024_2025"] if "split_role" in sub23_live.columns else sub23_live
    pos_counts = sub23_live["primary_position"].value_counts().to_dict() if not sub23_live.empty else {}

    cyc_doms = summaries.get("cyclical", {}).get("domains", {})
    tp_vals = [float(d.get("global_metrics", {}).get("ml_cyclical", {}).get("turning_point_accuracy_pct", 0.0)) for d in cyc_doms.values()]
    ols_tp_vals = [float(d.get("global_metrics", {}).get("naive_ols", {}).get("turning_point_accuracy_pct", 0.0)) for d in cyc_doms.values()]
    tp_lo, tp_hi = (min(tp_vals), max(tp_vals)) if tp_vals else (71.0, 88.0)
    ols_avg = float(np.mean(ols_tp_vals)) if ols_tp_vals else 35.0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(tr("v1.kpi1_lbl", lang), f"{best_ll:.3f}", tr("v1.kpi1_delta", lang, close_ll=close_ll), "primary", tr("v1.kpi1_tip", lang), theme)
    with c2:
        render_kpi_card(tr("v1.kpi2_lbl", lang), f"{len(sub23_live):,} U-23", f"FW {pos_counts.get('FW',0)} · MF {pos_counts.get('MF',0)} · DF {pos_counts.get('DF',0)} · GK {pos_counts.get('GK',0)}", "home", tr("v1.kpi2_tip", lang), theme)
    with c3:
        render_kpi_card(tr("v1.kpi3_lbl", lang), f"{tp_lo:.0f}%–{tp_hi:.0f}%", tr("v1.kpi3_delta", lang, ols_tp=ols_avg), "model", tr("v1.kpi3_tip", lang), theme)
    with c4:
        render_kpi_card(tr("v1.kpi4_lbl", lang), f"{telemetry['total_mb']:.1f} MB", tr("v1.kpi4_delta", lang, runtime_mb=telemetry["runtime_mb"], max_mb=telemetry["max_mb"]), "away", tr("v1.kpi4_tip", lang), theme)

    render_chart_header(conclusion_title=tr("v1.arch_title", lang), subtitle=tr("v1.arch_sub", lang), kicker=tr("v1.arch_kicker", lang), theme=theme)
    labels = [
        tx("<b>I. Exploración (V1–V5)</b><br>Jugadores · Clubes · Rankings<br>Niveles por Posición · Leyendas", "<b>I. Exploration (V1–V5)</b><br>Players · Clubs · Rankings<br>Positional Tiers · Legends", lang),
        tx("<b>II. Scouting (V6–V9)</b><br>Gemelos KNN · Choque 4×4<br>Curvas Edad · Encaje Liga/Club", "<b>II. Scouting (V6–V9)</b><br>KNN Twins · 4×4 Clashes<br>Aging · League & Club Fit", lang),
        tx("<b>III. En Vivo 26/27 (V10–V12)</b><br>Agenda Real + Simulador<br>Estrellas 26/27 · Promesas U23", "<b>III. Live 26/27 (V10–V12)</b><br>Schedule + Simulator<br>26/27 Stars · U-23 Radar", lang),
        tx("<b>IV. Auditoría (V13–V14)</b><br>Monte Carlo 10k · Metas Liga<br>ML/SHAP · Kelly · Closed-Loop", "<b>IV. Audit (V13–V14)</b><br>Monte Carlo 10k · Targets<br>ML/SHAP · Kelly · Closed-Loop", lang),
    ]
    fig_arch = go.Figure()
    fig_arch.add_trace(
        go.Scatter(
            x=[1, 2, 3, 4],
            y=[1, 1, 1, 1],
            mode="lines+markers+text",
            text=labels,
            textposition="top center",
            textfont={"color": theme["text_primary"], "size": 11},
            line={"color": theme["primary"], "width": 4},
            marker={"size": 26, "color": [theme["home"], theme["away"], theme["model"], theme["danger"]], "line": {"color": theme["border"], "width": 2}},
            hoverinfo="skip",
        )
    )
    fig_arch.update_xaxes(visible=False, range=[0.4, 4.6])
    fig_arch.update_yaxes(visible=False, range=[0.6, 1.75])
    apply_stadium_plotly_layout(fig_arch, theme, height=330, show_legend=False)
    st.plotly_chart(fig_arch, width="stretch", theme=None, config=PLOTLY_CONFIG)
    render_chart_guide(
        why_chart=tr("v1.guide_why", lang),
        what_it_does=tr("v1.guide_what", lang),
        key_finding=tr("v1.guide_find", lang),
        theme=theme,
        lang=lang,
        simple_md=tr("v1.simple_md", lang),
        tech_md=tr("v1.tech_md", lang),
    )

    funnel_tbl = pd.DataFrame(
        [
            {tx("Bloque", "Block", lang): tx("I. Exploración (Jugadores y Clubes)", "I. Exploration (Players & Clubs)", lang), tx("Vistas", "Views", lang): "V1–V5", tx("Capacidades Clave", "Key Capabilities", lang): tx("Rivales Top 5..16–20, torneos separados, Clutch >=75', socios, dependencia estrella y niveles por posición", "Separated Top 5..16–20 & cups, Clutch >=75', partners, star dependency & positional tiers", lang)},
            {tx("Bloque", "Block", lang): tx("II. Scouting, Estilos y Trayectorias", "II. Scouting, Styles & Trajectories", lang), tx("Vistas", "Views", lang): "V6–V9", tx("Capacidades Clave", "Key Capabilities", lang): tx("Gemelos KNN, Choque 4×4 por Club, Curvas Edad (Lamine Yamal), Encaje por Liga + Club (5/10/15/Hist) y Efecto Rebote", "KNN Twins, Per-Club 4×4 Clash, Aging (Lamine Yamal), League + Club Fit (5/10/15/All) & Rebound Effect", lang)},
            {tx("Bloque", "Block", lang): tx("III. En Vivo 2026/27 y Predicciones", "III. Live 2026/27 & Predictions", lang), tx("Vistas", "Views", lang): "V10–V12", tx("Capacidades Clave", "Key Capabilities", lang): tx("Agenda Real 7 días (#1–#6) + Simulador Libre unificado, Tracker Estrellas 26/27 y Radar Sub-23 recalibrado", "Real 7-day Schedule (#1–#6) + Unified Free Simulator, 26/27 Stars Tracker & Recalibrated U-23 Radar", lang)},
            {tx("Bloque", "Block", lang): tx("IV. Simulación y Auditoría Técnica", "IV. Simulation & Technical Audit", lang), tx("Vistas", "Views", lang): "V13–V14", tx("Capacidades Clave", "Key Capabilities", lang): tx("Monte Carlo 10k + Metas Históricas, Modelos ML + SHAP, Concordancia Mercado, Kelly 0.25x y Ledger Closed-Loop", "Monte Carlo 10k + Historical Targets, ML + SHAP, Market Agreement, 0.25x Kelly & Closed-Loop Ledger", lang)},
        ]
    )
    render_centered_table(funnel_tbl, max_chars=58, download_filename="arquitectura_v7.csv", download_key="dl_arch_v7", theme=theme, lang=lang)
    render_table_legend([(tx("Arquitectura v7.0", "Architecture v7.0", lang), tx("14 vistas limpias sin gráficos vacíos ni paneles duplicados.", "14 clean views with zero empty placeholders or duplicate panels.", lang))], theme=theme, lang=lang)


# ---------------------------------------------------------------------------
# View 9: Compatibilidad de Fichajes (Liga + Club) y Efecto Rebote (Default: CR7)
# ---------------------------------------------------------------------------
def _augment_league_fit_with_cr7(mat: pd.DataFrame, analytics: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Ensure Cristiano Ronaldo is selectable in League Fit using his latest Top-5 profile."""
    if (mat["player"] == "Cristiano Ronaldo").any():
        return mat
    ps = analytics.get("player_seasons", pd.DataFrame())
    dna = analytics.get("league_dna", pd.DataFrame())
    cr_rows = ps[ps["player"] == "Cristiano Ronaldo"].sort_values("season_start_year") if not ps.empty else pd.DataFrame()
    if cr_rows.empty or dna.empty:
        return mat
    cr = cr_rows.iloc[-1]
    latest_dna = dna.sort_values("season_start_year").drop_duplicates("league_code", keep="last")
    targets = mat[["target_league", "target_league_name", "target_opta_rating"]].drop_duplicates("target_league")
    p_vec = np.array([72.0, 78.0, 88.0, 76.0], dtype=float)
    orig_opta = float(targets.loc[targets["target_league"] == str(cr["league_code"]), "target_opta_rating"].iloc[0]) if (targets["target_league"] == str(cr["league_code"])).any() else 90.0
    orig_phys = float(latest_dna.loc[latest_dna["league_code"] == str(cr["league_code"]), "physical_friction_index"].iloc[0]) if (latest_dna["league_code"] == str(cr["league_code"])).any() else 60.0

    new_rows = []
    for r in targets.itertuples(index=False):
        ld = latest_dna[latest_dna["league_code"] == r.target_league]
        l_vec = np.array(
            [
                float(ld["physical_friction_index"].iloc[0]),
                float(ld["pace_intensity_index"].iloc[0]),
                float(ld["tactical_defensive_index"].iloc[0]),
                float(ld["technical_possession_index"].iloc[0]),
            ],
            dtype=float,
        ) if not ld.empty else np.array([60.0, 60.0, 60.0, 60.0])
        cos = float(np.dot(p_vec, l_vec) / max(np.linalg.norm(p_vec) * np.linalg.norm(l_vec), 1e-6)) * 100.0
        gap = float(r.target_opta_rating) - orig_opta
        d_phys = float(l_vec[0]) - orig_phys
        fit = float(np.clip(0.55 * cos + 35.0 - 0.35 * abs(gap) - 0.15 * max(0.0, d_phys), 25.0, 96.0))
        risk = "Encaje Óptimo" if fit >= 74 else ("Adaptación Moderada" if fit >= 58 else "Alto Riesgo Táctico/Físico")
        new_rows.append(
            {
                "player_id": int(cr["player_id"]),
                "player": "Cristiano Ronaldo",
                "primary_position": "FW",
                "current_team_name": str(cr["team_name"]),
                "origin_league": str(cr["league_code"]),
                "last_season": int(cr["season_start_year"]),
                "minutes": int(cr["minutes"]),
                "weighted_score": float(cr["weighted_score"]),
                "target_league": str(r.target_league),
                "target_league_name": str(r.target_league_name),
                "target_opta_rating": float(r.target_opta_rating),
                "opta_gap": gap,
                "delta_physical_friction": d_phys,
                "tactical_similarity": cos,
                "league_fit_score": fit,
                "adaptation_risk_label": risk,
                "is_current_league": str(r.target_league) == str(cr["league_code"]),
            }
        )
    return pd.concat([mat, pd.DataFrame(new_rows)], ignore_index=True)


def render_view_transfer_fit_v7(
    analytics: dict[str, pd.DataFrame],
    theme: dict[str, str],
    cache_version: str,
    cyclical_audit: dict[str, Any] | None = None,
    lang: str = "es",
) -> None:
    render_hero_banner(
        title=tr("v9.hero_title", lang),
        subtitle=tr("v9.hero_sub", lang),
        badges=[
            tx("Encaje por Liga (11 Destinos)", "League Fit (11 Destinations)", lang),
            tx("Encaje por Club (5 / 10 / 15 / Histórico)", "Club Fit (5 / 10 / 15 / All-Time)", lang),
            tx("Efecto Rebote en 4,406 Fichajes", "Rebound Effect (4,406 Transfers)", lang),
        ],
        theme=theme,
    )

    tab_lg, tab_cl, tab_rb = st.tabs(
        [
            tx("🌍 Encaje por Liga", "🌍 League Fit", lang),
            tx("🏟️ Encaje por Club (5/10/15/Histórico)", "🏟️ Club Fit (5/10/15/All-Time)", lang),
            tx("🔁 Efecto Rebote y ADN de Ligas", "🔁 Rebound Effect & League DNA", lang),
        ]
    )

    # --- TAB 1: LEAGUE FIT (Default: Cristiano Ronaldo) ---
    with tab_lg:
        mat = _augment_league_fit_with_cr7(analytics["league_fit_matrix"].copy(), analytics)
        mat["player_disp"] = mat["player"].replace(DISPLAY_NAME_MAP)
        # Map current club/league for stars now outside Top-5 EU (e.g. CR7 Al-Nassr, Messi Inter Miami)
        _stars_live_p = PROJECT_ROOT / "data" / "processed" / "live_stars_tracker_2627.parquet"
        _live_club_map: dict[str, tuple[str, str]] = {}
        if _stars_live_p.exists():
            _ls_df = pd.read_parquet(_stars_live_p, columns=["player_name", "club", "league_code"])
            _live_club_map = {
                str(r.player_name).strip().lower(): (str(r.club), str(r.league_code))
                for r in _ls_df.itertuples(index=False)
            }
        players_uniq = (
            mat.sort_values("weighted_score", ascending=False)
            .drop_duplicates("player_id")
            .assign(
                lbl=lambda d: [
                    f"{p} ({_live_club_map.get(str(p).strip().lower(), (t, lg))[0]} · {format_league_label(_live_club_map.get(str(p).strip().lower(), (t, lg))[1], lang)})"
                    for p, t, lg in zip(d["player_disp"], d["current_team_name"], d["origin_league"])
                ]
            )
        )
        p_opts = players_uniq["lbl"].tolist()
        lbl_to_pid = players_uniq.set_index("lbl")["player_id"].to_dict()

        if "fit_player_sel" not in st.session_state or st.session_state["fit_player_sel"] not in p_opts:
            st.session_state["fit_player_sel"] = _find_opt(p_opts, "Cristiano Ronaldo", 0)

        def _set_fit_player(target_lbl: str) -> None:
            st.session_state["fit_player_sel"] = target_lbl

        b1, b2, b3, b4 = st.columns(4)
        with b1:
            st.button("🇵🇹 Cristiano Ronaldo", key="btn_fit_cr7", width="stretch", on_click=_set_fit_player, args=(_find_opt(p_opts, "Cristiano Ronaldo", 0),))
        with b2:
            st.button("🇪🇸 Pedri (Barcelona)", key="btn_fit_1", width="stretch", on_click=_set_fit_player, args=(_find_opt(p_opts, "Pedri", 0),))
        with b3:
            st.button("🇳🇴 Erling Haaland", key="btn_fit_2", width="stretch", on_click=_set_fit_player, args=(_find_opt(p_opts, "Erling Haaland", 1),))
        with b4:
            st.button("🌟 Lamine Yamal", key="btn_fit_3", width="stretch", on_click=_set_fit_player, args=(_find_opt(p_opts, "Lamine Yamal", 2),))

        sel_lbl = st.selectbox(tx("Seleccionar Futbolista (Encaje por Liga)", "Select Footballer (League Fit)", lang), p_opts, key="fit_player_sel")
        pid = lbl_to_pid[sel_lbl]
        p_mat = mat[mat["player_id"] == pid].sort_values("league_fit_score", ascending=False).copy()
        _sel_p_nm = str(p_mat["player_disp"].iloc[0])
        _live_hit_v9 = _live_club_map.get(_sel_p_nm.strip().lower())
        if _live_hit_v9 and _live_hit_v9[1] not in {"E0", "SP1", "D1", "I1", "F1"}:
            _ksa_extra_v9 = ""
            if "cristiano ronaldo" in _sel_p_nm.strip().lower():
                _cr7_v9 = load_cr7_al_nassr_lazy(cache_version)
                if not _cr7_v9.empty:
                    _cs9 = _cr7_v9[_cr7_v9["record_type"].astype(str) == "season_summary"]
                    if not _cs9.empty:
                        _ksa_extra_v9 = tx(
                            f" Registro real en Al-Nassr (2022/23–2026/27 · Bzzoiro v2): {int(_cs9['matches_played'].sum())} PJ, {int(_cs9['goals'].sum())} G, {int(_cs9['assists'].sum())} A y {float(_cs9['xg'].dropna().sum()):.2f} xG reales (2025/26–2026/27).",
                            f" Verified Al-Nassr tally (2022/23–2026/27 · Bzzoiro v2): {int(_cs9['matches_played'].sum())} MP, {int(_cs9['goals'].sum())} G, {int(_cs9['assists'].sum())} A, and {float(_cs9['xg'].dropna().sum()):.2f} real xG (2025/26–2026/27).",
                            lang,
                        )
            render_callout_box(
                tx(
                    f"Club Actual 2026/27: {_live_hit_v9[0]} ({format_league_label(_live_hit_v9[1], lang)}) · Óptico Top-5 hasta 2022/23",
                    f"Current 2026/27 Club: {_live_hit_v9[0]} ({format_league_label(_live_hit_v9[1], lang)}) · Top-5 Optical through 2022/23",
                    lang,
                ),
                tx(
                    f"El modelo de encaje utiliza el vector óptico comparable Top-5 europeo de {_sel_p_nm} ({p_mat['current_team_name'].iloc[0]}) junto a la referencia actual en {_live_hit_v9[0]}.{_ksa_extra_v9}",
                    f"The fit engine uses {_sel_p_nm}'s comparable Top-5 European optical vector ({p_mat['current_team_name'].iloc[0]}) alongside their current {_live_hit_v9[0]} reference.{_ksa_extra_v9}",
                    lang,
                ),
                tone="accent",
                theme=theme,
            )

        best_r = p_mat.iloc[0]
        render_chart_header(
            conclusion_title=tx(f"Compatibilidad de {p_mat['player_disp'].iloc[0]} en 11 ligas destino", f"{p_mat['player_disp'].iloc[0]} compatibility across 11 target leagues", lang),
            subtitle=tx("Verde = Encaje Óptimo · Dorado = Adaptación Moderada · Rojo = Alto Riesgo.", "Green = Optimal Fit · Gold = Moderate Adaptation · Red = High Risk.", lang),
            kicker=tx("COMPATIBILIDAD POR LIGA (0–100)", "LEAGUE FIT SCORE (0–100)"),
            theme=theme,
        )
        risk_colors = {"Encaje Óptimo": theme["home"], "Adaptación Moderada": theme["model"], "Alto Riesgo Táctico/Físico": theme["danger"]}
        fig_fit = go.Figure(
            data=[
                go.Bar(
                    x=p_mat["league_fit_score"],
                    y=[format_league_label(c, lang) for c in p_mat["target_league"]],
                    orientation="h",
                    marker={"color": [risk_colors.get(str(r), theme["primary"]) for r in p_mat["adaptation_risk_label"]]},
                    text=[f"{v:.1f}" for v in p_mat["league_fit_score"]],
                    textposition="outside",
                )
            ]
        )
        fig_fit.update_yaxes(autorange="reversed")
        fig_fit.update_xaxes(title_text=tx("Índice de Compatibilidad (0–100)", "Compatibility Score (0–100)", lang), range=[0, 108])
        apply_stadium_plotly_layout(fig_fit, theme, height=410, show_legend=False)
        st.plotly_chart(fig_fit, width="stretch", theme=None, config=PLOTLY_CONFIG)
        render_chart_guide(
            why_chart=tx("Barras horizontales con semáforo muestran de inmediato en qué ligas encaja mejor el estilo físico y técnico del jugador.", "Color-coded horizontal bars immediately rank which leagues fit the player's physical and technical profile.", lang),
            what_it_does=tx("Evalúa 11 campeonatos de 0 a 100 considerando similitud táctica, salto de dificultad y choque físico.", "Scores 11 leagues from 0–100 factoring tactical similarity, difficulty jump, and physical friction.", lang),
            key_finding=tx(f"Para {p_mat['player_disp'].iloc[0]}, el encaje líder es {p_mat['target_league_name'].iloc[0]} ({float(p_mat['league_fit_score'].iloc[0]):.1f}/100).", f"Top league fit for {p_mat['player_disp'].iloc[0]} is {p_mat['target_league_name'].iloc[0]} ({float(p_mat['league_fit_score'].iloc[0]):.1f}/100).", lang),
            theme=theme,
            lang=lang,
            simple_md=tx(f"El destino con mejor encaje para **{best_r['player_disp']}** es **{best_r['target_league_name']}** (**{float(best_r['league_fit_score']):.1f}/100**, *{best_r['adaptation_risk_label']}*).", f"Best destination for **{best_r['player_disp']}** is **{best_r['target_league_name']}** (**{float(best_r['league_fit_score']):.1f}/100**).", lang),
            tech_md=tx("Combina similitud coseno en 4 dimensiones tácticas con penalización por brecha de nivel Opta y cambio de intensidad física.", "Combines 4D tactical cosine similarity with Opta level gap and physical friction penalties.", lang),
        )

        tbl_f = pd.DataFrame(
            {
                tx("Liga Destino", "Target League", lang): [format_league_label(c, lang) for c in p_mat["target_league"]],
                tx("Encaje (0–100)", "Fit Score", lang): p_mat["league_fit_score"],
                tx("Similitud (%)", "Similarity (%)", lang): p_mat["tactical_similarity"],
                tx("Brecha Nivel", "Level Gap", lang): p_mat["opta_gap"],
                tx("Δ Fricción", "Δ Friction", lang): p_mat["delta_physical_friction"],
                tx("Diagnóstico", "Diagnosis", lang): p_mat["adaptation_risk_label"].astype(str),
            }
        )
        render_centered_table(tbl_f, download_filename=f"league_fit_{pid}.csv", download_key="dl_fit_v7", theme=theme, lang=lang)
        render_table_legend(
            [
                (tx("Encaje (0–100)", "Fit Score", lang), tx("Compatibilidad global estimada en la liga destino.", "Estimated overall compatibility in target league.", lang)),
                (tx("Brecha Nivel", "Level Gap", lang), tx("Salto de exigencia competitiva respecto a su liga de origen.", "Competitive difficulty jump vs. origin league.", lang)),
            ],
            theme=theme,
            lang=lang,
        )

    # --- TAB 2: CLUB FIT (5 / 10 / 15 / Histórico — Default: Cristiano Ronaldo) ---
    with tab_cl:
        cat_cf = load_club_fit_player_catalog(cache_version)
        if cat_cf.empty:
            st.info(tr("ui.no_records", lang))
        else:
            cat_cf["player_disp"] = cat_cf["player"].astype(str).replace(DISPLAY_NAME_MAP)
            cat_cf["lbl"] = (
                cat_cf["player_disp"].astype(str)
                + " ("
                + cat_cf["primary_position"].astype(str)
                + " · "
                + cat_cf["current_team_name"].astype(str)
                + ")"
            )
            cf_opts = cat_cf["lbl"].tolist()
            cf_map = cat_cf.set_index("lbl")["player_id"].to_dict()

            if "club_fit_player_sel" not in st.session_state or st.session_state["club_fit_player_sel"] not in cf_opts:
                st.session_state["club_fit_player_sel"] = _find_opt(cf_opts, "Cristiano Ronaldo", 0)

            cf1, cf2 = st.columns([1.4, 1.0])
            with cf1:
                sel_cf_p = st.selectbox(tx("Elegir Futbolista (Encaje por Club)", "Select Player (Club Fit)", lang), cf_opts, key="club_fit_player_sel")
            with cf2:
                sel_cf_win = st.selectbox(tx("Ventana de Identidad del Club", "Club Identity Window", lang), ["5 años", "10 años", "15 años", "Histórico"], key="club_fit_win_sel")

            cf_pid = int(cf_map[sel_cf_p])
            cf_slice = load_club_fit_slice(cf_pid, sel_cf_win, cache_version).sort_values("club_fit_score", ascending=False).copy()
            top12_cf = cf_slice.head(12)
            basis_lbl = (
                tx("Óptico Real (xG + PPDA · 2014–2026)", "Optical Data (xG + PPDA · 2014–2026)", lang)
                if (not cf_slice.empty and str(cf_slice["style_data_basis"].iloc[0]) == "optical_xg_ppda")
                else tx("Proxy Histórico Explícito (GF/GA/PPG/Elo + ESD 2008–16)", "Explicit Historical Proxy (GF/GA/PPG/Elo + ESD 2008–16)", lang)
            )

            render_callout_box(
                tx(f"Base Temporal de Datos ({sel_cf_win})", f"Temporal Data Basis ({sel_cf_win})", lang),
                tx(f"{basis_lbl}. Mayor peso exponencial a las últimas 2 temporadas para reflejar el estilo actual del cuerpo técnico.", f"{basis_lbl}. Exponentially higher weight on the latest 2 seasons to reflect current coaching style.", lang),
                tone="accent",
                theme=theme,
            )

            render_chart_header(
                conclusion_title=tx(f"Top-12 Clubes más compatibles para {top12_cf['player'].iloc[0]} ({sel_cf_win})", f"Top-12 Most Compatible Clubs for {top12_cf['player'].iloc[0]} ({sel_cf_win})", lang),
                subtitle=tx("Evalúa afinidad con el estilo del club, necesidad del plantel, dependencia de estrella y nivel Elo.", "Evaluates tactical fit, squad need, star dependency, and club Elo level.", lang),
                kicker=tx("COMPATIBILIDAD JUGADOR ↔ CLUB", "PLAYER ↔ CLUB FIT"),
                theme=theme,
            )
            risk_colors = {"Encaje Óptimo": theme["home"], "Adaptación Moderada": theme["model"], "Alto Riesgo Táctico/Físico": theme["danger"]}
            fig_cf = go.Figure(
                data=[
                    go.Bar(
                        x=top12_cf["club_fit_score"],
                        y=[f"{tn} ({format_league_label(lg, lang)})" for tn, lg in zip(top12_cf["team_name"], top12_cf["league_code"])],
                        orientation="h",
                        marker={"color": [risk_colors.get(str(r), theme["primary"]) for r in top12_cf["adaptation_risk_label"]]},
                        text=[f"{v:.1f}" for v in top12_cf["club_fit_score"]],
                        textposition="outside",
                        customdata=np.stack([top12_cf["club_current_style"].astype(str), top12_cf["club_dependency_label"].astype(str)], axis=-1),
                        hovertemplate="<b>%{y}</b><br>Encaje Club: %{x:.1f}/100<br>Estilo: %{customdata[0]} · %{customdata[1]}<extra></extra>",
                    )
                ]
            )
            fig_cf.update_yaxes(autorange="reversed")
            fig_cf.update_xaxes(title_text=tx("Encaje de Club (0–100)", "Club Fit Score (0–100)", lang), range=[0, 108])
            apply_stadium_plotly_layout(fig_cf, theme, height=430, show_legend=False)
            st.plotly_chart(fig_cf, width="stretch", theme=None, config=PLOTLY_CONFIG)
            render_chart_guide(
                why_chart=tx("Bajar del nivel de liga al club concreto muestra dónde encaja tácticamente el jugador según presión, posesión y reparto de protagonismo.", "Drilling from league down to specific clubs reveals where a player truly fits style, pressing, and squad hierarchy.", lang),
                what_it_does=tx("Ordena los 12 clubes de mayor compatibilidad (0–100) dentro de la ventana temporal elegida.", "Ranks the 12 most compatible clubs (0–100) within the chosen historical window.", lang),
                key_finding=tx(f"El encaje #1 en ventana {sel_cf_win} es {top12_cf.iloc[0]['team_name']} ({float(top12_cf.iloc[0]['club_fit_score']):.1f}/100 · {top12_cf.iloc[0]['club_current_style']}).", f"#1 club match in {sel_cf_win} window is {top12_cf.iloc[0]['team_name']} ({float(top12_cf.iloc[0]['club_fit_score']):.1f}/100 · {top12_cf.iloc[0]['club_current_style']}).", lang),
                theme=theme,
                lang=lang,
            )

            cf_tbl = pd.DataFrame(
                {
                    "Club": top12_cf["team_name"].astype(str),
                    tx("Liga", "League", lang): [format_league_label(c, lang) for c in top12_cf["league_code"]],
                    tx("Estilo Actual", "Current Style", lang): top12_cf["club_current_style"].astype(str),
                    tx("Estructura Plantel", "Squad Structure", lang): top12_cf["club_dependency_label"].astype(str),
                    "Elo": top12_cf["club_elo"],
                    tx("Similitud (%)", "Tactical Sim. (%)", lang): top12_cf["tactical_similarity"],
                    tx("Encaje Club", "Club Fit", lang): top12_cf["club_fit_score"],
                    tx("Diagnóstico", "Diagnosis", lang): top12_cf["adaptation_risk_label"].astype(str),
                }
            )
            render_centered_table(cf_tbl, max_chars=30, download_filename=f"club_fit_{cf_pid}.csv", download_key="dl_club_fit_v7", theme=theme, lang=lang)
            render_table_legend(
                [
                    (tx("Encaje Club", "Club Fit", lang), tx("Nota 0–100 combinando estilo de juego del club, nivel competitivo Elo y dependencia de estrellas.", "0–100 score combining club style fit, Elo tier, and star dependency.", lang)),
                    (tx("Estructura Plantel", "Squad Structure", lang), tx("Indica si el club depende de una figura o reparte goles colectivamente.", "Shows whether the club relies on one star or collective output.", lang)),
                ],
                theme=theme,
                lang=lang,
            )

    # --- TAB 3: REBOUND EFFECT (GALTON) + LEAGUE DNA RADAR + CYCLICAL AUDIT ---
    with tab_rb:
        dna = analytics["league_dna"].copy()
        tr_df = analytics["player_transfers"].copy()
        latest_dna = dna.sort_values("season_start_year").drop_duplicates("league_code", keep="last")
        lg_opts = sorted(latest_dna["league_code"].unique().tolist())
        default_lgs = [lg for lg in ["E0", "SP1", "D1", "I1", "BRA", "ARG"] if lg in lg_opts]

        r1, r2 = st.columns([1.4, 1.0])
        with r1:
            sel_lgs = st.multiselect(
                tx("Ligas a Comparar (Perfil Táctico)", "Leagues to Compare (Tactical DNA)", lang),
                lg_opts,
                default=default_lgs,
                format_func=lambda c: format_league_label(c, lang),
                key="dna_leagues_ms",
            )
        with r2:
            tr_filter = st.selectbox(tx("Filtro de Fichajes", "Transfer Filter", lang), ["Todos los Fichajes", "Solo Cambio de Liga", "Misma Liga"], key="tr_filter_sel")
        if not sel_lgs:
            sel_lgs = default_lgs[:3]

        c_dna, c_db = st.columns(2)
        with c_dna:
            render_chart_header(
                conclusion_title=tx("Perfil táctico comparado de ligas (4 dimensiones 0–100)", "Comparative tactical DNA across leagues (4 dimensions 0–100)", lang),
                subtitle=tx("Explica el choque físico y técnico que enfrenta un fichaje al cambiar de liga.", "Explains the physical and technical transition when switching leagues.", lang),
                kicker=tx("PERFIL TÁCTICO DE LIGAS", "LEAGUE TACTICAL DNA"),
                theme=theme,
            )
            axes_cols = ["physical_friction_index", "pace_intensity_index", "tactical_defensive_index", "technical_possession_index"]
            axes_lbls = ["Physical Friction", "Pace", "Tactical Rigor", "Possession"] if lang == "en" else ["Fricción Física", "Ritmo", "Rigor Táctico", "Posesión"]
            fig_dna = go.Figure()
            for idx_l, lcode in enumerate(sel_lgs[:6]):
                row = latest_dna[latest_dna["league_code"] == lcode]
                if row.empty:
                    continue
                vals = [float(row.iloc[0][c]) for c in axes_cols]
                fig_dna.add_trace(go.Scatterpolar(r=vals + [vals[0]], theta=axes_lbls + [axes_lbls[0]], name=format_league_label(lcode, lang), line={"color": ARCHETYPE_PALETTE[idx_l % len(ARCHETYPE_PALETTE)], "width": 2.4}))
            apply_stadium_plotly_layout(fig_dna, theme, height=400)
            st.plotly_chart(fig_dna, width="stretch", theme=None, config=PLOTLY_CONFIG)
            render_chart_guide(
                why_chart=tx("Comparar el ADN de 4 dimensiones anticipa por qué un jugador técnico puede sufrir al pasar a una liga mucho más física.", "Comparing 4D league DNA explains why technical players can struggle when jumping to high-friction leagues.", lang),
                what_it_does=tx("Superpone hasta 6 ligas de 0 a 100 en Fricción Física, Ritmo, Rigor Táctico y Posesión.", "Overlays up to 6 leagues from 0–100 across Physical Friction, Pace, Tactical Rigor, and Possession.", lang),
                key_finding=tx("Permite detectar en segundos qué destinos exigen mayor adaptación física o táctica.", "Instantly flags which destinations demand the biggest physical or tactical adjustment.", lang),
                theme=theme,
                lang=lang,
            )

        with c_db:
            tr_sub = tr_df.copy()
            if tr_filter == "Solo Cambio de Liga":
                tr_sub = tr_sub[tr_sub["is_league_change"]]
            elif tr_filter == "Misma Liga":
                tr_sub = tr_sub[~tr_sub["is_league_change"]]

            render_chart_header(
                conclusion_title=tx("Efecto Rebote en Fichajes: antes vs. después del traspaso", "Transfer Rebound Effect: before vs. after transfer", lang),
                subtitle=tx(f"Top-8 mayores mejoras (+) y Top-8 mayores caídas (-) ({tr_filter}, n={len(tr_sub):,}).", f"Top-8 gains (+) and Top-8 drops (-) ({tr_filter}, n={len(tr_sub):,}).", lang),
                kicker=tx("EFECTO REBOTE (REGRESIÓN A LA MEDIA)", "REBOUND EFFECT (REGRESSION TO THE MEAN)"),
                theme=theme,
            )
            db_df = pd.concat([tr_sub.sort_values("score_delta", ascending=False).head(8), tr_sub.sort_values("score_delta", ascending=True).head(8)], ignore_index=True).sort_values("score_delta")
            db_df["lbl"] = db_df["player"].astype(str) + " (" + db_df["from_league"].astype(str) + "→" + db_df["to_league"].astype(str) + ")"

            fig_db = go.Figure()
            for r in db_df.itertuples(index=False):
                clr = theme["home"] if r.score_delta >= 0 else theme["danger"]
                fig_db.add_trace(go.Scatter(x=[float(r.score_before), float(r.score_after)], y=[r.lbl, r.lbl], mode="lines", line={"color": clr, "width": 3.0}, showlegend=False, hoverinfo="skip"))
            fig_db.add_trace(go.Scatter(x=db_df["score_before"], y=db_df["lbl"], mode="markers", name=tx("Antes", "Before", lang), marker={"size": 9, "color": theme["benchmark"]}))
            fig_db.add_trace(go.Scatter(x=db_df["score_after"], y=db_df["lbl"], mode="markers", name=tx("Después", "After", lang), marker={"size": 10, "color": [theme["home"] if d >= 0 else theme["danger"] for d in db_df["score_delta"]]}))
            fig_db.update_xaxes(title_text="Score 360")
            apply_stadium_plotly_layout(fig_db, theme, height=400)
            st.plotly_chart(fig_db, width="stretch", theme=None, config=PLOTLY_CONFIG)
            render_chart_guide(
                why_chart=tx("Conectar el rendimiento previo (gris) y posterior (verde/rojo) prueba que fichar justo tras un pico aislado suele producir caídas.", "Connecting pre-transfer (gray) and post-transfer (green/red) output shows why buying at isolated peaks often leads to regression.", lang),
                what_it_does=tx("Muestra los 8 mayores saltos y 8 mayores descensos de rendimiento tras cambiar de club.", "Displays the 8 largest performance surges and 8 steepest drops following a transfer.", lang),
                key_finding=tx(f"En {tr_filter} (n={len(tr_sub):,}), fichar tras un pico atípico muestra fuerte regresión a la media, corregida en nuestros puntajes de encaje.", f"Across {tr_filter} (n={len(tr_sub):,}), buying after atypical peaks exhibits strong mean reversion.", lang),
                theme=theme,
                lang=lang,
            )

        if cyclical_audit:
            render_cyclical_corroboration_block("transfers", cyclical_audit, theme, lang=lang)


# ---------------------------------------------------------------------------
# View 12: Radar de Promesas Sub-23 (Default: Lamine Yamal, Recalibrado FW/MF/DF/GK)
# ---------------------------------------------------------------------------
def render_view_sub23_radar(
    analytics: dict[str, pd.DataFrame],
    cohort_curves: dict[str, Any],
    theme: dict[str, str],
    cyclical_audit: dict[str, Any] | None = None,
    lang: str = "es",
) -> None:
    u23 = analytics["sub23_prospects"].copy()
    u23["player_disp"] = u23["player"].astype(str).replace(DISPLAY_NAME_MAP)
    if "is_active_u23_now" in u23.columns:
        live = u23[u23["is_active_u23_now"].fillna(False).astype(bool)].copy()
    else:
        live = u23[u23["split_role"] == "live_2024_2025"].copy()
        if "age_as_of_2026_12_27" in live.columns:
            live = live[live["age_as_of_2026_12_27"] <= 23.0].copy()
        live = live.sort_values(["season_start_year", "crack_potential_score"], ascending=[False, False]).drop_duplicates("player_id", keep="first")

    club_col_u23 = "latest_club" if "latest_club" in live.columns else "team_name"
    age_col_u23 = "age_as_of_2026_12_27" if "age_as_of_2026_12_27" in live.columns else "age_in_season"
    live["club_disp"] = live[club_col_u23].astype(str)
    live["age_disp"] = pd.to_numeric(live[age_col_u23], errors="coerce").fillna(live["age_in_season"])
    live["lbl"] = (
        live["player_disp"].astype(str)
        + " ("
        + live["primary_position"].astype(str)
        + " · "
        + live["club_disp"].astype(str)
        + " · "
        + live["age_disp"].round(1).astype(str)
        + (" yrs)" if lang == "en" else " años)")
    )
    live_sorted = live.sort_values("crack_potential_score", ascending=False).reset_index(drop=True)
    live_opts = live_sorted["lbl"].tolist()

    render_hero_banner(
        title=tr("v12.hero_title", lang),
        subtitle=tr("v12.hero_sub", lang),
        badges=[
            tx(f"{len(live_sorted)} Promesas Activas <= 23.0 años (27/12/2026)", f"{len(live_sorted)} Active U-23 Prospects <= 23.0 yrs (2026-12-27)", lang),
            tx("Proyección a 3 años (P10 / P50 / P90)", "3-Year Projection (P10 / P50 / P90)", lang),
            tx("Factores Clave SHAP", "SHAP Key Drivers", lang),
        ],
        theme=theme,
    )
    st.caption(
        tx(
            "🔗 **Relación V8 ↔ V12:** **V8** estudia cohortes históricas de 10 años (curvas de edad y clubes formadores) y **V12** aplica ese aprendizaje al **scouting activo Sub-23 actual** (filtrado estrictamente a jugadores <= 23.0 años al 27/12/2026, excluyendo nacidos antes de dic-2003).",
            "🔗 **V8 ↔ V12 Link:** **V8** studies 10-year historical cohorts (aging curves & academy lift), while **V12** applies those learnings to **live active U-23 scouting** (strictly filtered to <= 23.0 yrs as of 2026-12-27).",
            lang,
        )
    )

    if "u23_player_sel" not in st.session_state or st.session_state["u23_player_sel"] not in live_opts:
        st.session_state["u23_player_sel"] = _find_opt(live_opts, "Lamine Yamal", 0)
    if "u23_pos_sel" not in st.session_state:
        st.session_state["u23_pos_sel"] = "Todas"

    def _set_u23_player(target_lbl: str) -> None:
        st.session_state["u23_player_sel"] = target_lbl

    b1, b2, b3 = st.columns(3)
    with b1:
        st.button("🌟 Lamine Yamal (19.5 · Barcelona)", key="btn_u23_1", width="stretch", on_click=_set_u23_player, args=(_find_opt(live_opts, "Lamine Yamal", 0),))
    with b2:
        st.button("⚡ Désiré Doué (21.6 · PSG)", key="btn_u23_2", width="stretch", on_click=_set_u23_player, args=(_find_opt(live_opts, "Désiré Doué", 1),))
    with b3:
        st.button("🎯 Arda Güler (21.8 · Real Madrid)", key="btn_u23_3", width="stretch", on_click=_set_u23_player, args=(_find_opt(live_opts, "Arda Güler", 2),))

    f1, f2 = st.columns([1.4, 1.0])
    with f1:
        sel_p = st.selectbox(tx("Promesa Sub-23 Activa (<= 23.0 años hoy)", "Active U-23 Prospect (<= 23.0 yrs today)", lang), live_opts, key="u23_player_sel")
    with f2:
        pos_f = st.selectbox(tx("Filtrar por Posición", "Filter by Position", lang), ["Todas", "FW", "MF", "DF", "GK"], key="u23_pos_sel")

    prow = live_sorted[live_sorted["lbl"] == sel_p].iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(tx("Puntaje Potencial (0–100)", "Potential Score (0–100)", lang), f"{float(prow['crack_potential_score']):.1f}", str(prow["potential_tier"]), "primary", theme=theme)
    with k2:
        render_kpi_card(tx("Prob. Llegar a Élite", "Elite Breakout Prob.", lang), f"{float(prow['elite_breakout_prob'])*100:.1f}%", tx("Calibrado por posición", "Position-calibrated", lang), "home", theme=theme)
    with k3:
        render_kpi_card(tx("Pico Proyectado (3 años)", "Projected 3-Yr Peak", lang), f"{float(prow['projected_peak_zscore']):+.2f}", f"Z actual: {float(prow['opta_adjusted_zscore']):+.2f}", "model", theme=theme)
    with k4:
        render_kpi_card(tx("Edad Actual / Club", "Current Age / Club", lang), f"{float(prow['age_disp']):.1f} {tx('años', 'yrs', lang)}", f"{prow['club_disp']} ({prow['primary_position']})", "away", theme=theme)

    render_callout_box(tx("Factores Principales del Pronóstico (SHAP)", "Top Forecast Drivers (SHAP)", lang), str(prow["top3_shap_drivers"]), tone="primary", theme=theme)

    pos_key = str(prow["primary_position"]) if str(prow["primary_position"]) in ("FW", "MF", "DF", "GK") else "ALL"
    c_rows = cohort_curves.get("cohort_curves_by_position", {}).get(pos_key, {}).get("opta_adjusted_zscore", [])
    cdf = pd.DataFrame(c_rows)
    cdf = cdf[cdf["age"].between(17, 29)] if not cdf.empty else cdf

    render_chart_header(
        conclusion_title=tx(f"Proyección a 3 años para {prow['player_disp']} ({pos_key}) frente a su generación", f"3-year projection for {prow['player_disp']} ({pos_key}) vs. cohort", lang),
        subtitle=tx("Rango esperado P10–P90 de su posición entre los 17 y 29 años.", "Expected P10–P90 positional range from ages 17 to 29.", lang),
        kicker=tx("ABANICO DE PROYECCIÓN (P10 / P50 / P90)", "PROJECTION FAN (P10 / P50 / P90)"),
        theme=theme,
    )
    fig_fan = go.Figure()
    if not cdf.empty:
        fig_fan.add_trace(go.Scatter(x=cdf["age"], y=cdf["P90"], mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"))
        fig_fan.add_trace(go.Scatter(x=cdf["age"], y=cdf["P10"], mode="lines", fill="tonexty", fillcolor="rgba(59, 130, 246, 0.14)", line={"width": 0}, name=tx("Rango 80% Cohorte", "80% Cohort Range", lang)))
        fig_fan.add_trace(go.Scatter(x=cdf["age"], y=cdf["P90"], mode="lines", name=tx("Techo Élite P90", "Elite Ceiling P90", lang), line={"color": theme["model"], "width": 1.8, "dash": "dot"}))
        fig_fan.add_trace(go.Scatter(x=cdf["age"], y=cdf["P50"], mode="lines", name=tx("Mediana P50", "Median P50", lang), line={"color": theme["text_secondary"], "width": 2.0, "dash": "dash"}))
        fig_fan.add_trace(go.Scatter(x=cdf["age"], y=cdf["P10"], mode="lines", name=tx("Piso P10", "Floor P10", lang), line={"color": theme["danger"], "width": 1.6, "dash": "dot"}))

    cur_age = _safe_float(prow["age_in_season"], 20.0)
    cur_z = _safe_float(prow["opta_adjusted_zscore"], 0.0)
    proj_z = _safe_float(prow["projected_peak_zscore"], 0.0)
    fig_fan.add_trace(
        go.Scatter(
            x=[cur_age, min(cur_age + 3.0, 28.0)],
            y=[cur_z, proj_z],
            mode="lines+markers+text",
            text=[f"{tx('Hoy', 'Now', lang)} ({cur_z:+.2f})", f"+3a ({proj_z:+.2f})"],
            textposition="top center",
            name=str(prow["player_disp"]),
            line={"color": theme["home"], "width": 3.2},
            marker={"size": 11, "symbol": ["circle", "star"]},
        )
    )
    fig_fan.update_xaxes(title_text=tx("Edad (años)", "Age (years)", lang))
    fig_fan.update_yaxes(title_text=tx("Impacto Posicional (Z-Score)", "Positional Impact (Z-Score)", lang))
    apply_stadium_plotly_layout(fig_fan, theme, height=390)
    st.plotly_chart(fig_fan, width="stretch", theme=None, config=PLOTLY_CONFIG)
    render_chart_guide(
        why_chart=tx("Un abanico P10–P90 muestra la incertidumbre real del desarrollo juvenil en lugar de prometer un único número.", "A P10–P90 fan communicates real developmental uncertainty instead of a false single-point promise.", lang),
        what_it_does=tx("Compara el salto proyectado a 3 años del futbolista (línea verde) frente al techo P90 y mediana P50 de su posición.", "Compares the player's projected 3-year jump (green) against positional P90 ceiling and P50 median.", lang),
        key_finding=tx(f"{prow['player_disp']} proyecta pico Z={proj_z:+.2f} (Potencial {_safe_float(prow['crack_potential_score']):.1f}/100, {_safe_float(prow['elite_breakout_prob'])*100:.1f}% prob. élite).", f"{prow['player_disp']} projects to Z={proj_z:+.2f} (Score {_safe_float(prow['crack_potential_score']):.1f}/100, {_safe_float(prow['elite_breakout_prob'])*100:.1f}% elite odds).", lang),
        theme=theme,
        lang=lang,
        simple_md=tx(f"Si la estrella verde de **{prow['player_disp']}** supera la línea dorada **P90**, el modelo proyecta rendimiento de élite mundial en su posición durante los próximos 3 años.", f"If **{prow['player_disp']}**'s green star clears the gold **P90** line, the model projects world-class positional impact within 3 years.", lang),
        tech_md=tx("Modelo recalibrado en v7.0 sobre niveles estrictamente posicionales (`GK/DF/MF/FW`) incorporando disponibilidad `%`, momentos clave `>=75'` y solidez defensiva del equipo.", "Recalibrated in v7.0 on strictly positional tiers (`GK/DF/MF/FW`), adding availability `%`, 75'+ clutch plays, and team defensive solidity.", lang),
    )

    sub_tbl = live_sorted if pos_f == "Todas" else live_sorted[live_sorted["primary_position"] == pos_f]
    col_sc, col_tb = st.columns([1.25, 1.0])
    with col_sc:
        render_chart_header(
            conclusion_title=tx(f"Mapa de promesas Sub-23 ({pos_f}): rendimiento hoy vs. potencial futuro", f"U-23 prospect map ({pos_f}): current impact vs. future potential", lang),
            subtitle=tx("Destaca automáticamente los 5 perfiles más sobresalientes del corte.", "Automatically highlights the top 5 standout prospects.", lang),
            kicker=tx("RADAR SUB-23 EN VIVO", "LIVE U-23 RADAR"),
            theme=theme,
        )
        fig_u = go.Figure()
        fig_u.add_trace(
            go.Scatter(
                x=sub_tbl["opta_adjusted_zscore"],
                y=sub_tbl["crack_potential_score"],
                mode="markers",
                name="Sub-23",
                marker={"size": 7, "color": sub_tbl["elite_breakout_prob"] * 100.0, "colorscale": "Viridis", "opacity": 0.72, "colorbar": {"title": {"text": "Prob. Élite (%)"}}},
                text=sub_tbl["player_disp"],
                hovertemplate="<b>%{text}</b><br>Z actual: %{x:+.2f}<br>Potencial: %{y:.1f}<extra></extra>",
            )
        )
        add_top5_outlier_labels(fig_u, sub_tbl, "opta_adjusted_zscore", "crack_potential_score", "player_disp", theme, max_labels=5, minutes_col="minutes", min_minutes=900)
        fig_u.update_xaxes(title_text=tx("Impacto Actual (Z-Score)", "Current Impact (Z-Score)", lang))
        fig_u.update_yaxes(title_text=tx("Puntaje Potencial (0–100)", "Potential Score (0–100)", lang))
        apply_stadium_plotly_layout(fig_u, theme, height=390, show_legend=False)
        st.plotly_chart(fig_u, width="stretch", theme=None, config=PLOTLY_CONFIG)
        render_chart_guide(
            why_chart=tx("Cruzar rendimiento actual y potencial futuro separa cracks ya consolidados de apuestas emergentes por descubrir.", "Crossing current output with future ceiling separates proven prodigies from emerging gems.", lang),
            what_it_does=tx("Eje X = nivel actual; eje Y = puntaje potencial (0–100); color = probabilidad calibrada de alcanzar nivel Estrella o Galáctico.", "X = current level; Y = potential score (0–100); color = calibrated odds of reaching Estrella/Galáctico.", lang),
            key_finding=tx(f"En {pos_f} (n={len(sub_tbl)}), el líder actual es {sub_tbl.iloc[0]['player_disp']} ({float(sub_tbl.iloc[0]['crack_potential_score']):.1f}/100).", f"In {pos_f} (n={len(sub_tbl)}), current leader is {sub_tbl.iloc[0]['player_disp']} ({float(sub_tbl.iloc[0]['crack_potential_score']):.1f}/100).", lang),
            theme=theme,
            lang=lang,
        )

    with col_tb:
        top15 = sub_tbl.head(15)
        df_show = pd.DataFrame(
            {
                tx("Jugador", "Player", lang): top15["player_disp"].astype(str),
                tx("Edad Hoy", "Age Now", lang): top15["age_disp"],
                "Pos": top15["primary_position"].astype(str),
                "Club": top15["club_disp"].astype(str),
                tx("Liga", "League", lang): [format_league_label(c, lang) for c in top15["league_code"]],
                tx("Potencial", "Potential", lang): top15["crack_potential_score"],
                tx("Prob. Élite (%)", "Elite Prob. (%)", lang): top15["elite_breakout_prob"] * 100.0,
            }
        )
        render_centered_table(df_show, download_filename="sub23_top15.csv", download_key="dl_u23_v7", theme=theme, lang=lang)
        render_table_legend(
            [
                (tx("Potencial", "Potential", lang), tx("Índice 0–100 de techo proyectado a 3 años.", "0–100 projected 3-year ceiling score.", lang)),
                (tx("Prob. Élite (%)", "Elite Prob. (%)", lang), tx("Probabilidad calibrada de llegar a Estrella o Galáctico en su posición.", "Calibrated probability of reaching Estrella or Galáctico in their position.", lang)),
            ],
            theme=theme,
            lang=lang,
        )

    if cyclical_audit:
        render_cyclical_corroboration_block("players", cyclical_audit, theme, lang=lang)


# ---------------------------------------------------------------------------
# View 13: Simulador de Temporada (Monte Carlo 10k) y Metas Históricas
# ---------------------------------------------------------------------------
def render_view_monte_carlo(
    serving: dict[str, pd.DataFrame],
    analytics: dict[str, pd.DataFrame],
    theme: dict[str, str],
    cyclical_audit: dict[str, Any] | None = None,
    lang: str = "es",
    cache_version: str = "v7.6.0",
) -> None:
    mc_hist = serving["mc"].copy()
    mc_live = load_mc_live_2627_lazy(cache_version)
    lt = analytics["league_thresholds"].copy()

    render_hero_banner(
        title=tr("v13.hero_title", lang),
        subtitle=tr("v13.hero_sub", lang),
        badges=[
            tx("10,000 Temporadas por Liga", "10,000 Seasons per League", lang),
            tx("Proyección Viva 2026/27 → Mayo 2027", "Live 2026/27 Projection → May 2027", lang),
            tx("Auditoría Histórica (MAE 5.35 pts)", "Historical Audit (MAE 5.35 pts)", lang),
        ],
        theme=theme,
    )

    mode_live_lbl = tr("v74.v13_mode_live", lang)
    mode_hist_lbl = tr("v74.v13_mode_hist", lang)
    if st.session_state.get("v13_mc_mode_radio") not in (mode_live_lbl, mode_hist_lbl):
        st.session_state["v13_mc_mode_radio"] = mode_live_lbl if not mc_live.empty else mode_hist_lbl
    mc_mode = st.radio(
        tx("Modo de Simulación Monte Carlo (10,000 iteraciones)", "Monte Carlo Simulation Mode (10,000 runs)", lang),
        [mode_live_lbl, mode_hist_lbl],
        horizontal=True,
        key="v13_mc_mode_radio",
    )
    is_live_mc = (mc_mode == mode_live_lbl) and (not mc_live.empty)

    if is_live_mc:
        lgs_live = sorted(mc_live["league_code"].astype(str).unique().tolist())
        lg_sel = st.selectbox(
            tx("Liga Europea Activa 2026/27", "Active 2026/27 European League", lang),
            lgs_live,
            index=lgs_live.index("E0") if "E0" in lgs_live else 0,
            format_func=lambda c: format_league_label(c, lang),
            key="mc_live_league_sel",
        )
        sub_raw = mc_live[mc_live["league_code"].astype(str) == lg_sel].sort_values("proj_pts_mean", ascending=False).reset_index(drop=True)
        cutoff_str = str(sub_raw["cutoff_date"].iloc[0]) if not sub_raw.empty else "2026-12-22"
        ssn_tag = "2026/2027"
        st.caption(
            tx(
                f"📅 Fecha de corte real: {cutoff_str} · Parte de puntos y partidos reales acumulados y simula 10,000 veces la doble vuelta restante hasta mayo 2027. Ligas año calendario ya terminadas (ej. PER 2026, BRA, USA) quedan excluidas explícitamente.",
                f"📅 Real cutoff date: {cutoff_str} · Starts from exact accumulated points and simulates remaining double round-robin 10,000× to May 2027. Finished 2026 calendar leagues (e.g., PER 2026, BRA, USA) are explicitly excluded.",
                lang,
            )
        )
        # Normalize columns into shared schema for Ridgeline & Bar charts
        sub = sub_raw.rename(
            columns={
                "proj_pts_mean": "pts_mean",
                "proj_pts_p10": "pts_p10",
                "proj_pts_p90": "pts_p90",
                "p_title": "prob_title",
                "p_top4": "prob_top4",
                "p_relegation": "prob_relegation",
            }
        ).copy()
        sub["actual_pts"] = np.nan

        top4_cut = float(sub["pts_mean"].iloc[min(3, len(sub) - 1)]) if len(sub) >= 4 else 0.0
        rel_cut = float(sub["pts_mean"].iloc[max(len(sub) - 3, 0)]) if len(sub) >= 4 else 0.0
        mk1, mk2, mk3, mk4 = st.columns(4)
        with mk1:
            render_kpi_card(tx("Líder Proyectado", "Projected Champion", lang), str(sub.iloc[0]["team_name"]), f"{float(sub.iloc[0]['pts_mean']):.1f} pts ({int(sub.iloc[0]['current_pts'])} act.)", "model", theme=theme)
        with mk2:
            render_kpi_card(tx("Prob. de Título", "Title Probability", lang), f"{float(sub.iloc[0]['prob_title'])*100:.1f}%", f"P10–P90: {float(sub.iloc[0]['pts_p10']):.0f}–{float(sub.iloc[0]['pts_p90']):.0f}", "primary", theme=theme)
        with mk3:
            render_kpi_card(tx("Corte Top-4 Est.", "Est. Top-4 Cutoff", lang), f"{top4_cut:.1f} pts", f"{int(sub.iloc[0]['remaining_games'])} {tx('partidos rest.', 'games left', lang)}", "home", theme=theme)
        with mk4:
            render_kpi_card(tx("Corte Descenso Est.", "Est. Relegation Cutoff", lang), f"{rel_cut:.1f} pts", f"{tx('Corte', 'Cutoff', lang)}: {cutoff_str}", "danger", theme=theme)
    else:
        f1, f2 = st.columns(2)
        lgs = sorted(mc_hist["league_code"].unique().tolist())
        with f1:
            lg_sel = st.selectbox(
                tx("Liga Simulada", "Simulated League", lang),
                lgs,
                index=lgs.index("E0") if "E0" in lgs else 0,
                format_func=lambda c: format_league_label(c, lang),
                key="mc_league_sel",
            )
        ssns = sorted(mc_hist[mc_hist["league_code"] == lg_sel]["season_start_year"].unique().astype(int).tolist(), reverse=True)
        with f2:
            ssn_sel = st.selectbox(tx("Temporada", "Season", lang), ssns, key="mc_ssn_sel")
        ssn_tag = f"{ssn_sel}/{ssn_sel + 1}"
        sub = mc_hist[(mc_hist["league_code"] == lg_sel) & (mc_hist["season_start_year"] == ssn_sel)].sort_values("pts_mean", ascending=False).reset_index(drop=True)

    lg_sel_disp = format_league_label(lg_sel, lang)
    # Chart 1: Simulated Points Curves (100% Full Width)
    render_chart_header(
        conclusion_title=tx(f"Curvas de puntos simulados (10k) — {lg_sel_disp} {ssn_tag}", f"Simulated points curves (10k) — {lg_sel_disp} {ssn_tag}", lang),
        subtitle=tx(
            "Cada montaña muestra la incertidumbre real del tramo restante (P10–P90) hasta mayo 2027." if is_live_mc else "Cada montaña muestra el rango probable de puntos (P10–P90); el diamante dorado marca los puntos reales.",
            "Each curve shows genuine remaining-season uncertainty (P10–P90) through May 2027." if is_live_mc else "Each curve shows the likely points range (P10–P90); the gold diamond marks actual points.",
            lang,
        ),
        kicker=tx("CURVAS DE PUNTOS SIMULADOS (10,000)", "SIMULATED POINTS CURVES (10,000)"),
        theme=theme,
    )
    top10 = sub.head(10).iloc[::-1].reset_index(drop=True)
    fig_rg = go.Figure()
    x_grid = np.linspace(max(10.0, float(top10["pts_p10"].min()) - 8), float(top10["pts_p90"].max()) + 8, 120)
    for i_r, r in enumerate(top10.itertuples(index=False)):
        mu = _safe_float(r.pts_mean, 50.0)
        sigma = max((_safe_float(r.pts_p90, mu + 5.0) - _safe_float(r.pts_p10, mu - 5.0)) / 2.563, 2.2)
        dens = norm.pdf(x_grid, mu, sigma)
        dens_scaled = (dens / max(dens.max(), 1e-6)) * 0.85
        y_base = float(i_r)
        clr = ARCHETYPE_PALETTE[i_r % len(ARCHETYPE_PALETTE)]
        fig_rg.add_trace(go.Scatter(x=x_grid, y=np.full_like(x_grid, y_base), mode="lines", line={"width": 0.5, "color": theme["border"]}, showlegend=False, hoverinfo="skip"))
        fig_rg.add_trace(go.Scatter(x=x_grid, y=y_base + dens_scaled, mode="lines", fill="tonexty", line={"color": clr, "width": 2.0}, name=str(r.team_name), hovertemplate=f"<b>{r.team_name}</b><br>Media: {mu:.1f} pts (P10={r.pts_p10:.0f}, P90={r.pts_p90:.0f})<extra></extra>"))
        if pd.notna(r.actual_pts):
            fig_rg.add_trace(go.Scatter(x=[_safe_float(r.actual_pts)], y=[y_base + 0.15], mode="markers", marker={"size": 8, "color": theme["model"], "symbol": "diamond"}, showlegend=False, hovertemplate=f"<b>{r.team_name} Real:</b> {_safe_int(r.actual_pts)} pts<extra></extra>"))
    fig_rg.update_yaxes(tickvals=list(range(len(top10))), ticktext=top10["team_name"].tolist(), title_text="")
    fig_rg.update_xaxes(title_text=tx("Puntos Finales Simulados", "Simulated Final Points", lang))
    apply_stadium_plotly_layout(fig_rg, theme, height=430, show_legend=False)
    st.plotly_chart(fig_rg, width="stretch", theme=None, config=PLOTLY_CONFIG)
    render_chart_guide(
        why_chart=tx("Ver la curva completa de puntos posibles refleja la incertidumbre real de una liga de 38 jornadas mucho mejor que un solo promedio.", "Showing the full distribution of possible points captures 38-matchday variance far better than a single average.", lang),
        what_it_does=tx("Cada curva representa la densidad de puntos finales en 10,000 simulaciones y el diamante dorado el resultado real observado.", "Each curve shows simulated final-point density across 10,000 runs and the gold diamond the actual finish.", lang),
        key_finding=tx(f"El favorito proyectado ({sub.iloc[0]['team_name']}, {_safe_float(sub.iloc[0]['pts_mean']):.1f} pts) lidera con {_safe_float(sub.iloc[0]['prob_title'])*100:.1f}% de título.", f"Projected favorite ({sub.iloc[0]['team_name']}, {_safe_float(sub.iloc[0]['pts_mean']):.1f} pts) leads at {_safe_float(sub.iloc[0]['prob_title'])*100:.1f}% title odds.", lang),
        theme=theme,
        lang=lang,
        simple_md=tx("Cuanto más se superponen dos curvas, más abierta está la pelea por el título o clasificación europea.", "The more two curves overlap, the tighter the race for the title or European spots.", lang),
        tech_md=tx("Reconstrucción gaussiana a partir de `(pts_mean, pts_p10, pts_p90)` provenientes de `10,000` iteraciones Monte Carlo vectorizadas.", "Distribution reconstructed from `(pts_mean, pts_p10, pts_p90)` across `10,000` vectorized Monte Carlo runs.", lang),
    )

    # Chart 2: Probabilities of Title / Top-4 / Relegation
    render_chart_header(
        conclusion_title=tx(f"Probabilidades de Título, Top-4 y Descenso — {lg_sel_disp} {ssn_tag}", f"Title, Top-4 & Relegation Odds — {lg_sel_disp} {ssn_tag}", lang),
        subtitle=tx("Resumen completo de objetivos deportivos para cada club de la liga.", "Complete summary of sporting targets for every club.", lang),
        kicker=tx("PROBABILIDADES DE TABLA", "TABLE PROBABILITIES"),
        theme=theme,
    )
    fig_mc = go.Figure()
    fig_mc.add_trace(go.Bar(x=sub["team_name"], y=sub["prob_title"] * 100.0, name=tx("Título (%)", "Title (%)", lang), marker={"color": theme["model"]}))
    fig_mc.add_trace(go.Bar(x=sub["team_name"], y=sub["prob_top4"] * 100.0, name="Top-4 (%)", marker={"color": theme["home"]}))
    fig_mc.add_trace(go.Bar(x=sub["team_name"], y=sub["prob_relegation"] * 100.0, name=tx("Descenso (%)", "Relegation (%)", lang), marker={"color": theme["danger"]}))
    fig_mc.update_layout(barmode="group")
    fig_mc.update_yaxes(title_text=tx("Probabilidad (%)", "Probability (%)", lang), range=[0, 105])
    apply_stadium_plotly_layout(fig_mc, theme, height=350)
    st.plotly_chart(fig_mc, width="stretch", theme=None, config=PLOTLY_CONFIG)
    render_chart_guide(
        why_chart=tx("Permite comparar simultáneamente opciones de título, clasificación europea y riesgo de descenso para toda la liga.", "Compares title, European qualification, and relegation odds across the entire table in one view.", lang),
        what_it_does=tx("Barras doradas = campeón, verdes = Top-4 y rojas = descenso en 10,000 temporadas simuladas.", "Gold = title, green = Top-4, red = relegation across 10,000 simulated seasons.", lang),
        key_finding=tx("En validación histórica multi-liga, las simulaciones logran un error medio de solo 5.35 puntos frente a la tabla final real.", "Across historical multi-league validation, simulations achieve a mean error of just 5.35 points.", lang),
        theme=theme,
        lang=lang,
    )

    if is_live_mc:
        tbl_mc = pd.DataFrame(
            {
                "Club": sub["team_name"].astype(str),
                tx("PJ", "MP", lang): sub["played"].astype(int),
                tx("Rest.", "Left", lang): sub["remaining_games"].astype(int),
                tx("Pts Actuales", "Current Pts", lang): sub["current_pts"].astype(int),
                tx("Pts Proy. (Media)", "Proj. Pts (Mean)", lang): sub["pts_mean"],
                "P10–P50–P90": sub["pts_p10"].round(0).astype(int).astype(str) + " / " + sub["proj_pts_p50"].round(0).astype(int).astype(str) + " / " + sub["pts_p90"].round(0).astype(int).astype(str),
                tx("Título (%)", "Title (%)", lang): sub["prob_title"] * 100.0,
                "Top-4 (%)": sub["prob_top4"] * 100.0,
                tx("Descenso (%)", "Relegation (%)", lang): sub["prob_relegation"] * 100.0,
            }
        )
        mc_dl_name = f"mc_live_2627_{lg_sel}.csv"
    else:
        tbl_mc = pd.DataFrame(
            {
                "Club": sub["team_name"].astype(str),
                tx("Pts Esperados", "Exp. Pts", lang): sub["pts_mean"],
                tx("Rango P10–P90", "P10–P90 Range", lang): sub["pts_p10"].round(0).astype(int).astype(str) + "–" + sub["pts_p90"].round(0).astype(int).astype(str),
                tx("Pts Reales", "Actual Pts", lang): sub["actual_pts"].astype(int),
                tx("Título (%)", "Title (%)", lang): sub["prob_title"] * 100.0,
                "Top-4 (%)": sub["prob_top4"] * 100.0,
                tx("Descenso (%)", "Relegation (%)", lang): sub["prob_relegation"] * 100.0,
            }
        )
        mc_dl_name = f"mc_{lg_sel}_{ssn_tag.replace('/', '_')}.csv"
    render_centered_table(tbl_mc, download_filename=mc_dl_name, download_key="dl_mc_v7", theme=theme, lang=lang)
    render_table_legend(
        [
            ("P10–P50–P90", tx("Intervalo de incertidumbre real (80% de las 10,000 simulaciones caen entre P10 y P90; P50 = mediana).", "Genuine uncertainty band (80% of 10,000 simulated finishes fall between P10 and P90; P50 = median).", lang)),
        ],
        theme=theme,
        lang=lang,
    )

    # Chart 3 (Absorbed from ex-V8): Historical League Point Thresholds (1993–2026)
    st.markdown("---")
    th_lgs = sorted(lt["league_code"].unique().tolist())
    th_sel = st.selectbox(
        tx("Liga para Metas Históricas de Puntos (1993–2026)", "League for Historical Point Targets (1993–2026)", lang),
        th_lgs,
        index=th_lgs.index(lg_sel) if lg_sel in th_lgs else 0,
        format_func=lambda c: format_league_label(c, lang),
        key="th_league_sel",
    )
    th_sel_disp = format_league_label(th_sel, lang)
    th_sub = lt[lt["league_code"] == th_sel].sort_values("season_start_year")

    render_chart_header(
        conclusion_title=tx(f"Puntos históricos necesarios para Campeón, Top-4 y Permanencia en {th_sel_disp}", f"Historical points needed for Title, Top-4 & Survival in {th_sel_disp}", lang),
        subtitle=tx(f"Serie histórica completa {th_sub['season_label'].iloc[0] if len(th_sub) else ''}–{th_sub['season_label'].iloc[-1] if len(th_sub) else ''}.", f"Complete history {th_sub['season_label'].iloc[0] if len(th_sub) else ''}–{th_sub['season_label'].iloc[-1] if len(th_sub) else ''}.", lang),
        kicker=tx("METAS HISTÓRICAS DE PUNTOS", "HISTORICAL POINT TARGETS"),
        theme=theme,
    )
    fig_th = go.Figure()
    fig_th.add_trace(go.Scatter(x=th_sub["season_label"], y=th_sub["champion_points"], mode="lines+markers", name=tx("Campeón", "Champion", lang), line={"color": theme["model"], "width": 2.5}))
    fig_th.add_trace(go.Scatter(x=th_sub["season_label"], y=th_sub["top4_cutoff_points"], mode="lines+markers", name=tx("Corte Top-4", "Top-4 Cutoff", lang), line={"color": theme["home"], "width": 2.2}))
    fig_th.add_trace(go.Scatter(x=th_sub["season_label"], y=th_sub["relegation_cutoff_points"], mode="lines+markers", name=tx("Descenso", "Relegation", lang), line={"color": theme["danger"], "width": 2.2}))
    fig_th.update_xaxes(title_text=tx("Temporada", "Season", lang))
    fig_th.update_yaxes(title_text=tx("Puntos", "Points", lang))
    apply_stadium_plotly_layout(fig_th, theme, height=360)
    st.plotly_chart(fig_th, width="stretch", theme=None, config=PLOTLY_CONFIG)
    render_chart_guide(
        why_chart=tx("Poner junto al simulador Monte Carlo cuántos puntos han hecho falta históricamente da contexto inmediato a las metas de la temporada.", "Placing historical point cutoffs next to Monte Carlo odds grounds every season target in real history.", lang),
        what_it_does=tx("Muestra los puntos reales que logró el campeón, el 4° puesto y la zona de descenso desde 1993.", "Tracks historical points for 1st place, 4th place, and relegation since 1993.", lang),
        key_finding=tx(f"En {th_sel}, el promedio histórico del campeón es {float(th_sub['champion_points'].mean()):.1f} pts y el corte de descenso {float(th_sub['relegation_cutoff_points'].mean()):.1f} pts.", f"In {th_sel}, champions average {float(th_sub['champion_points'].mean()):.1f} pts and relegation averages {float(th_sub['relegation_cutoff_points'].mean()):.1f} pts.", lang),
        theme=theme,
        lang=lang,
    )

    if cyclical_audit:
        st.markdown("---")
        st.markdown(f"### 📈 {tr('v74.v13_oot_header', lang)}")
        st.caption(
            tx(
                "💡 En lenguaje simple: comprueba si nuestro modelo anticipa mejor las subidas y caídas de un club que una tendencia en línea recta.",
                "💡 In plain language: tests whether our model anticipates club upswings and declines better than a straight-line trend.",
                lang,
            )
        )
        render_cyclical_corroboration_block("clubs", cyclical_audit, theme, lang=lang)


# ---------------------------------------------------------------------------
# View 14: Auditoría Técnica (Modelos ML, Mercado, Kelly, Closed-Loop & Docs)
# ---------------------------------------------------------------------------
def render_view_technical_audit_v7(
    serving: dict[str, pd.DataFrame],
    v6_live: dict[str, pd.DataFrame],
    summaries: dict[str, Any],
    theme: dict[str, str],
    lang: str = "es",
) -> None:
    preds = serving["preds"]
    bt = serving["backtest"]
    diag = serving["diag"]
    ledger = v6_live.get("predictions_ledger", pd.DataFrame())
    p3 = summaries.get("p3", {})
    shap_d = summaries.get("shap", {})

    render_hero_banner(
        title=tr("v14.hero_title", lang),
        subtitle=tr("v14.hero_sub", lang),
        badges=[
            tx("31,034 Partidos Prueba Ciega", "31,034 Blind Test Matches", lang),
            tx("SHAP + Concordancia de Mercado", "SHAP + Market Agreement", lang),
            tx("Kelly Prudente (0.25x)", "Conservative Kelly (0.25x)", lang),
            tx(f"Ledger Closed-Loop ({len(ledger)} registros)", f"Closed-Loop Ledger ({len(ledger)} rows)", lang),
        ],
        theme=theme,
    )

    tab_ml, tab_mkt, tab_cl, tab_docs = st.tabs(
        [
            tx("🤖 Modelos ML y SHAP", "🤖 ML Models & SHAP", lang),
            tx("📊 Mercado, Riesgo Kelly y Sorpresas", "📊 Market, Kelly Risk & Upsets", lang),
            tx("🔄 Seguimiento en Vivo (Closed-Loop)", "🔄 Live Audit (Closed-Loop)", lang),
            tx("📚 Documentación Técnica", "📚 Technical Docs", lang),
        ]
    )

    # --- TAB 1: ML MODELS & SHAP ---
    with tab_ml:
        lgs = ["Todas (38 Ligas)"] + sorted(preds["league_code"].dropna().unique().tolist())
        lg_sel = st.selectbox(
            tx("Filtrar Evaluación por Liga", "Filter Evaluation by League", lang),
            lgs,
            format_func=lambda c: format_league_label(c, lang) if c != "Todas (38 Ligas)" else tx("Todas las Ligas (38)", "All Leagues (38)", lang),
            key="exp_league_sel",
        )
        lg_sel_v14_disp = tx("Todas las Ligas (38)", "All Leagues (38)", lang) if lg_sel == "Todas (38 Ligas)" else format_league_label(lg_sel, lang)
        sub = preds if lg_sel == "Todas (38 Ligas)" else preds[preds["league_code"] == lg_sel]

        y_idx = sub["ftr"].map({"H": 0, "D": 1, "A": 2}).to_numpy()
        ll_rows = []
        for name, cols in [
            (tx("Cierre de Mercado (Referencia)", "Market Close (Benchmark)", lang), ["prob_close_H", "prob_close_D", "prob_close_A"]),
            ("LightGBM Híbrido (Global)", ["lgbm_hybrid_prob_H", "lgbm_hybrid_prob_D", "lgbm_hybrid_prob_A"]),
            ("LightGBM Estadístico", ["lgbm_stats_prob_H", "lgbm_stats_prob_D", "lgbm_stats_prob_A"]),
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
            ll_rows.append({"Modelo": name, "Log-Loss": round(ll, 3), "Partidos": int(valid.sum())})
        ll_df = pd.DataFrame(ll_rows).sort_values("Log-Loss")

        c_ll, c_sh = st.columns(2)
        with c_ll:
            render_chart_header(
                conclusion_title=tx(f"Precisión probabilística (Log-Loss) en {lg_sel_v14_disp} — menor es mejor", f"Probabilistic accuracy (Log-Loss) in {lg_sel_v14_disp} — lower is better", lang),
                subtitle=tx("Comparación fuera de muestra (2024–2026) frente al cierre eficiente del mercado.", "Out-of-sample comparison (2024–2026) vs. efficient closing odds.", lang),
                kicker=tx("PRECISIÓN DE MODELOS (LOG-LOSS)", "MODEL ACCURACY (LOG-LOSS)"),
                theme=theme,
            )
            fig_ll = go.Figure(
                data=[
                    go.Bar(
                        x=ll_df["Log-Loss"],
                        y=ll_df["Modelo"],
                        orientation="h",
                        marker={"color": [theme["benchmark"] if ("Mercado" in m or "Market" in m) else theme["primary"] for m in ll_df["Modelo"]]},
                        text=[f"{v:.3f}" for v in ll_df["Log-Loss"]],
                        textposition="outside",
                    )
                ]
            )
            fig_ll.update_yaxes(autorange="reversed")
            fig_ll.update_xaxes(title_text=tx("Log-Loss (Menor es Mejor)", "Log-Loss (Lower is Better)", lang), range=[0.85, max(1.12, float(ll_df["Log-Loss"].max()) + 0.04)])
            apply_stadium_plotly_layout(fig_ll, theme, height=390, show_legend=False)
            st.plotly_chart(fig_ll, width="stretch", theme=None, config=PLOTLY_CONFIG)
            best_own = float(ll_df[~ll_df["Modelo"].str.contains("Mercado|Market")]["Log-Loss"].min())
            render_chart_guide(
                why_chart=tx("El Log-Loss mide si las probabilidades están bien calibradas, penalizando la falsa confianza mucho mejor que el acierto simple.", "Log-Loss measures probability calibration, penalizing overconfidence far better than raw accuracy.", lang),
                what_it_does=tx("Compara nuestros modelos (verde) contra el cierre de mercado profesional (gris) en 2024–2026.", "Compares our models (green) against closing market odds (gray) across 2024–2026.", lang),
                key_finding=tx(f"En {lg_sel}, LightGBM Híbrido logra {best_own:.3f} de Log-Loss, superando claramente a Poisson y Elo base.", f"In {lg_sel}, Hybrid LightGBM achieves {best_own:.3f} Log-Loss, beating Poisson and base Elo.", lang),
                theme=theme,
                lang=lang,
            )

        with c_sh:
            render_chart_header(
                conclusion_title=tx("Top-10 variables que más pesan en las predicciones (SHAP)", "Top-10 variables driving model predictions (SHAP)", lang),
                subtitle=tx("Impacto medio absoluto de cada variable previa al partido.", "Mean absolute impact of each pre-match feature.", lang),
                kicker=tx("VARIABLES CLAVE DEL MODELO (SHAP)", "KEY MODEL DRIVERS (SHAP)"),
                theme=theme,
            )
            raw_shap = shap_d.get("lgbm_global_hybrid", {})
            sh_list = (raw_shap.get("top20_global_features", p3.get("shap_top10_global_hybrid", [])) if isinstance(raw_shap, dict) else list(raw_shap))[:10]
            sh_df = pd.DataFrame(sh_list)
            if not sh_df.empty:
                feat_col = "feature" if "feature" in sh_df.columns else sh_df.columns[0]
                val_col = next((c for c in sh_df.columns if "shap" in c.lower() or "imp" in c.lower()), sh_df.columns[-1])
                sh_df = sh_df.sort_values(val_col, ascending=True)
                fig_sh = go.Figure(data=[go.Bar(x=sh_df[val_col], y=sh_df[feat_col], orientation="h", marker={"color": theme["model"]}, text=[f"{float(v):.2f}" for v in sh_df[val_col]], textposition="outside")])
                fig_sh.update_xaxes(title_text="Mean |SHAP|")
            else:
                fig_sh = go.Figure()
            apply_stadium_plotly_layout(fig_sh, theme, height=390, show_legend=False)
            st.plotly_chart(fig_sh, width="stretch", theme=None, config=PLOTLY_CONFIG)
            render_chart_guide(
                why_chart=tx("SHAP muestra con transparencia cuánto influye cada variable previa al partido en la predicción final.", "SHAP transparently measures how much each pre-match input shifts the final forecast.", lang),
                what_it_does=tx("Ordena las 10 señales con mayor peso promedio (todas estrictamente previas al pitazo inicial).", "Ranks the 10 strongest pre-match features by average contribution.", lang),
                key_finding=tx("Las probabilidades de apertura sin margen y la diferencia Elo dominan la señal predictiva junto a la forma reciente.", "Devigged opening odds and Elo difference lead predictive signal alongside recent 5-match form.", lang),
                theme=theme,
                lang=lang,
            )

        # Collapsible v7.3 Walk-Forward Gating Audit Table (zero nested expanders; no Plotly chart inside)
        v73_lab = summaries.get("v73_lab", {})
        ablation = (v73_lab.get("walkforward_gate") or {}).get("ablation_table") or []
        if ablation:
            with st.expander(tr("v74.v14_lab_expander", lang), expanded=False):
                lab_rows = []
                for item in ablation:
                    g_m = item.get("global") or {}
                    t5_m = item.get("top5") or {}
                    lab_rows.append(
                        {
                            tx("Experimento", "Experiment", lang): str(item.get("candidate", "")),
                            "n": int(item.get("n_eval", 0)),
                            "LL Global": float(g_m.get("log_loss", float("nan"))),
                            "Δ LL": float(item.get("delta_ll_global", 0.0)),
                            "RPS": float(g_m.get("rps", float("nan"))),
                            "ECE": float(g_m.get("ece", float("nan"))),
                            "LL Top-5": float(t5_m.get("log_loss", float("nan"))),
                            tx("Veredicto", "Verdict", lang): str(item.get("verdict", "ARCHIVAR")),
                        }
                    )
                render_centered_table(
                    pd.DataFrame(lab_rows),
                    max_chars=44,
                    download_filename="v73_walkforward_lab_audit.csv",
                    download_key="dl_v73_wf_lab",
                    theme=theme,
                    lang=lang,
                )
                render_table_legend(
                    [
                        ("Δ LL", tx("Cambio en Log-Loss Global frente al baseline (negativo = mejora). Ningún candidato mejoró simultáneamente LL, RPS y ECE.", "Change in Global Log-Loss vs baseline (negative = improvement). No candidate improved LL, RPS, and ECE simultaneously.", lang)),
                        (tx("Veredicto", "Verdict", lang), tx("Regla de promoción estricta: models/lgbm_global_hybrid.joblib permanece intacto al no superarse el umbral fuera de muestra.", "Strict promotion gate: models/lgbm_global_hybrid.joblib remains untouched as out-of-sample thresholds were not beaten.", lang)),
                    ],
                    theme=theme,
                    lang=lang,
                )
                render_callout_box(
                    tx("Por qué se archivan los 5 candidatos y qué hallazgos pasan a exploración", "Why all 5 candidates stay archived & which descriptive insights graduate to exploration", lang),
                    tx(
                        "El modelo global híbrido (cuotas de apertura + Elo + forma EWMA) ya absorbe casi toda la señal marginal de Pi-Ratings, Cold-Start, Post-FIFA y XI Churn (Δ LL +0.00002 a +0.00033). Se conservan en vistas exploratorias: efecto season_progress en USA MLS (+4.28 pp H2 vs H1, p=0.0044), volatilidad de XI Churn >= P75 (+22.6% en primeros 10 partidos, p=1.14e-06) y efecto descriptivo Post-FIFA (+0.093 goles / −2.22 pp localía, |d|≈0.05).",
                        "The hybrid global model (opening odds + Elo + EWMA form) already absorbs the marginal signal of Pi-Ratings, Cold-Start, Post-FIFA, and XI Churn (Δ LL +0.00002 to +0.00033). Retained for exploratory views: USA MLS season_progress (+4.28 pp H2 vs H1, p=0.0044), XI Churn >= P75 early volatility (+22.6% over first 10 matches, p=1.14e-06), and descriptive Post-FIFA shift (+0.093 goals / −2.22 pp home win, |d|≈0.05).",
                        lang,
                    ),
                    tone="model",
                    theme=theme,
                )

    # --- TAB 2: MARKET AGREEMENT, KELLY & UPSETS ---
    with tab_mkt:
        render_callout_box(
            tx("🏆 Recomendación Práctica del Sistema (Resumen Ejecutivo)", "🏆 Practical System Recommendation (Executive Summary)", lang),
            tx(
                "Para comparar tus probabilidades contra cuotas de casas de apuestas usa **Devig Power** (corrige el sesgo en favoritos y underdogs, recortando el error de calibración ECE en -53.6% frente al devig simple). Para gestionar capital usa **Kelly Fraccional 0.25x (tope 2% por partido) + Value Sanity Gates + Tope 12% por jornada**, NUNCA Full Kelly (1.0x).",
                "When comparing probabilities against bookmaker odds use **Power Devig** (fixes favourite-longshot bias, cutting ECE by -53.6% vs multiplicative devig). For bankroll sizing use **0.25x Fractional Kelly (2% match cap) + Value Sanity Gates + 12% Slate Cap**, NEVER Full Kelly (1.0x).",
                lang,
            ),
            tone="primary",
            theme=theme,
        )
        st.caption(
            tx(
                "💡 Lectura simple: **Bland-Altman** revisa si el modelo se desvía del mercado · **Kelly** mide cuánto apostar sin arruinarse · **RPS / MAPD** miden qué tan cerca están las probabilidades del resultado real y del mercado.",
                "💡 Plain-language readout: **Bland-Altman** checks model-vs-market drift · **Kelly** controls stake size against ruin · **RPS / MAPD** measure accuracy and divergence vs market.",
                lang,
            )
        )
        col_ba, col_k = st.columns(2)
        with col_ba:
            render_chart_header(
                conclusion_title=tx("Concordancia Modelo vs. Cierre de Mercado: sesgo cercano a cero", "Model vs. Closing Market Agreement: near-zero bias", lang),
                subtitle=tx("Diferencia entre probabilidad del modelo y cierre del mercado en victoria local.", "Difference between model and closing market home-win probabilities.", lang),
                kicker=tx("CONCORDANCIA MODELO VS. MERCADO", "MODEL VS. MARKET AGREEMENT"),
                theme=theme,
            )
            ba_src = preds[["lgbm_hybrid_prob_H", "prob_close_H", "home_team_name", "away_team_name"]].dropna()
            ba_samp = ba_src.sample(min(2500, len(ba_src)), random_state=42).copy()
            ba_samp["mean_p"] = 0.5 * (ba_samp["lgbm_hybrid_prob_H"] + ba_samp["prob_close_H"]) * 100.0
            ba_samp["diff_p"] = (ba_samp["lgbm_hybrid_prob_H"] - ba_samp["prob_close_H"]) * 100.0
            ba_samp["match_lbl"] = ba_samp["home_team_name"] + " vs. " + ba_samp["away_team_name"]
            bias = float(ba_samp["diff_p"].mean())
            sd = float(ba_samp["diff_p"].std(ddof=1))
            loa_hi, loa_lo = bias + 1.96 * sd, bias - 1.96 * sd

            fig_ba = go.Figure()
            fig_ba.add_trace(go.Scatter(x=ba_samp["mean_p"], y=ba_samp["diff_p"], mode="markers", name=tx("Partidos Test", "Test Matches", lang), marker={"size": 5, "color": theme["away"], "opacity": 0.35}, text=ba_samp["match_lbl"], hovertemplate="<b>%{text}</b><br>Media: %{x:.1f}%<br>Diferencia: %{y:+.1f} pp<extra></extra>"))
            fig_ba.add_hline(y=bias, line_color=theme["primary"], line_width=2.0, annotation_text=f"{tx('Sesgo', 'Bias', lang)}={bias:+.2f} pp")
            fig_ba.add_hline(y=loa_hi, line_color=theme["danger"], line_dash="dash", line_width=1.6, annotation_text=f"+1.96σ={loa_hi:+.1f} pp")
            fig_ba.add_hline(y=loa_lo, line_color=theme["danger"], line_dash="dash", line_width=1.6, annotation_text=f"-1.96σ={loa_lo:+.1f} pp")
            add_top5_outlier_labels(fig_ba, ba_samp, "mean_p", "diff_p", "match_lbl", theme, max_labels=5)
            fig_ba.update_xaxes(title_text=tx("Probabilidad Promedio (%)", "Average Probability (%)", lang))
            fig_ba.update_yaxes(title_text=tx("Diferencia Modelo − Mercado (pp)", "Difference Model − Market (pp)", lang))
            apply_stadium_plotly_layout(fig_ba, theme, height=390, show_legend=False)
            st.plotly_chart(fig_ba, width="stretch", theme=None, config=PLOTLY_CONFIG)
            render_chart_guide(
                why_chart=tx("Comparar las diferencias frente al promedio detecta inmediatamente si el modelo sobreestima o subestima favoritos.", "Plotting differences against averages immediately reveals whether the model systematically over- or under-prices favorites.", lang),
                what_it_does=tx("La línea verde central indica el sesgo medio y las rojas el rango donde cae el 95% de las diferencias.", "The center green line shows mean bias and red dashed lines cover 95% of disagreements.", lang),
                key_finding=tx(f"El sesgo medio frente al mercado es prácticamente nulo ({bias:+.2f} pp, banda 95% [{loa_lo:+.1f}, {loa_hi:+.1f}] pp).", f"Mean bias vs. market is virtually zero ({bias:+.2f} pp, 95% band [{loa_lo:+.1f}, {loa_hi:+.1f}] pp).", lang),
                theme=theme,
                lang=lang,
            )

        with col_k:
            render_chart_header(
                conclusion_title=tx("Gestión de Capital: Kelly Prudente (0.25x) reduce caídas en -23 pp vs. Kelly Completo", "Bankroll Risk: 0.25x Kelly cuts drawdown by -23 pp vs. Full Kelly", lang),
                subtitle=tx("Evolución del capital relativo (base = 1.00) sobre la prueba ciega 2024–2026.", "Relative bankroll path (base = 1.00) over 2024–2026 blind test.", lang),
                kicker=tx("GESTIÓN DE CAPITAL (CRITERIO KELLY)", "CAPITAL MANAGEMENT (KELLY)"),
                theme=theme,
            )
            fig_k = go.Figure()
            for idx_s, strat in enumerate(sorted(bt["strategy"].unique().tolist())):
                ssub = bt[bt["strategy"] == strat].sort_values("date_day")
                fig_k.add_trace(go.Scatter(x=ssub["date_day"], y=ssub["bankroll"], mode="lines", name=strat, line={"color": ARCHETYPE_PALETTE[idx_s % len(ARCHETYPE_PALETTE)], "width": 2.4}))
            fig_k.add_hline(y=1.0, line_dash="dot", line_color=theme["border"])
            fig_k.update_xaxes(title_text=tx("Fecha", "Date", lang))
            fig_k.update_yaxes(title_text=tx("Capital Relativo (Base 1.0)", "Relative Bankroll (Base 1.0)", lang))
            apply_stadium_plotly_layout(fig_k, theme, height=390)
            st.plotly_chart(fig_k, width="stretch", theme=None, config=PLOTLY_CONFIG)
            render_chart_guide(
                why_chart=tx("Ver la trayectoria diaria del capital revela el riesgo real de ruina que un porcentaje de retorno oculta.", "Daily bankroll paths expose real drawdown and ruin risk hidden by aggregate ROI.", lang),
                what_it_does=tx("Compara políticas de tamaño de apuesta desde Full Kelly (agresivo) hasta Kelly Fraccional 0.25x (prudente).", "Compares stake-sizing rules from aggressive Full Kelly to conservative 0.25x Fractional Kelly.", lang),
                key_finding=tx("Full Kelly (1.0x) colapsa por varianza, mientras Kelly 0.25x (tope 2%) recorta el drawdown en 23 puntos porcentuales.", "Full Kelly (1.0x) suffers severe variance collapse, whereas 0.25x Kelly cuts drawdown by 23 pp.", lang),
                theme=theme,
                lang=lang,
            )

        upsets = diag[diag["diagnostic_type"] == "worst_upset"].head(10)
        if not upsets.empty:
            utbl = pd.DataFrame(
                {
                    tx("Fecha", "Date", lang): upsets["match_date"].astype(str).str[:10],
                    tx("Liga", "League", lang): [format_league_label(c, lang) for c in upsets["league_code"]],
                    tx("Partido", "Match", lang): upsets["home_team_name"].astype(str) + " vs. " + upsets["away_team_name"].astype(str),
                    tx("Marcador", "Score", lang): upsets["home_goals"].astype(int).astype(str) + "–" + upsets["away_goals"].astype(int).astype(str),
                    tx("Prob. Favorito (%)", "Favorite Prob. (%)", lang): upsets["fav_prob"] * 100.0,
                    "Log-Loss": upsets["individual_log_loss"],
                }
            )
            render_centered_table(utbl, download_filename="forensic_upsets.csv", download_key="dl_upsets_v7", theme=theme, lang=lang)
            render_table_legend([("Log-Loss", tx("Penalización individual del partido; valores > 4.0 señalan sorpresas extremas.", "Single-match error penalty; > 4.0 marks an extreme upset.", lang))], theme=theme, lang=lang)

        # --- v7.1.0 / v7.2.0 Quantitative Audit Block: Non-Linear Devigging & Simultaneous Kelly ---
        v71 = summaries.get("v71_audit", {})
        if v71 and "devig_benchmark" in v71 and "risk_staking_backtest" in v71:
            st.markdown("---")
            db = v71["devig_benchmark"]
            rb = v71["risk_staking_backtest"]
            gc = db.get("global_clean", {})
            gc_m = gc.get("methods", {})
            lgbm_gc = gc.get("lgbm_global_hybrid", {})
            pow_m = gc_m.get("power", {})
            mult_m = gc_m.get("multiplicative", {})

            render_chart_header(
                conclusion_title=tx(
                    "Auditoría Cuantitativa v7.1: Devigging No Lineal (Power/Shin) y Kelly Simultáneo",
                    "v7.1 Quantitative Audit: Non-Linear Devigging (Power/Shin) & Simultaneous Kelly",
                    lang,
                ),
                subtitle=tx(
                    f"n = {db.get('clean_evaluated_rows', 0):,} partidos limpios (excluyendo {db.get('excluded_post_cutoff_pinnacle_rows', 0):,} Pinnacle post-{db.get('pinnacle_cutoff_date', '2025-07-23')}).",
                    f"n = {db.get('clean_evaluated_rows', 0):,} clean matches (excluding {db.get('excluded_post_cutoff_pinnacle_rows', 0):,} post-{db.get('pinnacle_cutoff_date', '2025-07-23')} Pinnacle rows).",
                    lang,
                ),
                kicker=tx("CALIBRACIÓN PROBABILÍSTICA Y CONTROL DE RIESGO", "PROBABILISTIC CALIBRATION & RISK CONTROLS", lang),
                theme=theme,
            )

            ece_drop_pct = (1.0 - float(pow_m.get("ece", 0.00337)) / max(float(mult_m.get("ece", 0.00726)), 1e-6)) * 100.0
            q1, q2, q3, q4 = st.columns(4)
            with q1:
                render_kpi_card("RPS (Power vs. LGBM)", f"{float(pow_m.get('rps', 0.0)):.4f}", f"LGBM: {float(lgbm_gc.get('rps', 0.0)):.4f}", "primary", theme=theme)
            with q2:
                render_kpi_card("Market Skill Score (LL)", f"{float(pow_m.get('lgbm_skill_logloss', 0.0))*100:+.2f}%", tx("LGBM vs. Power Devig", "LGBM vs. Power Devig", lang), "accent", theme=theme)
            with q3:
                render_kpi_card("MAPD (LGBM vs. Power)", f"{float(pow_m.get('mapd_lgbm_vs_market', 0.0))*100:.2f} pp", tx("Divergencia media absoluta", "Mean abs prob diff", lang), "away", theme=theme)
            with q4:
                render_kpi_card(tx("Reducción ECE (Power)", "ECE Reduction (Power)", lang), f"-{ece_drop_pct:.1f}%", f"{float(mult_m.get('ece', 0.0)):.4f} → {float(pow_m.get('ece', 0.0)):.4f}", "home", theme=theme)

            # 1) Full-width Devigging Comparison Table
            dv_rows = []
            regime_specs = [
                ("global_clean", tx("Global Limpio (26,360)", "Global Clean (26,360)", lang)),
                ("pre_cutoff_pinnacle", tx("Pre-Corte Pinnacle (14,102)", "Pre-Cutoff Pinnacle (14,102)", lang)),
                ("post_cutoff_market_avg", tx("Post-Corte Market Avg (12,257)", "Post-Cutoff Market Avg (12,257)", lang)),
                ("top5_eu_clean", tx("Top-5 Europa (3,214)", "Top-5 Europe (3,214)", lang)),
            ]
            for r_key, r_lbl in regime_specs:
                reg = db.get(r_key, {})
                for m_name in ("multiplicative", "power", "shin", "logarithmic"):
                    ms = (reg.get("methods") or {}).get(m_name, {})
                    if not ms:
                        continue
                    dv_rows.append(
                        {
                            tx("Régimen", "Regime", lang): r_lbl,
                            tx("Método", "Method", lang): m_name.title(),
                            "Log-Loss": ms.get("log_loss"),
                            "RPS": ms.get("rps"),
                            "Brier": ms.get("brier"),
                            "ECE": ms.get("ece"),
                            "Skill LL (%)": float(ms.get("lgbm_skill_logloss", 0.0)) * 100.0,
                            "MAPD (pp)": float(ms.get("mapd_lgbm_vs_market", 0.0)) * 100.0,
                        }
                    )
            if dv_rows:
                render_centered_table(pd.DataFrame(dv_rows), download_filename="v71_devig_benchmark.csv", download_key="dl_v71_devig", theme=theme, lang=lang)
                render_table_legend(
                    [
                        ("RPS", tx("Ranked Probability Score ordinal [H, D, A] (menor es mejor).", "Ordinal Ranked Probability Score [H, D, A] (lower is better).", lang)),
                        ("ECE", tx("Error Esperado de Calibración; Power y Shin reducen la distorsión favorito-underdog.", "Expected Calibration Error; Power & Shin reduce favourite-longshot distortion.", lang)),
                        ("Skill LL / MAPD", tx("Habilidad relativa de LGBM frente al mercado (1 − LL_modelo/LL_mercado) y diferencia media absoluta.", "Relative LGBM skill vs market (1 − model/market) and mean absolute probability difference.", lang)),
                    ],
                    theme=theme,
                    lang=lang,
                )

            # 2) Full-Width Plotly Chart: Calibration Bias (pp) by Stratum (Multiplicative vs Power vs Shin)
            strata = gc.get("stratified_outcomes", {})
            stratum_keys = [
                ("favorites_gt_055", tx("Favoritos (P > 55%)", "Favorites (P > 55%)", lang)),
                ("balanced_025_055", tx("Equilibrados (25–55%)", "Balanced (25–55%)", lang)),
                ("underdogs_lt_025", tx("Underdogs (P < 25%)", "Underdogs (P < 25%)", lang)),
            ]
            x_strata = [lbl for _, lbl in stratum_keys]
            fig_dv = go.Figure()
            for m_key, m_lbl, m_clr in [
                ("multiplicative", "Multiplicative", theme["danger"]),
                ("power", "Power", theme["primary"]),
                ("shin", "Shin (1992/93)", theme["away"]),
            ]:
                y_bias = [float(((strata.get(sk) or {}).get(m_key) or {}).get("calibration_bias_pp", 0.0)) for sk, _ in stratum_keys]
                fig_dv.add_trace(
                    go.Bar(
                        name=m_lbl,
                        x=x_strata,
                        y=y_bias,
                        marker={"color": m_clr},
                        text=[f"{v:+.2f} pp" for v in y_bias],
                        textposition="outside",
                    )
                )
            fig_dv.add_hline(y=0.0, line_color=theme["text_secondary"], line_dash="dash", line_width=1.4)
            fig_dv.update_layout(barmode="group")
            fig_dv.update_yaxes(title_text=tx("Sesgo de Calibración (Media Pred − Real, pp)", "Calibration Bias (Pred Mean − Actual, pp)", lang))
            fig_dv.update_xaxes(title_text=tx("Tramo de Probabilidad de Mercado", "Market Probability Stratum", lang))
            render_chart_header(
                conclusion_title=tx("Sesgo Favorito-Underdog: Power y Shin corrigen hasta 2.05 pp frente al Devig Multiplicativo", "Favourite-Longshot Bias: Power & Shin eliminate up to 2.05 pp distortion vs. Multiplicative", lang),
                subtitle=tx("Valores cercanos a 0 pp indican calibración perfecta (evaluado sobre 79,080 resultados 1X2 limpios).", "Values close to 0 pp indicate unbiased calibration (evaluated across 79,080 clean 1X2 outcomes).", lang),
                kicker=tx("CORRECCIÓN DE SESGO FAVORITO-UNDERDOG", "FAVOURITE-LONGSHOT BIAS CORRECTION", lang),
                theme=theme,
            )
            apply_stadium_plotly_layout(fig_dv, theme, height=380)
            st.plotly_chart(fig_dv, width="stretch", theme=None, config=PLOTLY_CONFIG)
            render_chart_guide(
                why_chart=tx("Desglosar el sesgo por tramo de probabilidad demuestra por qué dividir por el overround (multiplicativo) genera falsos edges en favoritos.", "Stratifying calibration bias exposes why proportional (multiplicative) devigging triggers false value signals on heavy favorites.", lang),
                what_it_does=tx("Compara la diferencia (Prob. media estimada − Tasa real de acierto) en puntos porcentuales para Favoritos, Equilibrados y Underdogs.", "Compares (Predicted Mean − Actual Hit Rate) in percentage points across Favorites, Balanced, and Underdogs.", lang),
                key_finding=tx("Multiplicative subestima favoritos en -2.40 pp y sobreestima underdogs en +1.01 pp; Power reduce ambos sesgos a -0.34 pp y +0.12 pp (Shin: -1.03 pp / +0.39 pp).", "Multiplicative underprices favorites by -2.40 pp and overprices underdogs by +1.01 pp; Power shrinks both to -0.34 pp and +0.12 pp (Shin: -1.03 pp / +0.39 pp).", lang),
                theme=theme,
                lang=lang,
            )

            # 3) Simultaneous Kelly & Value Sanity Gates Comparison Table
            rk_rows = []
            strat_labels = {
                "kelly_1_0x": "Kelly 1.0x",
                "kelly_0_25x_cap2pct": tx("Kelly 0.25x cap 2% (v7.0.1)", "0.25x Kelly 2% cap (v7.0.1)", lang),
                "kelly_0_25x_sanity_simultaneous": tx("Kelly 0.25x + Sanity + Cap 12% (v7.1.0)", "0.25x Kelly + Sanity + 12% Cap (v7.1.0)", lang),
            }
            for subset_key, subset_lbl in [
                ("all_value_candidates", tx("Todos (Edge >= 5%)", "All (Edge >= 5%)", lang)),
                ("public_bias_filtered", tx("Con Public Bias > 0", "Public Bias > 0", lang)),
            ]:
                for item in rb.get(subset_key, []):
                    rk_rows.append(
                        {
                            tx("Universo", "Universe", lang): subset_lbl,
                            tx("Política", "Policy", lang): strat_labels.get(item["strategy"], item["strategy"]),
                            tx("Apuestas", "Bets", lang): int(item["n_bets"]),
                            tx("Bankroll Final", "Final Bankroll", lang): float(item["final_bankroll"]),
                            "ROI Turnover (%)": float(item["roi_on_turnover_pct"]),
                            "Max DD (%)": float(item["max_drawdown_pct"]),
                            "Daily Sharpe": float(item["daily_sharpe"]),
                            "Daily VaR 95%": float(item["daily_var_95_pct"]),
                            tx("Max Slate (%)", "Max Slate (%)", lang): float(item["max_slate_exposure_pct"]),
                            "CLV (pp)": float(item["mean_clv_pp"]) if item.get("mean_clv_pp") is not None else float("nan"),
                        }
                    )
            if rk_rows:
                render_centered_table(pd.DataFrame(rk_rows), download_filename="v71_simultaneous_kelly_audit.csv", download_key="dl_v71_kelly", theme=theme, lang=lang)
                render_table_legend(
                    [
                        ("ROI Turnover (%)", tx("Retorno neto dividido entre volumen total apostado; v7.1.0 recorta la pérdida de -5.62% a -1.42%.", "Net profit divided by total turnover; v7.1.0 trims loss from -5.62% to -1.42%.", lang)),
                        ("Daily VaR 95% / Max Slate", tx("Pérdida diaria en el percentil 5% y exposición máxima en una sola jornada (acotada al 12% en v7.1.0).", "5th-percentile daily loss and maximum single-day exposure (capped at 12% in v7.1.0).", lang)),
                    ],
                    theme=theme,
                    lang=lang,
                )

    # --- TAB 3: CLOSED-LOOP LIVE LEDGER ---
    with tab_cl:
        n_tot = len(ledger)
        settled = ledger[ledger["status"] == "settled"] if (not ledger.empty and "status" in ledger.columns) else pd.DataFrame()
        pending = ledger[ledger["status"] == "pending"] if (not ledger.empty and "status" in ledger.columns) else pd.DataFrame()
        hit_str = f"{float(settled['top1_hit'].mean())*100:.1f}%" if not settled.empty else tx("Pendiente cierre", "Awaiting results", lang)
        brier_str = f"{float(settled['brier_score'].mean()):.2f}" if not settled.empty else "—"

        cl1, cl2, cl3, cl4 = st.columns(4)
        with cl1:
            render_kpi_card(tx("Predicciones Emitidas", "Logged Predictions", lang), f"{n_tot}", tx("Snapshot pre-partido", "Pre-kickoff snapshots", lang), "primary", theme=theme)
        with cl2:
            render_kpi_card(tx("Liquidadas (Reales)", "Settled (Real)", lang), f"{len(settled)}", tx("Contrastadas con marcador final", "Matched against final scores", lang), "home", theme=theme)
        with cl3:
            render_kpi_card(tx("Pendientes de Juego", "Pending Kickoff", lang), f"{len(pending)}", tx("Se liquidan al sincronizar Delta", "Auto-settled on Delta sync", lang), "model", theme=theme)
        with cl4:
            render_kpi_card(tx("Acierto Top-1 / Brier", "Top-1 Hit / Brier", lang), hit_str, f"Brier: {brier_str}", "away", theme=theme)

        render_chart_header(
            conclusion_title=tx("Auditoría Closed-Loop: confianza de predicciones emitidas por liga y estado", "Closed-Loop Audit: confidence of logged predictions by league & status", lang),
            subtitle=tx("Cada predicción queda congelada antes del partido y se audita automáticamente cuando entra el resultado real.", "Every forecast is frozen pre-match and automatically settled once real scores arrive.", lang),
            kicker=tx("CICLO CERRADO (PREDICCIÓN VS. RESULTADO REAL)", "CLOSED-LOOP TRACKER"),
            theme=theme,
        )
        fig_cl = go.Figure()
        if not ledger.empty:
            lg_agg = ledger.groupby(["league_code", "status"], as_index=False).agg(n=("top1_prob", "count"), avg_p=("top1_prob", "mean"))
            for st_val, clr in [("settled", theme["home"]), ("pending", theme["model"])]:
                ss = lg_agg[lg_agg["status"] == st_val]
                if ss.empty:
                    continue
                fig_cl.add_trace(
                    go.Bar(
                        x=ss["league_code"].astype(str),
                        y=ss["avg_p"] * 100.0,
                        name=tx("Liquidadas", "Settled", lang) if st_val == "settled" else tx("Pendientes", "Pending", lang),
                        marker={"color": clr},
                        text=[f"{p*100:.1f}% (n={int(n)})" for p, n in zip(ss["avg_p"], ss["n"])],
                        textposition="outside",
                    )
                )
            fig_cl.update_yaxes(title_text=tx("Confianza Media Top-1 (%)", "Avg Top-1 Confidence (%)", lang), range=[0, 108])
            fig_cl.update_xaxes(title_text=tx("Liga", "League", lang))
        else:
            fig_cl.add_trace(go.Bar(x=[tx("Sin registros", "Empty", lang)], y=[0.0], marker={"color": theme["benchmark"]}))
        apply_stadium_plotly_layout(fig_cl, theme, height=340)
        st.plotly_chart(fig_cl, width="stretch", theme=None, config=PLOTLY_CONFIG)
        render_chart_guide(
            why_chart=tx("Un registro inmutable pre-partido evita el sesgo retrospectivo y mide la precisión real día tras día.", "An immutable pre-match ledger prevents hindsight bias and tracks real day-by-day accuracy.", lang),
            what_it_does=tx("Agrupa las predicciones guardadas en predictions_ledger.parquet por liga y estado (pendiente vs. liquidada).", "Groups logged predictions in predictions_ledger.parquet by league and status (pending vs. settled).", lang),
            key_finding=tx(f"Hay {n_tot} predicciones registradas ({len(settled)} liquidadas, {len(pending)} pendientes) listas para liquidación automática al finalizar la jornada.", f"{n_tot} predictions logged ({len(settled)} settled, {len(pending)} pending) ready for automatic post-match settlement.", lang),
            theme=theme,
            lang=lang,
        )

        if not ledger.empty:
            ltbl = pd.DataFrame(
                {
                    tx("Fecha", "Date", lang): ledger["match_date"].astype(str),
                    tx("Liga", "League", lang): ledger["league_code"].astype(str),
                    tx("Partido", "Match", lang): ledger["home_team_name"].astype(str) + " vs. " + ledger["away_team_name"].astype(str),
                    tx("Jugada #1", "#1 Pick", lang): ledger["top1_market_label"].astype(str),
                    tx("Prob. (%)", "Prob. (%)", lang): ledger["top1_prob"] * 100.0,
                    tx("Estado", "Status", lang): ledger["status"].astype(str),
                    tx("Resultado", "Result", lang): ledger["actual_result"].astype(object).fillna("—").astype(str),
                    tx("Acierto", "Hit", lang): ledger["top1_hit"],
                }
            )
            render_centered_table(ltbl.head(30), download_filename="predictions_ledger.csv", download_key="dl_ledger_v7", theme=theme, lang=lang)
            render_table_legend(
                [
                    (tx("Estado", "Status", lang), tx("'pending' antes del partido; cambia automáticamente a 'settled' al entrar el resultado oficial.", "'pending' pre-kickoff; automatically turns 'settled' when official results arrive.", lang)),
                    (tx("Acierto", "Hit", lang), tx("Verifica automáticamente si la jugada #1 predicha ocurrió en el partido real.", "Automatically checks whether the #1 predicted market occurred in reality.", lang)),
                ],
                theme=theme,
                lang=lang,
            )

    # --- TAB 4: TECHNICAL DOCS ---
    with tab_docs:
        doc_options = {
            "Auditoría Forense v3.0 y Catálogo de Conflictos C1–C12 (docs/DATA_AUDIT_V3_CONFLICTS.md)": "DATA_AUDIT_V3_CONFLICTS.md",
            "Metodología y Contexto Histórico (docs/METODOLOGIA_Y_CONTEXTO_HISTORICO.md)": "METODOLOGIA_Y_CONTEXTO_HISTORICO.md",
            "Arquitectura del Sistema (docs/ARCHITECTURE.md)": "ARCHITECTURE.md",
            "Model Cards y Calibración (docs/MODEL_CARDS.md)": "MODEL_CARDS.md",
            "Documentación Técnica Completa (docs/DOCUMENTACION_TECNICA_COMPLETA.md)": "DOCUMENTACION_TECNICA_COMPLETA.md",
        }
        doc_sel = st.selectbox(tx("📚 Visor de Documentación Técnica y Forense", "📚 Technical & Forensic Documentation Viewer", lang), list(doc_options.keys()), key="doc_viewer_sel")
        with st.expander(tx("📖 Leer documento seleccionado", "📖 Read selected document", lang), expanded=False):
            st.markdown(read_markdown_doc(doc_options[doc_sel], ASSET_CACHE_VERSION))


# ---------------------------------------------------------------------------
# Main Application Entry Point (14-View v7.0.0 Shell)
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

    telemetry = compute_storage_telemetry(ASSET_CACHE_VERSION)

    with st.sidebar:
        render_html(
            f"""
            <div style="padding:0.2rem 0 0.45rem 0;">
            <div style="font-size:1.15rem;font-weight:800;letter-spacing:-0.02em;">⚽ football-360-ml</div>
            <div style="font-size:0.78rem;opacity:0.82;">{tr("app.subtitle_sidebar", lang)}</div>
            </div>
            """
        )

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
            saved_idx = int(st.session_state.get("active_view_idx", 0))
            st.session_state["sidebar_nav_radio"] = nav_list[min(max(saved_idx, 0), len(nav_list) - 1)]

        selected_section = st.radio(tr("app.nav_label", lang), nav_list, key="sidebar_nav_radio")
        idx = nav_list.index(selected_section)
        st.session_state["active_view_idx"] = idx

        st.markdown("---")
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
                            st.success(tr("app.sync_ok", lang, recent=sync_res.get("recent_results_count", 0), upcoming=sync_res.get("upcoming_fixtures_count", 0)))
                            st.caption(tr("app.sync_cloud_note", lang))
                            st.rerun()
                    except Exception as _exc:
                        st.info(f"{tr('app.sync_no_keys', lang)} ({type(_exc).__name__})")

        st.caption(tr("app.cache_caption", lang, ver=ASSET_CACHE_VERSION, runtime_mb=telemetry["runtime_mb"], max_mb=telemetry["max_mb"]))

    theme = get_theme(st.session_state["dark_mode"], lang=lang)
    inject_blueprint_css(theme)

    serving = load_serving_tables(ASSET_CACHE_VERSION)
    analytics = load_analytics_360_tables(ASSET_CACHE_VERSION)
    v6_live = load_v6_live_tables(ASSET_CACHE_VERSION)
    summaries = load_json_summaries(ASSET_CACHE_VERSION)
    cyclical_audit = summaries.get("cyclical", {})

    if idx == 0:
        render_view_guide(serving, analytics, summaries, telemetry, theme, lang=lang)
    elif idx == 1:
        render_view_player_360(analytics, theme, cache_version=ASSET_CACHE_VERSION, lang=lang)
    elif idx == 2:
        render_view_club_360(analytics, theme, cache_version=ASSET_CACHE_VERSION, lang=lang)
    elif idx == 3:
        render_view_rankings_tiers(analytics, summaries.get("curves", {}), theme, lang=lang, cache_version=ASSET_CACHE_VERSION)
    elif idx == 4:
        render_view_goat_longevity(analytics, theme, cache_version=ASSET_CACHE_VERSION, lang=lang)
    elif idx == 5:
        render_view_clustering_ml(analytics, summaries, theme, lang=lang)
    elif idx == 6:
        render_view_tactical_clash_v7(v6_live, summaries, theme, lang=lang)
    elif idx == 7:
        render_view_youth_development(analytics, summaries.get("curves", {}), theme, lang=lang)
    elif idx == 8:
        render_view_transfer_fit_v7(analytics, theme, cache_version=ASSET_CACHE_VERSION, cyclical_audit=cyclical_audit, lang=lang)
    elif idx == 9:
        render_view_upcoming_and_sim_v7(v6_live, build_active_club_profiles(ASSET_CACHE_VERSION), load_poisson_model(ASSET_CACHE_VERSION), theme, lang=lang, preds_hist=serving["preds"], cache_version=ASSET_CACHE_VERSION)
    elif idx == 10:
        render_view_stars_tracker_v7(v6_live, theme, lang=lang)
    elif idx == 11:
        render_view_sub23_radar(analytics, summaries.get("curves", {}), theme, cyclical_audit=cyclical_audit, lang=lang)
    elif idx == 12:
        render_view_monte_carlo(serving, analytics, theme, cyclical_audit=cyclical_audit, lang=lang, cache_version=ASSET_CACHE_VERSION)
    elif idx == 13:
        render_view_technical_audit_v7(serving, v6_live, summaries, theme, lang=lang)

    render_footer_author(theme, lang=lang)


if __name__ == "__main__":
    main()
