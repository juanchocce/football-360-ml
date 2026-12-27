"""football-360-ml v7.0 — Core Exploration & Scouting Views (Views 2, 3, 4, 5, 6, 8).

Enforces:
- 100% AST triple parity: every st.plotly_chart() passes through apply_stadium_plotly_layout()
  with config=PLOTLY_CONFIG and is followed by render_chart_guide().
- Mandatory defaults: Cristiano Ronaldo (Views 2, 5, 6) and Lamine Yamal (View 8).
- Strictly positional tiers (performance_band_v7 across GK/DF/MF/FW), position+volume outlier filtering,
  plain human language (zero opaque jargon), and 100% render_table_legend coverage.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

_ROOT_DIR = Path(__file__).resolve().parents[1]
_APP_DIR = Path(__file__).resolve().parent
for _p in (str(_ROOT_DIR), str(_APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

MODULE_VERSION = "v7.6.0"

try:
    import app.ui_theme as _ui_theme_mod

    if getattr(_ui_theme_mod, "MODULE_VERSION", None) != MODULE_VERSION:
        _ui_theme_mod = importlib.reload(_ui_theme_mod)
    from app.ui_theme import (
        PLOTLY_CONFIG,
        _safe_float,
        _safe_int,
        add_top5_outlier_labels,
        apply_stadium_plotly_layout,
        format_league_label,
        render_callout_box,
        render_centered_table,
        render_chart_guide,
        render_chart_header,
        render_dual_explainer,
        render_hero_banner,
        render_kpi_card,
        render_table_legend,
        tr,
    )
except ImportError:
    import ui_theme as _ui_theme_mod

    if getattr(_ui_theme_mod, "MODULE_VERSION", None) != MODULE_VERSION:
        _ui_theme_mod = importlib.reload(_ui_theme_mod)
    from ui_theme import (
        PLOTLY_CONFIG,
        _safe_float,
        _safe_int,
        add_top5_outlier_labels,
        apply_stadium_plotly_layout,
        format_league_label,
        render_callout_box,
        render_centered_table,
        render_chart_guide,
        render_chart_header,
        render_dual_explainer,
        render_hero_banner,
        render_kpi_card,
        render_table_legend,
        tr,
    )

try:
    import app.views_v5_addons as _v5_addons_mod

    if getattr(_v5_addons_mod, "MODULE_VERSION", None) != MODULE_VERSION:
        _v5_addons_mod = importlib.reload(_v5_addons_mod)
    from app.views_v5_addons import (
        load_cr7_al_nassr_lazy,
        load_disciplinary_balance_lazy,
        load_international_tournaments_lazy,
        load_league_standings_history_lazy,
        load_penalties_pressure_lazy,
        load_peru_liga1_lazy,
        load_positional_archetypes_lazy,
        load_regime_churn_lazy,
        load_role_drift_player_lazy,
        load_universal_player_slice,
        match_club_regime_churn,
        match_player_penalties_row,
        render_goat_universal_tiers_block,
        render_player_universal_2002_2026_block,
        tx,
    )
except ImportError:
    import views_v5_addons as _v5_addons_mod

    if getattr(_v5_addons_mod, "MODULE_VERSION", None) != MODULE_VERSION:
        _v5_addons_mod = importlib.reload(_v5_addons_mod)
    from views_v5_addons import (
        load_cr7_al_nassr_lazy,
        load_disciplinary_balance_lazy,
        load_international_tournaments_lazy,
        load_league_standings_history_lazy,
        load_penalties_pressure_lazy,
        load_peru_liga1_lazy,
        load_positional_archetypes_lazy,
        load_regime_churn_lazy,
        load_role_drift_player_lazy,
        load_universal_player_slice,
        match_club_regime_churn,
        match_player_penalties_row,
        render_goat_universal_tiers_block,
        render_player_universal_2002_2026_block,
        tx,
    )


BAND_COLORS: dict[str, str] = {
    "Galáctico": "#F59E0B",
    "Estrella": "#10B981",
    "Titular Top": "#3B82F6",
    "Nivel Medio": "#64748B",
    "Nivel Bajo": "#E11D48",
    "Muestra Insuficiente": "#475569",
}

ARCHETYPE_PALETTE: list[str] = [
    "#10B981",
    "#3B82F6",
    "#F59E0B",
    "#E11D48",
    "#8B5CF6",
    "#06B6D4",
    "#EC4899",
    "#84CC16",
]

DISPLAY_NAME_MAP: dict[str, str] = {
    "Kylian Mbappe-Lottin": "Kylian Mbappé",
}


def _find_label(options: list[str], needle: str, fallback_idx: int = 0) -> str:
    low = needle.lower()
    for opt in options:
        if low in opt.lower():
            return opt
    return options[min(fallback_idx, len(options) - 1)] if options else ""


def _build_shot_surface_grid(shot_row: pd.Series) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize smooth parametric 2D xG pitch density grid from player_shot_dna metrics."""
    gx = np.linspace(0.65, 1.0, 28)
    gy = np.linspace(0.10, 0.90, 28)
    XX, YY = np.meshgrid(gx, gy)
    cx = float(np.clip(shot_row.get("avg_shot_x", 0.86), 0.70, 0.96))
    cy = float(np.clip(shot_row.get("avg_shot_y", 0.50), 0.25, 0.75))
    xg_shot = float(np.clip(shot_row.get("avg_xg_per_shot", 0.12), 0.03, 0.35))
    p_six = float(shot_row.get("pct_six_yard_box", 0.15))
    p_box = float(shot_row.get("pct_penalty_area", 0.60))
    p_out = float(shot_row.get("pct_outside_box", 0.25))

    z_six = p_six * 1.8 * np.exp(-(((XX - 0.955) / 0.035) ** 2 + ((YY - 0.50) / 0.11) ** 2))
    z_box = p_box * 1.1 * np.exp(-(((XX - cx) / 0.065) ** 2 + ((YY - cy) / 0.16) ** 2))
    z_out = p_out * 0.45 * np.exp(-(((XX - 0.76) / 0.06) ** 2 + ((YY - cy) / 0.22) ** 2))
    ZZ = np.clip((z_six + z_box + z_out) * (xg_shot / 0.12) * 0.32, 0.0, 0.65)
    return XX, YY, ZZ


# ---------------------------------------------------------------------------
# Helper: V2 Lazy Role Drift (2014–2025) & Penalties Pressure (Beta-Binomial)
# ---------------------------------------------------------------------------
def _render_v2_roledrift_and_penalties(
    pid1: int,
    p1_name: str,
    theme: dict[str, str],
    cache_version: str,
    lang: str = "es",
) -> None:
    """Strictly lazy on-demand Role Drift (2014–2025) and Beta-Binomial Penalties section for View 2."""
    st.markdown("---")
    t_rd, t_pen = st.tabs([tr("v74.v2_tab_roledrift", lang), tr("v74.v2_tab_penalties", lang)])

    with t_rd:
        rd_raw = load_role_drift_player_lazy(int(pid1), cache_version)
        if rd_raw.empty:
            st.info(
                tx(
                    f"Sin serie óptica anual (2014–2025) registrada para {p1_name}.",
                    f"No annual Top-5 optical series (2014–2025) recorded for {p1_name}.",
                    lang,
                )
            )
        else:
            min450_on = st.checkbox(
                tx(
                    "Filtrar temporadas con >= 450 min (evita ruido de debuts con pocos tiros)",
                    "Filter seasons with >= 450 min (avoids low-volume debut noise)",
                    lang,
                ),
                value=True,
                key="v2_roledrift_min450",
            )
            low_min_cnt = int((rd_raw["minutes"] < 450).sum())
            rd_df = rd_raw[rd_raw["minutes"] >= 450].copy() if min450_on else rd_raw.copy()
            if rd_df.empty:
                rd_df = rd_raw.copy()
            rd_df["season_lbl"] = rd_df["season_start_year"].astype(int).astype(str) + "/" + (rd_df["season_start_year"].astype(int) + 1).astype(str).str[-2:]
            max_opt_yr = int(rd_df["season_start_year"].max())
            min_opt_yr = int(rd_df["season_start_year"].min())
            range_note = (
                tx(
                    f"Cobertura óptica Top-5: {min_opt_yr}–{max_opt_yr} (sin imputación pre-2014; salida de Top-5 europeo no se extrapola).",
                    f"Top-5 optical span: {min_opt_yr}–{max_opt_yr} (strict NaN pre-2014; non-Top-5 seasons are not extrapolated).",
                    lang,
                )
                if max_opt_yr <= 2022
                else tx(
                    f"Cobertura óptica Top-5: {min_opt_yr}–{max_opt_yr} (descomposición ortogonal sin mezclar G+A crudos).",
                    f"Top-5 optical span: {min_opt_yr}–{max_opt_yr} (orthogonal decomposition without mixing raw G+A).",
                    lang,
                )
            )
            if low_min_cnt > 0 and min450_on:
                range_note += tx(f" · {low_min_cnt} temp. < 450 min oculta(s).", f" · {low_min_cnt} season(s) < 450 min hidden.", lang)

            render_chart_header(
                conclusion_title=tx(
                    f"Evolución posicional (Role Drift) de {p1_name}: cuota de remate vs. progresión y presencia en área",
                    f"Annual Role Drift of {p1_name}: finishing share vs. progression share & in-box shooting",
                    lang,
                ),
                subtitle=range_note,
                kicker=tx("EVOLUCIÓN DE ROL ANUAL (2014–2025 · ÓPTICO TOP-5)", "ANNUAL ROLE DRIFT (2014–2025 · TOP-5 OPTICAL)"),
                theme=theme,
            )

            fig_rd = go.Figure()
            fig_rd.add_trace(
                go.Scatter(
                    x=rd_df["season_lbl"],
                    y=rd_df["finish_share"] * 100.0,
                    mode="lines+markers",
                    name=tx("Cuota Remate (npxG / [npxG+xA]) %", "Finish Share (npxG / [npxG+xA]) %", lang),
                    line={"color": theme["primary"], "width": 2.8},
                    marker={"size": 8},
                )
            )
            fig_rd.add_trace(
                go.Scatter(
                    x=rd_df["season_lbl"],
                    y=rd_df["progression_share"] * 100.0,
                    mode="lines+markers",
                    name=tx("Cuota Progresión (xGBuildup / xGChain) %", "Progression Share (xGBuildup / xGChain) %", lang),
                    line={"color": theme["away"], "width": 2.4},
                    marker={"size": 7},
                )
            )
            fig_rd.add_trace(
                go.Scatter(
                    x=rd_df["season_lbl"],
                    y=rd_df["pct_shots_in_box"] * 100.0,
                    mode="lines+markers",
                    name=tx("% Tiros dentro del Área", "% Shots Inside Box", lang),
                    line={"color": theme["model"], "width": 2.2, "dash": "dot"},
                    marker={"size": 7},
                )
            )
            fig_rd.add_trace(
                go.Scatter(
                    x=rd_df["season_lbl"],
                    y=rd_df["avg_shot_dist_m"],
                    mode="lines+markers",
                    name=tx("Distancia Media Tiro (m)", "Avg Shot Distance (m)", lang),
                    line={"color": theme["accent"], "width": 2.0, "dash": "dash"},
                    marker={"size": 6},
                    yaxis="y2",
                )
            )
            fig_rd.update_xaxes(title_text=tx("Temporada", "Season", lang))
            fig_rd.update_yaxes(title_text=tx("Proporción (%)", "Share (%)", lang), range=[0, 105])
            fig_rd.update_layout(
                yaxis2={
                    "title": {"text": tx("Distancia Tiro (m)", "Shot Dist. (m)", lang)},
                    "overlaying": "y",
                    "side": "right",
                    "showgrid": False,
                    "range": [5, 30],
                }
            )
            apply_stadium_plotly_layout(fig_rd, theme, height=370)
            st.plotly_chart(fig_rd, width="stretch", theme=None, config=PLOTLY_CONFIG)

            f_first = float(rd_df["finish_share"].iloc[0]) * 100.0
            f_last = float(rd_df["finish_share"].iloc[-1]) * 100.0
            d_first = float(rd_df["avg_shot_dist_m"].iloc[0]) if pd.notna(rd_df["avg_shot_dist_m"].iloc[0]) else float("nan")
            d_last = float(rd_df["avg_shot_dist_m"].iloc[-1]) if pd.notna(rd_df["avg_shot_dist_m"].iloc[-1]) else float("nan")
            dist_txt = f"{d_first:.1f}m → {d_last:.1f}m" if (np.isfinite(d_first) and np.isfinite(d_last)) else "—"
            render_chart_guide(
                why_chart=tx(
                    "Separar la cuota de remate (npxG) de la cuota de progresión (xGBuildup) revela cambios reales de rol táctico sin mezclar G+A crudos.",
                    "Separating finishing share (npxG) from progression share (xGBuildup) reveals genuine tactical role evolution without mixing raw G+A.",
                    lang,
                ),
                what_it_does=tx(
                    "Traza año a año el peso del remate, la construcción y el % de disparos en el área (eje izquierdo) junto a la distancia media de tiro en metros (eje derecho).",
                    "Plots annual finishing share, buildup share, and inside-box shot % (left axis) alongside average shot distance in meters (right axis).",
                    lang,
                ),
                key_finding=tx(
                    f"De {rd_df['season_lbl'].iloc[0]} a {rd_df['season_lbl'].iloc[-1]}, {p1_name} pasó de {f_first:.1f}% a {f_last:.1f}% en cuota de remate (distancia media: {dist_txt}).",
                    f"From {rd_df['season_lbl'].iloc[0]} to {rd_df['season_lbl'].iloc[-1]}, {p1_name} shifted from {f_first:.1f}% to {f_last:.1f}% finishing share (avg shot distance: {dist_txt}).",
                    lang,
                ),
                theme=theme,
                lang=lang,
            )

    with t_pen:
        pen_df = load_penalties_pressure_lazy(cache_version)
        prow = match_player_penalties_row(pen_df, int(pid1), p1_name)
        in_att = int(prow.get("in_play_attempts") or 0) if prow else 0
        so_att = int(prow.get("shootout_attempts") or 0) if prow else 0
        if prow is None or (in_att + so_att) == 0:
            st.info(
                tx(
                    f"Sin muestra suficiente de penales registrados (In-Play o Shootout) para {p1_name}.",
                    f"Insufficient sample of recorded penalties (In-Play or Shootout) for {p1_name}.",
                    lang,
                )
            )
        else:
            in_sc = int(prow.get("in_play_scored") or 0)
            hp_att = int(prow.get("hp_inplay_attempts") or 0)
            hp_sc = int(prow.get("hp_inplay_scored") or 0)
            so_sc = int(prow.get("shootout_scored") or 0)
            tot_hp_att = int(prow.get("high_pressure_total_attempts") or 0)
            tot_hp_sc = int(prow.get("high_pressure_total_scored") or 0)

            def _fmt_pct(v: Any) -> float:
                fv = _safe_float(v, float("nan"))
                return fv * 100.0 if np.isfinite(fv) else float("nan")

            in_ci_lo = _fmt_pct(prow.get("in_play_ci90_lo"))
            in_ci_hi = _fmt_pct(prow.get("in_play_ci90_hi"))
            ci_str = f"[{in_ci_lo:.1f}% – {in_ci_hi:.1f}%]" if (np.isfinite(in_ci_lo) and np.isfinite(in_ci_hi) and in_att > 0) else "—"

            pen_rows = [
                {
                    tx("Contexto (Separado de npG/npxG)", "Context (Separated from npG/npxG)", lang): tx("In-Play (Tiempo Reglamentario)", "In-Play (Regulation)", lang),
                    tx("Anotados / Intentos", "Scored / Attempts", lang): f"{in_sc} / {in_att}",
                    tx("Tasa Cruda (%)", "Raw Rate (%)", lang): _fmt_pct(prow.get("in_play_raw_conv")) if in_att > 0 else float("nan"),
                    tx("Empirical-Bayes (%)", "Empirical-Bayes (%)", lang): _fmt_pct(prow.get("in_play_bayes_conv")) if in_att > 0 else float("nan"),
                    "IC 90%": ci_str,
                    tx("Atajados / Fallados", "Saved / Missed", lang): f"{int(prow.get('in_play_saved') or 0)} / {int(prow.get('in_play_missed') or 0) + int(prow.get('in_play_post') or 0)}",
                },
                {
                    tx("Contexto (Separado de npG/npxG)", "Context (Separated from npG/npxG)", lang): tx("Alta Presión In-Play (min ≥ 75 y |dif| ≤ 1)", "High-Pressure In-Play (min ≥ 75 & |diff| ≤ 1)", lang),
                    tx("Anotados / Intentos", "Scored / Attempts", lang): f"{hp_sc} / {hp_att}",
                    tx("Tasa Cruda (%)", "Raw Rate (%)", lang): _fmt_pct(prow.get("hp_inplay_raw_conv")) if hp_att > 0 else float("nan"),
                    tx("Empirical-Bayes (%)", "Empirical-Bayes (%)", lang): _fmt_pct(prow.get("hp_inplay_bayes_conv")) if hp_att > 0 else float("nan"),
                    "IC 90%": "—",
                    tx("Atajados / Fallados", "Saved / Missed", lang): "—",
                },
                {
                    tx("Contexto (Separado de npG/npxG)", "Context (Separated from npG/npxG)", lang): tx("Shootout (Tandas KO)", "Shootout (KO Shootouts)", lang),
                    tx("Anotados / Intentos", "Scored / Attempts", lang): f"{so_sc} / {so_att}",
                    tx("Tasa Cruda (%)", "Raw Rate (%)", lang): _fmt_pct(prow.get("shootout_raw_conv")) if so_att > 0 else float("nan"),
                    tx("Empirical-Bayes (%)", "Empirical-Bayes (%)", lang): _fmt_pct(prow.get("shootout_bayes_conv")) if so_att > 0 else float("nan"),
                    "IC 90%": "—",
                    tx("Atajados / Fallados", "Saved / Missed", lang): f"{int(prow.get('shootout_saved') or 0)} / {int(prow.get('shootout_missed') or 0)}",
                },
                {
                    tx("Contexto (Separado de npG/npxG)", "Context (Separated from npG/npxG)", lang): tx("Alta Presión Combinada (In-Play AP + KO)", "Combined High-Pressure (HP In-Play + KO)", lang),
                    tx("Anotados / Intentos", "Scored / Attempts", lang): f"{tot_hp_sc} / {tot_hp_att}",
                    tx("Tasa Cruda (%)", "Raw Rate (%)", lang): (tot_hp_sc / tot_hp_att * 100.0) if tot_hp_att > 0 else float("nan"),
                    tx("Empirical-Bayes (%)", "Empirical-Bayes (%)", lang): _fmt_pct(prow.get("high_pressure_total_bayes_conv")) if tot_hp_att > 0 else float("nan"),
                    "IC 90%": "—",
                    tx("Atajados / Fallados", "Saved / Missed", lang): "—",
                },
            ]
            render_centered_table(
                pd.DataFrame(pen_rows),
                max_chars=44,
                download_filename=f"penalties_pressure_{int(pid1)}.csv",
                download_key=f"dl_v2_pen_{int(pid1)}",
                theme=theme,
                lang=lang,
            )
            render_table_legend(
                [
                    ("Empirical-Bayes (%)", tx("Encogimiento Beta-Binomial con prior empírico p0 = 81.0% (In-Play) y p0 = 74.1% (Shootout), tope conservador M = 120 (MoM sin tope: 440.1 / 238.9, reflejando baja varianza real entre ejecutores).", "Beta-Binomial shrinkage with empirical priors p0 = 81.0% (In-Play) and p0 = 74.1% (Shootout), conservative cap M = 120 (uncapped MoM: 440.1 / 238.9 reflecting tight true between-player variance).", lang)),
                    (tx("Separación estricta", "Strict Separation", lang), tx("Los penales (deduplicados Understat + xgtables 2014–2025) y las tandas KO nunca se mezclan con npG ni npxG.", "Deduplicated In-Play penalties (Understat + xgtables 2014–2025) and KO shootouts are never mixed with npG or npxG.", lang)),
                ],
                theme=theme,
                lang=lang,
            )


def _share_to_pct_scalar(val: Any) -> float:
    """Normalize a share value stored either as [0, 1] proportion or [0, 100] percentage into [0, 100]."""
    fv = _safe_float(val, float("nan"))
    if not np.isfinite(fv):
        return float("nan")
    return fv * 100.0 if fv <= 1.0 else fv


def _share_to_pct_series(s: pd.Series) -> pd.Series:
    num = pd.to_numeric(s, errors="coerce")
    valid = num.dropna()
    if valid.empty:
        return num
    return num * 100.0 if float(valid.max()) <= 1.0 else num


def _classify_goat_comp_category(comp_name: Any) -> str:
    """Map raw club competition names into cross-era comparable categories."""
    c = str(comp_name or "").strip().lower()
    if "champions league" in c and "afc" not in c and "concacaf" not in c:
        return "UEFA Champions League (Total)"
    if any(tok in c for tok in ("europa league", "uefa cup", "uefa-cup", "conference")):
        return "Europa / Conference League"
    if any(tok in c for tok in ("supercup", "super cup", "supercopa", "supercoppa", "trophée", "trophee", "superpuchar", "recopa", "club world cup")):
        return "Supercopas y Mundial de Clubes"
    if any(tok in c for tok in ("libertadores", "sudamericana", "afc champions", "concacaf", "leagues cup")):
        return "Otras Copas Continentales (Libertadores / AFC / CONCACAF)"
    if any(tok in c for tok in ("copa", "cup", "pokal", "coupe", "taça", "taca")):
        return "Copas Nacionales"
    return "Liga Doméstica (Todas)"


# ---------------------------------------------------------------------------
# View 2: Perfil de Jugador y Comparador 1v1 (Default: Cristiano Ronaldo)
# ---------------------------------------------------------------------------
def _render_v2_cr7_al_nassr_block(
    p1_name: str,
    theme: dict[str, str],
    cache_version: str,
    lang: str = "es",
) -> None:
    """Strictly lazy Saudi Pro League (Al-Nassr 2022/23–2026/27, Bzzoiro v2 real xG) block for CR7."""
    if "cristiano ronaldo" not in str(p1_name).strip().lower():
        return
    cr7_ksa = load_cr7_al_nassr_lazy(cache_version)
    if cr7_ksa.empty:
        return
    cr7_ssns = cr7_ksa[cr7_ksa["record_type"].astype(str) == "season_summary"].sort_values("season_start_year", ascending=False)
    if cr7_ssns.empty:
        return
    tot_pj = int(cr7_ssns["matches_played"].sum())
    tot_g = int(cr7_ssns["goals"].sum())
    tot_a = int(cr7_ssns["assists"].sum())
    tot_xg = float(cr7_ssns["xg"].dropna().sum())
    with st.expander(
        tx(
            f"🇸🇦 Temporadas Reales en Al-Nassr (2022/23–2026/27 · Saudi Pro League · Bzzoiro v2: {tot_pj} PJ · {tot_g}G + {tot_a}A)",
            f"🇸🇦 Real Al-Nassr Seasons (2022/23–2026/27 · Saudi Pro League · Bzzoiro v2: {tot_pj} MP · {tot_g}G + {tot_a}A)",
            lang,
        ),
        expanded=False,
    ):
        st.caption(
            tx(
                f"Fuente: Bzzoiro v2 (Saudi Pro League · escala separada del bloque óptico Top-5 EU). xG real disponible desde 2025/26 ({tot_xg:.2f} xG acumulados en 2025/26–2026/27; '—' en 2022/23–2024/25 sin fabricación).",
                f"Source: Bzzoiro v2 (Saudi Pro League · kept strictly separate from Top-5 EU optical scale). Real xG available from 2025/26 onward ({tot_xg:.2f} cumulative xG in 2025/26–2026/27; '—' in 2022/23–2024/25 with zero fabrication).",
                lang,
            )
        )
        ksa_tbl = pd.DataFrame(
            {
                tx("Temporada", "Season", lang): cr7_ssns["season_label"].astype(str),
                "Club": cr7_ssns["club"].astype(str),
                tx("Liga", "League", lang): [format_league_label(c, lang) for c in cr7_ssns["league_code"]],
                tx("PJ", "MP", lang): cr7_ssns["matches_played"].astype(int),
                "Min": cr7_ssns["minutes"].astype(int),
                tx("Goles", "Goals", lang): cr7_ssns["goals"].astype(int),
                tx("Asist.", "Assists", lang): cr7_ssns["assists"].astype(int),
                "xG": cr7_ssns["xg"],
                "G/90": cr7_ssns["goals_90"],
                "xG/90": cr7_ssns["xg_90"],
            }
        )
        render_centered_table(ksa_tbl, max_chars=30, download_filename="cr7_al_nassr_ksa_seasons.csv", download_key="dl_v2_cr7_ksa", theme=theme, lang=lang)
        render_table_legend(
            [
                ("Saudi Pro League · Bzzoiro v2", tx("Match logs verificados en liga doméstica saudí (no mezclados con el Z-Score óptico Top-5 europeo).", "Verified domestic Saudi Pro League match logs (kept separate from Top-5 EU optical Z-Scores).", lang)),
                ("xG / xG/90", tx("Goles esperados reales de Bzzoiro v2 desde 2025/26 ('—' en campañas previas sin tracking xG).", "Real Bzzoiro v2 expected goals from 2025/26 onward ('—' in prior seasons without xG tracking).", lang)),
            ],
            theme=theme,
            lang=lang,
        )


def render_view_player_360(
    analytics: dict[str, pd.DataFrame],
    theme: dict[str, str],
    cache_version: str = "v7.6.0",
    lang: str = "es",
) -> None:
    ps = analytics["player_seasons"].copy()
    pc = analytics["player_career"].copy()
    dna = analytics["player_shot_dna"].copy()

    ps["player_disp"] = ps["player"].replace(DISPLAY_NAME_MAP)
    pc["player_disp"] = pc["player"].replace(DISPLAY_NAME_MAP)
    pc["label"] = (
        pc["player_disp"].astype(str)
        + " ("
        + pc["primary_position"].astype(str)
        + " · "
        + pc["last_team_name"].astype(str)
        + ")"
    )
    pc_sorted = pc.sort_values(["career_avg_score", "total_minutes"], ascending=[False, False]).reset_index(drop=True)
    player_labels = pc_sorted["label"].tolist()
    label_to_pid = pc_sorted.set_index("label")["player_id"].to_dict()

    render_hero_banner(
        title=tr("v2.hero_title", lang),
        subtitle=tr("v2.hero_sub", lang),
        badges=[
            tx("21,581 Jugadores (2002–2026)", "21,581 Players (2002–2026)", lang),
            tx("Rivales Top 5 / 6–10 / 11–15 / 16–20", "Opponents Top 5 / 6–10 / 11–15 / 16–20", lang),
            tx("Torneos Separados + Clutch >=75'", "Separated Cups + Clutch >=75'", lang),
            tx("Socios de Cancha y Adaptabilidad", "Teammate Synergy & Adaptability", lang),
        ],
        theme=theme,
    )

    opt_hist = tr("v2.scope_hist", lang)
    opt_opt = tr("v2.scope_opt", lang)
    if st.session_state.get("player_scope_mode") not in (opt_hist, opt_opt):
        st.session_state["player_scope_mode"] = opt_hist
    scope_mode = st.radio(tr("v2.scope_label", lang), [opt_hist, opt_opt], horizontal=True, key="player_scope_mode")
    is_hist_scope = scope_mode == opt_hist

    if "scout_p1_label" not in st.session_state:
        st.session_state["scout_p1_label"] = _find_label(player_labels, "Cristiano Ronaldo", 0)
    if "scout_p2_label" not in st.session_state:
        st.session_state["scout_p2_label"] = _find_label(player_labels, "Lionel Messi", 1)
    if "player_view_mode" not in st.session_state:
        st.session_state["player_view_mode"] = "👤 Perfil Individual 360°"

    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button(tx("⚡ Duelo Histórico: Cristiano vs. Messi", "⚡ Iconic Duel: Cristiano vs. Messi", lang), key="btn_duel_1", width="stretch"):
            st.session_state["player_view_mode"] = "⚔️ Duelo 1 vs 1"
            st.session_state["scout_p1_label"] = _find_label(player_labels, "Cristiano Ronaldo", 0)
            st.session_state["scout_p2_label"] = _find_label(player_labels, "Lionel Messi", 1)
    with b2:
        if st.button(tx("🚀 Nueva Era: Mbappé vs. Haaland", "🚀 New Era: Mbappé vs. Haaland", lang), key="btn_duel_2", width="stretch"):
            st.session_state["player_view_mode"] = "⚔️ Duelo 1 vs 1"
            st.session_state["scout_p1_label"] = _find_label(player_labels, "Kylian Mbappé", 0)
            st.session_state["scout_p2_label"] = _find_label(player_labels, "Erling Haaland", 1)
    with b3:
        if st.button(tx("🏴󠁧󠁢󠁥󠁮󠁧󠁿 Premier Icons: Salah vs. Kane", "🏴󠁧󠁢󠁥󠁮󠁧󠁿 Premier Icons: Salah vs. Kane", lang), key="btn_duel_3", width="stretch"):
            st.session_state["player_view_mode"] = "⚔️ Duelo 1 vs 1"
            st.session_state["scout_p1_label"] = _find_label(player_labels, "Mohamed Salah", 0)
            st.session_state["scout_p2_label"] = _find_label(player_labels, "Harry Kane", 1)

    c_mode, c_p1, c_p2 = st.columns([1.0, 1.3, 1.3])
    with c_mode:
        mode = st.radio(tr("v2.mode_label", lang), ["👤 Perfil Individual 360°", "⚔️ Duelo 1 vs 1"], horizontal=True, key="player_view_mode")
    with c_p1:
        p1_label = st.selectbox(tr("v2.p1_label", lang), player_labels, key="scout_p1_label")
    with c_p2:
        p2_options = ["Ninguno (Modo Individual)"] + player_labels
        if st.session_state.get("scout_p2_label") not in p2_options:
            st.session_state["scout_p2_label"] = p2_options[1]
        p2_label = st.selectbox(tr("v2.p2_label", lang), p2_options, key="scout_p2_label")

    is_duel = (mode == "⚔️ Duelo 1 vs 1") and (p2_label != "Ninguno (Modo Individual)")
    pid1 = label_to_pid[p1_label]
    p1_c = pc_sorted[pc_sorted["player_id"] == pid1].iloc[0]
    p1_s = ps[ps["player_id"] == pid1].sort_values("season_start_year").copy()
    p1_name = str(p1_c["player_disp"])
    p1_pos = str(p1_c["primary_position"])
    band_col = "performance_band_v7" if "performance_band_v7" in p1_s.columns else "performance_band_v4"

    if is_hist_scope:
        pid2_u = int(label_to_pid[p2_label]) if is_duel else None
        p2_name_u = str(pc_sorted[pc_sorted["player_id"] == pid2_u].iloc[0]["player_disp"]) if is_duel else None
        render_player_universal_2002_2026_block(
            pid1=int(pid1),
            p1_name=p1_name,
            pid2=pid2_u,
            p2_name=p2_name_u,
            is_duel=is_duel,
            analytics=analytics,
            theme=theme,
            cache_version=cache_version,
            lang=lang,
        )
        _render_v2_roledrift_and_penalties(int(pid1), p1_name, theme, cache_version, lang=lang)
        _render_v2_cr7_al_nassr_block(p1_name, theme, cache_version, lang=lang)
        return

    radar_cols = ["radar_goles", "radar_asistencias", "radar_peligro_npxg", "radar_creatividad_xa", "radar_construccion", "radar_definicion"]
    radar_names = (
        ["Goals", "Assists", "npxG Threat", "xA Creativity", "Buildup", "Finishing"]
        if lang == "en"
        else ["Goles", "Asistencias", "Peligro npxG", "Creatividad xA", "Construcción", "Definición"]
    )

    if not is_duel:
        latest_s = p1_s.iloc[-1] if len(p1_s) > 0 else None
        age_str = f"{float(latest_s['age_at_season_peak']):.1f}" if latest_s is not None and pd.notna(latest_s.get("age_at_season_peak")) else "—"
        arch_str = (
            str(p1_s.loc[p1_s["cluster_label"] != "Muestra Insuficiente", "cluster_label"].mode().iloc[0])
            if (p1_s["cluster_label"] != "Muestra Insuficiente").any()
            else tx("Sin muestra calificada", "Insufficient minutes", lang)
        )
        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            render_kpi_card(tx("Posición / Perfil", "Position / Style", lang), p1_pos, arch_str, "primary", theme=theme)
        with k2:
            render_kpi_card(tx("Último Club / Edad", "Last Club / Age", lang), str(p1_c["last_team_name"]), f"{age_str} {tx('años', 'yrs', lang)} ({p1_c['last_league_code']})", "away", theme=theme)
        with k3:
            render_kpi_card(tx("Goles + Asistencias", "Goals + Assists", lang), f"{int(p1_c['total_goals'])}G + {int(p1_c['total_assists'])}A", f"npxG {float(p1_c['total_npxg']):.1f} · xA {float(p1_c['total_xa']):.1f}", "home", theme=theme)
        with k4:
            peak_z = float(p1_c["peak_position_zscore"]) if pd.notna(p1_c["peak_position_zscore"]) else 0.0
            render_kpi_card(tx("Pico Z-Score Posicional", "Peak Positional Z", lang), f"{peak_z:+.2f}", f"Peak: {int(p1_c['peak_season'])}/{int(p1_c['peak_season'])+1}", "model", theme=theme)
        with k5:
            render_kpi_card(tx("Temporadas Galáctico", "Galáctico Seasons", lang), str(int(p1_c["galactico_seasons_count"])), f"Estrella: {int(p1_c['estrella_seasons_count'])} · Prime: {int(p1_c['prime_seasons_count'])}", "danger", theme=theme)

        # Chart 1: Polar Radial Profile with Average/Elite Benchmark (P50 / P90) — 100% Full Width
        render_chart_header(
            conclusion_title=tx(
                f"{p1_name} frente a la referencia media (P50) y élite (P90) de su posición ({p1_pos})",
                f"{p1_name} vs. average (P50) and elite (P90) benchmark for {p1_pos}",
                lang,
            ),
            subtitle=tx("Perfil radial de percentiles (0–100) con líneas de referencia media y élite posicional.", "Radial percentile profile (0–100) with positional average and elite benchmarks.", lang),
            kicker=tx("PERFIL RADIAL + REFERENCIA MEDIA/ÉLITE", "RADIAL PROFILE + BENCHMARK P50/P90"),
            theme=theme,
        )
        pos_cohort = pc_sorted[pc_sorted["primary_position"] == p1_pos]
        p50_vals = [_safe_float(pos_cohort[c].quantile(0.50)) for c in radar_cols]
        p90_vals = [_safe_float(pos_cohort[c].quantile(0.90)) for c in radar_cols]
        p1_vals = [_safe_float(p1_c[c]) for c in radar_cols]

        fig_pizza = go.Figure()
        fig_pizza.add_trace(
            go.Barpolar(
                r=p1_vals,
                theta=radar_names,
                name=f"{p1_name}",
                marker={
                    "color": [theme["primary"], theme["away"], theme["model"], theme["home"], theme["accent"], theme["danger"]],
                    "line": {"color": theme["border"], "width": 1.2},
                },
                opacity=0.84,
                hovertemplate="%{theta}: <b>P%{r:.1f}</b><extra></extra>",
            )
        )
        fig_pizza.add_trace(
            go.Scatterpolar(
                r=p50_vals + [p50_vals[0]],
                theta=radar_names + [radar_names[0]],
                mode="lines",
                name=f"{tx('Media Posición', 'Pos. Median', lang)} P50",
                line={"color": theme["text_secondary"], "width": 2, "dash": "dash"},
            )
        )
        fig_pizza.add_trace(
            go.Scatterpolar(
                r=p90_vals + [p90_vals[0]],
                theta=radar_names + [radar_names[0]],
                mode="lines",
                name=f"{tx('Élite Posición', 'Pos. Elite', lang)} P90",
                line={"color": theme["model"], "width": 2, "dash": "dot"},
            )
        )
        apply_stadium_plotly_layout(fig_pizza, theme, height=410)
        st.plotly_chart(fig_pizza, width="stretch", theme=None, config=PLOTLY_CONFIG)
        render_chart_guide(
            why_chart=tx("Un gráfico radial con referencia P50/P90 evalúa 6 facetas ofensivas simultáneas frente a jugadores de la misma posición.", "A radial chart with P50/P90 reference lines compares 6 attacking traits against same-position peers.", lang),
            what_it_does=tx("Cada gajo indica el percentil (0–100) del futbolista; las líneas discontinuas marcan la media (P50) y el Top 10% (P90).", "Each wedge shows the player's percentile (0–100); dashed lines mark the positional median (P50) and Top 10% (P90).", lang),
            key_finding=tx(f"{p1_name} ({p1_pos}) promedia percentil {float(np.mean(p1_vals)):.1f}/100 en las 6 dimensiones frente a {len(pos_cohort):,} pares.", f"{p1_name} ({p1_pos}) averages {float(np.mean(p1_vals)):.1f}/100 across all 6 traits vs. {len(pos_cohort):,} peers.", lang),
            theme=theme,
            lang=lang,
            simple_md=tx(
                f"Cada porción muestra dónde se ubica **{p1_name}** de 0 a 100 frente a su posición (**{p1_pos}**). Superar la línea dorada **P90** significa rendir dentro del mejor 10% de Europa.",
                f"Each slice ranks **{p1_name}** from 0 to 100 within **{p1_pos}**. Crossing the gold **P90** ring indicates Top-10% performance in Europe.",
                lang,
            ),
            tech_md=tx(
                f"Percentiles calculados sobre Top-5 Europa 2014/15–2025/26 (`n={len(pos_cohort):,}` en `{p1_pos}`). Perfil táctico modal: **{arch_str}**.",
                f"Percentiles computed across Europe's Top-5 leagues 2014/15–2025/26 (`n={len(pos_cohort):,}` in `{p1_pos}`). Modal style: **{arch_str}**.",
                lang,
            ),
            latex_formula=r"\text{Percentil}_k(i) = 100 \cdot \frac{\text{rank}(x_{i,k})}{N_{\text{pos}}}",
        )

        # Chart 2 & Chart 3 side-by-side: Connected Trajectory + Shot Map 2D KDE (3D duplicate removed!)
        p_dna = dna[(dna["entity_type"] == "player") & (dna["entity_id"].astype(str) == str(pid1))]
        col_g2, col_kde = st.columns([1.25, 1.0])
        with col_g2:
            render_chart_header(
                conclusion_title=tx(f"Trayectoria por temporada de {p1_name}: peligro generado vs. impacto posicional", f"{p1_name} season trajectory: expected threat vs. positional impact", lang),
                subtitle=tx("Flechas cronológicas por temporada coloreadas por nivel posicional justo.", "Chronological arrows colored by position-fair performance tier.", lang),
                kicker=tx("EVOLUCIÓN TEMPORADA A TEMPORADA", "SEASON-BY-SEASON TRAJECTORY"),
                theme=theme,
            )
            p1_q = p1_s[p1_s["is_zscore_qualified"]].sort_values("season_start_year")
            fig_conn = go.Figure()
            if len(p1_q) > 0:
                fig_conn.add_trace(
                    go.Scatter(
                        x=p1_q["npxg_xa_90"],
                        y=p1_q["opta_adjusted_zscore"],
                        mode="lines+markers+text",
                        text=p1_q["season_label"],
                        textposition="top center",
                        textfont={"color": theme["text_primary"], "size": 10},
                        line={"color": theme["primary"], "width": 2.5},
                        marker={
                            "size": 11,
                            "color": [BAND_COLORS.get(str(b), theme["primary"]) for b in p1_q[band_col]],
                            "line": {"color": theme["border"], "width": 1.2},
                        },
                        customdata=np.stack(
                            [p1_q["team_name"].astype(str), p1_q["age_at_season_peak"].fillna(0.0).round(1), p1_q[band_col].astype(str)],
                            axis=-1,
                        ),
                        hovertemplate=(
                            "<b>%{text}</b> · %{customdata[0]} (Edad: %{customdata[1]})<br>"
                            "npxG+xA/90: %{x:.2f} · Z-Score: %{y:+.2f}<br>Nivel: %{customdata[2]}<extra></extra>"
                        ),
                        name=p1_name,
                    )
                )
                for i in range(len(p1_q) - 1):
                    r0, r1 = p1_q.iloc[i], p1_q.iloc[i + 1]
                    fig_conn.add_annotation(
                        x=float(r1["npxg_xa_90"]),
                        y=float(r1["opta_adjusted_zscore"]),
                        ax=float(r0["npxg_xa_90"]),
                        ay=float(r0["opta_adjusted_zscore"]),
                        xref="x",
                        yref="y",
                        axref="x",
                        ayref="y",
                        showarrow=True,
                        arrowhead=3,
                        arrowsize=1.0,
                        arrowwidth=1.4,
                        arrowcolor=theme["accent"],
                        opacity=0.65,
                    )
            fig_conn.update_xaxes(title_text="npxG + xA / 90 min")
            fig_conn.update_yaxes(title_text=tx("Impacto Posicional (Z-Score)", "Positional Impact (Z-Score)", lang))
            apply_stadium_plotly_layout(fig_conn, theme, height=390, show_legend=False)
            st.plotly_chart(fig_conn, width="stretch", theme=None, config=PLOTLY_CONFIG)
            render_chart_guide(
                why_chart=tx("Conectar las temporadas con flechas muestra cuándo un jugador sube a su pico y cuándo entra en declive.", "Connecting seasons with arrows highlights breakout peaks and gradual decline in one view.", lang),
                what_it_does=tx("Eje X = peligro esperado sin penaltis/90; eje Y = impacto posicional ajustado por liga; color = nivel posicional.", "X = expected non-penalty threat/90; Y = league-adjusted positional impact; color = positional tier.", lang),
                key_finding=tx(f"En {len(p1_q)} campañas calificadas, {p1_name} alcanzó un pico de Z={peak_z:+.2f} en {int(p1_c['peak_season'])}/{int(p1_c['peak_season'])+1}.", f"Across {len(p1_q)} qualified seasons, {p1_name} peaked at Z={peak_z:+.2f} in {int(p1_c['peak_season'])}/{int(p1_c['peak_season'])+1}.", lang),
                theme=theme,
                lang=lang,
            )

        with col_kde:
            if len(p_dna) > 0:
                srow = p_dna.iloc[0]
                XX, YY, ZZ = _build_shot_surface_grid(srow)
                render_chart_header(
                    conclusion_title=tx(f"Mapa de peligro de tiro ({int(srow['total_shots'])} tiros · {float(srow['avg_xg_per_shot']):.2f} xG/tiro)", f"Shot danger map ({int(srow['total_shots'])} shots · {float(srow['avg_xg_per_shot']):.2f} xG/shot)", lang),
                    subtitle=tx(
                        f"Área chica {float(srow['pct_six_yard_box'])*100:.1f}% · Área {float(srow['pct_penalty_area'])*100:.1f}% · Fuera {float(srow['pct_outside_box'])*100:.1f}% · Eficiencia: {float(srow['clinical_efficiency']):+.2f}",
                        f"6-yd box {float(srow['pct_six_yard_box'])*100:.1f}% · Box {float(srow['pct_penalty_area'])*100:.1f}% · Outside {float(srow['pct_outside_box'])*100:.1f}% · Clinical: {float(srow['clinical_efficiency']):+.2f}",
                        lang,
                    ),
                    kicker=tx("MAPA DE ZONAS DE TIRO (2D)", "2D SHOT DANGER MAP"),
                    theme=theme,
                )
                fig_kde = go.Figure(
                    data=[
                        go.Contour(
                            x=XX[0],
                            y=YY[:, 0],
                            z=ZZ,
                            colorscale="Viridis",
                            contours={"coloring": "heatmap"},
                            colorbar={"title": {"text": "xG"}},
                            hovertemplate="Profundidad X: %{x:.2f}<br>Ancho Y: %{y:.2f}<br>xG: %{z:.2f}<extra></extra>",
                        ),
                        go.Scatter(
                            x=[float(srow["avg_shot_x"])],
                            y=[float(srow["avg_shot_y"])],
                            mode="markers+text",
                            text=[tx("Centro", "Centroid", lang)],
                            textposition="top center",
                            marker={"size": 12, "color": theme["model"], "symbol": "star"},
                            name=tx("Centro de Tiro", "Shot Centroid", lang),
                        ),
                    ]
                )
                fig_kde.update_xaxes(title_text=tx("Profundidad X (1.0 = Arco)", "Depth X (1.0 = Goal Line)", lang), range=[0.65, 1.0])
                fig_kde.update_yaxes(title_text=tx("Ancho Y (0.5 = Centro)", "Width Y (0.5 = Center)", lang), range=[0.10, 0.90])
                kde_finding = tx(
                    f"{p1_name} remata {float(srow['pct_six_yard_box'] + srow['pct_penalty_area'])*100:.1f}% de las veces dentro del área ({int(srow['total_goals'])} goles vs. {float(srow['total_understat_xg']):.1f} xG).",
                    f"{p1_name} takes {float(srow['pct_six_yard_box'] + srow['pct_penalty_area'])*100:.1f}% of shots inside the box ({int(srow['total_goals'])} goals vs. {float(srow['total_understat_xg']):.1f} xG).",
                    lang,
                )
            else:
                render_chart_header(
                    conclusion_title=tx("Mapa de zonas de tiro (sin registro de remates)", "Shot danger map (no shot volume)", lang),
                    subtitle=tx("Aplica a jugadores con volumen suficiente de remates en Top-5 EU.", "Applies to players with sufficient Top-5 EU shot volume.", lang),
                    kicker=tx("MAPA DE ZONAS DE TIRO (2D)", "2D SHOT DANGER MAP"),
                    theme=theme,
                )
                fig_kde = go.Figure(data=[go.Scatter(x=[0.85], y=[0.50], mode="markers", marker={"size": 10, "color": theme["benchmark"]})])
                kde_finding = tx("Perfil predominantemente defensivo o sin volumen mínimo de tiros registrados.", "Defensive profile or insufficient recorded shot volume.", lang)
            apply_stadium_plotly_layout(fig_kde, theme, height=390, show_legend=False)
            st.plotly_chart(fig_kde, width="stretch", theme=None, config=PLOTLY_CONFIG)
            render_chart_guide(
                why_chart=tx("El mapa de calor 2D resume cientos de tiros en una lectura clara sin redundar con gráficos 3D que repiten los mismos ejes.", "A 2D heatmap summarizes hundreds of shots cleanly without duplicating an identical 3D surface.", lang),
                what_it_does=tx("Muestra desde qué zona del campo rival remata más y con mayor peligro esperado (xG); la estrella marca el centro promedio de disparo.", "Displays where the player shoots most dangerously in attack; the star marks their average shot location.", lang),
                key_finding=kde_finding,
                theme=theme,
                lang=lang,
            )

        # Season-by-season table (includes defensive metrics when GK/DF)
        tbl_dict: dict[str, Any] = {
            tx("Temporada", "Season", lang): p1_s["season_label"].astype(str),
            tx("Edad", "Age", lang): p1_s["age_at_season_peak"],
            "Club": p1_s["team_name"].astype(str),
            tx("Liga", "League", lang): p1_s["league_code"].astype(str),
            "Min": p1_s["minutes"].astype(int),
            tx("Goles", "Goals", lang): p1_s["goals"].astype(int),
            tx("Asist.", "Assists", lang): p1_s["assists"].astype(int),
            "npxG": p1_s["npxg"],
            "xA": p1_s["xa"],
        }
        if p1_pos in ("GK", "DF") and "team_ga_90" in p1_s.columns:
            tbl_dict[tx("GA Equipo/90", "Team GA/90", lang)] = p1_s["team_ga_90"]
            tbl_dict[tx("Valla Inv. (%)", "Clean Sh. (%)", lang)] = p1_s["clean_sheet_rate"] * 100.0
        tbl_dict["Z-Score"] = p1_s["opta_adjusted_zscore"]
        tbl_dict[tx("Nivel Posicional", "Positional Tier", lang)] = p1_s[band_col].astype(str)
        tbl_dict[tx("Perfil Táctico", "Tactical Style", lang)] = p1_s["cluster_label"].astype(str)

        render_centered_table(pd.DataFrame(tbl_dict), download_filename=f"perfil_{pid1}.csv", download_key="dl_player_profile", theme=theme, lang=lang)
        render_table_legend(
            [
                ("npxG / xA", tx("Goles esperados sin penaltis y asistencias esperadas.", "Non-penalty expected goals and expected assists.", lang)),
                ("Z-Score", tx("Rendimiento comparado con su misma posición y ajustado por dificultad de liga.", "Performance compared within the same position and league difficulty.", lang)),
                (tx("Nivel Posicional", "Positional Tier", lang), tx("Galáctico, Estrella, Titular Top, Nivel Medio o Nivel Bajo dentro de su posición.", "Galáctico through Nivel Bajo calculated strictly within the same position.", lang)),
            ],
            theme=theme,
            lang=lang,
        )
    else:
        pid2 = label_to_pid[p2_label]
        p2_c = pc_sorted[pc_sorted["player_id"] == pid2].iloc[0]
        p2_s = ps[ps["player_id"] == pid2].sort_values("season_start_year").copy()
        p2_name = str(p2_c["player_disp"])

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(p1_name, f"{int(p1_c['total_goals'])}G · {int(p1_c['total_assists'])}A", f"Score: {float(p1_c['career_avg_score']):.2f} · Galáctico: {int(p1_c['galactico_seasons_count'])}", "home", theme=theme)
        with k2:
            render_kpi_card(p2_name, f"{int(p2_c['total_goals'])}G · {int(p2_c['total_assists'])}A", f"Score: {float(p2_c['career_avg_score']):.2f} · Galáctico: {int(p2_c['galactico_seasons_count'])}", "away", theme=theme)
        with k3:
            render_kpi_card(tx("Diferencia de Goles", "Goal Difference", lang), f"{int(p1_c['total_goals']) - int(p2_c['total_goals']):+d}", f"{p1_name} vs. {p2_name}", "model", theme=theme)
        with k4:
            render_kpi_card(tx("Diferencia Score 360", "360 Score Gap", lang), f"{float(p1_c['career_avg_score']) - float(p2_c['career_avg_score']):+.2f}", tx("Ventaja global acumulada", "Cumulative edge", lang), "primary", theme=theme)

        c_rad, c_lol = st.columns(2)
        with c_rad:
            render_chart_header(
                conclusion_title=tx(f"Radar comparativo: {p1_name} vs. {p2_name}", f"Comparative radar: {p1_name} vs. {p2_name}", lang),
                subtitle=tx("Percentiles de carrera (0–100) en 6 dimensiones ofensivas y de construcción.", "Career percentiles (0–100) across 6 attacking and buildup dimensions.", lang),
                kicker="RADAR 1 VS 1",
                theme=theme,
            )
            v1 = [float(p1_c[c]) for c in radar_cols]
            v2 = [float(p2_c[c]) for c in radar_cols]
            fig_r = go.Figure()
            fig_r.add_trace(go.Scatterpolar(r=v1 + [v1[0]], theta=radar_names + [radar_names[0]], fill="toself", name=p1_name, line={"color": theme["home"], "width": 2.4}))
            fig_r.add_trace(go.Scatterpolar(r=v2 + [v2[0]], theta=radar_names + [radar_names[0]], fill="toself", name=p2_name, line={"color": theme["away"], "width": 2.4}))
            apply_stadium_plotly_layout(fig_r, theme, height=390)
            st.plotly_chart(fig_r, width="stretch", theme=None, config=PLOTLY_CONFIG)
            render_chart_guide(
                why_chart=tx("El radar superpuesto compara de un vistazo las fortalezas de dos futbolistas en una misma escala 0–100.", "An overlaid radar compares two players' strengths on a shared 0–100 scale.", lang),
                what_it_does=tx("Verde representa al jugador principal y azul al rival elegido en 6 facetas ofensivas.", "Green shows the primary player and blue the selected rival across 6 facets.", lang),
                key_finding=tx(f"{p1_name} promedia {float(p1_c['career_avg_score']):.2f} frente a {float(p2_c['career_avg_score']):.2f} de {p2_name}.", f"{p1_name} averages {float(p1_c['career_avg_score']):.2f} vs. {float(p2_c['career_avg_score']):.2f} for {p2_name}.", lang),
                theme=theme,
                lang=lang,
            )

        with c_lol:
            render_chart_header(
                conclusion_title=tx(f"Ventajas netas: dónde supera {p1_name} (+) vs. {p2_name} (-)", f"Net edge: where {p1_name} (+) leads vs. {p2_name} (-)", lang),
                subtitle=tx("Diferencia exacta en puntos de percentil por cada dimensión.", "Exact percentile-point gap by dimension.", lang),
                kicker=tx("BRECHA POR DIMENSIÓN 1V1", "1V1 DIMENSION GAP"),
                theme=theme,
            )
            deltas = [round(a - b, 1) for a, b in zip(v1, v2)]
            fig_lol = go.Figure()
            for lbl, dval in zip(radar_names, deltas):
                clr = theme["home"] if dval >= 0 else theme["away"]
                fig_lol.add_trace(go.Scatter(x=[0, dval], y=[lbl, lbl], mode="lines", line={"color": clr, "width": 4}, showlegend=False, hoverinfo="skip"))
            fig_lol.add_trace(
                go.Scatter(
                    x=deltas,
                    y=radar_names,
                    mode="markers+text",
                    text=[f"{d:+.1f}" for d in deltas],
                    textposition="middle right",
                    textfont={"color": theme["text_primary"], "size": 11},
                    marker={"size": 13, "color": [theme["home"] if d >= 0 else theme["away"] for d in deltas]},
                    showlegend=False,
                    hovertemplate="%{y}: <b>%{x:+.1f} pts</b><extra></extra>",
                )
            )
            fig_lol.add_vline(x=0, line_width=1.5, line_dash="dash", line_color=theme["border"])
            fig_lol.update_xaxes(title_text=f"← {p2_name} | {p1_name} →")
            apply_stadium_plotly_layout(fig_lol, theme, height=390, show_legend=False)
            st.plotly_chart(fig_lol, width="stretch", theme=None, config=PLOTLY_CONFIG)
            render_chart_guide(
                why_chart=tx("Las líneas divergentes eliminan la confusión de áreas solapadas en radares mostrando la brecha exacta.", "Diverging lines remove visual overlap and highlight the exact dimension-by-dimension gap.", lang),
                what_it_does=tx("Hacia la derecha (verde) domina el jugador 1; hacia la izquierda (azul) domina el jugador 2.", "Right (green) favors Player 1; left (blue) favors Player 2.", lang),
                key_finding=tx(f"Mayor diferencia en {radar_names[int(np.argmax(np.abs(deltas)))]} ({deltas[int(np.argmax(np.abs(deltas)))]:+.1f} pts).", f"Largest gap in {radar_names[int(np.argmax(np.abs(deltas)))]} ({deltas[int(np.argmax(np.abs(deltas)))]:+.1f} pts).", lang),
                theme=theme,
                lang=lang,
            )

        render_chart_header(
            conclusion_title=tx(f"Evolución temporada a temporada: {p1_name} vs. {p2_name}", f"Season-by-season trajectory: {p1_name} vs. {p2_name}", lang),
            subtitle=tx("Impacto posicional ajustado por liga en campañas con volumen suficiente.", "League-adjusted positional impact across qualified campaigns.", lang),
            kicker=tx("COMPARACIÓN HISTÓRICA", "HISTORICAL COMPARISON"),
            theme=theme,
        )
        fig_duel = go.Figure()
        for pname, dfp, clr in [(p1_name, p1_s, theme["home"]), (p2_name, p2_s, theme["away"])]:
            qsub = dfp[dfp["is_zscore_qualified"]].sort_values("season_start_year")
            fig_duel.add_trace(go.Scatter(x=qsub["season_label"], y=qsub["opta_adjusted_zscore"], mode="lines+markers", name=pname, line={"color": clr, "width": 2.6}, marker={"size": 9}))
        fig_duel.update_xaxes(title_text=tx("Temporada", "Season", lang))
        fig_duel.update_yaxes(title_text=tx("Impacto Posicional (Z-Score)", "Positional Impact (Z-Score)", lang))
        apply_stadium_plotly_layout(fig_duel, theme, height=350)
        st.plotly_chart(fig_duel, width="stretch", theme=None, config=PLOTLY_CONFIG)
        render_chart_guide(
            why_chart=tx("Comparar ambas curvas en la misma línea de tiempo distingue dominio prolongado de picos aislados.", "Comparing both series on the same timeline separates sustained dominance from single-season peaks.", lang),
            what_it_does=tx("Grafica el impacto posicional ajustado por liga en todas las campañas calificadas (>= 900 min).", "Plots league-adjusted positional Z-Score across all qualified seasons (>= 900 min).", lang),
            key_finding=tx(f"Permite contrastar la constancia año a año entre {p1_name} y {p2_name}.", f"Shows year-over-year consistency between {p1_name} and {p2_name}.", lang),
            theme=theme,
            lang=lang,
        )

    _render_v2_roledrift_and_penalties(int(pid1), p1_name, theme, cache_version, lang=lang)
    _render_v2_cr7_al_nassr_block(p1_name, theme, cache_version, lang=lang)


# ---------------------------------------------------------------------------
# View 3: Perfil de Club, Dinastías y Dependencia de Estrella (5/10/15/Hist)
# ---------------------------------------------------------------------------
def render_view_club_360(
    analytics: dict[str, pd.DataFrame],
    theme: dict[str, str],
    cache_version: str = "v7.6.0",
    lang: str = "es",
) -> None:
    cs = analytics["club_seasons"].copy()
    cc = analytics["club_career"].copy()
    dep_all = analytics.get("club_star_dep", pd.DataFrame()).copy()

    cc["label"] = cc["team_name"].astype(str) + " (" + cc["primary_league"].astype(str) + ")"
    cc_sorted = cc.sort_values(["peak_elo", "all_time_ppg"], ascending=[False, False]).reset_index(drop=True)
    club_labels = cc_sorted["label"].tolist()
    lbl_to_tid = cc_sorted.set_index("label")["team_id"].to_dict()

    render_hero_banner(
        title=tr("v3.hero_title", lang),
        subtitle=tr("v3.hero_sub", lang),
        badges=[
            tx("1,323 Clubes · 40 Ligas Históricas (incl. KSA y PER 25/26)", "1,323 Clubs · 40 Historical Leagues (incl. KSA & PER 25/26)", lang),
            tx("Cuota Top-1 G+A (Gini) + XI Churn", "Top-1 G+A Share (Gini) + XI Churn", lang),
            tx("Balance Disciplinario + Torneos de Selecciones", "Disciplinary Balance + National-Team Tournaments", lang),
        ],
        theme=theme,
    )

    tab_club_360, tab_leagues_39, tab_disc, tab_intl = st.tabs(
        [
            tr("v74.v3_tab_club", lang),
            tr("v74.v3_tab_leagues39", lang),
            tr("v74.v3_tab_disc", lang),
            tr("v74.v3_tab_intl", lang),
        ]
    )

    with tab_club_360:
        if "club_a_label" not in st.session_state:
            st.session_state["club_a_label"] = _find_label(club_labels, "Real Madrid", 0)
        if "club_b_label" not in st.session_state:
            st.session_state["club_b_label"] = _find_label(club_labels, "Barcelona", 1)
        if "club_view_mode" not in st.session_state:
            st.session_state["club_view_mode"] = "🏟️ Radiografía de Club"
        if "club_metric_sel" not in st.session_state:
            st.session_state["club_metric_sel"] = "Rating Elo (Pico de Temporada)"

        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("🇪🇸 Real Madrid vs. Barcelona", key="btn_club_1", width="stretch"):
                st.session_state["club_view_mode"] = "⚔️ Clásico 1 vs 1"
                st.session_state["club_a_label"] = _find_label(club_labels, "Real Madrid", 0)
                st.session_state["club_b_label"] = _find_label(club_labels, "Barcelona", 1)
        with b2:
            if st.button("🏴󠁧󠁢󠁥󠁮󠁧󠁿 Man City vs. Liverpool", key="btn_club_2", width="stretch"):
                st.session_state["club_view_mode"] = "⚔️ Clásico 1 vs 1"
                st.session_state["club_a_label"] = _find_label(club_labels, "Manchester City", 0)
                st.session_state["club_b_label"] = _find_label(club_labels, "Liverpool", 1)
        with b3:
            if st.button("🇦🇷 Boca Juniors vs. River Plate", key="btn_club_3", width="stretch"):
                st.session_state["club_view_mode"] = "⚔️ Clásico 1 vs 1"
                st.session_state["club_a_label"] = _find_label(club_labels, "Boca Juniors", 0)
                st.session_state["club_b_label"] = _find_label(club_labels, "River Plate", 1)

        c1, c2, c3, c4, c5 = st.columns([1.0, 1.15, 1.15, 1.0, 0.9])
        with c1:
            cmode = st.radio(tx("Modo Club", "Club Mode", lang), ["🏟️ Radiografía de Club", "⚔️ Clásico 1 vs 1"], horizontal=True, key="club_view_mode")
        with c2:
            ca_lbl = st.selectbox(tx("Club Principal", "Primary Club", lang), club_labels, key="club_a_label")
        with c3:
            cb_lbl = st.selectbox(tx("Club Rival (1v1)", "Rival Club (1v1)", lang), club_labels, key="club_b_label")
        with c4:
            metric_sel = st.selectbox(tx("Métrica Histórica", "Historical Metric", lang), ["Rating Elo (Pico de Temporada)", "Puntos por Partido (PPG)"], key="club_metric_sel")
        with c5:
            win_sel = st.selectbox(tx("Ventana Temporal", "Time Window", lang), ["Histórico", "15 años", "10 años", "5 años"], key="club_window_sel")

        win_cutoffs = {"5 años": 2021, "10 años": 2016, "15 años": 2011, "Histórico": 1990}
        min_yr = win_cutoffs[win_sel]

        tid_a = lbl_to_tid[ca_lbl]
        ca_c = cc_sorted[cc_sorted["team_id"] == tid_a].iloc[0]
        ca_s_full = cs[cs["team_id"] == tid_a].sort_values("season_start_year")
        ca_s = ca_s_full[ca_s_full["season_start_year"] >= min_yr].copy()
        if ca_s.empty:
            ca_s = ca_s_full.copy()
        ca_tac = ca_s_full[ca_s_full["cluster_id"].notna()]
        style_a = str(ca_tac["cluster_label"].iloc[-1]) if len(ca_tac) > 0 else tx("Histórico (sin xG)", "Historical (no xG)", lang)

        dep_club = dep_all[dep_all["team_id"] == tid_a].sort_values("season_start_year").copy() if not dep_all.empty else pd.DataFrame()
        if not dep_club.empty:
            dep_club["top1_ga_share_pct"] = _share_to_pct_series(dep_club["top1_ga_share"])
        dep_win = dep_club[dep_club["season_start_year"] >= min_yr].copy() if not dep_club.empty else pd.DataFrame()
        if dep_win.empty and not dep_club.empty:
            dep_win = dep_club.copy()
        latest_dep = dep_win.iloc[-1] if not dep_win.empty else None

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(f"Elo Pico · {ca_c['team_name']}", f"{float(ca_s['elo_season_peak'].max()):.0f}", f"{win_sel} · {len(ca_s)} {tx('temp.', 'seasons', lang)}", "home", theme=theme)
        with k2:
            render_kpi_card(tx("Estilo Táctico Reciente", "Latest Tactical Style", lang), style_a, f"Prime: {int(ca_s['is_prime_dynasty'].sum())} {tx('campañas', 'seasons', lang)}", "primary", theme=theme)
        with k3:
            render_kpi_card(tx("PPG Promedio Ventana", "Window Avg PPG", lang), f"{float(ca_s['ppg'].mean()):.2f}", f"{tx('Títulos/1°', 'Titles/1st', lang)}: {int(ca_c['titles_or_first_place_count'])}", "model", theme=theme)
        with k4:
            dep_val = f"{_share_to_pct_scalar(latest_dep['top1_ga_share']):.1f}%" if latest_dep is not None else "—"
            dep_lbl = str(latest_dep["dependency_label"]) if latest_dep is not None else tx("Sin cobertura plantel", "No squad coverage", lang)
            render_kpi_card(tx("Cuota Estrella Top-1 (G+A)", "Top-1 Star Share (G+A)", lang), dep_val, dep_lbl, "away", theme=theme)

        # Chart 1: Elo / PPG Timeline with Prime Dynasty Stars (100% Full Width)
        ycol = "elo_season_peak" if "Elo" in metric_sel else "ppg"
        is_classic = cmode == "⚔️ Clásico 1 vs 1"
        title_str = (
            f"{tx('Clásico Histórico', 'Historical Classic', lang)} ({win_sel}): {ca_c['team_name']} vs. {cc_sorted[cc_sorted['team_id']==lbl_to_tid[cb_lbl]].iloc[0]['team_name']}"
            if is_classic
            else f"{tx('Evolución de', 'Trajectory of', lang)} {ca_c['team_name']} ({win_sel}) {tx('con temporadas Prime', 'with Prime Dynasty seasons', lang)}"
        )
        render_chart_header(
            conclusion_title=title_str,
            subtitle=tx("Las estrellas doradas destacan temporadas de dominio histórico (Prime Dynasty).", "Gold stars highlight Prime Dynasty seasons.", lang),
            kicker=tx("DINASTÍAS DE CLUBES", "CLUB DYNASTIES"),
            theme=theme,
        )
        fig_c = go.Figure()
        fig_c.add_trace(go.Scatter(x=ca_s["season_label"], y=ca_s[ycol], mode="lines+markers", name=str(ca_c["team_name"]), line={"color": theme["home"], "width": 2.6}, marker={"size": 7}))
        prime_a = ca_s[ca_s["is_prime_dynasty"]]
        if len(prime_a) > 0:
            fig_c.add_trace(go.Scatter(x=prime_a["season_label"], y=prime_a[ycol], mode="markers", name=f"Prime {ca_c['team_name']}", marker={"size": 12, "symbol": "star", "color": theme["model"]}))
        if is_classic:
            tid_b = lbl_to_tid[cb_lbl]
            cb_c = cc_sorted[cc_sorted["team_id"] == tid_b].iloc[0]
            cb_s = cs[(cs["team_id"] == tid_b) & (cs["season_start_year"] >= min_yr)].sort_values("season_start_year")
            fig_c.add_trace(go.Scatter(x=cb_s["season_label"], y=cb_s[ycol], mode="lines+markers", name=str(cb_c["team_name"]), line={"color": theme["away"], "width": 2.6}, marker={"size": 7}))
        fig_c.update_xaxes(title_text=tx("Temporada", "Season", lang))
        fig_c.update_yaxes(title_text=metric_sel)
        apply_stadium_plotly_layout(fig_c, theme, height=390)
        st.plotly_chart(fig_c, width="stretch", theme=None, config=PLOTLY_CONFIG)
        render_chart_guide(
            why_chart=tx("Ver la trayectoria filtrada por ventana (5, 10, 15 años o histórico) distingue ciclos recientes de legado histórico.", "Viewing the curve across 5-, 10-, 15-year or all-time windows separates recent eras from historical legacy.", lang),
            what_it_does=tx("Grafica Elo pico o PPG por campaña; las estrellas doradas señalan temporadas campeonas o en el percentil superior de su historia.", "Plots peak Elo or PPG by season; gold stars flag title or top-percentile campaigns.", lang),
            key_finding=tx(f"{ca_c['team_name']} suma {_safe_int(ca_s['is_prime_dynasty'].sum())} campañas Prime en la ventana {win_sel} con media de {_safe_float(ca_s['ppg'].mean()):.2f} PPG.", f"{ca_c['team_name']} posts {_safe_int(ca_s['is_prime_dynasty'].sum())} Prime seasons in the {win_sel} window averaging {_safe_float(ca_s['ppg'].mean()):.2f} PPG.", lang),
            theme=theme,
            lang=lang,
            simple_md=tx(
                "Cambia la **Ventana Temporal** (`5 / 10 / 15 años / Histórico`) para ver si el club vive una etapa ganadora hoy o depende de su pasado. Abajo verás si sus goles dependen de una sola estrella o de todo el equipo.",
                "Switch the **Time Window** (`5 / 10 / 15 yrs / All-Time`) to separate current form from historical legacy. Below, see whether goals rely on a single superstar or collective play.",
                lang,
            ),
            tech_md=tx(
                "Una campaña es Prime cuando finaliza 1° o supera simultáneamente el percentil 70 propio y el percentil 80 de liga. El bloque inferior calcula `Gini` y `HHI` sobre la distribución de `G+A` del plantel.",
                "A season is Prime when finishing 1st or beating both club P70 and league P80. The panel below computes `Gini` and `HHI` across squad `G+A` shares.",
                lang,
            ),
        )

        # Chart 2: Star Dependency vs. Collective Team (100% Full Width — explicit Cuota Top-1 G+A %)
        render_chart_header(
            conclusion_title=tx(f"Cuota Top-1 G+A (%) vs. Juego Colectivo en {ca_c['team_name']} ({win_sel})", f"Top-1 G+A Share (%) vs. Collective Team Play — {ca_c['team_name']} ({win_sel})", lang),
            subtitle=tx("Barras = Cuota Top-1 G+A (%) real (Goles + Asistencias del líder sobre el plantel; distinta de solo goles) · Línea = Índice Gini.", "Bars = actual Top-1 G+A Share (%) (leader Goals + Assists share of squad; distinct from goals-only) · Line = Gini index.", lang),
            kicker=tx("CUOTA TOP-1 G+A (%) VS. EQUIPO COLECTIVO", "TOP-1 G+A SHARE (%) VS. COLLECTIVE TEAM"),
            theme=theme,
        )
        fig_dep = go.Figure()
        if not dep_win.empty:
            share_pct_s = dep_win["top1_ga_share_pct"]
            gini_pct_s = _share_to_pct_series(dep_win["gini_ga"])
            fig_dep.add_trace(
                go.Bar(
                    x=dep_win["season_label"].astype(str),
                    y=share_pct_s,
                    name=tx("Cuota Top-1 G+A (%)", "Top-1 G+A Share (%)", lang),
                    marker={"color": [theme["danger"] if _safe_float(v) >= 28.0 else (theme["model"] if _safe_float(v) >= 22.0 else theme["home"]) for v in share_pct_s]},
                    text=dep_win["top1_player"].astype(str).str.split().str[-1] + " (" + share_pct_s.round(1).astype(str) + "%)",
                    textposition="outside",
                    cliponaxis=False,
                    customdata=np.stack([dep_win["top1_player"].astype(str), dep_win["dependency_label"].astype(str), gini_pct_s.round(1)], axis=-1),
                    hovertemplate="<b>%{x}</b> · %{customdata[0]}<br>Cuota Top-1 G+A: %{y:.1f}% · Gini: %{customdata[2]}%<br>%{customdata[1]}<extra></extra>",
                )
            )
            fig_dep.add_trace(
                go.Scatter(
                    x=dep_win["season_label"].astype(str),
                    y=gini_pct_s,
                    mode="lines+markers",
                    name=tx("Concentración Gini (%)", "Gini Concentration (%)", lang),
                    line={"color": theme["away"], "width": 2.4},
                    marker={"size": 7},
                )
            )
            max_dep = dep_win.sort_values("top1_ga_share_pct", ascending=False).iloc[0]
            min_dep = dep_win.sort_values("top1_ga_share_pct", ascending=True).iloc[0]
            dep_find = tx(
                f"Mayor dependencia: {max_dep['season_label']} ({max_dep['top1_player']}, {_safe_float(max_dep['top1_ga_share_pct']):.1f}% G+A, {max_dep['dependency_label']}). Versión más colectiva: {min_dep['season_label']} ({_safe_float(min_dep['top1_ga_share_pct']):.1f}%).",
                f"Highest dependency: {max_dep['season_label']} ({max_dep['top1_player']}, {_safe_float(max_dep['top1_ga_share_pct']):.1f}% G+A). Most collective: {min_dep['season_label']} ({_safe_float(min_dep['top1_ga_share_pct']):.1f}%).",
                lang,
            )
            y_dep_hi = min(100.0, max(82.0, float(max(share_pct_s.max(), gini_pct_s.max())) * 1.15))
        else:
            fig_dep.add_trace(go.Bar(x=[str(ca_c["team_name"])], y=[0.0], marker={"color": theme["benchmark"]}, name=tx("Sin datos de plantel", "No squad data", lang)))
            dep_find = tx("Este club no cuenta con desglose completo de plantilla en el bloque 2012–2026.", "Full squad breakdown not available for this club in 2012–2026.", lang)
            y_dep_hi = 100.0
        fig_dep.update_xaxes(title_text=tx("Temporada", "Season", lang))
        fig_dep.update_yaxes(title_text=tx("Cuota Top-1 G+A (%) y Gini (%)", "Top-1 G+A Share (%) & Gini (%)", lang), range=[0, y_dep_hi])
        apply_stadium_plotly_layout(fig_dep, theme, height=400)
        st.plotly_chart(fig_dep, width="stretch", theme=None, config=PLOTLY_CONFIG)
        render_chart_guide(
            why_chart=tx("Medir cuánto produce la estrella #1 frente al índice Gini muestra si un club gana por una súper figura o por un ataque coral.", "Pairing the #1 star share with the Gini index shows whether a club wins via one superstar or balanced collective output.", lang),
            what_it_does=tx("Barras rojas (>=28%) señalan alta dependencia de estrella; doradas (22–28%) bicefalia/tridente; verdes (<22%) bloque colectivo equilibrado.", "Red bars (>=28%) flag high star reliance; gold (22–28%) twin/trio core; green (<22%) balanced collective scoring.", lang),
            key_finding=dep_find,
            theme=theme,
            lang=lang,
            simple_md=tx(
                "Por ejemplo, el **Barcelona 2011/12** (`37.8%` Messi) concentró altísima cuota ofensiva en su figura, mientras el **Real Madrid 2016/17** (`16.6%` CR7) repartió goles y asistencias entre todo el plantel.",
                "For instance, **Barcelona 2011/12** (`37.8%` Messi) concentrated output in one icon, whereas **Real Madrid 2016/17** (`16.6%` CR7) distributed goals and assists across the squad.",
                lang,
            ),
            tech_md=tx(
                "Combina `top1_ga_share` (almacenado en escala 0–100%), `top2_ga_share`, coeficiente de `Gini` y concentración `HHI` sobre todos los futbolistas con minutos en el plantel (`3,364` club-temporadas `2012–2026`).",
                "Combines `top1_ga_share` (0–100% scale), `top2_ga_share`, `Gini` coefficient and `HHI` across all squad contributors (`3,364` club-seasons `2012–2026`).",
                lang,
            ),
        )

        # Combined Club + Star Dependency Table
        ca_show = ca_s.sort_values("season_start_year", ascending=False).head(15).copy()
        if not dep_club.empty:
            ca_show = ca_show.merge(
                dep_club[["season_start_year", "top1_player", "top1_ga_share_pct", "gini_ga", "dependency_label"]],
                on="season_start_year",
                how="left",
            )
        else:
            ca_show["top1_player"] = "—"
            ca_show["top1_ga_share_pct"] = np.nan
            ca_show["gini_ga"] = np.nan
            ca_show["dependency_label"] = "—"

        tbl_c = pd.DataFrame(
            {
                tx("Temporada", "Season", lang): ca_show["season_label"].astype(str),
                "Pos": ca_show["rank"].astype(int),
                "PPG": ca_show["ppg"],
                "GF–GA": ca_show["gf"].astype(int).astype(str) + "–" + ca_show["ga"].astype(int).astype(str),
                "xG–xGA": [f"{a:.1f}–{b:.1f}" if pd.notna(a) and pd.notna(b) else "—" for a, b in zip(ca_show["xg_for"], ca_show["xg_against"])],
                "Elo Pico": ca_show["elo_season_peak"],
                tx("Estilo", "Style", lang): ca_show["cluster_label"].astype(str),
                tx("Estrella Top-1", "Top-1 Star", lang): ca_show["top1_player"].astype(object).fillna("—").astype(str),
                tx("Cuota Top-1 (%)", "Top-1 Share (%)", lang): ca_show["top1_ga_share_pct"],
                "Gini": ca_show["gini_ga"],
                tx("Tipo de Equipo", "Team Structure", lang): ca_show["dependency_label"].astype(object).fillna("—").astype(str),
            }
        )
        render_centered_table(tbl_c, max_chars=36, download_filename=f"club_{tid_a}_v7.csv", download_key="dl_club_360", theme=theme, lang=lang)
        render_table_legend(
            [
                (tx("Cuota Top-1 (%)", "Top-1 Share (%)", lang), tx("Porcentaje real (0–100%) de los Goles+Asistencias del club producidos por su jugador #1.", "Actual percentage (0–100%) of club G+A produced by its #1 scorer/creator.", lang)),
                ("Gini", tx("Índice de concentración 0–1 (más alto = ataque concentrado en menos jugadores).", "0–1 concentration index (higher = attack concentrated in fewer players).", lang)),
                ("xG–xGA", tx("Goles esperados a favor y en contra (en blanco antes de 2014).", "Expected goals for and against (blank prior to 2014).", lang)),
            ],
            theme=theme,
            lang=lang,
        )

        # Lazy Block: XI Churn & Mid-Season Coach Changes (Transfermarkt 2005–2025)
        churn_all = load_regime_churn_lazy(cache_version)
        ch_club = match_club_regime_churn(churn_all, str(ca_c["team_name"]))
        if not ch_club.empty:
            st.markdown("---")
            ch_win = ch_club[ch_club["season_start_year"] >= min_yr].copy()
            if ch_win.empty:
                ch_win = ch_club.copy()
            ch_win["season_lbl"] = ch_win["season_start_year"].astype(int).astype(str) + "/" + (ch_win["season_start_year"].astype(int) + 1).astype(str).str[-2:]
            ch_win["churn_pct"] = ch_win["xi_churn"] * 100.0
            latest_ch = ch_win.iloc[-1]
            latest_churn_val = _safe_float(latest_ch.get("xi_churn"), 0.0)
            if latest_churn_val >= 0.455:
                render_callout_box(
                    tx(
                        f"Alerta de Renovación Alta (XI Churn = {latest_churn_val*100:.1f}% >= P75 45.5%)",
                        f"High Squad Turnover Alert (XI Churn = {latest_churn_val*100:.1f}% >= P75 45.5%)",
                        lang,
                    ),
                    tx(
                        "Históricamente (2005–2025), superar P75 de renovación se asocia a +22.6% mayor volatilidad de resultados en los primeros 10 partidos (p = 1.14e-06), sin sesgo direccional fijo.",
                        "Historically (2005–2025), exceeding P75 turnover correlates with +22.6% higher outcome volatility over the first 10 matches (p = 1.14e-06), with no fixed directional bias.",
                        lang,
                    ),
                    tone="accent",
                    theme=theme,
                )

            render_chart_header(
                conclusion_title=tx(
                    f"Renovación de Plantilla (XI Churn) y Cambios de DT — {ca_c['team_name']}",
                    f"Squad Turnover (XI Churn) & Coach Changes — {ca_c['team_name']}",
                    lang,
                ),
                subtitle=tx(
                    "Porcentaje de minutos no retenidos respecto a la temporada previa (Transfermarkt 2005–2025). Puntos destacados = temporada con cambio de DT.",
                    "Share of minutes not retained from prior season (Transfermarkt 2005–2025). Highlighted markers = season with mid-season coach change.",
                    lang,
                ),
                kicker=tr("v74.v3_churn_kicker", lang),
                theme=theme,
            )
            fig_ch = go.Figure()
            fig_ch.add_trace(
                go.Bar(
                    x=ch_win["season_lbl"],
                    y=ch_win["churn_pct"],
                    name="XI Churn (%)",
                    marker={"color": [theme["accent"] if _safe_float(v) >= 45.5 else theme["primary"] for v in ch_win["churn_pct"]]},
                    text=[f"{v:.0f}%" if pd.notna(v) else "" for v in ch_win["churn_pct"]],
                    textposition="outside",
                    cliponaxis=False,
                )
            )
            dt_rows = ch_win[ch_win["coach_changes_in_season"].fillna(0) > 0]
            if not dt_rows.empty:
                fig_ch.add_trace(
                    go.Scatter(
                        x=dt_rows["season_lbl"],
                        y=dt_rows["churn_pct"].fillna(0) + 4.5,
                        mode="markers+text",
                        name=tx("Cambio de DT en temporada", "Mid-season coach change", lang),
                        text=[f"DT×{int(c)}" for c in dt_rows["coach_changes_in_season"]],
                        textposition="top center",
                        marker={"size": 11, "symbol": "diamond", "color": theme["danger"]},
                    )
                )
            fig_ch.add_hline(y=45.5, line_dash="dash", line_color=theme["danger"], annotation_text="P75 = 45.5%")
            fig_ch.update_xaxes(title_text=tx("Temporada", "Season", lang))
            fig_ch.update_yaxes(title_text="XI Churn (%)", range=[0, max(78.0, float(ch_win["churn_pct"].max()) + 16.0)])
            apply_stadium_plotly_layout(fig_ch, theme, height=360)
            st.plotly_chart(fig_ch, width="stretch", theme=None, config=PLOTLY_CONFIG)
            avg_ch = float(ch_win["churn_pct"].dropna().mean()) if ch_win["churn_pct"].notna().any() else 0.0
            dt_cnt = int((ch_win["coach_changes_in_season"].fillna(0) > 0).sum())
            render_chart_guide(
                why_chart=tx(
                    "Medir qué fracción de minutos cambia de una campaña a la siguiente cuantifica la estabilidad estructural del proyecto deportivo.",
                    "Measuring the share of minutes replaced season-to-season quantifies structural squad stability.",
                    lang,
                ),
                what_it_does=tx(
                    "Grafica XI Churn = 1 − % minutos retenidos (barras), el umbral P75 (45.5%) y diamantes rojos en temporadas con cambio de entrenador.",
                    "Plots XI Churn = 1 − retained minutes % (bars), the P75 threshold (45.5%), and red diamonds on seasons with coaching changes.",
                    lang,
                ),
                key_finding=tx(
                    f"{ca_c['team_name']} promedia {avg_ch:.1f}% de XI Churn con {dt_cnt} temporada(s) con cambio de DT en esta ventana. Nota metodológica: el salto empírico +0.26 PPG tras cambio de DT mid-season incluye reversión a la media; transfer_fee presenta 35.12% de nulos (AUSENTE en datos live 26/27).",
                    f"{ca_c['team_name']} averages {avg_ch:.1f}% XI Churn with {dt_cnt} season(s) featuring a coaching change in this window. Methodological note: the empirical +0.26 PPG mid-season bounce includes regression to the mean; transfer_fee has 35.12% nulls (ABSENT in live 26/27 feeds).",
                    lang,
                ),
                theme=theme,
                lang=lang,
            )

    # -------------------------------------------------------------------------
    # TAB 2 (V3): Historical League & Standings Explorer (39 Leagues, Strictly Lazy)
    # -------------------------------------------------------------------------
    with tab_leagues_39:
        st_hist = load_league_standings_history_lazy(cache_version)
        if st_hist.empty:
            st.info(tx("Tabla histórica de 39 ligas no disponible localmente.", "39-league historical standings table unavailable locally.", lang))
        else:
            lg_meta = (
                st_hist[["league_code", "league_name"]]
                .drop_duplicates("league_code")
                .assign(lbl=lambda d: [format_league_label(c, lang) for c in d["league_code"].astype(str)])
                .sort_values("lbl")
            )
            lg_lbls = lg_meta["lbl"].tolist()
            lbl_to_lg = lg_meta.set_index("lbl")["league_code"].to_dict()
            default_lg_lbl = _find_label(lg_lbls, "Premier League", 0)
            if st.session_state.get("v3_hist_league_sel") not in lg_lbls:
                st.session_state["v3_hist_league_sel"] = default_lg_lbl

            fl1, fl2 = st.columns([1.4, 1.0])
            with fl1:
                sel_lg_lbl = st.selectbox(tx("Seleccionar Liga (40 Competiciones)", "Select League (40 Competitions)", lang), lg_lbls, key="v3_hist_league_sel")
            sel_lg_code = str(lbl_to_lg[sel_lg_lbl])
            lg_slice = st_hist[st_hist["league_code"].astype(str) == sel_lg_code].copy()
            ssn_meta = (
                lg_slice[["season_start_year", "season_label"]]
                .drop_duplicates("season_start_year")
                .sort_values("season_start_year", ascending=False)
            )
            ssn_lbls = ssn_meta["season_label"].astype(str).tolist()
            ssn_map = ssn_meta.set_index("season_label")["season_start_year"].to_dict()
            with fl2:
                sel_ssn_lbl = st.selectbox(tx("Temporada", "Season", lang), ssn_lbls, key="v3_hist_season_sel")
            sel_ssn_yr = int(ssn_map[sel_ssn_lbl])

            ssn_slice = lg_slice[lg_slice["season_start_year"] == sel_ssn_yr].copy()
            avail_stages = ssn_slice["stage_group"].astype(str).unique().tolist()
            if len(avail_stages) > 1:
                stage_order = [s for s in ("Todas", "Apertura", "Clausura", "Playoffs") if s in avail_stages] + [s for s in avail_stages if s not in ("Todas", "Apertura", "Clausura", "Playoffs")]
                sel_stage = st.radio(
                    tx("Fase / Torneo Corto", "Stage / Short Tournament", lang),
                    stage_order,
                    horizontal=True,
                    key="v3_hist_stage_sel",
                )
            else:
                sel_stage = avail_stages[0]

            tbl_slice = ssn_slice[ssn_slice["stage_group"].astype(str) == sel_stage].sort_values("rank").reset_index(drop=True)
            champ_name = str(tbl_slice.iloc[0]["team_name"]) if not tbl_slice.empty else "—"
            champ_pts = int(tbl_slice.iloc[0]["points"]) if not tbl_slice.empty else 0
            avg_g_ssn = float(tbl_slice.iloc[0]["season_avg_goals"]) if not tbl_slice.empty else 0.0
            hw_pct_ssn = float(tbl_slice.iloc[0]["season_home_win_pct"]) if not tbl_slice.empty else 0.0
            n_m_ssn = int(tbl_slice.iloc[0]["season_matches"]) if not tbl_slice.empty else 0

            lk1, lk2, lk3 = st.columns(3)
            with lk1:
                render_kpi_card(tx("Campeón / Líder", "Champion / Leader", lang), champ_name, f"{champ_pts} pts · {sel_ssn_lbl}", "model", theme=theme)
            with lk2:
                render_kpi_card(tx("Goles por Partido", "Goals per Match", lang), f"{avg_g_ssn:.2f}", f"{n_m_ssn} {tx('partidos', 'matches', lang)}", "primary", theme=theme)
            with lk3:
                render_kpi_card(tx("% Victoria Local", "Home Win %", lang), f"{hw_pct_ssn:.1f}%", f"{format_league_label(sel_lg_code, lang)} · {sel_stage}", "home", theme=theme)

            st_tbl_disp = pd.DataFrame(
                {
                    "#": tbl_slice["rank"].astype(int),
                    tx("Equipo", "Team", lang): tbl_slice["team_name"].astype(str),
                    tx("PJ", "MP", lang): tbl_slice["played"].astype(int),
                    tx("PG", "W", lang): tbl_slice["wins"].astype(int),
                    tx("PE", "D", lang): tbl_slice["draws"].astype(int),
                    tx("PP", "L", lang): tbl_slice["losses"].astype(int),
                    "GF": tbl_slice["gf"].astype(int),
                    "GC": tbl_slice["ga"].astype(int),
                    "DG": tbl_slice["gd"].astype(int),
                    "PTS": tbl_slice["points"].astype(int),
                    "PPG": tbl_slice["ppg"],
                }
            )
            render_centered_table(
                st_tbl_disp,
                max_chars=36,
                download_filename=f"standings_{sel_lg_code}_{sel_ssn_yr}_{sel_stage}.csv",
                download_key=f"dl_v3_hist_{sel_lg_code}_{sel_ssn_yr}_{sel_stage}",
                theme=theme,
                lang=lang,
            )
            render_table_legend(
                [
                    ("PJ / PG / PE / PP", tx("Partidos jugados, ganados, empatados y perdidos agrupados estrictamente por ID canónico de club.", "Matches played, won, drawn, and lost grouped strictly by canonical club ID.", lang)),
                    ("PTS / DG / PPG", tx("Puntos totales, diferencia de goles y puntos por partido (precalculado offline para las 40 ligas 1993–2026).", "Total points, goal difference, and points per game (pre-computed offline across all 40 leagues 1993–2026).", lang)),
                ],
                theme=theme,
                lang=lang,
            )

            # Contextual Factor Altitud & Real HT block ONLY when Liga 1 Perú (PER) is selected
            if sel_lg_code == "PER":
                p_matches, _p_standings, _p_cfg = load_peru_liga1_lazy(cache_version)
                if not p_matches.empty:
                    st.markdown("---")
                    p_ssn_all = p_matches.copy()
                    p_ssn_sel = p_matches[p_matches["season_start_year"] == sel_ssn_yr].copy()
                    if p_ssn_sel.empty:
                        p_ssn_sel = p_ssn_all
                    ht_cov_26 = float(p_ssn_sel[["hthg", "htag"]].notna().all(axis=1).mean()) * 100.0
                    hist_d = str(p_matches["history_depth"].iloc[0]) if "history_depth" in p_matches.columns else "multi_season_2y"
                    render_callout_box(
                        tx(
                            f"Contexto Especial Liga 1 Perú (2025 + 2026) · history_depth: {hist_d} ({len(p_ssn_all)} partidos totales; {len(p_ssn_sel)} en {sel_ssn_lbl})",
                            f"Liga 1 Peru Context (2025 + 2026) · history_depth: {hist_d} ({len(p_ssn_all)} total matches; {len(p_ssn_sel)} in {sel_ssn_lbl})",
                            lang,
                        ),
                        tx(
                            f"Precisión declarada: 'city_approx_msnm' · Cobertura HT real en {sel_ssn_lbl}: {ht_cov_26:.1f}% (Bzzoiro v2 en 2026: 99.7%; PitchAPI en 2025: sin HT). Al integrar 2 temporadas completas (2025 + 2026), los cortes de altitud ganan estabilidad muestral (n={len(p_ssn_all)}), aunque todavía conviven efecto altura y jerarquía de planteles.",
                            f"Declared precision: 'city_approx_msnm' · Real HT coverage in {sel_ssn_lbl}: {ht_cov_26:.1f}% (Bzzoiro v2 in 2026: 99.7%; PitchAPI in 2025: no HT). Combining 2 full seasons (2025 + 2026) stabilizes altitude splits (n={len(p_ssn_all)}), while still reflecting both elevation and squad hierarchy.",
                            lang,
                        ),
                        tone="accent",
                        theme=theme,
                    )
                    pm_sub = p_ssn_sel if sel_stage == "Todas" else p_ssn_sel[p_ssn_sel["stage_group"].astype(str) == sel_stage].copy()
                    pm_rec = pm_sub.sort_values("match_date", ascending=False).head(20).copy()
                    ht_lbls = [f"{int(h)}–{int(a)}" if (pd.notna(h) and pd.notna(a)) else "—" for h, a in zip(pm_rec["hthg"], pm_rec["htag"])]
                    st_lbls = [f"{int(h)}–{int(a)}" if (pd.notna(h) and pd.notna(a)) else "—" for h, a in zip(pm_rec["home_score_2t"], pm_rec["away_score_2t"])]
                    ptbl_rec = pd.DataFrame(
                        {
                            tx("Fecha", "Date", lang): pm_rec["match_date"].astype(str),
                            tx("Fase", "Stage", lang): pm_rec["stage_group"].astype(str),
                            tx("Local", "Home", lang): pm_rec["home_team_name"].astype(str),
                            tx("Visita", "Away", lang): pm_rec["away_team_name"].astype(str),
                            "FT": pm_rec["home_goals"].astype(int).astype(str) + "–" + pm_rec["away_goals"].astype(int).astype(str),
                            "1T (HT)": ht_lbls,
                            "2T": st_lbls,
                            tx("Δ Altitud (m)", "Δ Altitude (m)", lang): pm_rec["altitude_delta_m"].round(0).astype(int),
                            tx("Cruce", "Clash", lang): pm_rec["altitude_clash"].astype(str),
                        }
                    )
                    render_centered_table(ptbl_rec, max_chars=34, download_filename=f"peru_liga1_recent_{sel_ssn_yr}.csv", download_key="dl_v3_peru_recent_v741", theme=theme, lang=lang)
                    render_table_legend(
                        [
                            ("1T (HT) / 2T", tx("Marcadores reales al descanso y segundo tiempo (Bzzoiro v2 en 2026; '—' en 2025 PitchAPI, nunca estimados).", "Real half-time and second-half scores (Bzzoiro v2 in 2026; '—' in 2025 PitchAPI, never fabricated).", lang)),
                            (tx("Δ Altitud (m)", "Δ Altitude (m)", lang), tx("Altitud Local − Altitud Visitante ('city_approx_msnm'; positivo = local juega en mayor altura).", "Home Altitude − Away Altitude ('city_approx_msnm'; positive = home plays higher).", lang)),
                        ],
                        theme=theme,
                        lang=lang,
                    )

                    # Compute empirical splits across full 2-season Peru sample (2025 + 2026)
                    clash_order = ["Costa vs Altura", "Altura vs Costa", "Neutral/Similar"]
                    cl_rows = []
                    cl_lookup: dict[str, tuple[int, float, float]] = {}
                    for ck in clash_order:
                        c_df = p_ssn_all[p_ssn_all["altitude_clash"].astype(str) == ck]
                        if c_df.empty:
                            continue
                        hp = float((c_df["ftr"].astype(str) == "H").mean()) * 100.0
                        dp_v = float((c_df["ftr"].astype(str) == "D").mean()) * 100.0
                        ap = float((c_df["ftr"].astype(str) == "A").mean()) * 100.0
                        ag = float((c_df["home_goals"] + c_df["away_goals"]).mean())
                        cl_lookup[ck] = (len(c_df), hp, ag)
                        cl_rows.append({"clash": f"{ck} (n={len(c_df)})", "home_pct": hp, "draw_pct": dp_v, "away_pct": ap, "avg_goals": ag})
                    cl_df = pd.DataFrame(cl_rows)
                    render_chart_header(
                        conclusion_title=tx(
                            f"Factor Altitud Acumulado en Liga 1 Perú (2025 + 2026, n={len(p_ssn_all)}): reparto Local / Empate / Visita",
                            f"Accumulated Altitude Factor in Liga 1 Peru (2025 + 2026, n={len(p_ssn_all)}): Home / Draw / Away split",
                            lang,
                        ),
                        subtitle=tx(
                            "Precisión declarada: city_approx_msnm · Acumulado de 2 temporadas completas (PitchAPI 2025 + Bzzoiro v2 2026).",
                            "Declared precision: city_approx_msnm · Combined across 2 full seasons (PitchAPI 2025 + Bzzoiro v2 2026).",
                            lang,
                        ),
                        kicker=tx("FACTOR ALTITUD · LIGA 1 PERÚ (2025–2026)", "ALTITUDE FACTOR · LIGA 1 PERU (2025–2026)"),
                        theme=theme,
                    )
                    fig_alt = go.Figure()
                    if not cl_df.empty:
                        fig_alt.add_trace(go.Bar(x=cl_df["clash"], y=cl_df["home_pct"], name=tx("Victoria Local (%)", "Home Win (%)", lang), marker={"color": theme["primary"]}, text=[f"{v:.1f}%" for v in cl_df["home_pct"]], textposition="outside", cliponaxis=False))
                        fig_alt.add_trace(go.Bar(x=cl_df["clash"], y=cl_df["draw_pct"], name=tx("Empate (%)", "Draw (%)", lang), marker={"color": theme["model"]}, text=[f"{v:.1f}%" for v in cl_df["draw_pct"]], textposition="outside", cliponaxis=False))
                        fig_alt.add_trace(go.Bar(x=cl_df["clash"], y=cl_df["away_pct"], name=tx("Victoria Visita (%)", "Away Win (%)", lang), marker={"color": theme["away"]}, text=[f"{v:.1f}%" for v in cl_df["away_pct"]], textposition="outside", cliponaxis=False))
                    fig_alt.update_layout(barmode="group")
                    fig_alt.update_yaxes(title_text=tx("Porcentaje de Partidos (%)", "Share of Matches (%)", lang), range=[0, 95])
                    apply_stadium_plotly_layout(fig_alt, theme, height=370)
                    st.plotly_chart(fig_alt, width="stretch", theme=None, config=PLOTLY_CONFIG)
                    c_ca = cl_lookup.get("Costa vs Altura", (0, 0.0, 0.0))
                    c_ac = cl_lookup.get("Altura vs Costa", (0, 0.0, 0.0))
                    c_ns = cl_lookup.get("Neutral/Similar", (0, 0.0, 0.0))
                    render_chart_guide(
                        why_chart=tx("Contrasta empíricamente los cruces Costa vs. Altura y Altura vs. Costa sobre 2 temporadas completas de Liga 1 Perú (2025–2026).", "Empirically contrasts Coast vs. Altitude and Altitude vs. Coast clashes across 2 full Liga 1 Peru seasons (2025–2026).", lang),
                        what_it_does=tx("Agrupa los partidos por Δ Altitud = Altitud Local − Altitud Visitante (city_approx_msnm) y compara % Local / Empate / Visita.", "Groups matches by Δ Altitude = Home − Away elevation (city_approx_msnm) and compares Home / Draw / Away shares.", lang),
                        key_finding=tx(f"En 2025–2026 (n={len(p_ssn_all)}), Costa vs Altura (n={c_ca[0]}) logra {c_ca[1]:.1f}% local ({c_ca[2]:.2f} goles), Altura vs Costa (n={c_ac[0]}) {c_ac[1]:.1f}% ({c_ac[2]:.2f}) y Neutral/Similar (n={c_ns[0]}) {c_ns[1]:.1f}% ({c_ns[2]:.2f}).", f"Across 2025–2026 (n={len(p_ssn_all)}), Coast vs Altitude (n={c_ca[0]}) posts {c_ca[1]:.1f}% home wins ({c_ca[2]:.2f} goals), Altitude vs Coast (n={c_ac[0]}) {c_ac[1]:.1f}% ({c_ac[2]:.2f}), and Neutral/Similar (n={c_ns[0]}) {c_ns[1]:.1f}% ({c_ns[2]:.2f}).", lang),
                        theme=theme,
                        lang=lang,
                    )

    # -------------------------------------------------------------------------
    # TAB 3 (V3): Forensic Disciplinary & Referee Balance (Strictly Lazy & Objective)
    # -------------------------------------------------------------------------
    with tab_disc:
        disc_df, ref_meta = load_disciplinary_balance_lazy(cache_version)
        if disc_df.empty:
            st.info(tx("Tabla disciplinaria no disponible localmente.", "Disciplinary balance dataset unavailable locally.", lang))
        else:
            render_callout_box(
                tx("Nota Metodológica de Objetividad Estadística", "Statistical Objectivity & Scope Note", lang),
                tx(
                    "Un diferencial positivo de tarjetas o penales NO prueba intención ni favoritismo arbitral; mide anomalías estadísticas (Z-Score) tras descontar el dominio ofensivo en cancha (diferencial de tiros, tiros al arco y fuerza Elo) con la misma vara para todos los clubes. Penales a favor/en contra disponibles exclusivamente en Top-5 EU 2014–2025 (NaN fuera de cobertura). Selecciones nacionales (Mundial/Copa América/Euro): AUSENTE en fuentes locales actuales.",
                    "A positive card or penalty differential does NOT prove referee bias or intent; it measures standardized statistical anomalies (Z-Score) after controlling for on-pitch dominance (shot diff, SOT diff, and Elo) with an identical yardstick for every club. Penalties for/against available strictly in Top-5 EU 2014–2025 (NaN elsewhere). National-team tournaments (World Cup/Copa América/Euro): ABSENT in local datasets.",
                    lang,
                ),
                tone="model",
                theme=theme,
            )

            d_lgs = sorted(disc_df["league_code"].astype(str).unique().tolist())
            dc1, dc2 = st.columns([1.1, 1.1])
            with dc1:
                d_lg = st.selectbox(
                    tx("Liga Europea (22 Divisiones con Tarjetas)", "European League (22 Divisions w/ Cards)", lang),
                    d_lgs,
                    index=d_lgs.index("E0") if "E0" in d_lgs else 0,
                    format_func=lambda c: format_league_label(c, lang),
                    key="v3_disc_lg_sel",
                )
            d_lg_disp = format_league_label(d_lg, lang)
            st.caption(
                tx(
                    "💡 En lenguaje simple: **Residual Z > +2.0** significa que el club recibe mucho más margen disciplinario a favor (más amarillas al rival que propias) de lo esperado por su dominio en cancha; **< -2.0** indica lo contrario.",
                    "💡 In plain language: **Residual Z > +2.0** means a club gets a much more favorable card margin than expected from its on-pitch dominance; **< -2.0** means the opposite.",
                    lang,
                )
            )
            d_sub_lg = disc_df[disc_df["league_code"].astype(str) == d_lg].copy()
            d_ssns = [tx("Todas las Temporadas (Acumulado)", "All Seasons (Aggregate)", lang)] + sorted(d_sub_lg["season_label"].astype(str).unique().tolist(), reverse=True)
            with dc2:
                d_ssn = st.selectbox(tx("Temporada", "Season", lang), d_ssns, index=1 if len(d_ssns) > 1 else 0, key="v3_disc_ssn_sel")

            if d_ssn == d_ssns[0]:
                d_view = (
                    d_sub_lg.groupby(["team_id", "team_name"], as_index=False)
                    .agg(
                        matches=("matches", "sum"),
                        shot_diff_p90=("shot_diff_p90", "mean"),
                        yellow_own_p90=("yellow_own_p90", "mean"),
                        yellow_opp_p90=("yellow_opp_p90", "mean"),
                        yellow_diff_p90=("yellow_diff_p90", "mean"),
                        yellow_diff_resid_z=("yellow_diff_resid_z", "mean"),
                        red_diff=("red_diff", "sum"),
                        pen_for=("pen_for", "sum"),
                        pen_against=("pen_against", "sum"),
                        pen_diff=("pen_diff", "sum"),
                        pen_diff_resid_z=("pen_diff_resid_z", "mean"),
                        n_pen_ssns=("pen_diff", lambda s: int(s.notna().sum())),
                    )
                )
                d_view.loc[d_view["n_pen_ssns"] == 0, ["pen_for", "pen_against", "pen_diff", "pen_diff_resid_z"]] = np.nan
                d_view["season_label"] = tx("Acumulado", "All-Time", lang)
                d_view = d_view[d_view["matches"] >= 30].copy()
            else:
                d_view = d_sub_lg[d_sub_lg["season_label"].astype(str) == d_ssn].copy()

            d_view["abs_z"] = d_view["yellow_diff_resid_z"].abs()
            d_view = d_view.sort_values("abs_z", ascending=False).reset_index(drop=True)

            render_chart_header(
                conclusion_title=tx(
                    f"Dominio en Cancha vs. Balance de Amarillas (Rival − Propio) — {d_lg_disp} ({d_ssn})",
                    f"On-Pitch Dominance vs. Yellow-Card Balance (Opp − Own) — {d_lg_disp} ({d_ssn})",
                    lang,
                ),
                subtitle=tx(
                    "Los equipos dominantes suelen recibir más faltas y provocar más amarillas rivales; el color destaca outliers |Z| >= 2.0 tras descontar el dominio.",
                    "Dominant clubs naturally draw more opponent cards; color highlights |Z| >= 2.0 outliers after discounting attacking dominance.",
                    lang,
                ),
                kicker=tx("BALANCE DISCIPLINARIO AJUSTADO POR DOMINIO", "DOMINANCE-ADJUSTED DISCIPLINARY BALANCE"),
                theme=theme,
            )
            fig_disc = go.Figure()
            if not d_view.empty:
                x_col_d = "shot_diff_p90" if d_view["shot_diff_p90"].notna().any() else "elo_diff_avg"
                x_lbl_d = tx("Diferencial de Tiros / Partido (Dominio)", "Shot Differential / Match (Dominance)", lang) if x_col_d == "shot_diff_p90" else "Elo Diff"
                is_out_z = d_view["abs_z"].fillna(0.0) >= 2.0
                norm_d = d_view[~is_out_z]
                out_d = d_view[is_out_z]
                if not norm_d.empty:
                    fig_disc.add_trace(
                        go.Scatter(
                            x=norm_d[x_col_d],
                            y=norm_d["yellow_diff_p90"],
                            mode="markers",
                            name=tx("Rango Esperado (|Z| < 2.0)", "Expected Band (|Z| < 2.0)", lang),
                            marker={"size": 9, "color": theme["away"], "opacity": 0.72},
                            text=norm_d["team_name"].astype(str),
                            customdata=norm_d["yellow_diff_resid_z"].fillna(0.0),
                            hovertemplate="<b>%{text}</b><br>Dominio: %{x:+.2f}<br>Dif. Amarillas/90: %{y:+.2f}<br>Residual Z: %{customdata:+.2f}<extra></extra>",
                        )
                    )
                if not out_d.empty:
                    fig_disc.add_trace(
                        go.Scatter(
                            x=out_d[x_col_d],
                            y=out_d["yellow_diff_p90"],
                            mode="markers+text",
                            name=tx("Outlier Estadístico (|Z| >= 2.0)", "Statistical Outlier (|Z| >= 2.0)", lang),
                            text=out_d["team_name"].astype(str),
                            textposition="top center",
                            marker={"size": 12, "color": theme["danger"], "symbol": "diamond"},
                            customdata=out_d["yellow_diff_resid_z"].fillna(0.0),
                            hovertemplate="<b>%{text}</b><br>Dominio: %{x:+.2f}<br>Dif. Amarillas/90: %{y:+.2f}<br>Residual Z: %{customdata:+.2f}<extra></extra>",
                        )
                    )
                fig_disc.add_hline(y=0.0, line_dash="dot", line_color=theme["border"])
                fig_disc.add_vline(x=0.0, line_dash="dot", line_color=theme["border"])
                fig_disc.update_xaxes(title_text=x_lbl_d)
                fig_disc.update_yaxes(title_text=tx("Dif. Amarillas / Partido (Rival − Propio)", "Yellow Card Diff / Match (Opp − Own)", lang))
            apply_stadium_plotly_layout(fig_disc, theme, height=390)
            st.plotly_chart(fig_disc, width="stretch", theme=None, config=PLOTLY_CONFIG)
            top_d = d_view.iloc[0] if not d_view.empty else None
            disc_find = (
                tx(
                    f"Mayor desviación ajustada en {d_lg} ({d_ssn}): {top_d['team_name']} (Dif. amarillas {float(top_d['yellow_diff_p90']):+.2f}/90, Residual Z = {float(top_d['yellow_diff_resid_z']):+.2f}).",
                    f"Largest dominance-adjusted deviation in {d_lg} ({d_ssn}): {top_d['team_name']} (Yellow diff {float(top_d['yellow_diff_p90']):+.2f}/90, Residual Z = {float(top_d['yellow_diff_resid_z']):+.2f}).",
                    lang,
                )
                if top_d is not None and pd.notna(top_d["yellow_diff_resid_z"])
                else tx("Sin desviaciones significativas en esta selección.", "No significant deviations in this slice.", lang)
            )
            render_chart_guide(
                why_chart=tx("Cruzar tarjetas contra dominio ofensivo separa equipos que provocan tarjetas por atacar más de verdaderas anomalías estadísticas.", "Crossing card balance against attacking dominance separates natural attacking pressure from genuine statistical anomalies.", lang),
                what_it_does=tx("Eje X = diferencial de tiros; eje Y = amarillas rivales menos propias por partido; diamantes rojos = clubes con |Z| >= 2.0 tras ajuste Ridge.", "X = shot diff; Y = opponent minus own yellows per match; red diamonds = clubs with |Z| >= 2.0 after Ridge adjustment.", lang),
                key_finding=disc_find,
                theme=theme,
                lang=lang,
            )

            pen_str = [
                f"{int(pf)}–{int(pa)} ({int(pd_v):+d})" if (pd.notna(pf) and pd.notna(pa) and pd.notna(pd_v)) else "—"
                for pf, pa, pd_v in zip(d_view["pen_for"], d_view["pen_against"], d_view["pen_diff"])
            ]
            tbl_disc = pd.DataFrame(
                {
                    "Club": d_view["team_name"].astype(str),
                    tx("PJ", "MP", lang): d_view["matches"].astype(int),
                    tx("Dif. Tiros", "Shot Diff", lang): d_view["shot_diff_p90"],
                    tx("Am. Prop/90", "Own Y/90", lang): d_view["yellow_own_p90"],
                    tx("Am. Riv/90", "Opp Y/90", lang): d_view["yellow_opp_p90"],
                    tx("Dif. Am./90", "Y Diff/90", lang): d_view["yellow_diff_p90"],
                    "Residual Z": d_view["yellow_diff_resid_z"],
                    tx("Dif. Rojas", "Red Diff", lang): d_view["red_diff"].astype(int),
                    tx("Pen. F–C (Top-5)", "Pen F–A (Top-5)", lang): pen_str,
                    "Pen. Z": d_view["pen_diff_resid_z"],
                }
            )
            render_centered_table(tbl_disc, max_chars=34, download_filename=f"disciplinary_{d_lg}_{d_ssn}.csv", download_key="dl_v3_disc_v75", theme=theme, lang=lang)
            render_table_legend(
                [
                    ("Residual Z", tx("Desviación estándar tras descontar dominio (tiros, tiros al arco y Elo) vía Ridge por liga-temporada. Media = 0.0 por construcción.", "Standardized residual after controlling for dominance (shots, SOT, Elo) via per-league-season Ridge. Mean = 0.0 by construction.", lang)),
                    (tx("Pen. F–C (Top-5)", "Pen F–A (Top-5)", lang), tx("Penales a favor vs. en contra deduplicados (Understat + xgtables Top-5 EU 2014–2025; '—' fuera de cobertura).", "Deduplicated penalties for vs against (Understat + xgtables Top-5 EU 2014–2025; '—' outside tracking scope).", lang)),
                ],
                theme=theme,
                lang=lang,
            )

            top_refs = (ref_meta or {}).get("top_pairs") or []
            if top_refs:
                with st.expander(tx("🧑‍⚖️ Cruces Árbitro × Club con muestra >= 10 partidos (Football-Data)", "🧑‍⚖️ Referee × Club Crossings with >= 10 matches (Football-Data)", lang), expanded=False):
                    rdf = pd.DataFrame(top_refs)
                    r_sub = rdf[rdf["league"] == d_lg] if (d_lg in set(rdf["league"])) else rdf.head(15)
                    rtbl = pd.DataFrame(
                        {
                            tx("Liga", "League", lang): r_sub["league"].astype(str),
                            tx("Árbitro", "Referee", lang): r_sub["referee"].astype(str),
                            "Club": r_sub["club"].astype(str),
                            tx("PJ", "MP", lang): r_sub["matches"].astype(int),
                            tx("Am. Prop/90", "Own Y/90", lang): r_sub["yellow_own_p90"],
                            tx("Am. Riv/90", "Opp Y/90", lang): r_sub["yellow_opp_p90"],
                            tx("Dif. Am./90", "Y Diff/90", lang): r_sub["yellow_diff_p90"],
                            "Z": r_sub["z_score"],
                        }
                    )
                    render_centered_table(rtbl, max_chars=34, download_filename="referee_club_ge10.csv", download_key="dl_v3_ref_v75", theme=theme, lang=lang)
                    render_table_legend(
                        [
                            ("PJ >= 10", tx("Solo pares árbitro-club con al menos 10 partidos oficiales en Football-Data (cobertura principal: E0, E1, SC0, I1).", "Strictly referee-club pairs with >= 10 official matches in Football-Data (primary coverage: E0, E1, SC0, I1).", lang)),
                        ],
                        theme=theme,
                        lang=lang,
                    )

    # -------------------------------------------------------------------------
    # TAB 4 (V3): National-Team International Tournaments (Strictly Lazy)
    # -------------------------------------------------------------------------
    with tab_intl:
        intl_df, intl_meta = load_international_tournaments_lazy(cache_version)
        t_dict = (intl_meta or {}).get("tournaments") or {}
        if intl_df.empty or not t_dict:
            st.info(tx("Datos de torneos de selecciones no disponibles localmente.", "National-team tournament data unavailable locally.", lang))
        else:
            t_codes = list(t_dict.keys())
            ic1, ic2 = st.columns([1.3, 1.0])
            with ic1:
                sel_tc = st.selectbox(
                    tx("Torneo de Selecciones", "National-Team Tournament", lang),
                    t_codes,
                    format_func=lambda c: str((t_dict.get(c) or {}).get("tournament_name") or format_league_label(c, lang)),
                    key="v3_intl_tourn_sel",
                )
            t_info = t_dict.get(sel_tc) or {}
            cov_t = t_info.get("coverage_pct") or {}
            tsum = pd.DataFrame(t_info.get("team_summary") or [])

            has_cards_t = float(cov_t.get("cards_pct", 0.0)) > 0.0
            has_xg_t = float(cov_t.get("xg_pct", 0.0)) > 0.0
            has_trav_t = float(cov_t.get("travel_km_pct", 0.0)) > 0.0

            sort_opts = [
                ("pts", tx("Puntos / Rendimiento", "Points / Performance", lang)),
                ("gd", tx("Diferencial de Goles (DG)", "Goal Difference (GD)", lang)),
            ]
            if has_cards_t:
                sort_opts.append(("yellow_diff_pg", tx("Balance Amarillas (Rival − Propio)", "Yellow-Card Margin (Opp − Own)", lang)))
            if has_xg_t:
                sort_opts.append(("xg_diff", tx("Diferencial xG", "xG Differential", lang)))
            if has_trav_t:
                sort_opts.append(("travel_total_km", tx("Distancia Total Viaje (km)", "Total Travel Distance (km)", lang)))
            sort_keys = [k for k, _ in sort_opts]
            sort_lbl_map = dict(sort_opts)
            with ic2:
                sel_intl_sort = st.selectbox(
                    tx("Ordenar Selecciones por", "Sort National Teams by", lang),
                    sort_keys,
                    format_func=lambda k: sort_lbl_map.get(k, k),
                    key="v3_intl_sort_sel",
                )

            render_callout_box(
                tx(
                    f"{t_info.get('tournament_name', sel_tc)} · {t_info.get('matches', 0)} partidos ({t_info.get('date_range', ['',''])[0]} → {t_info.get('date_range', ['',''])[1]})",
                    f"{t_info.get('tournament_name', sel_tc)} · {t_info.get('matches', 0)} matches ({t_info.get('date_range', ['',''])[0]} → {t_info.get('date_range', ['',''])[1]})",
                    lang,
                ),
                tx(
                    f"Cobertura real verificada ({t_info.get('source_provider', '')}): HT={cov_t.get('ht_pct', 0):.1f}% · Tarjetas={cov_t.get('cards_pct', 0):.1f}% · Faltas={cov_t.get('fouls_pct', 0):.1f}% · xG={cov_t.get('xg_pct', 0):.1f}% · xT={cov_t.get('xt_pct', 0):.1f}% · Viaje km={cov_t.get('travel_km_pct', 0):.1f}%. Nota transparente: Mundial 2022 (HTTP 403 tier gratuito) y Euro 2024 siguen AUSENTE; los campos sin cobertura permanecen en '—' (cero fabricación). Misma vara estadística para todas las selecciones.",
                    f"Verified real coverage ({t_info.get('source_provider', '')}): HT={cov_t.get('ht_pct', 0):.1f}% · Cards={cov_t.get('cards_pct', 0):.1f}% · Fouls={cov_t.get('fouls_pct', 0):.1f}% · xG={cov_t.get('xg_pct', 0):.1f}% · xT={cov_t.get('xt_pct', 0):.1f}% · Travel km={cov_t.get('travel_km_pct', 0):.1f}%. Transparent scope: World Cup 2022 (HTTP 403 free tier) & Euro 2024 remain ABSENT; unavailable fields stay '—' (zero fabrication). Equal yardstick for every national team.",
                    lang,
                ),
                tone="model",
                theme=theme,
            )

            if not tsum.empty:
                tsum_sorted = tsum.sort_values(sel_intl_sort, ascending=False, na_position="last").reset_index(drop=True)
                # Chart: plot top-16 teams on highest-coverage metric (Cards balance if available, else GD)
                if has_cards_t and tsum_sorted["yellow_diff_pg"].notna().any():
                    ch_col = "yellow_diff_pg"
                    ch_title = tx(f"Balance Disciplinario por Selección (Amarillas Rival − Propio / PJ) — {t_info.get('tournament_name', sel_tc)}", f"Disciplinary Balance by Team (Opp − Own Yellows / Match) — {t_info.get('tournament_name', sel_tc)}", lang)
                    ch_x_lbl = tx("Dif. Amarillas por Partido (Rival − Propio)", "Yellow-Card Margin per Match (Opp − Own)", lang)
                else:
                    ch_col = "gd"
                    ch_title = tx(f"Diferencial de Goles (Top-16 Selecciones) — {t_info.get('tournament_name', sel_tc)}", f"Goal Difference (Top-16 National Teams) — {t_info.get('tournament_name', sel_tc)}", lang)
                    ch_x_lbl = tx("Diferencial de Goles (DG)", "Goal Difference (GD)", lang)

                plot_t = tsum_sorted.dropna(subset=[ch_col]).sort_values(ch_col, ascending=False).head(16)
                render_chart_header(
                    conclusion_title=ch_title,
                    subtitle=tx("Evaluación imparcial con métricas reales sin imputar datos ausentes.", "Impartial comparison using real recorded metrics without fabricating missing fields.", lang),
                    kicker=tx("ANÁLISIS COMPARATIVO DE SELECCIONES", "NATIONAL-TEAM COMPARATIVE ANALYSIS"),
                    theme=theme,
                )
                fig_intl = go.Figure(
                    go.Bar(
                        y=plot_t["team"].astype(str),
                        x=plot_t[ch_col].astype(float),
                        orientation="h",
                        marker={"color": [theme["primary"] if float(v) >= 0 else theme["danger"] for v in plot_t[ch_col]]},
                        text=[f"{float(v):+.2f}" if ch_col == "yellow_diff_pg" else f"{int(round(float(v))):+d}" for v in plot_t[ch_col]],
                        textposition="outside",
                        cliponaxis=False,
                    )
                )
                fig_intl.update_yaxes(autorange="reversed")
                fig_intl.update_xaxes(title_text=ch_x_lbl)
                apply_stadium_plotly_layout(fig_intl, theme, height=420, show_legend=False)
                st.plotly_chart(fig_intl, width="stretch", theme=None, config=PLOTLY_CONFIG)
                top_tn = str(plot_t.iloc[0]["team"]) if not plot_t.empty else "—"
                top_tv = float(plot_t.iloc[0][ch_col]) if not plot_t.empty else 0.0
                render_chart_guide(
                    why_chart=tx("Compara todas las selecciones del torneo bajo el mismo indicador real disponible sin sesgos narrativos.", "Compares every national team in the tournament under the exact same available metric without narrative bias.", lang),
                    what_it_does=tx("Barras horizontales divergentes ordenadas de mayor a menor; verde = saldo positivo, rojo = saldo negativo.", "Diverging horizontal bars sorted descending; green = positive margin, red = negative margin.", lang),
                    key_finding=tx(f"En {t_info.get('tournament_name', sel_tc)} (n={t_info.get('matches', 0)} partidos), {top_tn} lidera el corte actual con {top_tv:+.2f}.", f"In {t_info.get('tournament_name', sel_tc)} (n={t_info.get('matches', 0)} matches), {top_tn} leads the active slice at {top_tv:+.2f}.", lang),
                    theme=theme,
                    lang=lang,
                )

                itbl_dict: dict[str, Any] = {
                    tx("Selección", "National Team", lang): tsum_sorted["team"].astype(str),
                    tx("PJ", "MP", lang): tsum_sorted["played"].astype(int),
                    tx("PG/PE/PP", "W/D/L", lang): [f"{int(w)}/{int(d)}/{int(l)}" for w, d, l in zip(tsum_sorted["wins"], tsum_sorted["draws"], tsum_sorted["losses"])],
                    "PTS": tsum_sorted["pts"].astype(int),
                    "GF–GC": [f"{int(g)}–{int(c)}" for g, c in zip(tsum_sorted["gf"], tsum_sorted["ga"])],
                    "DG": tsum_sorted["gd"].astype(int),
                }
                if has_cards_t:
                    itbl_dict[tx("Am. Prop/PJ", "Own Y/M", lang)] = tsum_sorted["yellow_own_pg"]
                    itbl_dict[tx("Am. Riv/PJ", "Opp Y/M", lang)] = tsum_sorted["yellow_opp_pg"]
                    itbl_dict[tx("Dif. Am./PJ", "Y Diff/M", lang)] = tsum_sorted["yellow_diff_pg"]
                    itbl_dict[tx("Faltas P/R", "Fouls O/Op", lang)] = [
                        f"{float(fo):.1f}/{float(fa):.1f}" if (pd.notna(fo) and pd.notna(fa)) else "—"
                        for fo, fa in zip(tsum_sorted["fouls_own_pg"], tsum_sorted["fouls_opp_pg"])
                    ]
                if has_xg_t:
                    itbl_dict["xG Diff"] = tsum_sorted["xg_diff"]
                if has_trav_t:
                    itbl_dict[tx("Viaje km", "Travel km", lang)] = tsum_sorted["travel_total_km"]

                render_centered_table(
                    pd.DataFrame(itbl_dict),
                    max_chars=30,
                    download_filename=f"international_{sel_tc}.csv",
                    download_key=f"dl_v3_intl_{sel_tc}",
                    theme=theme,
                    lang=lang,
                )
                render_table_legend(
                    [
                        (tx("Dif. Am./PJ / Faltas", "Y Diff/M / Fouls", lang), tx("Tarjetas amarillas rival − propias y faltas por partido (disponible en Copa América 2024 y WCQ CONMEBOL vía Bzzoiro v2).", "Opponent − own yellow cards and fouls per match (available in Copa América 2024 & CONMEBOL WCQ via Bzzoiro v2).", lang)),
                        ("xG Diff / Viaje km", tx("Diferencial de goles esperados y distancia de viaje cuando la API entrega el campo ('—' si ausente).", "Expected-goals differential and travel distance whenever provided by the API ('—' if absent).", lang)),
                    ],
                    theme=theme,
                    lang=lang,
                )


# ---------------------------------------------------------------------------
# View 4: Rankings por Posición y Niveles (Top 10 / 25 / 50 / 100)
# ---------------------------------------------------------------------------
def render_view_rankings_tiers(
    analytics: dict[str, pd.DataFrame],
    cohort_curves: dict[str, Any],
    theme: dict[str, str],
    lang: str = "es",
    cache_version: str = "v7.6.0",
) -> None:
    ps = analytics["player_seasons"].copy()
    ps["player_disp"] = ps["player"].replace(DISPLAY_NAME_MAP)
    qual = ps[ps["is_zscore_qualified"]].copy()
    band_col = "performance_band_v7" if "performance_band_v7" in qual.columns else "performance_band_v4"

    # Lazy join complete GK/DF/MF/FW positional sub-archetypes & real versatility flag
    arch_df = load_positional_archetypes_lazy(cache_version)
    if not arch_df.empty:
        qual = qual.merge(
            arch_df[["player_id", "season_start_year", "sub_archetype", "tracking_tier", "is_versatile"]],
            on=["player_id", "season_start_year"],
            how="left",
        )
    else:
        qual["sub_archetype"] = "—"
        qual["tracking_tier"] = "optical_2014_2025"
        qual["is_versatile"] = False
    qual["sub_archetype"] = qual["sub_archetype"].astype(object).fillna("—").astype(str)
    qual["is_versatile"] = qual["is_versatile"].fillna(False).astype(bool)

    render_hero_banner(
        title=tr("v4.hero_title", lang),
        subtitle=tr("v4.hero_sub", lang),
        badges=[
            tx("19,244 Temporadas Calificadas", "19,244 Qualified Seasons", lang),
            tx("Sub-Arquetipos GK/DF/MF/FW + Polivalencia", "GK/DF/MF/FW Sub-Archetypes + Versatility", lang),
            tx("Control de Minutos en Extremos (>=1,800m)", "Volume Control on Outliers (>=1,800m)", lang),
        ],
        theme=theme,
    )

    seasons_avail = ["Histórico (2014/2015–2025/2026)"] + sorted(qual["season_label"].unique().tolist(), reverse=True)
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        top_n_lbl = st.selectbox(tx("Corte de Ranking", "Ranking Cut", lang), ["Top 10", "Top 25", "Top 50", "Top 100"], index=1, key="rk_topn_sel")
    with f2:
        ssn_sel = st.selectbox(tx("Temporada", "Season", lang), seasons_avail, index=1, key="lb_season_sel")
    with f3:
        lg_sel = st.selectbox(
            tx("Liga", "League", lang),
            ["Todas (Top-5 EU)", "E0", "SP1", "D1", "I1", "F1"],
            format_func=lambda c: format_league_label(c, lang) if c in ("E0", "SP1", "D1", "I1", "F1") else (tx("Todas (Top-5 Europa)", "All (Top-5 Europe)", lang)),
            key="rk_league_sel",
        )
    with f4:
        pos_sel = st.selectbox(tx("Posición", "Position", lang), ["Todas", "FW", "MF", "DF", "GK"], key="lb_pos_sel")

    top_n = int(top_n_lbl.split()[1])
    sub = qual.copy()
    if ssn_sel != "Histórico (2014/2015–2025/2026)":
        sub = sub[sub["season_label"] == ssn_sel]
    if lg_sel != "Todas (Top-5 EU)":
        sub = sub[sub["league_code"] == lg_sel]
    if pos_sel != "Todas":
        sub = sub[sub["primary_position"] == pos_sel]

    # Secondary filter row: Sort Mode (Season Total Impact vs Pure Per-90 Z-Score), Sub-Archetype & Versatility
    sort_imp_lbl = tx("Impacto Total de Temporada (Calidad × Volumen)", "Season Total Impact (Quality × Volume)", lang)
    sort_z_lbl = tx("Calidad por 90 min (Z-Score puro)", "Quality per 90 min (Pure Z-Score)", lang)
    avail_subarchs = [tx("Todos los Sub-Arquetipos", "All Sub-Archetypes", lang)] + sorted(
        [a for a in sub["sub_archetype"].dropna().unique().tolist() if a not in ("—", "Muestra Insuficiente")]
    )
    af0, af1, af2 = st.columns([1.3, 1.3, 0.9])
    with af0:
        sort_mode = st.selectbox(tx("Ordenar Ranking por", "Rank Players by", lang), [sort_imp_lbl, sort_z_lbl], index=0, key="v4_sort_mode_sel")
    with af1:
        sel_subarch = st.selectbox(tx("Sub-Arquetipo Posicional (Opcional)", "Positional Sub-Archetype (Optional)", lang), avail_subarchs, key="v4_subarch_sel")
    with af2:
        only_vers = st.checkbox(tx("Solo polivalentes (>=2 roles)", "Versatile only (>=2 roles)", lang), value=False, key="v4_versatile_chk")
    st.caption(
        tx(
            "💡 **¿Qué es el Z-Score?** Mide cuántas desviaciones está un jugador por encima del promedio de su posición (`+2.0` = rendimiento élite). Este ranking es 100% estadístico en cancha (por eso puede diferir del Balón de Oro, que pondera votación y títulos colectivos). Cobertura arquetipos: FBRef completo GK/DF en 2023/24 · Óptico 2014–2025.",
            "💡 **What is Z-Score?** Standard deviations above positional average (`+2.0` = elite output). This is a pure on-pitch statistical ranking (unlike Ballon d'Or, which weighs media voting and team trophies). Archetype coverage: full FBRef GK/DF in 2023/24 · Optical 2014–2025.",
            lang,
        )
    )

    if sel_subarch != avail_subarchs[0]:
        sub = sub[sub["sub_archetype"] == sel_subarch]
    if only_vers:
        sub = sub[sub["is_versatile"]]

    # Compute Season Total Impact = Z-Score * min(1.0, minutes / 2700) * league_strength_factor
    _lg_comp_f = {"E0": 1.00, "SP1": 0.96, "D1": 0.95, "I1": 0.95, "F1": 0.92}
    sub = sub.copy()
    _vol_w = np.minimum(1.0, sub["minutes"].fillna(0).astype(float) / 2700.0)
    _comp_w = sub["league_code"].astype(str).map(_lg_comp_f).fillna(0.92)
    sub["season_impact_score"] = (sub["opta_adjusted_zscore"].fillna(0.0).astype(float) * _vol_w * _comp_w).round(3)
    sort_col = "season_impact_score" if sort_mode == sort_imp_lbl else "opta_adjusted_zscore"

    sub_ranked = sub.sort_values(sort_col, ascending=False).head(top_n).reset_index(drop=True)
    sub_ranked["rank_n"] = np.arange(1, len(sub_ranked) + 1)

    c_b, c_r = st.columns(2)
    with c_b:
        render_chart_header(
            conclusion_title=tx(f"Mapa de Dispersión por Nivel y Posición ({ssn_sel} · {pos_sel})", f"Tier Spread Map by Position ({ssn_sel} · {pos_sel})", lang),
            subtitle=tx("Cada punto es una temporada calificada con niveles calculados estrictamente dentro de su posición.", "Each dot is a qualified season with tiers computed strictly within its own position.", lang),
            kicker=tx("MAPA DE NIVELES POR POSICIÓN", "POSITIONAL TIER SPREAD MAP"),
            theme=theme,
        )
        bee_df = sub if len(sub) <= 2500 else sub.sample(2500, random_state=42)
        rng = np.random.default_rng(42)
        pos_order = ["FW", "MF", "DF", "GK"]
        pos_y_map = {p: i for i, p in enumerate(pos_order)}
        fig_bee = go.Figure()
        for band in ["Galáctico", "Estrella", "Titular Top", "Nivel Medio", "Nivel Bajo"]:
            bsub = bee_df[bee_df[band_col] == band]
            if bsub.empty:
                continue
            y_jit = bsub["primary_position"].map(pos_y_map).astype(float) + rng.uniform(-0.30, 0.30, size=len(bsub))
            fig_bee.add_trace(
                go.Scatter(
                    x=bsub["opta_adjusted_zscore"],
                    y=y_jit,
                    mode="markers",
                    name=band,
                    marker={"size": 6, "color": BAND_COLORS[band], "opacity": 0.72},
                    text=bsub["player_disp"] + " (" + bsub["season_label"] + ")",
                    hovertemplate="<b>%{text}</b><br>Z-Score: %{x:+.2f} · " + band + "<extra></extra>",
                )
            )
        fig_bee.update_yaxes(tickvals=[0, 1, 2, 3], ticktext=pos_order, title_text=tx("Posición", "Position", lang))
        fig_bee.update_xaxes(title_text=tx("Impacto Posicional (Z-Score)", "Positional Impact (Z-Score)", lang))
        apply_stadium_plotly_layout(fig_bee, theme, height=400)
        st.plotly_chart(fig_bee, width="stretch", theme=None, config=PLOTLY_CONFIG)
        n_gal = int((sub[band_col] == "Galáctico").sum())
        n_est = int((sub[band_col] == "Estrella").sum())
        render_chart_guide(
            why_chart=tx("Mostrar cada futbolista separado por posición verifica que porteros y defensores también alcanzan Galáctico (~1%) y Estrella (~4%).", "Separating every player by position verifies that GKs and defenders fairly reach Galáctico (~1%) and Estrella (~4%).", lang),
            what_it_does=tx("Eje X = Z-Score posicional ajustado; eje Y = posición (FW, MF, DF, GK); color = nivel del 1% élite (Galáctico) al Nivel Bajo.", "X = adjusted positional Z-Score; Y = position; color = tier from Top-1% Galáctico to Nivel Bajo.", lang),
            key_finding=tx(f"En el corte activo ({ssn_sel} · {pos_sel}, n={len(sub):,}), hay {n_gal} temporadas Galáctico y {n_est} Estrella balanceadas por posición.", f"In the active slice ({ssn_sel} · {pos_sel}, n={len(sub):,}), there are {n_gal} Galáctico and {n_est} Estrella seasons fairly balanced by position.", lang),
            theme=theme,
            lang=lang,
        )

    with c_r:
        reg_key = pos_sel if pos_sel in ("FW", "MF", "DF", "GK") else "ALL"
        reg_info = cohort_curves.get("regressions_by_position", {}).get(reg_key, {}).get("linear_npxg_xa_vs_npg_a_90", {})
        slope = float(reg_info.get("slope", 0.97))
        intercept = float(reg_info.get("intercept", 0.0))
        r2_val = float(reg_info.get("r2", 0.81))

        render_chart_header(
            conclusion_title=tx(f"Peligro Esperado vs. Real (R² = {r2_val:.2f}) con extremos filtrados por minutos", f"Expected vs. Actual Output (R² = {r2_val:.2f}) with volume-filtered outliers", lang),
            subtitle=tx("Solo etiqueta extremos consolidados (>= 1,800 min o >= 55% del máximo de liga) dentro de su posición.", "Labels only consolidated outliers (>= 1,800 min or >= 55% of league max) within position.", lang),
            kicker=tx("PRODUCCIÓN ESPERADA VS. REAL", "EXPECTED VS. REAL PRODUCTION"),
            theme=theme,
        )
        sc_df = sub if len(sub) <= 3000 else sub.sample(3000, random_state=42)
        sc_df = sc_df.copy()
        sc_df["pt_label"] = sc_df["player_disp"] + " (" + sc_df["season_label"].str[-4:] + ")"
        fig_reg = go.Figure()
        fig_reg.add_trace(
            go.Scatter(
                x=sc_df["npxg_xa_90"],
                y=sc_df["npg_a_90"],
                mode="markers",
                name=tx("Temporadas Calificadas", "Qualified Seasons", lang),
                marker={"size": 6, "color": [BAND_COLORS.get(str(b), theme["primary"]) for b in sc_df[band_col]], "opacity": 0.45},
                text=sc_df["pt_label"],
                hovertemplate="<b>%{text}</b><br>npxG+xA/90: %{x:.2f}<br>npG+A/90: %{y:.2f}<extra></extra>",
            )
        )
        x_max = float(max(sc_df["npxg_xa_90"].max(), 0.2)) if len(sc_df) > 0 else 1.0
        x_line = np.linspace(0.0, x_max, 50)
        fig_reg.add_trace(go.Scatter(x=x_line, y=slope * x_line + intercept, mode="lines", name=f"{tx('Tendencia', 'Trend', lang)} (y={slope:.2f}x{intercept:+.2f})", line={"color": theme["model"], "width": 2.4, "dash": "dash"}))
        add_top5_outlier_labels(
            fig_reg,
            sc_df,
            "npxg_xa_90",
            "npg_a_90",
            "pt_label",
            theme,
            max_labels=5,
            position_col="primary_position",
            minutes_col="minutes",
            min_minutes=1800,
        )
        fig_reg.update_xaxes(title_text="npxG + xA / 90")
        fig_reg.update_yaxes(title_text="npG + Asist. / 90")
        apply_stadium_plotly_layout(fig_reg, theme, height=400)
        st.plotly_chart(fig_reg, width="stretch", theme=None, config=PLOTLY_CONFIG)
        render_chart_guide(
            why_chart=tx("Filtrar los extremos por volumen mínimo (>= 1,800 min) y posición impide que muestras parciales eclipsen a titulares de campaña completa.", "Filtering outliers by consolidated minutes (>= 1,800) and position prevents short-sample bursts from overshadowing full-season stars.", lang),
            what_it_does=tx("Arriba de la línea punteada están quienes anotan/asisten por encima de lo esperado según la calidad de sus ocasiones.", "Points above the dashed trend convert goals and assists above expected chance quality.", lang),
            key_finding=tx(f"En {reg_key}, npxG+xA/90 explica {r2_val*100:.1f}% de la variación en producción real sin penaltis.", f"In {reg_key}, npxG+xA/90 explains {r2_val*100:.1f}% of variance in actual non-penalty output.", lang),
            theme=theme,
            lang=lang,
        )

    tbl_rk_dict: dict[str, Any] = {
        "#": sub_ranked["rank_n"].astype(int),
        tx("Jugador", "Player", lang): sub_ranked["player_disp"].astype(str),
        tx("Temporada", "Season", lang): sub_ranked["season_label"].astype(str),
        tx("Edad", "Age", lang): sub_ranked["age_at_season_peak"],
        "Pos": sub_ranked["primary_position"].astype(str),
        tx("Sub-Arquetipo", "Sub-Archetype", lang): sub_ranked["sub_archetype"].astype(str),
        tx("Poliv.", "Vers.", lang): np.where(sub_ranked["is_versatile"], "Sí" if lang != "en" else "Yes", "—"),
        "Club": sub_ranked["team_name"].astype(str),
        tx("Liga", "League", lang): [format_league_label(c, lang) for c in sub_ranked["league_code"]],
        "Min": sub_ranked["minutes"].astype(int),
    }
    if pos_sel in ("GK", "DF") and "team_ga_90" in sub_ranked.columns:
        tbl_rk_dict[tx("GA Equipo/90", "Team GA/90", lang)] = sub_ranked["team_ga_90"]
        tbl_rk_dict[tx("Valla Inv. (%)", "Clean Sh. (%)", lang)] = sub_ranked["clean_sheet_rate"] * 100.0
    else:
        tbl_rk_dict["npG+A"] = (sub_ranked["np_goals"] + sub_ranked["assists"]).astype(int)
        tbl_rk_dict["npxG+xA/90"] = sub_ranked["npxg_xa_90"]
    tbl_rk_dict[tx("Impacto Temp.", "Season Impact", lang)] = sub_ranked["season_impact_score"]
    tbl_rk_dict["Z-Score /90"] = sub_ranked["opta_adjusted_zscore"]
    tbl_rk_dict[tx("Nivel Posicional", "Positional Tier", lang)] = sub_ranked[band_col].astype(str)
    tbl_rk = pd.DataFrame(tbl_rk_dict)
    render_centered_table(tbl_rk, download_filename=f"ranking_{top_n}.csv", download_key="dl_ranking_v4", theme=theme, lang=lang)
    render_table_legend(
        [
            (tx("Sub-Arquetipo / Poliv.", "Sub-Archetype / Vers.", lang), tx("Rol posicional (GK/DF/MF/FW) con FBRef completo en 2023/24 y óptico en 2014–2025; Poliv. = jugó >=2 demarcaciones reales esa temporada.", "Positional role (GK/DF/MF/FW) with full FBRef in 2023/24 and optical in 2014–2025; Vers. = played >=2 real roles that season.", lang)),
            (tx("Métrica por Rol", "Role-Fair Metric", lang), tx("Para GK/DF se muestran GA Equipo/90 y Valla Invicta (%) en vez de exigir G+A ofensivo crudo.", "GK/DF rankings surface Team GA/90 and Clean Sheet (%) instead of forcing raw offensive G+A.", lang)),
            (tx("Nivel Posicional", "Positional Tier", lang), tx("Calculado estrictamente dentro de (temporada, posición): Top 1% Galáctico, Top 5% Estrella, Top 20% Titular Top.", "Computed strictly within (season, position): Top 1% Galáctico, Top 5% Estrella, Top 20% Titular Top.", lang)),
        ],
        theme=theme,
        lang=lang,
    )


# ---------------------------------------------------------------------------
# View 5: Laboratorio de Leyendas (GOAT)
# ---------------------------------------------------------------------------
def render_view_goat_longevity(
    analytics: dict[str, pd.DataFrame],
    theme: dict[str, str],
    cache_version: str = "v7.6.0",
    lang: str = "es",
) -> None:
    gb = analytics["goat_bench"].copy()
    goat_raw = analytics["goat_goals"].copy()
    goat_raw["comp_category"] = goat_raw["competition"].map(_classify_goat_comp_category)

    render_hero_banner(
        title=tr("v5.hero_title", lang),
        subtitle=tr("v5.hero_sub", lang),
        badges=[
            "2,630 Goles Leyendas",
            tx("Temporada vs. Año Calendario", "Season vs. Calendar Year", lang),
            tx("Rivales Top 5..16–20 + UCL KO", "Top 5..16–20 + UCL Knockouts", lang),
            tx("Solo Clubes Oficiales", "Official Club Comps Only", lang),
        ],
        theme=theme,
    )
    st.caption(f"ℹ️ {tr('v74.v5_club_scope_note', lang)}")

    g_opt_hist = tr("v2.scope_hist", lang)
    g_opt_opt = tr("v2.scope_opt", lang)
    if st.session_state.get("goat_scope_mode") not in (g_opt_hist, g_opt_opt):
        st.session_state["goat_scope_mode"] = g_opt_hist
    goat_scope = st.radio(tr("v2.scope_label", lang), [g_opt_hist, g_opt_opt], horizontal=True, key="goat_scope_mode")

    comp_cat_opts = [
        "Todas las Competiciones",
        "Liga Doméstica (Todas)",
        "UEFA Champions League (Total)",
        "Europa / Conference League",
        "Copas Nacionales",
        "Supercopas y Mundial de Clubes",
        "Otras Copas Continentales (Libertadores / AFC / CONCACAF)",
    ]
    if st.session_state.get("goat_comp_sel") not in comp_cat_opts:
        st.session_state["goat_comp_sel"] = comp_cat_opts[0]
    all_goats = ["Cristiano Ronaldo", "Lionel Messi", "Robert Lewandowski", "Neymar"]

    f1, f2, f3 = st.columns([1.2, 1.2, 1.2])
    with f1:
        gran_lbl = st.radio(
            tx("Agrupación Temporal", "Time Grouping", lang),
            ["Por Temporada (YYYY/YYYY+1)", "Por Año Calendario (YYYY)"],
            horizontal=True,
            key="goat_granularity_sel",
        )
    with f2:
        comp_sel = st.selectbox(tx("Categoría de Competición (Comparable)", "Competition Category (Comparable)", lang), comp_cat_opts, key="goat_comp_sel")
    with f3:
        sel_goats = st.multiselect(tx("Leyendas Principales", "Featured Legends", lang), all_goats, default=all_goats, key="goat_players_ms")

    if not sel_goats:
        sel_goats = all_goats

    if goat_scope == g_opt_hist:
        render_goat_universal_tiers_block(sel_goats, theme, cache_version, lang=lang)

    is_season = gran_lbl.startswith("Por Temporada")
    g_filt = goat_raw[goat_raw["player"].isin(sel_goats)].copy()
    if comp_sel != "Todas las Competiciones":
        g_filt = g_filt[g_filt["comp_category"] == comp_sel]

    # Optional secondary drilldown by raw tournament name (collapsed by default)
    raw_tourn_opts = [tx("Todos los torneos de la categoría", "All tournaments in category", lang)] + sorted(g_filt["competition"].dropna().unique().tolist())
    with st.expander(tx("🔍 Filtro secundario opcional: torneo específico", "🔍 Optional secondary filter: specific tournament", lang), expanded=False):
        sel_raw_tourn = st.selectbox(tx("Torneo específico", "Specific tournament", lang), raw_tourn_opts, key="goat_raw_tourn_sel")
    if sel_raw_tourn != raw_tourn_opts[0]:
        g_filt = g_filt[g_filt["competition"] == sel_raw_tourn]

    period_col = "season_label" if is_season else "calendar_year"
    sort_col = "season_start_year" if is_season else "calendar_year"

    agg_g = (
        g_filt.groupby(["player", sort_col, period_col], as_index=False)
        .agg(goals=("minute", "count"), clutch=("is_clutch_goal", "sum"), opta_w=("opta_league_factor", "sum"))
        .sort_values([sort_col, "player"])
    )
    agg_g["period_str"] = agg_g[period_col].astype(str)

    c_bump, c_str = st.columns(2)
    with c_bump:
        render_chart_header(
            conclusion_title=tx(f"Ranking goleador período a período — {gran_lbl}", f"Period-by-period scoring rank — {gran_lbl}", lang),
            subtitle=tx("Posición relativa (1° arriba = máximo goleador del período).", "Relative position (1st on top = top scorer of the period).", lang),
            kicker=tx("LIDERAZGO GOLEADOR (2002–2026)", "SCORING LEADERSHIP (2002–2026)"),
            theme=theme,
        )
        fig_bump = go.Figure()
        if not agg_g.empty:
            agg_g["rank_p"] = agg_g.groupby("period_str")["goals"].rank(ascending=False, method="min")
            for idx_g, gname in enumerate(sel_goats):
                gsub = agg_g[agg_g["player"] == gname].sort_values(sort_col)
                if gsub.empty:
                    continue
                fig_bump.add_trace(
                    go.Scatter(
                        x=gsub["period_str"],
                        y=gsub["rank_p"],
                        mode="lines+markers",
                        name=gname,
                        line={"color": ARCHETYPE_PALETTE[idx_g % len(ARCHETYPE_PALETTE)], "width": 2.8},
                        marker={"size": 8},
                        customdata=gsub["goals"],
                        hovertemplate="<b>" + gname + "</b> · %{x}<br>#%{y:.0f} (%{customdata} goles)<extra></extra>",
                    )
                )
        fig_bump.update_yaxes(autorange="reversed", dtick=1, title_text=tx("Posición (1° arriba)", "Rank (1st top)", lang))
        fig_bump.update_xaxes(title_text=tx("Temporada", "Season", lang) if is_season else tx("Año Calendario", "Calendar Year", lang))
        apply_stadium_plotly_layout(fig_bump, theme, height=380)
        st.plotly_chart(fig_bump, width="stretch", theme=None, config=PLOTLY_CONFIG)
        render_chart_guide(
            why_chart=tx("Ver el puesto relativo año a año muestra quién lideró cada ciclo y cuánto duró su hegemonía.", "Tracking year-by-year relative rank shows who dominated each era and for how long.", lang),
            what_it_does=tx("Alterna entre Temporada (agosto-mayo) y Año Calendario (enero-diciembre) con los 2,630 goles exactos.", "Switches cleanly between Season and Calendar Year over all 2,630 exact-date goals.", lang),
            key_finding=tx(f"Bajo '{gran_lbl}' ({comp_sel}), Cristiano Ronaldo y Messi se repartieron la cima durante más de una década.", f"Under '{gran_lbl}' ({comp_sel}), Cristiano Ronaldo and Messi traded #1 for over a decade.", lang),
            theme=theme,
            lang=lang,
        )

    with c_str:
        render_chart_header(
            conclusion_title=tx(f"Volumen acumulado de goles — {gran_lbl}", f"Stacked goal volume — {gran_lbl}", lang),
            subtitle=tx("Muestra la amplitud y persistencia goleadora de la era 2002–2026.", "Highlights scoring volume and longevity across 2002–2026.", lang),
            kicker=tx("EVOLUCIÓN DE VOLUMEN GOLEADOR", "GOAL VOLUME TIMELINE"),
            theme=theme,
        )
        fig_st = go.Figure()
        if not agg_g.empty:
            all_periods = agg_g[[sort_col, "period_str"]].drop_duplicates().sort_values(sort_col)["period_str"].tolist()
            piv = agg_g.pivot_table(index="period_str", columns="player", values="goals", fill_value=0).reindex(all_periods)
            for idx_g, gname in enumerate(sel_goats):
                if gname not in piv.columns:
                    continue
                fig_st.add_trace(go.Scatter(x=piv.index.tolist(), y=piv[gname].to_numpy(), mode="lines", stackgroup="one", name=gname, line={"width": 1.2, "color": ARCHETYPE_PALETTE[idx_g % len(ARCHETYPE_PALETTE)]}))
        fig_st.update_xaxes(title_text=tx("Temporada", "Season", lang) if is_season else tx("Año Calendario", "Calendar Year", lang))
        fig_st.update_yaxes(title_text=tx("Goles de Club", "Club Goals", lang))
        apply_stadium_plotly_layout(fig_st, theme, height=380)
        st.plotly_chart(fig_st, width="stretch", theme=None, config=PLOTLY_CONFIG)
        render_chart_guide(
            why_chart=tx("Las áreas apiladas comunican a la vez la producción total de la generación y la cuota de cada figura.", "Stacked areas convey both generational output and each icon's share simultaneously.", lang),
            what_it_does=tx("El grosor de cada franja indica los goles anotados en ese período sin perder ningún gol al cambiar de vista.", "Each band's thickness shows club goals scored with exact conservation across groupings.", lang),
            key_finding=tx("Aclara la diferencia entre temporada y año natural: Messi anotó 79 goles de club en el año 2012 vs. 69 en la temporada 2011/2012.", "Clarifies season vs. calendar year: Messi scored 79 club goals in calendar 2012 vs. 69 in 2011/2012.", lang),
            theme=theme,
            lang=lang,
        )

    p99_df = gb[gb["granularity"] == "cohort_p99_season"].sort_values("period_year")
    render_chart_header(
        conclusion_title=tx("¿Es hoy más exigente entrar al Top 1% de Europa? Evolución anual del umbral P99", "Is Top-1% Europe harder today? Annual Top-1% threshold trend", lang),
        subtitle=tx("Muestra cómo subió la exigencia del 1% superior en las 5 grandes ligas desde 2014/15.", "Tracks how the Top-1% bar evolved across Europe's Top-5 leagues since 2014/15.", lang),
        kicker=tx("EXIGENCIA DEL TOP 1% POR TEMPORADA", "ANNUAL TOP-1% THRESHOLD"),
        theme=theme,
    )
    fig_p99 = go.Figure()
    fig_p99.add_trace(
        go.Scatter(
            x=p99_df["period_label"],
            y=p99_df["cohort_p99_weighted_score"],
            mode="lines+markers+text",
            text=[f"{v:.2f}" for v in p99_df["cohort_p99_weighted_score"]],
            textposition="top center",
            name=tx("Corte Top 1% (Score)", "Top 1% Cutoff (Score)", lang),
            line={"color": theme["model"], "width": 2.8},
            marker={"size": 9},
        )
    )
    fig_p99.add_trace(
        go.Scatter(
            x=p99_df["period_label"],
            y=p99_df["cohort_p99_zscore"],
            mode="lines+markers",
            name=tx("Corte Top 1% (Z-Score)", "Top 1% Cutoff (Z-Score)", lang),
            line={"color": theme["primary"], "width": 2.2, "dash": "dash"},
            marker={"size": 7},
        )
    )
    fig_p99.update_xaxes(title_text=tx("Temporada", "Season", lang))
    fig_p99.update_yaxes(title_text=tx("Umbral Top 1% (P99)", "Top 1% Threshold (P99)", lang))
    apply_stadium_plotly_layout(fig_p99, theme, height=360)
    st.plotly_chart(fig_p99, width="stretch", theme=None, config=PLOTLY_CONFIG)
    render_chart_guide(
        why_chart=tx("Seguir el umbral Top 1% año a año evita comparar goles crudos de eras distintas sin considerar el nivel medio de la élite.", "Tracking the Top-1% threshold annually prevents unfair raw-goal comparisons across different eras.", lang),
        what_it_does=tx("Compara el corte necesario para entrar al 1% superior de Europa en Score ponderado (dorado) y Z-Score (verde).", "Compares the cutoff needed to enter Europe's Top 1% in Weighted Score (gold) and Z-Score (green).", lang),
        key_finding=tx("El listón del Top 1% creció +17.0% entre 2014/15 (3.43) y 2024/25 (4.01).", "The Top-1% bar rose +17.0% from 2014/15 (3.43) to 2024/25 (4.01).", lang),
        theme=theme,
        lang=lang,
        simple_md=tx(
            "Esta tabla final distingue **dinastías sostenidas (10+ años en la cima)** de **picos brillantes pero cortos**, separando siempre temporada y año calendario.",
            "The table below separates **10+ year dynasties** from **short bright peaks**, always keeping season and calendar year distinct.",
            lang,
        ),
        tech_md=tx(
            "Conservación exacta (`diff = 0`) sobre `2,630` goles oficiales con fecha real, combinando racha galáctica consecutiva y pico de 3 años.",
            "Exact conservation (`diff = 0`) across `2,630` dated club goals combining consecutive galactic streaks and 3-year peak intensity.",
            lang,
        ),
    )

    pan = gb[gb["granularity"] == "season"].drop_duplicates(subset=["player_id"]).sort_values("longevity_dominance_score", ascending=False)
    tbl_pan = pd.DataFrame(
        {
            tx("Leyenda", "Legend", lang): pan["player"].astype(str),
            tx("Índice Longevidad", "Longevity Score", lang): pan["longevity_dominance_score"],
            tx("Racha Galáctica", "Galactic Streak", lang): pan["consecutive_galactic_seasons"].astype(int),
            tx("Años Élite", "Elite Years", lang): pan["longevity_elite_years"].astype(int),
            tx("Pico 3 Años (Z)", "3-Yr Peak (Z)", lang): pan["peak_3yr_intensity"],
            tx("Pico Temporada", "Season Peak", lang): pan["peak_season_goals"].astype(int).astype(str) + " (" + pan["peak_season_label"].astype(str) + ")",
            tx("Pico Año Cal.", "Calendar Peak", lang): pan["peak_calendar_year_goals"].astype(int).astype(str) + " (" + pan["peak_calendar_year_label"].astype(str) + ")",
            tx("Perfil de Dominio", "Dominance Profile", lang): pan["dominance_archetype"].astype(str),
        }
    )
    render_centered_table(tbl_pan, max_chars=36, download_filename="goat_longevity_pantheon.csv", download_key="dl_goat_pan", theme=theme, lang=lang)
    render_table_legend(
        [
            (tx("Racha Galáctica", "Galactic Streak", lang), tx("Máximo de temporadas seguidas en nivel Galáctico o >=25 goles.", "Longest consecutive run at Galáctico level or >=25 club goals.", lang)),
            (tx("Pico 3 Años (Z)", "3-Yr Peak (Z)", lang), tx("Promedio de las 3 mejores temporadas en Z-Score ajustado.", "Average of the 3 best seasons in adjusted Z-Score.", lang)),
        ],
        theme=theme,
        lang=lang,
    )

    # Lazy Block: Comparative High-Pressure Penalties (In-Play vs. Shootout, strict Beta-Binomial)
    pen_df = load_penalties_pressure_lazy(cache_version)
    if not pen_df.empty:
        st.markdown("---")
        st.markdown(f"### 🎯 {tr('v74.v5_pen_title', lang)}")
        goat_pen_rows = []
        for gname in sel_goats:
            prow = match_player_penalties_row(pen_df, None, gname)
            if prow is None:
                continue
            in_att = int(prow.get("in_play_attempts") or 0)
            in_sc = int(prow.get("in_play_scored") or 0)
            so_att = int(prow.get("shootout_attempts") or 0)
            so_sc = int(prow.get("shootout_scored") or 0)
            hp_att = int(prow.get("high_pressure_total_attempts") or 0)
            hp_sc = int(prow.get("high_pressure_total_scored") or 0)
            ci_lo = _safe_float(prow.get("in_play_ci90_lo"), float("nan")) * 100.0
            ci_hi = _safe_float(prow.get("in_play_ci90_hi"), float("nan")) * 100.0
            ci_s = f"[{ci_lo:.1f}%–{ci_hi:.1f}%]" if (np.isfinite(ci_lo) and np.isfinite(ci_hi) and in_att > 0) else "—"
            goat_pen_rows.append(
                {
                    tx("Leyenda", "Legend", lang): gname,
                    tx("In-Play (G/Int)", "In-Play (S/Att)", lang): f"{in_sc} / {in_att}",
                    tx("In-Play EB (%)", "In-Play EB (%)", lang): _safe_float(prow.get("in_play_bayes_conv"), float("nan")) * 100.0 if in_att > 0 else float("nan"),
                    tx("IC 90% In-Play", "In-Play 90% CI", lang): ci_s,
                    tx("Shootout KO (G/Int)", "KO Shootout (S/Att)", lang): f"{so_sc} / {so_att}",
                    tx("Shootout EB (%)", "Shootout EB (%)", lang): _safe_float(prow.get("shootout_bayes_conv"), float("nan")) * 100.0 if so_att > 0 else float("nan"),
                    tx("Alta Presión Total", "Total High-Pressure", lang): f"{hp_sc} / {hp_att}",
                    tx("Alta Presión EB (%)", "High-Pressure EB (%)", lang): _safe_float(prow.get("high_pressure_total_bayes_conv"), float("nan")) * 100.0 if hp_att > 0 else float("nan"),
                }
            )
        if goat_pen_rows:
            render_centered_table(
                pd.DataFrame(goat_pen_rows),
                max_chars=36,
                download_filename="goat_high_pressure_penalties.csv",
                download_key="dl_goat_penalties_v74",
                theme=theme,
                lang=lang,
            )
            render_table_legend(
                [
                    ("Prior Empírico", tx("Beta-Binomial: p0 = 0.810 (In-Play), p0 = 0.741 (Shootout), con tope conservador M = 120 (MoM sin tope: 440.1 In-Play / 238.9 Shootout). Misma vara para todos los jugadores.", "Beta-Binomial: p0 = 0.810 (In-Play), p0 = 0.741 (Shootout), conservative cap M = 120 (uncapped MoM: 440.1 In-Play / 238.9 Shootout). Identical yardstick across all players.", lang)),
                    (tx("Cobertura Temporal", "Time Scope", lang), tx("In-Play deduplicado cubre Top-5 óptico 2014–2025 (2014–2022 para CR7/Messi en Europa) vs. hechos universales 2002–2025; tandas KO separadas de npG/npxG.", "Deduplicated In-Play covers Top-5 optical 2014–2025 (2014–2022 in Europe for CR7/Messi) vs. 2002–2025 universal facts; KO shootouts strictly separated from npG/npxG.", lang)),
                ],
                theme=theme,
                lang=lang,
            )

    # Collapsed Lazy Block (V5): Tactical Comparison (Role Drift, Pitch Thirds & Top Teammate Synergy)
    goat_uid_map = {
        "Cristiano Ronaldo": 2371,
        "Lionel Messi": 2097,
        "Robert Lewandowski": 227,
        "Neymar": 2099,
    }
    dz_all = analytics.get("duel_zones", pd.DataFrame())
    sel_uids = tuple(goat_uid_map[g] for g in sel_goats if g in goat_uid_map)
    if sel_uids:
        with st.expander(tr("v74.v5_tactical_expander", lang), expanded=False):
            _, _, _, syn_all = load_universal_player_slice(sel_uids, cache_version)
            tac_rows = []
            for gname in sel_goats:
                uid = goat_uid_map.get(gname)
                if uid is None:
                    continue
                rd_g = load_role_drift_player_lazy(uid, cache_version)
                rd_g = rd_g[rd_g["minutes"] >= 450] if not rd_g.empty else rd_g
                fin_span = (
                    f"{float(rd_g['finish_share'].iloc[0])*100:.0f}% → {float(rd_g['finish_share'].iloc[-1])*100:.0f}%"
                    if len(rd_g) >= 2
                    else "—"
                )
                dist_span = (
                    f"{float(rd_g['avg_shot_dist_m'].iloc[0]):.1f}m → {float(rd_g['avg_shot_dist_m'].iloc[-1]):.1f}m"
                    if (len(rd_g) >= 2 and rd_g["avg_shot_dist_m"].notna().all())
                    else "—"
                )
                dz_g = dz_all[dz_all["understat_player_id"] == uid] if not dz_all.empty else pd.DataFrame()
                att_3 = f"{float(dz_g['att_third_share'].iloc[0])*100:.1f}%" if not dz_g.empty else "—"
                box_sh = f"{float(dz_g['box_touch_share'].iloc[0])*100:.1f}%" if not dz_g.empty else "—"
                syn_g = syn_all[syn_all["player_id"] == f"US_{uid}"] if not syn_all.empty else pd.DataFrame()
                top_soc = str(syn_g["top5_partners"].iloc[0])[:38] if (not syn_g.empty and "top5_partners" in syn_g.columns) else "—"
                tac_rows.append(
                    {
                        tx("Leyenda", "Legend", lang): gname,
                        tx("Cuota Remate (Inicio→Fin)", "Finish Share (Start→End)", lang): fin_span,
                        tx("Dist. Tiro (Inicio→Fin)", "Shot Dist (Start→End)", lang): dist_span,
                        tx("Último Tercio (%)", "Attacking 3rd (%)", lang): att_3,
                        tx("Toques Área (%)", "Box Touches (%)", lang): box_sh,
                        tx("Ecosistema Socios (Reciente)", "Top Partners (Recent)", lang): top_soc,
                    }
                )
            if tac_rows:
                render_centered_table(
                    pd.DataFrame(tac_rows),
                    max_chars=40,
                    download_filename="goat_tactical_comparison_v75.csv",
                    download_key="dl_goat_tac_v75",
                    theme=theme,
                    lang=lang,
                )
                render_table_legend(
                    [
                        (tx("Cuota Remate", "Finish Share", lang), tx("npxG / (npxG + xA) en ligas Top-5 ópticas (2014–2025; sin imputar pre-2014 ni ligas fuera de Top-5).", "npxG / (npxG + xA) across Top-5 optical seasons (2014–2025; no pre-2014 or non-Top-5 extrapolation).", lang)),
                        (tx("Último Tercio / Socios", "Attacking 3rd / Partners", lang), tx("Reutilizado bajo demanda desde player_duel_zones_360 y player_teammate_synergy_360.", "Loaded on-demand from player_duel_zones_360 and player_teammate_synergy_360.", lang)),
                    ],
                    theme=theme,
                    lang=lang,
                )


# ---------------------------------------------------------------------------
# View 6: Buscador de Gemelos Tácticos (KNN — 100% Jugadores, Default: CR7)
# ---------------------------------------------------------------------------
def render_view_clustering_ml(
    analytics: dict[str, pd.DataFrame],
    summaries: dict[str, Any],
    theme: dict[str, str],
    lang: str = "es",
    cache_version: str = "v7.6.0",
) -> None:
    ps = analytics["player_seasons"].copy()
    ps["player_disp"] = ps["player"].replace(DISPLAY_NAME_MAP)
    qual = ps[ps["is_zscore_qualified"]].copy()
    p14 = summaries.get("p14", {})

    render_hero_banner(
        title=tr("v6.hero_title", lang),
        subtitle=tr("v6.hero_sub", lang),
        badges=[
            tx("19,244 Jugador-Temporadas", "19,244 Player-Seasons", lang),
            tx("15 Perfiles Tácticos por Posición", "15 Positional Tactical Profiles", lang),
            tx("Buscador KNN + Triángulo de Rol", "KNN Twin Finder + Role Triangle", lang),
        ],
        theme=theme,
    )

    f1, f2 = st.columns(2)
    with f1:
        pos_f = st.selectbox(tx("Grupo Posicional", "Position Group", lang), ["FW", "MF", "DF", "GK"], key="cl_pos_sel")
    with f2:
        proj_sel = st.selectbox(tx("Vista del Mapa", "Map Projection", lang), ["UMAP 2D", "PCA 2D", "Cubo 3D (UMAP)"], key="cl_proj_sel")

    df_cl = qual[qual["primary_position"] == pos_f].copy()
    df_cl["item_lbl"] = df_cl["player_disp"] + " (" + df_cl["season_label"] + " · " + df_cl["team_name"] + ")"
    m_info = p14.get("step2_player_embeddings_clustering", {}).get("by_position", {}).get(pos_f, {})

    sil_v = float(m_info.get("silhouette_scaled_features", 0.23))
    ch_v = float(m_info.get("calinski_harabasz_scaled_features", 800.0))
    pca_var = float(m_info.get("pca_cumulative_variance", 0.72)) * 100.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(tx("Temporadas Analizadas", "Seasons Analyzed", lang), f"{len(df_cl):,}", f"{df_cl['cluster_label'].nunique()} {tx('perfiles tácticos', 'tactical styles', lang)}", "primary", theme=theme)
    with k2:
        render_kpi_card(tx("Cohesión de Grupos", "Cluster Cohesion", lang), f"{sil_v:.2f}", tx("Índice Silhouette (>0.15)", "Silhouette Score (>0.15)", lang), "home", theme=theme)
    with k3:
        render_kpi_card(tx("Separación entre Perfiles", "Profile Separation", lang), f"{ch_v:,.0f}", "Calinski-Harabasz", "model", theme=theme)
    with k4:
        render_kpi_card(tx("Información en 2 Ejes", "2D Variance Captured", lang), f"{pca_var:.1f}%", tx("Proyección lineal PCA", "Linear PCA projection", lang), "away", theme=theme)

    sorted_items = df_cl.sort_values("opta_adjusted_zscore", ascending=False)["item_lbl"].tolist()[:600]
    default_knn = _find_label(sorted_items, "Cristiano Ronaldo", 0) if pos_f == "FW" else sorted_items[0]
    if st.session_state.get("cl_knn_target") not in sorted_items:
        st.session_state["cl_knn_target"] = default_knn
    target_item = st.selectbox(
        tx("🔍 Selecciona un jugador para encontrar sus 8 gemelos tácticos más cercanos:", "🔍 Select a player to find their 8 closest tactical twins:", lang),
        sorted_items,
        key="cl_knn_target",
    )
    t_row = df_cl[df_cl["item_lbl"] == target_item].iloc[0]

    # Surface current club for stars now playing outside Top-5 EU (e.g., CR7 Al-Nassr, Messi Inter Miami)
    _stars_path = _ROOT_DIR / "data" / "processed" / "live_stars_tracker_2627.parquet"
    if _stars_path.exists():
        _ls_df = pd.read_parquet(_stars_path, columns=["player_name", "club", "league_code"])
        _p_hit = _ls_df[_ls_df["player_name"].astype(str).str.lower() == str(t_row["player_disp"]).strip().lower()]
        if not _p_hit.empty:
            _cur_club = str(_p_hit.iloc[0]["club"])
            _cur_lg = str(_p_hit.iloc[0]["league_code"])
            if _cur_lg not in {"E0", "SP1", "D1", "I1", "F1"} or _cur_club.lower() != str(t_row["team_name"]).strip().lower():
                _ksa_extra = ""
                if "cristiano ronaldo" in str(t_row["player_disp"]).strip().lower():
                    _cr7_df = load_cr7_al_nassr_lazy(cache_version)
                    if not _cr7_df.empty:
                        _cs = _cr7_df[_cr7_df["record_type"].astype(str) == "season_summary"]
                        if not _cs.empty:
                            _ksa_extra = tx(
                                f" Acumulado real en Al-Nassr (2022/23–2026/27 · Bzzoiro v2): {int(_cs['matches_played'].sum())} PJ, {int(_cs['goals'].sum())} G, {int(_cs['assists'].sum())} A y {float(_cs['xg'].dropna().sum()):.2f} xG reales (2025/26–2026/27).",
                                f" Real Al-Nassr cumulative tally (2022/23–2026/27 · Bzzoiro v2): {int(_cs['matches_played'].sum())} MP, {int(_cs['goals'].sum())} G, {int(_cs['assists'].sum())} A, and {float(_cs['xg'].dropna().sum()):.2f} real xG (2025/26–2026/27).",
                                lang,
                            )
                render_callout_box(
                    tx(
                        f"Club Actual 2026/27: {_cur_club} ({format_league_label(_cur_lg, lang)})",
                        f"Current 2026/27 Club: {_cur_club} ({format_league_label(_cur_lg, lang)})",
                        lang,
                    ),
                    tx(
                        f"Perfil óptico analizado en el mapa KNN: {t_row['season_label']} ({t_row['team_name']} · {format_league_label(t_row['league_code'], lang)}). Los modelos espaciales UMAP/KNN usan el vector óptico comparable Top-5 europeo más la referencia actual en KSA.{_ksa_extra}",
                        f"Optical profile analyzed in KNN map: {t_row['season_label']} ({t_row['team_name']} · {format_league_label(t_row['league_code'], lang)}). Spatial UMAP/KNN models use the comparable Top-5 European optical vector alongside the current KSA reference.{_ksa_extra}",
                        lang,
                    ),
                    tone="accent",
                    theme=theme,
                )

    dist = np.sqrt(
        (df_cl["umap_x"].to_numpy() - float(t_row["umap_x"])) ** 2
        + (df_cl["umap_y"].to_numpy() - float(t_row["umap_y"])) ** 2
        + (df_cl["umap_z"].to_numpy() - float(t_row["umap_z"])) ** 2
    )
    df_cl["knn_dist"] = dist
    knn_df = df_cl[df_cl["item_lbl"] != target_item].sort_values("knn_dist").head(8)

    render_chart_header(
        conclusion_title=tx(f"Mapa de similitud táctica ({proj_sel} · {pos_f}): gemelos de {target_item[:36]}", f"Tactical similarity map ({proj_sel} · {pos_f}): twins of {target_item[:36]}", lang),
        subtitle=tx(f"Estrella dorada = jugador elegido ({t_row['cluster_label']}); diamantes = sus 8 perfiles más parecidos.", f"Gold star = selected player ({t_row['cluster_label']}); diamonds = 8 closest tactical twins.", lang),
        kicker=tx("MAPA DE GEMELOS TÁCTICOS (KNN)", "TACTICAL TWIN MAP (KNN)"),
        theme=theme,
    )
    plot_df = df_cl if len(df_cl) <= 2500 else df_cl.sample(2500, random_state=42)
    fig_emb = go.Figure()
    cl_labels = sorted(df_cl["cluster_label"].unique().tolist())
    x_col = "pca_x" if "PCA" in proj_sel else "umap_x"
    y_col = "pca_y" if "PCA" in proj_sel else "umap_y"

    for i_c, cl in enumerate(cl_labels):
        csub = plot_df[plot_df["cluster_label"] == cl]
        clr = ARCHETYPE_PALETTE[i_c % len(ARCHETYPE_PALETTE)]
        if "3D" in proj_sel:
            fig_emb.add_trace(go.Scatter3d(x=csub["umap_x"], y=csub["umap_y"], z=csub["umap_z"], mode="markers", name=cl, marker={"size": 3.5, "color": clr, "opacity": 0.45}, text=csub["item_lbl"], hovertemplate="<b>%{text}</b><br>" + cl + "<extra></extra>"))
        else:
            fig_emb.add_trace(go.Scatter(x=csub[x_col], y=csub[y_col], mode="markers", name=cl, marker={"size": 6, "color": clr, "opacity": 0.42}, text=csub["item_lbl"], hovertemplate="<b>%{text}</b><br>" + cl + "<extra></extra>"))

    if "3D" in proj_sel:
        fig_emb.add_trace(go.Scatter3d(x=[_safe_float(t_row["umap_x"])], y=[_safe_float(t_row["umap_y"])], z=[_safe_float(t_row["umap_z"])], mode="markers", name=tx("Jugador Elegido", "Selected Player", lang), marker={"size": 9, "color": theme["model"], "symbol": "diamond"}, text=[target_item]))
        fig_emb.update_layout(scene={"xaxis": {"title": "Eje 1"}, "yaxis": {"title": "Eje 2"}, "zaxis": {"title": "Eje 3"}})
    else:
        fig_emb.add_trace(go.Scatter(x=knn_df[x_col], y=knn_df[y_col], mode="markers", name=tx("Top-8 Gemelos", "Top-8 Twins", lang), marker={"size": 10, "color": theme["accent"], "symbol": "diamond"}, text=knn_df["item_lbl"]))
        fig_emb.add_trace(go.Scatter(x=[_safe_float(t_row[x_col])], y=[_safe_float(t_row[y_col])], mode="markers", name=tx("Jugador Elegido", "Selected Player", lang), marker={"size": 14, "color": theme["model"], "symbol": "star"}, text=[target_item]))
        add_top5_outlier_labels(fig_emb, plot_df, x_col, y_col, "item_lbl", theme, max_labels=5, minutes_col="minutes", min_minutes=1800)
        fig_emb.update_xaxes(title_text=x_col.upper())
        fig_emb.update_yaxes(title_text=y_col.upper())
    apply_stadium_plotly_layout(fig_emb, theme, height=440)
    st.plotly_chart(fig_emb, width="stretch", theme=None, config=PLOTLY_CONFIG)
    render_chart_guide(
        why_chart=tx("Agrupar jugadores por cercanía estadística permite descubrir reemplazos de fichaje de estilo equivalente aunque jueguen en otra liga.", "Grouping players by statistical proximity uncovers like-for-like transfer replacements across leagues.", lang),
        what_it_does=tx("Dos puntos cercanos comparten volumen de tiro, pase clave y participación; la estrella marca al jugador elegido y los diamantes sus 8 gemelos.", "Nearby dots share shooting, creativity and buildup patterns; the gold star marks your player and diamonds mark their 8 closest twins.", lang),
        key_finding=tx(f"En {pos_f}, los {df_cl['cluster_label'].nunique()} estilos alcanzan cohesión Silhouette={sil_v:.2f}; el perfil más cercano a {target_item[:28]} es {knn_df.iloc[0]['item_lbl']}.", f"In {pos_f}, the {df_cl['cluster_label'].nunique()} styles achieve Silhouette={sil_v:.2f}; closest twin to {target_item[:28]} is {knn_df.iloc[0]['item_lbl']}.", lang),
        theme=theme,
        lang=lang,
        simple_md=tx(
            "Cuanto más cerca aparecen dos futbolistas en este mapa, **más parecido juegan en el campo**. Es una herramienta directa para scouting de reemplazos.",
            "The closer two players appear on this map, the **more similarly they play on the pitch**. Ideal for scouting replacements.",
            lang,
        ),
        tech_md=tx(
            "Proyecciones `UMAP (3D)` y `PCA (2D)` precalculadas offline tras `StandardScaler` por posición (`< 50 ms` de respuesta interactiva).",
            "`UMAP (3D)` and `PCA (2D)` projections precomputed offline after positional `StandardScaler` (`< 50 ms` query time).",
            lang,
        ),
        latex_formula=r"d_{\text{KNN}}(i,j) = \sqrt{(x_i-x_j)^2 + (y_i-y_j)^2 + (z_i-z_j)^2}",
    )

    # Chart 2: Attacking Role Triangle (formerly Ternary Plot) + Top-8 KNN Table
    col_ter, col_knn = st.columns([1.2, 1.0])
    with col_ter:
        render_chart_header(
            conclusion_title=tx("Triángulo de Rol Ofensivo: Remate (npxG) vs. Asistencia (xA) vs. Construcción (xGBuildup)", "Attacking Role Triangle: Finishing (npxG) vs. Creation (xA) vs. Buildup", lang),
            subtitle=tx("Reparto al 100% de cómo aporta cada futbolista al ataque de su equipo.", "100% breakdown of how each player contributes to team attack.", lang),
            kicker=tx("TRIÁNGULO DE ROL OFENSIVO", "ATTACKING ROLE TRIANGLE"),
            theme=theme,
        )
        t_src = qual[qual["primary_position"].isin(["FW", "MF", "DF"])].copy()
        tot_off = (t_src["npxg_90"] + t_src["xa_90"] + t_src["xg_buildup_90"]).clip(lower=1e-4)
        t_src["pct_fin"] = (t_src["npxg_90"] / tot_off) * 100.0
        t_src["pct_cre"] = (t_src["xa_90"] / tot_off) * 100.0
        t_src["pct_bui"] = (t_src["xg_buildup_90"] / tot_off) * 100.0
        t_samp = t_src.sample(min(1200, len(t_src)), random_state=42)

        fig_ter = go.Figure()
        for p_k, clr in [("FW", theme["danger"]), ("MF", theme["model"]), ("DF", theme["away"])]:
            psub = t_samp[t_samp["primary_position"] == p_k]
            fig_ter.add_trace(
                go.Scatterternary(
                    a=psub["pct_fin"],
                    b=psub["pct_cre"],
                    c=psub["pct_bui"],
                    mode="markers",
                    name=p_k,
                    marker={"size": 6, "color": clr, "opacity": 0.55},
                    text=psub["player_disp"] + " (" + psub["season_label"] + ")",
                    hovertemplate="<b>%{text}</b><br>Remate: %{a:.1f}%<br>Creación: %{b:.1f}%<br>Construcción: %{c:.1f}%<extra></extra>",
                )
            )
        fig_ter.update_layout(
            ternary={
                "sum": 100,
                "aaxis": {"title": tx("Remate (npxG)", "Finishing (npxG)", lang)},
                "baxis": {"title": tx("Asistencia (xA)", "Creation (xA)", lang)},
                "caxis": {"title": tx("Construcción", "Buildup", lang)},
            }
        )
        apply_stadium_plotly_layout(fig_ter, theme, height=400)
        st.plotly_chart(fig_ter, width="stretch", theme=None, config=PLOTLY_CONFIG)
        render_chart_guide(
            why_chart=tx("Un triángulo de composición muestra en un solo plano si un futbolista vive del gol, del último pase o de iniciar jugadas.", "A role triangle shows in one view whether a player thrives on finishing, final passes, or buildup.", lang),
            what_it_does=tx("Cada esquina representa 100% de Remate, Asistencia o Construcción; el color diferencia delanteros (rojo), medios (dorado) y defensas (azul).", "Each corner represents 100% Finishing, Creation, or Buildup; colors distinguish FW (red), MF (gold), and DF (blue).", lang),
            key_finding=tx("Distingue de inmediato rematadores de área (arriba), organizadores de base (abajo derecha) y mediapuntas completos (centro).", "Cleanly separates box strikers (top), deep organizers (bottom-right), and hybrid playmakers (center).", lang),
            theme=theme,
            lang=lang,
        )

    with col_knn:
        render_chart_header(
            conclusion_title=tx(f"Top-8 Gemelos Tácticos de {target_item[:34]}", f"Top-8 Tactical Twins of {target_item[:34]}", lang),
            subtitle=tx("Ordenados de mayor a menor similitud táctica.", "Ranked from highest to lowest tactical similarity.", lang),
            kicker=tx("PERFILES MÁS PARECIDOS", "CLOSEST MATCHES"),
            theme=theme,
        )
        sim_score = np.clip(100.0 / (1.0 + knn_df["knn_dist"].to_numpy()), 0.0, 100.0)
        knn_tbl = pd.DataFrame(
            {
                tx("Jugador Gemelo", "Twin Profile", lang): knn_df["item_lbl"].astype(str),
                tx("Estilo", "Style", lang): knn_df["cluster_label"].astype(str),
                tx("Similitud (%)", "Similarity (%)", lang): sim_score,
            }
        )
        render_centered_table(knn_tbl, max_chars=34, download_filename="knn_twins.csv", download_key="dl_knn_twins", theme=theme, lang=lang)
        render_table_legend(
            [(tx("Similitud (%)", "Similarity (%)", lang), tx("Índice 0–100 basado en la cercanía estadística de rol en 3 dimensiones.", "0–100 index derived from statistical role proximity in 3D.", lang))],
            theme=theme,
            lang=lang,
        )


# ---------------------------------------------------------------------------
# View 8: Desarrollo Juvenil y Curvas de Edad (Default joven: Lamine Yamal)
# ---------------------------------------------------------------------------
def render_view_youth_development(
    analytics: dict[str, pd.DataFrame],
    cohort_curves: dict[str, Any],
    theme: dict[str, str],
    lang: str = "es",
) -> None:
    yd = analytics["youth_dev"].copy()
    lift = analytics["dev_lift"].copy()
    ps = analytics["player_seasons"].copy()
    ps["player_disp"] = ps["player"].replace(DISPLAY_NAME_MAP)

    render_hero_banner(
        title=tr("v8.hero_title", lang),
        subtitle=tr("v8.hero_sub", lang),
        badges=[
            tx("Curvas de Edad 17–38 años", "Aging Curves Ages 17–38", lang),
            tx("Referencia Juvenil: Lamine Yamal", "Youth Spotlight: Lamine Yamal", lang),
            tx("57 Clubes + 5 Ligas Formadoras", "57 Clubs + 5 Youth Leagues", lang),
        ],
        theme=theme,
    )
    st.caption(
        tx(
            "🔗 **Relación V8 ↔ V12:** Esta vista (**V8**) estudia **cohortes históricas de 10 años** (curvas de edad y clubes formadores); la vista **V12 (Radar Sub-23)** aplica ese aprendizaje al **scouting activo de promesas Sub-23 actuales (<= 23.0 años)**.",
            "🔗 **V8 ↔ V12 Link:** This view (**V8**) studies **10-year historical cohorts** (aging curves & academy lift); **V12 (U-23 Radar)** applies those learnings to **live active U-23 scouting (<= 23.0 yrs today)**.",
            lang,
        )
    )

    # Young players selector with Lamine Yamal default!
    u21_pool = (
        ps[(ps["age_at_season_peak"].notna()) & (ps["age_at_season_peak"] <= 23.0) & (ps["minutes"] >= 600)]
        .groupby(["player_id", "player_disp"], as_index=False)["opta_adjusted_zscore"]
        .max()
        .sort_values("opta_adjusted_zscore", ascending=False)
    )
    youth_opts = u21_pool["player_disp"].head(250).tolist()
    if "Lamine Yamal" not in youth_opts and (ps["player_disp"] == "Lamine Yamal").any():
        youth_opts.insert(0, "Lamine Yamal")
    if "youth_player_sel" not in st.session_state or st.session_state["youth_player_sel"] not in youth_opts:
        st.session_state["youth_player_sel"] = _find_label(youth_opts, "Lamine Yamal", 0)

    c1, c2, c3, c4 = st.columns([1.2, 0.9, 1.0, 1.3])
    with c1:
        sel_youth = st.selectbox(tx("Joven Destacado en Curva", "Spotlight Young Player", lang), youth_opts, key="youth_player_sel")
    with c2:
        pos_age = st.selectbox(tx("Posición", "Position", lang), ["ALL", "FW", "MF", "DF", "GK"], key="youth_pos_sel")
    with c3:
        metric_age = st.selectbox(tx("Métrica", "Metric", lang), ["opta_adjusted_zscore", "npxg_xa_90"], key="youth_metric_sel")
    with c4:
        arch_sel = st.selectbox(
            tx("Tipo de Evolución Sub-21", "U-21 Trajectory Type", lang),
            ["Consolidado Élite (Sustained Prime)", "Crecimiento Progresivo", "Chispazo (One-Season Wonder)", "Estancamiento / Declive"],
            key="youth_arch_sel",
        )

    # Chart 1: Aging Curve with P25-P75 band + Log-Linear regression + Lamine Yamal (100% Full Width)
    curve_rows = cohort_curves.get("cohort_curves_by_position", {}).get(pos_age, {}).get(metric_age, [])
    cdf = pd.DataFrame(curve_rows)
    reg_key = "logarithmic_age_curve_zscore" if metric_age == "opta_adjusted_zscore" else "logarithmic_age_curve_npxg_xa_90"
    lreg = cohort_curves.get("regressions_by_position", {}).get(pos_age, {}).get(reg_key, {})
    peak_lbl = f"{tx('Pico medio', 'Typical peak', lang)}: {lreg['implied_peak_age']} {tx('años', 'yrs', lang)}" if lreg.get("implied_peak_age") else tx("Tendencia por edad", "Aging trend", lang)

    render_chart_header(
        conclusion_title=tx(f"Curva de evolución por edad ({pos_age}) con {sel_youth} y trayectorias Sub-21", f"Positional aging curve ({pos_age}) featuring {sel_youth} & U-21 peers", lang),
        subtitle=f"{peak_lbl} · {tx('Franja verde = rango habitual (P25–P75) · Estrella dorada =', 'Green band = typical range (P25–P75) · Gold star =', lang)} {sel_youth}.",
        kicker=tx("CURVAS DE EDAD (17–38 AÑOS)", "AGING CURVES (AGES 17–38)"),
        theme=theme,
    )
    fig_age = go.Figure()
    if not cdf.empty:
        p75_s = cdf["P75"].rolling(3, center=True, min_periods=1).mean()
        p25_s = cdf["P25"].rolling(3, center=True, min_periods=1).mean()
        p50_s = cdf["P50"].rolling(3, center=True, min_periods=1).mean()

        fig_age.add_trace(go.Scatter(x=cdf["age"], y=p75_s, mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"))
        fig_age.add_trace(go.Scatter(x=cdf["age"], y=p25_s, mode="lines", fill="tonexty", fillcolor="rgba(16, 185, 129, 0.16)", line={"width": 0}, name=tx("Rango Habitual P25–P75", "Typical Range P25–P75", lang)))
        fig_age.add_trace(go.Scatter(x=cdf["age"], y=p50_s, mode="lines", name=tx("Mediana P50", "Median P50", lang), line={"color": theme["primary"], "width": 2.4}))
        if lreg:
            ag_x = np.linspace(17.0, 38.0, 60)
            ag_y = _safe_float(lreg.get("a"), 0.0) + _safe_float(lreg.get("b_ln_age"), 0.0) * np.log(ag_x) + _safe_float(lreg.get("c_age"), 0.0) * ag_x
            fig_age.add_trace(go.Scatter(x=ag_x, y=ag_y, mode="lines", name=tx("Curva Esperada por Edad", "Expected Age Curve", lang), line={"color": theme["text_secondary"], "width": 2.0, "dash": "dash"}))

    # Highlight selected young player (default: Lamine Yamal)
    yp_tr = ps[(ps["player_disp"] == sel_youth) & (ps[metric_age].notna()) & (ps["minutes"] >= 450)].sort_values("age_at_season_peak")
    if not yp_tr.empty:
        fig_age.add_trace(
            go.Scatter(
                x=yp_tr["age_at_season_peak"],
                y=yp_tr[metric_age],
                mode="lines+markers+text",
                text=[f"{s[-4:]}" for s in yp_tr["season_label"].astype(str)],
                textposition="top center",
                name=f"⭐ {sel_youth}",
                line={"color": theme["model"], "width": 3.2},
                marker={"size": 11, "symbol": "star", "color": theme["model"]},
            )
        )

    yd_arch = yd[yd["trajectory_archetype"] == arch_sel]
    if pos_age != "ALL":
        yd_arch = yd_arch[yd_arch["primary_position"] == pos_age]
    top_pids = yd_arch.drop_duplicates("player_id").sort_values(["peak_zscore", "years_in_elite"], ascending=[False, False]).head(3)["player_id"].tolist()
    for i_p, pid in enumerate(top_pids):
        p_tr = yd_arch[(yd_arch["player_id"] == pid) & (yd_arch["opta_adjusted_zscore"].notna())].sort_values("age")
        if p_tr.empty:
            continue
        fig_age.add_trace(go.Scatter(x=p_tr["age"], y=p_tr[metric_age], mode="lines+markers", name=str(p_tr["player"].iloc[0]), line={"color": ARCHETYPE_PALETTE[(i_p + 1) % len(ARCHETYPE_PALETTE)], "width": 2.0}, marker={"size": 6}))

    fig_age.update_xaxes(title_text=tx("Edad (años)", "Age (years)", lang), range=[16.0, 38.5])
    fig_age.update_yaxes(title_text="Z-Score" if metric_age == "opta_adjusted_zscore" else "npxG+xA/90")
    apply_stadium_plotly_layout(fig_age, theme, height=410)
    st.plotly_chart(fig_age, width="stretch", theme=None, config=PLOTLY_CONFIG)
    render_chart_guide(
        why_chart=tx("Situar a jóvenes como Lamine Yamal sobre la banda P25–P75 de su posición revela cuán adelantados están frente a la curva normal de maduración.", "Overlaying talents like Lamine Yamal onto the positional P25–P75 band reveals how far ahead of normal maturity curves they sit.", lang),
        what_it_does=tx("El eje X recorre edades de 17 a 38 años; la franja verde marca el desempeño normal, las estrellas doradas al joven elegido y las líneas sólidas a referentes Sub-21.", "X spans ages 17–38; green band shows typical performance, gold stars highlight the chosen prospect, and solid lines show U-21 benchmarks.", lang),
        key_finding=tx(f"En {pos_age} ({peak_lbl}), los porteros extienden su techo hasta ~28.5 años mientras mediocampistas y defensas maduran cerca de los 25.2 años.", f"In {pos_age} ({peak_lbl}), goalkeepers extend their peak to ~28.5 years while midfielders and defenders peak near 25.2.", lang),
        theme=theme,
        lang=lang,
        simple_md=tx(
            f"Las estrellas doradas muestran el rendimiento real de **{sel_youth}** comparado con lo esperado a su edad. Estar muy por encima de la banda verde a los 17–19 años es una señal atípica de talento generacional.",
            f"Gold stars show **{sel_youth}**'s actual output vs. age expectations. Sitting well above the green band at ages 17–19 signals rare generational talent.",
            lang,
        ),
        tech_md=tx(
            "Curva log-lineal (`y = a + b·ln(edad) + c·edad`) ajustada sobre `18,022` jugador-temporadas, sin sesgo de supervivencia en las `889` trayectorias Sub-21.",
            "Log-linear aging curve (`y = a + b·ln(age) + c·age`) fit across `18,022` player-seasons with zero survivorship bias on `889` U-21 paths.",
            lang,
        ),
        latex_formula=r"\hat{y}(\text{edad}) = \alpha + \beta \ln(\text{edad}) + \gamma \cdot \text{edad}",
    )

    # Chart 2 & Chart 3: Youth-Developing Clubs + Leagues
    clubs_lift = lift[lift["entity_type"] == "club"].sort_values("development_lift_z", ascending=False)
    leagues_lift = lift[lift["entity_type"] == "league"].sort_values("development_lift_z", ascending=False)

    col_cl, col_lg = st.columns([1.45, 1.0])
    with col_cl:
        render_chart_header(
            conclusion_title=tx("Clubes que más potencian (+) vs. menos potencian (-) a jóvenes Sub-21", "Clubs that boost (+) vs. stall (-) U-21 talent the most", lang),
            subtitle=tx("Mejora promedio real sobre lo esperado por edad y nivel inicial (mínimo 8 jóvenes).", "Average real growth above age/baseline expectation (min. 8 young players).", lang),
            kicker=tx("IMPULSO JUVENIL POR CLUB", "CLUB YOUTH BOOST"),
            theme=theme,
        )
        show_clubs = pd.concat([clubs_lift.head(12), clubs_lift.tail(5)], ignore_index=True).sort_values("development_lift_z")
        fig_lift = go.Figure(
            data=[
                go.Bar(
                    x=show_clubs["development_lift_z"],
                    y=show_clubs["entity_name"] + " (" + show_clubs["league_code"] + ")",
                    orientation="h",
                    marker={"color": [theme["home"] if v >= 0 else theme["danger"] for v in show_clubs["development_lift_z"]]},
                    text=[f"{v:+.2f}" for v in show_clubs["development_lift_z"]],
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Impulso: %{x:+.2f}<extra></extra>",
                )
            ]
        )
        fig_lift.add_vline(x=0, line_width=1.4, line_color=theme["border"])
        fig_lift.update_xaxes(title_text=tx("Impulso Juvenil Neto (Δ Z-Score en 2 años)", "Net Youth Boost (2-Yr Δ Z-Score)", lang))
        apply_stadium_plotly_layout(fig_lift, theme, height=430, show_legend=False)
        st.plotly_chart(fig_lift, width="stretch", theme=None, config=PLOTLY_CONFIG)
        render_chart_guide(
            why_chart=tx("Barras centradas en cero distinguen clubes formadores que mejoran a sus jóvenes de entornos que frenan su progresión.", "Zero-centered bars separate talent-accelerating clubs from environments where prospects stall.", lang),
            what_it_does=tx("Mide cuánto creció cada debutante Sub-21 en los 2 años siguientes frente a lo esperado para su edad y posición.", "Measures 2-year growth of U-21 debutants above age-and-position baseline expectations.", lang),
            key_finding=tx("Lideran Bayern Munich (+0.83), Real Madrid (+0.55) y PSG (+0.54); los clubes de Posesión Dominante (+0.49) superan al Juego Directo (-0.13).", "Bayern Munich (+0.83), Real Madrid (+0.55) and PSG (+0.54) lead; Dominant Possession clubs (+0.49) outperform Direct styles (-0.13).", lang),
            theme=theme,
            lang=lang,
        )

    with col_lg:
        render_chart_header(
            conclusion_title=tx("Impulso Juvenil por Liga (Top-5 Europa)", "Youth Development Boost by League (Top-5 EU)", lang),
            subtitle=tx("Qué grandes ligas aceleran más la maduración de jugadores menores de 21 años.", "Which top leagues accelerate U-21 player maturity the fastest.", lang),
            kicker=tx("IMPULSO JUVENIL POR LIGA", "LEAGUE YOUTH BOOST"),
            theme=theme,
        )
        fig_lg = go.Figure(
            data=[
                go.Bar(
                    x=leagues_lift["entity_name"],
                    y=leagues_lift["development_lift_z"],
                    marker={"color": [theme["primary"] if v >= 0 else theme["danger"] for v in leagues_lift["development_lift_z"]]},
                    text=[f"{v:+.2f}" for v in leagues_lift["development_lift_z"]],
                    textposition="outside",
                    hovertemplate="<b>%{x}</b><br>Impulso: %{y:+.2f}<extra></extra>",
                )
            ]
        )
        fig_lg.add_hline(y=0, line_width=1.4, line_color=theme["border"])
        fig_lg.update_yaxes(title_text=tx("Impulso Juvenil Neto", "Net Youth Boost", lang))
        apply_stadium_plotly_layout(fig_lg, theme, height=430, show_legend=False)
        st.plotly_chart(fig_lg, width="stretch", theme=None, config=PLOTLY_CONFIG)
        render_chart_guide(
            why_chart=tx("Comparar el impulso promedio por liga revela qué campeonatos dan mejor plataforma de crecimiento tras el debut.", "Comparing average boost by league identifies which competitions provide the best post-debut growth platform.", lang),
            what_it_does=tx("Cada barra muestra el crecimiento neto promedio de todos los debutantes Sub-21 de esa liga (penalizando salidas tempranas).", "Each bar shows average net growth of U-21 debutants in that league (penalizing drop-outs).", lang),
            key_finding=tx("Bundesliga (+0.10) y La Liga (+0.07) lideran la maduración juvenil en Europa.", "Bundesliga (+0.10) and La Liga (+0.07) lead youth acceleration in Europe.", lang),
            theme=theme,
            lang=lang,
        )

    tbl_lift = pd.DataFrame(
        {
            "Club": clubs_lift.head(15)["entity_name"].astype(str),
            tx("Liga", "League", lang): clubs_lift.head(15)["league_code"].astype(str),
            tx("Jóvenes U21", "U21 Samples", lang): clubs_lift.head(15)["n_u21_seasons"].astype(int),
            tx("Impulso Bruto", "Raw Boost", lang): clubs_lift.head(15)["development_lift_z"],
            tx("Impulso Ajustado", "Adjusted Boost", lang): clubs_lift.head(15)["development_lift_eb_z"],
            tx("Retención (%)", "Retention (%)", lang): clubs_lift.head(15)["retention_rate_pct"],
            tx("Estilo", "Style", lang): clubs_lift.head(15)["dominant_club_archetype"].astype(str),
            tx("Graduados Destacados", "Notable Graduates", lang): clubs_lift.head(15)["top_u21_graduates"].astype(str),
        }
    )
    render_centered_table(tbl_lift, max_chars=40, download_filename="club_youth_boost.csv", download_key="dl_dev_lift", theme=theme, lang=lang)
    render_table_legend(
        [
            (tx("Impulso Ajustado", "Adjusted Boost", lang), tx("Crecimiento juvenil suavizado para evitar distorsiones en clubes con pocos casos.", "Youth growth smoothed to prevent small-sample distortion.", lang)),
            (tx("Retención (%)", "Retention (%)", lang), tx("Porcentaje de jóvenes Sub-21 que mantienen >=900 min en Top-5 durante los 2 años siguientes.", "Share of U-21 players sustaining >=900 Top-5 minutes over the next 2 years.", lang)),
        ],
        theme=theme,
        lang=lang,
    )
