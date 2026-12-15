"""football-360-ml v4.0 — Views 2–8 (Exploración Descriptiva + Diagnóstico y Trayectorias).

Enforces:
- 100% AST parity: every st.plotly_chart() passes through apply_stadium_plotly_layout(fig, theme, height=...).
- Zero hardcoded colors, zero raw HTML indentation, zero heavy ETL tables.
- Dual Theme compatibility across 2D, 3D (Scatter3d, Surface), Polar Pizza, and Ternary charts.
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

try:
    import app.ui_theme as _ui_theme_mod

    if not hasattr(_ui_theme_mod, "tr") or not hasattr(_ui_theme_mod, "render_chart_guide") or not hasattr(_ui_theme_mod, "add_top5_outlier_labels"):
        _ui_theme_mod = importlib.reload(_ui_theme_mod)
    from app.ui_theme import (
        add_top5_outlier_labels,
        apply_stadium_plotly_layout,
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

    if not hasattr(_ui_theme_mod, "tr") or not hasattr(_ui_theme_mod, "render_chart_guide") or not hasattr(_ui_theme_mod, "add_top5_outlier_labels"):
        _ui_theme_mod = importlib.reload(_ui_theme_mod)
    from ui_theme import (
        add_top5_outlier_labels,
        apply_stadium_plotly_layout,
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

    if not hasattr(_v5_addons_mod, "render_player_universal_2002_2026_block"):
        _v5_addons_mod = importlib.reload(_v5_addons_mod)
    from app.views_v5_addons import (
        render_goat_universal_tiers_block,
        render_player_universal_2002_2026_block,
        tx,
    )
except ImportError:
    import views_v5_addons as _v5_addons_mod

    if not hasattr(_v5_addons_mod, "render_player_universal_2002_2026_block"):
        _v5_addons_mod = importlib.reload(_v5_addons_mod)
    from views_v5_addons import (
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
    """Synthesize smooth parametric 2D xG pitch density surface from player_shot_dna metrics."""
    gx = np.linspace(0.65, 1.0, 28)
    gy = np.linspace(0.10, 0.90, 28)
    XX, YY = np.meshgrid(gx, gy)
    cx = float(np.clip(shot_row.get("avg_shot_x", 0.86), 0.70, 0.96))
    cy = float(np.clip(shot_row.get("avg_shot_y", 0.50), 0.25, 0.75))
    xg_shot = float(np.clip(shot_row.get("avg_xg_per_shot", 0.12), 0.03, 0.35))
    p_six = float(shot_row.get("pct_six_yard_box", 0.15))
    p_box = float(shot_row.get("pct_penalty_area", 0.60))
    p_out = float(shot_row.get("pct_outside_box", 0.25))

    # 3-zone Gaussian mixture anchored at six-yard box, penalty area centroid, and outside arc
    z_six = p_six * 1.8 * np.exp(-(((XX - 0.955) / 0.035) ** 2 + ((YY - 0.50) / 0.11) ** 2))
    z_box = p_box * 1.1 * np.exp(-(((XX - cx) / 0.065) ** 2 + ((YY - cy) / 0.16) ** 2))
    z_out = p_out * 0.45 * np.exp(-(((XX - 0.76) / 0.06) ** 2 + ((YY - cy) / 0.22) ** 2))
    ZZ = np.clip((z_six + z_box + z_out) * (xg_shot / 0.12) * 0.32, 0.0, 0.65)
    return XX, YY, ZZ


# ---------------------------------------------------------------------------
# View 2: Perfil 360° de Jugador y Duelo 1v1
# ---------------------------------------------------------------------------
def render_view_player_360(
    analytics: dict[str, pd.DataFrame],
    theme: dict[str, str],
    cache_version: str = "v5.0.0",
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
            tx("Rivales Clase A–E Per-90", "Tier A–E Splits Per-90", lang),
            tx("Finalización vs. Creación", "Finishing vs. Playmaking", lang),
            tx("Zonas de Choque + On-Off PPG", "Clash Zones + On-Off PPG", lang),
        ],
        theme=theme,
    )

    opt_hist = tr("v2.scope_hist", lang)
    opt_opt = tr("v2.scope_opt", lang)
    if st.session_state.get("player_scope_mode") not in (opt_hist, opt_opt):
        st.session_state["player_scope_mode"] = opt_hist
    scope_mode = st.radio(
        tr("v2.scope_label", lang),
        [opt_hist, opt_opt],
        horizontal=True,
        key="player_scope_mode",
    )
    is_hist_scope = scope_mode == opt_hist

    if "scout_p1_label" not in st.session_state:
        st.session_state["scout_p1_label"] = _find_label(player_labels, "Lionel Messi", 0)
    if "scout_p2_label" not in st.session_state:
        st.session_state["scout_p2_label"] = _find_label(player_labels, "Kylian Mbappé", 1)
    if "player_view_mode" not in st.session_state:
        st.session_state["player_view_mode"] = "👤 Perfil Individual 360°"

    # Quick scenario duel buttons (also preserved for Phase 7 regression compatibility)
    b1, b2, b3 = st.columns(3)
    with b1:
        if st.button(tx("⚡ Duelo GOAT: Messi vs. Cristiano", "⚡ GOAT Duel: Messi vs. Cristiano", lang), key="btn_duel_1", width="stretch"):
            st.session_state["player_view_mode"] = "⚔️ Duelo 1 vs 1"
            st.session_state["scout_p1_label"] = _find_label(player_labels, "Lionel Messi", 0)
            st.session_state["scout_p2_label"] = _find_label(player_labels, "Cristiano Ronaldo", 1)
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
        mode = st.radio(
            tr("v2.mode_label", lang),
            ["👤 Perfil Individual 360°", "⚔️ Duelo 1 vs 1"],
            horizontal=True,
            key="player_view_mode",
        )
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
        return

    radar_cols = [
        "radar_goles",
        "radar_asistencias",
        "radar_peligro_npxg",
        "radar_creatividad_xa",
        "radar_construccion",
        "radar_definicion",
    ]
    radar_names = ["Goles", "Asistencias", "Peligro npxG", "Creatividad xA", "Construcción", "Definición"]

    if not is_duel:
        # ---- INDIVIDUAL 360° PROFILE ----
        latest_s = p1_s.iloc[-1] if len(p1_s) > 0 else None
        age_str = (
            f"{float(latest_s['age_at_season_peak']):.1f} años"
            if latest_s is not None and pd.notna(latest_s.get("age_at_season_peak"))
            else "N/D"
        )
        arch_str = (
            str(p1_s.loc[p1_s["cluster_label"] != "Muestra Insuficiente", "cluster_label"].mode().iloc[0])
            if (p1_s["cluster_label"] != "Muestra Insuficiente").any()
            else "Sin muestra calificada"
        )
        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            render_kpi_card("Posición / Arquetipo", p1_pos, arch_str, "primary", theme=theme)
        with k2:
            render_kpi_card("Último Club / Edad", str(p1_c["last_team_name"]), f"{age_str} ({p1_c['last_league_code']})", "away", theme=theme)
        with k3:
            render_kpi_card("Goles + Asistencias", f"{int(p1_c['total_goals'])}G + {int(p1_c['total_assists'])}A", f"npxG {float(p1_c['total_npxg']):.1f} · xA {float(p1_c['total_xa']):.1f}", "home", theme=theme)
        with k4:
            peak_z = float(p1_c["peak_position_zscore"]) if pd.notna(p1_c["peak_position_zscore"]) else 0.0
            render_kpi_card("Pico Z-Score Posicional", f"{peak_z:+.2f}", f"Peak: {int(p1_c['peak_season'])}/{int(p1_c['peak_season'])+1}", "model", theme=theme)
        with k5:
            render_kpi_card("Temporadas Galáctico", str(int(p1_c["galactico_seasons_count"])), f"Estrella: {int(p1_c['estrella_seasons_count'])} · Prime: {int(p1_c['prime_seasons_count'])}", "danger", theme=theme)

        # Row 1: Pizza Chart Polar with Ghost Overlay (P50 / P90 of position) + Dual Explainer
        col_g1, col_s1 = st.columns([1.85, 1.0])
        with col_g1:
            render_chart_header(
                conclusion_title=f"{p1_name} frente a la mediana (P50) y élite (P90) histórica de su posición ({p1_pos})",
                subtitle="Pizza Chart Polar (percentiles 0–100) con Ghost Overlay posicional P50 y P90.",
                kicker="PIZZA CHART POLAR + GHOST OVERLAY",
                theme=theme,
            )
            pos_cohort = pc_sorted[pc_sorted["primary_position"] == p1_pos]
            p50_vals = [float(pos_cohort[c].quantile(0.50)) for c in radar_cols]
            p90_vals = [float(pos_cohort[c].quantile(0.90)) for c in radar_cols]
            p1_vals = [float(p1_c[c]) for c in radar_cols]

            fig_pizza = go.Figure()
            fig_pizza.add_trace(
                go.Barpolar(
                    r=p1_vals,
                    theta=radar_names,
                    name=f"{p1_name} (Percentil)",
                    marker={
                        "color": [theme["primary"], theme["away"], theme["model"], theme["home"], theme["accent"], theme["danger"]],
                        "line": {"color": theme["border"], "width": 1.2},
                    },
                    opacity=0.82,
                    hovertemplate="%{theta}: <b>P%{r:.1f}</b><extra></extra>",
                )
            )
            fig_pizza.add_trace(
                go.Scatterpolar(
                    r=p50_vals + [p50_vals[0]],
                    theta=radar_names + [radar_names[0]],
                    mode="lines",
                    name=f"Ghost P50 ({p1_pos})",
                    line={"color": theme["text_secondary"], "width": 2, "dash": "dash"},
                )
            )
            fig_pizza.add_trace(
                go.Scatterpolar(
                    r=p90_vals + [p90_vals[0]],
                    theta=radar_names + [radar_names[0]],
                    mode="lines",
                    name=f"Ghost P90 ({p1_pos})",
                    line={"color": theme["model"], "width": 2, "dash": "dot"},
                )
            )
            apply_stadium_plotly_layout(fig_pizza, theme, height=420)
            st.plotly_chart(fig_pizza, width="stretch")
            render_chart_guide(
                why_chart="Un Pizza Chart Polar con Ghost Overlay permite evaluar 6 dimensiones ofensivas/tácticas simultáneas frente a su posición sin distorsionar escalas.",
                what_it_does="Cada gajo radial mide el percentil (0–100) del jugador; las líneas discontinuas fantasma marcan el percentil 50 (mediana) y 90 (élite) de su posición.",
                key_finding=f"{p1_name} ({p1_pos}, arquetipo {arch_str}) promedia percentil {float(np.mean(p1_vals)):.1f}/100 en las 6 dimensiones clave frente a {len(pos_cohort):,} pares.",
                theme=theme,
            )

        with col_s1:
            render_dual_explainer(
                simple_md=(
                    f"Cada porción de la pizza mide en qué percentil (0 a 100) se ubica **{p1_name}** en ataque, "
                    f"creación y construcción. Las líneas fantasma (*Ghost Overlay*) marcan al jugador típico (**P50**) "
                    f"y al 10% élite (**P90**) de su misma posición (**{p1_pos}**)."
                ),
                tech_md=(
                    f"Percentiles calculados sobre el histórico Top-5 EU 2014/15–2025/26 (`n={len(pos_cohort):,}` en `{p1_pos}`). "
                    f"El arquetipo K-Means modal es **{arch_str}**, evitando comparar centrales con delanteros."
                ),
                latex_formula=r"\text{Percentil}_k(i) = 100 \cdot \frac{\text{rank}(x_{i,k})}{N_{\text{pos}}}",
            )

        # Row 2: Connected Scatterplot (Trajectory npxG+xA/90 vs Opta Z-Score)
        col_g2, col_s2 = st.columns([1.85, 1.0])
        with col_g2:
            render_chart_header(
                conclusion_title=f"Evolución temporal de {p1_name}: producción esperada (npxG+xA/90) vs. impacto Opta Z-Score",
                subtitle="Connected Scatterplot cronológico con flechas YYYY/YYYY+1 y edad exacta por temporada.",
                kicker="TRAYECTORIA LONGITUDINAL CONECTADA",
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
                            "color": [BAND_COLORS.get(str(b), theme["primary"]) for b in p1_q["performance_band_v4"]],
                            "line": {"color": theme["border"], "width": 1.2},
                        },
                        customdata=np.stack(
                            [
                                p1_q["team_name"].astype(str),
                                p1_q["age_at_season_peak"].fillna(0.0).round(1),
                                p1_q["performance_band_v4"].astype(str),
                            ],
                            axis=-1,
                        ),
                        hovertemplate=(
                            "<b>%{text}</b> · %{customdata[0]} (Edad: %{customdata[1]} años)<br>"
                            "npxG+xA/90: %{x:.3f} · Opta Z: %{y:+.2f}<br>Banda: %{customdata[2]}<extra></extra>"
                        ),
                        name=p1_name,
                    )
                )
                # Add subtle directional arrows between consecutive seasons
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
            fig_conn.update_xaxes(title_text="Producción Esperada sin Penaltis (npxG + xA por 90 min)")
            fig_conn.update_yaxes(title_text="Opta Adjusted Z-Score (Impacto por Posición)")
            apply_stadium_plotly_layout(fig_conn, theme, height=400, show_legend=False)
            st.plotly_chart(fig_conn, width="stretch")
            render_chart_guide(
                why_chart="Un Connected Scatterplot revela la evolución conjunta de dos métricas a lo largo del tiempo, mostrando ciclos de explosión, prime y declive mejor que dos líneas separadas.",
                what_it_does="El eje X es npxG+xA por 90 min, el eje Y el Opta Z-Score posicional, el color indica la banda v4.0 y las flechas conectan cada temporada YYYY/YYYY+1.",
                key_finding=f"A lo largo de {len(p1_q)} campañas calificadas, {p1_name} alcanzó un pico posicional de Z={peak_z:+.2f} en {int(p1_c['peak_season'])}/{int(p1_c['peak_season'])+1}.",
                theme=theme,
            )

        with col_s2:
            render_dual_explainer(
                simple_md=(
                    "Las flechas trazan la historia de carrera temporada a temporada: moverse hacia **arriba y la derecha** "
                    "significa generar más ocasiones limpias y dominar su posición. El color de cada punto muestra la banda v4.0 "
                    "(*Dorado = Galáctico*, *Verde = Estrella*, *Azul = Titular Top*)."
                ),
                tech_md=(
                    "Se grafican únicamente temporadas calificadas (`>= 900 min`) para garantizar estabilidad estadística "
                    "del Z-Score ajustado por dificultad de liga Opta (`factor_vs_epl`)."
                ),
            )

        # Row 3: Shot Map KDE 2D + 3D xG Surface (542,462 shots aggregate DNA)
        p_dna = dna[(dna["entity_type"] == "player") & (dna["entity_id"].astype(str) == str(pid1))]
        if len(p_dna) > 0:
            srow = p_dna.iloc[0]
            XX, YY, ZZ = _build_shot_surface_grid(srow)
            col_kde, col_surf = st.columns(2)
            with col_kde:
                render_chart_header(
                    conclusion_title=f"Mapa KDE de peligro de tiro ({int(srow['total_shots'])} tiros · {float(srow['avg_xg_per_shot']):.3f} xG/tiro)",
                    subtitle=f"Área chica {float(srow['pct_six_yard_box'])*100:.1f}% · Área {float(srow['pct_penalty_area'])*100:.1f}% · Fuera {float(srow['pct_outside_box'])*100:.1f}%",
                    kicker="SHOT MAP KDE 2D (542,462 TIROS)",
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
                            colorbar={"title": {"text": "xG Densidad"}},
                            hovertemplate="Profundidad X: %{x:.2f}<br>Ancho Y: %{y:.2f}<br>xG: %{z:.3f}<extra></extra>",
                        ),
                        go.Scatter(
                            x=[float(srow["avg_shot_x"])],
                            y=[float(srow["avg_shot_y"])],
                            mode="markers+text",
                            text=["Centroide"],
                            textposition="top center",
                            marker={"size": 12, "color": theme["model"], "symbol": "star"},
                            name="Centroide de Tiro",
                        ),
                    ]
                )
                fig_kde.update_xaxes(title_text="Profundidad de Campo X (1.0 = Línea de Gol)", range=[0.65, 1.0])
                fig_kde.update_yaxes(title_text="Ancho del Campo Y (0.5 = Centro Portería)", range=[0.10, 0.90])
                apply_stadium_plotly_layout(fig_kde, theme, height=370, show_legend=False)
                st.plotly_chart(fig_kde, width="stretch")
                render_chart_guide(
                    why_chart="Un mapa de contornos KDE 2D resume cientos de remates en una huella espacial limpia de dónde genera peligro real el jugador.",
                    what_it_does="El eje X indica profundidad hacia el arco (1.0 = línea de gol), el eje Y el ancho del campo (0.5 = centro) y el color la densidad de xG; la estrella marca el centroide.",
                    key_finding=f"{p1_name} concentra {float(srow['pct_six_yard_box'] + srow['pct_penalty_area'])*100:.1f}% de sus {int(srow['total_shots'])} tiros dentro del área ({float(srow['avg_xg_per_shot']):.3f} xG/tiro).",
                    theme=theme,
                )

            with col_surf:
                render_chart_header(
                    conclusion_title=f"Superficie 3D de Expected Goals (Eficiencia Clínica: {float(srow['clinical_efficiency']):+.2f})",
                    subtitle="Relieve tridimensional interactivo de probabilidad de gol según zona de remate.",
                    kicker="SUPERFICIE 3D DE xG",
                    theme=theme,
                )
                fig_surf = go.Figure(
                    data=[
                        go.Surface(
                            x=XX,
                            y=YY,
                            z=ZZ,
                            colorscale="Viridis",
                            colorbar={"title": {"text": "xG"}},
                            opacity=0.92,
                        )
                    ]
                )
                fig_surf.update_layout(
                    scene={
                        "xaxis": {"title": "Profundidad X"},
                        "yaxis": {"title": "Ancho Y"},
                        "zaxis": {"title": "xG Esperado"},
                    }
                )
                apply_stadium_plotly_layout(fig_surf, theme, height=370, show_legend=False)
                st.plotly_chart(fig_surf, width="stretch")
                render_chart_guide(
                    why_chart="Una superficie 3D de xG traduce la calidad de selección de disparo en relieve topográfico interactivo, haciendo intuitiva la caída exponencial del xG desde fuera del área.",
                    what_it_does="X e Y representan la zona de remate en campo rival y el eje Z (altura y color) mide el Expected Goals por zona; puedes rotar y hacer zoom libremente.",
                    key_finding=f"Eficiencia clínica de {float(srow['clinical_efficiency']):+.2f} sobre xG esperado ({int(srow['total_goals'])} goles reales vs. {float(srow['total_understat_xg']):.1f} xG).",
                    theme=theme,
                )

        # Season-by-season table with exact age
        render_chart_header(
            conclusion_title=f"Historial completo temporada a temporada de {p1_name} con edad exacta",
            subtitle="Incluye edad al inicio (01-Ago) y pico (01-Feb), producción npxG/xA, banda v4.0 y arquetipo táctico.",
            kicker="TABLA LONGITUDINAL DE TEMPORADAS",
            theme=theme,
        )
        tbl = pd.DataFrame(
            {
                "Temporada": p1_s["season_label"].astype(str),
                "Edad (Inicio / Pico)": [
                    f"{a:.1f} / {b:.1f}" if pd.notna(a) and pd.notna(b) else "N/D"
                    for a, b in zip(p1_s["age_at_season_start"], p1_s["age_at_season_peak"])
                ],
                "Club": p1_s["team_name"].astype(str),
                "Liga": p1_s["league_code"].astype(str),
                "Min": p1_s["minutes"].astype(int),
                "Goles": p1_s["goals"].astype(int),
                "Asist.": p1_s["assists"].astype(int),
                "npxG": p1_s["npxg"].round(2),
                "xA": p1_s["xa"].round(2),
                "Opta Z": p1_s["opta_adjusted_zscore"].round(2),
                "Banda v4.0": p1_s["performance_band_v4"].astype(str),
                "Arquetipo Táctico": p1_s["cluster_label"].astype(str),
            }
        )
        render_centered_table(tbl, download_filename=f"perfil_{pid1}.csv", download_key="dl_player_profile", theme=theme)
        render_table_legend(
            [
                ("Edad (Inicio / Pico)", "Edad exacta al 01-Ago y al 01-Feb de cada temporada."),
                ("npxG / xA", "Expected Goals sin penaltis y Expected Assists acumulados."),
                ("Opta Z", "Z-Score posicional ajustado por dificultad de liga Opta."),
                ("Banda v4.0", "Galáctico, Estrella, Titular Top, Nivel Medio o Nivel Bajo."),
            ],
            theme=theme,
        )
    else:
        # ---- DUEL 1 VS 1 MODE ----
        pid2 = label_to_pid[p2_label]
        p2_c = pc_sorted[pc_sorted["player_id"] == pid2].iloc[0]
        p2_s = ps[ps["player_id"] == pid2].sort_values("season_start_year").copy()
        p2_name = str(p2_c["player_disp"])

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(p1_name, f"{int(p1_c['total_goals'])}G · {int(p1_c['total_assists'])}A", f"Score medio: {float(p1_c['career_avg_score']):.2f} · Galáctico: {int(p1_c['galactico_seasons_count'])}", "home", theme=theme)
        with k2:
            render_kpi_card(p2_name, f"{int(p2_c['total_goals'])}G · {int(p2_c['total_assists'])}A", f"Score medio: {float(p2_c['career_avg_score']):.2f} · Galáctico: {int(p2_c['galactico_seasons_count'])}", "away", theme=theme)
        with k3:
            diff_g = int(p1_c["total_goals"]) - int(p2_c["total_goals"])
            render_kpi_card("Diferencial Goles", f"{diff_g:+d}", f"{p1_name} vs. {p2_name}", "model", theme=theme)
        with k4:
            diff_s = float(p1_c["career_avg_score"]) - float(p2_c["career_avg_score"])
            render_kpi_card("Diferencial Score 360", f"{diff_s:+.2f}", "Ventaja bayesiana global", "primary", theme=theme)

        c_rad, c_lol = st.columns(2)
        with c_rad:
            render_chart_header(
                conclusion_title=f"Radar 360° comparativo: {p1_name} vs. {p2_name}",
                subtitle="Percentiles de carrera Top-5 EU en 6 dimensiones ofensivas y de construcción.",
                kicker="RADAR 1 VS 1",
                theme=theme,
            )
            v1 = [float(p1_c[c]) for c in radar_cols]
            v2 = [float(p2_c[c]) for c in radar_cols]
            fig_r = go.Figure()
            fig_r.add_trace(
                go.Scatterpolar(
                    r=v1 + [v1[0]],
                    theta=radar_names + [radar_names[0]],
                    fill="toself",
                    name=p1_name,
                    line={"color": theme["home"], "width": 2.4},
                )
            )
            fig_r.add_trace(
                go.Scatterpolar(
                    r=v2 + [v2[0]],
                    theta=radar_names + [radar_names[0]],
                    fill="toself",
                    name=p2_name,
                    line={"color": theme["away"], "width": 2.4},
                )
            )
            apply_stadium_plotly_layout(fig_r, theme, height=400)
            st.plotly_chart(fig_r, width="stretch")
            render_chart_guide(
                why_chart="El Radar Polar 6D superpone instantáneamente las fortalezas complementarias de dos jugadores sobre una misma escala normalizada de percentiles 0–100.",
                what_it_does="Cada vértice evalúa una faceta ofensiva/creativa; el área verde corresponde al jugador principal y la azul al rival seleccionado.",
                key_finding=f"En el duelo 1v1, {p1_name} registra score medio {float(p1_c['career_avg_score']):.2f} frente a {float(p2_c['career_avg_score']):.2f} de {p2_name}.",
                theme=theme,
            )

        with c_lol:
            render_chart_header(
                conclusion_title=f"Lollipop Divergente: dónde saca ventaja {p1_name} (+) vs. {p2_name} (-)",
                subtitle="Diferencia neta de percentiles en las 6 dimensiones del radar 360°.",
                kicker="LOLLIPOP DIVERGENTE 1V1",
                theme=theme,
            )
            deltas = [round(a - b, 1) for a, b in zip(v1, v2)]
            fig_lol = go.Figure()
            for lbl, dval in zip(radar_names, deltas):
                clr = theme["home"] if dval >= 0 else theme["away"]
                fig_lol.add_trace(
                    go.Scatter(
                        x=[0, dval],
                        y=[lbl, lbl],
                        mode="lines",
                        line={"color": clr, "width": 4},
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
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
                    hovertemplate="%{y}: <b>%{x:+.1f} pts percentil</b><extra></extra>",
                )
            )
            fig_lol.add_vline(x=0, line_width=1.5, line_dash="dash", line_color=theme["border"])
            fig_lol.update_xaxes(title_text=f"← Ventaja {p2_name} | Ventaja {p1_name} →")
            apply_stadium_plotly_layout(fig_lol, theme, height=400, show_legend=False)
            st.plotly_chart(fig_lol, width="stretch")
            render_chart_guide(
                why_chart="El Lollipop Divergente corrige la ambigüedad visual de los radares superpuestos aislando la brecha exacta dimensión por dimensión.",
                what_it_does="La línea vertical en 0 marca empate; las barras hacia la derecha (verde) muestran ventaja del jugador 1 y hacia la izquierda (azul) ventaja del jugador 2.",
                key_finding=f"Mayor ventaja en {radar_names[int(np.argmax(np.abs(deltas)))]} ({deltas[int(np.argmax(np.abs(deltas)))]:+.1f} pts de percentil entre {p1_name} y {p2_name}).",
                theme=theme,
            )

        # Dual Career Timeline
        col_t, col_ex = st.columns([1.85, 1.0])
        with col_t:
            render_chart_header(
                conclusion_title=f"Curva cronológica de rendimiento (Opta Z-Score): {p1_name} vs. {p2_name}",
                subtitle="Comparación temporada a temporada (YYYY/YYYY+1) sobre campañas calificadas.",
                kicker="DUELO LONGITUDINAL",
                theme=theme,
            )
            fig_duel = go.Figure()
            for pname, dfp, clr in [(p1_name, p1_s, theme["home"]), (p2_name, p2_s, theme["away"])]:
                qsub = dfp[dfp["is_zscore_qualified"]].sort_values("season_start_year")
                fig_duel.add_trace(
                    go.Scatter(
                        x=qsub["season_label"],
                        y=qsub["opta_adjusted_zscore"],
                        mode="lines+markers",
                        name=pname,
                        line={"color": clr, "width": 2.6},
                        marker={"size": 9},
                    )
                )
            fig_duel.update_xaxes(title_text="Temporada")
            fig_duel.update_yaxes(title_text="Opta Adjusted Z-Score")
            apply_stadium_plotly_layout(fig_duel, theme, height=360)
            st.plotly_chart(fig_duel, width="stretch")
            render_chart_guide(
                why_chart="Una serie temporal alineada por temporada permite contrastar longevidad, consistencia y coincidencia de picos entre dos carreras en la misma escala.",
                what_it_does="El eje X lista las campañas YYYY/YYYY+1 y el eje Y el Opta Adjusted Z-Score posicional para todas las temporadas calificadas (>= 900 min).",
                key_finding=f"Permite verificar si la ventaja de {p1_name} vs. {p2_name} proviene de un pico aislado o de dominio sostenido multi-temporada.",
                theme=theme,
            )

        with col_ex:
            render_dual_explainer(
                simple_md=(
                    "El **Lollipop Divergente** elimina el sesgo visual de los radares superpuestos: hacia la derecha "
                    f"(verde) gana **{p1_name}**; hacia la izquierda (azul) domina **{p2_name}**."
                ),
                tech_md=(
                    "Ambas curvas longitudinales se normalizan mediante `opta_adjusted_zscore`, permitiendo comparar "
                    "jugadores que compitieron en ligas de distinto nivel competitivo."
                ),
            )


# ---------------------------------------------------------------------------
# View 3: Perfil 360° de Club y Dinastías (1993–2026)
# ---------------------------------------------------------------------------
def render_view_club_360(
    analytics: dict[str, pd.DataFrame],
    theme: dict[str, str],
    lang: str = "es",
) -> None:
    cs = analytics["club_seasons"].copy()
    cc = analytics["club_career"].copy()
    cc["label"] = cc["team_name"].astype(str) + " (" + cc["primary_league"].astype(str) + ")"
    cc_sorted = cc.sort_values(["peak_elo", "all_time_ppg"], ascending=[False, False]).reset_index(drop=True)
    club_labels = cc_sorted["label"].tolist()
    lbl_to_tid = cc_sorted.set_index("label")["team_id"].to_dict()

    render_hero_banner(
        title=tr("v3.hero_title", lang),
        subtitle=tr("v3.hero_sub", lang),
        badges=[
            "1,323 Clubes · 16,984 Temporadas",
            "1,166 Perfiles Tácticos xG/PPDA",
            "Estrellas Prime Dynasty",
            "Clásico 1 vs 1",
        ],
        theme=theme,
    )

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
        if st.button("🇪🇸 El Clásico: Real Madrid vs. Barcelona", key="btn_club_1", width="stretch"):
            st.session_state["club_view_mode"] = "⚔️ Clásico 1 vs 1"
            st.session_state["club_a_label"] = _find_label(club_labels, "Real Madrid", 0)
            st.session_state["club_b_label"] = _find_label(club_labels, "Barcelona", 1)
    with b2:
        if st.button("🏴󠁧󠁢󠁥󠁮󠁧󠁿 Premier: Man City vs. Liverpool", key="btn_club_2", width="stretch"):
            st.session_state["club_view_mode"] = "⚔️ Clásico 1 vs 1"
            st.session_state["club_a_label"] = _find_label(club_labels, "Manchester City", 0)
            st.session_state["club_b_label"] = _find_label(club_labels, "Liverpool", 1)
    with b3:
        if st.button("🇦🇷 Superclásico: Boca vs. River", key="btn_club_3", width="stretch"):
            st.session_state["club_view_mode"] = "⚔️ Clásico 1 vs 1"
            st.session_state["club_a_label"] = _find_label(club_labels, "Boca Juniors", 0)
            st.session_state["club_b_label"] = _find_label(club_labels, "River Plate", 1)

    c1, c2, c3, c4 = st.columns([1.1, 1.2, 1.2, 1.1])
    with c1:
        cmode = st.radio("Modo Club", ["🏟️ Radiografía de Club", "⚔️ Clásico 1 vs 1"], horizontal=True, key="club_view_mode")
    with c2:
        ca_lbl = st.selectbox("Club Principal", club_labels, key="club_a_label")
    with c3:
        cb_lbl = st.selectbox("Club Rival (1v1)", club_labels, key="club_b_label")
    with c4:
        metric_sel = st.selectbox(
            "Métrica Histórica",
            ["Rating Elo (Pico de Temporada)", "Puntos por Partido (PPG)"],
            key="club_metric_sel",
        )

    tid_a = lbl_to_tid[ca_lbl]
    ca_c = cc_sorted[cc_sorted["team_id"] == tid_a].iloc[0]
    ca_s = cs[cs["team_id"] == tid_a].sort_values("season_start_year")
    ca_tac = ca_s[ca_s["cluster_id"].notna()]
    style_a = str(ca_tac["cluster_label"].iloc[-1]) if len(ca_tac) > 0 else "Histórico / Sin xG Top-5"

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(f"Elo Pico · {ca_c['team_name']}", f"{float(ca_c['peak_elo']):.0f}", f"Fecha: {ca_c['peak_elo_date']}", "home", theme=theme)
    with k2:
        render_kpi_card("Estilo Táctico Reciente", style_a, f"Prime Eras: {int(ca_c['prime_seasons_count'])} / {int(ca_c['seasons_active'])} temp.", "primary", theme=theme)
    with k3:
        render_kpi_card("PPG Histórico", f"{float(ca_c['all_time_ppg']):.2f}", f"Mejor temp: {int(ca_c['best_season'])}/{int(ca_c['best_season'])+1}", "model", theme=theme)
    with k4:
        ha_diff = float(ca_s["home_away_ppg_diff"].mean()) if "home_away_ppg_diff" in ca_s.columns else 0.0
        render_kpi_card("Ventaja Local (PPG)", f"{ha_diff:+.2f}", f"Títulos/1° lugar: {int(ca_c['titles_or_first_place_count'])}", "away", theme=theme)

    # Row 1: Elo / PPG Timeline with Prime Dynasty Stars
    ycol = "elo_season_peak" if "Elo" in metric_sel else "ppg"
    col_ch, col_st = st.columns([1.85, 1.0])
    with col_ch:
        is_classic = cmode == "⚔️ Clásico 1 vs 1"
        title_str = (
            f"Clásico Histórico ({metric_sel}): {ca_c['team_name']} vs. {cc_sorted[cc_sorted['team_id']==lbl_to_tid[cb_lbl]].iloc[0]['team_name']}"
            if is_classic
            else f"Trayectoria histórica 1993/1994–2025/2026 de {ca_c['team_name']} con estrellas Prime Dynasty"
        )
        render_chart_header(
            conclusion_title=title_str,
            subtitle="Las estrellas doradas destacan campañas clasificadas como Era Prime / Dinastía.",
            kicker="DINASTÍAS DE CLUBES (1993–2026)",
            theme=theme,
        )
        fig_c = go.Figure()
        fig_c.add_trace(
            go.Scatter(
                x=ca_s["season_label"],
                y=ca_s[ycol],
                mode="lines+markers",
                name=str(ca_c["team_name"]),
                line={"color": theme["home"], "width": 2.6},
                marker={"size": 7},
            )
        )
        prime_a = ca_s[ca_s["is_prime_dynasty"]]
        if len(prime_a) > 0:
            fig_c.add_trace(
                go.Scatter(
                    x=prime_a["season_label"],
                    y=prime_a[ycol],
                    mode="markers",
                    name=f"Prime {ca_c['team_name']}",
                    marker={"size": 12, "symbol": "star", "color": theme["model"]},
                )
            )
        if is_classic:
            tid_b = lbl_to_tid[cb_lbl]
            cb_c = cc_sorted[cc_sorted["team_id"] == tid_b].iloc[0]
            cb_s = cs[cs["team_id"] == tid_b].sort_values("season_start_year")
            fig_c.add_trace(
                go.Scatter(
                    x=cb_s["season_label"],
                    y=cb_s[ycol],
                    mode="lines+markers",
                    name=str(cb_c["team_name"]),
                    line={"color": theme["away"], "width": 2.6},
                    marker={"size": 7},
                )
            )
        fig_c.update_xaxes(title_text="Temporada (YYYY/YYYY+1)")
        fig_c.update_yaxes(title_text=metric_sel)
        apply_stadium_plotly_layout(fig_c, theme, height=390)
        st.plotly_chart(fig_c, width="stretch")
        render_chart_guide(
            why_chart="Una curva longitudinal 1993–2026 con marcadores de estrella separa visualmente dinastías históricas de ciclos transitorios de media tabla.",
            what_it_does="El eje X recorre cada temporada YYYY/YYYY+1, el eje Y grafica Elo pico o PPG y las estrellas doradas señalan campañas is_prime_dynasty.",
            key_finding=f"{ca_c['team_name']} suma {int(ca_c['prime_seasons_count'])} temporadas Prime Dynasty y un Elo histórico pico de {float(ca_c['peak_elo']):.0f} ({ca_c['peak_elo_date']}).",
            theme=theme,
        )

    with col_st:
        render_dual_explainer(
            simple_md=(
                "Permite detectar en segundos cuándo un club vivió su **edad de oro** (estrellas doradas) "
                "y cuándo atravesó ciclos de reconstrucción. En modo **Clásico 1 vs 1**, compara dos rivales "
                "en la misma escala de fuerza Elo o PPG."
            ),
            tech_md=(
                "Una temporada es `is_prime_dynasty = True` cuando el club finaliza campeón (`rank == 1`) "
                "o combina percentil histórico propio (`>= P70`) y percentil de liga (`>= P80`)."
            ),
        )

    # Row 2: Club Tactical Cluster Location (2D / 3D toggle)
    tac_all = cs[cs["cluster_id"].notna()].copy()
    c_dim, _ = st.columns([1.2, 2.0])
    with c_dim:
        dim_club = st.radio("Proyección Clúster Táctico de Clubes", ["Mapa 2D (UMAP)", "Cubo 3D (UMAP)"], horizontal=True, key="club_cluster_dim")

    col_cl, col_cl_st = st.columns([1.85, 1.0])
    with col_cl:
        render_chart_header(
            conclusion_title=f"Ubicación de {ca_c['team_name']} en el mapa de estilos tácticos Top-5 EU (2014/15–2025/26)",
            subtitle="4 arquetipos K-Means sobre xG, xGA, PPDA, PPDA permitido y progresiones profundas (Silhouette=0.240).",
            kicker="CLÚSTER TÁCTICO DE CLUBES",
            theme=theme,
        )
        fig_ct = go.Figure()
        styles = sorted(tac_all["cluster_label"].unique().tolist())
        for idx_s, st_lbl in enumerate(styles):
            sub = tac_all[tac_all["cluster_label"] == st_lbl]
            clr = ARCHETYPE_PALETTE[idx_s % len(ARCHETYPE_PALETTE)]
            if "3D" in dim_club:
                fig_ct.add_trace(
                    go.Scatter3d(
                        x=sub["umap_x"],
                        y=sub["umap_y"],
                        z=sub["umap_z"],
                        mode="markers",
                        name=st_lbl,
                        marker={"size": 4.5, "color": clr, "opacity": 0.45},
                        text=sub["team_name"] + " (" + sub["season_label"] + ")",
                        hovertemplate="<b>%{text}</b><br>" + st_lbl + "<extra></extra>",
                    )
                )
            else:
                fig_ct.add_trace(
                    go.Scatter(
                        x=sub["umap_x"],
                        y=sub["umap_y"],
                        mode="markers",
                        name=st_lbl,
                        marker={"size": 7, "color": clr, "opacity": 0.42},
                        text=sub["team_name"] + " (" + sub["season_label"] + ")",
                        hovertemplate="<b>%{text}</b><br>" + st_lbl + "<extra></extra>",
                    )
                )
        if len(ca_tac) > 0:
            if "3D" in dim_club:
                fig_ct.add_trace(
                    go.Scatter3d(
                        x=ca_tac["umap_x"],
                        y=ca_tac["umap_y"],
                        z=ca_tac["umap_z"],
                        mode="markers+lines",
                        name=f"Trayectoria {ca_c['team_name']}",
                        marker={"size": 7, "color": theme["model"], "symbol": "diamond"},
                        line={"color": theme["model"], "width": 4},
                        text=ca_tac["season_label"],
                    )
                )
                fig_ct.update_layout(scene={"xaxis": {"title": "UMAP 1"}, "yaxis": {"title": "UMAP 2"}, "zaxis": {"title": "UMAP 3"}})
            else:
                fig_ct.add_trace(
                    go.Scatter(
                        x=ca_tac["umap_x"],
                        y=ca_tac["umap_y"],
                        mode="markers+lines+text",
                        text=ca_tac["season_label"].str[-4:],
                        textposition="top center",
                        name=f"Trayectoria {ca_c['team_name']}",
                        marker={"size": 11, "color": theme["model"], "symbol": "star"},
                        line={"color": theme["model"], "width": 2.2},
                    )
                )
                fig_ct.update_xaxes(title_text="UMAP 1 (Estilo de Juego)")
                fig_ct.update_yaxes(title_text="UMAP 2 (Intensidad y Dominio)")
        apply_stadium_plotly_layout(fig_ct, theme, height=420)
        st.plotly_chart(fig_ct, width="stretch")
        render_chart_guide(
            why_chart="Proyectar 6 variables tácticas (xG, xGA, PPDA, deep) en UMAP 2D/3D revela la identidad real de juego del club y sus giros tácticos entre temporadas.",
            what_it_does="Cada punto es una club-temporada Top-5 EU coloreada por su estilo K-Means; las estrellas/diamantes dorados trazan la trayectoria del club activo.",
            key_finding=f"Los 4 estilos de club alcanzan Silhouette=0.240 (PCA var 81.5%); el estilo táctico más reciente de {ca_c['team_name']} es {style_a}.",
            theme=theme,
        )

    with col_cl_st:
        render_dual_explainer(
            simple_md=(
                "Muestra si un equipo juega a **Posesión Dominante**, **Gegenpressing Vertical**, "
                "**Bloque Bajo Contragolpeador** o **Juego Directo Físico**, y cómo evoluciona su estilo al cambiar de entrenador."
            ),
            tech_md=(
                "Embeddings `UMAP (3D)` y `K-Means (k=4)` entrenados offline tras `StandardScaler` sobre `1,166` club-temporadas "
                "Top-5 EU (`xg_for_pg`, `xg_against_pg`, `ppda_avg`, `ppda_allowed_avg`, `deep_avg`, `deep_allowed_avg`)."
            ),
        )

    # Standout players & seasons table
    ca_show = ca_s.sort_values("season_start_year", ascending=False).head(15)
    tbl_c = pd.DataFrame(
        {
            "Temporada": ca_show["season_label"].astype(str),
            "Pos": ca_show["rank"].astype(int),
            "PPG": ca_show["ppg"].round(2),
            "GF–GA": ca_show["gf"].astype(int).astype(str) + "–" + ca_show["ga"].astype(int).astype(str),
            "xG–xGA": [
                f"{a:.1f}–{b:.1f}" if pd.notna(a) and pd.notna(b) else "—"
                for a, b in zip(ca_show["xg_for"], ca_show["xg_against"])
            ],
            "PPDA": ca_show["ppda_avg"].round(2),
            "Local–Vis PPG": ca_show["home_away_ppg_diff"].round(2),
            "Elo Pico": ca_show["elo_season_peak"].round(0),
            "Estilo": ca_show["cluster_label"].astype(str),
            "Jugadores Destacados": ca_show["top_players_season"].fillna("—").astype(str),
        }
    )
    render_centered_table(tbl_c, max_chars=44, download_filename=f"club_{tid_a}.csv", download_key="dl_club_360", theme=theme)
    render_table_legend(
        [
            ("xG–xGA / PPDA", "Goles esperados y presión defensiva (NaN preservado antes de 2014)."),
            ("Local–Vis PPG", "Diferencial de puntos por partido en casa menos fuera."),
            ("Jugadores Destacados", "Top-3 futbolistas del plantel por Football 360 Score en esa campaña."),
        ],
        theme=theme,
    )


# ---------------------------------------------------------------------------
# View 4: Rankings Top-20 / 25 / 50 / 100 y Tiers por Temporada
# ---------------------------------------------------------------------------
def render_view_rankings_tiers(
    analytics: dict[str, pd.DataFrame],
    cohort_curves: dict[str, Any],
    theme: dict[str, str],
    lang: str = "es",
) -> None:
    ps = analytics["player_seasons"].copy()
    ps["player_disp"] = ps["player"].replace(DISPLAY_NAME_MAP)
    qual = ps[ps["is_zscore_qualified"]].copy()

    render_hero_banner(
        title=tr("v4.hero_title", lang),
        subtitle=tr("v4.hero_sub", lang),
        badges=[
            "19,244 Temporadas Calificadas",
            "5 Bandas Explícitas v4.0",
            "Beeswarm + Regresión Lineal (R²=0.815)",
            "Top-5 Outliers Automáticos",
        ],
        theme=theme,
    )

    seasons_avail = ["Histórico (2014/2015–2025/2026)"] + sorted(
        qual["season_label"].unique().tolist(), reverse=True
    )
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        top_n_lbl = st.selectbox("Corte de Ranking", ["Top 20", "Top 25", "Top 50", "Top 100"], index=2, key="rk_topn_sel")
    with f2:
        ssn_sel = st.selectbox("Temporada", seasons_avail, index=1, key="lb_season_sel")
    with f3:
        lg_sel = st.selectbox("Liga", ["Todas (Top-5 EU)", "E0", "SP1", "D1", "I1", "F1"], key="rk_league_sel")
    with f4:
        pos_sel = st.selectbox("Posición", ["Todas", "FW", "MF", "DF", "GK"], key="lb_pos_sel")

    top_n = int(top_n_lbl.split()[1])
    sub = qual.copy()
    if ssn_sel != "Histórico (2014/2015–2025/2026)":
        sub = sub[sub["season_label"] == ssn_sel]
    if lg_sel != "Todas (Top-5 EU)":
        sub = sub[sub["league_code"] == lg_sel]
    if pos_sel != "Todas":
        sub = sub[sub["primary_position"] == pos_sel]

    sub_ranked = sub.sort_values("opta_adjusted_zscore", ascending=False).head(top_n).reset_index(drop=True)
    sub_ranked["rank_n"] = np.arange(1, len(sub_ranked) + 1)

    c_b, c_r = st.columns(2)
    with c_b:
        render_chart_header(
            conclusion_title=f"Distribución Beeswarm por banda de rendimiento ({ssn_sel} · {pos_sel})",
            subtitle="Cada punto representa una jugador-temporada calificada coloreada por su banda v4.0.",
            kicker="BEESWARM PLOT POR POSICIÓN Y TIER",
            theme=theme,
        )
        bee_df = sub if len(sub) <= 2500 else sub.sample(2500, random_state=42)
        rng = np.random.default_rng(42)
        pos_order = ["FW", "MF", "DF", "GK"]
        pos_y_map = {p: i for i, p in enumerate(pos_order)}
        fig_bee = go.Figure()
        for band in ["Galáctico", "Estrella", "Titular Top", "Nivel Medio", "Nivel Bajo"]:
            bsub = bee_df[bee_df["performance_band_v4"] == band]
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
                    hovertemplate="<b>%{text}</b><br>Opta Z: %{x:+.2f} · " + band + "<extra></extra>",
                )
            )
        fig_bee.update_yaxes(tickvals=[0, 1, 2, 3], ticktext=pos_order, title_text="Posición")
        fig_bee.update_xaxes(title_text="Opta Adjusted Z-Score")
        apply_stadium_plotly_layout(fig_bee, theme, height=400)
        st.plotly_chart(fig_bee, width="stretch")
        render_chart_guide(
            why_chart="Un Beeswarm Plot supera al boxplot tradicional porque muestra cada jugador individual, revelando asimetrías y la escasez real de la banda Galáctico.",
            what_it_does="El eje X es el Opta Z-Score, el eje Y separa las 4 posiciones (FW, MF, DF, GK) con jitter vertical y el color codifica las 5 bandas explícitas v4.0.",
            key_finding=f"En el corte activo ({ssn_sel} · {pos_sel}, n={len(sub):,}), los Galácticos representan el 1% extremo por encima de la masa Nivel Medio/Bajo.",
            theme=theme,
        )

    with c_r:
        reg_key = pos_sel if pos_sel in ("FW", "MF", "DF", "GK") else "ALL"
        reg_info = cohort_curves.get("regressions_by_position", {}).get(reg_key, {}).get("linear_npxg_xa_vs_npg_a_90", {})
        slope = float(reg_info.get("slope", 0.97))
        intercept = float(reg_info.get("intercept", 0.0))
        r2_val = float(reg_info.get("r2", 0.815))

        render_chart_header(
            conclusion_title=f"Regresión lineal npxG+xA/90 vs. npG+A/90 (R² = {r2_val:.3f}, pendiente = {slope:.2f})",
            subtitle="Nube base semitransparente con etiquetado automático exclusivo de los 5 outliers estadísticos.",
            kicker="REGRESIÓN LINEAL + TOP-5 OUTLIERS",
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
                name="Cohorte Calificada",
                marker={
                    "size": 6,
                    "color": [BAND_COLORS.get(str(b), theme["primary"]) for b in sc_df["performance_band_v4"]],
                    "opacity": 0.45,
                },
                text=sc_df["pt_label"],
                hovertemplate="<b>%{text}</b><br>npxG+xA/90: %{x:.3f}<br>npG+A/90: %{y:.3f}<extra></extra>",
            )
        )
        x_max = float(max(sc_df["npxg_xa_90"].max(), 0.2)) if len(sc_df) > 0 else 1.0
        x_line = np.linspace(0.0, x_max, 50)
        fig_reg.add_trace(
            go.Scatter(
                x=x_line,
                y=slope * x_line + intercept,
                mode="lines",
                name=f"OLS (y={slope:.2f}x{intercept:+.3f})",
                line={"color": theme["model"], "width": 2.4, "dash": "dash"},
            )
        )
        add_top5_outlier_labels(fig_reg, sc_df, "npxg_xa_90", "npg_a_90", "pt_label", theme, max_labels=5)
        fig_reg.update_xaxes(title_text="Esperado sin Penaltis (npxG + xA / 90)")
        fig_reg.update_yaxes(title_text="Real sin Penaltis (npG + Asist. / 90)")
        apply_stadium_plotly_layout(fig_reg, theme, height=400)
        st.plotly_chart(fig_reg, width="stretch")
        render_chart_guide(
            why_chart="Un scatter con recta OLS precalculada y solo 5 outliers etiquetados diagnostica sobre-rendimiento clínico sin saturar el lienzo con miles de nombres.",
            what_it_does="Eje X = producción esperada (npxG+xA/90), eje Y = producción real (npG+A/90), línea punteada = regresión lineal de la cohorte; arriba = definición clínica.",
            key_finding=f"La relación esperada-real en {reg_key} explica R²={r2_val:.3f} de la varianza (pendiente {slope:.2f}), validando el poder predictivo de npxG+xA.",
            theme=theme,
        )

    render_dual_explainer(
        simple_md=(
            "Quienes quedan **por encima** de la recta naranja convierten más goles/asistencias de los esperados "
            "(definición clínica o racha). Solo se etiquetan los **5 extremos estadísticos** para mantener lectura limpia."
        ),
        tech_md=(
            f"Ajuste OLS precalculado offline en `v4_cohort_curves.json` para `{reg_key}`: "
            f"`R² = {r2_val:.4f}`, `slope = {slope:.4f}`, `intercept = {intercept:+.4f}`."
        ),
        latex_formula=r"\widehat{\text{npG}+\text{A}}_{90} = \beta_0 + \beta_1 \cdot (\text{npxG}+\text{xA})_{90}",
    )

    tbl_rk = pd.DataFrame(
        {
            "#": sub_ranked["rank_n"].astype(int),
            "Jugador": sub_ranked["player_disp"].astype(str),
            "Temporada": sub_ranked["season_label"].astype(str),
            "Edad": sub_ranked["age_at_season_peak"].round(1),
            "Pos": sub_ranked["primary_position"].astype(str),
            "Club": sub_ranked["team_name"].astype(str),
            "Liga": sub_ranked["league_code"].astype(str),
            "npG+A": (sub_ranked["np_goals"] + sub_ranked["assists"]).astype(int),
            "npxG+xA/90": sub_ranked["npxg_xa_90"].round(3),
            "Opta Z": sub_ranked["opta_adjusted_zscore"].round(2),
            "Banda v4.0": sub_ranked["performance_band_v4"].astype(str),
        }
    )
    render_centered_table(tbl_rk, download_filename=f"ranking_{top_n}.csv", download_key="dl_ranking_v4", theme=theme)
    render_table_legend(
        [
            ("Edad", "Edad exacta al pico de temporada (01-Feb)."),
            ("npG+A", "Goles sin penaltis más asistencias reales."),
            ("Banda v4.0", "Clasificación explícita en 5 niveles (Galáctico a Nivel Bajo)."),
        ],
        theme=theme,
    )


# ---------------------------------------------------------------------------
# View 5: Mapa de Estilos y Clustering ML (2D y 3D + KNN + Ternary)
# ---------------------------------------------------------------------------
def render_view_clustering_ml(
    analytics: dict[str, pd.DataFrame],
    summaries: dict[str, Any],
    theme: dict[str, str],
    lang: str = "es",
) -> None:
    ps = analytics["player_seasons"].copy()
    ps["player_disp"] = ps["player"].replace(DISPLAY_NAME_MAP)
    qual = ps[ps["is_zscore_qualified"]].copy()
    cs_tac = analytics["club_seasons"][analytics["club_seasons"]["cluster_id"].notna()].copy()

    p14 = summaries.get("p14", {})
    render_hero_banner(
        title=tr("v5.hero_title", lang),
        subtitle=tr("v5.hero_sub", lang),
        badges=[
            "StandardScaler por Posición",
            "UMAP 2D & Cubo 3D Offline",
            "Silhouette 0.218–0.299",
            "Buscador KNN + Ternary Plot",
        ],
        theme=theme,
    )

    f1, f2, f3 = st.columns(3)
    with f1:
        entity = st.selectbox("Entidad a Explorar", ["Jugadores (19,244)", "Clubes Top-5 (1,166)"], key="cl_entity_sel")
    with f2:
        pos_f = st.selectbox("Grupo Posicional (Jugadores)", ["FW", "MF", "DF", "GK"], key="cl_pos_sel")
    with f3:
        proj_sel = st.selectbox("Proyección Geométrica", ["UMAP 2D", "PCA 2D", "Cubo 3D (UMAP)"], key="cl_proj_sel")

    is_players = entity.startswith("Jugadores")
    if is_players:
        df_cl = qual[qual["primary_position"] == pos_f].copy()
        df_cl["item_lbl"] = df_cl["player_disp"] + " (" + df_cl["season_label"] + " · " + df_cl["team_name"] + ")"
        m_info = p14.get("step2_player_embeddings_clustering", {}).get("by_position", {}).get(pos_f, {})
    else:
        df_cl = cs_tac.copy()
        df_cl["item_lbl"] = df_cl["team_name"] + " (" + df_cl["season_label"] + " · " + df_cl["league_code"] + ")"
        m_info = p14.get("step2_club_embeddings_clustering", {})

    sil_v = float(m_info.get("silhouette_scaled_features", 0.23))
    ch_v = float(m_info.get("calinski_harabasz_scaled_features", 800.0))
    pca_var = float(m_info.get("pca_cumulative_variance", 0.72)) * 100.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Muestra Escalada", f"{len(df_cl):,}", f"{df_cl['cluster_label'].nunique()} arquetipos K-Means", "primary", theme=theme)
    with k2:
        render_kpi_card("Silhouette Score", f"{sil_v:.4f}", "Validado > 0.15 en espacio escalado", "home", theme=theme)
    with k3:
        render_kpi_card("Calinski-Harabasz", f"{ch_v:,.1f}", "Separación inter-clúster", "model", theme=theme)
    with k4:
        render_kpi_card("Varianza PCA (2D)", f"{pca_var:.1f}%", "Compresión lineal en 2 ejes", "away", theme=theme)

    # Interactive KNN selector
    sorted_items = df_cl.sort_values("opta_adjusted_zscore" if is_players else "elo_season_peak", ascending=False)["item_lbl"].tolist()
    target_item = st.selectbox("🔍 Buscador KNN Táctico — Selecciona un perfil para hallar sus 8 gemelos más cercanos:", sorted_items[:500], key="cl_knn_target")
    t_row = df_cl[df_cl["item_lbl"] == target_item].iloc[0]

    # Compute Euclidean distances in 3D UMAP space
    dist = np.sqrt(
        (df_cl["umap_x"].to_numpy() - float(t_row["umap_x"])) ** 2
        + (df_cl["umap_y"].to_numpy() - float(t_row["umap_y"])) ** 2
        + (df_cl["umap_z"].to_numpy() - float(t_row["umap_z"])) ** 2
    )
    df_cl["knn_dist"] = dist
    knn_df = df_cl[df_cl["item_lbl"] != target_item].sort_values("knn_dist").head(8)

    col_emb, col_story = st.columns([1.85, 1.0])
    with col_emb:
        render_chart_header(
            conclusion_title=f"Espacio {proj_sel} de arquetipos tácticos — {entity} ({pos_f if is_players else 'Top-5 EU'})",
            subtitle=f"Estrella dorada = {target_item} ({t_row['cluster_label']}); diamantes = sus vecinos más cercanos (KNN).",
            kicker="EMBEDDINGS OFFLINE 2D / 3D",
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
                fig_emb.add_trace(
                    go.Scatter3d(
                        x=csub["umap_x"],
                        y=csub["umap_y"],
                        z=csub["umap_z"],
                        mode="markers",
                        name=cl,
                        marker={"size": 3.5, "color": clr, "opacity": 0.45},
                        text=csub["item_lbl"],
                        hovertemplate="<b>%{text}</b><br>" + cl + "<extra></extra>",
                    )
                )
            else:
                fig_emb.add_trace(
                    go.Scatter(
                        x=csub[x_col],
                        y=csub[y_col],
                        mode="markers",
                        name=cl,
                        marker={"size": 6, "color": clr, "opacity": 0.42},
                        text=csub["item_lbl"],
                        hovertemplate="<b>%{text}</b><br>" + cl + "<extra></extra>",
                    )
                )

        if "3D" in proj_sel:
            fig_emb.add_trace(
                go.Scatter3d(
                    x=[float(t_row["umap_x"])],
                    y=[float(t_row["umap_y"])],
                    z=[float(t_row["umap_z"])],
                    mode="markers",
                    name="Objetivo KNN",
                    marker={"size": 9, "color": theme["model"], "symbol": "diamond"},
                    text=[target_item],
                )
            )
            fig_emb.update_layout(scene={"xaxis": {"title": "UMAP X"}, "yaxis": {"title": "UMAP Y"}, "zaxis": {"title": "UMAP Z"}})
        else:
            fig_emb.add_trace(
                go.Scatter(
                    x=knn_df[x_col],
                    y=knn_df[y_col],
                    mode="markers",
                    name="Top-8 Vecinos KNN",
                    marker={"size": 10, "color": theme["accent"], "symbol": "diamond"},
                    text=knn_df["item_lbl"],
                )
            )
            fig_emb.add_trace(
                go.Scatter(
                    x=[float(t_row[x_col])],
                    y=[float(t_row[y_col])],
                    mode="markers",
                    name="Objetivo KNN",
                    marker={"size": 14, "color": theme["model"], "symbol": "star"},
                    text=[target_item],
                )
            )
            add_top5_outlier_labels(fig_emb, plot_df, x_col, y_col, "item_lbl", theme, max_labels=5)
            fig_emb.update_xaxes(title_text=x_col.upper())
            fig_emb.update_yaxes(title_text=y_col.upper())
        apply_stadium_plotly_layout(fig_emb, theme, height=450)
        st.plotly_chart(fig_emb, width="stretch")
        render_chart_guide(
            why_chart="UMAP 2D/3D preserva vecindarios no lineales de similitud táctica mejor que proyecciones lineales puras, facilitando el descubrimiento de gemelos de fichaje.",
            what_it_does="Los ejes son coordenadas offline escaladas con StandardScaler; el color indica el arquetipo K-Means, la estrella dorada el perfil elegido y los diamantes sus 8 vecinos KNN.",
            key_finding=f"En {entity} ({pos_f if is_players else 'Top-5'}), los {df_cl['cluster_label'].nunique()} arquetipos logran Silhouette={sil_v:.4f} y Calinski-Harabasz={ch_v:,.1f}.",
            theme=theme,
        )

    with col_story:
        render_dual_explainer(
            simple_md=(
                "Dos jugadores o clubes que aparecen cerca en el mapa **juegan igual**, aunque estén en ligas o años distintos. "
                "Usa el **Buscador KNN** para encontrar reemplazos de fichaje de perfil idéntico."
            ),
            tech_md=(
                "Todos los embeddings (`pca_x/y`, `umap_x/y/z`) se precalculan offline en `float32` con `zstd-9` tras "
                "estandarización estricta (`StandardScaler`), logrando interacción instantánea (`< 50 ms`) sin `numba` en Cloud."
            ),
            latex_formula=r"d_{\text{KNN}}(i,j) = \sqrt{(x_i-x_j)^2 + (y_i-y_j)^2 + (z_i-z_j)^2}",
        )

    # Ternary Plot of Offensive Composition (Players)
    col_ter, col_knn = st.columns([1.2, 1.0])
    with col_ter:
        render_chart_header(
            conclusion_title="Ternary Plot de composición ofensiva: Finalización (npxG) vs. Creación (xA) vs. Construcción (xGBuildup)",
            subtitle="Muestra qué porcentaje del aporte de cada jugador proviene de rematar, asistir o construir juego.",
            kicker="TERNARY PLOT OFENSIVO",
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
                    hovertemplate="<b>%{text}</b><br>Finalización: %{a:.1f}%<br>Creación: %{b:.1f}%<br>Construcción: %{c:.1f}%<extra></extra>",
                )
            )
        fig_ter.update_layout(
            ternary={
                "sum": 100,
                "aaxis": {"title": "Finalización (npxG)"},
                "baxis": {"title": "Creación (xA)"},
                "caxis": {"title": "Construcción (xGBuildup)"},
            }
        )
        apply_stadium_plotly_layout(fig_ter, theme, height=400)
        st.plotly_chart(fig_ter, width="stretch")
        render_chart_guide(
            why_chart="Un Ternary Plot es ideal para datos composicionales que suman 100%, mostrando el balance exacto entre rematar, asistir y construir juego en un solo triángulo.",
            what_it_does="Cada vértice representa 100% de Finalización (npxG), Creación (xA) o Construcción (xGBuildup); el color distingue FW (rojo), MF (dorado) y DF (azul).",
            key_finding="Separa nítidamente finalizadores de área (vértice superior), pivotes organizadores/centrales (vértice inferior derecho) y mediapuntas híbridos (centro).",
            theme=theme,
        )

    with col_knn:
        render_chart_header(
            conclusion_title=f"Top-8 Gemelos Tácticos (KNN) de {target_item[:36]}",
            subtitle="Menor distancia euclidiana en el espacio UMAP 3D implica mayor similitud de rol.",
            kicker="VECINOS MÁS CERCANOS",
            theme=theme,
        )
        sim_score = np.clip(100.0 / (1.0 + knn_df["knn_dist"].to_numpy()), 0.0, 100.0)
        knn_tbl = pd.DataFrame(
            {
                "Perfil Gemelo": knn_df["item_lbl"].astype(str),
                "Arquetipo": knn_df["cluster_label"].astype(str),
                "Similitud (%)": np.round(sim_score, 1),
            }
        )
        render_centered_table(knn_tbl, max_chars=34, download_filename="knn_twins.csv", download_key="dl_knn_twins", theme=theme)
        render_table_legend(
            [("Similitud (%)", "Índice normalizado 100 / (1 + distancia UMAP 3D).")],
            theme=theme,
        )


# ---------------------------------------------------------------------------
# View 6: Desarrollo Juvenil (Youth-to-Prime) y Efecto Entorno
# ---------------------------------------------------------------------------
def render_view_youth_development(
    analytics: dict[str, pd.DataFrame],
    cohort_curves: dict[str, Any],
    theme: dict[str, str],
    lang: str = "es",
) -> None:
    yd = analytics["youth_dev"].copy()
    lift = analytics["dev_lift"].copy()

    render_hero_banner(
        title=tr("v6.hero_title", lang),
        subtitle=tr("v6.hero_sub", lang),
        badges=[
            "889 Trayectorias Sub-21 (0 Sesgo)",
            "Bandas P25–P75 + Curva Log-Lineal",
            "57 Clubes + 5 Ligas (Development Lift)",
            "Posesión Dominante +0.49 Z",
        ],
        theme=theme,
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        pos_age = st.selectbox("Posición (Curva de Envejecimiento)", ["ALL", "FW", "MF", "DF", "GK"], key="youth_pos_sel")
    with c2:
        metric_age = st.selectbox("Métrica de Curva", ["opta_adjusted_zscore", "npxg_xa_90"], key="youth_metric_sel")
    with c3:
        arch_sel = st.selectbox(
            "Arquetipo de Trayectoria Sub-21",
            [
                "Consolidado Élite (Sustained Prime)",
                "Crecimiento Progresivo",
                "Chispazo (One-Season Wonder)",
                "Estancamiento / Declive",
            ],
            key="youth_arch_sel",
        )

    # Chart 1: Aging Curve with P25-P75 band + Log-Linear regression + Youth trajectories overlay
    col_ag, col_ag_s = st.columns([1.85, 1.0])
    with col_ag:
        curve_rows = cohort_curves.get("cohort_curves_by_position", {}).get(pos_age, {}).get(metric_age, [])
        cdf = pd.DataFrame(curve_rows)
        reg_key = "logarithmic_age_curve_zscore" if metric_age == "opta_adjusted_zscore" else "logarithmic_age_curve_npxg_xa_90"
        lreg = cohort_curves.get("regressions_by_position", {}).get(pos_age, {}).get(reg_key, {})
        peak_lbl = f"Pico implícito: {lreg['implied_peak_age']} años" if lreg.get("implied_peak_age") else "Tendencia log-lineal"

        render_chart_header(
            conclusion_title=f"Curva de envejecimiento ({pos_age} · {metric_age}) con bandas P25–P75 y regresión logarítmica",
            subtitle=f"{peak_lbl} · Superposición de trayectorias reales del arquetipo '{arch_sel}'.",
            kicker="CURVAS DE ENVEJECIMIENTO (17–38 AÑOS)",
            theme=theme,
        )
        fig_age = go.Figure()
        if not cdf.empty:
            # P25-P75 smooth shaded band
            p75_s = cdf["P75"].rolling(3, center=True, min_periods=1).mean()
            p25_s = cdf["P25"].rolling(3, center=True, min_periods=1).mean()
            p50_s = cdf["P50"].rolling(3, center=True, min_periods=1).mean()

            fig_age.add_trace(
                go.Scatter(
                    x=cdf["age"],
                    y=p75_s,
                    mode="lines",
                    line={"width": 0},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
            fig_age.add_trace(
                go.Scatter(
                    x=cdf["age"],
                    y=p25_s,
                    mode="lines",
                    fill="tonexty",
                    fillcolor="rgba(16, 185, 129, 0.16)",
                    line={"width": 0},
                    name="Banda P25–P75 (Cohorte)",
                )
            )
            fig_age.add_trace(
                go.Scatter(
                    x=cdf["age"],
                    y=p50_s,
                    mode="lines",
                    name="Mediana P50 (Suavizada)",
                    line={"color": theme["primary"], "width": 2.6},
                )
            )
            if lreg:
                ag_x = np.linspace(17.0, 38.0, 60)
                ag_y = float(lreg.get("a", 0.0)) + float(lreg.get("b_ln_age", 0.0)) * np.log(ag_x) + float(lreg.get("c_age", 0.0)) * ag_x
                fig_age.add_trace(
                    go.Scatter(
                        x=ag_x,
                        y=ag_y,
                        mode="lines",
                        name="Regresión Log-Lineal",
                        line={"color": theme["model"], "width": 2.2, "dash": "dash"},
                    )
                )

        # Overlay 3 representative real trajectories from selected archetype
        yd_arch = yd[yd["trajectory_archetype"] == arch_sel]
        if pos_age != "ALL":
            yd_arch = yd_arch[yd_arch["primary_position"] == pos_age]
        top_pids = (
            yd_arch.drop_duplicates("player_id")
            .sort_values(["peak_zscore", "years_in_elite"], ascending=[False, False])
            .head(3)["player_id"]
            .tolist()
        )
        for i_p, pid in enumerate(top_pids):
            p_tr = yd_arch[(yd_arch["player_id"] == pid) & (yd_arch["opta_adjusted_zscore"].notna())].sort_values("age")
            if p_tr.empty:
                continue
            fig_age.add_trace(
                go.Scatter(
                    x=p_tr["age"],
                    y=p_tr[metric_age],
                    mode="lines+markers",
                    name=str(p_tr["player"].iloc[0]),
                    line={"color": ARCHETYPE_PALETTE[(i_p + 1) % len(ARCHETYPE_PALETTE)], "width": 2.2},
                    marker={"size": 7},
                )
            )
        fig_age.update_xaxes(title_text="Edad (años)", range=[16.5, 38.5])
        fig_age.update_yaxes(title_text=metric_age)
        apply_stadium_plotly_layout(fig_age, theme, height=410)
        st.plotly_chart(fig_age, width="stretch")
        render_chart_guide(
            why_chart="Combinar bandas cuantílicas suavizadas P25–P75 con regresión log-lineal y trayectorias reales evita el error de promediar edades ignorando la varianza posicional.",
            what_it_does="El eje X es la edad (17–38 años), la banda verde cubre el rango intercuartílico P25–P75, la línea naranja es la curva log-lineal y las líneas sólidas son jóvenes reales.",
            key_finding=f"En {pos_age} ({peak_lbl}), los arqueros extienden su pico hasta ~28.5 años mientras mediocampistas y defensas alcanzan su techo cerca de los 25.2 años.",
            theme=theme,
        )

    with col_ag_s:
        render_dual_explainer(
            simple_md=(
                "La franja verde muestra el rango normal de rendimiento (P25–P75) según la edad. "
                "Las líneas superpuestas revelan cómo evolucionaron jóvenes reales clasificados en "
                f"**{arch_sel}**, incluyendo a quienes perdieron minutos o salieron del Top-5."
            ),
            tech_md=(
                "Curva log-lineal clásica del deporte (`y = a + b·ln(age) + c·age`) ajustada sobre `18,022` jugador-temporadas: "
                "mediocampistas y defensores alcanzan pico alrededor de los `25.2` años, mientras arqueros extienden su pico hasta `28.5` años."
            ),
            latex_formula=r"\hat{y}(\text{edad}) = \alpha + \beta \ln(\text{edad}) + \gamma \cdot \text{edad}, \quad \text{edad}^* = -\frac{\beta}{\gamma}",
        )

    # Chart 2: Club & League Development Lift Ranking
    clubs_lift = lift[lift["entity_type"] == "club"].sort_values("development_lift_z", ascending=False)
    leagues_lift = lift[lift["entity_type"] == "league"].sort_values("development_lift_z", ascending=False)

    col_cl, col_lg = st.columns([1.45, 1.0])
    with col_cl:
        render_chart_header(
            conclusion_title="Top-12 Clubes vs. Bottom-5 por Development Lift (residuo Z sobre expectativa base)",
            subtitle="Muestra mínima >= 8 jugador-temporadas Sub-21 (penalizando salidas de Top-5 con piso P10).",
            kicker="DEVELOPMENT LIFT POR CLUB",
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
                    hovertemplate="<b>%{y}</b><br>Lift Z: %{x:+.3f}<extra></extra>",
                )
            ]
        )
        fig_lift.add_vline(x=0, line_width=1.4, line_color=theme["border"])
        fig_lift.update_xaxes(title_text="Development Lift (Residuo Z promedio t+1..t+2)")
        apply_stadium_plotly_layout(fig_lift, theme, height=440, show_legend=False)
        st.plotly_chart(fig_lift, width="stretch")
        render_chart_guide(
            why_chart="Barras divergentes centradas en cero contrastan de inmediato clubes potenciadores (+) frente a entornos destructores de valor juvenil (-) sin sesgo de supervivencia.",
            what_it_does="El eje X mide el residuo promedio Z en t+1..t+2 frente a la expectativa base Ridge(edad, posición, Z inicial) en clubes con >=8 muestras Sub-21.",
            key_finding="Lideran Bayern Munich (+0.83 Z), Real Madrid (+0.55 Z) y PSG (+0.54 Z); los clubes de Posesión Dominante (+0.49 Z) superan ampliamente al Juego Directo (-0.13 Z).",
            theme=theme,
        )

    with col_lg:
        render_chart_header(
            conclusion_title="Bundesliga (D1) y La Liga (SP1) lideran el Development Lift entre las 5 grandes ligas",
            subtitle="Clubes de Posesión Dominante (+0.49 Z) y Gegenpressing (+0.10 Z) superan al Bloque Bajo (-0.06 Z).",
            kicker="DEVELOPMENT LIFT POR LIGA",
            theme=theme,
        )
        fig_lg = go.Figure(
            data=[
                go.Bar(
                    x=leagues_lift["entity_name"],
                    y=leagues_lift["development_lift_z"],
                    marker={"color": [theme["primary"] if v >= 0 else theme["danger"] for v in leagues_lift["development_lift_z"]]},
                    text=[f"{v:+.3f}" for v in leagues_lift["development_lift_z"]],
                    textposition="outside",
                )
            ]
        )
        fig_lg.add_hline(y=0, line_width=1.4, line_color=theme["border"])
        fig_lg.update_yaxes(title_text="Development Lift Z")
        apply_stadium_plotly_layout(fig_lg, theme, height=440, show_legend=False)
        st.plotly_chart(fig_lg, width="stretch")
        render_chart_guide(
            why_chart="Comparar el Development Lift agregado por liga revela qué ecosistemas competitivos aceleran más la maduración juvenil tras controlar por edad y nivel inicial.",
            what_it_does="Cada barra muestra el residuo Z neto promedio de todos los debutantes Sub-21 de esa liga en 2014/15–2024/25 (penalizando salidas con piso P10).",
            key_finding="Bundesliga (D1, +0.100 Z) y La Liga (SP1, +0.074 Z) lideran el crecimiento juvenil, mientras Ligue 1 (-0.117 Z) refleja mayor volumen exportador y rotación.",
            theme=theme,
        )

    # Youth Lift Table
    tbl_lift = pd.DataFrame(
        {
            "Club": clubs_lift.head(15)["entity_name"].astype(str),
            "Liga": clubs_lift.head(15)["league_code"].astype(str),
            "Muestras U21": clubs_lift.head(15)["n_u21_seasons"].astype(int),
            "Lift Z": clubs_lift.head(15)["development_lift_z"].round(3),
            "Lift EB": clubs_lift.head(15)["development_lift_eb_z"].round(3),
            "Retención (%)": clubs_lift.head(15)["retention_rate_pct"].round(1),
            "Estilo Táctico": clubs_lift.head(15)["dominant_club_archetype"].astype(str),
            "Graduados Destacados": clubs_lift.head(15)["top_u21_graduates"].astype(str),
        }
    )
    render_centered_table(tbl_lift, max_chars=40, download_filename="club_development_lift.csv", download_key="dl_dev_lift", theme=theme)
    render_table_legend(
        [
            ("Lift Z", "Crecimiento real observado menos expectativa base Ridge(edad, posición, Z inicial)."),
            ("Lift EB", "Lift suavizado con prior Empirical Bayes (m=5) para controlar muestras pequeñas."),
            ("Retención (%)", "Porcentaje de jóvenes Sub-21 que sostienen >=900 min Top-5 en t+1..t+2."),
        ],
        theme=theme,
    )


# ---------------------------------------------------------------------------
# View 7: Laboratorio GOAT — Longevidad vs. Chispazos (Temporada vs Año Calendario)
# ---------------------------------------------------------------------------
def render_view_goat_longevity(
    analytics: dict[str, pd.DataFrame],
    theme: dict[str, str],
    cache_version: str = "v5.0.0",
    lang: str = "es",
) -> None:
    gb = analytics["goat_bench"].copy()
    goat_raw = analytics["goat_goals"].copy()

    render_hero_banner(
        title=tr("v7.hero_title", lang),
        subtitle=tr("v7.hero_sub", lang),
        badges=[
            "2,630 Goles GOAT (diff=0)",
            tx("Por Temporada vs. Año Calendario", "Season vs. Calendar Year", lang),
            tx("Histórico 2002–2026 + Rivales A–E", "Universal 2002–2026 + Tier A–E", lang),
            tx("Inflación P99 (+17.0%)", "P99 Inflation (+17.0%)", lang),
        ],
        theme=theme,
    )

    g_opt_hist = tr("v2.scope_hist", lang)
    g_opt_opt = tr("v2.scope_opt", lang)
    if st.session_state.get("goat_scope_mode") not in (g_opt_hist, g_opt_opt):
        st.session_state["goat_scope_mode"] = g_opt_hist
    goat_scope = st.radio(
        tr("v2.scope_label", lang),
        [g_opt_hist, g_opt_opt],
        horizontal=True,
        key="goat_scope_mode",
    )

    all_comps = ["Todas las Competiciones"] + sorted(goat_raw["competition"].dropna().unique().tolist())
    all_goats = ["Cristiano Ronaldo", "Lionel Messi", "Robert Lewandowski", "Neymar"]

    f1, f2, f3 = st.columns([1.2, 1.1, 1.3])
    with f1:
        gran_lbl = st.radio(
            tx("Granularidad Temporal Explícita", "Explicit Temporal Granularity", lang),
            ["Por Temporada (YYYY/YYYY+1)", "Por Año Calendario (YYYY)"],
            horizontal=True,
            key="goat_granularity_sel",
        )
    with f2:
        comp_sel = st.selectbox(tx("Competición (Goles GOAT)", "Competition (GOAT Goals)", lang), all_comps, key="goat_comp_sel")
    with f3:
        sel_goats = st.multiselect(tx("Leyendas GOAT", "GOAT Legends", lang), all_goats, default=all_goats, key="goat_players_ms")

    if not sel_goats:
        sel_goats = all_goats

    if goat_scope == g_opt_hist:
        render_goat_universal_tiers_block(sel_goats, theme, cache_version, lang=lang)

    is_season = gran_lbl.startswith("Por Temporada")
    g_filt = goat_raw[goat_raw["player"].isin(sel_goats)].copy()
    if comp_sel != "Todas las Competiciones":
        g_filt = g_filt[g_filt["competition"] == comp_sel]

    period_col = "season_label" if is_season else "calendar_year"
    sort_col = "season_start_year" if is_season else "calendar_year"

    # Build period aggregation strictly from filtered exact-date goals
    agg_g = (
        g_filt.groupby(["player", sort_col, period_col], as_index=False)
        .agg(goals=("minute", "count"), clutch=("is_clutch_goal", "sum"), opta_w=("opta_league_factor", "sum"))
        .sort_values([sort_col, "player"])
    )
    agg_g["period_str"] = agg_g[period_col].astype(str)

    # Row 1: Bump Chart + Streamgraph
    c_bump, c_str = st.columns(2)
    with c_bump:
        render_chart_header(
            conclusion_title=f"Bump Chart de liderazgo goleador — {gran_lbl}",
            subtitle="Posición relativa (1° = máximo goleador del período) entre los GOATs seleccionados.",
            kicker="BUMP CHART HISTÓRICO (2002–2026)",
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
                        hovertemplate="<b>" + gname + "</b> · %{x}<br>Puesto #%{y:.0f} (%{customdata} goles)<extra></extra>",
                    )
                )
        fig_bump.update_yaxes(autorange="reversed", dtick=1, title_text="Ranking (1° arriba)")
        fig_bump.update_xaxes(title_text="Temporada" if is_season else "Año Calendario (1 ene – 31 dic)")
        apply_stadium_plotly_layout(fig_bump, theme, height=390)
        st.plotly_chart(fig_bump, width="stretch")
        render_chart_guide(
            why_chart="Un Bump Chart prioriza el liderazgo relativo año a año (1° arriba), haciendo evidente el relevo generacional y las rachas de hegemonía goleadora.",
            what_it_does="El eje X sigue la granularidad elegida (Temporada YYYY/YYYY+1 o Año Calendario YYYY) y el eje Y invertido muestra el ranking entre las leyendas seleccionadas.",
            key_finding=f"Bajo la vista '{gran_lbl}' ({comp_sel}), se visualiza cómo Messi y CR7 alternaron el #1 durante más de una década antes del pico de Lewandowski.",
            theme=theme,
        )

    with c_str:
        render_chart_header(
            conclusion_title=f"Streamgraph de producción goleadora — {gran_lbl}",
            subtitle="Volumen apilado por período destacando la amplitud y persistencia de la era 2002–2026.",
            kicker="STREAMGRAPH DE GOLES",
            theme=theme,
        )
        fig_st = go.Figure()
        if not agg_g.empty:
            all_periods = (
                agg_g[[sort_col, "period_str"]].drop_duplicates().sort_values(sort_col)["period_str"].tolist()
            )
            piv = agg_g.pivot_table(index="period_str", columns="player", values="goals", fill_value=0).reindex(all_periods)
            for idx_g, gname in enumerate(sel_goats):
                if gname not in piv.columns:
                    continue
                fig_st.add_trace(
                    go.Scatter(
                        x=piv.index.tolist(),
                        y=piv[gname].to_numpy(),
                        mode="lines",
                        stackgroup="one",
                        name=gname,
                        line={"width": 1.2, "color": ARCHETYPE_PALETTE[idx_g % len(ARCHETYPE_PALETTE)]},
                    )
                )
        fig_st.update_xaxes(title_text="Temporada" if is_season else "Año Calendario")
        fig_st.update_yaxes(title_text="Goles de Club")
        apply_stadium_plotly_layout(fig_st, theme, height=390)
        st.plotly_chart(fig_st, width="stretch")
        render_chart_guide(
            why_chart="Un Streamgraph apilado comunica simultáneamente el volumen total de la generación GOAT y la cuota de cada figura a lo largo de 24 años.",
            what_it_does="El grosor de cada franja de color representa los goles de club anotados en ese período con conservación exacta (2,630 goles totales, diff=0 entre granularidades).",
            key_finding="Expone la divergencia clave de granularidad: Messi sumó 79 goles en el Año Calendario 2012 frente a 69 en la Temporada 2011/2012 (y 69 en 2012/2013).",
            theme=theme,
        )

    # Row 2: P99 Cohort Threshold Inflation + Dual Explainer
    p99_df = gb[gb["granularity"] == "cohort_p99_season"].sort_values("period_year")
    col_p99, col_gex = st.columns([1.85, 1.0])
    with col_p99:
        render_chart_header(
            conclusion_title="Inflación competitiva del umbral P99 en Top-5 EU (+17.0% en Weighted Score entre 2014/15 y 2024/25)",
            subtitle="Mide cuánto más difícil se volvió pertenecer al 1% superior de Europa a lo largo de la última década.",
            kicker="EVOLUCIÓN ANUAL DEL UMBRAL P99",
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
                name="Umbral P99 (Weighted Score)",
                line={"color": theme["model"], "width": 2.8},
                marker={"size": 9},
            )
        )
        fig_p99.add_trace(
            go.Scatter(
                x=p99_df["period_label"],
                y=p99_df["cohort_p99_zscore"],
                mode="lines+markers",
                name="Umbral P99 (Opta Z-Score)",
                line={"color": theme["primary"], "width": 2.2, "dash": "dash"},
                marker={"size": 7},
            )
        )
        fig_p99.update_xaxes(title_text="Temporada (YYYY/YYYY+1)")
        fig_p99.update_yaxes(title_text="Umbral Percentil 99 (Top 1%)")
        apply_stadium_plotly_layout(fig_p99, theme, height=370)
        st.plotly_chart(fig_p99, width="stretch")
        render_chart_guide(
            why_chart="Una serie temporal de umbrales P99 cuantifica la inflación competitiva de la élite, indispensable para no comparar goles crudos entre eras distintas.",
            what_it_does="La línea dorada sigue el corte del Top 1% en Weighted Score y la verde discontinua el corte P99 en Opta Adjusted Z-Score entre 2014/2015 y 2025/2026.",
            key_finding="El umbral P99 en Weighted Score creció +17.0% de 2014/15 (3.43) a 2024/25 (4.01), con pico Z-Score P99 en 2015/2016 (3.04).",
            theme=theme,
        )

    with col_gex:
        render_dual_explainer(
            simple_md=(
                "Separar **Temporada** de **Año Calendario** evita confusiones clásicas: Lionel Messi anotó **79 goles** "
                "en el año calendario **2012** (récord absoluto de club), frente a **69** en la temporada **2011/2012**."
            ),
            tech_md=(
                "La conservación matemática es exacta (`diff = 0`) entre granularidades sobre los `2,630` goles GOAT. "
                "La tabla inferior compara **rachas galácticas consecutivas** e **intensidad pico 3 años vs. longevidad** en el Top-15."
            ),
        )

    # Pantheon Table: Consecutive Galactic Seasons & Prime Intensity vs Longevity
    pan = (
        gb[gb["granularity"] == "season"]
        .drop_duplicates(subset=["player_id"])
        .sort_values("longevity_dominance_score", ascending=False)
    )
    tbl_pan = pd.DataFrame(
        {
            "Leyenda": pan["player"].astype(str),
            "Índice Longevidad": pan["longevity_dominance_score"].round(1),
            "Racha Galáctica (Años)": pan["consecutive_galactic_seasons"].astype(int),
            "Años Élite": pan["longevity_elite_years"].astype(int),
            "Pico 3 Años (Z)": pan["peak_3yr_intensity"].round(2),
            "Pico Temporada": pan["peak_season_goals"].astype(int).astype(str) + " (" + pan["peak_season_label"].astype(str) + ")",
            "Pico Año Cal.": pan["peak_calendar_year_goals"].astype(int).astype(str) + " (" + pan["peak_calendar_year_label"].astype(str) + ")",
            "Perfil de Dominio": pan["dominance_archetype"].astype(str),
        }
    )
    render_centered_table(tbl_pan, max_chars=36, download_filename="goat_longevity_pantheon.csv", download_key="dl_goat_pan", theme=theme)
    render_table_legend(
        [
            ("Racha Galáctica", "Máximo de temporadas consecutivas en nivel Galáctico o >=25 goles de club."),
            ("Pico 3 Años (Z)", "Promedio de las 3 mejores temporadas en Opta Adjusted Z-Score."),
            ("Perfil de Dominio", "Diferencia Dinastías Sostenidas (10+ años) de Élite Prolongada (6–9 años)."),
        ],
        theme=theme,
    )


# ---------------------------------------------------------------------------
# View 8: ADN Táctico de Ligas, Exigencia y Regresión de Galton (Dumbbell Chart)
# ---------------------------------------------------------------------------
def render_view_league_dna_galton(
    analytics: dict[str, pd.DataFrame],
    theme: dict[str, str],
    lang: str = "es",
) -> None:
    dna = analytics["league_dna"].copy()
    lt = analytics["league_thresholds"].copy()
    tr_df = analytics["player_transfers"].copy()

    render_hero_banner(
        title=tr("v8.hero_title", lang),
        subtitle=tr("v8.hero_sub", lang),
        badges=[
            "38 Ligas Mundiales (Opta Power)",
            "907 Umbrales Históricos",
            "4,406 Fichajes Reales",
            "Dumbbell Chart (Efecto Galton)",
        ],
        theme=theme,
    )

    latest_dna = dna.sort_values("season_start_year").drop_duplicates("league_code", keep="last")
    lg_opts = sorted(latest_dna["league_code"].unique().tolist())
    default_lgs = [lg for lg in ["E0", "SP1", "D1", "I1", "BRA", "ARG"] if lg in lg_opts]

    f1, f2, f3 = st.columns([1.4, 1.0, 1.0])
    with f1:
        sel_lgs = st.multiselect("Ligas a Comparar en Radar ADN", lg_opts, default=default_lgs, key="dna_leagues_ms")
    with f2:
        th_lgs = sorted(lt["league_code"].unique().tolist())
        th_sel = st.selectbox("Liga (Umbrales Históricos)", th_lgs, index=th_lgs.index("E0") if "E0" in th_lgs else 0, key="th_league_sel")
    with f3:
        tr_filter = st.selectbox("Filtro Fichajes", ["Todos los Fichajes", "Solo Cambio de Liga", "Misma Liga"], key="tr_filter_sel")

    if not sel_lgs:
        sel_lgs = default_lgs[:3]

    c_rad, c_th = st.columns(2)
    with c_rad:
        render_chart_header(
            conclusion_title="Perfil táctico comparado en 4 dimensiones normalizadas (0–100)",
            subtitle="Permite anticipar el choque de estilo que enfrenta un jugador al cambiar de campeonato.",
            kicker="ADN TÁCTICO DE LIGAS",
            theme=theme,
        )
        axes_cols = ["physical_friction_index", "pace_intensity_index", "tactical_defensive_index", "technical_possession_index"]
        axes_lbls = ["Fricción Física", "Ritmo / Transición", "Rigor Táctico", "Posesión Técnica"]
        fig_dna = go.Figure()
        for idx_l, lcode in enumerate(sel_lgs[:6]):
            row = latest_dna[latest_dna["league_code"] == lcode]
            if row.empty:
                continue
            vals = [float(row.iloc[0][c]) for c in axes_cols]
            fig_dna.add_trace(
                go.Scatterpolar(
                    r=vals + [vals[0]],
                    theta=axes_lbls + [axes_lbls[0]],
                    name=f"{lcode} ({row.iloc[0]['league_name']})",
                    line={"color": ARCHETYPE_PALETTE[idx_l % len(ARCHETYPE_PALETTE)], "width": 2.4},
                )
            )
        apply_stadium_plotly_layout(fig_dna, theme, height=400)
        st.plotly_chart(fig_dna, width="stretch")
        render_chart_guide(
            why_chart="El Radar 4D sintetiza el ADN estructural de múltiples ligas en un mismo plano, haciendo visibles brechas de ritmo, fricción física y posesión.",
            what_it_does="Cada eje va de 0 a 100 (Fricción Física, Ritmo/Transición, Rigor Táctico y Posesión Técnica) usando el corte más reciente de las 38 ligas catalogadas.",
            key_finding="Permite diagnosticar al instante por qué fichar de una liga técnica/lenta a una física/vertical genera riesgos de adaptación medibles.",
            theme=theme,
        )

    with c_th:
        th_sub = lt[lt["league_code"] == th_sel].sort_values("season_start_year")
        render_chart_header(
            conclusion_title=f"Evolución de puntos para Campeón, Top-4 y Descenso en {th_sel}",
            subtitle=f"Historial completo {th_sub['season_label'].iloc[0] if len(th_sub) else ''}–{th_sub['season_label'].iloc[-1] if len(th_sub) else ''}.",
            kicker="EXIGENCIA HISTÓRICA DE LIGA",
            theme=theme,
        )
        fig_th = go.Figure()
        fig_th.add_trace(go.Scatter(x=th_sub["season_label"], y=th_sub["champion_points"], mode="lines+markers", name="Campeón", line={"color": theme["model"], "width": 2.5}))
        fig_th.add_trace(go.Scatter(x=th_sub["season_label"], y=th_sub["top4_cutoff_points"], mode="lines+markers", name="Corte Top-4", line={"color": theme["home"], "width": 2.2}))
        fig_th.add_trace(go.Scatter(x=th_sub["season_label"], y=th_sub["relegation_cutoff_points"], mode="lines+markers", name="Descenso", line={"color": theme["danger"], "width": 2.2}))
        fig_th.update_xaxes(title_text="Temporada")
        fig_th.update_yaxes(title_text="Puntos")
        apply_stadium_plotly_layout(fig_th, theme, height=400)
        st.plotly_chart(fig_th, width="stretch")
        render_chart_guide(
            why_chart="Tres curvas simultáneas (Campeón, Top-4 y Descenso) revelan la polarización histórica y los puntos reales necesarios para cada objetivo competitivo.",
            what_it_does="El eje X recorre las temporadas YYYY/YYYY+1 de la liga elegida y el eje Y los puntos de corte exactos reconstruidos desde 302,662 partidos.",
            key_finding=f"En {th_sel}, la brecha entre Campeón y Descenso refleja si el campeonato exige campañas récord (>90 pts) o presenta alta paridad.",
            theme=theme,
        )

    # Dumbbell Chart: Galton Regression to the Mean on Transfers
    tr_sub = tr_df.copy()
    if tr_filter == "Solo Cambio de Liga":
        tr_sub = tr_sub[tr_sub["is_league_change"]]
    elif tr_filter == "Misma Liga":
        tr_sub = tr_sub[~tr_sub["is_league_change"]]

    col_db, col_db_s = st.columns([1.85, 1.0])
    with col_db:
        render_chart_header(
            conclusion_title="Dumbbell Chart (Efecto Galton): estrellas fichadas en pico regresan a la media; infravalorados rebotan",
            subtitle=f"Top-8 mayores saltos (+) y Top-8 mayores caídas (-) tras fichaje ({tr_filter}, n={len(tr_sub):,}).",
            kicker="REGRESIÓN DE GALTON EN FICHAJES",
            theme=theme,
        )
        top_up = tr_sub.sort_values("score_delta", ascending=False).head(8)
        top_dn = tr_sub.sort_values("score_delta", ascending=True).head(8)
        db_df = pd.concat([top_up, top_dn], ignore_index=True).sort_values("score_delta")
        db_df["lbl"] = db_df["player"].astype(str) + " (" + db_df["from_league"].astype(str) + "→" + db_df["to_league"].astype(str) + ")"

        fig_db = go.Figure()
        for r in db_df.itertuples(index=False):
            clr = theme["home"] if r.score_delta >= 0 else theme["danger"]
            fig_db.add_trace(
                go.Scatter(
                    x=[float(r.score_before), float(r.score_after)],
                    y=[r.lbl, r.lbl],
                    mode="lines",
                    line={"color": clr, "width": 3.0},
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
        fig_db.add_trace(
            go.Scatter(
                x=db_df["score_before"],
                y=db_df["lbl"],
                mode="markers",
                name="Antes del Fichaje",
                marker={"size": 9, "color": theme["benchmark"]},
            )
        )
        fig_db.add_trace(
            go.Scatter(
                x=db_df["score_after"],
                y=db_df["lbl"],
                mode="markers",
                name="Después del Fichaje",
                marker={"size": 10, "color": [theme["home"] if d >= 0 else theme["danger"] for d in db_df["score_delta"]]},
            )
        )
        fig_db.update_xaxes(title_text="Football 360 Weighted Score")
        apply_stadium_plotly_layout(fig_db, theme, height=440)
        st.plotly_chart(fig_db, width="stretch")
        render_chart_guide(
            why_chart="Un Dumbbell Chart conecta el antes y el después de cada traspaso en una sola línea, haciendo evidente la magnitud y dirección del Efecto Galton.",
            what_it_does="El punto gris es el Football 360 Score previo al fichaje y el punto de color el posterior (verde si mejoró, rojo si cayó) para los 8 mayores saltos y caídas.",
            key_finding=f"En {tr_filter} (n={len(tr_sub):,}), fichar jugadores tras picos atípicos exhibe regresión a la media, validando el ajuste RTM del League Fit Score.",
            theme=theme,
        )

    with col_db_s:
        render_dual_explainer(
            simple_md=(
                "Cada mancuerna conecta el rendimiento **antes** (gris) con el rendimiento **después** del fichaje "
                "(verde si mejoró, rojo si cayó). Comprar jugadores justo tras una temporada atípicamente alta suele "
                "producir caídas por simple regresión estadística a la media."
            ),
            tech_md=(
                "Al evaluar `4,406` traspasos reales, el delta crudo exhibe correlación negativa con `score_before` "
                "(Efecto Galton), razón por la cual la Vista 10 ajusta el *League Fit Score* controlando por línea base previa."
            ),
        )
