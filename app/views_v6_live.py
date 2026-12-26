"""v7.0.0 Dedicated Tactical & Live Views (Views 7, 10, 11).

Splits ex-View 13 cleanly into three focused, zero-clutter views:
  - View 7: Tactical Style Clash (4x4 Matrix + Specific Club Style Vulnerability Lookup)
  - View 10: Upcoming Match Schedule & Ranked Predictions (#1-#6) + Unified Free Match Simulator
  - View 11: 2026/27 Active Stars Productivity Tracker (with mandatory table legend & zero float32 noise)

Strict UI Invariants:
  - 100% Bilingual (ES / EN) + Dual Theme (Dark / Light) with opaque Fullscreen Plotly backgrounds.
  - 100% AST Triple Parity (st.plotly_chart == apply_stadium_plotly_layout == render_chart_guide).
  - Zero empty placeholder charts, zero hardcoded colors/OS paths, zero external API calls on render.
"""

from __future__ import annotations

import html
import importlib
import json
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import poisson

MODULE_VERSION = "v7.0.1"

try:
    import app.ui_theme as _ui_theme_mod

    if getattr(_ui_theme_mod, "MODULE_VERSION", None) != MODULE_VERSION:
        _ui_theme_mod = importlib.reload(_ui_theme_mod)
    from app.ui_theme import (
        PLOTLY_CONFIG,
        _safe_float,
        _safe_int,
        apply_stadium_plotly_layout,
        render_callout_box,
        render_centered_table,
        render_chart_guide,
        render_chart_header,
        render_dual_explainer,
        render_hero_banner,
        render_html,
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
        apply_stadium_plotly_layout,
        render_callout_box,
        render_centered_table,
        render_chart_guide,
        render_chart_header,
        render_dual_explainer,
        render_hero_banner,
        render_html,
        render_kpi_card,
        render_table_legend,
        tr,
    )

from src.features.elo_engine import davidson_3way_probs
from src.models.poisson_baseline import dixon_coles_matrix_probs


TOP5_CODES = {"E0", "SP1", "I1", "D1", "F1"}

STYLE_EN_DISPLAY: dict[str, str] = {
    "Posesión Dominante": "Dominant Possession",
    "Gegenpressing Vertical": "Vertical Gegenpressing",
    "Bloque Bajo Contragolpeador": "Low-Block Counter",
    "Juego Directo Físico": "Direct Physical",
}


def _display_style(style_es: str, lang: str) -> str:
    return STYLE_EN_DISPLAY.get(style_es, style_es) if lang == "en" else style_es


def _tx(es: str, en: str, lang: str = "es") -> str:
    return en if str(lang).lower().startswith("en") else es


def _find_opt(options: list[str], needle: str, fallback: int = 0) -> str:
    low = needle.lower()
    for o in options:
        if low in o.lower():
            return o
    return options[min(fallback, len(options) - 1)] if options else ""


def _scoreline_grid_dc(lam_h: float, lam_a: float, rho: float, max_goals: int = 6) -> np.ndarray:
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


def _crest_img_html(logo_url: Any, team_name: str, theme: dict[str, str]) -> str:
    safe_name = html.escape(str(team_name))
    initials = html.escape("".join(w[0] for w in str(team_name).split()[:2]).upper() or "FC")
    badge_bg = theme["badge_bg"]
    border = theme["border"]
    txt = theme["text_primary"]
    if logo_url is not None and pd.notna(logo_url) and str(logo_url).startswith("https://"):
        safe_url = html.escape(str(logo_url))
        return (
            f'<img src="{safe_url}" alt="{safe_name}" '
            f'style="width:36px;height:36px;object-fit:contain;vertical-align:middle;" '
            f'onerror="this.style.display=\'none\';" />'
        )
    return (
        f'<span style="display:inline-flex;align-items:center;justify-content:center;'
        f'width:34px;height:34px;border-radius:50%;background:{badge_bg};'
        f'border:1px solid {border};color:{txt};font-weight:700;font-size:0.75rem;">'
        f"{initials}</span>"
    )


def _format_lineup_badge(status: Any, lang: str) -> str:
    st_low = str(status or "").strip().lower()
    if st_low == "confirmed":
        return f"🟢 {tr('live.lineup_confirmed', lang)}"
    if st_low == "predicted":
        return f"🟡 {tr('live.lineup_predicted', lang)}"
    return f"⚪ {tr('live.lineup_unavailable', lang)}"


def _reweight_for_short_tournament(
    preds_df: pd.DataFrame,
    matrix_df: pd.DataFrame,
    force_short: bool,
) -> pd.DataFrame:
    """In-memory fast re-weighting when user toggles Short Tournament Mode ON (zero disk/API)."""
    if not force_short or preds_df.empty:
        return preds_df

    cell_map = {
        (str(r["style_a"]), str(r["style_b"])): (float(r["goals_multiplier_a"]), float(r["goals_multiplier_b"]))
        for r in matrix_df.to_dict(orient="records")
    }
    df = preds_df.copy()
    new_records: list[dict[str, Any]] = []

    for rec in df.to_dict(orient="records"):
        if bool(rec.get("is_short_tournament_mode", False)):
            new_records.append(rec)
            continue

        ma, mb = cell_map.get((str(rec.get("style_home", "")), str(rec.get("style_away", ""))), (1.0, 1.0))
        ratio_a = ma / max(1.0 + 0.65 * (ma - 1.0), 0.5)
        ratio_b = mb / max(1.0 + 0.65 * (mb - 1.0), 0.5)
        lam_h = float(np.clip(float(rec["lam_home"]) * ratio_a, 0.15, 4.50))
        lam_a = float(np.clip(float(rec["lam_away"]) * ratio_b, 0.15, 4.50))

        dc = dixon_coles_matrix_probs(np.array([lam_h]), np.array([lam_a]), rho=-0.1186, max_goals=6)
        p1_dc, px_dc, p2_dc = dc["probs_1x2"][0]
        p1_elo, px_elo, p2_elo = davidson_3way_probs(float(rec["elo_diff_with_adv"]) * 0.90)

        p1 = 0.85 * float(p1_dc) + 0.15 * float(p1_elo)
        px = 0.85 * float(px_dc) + 0.15 * float(px_elo)
        p2 = 0.85 * float(p2_dc) + 0.15 * float(p2_elo)
        s = p1 + px + p2
        p1, px, p2 = p1 / s, px / s, p2 / s

        p_1x, p_x2 = p1 + px, px + p2
        p_o25 = float(dc["prob_over25"][0])
        p_u25 = 1.0 - p_o25
        p_by = float(dc["prob_btts"][0])
        p_bn = 1.0 - p_by

        dc_es, dc_en, dc_p, dc_k = (
            ("Doble Oportunidad 1X", "Double Chance 1X", p_1x, "1X")
            if p_1x >= p_x2
            else ("Doble Oportunidad X2", "Double Chance X2", p_x2, "X2")
        )
        ou_es, ou_en, ou_p, ou_k = (
            ("Más de 2.5 Goles", "Over 2.5 Goals", p_o25, "O25")
            if p_o25 >= p_u25
            else ("Menos de 2.5 Goles", "Under 2.5 Goals", p_u25, "U25")
        )
        bt_es, bt_en, bt_p, bt_k = (
            ("Ambos Anotan (Sí)", "Both Teams Score (Yes)", p_by, "BTTS_YES")
            if p_by >= p_bn
            else ("Ambos Anotan (No)", "Both Teams Score (No)", p_bn, "BTTS_NO")
        )
        six = sorted(
            [
                {"market_key": "1", "label_es": "Victoria Local (1)", "label_en": "Home Win (1)", "prob": round(p1, 6)},
                {"market_key": "X", "label_es": "Empate (X)", "label_en": "Draw (X)", "prob": round(px, 6)},
                {"market_key": "2", "label_es": "Victoria Visita (2)", "label_en": "Away Win (2)", "prob": round(p2, 6)},
                {"market_key": dc_k, "label_es": dc_es, "label_en": dc_en, "prob": round(dc_p, 6)},
                {"market_key": ou_k, "label_es": ou_es, "label_en": ou_en, "prob": round(ou_p, 6)},
                {"market_key": bt_k, "label_es": bt_es, "label_en": bt_en, "prob": round(bt_p, 6)},
            ],
            key=lambda m: (-m["prob"], m["market_key"]),
        )
        for r_i, item in enumerate(six, start=1):
            item["rank"] = r_i

        rec["is_short_tournament_mode"] = True
        rec["lam_home"] = lam_h
        rec["lam_away"] = lam_a
        rec["prob_1"], rec["prob_x"], rec["prob_2"] = p1, px, p2
        rec["prob_1x"], rec["prob_x2"] = p_1x, p_x2
        rec["prob_over25"], rec["prob_under25"] = p_o25, p_u25
        rec["prob_btts_yes"], rec["prob_btts_no"] = p_by, p_bn
        rec["top1_market_label"], rec["top1_prob"] = six[0]["label_es"], six[0]["prob"]
        rec["top2_market_label"], rec["top2_prob"] = six[1]["label_es"], six[1]["prob"]
        rec["top3_market_label"], rec["top3_prob"] = six[2]["label_es"], six[2]["prob"]
        rec["market_ranking_json"] = json.dumps(six, ensure_ascii=False)
        if "Modo Torneo Corto" not in str(rec.get("tactical_insight_es", "")):
            rec["tactical_insight_es"] = str(rec.get("tactical_insight_es", "")) + " [Modo Torneo Corto activo]"
            rec["tactical_insight_en"] = str(rec.get("tactical_insight_en", "")) + " [Short Tournament Mode active]"
        new_records.append(rec)

    return pd.DataFrame(new_records)


# =============================================================================
# VIEW 7 — Choque de Estilos Tácticos (4x4 y por Club Específico)
# =============================================================================
def render_view_tactical_clash_v7(
    v6_tables: dict[str, pd.DataFrame],
    summaries: dict[str, Any],
    theme: dict[str, str],
    lang: str = "es",
) -> None:
    """Render dedicated View 7: 4x4 Tactical Style Matrix + Specific Club Vulnerability Lookup."""
    matrix_df = v6_tables.get("tactical_4x4", pd.DataFrame())
    vuln_df = v6_tables.get("club_style_vuln", pd.DataFrame())
    tactical_summary = summaries.get("tactical_4x4", {})

    render_hero_banner(
        title=tr("v7.hero_title", lang),
        subtitle=tr("v7.hero_sub", lang),
        badges=[
            _tx("Matriz Empírica 4×4 (21,439 partidos)", "Empirical 4×4 Matrix (21,439 matches)", lang),
            _tx(f"{vuln_df['team_id'].nunique() if not vuln_df.empty else 0} Clubes Auditados", f"{vuln_df['team_id'].nunique() if not vuln_df.empty else 0} Clubs Audited", lang),
            _tx("Ventaja Ajustada por Elo", "Elo-Adjusted Style Edge", lang),
        ],
        theme=theme,
    )

    # Section A: Global 4x4 Style Clash Heatmap
    render_chart_header(
        conclusion_title=tr("live.matrix_title", lang),
        subtitle=tr("live.matrix_sub", lang),
        kicker=tr("live.matrix_kicker", lang),
        theme=theme,
    )

    metric_choices = {
        tr("live.metric_win_a", lang): ("win_rate_a", 100.0, "{val:.1f}%", "Viridis"),
        tr("live.metric_goals", lang): ("avg_total_goals", 1.0, "{val:.2f}", "YlOrRd"),
        tr("live.metric_draw", lang): ("draw_rate", 100.0, "{val:.1f}%", "Blues"),
    }
    sel_m_lbl = st.selectbox(tr("live.matrix_metric_lbl", lang), list(metric_choices.keys()), key="v6_matrix_metric_sel")
    m_col, m_scale, m_fmt, m_cscale = metric_choices[sel_m_lbl]

    styles_es = [
        "Posesión Dominante",
        "Gegenpressing Vertical",
        "Bloque Bajo Contragolpeador",
        "Juego Directo Físico",
    ]
    styles_disp = [_display_style(s, lang) for s in styles_es]
    z_mat = np.zeros((4, 4), dtype=float)
    text_mat: list[list[str]] = [["" for _ in range(4)] for _ in range(4)]

    for i_a, sa in enumerate(styles_es):
        for i_b, sb in enumerate(styles_es):
            cell = matrix_df[(matrix_df["style_a"] == sa) & (matrix_df["style_b"] == sb)] if not matrix_df.empty else pd.DataFrame()
            if not cell.empty:
                val = float(cell[m_col].iloc[0]) * m_scale
                n_m = int(cell["n_matches"].iloc[0])
                z_mat[i_a, i_b] = val
                text_mat[i_a][i_b] = f"{m_fmt.format(val=val)}<br>(n={n_m})"

    fig_hm = go.Figure(
        go.Heatmap(
            z=z_mat,
            x=styles_disp,
            y=styles_disp,
            text=text_mat,
            texttemplate="%{text}",
            textfont={"size": 12, "color": theme["text_primary"]},
            colorscale=m_cscale,
            colorbar={"title": {"text": sel_m_lbl, "font": {"color": theme["text_primary"]}}, "tickfont": {"color": theme["text_primary"]}},
        )
    )
    fig_hm.update_xaxes(title_text=_tx("Estilo del Visitante (B)", "Away Tactical Style (B)", lang))
    fig_hm.update_yaxes(title_text=_tx("Estilo del Local (A)", "Home Tactical Style (A)", lang), autorange="reversed")
    apply_stadium_plotly_layout(fig_hm, theme, height=420, show_legend=False)
    st.plotly_chart(fig_hm, width="stretch", theme=None, config=PLOTLY_CONFIG)

    top_cases = tactical_summary.get("clearest_neutralization_cases", [])
    top_case_str = top_cases[0]["tactical_insight_en" if lang == "en" else "tactical_insight_es"] if top_cases else "—"
    render_chart_guide(
        why_chart=tr("live.matrix_why", lang),
        what_it_does=tr("live.matrix_what", lang),
        key_finding=tr("live.matrix_find", lang, top_case=top_case_str),
        theme=theme,
        lang=lang,
    )

    # Section B: Specific Club Lookup — Which styles does Real Madrid / Liverpool beat vs struggle against?
    st.markdown("---")
    render_chart_header(
        conclusion_title=_tx(
            "Buscador por Club Específico: ¿qué estilos vence y cuáles neutralizan a cada equipo?",
            "Club-Specific Lookup: Which Styles Does a Club Beat vs. Struggle Against?",
            lang,
        ),
        subtitle=_tx(
            "Historial real de partidos contra los 4 arquetipos tácticos, ajustado por expectativa Elo.",
            "Real match history against all 4 tactical styles, adjusted for pre-match Elo expectation.",
            lang,
        ),
        kicker=_tx("VULNERABILIDAD Y DOMINIO POR CLUB", "CLUB TACTICAL MATCHUP PROFILE", lang),
        theme=theme,
    )

    if vuln_df.empty:
        st.info(tr("ui.no_records", lang))
        return

    v_clubs = (
        vuln_df.groupby(["team_id", "team_name", "league_code"], as_index=False)["n_matches"]
        .sum()
        .sort_values("n_matches", ascending=False)
    )
    v_clubs["lbl"] = v_clubs["team_name"].astype(str) + " (" + v_clubs["league_code"].astype(str) + ")"
    club_opts = v_clubs["lbl"].tolist()
    lbl_to_tid = v_clubs.set_index("lbl")["team_id"].to_dict()

    if "v7_club_vuln_sel" not in st.session_state or st.session_state["v7_club_vuln_sel"] not in club_opts:
        st.session_state["v7_club_vuln_sel"] = _find_opt(club_opts, "Real Madrid", 0)

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        if st.button("🇪🇸 Real Madrid", key="btn_vuln_rm", width="stretch"):
            st.session_state["v7_club_vuln_sel"] = _find_opt(club_opts, "Real Madrid", 0)
    with b2:
        if st.button("🏴󠁧󠁢󠁥󠁮󠁧󠁿 Liverpool", key="btn_vuln_liv", width="stretch"):
            st.session_state["v7_club_vuln_sel"] = _find_opt(club_opts, "Liverpool", 0)
    with b3:
        if st.button("🇪🇸 Barcelona", key="btn_vuln_bar", width="stretch"):
            st.session_state["v7_club_vuln_sel"] = _find_opt(club_opts, "Barcelona", 0)
    with b4:
        if st.button("🏴󠁧󠁢󠁥󠁮󠁧󠁿 Manchester City", key="btn_vuln_mci", width="stretch"):
            st.session_state["v7_club_vuln_sel"] = _find_opt(club_opts, "Manchester City", 0)

    sel_club_lbl = st.selectbox(
        _tx("Elegir Club a Auditar", "Select Club to Audit", lang),
        club_opts,
        key="v7_club_vuln_sel",
    )
    sel_tid = lbl_to_tid[sel_club_lbl]
    csub = vuln_df[vuln_df["team_id"] == sel_tid].sort_values("ppg", ascending=False).copy()
    c_name = str(csub["team_name"].iloc[0])
    c_style = _display_style(str(csub["club_current_style"].iloc[0]), lang)

    best_row = csub.iloc[0]
    worst_row = csub.iloc[-1]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(_tx("Estilo Propio Reciente", "Current Club Style", lang), c_style, str(csub["league_code"].iloc[0]), "primary", theme=theme)
    with k2:
        render_kpi_card(
            _tx("Mejor Emparejamiento", "Best Style Matchup", lang),
            _display_style(str(best_row["opponent_style"]), lang),
            f"{float(best_row['ppg']):.2f} PPG · {float(best_row['win_rate'])*100:.1f}% Vic.",
            "home",
            theme=theme,
        )
    with k3:
        render_kpi_card(
            _tx("Estilo que Más le Cuesta", "Toughest Style Matchup", lang),
            _display_style(str(worst_row["opponent_style"]), lang),
            f"{float(worst_row['ppg']):.2f} PPG · {float(worst_row['loss_rate'])*100:.1f}% Der.",
            "danger",
            theme=theme,
        )
    with k4:
        render_kpi_card(
            _tx("Muestra Histórica Total", "Total Profiled Matches", lang),
            f"{int(csub['n_matches'].sum())}",
            _tx("Partidos frente a rivales perfilados", "Matches vs. profiled opponents", lang),
            "away",
            theme=theme,
        )

    csub["style_disp"] = csub["opponent_style"].apply(lambda s: _display_style(str(s), lang))
    fig_cv = go.Figure()
    fig_cv.add_trace(
        go.Bar(
            y=csub["style_disp"],
            x=csub["win_rate"] * 100.0,
            orientation="h",
            name=_tx("% Victoria", "Win %", lang),
            marker={"color": theme["home"]},
            text=[f"{v*100:.1f}%" for v in csub["win_rate"]],
            textposition="inside",
        )
    )
    fig_cv.add_trace(
        go.Bar(
            y=csub["style_disp"],
            x=csub["draw_rate"] * 100.0,
            orientation="h",
            name=_tx("% Empate", "Draw %", lang),
            marker={"color": theme["model"]},
            text=[f"{v*100:.1f}%" for v in csub["draw_rate"]],
            textposition="inside",
        )
    )
    fig_cv.add_trace(
        go.Bar(
            y=csub["style_disp"],
            x=csub["loss_rate"] * 100.0,
            orientation="h",
            name=_tx("% Derrota", "Loss %", lang),
            marker={"color": theme["danger"]},
            text=[f"{v*100:.1f}%" for v in csub["loss_rate"]],
            textposition="inside",
        )
    )
    fig_cv.update_layout(barmode="stack")
    fig_cv.update_yaxes(autorange="reversed")
    fig_cv.update_xaxes(title_text=_tx("Distribución de Resultados (%)", "Outcome Share (%)", lang), range=[0, 102])
    apply_stadium_plotly_layout(fig_cv, theme, height=340)
    st.plotly_chart(fig_cv, width="stretch", theme=None, config=PLOTLY_CONFIG)
    render_chart_guide(
        why_chart=_tx(
            "Las barras apiladas al 100% muestran de un vistazo el reparto real de victorias, empates y derrotas del club ante cada estilo rival.",
            "100% stacked horizontal bars reveal at a glance the real Win/Draw/Loss breakdown against every rival tactical style.",
            lang,
        ),
        what_it_does=_tx(
            "Cada fila es un estilo rival ordenado de mayor a menor PPG; verde = % victorias, dorado = % empates, rojo = % derrotas.",
            "Each row is an opponent style sorted by descending PPG; green = Win %, gold = Draw %, red = Loss %.",
            lang,
        ),
        key_finding=_tx(
            f"{c_name} logra su mejor rendimiento frente a {_display_style(str(best_row['opponent_style']), lang)} ({float(best_row['ppg']):.2f} PPG, ventaja Elo {float(best_row['elo_adjusted_edge'])*100:+.1f} pp) y sufre más ante {_display_style(str(worst_row['opponent_style']), lang)} ({float(worst_row['ppg']):.2f} PPG).",
            f"{c_name} performs strongest vs. {_display_style(str(best_row['opponent_style']), lang)} ({float(best_row['ppg']):.2f} PPG, Elo edge {float(best_row['elo_adjusted_edge'])*100:+.1f} pp) and struggles most vs. {_display_style(str(worst_row['opponent_style']), lang)} ({float(worst_row['ppg']):.2f} PPG).",
            lang,
        ),
        theme=theme,
        lang=lang,
    )

    vtbl = pd.DataFrame(
        {
            _tx("Estilo del Rival", "Opponent Style", lang): csub["style_disp"],
            _tx("Partidos", "Matches", lang): csub["n_matches"].astype(int),
            _tx("% Victoria", "Win %", lang): csub["win_rate"] * 100.0,
            _tx("% Empate", "Draw %", lang): csub["draw_rate"] * 100.0,
            _tx("% Derrota", "Loss %", lang): csub["loss_rate"] * 100.0,
            "PPG": csub["ppg"],
            _tx("Dif. xG", "xG Diff", lang): csub["avg_xg_diff"],
            _tx("Ventaja vs. Elo (%)", "Elo Edge (%)", lang): csub["elo_adjusted_edge"] * 100.0,
            _tx("Veredicto", "Verdict", lang): csub["verdict_label"].astype(str),
        }
    )
    render_centered_table(vtbl, download_filename=f"club_style_vuln_{sel_tid}.csv", download_key="dl_v7_club_vuln", theme=theme, lang=lang)
    render_table_legend(
        [
            ("PPG", _tx("Puntos por partido reales contra ese estilo.", "Real points per game against that tactical style.", lang)),
            (_tx("Ventaja vs. Elo (%)", "Elo Edge (%)", lang), _tx("Diferencia entre victorias reales y victorias esperadas por Elo antes del partido.", "Difference between actual win rate and pre-match Elo expected win rate.", lang)),
            (_tx("Dif. xG", "xG Diff", lang), _tx("Balance medio de goles esperados (a favor menos en contra).", "Average expected-goals differential (xG for minus xG against).", lang)),
        ],
        theme=theme,
        lang=lang,
    )


# =============================================================================
# VIEW 10 — Agenda y Predicciones de Próximos Partidos + Simulador Libre
# =============================================================================
def render_view_upcoming_and_sim_v7(
    v6_tables: dict[str, pd.DataFrame],
    clubs: pd.DataFrame,
    poisson_art: dict[str, Any],
    theme: dict[str, str],
    lang: str = "es",
) -> None:
    """Render dedicated View 10: Active 7-day Schedule (#1-#6) + Unified Free Match Simulator."""
    preds_raw = v6_tables.get("upcoming_preds", pd.DataFrame())
    matrix_df = v6_tables.get("tactical_4x4", pd.DataFrame())
    recent_df = v6_tables.get("recent_2627", pd.DataFrame())

    render_hero_banner(
        title=tr("v10.hero_title", lang),
        subtitle=tr("v10.hero_sub", lang),
        badges=[
            _tx(f"{len(preds_raw)} Partidos en Agenda (7 días)", f"{len(preds_raw)} Scheduled Fixtures (7d)", lang),
            _tx("Ranking Automático #1 a #6", "Automatic #1 to #6 Ranking", lang),
            _tx("Simulador Libre con Choque 4×4", "Free Simulator with 4×4 Adjustment", lang),
        ],
        theme=theme,
    )

    tab_agenda, tab_sim = st.tabs(
        [
            _tx("📅 Agenda Real (Próximos 7 Días)", "📅 Real Schedule (Next 7 Days)", lang),
            _tx("🎛️ Simulador Libre (Cualquier Partido)", "🎛️ Free Simulator (Any Matchup)", lang),
        ]
    )

    # -------------------------------------------------------------------------
    # TAB 1: Active 7-Day Schedule (ONLY leagues with actual scheduled fixtures)
    # -------------------------------------------------------------------------
    with tab_agenda:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card(
                _tx("Próximos Partidos", "Upcoming Fixtures", lang),
                f"{len(preds_raw)}",
                delta=f"{int(preds_raw['league_code'].nunique()) if not preds_raw.empty else 0} " + _tx("ligas activas", "active leagues", lang),
                theme=theme,
            )
        with c2:
            n_odds = int(preds_raw["odds_consensus_H"].notna().sum()) if (not preds_raw.empty and "odds_consensus_H" in preds_raw.columns) else 0
            render_kpi_card(
                _tx("Con Cuotas de Mercado", "With Market Odds", lang),
                f"{n_odds}/{len(preds_raw)}",
                delta=_tx("Consenso sin margen casa", "Devigged consensus", lang),
                theme=theme,
            )
        with c3:
            n_rec = len(recent_df)
            n_xg = int(recent_df["home_xg"].notna().sum()) if (not recent_df.empty and "home_xg" in recent_df.columns) else 0
            render_kpi_card(
                _tx("Resultados Recientes 26/27", "Recent 26/27 Results", lang),
                f"{n_rec}",
                delta=f"{n_xg} " + _tx("con xG real", "with real xG", lang),
                theme=theme,
            )
        with c4:
            avg_top1 = float(preds_raw["top1_prob"].mean()) * 100.0 if (not preds_raw.empty and "top1_prob" in preds_raw.columns) else 0.0
            render_kpi_card(
                _tx("Confianza Media #1", "Avg #1 Confidence", lang),
                f"{avg_top1:.1f}%",
                delta=_tx("Jugada más probable", "Top-ranked market", lang),
                theme=theme,
            )

        render_chart_header(
            conclusion_title=tr("live.block_a_title", lang),
            subtitle=tr("live.block_a_sub", lang),
            kicker=tr("live.block_a_kicker", lang),
            theme=theme,
        )

        # Build league options strictly from leagues that ACTUALLY have fixtures
        avail_leagues = sorted(preds_raw["league_code"].dropna().astype(str).unique().tolist()) if not preds_raw.empty else []
        league_opts = [tr("live.league_all", lang)]
        if any(lg in TOP5_CODES for lg in avail_leagues):
            league_opts.append(tr("live.league_top5", lang))
        league_opts.extend(avail_leagues)

        if st.session_state.get("v6_league_filter") not in league_opts:
            st.session_state["v6_league_filter"] = league_opts[0]

        col_f1, col_f2 = st.columns([2, 1.5])
        with col_f1:
            sel_league = st.selectbox(tr("live.league_filter_lbl", lang), league_opts, key="v6_league_filter")
        with col_f2:
            short_mode_on = st.toggle(
                tr("live.short_mode_lbl", lang),
                value=False,
                help=tr("live.short_mode_help", lang),
                key="v6_short_tournament_toggle",
            )

        preds_active = _reweight_for_short_tournament(preds_raw, matrix_df, force_short=short_mode_on)
        if not preds_active.empty:
            if sel_league == tr("live.league_top5", lang):
                filtered = preds_active[preds_active["league_code"].isin(TOP5_CODES)].copy()
            elif sel_league != tr("live.league_all", lang):
                filtered = preds_active[preds_active["league_code"] == sel_league].copy()
            else:
                filtered = preds_active.copy()
        else:
            filtered = pd.DataFrame()

        if filtered.empty:
            st.info(tr("live.no_fixtures_league", lang))
        else:
            def _lbl_top(row_json: str, rank_idx: int) -> str:
                items = json.loads(row_json)
                it = items[rank_idx]
                lbl = it["label_en"] if lang == "en" else it["label_es"]
                return f"{lbl} ({it['prob']*100:.1f}%)"

            tbl_rows = []
            for r in filtered.to_dict(orient="records"):
                edge_val = r.get("edge_vs_market_pct")
                edge_str = f"{float(edge_val):+.1f}%" if pd.notna(edge_val) else "—"
                tbl_rows.append(
                    {
                        _tx("Fecha", "Date", lang): str(r["match_date"]),
                        _tx("Liga", "League", lang): str(r["league_code"]),
                        _tx("Partido", "Fixture", lang): f"{r['home_team_name']} vs. {r['away_team_name']}",
                        _tx("Jugada #1", "#1 Most Likely", lang): _lbl_top(r["market_ranking_json"], 0),
                        _tx("Jugada #2", "#2 Runner-up", lang): _lbl_top(r["market_ranking_json"], 1),
                        _tx("Ventaja vs. Mercado", "Market Edge", lang): edge_str,
                        _tx("Alineación", "Lineup", lang): _format_lineup_badge(r.get("home_lineup_status"), lang),
                    }
                )
            render_centered_table(
                pd.DataFrame(tbl_rows),
                download_filename="live_upcoming_predictions_2627.csv",
                download_key="dl_v6_upcoming_preds",
                theme=theme,
                lang=lang,
            )
            render_table_legend(
                [
                    (_tx("Ventaja vs. Mercado", "Market Edge", lang), _tx("Diferencia en puntos porcentuales entre el modelo y el promedio de casas de apuestas sin margen.", "Percentage-point gap between model probability and devigged market average.", lang)),
                    (_tx("Alineación", "Lineup", lang), _tx("Confirmada (~1 hora antes) o Probable (hasta 48 horas antes).", "Confirmed (~1h pre-kickoff) or Predicted (up to 48h pre-kickoff).", lang)),
                ],
                theme=theme,
                lang=lang,
            )

            match_labels = [
                f"{r['match_date']} · [{r['league_code']}] {r['home_team_name']} vs. {r['away_team_name']}"
                for r in filtered.to_dict(orient="records")
            ]
            if st.session_state.get("v6_match_rank_sel") not in match_labels:
                st.session_state["v6_match_rank_sel"] = match_labels[0]
            sel_match_lbl = st.selectbox(tr("live.match_selector_lbl", lang), match_labels, key="v6_match_rank_sel")
            sel_row = filtered.iloc[match_labels.index(sel_match_lbl)]

            crest_h = _crest_img_html(sel_row.get("bzzoiro_home_logo_url"), str(sel_row["home_team_name"]), theme)
            crest_a = _crest_img_html(sel_row.get("bzzoiro_away_logo_url"), str(sel_row["away_team_name"]), theme)
            st_h_disp = html.escape(_display_style(str(sel_row["style_home"]), lang))
            st_a_disp = html.escape(_display_style(str(sel_row["style_away"]), lang))
            h_name_esc = html.escape(str(sel_row["home_team_name"]))
            a_name_esc = html.escape(str(sel_row["away_team_name"]))
            stage_esc = html.escape(str(sel_row.get("stage") or "regular-season"))
            xg_lbl = _tx("Goles esp.", "Exp. goals", lang)
            mode_tag = (
                _tx("🏆 Modo Torneo Corto", "🏆 Short Tournament Mode", lang)
                if bool(sel_row["is_short_tournament_mode"])
                else _tx("📊 Modo Liga Regular", "📊 Regular League Mode", lang)
            )

            render_html(
                f"""
                <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:1rem;padding:0.9rem 1.2rem;border-radius:12px;background:{theme['bg_card']};border:1px solid {theme['border']};margin:0.6rem 0 0.8rem 0;">
                <div style="display:flex;align-items:center;gap:0.65rem;">
                {crest_h}
                <div>
                <div style="font-weight:800;font-size:1.02rem;color:{theme['text_primary']};">{h_name_esc}</div>
                <div style="font-size:0.78rem;color:{theme['text_secondary']};">Elo {float(sel_row['elo_home']):.0f} · {st_h_disp} · {xg_lbl}: {float(sel_row['lam_home']):.2f}</div>
                </div>
                </div>
                <div style="text-align:center;">
                <div style="font-size:0.75rem;font-weight:700;color:{theme['accent']};text-transform:uppercase;">{html.escape(str(sel_row['league_name']))} · {stage_esc}</div>
                <div style="font-size:0.8rem;color:{theme['text_secondary']};">{html.escape(str(sel_row['match_date']))} · {html.escape(mode_tag)}</div>
                </div>
                <div style="display:flex;align-items:center;gap:0.65rem;">
                <div style="text-align:right;">
                <div style="font-weight:800;font-size:1.02rem;color:{theme['text_primary']};">{a_name_esc}</div>
                <div style="font-size:0.78rem;color:{theme['text_secondary']};">Elo {float(sel_row['elo_away']):.0f} · {st_a_disp} · {xg_lbl}: {float(sel_row['lam_away']):.2f}</div>
                </div>
                {crest_a}
                </div>
                </div>
                """
            )

            ranked_items = json.loads(str(sel_row["market_ranking_json"]))
            bar_labels = [f"#{it['rank']} · {it['label_en'] if lang == 'en' else it['label_es']}" for it in ranked_items][::-1]
            bar_probs = [float(it["prob"]) * 100.0 for it in ranked_items][::-1]
            bar_colors = [theme["benchmark"], theme["benchmark"], theme["away"], theme["away"], theme["primary"], theme["accent"]]

            render_chart_header(
                conclusion_title=tr("live.rank_chart_title", lang, home=sel_row["home_team_name"], away=sel_row["away_team_name"]),
                subtitle=tr("live.rank_chart_sub", lang, style_h=_display_style(str(sel_row["style_home"]), lang), style_a=_display_style(str(sel_row["style_away"]), lang)),
                kicker=tr("live.rank_chart_kicker", lang),
                theme=theme,
            )

            fig_rank = go.Figure(
                go.Bar(
                    x=bar_probs,
                    y=bar_labels,
                    orientation="h",
                    marker_color=bar_colors,
                    text=[f"{p:.1f}%" for p in bar_probs],
                    textposition="outside",
                    textfont={"color": theme["text_primary"], "size": 12},
                )
            )
            fig_rank.update_xaxes(title_text=_tx("Probabilidad Calibrada (%)", "Calibrated Probability (%)", lang), range=[0, 108])
            fig_rank.update_yaxes(title_text="")
            apply_stadium_plotly_layout(fig_rank, theme, height=340, show_legend=False)
            st.plotly_chart(fig_rank, width="stretch", theme=None, config=PLOTLY_CONFIG)

            insight_txt = str(sel_row["tactical_insight_en"] if lang == "en" else sel_row["tactical_insight_es"])
            render_chart_guide(
                why_chart=tr("live.rank_chart_why", lang),
                what_it_does=tr("live.rank_chart_what", lang),
                key_finding=tr("live.rank_chart_find", lang, insight=insight_txt),
                theme=theme,
                lang=lang,
            )

    # -------------------------------------------------------------------------
    # TAB 2: Free Match Simulator (Unified Dixon-Coles + 4x4 Tactical Multiplier)
    # -------------------------------------------------------------------------
    with tab_sim:
        labels_list = clubs["label"].tolist()
        if "sel_home_club" not in st.session_state:
            st.session_state["sel_home_club"] = _find_opt(labels_list, "Real Madrid (SP1)", 0)
        if "sel_away_club" not in st.session_state:
            st.session_state["sel_away_club"] = _find_opt(labels_list, "Barcelona (SP1)", 1)
        if "sim_scenario_note" not in st.session_state:
            st.session_state["sim_scenario_note"] = _tx(
                "Escenario Base: El Clásico español con ventaja local estándar (+65 pts Elo).",
                "Base Scenario: El Clásico with standard home advantage (+65 Elo pts).",
                lang,
            )

        b1, b2, b3 = st.columns(3)
        with b1:
            if st.button("🟢 Real Madrid vs. Barcelona", key="btn_scen_1", width="stretch"):
                st.session_state["sel_home_club"] = _find_opt(labels_list, "Real Madrid (SP1)", 0)
                st.session_state["sel_away_club"] = _find_opt(labels_list, "Barcelona (SP1)", 1)
                st.session_state["sim_scenario_note"] = _tx("Escenario Base: duelo de élite equilibrado con ligera ventaja local.", "Base Scenario: balanced elite clash with slight home edge.", lang)
        with b2:
            if st.button("🟡 Arsenal vs. Liverpool", key="btn_scen_2", width="stretch"):
                st.session_state["sel_home_club"] = _find_opt(labels_list, "Arsenal (E0)", 0)
                st.session_state["sel_away_club"] = _find_opt(labels_list, "Liverpool (E0)", 1)
                st.session_state["sim_scenario_note"] = _tx("Zona Gris: dos contendientes de Premier separados por margen mínimo.", "Close Call: two Premier League contenders separated by minimal margin.", lang)
        with b3:
            if st.button("🔴 Bayern Munich vs. Augsburg", key="btn_scen_3", width="stretch"):
                st.session_state["sel_home_club"] = _find_opt(labels_list, "Bayern Munich (D1)", 0)
                st.session_state["sel_away_club"] = _find_opt(labels_list, "Augsburg (D1)", 1)
                st.session_state["sim_scenario_note"] = _tx("Sorpresa Real 24/01/2026: Bayern tenía 93.1% de probabilidad pero perdió 1–2.", "Real Upset 2026-01-24: Bayern held 93.1% win odds yet lost 1–2.", lang)

        render_callout_box(_tx("Escenario Activo", "Active Scenario", lang), st.session_state["sim_scenario_note"], tone="model", theme=theme)

        s1, s2, s3 = st.columns([1.2, 1.2, 1.0])
        with s1:
            home_lbl = st.selectbox(_tx("Club Local (A → Z)", "Home Club (A → Z)", lang), labels_list, key="sel_home_club")
        with s2:
            away_lbl = st.selectbox(_tx("Club Visitante (A → Z)", "Away Club (A → Z)", lang), labels_list, key="sel_away_club")
        with s3:
            home_adv = st.slider(_tx("Ventaja Local Elo (pts)", "Home Elo Advantage (pts)", lang), -40, 120, 65, 5, key="slider_home_adv")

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

        # Apply empirical 4x4 tactical style adjustment when both clubs have known styles
        vuln_df = v6_tables.get("club_style_vuln", pd.DataFrame())
        style_note = _tx("Ajuste táctico 4×4: estándar", "4×4 tactical adjustment: standard", lang)
        if not vuln_df.empty and not matrix_df.empty:
            sh = vuln_df[vuln_df["team_id"] == h_row["team_id"]]["club_current_style"]
            sa = vuln_df[vuln_df["team_id"] == a_row["team_id"]]["club_current_style"]
            if len(sh) > 0 and len(sa) > 0:
                s_h, s_a = str(sh.iloc[0]), str(sa.iloc[0])
                cell = matrix_df[(matrix_df["style_a"] == s_h) & (matrix_df["style_b"] == s_a)]
                if not cell.empty:
                    ma = 1.0 + 0.65 * (float(cell["goals_multiplier_a"].iloc[0]) - 1.0)
                    mb = 1.0 + 0.65 * (float(cell["goals_multiplier_b"].iloc[0]) - 1.0)
                    lam_h = float(np.clip(lam_h * ma, 0.15, 4.50))
                    lam_a = float(np.clip(lam_a * mb, 0.15, 4.50))
                    style_note = f"{_display_style(s_h, lang)} vs. {_display_style(s_a, lang)} (×{ma:.2f} / ×{mb:.2f})"

        mat = _scoreline_grid_dc(lam_h, lam_a, float(poisson_art["dixon_coles_rho"]), max_goals=6)
        g = np.arange(7)
        ii, jj = np.meshgrid(g, g, indexing="ij")
        p_h, p_d, p_a = float(mat[ii > jj].sum()), float(mat[ii == jj].sum()), float(mat[ii < jj].sum())
        p_o25 = float(mat[(ii + jj) >= 3].sum())
        p_btts = float(mat[(ii >= 1) & (jj >= 1)].sum())
        best_i, best_j = np.unravel_index(int(np.argmax(mat)), mat.shape)

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card(f"{_tx('Victoria', 'Win', lang)} {h_row['team_name']}", f"{p_h*100:.1f}%", f"{_tx('Cuota justa', 'Fair odds', lang)}: {1/max(p_h,1e-4):.2f}", "home", theme=theme)
        with k2:
            render_kpi_card(_tx("Empate (X)", "Draw (X)", lang), f"{p_d*100:.1f}%", f"{_tx('Cuota justa', 'Fair odds', lang)}: {1/max(p_d,1e-4):.2f}", "model", theme=theme)
        with k3:
            render_kpi_card(f"{_tx('Victoria', 'Win', lang)} {a_row['team_name']}", f"{p_a*100:.1f}%", f"{_tx('Cuota justa', 'Fair odds', lang)}: {1/max(p_a,1e-4):.2f}", "away", theme=theme)
        with k4:
            render_kpi_card(
                _tx("Marcador Más Probable", "Most Likely Score", lang),
                f"{best_i} – {best_j}",
                f"{_tx('Goles esp.', 'Exp. goals', lang)}: {lam_h:.2f}–{lam_a:.2f} · >2.5: {p_o25*100:.1f}% · BTTS: {p_btts*100:.1f}%",
                "primary",
                theme=theme,
            )

        render_chart_header(
            conclusion_title=_tx(f"Matriz exacta de marcadores: {h_row['team_name']} vs. {a_row['team_name']}", f"Exact scoreline probability matrix: {h_row['team_name']} vs. {a_row['team_name']}", lang),
            subtitle=f"{style_note} · {_tx('Probabilidad (%) de cada marcador 0–6 goles.', 'Probability (%) for every 0–6 scoreline.', lang)}",
            kicker=_tx("MATRIZ EXACTA 7×7 (DIXON-COLES + 4×4)", "EXACT 7×7 MATRIX (DIXON-COLES + 4×4)", lang),
            theme=theme,
        )
        fig_sim = go.Figure(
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
        fig_sim.update_xaxes(title_text=f"{_tx('Goles', 'Goals', lang)} {a_row['team_name']}")
        fig_sim.update_yaxes(title_text=f"{_tx('Goles', 'Goals', lang)} {h_row['team_name']}")
        apply_stadium_plotly_layout(fig_sim, theme, height=400, show_legend=False)
        st.plotly_chart(fig_sim, width="stretch", theme=None, config=PLOTLY_CONFIG)
        render_chart_guide(
            why_chart=_tx(
                "Un mapa de calor 7×7 muestra la probabilidad de todos los marcadores exactos a la vez, evitando repetir un gráfico de barras redundante con las tarjetas 1X2 superiores.",
                "A 7×7 heatmap shows every exact scoreline probability simultaneously without duplicating the 1X2 KPI cards above.",
                lang,
            ),
            what_it_does=_tx(
                "Las filas indican los goles del local, las columnas los del visitante y cada celda el % exacto corregido por empate bajo y choque táctico 4×4.",
                "Rows show home goals, columns show away goals, and each cell shows the calibrated scoreline probability adjusted by low-score draw correlation and 4×4 style clash.",
                lang,
            ),
            key_finding=_tx(
                f"El resultado más probable es {best_i}–{best_j} ({mat[best_i, best_j]*100:.1f}%), con goles esperados {lam_h:.2f}–{lam_a:.2f}, >2.5 goles al {p_o25*100:.1f}% y ambos anotan al {p_btts*100:.1f}%.",
                f"The likeliest score is {best_i}–{best_j} ({mat[best_i, best_j]*100:.1f}%), with expected goals {lam_h:.2f}–{lam_a:.2f}, Over 2.5 at {p_o25*100:.1f}% and BTTS at {p_btts*100:.1f}%.",
                lang,
            ),
            theme=theme,
            lang=lang,
            simple_md=_tx(
                "Mueve la **Ventaja Local** a `0` para simular una final en cancha neutral. Este simulador usa el mismo motor de goles + choque de estilos 4×4 que la Agenda Real.",
                "Move **Home Advantage** to `0` to simulate a neutral-venue final. This simulator runs the exact same goal + 4×4 style engine as the Real Schedule.",
                lang,
            ),
            tech_md=_tx(
                "Combina regresión Poisson GLM (Elo + forma reciente 5 partidos) con multiplicador empírico de choque de estilos 4×4 y corrección de correlación de empates bajos (Dixon-Coles).",
                "Combines Poisson GLM (Elo + recent 5-match form) with the empirical 4×4 tactical multiplier and Dixon-Coles low-score draw correction.",
                lang,
            ),
            latex_formula=r"P(X=i, Y=j) = \tau_{\lambda,\mu,\rho}(i,j)\cdot \text{Pois}(i;\lambda)\cdot \text{Pois}(j;\mu)",
        )


# =============================================================================
# VIEW 11 — Tracker de Estrellas 2026/27
# =============================================================================
def render_view_stars_tracker_v7(
    v6_tables: dict[str, pd.DataFrame],
    theme: dict[str, str],
    lang: str = "es",
) -> None:
    """Render dedicated View 11: 2026/27 Active Stars Productivity Tracker."""
    stars_df = v6_tables.get("stars_2627", pd.DataFrame()).copy()

    render_hero_banner(
        title=tr("v11.hero_title", lang),
        subtitle=tr("v11.hero_sub", lang),
        badges=[
            _tx(f"{len(stars_df)} Estrellas Activas 26/27", f"{len(stars_df)} Active 26/27 Stars", lang),
            "CR7 · Messi · Mbappé · Haaland · Lamine Yamal",
            _tx("Proyección de Cierre de Temporada", "Full-Season Pace Projection", lang),
        ],
        theme=theme,
    )

    if stars_df.empty:
        st.info(tr("ui.no_records", lang))
        return

    feat_all = stars_df[stars_df["is_featured_star"]]
    leader_all = stars_df.sort_values("goal_contributions", ascending=False).iloc[0]
    proj_leader = stars_df.sort_values("projected_goals_season", ascending=False).iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(_tx("Jugadores Monitoreados", "Tracked Players", lang), f"{len(stars_df)}", _tx("5 referentes + Top-25", "5 icons + Top-25", lang), "primary", theme=theme)
    with k2:
        avg_npg = float(feat_all["npg_90"].dropna().mean()) if not feat_all.empty else 0.0
        render_kpi_card(_tx("Media npG/90 (5 Iconos)", "Avg npG/90 (5 Icons)", lang), f"{avg_npg:.2f}", _tx("Goles sin penalti / 90m", "Non-penalty goals / 90m", lang), "home", theme=theme)
    with k3:
        render_kpi_card(_tx("Líder G+A Actual", "Current G+A Leader", lang), str(leader_all["player_name"]), f"{int(leader_all['goals'])}G + {int(leader_all['assists'])}A ({leader_all['club']})", "model", theme=theme)
    with k4:
        render_kpi_card(_tx("Mayor Proyección Goles", "Top Goal Projection", lang), f"{float(proj_leader['projected_goals_season']):.1f}", f"{proj_leader['player_name']} ({proj_leader['league_code']})", "away", theme=theme)

    lgs = [_tx("Todas las Ligas", "All Leagues", lang)] + sorted(stars_df["league_code"].dropna().astype(str).unique().tolist())
    sel_lg = st.selectbox(_tx("Filtrar por Competición", "Filter by Competition", lang), lgs, key="v7_stars_league_sel")
    sub = stars_df if sel_lg == lgs[0] else stars_df[stars_df["league_code"] == sel_lg].copy()

    # Table with mandatory legend and zero float32 precision noise
    stbl = pd.DataFrame(
        {
            _tx("Jugador", "Player", lang): sub["player_name"].astype(str),
            "Club": sub["club"].astype(str),
            _tx("Liga", "League", lang): sub["league_code"].astype(str),
            _tx("Edad", "Age", lang): sub["age_as_of_2026_12_26"],
            _tx("PJ", "MP", lang): sub["matches_played"].astype(int),
            _tx("Goles", "Goals", lang): sub["goals"].astype(int),
            _tx("Asist.", "Assists", lang): sub["assists"].astype(int),
            "npG/90": sub["npg_90"],
            "xG": sub["xg"],
            _tx("Proy. Goles", "Proj. Goals", lang): sub["projected_goals_season"],
        }
    )
    render_centered_table(
        stbl,
        download_filename="live_stars_tracker_2627.csv",
        download_key="dl_v6_stars_2627",
        theme=theme,
        lang=lang,
    )
    render_table_legend(
        [
            (_tx("PJ", "MP", lang), _tx("Partidos oficiales jugados en la temporada 2026/27.", "Official matches played in the 2026/27 season.", lang)),
            ("npG/90", _tx("Goles sin penalti anotados cada 90 minutos.", "Non-penalty goals scored per 90 minutes.", lang)),
            ("xG", _tx("Goles esperados acumulados según calidad de tiros.", "Cumulative expected goals from shot quality.", lang)),
            (_tx("Proy. Goles", "Proj. Goals", lang), _tx("Proyección de goles totales al cierre de la campaña manteniendo el ritmo actual.", "Projected end-of-season goal tally at current pace.", lang)),
        ],
        theme=theme,
        lang=lang,
    )

    render_chart_header(
        conclusion_title=tr("live.stars_title", lang),
        subtitle=tr("live.stars_sub", lang),
        kicker=tr("live.stars_kicker", lang),
        theme=theme,
    )

    feat = sub[sub["is_featured_star"]]
    others = sub[~sub["is_featured_star"]]

    fig_stars = go.Figure()
    if not others.empty:
        fig_stars.add_trace(
            go.Scatter(
                x=others["goals_90"],
                y=others["assists_90"],
                mode="markers",
                name=_tx("Top-25 Activos", "Top-25 Active", lang),
                text=others["player_name"] + " (" + others["club"] + ")",
                marker={
                    "size": np.clip(others["goal_contributions"].astype(float) * 0.75 + 7.0, 9.0, 28.0),
                    "color": theme["primary"],
                    "opacity": 0.72,
                    "line": {"width": 1, "color": theme["border"]},
                },
                hovertemplate="%{text}<br>G/90: %{x:.2f} | A/90: %{y:.2f}<extra></extra>",
            )
        )
    if not feat.empty:
        fig_stars.add_trace(
            go.Scatter(
                x=feat["goals_90"],
                y=feat["assists_90"],
                mode="markers+text",
                name=_tx("5 Referentes Destacados", "5 Featured Icons", lang),
                text=feat["player_name"],
                textposition="top center",
                textfont={"color": theme["text_primary"], "size": 11},
                marker={
                    "size": np.clip(feat["goal_contributions"].astype(float) * 0.8 + 11.0, 14.0, 34.0),
                    "color": theme["accent"],
                    "opacity": 0.95,
                    "line": {"width": 1.6, "color": theme["text_primary"]},
                },
                hovertemplate="%{text}<br>G/90: %{x:.2f} | A/90: %{y:.2f}<extra></extra>",
            )
        )
    fig_stars.update_xaxes(title_text=_tx("Goles por 90 min (2026/27)", "Goals per 90 min (2026/27)", lang))
    fig_stars.update_yaxes(title_text=_tx("Asistencias por 90 min (2026/27)", "Assists per 90 min (2026/27)", lang))
    apply_stadium_plotly_layout(fig_stars, theme, height=410)
    st.plotly_chart(fig_stars, width="stretch", theme=None, config=PLOTLY_CONFIG)

    avg_proj = float(feat["projected_goals_season"].dropna().mean()) if not feat.empty else 0.0
    l_row = sub.sort_values("goal_contributions", ascending=False).iloc[0]
    render_chart_guide(
        why_chart=tr("live.stars_why", lang),
        what_it_does=tr("live.stars_what", lang),
        key_finding=tr("live.stars_find", lang, avg_npg=avg_npg, avg_proj=avg_proj, leader=str(l_row["player_name"]), leader_ga=int(l_row["goal_contributions"])),
        theme=theme,
        lang=lang,
    )
