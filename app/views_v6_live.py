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

MODULE_VERSION = "v7.5.1"

try:
    import app.ui_theme as _ui_theme_mod

    if getattr(_ui_theme_mod, "MODULE_VERSION", None) != MODULE_VERSION:
        _ui_theme_mod = importlib.reload(_ui_theme_mod)
    from app.ui_theme import (
        PLOTLY_CONFIG,
        _flat_html,
        _safe_float,
        _safe_int,
        apply_stadium_plotly_layout,
        format_league_label,
        format_peru_datetime,
        render_callout_box,
        render_centered_table,
        render_certainty_meter,
        render_chart_guide,
        render_chart_header,
        render_dual_explainer,
        render_form_badges,
        render_hero_banner,
        render_html,
        render_kpi_card,
        render_price_origin_badge,
        render_stacked_prob_bar,
        render_standings_dimmed_table,
        render_table_legend,
        tr,
    )
except ImportError:
    import ui_theme as _ui_theme_mod

    if getattr(_ui_theme_mod, "MODULE_VERSION", None) != MODULE_VERSION:
        _ui_theme_mod = importlib.reload(_ui_theme_mod)
    from ui_theme import (
        PLOTLY_CONFIG,
        _flat_html,
        _safe_float,
        _safe_int,
        apply_stadium_plotly_layout,
        format_league_label,
        format_peru_datetime,
        render_callout_box,
        render_centered_table,
        render_certainty_meter,
        render_chart_guide,
        render_chart_header,
        render_dual_explainer,
        render_form_badges,
        render_hero_banner,
        render_html,
        render_kpi_card,
        render_price_origin_badge,
        render_stacked_prob_bar,
        render_standings_dimmed_table,
        render_table_legend,
        tr,
    )

from src.analytics.sensitivity_tornado import compute_match_tornado
from src.features.elo_engine import davidson_3way_probs
from src.models.devig import devig_compare
from src.models.neutral_venue import predict_neutral_symmetric
from src.models.poisson_baseline import dixon_coles_matrix_probs
from src.models.prob_metrics import mapd, match_entropy_normalized
from src.models.risk_staking import (
    ValueSanityConfig,
    apply_value_sanity_gates,
    multiple_simultaneous_kelly,
)

try:
    from app.views_v5_addons import load_league_standings_history_lazy
except ImportError:
    from views_v5_addons import load_league_standings_history_lazy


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

    _club_disp_map = {
        "Man City": "Manchester City",
        "Man United": "Manchester United",
        "Ath Madrid": "Atlético Madrid",
        "Ath Bilbao": "Athletic Club",
        "Ein Frankfurt": "Eintracht Frankfurt",
        "Nott'm Forest": "Nottingham Forest",
    }
    v_clubs = (
        vuln_df.groupby(["team_id", "team_name", "league_code"], as_index=False)["n_matches"]
        .sum()
        .sort_values("n_matches", ascending=False)
    )
    v_clubs["team_disp"] = v_clubs["team_name"].astype(str).replace(_club_disp_map)
    v_clubs["lbl"] = [
        f"{t} ({format_league_label(c, lang)})"
        for t, c in zip(v_clubs["team_disp"].astype(str), v_clubs["league_code"].astype(str))
    ]
    club_opts = v_clubs["lbl"].tolist()
    lbl_to_tid = v_clubs.set_index("lbl")["team_id"].to_dict()

    if "v7_club_vuln_sel" not in st.session_state or st.session_state["v7_club_vuln_sel"] not in club_opts:
        st.session_state["v7_club_vuln_sel"] = _find_opt(club_opts, "Real Madrid", 0)

    def _set_v7_club(target_lbl: str) -> None:
        st.session_state["v7_club_vuln_sel"] = target_lbl

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        st.button("🇪🇸 Real Madrid", key="btn_vuln_rm", width="stretch", on_click=_set_v7_club, args=(_find_opt(club_opts, "Real Madrid", 0),))
    with b2:
        st.button("🏴󠁧󠁢󠁥󠁮󠁧󠁿 Liverpool", key="btn_vuln_liv", width="stretch", on_click=_set_v7_club, args=(_find_opt(club_opts, "Liverpool", 0),))
    with b3:
        st.button("🇪🇸 Barcelona", key="btn_vuln_bar", width="stretch", on_click=_set_v7_club, args=(_find_opt(club_opts, "Barcelona", 0),))
    with b4:
        st.button("🏴󠁧󠁢󠁥󠁮󠁧󠁿 Manchester City", key="btn_vuln_mci", width="stretch", on_click=_set_v7_club, args=(_find_opt(club_opts, "Manchester City", 0),))

    sel_club_lbl = st.selectbox(
        _tx("Elegir Club a Auditar", "Select Club to Audit", lang),
        club_opts,
        key="v7_club_vuln_sel",
    )
    sel_tid = lbl_to_tid[sel_club_lbl]
    csub = vuln_df[vuln_df["team_id"] == sel_tid].sort_values("ppg", ascending=False).copy()
    c_name = _club_disp_map.get(str(csub["team_name"].iloc[0]), str(csub["team_name"].iloc[0]))
    c_style = _display_style(str(csub["club_current_style"].iloc[0]), lang)
    c_lg_disp = format_league_label(str(csub["league_code"].iloc[0]), lang)

    best_row = csub.iloc[0]
    worst_row = csub.iloc[-1]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(_tx("Estilo Propio del Club", "Club's Own Style", lang), c_style, c_lg_disp, "primary", theme=theme)
    with k2:
        render_kpi_card(
            _tx("Estilo Rival que Más Domina", "Rival Style Most Dominated", lang),
            _display_style(str(best_row["opponent_style"]), lang),
            f"{_tx('Contra rivales así', 'Vs. this rival style', lang)}: {float(best_row['ppg']):.2f} PPG · {float(best_row['win_rate'])*100:.1f}% Vic.",
            "home",
            theme=theme,
        )
    with k3:
        render_kpi_card(
            _tx("Estilo Rival que Más le Cuesta", "Toughest Rival Style", lang),
            _display_style(str(worst_row["opponent_style"]), lang),
            f"{_tx('Contra rivales así', 'Vs. this rival style', lang)}: {float(worst_row['ppg']):.2f} PPG · {float(worst_row['loss_rate'])*100:.1f}% Der.",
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
            f"{c_name} ({c_style}) logra su mejor rendimiento frente a rivales de {_display_style(str(best_row['opponent_style']), lang)} ({float(best_row['ppg']):.2f} PPG, ventaja Elo {float(best_row['elo_adjusted_edge']):+.1f} pp) y sufre más ante {_display_style(str(worst_row['opponent_style']), lang)} ({float(worst_row['ppg']):.2f} PPG).",
            f"{c_name} ({c_style}) performs strongest vs. {_display_style(str(best_row['opponent_style']), lang)} rivals ({float(best_row['ppg']):.2f} PPG, Elo edge {float(best_row['elo_adjusted_edge']):+.1f} pp) and struggles most vs. {_display_style(str(worst_row['opponent_style']), lang)} ({float(worst_row['ppg']):.2f} PPG).",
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
            _tx("Ventaja vs. Elo (pp)", "Elo Edge (pp)", lang): csub["elo_adjusted_edge"],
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
# VIEW 10 — Agenda Inteligente Master-Detail (4 Pilares) + Simulador Libre
# =============================================================================

def _build_combined_history(preds_hist: pd.DataFrame | None, recent_df: pd.DataFrame) -> pd.DataFrame:
    """Combine lightweight serving historical results + 26/27 recent results (zero heavy ETL tables)."""
    frames: list[pd.DataFrame] = []
    need_cols = [
        "match_date", "league_code", "home_team_id", "away_team_id",
        "home_team_name", "away_team_name", "home_goals", "away_goals", "ftr",
    ]
    for src_df in (preds_hist, recent_df):
        if src_df is None or src_df.empty:
            continue
        if not all(c in src_df.columns for c in need_cols):
            continue
        opt_cols = [c for c in ("season_start_year", "home_score_ht", "away_score_ht") if c in src_df.columns]
        sub = src_df[need_cols + opt_cols].copy()
        if "season_start_year" not in sub.columns:
            dt_s = pd.to_datetime(sub["match_date"], utc=True, errors="coerce")
            sub["season_start_year"] = np.where(dt_s.dt.month >= 7, dt_s.dt.year, dt_s.dt.year - 1)
        sub["match_date_str"] = pd.to_datetime(sub["match_date"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
        sub = sub.dropna(subset=["match_date_str", "home_goals", "away_goals"])
        frames.append(sub)
    if not frames:
        return pd.DataFrame()
    comb = pd.concat(frames, ignore_index=True)
    comb = comb.drop_duplicates(subset=["match_date_str", "home_team_name", "away_team_name"], keep="last")
    return comb.sort_values("match_date_str", ascending=True).reset_index(drop=True)


def _extract_recent_form(hist_df: pd.DataFrame, team_id: str, team_name: str, n: int = 5) -> list[dict[str, Any]]:
    """Return up to n most recent matches (most recent FIRST) for a club."""
    if hist_df.empty:
        return []
    tid = str(team_id)
    tnm = str(team_name).strip().lower()
    mask_h = (hist_df["home_team_id"].astype(str) == tid) | (hist_df["home_team_name"].astype(str).str.strip().str.lower() == tnm)
    mask_a = (hist_df["away_team_id"].astype(str) == tid) | (hist_df["away_team_name"].astype(str).str.strip().str.lower() == tnm)
    sub = hist_df[mask_h | mask_a].sort_values("match_date_str", ascending=False).head(n)
    out: list[dict[str, Any]] = []
    for r in sub.to_dict(orient="records"):
        is_home = (str(r["home_team_id"]) == tid) or (str(r["home_team_name"]).strip().lower() == tnm)
        hg, ag = _safe_int(r["home_goals"]), _safe_int(r["away_goals"])
        if is_home:
            res = "W" if hg > ag else ("D" if hg == ag else "L")
            opp = str(r["away_team_name"])
            sc = f"{hg}-{ag}"
            ven = "L"
        else:
            res = "W" if ag > hg else ("D" if ag == hg else "L")
            opp = str(r["home_team_name"])
            sc = f"{ag}-{hg}"
            ven = "V"
        out.append({"result": res, "date": str(r["match_date_str"]), "opponent": opp, "score": sc, "venue": ven})
    return out


def _extract_h2h(hist_df: pd.DataFrame, home_id: str, away_id: str, home_name: str, away_name: str, n: int = 6) -> pd.DataFrame:
    if hist_df.empty:
        return pd.DataFrame()
    h_nm, a_nm = str(home_name).strip().lower(), str(away_name).strip().lower()
    m1 = (
        ((hist_df["home_team_id"].astype(str) == str(home_id)) | (hist_df["home_team_name"].astype(str).str.strip().str.lower() == h_nm))
        & ((hist_df["away_team_id"].astype(str) == str(away_id)) | (hist_df["away_team_name"].astype(str).str.strip().str.lower() == a_nm))
    )
    m2 = (
        ((hist_df["home_team_id"].astype(str) == str(away_id)) | (hist_df["home_team_name"].astype(str).str.strip().str.lower() == a_nm))
        & ((hist_df["away_team_id"].astype(str) == str(home_id)) | (hist_df["away_team_name"].astype(str).str.strip().str.lower() == h_nm))
    )
    return hist_df[m1 | m2].sort_values("match_date_str", ascending=False).head(n)


def _select_v10_match(match_label: str) -> None:
    """Safe Streamlit on_click callback for V10 Master fixture buttons (avoids widget-already-instantiated crash)."""
    st.session_state["v6_match_rank_sel"] = match_label


def _compute_league_standings(
    hist_df: pd.DataFrame,
    league_code: str,
    lang: str = "es",
    cache_version: str = "v7.5.1",
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Resolve clean league standings strictly by canonical team_id (never exceeding 24 clubs per division)."""
    if str(league_code).upper() in {"UCL", "UEL", "UECL"}:
        return pd.DataFrame(), {}

    # 1) Prefer pre-computed 39-league standings table (grouped strictly by team_id, zero alias inflation)
    st_all = load_league_standings_history_lazy(cache_version)
    if not st_all.empty:
        lg_s = st_all[st_all["league_code"].astype(str) == str(league_code)].copy()
        if not lg_s.empty:
            max_yr = int(lg_s["season_start_year"].max())
            cur_s = lg_s[lg_s["season_start_year"] == max_yr]
            # Pick latest season that has >= 8 matches played on average (avoid 1-round partial stubs)
            if cur_s["played"].max() < 5 and lg_s["season_start_year"].nunique() >= 2:
                prev_yr = sorted(lg_s["season_start_year"].unique().tolist())[-2]
                cur_s = lg_s[lg_s["season_start_year"] == prev_yr]
            if "Regular" in cur_s["stage_group"].astype(str).unique():
                cur_s = cur_s[cur_s["stage_group"].astype(str) == "Regular"]
            elif "Todas" in cur_s["stage_group"].astype(str).unique():
                cur_s = cur_s[cur_s["stage_group"].astype(str) == "Todas"]
            cur_s = cur_s.sort_values("rank").reset_index(drop=True)
            if 6 <= len(cur_s) <= 24:
                st_df = pd.DataFrame(
                    {
                        "#": cur_s["rank"].astype(int),
                        "Equipo": cur_s["team_name"].astype(str),
                        "PJ": cur_s["played"].astype(int),
                        "PG": cur_s["wins"].astype(int),
                        "PE": cur_s["draws"].astype(int),
                        "PP": cur_s["losses"].astype(int),
                        "GF": cur_s["gf"].astype(int),
                        "GC": cur_s["ga"].astype(int),
                        "DG": cur_s["gd"].astype(int),
                        "PTS": cur_s["points"].astype(int),
                    }
                )
                pos_map = {str(r["team_name"]).strip().lower(): int(r["rank"]) for r in cur_s.to_dict(orient="records")}
                pos_map.update({str(r["team_id"]).strip(): int(r["rank"]) for r in cur_s.to_dict(orient="records")})
                if str(lang).lower().startswith("en"):
                    st_df = st_df.rename(columns={"Equipo": "Team", "PJ": "MP", "PG": "W", "PE": "D", "PP": "L", "GF": "GF", "GC": "GA", "DG": "GD", "PTS": "PTS"})
                return st_df, pos_map

    if hist_df.empty:
        return pd.DataFrame(), {}
    lg_df = hist_df[hist_df["league_code"].astype(str) == str(league_code)].copy()
    if lg_df.empty:
        return pd.DataFrame(), {}
    max_s = int(pd.to_numeric(lg_df["season_start_year"], errors="coerce").dropna().max())
    sub = lg_df[lg_df["season_start_year"] == max_s]
    if len(sub) < 10:
        seasons = sorted(pd.to_numeric(lg_df["season_start_year"], errors="coerce").dropna().unique().tolist())
        if len(seasons) >= 2:
            sub = lg_df[lg_df["season_start_year"] == seasons[-2]]
    if len(sub) < 10:
        return pd.DataFrame(), {}

    # Aggregate strictly by team_id to prevent alias duplication
    stats_map: dict[str, dict[str, int]] = {}
    name_map: dict[str, str] = {}
    for r in sub.to_dict(orient="records"):
        hid, aid = str(r["home_team_id"]), str(r["away_team_id"])
        name_map[hid] = str(r["home_team_name"])
        name_map[aid] = str(r["away_team_name"])
        hg, ag = _safe_int(r["home_goals"]), _safe_int(r["away_goals"])
        for t in (hid, aid):
            stats_map.setdefault(t, {"PJ": 0, "PG": 0, "PE": 0, "PP": 0, "GF": 0, "GC": 0, "PTS": 0})
        stats_map[hid]["PJ"] += 1
        stats_map[aid]["PJ"] += 1
        stats_map[hid]["GF"] += hg
        stats_map[hid]["GC"] += ag
        stats_map[aid]["GF"] += ag
        stats_map[aid]["GC"] += hg
        if hg > ag:
            stats_map[hid]["PG"] += 1
            stats_map[hid]["PTS"] += 3
            stats_map[aid]["PP"] += 1
        elif hg < ag:
            stats_map[aid]["PG"] += 1
            stats_map[aid]["PTS"] += 3
            stats_map[hid]["PP"] += 1
        else:
            stats_map[hid]["PE"] += 1
            stats_map[aid]["PE"] += 1
            stats_map[hid]["PTS"] += 1
            stats_map[aid]["PTS"] += 1

    if not (6 <= len(stats_map) <= 24):
        return pd.DataFrame(), {}

    rows = []
    for tid, st_v in stats_map.items():
        rows.append(
            {
                "_tid": tid,
                "Equipo": name_map[tid],
                "PJ": st_v["PJ"],
                "PG": st_v["PG"],
                "PE": st_v["PE"],
                "PP": st_v["PP"],
                "GF": st_v["GF"],
                "GC": st_v["GC"],
                "DG": st_v["GF"] - st_v["GC"],
                "PTS": st_v["PTS"],
            }
        )
    st_df = pd.DataFrame(rows).sort_values(["PTS", "DG", "GF"], ascending=[False, False, False]).reset_index(drop=True)
    st_df.insert(0, "#", np.arange(1, len(st_df) + 1))
    pos_map = {str(r["Equipo"]).strip().lower(): int(r["#"]) for r in st_df.to_dict(orient="records")}
    pos_map.update({str(r["_tid"]).strip(): int(r["#"]) for r in st_df.to_dict(orient="records")})
    st_df = st_df.drop(columns=["_tid"])
    if str(lang).lower().startswith("en"):
        st_df = st_df.rename(columns={"Equipo": "Team", "PJ": "MP", "PG": "W", "PE": "D", "PP": "L", "GF": "GF", "GC": "GA", "DG": "GD", "PTS": "PTS"})
    return st_df, pos_map


def _render_core_market_card(
    title: str,
    prob: float,
    mkt_prob: float | None,
    tooltip: str,
    theme: dict[str, str],
    lang: str = "es",
    highlight: bool = False,
) -> None:
    """Render a 3-layer clean market card (Model Prob % | Fair Odds 1/p | Edge Δpp vs Devig)."""
    p = float(np.clip(prob, 1e-4, 0.9999))
    fair_o = 1.0 / p
    fair_lbl = _tx("Cuota justa", "Fair odds", lang)
    if mkt_prob is not None and np.isfinite(mkt_prob):
        edge_pp = (p - float(mkt_prob)) * 100.0
        arrow = "▲" if edge_pp >= 0.0 else "▼"
        edge_clr = theme["primary"] if edge_pp >= 3.0 else (theme["danger"] if edge_pp <= -3.0 else theme["text_secondary"])
        edge_html = f'<span style="color:{edge_clr};font-weight:700;">Edge {arrow} {edge_pp:+.1f} pp</span>'
    else:
        edge_html = f'<span style="color:{theme["text_secondary"]};">{html.escape(_tx("Mercado N/D", "Market N/A", lang))}</span>'

    card_cls = "bp-pick-card-primary" if highlight else "bp-pick-card"
    render_html(
        f"""
        <div class="{card_cls}" title="{html.escape(tooltip)}">
        <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.78rem;color:{theme['text_secondary']};margin-bottom:0.2rem;">
        <span style="font-weight:700;color:{theme['text_primary']};">{html.escape(title)}</span>
        <span title="{html.escape(tooltip)}" style="cursor:help;opacity:0.75;">ⓘ</span>
        </div>
        <div class="bp-num" style="font-size:1.38rem;font-weight:800;color:{theme['text_primary']};line-height:1.15;">{p * 100.0:.1f}%</div>
        <div class="bp-num" style="display:flex;justify-content:space-between;align-items:center;font-size:0.77rem;margin-top:0.28rem;color:{theme['text_secondary']};">
        <span>{html.escape(fair_lbl)}: <strong>{fair_o:.2f}</strong></span>
        {edge_html}
        </div>
        </div>
        """
    )


def render_view_upcoming_and_sim_v7(
    v6_tables: dict[str, pd.DataFrame],
    clubs: pd.DataFrame,
    poisson_art: dict[str, Any],
    theme: dict[str, str],
    lang: str = "es",
    preds_hist: pd.DataFrame | None = None,
    cache_version: str = "v7.5.1",
) -> None:
    """Render View 10: Adaptive Master-Detail 4-Pillar Schedule + Unified Free Match Simulator."""
    preds_raw = v6_tables.get("upcoming_preds", pd.DataFrame())
    matrix_df = v6_tables.get("tactical_4x4", pd.DataFrame())
    recent_df = v6_tables.get("recent_2627", pd.DataFrame())
    vuln_df = v6_tables.get("club_style_vuln", pd.DataFrame())

    render_hero_banner(
        title=tr("v10.hero_title", lang),
        subtitle=tr("v10.hero_sub", lang),
        badges=[
            _tx(f"{len(preds_raw)} Partidos en Agenda (7 días)", f"{len(preds_raw)} Scheduled Fixtures (7d)", lang),
            _tx("Arquitectura Master-Detail · 4 Pilares", "Master-Detail · 4 Analytical Pillars", lang),
            _tx("Devig Power/Shin + Kelly Simultáneo", "Power/Shin Devig + Simultaneous Kelly", lang),
        ],
        theme=theme,
    )

    tab_agenda, tab_sim = st.tabs(
        [
            _tx("📅 Agenda Inteligente (4 Pilares)", "📅 Smart Schedule (4 Pillars)", lang),
            _tx("🎛️ Simulador Libre (Cualquier Partido)", "🎛️ Free Simulator (Any Matchup)", lang),
        ]
    )

    # -------------------------------------------------------------------------
    # TAB 1: Adaptive Master-Detail 4-Pillar Schedule
    # -------------------------------------------------------------------------
    with tab_agenda:
        avail_leagues = sorted(preds_raw["league_code"].dropna().astype(str).unique().tolist()) if not preds_raw.empty else []
        league_opts = [tr("live.league_all", lang)]
        if any(lg in TOP5_CODES for lg in avail_leagues):
            league_opts.append(tr("live.league_top5", lang))
        league_opts.extend(avail_leagues)

        if st.session_state.get("v6_league_filter") not in league_opts:
            st.session_state["v6_league_filter"] = league_opts[0]

        # Compact Top Control Bar
        cb1, cb2, cb3, cb4 = st.columns([1.4, 1.3, 1.1, 1.1])
        with cb1:
            sel_league = st.selectbox(
                tr("live.league_filter_lbl", lang),
                league_opts,
                format_func=lambda c: format_league_label(c, lang) if c in avail_leagues else str(c),
                key="v6_league_filter",
            )
        with cb2:
            team_query = st.text_input(
                _tx("Buscar equipo", "Search club", lang),
                value="",
                placeholder=_tx("Ej. Arsenal, Liverpool...", "e.g. Arsenal, Liverpool...", lang),
                key="v10_team_search",
            )
        with cb3:
            devig_labels = ["Power", "Shin", "Logarithmic", "Multiplicative"]
            sel_devig_lbl = st.selectbox(
                _tx("Método Devig", "Devig Method", lang),
                devig_labels,
                index=0,
                key="v10_devig_method_sel",
            )
            devig_method = sel_devig_lbl.lower()
        with cb4:
            short_mode_on = st.toggle(
                tr("live.short_mode_lbl", lang),
                value=False,
                help=tr("live.short_mode_help", lang),
                key="v6_short_tournament_toggle",
            )

        quick_mkt_opts = [
            "1X2",
            "O/U 2.5",
            "BTTS",
            _tx("Doble Oportunidad", "Double Chance", lang),
        ]
        sel_quick_mkt = st.radio(
            _tx("Vista rápida de cuotas/probabilidades en lista", "Quick probability preview in fixture list", lang),
            quick_mkt_opts,
            horizontal=True,
            key="v10_quick_mkt_pills",
        )

        preds_active = _reweight_for_short_tournament(preds_raw, matrix_df, force_short=short_mode_on)
        if not preds_active.empty:
            if sel_league == tr("live.league_top5", lang):
                filtered = preds_active[preds_active["league_code"].isin(TOP5_CODES)].copy()
            elif sel_league != tr("live.league_all", lang):
                filtered = preds_active[preds_active["league_code"] == sel_league].copy()
            else:
                filtered = preds_active.copy()
            if team_query.strip():
                q_low = team_query.strip().lower()
                filtered = filtered[
                    filtered["home_team_name"].astype(str).str.lower().str.contains(q_low, regex=False)
                    | filtered["away_team_name"].astype(str).str.lower().str.contains(q_low, regex=False)
                ].copy()
            filtered = filtered.sort_values(["match_date", "league_code", "home_team_name"]).reset_index(drop=True)
        else:
            filtered = pd.DataFrame()

        if filtered.empty:
            st.info(tr("live.no_fixtures_league", lang))
        else:
            match_labels = [
                f"{r['match_date']} · {format_league_label(r['league_code'], lang)} · {r['home_team_name']} vs. {r['away_team_name']}"
                for r in filtered.to_dict(orient="records")
            ]
            if st.session_state.get("v6_match_rank_sel") not in match_labels:
                st.session_state["v6_match_rank_sel"] = match_labels[0]

            # Build lightweight serving history once for Form, H2H, Standings (zero heavy ETL)
            hist_df = _build_combined_history(preds_hist, recent_df)

            # Upper Master-Detail Zone (32% Master scrollable list | 68% Detail Match Header)
            col_master, col_detail = st.columns([0.34, 0.66])

            with col_master:
                sel_match_lbl = st.selectbox(
                    tr("live.match_selector_lbl", lang),
                    match_labels,
                    key="v6_match_rank_sel",
                )
                sel_idx = match_labels.index(sel_match_lbl)

                with st.container(height=360):
                    # Group by (match_date, league_code) so league header appears ONCE per group
                    today_str = str(filtered["match_date"].min())
                    for (m_date, lg_code), grp in filtered.groupby(["match_date", "league_code"], sort=True):
                        day_tag = _tx("Hoy", "Today", lang) if str(m_date) == today_str else str(m_date)
                        lg_disp_hdr = format_league_label(lg_code, lang)
                        render_html(
                            f"""
                            <div style="font-size:0.72rem;font-weight:800;text-transform:uppercase;letter-spacing:0.05em;color:{theme['primary']};padding:0.28rem 0.2rem 0.18rem 0.2rem;border-bottom:1px solid {theme['border']};margin-top:0.25rem;">
                            {html.escape(day_tag)} · {html.escape(lg_disp_hdr)}
                            </div>
                            """
                        )
                        for r_idx, row in grp.iterrows():
                            lbl_i = match_labels[int(r_idx)]
                            is_active = int(r_idx) == sel_idx
                            pet_hhmm = format_peru_datetime(row.get("kickoff_utc") or row.get("match_date"), lang=lang, include_date=False)
                            p1_v, px_v, p2_v = _safe_float(row["prob_1"]), _safe_float(row["prob_x"]), _safe_float(row["prob_2"])
                            if sel_quick_mkt == "1X2":
                                chips = [("1", p1_v), ("X", px_v), ("2", p2_v)]
                            elif sel_quick_mkt == "O/U 2.5":
                                chips = [("+2.5", _safe_float(row["prob_over25"])), ("-2.5", _safe_float(row["prob_under25"]))]
                            elif sel_quick_mkt == "BTTS":
                                chips = [(_tx("Sí", "Yes", lang), _safe_float(row["prob_btts_yes"])), ("No", _safe_float(row["prob_btts_no"]))]
                            else:
                                chips = [("1X", _safe_float(row["prob_1x"])), ("X2", _safe_float(row["prob_x2"]))]

                            chip_html = "".join(
                                f'<span class="bp-num" style="display:inline-block;padding:0.12rem 0.36rem;border-radius:6px;background:{theme["bg_main"]};border:1px solid {theme["border"]};font-size:0.71rem;color:{theme["text_primary"]};">{k} <strong>{v*100:.0f}%</strong></span>'
                                for k, v in chips
                            )
                            bdr_css = f"2px solid {theme['primary']}" if is_active else f"1px solid {theme['border']}"
                            render_html(
                                f"""
                                <div style="padding:0.45rem 0.55rem;margin:0.32rem 0 0.12rem 0;border-radius:8px;background:{theme['bg_card']};border:{bdr_css};">
                                <div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;">
                                <div style="font-size:0.79rem;line-height:1.3;color:{theme['text_primary']};font-weight:{'800' if is_active else '600'};">
                                <div>{html.escape(str(row['home_team_name']))}</div>
                                <div>{html.escape(str(row['away_team_name']))}</div>
                                <div style="font-size:0.68rem;color:{theme['text_secondary']};font-weight:500;">{html.escape(pet_hhmm)}</div>
                                </div>
                                <div style="display:flex;gap:0.22rem;flex-shrink:0;">{chip_html}</div>
                                </div>
                                </div>
                                """
                            )
                            btn_lbl = _tx("✓ Seleccionado", "✓ Selected", lang) if is_active else _tx("Ver duelo", "Inspect", lang)
                            st.button(
                                btn_lbl,
                                key=f"v10_pick_row_{int(r_idx)}",
                                width="stretch",
                                on_click=_select_v10_match,
                                args=(lbl_i,),
                            )

            sel_row = filtered.iloc[sel_idx]
            p1 = _safe_float(sel_row["prob_1"], 0.34)
            px = _safe_float(sel_row["prob_x"], 0.33)
            p2 = _safe_float(sel_row["prob_2"], 0.33)
            s123 = max(p1 + px + p2, 1e-9)
            p1, px, p2 = p1 / s123, px / s123, p2 / s123
            ent_norm = match_entropy_normalized([p1, px, p2])

            oh = _safe_float(sel_row.get("odds_consensus_H"), float("nan"))
            od = _safe_float(sel_row.get("odds_consensus_D"), float("nan"))
            oa = _safe_float(sel_row.get("odds_consensus_A"), float("nan"))
            has_mkt_odds = bool(np.isfinite(oh) and np.isfinite(od) and np.isfinite(oa) and oh > 1.0 and od > 1.0 and oa > 1.0)
            dv_res = devig_compare([oh, od, oa], method=devig_method) if has_mkt_odds else None
            mkt_p = dv_res["probs"] if (dv_res is not None and np.all(np.isfinite(dv_res["probs"]))) else None

            standings_df, pos_map = _compute_league_standings(hist_df, str(sel_row["league_code"]), lang=lang, cache_version=cache_version)
            max_div_rank = len(standings_df) if (not standings_df.empty and len(standings_df) <= 24) else 0
            h_rank = pos_map.get(str(sel_row["home_team_id"]).strip()) or pos_map.get(str(sel_row["home_team_name"]).strip().lower())
            a_rank = pos_map.get(str(sel_row["away_team_id"]).strip()) or pos_map.get(str(sel_row["away_team_name"]).strip().lower())
            h_rank_txt = f" · #{h_rank}" if (h_rank and 1 <= int(h_rank) <= max_div_rank) else ""
            a_rank_txt = f" · #{a_rank}" if (a_rank and 1 <= int(a_rank) <= max_div_rank) else ""

            ranked_preview = json.loads(str(sel_row["market_ranking_json"]))
            top1_it = ranked_preview[0] if len(ranked_preview) >= 1 else {"label_es": "—", "label_en": "—", "prob": 0.0}
            top2_it = ranked_preview[1] if len(ranked_preview) >= 2 else {"label_es": "—", "label_en": "—", "prob": 0.0}
            top1_lbl = str(top1_it["label_en"] if lang == "en" else top1_it["label_es"])
            top2_lbl = str(top2_it["label_en"] if lang == "en" else top2_it["label_es"])

            # Quick Sanity Gate status for executive summary strip
            def_gate_cfg = ValueSanityConfig()
            best_edge_pp = float("nan")
            gate_badge_txt = _tx("Sin cuota activa", "No live odds", lang)
            gate_badge_clr = theme["text_secondary"]
            if has_mkt_odds and mkt_p is not None:
                edges_3 = [p1 - float(mkt_p[0]), px - float(mkt_p[1]), p2 - float(mkt_p[2])]
                bi = int(np.argmax(edges_3))
                best_edge_pp = edges_3[bi] * 100.0
                g_top = apply_value_sanity_gates((p1, px, p2)[bi], (oh, od, oa)[bi], float(mkt_p[bi]), def_gate_cfg)
                if g_top["eligible"]:
                    gate_badge_txt = _tx("Señal Apta (Kelly)", "Eligible Signal", lang)
                    gate_badge_clr = theme["primary"]
                else:
                    gate_badge_txt = _tx(f"Sin valor ({g_top['rejection_reason']})", f"No value ({g_top['rejection_reason']})", lang)
                    gate_badge_clr = theme["model"]

            with col_detail:
                crest_h = _crest_img_html(sel_row.get("bzzoiro_home_logo_url"), str(sel_row["home_team_name"]), theme)
                crest_a = _crest_img_html(sel_row.get("bzzoiro_away_logo_url"), str(sel_row["away_team_name"]), theme)
                st_h_disp = html.escape(_display_style(str(sel_row["style_home"]), lang))
                st_a_disp = html.escape(_display_style(str(sel_row["style_away"]), lang))
                h_name_esc = html.escape(str(sel_row["home_team_name"]))
                a_name_esc = html.escape(str(sel_row["away_team_name"]))
                kickoff_str = format_peru_datetime(sel_row.get("kickoff_utc") or sel_row.get("match_date"), lang=lang, include_date=True)
                sel_lg_full = format_league_label(sel_row.get("league_code"), lang)
                lineup_str = _format_lineup_badge(sel_row.get("home_lineup_status"), lang)
                origin_badge = render_price_origin_badge("market_real" if has_mkt_odds else "model_fair", lang=lang, theme=theme, return_html=True)
                cert_badge = render_certainty_meter(ent_norm, lang=lang, theme=theme, return_html=True)

                bar_model = render_stacked_prob_bar(
                    [p1, px, p2],
                    [_tx("Local 1", "Home 1", lang), _tx("Empate X", "Draw X", lang), _tx("Visita 2", "Away 2", lang)],
                    _tx("Modelo Calibrado (1X2)", "Calibrated Model (1X2)", lang),
                    theme=theme,
                    return_html=True,
                )
                if mkt_p is not None:
                    bar_mkt = render_stacked_prob_bar(
                        mkt_p,
                        ["1", "X", "2"],
                        _tx(f"Mercado Devig ({sel_devig_lbl}, vig {(dv_res['overround']-1)*100:.1f}%)", f"Market Devig ({sel_devig_lbl}, vig {(dv_res['overround']-1)*100:.1f}%)", lang),
                        theme=theme,
                        return_html=True,
                    )
                else:
                    bar_mkt = _flat_html(
                        f'<div style="font-size:0.8rem;color:{theme["text_secondary"]};padding:0.35rem 0.6rem;border-radius:8px;border:1px dashed {theme["border"]};">'
                        f'{html.escape(_tx("Sin cuota de mercado activa disponible — mostrando probabilidades calibradas y cuotas justas del modelo.", "No live bookmaker odds available — displaying calibrated model probabilities and fair odds.", lang))}'
                        f"</div>"
                    )

                edge_val_str = f"{best_edge_pp:+.1f} pp" if np.isfinite(best_edge_pp) else "—"
                exec_strip = _flat_html(
                    f'<div style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:0.5rem;margin-top:0.75rem;padding-top:0.65rem;border-top:1px solid {theme["border"]};">'
                    f'<div style="background:{theme["bg_main"]};border:1px solid {theme["border"]};border-radius:8px;padding:0.48rem 0.6rem;">'
                    f'<div style="font-size:0.68rem;font-weight:700;color:{theme["text_secondary"]};text-transform:uppercase;">{_tx("Pick #1", "Top Pick #1", lang)}</div>'
                    f'<div class="bp-num" style="font-size:0.86rem;font-weight:800;color:{theme["primary"]};margin-top:0.15rem;">{html.escape(top1_lbl)}</div>'
                    f'<div class="bp-num" style="font-size:0.74rem;color:{theme["text_secondary"]};">{float(top1_it["prob"])*100:.1f}%</div></div>'
                    f'<div style="background:{theme["bg_main"]};border:1px solid {theme["border"]};border-radius:8px;padding:0.48rem 0.6rem;">'
                    f'<div style="font-size:0.68rem;font-weight:700;color:{theme["text_secondary"]};text-transform:uppercase;">{_tx("Pick #2", "Pick #2", lang)}</div>'
                    f'<div class="bp-num" style="font-size:0.86rem;font-weight:800;color:{theme["text_primary"]};margin-top:0.15rem;">{html.escape(top2_lbl)}</div>'
                    f'<div class="bp-num" style="font-size:0.74rem;color:{theme["text_secondary"]};">{float(top2_it["prob"])*100:.1f}%</div></div>'
                    f'<div style="background:{theme["bg_main"]};border:1px solid {theme["border"]};border-radius:8px;padding:0.48rem 0.6rem;">'
                    f'<div style="font-size:0.68rem;font-weight:700;color:{theme["text_secondary"]};text-transform:uppercase;">Edge ({html.escape(sel_devig_lbl)})</div>'
                    f'<div class="bp-num" style="font-size:0.92rem;font-weight:800;color:{theme["accent"]};margin-top:0.15rem;">{edge_val_str}</div>'
                    f'<div style="font-size:0.72rem;color:{theme["text_secondary"]};">{_tx("Máx. 1X2", "Max 1X2", lang)}</div></div>'
                    f'<div style="background:{theme["bg_main"]};border:1px solid {theme["border"]};border-radius:8px;padding:0.48rem 0.6rem;">'
                    f'<div style="font-size:0.68rem;font-weight:700;color:{theme["text_secondary"]};text-transform:uppercase;">Sanity Gate</div>'
                    f'<div style="font-size:0.80rem;font-weight:800;color:{gate_badge_clr};margin-top:0.15rem;">{html.escape(gate_badge_txt)}</div>'
                    f'<div class="bp-num" style="font-size:0.72rem;color:{theme["text_secondary"]};">H={ent_norm:.2f}</div></div>'
                    f'</div>'
                )

                render_html(
                    f"""
                    <div class="bp-pick-card" style="padding:1rem 1.15rem;">
                    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.45rem;margin-bottom:0.65rem;">
                    <span style="font-size:0.75rem;font-weight:800;color:{theme['accent']};text-transform:uppercase;">{html.escape(sel_lg_full)} · {html.escape(kickoff_str)}</span>
                    <div style="display:flex;gap:0.35rem;flex-wrap:wrap;align-items:center;">
                    <span class="bp-badge">{html.escape(lineup_str)}</span>
                    {origin_badge}
                    {cert_badge}
                    </div>
                    </div>
                    <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.8rem;margin-bottom:0.75rem;">
                    <div style="display:flex;align-items:center;gap:0.6rem;">
                    {crest_h}
                    <div>
                    <div style="font-weight:800;font-size:1.06rem;color:{theme['text_primary']};">{h_name_esc}<span style="color:{theme['primary']};font-size:0.84rem;">{html.escape(h_rank_txt)}</span></div>
                    <div class="bp-num" style="font-size:0.78rem;color:{theme['text_secondary']};">Elo {_safe_float(sel_row['elo_home']):.0f} · {st_h_disp} · λ={_safe_float(sel_row['lam_home']):.2f}</div>
                    </div>
                    </div>
                    <div style="font-weight:800;font-size:0.88rem;color:{theme['text_secondary']};">VS</div>
                    <div style="display:flex;align-items:center;gap:0.6rem;">
                    <div style="text-align:right;">
                    <div style="font-weight:800;font-size:1.06rem;color:{theme['text_primary']};">{a_name_esc}<span style="color:{theme['away']};font-size:0.84rem;">{html.escape(a_rank_txt)}</span></div>
                    <div class="bp-num" style="font-size:0.78rem;color:{theme['text_secondary']};">Elo {_safe_float(sel_row['elo_away']):.0f} · {st_a_disp} · λ={_safe_float(sel_row['lam_away']):.2f}</div>
                    </div>
                    {crest_a}
                    </div>
                    </div>
                    {bar_model}
                    {bar_mkt}
                    {exec_strip}
                    </div>
                    """
                )

            # Exact 7x7 Dixon-Coles matrix for selected fixture (used across Prediction & Secondary Markets)
            lam_h_sel = _safe_float(sel_row["lam_home"], 1.35)
            lam_a_sel = _safe_float(sel_row["lam_away"], 1.15)
            rho_sel = float(poisson_art.get("dixon_coles_rho", -0.0886)) - (0.03 if bool(sel_row["is_short_tournament_mode"]) else 0.0)
            mat_sel = _scoreline_grid_dc(lam_h_sel, lam_a_sel, rho=rho_sel, max_goals=6)
            g_arr = np.arange(7)
            ii_s, jj_s = np.meshgrid(g_arr, g_arr, indexing="ij")

            # =================================================================
            # FULL-WIDTH (100%) 4 ANALYTICAL PILLAR TABS BELOW MASTER-DETAIL
            # =================================================================
            t_pred, t_diag, t_desc, t_pres = st.tabs(
                [
                    _tx("🎯 Predicción", "🎯 Prediction", lang),
                    _tx("🔬 Diagnóstico", "🔬 Diagnosis", lang),
                    _tx("📋 Descripción", "📋 Description", lang),
                    _tx("⚖️ Prescripción", "⚖️ Prescription", lang),
                ]
            )

            # --- PILLAR 1: PREDICCIÓN ---
            with t_pred:
                st.markdown(f"**{_tx('Mercados Principales (Core)', 'Core Markets', lang)}**")
                # Row 1: 1X2 (1x3 cols)
                m1, m2, m3 = st.columns(3)
                with m1:
                    _render_core_market_card(
                        f"1 · {sel_row['home_team_name']}",
                        p1,
                        float(mkt_p[0]) if mkt_p is not None else None,
                        _tx("Victoria local en tiempo reglamentario (90 min).", "Home win in 90-minute regulation.", lang),
                        theme,
                        lang,
                        highlight=(p1 == max(p1, px, p2)),
                    )
                with m2:
                    _render_core_market_card(
                        _tx("X · Empate", "X · Draw", lang),
                        px,
                        float(mkt_p[1]) if mkt_p is not None else None,
                        _tx("Empate en tiempo reglamentario (90 min).", "Draw in 90-minute regulation.", lang),
                        theme,
                        lang,
                        highlight=(px == max(p1, px, p2)),
                    )
                with m3:
                    _render_core_market_card(
                        f"2 · {sel_row['away_team_name']}",
                        p2,
                        float(mkt_p[2]) if mkt_p is not None else None,
                        _tx("Victoria visitante en tiempo reglamentario (90 min).", "Away win in 90-minute regulation.", lang),
                        theme,
                        lang,
                        highlight=(p2 == max(p1, px, p2)),
                    )

                # Row 2: O/U 2.5 (1x2) & BTTS (1x2)
                p_o25 = _safe_float(sel_row["prob_over25"], float(mat_sel[(ii_s + jj_s) >= 3].sum()))
                p_u25 = _safe_float(sel_row["prob_under25"], 1.0 - p_o25)
                p_by = _safe_float(sel_row["prob_btts_yes"], float(mat_sel[(ii_s >= 1) & (jj_s >= 1)].sum()))
                p_bn = _safe_float(sel_row["prob_btts_no"], 1.0 - p_by)
                r2a, r2b, r2c, r2d = st.columns(4)
                with r2a:
                    _render_core_market_card(_tx("Más de 2.5 goles", "Over 2.5 goals", lang), p_o25, None, _tx("3 o más goles totales en el partido.", "3 or more total match goals.", lang), theme, lang)
                with r2b:
                    _render_core_market_card(_tx("Menos de 2.5 goles", "Under 2.5 goals", lang), p_u25, None, _tx("0, 1 o 2 goles totales en el partido.", "0, 1, or 2 total match goals.", lang), theme, lang)
                with r2c:
                    _render_core_market_card(_tx("Ambos anotan (Sí)", "BTTS (Yes)", lang), p_by, None, _tx("Ambos equipos marcan al menos 1 gol.", "Both teams score at least 1 goal.", lang), theme, lang)
                with r2d:
                    _render_core_market_card(_tx("Ambos anotan (No)", "BTTS (No)", lang), p_bn, None, _tx("Al menos un equipo mantiene su arco en cero.", "At least one clean sheet.", lang), theme, lang)

                # Row 3: Double Chance (1x3 cols strictly!)
                dc1, dc2, dc3 = st.columns(3)
                mkt_1x = float(mkt_p[0] + mkt_p[1]) if mkt_p is not None else None
                mkt_12 = float(mkt_p[0] + mkt_p[2]) if mkt_p is not None else None
                mkt_x2 = float(mkt_p[1] + mkt_p[2]) if mkt_p is not None else None
                with dc1:
                    _render_core_market_card(_tx("Doble Oportunidad 1X", "Double Chance 1X", lang), p1 + px, mkt_1x, _tx("Gana local o empate.", "Home win or draw.", lang), theme, lang)
                with dc2:
                    _render_core_market_card(_tx("Doble Oportunidad 12", "Double Chance 12", lang), p1 + p2, mkt_12, _tx("Cualquier ganador (sin empate).", "Either side wins (no draw).", lang), theme, lang)
                with dc3:
                    _render_core_market_card(_tx("Doble Oportunidad X2", "Double Chance X2", lang), px + p2, mkt_x2, _tx("Empate o gana visitante.", "Draw or away win.", lang), theme, lang)

                # Row 4: Draw No Bet (1x2 cols)
                dnb_den = max(p1 + p2, 1e-6)
                dnb_h, dnb_a = p1 / dnb_den, p2 / dnb_den
                mkt_dnb_h = float(mkt_p[0] / max(mkt_p[0] + mkt_p[2], 1e-6)) if mkt_p is not None else None
                mkt_dnb_a = float(mkt_p[2] / max(mkt_p[0] + mkt_p[2], 1e-6)) if mkt_p is not None else None
                dn1, dn2 = st.columns(2)
                with dn1:
                    _render_core_market_card(f"{_tx('Sin Empate (DNB)', 'Draw No Bet (DNB)', lang)} · {sel_row['home_team_name']}", dnb_h, mkt_dnb_h, _tx("Victoria local excluyendo empates (reembolso en X).", "Home win conditional on non-draw.", lang), theme, lang)
                with dn2:
                    _render_core_market_card(f"{_tx('Sin Empate (DNB)', 'Draw No Bet (DNB)', lang)} · {sel_row['away_team_name']}", dnb_a, mkt_dnb_a, _tx("Victoria visitante excluyendo empates (reembolso en X).", "Away win conditional on non-draw.", lang), theme, lang)

                # Full-Width Chart 1: Market Ranking #1 -> #6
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

                # Full-Width Chart 2: Exact 7x7 Scoreline Heatmap for Selected Match
                best_i_s, best_j_s = np.unravel_index(int(np.argmax(mat_sel)), mat_sel.shape)
                render_chart_header(
                    conclusion_title=_tx(f"Matriz exacta 7×7 (Dixon-Coles): {sel_row['home_team_name']} vs. {sel_row['away_team_name']}", f"Exact 7×7 Scoreline Matrix (Dixon-Coles): {sel_row['home_team_name']} vs. {sel_row['away_team_name']}", lang),
                    subtitle=_tx(f"Marcador más probable: {best_i_s}–{best_j_s} ({mat_sel[best_i_s, best_j_s]*100:.1f}%) · λ Local {lam_h_sel:.2f} vs. λ Visita {lam_a_sel:.2f}.", f"Likeliest score: {best_i_s}–{best_j_s} ({mat_sel[best_i_s, best_j_s]*100:.1f}%) · Home λ {lam_h_sel:.2f} vs. Away λ {lam_a_sel:.2f}.", lang),
                    kicker=_tx("DISTRIBUCIÓN BIVARIADA DE MARCADORES (7×7)", "BIVARIATE SCORELINE DISTRIBUTION (7×7)", lang),
                    theme=theme,
                )
                fig_hm_live = go.Figure(
                    go.Heatmap(
                        z=mat_sel * 100.0,
                        x=[str(x) for x in g_arr],
                        y=[str(y) for y in g_arr],
                        colorscale="Viridis",
                        text=np.round(mat_sel * 100.0, 1),
                        texttemplate="%{text}%",
                        colorbar={"title": {"text": "Prob. (%)"}},
                    )
                )
                fig_hm_live.update_xaxes(title_text=f"{_tx('Goles', 'Goals', lang)} {sel_row['away_team_name']}")
                fig_hm_live.update_yaxes(title_text=f"{_tx('Goles', 'Goals', lang)} {sel_row['home_team_name']}")
                apply_stadium_plotly_layout(fig_hm_live, theme, height=390, show_legend=False)
                st.plotly_chart(fig_hm_live, width="stretch", theme=None, config=PLOTLY_CONFIG)
                render_chart_guide(
                    why_chart=_tx("La matriz 7×7 concentra toda la distribución de goles y marcadores exactos sin saturar la pantalla con decenas de listas verticales.", "A 7×7 heatmap captures every exact scoreline probability simultaneously without cluttering the page.", lang),
                    what_it_does=_tx("Muestra el % exacto de cada marcador 0–6 corregido por correlación de empates bajos (ρ Dixon-Coles) y choque de estilos 4×4.", "Displays exact scoreline percentages corrected by Dixon-Coles low-score correlation and 4×4 tactical clash.", lang),
                    key_finding=_tx(f"El marcador más probable es {best_i_s}–{best_j_s} ({mat_sel[best_i_s, best_j_s]*100:.1f}%), con probabilidad de >2.5 goles de {p_o25*100:.1f}%.", f"Likeliest scoreline is {best_i_s}–{best_j_s} ({mat_sel[best_i_s, best_j_s]*100:.1f}%), with Over 2.5 at {p_o25*100:.1f}%.", lang),
                    theme=theme,
                    lang=lang,
                )

                # Collapsed Secondary Markets (derived strictly from exact 7x7 matrix; zero invented 1T/2T)
                with st.expander(_tx("➕ Mercados secundarios derivados de la matriz 7×7 (O/U 0.5–5.5, PMF goles y Hándicap Asiático)", "➕ Secondary markets from exact 7×7 matrix (O/U 0.5–5.5, Goal PMF & Asian Handicap)", lang), expanded=False):
                    sec_l, sec_r = st.columns(2)
                    with sec_l:
                        st.markdown(f"**{_tx('Escalera Total de Goles (O/U 0.5 a 5.5)', 'Total Goals Ladder (O/U 0.5 to 5.5)', lang)}**")
                        ou_rows_html = []
                        for thr in (0.5, 1.5, 2.5, 3.5, 4.5, 5.5):
                            k_min = int(np.ceil(thr))
                            po = float(mat_sel[(ii_s + jj_s) >= k_min].sum())
                            pu = 1.0 - po
                            ou_rows_html.append(
                                f"<tr><td>{thr:.1f}</td><td>{po*100:.1f}% ({1/max(po,1e-4):.2f})</td><td>{pu*100:.1f}% ({1/max(pu,1e-4):.2f})</td></tr>"
                            )
                        render_html(
                            f"""
                            <div class="bp-table-wrap"><table class="bp-table">
                            <thead><tr><th>{_tx('Línea', 'Line', lang)}</th><th>{_tx('Más (Over)', 'Over', lang)}</th><th>{_tx('Menos (Under)', 'Under', lang)}</th></tr></thead>
                            <tbody>{''.join(ou_rows_html)}</tbody>
                            </table></div>
                            """
                        )
                    with sec_r:
                        st.markdown(f"**{_tx('Hándicap Asiático Compacto (-1.5 a +1.5)', 'Compact Asian Handicap (-1.5 to +1.5)', lang)}**")
                        ah_rows_html = []
                        diff_mat = ii_s - jj_s
                        for line in (-1.5, -0.5, 0.5, 1.5):
                            p_h_ah = float(mat_sel[diff_mat + line > 0].sum())
                            p_a_ah = 1.0 - p_h_ah
                            ah_rows_html.append(
                                f"<tr><td>{line:+.1f}</td><td>{p_h_ah*100:.1f}% ({1/max(p_h_ah,1e-4):.2f})</td><td>{p_a_ah*100:.1f}% ({1/max(p_a_ah,1e-4):.2f})</td></tr>"
                            )
                        render_html(
                            f"""
                            <div class="bp-table-wrap"><table class="bp-table">
                            <thead><tr><th>AH</th><th>{html.escape(str(sel_row['home_team_name']))}</th><th>{html.escape(str(sel_row['away_team_name']))}</th></tr></thead>
                            <tbody>{''.join(ah_rows_html)}</tbody>
                            </table></div>
                            """
                        )

                    # Compact HTML/CSS PMF bar chart for Exact Total Goals (0..6+)
                    st.markdown(f"**{_tx('Distribución PMF de Goles Totales Exactos (0 a 6+)', 'Exact Total Goals PMF Distribution (0 to 6+)', lang)}**")
                    pmf_bars = []
                    tot_grid = ii_s + jj_s
                    for g_tot in range(7):
                        pg = float(mat_sel[tot_grid == g_tot].sum()) if g_tot < 6 else float(mat_sel[tot_grid >= 6].sum())
                        lbl_g = f"{g_tot}+" if g_tot == 6 else str(g_tot)
                        w_pct = min(100.0, pg * 280.0)
                        pmf_bars.append(
                            f'<div style="display:flex;align-items:center;gap:0.5rem;margin:0.18rem 0;font-size:0.78rem;" class="bp-num">'
                            f'<span style="width:28px;font-weight:700;color:{theme["text_primary"]};">{lbl_g}</span>'
                            f'<div style="flex:1;height:10px;background:{theme["badge_bg"]};border-radius:999px;overflow:hidden;">'
                            f'<div style="width:{w_pct:.1f}%;height:100%;background:{theme["primary"]};"></div></div>'
                            f'<span style="width:52px;text-align:right;color:{theme["text_secondary"]};">{pg*100:.1f}%</span></div>'
                        )
                    render_html("<div>" + "".join(pmf_bars) + "</div>")

            # --- PILLAR 2: DIAGNÓSTICO ---
            with t_diag:
                d1, d2, d3 = st.columns(3)
                with d1:
                    render_kpi_card(_tx("Entropía Normalizada", "Normalized Entropy", lang), f"{ent_norm:.3f}", _tx("0 = certeza, 1 = 33/33/33", "0 = certain, 1 = uniform", lang), "accent", theme=theme)
                with d2:
                    mapd_val = mapd(np.array([p1, px, p2]), mkt_p) * 100.0 if mkt_p is not None else float("nan")
                    render_kpi_card(
                        _tx("Divergencia MAPD vs. Mercado", "MAPD vs. Market", lang),
                        f"{mapd_val:.2f} pp" if np.isfinite(mapd_val) else "—",
                        _tx(f"Devig {sel_devig_lbl}", f"{sel_devig_lbl} devig", lang),
                        "primary",
                        theme=theme,
                    )
                with d3:
                    ovr_str = f"{(dv_res['overround'] - 1.0) * 100.0:.2f}%" if (dv_res is not None and np.isfinite(dv_res["overround"])) else "—"
                    render_kpi_card(_tx("Margen Casa (Overround)", "Bookmaker Overround", lang), ovr_str, str(sel_row.get("odds_source") or "—"), "model", theme=theme)

                render_callout_box(
                    _tx("Lectura Táctica del Choque 4×4", "4×4 Tactical Clash Insight", lang),
                    insight_txt,
                    tone="primary",
                    theme=theme,
                )

                # Collapsed Devig & Overround Simulator Accordion
                with st.expander(_tx("🧮 Simulador de Margen / Overround y Comparativa Devig (Mult / Power / Shin / Log)", "🧮 Margin / Overround Simulator & Devig Comparison (Mult / Power / Shin / Log)", lang), expanded=False):
                    sim_margin_pct = st.select_slider(
                        _tx("Margen simulado de casa sobre cuotas justas del modelo (%)", "Simulated bookmaker margin over fair model odds (%)", lang),
                        options=[0, 3, 5, 8, 12],
                        value=5,
                        key="v10_overround_sim_slider",
                    )
                    m_fac = 1.0 + sim_margin_pct / 100.0
                    sim_odds = [1.0 / max(p * m_fac, 1e-4) for p in (p1, px, p2)]
                    # Compare devig on real odds if available, else on simulated margin odds
                    ref_odds = [oh, od, oa] if has_mkt_odds else sim_odds
                    dv_mult = devig_compare(ref_odds, method="multiplicative")["probs"]
                    dv_pow = devig_compare(ref_odds, method="power")["probs"]
                    dv_shin = devig_compare(ref_odds, method="shin")["probs"]
                    dv_log = devig_compare(ref_odds, method="logarithmic")["probs"]

                    sim_tbl = pd.DataFrame(
                        {
                            "1X2": [f"1 ({sel_row['home_team_name']})", _tx("X (Empate)", "X (Draw)", lang), f"2 ({sel_row['away_team_name']})"],
                            _tx("Prob. Modelo (%)", "Model Prob (%)", lang): [p1 * 100.0, px * 100.0, p2 * 100.0],
                            _tx("Cuota Justa", "Fair Odds", lang): [1.0 / p1, 1.0 / px, 1.0 / p2],
                            _tx(f"Cuota c/{sim_margin_pct}% Vig", f"Odds w/{sim_margin_pct}% Vig", lang): sim_odds,
                            "Mult (%)": dv_mult * 100.0,
                            "Power (%)": dv_pow * 100.0,
                            "Shin (%)": dv_shin * 100.0,
                            "Log (%)": dv_log * 100.0,
                        }
                    )
                    render_centered_table(sim_tbl, download_filename="v10_devig_sim.csv", download_key="dl_v10_devig_sim", theme=theme, lang=lang)
                    render_table_legend(
                        [
                            ("Power / Shin", _tx("Métodos no lineales que corrigen el sesgo favorito-underdog (Power redujo el ECE en -53.6% en auditoría v7.1).", "Non-linear devig methods correcting favourite-longshot bias (Power cut ECE by -53.6% in v7.1 audit).", lang)),
                            (_tx("Cuota Justa", "Fair Odds", lang), _tx("Inversa exacta 1/P sin margen comercial.", "Exact inverse 1/P with zero bookmaker margin.", lang)),
                        ],
                        theme=theme,
                        lang=lang,
                    )

                # Club Style Vulnerability matchup context when available
                if not vuln_df.empty:
                    sh_name = str(sel_row["style_home"])
                    sa_name = str(sel_row["style_away"])
                    vh = vuln_df[(vuln_df["team_id"] == str(sel_row["home_team_id"])) & (vuln_df["opponent_style"] == sa_name)]
                    va = vuln_df[(vuln_df["team_id"] == str(sel_row["away_team_id"])) & (vuln_df["opponent_style"] == sh_name)]
                    if not vh.empty or not va.empty:
                        parts_v = []
                        if not vh.empty:
                            r_vh = vh.iloc[0]
                            parts_v.append(_tx(f"{sel_row['home_team_name']} ante {_display_style(sa_name, lang)}: {float(r_vh['ppg']):.2f} PPG ({int(r_vh['n_matches'])} PJ, ventaja Elo {float(r_vh['elo_adjusted_edge'])*100:+.1f} pp).", f"{sel_row['home_team_name']} vs {_display_style(sa_name, lang)}: {float(r_vh['ppg']):.2f} PPG ({int(r_vh['n_matches'])} MP, Elo edge {float(r_vh['elo_adjusted_edge'])*100:+.1f} pp).", lang))
                        if not va.empty:
                            r_va = va.iloc[0]
                            parts_v.append(_tx(f"{sel_row['away_team_name']} ante {_display_style(sh_name, lang)}: {float(r_va['ppg']):.2f} PPG ({int(r_va['n_matches'])} PJ, ventaja Elo {float(r_va['elo_adjusted_edge'])*100:+.1f} pp).", f"{sel_row['away_team_name']} vs {_display_style(sh_name, lang)}: {float(r_va['ppg']):.2f} PPG ({int(r_va['n_matches'])} MP, Elo edge {float(r_va['elo_adjusted_edge'])*100:+.1f} pp).", lang))
                        render_callout_box(_tx("Historial del Club ante el Estilo Rival", "Club History vs. Opponent Style", lang), " ".join(parts_v), tone="accent", theme=theme)

            # --- PILLAR 3: DESCRIPCIÓN ---
            with t_desc:
                f_h = _extract_recent_form(hist_df, str(sel_row["home_team_id"]), str(sel_row["home_team_name"]), n=5)
                f_a = _extract_recent_form(hist_df, str(sel_row["away_team_id"]), str(sel_row["away_team_name"]), n=5)
                fc1, fc2 = st.columns(2)
                with fc1:
                    st.markdown(f"**{_tx('Forma Reciente (5P)', 'Recent Form (5M)', lang)} — {sel_row['home_team_name']}**")
                    render_form_badges(f_h, lang=lang, theme=theme)
                with fc2:
                    st.markdown(f"**{_tx('Forma Reciente (5P)', 'Recent Form (5M)', lang)} — {sel_row['away_team_name']}**")
                    render_form_badges(f_a, lang=lang, theme=theme)

                st.markdown(f"**{_tx('Últimos Encuentros Directos (H2H · 2024–2026)', 'Recent Head-to-Head (H2H · 2024–2026)', lang)}**")
                h2h_df = _extract_h2h(hist_df, str(sel_row["home_team_id"]), str(sel_row["away_team_id"]), str(sel_row["home_team_name"]), str(sel_row["away_team_name"]), n=5)
                if h2h_df.empty:
                    st.info(_tx("Sin enfrentamientos directos recientes registrados en el periodo 2024–2026.", "No recent direct head-to-head matches recorded in 2024–2026.", lang))
                else:
                    h2h_chunks = []
                    for hr in h2h_df.to_dict(orient="records"):
                        ht_h = hr.get("home_score_ht")
                        ht_a = hr.get("away_score_ht")
                        ht_badge = (
                            f'<span style="margin-left:0.35rem;padding:0.08rem 0.35rem;border-radius:4px;background:{theme["badge_bg"]};border:1px solid {theme["border"]};font-size:0.70rem;color:{theme["text_secondary"]};">HT {_safe_int(ht_h)}–{_safe_int(ht_a)}</span>'
                            if (ht_h is not None and ht_a is not None and pd.notna(ht_h) and pd.notna(ht_a))
                            else ""
                        )
                        h2h_chunks.append(
                            f'<div style="display:flex;align-items:center;justify-content:space-between;padding:0.42rem 0.7rem;border-bottom:1px solid {theme["border"]};font-size:0.82rem;" class="bp-num">'
                            f'<span style="color:{theme["text_secondary"]};width:92px;">{html.escape(str(hr["match_date_str"]))}</span>'
                            f'<span style="flex:1;text-align:right;font-weight:600;color:{theme["text_primary"]};padding-right:0.5rem;">{html.escape(str(hr["home_team_name"]))}</span>'
                            f'<span style="display:inline-flex;gap:4px;align-items:center;">'
                            f'<span style="padding:0.12rem 0.45rem;border-radius:5px;background:{theme["bg_main"]};border:1px solid {theme["border"]};font-weight:800;color:{theme["text_primary"]};">{_safe_int(hr["home_goals"])}</span>'
                            f'<span style="padding:0.12rem 0.45rem;border-radius:5px;background:{theme["bg_main"]};border:1px solid {theme["border"]};font-weight:800;color:{theme["text_primary"]};">{_safe_int(hr["away_goals"])}</span>'
                            f'{ht_badge}'
                            f'</span>'
                            f'<span style="flex:1;text-align:left;font-weight:600;color:{theme["text_primary"]};padding-left:0.5rem;">{html.escape(str(hr["away_team_name"]))}</span>'
                            f'<span style="color:{theme["text_secondary"]};font-size:0.75rem;">{html.escape(format_league_label(hr["league_code"], lang))}</span>'
                            f'</div>'
                        )
                    render_html(f'<div style="background:{theme["bg_card"]};border:1px solid {theme["border"]};border-radius:10px;margin-bottom:0.75rem;">' + "".join(h2h_chunks) + "</div>")

                st.markdown(f"**{_tx('Tabla de Posiciones (Atenuación Selectiva del Duelo)', 'League Standings (Selective Matchup Dimming)', lang)}**")
                if standings_df.empty:
                    st.info(_tx("Tabla de posiciones no disponible para esta competición (torneo de copa o muestra insuficiente).", "Standings unavailable for this competition (cup format or insufficient sample).", lang))
                else:
                    render_standings_dimmed_table(
                        standings_df,
                        highlight_teams={str(sel_row["home_team_name"]), str(sel_row["away_team_name"])},
                        legend_items=[
                            (_tx("PJ / PG / PE / PP", "MP / W / D / L", lang), _tx("Partidos jugados, ganados, empatados y perdidos.", "Matches played, won, drawn, and lost.", lang)),
                            (_tx("DG / PTS", "GD / PTS", lang), _tx("Diferencia de goles y puntos acumulados; los 2 clubes del duelo aparecen resaltados.", "Goal difference and points; the 2 matchup teams are highlighted.", lang)),
                        ],
                        theme=theme,
                        lang=lang,
                    )

            # --- PILLAR 4: PRESCRIPCIÓN ---
            with t_pres:
                render_callout_box(
                    _tx("Guía rápida de perfiles de riesgo (cómo elegir)", "Quick Guide to Risk Profiles (How to Choose)", lang),
                    _tx(
                        "• Conservador: selecciona menos partidos, exige una ventaja mínima alta (>= 7 pp frente al mercado) y reduce el tamaño de apuesta (Kelly 0.15x, tope 1.5% por duelo / 8% por jornada). "
                        "• Equilibrado (Recomendado): estándar institucional del sistema; exige ventaja entre 5 y 30 pp con Kelly 0.25x (tope 2% por partido). "
                        "• Value / Edge: optimiza toda la cartera de la jornada de forma simultánea (SLSQP) respetando un tope global de 12% del capital por jornada.",
                        "• Conservative: fewer picks, requires a steeper >= 7 pp edge vs market with smaller sizing (0.15x Kelly, 1.5% match / 8% slate cap). "
                        "• Balanced (Recommended): institutional default requiring 5–30 pp edge with 0.25x Kelly (2% single-match cap). "
                        "• Value / Edge: jointly optimizes the full slate via SLSQP under a strict 12% total slate bankroll cap.",
                        lang,
                    ),
                    tone="model",
                    theme=theme,
                )
                prof_opts = [
                    _tx("Equilibrado (Kelly 0.25x · Edge 5–30%)", "Balanced (0.25x Kelly · Edge 5–30%)", lang),
                    _tx("Conservador (Kelly 0.15x · Edge 7–30%)", "Conservative (0.15x Kelly · Edge 7–30%)", lang),
                    _tx("Value / Edge (Kelly 0.25x · Tope Jornada 12%)", "Value / Edge (0.25x Kelly · 12% Slate Cap)", lang),
                ]
                sel_prof = st.radio(
                    _tx("Perfil de Riesgo y Gestión de Capital", "Risk Profile & Capital Sizing", lang),
                    prof_opts,
                    horizontal=True,
                    key="v10_risk_profile_radio",
                )
                if sel_prof == prof_opts[1]:
                    r_cfg = ValueSanityConfig(min_edge=0.07, max_edge=0.30, kelly_fraction=0.15, max_single_stake=0.015, max_slate_exposure=0.08)
                else:
                    r_cfg = ValueSanityConfig(min_edge=0.05, max_edge=0.30, kelly_fraction=0.25, max_single_stake=0.02, max_slate_exposure=0.12)

                # Evaluate selected match 1X2 gates
                side_names = [f"1 · {sel_row['home_team_name']}", _tx("X · Empate", "X · Draw", lang), f"2 · {sel_row['away_team_name']}"]
                match_gate_rows = []
                if has_mkt_odds and mkt_p is not None:
                    for k_i, (s_lbl, pm_i, od_i, pk_i) in enumerate(zip(side_names, (p1, px, p2), (oh, od, oa), mkt_p)):
                        g_res = apply_value_sanity_gates(pm_i, od_i, float(pk_i), r_cfg)
                        match_gate_rows.append({"side": s_lbl, "p_model": pm_i, "odds": od_i, "p_mkt": float(pk_i), **g_res})
                else:
                    for s_lbl, pm_i in zip(side_names, (p1, px, p2)):
                        match_gate_rows.append({"side": s_lbl, "p_model": pm_i, "odds": float("nan"), "p_mkt": float("nan"), "eligible": False, "rejection_reason": "NO_ODDS", "edge": float("nan"), "ev": float("nan"), "capped_kelly": 0.0})

                elig_match = [r for r in match_gate_rows if r["eligible"]]
                if not elig_match:
                    reasons_str = " · ".join(f"{r['side']}: {r['rejection_reason']}" for r in match_gate_rows)
                    render_callout_box(
                        _tx("Sin valor estadístico detectado — no se recomienda exposición", "No statistical value detected — zero exposure recommended", lang),
                        _tx(
                            f"Ningún mercado 1X2 de este duelo supera las puertas de cordura ({reasons_str}). Mantener disciplina de capital (0% stake).",
                            f"No 1X2 side passes Value Sanity Gates ({reasons_str}). Maintain capital discipline (0% stake).",
                            lang,
                        ),
                        tone="benchmark",
                        theme=theme,
                    )
                else:
                    best_m = sorted(elig_match, key=lambda x: -x["edge"])[0]
                    render_callout_box(
                        _tx(f"Señal Apta en Duelo Seleccionado: {best_m['side']}", f"Eligible Pick on Selected Fixture: {best_m['side']}", lang),
                        _tx(
                            f"Prob. Modelo {best_m['p_model']*100:.1f}% vs. Mercado {sel_devig_lbl} {best_m['p_mkt']*100:.1f}% (Edge {best_m['edge']*100:+.1f} pp, Cuota {best_m['odds']:.2f}, Stake Kelly acotado {best_m['capped_kelly']*100:.2f}%).",
                            f"Model {best_m['p_model']*100:.1f}% vs. {sel_devig_lbl} Market {best_m['p_mkt']*100:.1f}% (Edge {best_m['edge']*100:+.1f} pp, Odds {best_m['odds']:.2f}, Capped Kelly {best_m['capped_kelly']*100:.2f}%).",
                            lang,
                        ),
                        tone="primary",
                        theme=theme,
                    )

                # Evaluate Simultaneous Kelly across the ENTIRE filtered slate (max 12% slate cap)
                slate_cands = []
                for row_s in filtered.to_dict(orient="records"):
                    s_oh = _safe_float(row_s.get("odds_consensus_H"), float("nan"))
                    s_od = _safe_float(row_s.get("odds_consensus_D"), float("nan"))
                    s_oa = _safe_float(row_s.get("odds_consensus_A"), float("nan"))
                    if not (np.isfinite(s_oh) and np.isfinite(s_od) and np.isfinite(s_oa) and s_oh > 1.0 and s_od > 1.0 and s_oa > 1.0):
                        continue
                    s_dv = devig_compare([s_oh, s_od, s_oa], method=devig_method)["probs"]
                    if not np.all(np.isfinite(s_dv)):
                        continue
                    s_probs = (_safe_float(row_s["prob_1"]), _safe_float(row_s["prob_x"]), _safe_float(row_s["prob_2"]))
                    s_odds = (s_oh, s_od, s_oa)
                    s_tags = ("1", "X", "2")
                    best_side = None
                    for tag_k, pm_k, od_k, pk_k in zip(s_tags, s_probs, s_odds, s_dv):
                        gk = apply_value_sanity_gates(pm_k, od_k, float(pk_k), r_cfg)
                        if gk["eligible"] and (best_side is None or gk["edge"] > best_side["edge"]):
                            best_side = {
                                "fixture": f"{row_s['home_team_name']} vs. {row_s['away_team_name']}",
                                "league": str(row_s["league_code"]),
                                "side": tag_k,
                                "p_model": pm_k,
                                "p_mkt": float(pk_k),
                                "odds": od_k,
                                "edge": gk["edge"],
                            }
                    if best_side is not None:
                        slate_cands.append(best_side)

                if not slate_cands:
                    st.info(_tx("Cartelera filtrada: 0 selecciones cumplen simultáneamente Edge [5–30%], cuotas [1.10–20.0] y probabilidad [2–98%].", "Filtered slate: 0 picks simultaneously satisfy Edge [5–30%], odds [1.10–20.0], and prob [2–98%].", lang))
                else:
                    sim_k = multiple_simultaneous_kelly(
                        [c["p_model"] for c in slate_cands],
                        [c["odds"] for c in slate_cands],
                        r_cfg,
                    )
                    stakes_v = sim_k["stakes"]
                    rm = sim_k["risk_metrics"]
                    rk1, rk2, rk3, rk4 = st.columns(4)
                    with rk1:
                        render_kpi_card(_tx("Exposición Jornada", "Slate Exposure", lang), f"{rm['total_exposure']*100:.2f}%", f"{_tx('Tope', 'Cap', lang)}: {r_cfg.max_slate_exposure*100:.0f}%", "primary", theme=theme)
                    with rk2:
                        render_kpi_card(_tx("EV Esperado Cartera", "Expected Portfolio EV", lang), f"{rm['expected_ev']*100:+.2f}%", f"Log-Growth: {rm['expected_log_growth']*100:+.3f}%", "home", theme=theme)
                    with rk3:
                        render_kpi_card("Sharpe", f"{rm['sharpe_ratio']:.2f}", _tx("Retorno / Volatilidad", "Return / Volatility", lang), "accent", theme=theme)
                    with rk4:
                        render_kpi_card("VaR 95%", f"{rm['var_95']*100:.2f}%", _tx("Pérdida cola 5%", "5% tail loss", lang), "danger", theme=theme)

                    top_picks = sorted(
                        [{**c, "stake_pct": float(st_k) * 100.0} for c, st_k in zip(slate_cands, stakes_v) if st_k > 1e-5],
                        key=lambda x: -x["edge"],
                    )[:3]
                    ptbl = pd.DataFrame(
                        {
                            _tx("Liga", "League", lang): [format_league_label(p_i["league"], lang) for p_i in top_picks],
                            _tx("Partido", "Fixture", lang): [p_i["fixture"] for p_i in top_picks],
                            _tx("Selección", "Pick", lang): [p_i["side"] for p_i in top_picks],
                            _tx("Prob. (%)", "Prob. (%)", lang): [p_i["p_model"] * 100.0 for p_i in top_picks],
                            _tx("Cuota", "Odds", lang): [p_i["odds"] for p_i in top_picks],
                            "Edge (pp)": [p_i["edge"] * 100.0 for p_i in top_picks],
                            _tx("Stake Kelly (%)", "Kelly Stake (%)", lang): [p_i["stake_pct"] for p_i in top_picks],
                        }
                    )
                    render_centered_table(ptbl, download_filename="v10_simultaneous_kelly_picks.csv", download_key="dl_v10_kelly_picks", theme=theme, lang=lang)
                    render_table_legend(
                        [
                            ("Edge (pp)", _tx(f"Ventaja en puntos porcentuales frente a mercado devig {sel_devig_lbl} (filtrado entre 5 y 30 pp).", f"Percentage-point edge vs {sel_devig_lbl} devigged market (gated between 5 and 30 pp).", lang)),
                            (_tx("Stake Kelly (%)", "Kelly Stake (%)", lang), _tx("Asignación simultánea SLSQP acotada a 2% por partido y 12% total por jornada.", "SLSQP simultaneous allocation capped at 2% per match and 12% per slate.", lang)),
                        ],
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

        def _fmt_sim_club(raw_lbl: str) -> str:
            if raw_lbl.endswith(")") and "(" in raw_lbl:
                nm_part, code_part = raw_lbl.rsplit("(", 1)
                return f"{nm_part.strip()} ({format_league_label(code_part[:-1], lang)})"
            return raw_lbl

        def _set_sim_pair(h_target: str, a_target: str, note: str) -> None:
            st.session_state["sel_home_club"] = h_target
            st.session_state["sel_away_club"] = a_target
            st.session_state["sim_scenario_note"] = note

        b1, b2, b3 = st.columns(3)
        with b1:
            st.button(
                "🟢 Real Madrid vs. Barcelona",
                key="btn_scen_1",
                width="stretch",
                on_click=_set_sim_pair,
                args=(
                    _find_opt(labels_list, "Real Madrid (SP1)", 0),
                    _find_opt(labels_list, "Barcelona (SP1)", 1),
                    _tx("Escenario Base: duelo de élite equilibrado con ligera ventaja local.", "Base Scenario: balanced elite clash with slight home edge.", lang),
                ),
            )
        with b2:
            st.button(
                "🟡 Arsenal vs. Liverpool",
                key="btn_scen_2",
                width="stretch",
                on_click=_set_sim_pair,
                args=(
                    _find_opt(labels_list, "Arsenal (E0)", 0),
                    _find_opt(labels_list, "Liverpool (E0)", 1),
                    _tx("Zona Gris: dos contendientes de Premier separados por margen mínimo.", "Close Call: two Premier League contenders separated by minimal margin.", lang),
                ),
            )
        with b3:
            st.button(
                "🔴 Bayern Munich vs. Augsburg",
                key="btn_scen_3",
                width="stretch",
                on_click=_set_sim_pair,
                args=(
                    _find_opt(labels_list, "Bayern Munich (D1)", 0),
                    _find_opt(labels_list, "Augsburg (D1)", 1),
                    _tx("Sorpresa Real 24/01/2026: Bayern tenía 93.1% de probabilidad pero perdió 1–2.", "Real Upset 2026-01-24: Bayern held 93.1% win odds yet lost 1–2.", lang),
                ),
            )

        render_callout_box(_tx("Escenario Activo", "Active Scenario", lang), st.session_state["sim_scenario_note"], tone="model", theme=theme)

        s1, s2, s3 = st.columns([1.2, 1.2, 1.0])
        with s1:
            home_lbl = st.selectbox(_tx("Club Local (A → Z)", "Home Club (A → Z)", lang), labels_list, format_func=_fmt_sim_club, key="sel_home_club")
        with s2:
            away_lbl = st.selectbox(_tx("Club Visitante (A → Z)", "Away Club (A → Z)", lang), labels_list, format_func=_fmt_sim_club, key="sel_away_club")
        with s3:
            neutral_mode = st.checkbox(tr("v74.v10_neutral_chk", lang), value=False, key="v10_sim_neutral_chk")
            home_adv = st.slider(
                _tx("Ventaja Local Elo (pts)", "Home Elo Advantage (pts)", lang),
                -40,
                120,
                0 if neutral_mode else 65,
                5,
                disabled=neutral_mode,
                key="slider_home_adv",
            )

        st.session_state["sim_home_label"] = home_lbl
        st.session_state["sim_away_label"] = away_lbl

        h_row = clubs[clubs["label"] == home_lbl].iloc[0]
        a_row = clubs[clubs["label"] == away_lbl].iloc[0]
        eff_home_adv = 0.0 if neutral_mode else float(home_adv)
        rho_sim = float(poisson_art["dixon_coles_rho"])

        vuln_df = v6_tables.get("club_style_vuln", pd.DataFrame())
        style_note = _tx("Ajuste táctico 4×4: estándar", "4×4 tactical adjustment: standard", lang)
        s_h_val: str | None = None
        s_a_val: str | None = None
        if not vuln_df.empty and not matrix_df.empty:
            sh_s = vuln_df[vuln_df["team_id"] == h_row["team_id"]]["club_current_style"]
            sa_s = vuln_df[vuln_df["team_id"] == a_row["team_id"]]["club_current_style"]
            if len(sh_s) > 0 and len(sa_s) > 0:
                s_h_val, s_a_val = str(sh_s.iloc[0]), str(sa_s.iloc[0])

        def _eval_pair_lambdas(feat_dict: dict[str, Any]) -> tuple[float, float]:
            x_df = pd.DataFrame([{
                "elo_diff_pre": float(feat_dict["elo_diff_pre"]),
                "H_gf_ewm5": float(feat_dict["H_gf_ewm5"]),
                "H_ga_ewm5": float(feat_dict["H_ga_ewm5"]),
                "A_gf_ewm5": float(feat_dict["A_gf_ewm5"]),
                "A_ga_ewm5": float(feat_dict["A_ga_ewm5"]),
                "H_venue_ppg_ewm5": float(feat_dict["H_venue_ppg_ewm5"]),
                "A_venue_ppg_ewm5": float(feat_dict["A_venue_ppg_ewm5"]),
                "H_season_ppg_pre": float(feat_dict["H_season_ppg_pre"]),
                "A_season_ppg_pre": float(feat_dict["A_season_ppg_pre"]),
            }])
            lh = float(poisson_art["model_home"].predict(x_df)[0])
            la = float(poisson_art["model_away"].predict(x_df)[0])
            sh_k = feat_dict.get("H_style")
            sa_k = feat_dict.get("A_style")
            if sh_k and sa_k and not matrix_df.empty:
                cell_k = matrix_df[(matrix_df["style_a"] == sh_k) & (matrix_df["style_b"] == sa_k)]
                if not cell_k.empty:
                    ma_k = 1.0 + 0.65 * (float(cell_k["goals_multiplier_a"].iloc[0]) - 1.0)
                    mb_k = 1.0 + 0.65 * (float(cell_k["goals_multiplier_b"].iloc[0]) - 1.0)
                    lh = float(np.clip(lh * ma_k, 0.15, 4.50))
                    la = float(np.clip(la * mb_k, 0.15, 4.50))
            return lh, la

        base_feat_row = {
            "elo_diff_pre": float(h_row["elo_current"] + eff_home_adv - a_row["elo_current"]),
            "H_gf_ewm5": float(h_row["gf_ewm5"]) if pd.notna(h_row["gf_ewm5"]) else 1.4,
            "H_ga_ewm5": float(h_row["ga_ewm5"]) if pd.notna(h_row["ga_ewm5"]) else 1.2,
            "A_gf_ewm5": float(a_row["gf_ewm5"]) if pd.notna(a_row["gf_ewm5"]) else 1.3,
            "A_ga_ewm5": float(a_row["ga_ewm5"]) if pd.notna(a_row["ga_ewm5"]) else 1.3,
            "H_venue_ppg_ewm5": (
                0.5 * (float(h_row["home_ppg_5"]) + float(h_row["away_ppg_5"]))
                if (neutral_mode and pd.notna(h_row["home_ppg_5"]) and pd.notna(h_row["away_ppg_5"]))
                else (float(h_row["home_ppg_5"]) if pd.notna(h_row["home_ppg_5"]) else 1.6)
            ),
            "A_venue_ppg_ewm5": (
                0.5 * (float(a_row["home_ppg_5"]) + float(a_row["away_ppg_5"]))
                if (neutral_mode and pd.notna(a_row["home_ppg_5"]) and pd.notna(a_row["away_ppg_5"]))
                else (float(a_row["away_ppg_5"]) if pd.notna(a_row["away_ppg_5"]) else 1.1)
            ),
            "H_season_ppg_pre": float(h_row["season_ppg"]) if pd.notna(h_row["season_ppg"]) else 1.4,
            "A_season_ppg_pre": float(a_row["season_ppg"]) if pd.notna(a_row["season_ppg"]) else 1.3,
            "H_style": s_h_val,
            "A_style": s_a_val,
        }

        if s_h_val and s_a_val and not matrix_df.empty:
            cell = matrix_df[(matrix_df["style_a"] == s_h_val) & (matrix_df["style_b"] == s_a_val)]
            if not cell.empty:
                ma = 1.0 + 0.65 * (float(cell["goals_multiplier_a"].iloc[0]) - 1.0)
                mb = 1.0 + 0.65 * (float(cell["goals_multiplier_b"].iloc[0]) - 1.0)
                style_note = f"{_display_style(s_h_val, lang)} vs. {_display_style(s_a_val, lang)} (×{ma:.2f} / ×{mb:.2f})"

        lam_h, lam_a = _eval_pair_lambdas(base_feat_row)
        mat = _scoreline_grid_dc(lam_h, lam_a, rho_sim, max_goals=6)
        g = np.arange(7)
        ii, jj = np.meshgrid(g, g, indexing="ij")

        if neutral_mode:
            def _predict_1x2_fn(fd: dict[str, Any]) -> np.ndarray:
                lh_f, la_f = _eval_pair_lambdas(fd)
                m_f = _scoreline_grid_dc(lh_f, la_f, rho_sim, max_goals=6)
                return np.array([float(m_f[ii > jj].sum()), float(m_f[ii == jj].sum()), float(m_f[ii < jj].sum())])

            sym_p = predict_neutral_symmetric(_predict_1x2_fn, base_feat_row)
            p_h, p_d, p_a = float(sym_p[0]), float(sym_p[1]), float(sym_p[2])
            rev_feat = {
                "elo_diff_pre": -base_feat_row["elo_diff_pre"],
                "H_gf_ewm5": base_feat_row["A_gf_ewm5"],
                "H_ga_ewm5": base_feat_row["A_ga_ewm5"],
                "A_gf_ewm5": base_feat_row["H_gf_ewm5"],
                "A_ga_ewm5": base_feat_row["H_ga_ewm5"],
                "H_venue_ppg_ewm5": base_feat_row["A_venue_ppg_ewm5"],
                "A_venue_ppg_ewm5": base_feat_row["H_venue_ppg_ewm5"],
                "H_season_ppg_pre": base_feat_row["A_season_ppg_pre"],
                "A_season_ppg_pre": base_feat_row["H_season_ppg_pre"],
                "H_style": s_a_val,
                "A_style": s_h_val,
            }
            lh_rev, la_rev = _eval_pair_lambdas(rev_feat)
            mat_rev = _scoreline_grid_dc(lh_rev, la_rev, rho_sim, max_goals=6)
            mat = 0.5 * (mat + mat_rev.T)
            lam_h, lam_a = 0.5 * (lam_h + la_rev), 0.5 * (lam_a + lh_rev)
            style_note += _tx(" · Sede Neutral Simétrica (A↔B)", " · Symmetric Neutral Venue (A↔B)", lang)
        else:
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

        # Tornado What-If ±15% Sensitivity Analysis (100% full width, zero nested expanders)
        st.markdown("---")
        torn = compute_match_tornado(
            poisson_art,
            {
                "lam_home": lam_h,
                "lam_away": lam_a,
                "rho": rho_sim,
                "home_adv_elo": eff_home_adv,
            },
            delta=0.15,
        )
        levs = torn["levers"][::-1]
        y_lbls = [lv["label_en"] if str(lang).lower().startswith("en") else lv["label_es"] for lv in levs]
        dp_plus = [float(lv["plus_delta_p1"]) * 100.0 for lv in levs]
        dp_minus = [float(lv["minus_delta_p1"]) * 100.0 for lv in levs]

        render_chart_header(
            conclusion_title=_tx(
                f"Tornado What-If (±15%): qué palanca mueve más la probabilidad de {h_row['team_name']}",
                f"What-If Tornado (±15%): which lever moves {h_row['team_name']} win probability most",
                lang,
            ),
            subtitle=_tx(
                f"Impacto exacto (en pp sobre P(1) base = {p_h*100:.1f}%) al variar ±15% cada factor del motor Dixon-Coles.",
                f"Exact shift (pp on base P(1) = {p_h*100:.1f}%) when perturbing each Dixon-Coles lever by ±15%.",
                lang,
            ),
            kicker=tr("v74.v10_tornado_kicker", lang),
            theme=theme,
        )
        fig_torn = go.Figure()
        fig_torn.add_trace(
            go.Bar(
                y=y_lbls,
                x=dp_plus,
                orientation="h",
                name=_tx("Perturbación +15%", "+15% Shock", lang),
                marker={"color": theme["primary"]},
                text=[f"{v:+.1f} pp" for v in dp_plus],
                textposition="outside",
            )
        )
        fig_torn.add_trace(
            go.Bar(
                y=y_lbls,
                x=dp_minus,
                orientation="h",
                name=_tx("Perturbación −15%", "−15% Shock", lang),
                marker={"color": theme["danger"]},
                text=[f"{v:+.1f} pp" for v in dp_minus],
                textposition="outside",
            )
        )
        fig_torn.add_vline(x=0.0, line_color=theme["border"], line_width=1.4)
        fig_torn.update_layout(barmode="overlay")
        max_abs_t = max(4.0, max(abs(x) for x in (dp_plus + dp_minus)) * 1.25)
        fig_torn.update_xaxes(title_text=_tx(f"Cambio en P({h_row['team_name']}) (pp)", f"Shift in P({h_row['team_name']}) (pp)", lang), range=[-max_abs_t, max_abs_t])
        fig_torn.update_yaxes(title_text="")
        apply_stadium_plotly_layout(fig_torn, theme, height=340)
        st.plotly_chart(fig_torn, width="stretch", theme=None, config=PLOTLY_CONFIG)
        top_lv = torn["levers"][0]
        top_lv_lbl = top_lv["label_en"] if str(lang).lower().startswith("en") else top_lv["label_es"]
        render_chart_guide(
            why_chart=_tx(
                "El diagrama Tornado jerarquiza qué supuesto táctico o baja de última hora altera más el pronóstico del partido.",
                "A Tornado chart ranks which tactical assumption or late team-news shock alters the forecast most.",
                lang,
            ),
            what_it_does=_tx(
                "Perturba cada variable en +15% (verde) y −15% (rojo) manteniendo las demás constantes y mide el desplazamiento en puntos porcentuales de P(Local).",
                "Perturbs each lever by +15% (green) and −15% (red) ceteris paribus and plots the resulting pp shift in Home Win probability.",
                lang,
            ),
            key_finding=_tx(
                f"La palanca de mayor sensibilidad es {top_lv_lbl} (oscilación máxima de ±{float(top_lv['max_prob_swing'])*100:.1f} pp).",
                f"The most sensitive lever is {top_lv_lbl} (maximum swing ±{float(top_lv['max_prob_swing'])*100:.1f} pp).",
                lang,
            ),
            theme=theme,
            lang=lang,
        )


# =============================================================================
# VIEW 11 — Tracker de Estrellas 2026/27 (Doble Ventana Justa: Europea vs Calendario)
# =============================================================================
def _load_calendar_year_stars(year_int: int) -> pd.DataFrame:
    """Lazy-load historical calendar/season top-30 stars from universal Parquet for years <= 2025."""
    from pathlib import Path

    pu_path = Path(__file__).resolve().parents[1] / "data" / "processed" / "player_seasons_universal_360.parquet"
    if not pu_path.exists():
        return pd.DataFrame()
    pu = pd.read_parquet(
        pu_path,
        columns=[
            "player_id", "player", "club", "league_code", "season_start_year", "season_label",
            "age_at_season_peak", "matches_played", "minutes", "goals", "assists", "npg_90", "xg",
        ],
    )
    target_ssn = year_int - 1
    sub = pu[pu["season_start_year"] == target_ssn].copy()
    if sub.empty:
        return pd.DataFrame()
    sub["goal_contributions"] = sub["goals"].fillna(0) + sub["assists"].fillna(0)
    sub = sub[sub["minutes"].fillna(0) >= 600].sort_values(["goal_contributions", "goals"], ascending=[False, False]).drop_duplicates("player_id")
    feat_names = {"Cristiano Ronaldo", "Lionel Messi", "Kylian Mbappé", "Erling Haaland", "Lamine Yamal"}
    feat_rows = sub[sub["player"].astype(str).isin(feat_names)]
    top_rows = pd.concat([feat_rows, sub[~sub["player"].astype(str).isin(feat_names)].head(25)], ignore_index=True).drop_duplicates("player_id").head(30)
    top_rows["player_name"] = top_rows["player"].astype(str)
    top_rows["is_featured_star"] = top_rows["player_name"].isin(feat_names)
    top_rows["age_as_of_2026_12_26"] = top_rows["age_at_season_peak"]
    top_rows["goals_90"] = np.where(top_rows["minutes"] > 0, top_rows["goals"] * 90.0 / top_rows["minutes"], 0.0)
    top_rows["assists_90"] = np.where(top_rows["minutes"] > 0, top_rows["assists"] * 90.0 / top_rows["minutes"], 0.0)
    top_rows["projected_goals_season"] = top_rows["goals"].astype(float)
    top_rows["window_label"] = f"Temp. {target_ssn}/{year_int} (cierre {year_int})"
    return top_rows


def render_view_stars_tracker_v7(
    v6_tables: dict[str, pd.DataFrame],
    theme: dict[str, str],
    lang: str = "es",
) -> None:
    """Render dedicated View 11: Active Stars Productivity Tracker with fair multi-calendar windows."""
    stars_raw = v6_tables.get("stars_2627", pd.DataFrame()).copy()

    render_hero_banner(
        title=tr("v11.hero_title", lang),
        subtitle=tr("v11.hero_sub", lang),
        badges=[
            _tx(f"{len(stars_raw)} Estrellas Activas 26/27", f"{len(stars_raw)} Active 26/27 Stars", lang),
            "CR7 · Messi · Mbappé · Haaland · Lamine Yamal",
            _tx("Ventana Justa: Europea (Ago→Dic) vs Año Calendario", "Fair Window: European (Aug→Dec) vs Calendar Year", lang),
        ],
        theme=theme,
    )

    if stars_raw.empty:
        st.info(tr("ui.no_records", lang))
        return

    win_eu_lbl = _tx("Temporada Europea (Ago → May · desde 2026-08-01)", "European Season (Aug → May · since 2026-08-01)", lang)
    win_cal_lbl = _tx("Año Calendario (Ene → Dic)", "Calendar Year (Jan → Dec)", lang)
    wc1, wc2 = st.columns([1.6, 0.9])
    with wc1:
        sel_win = st.radio(
            _tx("Ventana Comparativa (Equidad MLS / Arabia vs. Europa)", "Comparative Window (MLS / KSA vs. Europe Fairness)", lang),
            [win_eu_lbl, win_cal_lbl],
            horizontal=True,
            key="v11_window_mode",
        )
    with wc2:
        cal_year = st.selectbox(
            _tx("Año Calendario", "Calendar Year", lang),
            [2026, 2025, 2024, 2023, 2022, 2021, 2020],
            index=0,
            disabled=(sel_win == win_eu_lbl),
            key="v11_cal_year_sel",
        )

    if sel_win == win_eu_lbl:
        stars_df = stars_raw.copy()
        if "window_label" not in stars_df.columns:
            stars_df["window_label"] = "2026-08-01 → 2026-12-27"
        active_window_desc = _tx(
            "Todos los jugadores (incluidos MLS y Arabia Saudita) cuentan exclusivamente partidos de liga jugados desde 2026-08-01 hasta 2026-12-27 (exactamente los mismos meses).",
            "Every player (including MLS and Saudi Pro League) counts strictly domestic league matches played from 2026-08-01 to 2026-12-27 (identical months).",
            lang,
        )
    elif cal_year == 2026 and "cal2026_matches" in stars_raw.columns:
        stars_df = stars_raw.copy()
        stars_df["matches_played"] = stars_df["cal2026_matches"].astype(int)
        stars_df["minutes"] = stars_df["cal2026_minutes"].astype(int)
        stars_df["goals"] = stars_df["cal2026_goals"].astype(int)
        stars_df["assists"] = stars_df["cal2026_assists"].astype(int)
        stars_df["goal_contributions"] = stars_df["goals"] + stars_df["assists"]
        stars_df["goals_90"] = np.where(stars_df["minutes"] > 0, stars_df["goals"] * 90.0 / stars_df["minutes"], 0.0)
        stars_df["assists_90"] = np.where(stars_df["minutes"] > 0, stars_df["assists"] * 90.0 / stars_df["minutes"], 0.0)
        stars_df["xg"] = stars_df["cal2026_xg"]
        stars_df["projected_goals_season"] = stars_df["goals"].astype(float)
        stars_df["window_label"] = stars_df.get("cal2026_window_label", "2026-01-01 → 2026-12-27")
        active_window_desc = _tx(
            "Año Calendario 2026 completo (2026-01-01 → 2026-12-27): suma la segunda mitad 2025/26 y la primera mitad 2026/27 en Europa junto a la temporada 2026 de MLS.",
            "Full Calendar Year 2026 (2026-01-01 → 2026-12-27): aggregates 2nd half 2025/26 + 1st half 2026/27 in Europe alongside the 2026 MLS season.",
            lang,
        )
    else:
        stars_df = _load_calendar_year_stars(int(cal_year))
        if stars_df.empty:
            st.info(tr("ui.no_records", lang))
            return
        active_window_desc = _tx(
            f"Referencia histórica {cal_year} (Lakehouse Universal: temporada {cal_year - 1}/{cal_year}, Top-30 productivos + referentes activos).",
            f"Historical {cal_year} reference (Universal Lakehouse: {cal_year - 1}/{cal_year} season, Top-30 productive + active icons).",
            lang,
        )

    st.caption(f"🗓️ {active_window_desc}")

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
        render_kpi_card(_tx("Líder G+A Ventana", "Window G+A Leader", lang), str(leader_all["player_name"]), f"{int(leader_all['goals'])}G + {int(leader_all['assists'])}A ({leader_all['club']})", "model", theme=theme)
    with k4:
        proj_lbl_k = _tx("Mayor Proyección Goles", "Top Goal Projection", lang) if sel_win == win_eu_lbl else _tx("Máximo Goleador Ventana", "Top Window Scorer", lang)
        render_kpi_card(proj_lbl_k, f"{float(proj_leader['projected_goals_season']):.1f}", f"{proj_leader['player_name']} ({format_league_label(proj_leader['league_code'], lang)})", "away", theme=theme)

    raw_lgs = sorted(stars_df["league_code"].dropna().astype(str).unique().tolist())
    all_lg_lbl = _tx("Todas las Ligas", "All Leagues", lang)
    lgs = [all_lg_lbl] + raw_lgs
    sel_lg = st.selectbox(
        _tx("Filtrar por Competición", "Filter by Competition", lang),
        lgs,
        format_func=lambda c: format_league_label(c, lang) if c in raw_lgs else str(c),
        key="v7_stars_league_sel",
    )
    sub = stars_df if sel_lg == all_lg_lbl else stars_df[stars_df["league_code"] == sel_lg].copy()

    # Table with explicit date window, human league names, and mandatory legend
    stbl = pd.DataFrame(
        {
            _tx("Jugador", "Player", lang): sub["player_name"].astype(str),
            "Club": sub["club"].astype(str),
            _tx("Liga", "League", lang): [format_league_label(c, lang) for c in sub["league_code"]],
            _tx("Ventana Contada", "Counted Window", lang): sub["window_label"].astype(str),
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
            (_tx("Ventana Contada", "Counted Window", lang), _tx("Rango exacto de fechas de partidos domésticos contabilizados (garantiza igualdad de meses entre MLS, Arabia y Europa).", "Exact date window of domestic league matches counted (ensures equal months across MLS, Saudi, and Europe).", lang)),
            (_tx("PJ", "MP", lang), _tx("Partidos domésticos oficiales jugados en la ventana elegida (Europa 26/27 máx. 18 PJ al 27/12/2026).", "Official domestic matches in selected window (EU 26/27 max 18 MP as of 2026-12-27).", lang)),
            ("npG/90", _tx("Goles sin penalti anotados cada 90 minutos.", "Non-penalty goals scored per 90 minutes.", lang)),
            ("xG", _tx("Goles esperados acumulados según calidad de tiros.", "Cumulative expected goals from shot quality.", lang)),
            (_tx("Proy. Goles", "Proj. Goals", lang), _tx("Proyección de goles al cierre de la campaña (o total observado en ventanas cerradas).", "Projected end-of-season goals (or observed total on closed windows).", lang)),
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
