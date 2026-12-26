"""View 13 (v6.0.0) — Upcoming Matches Radar, 4x4 Tactical Matchup Matrix & 2026/27 Active Stars.

Strict UI Invariants:
- 100% Bilingual (ES / EN) via tr() + Dual Theme (Dark / Light) using theme[...] keys only.
- 3/3/3 AST Triple Parity: every st.plotly_chart(...) is paired with apply_stadium_plotly_layout(...)
  and render_chart_guide(...).
- Zero external API calls on render; reads strictly from lightweight local serving Parquets.
- Zero hardcoded colors, zero hardcoded OS paths, zero CommonMark-escaped HTML (uses render_html).
"""

from __future__ import annotations

import html
import json
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

try:
    from app.ui_theme import (
        apply_stadium_plotly_layout,
        render_callout_box,
        render_centered_table,
        render_chart_guide,
        render_chart_header,
        render_hero_banner,
        render_html,
        render_kpi_card,
        render_table_legend,
        tr,
    )
except ImportError:
    from ui_theme import (
        apply_stadium_plotly_layout,
        render_callout_box,
        render_centered_table,
        render_chart_guide,
        render_chart_header,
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
        return f"🟢 {tr('v15.lineup_confirmed', lang)}"
    if st_low == "predicted":
        return f"🟡 {tr('v15.lineup_predicted', lang)}"
    return f"⚪ {tr('v15.lineup_unavailable', lang)}"


def _reweight_for_short_tournament(
    preds_df: pd.DataFrame,
    matrix_df: pd.DataFrame,
    force_short: bool,
) -> pd.DataFrame:
    """In-memory fast re-weighting when user toggles Short Tournament Mode ON in the UI (zero disk/API)."""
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
        # Upgrade style weight from 0.65 -> 1.00 cleanly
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
            ("Over 2.5 Goles", "Over 2.5 Goals", p_o25, "O25")
            if p_o25 >= p_u25
            else ("Under 2.5 Goles", "Under 2.5 Goals", p_u25, "U25")
        )
        bt_es, bt_en, bt_p, bt_k = (
            ("BTTS Sí (Ambos Anotan)", "BTTS Yes", p_by, "BTTS_YES")
            if p_by >= p_bn
            else ("BTTS No", "BTTS No", p_bn, "BTTS_NO")
        )
        six = sorted(
            [
                {"market_key": "1", "label_es": "Local (1)", "label_en": "Home Win (1)", "prob": round(p1, 6)},
                {"market_key": "X", "label_es": "Empate (X)", "label_en": "Draw (X)", "prob": round(px, 6)},
                {"market_key": "2", "label_es": "Visita (2)", "label_en": "Away Win (2)", "prob": round(p2, 6)},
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


def render_view_live_radar_v6(
    v6_tables: dict[str, pd.DataFrame],
    summaries: dict[str, Any],
    theme: dict[str, str],
    lang: str = "es",
) -> None:
    """Render View 13: Upcoming Ranked Predictions, 4x4 Tactical Matchup Matrix & 2026/27 Stars Tracker."""
    render_hero_banner(
        title=tr("v15.hero_title", lang),
        subtitle=tr("v15.hero_sub", lang),
        badges=tr("v15.badges", lang),
        theme=theme,
    )

    preds_raw = v6_tables.get("upcoming_preds", pd.DataFrame())
    matrix_df = v6_tables.get("tactical_4x4", pd.DataFrame())
    stars_df = v6_tables.get("stars_2627", pd.DataFrame())
    recent_df = v6_tables.get("recent_2627", pd.DataFrame())
    tactical_summary = summaries.get("tactical_4x4", {})

    # Top executive KPI strip
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Próximos Partidos (7d)" if lang == "es" else "Upcoming Fixtures (7d)",
            f"{len(preds_raw)}",
            delta=f"{int(preds_raw['odds_consensus_H'].notna().sum()) if not preds_raw.empty else 0} "
            + ("con cuotas consenso" if lang == "es" else "with consensus odds"),
            theme=theme,
        )
    with c2:
        n_recent = len(recent_df)
        n_xg = int(recent_df["home_xg"].notna().sum()) if (not recent_df.empty and "home_xg" in recent_df.columns) else 0
        render_kpi_card(
            "Delta Reciente 26/27" if lang == "es" else "Recent 26/27 Delta",
            f"{n_recent}",
            delta=f"{n_xg}/{n_recent} " + ("con xG/xT/VAEP" if lang == "es" else "with xG/xT/VAEP"),
            theme=theme,
        )
    with c3:
        n_hist = int(tactical_summary.get("total_profiled_matches", 21439))
        render_kpi_card(
            "Matriz Táctica 4×4" if lang == "es" else "4×4 Tactical Matrix",
            "16 " + ("cruces" if lang == "es" else "clashes"),
            delta=f"{n_hist:,} " + ("partidos (2014–2025)" if lang == "es" else "matches (2014–2025)"),
            theme=theme,
        )
    with c4:
        render_kpi_card(
            "Estrellas 2026/27" if lang == "es" else "Active Stars 2026/27",
            f"{len(stars_df)}",
            delta="CR7 · Messi · Mbappé · Haaland · Yamal",
            theme=theme,
        )

    # =========================================================================
    # BLOQUE A — Próximos Partidos y Ranking de Mercados (#1 -> #6)
    # =========================================================================
    render_chart_header(
        conclusion_title=tr("v15.block_a_title", lang),
        subtitle=tr("v15.block_a_sub", lang),
        kicker=tr("v15.block_a_kicker", lang),
        theme=theme,
    )

    league_opts = [
        tr("v15.league_all", lang),
        tr("v15.league_top5", lang),
        "UCL",
        "KSA",
        "PER",
        "USA",
        "BRA",
    ]
    col_f1, col_f2 = st.columns([2, 1.5])
    with col_f1:
        sel_league = st.selectbox(tr("v15.league_filter_lbl", lang), league_opts, key="v6_league_filter")
    with col_f2:
        short_mode_on = st.toggle(
            tr("v15.short_mode_lbl", lang),
            value=False,
            help=tr("v15.short_mode_help", lang),
            key="v6_short_tournament_toggle",
        )

    preds_active = _reweight_for_short_tournament(preds_raw, matrix_df, force_short=short_mode_on)

    if not preds_active.empty:
        if sel_league == tr("v15.league_top5", lang):
            filtered = preds_active[preds_active["league_code"].isin(TOP5_CODES)].copy()
        elif sel_league != tr("v15.league_all", lang):
            filtered = preds_active[preds_active["league_code"] == sel_league].copy()
        else:
            filtered = preds_active.copy()
    else:
        filtered = pd.DataFrame()

    if filtered.empty:
        st.info(tr("v15.no_fixtures_league", lang))
        # Render neutral fallback chart to preserve strict 3/3/3 AST parity across all filter states
        fig_empty = go.Figure()
        fig_empty.add_trace(
            go.Bar(
                x=[0.0],
                y=[tr("v15.no_fixtures_league", lang)],
                orientation="h",
                marker_color=theme["benchmark"],
            )
        )
        apply_stadium_plotly_layout(fig_empty, theme, height=220, show_legend=False)
        st.plotly_chart(fig_empty, width="stretch")
        render_chart_guide(
            why_chart=tr("v15.rank_chart_why", lang),
            what_it_does=tr("v15.rank_chart_what", lang),
            key_finding=tr("v15.no_fixtures_league", lang),
            theme=theme,
        )
    else:
        # Centered fixtures summary table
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
                    "Fecha" if lang == "es" else "Date": str(r["match_date"]),
                    "Liga" if lang == "es" else "League": str(r["league_code"]),
                    "Partido" if lang == "es" else "Fixture": f"{r['home_team_name']} vs. {r['away_team_name']}",
                    "Jugada #1" if lang == "es" else "#1 Most Likely": _lbl_top(r["market_ranking_json"], 0),
                    "Jugada #2" if lang == "es" else "#2 Runner-up": _lbl_top(r["market_ranking_json"], 1),
                    "Edge vs Mercado" if lang == "es" else "Market Edge": edge_str,
                    "Alineación" if lang == "es" else "Lineup": _format_lineup_badge(r.get("home_lineup_status"), lang),
                }
            )
        render_centered_table(
            pd.DataFrame(tbl_rows),
            download_filename="live_upcoming_predictions_2627.csv",
            download_key="dl_v6_upcoming_preds",
            theme=theme,
        )
        render_table_legend(
            [
                ("Edge vs Mercado" if lang == "es" else "Market Edge", "Diferencia en pp entre probabilidad del modelo y consenso Avg/Bzzoiro sin vig (Pinnacle excluido post-23/07/2025)." if lang == "es" else "Model vs devigged Avg/Bzzoiro consensus probability edge in pp (Pinnacle excluded post-2025-07-23)."),
                ("Alineación" if lang == "es" else "Lineup", "Confirmada (~1h antes) o Predicha (hasta 48h antes vía PitchAPI)." if lang == "es" else "Confirmed (~1h pre-kickoff) or Predicted (up to 48h pre-kickoff via PitchAPI)."),
            ],
            theme=theme,
        )

        # Match selector + crest banner + Ranked Horizontal Bar Chart (#1 -> #6)
        match_labels = [
            f"{r['match_date']} · [{r['league_code']}] {r['home_team_name']} vs. {r['away_team_name']}"
            for r in filtered.to_dict(orient="records")
        ]
        sel_match_lbl = st.selectbox(tr("v15.match_selector_lbl", lang), match_labels, key="v6_match_rank_sel")
        sel_row = filtered.iloc[match_labels.index(sel_match_lbl)]

        crest_h = _crest_img_html(sel_row.get("bzzoiro_home_logo_url"), str(sel_row["home_team_name"]), theme)
        crest_a = _crest_img_html(sel_row.get("bzzoiro_away_logo_url"), str(sel_row["away_team_name"]), theme)
        st_h_disp = html.escape(_display_style(str(sel_row["style_home"]), lang))
        st_a_disp = html.escape(_display_style(str(sel_row["style_away"]), lang))
        h_name_esc = html.escape(str(sel_row["home_team_name"]))
        a_name_esc = html.escape(str(sel_row["away_team_name"]))
        stage_esc = html.escape(str(sel_row.get("stage") or "regular-season"))
        mode_tag = (
            "🏆 Modo Torneo Corto" if lang == "es" else "🏆 Short Tournament Mode"
        ) if bool(sel_row["is_short_tournament_mode"]) else (
            "📊 Modo Liga Regular" if lang == "es" else "📊 Regular League Mode"
        )

        render_html(
            f"""
            <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:1rem;padding:0.9rem 1.2rem;border-radius:12px;background:{theme['bg_card']};border:1px solid {theme['border']};margin:0.6rem 0 0.8rem 0;">
            <div style="display:flex;align-items:center;gap:0.65rem;">
            {crest_h}
            <div>
            <div style="font-weight:800;font-size:1.02rem;color:{theme['text_primary']};">{h_name_esc}</div>
            <div style="font-size:0.78rem;color:{theme['text_secondary']};">Elo {float(sel_row['elo_home']):.0f} · {st_h_disp} · λ={float(sel_row['lam_home']):.2f}</div>
            </div>
            </div>
            <div style="text-align:center;">
            <div style="font-size:0.75rem;font-weight:700;color:{theme['accent']};text-transform:uppercase;">{html.escape(str(sel_row['league_name']))} · {stage_esc}</div>
            <div style="font-size:0.8rem;color:{theme['text_secondary']};">{html.escape(str(sel_row['match_date']))} · {html.escape(mode_tag)}</div>
            </div>
            <div style="display:flex;align-items:center;gap:0.65rem;">
            <div style="text-align:right;">
            <div style="font-weight:800;font-size:1.02rem;color:{theme['text_primary']};">{a_name_esc}</div>
            <div style="font-size:0.78rem;color:{theme['text_secondary']};">Elo {float(sel_row['elo_away']):.0f} · {st_a_disp} · λ={float(sel_row['lam_away']):.2f}</div>
            </div>
            {crest_a}
            </div>
            </div>
            """
        )

        ranked_items = json.loads(str(sel_row["market_ranking_json"]))
        bar_labels = [
            f"#{it['rank']} · {it['label_en'] if lang == 'en' else it['label_es']}"
            for it in ranked_items
        ][::-1]
        bar_probs = [float(it["prob"]) * 100.0 for it in ranked_items][::-1]
        bar_colors = [
            theme["benchmark"],
            theme["benchmark"],
            theme["away"],
            theme["away"],
            theme["primary"],
            theme["accent"],
        ]

        render_chart_header(
            conclusion_title=tr(
                "v15.rank_chart_title",
                lang,
                home=sel_row["home_team_name"],
                away=sel_row["away_team_name"],
            ),
            subtitle=tr(
                "v15.rank_chart_sub",
                lang,
                style_h=_display_style(str(sel_row["style_home"]), lang),
                style_a=_display_style(str(sel_row["style_away"]), lang),
            ),
            kicker=tr("v15.rank_chart_kicker", lang),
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
        fig_rank.update_xaxes(title_text="Probabilidad Calibrada (%)" if lang == "es" else "Calibrated Probability (%)", range=[0, 108])
        fig_rank.update_yaxes(title_text="")
        apply_stadium_plotly_layout(fig_rank, theme, height=340, show_legend=False)
        st.plotly_chart(fig_rank, width="stretch")

        insight_txt = str(sel_row["tactical_insight_en"] if lang == "en" else sel_row["tactical_insight_es"])
        render_chart_guide(
            why_chart=tr("v15.rank_chart_why", lang),
            what_it_does=tr("v15.rank_chart_what", lang),
            key_finding=tr("v15.rank_chart_find", lang, insight=insight_txt),
            theme=theme,
        )

    # =========================================================================
    # BLOQUE B — Matriz Empírica de Choque de Estilos (4x4 Heatmap)
    # =========================================================================
    st.markdown("---")
    render_chart_header(
        conclusion_title=tr("v15.block_b_title", lang),
        subtitle=tr("v15.block_b_sub", lang),
        kicker=tr("v15.block_b_kicker", lang),
        theme=theme,
    )

    metric_choices = {
        tr("v15.metric_win_a", lang): ("win_rate_a", 100.0, "{val:.1f}%", "Viridis"),
        tr("v15.metric_goals", lang): ("avg_total_goals", 1.0, "{val:.2f}", "YlOrRd"),
        tr("v15.metric_draw", lang): ("draw_rate", 100.0, "{val:.1f}%", "Blues"),
    }
    sel_m_lbl = st.selectbox(tr("v15.matrix_metric_lbl", lang), list(metric_choices.keys()), key="v6_matrix_metric_sel")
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
            cell = matrix_df[(matrix_df["style_a"] == sa) & (matrix_df["style_b"] == sb)]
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
    fig_hm.update_xaxes(title_text="Estilo Visitante (B)" if lang == "es" else "Away Tactical Style (B)")
    fig_hm.update_yaxes(title_text="Estilo Local (A)" if lang == "es" else "Home Tactical Style (A)", autorange="reversed")
    apply_stadium_plotly_layout(fig_hm, theme, height=430, show_legend=False)
    st.plotly_chart(fig_hm, width="stretch")

    top_cases = tactical_summary.get("clearest_neutralization_cases", [])
    top_case_str = (
        top_cases[0]["tactical_insight_en" if lang == "en" else "tactical_insight_es"]
        if top_cases
        else "—"
    )
    render_chart_guide(
        why_chart=tr("v15.matrix_why", lang),
        what_it_does=tr("v15.matrix_what", lang),
        key_finding=tr("v15.matrix_find", lang, top_case=top_case_str),
        theme=theme,
    )

    if top_cases:
        render_callout_box(
            title="Casos Históricos de Neutralización Táctica" if lang == "es" else "Clearest Historical Tactical Neutralization Cases",
            body=" · ".join(c["tactical_insight_en" if lang == "en" else "tactical_insight_es"] for c in top_cases[:2]),
            theme=theme,
        )

    # =========================================================================
    # BLOQUE C — Seguimiento Activo de Estrellas 2026/27
    # =========================================================================
    st.markdown("---")
    render_chart_header(
        conclusion_title=tr("v15.block_c_title", lang),
        subtitle=tr("v15.block_c_sub", lang),
        kicker=tr("v15.block_c_kicker", lang),
        theme=theme,
    )

    if not stars_df.empty:
        stbl = pd.DataFrame(
            {
                "Jugador" if lang == "es" else "Player": stars_df["player_name"].astype(str),
                "Club": stars_df["club"].astype(str),
                "Liga" if lang == "es" else "League": stars_df["league_code"].astype(str),
                "Edad (26/12/26)" if lang == "es" else "Age (2026-12-26)": stars_df["age_as_of_2026_12_26"].round(1),
                "PJ" if lang == "es" else "MP": stars_df["matches_played"].astype(int),
                "Goles" if lang == "es" else "Goals": stars_df["goals"].astype(int),
                "Asist." if lang == "es" else "Assists": stars_df["assists"].astype(int),
                "npG/90": stars_df["npg_90"].round(2),
                "xG": stars_df["xg"].round(2),
                "Proy. Goles" if lang == "es" else "Proj. Goals": stars_df["projected_goals_season"].round(1),
            }
        )
        render_centered_table(
            stbl,
            download_filename="live_stars_tracker_2627.csv",
            download_key="dl_v6_stars_2627",
            theme=theme,
        )

        feat = stars_df[stars_df["is_featured_star"]]
        others = stars_df[~stars_df["is_featured_star"]]

        fig_stars = go.Figure()
        if not others.empty:
            fig_stars.add_trace(
                go.Scatter(
                    x=others["goals_90"],
                    y=others["assists_90"],
                    mode="markers",
                    name="Top-25 Activos" if lang == "es" else "Top-25 Active",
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
                    name="5 Estrellas Destacadas" if lang == "es" else "5 Featured Icons",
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
        fig_stars.update_xaxes(title_text="Goles por 90 min (2026/27)" if lang == "es" else "Goals per 90 min (2026/27)")
        fig_stars.update_yaxes(title_text="Asistencias por 90 min (2026/27)" if lang == "es" else "Assists per 90 min (2026/27)")
        apply_stadium_plotly_layout(fig_stars, theme, height=410)
        st.plotly_chart(fig_stars, width="stretch")

        avg_npg = float(feat["npg_90"].dropna().mean()) if not feat.empty else 0.0
        avg_proj = float(feat["projected_goals_season"].dropna().mean()) if not feat.empty else 0.0
        leader_row = stars_df.sort_values("goal_contributions", ascending=False).iloc[0]
        render_chart_guide(
            why_chart=tr("v15.stars_why", lang),
            what_it_does=tr("v15.stars_what", lang),
            key_finding=tr(
                "v15.stars_find",
                lang,
                avg_npg=avg_npg,
                avg_proj=avg_proj,
                leader=str(leader_row["player_name"]),
                leader_ga=int(leader_row["goal_contributions"]),
            ),
            theme=theme,
        )
    else:
        fig_s_empty = go.Figure()
        fig_s_empty.add_trace(go.Scatter(x=[0.0], y=[0.0], mode="markers", marker={"color": theme["benchmark"]}))
        apply_stadium_plotly_layout(fig_s_empty, theme, height=260, show_legend=False)
        st.plotly_chart(fig_s_empty, width="stretch")
        render_chart_guide(
            why_chart=tr("v15.stars_why", lang),
            what_it_does=tr("v15.stars_what", lang),
            key_finding=tr("ui.no_records", lang),
            theme=theme,
        )
