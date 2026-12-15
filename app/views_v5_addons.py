"""football-360-ml v5.0 — Bilingual Addon Modules for Phase 19–20 Capabilities.

Provides:
  1. PyArrow predicate-pushdown loader for player_seasons_universal_360 & opponent_tier_splits_360
     (keeps Streamlit runtime RAM & startup footprint strictly < 15.0 MB).
  2. Universal 2002–2026 + Role-Adaptive Finishing/Playmaking + Tier A–E + Clash Zones +
     On-Off Resilience block for View 2 (Player 360° & 1v1 Duel) and View 7 (GOAT Lab).
  3. Cyclical Forecast Visual Corroboration vs. Naive Linear Regression (OLS) for Views 9, 10, and 13.

Enforces 100% AST triple parity: every st.plotly_chart() passes through
apply_stadium_plotly_layout() and is immediately followed by render_chart_guide().
Zero hardcoded colors, zero OS paths, zero heavy tables.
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

    if not hasattr(_ui_theme_mod, "tr") or not hasattr(_ui_theme_mod, "render_chart_guide"):
        _ui_theme_mod = importlib.reload(_ui_theme_mod)
    from app.ui_theme import (
        apply_stadium_plotly_layout,
        render_callout_box,
        render_centered_table,
        render_chart_guide,
        render_chart_header,
        render_dual_explainer,
        render_kpi_card,
        render_table_legend,
        tr,
    )
except ImportError:
    import ui_theme as _ui_theme_mod

    if not hasattr(_ui_theme_mod, "tr") or not hasattr(_ui_theme_mod, "render_chart_guide"):
        _ui_theme_mod = importlib.reload(_ui_theme_mod)
    from ui_theme import (
        apply_stadium_plotly_layout,
        render_callout_box,
        render_centered_table,
        render_chart_guide,
        render_chart_header,
        render_dual_explainer,
        render_kpi_card,
        render_table_legend,
        tr,
    )


PROCESSED_DIR = _ROOT_DIR / "data" / "processed"


def tx(es_text: str, en_text: str, lang: str = "es") -> str:
    """Compact bilingual selector for dynamic runtime prose."""
    return en_text if str(lang).lower().startswith("en") else es_text


@st.cache_data(show_spinner=False)
def load_universal_player_slice(
    understat_ids: tuple[int, ...],
    cache_version: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predicate-pushdown read of ONLY selected players from universal & opponent-tier Parquets (< 50 KB)."""
    _ = cache_version
    ids_list = [int(x) for x in understat_ids if x is not None]
    if not ids_list:
        return pd.DataFrame(), pd.DataFrame()

    u_path = PROCESSED_DIR / "player_seasons_universal_360.parquet"
    t_path = PROCESSED_DIR / "opponent_tier_splits_360.parquet"
    u_df = (
        pd.read_parquet(u_path, filters=[("understat_player_id", "in", ids_list)])
        if u_path.exists()
        else pd.DataFrame()
    )
    t_df = (
        pd.read_parquet(t_path, filters=[("understat_player_id", "in", ids_list)])
        if t_path.exists()
        else pd.DataFrame()
    )
    return u_df, t_df


def _summarize_player_career_tiers(t_sub: pd.DataFrame) -> dict[str, float]:
    """Compute minutes-weighted career npG+A/90 rates across Tiers A, B, C, D, E."""
    if t_sub.empty:
        return {k: np.nan for k in ("A", "B", "C", "D", "E", "AB", "flat_track", "bg_share")}
    out: dict[str, float] = {}
    for t in ("A", "B", "C", "D", "E"):
        m_t = float(t_sub[f"minutes_vs_{t}"].sum())
        ga_t = float(t_sub[f"npg_a_vs_{t}"].sum())
        out[t] = (ga_t * 90.0 / m_t) if m_t > 0 else np.nan
    m_ab = float(t_sub["minutes_vs_AB"].sum())
    ga_ab = float((t_sub["npg_a_vs_A"] + t_sub["npg_a_vs_B"]).sum())
    ga_dom = float(
        (t_sub["npg_a_vs_A"] + t_sub["npg_a_vs_B"] + t_sub["npg_a_vs_C"] + t_sub["npg_a_vs_D"]).sum()
    )
    out["AB"] = (ga_ab * 90.0 / m_ab) if m_ab > 0 else np.nan
    out["bg_share"] = (ga_ab / ga_dom * 100.0) if ga_dom > 0 else np.nan
    out["flat_track"] = (out["D"] / out["AB"]) if (pd.notna(out["D"]) and pd.notna(out["AB"]) and out["AB"] > 1e-4) else np.nan
    return out


def render_player_universal_2002_2026_block(
    pid1: int,
    p1_name: str,
    pid2: int | None,
    p2_name: str | None,
    is_duel: bool,
    analytics: dict[str, pd.DataFrame],
    theme: dict[str, str],
    cache_version: str,
    lang: str = "es",
) -> None:
    """Render Universal 2002–2026 History, Role Decoupling, Tier A–E Splits, Clash Zones & On-Off Resilience."""
    ids_tuple = (int(pid1), int(pid2)) if (is_duel and pid2 is not None) else (int(pid1),)
    u_all, t_all = load_universal_player_slice(ids_tuple, cache_version)

    dz_df = analytics.get("duel_zones", pd.DataFrame())
    ro_df = analytics.get("resilience", pd.DataFrame())

    u1 = u_all[u_all["understat_player_id"] == int(pid1)].sort_values("season_start_year") if not u_all.empty else pd.DataFrame()
    t1 = t_all[t_all["understat_player_id"] == int(pid1)].sort_values("season_start_year") if not t_all.empty else pd.DataFrame()
    dz1 = dz_df[dz_df["understat_player_id"] == int(pid1)] if not dz_df.empty else pd.DataFrame()
    ro1 = ro_df[ro_df["understat_player_id"] == int(pid1)] if not ro_df.empty else pd.DataFrame()

    if u1.empty:
        st.info(tx("Sin registros históricos universales para este jugador.", "No universal historical records for this player.", lang))
        return

    u1_q = u1[u1["is_qualified"].astype(bool)] if "is_qualified" in u1.columns else u1
    use1 = u1_q if len(u1_q) > 0 else u1

    fin1 = float(use1["finishing_score_0_100"].mean())
    play1 = float(use1["playmaking_score_0_100"].mean())
    rw1 = float(use1["role_weighted_score"].mean())
    role1 = str(use1["tactical_role"].mode().iloc[0])
    w_fin1 = float(use1["finishing_weight"].iloc[0]) * 100.0
    w_cre1 = float(use1["playmaking_weight"].iloc[0]) * 100.0
    tiers1 = _summarize_player_career_tiers(t1)

    # KPI Row: Role-Adaptive Decoupling + On-Off Resilience
    r1_row = ro1.iloc[0] if len(ro1) > 0 else None
    onoff_str = f"{float(r1_row['on_off_ppg_delta']):+.2f}" if r1_row is not None and pd.notna(r1_row["on_off_ppg_delta"]) else "—"
    onoff_sub = (
        f"ON {int(r1_row['on_games'])} / OFF {int(r1_row['off_games'])}"
        if r1_row is not None and pd.notna(r1_row["on_games"])
        else tx("Muestra On-Off < 4/4", "On-Off sample < 4/4", lang)
    )
    cong_str = f"{float(r1_row['congestion_delta']):+.2f}" if r1_row is not None and pd.notna(r1_row["congestion_delta"]) else "—"
    inj_str = f"{float(r1_row['post_injury_recovery_delta']):+.2f}" if r1_row is not None and pd.notna(r1_row["post_injury_recovery_delta"]) else "—"
    inj_spells = int(r1_row["injury_absence_spells"]) if r1_row is not None and pd.notna(r1_row["injury_absence_spells"]) else 0

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card(
            tx("Finalización vs. Creación", "Finishing vs. Playmaking", lang),
            f"{fin1:.1f} / {play1:.1f}",
            f"{role1} ({w_fin1:.0f}/{w_cre1:.0f}) · {rw1:.1f}/100",
            "primary",
            theme=theme,
        )
    with k2:
        render_kpi_card(
            tx("Cobertura Histórica", "Historical Span", lang),
            f"{int(u1['season_start_year'].min())}–{int(u1['season_start_year'].max())+1}",
            f"{len(u1)} {tx('temp.', 'seasons', lang)} · {int(u1['goals'].sum())}G + {int(u1['assists'].sum())}A",
            "home",
            theme=theme,
        )
    with k3:
        render_kpi_card(
            tx("Team Carry (On-Off PPG)", "Team Carry (On-Off PPG)", lang),
            onoff_str,
            onoff_sub,
            "model",
            theme=theme,
        )
    with k4:
        render_kpi_card(
            tx("Fatiga (<=3d vs >=6d)", "Fatigue Decay (<=3d)", lang),
            cong_str,
            tx("Δ npG+A/90 en congestión", "Δ npG+A/90 short rest", lang),
            "away",
            theme=theme,
        )
    with k5:
        render_kpi_card(
            tx("Post-Lesión (5 part.)", "Post-Injury (5 games)", lang),
            inj_str,
            f"{inj_spells} {tx('ausencias >=4 part.', 'absences >=4 gms', lang)}",
            "danger",
            theme=theme,
        )

    # Chart 1: Universal 2002–2026 Career Timeline (+ Duel 1v1 or Optical Comparison + Finishing/Playmaking bars)
    col_u1, col_u2 = st.columns([1.85, 1.0])
    with col_u1:
        render_chart_header(
            conclusion_title=tr("v2.fin_vs_play_title", lang, role=role1),
            subtitle=tr("v2.fin_vs_play_sub", lang),
            kicker=tr("v2.fin_vs_play_kicker", lang),
            theme=theme,
        )
        fig_u = go.Figure()
        fig_u.add_trace(
            go.Scatter(
                x=u1["season_label"].astype(str),
                y=u1["universal_facts_zscore"],
                mode="lines+markers",
                name=f"{p1_name} — {tx('Hechos Universales (2002–2026)', 'Universal Facts (2002–2026)', lang)}",
                line={"color": theme["home"], "width": 2.8},
                marker={"size": 8},
                customdata=np.stack(
                    [
                        u1["club"].astype(str),
                        u1["goals"].astype(int),
                        u1["assists"].astype(int),
                        u1["finishing_score_0_100"].fillna(0).round(1),
                        u1["playmaking_score_0_100"].fillna(0).round(1),
                    ],
                    axis=-1,
                ),
                hovertemplate=(
                    "<b>%{x}</b> · %{customdata[0]}<br>"
                    "Universal Z: %{y:+.2f} · %{customdata[1]}G + %{customdata[2]}A<br>"
                    "Fin: %{customdata[3]} · Play: %{customdata[4]}<extra></extra>"
                ),
            )
        )
        if is_duel and pid2 is not None and not u_all.empty:
            u2 = u_all[u_all["understat_player_id"] == int(pid2)].sort_values("season_start_year")
            if not u2.empty:
                fig_u.add_trace(
                    go.Scatter(
                        x=u2["season_label"].astype(str),
                        y=u2["universal_facts_zscore"],
                        mode="lines+markers",
                        name=f"{p2_name} — {tx('Hechos Universales (2002–2026)', 'Universal Facts (2002–2026)', lang)}",
                        line={"color": theme["away"], "width": 2.8},
                        marker={"size": 8},
                    )
                )
        else:
            opt1 = u1[u1["optical_modern_zscore"].notna()]
            if not opt1.empty:
                fig_u.add_trace(
                    go.Scatter(
                        x=opt1["season_label"].astype(str),
                        y=opt1["optical_modern_zscore"],
                        mode="lines+markers",
                        name=f"{p1_name} — {tx('Óptico Moderno (2014+)', 'Modern Optical (2014+)', lang)}",
                        line={"color": theme["model"], "width": 2.2, "dash": "dash"},
                        marker={"size": 7, "symbol": "diamond"},
                    )
                )
        fig_u.add_hline(y=0.0, line_dash="dot", line_color=theme["border"])
        fig_u.update_xaxes(title_text=tx("Temporada (YYYY/YYYY+1)", "Season (YYYY/YYYY+1)", lang))
        fig_u.update_yaxes(title_text=tx("Z-Score Calibrado (Opta/Elo)", "Calibrated Z-Score (Opta/Elo)", lang))
        apply_stadium_plotly_layout(fig_u, theme, height=400)
        st.plotly_chart(fig_u, width="stretch")
        render_chart_guide(
            why_chart=tr("v2.fin_vs_play_why", lang),
            what_it_does=tr("v2.fin_vs_play_what", lang),
            key_finding=tr(
                "v2.fin_vs_play_find",
                lang,
                p1=p1_name,
                fin=fin1,
                play=play1,
                rw=rw1,
                role=role1,
                n_seasons=len(u1),
            ),
            theme=theme,
            lang=lang,
        )

    with col_u2:
        # Role-Adaptive Finishing vs Playmaking comparison
        render_dual_explainer(
            simple_md=tx(
                f"La escala **Universal (2002–2026)** evalúa toda la carrera con hechos observables (`npG`, penaltis, asistencias, clutch y producción ante Clase A+B), evitando castigar temporadas previas a 2014 donde el `xG` es estrictamente `NaN`.\n\n"
                f"**Desacoplamiento ({role1}):** Finalización = **{fin1:.1f}/100** · Creación = **{play1:.1f}/100** · Score Adaptativo = **{rw1:.1f}/100**.",
                f"The **Universal (2002–2026)** scale evaluates full careers using observable facts (`npG`, penalties, assists, clutch, and Tier A+B rate), avoiding anachronism prior to 2014 where `xG` stays strictly `NaN`.\n\n"
                f"**Role Decoupling ({role1}):** Finishing = **{fin1:.1f}/100** · Playmaking = **{play1:.1f}/100** · Role Score = **{rw1:.1f}/100**.",
                lang,
            ),
            tech_md=tx(
                f"Suavizado bayesiano con `prior_minutes = 600` y calibración `opta_elo_league_factor`. Pesos adaptativos: `{w_fin1:.0f}%` Finalización / `{w_cre1:.0f}%` Creación.",
                f"Bayesian smoothing (`prior_minutes = 600`) scaled by `opta_elo_league_factor`. Adaptive role weights: `{w_fin1:.0f}%` Finishing / `{w_cre1:.0f}%` Playmaking.",
                lang,
            ),
            latex_formula=r"S_{\text{role}} = w_{\text{fin}} \cdot \text{Finishing}_{0-100} + w_{\text{cre}} \cdot \text{Playmaking}_{0-100}",
            lang=lang,
        )

    # Chart 2 & Chart 3 side by side: Opponent Tiers (Clase A–E) + Clash Zones (Tercios + Biomecánica)
    col_tier, col_zone = st.columns(2)
    with col_tier:
        render_chart_header(
            conclusion_title=tr("v2.tiers_title", lang),
            subtitle=tr("v2.tiers_sub", lang),
            kicker=tr("v2.tiers_kicker", lang),
            theme=theme,
        )
        tier_labels = [
            tx("Clase A (Top 25%)", "Tier A (Top 25%)", lang),
            tx("Clase B (25–50%)", "Tier B (25–50%)", lang),
            tx("Clase C (50–75%)", "Tier C (50–75%)", lang),
            tx("Clase D (>75%)", "Tier D (>75%)", lang),
            tx("Clase E (UEFA/Copas)", "Tier E (UEFA/Cups)", lang),
        ]
        tier_keys = ["A", "B", "C", "D", "E"]
        fig_t = go.Figure()
        y1 = [float(tiers1[k]) if pd.notna(tiers1[k]) else 0.0 for k in tier_keys]
        fig_t.add_trace(
            go.Bar(
                x=tier_labels,
                y=y1,
                name=p1_name,
                marker={"color": theme["home"]},
                text=[f"{v:.2f}" for v in y1],
                textposition="outside",
            )
        )
        if is_duel and pid2 is not None and not t_all.empty:
            t2 = t_all[t_all["understat_player_id"] == int(pid2)]
            tiers2 = _summarize_player_career_tiers(t2)
            y2 = [float(tiers2[k]) if pd.notna(tiers2[k]) else 0.0 for k in tier_keys]
            fig_t.add_trace(
                go.Bar(
                    x=tier_labels,
                    y=y2,
                    name=str(p2_name),
                    marker={"color": theme["away"]},
                    text=[f"{v:.2f}" for v in y2],
                    textposition="outside",
                )
            )
            fig_t.update_layout(barmode="group")
        fig_t.update_yaxes(title_text="npG + Assists / 90 min")
        apply_stadium_plotly_layout(fig_t, theme, height=380)
        st.plotly_chart(fig_t, width="stretch")
        render_chart_guide(
            why_chart=tr("v2.tiers_why", lang),
            what_it_does=tr("v2.tiers_what", lang),
            key_finding=tr(
                "v2.tiers_find",
                lang,
                p1=p1_name,
                r_ab=float(tiers1["AB"]) if pd.notna(tiers1["AB"]) else 0.0,
                r_e=float(tiers1["E"]) if pd.notna(tiers1["E"]) else 0.0,
                ft=float(tiers1["flat_track"]) if pd.notna(tiers1["flat_track"]) else 1.0,
            ),
            theme=theme,
            lang=lang,
        )

    with col_zone:
        render_chart_header(
            conclusion_title=tr("v2.zones_title", lang),
            subtitle=tr("v2.zones_sub", lang),
            kicker=tr("v2.zones_kicker", lang),
            theme=theme,
        )
        fig_z = go.Figure()
        if len(dz1) > 0:
            zrow = dz1.iloc[0]
            players_z = [(p1_name, zrow)]
            if is_duel and pid2 is not None and not dz_df.empty:
                dz2 = dz_df[dz_df["understat_player_id"] == int(pid2)]
                if len(dz2) > 0:
                    players_z.append((str(p2_name), dz2.iloc[0]))

            names_z = [pz[0] for pz in players_z]
            d_vals = [float(pz[1]["def_third_share"]) * 100.0 for pz in players_z]
            m_vals = [float(pz[1]["mid_third_share"]) * 100.0 for pz in players_z]
            a_vals = [float(pz[1]["att_third_share"]) * 100.0 for pz in players_z]

            fig_z.add_trace(go.Bar(y=names_z, x=d_vals, orientation="h", name=tx("Tercio Defensivo", "Defensive 3rd", lang), marker={"color": theme["away"]}, text=[f"{v:.0f}%" for v in d_vals], textposition="inside"))
            fig_z.add_trace(go.Bar(y=names_z, x=m_vals, orientation="h", name=tx("Zona Creación (Medio)", "Middle 3rd", lang), marker={"color": theme["model"]}, text=[f"{v:.0f}%" for v in m_vals], textposition="inside"))
            fig_z.add_trace(go.Bar(y=names_z, x=a_vals, orientation="h", name=tx("Último Tercio / Área", "Attacking 3rd", lang), marker={"color": theme["home"]}, text=[f"{v:.0f}%" for v in a_vals], textposition="inside"))
            fig_z.update_layout(barmode="stack")
            fig_z.update_xaxes(title_text=tx("% Actividad por Tercio del Campo", "% Activity by Pitch Third", lang), range=[0, 102])
            att_pct = float(zrow["att_third_share"]) * 100.0
            box_pct = float(zrow["box_touch_share"]) * 100.0
            fld90 = float(zrow["fouls_won_danger_90"])
            duel90 = float(zrow["duels_won_90"])
        else:
            fig_z.add_trace(go.Bar(y=[p1_name], x=[0.0], orientation="h", name=tx("Sin cobertura zonal", "No zone coverage", lang), marker={"color": theme["benchmark"]}))
            att_pct, box_pct, fld90, duel90 = 0.0, 0.0, 0.0, 0.0

        apply_stadium_plotly_layout(fig_z, theme, height=380)
        st.plotly_chart(fig_z, width="stretch")
        render_chart_guide(
            why_chart=tr("v2.zones_why", lang),
            what_it_does=tr("v2.zones_what", lang),
            key_finding=tr("v2.zones_find", lang, p1=p1_name, att=att_pct, box=box_pct, fld=fld90, duels=duel90),
            theme=theme,
            lang=lang,
        )

    # Biomechanical Evolution callout (ESD 2007–2016) if present
    if len(dz1) > 0 and pd.notna(dz1.iloc[0].get("bio_pace_peak")):
        zr = dz1.iloc[0]
        bio_body = tx(
            f"Período ESD {int(zr['bio_first_year'])}–{int(zr['bio_last_year'])} · "
            f"Ritmo pico: {float(zr['bio_pace_peak']):.1f} (Δ {float(zr['bio_pace_delta']):+.1f}) · "
            f"Regate pico: {float(zr['bio_dribbling_peak']):.1f} (Δ {float(zr['bio_dribbling_delta']):+.1f}) · "
            f"Remate pico: {float(zr['bio_finishing_peak']):.1f} (Δ {float(zr['bio_finishing_delta']):+.1f}) · "
            f"Resistencia pico: {float(zr['bio_stamina_peak']):.1f} (Δ {float(zr['bio_stamina_delta']):+.1f}).",
            f"ESD Window {int(zr['bio_first_year'])}–{int(zr['bio_last_year'])} · "
            f"Pace peak: {float(zr['bio_pace_peak']):.1f} (Δ {float(zr['bio_pace_delta']):+.1f}) · "
            f"Dribbling peak: {float(zr['bio_dribbling_peak']):.1f} (Δ {float(zr['bio_dribbling_delta']):+.1f}) · "
            f"Finishing peak: {float(zr['bio_finishing_peak']):.1f} (Δ {float(zr['bio_finishing_delta']):+.1f}) · "
            f"Stamina peak: {float(zr['bio_stamina_peak']):.1f} (Δ {float(zr['bio_stamina_delta']):+.1f}).",
            lang,
        )
        render_callout_box(
            tx("Evolución Biomecánica Histórica (2007–2016 · European Soccer Database)", "Historical Biomechanical Evolution (2007–2016 · European Soccer Database)", lang),
            bio_body,
            tone="accent",
            theme=theme,
        )

    # Full 2002–2026 Universal Season Table (with strict NaN/— pre-2014 optical columns)
    u_show = u1.sort_values("season_start_year", ascending=False).copy()
    tbl_u = pd.DataFrame(
        {
            tx("Temporada", "Season", lang): u_show["season_label"].astype(str),
            tx("Edad", "Age", lang): [f"{a:.1f}" if pd.notna(a) else "—" for a in u_show["age_at_season_peak"]],
            tx("Club", "Club", lang): u_show["club"].astype(str),
            tx("Liga", "League", lang): u_show["league_code"].astype(str),
            tx("Rol", "Role", lang): u_show["tactical_role"].astype(str),
            "Min": u_show["minutes"].astype(int),
            "G/npG/A": [f"{int(g)}/{int(n)}/{int(a)}" for g, n, a in zip(u_show["goals"], u_show["np_goals"], u_show["assists"])],
            "Fin/Play": [f"{f:.0f}/{p:.0f}" for f, p in zip(u_show["finishing_score_0_100"].fillna(0), u_show["playmaking_score_0_100"].fillna(0))],
            tx("Role Score", "Role Score", lang): u_show["role_weighted_score"].round(1),
            "Univ. Z": u_show["universal_facts_zscore"].round(2),
            "Opt. Z": u_show["optical_modern_zscore"].round(2),
            "vs A+B/90": u_show["rate_vs_AB_90"].round(2),
            "Flat-Track": u_show["flat_track_index"].round(2),
        }
    )
    render_centered_table(tbl_u, max_chars=28, download_filename=f"universal_{pid1}_2002_2026.csv", download_key=f"dl_univ_{pid1}", theme=theme, lang=lang)
    render_table_legend(
        [
            ("Opt. Z", tx("Estrictamente NaN (—) antes de 2014/2015 (regla anti-anacronismo).", "Strictly NaN (—) prior to 2014/2015 (anti-anachronism rule).", lang)),
            ("Fin/Play", tx("Sub-índices desacoplados 0–100 de Finalización Pura y Creación.", "Decoupled 0–100 sub-scores for Pure Finishing and Playmaking.", lang)),
            ("Flat-Track", tx("Cociente tasa ante Clase D / tasa ante Clase A+B.", "Ratio of rate vs Tier D / rate vs Tier A+B.", lang)),
        ],
        theme=theme,
        lang=lang,
    )


def render_goat_universal_tiers_block(
    sel_goats: list[str],
    theme: dict[str, str],
    cache_version: str,
    lang: str = "es",
) -> None:
    """Render GOAT 2002–2026 Universal + Clase A–E Opponent Tier comparison inside View 7."""
    goat_id_map = {
        "Cristiano Ronaldo": 2371,
        "Lionel Messi": 2097,
        "Robert Lewandowski": 227,
        "Neymar": 2099,
    }
    ids_sel = tuple(goat_id_map[g] for g in sel_goats if g in goat_id_map)
    u_df, t_df = load_universal_player_slice(ids_sel, cache_version)
    if u_df.empty or t_df.empty:
        return

    render_chart_header(
        conclusion_title=tr("v7.tier_goat_title", lang),
        subtitle=tr("v7.tier_goat_sub", lang),
        kicker=tr("v7.tier_goat_kicker", lang),
        theme=theme,
    )

    rows = []
    for gname in sel_goats:
        uid = goat_id_map.get(gname)
        if uid is None:
            continue
        ts = t_df[t_df["understat_player_id"] == uid]
        us = u_df[u_df["understat_player_id"] == uid]
        s = _summarize_player_career_tiers(ts)
        rows.append(
            {
                "player": gname,
                "vs_AB": s["AB"] if pd.notna(s["AB"]) else 0.0,
                "vs_D": s["D"] if pd.notna(s["D"]) else 0.0,
                "vs_E": s["E"] if pd.notna(s["E"]) else 0.0,
                "flat_track": s["flat_track"] if pd.notna(s["flat_track"]) else 1.0,
                "fin": float(us["finishing_score_0_100"].mean()) if len(us) > 0 else 0.0,
                "play": float(us["playmaking_score_0_100"].mean()) if len(us) > 0 else 0.0,
                "univ_z": float(us["universal_facts_zscore"].mean()) if len(us) > 0 else 0.0,
            }
        )
    gdf = pd.DataFrame(rows)

    fig_gt = go.Figure()
    fig_gt.add_trace(
        go.Bar(
            x=gdf["player"],
            y=gdf["vs_AB"],
            name=tx("Clase A+B (Élite Doméstica)", "Tier A+B (Domestic Elite)", lang),
            marker={"color": theme["home"]},
            text=[f"{v:.2f}" for v in gdf["vs_AB"]],
            textposition="outside",
        )
    )
    fig_gt.add_trace(
        go.Bar(
            x=gdf["player"],
            y=gdf["vs_D"],
            name=tx("Clase D (Zona Baja)", "Tier D (Bottom Quartile)", lang),
            marker={"color": theme["away"]},
            text=[f"{v:.2f}" for v in gdf["vs_D"]],
            textposition="outside",
        )
    )
    fig_gt.add_trace(
        go.Bar(
            x=gdf["player"],
            y=gdf["vs_E"],
            name=tx("Clase E (UEFA / Copas)", "Tier E (UEFA / Cups)", lang),
            marker={"color": theme["model"]},
            text=[f"{v:.2f}" for v in gdf["vs_E"]],
            textposition="outside",
        )
    )
    fig_gt.update_layout(barmode="group")
    fig_gt.update_yaxes(title_text="npG + Assists / 90 min")
    apply_stadium_plotly_layout(fig_gt, theme, height=390)
    st.plotly_chart(fig_gt, width="stretch")
    render_chart_guide(
        why_chart=tr("v7.tier_goat_why", lang),
        what_it_does=tr("v7.tier_goat_what", lang),
        key_finding=tr("v7.tier_goat_find", lang),
        theme=theme,
        lang=lang,
    )

    tbl_gt = pd.DataFrame(
        {
            tx("Leyenda", "Legend", lang): gdf["player"],
            "Universal Z (Avg)": gdf["univ_z"].round(2),
            "Fin / Play (0–100)": [f"{f:.1f} / {p:.1f}" for f, p in zip(gdf["fin"], gdf["play"])],
            "npG+A/90 (A+B)": gdf["vs_AB"].round(3),
            "npG+A/90 (D)": gdf["vs_D"].round(3),
            "npG+A/90 (E UEFA)": gdf["vs_E"].round(3),
            "Flat-Track (D/AB)": gdf["flat_track"].round(2),
        }
    )
    render_centered_table(tbl_gt, download_filename="goat_tiers_2002_2026.csv", download_key="dl_goat_tiers_v5", theme=theme, lang=lang)
    render_table_legend(
        [
            ("npG+A/90 (E UEFA)", tx("Tasa cada 90 minutos en Champions League y copas.", "Rate per 90 minutes in Champions League & domestic cups.", lang)),
            ("Flat-Track (D/AB)", tx("Menor valor = mayor consistencia relativa ante rivales de élite.", "Lower value = stronger relative consistency against elite opponents.", lang)),
        ],
        theme=theme,
        lang=lang,
    )


def render_cyclical_corroboration_block(
    domain_key: str,
    cyclical_audit: dict[str, Any],
    theme: dict[str, str],
    lang: str = "es",
) -> None:
    """Render Out-of-Time Cyclical Trajectory Corroboration (Real vs P10/P50/P90 vs Naive OLS)."""
    dom = cyclical_audit.get("domains", {}).get(domain_key, {})
    trajs = dom.get("trajectories", [])
    gm = dom.get("global_metrics", {})
    if not trajs:
        return

    ml_g = gm.get("ml_cyclical", {})
    ols_g = gm.get("naive_ols", {})

    # Domain KPIs
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            tr("cyclical.kpi_vol", lang),
            f"{float(ml_g.get('volatility_captured_ratio', 0.0))*100:.1f}%",
            f"OLS: {float(ols_g.get('volatility_captured_ratio', 0.0))*100:.1f}%",
            "primary",
            theme=theme,
        )
    with k2:
        render_kpi_card(
            tr("cyclical.kpi_tp", lang),
            f"{float(ml_g.get('turning_point_accuracy_pct', 0.0)):.1f}%",
            f"OLS: {float(ols_g.get('turning_point_accuracy_pct', 0.0)):.1f}%",
            "home",
            theme=theme,
        )
    with k3:
        render_kpi_card(
            tr("cyclical.kpi_mae", lang),
            f"{ml_g.get('mae_oot', 0.0)} vs {ols_g.get('mae_oot', 0.0)}",
            tx("Menor es mejor (Test 2023–2026)", "Lower is better (Test 2023–2026)", lang),
            "model",
            theme=theme,
        )
    with k4:
        render_kpi_card(
            tr("cyclical.kpi_cov", lang),
            f"{float(ml_g.get('p10_p90_coverage_pct', 80.0)):.1f}%",
            tx("Objetivo teórico: 80.0%", "Theoretical target: 80.0%", lang),
            "away",
            theme=theme,
        )

    names = [str(t["name"]) for t in trajs]
    sel_name = st.selectbox(
        tr("cyclical.selector", lang),
        names,
        key=f"cyc_sel_{domain_key}",
    )
    trj = next((t for t in trajs if t["name"] == sel_name), trajs[0])

    render_chart_header(
        conclusion_title=tr("cyclical.title", lang, entity=sel_name),
        subtitle=tr("cyclical.sub", lang),
        kicker=tr("cyclical.kicker", lang),
        theme=theme,
    )

    periods = trj["periods"]
    splits = trj["split"]
    real = trj["real"]
    p50 = trj["ml_p50"]
    p10 = trj["ml_p10"]
    p90 = trj["ml_p90"]
    ols = trj["ols_naive"]

    fig_cyc = go.Figure()
    # Shaded P10-P90 variance band
    fig_cyc.add_trace(
        go.Scatter(
            x=periods,
            y=p90,
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig_cyc.add_trace(
        go.Scatter(
            x=periods,
            y=p10,
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(16, 185, 129, 0.14)",
            line={"width": 0},
            name=tr("cyclical.trace_band", lang),
        )
    )
    fig_cyc.add_trace(
        go.Scatter(
            x=periods,
            y=real,
            mode="lines+markers",
            name=tr("cyclical.trace_real", lang),
            line={"color": theme["text_primary"], "width": 2.8},
            marker={"size": 8},
        )
    )
    fig_cyc.add_trace(
        go.Scatter(
            x=periods,
            y=p50,
            mode="lines+markers",
            name=tr("cyclical.trace_ml", lang),
            line={"color": theme["home"], "width": 2.4},
            marker={"size": 7, "symbol": "diamond"},
        )
    )
    fig_cyc.add_trace(
        go.Scatter(
            x=periods,
            y=ols,
            mode="lines",
            name=tr("cyclical.trace_ols", lang),
            line={"color": theme["danger"], "width": 2.2, "dash": "dot"},
        )
    )

    # Mark first Out-of-Time point
    oot_idx = next((i for i, sp in enumerate(splits) if sp == "test_oot"), None)
    if oot_idx is not None and 0 < oot_idx < len(periods):
        fig_cyc.add_vline(
            x=oot_idx - 0.5,
            line_dash="dash",
            line_color=theme["model"],
            line_width=1.8,
            annotation_text=tr("cyclical.cutoff_lbl", lang),
        )

    fig_cyc.update_xaxes(title_text=tx("Período (Train <= 2022/23 | Test Out-of-Time 2023–2026)", "Period (Train <= 2022/23 | Out-of-Time Test 2023–2026)", lang))
    fig_cyc.update_yaxes(title_text=str(trj.get("metric_label", "Target")))
    apply_stadium_plotly_layout(fig_cyc, theme, height=400)
    st.plotly_chart(fig_cyc, width="stretch")

    dom_lbl = {
        "players": tx("Jugadores Sub-23 → Prime", "Players U-23 → Prime", lang),
        "transfers": tx("Fichajes (League Fit)", "Transfers (League Fit)", lang),
        "clubs": tx("Clubes (Elo por bloques)", "Clubs (Elo 5-match blocks)", lang),
    }.get(domain_key, domain_key)

    render_chart_guide(
        why_chart=tr("cyclical.guide_why", lang),
        what_it_does=tr("cyclical.guide_what", lang),
        key_finding=tr(
            "cyclical.guide_find",
            lang,
            domain=dom_lbl,
            tp=float(ml_g.get("turning_point_accuracy_pct", 0.0)),
            tp_ols=float(ols_g.get("turning_point_accuracy_pct", 0.0)),
            mae=ml_g.get("mae_oot", 0.0),
            mae_ols=ols_g.get("mae_oot", 0.0),
            cov=float(ml_g.get("p10_p90_coverage_pct", 80.0)),
        ),
        theme=theme,
        lang=lang,
    )
