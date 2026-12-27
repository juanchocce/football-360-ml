"""football-360-ml v7.0 — On-Demand Analytics Modules (Separated Opponents/Tournaments, Clutch, Synergy, Club Fit & Cyclical Audit).

Provides:
  1. PyArrow predicate-pushdown loaders for universal history, separated opponents/tournaments/clutch,
     teammate synergy, and player-to-club fit (keeps eager Streamlit RAM strictly < 15 MB).
  2. View 2 Historical 2002–2026 block (Top 5 / 6–10 / 11–15 / 16–20, separated tournaments,
     availability %, consistency, Clutch >=75' G+A, and Top-5 teammate ecosystem & adaptability).
  3. View 5 Legends (GOAT) block with separated opponents/tournaments + modern comparables
     (Jude Bellingham 2023/24, Mbappé, Haaland, Gareth Bale exact finals).
  4. Out-of-Time Cyclical Trajectory Audit vs. Simple Linear Trend for Views 9, 12, and 13.

Enforces 100% AST triple parity: every st.plotly_chart() passes through
apply_stadium_plotly_layout() with config=PLOTLY_CONFIG and render_chart_guide().
"""

from __future__ import annotations

import importlib
import json
import re
import sys
import unicodedata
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
        apply_stadium_plotly_layout,
        format_league_label,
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

    if getattr(_ui_theme_mod, "MODULE_VERSION", None) != MODULE_VERSION:
        _ui_theme_mod = importlib.reload(_ui_theme_mod)
    from ui_theme import (
        PLOTLY_CONFIG,
        _safe_float,
        _safe_int,
        apply_stadium_plotly_layout,
        format_league_label,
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
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Predicate-pushdown read of ONLY selected players from universal, tiers, clutch & synergy Parquets."""
    _ = cache_version
    ids_list = [int(x) for x in understat_ids if x is not None]
    if not ids_list:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    us_str_ids = [f"US_{x}" for x in ids_list]

    u_path = PROCESSED_DIR / "player_seasons_universal_360.parquet"
    t_path = PROCESSED_DIR / "opponent_tier_splits_360.parquet"
    c_path = PROCESSED_DIR / "player_competitions_clutch_360.parquet"
    s_path = PROCESSED_DIR / "player_teammate_synergy_360.parquet"

    u_df = pd.read_parquet(u_path, filters=[("understat_player_id", "in", ids_list)]) if u_path.exists() else pd.DataFrame()
    t_df = pd.read_parquet(t_path, filters=[("understat_player_id", "in", ids_list)]) if t_path.exists() else pd.DataFrame()
    c_df = pd.read_parquet(c_path, filters=[("understat_player_id", "in", ids_list)]) if c_path.exists() else pd.DataFrame()
    s_df = pd.read_parquet(s_path, filters=[("player_id", "in", us_str_ids)]) if s_path.exists() else pd.DataFrame()
    return u_df, t_df, c_df, s_df


@st.cache_data(show_spinner=False)
def load_club_fit_player_catalog(cache_version: str) -> pd.DataFrame:
    """Read compact deduplicated player list from player_club_fit_matrix.parquet (< 25 KB)."""
    _ = cache_version
    fpath = PROCESSED_DIR / "player_club_fit_matrix.parquet"
    if not fpath.exists():
        return pd.DataFrame()
    df = pd.read_parquet(
        fpath,
        columns=["player_id", "player", "primary_position", "current_team_name", "origin_league"],
    )
    return df.drop_duplicates("player_id").sort_values("player").reset_index(drop=True)


def _norm_key(text: str) -> str:
    s = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode("ascii").lower()
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    return s


def _norm_club_key(text: str) -> str:
    tokens = _norm_key(text).split()
    drop = {"fc", "cf", "sc", "ac", "rcd", "afc", "ssc", "as", "sv", "vfb", "rb", "tsg", "cd", "ud", "sd", "ca", "club", "de", "futbol", "football", "calcio", "sk", "fk", "bc", "bv", "ss", "us", "ogc", "osc", "rc", "sm", "aj", "stade"}
    core = [t for t in tokens if t not in drop]
    return " ".join(core) if core else " ".join(tokens)


@st.cache_data(show_spinner=False)
def load_role_drift_player_lazy(player_id: int, cache_version: str) -> pd.DataFrame:
    """Strictly lazy PyArrow predicate-pushdown read of annual Role Drift (2014–2025) for one player."""
    _ = cache_version
    fpath = PROCESSED_DIR / "player_role_drift_annual.parquet"
    if not fpath.exists():
        return pd.DataFrame()
    try:
        df = pd.read_parquet(fpath, filters=[("player_id", "==", int(player_id))])
    except Exception:
        df = pd.read_parquet(fpath)
        df = df[df["player_id"] == int(player_id)]
    return df.sort_values("season_start_year").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_penalties_pressure_lazy(cache_version: str) -> pd.DataFrame:
    """Strictly lazy load of deduplicated Beta-Binomial penalty pressure table (~167 KB)."""
    _ = cache_version
    fpath = PROCESSED_DIR / "player_penalties_pressure_360.parquet"
    if not fpath.exists():
        return pd.DataFrame()
    return pd.read_parquet(fpath)


def match_player_penalties_row(
    pen_df: pd.DataFrame,
    player_id: int | None,
    player_name: str,
) -> dict[str, Any] | None:
    """Match a player's In-Play + Shootout penalty records safely without double-counting."""
    if pen_df.empty:
        return None
    sub_id = pd.DataFrame()
    if player_id is not None:
        sub_id = pen_df[pen_df["understat_player_id"] == int(player_id)]
    nk = _norm_key(player_name)
    # Match aliases like "Kylian Mbappé" <-> "Kylian Mbappe-Lottin"
    name_norms = pen_df["player_name"].astype(str).map(_norm_key)
    sub_nm = pen_df[(name_norms == nk) | ((nk == "kylian mbappe") & (name_norms == "kylian mbappe lottin"))]
    if sub_id.empty and sub_nm.empty:
        return None
    base = (sub_id.iloc[0] if not sub_id.empty else sub_nm.iloc[0]).to_dict()
    # If the Understat-linked row had 0 shootouts but an unlinked Transfermarkt shootout alias exists, merge shootouts cleanly
    if int(base.get("shootout_attempts") or 0) == 0 and not sub_nm.empty:
        extra_so = sub_nm[(sub_nm["understat_player_id"].isna()) & (sub_nm["shootout_attempts"] > 0)]
        if not extra_so.empty:
            er = extra_so.iloc[0]
            base["shootout_attempts"] = int(er["shootout_attempts"])
            base["shootout_scored"] = int(er["shootout_scored"])
            base["shootout_saved"] = int(er["shootout_saved"])
            base["shootout_missed"] = int(er["shootout_missed"])
            base["shootout_raw_conv"] = float(er["shootout_raw_conv"]) if pd.notna(er["shootout_raw_conv"]) else float("nan")
            base["shootout_bayes_conv"] = float(er["shootout_bayes_conv"]) if pd.notna(er["shootout_bayes_conv"]) else float("nan")
            hp_att = int(base.get("hp_inplay_attempts") or 0) + int(er["shootout_attempts"])
            hp_sc = int(base.get("hp_inplay_scored") or 0) + int(er["shootout_scored"])
            base["high_pressure_total_attempts"] = hp_att
            base["high_pressure_total_scored"] = hp_sc
            if hp_att > 0:
                base["high_pressure_total_bayes_conv"] = (hp_sc + 97.152) / (hp_att + 120.0)
    return base


@st.cache_data(show_spinner=False)
def load_regime_churn_lazy(cache_version: str) -> pd.DataFrame:
    """Strictly lazy load of club XI Churn & mid-season coach changes (2005–2025, ~335 KB)."""
    _ = cache_version
    fpath = PROCESSED_DIR / "club_regime_churn_360.parquet"
    if not fpath.exists():
        return pd.DataFrame()
    df = pd.read_parquet(fpath)
    df["_club_norm"] = df["club_name"].astype(str).map(_norm_club_key)
    df["_club_exact"] = df["club_name"].astype(str).map(_norm_key)
    return df


def match_club_regime_churn(churn_df: pd.DataFrame, team_name: str) -> pd.DataFrame:
    """Resolve club regime churn history cleanly (avoiding false partial matches like Espanyol Barcelona)."""
    if churn_df.empty or not str(team_name).strip():
        return pd.DataFrame()
    exact_k = _norm_key(team_name)
    core_k = _norm_club_key(team_name)
    m = churn_df[churn_df["_club_exact"] == exact_k]
    if m.empty:
        m = churn_df[churn_df["_club_norm"] == core_k]
    if m.empty:
        return pd.DataFrame()
    # If multiple clubs share a normalized key, pick the club_id with the most seasons
    top_cid = m.groupby("club_id")["season_start_year"].count().sort_values(ascending=False).index[0]
    return m[m["club_id"] == top_cid].sort_values("season_start_year").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_peru_liga1_lazy(cache_version: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Strictly lazy load of Liga 1 Peru 2026 matches (~27 KB), standings (~11 KB) and altitude catalog."""
    _ = cache_version
    m_path = PROCESSED_DIR / "peru_liga1_matches.parquet"
    s_path = PROCESSED_DIR / "peru_liga1_standings.parquet"
    c_path = _ROOT_DIR / "config" / "peru_stadium_altitudes.json"
    m_df = pd.read_parquet(m_path) if m_path.exists() else pd.DataFrame()
    s_df = pd.read_parquet(s_path) if s_path.exists() else pd.DataFrame()
    cfg = json.loads(c_path.read_text(encoding="utf-8")) if c_path.exists() else {}
    return m_df, s_df, cfg


@st.cache_data(show_spinner=False)
def load_league_standings_history_lazy(cache_version: str) -> pd.DataFrame:
    """Strictly lazy load of 40-league historical standings (~201 KB, Cloud-portable without matches_canonical)."""
    _ = cache_version
    fpath = PROCESSED_DIR / "league_standings_history_360.parquet"
    if not fpath.exists():
        return pd.DataFrame()
    return pd.read_parquet(fpath)


@st.cache_data(show_spinner=False)
def load_cr7_al_nassr_lazy(cache_version: str) -> pd.DataFrame:
    """Strictly lazy load of Cristiano Ronaldo Al-Nassr KSA logs & season summaries (~17 KB, Bzzoiro v2)."""
    _ = cache_version
    fpath = PROCESSED_DIR / "cr7_al_nassr_logs_360.parquet"
    if not fpath.exists():
        return pd.DataFrame()
    return pd.read_parquet(fpath)


@st.cache_data(show_spinner=False)
def load_international_tournaments_lazy(cache_version: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Strictly lazy load of National-Team tournaments (World Cup 2026, Copa America 2024, WCQ CONMEBOL)."""
    _ = cache_version
    p_path = PROCESSED_DIR / "international_tournaments_360.parquet"
    j_path = _ROOT_DIR / "app" / "assets" / "v76_international_audit.json"
    df = pd.read_parquet(p_path) if p_path.exists() else pd.DataFrame()
    meta = json.loads(j_path.read_text(encoding="utf-8")) if j_path.exists() else {}
    return df, meta


@st.cache_data(show_spinner=False)
def load_mc_live_2627_lazy(cache_version: str) -> pd.DataFrame:
    """Strictly lazy load of live 2026/27 Monte Carlo projections to May 2027 (~17 KB)."""
    _ = cache_version
    fpath = PROCESSED_DIR / "mc_live_2627_simulations.parquet"
    if not fpath.exists():
        return pd.DataFrame()
    return pd.read_parquet(fpath)


@st.cache_data(show_spinner=False)
def load_disciplinary_balance_lazy(cache_version: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Strictly lazy load of dominance-adjusted disciplinary balance (~213 KB) & referee >=10m JSON (~7 KB)."""
    _ = cache_version
    fpath = PROCESSED_DIR / "club_disciplinary_balance_360.parquet"
    jpath = _ROOT_DIR / "app" / "assets" / "v75_disciplinary_referee_summary.json"
    df = pd.read_parquet(fpath) if fpath.exists() else pd.DataFrame()
    ref_d = json.loads(jpath.read_text(encoding="utf-8")) if jpath.exists() else {}
    return df, ref_d


@st.cache_data(show_spinner=False)
def load_positional_archetypes_lazy(cache_version: str) -> pd.DataFrame:
    """Strictly lazy load of GK/DF/MF/FW positional sub-archetypes & versatility (~580 KB)."""
    _ = cache_version
    fpath = PROCESSED_DIR / "player_positional_archetypes_360.parquet"
    if not fpath.exists():
        return pd.DataFrame()
    return pd.read_parquet(fpath)


@st.cache_data(show_spinner=False)
def load_club_fit_slice(player_id: int, window_label: str, cache_version: str) -> pd.DataFrame:
    """Predicate-pushdown read of club fit rows for a single player and time window."""
    _ = cache_version
    fpath = PROCESSED_DIR / "player_club_fit_matrix.parquet"
    if not fpath.exists():
        return pd.DataFrame()
    return pd.read_parquet(
        fpath,
        filters=[("player_id", "=", int(player_id)), ("window_label", "=", str(window_label))],
    )


def _summarize_separated_opponents(t_sub: pd.DataFrame, c_sub: pd.DataFrame) -> dict[str, float]:
    """Compute minutes-weighted career npG+A/90 strictly separated across Top 5, 6–10, 11–15, 16–20."""
    out: dict[str, float] = {k: np.nan for k in ("top5", "6_10", "11_15", "16_20", "weak_ratio")}
    if isinstance(t_sub, pd.DataFrame) and not t_sub.empty:
        for t_col, k_out in [("A", "top5"), ("B", "6_10"), ("C", "11_15"), ("D", "16_20")]:
            m_col = f"minutes_vs_{t_col}"
            g_col = f"npg_a_vs_{t_col}"
            if m_col in t_sub.columns and g_col in t_sub.columns:
                m_sum = _safe_float(pd.to_numeric(t_sub[m_col], errors="coerce").fillna(0.0).sum(), 0.0)
                g_sum = _safe_float(pd.to_numeric(t_sub[g_col], errors="coerce").fillna(0.0).sum(), 0.0)
                out[k_out] = (g_sum * 90.0 / m_sum) if m_sum > 0.0 else np.nan
    elif isinstance(c_sub, pd.DataFrame) and not c_sub.empty:
        for k_out in ("top5", "6_10", "11_15", "16_20"):
            m_col = f"minutes_vs_{k_out}"
            r_col = f"npg_a_90_vs_{k_out}"
            if m_col in c_sub.columns and r_col in c_sub.columns:
                m_ser = pd.to_numeric(c_sub[m_col], errors="coerce")
                r_ser = pd.to_numeric(c_sub[r_col], errors="coerce")
                valid = pd.DataFrame({"m": m_ser, "r": r_ser}).dropna()
                m_sum = _safe_float(valid["m"].sum(), 0.0)
                out[k_out] = _safe_float((valid["m"] * valid["r"]).sum() / m_sum, np.nan) if m_sum > 0.0 else np.nan
    if pd.notna(out["top5"]) and pd.notna(out["16_20"]) and _safe_float(out["top5"], 0.0) > 1e-4:
        out["weak_ratio"] = _safe_float(out["16_20"], 0.0) / _safe_float(out["top5"], 1.0)
    return out


def _summarize_tournaments(c_sub: pd.DataFrame) -> dict[str, float]:
    """Compute minutes-weighted G+A/90 across strictly separated competitions."""
    keys = ["liga", "ucl_group", "ucl_ko", "uel_uecl", "domestic_cup", "supercup"]
    out: dict[str, float] = {k: 0.0 for k in keys}
    out["hierarchy"] = 0.0
    if not isinstance(c_sub, pd.DataFrame) or c_sub.empty:
        return out
    for k in keys:
        m_col = f"minutes_{k}"
        g_col = f"ga_{k}"
        if m_col in c_sub.columns and g_col in c_sub.columns:
            m_sum = _safe_float(pd.to_numeric(c_sub[m_col], errors="coerce").fillna(0.0).sum(), 0.0)
            g_sum = _safe_float(pd.to_numeric(c_sub[g_col], errors="coerce").fillna(0.0).sum(), 0.0)
            out[k] = (g_sum * 90.0 / m_sum) if m_sum > 0.0 else 0.0
    if "tournament_hierarchy_ga_90" in c_sub.columns:
        valid_h = pd.to_numeric(c_sub["tournament_hierarchy_ga_90"], errors="coerce").dropna()
        out["hierarchy"] = _safe_float(valid_h.mean(), 0.0) if len(valid_h) > 0 else 0.0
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
    """Render Universal 2002–2026 History, Separated Opponents & Tournaments, Clutch >=75', Synergy & Zones."""
    ids_tuple = (int(pid1), int(pid2)) if (is_duel and pid2 is not None) else (int(pid1),)
    u_all, t_all, c_all, s_all = load_universal_player_slice(ids_tuple, cache_version)

    dz_df = analytics.get("duel_zones", pd.DataFrame())
    ro_df = analytics.get("resilience", pd.DataFrame())

    u1 = u_all[u_all["understat_player_id"] == int(pid1)].sort_values("season_start_year") if not u_all.empty else pd.DataFrame()
    t1 = t_all[t_all["understat_player_id"] == int(pid1)].sort_values("season_start_year") if not t_all.empty else pd.DataFrame()
    c1 = c_all[c_all["understat_player_id"] == int(pid1)].sort_values("season_start_year") if not c_all.empty else pd.DataFrame()
    s1 = s_all[s_all["player_id"] == f"US_{int(pid1)}"].sort_values("season_start_year", ascending=False) if not s_all.empty else pd.DataFrame()
    dz1 = dz_df[dz_df["understat_player_id"] == int(pid1)] if not dz_df.empty else pd.DataFrame()
    ro1 = ro_df[ro_df["understat_player_id"] == int(pid1)] if not ro_df.empty else pd.DataFrame()

    if u1.empty:
        st.info(tx("Sin registros históricos universales para este jugador.", "No universal historical records for this player.", lang))
        return

    u1_q = u1[u1["is_qualified"].astype(bool)] if "is_qualified" in u1.columns else u1
    use1 = u1_q if len(u1_q) > 0 else u1

    fin1 = _safe_float(pd.to_numeric(use1["finishing_score_0_100"], errors="coerce").mean(), 0.0) if "finishing_score_0_100" in use1.columns else 0.0
    play1 = _safe_float(pd.to_numeric(use1["playmaking_score_0_100"], errors="coerce").mean(), 0.0) if "playmaking_score_0_100" in use1.columns else 0.0
    rw1 = _safe_float(pd.to_numeric(use1["role_weighted_score"], errors="coerce").mean(), 0.0) if "role_weighted_score" in use1.columns else 0.0
    role_mode = use1["tactical_role"].dropna().astype(str).mode() if "tactical_role" in use1.columns else pd.Series(dtype=str)
    role1 = str(role_mode.iloc[0]) if len(role_mode) > 0 else "—"
    w_fin1 = _safe_float(use1["finishing_weight"].iloc[0], 0.5) * 100.0 if "finishing_weight" in use1.columns and len(use1) > 0 else 50.0
    w_cre1 = _safe_float(use1["playmaking_weight"].iloc[0], 0.5) * 100.0 if "playmaking_weight" in use1.columns and len(use1) > 0 else 50.0

    opp1 = _summarize_separated_opponents(t1, c1)
    tourn1 = _summarize_tournaments(c1)

    avail_pct = _safe_float(pd.to_numeric(c1["availability_pct"], errors="coerce").dropna().mean(), np.nan) if (not c1.empty and "availability_pct" in c1.columns and c1["availability_pct"].notna().any()) else np.nan
    cons_idx = _safe_float(pd.to_numeric(c1["consistency_index"], errors="coerce").dropna().mean(), np.nan) if (not c1.empty and "consistency_index" in c1.columns and c1["consistency_index"].notna().any()) else np.nan
    clutch_g = _safe_int(pd.to_numeric(c1["clutch_goals_75plus"], errors="coerce").fillna(0).sum(), 0) if (not c1.empty and "clutch_goals_75plus" in c1.columns) else 0
    clutch_a = _safe_int(pd.to_numeric(c1["clutch_assists_75plus"], errors="coerce").fillna(0).sum(), 0) if (not c1.empty and "clutch_assists_75plus" in c1.columns) else 0
    pts_won = _safe_float(pd.to_numeric(c1["points_won_estimate"], errors="coerce").fillna(0).sum(), 0.0) if (not c1.empty and "points_won_estimate" in c1.columns) else 0.0
    adapt_idx = _safe_float(s1["ecosystem_adaptability_index"].dropna().iloc[0], np.nan) if (not s1.empty and "ecosystem_adaptability_index" in s1.columns and s1["ecosystem_adaptability_index"].notna().any()) else np.nan
    styles_tested = _safe_int(s1["styles_tested_count"].dropna().iloc[0], 0) if (not s1.empty and "styles_tested_count" in s1.columns and s1["styles_tested_count"].notna().any()) else 0

    r1_row = ro1.iloc[0] if len(ro1) > 0 else None
    onoff_str = f"{_safe_float(r1_row['on_off_ppg_delta'], 0.0):+.2f}" if r1_row is not None and pd.notna(r1_row.get("on_off_ppg_delta")) else "—"
    onoff_sub = (
        f"Con él: {_safe_int(r1_row['on_games'], 0)} PJ · Sin él: {_safe_int(r1_row['off_games'], 0)}"
        if r1_row is not None and pd.notna(r1_row.get("on_games"))
        else tx("Muestra On-Off insuficiente", "Insufficient On-Off sample", lang)
    )

    # Top 5 Executive KPI Cards
    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card(
            tx("Definición vs. Creación", "Finishing vs. Playmaking", lang),
            f"{fin1:.1f} / {play1:.1f}",
            f"{role1} ({w_fin1:.0f}/{w_cre1:.0f}) · {rw1:.1f}/100",
            "primary",
            theme=theme,
        )
    with k2:
        render_kpi_card(
            tx("Disponibilidad / Consistencia", "Availability / Consistency", lang),
            f"{avail_pct:.1f}%" if pd.notna(avail_pct) else "—",
            f"{tx('Consistencia', 'Consistency', lang)}: {cons_idx:.1f}/100" if pd.notna(cons_idx) else tx("Sin datos de jornada", "No matchday series", lang),
            "home",
            theme=theme,
        )
    with k3:
        render_kpi_card(
            tx("Momentos Clave >=75' (G+A)", "Clutch >=75' (G+A)", lang),
            f"{clutch_g}G + {clutch_a}A",
            f"{tx('Puntos ganados est.', 'Est. points won', lang)}: +{pts_won:.1f}",
            "model",
            theme=theme,
        )
    with k4:
        render_kpi_card(
            tx("Impacto en Equipo (On-Off)", "Team Impact (On-Off PPG)", lang),
            onoff_str,
            onoff_sub,
            "away",
            theme=theme,
        )
    with k5:
        render_kpi_card(
            tx("Adaptabilidad entre Sistemas", "System Adaptability", lang),
            f"{adapt_idx:.1f}/100" if pd.notna(adapt_idx) else "—",
            f"{styles_tested} {tx('estilos de club probados', 'club styles tested', lang)}",
            "danger",
            theme=theme,
        )

    # Chart 1: Universal 2002–2026 Career Timeline (100% Full Width)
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
            name=f"{p1_name} — {tx('Índice Histórico (2002–2026)', 'Historical Index (2002–2026)', lang)}",
            line={"color": theme["home"], "width": 2.8},
            marker={"size": 8},
            customdata=np.stack(
                [
                    u1["club"].astype(str),
                    pd.to_numeric(u1["goals"], errors="coerce").fillna(0).astype(int),
                    pd.to_numeric(u1["assists"], errors="coerce").fillna(0).astype(int),
                    pd.to_numeric(u1["finishing_score_0_100"], errors="coerce").fillna(0).round(1),
                    pd.to_numeric(u1["playmaking_score_0_100"], errors="coerce").fillna(0).round(1),
                ],
                axis=-1,
            ),
            hovertemplate=(
                "<b>%{x}</b> · %{customdata[0]}<br>"
                "Z Histórico: %{y:+.2f} · %{customdata[1]}G + %{customdata[2]}A<br>"
                "Def: %{customdata[3]} · Creac: %{customdata[4]}<extra></extra>"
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
                    name=f"{p2_name} — {tx('Índice Histórico (2002–2026)', 'Historical Index (2002–2026)', lang)}",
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
    fig_u.update_xaxes(title_text=tx("Temporada", "Season", lang))
    fig_u.update_yaxes(title_text=tx("Índice de Impacto por Posición (Z-Score)", "Positional Impact Index (Z-Score)", lang))
    apply_stadium_plotly_layout(fig_u, theme, height=390)
    st.plotly_chart(fig_u, width="stretch", theme=None, config=PLOTLY_CONFIG)
    render_chart_guide(
        why_chart=tr("v2.fin_vs_play_why", lang),
        what_it_does=tr("v2.fin_vs_play_what", lang),
        key_finding=tr("v2.fin_vs_play_find", lang, p1=p1_name, fin=fin1, play=play1, rw=rw1, role=role1, n_seasons=len(u1)),
        theme=theme,
        lang=lang,
        simple_md=tx(
            f"La escala **Histórica (2002–2026)** mide toda la carrera con hechos reales (goles sin penalti, asistencias, goles/asistencias desde el minuto 75 y rendimiento ante rivales Top 5) sin inventar datos previos a 2014.\n\n"
            f"**Rol ({role1}):** Definición = **{fin1:.1f}/100** · Creación = **{play1:.1f}/100** · Nota de Rol = **{rw1:.1f}/100**.",
            f"The **Historical (2002–2026)** scale evaluates full careers with real facts (non-penalty goals, assists, 75'+ clutch plays, and Top-5 opponent rates) without inventing pre-2014 optical data.\n\n"
            f"**Role ({role1}):** Finishing = **{fin1:.1f}/100** · Playmaking = **{play1:.1f}/100** · Role Score = **{rw1:.1f}/100**.",
            lang,
        ),
        tech_md=tx(
            "Percentiles calculados estrictamente dentro de `(temporada, posición)` con solidez defensiva real para porteros y defensas (`team_ga_90`, `clean_sheet_rate`) y suavizado bayesiano (`prior_minutes = 600`).",
            "Percentiles computed strictly inside `(season, position)` with real defensive solidity for GKs/DFs (`team_ga_90`, `clean_sheet_rate`) and Bayesian smoothing (`prior_minutes = 600`).",
            lang,
        ),
        latex_formula=r"S_{\text{role}} = w_{\text{fin}} \cdot \text{Finishing}_{0-100} + w_{\text{cre}} \cdot \text{Playmaking}_{0-100}",
    )

    # Chart 2 & Chart 3 side-by-side: Separated Opponent Tiers (Top 5, 6-10, 11-15, 16-20) + Separated Tournaments
    col_opp, col_trn = st.columns(2)
    with col_opp:
        render_chart_header(
            conclusion_title=tr("v2.tiers_title", lang),
            subtitle=tr("v2.tiers_sub", lang),
            kicker=tr("v2.tiers_kicker", lang),
            theme=theme,
        )
        opp_labels = [
            tx("Top 5 (<=25%)", "Top 5 (<=25%)", lang),
            tx("Puestos 6–10", "Ranks 6–10", lang),
            tx("Puestos 11–15", "Ranks 11–15", lang),
            tx("Puestos 16–20", "Ranks 16–20", lang),
        ]
        opp_keys = ["top5", "6_10", "11_15", "16_20"]
        y_opp1 = [_safe_float(opp1[k], 0.0) for k in opp_keys]

        fig_t = go.Figure()
        fig_t.add_trace(
            go.Bar(
                x=opp_labels,
                y=y_opp1,
                name=p1_name,
                marker={"color": theme["home"]},
                text=[f"{v:.2f}" for v in y_opp1],
                textposition="outside",
                hovertemplate="%{x}: <b>%{y:.2f} npG+A/90</b><extra></extra>",
            )
        )
        if is_duel and pid2 is not None:
            t2 = t_all[t_all["understat_player_id"] == int(pid2)] if not t_all.empty else pd.DataFrame()
            c2 = c_all[c_all["understat_player_id"] == int(pid2)] if not c_all.empty else pd.DataFrame()
            opp2 = _summarize_separated_opponents(t2, c2)
            y_opp2 = [_safe_float(opp2[k], 0.0) for k in opp_keys]
            fig_t.add_trace(
                go.Bar(
                    x=opp_labels,
                    y=y_opp2,
                    name=str(p2_name),
                    marker={"color": theme["away"]},
                    text=[f"{v:.2f}" for v in y_opp2],
                    textposition="outside",
                    hovertemplate="%{x}: <b>%{y:.2f} npG+A/90</b><extra></extra>",
                )
            )
            fig_t.update_layout(barmode="group")
        fig_t.update_yaxes(title_text="npG + Asist. / 90 min")
        apply_stadium_plotly_layout(fig_t, theme, height=380)
        st.plotly_chart(fig_t, width="stretch", theme=None, config=PLOTLY_CONFIG)
        render_chart_guide(
            why_chart=tr("v2.tiers_why", lang),
            what_it_does=tr("v2.tiers_what", lang),
            key_finding=tr(
                "v2.tiers_find",
                lang,
                p1=p1_name,
                r_top5=_safe_float(opp1["top5"], 0.0),
                r_1620=_safe_float(opp1["16_20"], 0.0),
                ratio=_safe_float(opp1["weak_ratio"], 1.0),
            ),
            theme=theme,
            lang=lang,
        )

    with col_trn:
        render_chart_header(
            conclusion_title=tr("v2.tourn_title", lang),
            subtitle=tr("v2.tourn_sub", lang),
            kicker=tr("v2.tourn_kicker", lang),
            theme=theme,
        )
        trn_labels = [
            tx("Liga Doméstica", "Domestic League", lang),
            tx("UCL Grupos/Liga", "UCL Group/League", lang),
            tx("UCL Eliminatorias", "UCL Knockouts", lang),
            tx("Europa / Conf.", "Europa / Conf.", lang),
            tx("Copas Nacionales", "Domestic Cups", lang),
            tx("Supercopas", "Supercups", lang),
        ]
        trn_keys = ["liga", "ucl_group", "ucl_ko", "uel_uecl", "domestic_cup", "supercup"]
        y_trn1 = [_safe_float(tourn1[k], 0.0) for k in trn_keys]

        fig_trn = go.Figure()
        fig_trn.add_trace(
            go.Bar(
                x=trn_labels,
                y=y_trn1,
                name=p1_name,
                marker={"color": [theme["primary"], theme["away"], theme["model"], theme["home"], theme["benchmark"], theme["danger"]]},
                text=[f"{v:.2f}" for v in y_trn1],
                textposition="outside",
                hovertemplate="%{x}: <b>%{y:.2f} G+A/90</b><extra></extra>",
            )
        )
        if is_duel and pid2 is not None and not c_all.empty:
            c2 = c_all[c_all["understat_player_id"] == int(pid2)]
            tourn2 = _summarize_tournaments(c2)
            y_trn2 = [_safe_float(tourn2[k], 0.0) for k in trn_keys]
            fig_trn.add_trace(
                go.Bar(
                    x=trn_labels,
                    y=y_trn2,
                    name=str(p2_name),
                    marker={"color": theme["away"]},
                    text=[f"{v:.2f}" for v in y_trn2],
                    textposition="outside",
                    hovertemplate="%{x}: <b>%{y:.2f} G+A/90</b><extra></extra>",
                )
            )
            fig_trn.update_layout(barmode="group")
        fig_trn.update_yaxes(title_text="Goles + Asist. / 90 min")
        apply_stadium_plotly_layout(fig_trn, theme, height=380)
        st.plotly_chart(fig_trn, width="stretch", theme=None, config=PLOTLY_CONFIG)
        render_chart_guide(
            why_chart=tr("v2.tourn_why", lang),
            what_it_does=tr("v2.tourn_what", lang),
            key_finding=tr(
                "v2.tourn_find",
                lang,
                p1=p1_name,
                ucl_ko=_safe_float(tourn1["ucl_ko"], 0.0),
                liga=_safe_float(tourn1["liga"], 0.0),
                hier=_safe_float(tourn1["hierarchy"], 0.0),
            ),
            theme=theme,
            lang=lang,
        )

    # Chart 4: Pitch-Third Zones + Teammate Ecosystem Synergy
    col_zone, col_syn = st.columns([1.05, 1.35])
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
            d_vals = [_safe_float(pz[1].get("def_third_share"), 0.0) * 100.0 for pz in players_z]
            m_vals = [_safe_float(pz[1].get("mid_third_share"), 0.0) * 100.0 for pz in players_z]
            a_vals = [_safe_float(pz[1].get("att_third_share"), 0.0) * 100.0 for pz in players_z]

            fig_z.add_trace(go.Bar(y=names_z, x=d_vals, orientation="h", name=tx("Tercio Defensivo", "Defensive 3rd", lang), marker={"color": theme["away"]}, text=[f"{v:.1f}%" for v in d_vals], textposition="inside"))
            fig_z.add_trace(go.Bar(y=names_z, x=m_vals, orientation="h", name=tx("Zona Creación", "Middle 3rd", lang), marker={"color": theme["model"]}, text=[f"{v:.1f}%" for v in m_vals], textposition="inside"))
            fig_z.add_trace(go.Bar(y=names_z, x=a_vals, orientation="h", name=tx("Último Tercio", "Attacking 3rd", lang), marker={"color": theme["home"]}, text=[f"{v:.1f}%" for v in a_vals], textposition="inside"))
            fig_z.update_layout(barmode="stack")
            fig_z.update_xaxes(title_text=tx("% Actividad por Zona", "% Activity by Third", lang), range=[0, 102])
            att_pct = _safe_float(zrow.get("att_third_share"), 0.0) * 100.0
            box_pct = _safe_float(zrow.get("box_touch_share"), 0.0) * 100.0
            duel90 = _safe_float(zrow.get("duels_won_90"), 0.0)
        else:
            fig_z.add_trace(go.Bar(y=[p1_name], x=[0.0], orientation="h", name=tx("Sin datos zonales", "No zone data", lang), marker={"color": theme["benchmark"]}))
            att_pct, box_pct, duel90 = 0.0, 0.0, 0.0

        apply_stadium_plotly_layout(fig_z, theme, height=340)
        st.plotly_chart(fig_z, width="stretch", theme=None, config=PLOTLY_CONFIG)
        render_chart_guide(
            why_chart=tr("v2.zones_why", lang),
            what_it_does=tr("v2.zones_what", lang),
            key_finding=tr("v2.zones_find", lang, p1=p1_name, att=att_pct, box=box_pct, duels=duel90),
            theme=theme,
            lang=lang,
        )

    with col_syn:
        render_chart_header(
            conclusion_title=tx(f"Ecosistema de Compañeros Top-5 y Adaptabilidad ({p1_name})", f"Top-5 Teammate Ecosystem & Adaptability ({p1_name})", lang),
            subtitle=tx("Socios con más minutos compartidos en cancha y nivel creativo del entorno.", "Partners with most shared minutes on the pitch and supporting creativity level.", lang),
            kicker=tx("SINERGIA DE COMPAÑEROS", "TEAMMATE SYNERGY"),
            theme=theme,
        )
        if not s1.empty:
            s_top = s1.head(8)
            syn_tbl = pd.DataFrame(
                {
                    tx("Temporada", "Season", lang): s_top["season_label"].astype(str),
                    tx("Club", "Club", lang): s_top["team_name"].astype(str),
                    tx("Estilo Club", "Club Style", lang): s_top["club_style_label"].astype(object).fillna("—").astype(str),
                    tx("xA/90 Socios", "Partners xA/90", lang): s_top["teammate_avg_xa_90"],
                    tx("Top-5 Socios (Minutos)", "Top-5 Partners (Minutes)", lang): s_top["top5_partners"].astype(object).fillna("—").astype(str),
                }
            )
            render_centered_table(syn_tbl, max_chars=46, download_filename=f"synergy_{pid1}.csv", download_key=f"dl_syn_{pid1}", theme=theme, lang=lang)
            render_table_legend(
                [
                    (tx("Top-5 Socios", "Top-5 Partners", lang), tx("Compañeros con mayor tiempo compartido en el campo esa temporada.", "Teammates with most shared minutes on pitch that season.", lang)),
                    (tx("xA/90 Socios", "Partners xA/90", lang), tx("Promedio de asistencias esperadas/90 del entorno de compañeros.", "Average expected assists/90 of the surrounding teammates.", lang)),
                ],
                theme=theme,
                lang=lang,
            )
        else:
            st.info(tx("Sin registros de minutos compartidos para este jugador.", "No shared-minute synergy records for this player.", lang))

    # Full 2002–2026 Universal Season Table
    u_show = u1.sort_values("season_start_year", ascending=False).copy()
    tier_col = "performance_band_v7" if "performance_band_v7" in u_show.columns else "global_tier"
    role_col_disp = "season_tactical_role" if "season_tactical_role" in u_show.columns else "tactical_role"
    role_vals_disp = [
        tx("No registrado por temporada", "Not recorded by season", lang)
        if str(v) == "No registrado por temporada"
        else str(v)
        for v in u_show[role_col_disp]
    ]
    tbl_u = pd.DataFrame(
        {
            tx("Temporada", "Season", lang): u_show["season_label"].astype(str),
            tx("Edad", "Age", lang): u_show["age_at_season_peak"],
            tx("Club", "Club", lang): u_show["club"].astype(str),
            tx("Liga", "League", lang): [format_league_label(c, lang) for c in u_show["league_code"]],
            tx("Rol por Temp.", "Season Role", lang): role_vals_disp,
            "Min": [_safe_int(v, 0) for v in u_show["minutes"]],
            "G/npG/A": [f"{_safe_int(g, 0)}/{_safe_int(n, 0)}/{_safe_int(a, 0)}" for g, n, a in zip(u_show["goals"], u_show["np_goals"], u_show["assists"])],
            tx("Nivel Pos.", "Pos. Tier", lang): u_show[tier_col].astype(str) if tier_col in u_show.columns else "—",
            "Def/Creac": [f"{_safe_float(f, 0.0):.0f}/{_safe_float(p, 0.0):.0f}" for f, p in zip(u_show["finishing_score_0_100"], u_show["playmaking_score_0_100"])],
            tx("Nota Rol", "Role Score", lang): u_show["role_weighted_score"],
            "Z Hist.": u_show["universal_facts_zscore"],
            "Z Ópt.": u_show["optical_modern_zscore"],
        }
    )
    render_centered_table(tbl_u, max_chars=28, download_filename=f"universal_{pid1}_2002_2026.csv", download_key=f"dl_univ_{pid1}", theme=theme, lang=lang)
    render_table_legend(
        [
            ("Z Ópt.", tx("En blanco (—) antes de 2014/2015 para evitar datos inventados.", "Blank (—) prior to 2014/2015 to prevent anachronistic estimation.", lang)),
            (tx("Nivel Pos.", "Pos. Tier", lang), tx("Nivel calculado estrictamente frente a su misma posición y temporada.", "Tier computed strictly within the same position and season.", lang)),
            ("Def/Creac", tx("Sub-índices 0–100 de Definición Pura y Creación.", "Decoupled 0–100 scores for Finishing and Playmaking.", lang)),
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
    """Render Legends (GOAT) & Modern Benchmarks breakdown with separated opponents, tournaments & Clutch >=75'."""
    legend_id_map = {
        "Cristiano Ronaldo": 2371,
        "Lionel Messi": 2097,
        "Robert Lewandowski": 227,
        "Neymar": 2099,
        "Kylian Mbappé": 3423,
        "Erling Haaland": 8260,
        "Jude Bellingham": 8824,
        "Gareth Bale": 2251,
    }
    ordered_names = list(dict.fromkeys(list(sel_goats) + ["Kylian Mbappé", "Erling Haaland", "Jude Bellingham", "Gareth Bale"]))
    ids_sel = tuple(legend_id_map[g] for g in ordered_names if g in legend_id_map)
    u_df, t_df, c_df, _ = load_universal_player_slice(ids_sel, cache_version)
    if c_df.empty and t_df.empty:
        return

    render_chart_header(
        conclusion_title=tx(
            "Producción frente a Rivales Top 5 vs. 6–10 vs. 16–20 y Eliminatorias de Champions League",
            "Production vs. Top-5, 6–10, 16–20 Opponents & Champions League Knockouts",
            lang,
        ),
        subtitle=tx(
            "Comparación justa entre leyendas históricas y referentes modernos (Bellingham 23/24, Mbappé, Haaland y Gareth Bale).",
            "Fair comparison across all-time icons and modern benchmarks (Bellingham 23/24, Mbappé, Haaland & Gareth Bale).",
            lang,
        ),
        kicker=tx("DESGLOSE POR RIVAL, TORNEO Y MOMENTOS CLAVE", "OPPONENT, TOURNAMENT & CLUTCH BREAKDOWN"),
        theme=theme,
    )

    rows = []
    for gname in ordered_names:
        uid = legend_id_map.get(gname)
        if uid is None:
            continue
        ts = t_df[t_df["understat_player_id"] == uid] if not t_df.empty else pd.DataFrame()
        cs = c_df[c_df["understat_player_id"] == uid] if not c_df.empty else pd.DataFrame()
        opp = _summarize_separated_opponents(ts, cs)
        trn = _summarize_tournaments(cs)
        cl_g = _safe_int(pd.to_numeric(cs["clutch_goals_75plus"], errors="coerce").fillna(0).sum(), 0) if (not cs.empty and "clutch_goals_75plus" in cs.columns) else 0
        cl_a = _safe_int(pd.to_numeric(cs["clutch_assists_75plus"], errors="coerce").fillna(0).sum(), 0) if (not cs.empty and "clutch_assists_75plus" in cs.columns) else 0
        fin_g = _safe_int(pd.to_numeric(cs["exact_final_goals"], errors="coerce").fillna(0).sum(), 0) if (not cs.empty and "exact_final_goals" in cs.columns) else 0
        fin_a = _safe_int(pd.to_numeric(cs["exact_final_assists"], errors="coerce").fillna(0).sum(), 0) if (not cs.empty and "exact_final_assists" in cs.columns) else 0
        ucl_fg = _safe_int(pd.to_numeric(cs["goals_ucl_final"], errors="coerce").fillna(0).sum(), 0) if (not cs.empty and "goals_ucl_final" in cs.columns) else 0
        ucl_fa = _safe_int(pd.to_numeric(cs["assists_ucl_final"], errors="coerce").fillna(0).sum(), 0) if (not cs.empty and "assists_ucl_final" in cs.columns) else 0
        avail = _safe_float(pd.to_numeric(cs["availability_pct"], errors="coerce").dropna().mean(), np.nan) if (not cs.empty and "availability_pct" in cs.columns and cs["availability_pct"].notna().any()) else np.nan
        rows.append(
            {
                "player": gname,
                "vs_top5": _safe_float(opp["top5"], 0.0),
                "vs_6_10": _safe_float(opp["6_10"], 0.0),
                "vs_16_20": _safe_float(opp["16_20"], 0.0),
                "ucl_group": _safe_float(trn["ucl_group"], 0.0),
                "ucl_ko": _safe_float(trn["ucl_ko"], 0.0),
                "clutch_ga": f"{cl_g}G + {cl_a}A",
                "finals_exact": f"{fin_g}G+{fin_a}A (UCL: {ucl_fg}G+{ucl_fa}A)",
                "avail_pct": avail,
            }
        )
    gdf = pd.DataFrame(rows)
    if gdf.empty:
        return

    fig_gt = go.Figure()
    fig_gt.add_trace(
        go.Bar(
            x=gdf["player"],
            y=gdf["vs_top5"],
            name=tx("Rivales Top 5", "Top-5 Opponents", lang),
            marker={"color": theme["home"]},
            text=[f"{v:.2f}" for v in gdf["vs_top5"]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig_gt.add_trace(
        go.Bar(
            x=gdf["player"],
            y=gdf["vs_6_10"],
            name=tx("Rivales 6–10", "Ranks 6–10", lang),
            marker={"color": theme["away"]},
            text=[f"{v:.2f}" for v in gdf["vs_6_10"]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    fig_gt.add_trace(
        go.Bar(
            x=gdf["player"],
            y=gdf["ucl_ko"],
            name=tx("Champions Eliminatorias", "UCL Knockouts", lang),
            marker={"color": theme["model"]},
            text=[f"{v:.2f}" for v in gdf["ucl_ko"]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    y_max_gt = max(1.4, float(gdf[["vs_top5", "vs_6_10", "ucl_ko"]].max().max()) * 1.18)
    fig_gt.update_layout(barmode="group")
    fig_gt.update_yaxes(title_text="Goles + Asist. / 90 min", range=[0, y_max_gt])
    apply_stadium_plotly_layout(fig_gt, theme, height=420)
    st.plotly_chart(fig_gt, width="stretch", theme=None, config=PLOTLY_CONFIG)

    best_ko = gdf.sort_values("ucl_ko", ascending=False).iloc[0]
    best_t5 = gdf.sort_values("vs_top5", ascending=False).iloc[0]
    render_chart_guide(
        why_chart=tx(
            "Separar rivales Top 5, 6–10 y eliminatorias de Champions League evita mezclar goles ante equipos de descenso con noches decisivas europeas.",
            "Separating Top-5, 6–10 opponents, and Champions League knockouts prevents mixing relegation fixtures with decisive European nights.",
            lang,
        ),
        what_it_does=tx(
            "Cada grupo compara producción por cada 90 minutos frente a Top 5 (verde), 6–10 (azul) y Eliminatorias de Champions (dorado).",
            "Each group compares per-90 production against Top-5 (green), 6–10 (blue), and Champions League Knockouts (gold).",
            lang,
        ),
        key_finding=tx(
            f"{best_ko['player']} lidera en Eliminatorias UCL ({float(best_ko['ucl_ko']):.2f} G+A/90), mientras {best_t5['player']} lidera frente a rivales Top 5 ({float(best_t5['vs_top5']):.2f}/90); incluye a Bellingham 23/24 y las finales exactas de Gareth Bale.",
            f"{best_ko['player']} leads UCL Knockouts ({float(best_ko['ucl_ko']):.2f} G+A/90), while {best_t5['player']} leads against Top-5 opponents ({float(best_t5['vs_top5']):.2f}/90); includes Bellingham 23/24 and Gareth Bale's exact finals.",
            lang,
        ),
        theme=theme,
        lang=lang,
    )

    tbl_gt = pd.DataFrame(
        {
            tx("Leyenda / Referente", "Legend / Benchmark", lang): gdf["player"],
            "vs Top 5": gdf["vs_top5"],
            "vs 6–10": gdf["vs_6_10"],
            "vs 16–20": gdf["vs_16_20"],
            "UCL Grupos": gdf["ucl_group"],
            "UCL KO": gdf["ucl_ko"],
            tx("Clutch >=75'", "Clutch >=75'", lang): gdf["clutch_ga"],
            tx("Finales Exactas", "Exact Finals", lang): gdf["finals_exact"],
            tx("Disponib. (%)", "Availability (%)", lang): gdf["avail_pct"],
        }
    )
    render_centered_table(tbl_gt, max_chars=30, download_filename="goat_opponents_tournaments_v7.csv", download_key="dl_goat_tiers_v7", theme=theme, lang=lang)
    render_table_legend(
        [
            ("UCL KO", tx("Goles + Asistencias cada 90 min exclusivamente en eliminatorias (octavos a final).", "Goals + Assists per 90 min exclusively in knockout rounds (R16 to Final).", lang)),
            (tx("Clutch >=75'", "Clutch >=75'", lang), tx("Goles y asistencias anotados desde el minuto 75 en adelante.", "Goals and assists recorded from the 75th minute onward.", lang)),
            (tx("Finales Exactas", "Exact Finals", lang), tx("Solo partidos clasificados exactamente como Final (sin cuartos ni semis).", "Strictly matches classified as exact Finals (excluding QF/SF).", lang)),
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
    """Render Out-of-Time Cyclical Trajectory Corroboration (Real vs P10/P50/P90 vs Simple Linear Trend)."""
    dom = cyclical_audit.get("domains", {}).get(domain_key, {})
    trajs = dom.get("trajectories", [])
    gm = dom.get("global_metrics", {})
    if not trajs:
        return

    ml_g = gm.get("ml_cyclical", {})
    ols_g = gm.get("naive_ols", {})

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            tr("cyclical.kpi_vol", lang),
            f"{float(ml_g.get('volatility_captured_ratio', 0.0))*100:.1f}%",
            f"{tx('Recta', 'Line', lang)}: {float(ols_g.get('volatility_captured_ratio', 0.0))*100:.1f}%",
            "primary",
            theme=theme,
        )
    with k2:
        render_kpi_card(
            tr("cyclical.kpi_tp", lang),
            f"{float(ml_g.get('turning_point_accuracy_pct', 0.0)):.1f}%",
            f"{tx('Recta', 'Line', lang)}: {float(ols_g.get('turning_point_accuracy_pct', 0.0)):.1f}%",
            "home",
            theme=theme,
        )
    with k3:
        mae_ml = float(ml_g.get("mae_oot", 0.0))
        mae_ols = float(ols_g.get("mae_oot", 0.0))
        render_kpi_card(
            tr("cyclical.kpi_mae", lang),
            f"{mae_ml:.2f} vs {mae_ols:.2f}",
            tx("Menor es mejor (2023–2026)", "Lower is better (2023–2026)", lang),
            "model",
            theme=theme,
        )
    with k4:
        render_kpi_card(
            tr("cyclical.kpi_cov", lang),
            f"{float(ml_g.get('p10_p90_coverage_pct', 80.0)):.1f}%",
            tx("Meta teórica: 80.0%", "Theoretical target: 80.0%", lang),
            "away",
            theme=theme,
        )

    names = [str(t["name"]) for t in trajs]
    sel_name = st.selectbox(tr("cyclical.selector", lang), names, key=f"cyc_sel_{domain_key}")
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
    fig_cyc.add_trace(go.Scatter(x=periods, y=p90, mode="lines", line={"width": 0}, showlegend=False, hoverinfo="skip"))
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

    oot_idx = next((i for i, sp in enumerate(splits) if sp == "test_oot"), None)
    if oot_idx is not None and 0 < oot_idx < len(periods):
        fig_cyc.add_vline(
            x=oot_idx - 0.5,
            line_dash="dash",
            line_color=theme["model"],
            line_width=1.8,
            annotation_text=tr("cyclical.cutoff_lbl", lang),
        )

    fig_cyc.update_xaxes(title_text=tx("Período (Entrenamiento <= 2022/23 | Prueba Real 2023–2026)", "Period (Train <= 2022/23 | Real Test 2023–2026)", lang))
    fig_cyc.update_yaxes(title_text=str(trj.get("metric_label", "Target")))
    apply_stadium_plotly_layout(fig_cyc, theme, height=400)
    st.plotly_chart(fig_cyc, width="stretch", theme=None, config=PLOTLY_CONFIG)

    dom_lbl = {
        "players": tx("Jugadores Sub-23 → Prime", "Players U-23 → Prime", lang),
        "transfers": tx("Fichajes (Adaptación)", "Transfers (Adaptation)", lang),
        "clubs": tx("Clubes (Fuerza Elo)", "Clubs (Elo Strength)", lang),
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
            mae=mae_ml,
            mae_ols=mae_ols,
            cov=float(ml_g.get("p10_p90_coverage_pct", 80.0)),
        ),
        theme=theme,
        lang=lang,
    )
