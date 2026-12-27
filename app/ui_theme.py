"""Executive Stadium (Dark) & Editorial Pitch (Light) Dual Theme System for football-360-ml.

Enforces:
- Full BaseWeb + Streamlit widget contrast overrides in BOTH Light and Dark mode.
- Anti-indentation _flat_html() sanitizer preventing CommonMark <pre><code> escaping.
- Mandatory apply_stadium_plotly_layout(fig, theme, height=...) helper with template="none"
  and explicit font/tickfont/legend/annotation/colorbar colors from the active theme.
- 100% centered HTML tables with full hover tooltips (<span title="...">) + CSV utf-8-sig download.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
_I18N_CACHE: dict[tuple[str, int], dict[str, Any]] = {}
MODULE_VERSION = "v7.6.0"

# Global human-readable league dictionary covering 100% of all 44+ Lakehouse & live leagues
LEAGUE_LABELS_ES: dict[str, str] = {
    "E0": "Premier League (ING)",
    "E1": "Championship (ING)",
    "E2": "League One (ING)",
    "E3": "League Two (ING)",
    "EC": "National League (ING)",
    "SP1": "LaLiga (ESP)",
    "SP2": "LaLiga Hypermotion (ESP)",
    "D1": "Bundesliga (ALE)",
    "D2": "2. Bundesliga (ALE)",
    "I1": "Serie A (ITA)",
    "I2": "Serie B (ITA)",
    "F1": "Ligue 1 (FRA)",
    "F2": "Ligue 2 (FRA)",
    "N1": "Eredivisie (NED)",
    "P1": "Primeira Liga (POR)",
    "B1": "Jupiler Pro League (BEL)",
    "T1": "Süper Lig (TUR)",
    "G1": "Super League (GRE)",
    "SC0": "Premiership (ESC)",
    "SC1": "Championship (ESC)",
    "SC2": "League One (ESC)",
    "SC3": "League Two (ESC)",
    "AUT": "Bundesliga (AUT)",
    "SWZ": "Super League (SUI)",
    "DNK": "Superliga (DIN)",
    "NOR": "Eliteserien (NOR)",
    "SWE": "Allsvenskan (SUE)",
    "FIN": "Veikkausliiga (FIN)",
    "IRL": "Premier Division (IRL)",
    "POL": "Ekstraklasa (POL)",
    "ROU": "SuperLiga (RUM)",
    "RUS": "Premier League (RUS)",
    "UKR": "Premier League (UCR)",
    "KSA": "Saudi Pro League (KSA)",
    "SAU": "Saudi Pro League (KSA)",
    "PER": "Liga 1 (PER)",
    "ARG": "Liga Profesional (ARG)",
    "BRA": "Brasileirão Serie A (BRA)",
    "USA": "MLS (USA)",
    "MEX": "Liga MX (MEX)",
    "JPN": "J1 League (JAP)",
    "CHN": "Super League (CHN)",
    "COL": "Liga BetPlay (COL)",
    "CHI": "Primera División (CHI)",
    "ECU": "LigaPro (ECU)",
    "URU": "Primera División (URU)",
    "UCL": "UEFA Champions League",
    "UEL": "UEFA Europa League",
    "UECL": "UEFA Conference League",
    "UEFA": "Competiciones UEFA",
    "WC": "Copa del Mundo FIFA",
    "EURO": "Eurocopa UEFA",
    "COPA": "Copa América CONMEBOL",
    "WCQ_CONMEBOL": "Eliminatorias CONMEBOL",
}

LEAGUE_LABELS_EN: dict[str, str] = {
    "E0": "Premier League (ENG)",
    "E1": "Championship (ENG)",
    "E2": "League One (ENG)",
    "E3": "League Two (ENG)",
    "EC": "National League (ENG)",
    "SP1": "LaLiga (ESP)",
    "SP2": "Segunda División (ESP)",
    "D1": "Bundesliga (GER)",
    "D2": "2. Bundesliga (GER)",
    "I1": "Serie A (ITA)",
    "I2": "Serie B (ITA)",
    "F1": "Ligue 1 (FRA)",
    "F2": "Ligue 2 (FRA)",
    "N1": "Eredivisie (NED)",
    "P1": "Primeira Liga (POR)",
    "B1": "Jupiler Pro League (BEL)",
    "T1": "Süper Lig (TUR)",
    "G1": "Super League (GRE)",
    "SC0": "Premiership (SCO)",
    "SC1": "Championship (SCO)",
    "SC2": "League One (SCO)",
    "SC3": "League Two (SCO)",
    "AUT": "Bundesliga (AUT)",
    "SWZ": "Super League (SUI)",
    "DNK": "Superliga (DEN)",
    "NOR": "Eliteserien (NOR)",
    "SWE": "Allsvenskan (SWE)",
    "FIN": "Veikkausliiga (FIN)",
    "IRL": "Premier Division (IRL)",
    "POL": "Ekstraklasa (POL)",
    "ROU": "SuperLiga (ROU)",
    "RUS": "Premier League (RUS)",
    "UKR": "Premier League (UKR)",
    "KSA": "Saudi Pro League (KSA)",
    "SAU": "Saudi Pro League (KSA)",
    "PER": "Liga 1 (PER)",
    "ARG": "Liga Profesional (ARG)",
    "BRA": "Brasileirão Serie A (BRA)",
    "USA": "MLS (USA)",
    "MEX": "Liga MX (MEX)",
    "JPN": "J1 League (JPN)",
    "CHN": "Super League (CHN)",
    "COL": "Liga BetPlay (COL)",
    "CHI": "Primera División (CHI)",
    "ECU": "LigaPro (ECU)",
    "URU": "Primera División (URU)",
    "UCL": "UEFA Champions League",
    "UEL": "UEFA Europa League",
    "UECL": "UEFA Conference League",
    "UEFA": "UEFA Competitions",
    "WC": "FIFA World Cup",
    "EURO": "UEFA Euro",
    "COPA": "CONMEBOL Copa América",
    "WCQ_CONMEBOL": "CONMEBOL World Cup Qualifiers",
}


def format_league_label(code: Any, lang: str = "es") -> str:
    """Translate any raw Lakehouse/API league code (E0, SP1, KSA, PER...) to a clear human label."""
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return "—"
    raw = str(code).strip()
    if not raw or raw in {"—", "-", "nan", "None"}:
        return "—"
    is_en = str(lang).lower().startswith("en")
    if raw.lower() in {"todas", "all", "todas las ligas", "all leagues"}:
        return "All Leagues" if is_en else "Todas las Ligas"
    if raw.upper() in {"TOP-5 EU", "TOP 5 EU", "TOP5"}:
        return "Top-5 European Leagues" if is_en else "Top-5 Ligas Europeas"
    table = LEAGUE_LABELS_EN if is_en else LEAGUE_LABELS_ES
    up = raw.upper()
    if up in table:
        return table[up]
    return raw


def format_peru_datetime(val: Any, lang: str = "es", include_date: bool = True) -> str:
    """Convert any UTC/ISO kickoff timestamp to Peru local time (PET · UTC-5)."""
    if val is None:
        return "—"
    try:
        ts = pd.to_datetime(val, utc=True, errors="coerce")
        if pd.isna(ts):
            return str(val)[:16]
        pet = ts - pd.Timedelta(hours=5)
        is_en = str(lang).lower().startswith("en")
        tz_lbl = "PET (UTC-5)" if is_en else "Hora Perú (UTC-5)"
        if include_date:
            return f"{pet.strftime('%Y-%m-%d %H:%M')} {tz_lbl}"
        return f"{pet.strftime('%H:%M')} PET"
    except Exception:
        return str(val)[:16]


def safe_float(val: Any, default: float = 0.0) -> float:
    """Safely coerce any scalar (None, NaN, pd.NA, category, empty/non-numeric string) to finite float."""
    if val is None or isinstance(val, bool):
        return float(default)
    if isinstance(val, (int, float, np.integer, np.floating)):
        fval = float(val)
        return fval if np.isfinite(fval) else float(default)
    try:
        if pd.isna(val):
            return float(default)
    except Exception:
        pass
    s = str(val).strip()
    if not s or s.lower() in {"nan", "none", "null", "na", "n/a", "-", "—", "--"}:
        return float(default)
    try:
        fval = float(s.replace(",", ""))
        return fval if np.isfinite(fval) else float(default)
    except (ValueError, TypeError):
        return float(default)


def safe_int(val: Any, default: int = 0) -> int:
    """Safely coerce any scalar to int via safe_float without raising ValueError."""
    fval = safe_float(val, default=float(default))
    try:
        return int(round(fval))
    except (ValueError, TypeError, OverflowError):
        return int(default)


_safe_float = safe_float
_safe_int = safe_int


def load_i18n_catalog(lang: str = "es") -> dict[str, Any]:
    """Load and cache compact ES/EN i18n JSON catalog from app/assets/ keyed by file mtime."""
    code = "en" if str(lang).lower().startswith("en") else "es"
    fpath = _ASSETS_DIR / f"i18n_{code}.json"
    if not fpath.exists():
        return {}
    mtime_ns = fpath.stat().st_mtime_ns
    cache_key = (code, mtime_ns)
    if cache_key not in _I18N_CACHE:
        for old_k in [k for k in _I18N_CACHE if k[0] == code]:
            _I18N_CACHE.pop(old_k, None)
        _I18N_CACHE[cache_key] = json.loads(fpath.read_text(encoding="utf-8"))
    return _I18N_CACHE[cache_key]


def tr(key: str, lang: str = "es", default: str | None = None, **kwargs: Any) -> Any:
    """Resolve dot-separated i18n key (e.g. 'v1.hero_title') with optional formatting."""
    cat = load_i18n_catalog(lang)
    cur: Any = cat
    for part in key.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            cur = None
            break
    if cur is None:
        # Fallback to Spanish catalog before default
        if str(lang).lower().startswith("en"):
            cur = load_i18n_catalog("es")
            for part in key.split("."):
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                else:
                    cur = None
                    break
        if cur is None:
            cur = default if default is not None else key
    if isinstance(cur, str) and kwargs:
        try:
            return cur.format(**kwargs)
        except Exception:
            return cur
    return cur


SHARED_CHART_COLORS: dict[str, str] = {
    "home": "#10B981",
    "away": "#3B82F6",
    "model": "#F59E0B",
    "benchmark": "#64748B",
    "danger": "#E11D48",
}

PLOTLY_CONFIG: dict[str, Any] = {
    "displaylogo": False,
    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
}

DARK_THEME: dict[str, str] = {
    "name": "Executive Stadium (Dark)",
    "mode": "dark",
    "bg_main": "#090D16",
    "bg_card": "#131B2E",
    "border": "#23304D",
    "primary": "#10B981",
    "accent": "#F59E0B",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "grid_bg": "rgba(59, 130, 246, 0.06)",
    "grid_line": "rgba(148, 163, 184, 0.16)",
    "table_hover": "#1B2640",
    "badge_bg": "#1B2640",
    **SHARED_CHART_COLORS,
}

LIGHT_THEME: dict[str, str] = {
    "name": "Editorial Pitch (Light)",
    "mode": "light",
    "bg_main": "#F8FAFC",
    "bg_card": "#EFF3F8",
    "border": "#CBD5E1",
    "primary": "#047857",
    "accent": "#2563EB",
    "text_primary": "#0F172A",
    "text_secondary": "#475569",
    "grid_bg": "rgba(15, 23, 42, 0.045)",
    "grid_line": "rgba(15, 23, 42, 0.10)",
    "table_hover": "#E2E8F0",
    "badge_bg": "#E2E8F0",
    **SHARED_CHART_COLORS,
}


def _flat_html(raw: str) -> str:
    """Strip leading indentation from every line so CommonMark never escapes HTML as code."""
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    return "\n".join(lines)


def render_html(raw: str) -> None:
    st.markdown(_flat_html(raw), unsafe_allow_html=True)


def get_theme(dark_mode: bool, lang: str = "es") -> dict[str, str]:
    out = dict(DARK_THEME if dark_mode else LIGHT_THEME)
    out["lang"] = "en" if str(lang).lower().startswith("en") else "es"
    return out


def _resolve_lang(lang: str | None, theme: dict[str, str] | str | None = None) -> str:
    if lang is not None:
        return "en" if str(lang).lower().startswith("en") else "es"
    if isinstance(theme, dict) and "lang" in theme:
        return "en" if str(theme["lang"]).lower().startswith("en") else "es"
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        if get_script_run_ctx() is not None:
            return "en" if str(st.session_state.get("lang", "es")).lower().startswith("en") else "es"
    except Exception:
        pass
    return "es"


def get_palette(dark_mode: bool) -> dict[str, str]:
    """Alias for get_theme()."""
    return get_theme(dark_mode)


def apply_stadium_plotly_layout(
    fig: go.Figure,
    theme: dict[str, str],
    height: int = 400,
    show_legend: bool = True,
) -> go.Figure:
    """Enforce zero-template contrast-safe opaque styling & anti-clipping margins on EVERY Plotly figure."""
    has_h_bar = False
    has_outside_vbar = False
    max_x_cats = 0
    has_y_ticktext = False

    for tr in fig.data:
        if tr.type == "bar":
            orient = getattr(tr, "orientation", None)
            if orient == "h":
                has_h_bar = True
            else:
                if getattr(tr, "textposition", None) == "outside":
                    has_outside_vbar = True
            if getattr(tr, "textposition", None) == "outside":
                tr.cliponaxis = False
        x_vals = getattr(tr, "x", None)
        if x_vals is not None and len(x_vals) > 0:
            first_x = x_vals[0]
            if isinstance(first_x, str):
                max_x_cats = max(max_x_cats, len(set(x_vals)))

    try:
        y_layout_json = fig.layout.yaxis.to_plotly_json() if fig.layout.yaxis else {}
        if isinstance(y_layout_json.get("ticktext"), (list, tuple)) and len(y_layout_json["ticktext"]) >= 5:
            has_y_ticktext = True
    except Exception:
        pass

    margin_l = 148 if (has_h_bar or has_y_ticktext) else 60
    margin_t = 62 if (show_legend or has_outside_vbar) else 34
    margin_b = 82 if max_x_cats > 15 else 58
    margin_r = 36

    fig.update_layout(
        template="none",
        height=height,
        paper_bgcolor=theme["bg_main"],
        plot_bgcolor=theme["bg_card"],
        font={
            "family": "Inter, Segoe UI, system-ui, sans-serif",
            "color": theme["text_primary"],
            "size": 12,
        },
        margin={"l": margin_l, "r": margin_r, "t": margin_t, "b": margin_b},
        showlegend=show_legend,
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.03,
            "xanchor": "left",
            "x": 0.0,
            "bgcolor": theme["bg_main"],
            "font": {"color": theme["text_primary"], "size": 12},
        },
        modebar={
            "bgcolor": theme["bg_card"],
            "color": theme["text_secondary"],
            "activecolor": theme["primary"],
        },
        hoverlabel={
            "bgcolor": theme["bg_card"],
            "bordercolor": theme["border"],
            "font": {"color": theme["text_primary"], "size": 12},
        },
        coloraxis_colorbar={
            "tickfont": {"color": theme["text_secondary"]},
            "title": {"font": {"color": theme["text_primary"]}},
        },
    )

    x_upd: dict[str, Any] = {
        "automargin": True,
        "title_standoff": 16,
        "tickfont": {"color": theme["text_secondary"]},
        "title_font": {"color": theme["text_primary"]},
        "gridcolor": theme["grid_line"],
        "linecolor": theme["border"],
        "zerolinecolor": theme["border"],
    }
    if max_x_cats > 15:
        x_upd["tickangle"] = -45
        x_upd["nticks"] = 12
    fig.update_xaxes(**x_upd)

    fig.update_yaxes(
        automargin=True,
        title_standoff=16,
        tickfont={"color": theme["text_secondary"]},
        title_font={"color": theme["text_primary"]},
        gridcolor=theme["grid_line"],
        linecolor=theme["border"],
        zerolinecolor=theme["border"],
    )

    # Enforce active theme font color on all annotations
    if fig.layout.annotations:
        for ann in fig.layout.annotations:
            ann.font = {
                "color": theme["text_primary"],
                "size": ann.font.size if ann.font and ann.font.size else 11,
            }

    # Enforce active theme colors on bar labels, colorbars, polar, 3D scene, and ternary charts
    has_polar = False
    has_scene = False
    has_ternary = False
    for tr in fig.data:
        if tr.type == "bar":
            tr.textfont = {"color": theme["text_primary"], "size": 11}
        elif tr.type in ("scatterpolar", "barpolar"):
            has_polar = True
        elif tr.type in ("scatter3d", "surface"):
            has_scene = True
            if tr.type == "surface":
                tr.colorbar = {
                    **(tr.colorbar.to_plotly_json() if tr.colorbar else {}),
                    "tickfont": {"color": theme["text_secondary"]},
                    "title": {
                        "text": (
                            tr.colorbar.title.text
                            if tr.colorbar and tr.colorbar.title and tr.colorbar.title.text
                            else "xG"
                        ),
                        "font": {"color": theme["text_primary"]},
                    },
                }
        elif tr.type == "scatterternary":
            has_ternary = True
        elif tr.type in ("heatmap", "histogram2dcontour"):
            tr.colorbar = {
                **(tr.colorbar.to_plotly_json() if tr.colorbar else {}),
                "tickfont": {"color": theme["text_secondary"]},
                "title": {
                    "text": (
                        tr.colorbar.title.text
                        if tr.colorbar and tr.colorbar.title and tr.colorbar.title.text
                        else "Prob. (%)"
                    ),
                    "font": {"color": theme["text_primary"]},
                },
            }

    if has_polar:
        fig.update_layout(
            polar={
                "bgcolor": theme["bg_card"],
                "radialaxis": {
                    "visible": True,
                    "range": [0, 100],
                    "tickfont": {"color": theme["text_secondary"], "size": 10},
                    "gridcolor": theme["grid_line"],
                    "linecolor": theme["border"],
                },
                "angularaxis": {
                    "tickfont": {"color": theme["text_primary"], "size": 11},
                    "gridcolor": theme["grid_line"],
                    "linecolor": theme["border"],
                },
            }
        )

    if has_scene:
        existing_scene = fig.layout.scene.to_plotly_json() if fig.layout.scene else {}
        scene_axis_base = {
            "backgroundcolor": theme["bg_card"],
            "gridcolor": theme["grid_line"],
            "linecolor": theme["border"],
            "zerolinecolor": theme["border"],
            "showbackground": True,
            "tickfont": {"color": theme["text_secondary"], "size": 10},
        }
        updated_scene: dict[str, Any] = {**existing_scene, "bgcolor": theme["bg_main"]}
        for ax_name in ("xaxis", "yaxis", "zaxis"):
            prev_ax = existing_scene.get(ax_name, {}) if isinstance(existing_scene.get(ax_name), dict) else {}
            prev_title = prev_ax.get("title", {})
            if isinstance(prev_title, str):
                title_obj: dict[str, Any] = {"text": prev_title, "font": {"color": theme["text_primary"], "size": 11}}
            elif isinstance(prev_title, dict):
                title_obj = {**prev_title, "font": {"color": theme["text_primary"], "size": 11}}
            else:
                title_obj = {"font": {"color": theme["text_primary"], "size": 11}}
            updated_scene[ax_name] = {**prev_ax, **scene_axis_base, "title": title_obj}
        fig.update_layout(scene=updated_scene)

    if has_ternary:
        existing_tern = fig.layout.ternary.to_plotly_json() if fig.layout.ternary else {}
        tern_base = {
            "gridcolor": theme["grid_line"],
            "linecolor": theme["border"],
            "tickfont": {"color": theme["text_secondary"], "size": 10},
        }
        updated_tern: dict[str, Any] = {**existing_tern, "bgcolor": theme["bg_card"]}
        for ax_name in ("aaxis", "baxis", "caxis"):
            prev_ax = existing_tern.get(ax_name, {}) if isinstance(existing_tern.get(ax_name), dict) else {}
            prev_title = prev_ax.get("title", {})
            if isinstance(prev_title, str):
                title_obj = {"text": prev_title, "font": {"color": theme["text_primary"], "size": 11}}
            elif isinstance(prev_title, dict):
                title_obj = {**prev_title, "font": {"color": theme["text_primary"], "size": 11}}
            else:
                title_obj = {"font": {"color": theme["text_primary"], "size": 11}}
            updated_tern[ax_name] = {**prev_ax, **tern_base, "title": title_obj}
        fig.update_layout(ternary=updated_tern)

    return fig


def build_blueprint_css(theme: dict[str, str]) -> str:
    """Generate complete flat CSS string for the active Executive Stadium / Editorial Pitch theme."""
    bg_main = theme["bg_main"]
    bg_card = theme["bg_card"]
    border = theme["border"]
    primary = theme["primary"]
    accent = theme["accent"]
    text_primary = theme["text_primary"]
    text_secondary = theme["text_secondary"]
    grid_bg = theme["grid_bg"]
    table_hover = theme["table_hover"]
    badge_bg = theme["badge_bg"]
    is_light = theme.get("mode") == "light"
    select_bg = "#FFFFFF" if is_light else bg_card
    select_hover = "#EFF3F8" if is_light else table_hover

    raw_css = f"""
    <style>
    .stApp {{
        background-color: {bg_main} !important;
        background-image:
            linear-gradient({grid_bg} 1px, transparent 1px),
            linear-gradient(90deg, {grid_bg} 1px, transparent 1px);
        background-size: 28px 28px;
        color: {text_primary} !important;
    }}
    [data-testid="stHeader"] {{
        background-color: {bg_main} !important;
        border-bottom: 1px solid {border};
    }}
    [data-testid="stHeader"] button,
    [data-testid="stHeader"] svg,
    [data-testid="stToolbar"] button,
    [data-testid="stToolbar"] svg {{
        color: {text_primary} !important;
        fill: {text_primary} !important;
    }}
    [data-testid="stSidebar"] {{
        background-color: {bg_card} !important;
        border-right: 1px solid {border} !important;
    }}
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] div {{
        color: {text_primary};
    }}
    .stMarkdown,
    .stMarkdown p,
    .stMarkdown li,
    .stMarkdown h1,
    .stMarkdown h2,
    .stMarkdown h3,
    .stMarkdown h4,
    .stMarkdown strong {{
        color: {text_primary};
    }}
    [data-testid="stCaptionContainer"] p {{
        color: {text_secondary} !important;
    }}
    [data-testid="stSidebar"] button {{
        background-color: {bg_main} !important;
        border: 1.5px solid {border} !important;
        color: {text_primary} !important;
        font-weight: 600 !important;
    }}
    .stButton > button,
    [data-testid="stDownloadButton"] button {{
        background-color: {bg_card} !important;
        border: 1.5px solid {border} !important;
        color: {text_primary} !important;
        font-weight: 600 !important;
    }}
    [data-testid="stSidebar"] button:hover,
    .stButton > button:hover,
    [data-testid="stDownloadButton"] button:hover {{
        border-color: {primary} !important;
        color: {primary} !important;
    }}
    [data-testid="stWidgetLabel"] label,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stRadio"] label,
    [data-testid="stRadio"] p {{
        color: {text_primary} !important;
    }}
    [data-testid="stSelectbox"] [data-baseweb="select"],
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stSelectbox"] [data-baseweb="select"] > div > div,
    [data-testid="stMultiSelect"] [data-baseweb="select"],
    [data-testid="stMultiSelect"] [data-baseweb="select"] > div,
    [data-testid="stMultiSelect"] [data-baseweb="select"] > div > div,
    [data-baseweb="select"] > div {{
        background-color: {select_bg} !important;
        border-color: {border} !important;
        color: {text_primary} !important;
    }}
    [data-baseweb="select"] input,
    [data-baseweb="select"] span,
    [data-baseweb="select"] div,
    [data-baseweb="select"] svg {{
        color: {text_primary} !important;
        fill: {text_primary} !important;
        -webkit-text-fill-color: {text_primary} !important;
    }}
    [data-baseweb="popover"],
    [data-baseweb="popover"] > div,
    [data-baseweb="menu"],
    [data-baseweb="menu"] > div,
    [role="listbox"],
    [role="listbox"] ul,
    ul[role="listbox"] {{
        background-color: {select_bg} !important;
        color: {text_primary} !important;
        border: 1px solid {border} !important;
    }}
    [role="option"],
    [role="option"] div,
    [role="option"] span,
    li[role="option"] {{
        background-color: {select_bg} !important;
        color: {text_primary} !important;
    }}
    [role="option"]:hover,
    [role="option"]:hover div,
    [role="option"]:hover span,
    [role="option"][aria-selected="true"],
    [role="option"][aria-selected="true"] div,
    [role="option"][aria-selected="true"] span {{
        background-color: {select_hover} !important;
        color: {primary} !important;
    }}
    [data-baseweb="tag"] {{
        background-color: {badge_bg} !important;
        border: 1px solid {border} !important;
        color: {text_primary} !important;
    }}
    [data-baseweb="tag"] span,
    [data-baseweb="tag"] svg {{
        color: {text_primary} !important;
        fill: {text_primary} !important;
    }}
    [data-baseweb="tab-list"] {{
        border-bottom: 1px solid {border} !important;
        background-color: transparent !important;
    }}
    [data-baseweb="tab-list"] button[role="tab"] {{
        color: {text_secondary} !important;
        background-color: transparent !important;
        border-bottom: 2px solid transparent !important;
    }}
    [data-baseweb="tab-list"] button[role="tab"][aria-selected="true"] {{
        color: {accent} !important;
        border-bottom: 2.5px solid {accent} !important;
        font-weight: 700 !important;
    }}
    code,
    .stMarkdown code,
    [data-testid="stCaptionContainer"] code {{
        background-color: {bg_card} !important;
        border: 1px solid {border} !important;
        color: {primary} !important;
        padding: 0.1rem 0.35rem;
        border-radius: 5px;
    }}
    [data-testid="stExpander"] {{
        background-color: {bg_card} !important;
        border: 1px solid {border} !important;
        border-radius: 10px;
    }}
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p,
    [data-testid="stExpander"] summary svg {{
        color: {text_primary} !important;
        fill: {text_primary} !important;
    }}
    .bp-hero {{
        background: {bg_card};
        border: 1px solid {border};
        border-left: 5px solid {primary};
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.15rem;
    }}
    .bp-hero-title {{
        font-size: 1.52rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: {text_primary};
        margin: 0 0 0.35rem 0;
    }}
    .bp-hero-sub {{
        font-size: 0.95rem;
        color: {text_secondary};
        margin: 0 0 0.7rem 0;
        line-height: 1.48;
    }}
    .bp-badge-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }}
    .bp-badge {{
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background: {badge_bg};
        border: 1px solid {border};
        color: {text_primary};
    }}
    .bp-kpi {{
        background: {bg_card};
        border: 1px solid {border};
        border-top: 3px solid {primary};
        border-radius: 10px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.6rem;
        text-align: center;
    }}
    .bp-kpi-label {{
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: {text_secondary};
        font-weight: 700;
        margin-bottom: 0.25rem;
    }}
    .bp-kpi-val {{
        font-size: 1.52rem;
        font-weight: 800;
        color: {text_primary};
        line-height: 1.15;
        font-variant-numeric: tabular-nums;
    }}
    .bp-num {{
        font-variant-numeric: tabular-nums;
    }}
    .bp-pick-card {{
        background-color: {bg_card};
        background: linear-gradient(118deg, color-mix(in srgb, {accent} 8%, {bg_card}), {bg_card});
        border: 1px solid {border};
        border-radius: 10px;
        padding: 0.72rem 0.9rem;
        margin-bottom: 0.5rem;
        font-variant-numeric: tabular-nums;
    }}
    .bp-pick-card-primary {{
        background-color: {bg_card};
        background: linear-gradient(118deg, color-mix(in srgb, {primary} 10%, {bg_card}), {bg_card});
        border: 1.5px solid {primary};
        border-radius: 10px;
        padding: 0.78rem 0.95rem;
        margin-bottom: 0.55rem;
        font-variant-numeric: tabular-nums;
    }}
    .bp-origin-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.38rem;
        padding: 0.18rem 0.58rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        background: {badge_bg};
        border: 1px solid {border};
        color: {text_primary};
    }}
    .bp-origin-dot {{
        width: 6px;
        height: 6px;
        border-radius: 50%;
        display: inline-block;
        flex-shrink: 0;
    }}
    .bp-cert-wrap {{
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.18rem 0.58rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        background: {badge_bg};
        border: 1px solid {border};
        color: {text_primary};
        font-variant-numeric: tabular-nums;
    }}
    .bp-cert-bars {{
        display: inline-flex;
        align-items: flex-end;
        gap: 2px;
        height: 13px;
    }}
    .bp-cert-bar {{
        width: 3px;
        border-radius: 1px;
        display: inline-block;
    }}
    .bp-sbar-wrap {{
        margin: 0.35rem 0 0.5rem 0;
        font-variant-numeric: tabular-nums;
    }}
    .bp-sbar-head {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.4rem;
        font-size: 0.77rem;
        margin-bottom: 0.22rem;
        color: {text_secondary};
    }}
    .bp-sbar-title {{
        font-weight: 700;
        color: {text_primary};
    }}
    .bp-sbar-track {{
        display: flex;
        width: 100%;
        height: 7px;
        border-radius: 999px;
        overflow: hidden;
        background: {badge_bg};
        border: 1px solid {border};
    }}
    .bp-form-row {{
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        flex-wrap: wrap;
    }}
    .bp-form-dot {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 24px;
        height: 24px;
        border-radius: 50%;
        font-size: 0.72rem;
        font-weight: 800;
        color: {bg_main};
        font-variant-numeric: tabular-nums;
        cursor: help;
    }}
    .bp-form-dir {{
        font-size: 0.72rem;
        color: {text_secondary};
        margin-left: 0.25rem;
    }}
    tr.bp-row-dim td {{
        opacity: 0.48;
    }}
    tr.bp-row-hi td {{
        background: color-mix(in srgb, {primary} 12%, {bg_card});
        font-weight: 700;
        color: {text_primary};
    }}
    tr.bp-row-hi td:first-child {{
        border-left: 3px solid {primary};
    }}
    .bp-kpi-delta {{
        font-size: 0.8rem;
        color: {text_secondary};
        margin-top: 0.25rem;
    }}
    .bp-chart-header {{
        margin: 0.35rem 0 0.45rem 0;
        padding-bottom: 0.35rem;
        border-bottom: 1px solid {border};
    }}
    .bp-chart-kicker {{
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: {primary};
        margin-bottom: 0.15rem;
    }}
    .bp-chart-title {{
        font-size: 1.12rem;
        font-weight: 800;
        color: {text_primary};
        margin: 0;
        line-height: 1.3;
    }}
    .bp-chart-sub {{
        font-size: 0.86rem;
        color: {text_secondary};
        margin: 0.2rem 0 0 0;
    }}
    .bp-table-wrap {{
        width: 100%;
        overflow-x: auto;
        background: {bg_card};
        border: 1px solid {border};
        border-radius: 10px;
        margin: 0.4rem 0 0.35rem 0;
    }}
    table.bp-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.85rem;
        color: {text_primary};
    }}
    table.bp-table thead th {{
        background: {bg_main};
        color: {text_primary};
        font-weight: 700;
        text-align: center !important;
        padding: 0.6rem 0.65rem;
        border-bottom: 2px solid {border};
        white-space: nowrap;
    }}
    table.bp-table tbody td {{
        text-align: center !important;
        padding: 0.5rem 0.65rem;
        border-bottom: 1px solid {border};
        color: {text_primary};
        font-variant-numeric: tabular-nums;
    }}
    table.bp-table tbody tr:hover {{
        background: {table_hover};
    }}
    .bp-legend {{
        background: {bg_card};
        border: 1px dashed {border};
        border-radius: 8px;
        padding: 0.65rem 0.9rem;
        margin: 0.25rem 0 1rem 0;
        font-size: 0.82rem;
        color: {text_secondary};
        line-height: 1.5;
    }}
    .bp-legend strong {{
        color: {text_primary};
    }}
    .bp-callout {{
        background: {bg_card};
        border: 1px solid {border};
        border-left: 4px solid {primary};
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin: 0.6rem 0 1rem 0;
        font-size: 0.9rem;
        line-height: 1.5;
        color: {text_primary};
    }}
    .bp-chart-guide {{
        background: {bg_card};
        border: 1px solid {border};
        border-left: 4px solid {accent};
        border-radius: 10px;
        padding: 0.72rem 0.95rem;
        margin: 0.15rem 0 0.95rem 0;
        font-size: 0.84rem;
        line-height: 1.48;
        color: {text_primary};
    }}
    .bp-cg-row {{
        margin: 0.22rem 0;
        color: {text_secondary};
    }}
    .bp-cg-row strong {{
        color: {text_primary};
        font-weight: 700;
    }}
    .bp-footer {{
        background: {bg_card};
        border: 1px solid {border};
        border-radius: 10px;
        padding: 0.9rem 1.2rem;
        margin-top: 1.5rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.6rem;
        font-size: 0.84rem;
        color: {text_secondary};
    }}
    .bp-footer strong {{
        color: {text_primary};
    }}
    :fullscreen,
    :-webkit-full-screen,
    ::backdrop,
    ::-webkit-backdrop,
    [data-testid="stFullScreenFrame"]:fullscreen,
    [data-testid="stFullScreenFrame"]:-webkit-full-screen,
    [data-testid="stFullScreenFrame"][class*="fullScreen"] {{
        background-color: {bg_main} !important;
        color: {text_primary} !important;
    }}
    [data-testid="stFullScreenFrame"]:fullscreen button,
    [data-testid="stFullScreenFrame"]:fullscreen button svg,
    [data-testid="stFullScreenFrame"][class*="fullScreen"] button,
    [data-testid="stFullScreenFrame"][class*="fullScreen"] button svg {{
        background-color: {bg_card} !important;
        color: {text_primary} !important;
        fill: {text_primary} !important;
    }}
    [data-testid="stElementToolbar"],
    [data-testid="stElementToolbarButton"],
    [data-testid="StyledFullScreenButton"] {{
        background-color: {bg_card} !important;
        border: 1px solid {border} !important;
        color: {text_primary} !important;
        border-radius: 6px !important;
    }}
    [data-testid="stElementToolbar"] button,
    [data-testid="stElementToolbar"] svg,
    [data-testid="StyledFullScreenButton"] svg {{
        color: {text_primary} !important;
        fill: {text_primary} !important;
    }}
    .modebar,
    .modebar-group {{
        background-color: {bg_card} !important;
        border: 1px solid {border} !important;
        border-radius: 6px !important;
    }}
    .modebar-btn path {{
        fill: {text_secondary} !important;
    }}
    .modebar-btn:hover path,
    .modebar-btn.active path {{
        fill: {primary} !important;
    }}
    </style>
    """
    return _flat_html(raw_css)


def inject_blueprint_css(theme: dict[str, str] | bool) -> str:
    """Inject dual-theme CSS and return the flat CSS string for automated inspection."""
    resolved = get_theme(theme) if isinstance(theme, bool) else theme
    css = build_blueprint_css(resolved)
    st.markdown(css, unsafe_allow_html=True)
    return css


def render_hero_banner(title: str, subtitle: str, badges: list[str], theme: dict[str, str]) -> None:
    _ = theme
    badges_html = "".join(f'<span class="bp-badge">{html.escape(b)}</span>' for b in badges)
    block = f"""
    <div class="bp-hero">
    <div class="bp-hero-title">{html.escape(title)}</div>
    <div class="bp-hero-sub">{html.escape(subtitle)}</div>
    <div class="bp-badge-row">{badges_html}</div>
    </div>
    """
    render_html(block)


def render_kpi_card(
    label: str,
    value: str,
    delta: str | None = None,
    accent: str = "primary",
    tooltip: str = "",
    theme: dict[str, str] | None = None,
) -> None:
    th = theme or DARK_THEME
    accent_color = th.get(accent, th["primary"])
    title_attr = f' title="{html.escape(tooltip)}"' if tooltip else ""
    delta_html = f'<div class="bp-kpi-delta">{html.escape(delta)}</div>' if delta else ""
    block = f"""
    <div class="bp-kpi" style="border-top-color: {accent_color};"{title_attr}>
    <div class="bp-kpi-label">{html.escape(label)}</div>
    <div class="bp-kpi-val">{html.escape(value)}</div>
    {delta_html}
    </div>
    """
    render_html(block)


def render_chart_header(
    conclusion_title: str,
    subtitle: str = "",
    kicker: str = "",
    theme: dict[str, str] | None = None,
) -> None:
    _ = theme
    kicker_html = f'<div class="bp-chart-kicker">{html.escape(kicker)}</div>' if kicker else ""
    sub_html = f'<div class="bp-chart-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    block = f"""
    <div class="bp-chart-header">
    {kicker_html}
    <div class="bp-chart-title">{html.escape(conclusion_title)}</div>
    {sub_html}
    </div>
    """
    render_html(block)


def render_chart_guide(
    why_chart: str,
    what_it_does: str,
    key_finding: str,
    theme: dict[str, str] | str | None = None,
    lang: str | None = None,
    simple_md: str | None = None,
    tech_md: str | None = None,
    latex_formula: str | None = None,
    code_snippet: str | None = None,
) -> None:
    """Render a compact, collapsible st.expander(expanded=False) guide & optional math explainer below every chart."""
    if isinstance(theme, str):
        th = DARK_THEME if theme.lower().startswith("dark") else LIGHT_THEME
    elif isinstance(theme, dict):
        th = theme
    else:
        th = DARK_THEME
    active_lang = _resolve_lang(lang, th)
    accent = th.get("accent", th["primary"])
    lbl_why = tr("ui.why_chart", active_lang, "🎯 ¿Por qué elegimos esta gráfica?")
    lbl_what = tr("ui.what_it_does", active_lang, "⚙️ ¿Qué hace y cómo leerla?")
    lbl_find = tr("ui.key_finding", active_lang, "💡 ¿Qué descubrimos aquí?")
    exp_lbl = tr(
        "ui.chart_guide_expander",
        active_lang,
        "ℹ️ Guía de lectura, hallazgo y lógica matemática",
    )
    block = f"""
    <div class="bp-chart-guide" style="border-left-color: {accent};">
    <div class="bp-cg-row"><strong>{html.escape(lbl_why)}</strong> {html.escape(why_chart)}</div>
    <div class="bp-cg-row"><strong>{html.escape(lbl_what)}</strong> {html.escape(what_it_does)}</div>
    <div class="bp-cg-row"><strong>{html.escape(lbl_find)}</strong> {html.escape(key_finding)}</div>
    </div>
    """
    with st.expander(exp_lbl, expanded=False):
        render_html(block)
        if simple_md or tech_md or latex_formula or code_snippet:
            tab_simple, tab_tech = st.tabs([
                tr("ui.tab_simple", active_lang, "💡 ¿Qué significa en simple?"),
                tr("ui.tab_tech", active_lang, "📐 Lógica Matemática y Técnica"),
            ])
            with tab_simple:
                st.markdown(simple_md or key_finding)
            with tab_tech:
                if tech_md:
                    st.markdown(tech_md)
                if latex_formula:
                    st.latex(latex_formula)
                if code_snippet:
                    st.code(code_snippet, language="python")


def render_callout_box(
    title: str,
    body: str,
    tone: str = "primary",
    theme: dict[str, str] | None = None,
) -> None:
    th = theme or DARK_THEME
    color = th.get(tone, th["primary"])
    block = f"""
    <div class="bp-callout" style="border-left-color: {color};">
    <strong>{html.escape(title)}</strong><br/>
    {html.escape(body)}
    </div>
    """
    render_html(block)


def render_dual_explainer(
    simple_md: str,
    tech_md: str,
    latex_formula: str | None = None,
    code_snippet: str | None = None,
    lang: str | None = None,
) -> None:
    """Compact collapsible Simple vs. Technical explainer accordion (expanded=False)."""
    active_lang = _resolve_lang(lang)
    exp_lbl = tr(
        "ui.dual_explainer_expander",
        active_lang,
        "📘 Explicación simple y lógica matemática",
    )
    with st.expander(exp_lbl, expanded=False):
        tab_simple, tab_tech = st.tabs([
            tr("ui.tab_simple", active_lang, "💡 ¿Qué significa en simple?"),
            tr("ui.tab_tech", active_lang, "📐 Lógica Matemática y Técnica"),
        ])
        with tab_simple:
            st.markdown(simple_md)
        with tab_tech:
            st.markdown(tech_md)
            if latex_formula:
                st.latex(latex_formula)
            if code_snippet:
                st.code(code_snippet, language="python")


_INT_COL_HINTS = (
    "#",
    "pos",
    "rank",
    "pj",
    "mp",
    "min",
    "goles",
    "goals",
    "asist.",
    "assists",
    "elo",
    "temporadas",
    "seasons",
    "partidos",
    "matches",
    "muestras",
    "racha",
    "años élite",
    "pts reales",
    "npg+a",
    "g+a",
    "socios",
)

_ONE_DEC_COL_HINTS = (
    "%",
    "pct",
    "prob",
    "edad",
    "age",
    "retención",
    "retention",
    "disponib",
    "availab",
    "proy.",
    "proj.",
    "pts esperados",
    "exp. pts",
    "consistencia",
    "consistency",
    "adaptab",
    "cuota top",
    "share",
)


def _format_table_cell_value(col_name: str, val: Any) -> str:
    """Format any numeric value strictly with zero float32 precision artifacts."""
    if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)):
        return "—"
    if isinstance(val, (bool, np.bool_)):
        return "✓" if bool(val) else "✗"
    col_low = str(col_name).strip().lower()
    if isinstance(val, (int, np.integer)):
        return f"{int(val)}"
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if not np.isfinite(fval):
            return "—"
        if any(h == col_low or h in col_low for h in ("log-loss", "log_loss", "logloss")):
            return f"{fval:.3f}"
        if any(col_low == h or col_low.startswith(h + " ") or (" " + h) in col_low for h in _INT_COL_HINTS) and abs(fval - round(fval)) < 1e-4:
            return f"{int(round(fval))}"
        if any(h in col_low for h in _ONE_DEC_COL_HINTS):
            return f"{fval:.1f}"
        return f"{fval:.2f}"
    return str(val)


def render_centered_table(
    df: pd.DataFrame,
    max_chars: int = 38,
    download_filename: str | None = None,
    download_key: str | None = None,
    theme: dict[str, str] | None = None,
    lang: str | None = None,
) -> None:
    """Render a 100% centered HTML table with strict numeric formatting + utf-8-sig CSV download."""
    active_lang = _resolve_lang(lang, theme)
    if df.empty:
        st.info(tr("ui.no_records", active_lang, "No hay registros disponibles para los filtros seleccionados."))
        return

    cols = [str(col) for col in df.columns]
    ths = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    row_chunks: list[str] = []
    for row in df.itertuples(index=False, name=None):
        tds = []
        for col_name, val in zip(cols, row):
            if pd.isna(val):
                cell = "—"
            else:
                text = _format_table_cell_value(col_name, val)
                if len(text) > max_chars:
                    short = text[: max_chars - 1].rstrip() + "…"
                    cell = f'<span title="{html.escape(text)}">{html.escape(short)}</span>'
                else:
                    cell = html.escape(text)
            tds.append(f"<td>{cell}</td>")
        row_chunks.append("<tr>" + "".join(tds) + "</tr>")

    table_html = (
        '<div class="bp-table-wrap">'
        '<table class="bp-table">'
        f"<thead><tr>{ths}</tr></thead>"
        f"<tbody>{''.join(row_chunks)}</tbody>"
        "</table></div>"
    )
    render_html(table_html)

    if download_filename:
        csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label=tr("ui.download_csv", active_lang, f"⬇️ Descargar CSV ({download_filename})", filename=download_filename),
            data=csv_bytes,
            file_name=download_filename,
            mime="text/csv",
            key=download_key or f"dl_{download_filename}",
        )


def render_table_legend(
    items: list[tuple[str, str]],
    theme: dict[str, str] | None = None,
    lang: str | None = None,
) -> None:
    """Plain-language glossary below every table explaining each column and its unit."""
    active_lang = _resolve_lang(lang, theme)
    parts = [f"<strong>{html.escape(col)}:</strong> {html.escape(desc)}" for col, desc in items]
    lbl = tr("ui.table_legend", active_lang, "Leyenda de columnas:")
    block = f'<div class="bp-legend"><strong>{html.escape(lbl)}</strong> ' + " · ".join(parts) + "</div>"
    render_html(block)


def add_top5_outlier_labels(
    fig: go.Figure,
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    label_col: str,
    theme: dict[str, str],
    max_labels: int = 5,
    position_col: str | None = None,
    minutes_col: str = "minutes",
    min_minutes: int = 1800,
    min_league_pct: float = 0.55,
) -> go.Figure:
    """Annotate strictly the top-N statistical outliers within consolidated volume & position."""
    keep_cols = [x_col, y_col, label_col]
    has_min = minutes_col in df.columns
    has_pos = bool(position_col and position_col in df.columns)
    if has_min:
        keep_cols.append(minutes_col)
    if has_pos and position_col is not None:
        keep_cols.append(position_col)
    sub = df[keep_cols].dropna(subset=[x_col, y_col, label_col]).copy()
    if len(sub) == 0:
        return fig

    if has_min:
        mins = pd.to_numeric(sub[minutes_col], errors="coerce").fillna(0.0)
        max_m = float(mins.max()) if len(mins) > 0 else 0.0
        if max_m > 0:
            thr = max(float(min_minutes), min_league_pct * max_m) if max_m >= float(min_minutes) else min_league_pct * max_m
            filtered = sub[mins >= thr]
            if len(filtered) >= max_labels:
                sub = filtered.copy()

    if has_pos and position_col is not None and sub[position_col].nunique() > 1:
        dists = []
        for _, grp in sub.groupby(position_col, observed=True):
            xv = grp[x_col].astype(float)
            yv = grp[y_col].astype(float)
            zx = (xv - xv.mean()) / max(float(xv.std()), 1e-6)
            zy = (yv - yv.mean()) / max(float(yv.std()), 1e-6)
            g2 = grp.copy()
            g2["_dist"] = np.hypot(zx, zy)
            dists.append(g2)
        sub = pd.concat(dists, ignore_index=True)
    else:
        xv = sub[x_col].astype(float)
        yv = sub[y_col].astype(float)
        zx = (xv - xv.mean()) / max(float(xv.std()), 1e-6)
        zy = (yv - yv.mean()) / max(float(yv.std()), 1e-6)
        sub["_dist"] = np.hypot(zx, zy)

    outliers = sub.sort_values("_dist", ascending=False).drop_duplicates(subset=[label_col]).head(max_labels)
    for row in outliers.itertuples(index=False):
        fig.add_annotation(
            x=float(getattr(row, x_col)),
            y=float(getattr(row, y_col)),
            text=str(getattr(row, label_col)),
            showarrow=True,
            arrowhead=1,
            arrowsize=0.8,
            arrowcolor=theme["text_secondary"],
            ax=14,
            ay=-18,
            font={"color": theme["text_primary"], "size": 10},
            bgcolor=theme["bg_card"],
            bordercolor=theme["border"],
            borderwidth=1,
            borderpad=2,
        )
    return fig


def render_price_origin_badge(
    origin: str,
    lang: str = "es",
    theme: dict[str, str] | None = None,
    return_html: bool = False,
) -> str:
    """Render a compact 6px-dot badge indicating price/odds provenance."""
    th = theme or DARK_THEME
    active_lang = _resolve_lang(lang, th)
    key = str(origin or "unavailable").strip().lower()
    if key == "market_real":
        dot_color = th["primary"]
        label = tr("ui.origin_market_real", active_lang, "Consenso mercado")
        tip = tr("ui.origin_market_real_tip", active_lang, "Cuota real de mercado promedio sin margen de casa.")
    elif key == "model_fair":
        dot_color = th["accent"]
        label = tr("ui.origin_model_fair", active_lang, "Cuota justa modelo")
        tip = tr("ui.origin_model_fair_tip", active_lang, "Cuota implícita justa 1/P derivada del modelo calibrado.")
    else:
        dot_color = th["benchmark"]
        label = tr("ui.origin_unavailable", active_lang, "Sin cuota activa")
        tip = tr("ui.origin_unavailable_tip", active_lang, "No hay cuota de mercado activa disponible para este partido.")

    snippet = _flat_html(
        f"""
        <span class="bp-origin-badge" title="{html.escape(str(tip))}">
        <span class="bp-origin-dot" style="background:{dot_color};"></span>
        <span>{html.escape(str(label))}</span>
        </span>
        """
    )
    if return_html:
        return snippet
    render_html(snippet)
    return snippet


def render_certainty_meter(
    entropy_norm: float,
    lang: str = "es",
    theme: dict[str, str] | None = None,
    return_html: bool = False,
) -> str:
    """Render 3 ascending CSS bars for model certainty (1 - normalized Shannon entropy).

    Thresholds calibrated against empirical 2024-2026 test_predictions distribution
    (mean Entropy = 0.920, q75 certainty = 0.092, q90 certainty = 0.219):
      - High (>= 0.20): ~top 11% clearest favorites (3 lit bars)
      - Medium (0.08 - 0.20): ~20% moderate favorites (2 lit bars)
      - Low (< 0.08): ~69% tight/balanced matches (1 lit bar)
    """
    th = theme or DARK_THEME
    active_lang = _resolve_lang(lang, th)
    ent = safe_float(entropy_norm, default=float("nan"))
    if not np.isfinite(ent):
        cert = 0.0
        level_bars = 1
        lvl_lbl = tr("ui.cert_low", active_lang, "Certidumbre baja")
        lit_color = th["benchmark"]
        cert_pct_str = "—"
    else:
        ent = float(np.clip(ent, 0.0, 1.0))
        cert = 1.0 - ent
        cert_pct_str = f"{cert * 100.0:.0f}%"
        if cert >= 0.20:
            level_bars = 3
            lvl_lbl = tr("ui.cert_high", active_lang, "Certidumbre alta")
            lit_color = th["primary"]
        elif cert >= 0.08:
            level_bars = 2
            lvl_lbl = tr("ui.cert_med", active_lang, "Certidumbre media")
            lit_color = th["accent"]
        else:
            level_bars = 1
            lvl_lbl = tr("ui.cert_low", active_lang, "Certidumbre baja")
            lit_color = th["benchmark"]

    dim_color = th["border"]
    heights = (5, 9, 13)
    bars_html = "".join(
        f'<span class="bp-cert-bar" style="height:{h}px;background:{lit_color if idx < level_bars else dim_color};"></span>'
        for idx, h in enumerate(heights)
    )
    tip = tr(
        "ui.cert_tooltip",
        active_lang,
        "Certidumbre = 1 − Entropía normalizada (0–100%). Alta ≥ 20% (top ~11% favoritos claros), Media 8–20%, Baja < 8% (partido parejo; media histórica test = 8%).",
    )
    snippet = _flat_html(
        f"""
        <span class="bp-cert-wrap" title="{html.escape(str(tip))}">
        <span class="bp-cert-bars">{bars_html}</span>
        <span>{html.escape(str(lvl_lbl))} ({html.escape(cert_pct_str)})</span>
        </span>
        """
    )
    if return_html:
        return snippet
    render_html(snippet)
    return snippet


def render_stacked_prob_bar(
    probs_1x2: list[float] | tuple[float, float, float] | np.ndarray,
    labels: list[str] | tuple[str, str, str],
    title_left: str,
    tone_palette: list[str] | tuple[str, str, str] | None = None,
    theme: dict[str, str] | None = None,
    return_html: bool = False,
) -> str:
    """Render a compact 100% horizontal stacked probability bar (CSS/HTML, tabular-nums)."""
    th = theme or DARK_THEME
    colors = list(tone_palette) if tone_palette is not None else [th["home"], th["model"], th["away"]]
    vals = np.asarray(probs_1x2, dtype=np.float64)
    if vals.size != 3 or not np.all(np.isfinite(vals)) or float(np.sum(vals)) <= 0.0:
        return ""
    p = np.clip(vals, 0.0, None)
    p = p / float(np.sum(p))
    pcts = p * 100.0

    stat_parts = [
        f'<span style="color:{colors[i]};font-weight:700;">{html.escape(str(labels[i]))} {pcts[i]:.1f}%</span>'
        for i in range(3)
    ]
    seg_parts = [
        f'<div style="width:{pcts[i]:.2f}%;background:{colors[i]};" title="{html.escape(str(labels[i]))}: {pcts[i]:.1f}%"></div>'
        for i in range(3)
    ]
    snippet = _flat_html(
        f"""
        <div class="bp-sbar-wrap">
        <div class="bp-sbar-head">
        <span class="bp-sbar-title">{html.escape(str(title_left))}</span>
        <span>{" · ".join(stat_parts)}</span>
        </div>
        <div class="bp-sbar-track">{"".join(seg_parts)}</div>
        </div>
        """
    )
    if return_html:
        return snippet
    render_html(snippet)
    return snippet


def render_form_badges(
    results_list: list[dict[str, Any]],
    lang: str = "es",
    theme: dict[str, str] | None = None,
    return_html: bool = False,
) -> str:
    """Render up to 5 recent form badges (most recent FIRST with explicit directional arrow).

    Each item in `results_list` is a dict with keys:
      - `result`: 'W' / 'D' / 'L' (or 'V' / 'E' / 'D')
      - `date`: optional match date string
      - `opponent`: optional opponent name
      - `score`: optional score string e.g. '2-1'
      - `venue`: optional 'H'/'A'
    """
    th = theme or DARK_THEME
    active_lang = _resolve_lang(lang, th)
    if not results_list:
        empty_txt = html.escape(str(tr("ui.no_form_data", active_lang, "Sin historial reciente")))
        snippet = _flat_html(f'<span style="font-size:0.8rem;color:{th["text_secondary"]};">{empty_txt}</span>')
        if return_html:
            return snippet
        render_html(snippet)
        return snippet

    is_en = active_lang == "en"
    dir_lbl = tr("ui.form_latest_arrow", active_lang, "← más reciente" if not is_en else "← latest")
    badges: list[str] = []
    for item in results_list[:5]:
        raw_r = str(item.get("result", "")).strip().upper()
        if raw_r in {"W", "V"}:
            letter = "W" if is_en else "V"
            bg = th["home"]
        elif raw_r in {"D", "E", "X"}:
            letter = "D" if is_en else "E"
            bg = th["model"]
        else:
            letter = "L" if is_en else "D"
            bg = th["danger"]
        dt = str(item.get("date", ""))[:10]
        opp = str(item.get("opponent", ""))
        sc = str(item.get("score", ""))
        ven = str(item.get("venue", ""))
        tip_parts = [p for p in (dt, f"({ven})" if ven else "", f"vs. {opp}" if opp else "", sc) if p]
        tip = " ".join(tip_parts) or letter
        badges.append(
            f'<span class="bp-form-dot" style="background:{bg};" title="{html.escape(tip)}">{letter}</span>'
        )

    snippet = _flat_html(
        f"""
        <div class="bp-form-row">
        {"".join(badges)}
        <span class="bp-form-dir">{html.escape(str(dir_lbl))}</span>
        </div>
        """
    )
    if return_html:
        return snippet
    render_html(snippet)
    return snippet


def render_standings_dimmed_table(
    df: pd.DataFrame,
    highlight_teams: set[str] | list[str],
    legend_items: list[tuple[str, str]] | None = None,
    theme: dict[str, str] | None = None,
    lang: str = "es",
) -> str:
    """Render a compact league standings HTML table dimming non-selected clubs and highlighting the matchup pair."""
    th = theme or DARK_THEME
    active_lang = _resolve_lang(lang, th)
    if df.empty:
        st.info(tr("ui.no_records", active_lang, "No hay registros disponibles para los filtros seleccionados."))
        return ""

    hi_norm = {str(t).strip().lower() for t in highlight_teams if t}
    cols = [str(c) for c in df.columns]
    team_col = next((c for c in cols if c.lower() in {"equipo", "team", "club"}), cols[1] if len(cols) > 1 else cols[0])

    ths = "".join(f"<th>{html.escape(c)}</th>" for c in cols)
    rows_html: list[str] = []
    for row in df.itertuples(index=False, name=None):
        row_dict = dict(zip(cols, row))
        t_val = str(row_dict.get(team_col, "")).strip().lower()
        is_hi = t_val in hi_norm
        cls = "bp-row-hi" if is_hi else "bp-row-dim"
        tds = []
        for col_name, val in zip(cols, row):
            cell = "—" if pd.isna(val) else html.escape(_format_table_cell_value(col_name, val))
            tds.append(f"<td>{cell}</td>")
        rows_html.append(f'<tr class="{cls}">' + "".join(tds) + "</tr>")

    table_html = _flat_html(
        '<div class="bp-table-wrap">'
        '<table class="bp-table">'
        f"<thead><tr>{ths}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )
    render_html(table_html)

    if legend_items:
        parts = [f"<strong>{html.escape(col)}:</strong> {html.escape(desc)}" for col, desc in legend_items]
        lbl = tr("ui.table_legend", active_lang, "Leyenda de columnas:")
        leg_block = _flat_html(f'<div class="bp-legend"><strong>{html.escape(str(lbl))}</strong> ' + " · ".join(parts) + "</div>")
        render_html(leg_block)
    return table_html


def render_footer_author(theme: dict[str, str], lang: str = "es") -> None:
    render_callout_box(
        title=tr("ui.footer_title", lang),
        body=tr("ui.footer_body", lang),
        tone="primary",
        theme=theme,
    )
    role_txt = html.escape(str(tr("ui.footer_role", lang)))
    sub_txt = html.escape(str(tr("ui.footer_sub", lang)))
    footer = f"""
    <div class="bp-footer">
    <div><strong>Juan Miguel Chocce Puma</strong> — {role_txt}</div>
    <div>{sub_txt}</div>
    </div>
    """
    render_html(footer)
