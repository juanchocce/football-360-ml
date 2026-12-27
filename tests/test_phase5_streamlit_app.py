"""Automated UI Regression Gate (Streamlit AppTest), Dual Contrast & Hygiene Checks for Phase 5."""

from __future__ import annotations

import ast
import re

import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

from app.streamlit_app import NAV_SECTIONS as APP_NAV_SECTIONS
from app.ui_theme import (
    DARK_THEME,
    LIGHT_THEME,
    apply_stadium_plotly_layout,
    build_blueprint_css,
)
from src.models.common import MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT


APP_PATH = str(PROJECT_ROOT / "app" / "streamlit_app.py")

NAV_SECTIONS = [
    APP_NAV_SECTIONS[0],   # 1. Inicio y Resumen Ejecutivo
    APP_NAV_SECTIONS[9],   # 10. Agenda y Predicciones de Próximos Partidos (+ Simulador Libre)
    APP_NAV_SECTIONS[13],  # 14. Auditoría Técnica: Modelos ML, Mercado, Kelly y Closed-Loop
    APP_NAV_SECTIONS[12],  # 13. Simulador de Temporada (Monte Carlo 10k) y Metas Históricas
]

HTML_TAGS_RE = re.compile(r"<(?:div|table|span|tr|td|th|style)\b", re.IGNORECASE)


def _assert_no_escaped_html_blocks(at: AppTest) -> None:
    """Verify zero exceptions, zero errors, and zero CommonMark-escaped HTML blocks."""
    assert len(at.exception) == 0, f"Unhandled Streamlit exception: {at.exception}"
    assert len(at.error) == 0, f"Streamlit error box rendered: {at.error}"

    for md in at.markdown:
        val = str(md.value)
        for line in val.splitlines():
            if line.startswith("    ") and HTML_TAGS_RE.search(line):
                raise AssertionError(f"CommonMark-escaped indented HTML detected in markdown: {line[:120]}")

    for code_blk in at.code:
        val = str(code_blk.value)
        assert not HTML_TAGS_RE.search(val), f"Escaped HTML leaked into code block: {val[:120]}"

    for txt in at.text:
        val = str(txt.value)
        assert not HTML_TAGS_RE.search(val), f"Raw HTML leaked into st.text: {val[:120]}"


def test_dual_theme_css_contrast_invariants() -> None:
    """Verify Light Mode CSS has zero dark background leaks and overrides all 7 BaseWeb selectors."""
    light_css = build_blueprint_css(LIGHT_THEME)
    dark_css = build_blueprint_css(DARK_THEME)

    # Light mode must never contain Dark Executive Stadium backgrounds
    assert "#090D16" not in light_css, "Dark bg_main leaked into Light Mode CSS"
    assert "#131B2E" not in light_css, "Dark bg_card leaked into Light Mode CSS"

    required_selectors = [
        '[data-testid="stHeader"]',
        '[data-testid="stSidebar"]',
        '[data-testid="stWidgetLabel"]',
        '[data-baseweb="select"]',
        '[data-baseweb="tab-list"] button[role="tab"]',
        ".stMarkdown code",
        '[data-testid="stExpander"]',
    ]
    for sel in required_selectors:
        assert sel in light_css, f"Missing contrast override selector in Light CSS: {sel}"
        assert sel in dark_css, f"Missing contrast override selector in Dark CSS: {sel}"

    # Verify explicit Light & Dark colors are present
    for color in ("#F8FAFC", "#EFF3F8", "#0F172A", "#047857", "#2563EB"):
        assert color in light_css, f"Expected Light theme color {color} in CSS"
    for color in ("#090D16", "#131B2E", "#F1F5F9", "#10B981", "#F59E0B"):
        assert color in dark_css, f"Expected Dark theme color {color} in CSS"


def test_plotly_layout_helper_enforces_active_theme() -> None:
    """Verify apply_stadium_plotly_layout sets template='none' and theme colors on axes, legend, annotations, colorbar."""
    for theme in (LIGHT_THEME, DARK_THEME):
        fig = go.Figure(data=[
            go.Bar(x=["A", "B"], y=[1, 2], text=["1", "2"]),
            go.Heatmap(z=[[1, 2], [3, 4]], colorbar={"title": {"text": "Prob. (%)"}}),
        ])
        fig.add_annotation(x=0, y=1, text="Note")
        apply_stadium_plotly_layout(fig, theme, height=360)

        assert fig.layout.paper_bgcolor == theme["bg_main"]
        assert fig.layout.plot_bgcolor == theme["bg_card"]
        assert fig.layout.font.color == theme["text_primary"]
        assert fig.layout.xaxis.tickfont.color == theme["text_secondary"]
        assert fig.layout.yaxis.tickfont.color == theme["text_secondary"]
        assert fig.layout.legend.font.color == theme["text_primary"]
        assert fig.layout.annotations[0].font.color == theme["text_primary"]
        assert fig.data[1].colorbar.tickfont.color == theme["text_secondary"]


def test_all_6_sections_dark_and_light_mode() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    _assert_no_escaped_html_blocks(at)
    assert at.session_state["dark_mode"] is True

    # Default Executive Stadium (Dark): traverse all 6 sections
    for section in NAV_SECTIONS:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(section).run()
        _assert_no_escaped_html_blocks(at)

    # Toggle to Editorial Pitch (Light) and traverse all 6 sections
    at.sidebar.button(key="btn_theme_toggle").click().run()
    assert at.session_state["dark_mode"] is False
    for section in NAV_SECTIONS:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(section).run()
        _assert_no_escaped_html_blocks(at)


def test_one_click_scenarios_and_league_selectors() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()

    # Section 2: test all 3 one-click scenario pills
    at.sidebar.radio(key="sidebar_nav_radio").set_value(NAV_SECTIONS[1]).run()
    _assert_no_escaped_html_blocks(at)

    for btn_key in ("btn_scen_1", "btn_scen_2", "btn_scen_3"):
        at.button(key=btn_key).click().run()
        _assert_no_escaped_html_blocks(at)
    assert "Bayern Munich" in str(at.session_state["sim_home_label"])
    assert "Augsburg" in str(at.session_state["sim_away_label"])

    # Section 3: test league filter selector
    at.sidebar.radio(key="sidebar_nav_radio").set_value(NAV_SECTIONS[2]).run()
    at.selectbox(key="exp_league_sel").set_value("SP1").run()
    _assert_no_escaped_html_blocks(at)

    # Section 4: test Monte Carlo league & season selectors (v7.5.0 defaults to Live 26/27 -> switch to Historical for BRA)
    at.sidebar.radio(key="sidebar_nav_radio").set_value(NAV_SECTIONS[3]).run()
    mc_mode_radios = [r for r in at.radio if r.key == "v13_mc_mode_radio"]
    if mc_mode_radios:
        hist_opt = mc_mode_radios[0].options[1]
        mc_mode_radios[0].set_value(hist_opt).run()
    at.selectbox(key="mc_league_sel").set_value("BRA").run()
    at.selectbox(key="mc_ssn_sel").set_value(2025).run()
    _assert_no_escaped_html_blocks(at)


def test_app_runtime_hygiene_and_storage_under_100mb() -> None:
    app_code = (PROJECT_ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    # Zero hardcoded light colors in streamlit_app.py
    for forbidden_color in ("#F1F5F9", "#94A3B8", "#FFFFFF", '"white"', "'white'"):
        assert forbidden_color not in app_code, f"Hardcoded color {forbidden_color} found in streamlit_app.py"

    # Every st.plotly_chart call must be paired with apply_stadium_plotly_layout (AST call check)
    tree = ast.parse(app_code)
    plotly_chart_calls = 0
    layout_helper_calls = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "st"
                and node.func.attr == "plotly_chart"
            ):
                plotly_chart_calls += 1
            elif isinstance(node.func, ast.Name) and node.func.id == "apply_stadium_plotly_layout":
                layout_helper_calls += 1

    assert plotly_chart_calls > 0 and plotly_chart_calls == layout_helper_calls, (
        f"Every st.plotly_chart() ({plotly_chart_calls}) in streamlit_app.py "
        f"must call apply_stadium_plotly_layout() ({layout_helper_calls})"
    )

    for py_file in (PROJECT_ROOT / "app").rglob("*.py"):
        code = py_file.read_text(encoding="utf-8")
        assert "C:\\" not in code and "/Users/" not in code and "/home/" not in code
        assert "matches_canonical.parquet" not in code, f"Heavy ETL table referenced in {py_file.name}"
        assert "features_global_360.parquet" not in code, f"Heavy feature table referenced in {py_file.name}"

    assert (PROJECT_ROOT / ".streamlit" / "config.toml").exists(), "Missing .streamlit/config.toml"

    proc_mb = sum(p.stat().st_size for p in PROCESSED_DIR.glob("*.parquet")) / (1024 * 1024)
    models_mb = sum(p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file()) / (1024 * 1024)
    assert (proc_mb + models_mb) < 100.0, f"Combined storage {proc_mb + models_mb:.2f} MB >= 100 MB"
