"""Automated UI Regression Gate (Streamlit AppTest) for Phase 7 (9-View 360 Analytics UI)."""

from __future__ import annotations

import ast
import re

import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

from app.streamlit_app import ASSET_CACHE_VERSION, NAV_SECTIONS
from app.ui_theme import DARK_THEME, LIGHT_THEME, apply_stadium_plotly_layout
from src.models.common import MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT


APP_PATH = str(PROJECT_ROOT / "app" / "streamlit_app.py")
HTML_TAGS_RE = re.compile(r"<(?:div|table|span|tr|td|th|style)\b", re.IGNORECASE)


def _assert_no_escaped_html_blocks(at: AppTest) -> None:
    assert len(at.exception) == 0, f"Unhandled Streamlit exception: {at.exception}"
    assert len(at.error) == 0, f"Streamlit error box rendered: {at.error}"
    for md in at.markdown:
        val = str(md.value)
        for line in val.splitlines():
            if line.startswith("    ") and HTML_TAGS_RE.search(line):
                raise AssertionError(f"CommonMark-escaped indented HTML detected: {line[:120]}")
    for code_blk in at.code:
        assert not HTML_TAGS_RE.search(str(code_blk.value))
    for txt in at.text:
        assert not HTML_TAGS_RE.search(str(txt.value))


def test_polar_radar_layout_theme_enforcement() -> None:
    for theme in (LIGHT_THEME, DARK_THEME):
        fig = go.Figure(
            data=[
                go.Scatterpolar(
                    r=[80, 75, 90, 85, 70, 88, 80],
                    theta=["A", "B", "C", "D", "E", "F", "A"],
                    name="Test",
                )
            ]
        )
        apply_stadium_plotly_layout(fig, theme, height=390)
        assert fig.layout.polar.bgcolor == theme["bg_card"]
        assert list(fig.layout.polar.radialaxis.range) == [0, 100]
        assert fig.layout.polar.radialaxis.tickfont.color == theme["text_secondary"]
        assert fig.layout.polar.angularaxis.tickfont.color == theme["text_primary"]


def test_all_9_sections_dark_and_light_mode() -> None:
    assert len(NAV_SECTIONS) >= 9
    at = AppTest.from_file(APP_PATH, default_timeout=40)
    at.run()
    _assert_no_escaped_html_blocks(at)
    assert at.session_state["dark_mode"] is True

    for section in NAV_SECTIONS[:9]:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(section).run()
        _assert_no_escaped_html_blocks(at)

    # Toggle to Light mode and re-traverse all 9 Phase 7 views
    at.sidebar.button(key="btn_theme_toggle").click().run()
    assert at.session_state["dark_mode"] is False
    for section in NAV_SECTIONS[:9]:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(section).run()
        _assert_no_escaped_html_blocks(at)


def test_phase7_quick_duels_clubs_and_league_transfers_controls() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=40)
    at.run()

    # View 2 (v4.0): Quick player duels + individual mode
    at.sidebar.radio(key="sidebar_nav_radio").set_value(NAV_SECTIONS[1]).run()
    _assert_no_escaped_html_blocks(at)
    for btn_key in ("btn_duel_1", "btn_duel_2", "btn_duel_3"):
        at.button(key=btn_key).click().run()
        _assert_no_escaped_html_blocks(at)
    assert "Mohamed Salah" in str(at.session_state["scout_p1_label"])
    assert "Harry Kane" in str(at.session_state["scout_p2_label"])

    at.selectbox(key="scout_p2_label").set_value("Ninguno (Modo Individual)").run()
    _assert_no_escaped_html_blocks(at)

    # View 3 (v4.0): Quick club classics + PPG toggle
    at.sidebar.radio(key="sidebar_nav_radio").set_value(NAV_SECTIONS[2]).run()
    _assert_no_escaped_html_blocks(at)
    for btn_key in ("btn_club_1", "btn_club_2", "btn_club_3"):
        at.button(key=btn_key).click().run()
        _assert_no_escaped_html_blocks(at)
    assert "Boca Juniors" in str(at.session_state["club_a_label"])
    assert "River Plate" in str(at.session_state["club_b_label"])
    at.selectbox(key="club_metric_sel").set_value("Puntos por Partido (PPG)").run()
    _assert_no_escaped_html_blocks(at)

    # View 9 (v7.0): Transfer filter + View 13 (v7.0): League thresholds selector
    at.sidebar.radio(key="sidebar_nav_radio").set_value(NAV_SECTIONS[8]).run()
    _assert_no_escaped_html_blocks(at)
    for tf in ("Solo Cambio de Liga", "Misma Liga"):
        at.selectbox(key="tr_filter_sel").set_value(tf).run()
        _assert_no_escaped_html_blocks(at)
    at.sidebar.radio(key="sidebar_nav_radio").set_value(NAV_SECTIONS[12]).run()
    _assert_no_escaped_html_blocks(at)
    for lg in ("SP1", "ARG"):
        at.selectbox(key="th_league_sel").set_value(lg).run()
        _assert_no_escaped_html_blocks(at)


def test_phase7_cache_version_ast_parity_and_budget_under_65mb() -> None:
    assert ASSET_CACHE_VERSION in {"v2.0.0", "v3.0.0", "v4.0.0", "v5.0.0", "v6.0.0", "v7.0.1", "v7.2.0", "v7.4.0", "v7.4.1", "v7.5.0", "v7.5.1", "v7.6.0"}

    plotly_calls = 0
    layout_calls = 0
    for py_file in (PROJECT_ROOT / "app").glob("*.py"):
        app_code = py_file.read_text(encoding="utf-8")
        if py_file.name != "ui_theme.py":
            for forbidden_color in ("#F1F5F9", "#94A3B8", "#FFFFFF", '"white"', "'white'"):
                assert forbidden_color not in app_code, f"Hardcoded color {forbidden_color} found in {py_file.name}"
        for forbidden_file in ("matches_canonical.parquet", "features_global_360.parquet", "features_top5_xg_360.parquet"):
            assert forbidden_file not in app_code, f"Heavy non-serving table {forbidden_file} referenced"

        tree = ast.parse(app_code)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "st"
                    and node.func.attr == "plotly_chart"
                ):
                    plotly_calls += 1
                elif isinstance(node.func, ast.Name) and node.func.id == "apply_stadium_plotly_layout":
                    layout_calls += 1

    assert plotly_calls >= 15 and plotly_calls == layout_calls, (
        f"Expected >= 15 chart layout parity, got {plotly_calls}/{layout_calls}"
    )

    proc_mb = sum(p.stat().st_size for p in PROCESSED_DIR.glob("*.parquet")) / (1024 * 1024)
    models_mb = sum(p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file()) / (1024 * 1024)
    assert (proc_mb + models_mb) < 65.0, f"Combined storage {proc_mb + models_mb:.2f} MB >= 65 MB"
