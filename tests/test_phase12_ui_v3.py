"""Automated UI Regression Gate (Streamlit AppTest) for Phase 12 (12-View Platform v3.0)."""

from __future__ import annotations

import ast
import re

from streamlit.testing.v1 import AppTest

from app.streamlit_app import ASSET_CACHE_VERSION, NAV_SECTIONS
from src.models.common import MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT


APP_PATH = str(PROJECT_ROOT / "app" / "streamlit_app.py")
HTML_TAGS_RE = re.compile(r"<(?:div|table|span|tr|td|th|style)\b", re.IGNORECASE)


def _assert_no_escaped_html_blocks(at: AppTest) -> None:
    assert len(at.exception) == 0, f"Unhandled Streamlit exception: {at.exception}"
    assert len(at.error) == 0, f"Streamlit error box rendered: {at.error}"
    assert len(at.warning) == 0, f"Unexpected Streamlit warning rendered: {at.warning}"
    for md in at.markdown:
        val = str(md.value)
        for line in val.splitlines():
            if line.startswith("    ") and HTML_TAGS_RE.search(line):
                raise AssertionError(f"CommonMark-escaped indented HTML detected: {line[:120]}")
    for code_blk in at.code:
        assert not HTML_TAGS_RE.search(str(code_blk.value))
    for txt in at.text:
        assert not HTML_TAGS_RE.search(str(txt.value))


def test_phase12_cache_version_ast_parity_and_hygiene() -> None:
    assert ASSET_CACHE_VERSION == "v3.0.0"
    assert len(NAV_SECTIONS) == 12

    app_code = (PROJECT_ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
    for forbidden_color in ("#F1F5F9", "#94A3B8", "#FFFFFF", '"white"', "'white'"):
        assert forbidden_color not in app_code, f"Hardcoded color {forbidden_color} found in app/streamlit_app.py"

    for forbidden_file in (
        "matches_canonical.parquet",
        "dim_players.parquet",
        "features_global_360.parquet",
        "features_top5_xg_360.parquet",
    ):
        assert forbidden_file not in app_code, f"Heavy/forbidden table {forbidden_file} referenced in app/streamlit_app.py"

    tree = ast.parse(app_code)
    plotly_calls = 0
    layout_calls = 0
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

    assert plotly_calls == 20 and layout_calls == 20, (
        f"Expected 20/20 chart layout parity in v3.0, got {plotly_calls}/{layout_calls}"
    )

    proc_mb = sum(p.stat().st_size for p in PROCESSED_DIR.glob("*.parquet")) / (1024 * 1024)
    models_mb = sum(p.stat().st_size for p in MODELS_DIR.iterdir() if p.is_file()) / (1024 * 1024)
    assert (proc_mb + models_mb) <= 62.0, f"Combined storage {proc_mb + models_mb:.2f} MB > 62.0 MB"


def test_all_12_views_dark_and_light_mode() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()
    _assert_no_escaped_html_blocks(at)
    assert at.session_state["dark_mode"] is True

    # Traverse all 12 views in Dark Mode
    for section in NAV_SECTIONS:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(section).run()
        _assert_no_escaped_html_blocks(at)

    # Toggle to Light Mode and traverse all 12 views
    at.sidebar.button(key="btn_theme_toggle").click().run()
    assert at.session_state["dark_mode"] is False
    for section in NAV_SECTIONS:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(section).run()
        _assert_no_escaped_html_blocks(at)


def test_phase12_interactive_controls_views_6_7_10_11_12() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=45)
    at.run()

    # View 6: Verify v3.0 methodology & audit docs load in viewer
    at.sidebar.radio(key="sidebar_nav_radio").set_value(NAV_SECTIONS[5]).run()
    at.selectbox(key="doc_viewer_sel").set_value(
        "Auditoría Forense v3.0 y Catálogo de Conflictos C1–C12 (docs/DATA_AUDIT_V3_CONFLICTS.md)"
    ).run()
    _assert_no_escaped_html_blocks(at)

    # View 7: Top-50 Season Leaderboard selectors
    at.sidebar.radio(key="sidebar_nav_radio").set_value(NAV_SECTIONS[6]).run()
    at.selectbox(key="lb_season_sel").set_value(2018).run()
    at.selectbox(key="lb_pos_sel").set_value("FW").run()
    _assert_no_escaped_html_blocks(at)

    # View 10: Sub-23 Radar quick buttons & position filter
    at.sidebar.radio(key="sidebar_nav_radio").set_value(NAV_SECTIONS[9]).run()
    _assert_no_escaped_html_blocks(at)
    for btn_key in ("btn_u23_1", "btn_u23_2", "btn_u23_3"):
        at.button(key=btn_key).click().run()
        _assert_no_escaped_html_blocks(at)
    at.selectbox(key="u23_pos_sel").set_value("MF").run()
    _assert_no_escaped_html_blocks(at)

    # View 11: League DNA multiselect + League Fit quick buttons
    at.sidebar.radio(key="sidebar_nav_radio").set_value(NAV_SECTIONS[10]).run()
    _assert_no_escaped_html_blocks(at)
    at.multiselect(key="dna_leagues_ms").set_value(["E0", "D1", "I1"]).run()
    _assert_no_escaped_html_blocks(at)
    for btn_key in ("btn_fit_1", "btn_fit_2", "btn_fit_3"):
        at.button(key=btn_key).click().run()
        _assert_no_escaped_html_blocks(at)
    assert "Lamine Yamal" in str(at.session_state["fit_player_sel"])

    # View 12: GOAT Laboratory filters
    at.sidebar.radio(key="sidebar_nav_radio").set_value(NAV_SECTIONS[11]).run()
    _assert_no_escaped_html_blocks(at)
    at.selectbox(key="goat_comp_sel").set_value("UEFA Champions League").run()
    _assert_no_escaped_html_blocks(at)
    at.multiselect(key="goat_players_ms").set_value(["Cristiano Ronaldo", "Lionel Messi"]).run()
    _assert_no_escaped_html_blocks(at)
