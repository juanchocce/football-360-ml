"""Phase 33 (`v7.2.0`) UI/UX QA Gate: Master-Detail V10, V14 Quant Audit, Micro-Patterns & Invariants.

Validates:
  - New `ui_theme.py` helpers (`_flat_html`, zero >= 4-space HTML lines, `tabular-nums`,
    `render_price_origin_badge`, `render_certainty_meter`, `render_stacked_prob_bar`,
    `render_form_badges` with explicit temporal arrow, `render_standings_dimmed_table`).
  - Dual-Theme institutional palette purity (zero Apuesta Total red / Betsson orange / PULSO-FRANK lime).
  - Exact AST parity across all `app/*.py` (`plotly_chart == apply_stadium_plotly_layout == render_chart_guide == config == theme=None` and `render_centered_table == render_table_legend`).
  - `AppTest` on `V10` (Master-Detail 4 Pillars + Free Simulator) and `V14` (v7.1 Devig & Simultaneous Kelly) across all 4 modes (`ES/EN × Dark/Light`) with zero exceptions.
  - Zero fabricated `1T/2T` half-time controls and explicit "Sin valor estadístico detectado" / "No statistical value detected" card when Sanity Gates reject all markets.
  - Eager RAM `< 25.0 MB`, `data/processed/` max file `< 50.0 MB`, clean subprocess boot without `PYTHONPATH`.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys

import pandas as pd
from streamlit.testing.v1 import AppTest

import app.ui_theme as ui_theme_mod
from app.streamlit_app import ASSET_CACHE_VERSION, EAGER_FILES_V7
from app.ui_theme import (
    DARK_THEME,
    LIGHT_THEME,
    build_blueprint_css,
    render_certainty_meter,
    render_form_badges,
    render_price_origin_badge,
    render_stacked_prob_bar,
    render_standings_dimmed_table,
    tr,
)
from src.ingestion.paths import MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT


APP_PATH = str(PROJECT_ROOT / "app" / "streamlit_app.py")
HTML_TAGS_RE = re.compile(r"<(?:div|table|span|tr|td|th|style)\b", re.IGNORECASE)


def _assert_no_escaped_html(raw: str) -> None:
    for line in raw.splitlines():
        assert not line.startswith("    "), f"Indented HTML line (>=4 spaces) breaks CommonMark: {line[:120]}"


def _assert_clean_render(at: AppTest) -> None:
    assert len(at.exception) == 0, f"Unhandled Streamlit exception: {at.exception}"
    assert len(at.error) == 0, f"Streamlit error rendered: {at.error}"
    assert len(at.warning) == 0, f"Unexpected Streamlit warning: {at.warning}"
    for md in at.markdown:
        val = str(md.value)
        for line in val.splitlines():
            if line.startswith("    ") and HTML_TAGS_RE.search(line):
                raise AssertionError(f"CommonMark-escaped indented HTML detected: {line[:120]}")


def test_v72_ui_theme_micro_patterns_flat_html_and_palette_purity(monkeypatch) -> None:
    assert ASSET_CACHE_VERSION in {"v7.2.0", "v7.4.0", "v7.4.1", "v7.5.0", "v7.5.1", "v7.6.0"}

    for theme in (DARK_THEME, LIGHT_THEME):
        css = build_blueprint_css(theme)
        _assert_no_escaped_html(css)
        assert "tabular-nums" in css
        assert "color-mix(" in css
        # Forbidden commercial/external accent colors
        for forbidden_hex in ("#E30613", "#e30613", "#FF6B00", "#ff6b00", "#c0fa64", "#C0FA64"):
            assert forbidden_hex not in css, f"Forbidden external color {forbidden_hex} found in CSS!"

        # Price origin badge
        for origin, expected_es in [
            ("market_real", "Consenso mercado"),
            ("model_fair", "Cuota justa modelo"),
            ("unavailable", "Sin cuota activa"),
        ]:
            h_badge = render_price_origin_badge(origin, lang="es", theme=theme, return_html=True)
            _assert_no_escaped_html(h_badge)
            assert expected_es in h_badge
            assert "bp-origin-dot" in h_badge

        # Certainty meter (calibrated thresholds: High >= 0.20, Med 0.08..0.20, Low < 0.08)
        h_hi = render_certainty_meter(0.70, lang="es", theme=theme, return_html=True)
        h_md = render_certainty_meter(0.88, lang="es", theme=theme, return_html=True)
        h_lo = render_certainty_meter(0.96, lang="en", theme=theme, return_html=True)
        for snippet in (h_hi, h_md, h_lo):
            _assert_no_escaped_html(snippet)
            assert snippet.count("bp-cert-bar") >= 3
        assert "Certidumbre alta" in h_hi
        assert "Certidumbre media" in h_md
        assert "Low certainty" in h_lo

        # Stacked 100% probability bar
        h_bar = render_stacked_prob_bar([0.55, 0.25, 0.20], ["1", "X", "2"], "Modelo", theme=theme, return_html=True)
        _assert_no_escaped_html(h_bar)
        assert "55.0%" in h_bar and "25.0%" in h_bar and "20.0%" in h_bar

        # Form badges with explicit temporal arrow & tooltip
        sample_form = [
            {"result": "W", "date": "2026-12-20", "opponent": "Arsenal", "score": "2-1", "venue": "L"},
            {"result": "D", "date": "2026-12-14", "opponent": "Chelsea", "score": "1-1", "venue": "V"},
            {"result": "L", "date": "2026-12-07", "opponent": "Liverpool", "score": "0-2", "venue": "V"},
        ]
        h_form_es = render_form_badges(sample_form, lang="es", theme=theme, return_html=True)
        h_form_en = render_form_badges(sample_form, lang="en", theme=theme, return_html=True)
        _assert_no_escaped_html(h_form_es)
        _assert_no_escaped_html(h_form_en)
        assert "← más reciente" in h_form_es
        assert "← latest" in h_form_en
        assert "Arsenal" in h_form_es and ">V<" in h_form_es and ">W<" in h_form_en

    # Standings dimmed table
    captured: list[str] = []
    monkeypatch.setattr(ui_theme_mod, "render_html", lambda raw: captured.append(raw))
    st_df = pd.DataFrame(
        {
            "#": [1, 2, 3],
            "Equipo": ["Arsenal", "Liverpool", "Chelsea"],
            "PJ": [15, 15, 15],
            "PG": [11, 10, 8],
            "PE": [2, 3, 4],
            "PP": [2, 2, 3],
            "GF": [32, 30, 24],
            "GC": [12, 14, 15],
            "DG": [20, 16, 9],
            "PTS": [35, 33, 28],
        }
    )
    render_standings_dimmed_table(
        st_df,
        highlight_teams={"Arsenal", "Chelsea"},
        legend_items=[("PTS", "Puntos totales")],
        theme=LIGHT_THEME,
        lang="es",
    )
    assert len(captured) == 2
    _assert_no_escaped_html(captured[0])
    assert captured[0].count('class="bp-row-hi"') == 2
    assert captured[0].count('class="bp-row-dim"') == 1
    assert "Leyenda de columnas:" in captured[1]


def test_v72_exact_ast_parity_and_budgets() -> None:
    tot_p = tot_l = tot_g = tot_cfg = tot_th = tot_tbl = tot_leg = 0
    for py_file in sorted((PROJECT_ROOT / "app").glob("*.py")):
        code = py_file.read_text(encoding="utf-8")
        # Palette purity across all app/*.py
        for forbidden_hex in ("#E30613", "#e30613", "#FF6B00", "#ff6b00", "#c0fa64", "#C0FA64"):
            assert forbidden_hex not in code, f"Forbidden color {forbidden_hex} in {py_file.name}"
        tree = ast.parse(code)
        pc = lc = gc = cfgc = thc = tc = legc = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "st"
                    and node.func.attr == "plotly_chart"
                ):
                    pc += 1
                    if any(kw.arg == "config" for kw in node.keywords):
                        cfgc += 1
                    if any(
                        kw.arg == "theme" and isinstance(kw.value, ast.Constant) and kw.value.value is None
                        for kw in node.keywords
                    ):
                        thc += 1
                elif isinstance(node.func, ast.Name):
                    if node.func.id == "apply_stadium_plotly_layout":
                        lc += 1
                    elif node.func.id == "render_chart_guide":
                        gc += 1
                    elif node.func.id == "render_centered_table":
                        tc += 1
                    elif node.func.id == "render_table_legend":
                        legc += 1
        assert pc == lc == gc == cfgc == thc, f"AST chart parity failed in {py_file.name}: {pc}/{lc}/{gc}/{cfgc}/{thc}"
        assert tc == legc, f"AST table/legend parity failed in {py_file.name}: {tc}/{legc}"
        tot_p += pc
        tot_l += lc
        tot_g += gc
        tot_cfg += cfgc
        tot_th += thc
        tot_tbl += tc
        tot_leg += legc

    # v7.2.0 added 2 charts -> 46/46/46 (v7.4.0 adds 4 lazy charts -> 50/50/50)
    assert tot_p == tot_l == tot_g == tot_cfg == tot_th >= 46
    assert tot_tbl == tot_leg >= 22

    # Eager RAM/disk budget & < 50 MB per processed file
    eager_mb = sum((PROCESSED_DIR / fn).stat().st_size for fn in EAGER_FILES_V7 if (PROCESSED_DIR / fn).exists()) / (1024 * 1024)
    assert eager_mb < 25.0, f"Eager files {eager_mb:.2f} MB >= 25.0 MB"
    for fpath in list(PROCESSED_DIR.glob("*.parquet")) + [p for p in MODELS_DIR.iterdir() if p.is_file()]:
        assert (fpath.stat().st_size / (1024 * 1024)) < 50.0


def test_v72_clean_subprocess_boot_no_pythonpath() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = ""
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, 'app'); import streamlit_app; "
            "assert streamlit_app.ASSET_CACHE_VERSION in {'v7.2.0', 'v7.4.0', 'v7.4.1', 'v7.5.0', 'v7.5.1', 'v7.6.0'}; "
            "assert len(streamlit_app.NAV_SECTIONS) == 14",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"Subprocess boot failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"


def test_v72_v10_master_detail_and_v14_audit_4_modes() -> None:
    """Exercise V10 (4 Pillars + Free Simulator) and V14 (v7.1 Devig & Kelly) in ES/EN × Dark/Light."""
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    _assert_clean_render(at)

    es_nav = tr("nav", "es")
    en_nav = tr("nav", "en")

    # 1) ES Dark — V10 Master-Detail
    at.sidebar.radio(key="sidebar_nav_radio").set_value(es_nav[9]).run()
    _assert_clean_render(at)
    v10_md = "\n".join(str(m.value) for m in at.markdown)
    # Must NOT have invented 1T/2T segmented control
    assert "1T / 2T" not in v10_md and "1er Tiempo" not in v10_md
    # Verify devig selector and quick market radio work
    at.selectbox(key="v10_devig_method_sel").set_value("Shin").run()
    _assert_clean_render(at)
    at.radio(key="v10_quick_mkt_pills").set_value("O/U 2.5").run()
    _assert_clean_render(at)
    # Conservative risk profile should trigger honest no-value card on fixtures without qualifying edge
    at.radio(key="v10_risk_profile_radio").set_value(at.radio(key="v10_risk_profile_radio").options[1]).run()
    _assert_clean_render(at)
    v10_md_after = "\n".join(str(m.value) for m in at.markdown)
    assert (
        "Sin valor estadístico detectado" in v10_md_after
        or "Señal Apta en Duelo Seleccionado" in v10_md_after
    )

    # 2) ES Dark — V14 Audit with v7.1 Devig & Simultaneous Kelly
    at.sidebar.radio(key="sidebar_nav_radio").set_value(es_nav[13]).run()
    _assert_clean_render(at)
    v14_md = "\n".join(str(m.value) for m in at.markdown)
    assert "Devigging No Lineal" in v14_md
    assert "Sesgo Favorito-Underdog" in v14_md
    assert "Market Skill Score" in v14_md

    # 3) EN Dark — V10 & V14
    at.sidebar.radio(key="sidebar_lang_radio").set_value("🌐 English").run()
    _assert_clean_render(at)
    at.sidebar.radio(key="sidebar_nav_radio").set_value(en_nav[9]).run()
    _assert_clean_render(at)
    at.sidebar.radio(key="sidebar_nav_radio").set_value(en_nav[13]).run()
    _assert_clean_render(at)
    v14_en = "\n".join(str(m.value) for m in at.markdown)
    assert "Non-Linear Devigging" in v14_en

    # 4) EN Light — V10 & V14
    at.sidebar.button(key="btn_theme_toggle").click().run()
    _assert_clean_render(at)
    at.sidebar.radio(key="sidebar_nav_radio").set_value(en_nav[9]).run()
    _assert_clean_render(at)
    at.sidebar.radio(key="sidebar_nav_radio").set_value(en_nav[13]).run()
    _assert_clean_render(at)

    # 5) ES Light — V10 & V14
    at.sidebar.radio(key="sidebar_lang_radio").set_value("🌐 Español").run()
    _assert_clean_render(at)
    at.sidebar.radio(key="sidebar_nav_radio").set_value(es_nav[9]).run()
    _assert_clean_render(at)
    at.sidebar.radio(key="sidebar_nav_radio").set_value(es_nav[13]).run()
    _assert_clean_render(at)
