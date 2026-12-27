"""Phase 29–30 Automated QA Gate (v7.0.0): 14-View 4-Mode AppTest, Fullscreen Light Mode, Zero Float32 Noise, Defaults & Git Hygiene."""

from __future__ import annotations

import ast
import html
import os
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

import app.ui_theme as ui_theme_mod
from app.streamlit_app import ASSET_CACHE_VERSION, EAGER_FILES_V7, NAV_SECTIONS
from app.ui_theme import (
    DARK_THEME,
    LIGHT_THEME,
    _format_table_cell_value,
    add_top5_outlier_labels,
    apply_stadium_plotly_layout,
    build_blueprint_css,
    load_i18n_catalog,
    render_centered_table,
    tr,
)
from src.ingestion.paths import MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT


APP_PATH = str(PROJECT_ROOT / "app" / "streamlit_app.py")
HTML_TAGS_RE = re.compile(r"<(?:div|table|span|tr|td|th|style)\b", re.IGNORECASE)


def _assert_clean_render(at: AppTest) -> None:
    assert len(at.exception) == 0, f"Unhandled Streamlit exception: {at.exception}"
    assert len(at.error) == 0, f"Streamlit error rendered: {at.error}"
    assert len(at.warning) == 0, f"Unexpected Streamlit warning: {at.warning}"
    for md in at.markdown:
        val = str(md.value)
        for line in val.splitlines():
            if line.startswith("    ") and HTML_TAGS_RE.search(line):
                raise AssertionError(f"CommonMark-escaped indented HTML detected: {line[:120]}")
    for code_blk in at.code:
        assert not HTML_TAGS_RE.search(str(code_blk.value))
    for txt in at.text:
        assert not HTML_TAGS_RE.search(str(txt.value))


def test_v7_light_mode_fullscreen_css_and_opaque_plotly_layout() -> None:
    """Confirm apply_stadium_plotly_layout uses opaque theme colors, no .main-svg/non-fullscreen overrides, and Light selectboxes."""
    for theme in (LIGHT_THEME, DARK_THEME):
        css = build_blueprint_css(theme)
        for selector in (
            ":fullscreen",
            "::backdrop",
            '[data-testid="stFullScreenFrame"]:fullscreen',
            '[data-testid="stElementToolbar"]',
            '[data-testid="StyledFullScreenButton"]',
            ".modebar-btn path",
        ):
            assert selector in css, f"Missing fullscreen/toolbar selector {selector} in {theme['mode']} CSS"

        # Phase 31 regression guard: NEVER paint .main-svg or non-fullscreen stFullScreenFrame > div opaque!
        assert ".main-svg" not in css, f"Opaque .main-svg rule hides Plotly traces in {theme['mode']} CSS"
        assert '[data-testid="stFullScreenFrame"] > div' not in css, (
            f"Non-fullscreen stFullScreenFrame > div rule found in {theme['mode']} CSS"
        )

        if theme["mode"] == "light":
            assert "#FFFFFF" in css and "#0F172A" in css
            assert '[data-testid="stSelectbox"] [data-baseweb="select"]' in css
            assert '[data-testid="stMultiSelect"] [data-baseweb="select"]' in css

        fig = go.Figure(
            data=[
                go.Bar(x=["A", "B"], y=[1, 2], marker={"color": theme["home"]}),
                go.Scatterpolar(r=[70, 80, 90, 70], theta=["A", "B", "C", "A"]),
            ]
        )
        apply_stadium_plotly_layout(fig, theme, height=360)
        fig_dict = fig.to_dict()
        assert fig_dict["layout"]["paper_bgcolor"] == theme["bg_main"]
        assert fig_dict["layout"]["plot_bgcolor"] == theme["bg_card"]
        assert fig_dict["layout"]["font"]["color"] == theme["text_primary"]
        assert fig.layout.paper_bgcolor != "rgba(0,0,0,0)"
        assert fig.layout.plot_bgcolor != "rgba(0,0,0,0)"
        assert fig.layout.polar.bgcolor == theme["bg_card"]
        assert fig.layout.modebar.bgcolor == theme["bg_card"]
        assert fig.layout.modebar.color == theme["text_secondary"]
        assert fig.layout.modebar.activecolor == theme["primary"]


def test_v7_decimal_precision_render_centered_table_zero_float32_noise(monkeypatch) -> None:
    """Verify render_centered_table() renders np.float32(0.73) as '0.73' and never '0.7300000190734863'."""
    captured_html: list[str] = []
    monkeypatch.setattr(ui_theme_mod, "render_html", lambda raw: captured_html.append(raw))

    df = pd.DataFrame(
        {
            "Jugador": ["Test Player"],
            "PJ": [np.float32(28.0)],
            "Edad": [np.float32(24.76)],
            "Prob. (%)": [np.float32(64.249)],
            "npG/90": [np.float32(0.73)],
            "Log-Loss": [np.float32(0.97412)],
        }
    )
    render_centered_table(df, theme=LIGHT_THEME, lang="es")
    assert len(captured_html) == 1
    out_html = captured_html[0]
    assert "<td>0.73</td>" in out_html
    assert "0.7300000" not in out_html
    assert "<td>28</td>" in out_html
    assert "<td>24.8</td>" in out_html
    assert "<td>64.2</td>" in out_html
    assert "<td>0.974</td>" in out_html
    assert _format_table_cell_value("Z-Score", np.nan) == "—"


def test_v7_outlier_volume_filter_excludes_low_minute_bursts() -> None:
    """Verify add_top5_outlier_labels ignores low-minute inflated samples when full-season stars exist."""
    rows = [
        {"player": f"Star_{i}", "primary_position": "FW", "minutes": 2600, "npxg_xa_90": 0.5 + 0.05 * i, "npg_a_90": 0.5 + 0.06 * i}
        for i in range(10)
    ]
    rows.append({"player": "LowMinBurst", "primary_position": "FW", "minutes": 950, "npxg_xa_90": 1.9, "npg_a_90": 2.4})
    df = pd.DataFrame(rows)
    fig = go.Figure(go.Scatter(x=df["npxg_xa_90"], y=df["npg_a_90"], mode="markers"))
    add_top5_outlier_labels(
        fig,
        df,
        "npxg_xa_90",
        "npg_a_90",
        "player",
        DARK_THEME,
        max_labels=5,
        position_col="primary_position",
        minutes_col="minutes",
        min_minutes=1800,
    )
    ann_texts = {a.text for a in fig.layout.annotations}
    assert "LowMinBurst" not in ann_texts
    assert len(ann_texts) == 5


def test_v7_ast_triple_parity_legends_storage_and_git_hygiene() -> None:
    """Verify ASSET_CACHE_VERSION='v7.0.1', 14 views, 100% AST parity (incl. theme=None), collapsible guides, <50MB max file & zero OS paths."""
    assert ASSET_CACHE_VERSION in {"v7.0.1", "v7.2.0", "v7.4.0", "v7.4.1", "v7.5.0", "v7.5.1", "v7.6.0"}
    assert len(NAV_SECTIONS) == 14

    es = load_i18n_catalog("es")
    en = load_i18n_catalog("en")
    assert len(es["nav"]) == 14 and len(en["nav"]) == 14

    for cat in (es, en):
        nav_blob = " ".join(cat["nav"])
        for jargon in ("CLV", "EMH", "Flat-Track", "Bland-Altman", "Ridgeline", "Beeswarm", "Ternary", "Top-20"):
            assert jargon not in nav_blob, f"Cryptic jargon '{jargon}' still in nav: {nav_blob}"

    # Verify render_chart_guide uses st.expander(..., expanded=False)
    ui_theme_src = (PROJECT_ROOT / "app" / "ui_theme.py").read_text(encoding="utf-8")
    ui_tree = ast.parse(ui_theme_src)
    guide_fn = next(
        n for n in ast.walk(ui_tree) if isinstance(n, ast.FunctionDef) and n.name == "render_chart_guide"
    )
    has_collapsed_expander = False
    for node in ast.walk(guide_fn):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "st"
            and node.func.attr == "expander"
        ):
            for kw in node.keywords:
                if kw.arg == "expanded" and isinstance(kw.value, ast.Constant) and kw.value.value is False:
                    has_collapsed_expander = True
    assert has_collapsed_expander, "render_chart_guide must use st.expander(..., expanded=False)"

    tot_p = tot_l = tot_g = tot_cfg = tot_th = tot_tbl = tot_leg = 0
    for py_file in sorted((PROJECT_ROOT / "app").glob("*.py")):
        code = py_file.read_text(encoding="utf-8")
        assert "C:\\" not in code and "/Users/" not in code and "/home/" not in code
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
        assert pc == lc == gc == cfgc == thc, (
            f"Chart/Layout/Guide/Config/theme=None mismatch in {py_file.name}: {pc}/{lc}/{gc}/{cfgc}/{thc}"
        )
        assert tc == legc, f"Table/Legend mismatch in {py_file.name}: {tc} tables vs {legc} legends"
        tot_p += pc
        tot_l += lc
        tot_g += gc
        tot_cfg += cfgc
        tot_th += thc
        tot_tbl += tc
        tot_leg += legc

    assert tot_p >= 40 and tot_p == tot_l == tot_g == tot_cfg == tot_th
    assert tot_tbl >= 18 and tot_tbl == tot_leg

    # Zero OS paths across src/
    for src_py in sorted((PROJECT_ROOT / "src").rglob("*.py")):
        txt = src_py.read_text(encoding="utf-8")
        assert "C:\\" not in txt and "/Users/" not in txt and "/home/" not in txt

    # Storage budgets
    eager_mb = sum((PROCESSED_DIR / fn).stat().st_size for fn in EAGER_FILES_V7 if (PROCESSED_DIR / fn).exists()) / (1024 * 1024)
    assert eager_mb < 25.0, f"Eager v7.0 Parquets {eager_mb:.2f} MB >= 25.0 MB"
    for fpath in list(PROCESSED_DIR.glob("*.parquet")) + [p for p in MODELS_DIR.iterdir() if p.is_file()]:
        assert (fpath.stat().st_size / (1024 * 1024)) < 50.0, f"File {fpath.name} >= 50.0 MB"


def test_v7_clean_subprocess_boot_no_pythonpath() -> None:
    """Verify clean Streamlit Cloud startup without PYTHONPATH."""
    env = os.environ.copy()
    env["PYTHONPATH"] = ""
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, 'app'); import streamlit_app; "
            "assert streamlit_app.ASSET_CACHE_VERSION in {'v7.0.1', 'v7.2.0', 'v7.4.0', 'v7.4.1', 'v7.5.0', 'v7.5.1', 'v7.6.0'}; "
            "assert len(streamlit_app.NAV_SECTIONS) == 14",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"Cloud subprocess boot failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"


def test_v7_all_14_views_4_modes_and_mandatory_defaults() -> None:
    """Traverse all 14 views across ES Dark, EN Dark, EN Light, ES Light + verify CR7 & Lamine Yamal defaults."""
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    _assert_clean_render(at)

    es_nav = tr("nav", "es")
    en_nav = tr("nav", "en")

    # Verify mandatory defaults & key v7.0.1 controls in ES Dark
    # View 2: CR7 in BOTH Historical and Optical modes (zero ValueError)
    at.sidebar.radio(key="sidebar_nav_radio").set_value(es_nav[1]).run()
    _assert_clean_render(at)
    assert "Cristiano Ronaldo" in str(at.session_state["scout_p1_label"])
    at.radio(key="player_scope_mode").set_value(tr("v2.scope_opt", "es")).run()
    _assert_clean_render(at)
    at.radio(key="player_scope_mode").set_value(tr("v2.scope_hist", "es")).run()
    _assert_clean_render(at)

    # View 5: GOAT in BOTH Historical and Optical modes + exact header match (NEVER Choque de Estilos!)
    at.sidebar.radio(key="sidebar_nav_radio").set_value(es_nav[4]).run()
    _assert_clean_render(at)
    v5_md = "\n".join(str(m.value) for m in at.markdown)
    assert "GOAT" in v5_md and "Leyendas" in v5_md
    assert "Choque de Estilos" not in v5_md
    at.radio(key="goat_scope_mode").set_value(tr("v2.scope_opt", "es")).run()
    _assert_clean_render(at)
    at.radio(key="goat_scope_mode").set_value(tr("v2.scope_hist", "es")).run()
    _assert_clean_render(at)

    at.sidebar.radio(key="sidebar_nav_radio").set_value(es_nav[5]).run()
    _assert_clean_render(at)
    assert "Cristiano Ronaldo" in str(at.session_state["cl_knn_target"])

    at.sidebar.radio(key="sidebar_nav_radio").set_value(es_nav[6]).run()
    _assert_clean_render(at)
    assert "Real Madrid" in str(at.session_state["v7_club_vuln_sel"])
    at.button(key="btn_vuln_liv").click().run()
    _assert_clean_render(at)
    assert "Liverpool" in str(at.session_state["v7_club_vuln_sel"])

    at.sidebar.radio(key="sidebar_nav_radio").set_value(es_nav[7]).run()
    _assert_clean_render(at)
    assert "Lamine Yamal" in str(at.session_state["youth_player_sel"])

    at.sidebar.radio(key="sidebar_nav_radio").set_value(es_nav[8]).run()
    _assert_clean_render(at)
    assert "Cristiano Ronaldo" in str(at.session_state["fit_player_sel"])
    assert "Cristiano Ronaldo" in str(at.session_state["club_fit_player_sel"])
    at.selectbox(key="club_fit_win_sel").set_value("Histórico").run()
    _assert_clean_render(at)

    at.sidebar.radio(key="sidebar_nav_radio").set_value(es_nav[11]).run()
    _assert_clean_render(at)
    assert "Lamine Yamal" in str(at.session_state["u23_player_sel"])

    # Full 14-view × 4-mode sweep + exact hero-header parity on every view
    for idx_v, sec in enumerate(es_nav, start=1):
        at.sidebar.radio(key="sidebar_nav_radio").set_value(sec).run()
        _assert_clean_render(at)
        expected_hero = str(tr(f"v{idx_v}.hero_title", "es"))
        rendered_blob = html.unescape("\n".join(str(m.value) for m in at.markdown))
        assert expected_hero in rendered_blob, f"ES View {idx_v} hero mismatch: expected '{expected_hero}'"

    at.sidebar.radio(key="sidebar_lang_radio").set_value("🌐 English").run()
    _assert_clean_render(at)
    for idx_v, sec in enumerate(en_nav, start=1):
        at.sidebar.radio(key="sidebar_nav_radio").set_value(sec).run()
        _assert_clean_render(at)
        expected_hero = str(tr(f"v{idx_v}.hero_title", "en"))
        rendered_blob = html.unescape("\n".join(str(m.value) for m in at.markdown))
        assert expected_hero in rendered_blob, f"EN View {idx_v} hero mismatch: expected '{expected_hero}'"

    at.sidebar.button(key="btn_theme_toggle").click().run()
    _assert_clean_render(at)
    for sec in en_nav:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(sec).run()
        _assert_clean_render(at)

    at.sidebar.radio(key="sidebar_lang_radio").set_value("🌐 Español").run()
    _assert_clean_render(at)
    for sec in es_nav:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(sec).run()
        _assert_clean_render(at)
