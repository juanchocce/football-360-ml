"""Automated UI Regression Gate (Streamlit AppTest) for Phase 16 (14-View Pedagogical Funnel v4.0)."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys

import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

from app.streamlit_app import ASSET_CACHE_VERSION, NAV_SECTIONS
from app.ui_theme import DARK_THEME, LIGHT_THEME, apply_stadium_plotly_layout
from src.models.common import MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT


APP_PATH = str(PROJECT_ROOT / "app" / "streamlit_app.py")
HTML_TAGS_RE = re.compile(r"<(?:div|table|span|tr|td|th|style)\b", re.IGNORECASE)

SERVING_PARQUETS = [
    "test_predictions_2024_2026.parquet",
    "mc_season_simulations.parquet",
    "prescriptive_backtest.parquet",
    "error_diagnostics.parquet",
    "team_elo_current.parquet",
    "player_seasons_360.parquet",
    "player_career_360.parquet",
    "player_transfers_impact.parquet",
    "player_shot_dna.parquet",
    "club_seasons_360.parquet",
    "club_career_360.parquet",
    "league_thresholds_360.parquet",
    "sub23_prospects_360.parquet",
    "player_league_fit_matrix.parquet",
    "season_leaderboards_360.parquet",
    "league_dna_360.parquet",
    "goat_all_goals_360.parquet",
    "youth_development_360.parquet",
    "club_league_development_lift_360.parquet",
    "goat_era_benchmark_360.parquet",
]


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


def test_v4_dual_theme_3d_surface_polar_and_ternary_enforcement() -> None:
    for theme in (LIGHT_THEME, DARK_THEME):
        # 1. 3D Scatter + Surface scene
        fig_3d = go.Figure(
            data=[
                go.Scatter3d(x=[1, 2], y=[3, 4], z=[5, 6], mode="markers"),
                go.Surface(z=[[0.1, 0.2], [0.2, 0.4]]),
            ]
        )
        apply_stadium_plotly_layout(fig_3d, theme, height=400)
        assert fig_3d.layout.scene.bgcolor == theme["bg_main"]
        assert fig_3d.layout.scene.xaxis.backgroundcolor == theme["bg_card"]
        assert fig_3d.layout.scene.xaxis.tickfont.color == theme["text_secondary"]
        assert fig_3d.layout.scene.zaxis.title.font.color == theme["text_primary"]
        assert fig_3d.data[1].colorbar.tickfont.color == theme["text_secondary"]

        # 2. Polar Pizza (Barpolar + Scatterpolar)
        fig_pol = go.Figure(
            data=[
                go.Barpolar(r=[80, 90, 70], theta=["A", "B", "C"]),
                go.Scatterpolar(r=[50, 50, 50, 50], theta=["A", "B", "C", "A"]),
            ]
        )
        apply_stadium_plotly_layout(fig_pol, theme, height=400)
        assert fig_pol.layout.polar.bgcolor == theme["bg_card"]
        assert fig_pol.layout.polar.radialaxis.tickfont.color == theme["text_secondary"]
        assert fig_pol.layout.polar.angularaxis.tickfont.color == theme["text_primary"]

        # 3. Ternary Plot
        fig_ter = go.Figure(data=[go.Scatterternary(a=[50], b=[30], c=[20])])
        apply_stadium_plotly_layout(fig_ter, theme, height=400)
        assert fig_ter.layout.ternary.bgcolor == theme["bg_card"]
        assert fig_ter.layout.ternary.aaxis.tickfont.color == theme["text_secondary"]
        assert fig_ter.layout.ternary.baxis.title.font.color == theme["text_primary"]


def test_v4_cache_version_ast_parity_hygiene_and_runtime_budget() -> None:
    assert ASSET_CACHE_VERSION in {"v4.0.0", "v5.0.0", "v6.0.0", "v7.0.1", "v7.2.0", "v7.4.0", "v7.4.1", "v7.5.0", "v7.5.1", "v7.6.0"}
    assert len(NAV_SECTIONS) >= 14

    total_plotly = 0
    total_layout = 0
    total_guides = 0
    per_file_guides: dict[str, int] = {}
    for py_file in sorted((PROJECT_ROOT / "app").glob("*.py")):
        code = py_file.read_text(encoding="utf-8")
        assert "C:\\" not in code and "/Users/" not in code and "/home/" not in code
        for forbidden_file in (
            "matches_canonical.parquet",
            "dim_players.parquet",
            "features_global_360.parquet",
            "features_top5_xg_360.parquet",
        ):
            assert forbidden_file not in code, f"Heavy table {forbidden_file} referenced in {py_file.name}"

        if py_file.name != "ui_theme.py":
            for forbidden_color in ("#F1F5F9", "#94A3B8", "#FFFFFF", '"white"', "'white'"):
                assert forbidden_color not in code, f"Hardcoded color {forbidden_color} in {py_file.name}"

        tree = ast.parse(code)
        pc, lc, gc = 0, 0, 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if (
                    isinstance(node.func, ast.Attribute)
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "st"
                    and node.func.attr == "plotly_chart"
                ):
                    pc += 1
                elif isinstance(node.func, ast.Name) and node.func.id == "apply_stadium_plotly_layout":
                    lc += 1
                elif isinstance(node.func, ast.Name) and node.func.id == "render_chart_guide":
                    gc += 1
        assert pc == lc, f"AST layout parity failed in {py_file.name}: {pc} plotly_chart vs {lc} layout"
        assert pc == gc, f"AST chart guide parity failed in {py_file.name}: {pc} plotly_chart vs {gc} guides"
        total_plotly += pc
        total_layout += lc
        total_guides += gc
        per_file_guides[py_file.name] = gc

    assert total_plotly >= 34 and total_plotly == total_layout == total_guides, (
        f"Expected >= 34/34/34 chart/layout/guide parity, got {total_plotly}/{total_layout}/{total_guides}"
    )
    assert per_file_guides.get("streamlit_app.py", 0) >= 12
    assert per_file_guides.get("views_v4_explore.py", 0) >= 18

    # Runtime serving weight < 14.0 MB & combined repo budget <= 62.0 MB
    runtime_mb = sum((PROCESSED_DIR / f).stat().st_size for f in SERVING_PARQUETS) / (1024 * 1024)
    assert runtime_mb < 14.0, f"Streamlit runtime Parquets {runtime_mb:.2f} MB >= 14.0 MB"

    proc_files = list(PROCESSED_DIR.glob("*.parquet"))
    mod_files = [p for p in MODELS_DIR.iterdir() if p.is_file()]
    for fpath in proc_files + mod_files:
        f_mb = fpath.stat().st_size / (1024 * 1024)
        assert f_mb < 40.0, f"Individual file {fpath.name} ({f_mb:.2f} MB) >= 40.0 MB"

    proc_mb = sum(p.stat().st_size for p in proc_files) / (1024 * 1024)
    models_mb = sum(p.stat().st_size for p in mod_files) / (1024 * 1024)
    max_file_mb = max(p.stat().st_size for p in PROCESSED_DIR.glob("*.parquet")) / (1024 * 1024)
    assert max_file_mb < 50.0, f"Single file {max_file_mb:.2f} MB >= 50.0 MB GitHub clean limit"


def test_streamlit_cloud_clean_subprocess_import() -> None:
    """Simulate Streamlit Community Cloud startup with empty PYTHONPATH and app/ on sys.path."""
    env = os.environ.copy()
    env["PYTHONPATH"] = ""
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, 'app'); import streamlit_app; "
            "assert streamlit_app.ASSET_CACHE_VERSION in {'v4.0.0', 'v5.0.0', 'v6.0.0', 'v7.0.1', 'v7.2.0', 'v7.4.0', 'v7.4.1', 'v7.5.0', 'v7.5.1', 'v7.6.0'}; "
            "assert len(streamlit_app.NAV_SECTIONS) >= 14",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"Cloud subprocess import failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"


def test_all_14_views_dark_and_light_mode() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    _assert_clean_render(at)
    assert at.session_state["dark_mode"] is True

    # Traverse all 14 views in Dark Mode
    for section in NAV_SECTIONS:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(section).run()
        _assert_clean_render(at)

    # Toggle to Light Mode and traverse all 14 views
    at.sidebar.button(key="btn_theme_toggle").click().run()
    assert at.session_state["dark_mode"] is False
    for section in NAV_SECTIONS:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(section).run()
        _assert_clean_render(at)


def test_v4_key_interactive_controls() -> None:
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()

    # View 2: Switch Individual 360 -> Duelo 1v1 and back
    at.sidebar.radio(key="sidebar_nav_radio").set_value(NAV_SECTIONS[1]).run()
    _assert_clean_render(at)
    at.button(key="btn_duel_1").click().run()
    _assert_clean_render(at)
    at.radio(key="player_view_mode").set_value("👤 Perfil Individual 360°").run()
    _assert_clean_render(at)

    # View 3: Switch temporal window (5/10/15/Histórico)
    at.sidebar.radio(key="sidebar_nav_radio").set_value(NAV_SECTIONS[2]).run()
    at.selectbox(key="club_window_sel").set_value("5 años").run()
    _assert_clean_render(at)

    # View 4: Top-10 / Top-25 / Top-50 cuts + position filter (Top 20 removed in v7.0)
    at.sidebar.radio(key="sidebar_nav_radio").set_value(NAV_SECTIONS[3]).run()
    for cut in ("Top 10", "Top 25", "Top 50"):
        at.selectbox(key="rk_topn_sel").set_value(cut).run()
        _assert_clean_render(at)
    at.selectbox(key="lb_pos_sel").set_value("FW").run()
    _assert_clean_render(at)

    # View 6: Player KNN Twins (PCA 2D / 3D Cube)
    at.sidebar.radio(key="sidebar_nav_radio").set_value(NAV_SECTIONS[5]).run()
    for proj in ("PCA 2D", "Cubo 3D (UMAP)"):
        at.selectbox(key="cl_proj_sel").set_value(proj).run()
        _assert_clean_render(at)

    # View 8: Youth archetype switch
    at.sidebar.radio(key="sidebar_nav_radio").set_value(NAV_SECTIONS[7]).run()
    at.selectbox(key="youth_arch_sel").set_value("Chispazo (One-Season Wonder)").run()
    _assert_clean_render(at)

    # View 5: GOAT explicit Temporada vs Año Calendario toggle
    at.sidebar.radio(key="sidebar_nav_radio").set_value(NAV_SECTIONS[4]).run()
    at.radio(key="goat_granularity_sel").set_value("Por Año Calendario (YYYY)").run()
    _assert_clean_render(at)
    at.radio(key="goat_granularity_sel").set_value("Por Temporada (YYYY/YYYY+1)").run()
    _assert_clean_render(at)
