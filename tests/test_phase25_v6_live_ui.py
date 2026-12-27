"""Phase 25 Automated QA Gate (v6.0.0): 15-View Bilingual/Dual-Theme AppTest, AST Parity & Git Hygiene."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys

from streamlit.testing.v1 import AppTest

from app.streamlit_app import ASSET_CACHE_VERSION, NAV_SECTIONS
from app.ui_theme import load_i18n_catalog, tr
from src.ingestion.paths import MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT


APP_PATH = str(PROJECT_ROOT / "app" / "streamlit_app.py")
HTML_TAGS_RE = re.compile(r"<(?:div|table|span|tr|td|th|style)\b", re.IGNORECASE)

V6_EAGER_SERVING_PARQUETS = [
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
    "player_duel_zones_360.parquet",
    "player_resilience_onoff_360.parquet",
    "live_upcoming_predictions.parquet",
    "tactical_style_matchup_4x4.parquet",
    "live_stars_tracker_2627.parquet",
    "live_recent_results_2627.parquet",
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


def test_v6_version_nav_15_i18n_symmetry_and_ast_triple_parity() -> None:
    assert ASSET_CACHE_VERSION in {"v6.0.0", "v7.0.1", "v7.2.0", "v7.4.0", "v7.4.1", "v7.5.0", "v7.5.1", "v7.6.0"}
    assert len(NAV_SECTIONS) == 14

    es_cat = load_i18n_catalog("es")
    en_cat = load_i18n_catalog("en")
    assert len(es_cat["nav"]) == 14 and len(en_cat["nav"]) == 14

    def _collect_keys(d: dict, prefix: str = "") -> set[str]:
        keys: set[str] = set()
        for k, v in d.items():
            full = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                keys |= _collect_keys(v, full)
            else:
                keys.add(full)
        return keys

    assert _collect_keys(es_cat) == _collect_keys(en_cat), "ES and EN i18n JSON schemas diverged in v6.0.0!"

    # 100% AST Triple Parity across every app/*.py file
    total_plotly = total_layout = total_guides = 0
    for py_file in sorted((PROJECT_ROOT / "app").glob("*.py")):
        code = py_file.read_text(encoding="utf-8")
        assert "C:\\" not in code and "/Users/" not in code and "/home/" not in code
        for forbidden_file in (
            "matches_canonical.parquet",
            "dim_players.parquet",
            "features_global_360.parquet",
            "features_top5_xg_360.parquet",
        ):
            assert forbidden_file not in code, f"Forbidden heavy table {forbidden_file} in {py_file.name}"

        if py_file.name != "ui_theme.py":
            for forbidden_color in ("#F1F5F9", "#94A3B8", "#FFFFFF", '"white"', "'white'"):
                assert forbidden_color not in code, f"Hardcoded color {forbidden_color} in {py_file.name}"

        tree = ast.parse(code)
        pc = lc = gc = 0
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
        assert pc == lc == gc, f"Triple AST parity failed in {py_file.name}: {pc}/{lc}/{gc}"
        total_plotly += pc
        total_layout += lc
        total_guides += gc

    assert total_plotly == total_layout == total_guides >= 42, (
        f"Expected >= 42/42/42 triple AST parity in v6.0.0, got {total_plotly}/{total_layout}/{total_guides}"
    )


def test_v6_real_storage_standard_and_git_hygiene() -> None:
    # 1) Runtime UI footprint < 25.0 MB & NO individual file >= 50.0 MB
    eager_mb = sum((PROCESSED_DIR / f).stat().st_size for f in V6_EAGER_SERVING_PARQUETS) / (1024 * 1024)
    assert eager_mb < 25.0, f"Eager UI runtime Parquets {eager_mb:.2f} MB >= 25.0 MB"

    for fpath in list(PROCESSED_DIR.glob("*.parquet")) + [p for p in MODELS_DIR.iterdir() if p.is_file()]:
        fmb = fpath.stat().st_size / (1024 * 1024)
        assert fmb < 50.0, f"Individual file {fpath.name} ({fmb:.2f} MB) >= 50.0 MB GitHub clean limit"

    # 2) Git hygiene: zero tracked secrets, API docs, playbooks, internal phase reports or raw/interim data
    res = subprocess.run(["git", "ls-files"], cwd=str(PROJECT_ROOT), capture_output=True, text=True, timeout=15)
    assert res.returncode == 0
    tracked = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
    forbidden_exact = {
        ".env",
        "AGENTS.md",
        "PLAYBOOK_PROYECTOS.md",
        "docs/APP_BLUEPRINT_ESTRUCTURA.md",
    }
    forbidden_prefixes = ("API/", "base_informativa/", "data/raw/", "data/interim/", ".agents/")
    for f in tracked:
        assert f not in forbidden_exact, f"Forbidden internal/secret file tracked in git: {f}"
        assert not f.startswith(forbidden_prefixes), f"Forbidden directory tracked in git: {f}"
        assert not re.match(r"^docs/.*PHASE.*_REPORT\.md$", f), f"Internal phase report tracked in git: {f}"


def test_v6_cloud_clean_subprocess_boot_no_pythonpath() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = ""
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, 'app'); import streamlit_app; "
            "assert streamlit_app.ASSET_CACHE_VERSION in {'v6.0.0', 'v7.0.1', 'v7.2.0', 'v7.4.0', 'v7.4.1', 'v7.5.0', 'v7.5.1', 'v7.6.0'}; "
            "assert len(streamlit_app.NAV_SECTIONS) == 14",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"Cloud subprocess boot failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"


def test_v6_all_15_views_4_modes_and_view13_interactive_controls() -> None:
    """Traverse all 15 views across ES Dark, EN Dark, EN Light, ES Light + exercise View 13 live controls."""
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    _assert_clean_render(at)

    es_nav = tr("nav", "es")
    en_nav = tr("nav", "en")

    # Verify View 10 (Schedule) & View 7 (4x4 Matrix) interactive controls in ES Dark
    at.sidebar.radio(key="sidebar_nav_radio").set_value(es_nav[9]).run()
    _assert_clean_render(at)

    # Toggle Short Tournament Mode ON -> OFF
    at.toggle(key="v6_short_tournament_toggle").set_value(True).run()
    _assert_clean_render(at)

    # Change match selector
    match_opts = at.selectbox(key="v6_match_rank_sel").options
    assert len(match_opts) >= 2, "Expected multiple upcoming fixtures in View 10"
    at.selectbox(key="v6_match_rank_sel").set_value(match_opts[1]).run()
    _assert_clean_render(at)

    # Filter by active leagues only (no empty placeholder leagues in v7.0)
    at.selectbox(key="v6_league_filter").set_value(tr("live.league_top5", "es")).run()
    _assert_clean_render(at)
    at.selectbox(key="v6_league_filter").set_value("KSA").run()
    _assert_clean_render(at)
    at.selectbox(key="v6_league_filter").set_value(tr("live.league_all", "es")).run()
    _assert_clean_render(at)

    # View 7: Change 4x4 heatmap metric selector
    at.sidebar.radio(key="sidebar_nav_radio").set_value(es_nav[6]).run()
    _assert_clean_render(at)
    metric_opts = at.selectbox(key="v6_matrix_metric_sel").options
    assert len(metric_opts) == 3
    at.selectbox(key="v6_matrix_metric_sel").set_value(metric_opts[1]).run()
    _assert_clean_render(at)
    at.selectbox(key="v6_matrix_metric_sel").set_value(metric_opts[2]).run()
    _assert_clean_render(at)

    # Full 15-view × 4-mode sweep: ES Dark -> EN Dark -> EN Light -> ES Light
    for sec in es_nav:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(sec).run()
        _assert_clean_render(at)

    at.sidebar.radio(key="sidebar_lang_radio").set_value("🌐 English").run()
    _assert_clean_render(at)
    for sec in en_nav:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(sec).run()
        _assert_clean_render(at)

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
