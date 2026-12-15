"""Automated Bilingual (ES + EN × Dark + Light), AST Parity, Cloud Boot & v5.0.0 QA Gate (Phase 22)."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys

from streamlit.testing.v1 import AppTest

from app.streamlit_app import ASSET_CACHE_VERSION, NAV_SECTIONS
from app.ui_theme import load_i18n_catalog, tr
from src.models.common import MODELS_DIR, PROCESSED_DIR, PROJECT_ROOT


APP_PATH = str(PROJECT_ROOT / "app" / "streamlit_app.py")
HTML_TAGS_RE = re.compile(r"<(?:div|table|span|tr|td|th|style)\b", re.IGNORECASE)

EAGER_SERVING_PARQUETS = [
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


def test_i18n_catalogs_symmetry_and_tr_helper() -> None:
    es_cat = load_i18n_catalog("es")
    en_cat = load_i18n_catalog("en")
    assert set(es_cat.keys()) == set(en_cat.keys())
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

    assert _collect_keys(es_cat) == _collect_keys(en_cat), "ES and EN i18n JSON schemas diverged!"
    assert "Platform" in tr("v1.hero_title", "en")
    assert "Plataforma" in tr("v1.hero_title", "es")
    assert tr("ui.why_chart", "en").startswith("🎯 Why")
    assert tr("ui.why_chart", "es").startswith("🎯 ¿Por qué")


def test_v5_ast_triple_parity_cache_version_hygiene_and_budget() -> None:
    assert ASSET_CACHE_VERSION == "v5.0.0"
    assert len(NAV_SECTIONS) == 14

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
            assert forbidden_file not in code, f"Forbidden heavy table {forbidden_file} referenced in {py_file.name}"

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

    assert total_plotly == 39 and total_layout == 39 and total_guides == 39, (
        f"Expected 39/39/39 AST parity in v5.0.0, got {total_plotly}/{total_layout}/{total_guides}"
    )

    # Zero hardcoded OS paths across src/
    for src_file in sorted((PROJECT_ROOT / "src").rglob("*.py")):
        txt = src_file.read_text(encoding="utf-8")
        assert "C:\\" not in txt and "/Users/" not in txt and "/home/" not in txt, (
            f"Hardcoded OS path in {src_file.relative_to(PROJECT_ROOT)}"
        )

    # Runtime UI footprint < 15.0 MB & combined repo budget <= 62.00 MB & max file < 40 MB
    eager_mb = sum((PROCESSED_DIR / f).stat().st_size for f in EAGER_SERVING_PARQUETS) / (1024 * 1024)
    assert eager_mb < 15.0, f"Eager runtime Parquets {eager_mb:.2f} MB >= 15.0 MB"

    proc_files = list(PROCESSED_DIR.glob("*.parquet"))
    mod_files = [p for p in MODELS_DIR.iterdir() if p.is_file()]
    for fpath in proc_files + mod_files:
        assert (fpath.stat().st_size / (1024 * 1024)) < 40.0, f"File {fpath.name} >= 40 MB"

    proc_mb = sum(p.stat().st_size for p in proc_files) / (1024 * 1024)
    models_mb = sum(p.stat().st_size for p in mod_files) / (1024 * 1024)
    assert (proc_mb + models_mb) <= 62.0, f"Combined repo budget {proc_mb + models_mb:.2f} MB > 62.00 MB"


def test_v5_cloud_clean_subprocess_boot_no_pythonpath() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = ""
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, 'app'); import streamlit_app; "
            "assert streamlit_app.ASSET_CACHE_VERSION == 'v5.0.0'; "
            "assert len(streamlit_app.NAV_SECTIONS) == 14",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"Cloud subprocess boot failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"


def test_all_14_views_bilingual_es_en_and_dark_light_modes() -> None:
    """Traverse all 14 views across ES Dark, ES Light, EN Dark, and EN Light + v5.0 toggles."""
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    _assert_clean_render(at)
    assert at.session_state["lang"] == "es"
    assert at.session_state["dark_mode"] is True

    es_nav = tr("nav", "es")
    en_nav = tr("nav", "en")

    # 1. ES + Dark (14 views)
    for sec in es_nav:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(sec).run()
        _assert_clean_render(at)

    # 2. Switch to EN + Dark (14 views)
    at.sidebar.radio(key="sidebar_lang_radio").set_value("🌐 English").run()
    assert at.session_state["lang"] == "en"
    _assert_clean_render(at)
    for sec in en_nav:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(sec).run()
        _assert_clean_render(at)

    # 3. Toggle to Light Mode in EN (14 views)
    at.sidebar.button(key="btn_theme_toggle").click().run()
    assert at.session_state["dark_mode"] is False
    for sec in en_nav:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(sec).run()
        _assert_clean_render(at)

    # 4. Switch back to ES + Light (14 views)
    at.sidebar.radio(key="sidebar_lang_radio").set_value("🌐 Español").run()
    assert at.session_state["lang"] == "es"
    for sec in es_nav:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(sec).run()
        _assert_clean_render(at)


def test_v5_interactive_toggles_universal_tiers_zones_and_cyclical_audit() -> None:
    """Verify View 2 (2002-2026 vs Optical, Tiers A-E, Clash Zones/On-Off), View 7 (GOAT A-E), and Views 9/10/13 (Cyclical vs OLS)."""
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    es_nav = tr("nav", "es")

    # View 2: Historical 2002-2026 + GOAT Duel 1v1 (Messi vs CR7) + Optical Modern toggle
    at.sidebar.radio(key="sidebar_nav_radio").set_value(es_nav[1]).run()
    _assert_clean_render(at)
    at.button(key="btn_duel_1").click().run()
    _assert_clean_render(at)
    at.radio(key="player_scope_mode").set_value(tr("v2.scope_opt", "es")).run()
    _assert_clean_render(at)
    at.radio(key="player_scope_mode").set_value(tr("v2.scope_hist", "es")).run()
    _assert_clean_render(at)

    # View 7: GOAT Lab Universal 2002-2026 (Clase A-E) vs Modern Optical
    at.sidebar.radio(key="sidebar_nav_radio").set_value(es_nav[6]).run()
    _assert_clean_render(at)
    at.radio(key="goat_scope_mode").set_value(tr("v2.scope_opt", "es")).run()
    _assert_clean_render(at)
    at.radio(key="goat_scope_mode").set_value(tr("v2.scope_hist", "es")).run()
    _assert_clean_render(at)

    # Views 9, 10, 13: Cyclical Corroboration vs OLS selectors
    for view_idx, sel_key in [(8, "cyc_sel_players"), (9, "cyc_sel_transfers"), (12, "cyc_sel_clubs")]:
        at.sidebar.radio(key="sidebar_nav_radio").set_value(es_nav[view_idx]).run()
        _assert_clean_render(at)
        opts = at.selectbox(key=sel_key).options
        assert len(opts) >= 8, f"Expected >= 8 trajectories in {sel_key}"
        at.selectbox(key=sel_key).set_value(opts[1]).run()
        _assert_clean_render(at)
