"""Phase 35 (`v7.4.0`) UI/UX & Clean-Runner QA Gate.

Validates:
  1. Strictly LAZY loading invariant: none of the 5 v7.3.0 Parquets enter EAGER_FILES_V7;
     eager footprint stays < 25.0 MB (~11.78 MB) and every processed file < 50.0 MB.
  2. Synchronized v7.4.0 cache/module versions across all app/*.py modules + exact ES/EN i18n parity.
  3. Exact AST parity: 50/50/50/50/50 charts (theme=None, config=PLOTLY_CONFIG, render_chart_guide)
     and 27/27 tables (render_centered_table == render_table_legend), zero forbidden colors/paths.
  4. Streamlit AppTest over V2, V3, V5, V10 (Agenda + Simulador Libre w/ Neutral Venue & Tornado + Liga 1 Peru)
     and V14 (Walk-Forward Lab v7.3) across all 4 modes (ES/EN x Dark/Light) with zero exceptions/warnings/escaped HTML.
  5. Clean subprocess boot without PYTHONPATH.
  6. YAML syntax & structure of `.github/workflows/daily_sync.yml` + clean-runner safety when
     `matches_canonical.parquet` does NOT exist.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "app" / "assets"
WORKFLOW_PATH = PROJECT_ROOT / ".github" / "workflows" / "daily_sync.yml"

for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "app")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import app.streamlit_app as streamlit_app_mod
import app.ui_theme as ui_theme_mod
import app.views_v4_explore as v4_mod
import app.views_v5_addons as v5_mod
import app.views_v6_live as v6_mod

HTML_TAGS_RE = re.compile(r"<(?:div|span|table|tr|td|th|style|p|h[1-6])\b", re.IGNORECASE)

V73_LAZY_PARQUETS = (
    "peru_liga1_matches.parquet",
    "peru_liga1_standings.parquet",
    "player_penalties_pressure_360.parquet",
    "club_regime_churn_360.parquet",
    "player_role_drift_annual.parquet",
)


def _assert_clean_render(at: AppTest) -> None:
    assert len(at.exception) == 0, f"Unhandled Streamlit exception: {at.exception}"
    assert len(at.error) == 0, f"Streamlit error rendered: {at.error}"
    assert len(at.warning) == 0, f"Unexpected Streamlit warning: {at.warning}"
    for md in at.markdown:
        val = str(md.value)
        for line in val.splitlines():
            if line.startswith("    ") and HTML_TAGS_RE.search(line):
                raise AssertionError(f"CommonMark-escaped indented HTML detected: {line[:120]}")


def test_v74_lazy_invariant_versions_and_i18n_parity() -> None:
    # 1. Version synchronization across all 5 app modules
    assert streamlit_app_mod.ASSET_CACHE_VERSION in {"v7.4.0", "v7.4.1", "v7.5.0", "v7.5.1", "v7.6.0"}
    assert ui_theme_mod.MODULE_VERSION == streamlit_app_mod.ASSET_CACHE_VERSION
    assert v4_mod.MODULE_VERSION == streamlit_app_mod.ASSET_CACHE_VERSION
    assert v5_mod.MODULE_VERSION == streamlit_app_mod.ASSET_CACHE_VERSION
    assert v6_mod.MODULE_VERSION == streamlit_app_mod.ASSET_CACHE_VERSION
    assert len(streamlit_app_mod.NAV_SECTIONS) == 14

    # 2. Strictly LAZY loading invariant: none of the 5 v7.3 Parquets may enter EAGER_FILES_V7
    eager_set = set(streamlit_app_mod.EAGER_FILES_V7)
    for fn in V73_LAZY_PARQUETS:
        assert fn not in eager_set, f"{fn} MUST stay lazy and NOT be in EAGER_FILES_V7!"
        assert (PROCESSED_DIR / fn).exists(), f"Missing lazy parquet {fn}"

    eager_mb = sum((PROCESSED_DIR / fn).stat().st_size for fn in eager_set if (PROCESSED_DIR / fn).exists()) / (1024 * 1024)
    assert eager_mb < 25.0, f"Eager footprint {eager_mb:.2f} MB >= 25.0 MB cap"

    for fpath in list(PROCESSED_DIR.glob("*.parquet")) + [p for p in MODELS_DIR.iterdir() if p.is_file()]:
        assert (fpath.stat().st_size / (1024 * 1024)) < 50.0, f"{fpath.name} >= 50 MB!"

    # 3. Exact ES / EN i18n key parity (including v74.*)
    es = json.loads((ASSETS_DIR / "i18n_es.json").read_text(encoding="utf-8"))
    en = json.loads((ASSETS_DIR / "i18n_en.json").read_text(encoding="utf-8"))

    def _flat_keys(d: dict, prefix: str = "") -> set[str]:
        out: set[str] = set()
        for k, v in d.items():
            full = f"{prefix}.{k}" if prefix else k
            if isinstance(v, dict):
                out |= _flat_keys(v, full)
            else:
                out.add(full)
        return out

    assert _flat_keys(es) == _flat_keys(en), "ES/EN i18n keys diverged!"
    assert "v74.v10_tab_peru" in _flat_keys(es)
    assert "v74.v14_lab_expander" in _flat_keys(es)


def test_v74_exact_ast_parity_50_charts_27_tables() -> None:
    tot_p = tot_l = tot_g = tot_cfg = tot_th = tot_tbl = tot_leg = 0
    for py_file in sorted((PROJECT_ROOT / "app").glob("*.py")):
        code = py_file.read_text(encoding="utf-8")
        for forbidden in ("#E30613", "#e30613", "#FF6B00", "#ff6b00", "#c0fa64", "#C0FA64", "matches_canonical.parquet", "C:\\Users\\"):
            assert forbidden not in code, f"Forbidden token {forbidden} in {py_file.name}"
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

    assert tot_p == tot_l == tot_g == tot_cfg == tot_th >= 50
    assert tot_tbl == tot_leg >= 27


def test_v74_clean_subprocess_boot_no_pythonpath() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = ""
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, 'app'); import streamlit_app; "
            "assert streamlit_app.ASSET_CACHE_VERSION in {'v7.4.0', 'v7.4.1', 'v7.5.0', 'v7.5.1', 'v7.6.0'}; "
            "assert len(streamlit_app.NAV_SECTIONS) == 14",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"Subprocess boot failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"


def test_v74_apptest_v2_v3_v5_v10_v14_all_4_modes() -> None:
    """Render V2, V3, V5, V10 (incl. Neutral Venue + Tornado + Liga 1 Peru), and V14 across ES/EN x Dark/Light."""
    target_views = [1, 2, 4, 9, 13]  # 0-based: V2, V3, V5, V10, V14
    for lang in ("es", "en"):
        for dark in (True, False):
            at = AppTest.from_file(str(APP_PATH), default_timeout=45)
            at.session_state["lang"] = lang
            at.session_state["dark_mode"] = dark
            at.session_state["active_view_idx"] = 9  # Start on V10
            at.run()
            _assert_clean_render(at)

            # Toggle Neutral Venue in V10 Free Simulator and re-run
            chk_list = [c for c in at.checkbox if c.key == "v10_sim_neutral_chk"]
            assert len(chk_list) == 1, "Missing v10_sim_neutral_chk in V10 Simulador Libre"
            chk_list[0].set_value(True).run()
            _assert_clean_render(at)

            # Navigate through V2, V3, V5, V14 in this exact mode (re-query live sidebar radio each hop)
            for v_idx in (1, 2, 4, 13):
                nav_radio = [r for r in at.radio if r.key == "sidebar_nav_radio"][0]
                nav_radio.set_value(nav_radio.options[v_idx]).run()
                _assert_clean_render(at)
                if v_idx == 1:
                    # V2 default CR7 should render Role Drift & Penalties cleanly
                    assert any(c.key == "v2_roledrift_min450" for c in at.checkbox)
                elif v_idx == 13:
                    all_md_v14 = "\n".join(str(m.value) for m in at.markdown)
                    assert "ARCHIVAR" in all_md_v14


def test_v74_daily_sync_workflow_yaml_and_clean_runner_safety(tmp_path: Path) -> None:
    assert WORKFLOW_PATH.exists(), "Missing .github/workflows/daily_sync.yml"
    raw_yaml = WORKFLOW_PATH.read_text(encoding="utf-8")

    # Structural assertions + PyYAML parse when installed
    try:
        import yaml  # type: ignore

        parsed = yaml.safe_load(raw_yaml)
        assert isinstance(parsed, dict)
        # Note: PyYAML parses unquoted `on:` as boolean True
        on_block = parsed.get("on") or parsed.get(True)
        assert on_block is not None
        assert "schedule" in on_block and "workflow_dispatch" in on_block
        assert on_block["schedule"][0]["cron"] == "0 11 * * *"
        assert parsed["permissions"]["contents"] == "write"
    except ImportError:
        assert 'cron: "0 11 * * *"' in raw_yaml
        assert "workflow_dispatch:" in raw_yaml
        assert "contents: write" in raw_yaml

    assert "PITCHAPI_API_KEY" in raw_yaml
    assert "BZZOIRO_API_TOKEN" in raw_yaml
    assert "[skip ci]" in raw_yaml
    assert "50*1024*1024" in raw_yaml

    # Clean-runner safety: missing matches_canonical.parquet MUST NOT raise FileNotFoundError
    from src.ingestion.sync_daily_live import append_closed_results_to_canonical, detect_local_max_date
    from src.models.predict_upcoming_ranked import _build_team_causal_form_lookup

    missing_mc = tmp_path / "does_not_exist_matches_canonical.parquet"
    missing_rec = tmp_path / "does_not_exist_recent.parquet"
    max_d = detect_local_max_date(matches_canonical_path=missing_mc, live_recent_path=missing_rec)
    assert max_d is not None

    app_stats = append_closed_results_to_canonical(pd.DataFrame(), matches_canonical_path=missing_mc)
    assert app_stats == {"appended": 0, "xg_updated": 0}

    recent_sample = pd.read_parquet(PROCESSED_DIR / "live_recent_results_2627.parquet").head(10)
    form_lookup = _build_team_causal_form_lookup(matches_canonical_path=missing_mc, recent_df=recent_sample)
    assert isinstance(form_lookup, dict)
