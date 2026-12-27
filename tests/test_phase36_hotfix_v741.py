"""Phase 36 (`v7.4.1`) Hotfix & Structural Coherence QA Gate.

Validates all 4 visual-QA hotfixes + 39-League Historical Explorer:
  1. FIX 1: Programmatic click on V10 `Ver duelo` button via AppTest (zero
     StreamlitWidgetAlreadyInstantiatedError, match actually changes) + clean league
     standings rank cap (<= 24 teams, never `#30` in Premier League).
  2. FIX 2: Global Plotly anti-clipping in `apply_stadium_plotly_layout()`
     (`automargin=True`, `title.standoff==16`, `cliponaxis=False`, dynamic margins,
     `-45°` tick rotation & `nticks=12` for >15 categorical X labels).
  3. FIX 3: Numerical sanity on `player_competitions_clutch_360.parquet` confirming
     NO active UCL icon (CR7, Messi, Lewandowski, Kylian Mbappé, Haaland) has
     simultaneous `UCL Group == 0` and `UCL KO == 0` + V5 competition category grouping.
  4. FIX 4: `club_star_dependency_360.parquet` Top-1 G+A share in realistic [5%, 70%]
     range for Top-5 clubs and `_share_to_pct_*` never double-multiplies by 100.
  5. STRUCTURAL: `league_standings_history_360.parquet` covers all 39 leagues
     (1993–2026, < 2 MB, strictly lazy — NOT in EAGER_FILES_V7); V10 has 2 tabs
     (no Peru tab); V3 hosts the 39-League Explorer + contextual Peru Factor Altitud.
  6. Full AppTest across V3, V5, V10, V13 in all 4 modes (ES/EN x Dark/Light) +
     exact AST parity (50/50/50/50/50 charts, 27/27 tables) + clean subprocess boot.
"""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "app")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import app.streamlit_app as streamlit_app_mod
import app.ui_theme as ui_theme_mod
import app.views_v4_explore as v4_mod
import app.views_v5_addons as v5_mod
import app.views_v6_live as v6_mod

HTML_TAGS_RE = re.compile(r"<(?:div|span|table|tr|td|th|style|p|h[1-6])\b", re.IGNORECASE)


def _assert_clean_render(at: AppTest) -> None:
    assert len(at.exception) == 0, f"Unhandled Streamlit exception: {at.exception}"
    assert len(at.error) == 0, f"Streamlit error rendered: {at.error}"
    assert len(at.warning) == 0, f"Unexpected Streamlit warning: {at.warning}"
    for md in at.markdown:
        val = str(md.value)
        for line in val.splitlines():
            if line.startswith("    ") and HTML_TAGS_RE.search(line):
                raise AssertionError(f"CommonMark-escaped indented HTML detected: {line[:120]}")


def test_v741_fix2_global_plotly_anti_clipping_layout() -> None:
    theme = ui_theme_mod.DARK_THEME

    # 1) Horizontal bar chart -> margin.l >= 140, automargin=True, cliponaxis=False
    fig_h = go.Figure(
        go.Bar(
            x=[75.0, 55.0],
            y=["#1 · Doble Oportunidad 1X", "#2 · Over 2.5 Goles"],
            orientation="h",
            text=["75.0%", "55.0%"],
            textposition="outside",
        )
    )
    ui_theme_mod.apply_stadium_plotly_layout(fig_h, theme, height=340, show_legend=False)
    assert fig_h.layout.margin.l >= 140
    assert fig_h.layout.yaxis.automargin is True
    assert fig_h.layout.xaxis.automargin is True
    assert fig_h.layout.yaxis.title.standoff == 16
    assert fig_h.layout.xaxis.title.standoff == 16
    assert fig_h.data[0].cliponaxis is False

    # 2) Vertical bar with outside text + >15 categorical X labels -> tickangle=-45, nticks=12, margin.b>=70, margin.t>=60
    seasons = [f"{y}/{y+1}" for y in range(2000, 2025)]
    fig_v = go.Figure(
        go.Bar(
            x=seasons,
            y=np.linspace(15.0, 40.0, len(seasons)),
            text=[f"{v:.1f}%" for v in np.linspace(15.0, 40.0, len(seasons))],
            textposition="outside",
        )
    )
    ui_theme_mod.apply_stadium_plotly_layout(fig_v, theme, height=380, show_legend=True)
    assert fig_v.layout.margin.t >= 60
    assert fig_v.layout.margin.b >= 70
    assert fig_v.layout.xaxis.tickangle == -45
    assert fig_v.layout.xaxis.nticks == 12
    assert fig_v.data[0].cliponaxis is False


def test_v741_fix3_ucl_icons_non_zero_and_v5_comp_categories() -> None:
    cc = pd.read_parquet(PROCESSED_DIR / "player_competitions_clutch_360.parquet")
    # Every active/elite UCL icon MUST have non-zero UCL Group AND non-zero UCL KO!
    ucl_icons = {
        "Cristiano Ronaldo": 2371,
        "Lionel Messi": 2097,
        "Robert Lewandowski": 227,
        "Kylian Mbappé": 3423,
        "Erling Haaland": 8260,
    }
    for name, uid in ucl_icons.items():
        sub = cc[cc["understat_player_id"] == uid]
        assert not sub.empty, f"{name} (uid={uid}) missing from player_competitions_clutch_360.parquet"
        grp_ga = int(sub["ga_ucl_group"].sum())
        ko_ga = int(sub["ga_ucl_ko"].sum())
        assert not (grp_ga == 0 and ko_ga == 0), f"{name} has 0 UCL Group AND 0 UCL KO!"
        assert grp_ga > 0 and ko_ga > 0, f"{name} expected positive UCL Group ({grp_ga}) & KO ({ko_ga})"

    # Specific check for Kylian Mbappé root fix (US_3423 <-> TM_342229)
    mb = cc[cc["understat_player_id"] == 3423]
    assert int(mb["ga_ucl_group"].sum()) >= 60
    assert int(mb["ga_ucl_ko"].sum()) >= 20
    assert int(mb["clutch_ga_75plus"].sum()) >= 90
    assert int(mb["exact_final_goals"].sum()) >= 5

    # Competition category grouping maps all raw competitions cleanly
    gg = pd.read_parquet(PROCESSED_DIR / "goat_all_goals_360.parquet")
    cats = gg["competition"].map(v4_mod._classify_goat_comp_category)
    assert cats.isna().sum() == 0
    assert "UEFA Champions League (Total)" in set(cats)
    assert "Liga Doméstica (Todas)" in set(cats)
    assert "Copas Nacionales" in set(cats)


def test_v741_fix4_club_star_dependency_scale_realistic() -> None:
    dep = pd.read_parquet(PROCESSED_DIR / "club_star_dependency_360.parquet")
    pct_s = v4_mod._share_to_pct_series(dep["top1_ga_share"]).dropna()
    assert float(pct_s.min()) >= 5.0
    assert float(pct_s.max()) <= 70.0

    # No double-multiplication!
    assert abs(v4_mod._share_to_pct_scalar(16.58) - 16.58) < 1e-6
    assert abs(v4_mod._share_to_pct_scalar(0.236) - 23.6) < 1e-6

    rm16 = dep[(dep["team_name"] == "Real Madrid") & (dep["season_start_year"] == 2016)]
    assert not rm16.empty
    rm16_pct = v4_mod._share_to_pct_scalar(rm16.iloc[0]["top1_ga_share"])
    assert 10.0 <= rm16_pct <= 35.0, f"Unexpected Real Madrid 2016/17 share: {rm16_pct}"

    fcb11 = dep[(dep["team_name"].astype(str).str.contains("Barcelona", na=False)) & (dep["season_start_year"] == 2011)]
    assert not fcb11.empty
    fcb11_pct = v4_mod._share_to_pct_scalar(fcb11.iloc[0]["top1_ga_share"])
    assert 25.0 <= fcb11_pct <= 55.0, f"Unexpected Barcelona 2011/12 share: {fcb11_pct}"


def test_v741_structural_39_leagues_standings_lazy_and_budgets() -> None:
    fpath = PROCESSED_DIR / "league_standings_history_360.parquet"
    assert fpath.exists(), "Missing league_standings_history_360.parquet"
    size_mb = fpath.stat().st_size / (1024 * 1024)
    assert size_mb < 2.0, f"league_standings_history_360.parquet too big: {size_mb:.2f} MB"
    assert "league_standings_history_360.parquet" not in set(streamlit_app_mod.EAGER_FILES_V7)

    df = pd.read_parquet(fpath)
    assert int(df["league_code"].nunique()) >= 39, f"Expected >= 39 leagues, got {df['league_code'].nunique()}"
    assert "PER" in set(df["league_code"].astype(str))
    peru_stages = set(df[df["league_code"].astype(str) == "PER"]["stage_group"].astype(str))
    assert {"Todas", "Apertura", "Clausura", "Playoffs"}.issubset(peru_stages)

    # Verify V10 standings lookup NEVER produces phantom >24 team tables
    st_e0, pos_e0 = v6_mod._compute_league_standings(pd.DataFrame(), "E0", lang="es", cache_version="v7.4.1")
    assert not st_e0.empty and len(st_e0) <= 20
    assert all(1 <= v <= 20 for v in pos_e0.values())

    # Version sync & budgets
    assert streamlit_app_mod.ASSET_CACHE_VERSION in {"v7.4.1", "v7.5.0", "v7.5.1", "v7.6.0"}
    for mod in (ui_theme_mod, v4_mod, v5_mod, v6_mod):
        assert mod.MODULE_VERSION == streamlit_app_mod.ASSET_CACHE_VERSION
    eager_mb = sum((PROCESSED_DIR / fn).stat().st_size for fn in streamlit_app_mod.EAGER_FILES_V7 if (PROCESSED_DIR / fn).exists()) / (1024 * 1024)
    assert eager_mb < 25.0
    for pf in list(PROCESSED_DIR.glob("*.parquet")) + [p for p in MODELS_DIR.iterdir() if p.is_file()]:
        assert (pf.stat().st_size / (1024 * 1024)) < 50.0


def test_v741_exact_ast_parity_and_clean_subprocess() -> None:
    tot_p = tot_l = tot_g = tot_cfg = tot_th = tot_tbl = tot_leg = 0
    for py_file in sorted((PROJECT_ROOT / "app").glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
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

    env = os.environ.copy()
    env["PYTHONPATH"] = ""
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, 'app'); import streamlit_app; "
            "assert streamlit_app.ASSET_CACHE_VERSION in {'v7.4.1', 'v7.5.0', 'v7.5.1', 'v7.6.0'}; "
            "assert len(streamlit_app.NAV_SECTIONS) == 14",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"Subprocess boot failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"


def test_v741_fix1_v10_ver_duelo_click_and_views_4_modes() -> None:
    """Programmatically click `Ver duelo` in V10 (zero crash!) and verify V3 (incl. PER), V5, V10, V13 in all 4 modes."""
    for lang in ("es", "en"):
        for dark in (True, False):
            at = AppTest.from_file(str(APP_PATH), default_timeout=45)
            at.session_state["lang"] = lang
            at.session_state["dark_mode"] = dark
            at.session_state["active_view_idx"] = 9  # V10
            at.run()
            _assert_clean_render(at)

            # V10 must NOT have Peru tab anymore
            assert not any(r.key == "v10_peru_stage_sel" for r in at.radio)

            # FIX 1: Click second `Ver duelo` button (`v10_pick_row_1`) -> MUST NOT crash & MUST switch match!
            before_sel = at.session_state["v6_match_rank_sel"]
            pick_btns = [b for b in at.button if b.key == "v10_pick_row_1"]
            if pick_btns:
                pick_btns[0].click().run()
                _assert_clean_render(at)
                after_sel = at.session_state["v6_match_rank_sel"]
                assert after_sel != before_sel, "Clicking `Ver duelo` did not switch the selected fixture!"

            # Navigate to V3 (check 39-League Explorer + switch to Liga 1 Peru), V5, V13
            for v_idx in (2, 4, 12):
                nav_radio = [r for r in at.radio if r.key == "sidebar_nav_radio"][0]
                nav_radio.set_value(nav_radio.options[v_idx]).run()
                _assert_clean_render(at)

                if v_idx == 2:
                    # Select Liga 1 Perú in V3 39-League Explorer and verify contextual Factor Altitud renders cleanly
                    lg_sb = [s for s in at.selectbox if s.key == "v3_hist_league_sel"]
                    assert len(lg_sb) == 1, "Missing 39-league selector in V3!"
                    per_opt = next((o for o in lg_sb[0].options if "[PER]" in o or "(PER)" in o), None)
                    assert per_opt is not None, "PER missing from V3 39-league selector!"
                    lg_sb[0].set_value(per_opt).run()
                    _assert_clean_render(at)
                    md_v3 = "\n".join(str(m.value) for m in at.markdown)
                    assert "city_approx_msnm" in md_v3
                    assert ("limited_1y" in md_v3 or "multi_season_2y" in md_v3)
                elif v_idx == 4:
                    # V5 must display official club scope note and grouped competition selector
                    cap_v5 = "\n".join(str(c.value) for c in at.caption)
                    assert ("clubes oficiales" in cap_v5.lower()) or ("official club" in cap_v5.lower())
                    comp_sb = [s for s in at.selectbox if s.key == "goat_comp_sel"][0]
                    assert "Liga Doméstica (Todas)" in comp_sb.options
                    assert "UEFA Champions League (Total)" in comp_sb.options
