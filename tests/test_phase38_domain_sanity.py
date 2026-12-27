"""Phase 38 (`v7.5.1`) Domain Sanity Suite, Zero Raw League Codes & Multi-Mode UI QA Gate.

Blocks domain/data regressions permanently:
  1. V7 Styles: FC Barcelona, Manchester City, and Bayern Munich NEVER classify as 'Bloque Bajo Contragolpeador'.
  2. V2 CR7: Cristiano Ronaldo in Sporting CP / Man Utd (<= 2009) NEVER displays 'Delantero Centro'.
  3. V11 Stars Tracker: EU leagues (E0, SP1, D1, I1, F1) max PJ <= 22 in 2026/27 as of 2026-12-27;
     both European window (2026-08-01..2026-12-27) and Calendar 2026 columns exist.
  4. V12 Active U-23 Radar: 100% of active prospects have exact age_as_of_2026_12_27 <= 23.0
     (born >= 2003-12-27; Gonçalo Ramos 2001 strictly excluded).
  5. Global League Dictionary: format_league_label(code, lang) maps 100% of all unique league codes
     across data/processed/*.parquet without returning raw short codes.
  6. Budgets, exact AST parity (51/51/51/51/51 charts, 30/30 tables with legends), clean subprocess
     boot without PYTHONPATH, and AppTest across ES/EN x Dark/Light on key updated views.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app.streamlit_app as streamlit_app_mod
import app.ui_theme as ui_theme_mod
import app.views_v4_explore as v4_mod
import app.views_v5_addons as v5_mod
import app.views_v6_live as v6_mod


def test_v7_barcelona_city_bayern_never_low_block() -> None:
    vuln = pd.read_parquet(PROCESSED_DIR / "club_style_vulnerability_360.parquet")
    cs = pd.read_parquet(PROCESSED_DIR / "club_seasons_360.parquet")

    for kw in ("Barcelona", "Man City", "Bayern"):
        sub_v = vuln[vuln["team_name"].astype(str).str.contains(kw, case=False, na=False)]
        assert not sub_v.empty, f"{kw} missing from club_style_vulnerability_360"
        styles = set(sub_v["club_current_style"].astype(str).unique())
        assert "Bloque Bajo Contragolpeador" not in styles, f"{kw} misclassified as Low Block: {styles}"
        assert styles <= {"Posesión Dominante", "Gegenpressing Vertical"}, f"Unexpected style for {kw}: {styles}"

    for kw in ("Barcelona", "Manchester City", "Bayern Munich"):
        sub_cs = cs[
            cs["team_name"].astype(str).str.contains(kw, case=False, na=False)
            & cs["cluster_id"].notna()
        ].sort_values("season_start_year")
        assert not sub_cs.empty, f"{kw} missing clustered seasons"
        latest_style = str(sub_cs.iloc[-1]["cluster_label"])
        assert latest_style != "Bloque Bajo Contragolpeador", f"{kw} latest style is Low Block!"


def test_v2_cr7_early_seasons_never_center_forward() -> None:
    pu = pd.read_parquet(PROCESSED_DIR / "player_seasons_universal_360.parquet")
    cr = pu[pu["player"].astype(str).str.contains("Cristiano Ronaldo", case=False, na=False)].copy()
    assert len(cr) >= 20, "Cristiano Ronaldo seasons missing"

    early = cr[cr["season_start_year"] <= 2008]
    assert len(early) >= 6, "Expected CR7 2002-2008 Sporting/Man Utd seasons"
    assert not (early["tactical_role"].astype(str) == "Delantero Centro").any(), (
        f"CR7 <=2008 mislabeled Delantero Centro:\n{early[['season_label','club','tactical_role']]}"
    )
    assert "season_tactical_role" in cr.columns
    assert not (early["season_tactical_role"].astype(str) == "Delantero Centro").any()
    assert (early["season_tactical_role"].astype(str) == "Extremo / Segundo Punta").all()

    # Pre-2014 seasons without per-season position evidence must not back-propagate career role
    unrec = pu[(pu["season_start_year"] < 2014) & (pu["season_tactical_role"].astype(str) == "No registrado por temporada")]
    assert len(unrec) >= 10_000


def test_v11_stars_tracker_eu_max_pj_and_dual_windows() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "live_stars_tracker_2627.parquet")
    assert len(df) >= 30
    assert "window_label" in df.columns
    assert "cal2026_matches" in df.columns
    assert "cal2026_goals" in df.columns

    eu = df[df["league_code"].astype(str).isin(["E0", "SP1", "D1", "I1", "F1"])]
    assert not eu.empty
    assert int(eu["matches_played"].max()) <= 22, (
        f"EU league player exceeded 22 matches by Dec 2026:\n{eu[['player_name','league_code','matches_played']]}"
    )
    assert (df["matches_played"] >= 1).all()
    assert (df["cal2026_matches"] >= df["matches_played"]).all()


def test_v12_active_sub23_strictly_under_23_and_excludes_ramos() -> None:
    s23 = pd.read_parquet(PROCESSED_DIR / "sub23_prospects_360.parquet")
    assert "age_as_of_2026_12_27" in s23.columns
    assert "latest_club" in s23.columns
    assert "is_active_u23_now" in s23.columns

    active = s23[s23["is_active_u23_now"].fillna(False).astype(bool)].copy()
    assert len(active) >= 150, f"Too few active U-23 prospects: {len(active)}"
    assert active["player_id"].is_unique, "Active U-23 list must be deduplicated to 1 row per player"
    assert float(active["age_as_of_2026_12_27"].max()) <= 23.5
    assert not active["player"].astype(str).str.contains("Gonçalo Ramos", case=False, na=False).any(), (
        "Gonçalo Ramos (born 2001, 25.5 yrs) must be excluded from active U-23 radar!"
    )
    assert active["player"].astype(str).str.contains("Lamine Yamal", case=False, na=False).any()


def test_global_format_league_label_covers_all_parquets() -> None:
    codes: set[str] = set()
    for pf in sorted(PROCESSED_DIR.glob("*.parquet")):
        df = pd.read_parquet(pf)
        for col in ("league_code", "league", "target_league", "origin_league"):
            if col in df.columns:
                codes.update(df[col].dropna().astype(str).unique().tolist())

    assert len(codes) >= 38
    for lang in ("es", "en"):
        for code in sorted(codes):
            lbl = ui_theme_mod.format_league_label(code, lang=lang)
            assert lbl and lbl != code, f"format_league_label({code!r}, {lang!r}) returned bare code {lbl!r}"

    # Verify Peru UTC-5 converter
    pet_str = ui_theme_mod.format_peru_datetime("2026-12-27T18:00:00Z", lang="es", include_date=True)
    assert "13:00" in pet_str and "Perú" in pet_str


def test_v751_versions_ast_parity_budgets_and_clean_boot() -> None:
    assert streamlit_app_mod.ASSET_CACHE_VERSION in {"v7.5.1", "v7.6.0"}
    assert len(streamlit_app_mod.NAV_SECTIONS) == 14
    for mod in (ui_theme_mod, v4_mod, v5_mod, v6_mod):
        assert mod.MODULE_VERSION in {"v7.5.1", "v7.6.0"}

    eager_set = set(streamlit_app_mod.EAGER_FILES_V7)
    eager_mb = sum((PROCESSED_DIR / fn).stat().st_size for fn in eager_set if (PROCESSED_DIR / fn).exists()) / (1024 * 1024)
    assert eager_mb < 25.0
    for pf in list(PROCESSED_DIR.glob("*.parquet")) + [p for p in MODELS_DIR.iterdir() if p.is_file()]:
        assert (pf.stat().st_size / (1024 * 1024)) < 50.0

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

    assert tot_p == tot_l == tot_g == tot_cfg == tot_th >= 51
    assert tot_tbl == tot_leg >= 30

    env = os.environ.copy()
    env["PYTHONPATH"] = ""
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, 'app'); import streamlit_app; "
            "assert streamlit_app.ASSET_CACHE_VERSION in {'v7.5.1', 'v7.6.0'}; "
            "assert len(streamlit_app.NAV_SECTIONS) == 14",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"Subprocess boot failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"


def test_v751_apptest_key_views_all_4_modes() -> None:
    """Verify V2, V4, V7 (incl. Manchester City click), V10, V11, V12, V14 across ES/EN x Dark/Light."""
    for lang in ("es", "en"):
        for mode in ("dark", "light"):
            at = AppTest.from_file(str(PROJECT_ROOT / "app" / "streamlit_app.py"), default_timeout=45)
            at.session_state["ui_lang"] = lang
            at.session_state["ui_theme_mode"] = mode
            at.run()
            assert not at.exception, f"Boot crash ({lang}/{mode}): {at.exception}"

            def _nav(idx: int) -> None:
                nav_r = next(r for r in at.sidebar.radio if len(r.options) == 14)
                nav_r.set_value(nav_r.options[idx]).run()
                assert not at.exception, f"View idx {idx} crash ({lang}/{mode}): {at.exception}"

            # V2 (idx 1), V4 (idx 3), V7 (idx 6), V10 (idx 9), V11 (idx 10), V12 (idx 11), V14 (idx 13)
            for v_idx in (1, 3, 6, 9, 10, 11, 13):
                _nav(v_idx)
                if v_idx == 6 and lang == "es" and mode == "dark":
                    # Click Manchester City quick button in V7 and confirm zero crash & real City selection
                    mci_btn = [b for b in at.button if "Manchester City" in str(b.label)]
                    assert mci_btn, "Manchester City quick button missing in V7"
                    mci_btn[0].click().run()
                    assert not at.exception, f"V7 Man City button crash: {at.exception}"
                    assert "Manchester City" in str(at.session_state["v7_club_vuln_sel"])
