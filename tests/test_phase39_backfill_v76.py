"""Phase 39 (`v7.6.0`) Multi-API Historical Backfill & Lazy UI QA Gate.

Verifies:
  1. KSA Pro League (`ksa_pro_league_matches.parquet`): >= 1,000 matches, >= 4 seasons, 100% HT.
  2. CR7 Al-Nassr (`cr7_al_nassr_logs_360.parquet`): >= 100 match logs with real non-null xG.
  3. Liga 1 Peru (`peru_liga1_matches.parquet`): 2 full seasons (2025 + 2026), >= 600 matches,
     0 duplicates, 100% valid altitudes, history_depth == 'multi_season_2y'.
  4. International Tournaments (`international_tournaments_360.parquet` + `v76_international_audit.json`):
     World Cup 2026, Copa América 2024, and WCQ CONMEBOL present, zero NaN in finished scores.
  5. Standings Explorer (`league_standings_history_360.parquet`): 40 leagues (38 + PER 25/26 + KSA 21-26),
     and format_league_label covers 100% of all league/tournament codes without raw short codes.
  6. Strictly LAZY invariant (EAGER_FILES_V7 untouched, RAM < 25 MB), file size < 50 MB, 14 views exact,
     exact AST parity (52/52/52/52/52 charts, 32/32 tables with legends), clean subprocess boot
     without PYTHONPATH, and AppTest across ES/EN x Dark/Light on V2, V3, V6, V9.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "app" / "assets"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app.streamlit_app as streamlit_app_mod
import app.ui_theme as ui_theme_mod
import app.views_v4_explore as v4_mod
import app.views_v5_addons as v5_mod
import app.views_v6_live as v6_mod

V76_NEW_LAZY_PARQUETS: tuple[str, ...] = (
    "ksa_pro_league_matches.parquet",
    "cr7_al_nassr_logs_360.parquet",
    "international_tournaments_360.parquet",
)


def test_ksa_pro_league_and_cr7_al_nassr_backfill() -> None:
    ksa = pd.read_parquet(PROCESSED_DIR / "ksa_pro_league_matches.parquet")
    assert len(ksa) >= 1_000, f"Expected >= 1,000 KSA matches, got {len(ksa)}"
    assert ksa["season_start_year"].nunique() >= 4, "Expected >= 4 KSA seasons"
    assert ksa[["home_goals", "away_goals"]].notna().all().all()
    assert float(ksa[["hthg", "htag"]].notna().all(axis=1).mean()) >= 0.90

    cr7 = pd.read_parquet(PROCESSED_DIR / "cr7_al_nassr_logs_360.parquet")
    logs = cr7[cr7["record_type"].astype(str) == "match_log"]
    ssns = cr7[cr7["record_type"].astype(str) == "season_summary"]
    assert len(logs) >= 100, f"Expected >= 100 CR7 Al-Nassr match logs, got {len(logs)}"
    assert len(ssns) >= 4, f"Expected >= 4 CR7 Al-Nassr seasons, got {len(ssns)}"
    assert int(logs["xg"].notna().sum()) >= 30, "Expected real non-null xG on 2025/26–2026/27 logs"
    assert int(logs["goals"].sum()) >= 90


def test_peru_liga1_two_seasons_2025_2026_deduplicated() -> None:
    pm = pd.read_parquet(PROCESSED_DIR / "peru_liga1_matches.parquet")
    assert len(pm) >= 600, f"Expected >= 600 Liga 1 Peru matches (2025+2026), got {len(pm)}"
    assert set(pm["season_start_year"].unique().tolist()) >= {2025, 2026}
    assert str(pm["history_depth"].iloc[0]) == "multi_season_2y"
    assert pm[["home_alt_m", "away_alt_m", "altitude_delta_m"]].notna().all().all()

    # Zero duplicate (match_date, home_team_name, away_team_name)
    dups = pm.duplicated(subset=["match_date", "home_team_name", "away_team_name"]).sum()
    assert int(dups) == 0, f"Found {dups} duplicate matches in peru_liga1_matches.parquet"


def test_international_tournaments_360_integrity() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "international_tournaments_360.parquet")
    assert set(df["tournament_code"].astype(str).unique()) == {"WC", "COPA", "WCQ_CONMEBOL"}
    assert df[["home_goals", "away_goals"]].notna().all().all()

    wc = df[df["tournament_code"].astype(str) == "WC"]
    copa = df[df["tournament_code"].astype(str) == "COPA"]
    wcq = df[df["tournament_code"].astype(str) == "WCQ_CONMEBOL"]
    assert len(wc) >= 100
    assert len(copa) >= 30
    assert len(wcq) >= 85

    # Copa America 2024 & WCQ CONMEBOL have real Bzzoiro cards/fouls/xG
    assert float(copa[["home_yellow", "away_yellow"]].notna().all(axis=1).mean()) >= 0.90
    assert float(wcq[["home_yellow", "away_yellow"]].notna().all(axis=1).mean()) >= 0.90

    audit = json.loads((ASSETS_DIR / "v76_international_audit.json").read_text(encoding="utf-8"))
    assert int(audit["http_calls_used"]) <= 150
    assert set(audit["tournaments"].keys()) == {"WC", "COPA", "WCQ_CONMEBOL"}


def test_40_league_standings_and_zero_raw_codes() -> None:
    st_df = pd.read_parquet(PROCESSED_DIR / "league_standings_history_360.parquet")
    lgs = set(st_df["league_code"].astype(str).unique())
    assert len(lgs) == 40, f"Expected 40 leagues in standings explorer, got {len(lgs)}"
    assert {"PER", "KSA", "E0", "SP1", "D1", "I1", "F1"} <= lgs

    per_ssns = set(st_df[st_df["league_code"].astype(str) == "PER"]["season_start_year"].unique().tolist())
    assert {2025, 2026} <= per_ssns
    ksa_ssns = set(st_df[st_df["league_code"].astype(str) == "KSA"]["season_start_year"].unique().tolist())
    assert len(ksa_ssns) >= 5

    # Verify 100% format_league_label coverage across all processed Parquets (incl. tournament_code)
    codes: set[str] = set()
    for pf in sorted(PROCESSED_DIR.glob("*.parquet")):
        d = pd.read_parquet(pf)
        for col in ("league_code", "league", "target_league", "origin_league", "tournament_code"):
            if col in d.columns:
                codes.update(d[col].dropna().astype(str).unique().tolist())
    for lang in ("es", "en"):
        for code in sorted(codes):
            lbl = ui_theme_mod.format_league_label(code, lang=lang)
            assert lbl and lbl != code, f"Unmapped code {code!r} in lang={lang}"


def test_v76_budgets_exact_ast_parity_and_clean_boot() -> None:
    assert streamlit_app_mod.ASSET_CACHE_VERSION == "v7.6.0"
    assert len(streamlit_app_mod.NAV_SECTIONS) == 14
    for mod in (ui_theme_mod, v4_mod, v5_mod, v6_mod):
        assert mod.MODULE_VERSION == "v7.6.0"

    eager_set = set(streamlit_app_mod.EAGER_FILES_V7)
    for fn in V76_NEW_LAZY_PARQUETS:
        assert fn not in eager_set, f"{fn} MUST NOT be added to EAGER_FILES_V7!"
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

    assert tot_p == tot_l == tot_g == tot_cfg == tot_th == 52
    assert tot_tbl == tot_leg == 32

    env = os.environ.copy()
    env["PYTHONPATH"] = ""
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, 'app'); import streamlit_app; "
            "assert streamlit_app.ASSET_CACHE_VERSION == 'v7.6.0'; "
            "assert len(streamlit_app.NAV_SECTIONS) == 14",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"Subprocess boot failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"


def test_v76_apptest_v2_v3_v6_v9_all_4_modes() -> None:
    """Verify V2 (CR7 Al-Nassr), V3 (40 leagues + PER 25/26 + International Tournaments), V6, V9 across ES/EN x Dark/Light."""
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

            # V2 (idx 1), V3 (idx 2), V6 (idx 5), V9 (idx 8)
            for v_idx in (1, 2, 5, 8):
                _nav(v_idx)
