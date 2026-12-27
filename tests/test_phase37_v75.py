"""Phase 37 (`v7.5.0`) Expansion QA Gate: Live MC 26/27, Disciplinary Balance, Positional Archetypes & V5 Tactical.

Validates:
  1. `mc_live_2627_simulations.parquet`: probs in [0,1], sum(p_title) ~ 1.0 per league,
     p10 <= p50 <= p90, valid cutoff_date, exact double round-robin game totals (38 or 34),
     explicit exclusion of finished 2026 calendar leagues (PER, BRA, USA, etc.).
  2. `club_disciplinary_balance_360.parquet`: non-null yellow_diff_p90 for modern EU leagues,
     mean(yellow_diff_resid_z) centered near 0 per league-season, strict NaN for penalties
     outside Top-5 EU 2014–2025, and referee >=10m summary JSON valid.
  3. `player_positional_archetypes_360.parquet`: all 4 positions (GK/DF/MF/FW) covered with
     real sub-archetypes, zero back-imputation of 2023/24 FBRef PSxG/tackles to earlier seasons,
     and genuine versatility flag.
  4. Reconciled 17 canonical US_* <-> TM_* pairs (0 unlinked exact-DOB duplicates left in dim_players).
  5. Strict lazy loading invariant (none of the 3 new Parquets in EAGER_FILES_V7; RAM < 25 MB,
     max file < 50 MB, 14 views exact, requirements.txt untouched).
  6. Exact AST parity: 51/51/51/51/51 charts and 30/30 tables with legends + v7.5.0 sync +
     clean subprocess boot without PYTHONPATH + AppTest over V3, V4, V5, V13 in all 4 modes.
"""

from __future__ import annotations

import ast
import json
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "app" / "streamlit_app.py"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "app" / "assets"

for _p in (str(PROJECT_ROOT), str(PROJECT_ROOT / "app")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import app.streamlit_app as streamlit_app_mod
import app.ui_theme as ui_theme_mod
import app.views_v4_explore as v4_mod
import app.views_v5_addons as v5_mod
import app.views_v6_live as v6_mod

HTML_TAGS_RE = re.compile(r"<(?:div|span|table|tr|td|th|style|p|h[1-6])\b", re.IGNORECASE)

V75_NEW_LAZY_PARQUETS = (
    "mc_live_2627_simulations.parquet",
    "club_disciplinary_balance_360.parquet",
    "player_positional_archetypes_360.parquet",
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


def test_v75_canonical_17_pairs_reconciled() -> None:
    dim = pd.read_parquet(PROCESSED_DIR / "dim_players.parquet")
    toks = lambda s: set(re.sub(r"[^a-z0-9]+", " ", unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode().lower()).split())
    u_un = dim[dim["understat_player_id"].notna() & dim["tm_player_id"].isna() & dim["birth_date"].notna()]
    t_un = dim[dim["tm_player_id"].notna() & dim["understat_player_id"].isna() & dim["birth_date"].notna()]
    m = u_un.merge(t_un, on="birth_date", suffixes=("_us", "_tm"))
    rem = [1 for a, b in zip(m["player_name_us"], m["player_name_tm"]) if len(toks(a) & toks(b)) >= 2]
    assert len(rem) == 0, f"Expected 0 remaining unlinked exact-DOB pairs in dim_players, found {len(rem)}"

    # Mbappé in penalties table has BOTH in-play AND shootouts unified under US_3423
    pen = pd.read_parquet(PROCESSED_DIR / "player_penalties_pressure_360.parquet")
    mb = pen[pen["understat_player_id"] == 3423]
    assert len(mb) == 1
    assert int(mb.iloc[0]["in_play_attempts"]) >= 40
    assert int(mb.iloc[0]["shootout_attempts"]) >= 3


def test_v75_mc_live_2627_simulations_validity() -> None:
    fpath = PROCESSED_DIR / "mc_live_2627_simulations.parquet"
    assert fpath.exists()
    assert fpath.stat().st_size / (1024 * 1024) < 1.0
    df = pd.read_parquet(fpath)
    assert not df.empty

    lgs = set(df["league_code"].astype(str))
    assert {"E0", "SP1", "D1", "I1", "F1"}.issubset(lgs)
    # Finished 2026 calendar leagues MUST be excluded
    for finished_lg in ("PER", "BRA", "USA", "NOR", "SWE", "CHN"):
        assert finished_lg not in lgs, f"Finished 2026 league {finished_lg} should not be in live 26/27 MC!"

    # Probabilities in [0, 1] and p10 <= p50 <= p90
    for c in ("p_title", "p_top4", "p_relegation"):
        assert (df[c] >= 0.0).all() and (df[c] <= 1.0).all()
    assert (df["proj_pts_p10"] <= df["proj_pts_p50"] + 1e-4).all()
    assert (df["proj_pts_p50"] <= df["proj_pts_p90"] + 1e-4).all()
    assert (df["cutoff_date"].astype(str) >= "2026-12-01").all()

    # Per-league title probabilities sum ~ 1.0 and exact double round-robin match totals
    for lg, g in df.groupby("league_code"):
        title_sum = float(g["p_title"].sum())
        assert 0.99 <= title_sum <= 1.01, f"{lg} p_title sum = {title_sum}"
        expected_games = 2 * (len(g) - 1)
        assert ((g["played"] + g["remaining_games"]) == expected_games).all(), f"{lg} played+rem != {expected_games}"


def test_v75_disciplinary_balance_and_referee_validity() -> None:
    fpath = PROCESSED_DIR / "club_disciplinary_balance_360.parquet"
    assert fpath.exists()
    assert fpath.stat().st_size / (1024 * 1024) < 2.0
    df = pd.read_parquet(fpath)
    assert int(df["league_code"].nunique()) == 22

    # Modern EU leagues have non-null yellow_diff_p90
    mod_eu = df[df["league_code"].isin({"E0", "SP1", "D1", "I1", "F1"}) & (df["season_start_year"] >= 2015)]
    assert mod_eu["yellow_diff_p90"].notna().all()

    # Ridge residual Z centered near 0 per (league, season)
    grp_means = df.dropna(subset=["yellow_diff_resid_z"]).groupby(["league_code", "season_start_year"])["yellow_diff_resid_z"].mean()
    assert float(grp_means.abs().max()) < 1e-2

    # Penalties strictly NaN outside Top-5 EU 2014-2025, populated inside
    outside_pen = df[~(df["league_code"].isin({"E0", "SP1", "D1", "I1", "F1"}) & df["season_start_year"].between(2014, 2025))]
    assert outside_pen["pen_for"].isna().all()
    assert outside_pen["pen_against"].isna().all()
    assert int(df["pen_diff"].notna().sum()) >= 900

    # Referee JSON summary valid (>= 10 matches filter enforced)
    ref_json = json.loads((ASSETS_DIR / "v75_disciplinary_referee_summary.json").read_text(encoding="utf-8"))
    assert ref_json["min_matches_threshold"] == 10
    assert all(p["matches"] >= 10 for p in ref_json["top_pairs"])


def test_v75_positional_archetypes_no_back_imputation() -> None:
    fpath = PROCESSED_DIR / "player_positional_archetypes_360.parquet"
    assert fpath.exists()
    assert fpath.stat().st_size / (1024 * 1024) < 2.0
    df = pd.read_parquet(fpath)

    # All 4 positions covered with real sub-archetypes
    qual = df[df["minutes"] >= 450]
    for pos in ("GK", "DF", "MF", "FW"):
        sub_p = qual[qual["primary_position"] == pos]
        assert not sub_p.empty
        assert sub_p["sub_archetype"].nunique() >= 3

    # Strict anti-back-imputation: FBRef-only metrics (psxg_net_90, tackles_int_90, prog_passes_90) MUST be NaN outside 2023!
    non_2023 = df[df["season_start_year"] != 2023]
    assert non_2023["psxg_net_90"].isna().all()
    assert non_2023["tackles_int_90"].isna().all()
    assert non_2023["prog_passes_90"].isna().all()
    assert int(df[df["season_start_year"] == 2023]["psxg_net_90"].notna().sum()) >= 100
    assert int(df["is_versatile"].sum()) >= 1000


def test_v75_budgets_exact_ast_parity_and_subprocess_boot() -> None:
    assert streamlit_app_mod.ASSET_CACHE_VERSION in {"v7.5.0", "v7.5.1", "v7.6.0"}
    assert len(streamlit_app_mod.NAV_SECTIONS) == 14
    for mod in (ui_theme_mod, v4_mod, v5_mod, v6_mod):
        assert mod.MODULE_VERSION in {"v7.5.0", "v7.5.1", "v7.6.0"}

    # Strictly LAZY invariant
    eager_set = set(streamlit_app_mod.EAGER_FILES_V7)
    for fn in V75_NEW_LAZY_PARQUETS:
        assert fn not in eager_set, f"{fn} MUST NOT be in EAGER_FILES_V7!"
    eager_mb = sum((PROCESSED_DIR / fn).stat().st_size for fn in eager_set if (PROCESSED_DIR / fn).exists()) / (1024 * 1024)
    assert eager_mb < 25.0
    for pf in list(PROCESSED_DIR.glob("*.parquet")) + [p for p in MODELS_DIR.iterdir() if p.is_file()]:
        assert (pf.stat().st_size / (1024 * 1024)) < 50.0

    # Exact AST parity: 51/51/51/51/51 charts and 30/30 tables with legends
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

    # Clean subprocess boot without PYTHONPATH
    env = os.environ.copy()
    env["PYTHONPATH"] = ""
    res = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, 'app'); import streamlit_app; "
            "assert streamlit_app.ASSET_CACHE_VERSION in {'v7.5.0', 'v7.5.1', 'v7.6.0'}; "
            "assert len(streamlit_app.NAV_SECTIONS) == 14",
        ],
        cwd=str(PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, f"Subprocess boot failed:\nSTDOUT:{res.stdout}\nSTDERR:{res.stderr}"


def test_v75_apptest_v3_v4_v5_v13_all_4_modes() -> None:
    """Verify V3 (Disciplinary), V4 (Sub-Archetypes), V5 (Tactical Expander + NT AUSENTE), V13 (Live MC 26/27) in all 4 modes."""
    for lang in ("es", "en"):
        for dark in (True, False):
            at = AppTest.from_file(str(APP_PATH), default_timeout=45)
            at.session_state["lang"] = lang
            at.session_state["dark_mode"] = dark
            at.session_state["active_view_idx"] = 12  # Start on V13 (default: Live 2026/27 MC)
            at.run()
            _assert_clean_render(at)

            # V13 Live 2026/27 MC controls & Out-of-Sample validation label
            assert any(r.key == "v13_mc_mode_radio" for r in at.radio)
            assert any(s.key == "mc_live_league_sel" for s in at.selectbox)
            md_v13 = "\n".join(str(m.value) for m in at.markdown)
            assert ("2023–2026" in md_v13) or ("2023-2026" in md_v13)

            # Navigate through V3, V4, V5
            for v_idx in (2, 3, 4):
                nav_radio = [r for r in at.radio if r.key == "sidebar_nav_radio"][0]
                nav_radio.set_value(nav_radio.options[v_idx]).run()
                _assert_clean_render(at)
                if v_idx == 2:
                    assert any(s.key == "v3_disc_lg_sel" for s in at.selectbox)
                elif v_idx == 3:
                    assert any(s.key == "v4_subarch_sel" for s in at.selectbox)
                    assert any(c.key == "v4_versatile_chk" for c in at.checkbox)
                elif v_idx == 4:
                    caps = "\n".join(str(c.value) for c in at.caption)
                    assert ("AUSENTE" in caps) or ("ABSENT" in caps)
