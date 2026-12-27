"""Phase 37 (`v7.5.0`) — Complete Positional Archetypes (`GK / DF / MF / FW`) & Real Versatility Flag.

Strictly honors verified tracking coverage (zero back-imputation of 2023/24 FBRef metrics to earlier seasons):
  - `tracking_tier = "fbref_full_2324"`: 2023/24 seasons with real FBRef `psxg_net`, `progressive_passes`,
    `tackles_won`, `interceptions`, `aerials_won`, `sca`.
  - `tracking_tier = "optical_2014_2025"`: 2014–2025 seasons using real optical metrics (`xg_buildup_90`,
    `xg_chain_90`, `key_passes_90`, `npxg_90`, `xa_90`, `team_ga_90`, `clean_sheet_rate`, spatial shooting
    from `player_role_drift_annual.parquet`, and pitch-third zones from `player_duel_zones_360.parquet`).
  - `is_versatile`: True ONLY when raw `position` records >= 2 distinct non-Sub roles (`D`, `M`, `F`, `GK`)
    within the same season.

Outputs:
  - data/processed/player_positional_archetypes_360.parquet (< 2 MB, strictly LAZY, float32 + category + zstd-9)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.analytics.optimize_parquet_budget import save_optimized_parquet
from src.ingestion.paths import BASE_INFORMATIVA_DIR, PROCESSED_DIR


def _load_raw_multi_positions() -> dict[tuple[int, int], str]:
    """Read raw multi-position strings (e.g. 'F M', 'D M') from xgtables + Understat 2014-2023."""
    pos_map: dict[tuple[int, int], str] = {}
    xg_root = BASE_INFORMATIVA_DIR / "xgtables" / "data"
    if xg_root.exists():
        for p_csv in sorted(xg_root.glob("*/*/players.csv")):
            try:
                sub = pd.read_csv(p_csv, usecols=["player_id", "season", "position"])
                for r in sub.itertuples(index=False):
                    pid = pd.to_numeric(r.player_id, errors="coerce")
                    ssn = pd.to_numeric(r.season, errors="coerce")
                    if pd.notna(pid) and pd.notna(ssn) and pd.notna(r.position):
                        pos_map[(int(pid), int(ssn))] = str(r.position)
            except Exception:
                continue
    us_root = BASE_INFORMATIVA_DIR / "UNDERSTAT 2014-2023"
    if us_root.exists():
        for p_csv in sorted(us_root.glob("*/player.csv")):
            try:
                with p_csv.open("r", encoding="utf-8-sig", errors="replace") as f:
                    hdr_line = f.readline()
                sep = ";" if hdr_line.count(";") > hdr_line.count(",") else ","
                hdr = [h.strip() for h in hdr_line.split(sep)]
                pid_c = "id" if "id" in hdr else ("player_id" if "player_id" in hdr else None)
                if pid_c and "season" in hdr and "position" in hdr:
                    sub = pd.read_csv(p_csv, usecols=[pid_c, "season", "position"], sep=sep, low_memory=False)
                    for r in sub.itertuples(index=False):
                        pid = pd.to_numeric(getattr(r, pid_c), errors="coerce")
                        ssn = pd.to_numeric(r.season, errors="coerce")
                        if pd.notna(pid) and pd.notna(ssn) and pd.notna(r.position):
                            pos_map.setdefault((int(pid), int(ssn)), str(r.position))
            except Exception:
                continue
    return pos_map


def _is_multi_position(pos_raw: Any) -> bool:
    tokens = {t.strip().upper() for t in str(pos_raw or "").replace(",", " ").replace("/", " ").split() if t.strip()}
    # Remove substitute marker "S" / "SUB"
    real_roles = {t[0] for t in tokens if t not in {"S", "SUB", "NAN", "NONE", ""} and t[0] in {"G", "D", "M", "F"}}
    return len(real_roles) >= 2


def _pct_rank_within(s: pd.Series) -> pd.Series:
    return s.rank(pct=True, method="average")


def build_positional_archetypes_360() -> dict[str, Any]:
    ps = pd.read_parquet(PROCESSED_DIR / "player_seasons_360.parquet")
    rd = pd.read_parquet(
        PROCESSED_DIR / "player_role_drift_annual.parquet",
        columns=[
            "player_id", "season_start_year", "avg_shot_dist_m",
            "pct_shots_in_box", "pct_headers", "finish_share", "progression_share",
        ],
    )
    dz = pd.read_parquet(
        PROCESSED_DIR / "player_duel_zones_360.parquet",
        columns=[
            "understat_player_id", "def_third_share", "mid_third_share",
            "att_third_share", "box_touch_share", "duels_won_90", "recoveries_90", "prog_carries_90",
        ],
    ).drop_duplicates("understat_player_id")

    df = ps[
        [
            "player_id", "player", "season_start_year", "season_label", "league_code",
            "team_name", "primary_position", "position", "minutes", "is_zscore_qualified",
            "npxg_90", "xa_90", "key_passes_90", "xg_buildup_90", "xg_chain_90",
            "team_ga_90", "clean_sheet_rate",
            "progressive_passes", "tackles_won", "interceptions", "aerials_won", "sca", "psxg_net",
        ]
    ].copy()
    df = df.merge(rd, on=["player_id", "season_start_year"], how="left")
    df = df.merge(dz, left_on="player_id", right_on="understat_player_id", how="left").drop(columns=["understat_player_id"])

    # Normalize FBRef per-90 rates strictly where FBRef data exists (season 2023 ONLY — zero back-imputation!)
    mins_90 = np.maximum(df["minutes"].astype(float) / 90.0, 1.0)
    has_fbref_outfield = df["progressive_passes"].notna() & df["tackles_won"].notna()
    has_fbref_gk = df["psxg_net"].notna()
    df["tracking_tier"] = np.where(has_fbref_outfield | has_fbref_gk, "fbref_full_2324", "optical_2014_2025")

    df["prog_passes_90"] = np.where(has_fbref_outfield, df["progressive_passes"] / mins_90, np.nan)
    df["tackles_int_90"] = np.where(has_fbref_outfield, (df["tackles_won"] + df["interceptions"]) / mins_90, np.nan)
    df["aerials_90"] = np.where(has_fbref_outfield, df["aerials_won"] / mins_90, np.nan)
    df["sca_90"] = np.where(has_fbref_outfield, df["sca"] / mins_90, np.nan)
    df["psxg_net_90"] = np.where(has_fbref_gk, df["psxg_net"] / mins_90, np.nan)

    raw_pos_map = _load_raw_multi_positions()
    raw_pos_series = [
        raw_pos_map.get((int(pid), int(ssn)), str(pos_fb))
        for pid, ssn, pos_fb in zip(df["player_id"], df["season_start_year"], df["position"])
    ]
    df["raw_positions"] = raw_pos_series
    df["is_versatile"] = pd.Series(raw_pos_series, index=df.index).map(_is_multi_position).astype(bool)
    df["sub_archetype"] = "Muestra Insuficiente"

    qual_mask = df["minutes"] >= 450

    # --- 1. GK Archetypes (strictly on 2023/24 FBRef real psxg_net; no fake sub-roles pre-2023!) ---
    gk_fb = qual_mask & (df["primary_position"] == "GK") & has_fbref_gk
    if gk_fb.any():
        sub = df.loc[gk_fb]
        p_psxg = _pct_rank_within(sub["psxg_net_90"].fillna(0.0))
        p_build = _pct_rank_within(sub["xg_buildup_90"].fillna(0.0))
        labels_gk = np.where(
            p_build >= 0.65,
            "Portero Líbero / Salida de Balón",
            np.where(p_psxg >= 0.55, "Atajador / Bajo Palos", "Equilibrado"),
        )
        df.loc[gk_fb, "sub_archetype"] = labels_gk
    gk_no_fb = qual_mask & (df["primary_position"] == "GK") & (~has_fbref_gk)
    df.loc[gk_no_fb, "sub_archetype"] = "Portero (Sin tracking PSxG)"

    # --- 2. DF Archetypes ---
    df_fb = qual_mask & (df["primary_position"] == "DF") & has_fbref_outfield
    if df_fb.any():
        sub = df.loc[df_fb]
        p_off = _pct_rank_within(sub["xa_90"].fillna(0.0) + sub["sca_90"].fillna(0.0) * 0.15 + sub["key_passes_90"].fillna(0.0) * 0.25)
        p_prog = _pct_rank_within(sub["prog_passes_90"].fillna(0.0) + sub["xg_buildup_90"].fillna(0.0) * 8.0)
        p_aer = _pct_rank_within(sub["aerials_90"].fillna(0.0))
        p_def = _pct_rank_within(sub["tackles_int_90"].fillna(0.0))
        labels_df = np.where(
            p_off >= 0.68,
            "Lateral / Carrilero Ofensivo",
            np.where(
                (p_prog >= 0.58) & (p_aer >= 0.45),
                "Central de Salida / Juego Aéreo",
                np.where((p_def >= 0.55) & (p_aer >= 0.50), "Central Rústico / Stopper", "Lateral Defensivo"),
            ),
        )
        df.loc[df_fb, "sub_archetype"] = labels_df

    df_opt = qual_mask & (df["primary_position"] == "DF") & (~has_fbref_outfield)
    if df_opt.any():
        sub = df.loc[df_opt]
        p_off = _pct_rank_within(sub["xa_90"].fillna(0.0) + sub["key_passes_90"].fillna(0.0) * 0.20)
        p_build = _pct_rank_within(sub["xg_buildup_90"].fillna(0.0))
        p_hdr = _pct_rank_within(sub["pct_headers"].fillna(0.0))
        labels_df_o = np.where(
            p_off >= 0.68,
            "Lateral / Carrilero Ofensivo",
            np.where(
                p_build >= 0.62,
                "Central de Salida / Juego Aéreo",
                np.where(p_hdr >= 0.55, "Central Rústico / Stopper", "Lateral Defensivo"),
            ),
        )
        df.loc[df_opt, "sub_archetype"] = labels_df_o

    # --- 3. MF Archetypes ---
    mf_all = qual_mask & (df["primary_position"] == "MF")
    if mf_all.any():
        sub = df.loc[mf_all]
        p_fin = _pct_rank_within(sub["npxg_90"].fillna(0.0))
        p_cre = _pct_rank_within(sub["xa_90"].fillna(0.0) + sub["key_passes_90"].fillna(0.0) * 0.25)
        p_bld = _pct_rank_within(sub["xg_buildup_90"].fillna(0.0))
        p_tkl = _pct_rank_within(sub["tackles_int_90"].fillna(sub["recoveries_90"]).fillna(0.0))
        labels_mf = np.where(
            p_fin >= 0.72,
            "Mediapunta Llegador",
            np.where(
                p_cre >= 0.65,
                "Creador / Organizador",
                np.where((p_bld >= 0.50) & (p_fin < 0.45) & (p_tkl >= 0.40), "MCD / Ancla Recuperador", "Box-to-Box / Carrilero Mixto"),
            ),
        )
        df.loc[mf_all, "sub_archetype"] = labels_mf

    # --- 4. FW Archetypes ---
    fw_all = qual_mask & (df["primary_position"] == "FW")
    if fw_all.any():
        sub = df.loc[fw_all]
        p_box = _pct_rank_within(sub["pct_shots_in_box"].fillna(0.65))
        p_fin_sh = _pct_rank_within(sub["finish_share"].fillna(0.65))
        p_cre = _pct_rank_within(sub["xa_90"].fillna(0.0) + sub["key_passes_90"].fillna(0.0) * 0.20)
        p_bld = _pct_rank_within(sub["xg_buildup_90"].fillna(0.0))
        labels_fw = np.where(
            (p_fin_sh >= 0.60) & (p_box >= 0.50),
            "9 de Área / Finalizador",
            np.where(
                (p_bld >= 0.62) & (p_cre >= 0.55),
                "Falso 9 / Híbrido",
                np.where(p_cre >= 0.55, "Extremo Desequilibrante", "Segundo Delantero / Asociativo"),
            ),
        )
        df.loc[fw_all, "sub_archetype"] = labels_fw

    out_cols = [
        "player_id", "player", "season_start_year", "season_label", "league_code",
        "team_name", "primary_position", "position", "minutes",
        "tracking_tier", "sub_archetype", "is_versatile",
        "psxg_net_90", "prog_passes_90", "tackles_int_90", "aerials_90", "sca_90",
        "xg_buildup_90", "key_passes_90", "finish_share", "progression_share",
    ]
    out_df = df[out_cols].copy()
    out_df["player_id"] = out_df["player_id"].astype("int32")
    out_df["season_start_year"] = out_df["season_start_year"].astype("int16")
    out_df["minutes"] = out_df["minutes"].astype("int16")
    for cf in ("psxg_net_90", "prog_passes_90", "tackles_int_90", "aerials_90", "sca_90", "xg_buildup_90", "key_passes_90", "finish_share", "progression_share"):
        out_df[cf] = pd.to_numeric(out_df[cf], errors="coerce").round(3).astype("float32")

    out_path = PROCESSED_DIR / "player_positional_archetypes_360.parquet"
    size_mb, _ = save_optimized_parquet(out_df, out_path)

    qual_out = out_df[out_df["minutes"] >= 450]
    counts_by_pos = {
        pos: qual_out[qual_out["primary_position"] == pos]["sub_archetype"].value_counts().to_dict()
        for pos in ("GK", "DF", "MF", "FW")
    }
    return {
        "artifact": out_path.name,
        "rows": int(len(out_df)),
        "qualified_rows": int(len(qual_out)),
        "fbref_full_2324_rows": int((out_df["tracking_tier"] == "fbref_full_2324").sum()),
        "versatile_rows": int(out_df["is_versatile"].sum()),
        "size_mb": round(size_mb, 3),
        "size_kb": round(out_path.stat().st_size / 1024.0, 2),
        "counts_by_position": counts_by_pos,
    }


if __name__ == "__main__":
    print(json.dumps(build_positional_archetypes_360(), indent=2, ensure_ascii=False))
