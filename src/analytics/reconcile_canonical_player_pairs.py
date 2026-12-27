"""Phase 37 (v7.5.0) — Deterministic Canonical Bridge for the 17 Unlinked US_* <-> TM_* Player Pairs.

Links verified (exact birth_date + >=2 normalized name tokens) unlinked US_* and TM_* rows
(including US_3423 "Kylian Mbappe-Lottin" <-> TM_342229 "Kylian Mbappé") across:
  - data/processed/dim_players.parquet
  - data/processed/player_penalties_pressure_360.parquet
  - data/processed/player_seasons_universal_360.parquet
  - data/processed/opponent_tier_splits_360.parquet
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.analytics.optimize_parquet_budget import save_optimized_parquet
from src.ingestion.paths import PROCESSED_DIR


def _toks(s: Any) -> set[str]:
    txt = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii").lower()
    return set(re.sub(r"[^a-z0-9]+", " ", txt).split())


def _norm_key(s: Any) -> str:
    txt = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", " ", txt).strip()


def reconcile_17_canonical_pairs() -> dict[str, Any]:
    dim_path = PROCESSED_DIR / "dim_players.parquet"
    dim = pd.read_parquet(dim_path)

    u_un = dim[dim["understat_player_id"].notna() & dim["tm_player_id"].isna() & dim["birth_date"].notna()].copy()
    t_un = dim[dim["tm_player_id"].notna() & dim["understat_player_id"].isna() & dim["birth_date"].notna()].copy()
    m = u_un.merge(t_un, on="birth_date", suffixes=("_us", "_tm"))
    m = m[[len(_toks(a) & _toks(b)) >= 2 for a, b in zip(m["player_name_us"], m["player_name_tm"])]].copy()

    if m.empty:
        return {"pairs_linked": 0, "status": "already_reconciled"}

    us_to_tm: dict[str, int] = {}
    tm_pid_to_us_pid: dict[str, str] = {}
    tm_name_to_us_id: dict[str, int] = {}
    for row in m.to_dict(orient="records"):
        us_pid = str(row["player_id_us"])
        tm_pid = str(row["player_id_tm"])
        tm_id = int(row["tm_player_id_tm"])
        us_id = int(row["understat_player_id_us"])
        us_to_tm[us_pid] = tm_id
        tm_pid_to_us_pid[tm_pid] = us_pid
        tm_name_to_us_id[_norm_key(row["player_name_tm"])] = us_id

    # 1) Patch dim_players.parquet: attach tm_player_id to US_* row and remove duplicate TM_* row
    for us_pid, tm_id in us_to_tm.items():
        dim.loc[dim["player_id"] == us_pid, "tm_player_id"] = tm_id
    dim_clean = dim[~dim["player_id"].isin(tm_pid_to_us_pid.keys())].reset_index(drop=True)
    dim_mb, _ = save_optimized_parquet(dim_clean, dim_path)

    # 2) Patch player_seasons_universal_360.parquet: remove redundant TM_* duplicate rows for those 17 players
    univ_path = PROCESSED_DIR / "player_seasons_universal_360.parquet"
    univ = pd.read_parquet(univ_path)
    univ_before = len(univ)
    for us_pid, tm_id in us_to_tm.items():
        if "tm_player_id" in univ.columns:
            univ.loc[(univ["player_id"] == us_pid) & univ["tm_player_id"].isna(), "tm_player_id"] = tm_id
    univ_clean = univ[~univ["player_id"].isin(tm_pid_to_us_pid.keys())].reset_index(drop=True)
    univ_mb, _ = save_optimized_parquet(univ_clean, univ_path)

    # 3) Patch opponent_tier_splits_360.parquet: attach tm_player_id & remove duplicate TM_* rows
    ot_path = PROCESSED_DIR / "opponent_tier_splits_360.parquet"
    ot = pd.read_parquet(ot_path)
    ot_before = len(ot)
    for us_pid, tm_id in us_to_tm.items():
        if "tm_player_id" in ot.columns:
            ot.loc[(ot["player_id"] == us_pid) & ot["tm_player_id"].isna(), "tm_player_id"] = tm_id
    ot_clean = ot[~ot["player_id"].isin(tm_pid_to_us_pid.keys())].reset_index(drop=True)
    ot_mb, _ = save_optimized_parquet(ot_clean, ot_path)

    # 4) Patch player_penalties_pressure_360.parquet: merge unlinked TM shootout rows (e.g. Kylian Mbappé 3 shootouts -> US_3423)
    pen_path = PROCESSED_DIR / "player_penalties_pressure_360.parquet"
    pen = pd.read_parquet(pen_path)
    pen_merged_cnt = 0
    drop_indices: list[int] = []
    pen_norms = pen["player_name"].astype(str).map(_norm_key)
    for tm_nk, us_id in tm_name_to_us_id.items():
        us_rows = pen[pen["understat_player_id"] == us_id]
        tm_rows = pen[(pen["understat_player_id"].isna()) & (pen_norms == tm_nk) & (pen["shootout_attempts"] > 0)]
        if len(us_rows) == 1 and len(tm_rows) == 1:
            u_idx = int(us_rows.index[0])
            t_idx = int(tm_rows.index[0])
            if int(pen.at[u_idx, "shootout_attempts"]) == 0:
                so_att = int(pen.at[t_idx, "shootout_attempts"])
                so_sc = int(pen.at[t_idx, "shootout_scored"])
                so_sv = int(pen.at[t_idx, "shootout_saved"])
                so_ms = int(pen.at[t_idx, "shootout_missed"])
                pen.at[u_idx, "shootout_attempts"] = so_att
                pen.at[u_idx, "shootout_scored"] = so_sc
                pen.at[u_idx, "shootout_saved"] = so_sv
                pen.at[u_idx, "shootout_missed"] = so_ms
                pen.at[u_idx, "shootout_ucl_intl_attempts"] = int(pen.at[t_idx, "shootout_ucl_intl_attempts"])
                pen.at[u_idx, "shootout_raw_conv"] = np.float32(so_sc / max(so_att, 1))
                pen.at[u_idx, "shootout_bayes_conv"] = np.float32((so_sc + 0.74082 * 120.0) / (so_att + 120.0))
                hp_att = int(pen.at[u_idx, "hp_inplay_attempts"]) + so_att
                hp_sc = int(pen.at[u_idx, "hp_inplay_scored"]) + so_sc
                pen.at[u_idx, "high_pressure_total_attempts"] = hp_att
                pen.at[u_idx, "high_pressure_total_scored"] = hp_sc
                pen.at[u_idx, "high_pressure_total_bayes_conv"] = np.float32((hp_sc + 0.80960 * 120.0) / (hp_att + 120.0))
                drop_indices.append(t_idx)
                pen_merged_cnt += 1
    if drop_indices:
        pen = pen.drop(index=drop_indices).reset_index(drop=True)
    pen_mb, _ = save_optimized_parquet(pen, pen_path)

    return {
        "pairs_linked": len(us_to_tm),
        "dim_players_removed_dups": int(len(dim) - len(dim_clean)),
        "dim_players_mb": round(dim_mb, 3),
        "universal_360_removed_dups": int(univ_before - len(univ_clean)),
        "universal_360_mb": round(univ_mb, 3),
        "opponent_tier_removed_dups": int(ot_before - len(ot_clean)),
        "opponent_tier_mb": round(ot_mb, 3),
        "penalties_shootout_rows_merged": pen_merged_cnt,
        "penalties_mb": round(pen_mb, 3),
    }


if __name__ == "__main__":
    print(json.dumps(reconcile_17_canonical_pairs(), indent=2, ensure_ascii=False))
