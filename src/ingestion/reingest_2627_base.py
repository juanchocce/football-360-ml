"""Incremental re-ingestion of updated 2026/27 files in base_informativa/ (READ-ONLY).

Safely unpacks updated `2026-2027.zip` and copies `new_leagues_data.xlsx` into `data/raw/`,
incorporates strictly new 2026/27 matches into `data/interim/matches_canonical.parquet`
with exact deduplication on `(match_date, home_team, away_team)` and `match_id`,
enforces the post-2025-07-23 no-Pinnacle benchmark rule (Avg / BFE / Max),
and refreshes sequential Elo ratings (`data/processed/team_elo_current.parquet`).
"""

from __future__ import annotations

import json
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd

from src.features.elo_engine import run_elo_engine
from src.ingestion.build_canonical_matches import (
    TOP5_EU_LEAGUES,
    extract_odds_features,
    load_alias_config,
    num_col,
    parse_season_year,
    read_csv_auto,
    resolve_team_series,
    str_col,
)
from src.ingestion.entity_resolution import canonical_key_for, normalize_text
from src.ingestion.paths import (
    BASE_INFORMATIVA_DIR,
    INTERIM_DIR,
    PROCESSED_DIR,
    RAW_DIR,
    resolve_matches_canonical_path,
)


def _find_updated_base_files() -> tuple[Path, Path]:
    fd_base = BASE_INFORMATIVA_DIR / "football-data"
    eu_zip = fd_base / "ligas europeas" / "2026-2027.zip"
    if not eu_zip.exists():
        raise FileNotFoundError(f"Missing updated European archive: {eu_zip}")

    other_candidates = [
        fd_base / "otra ligas" / "new_leagues_data.xlsx",
        fd_base / "otras ligas" / "new_leagues_data.xlsx",
    ]
    other_xlsx = next((p for p in other_candidates if p.exists()), None)
    if other_xlsx is None:
        raise FileNotFoundError(f"Missing updated other-leagues workbook under {fd_base}")
    return eu_zip, other_xlsx


def sync_updated_base_to_raw() -> tuple[Path, Path]:
    """Copy/extract ONLY updated 2026/27 files from READ-ONLY base_informativa/ to data/raw/."""
    eu_zip, other_xlsx = _find_updated_base_files()

    raw_eu_dir = RAW_DIR / "Football-Data" / "ligas europeas" / "2026-2027"
    raw_eu_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(eu_zip, "r") as zf:
        for member in zf.infolist():
            if member.is_dir():
                continue
            rel = Path(member.filename)
            if rel.is_absolute() or ".." in rel.parts:
                continue
            out_path = raw_eu_dir / rel.name
            with zf.open(member, "r") as src, out_path.open("wb") as dst:
                shutil.copyfileobj(src, dst)

    raw_other_dir = RAW_DIR / "Football-Data" / "otra ligas"
    raw_other_dir.mkdir(parents=True, exist_ok=True)
    raw_xlsx = raw_other_dir / "new_leagues_data.xlsx"
    shutil.copy2(other_xlsx, raw_xlsx)
    return raw_eu_dir, raw_xlsx


def _resolve_with_fallback(
    names: pd.Series,
    country: str,
    alias_map: dict[str, dict[str, str]],
) -> pd.Series:
    resolved = resolve_team_series(names, country, alias_map)
    missing = resolved.isna()
    if missing.any():
        fallback_ids = names[missing].map(
            lambda raw: f"{country}_{canonical_key_for(country, str(raw)).replace(' ', '_')}"
        )
        resolved = resolved.where(~missing, fallback_ids)
    return resolved.astype("string")


def parse_updated_eu_2627(raw_eu_dir: Path, alias_cfg: dict[str, Any]) -> pd.DataFrame:
    alias_map = alias_cfg["country_alias_to_team_id"]
    div_to_country = alias_cfg["fd_div_to_country"]
    frames: list[pd.DataFrame] = []

    for csv_path in sorted(raw_eu_dir.glob("*.csv")):
        df = read_csv_auto(csv_path).dropna(how="all").copy()
        if "HomeTeam" not in df.columns and "HT" in df.columns:
            df = df.rename(columns={"HT": "HomeTeam", "AT": "AwayTeam"})
        if df.empty or "HomeTeam" not in df.columns:
            continue

        div = (
            str(df["Div"].dropna().iloc[0]).strip()
            if "Div" in df.columns and not df["Div"].dropna().empty
            else csv_path.stem
        )
        country = div_to_country.get(div, div)
        dates = pd.to_datetime(df["Date"], dayfirst=True, format="mixed", errors="coerce", utc=True).dt.as_unit("us")
        home_id = _resolve_with_fallback(df["HomeTeam"], country, alias_map)
        away_id = _resolve_with_fallback(df["AwayTeam"], country, alias_map)
        odds_df = extract_odds_features(df, match_dates=dates)

        part = pd.DataFrame({
            "source_group": "football_data_eu",
            "league_code": div,
            "country_code": country,
            "season_start_year": np.int16(2026),
            "is_top5_eu": div in TOP5_EU_LEAGUES,
            "match_date": dates,
            "kickoff_time": str_col(df, "Time"),
            "home_team_id": home_id,
            "away_team_id": away_id,
            "home_team_name": df["HomeTeam"].astype("string").str.strip(),
            "away_team_name": df["AwayTeam"].astype("string").str.strip(),
            "home_goals": pd.to_numeric(df.get("FTHG"), errors="coerce"),
            "away_goals": pd.to_numeric(df.get("FTAG"), errors="coerce"),
            "ftr": str_col(df, "FTR"),
            "hthg": num_col(df, "HTHG"),
            "htag": num_col(df, "HTAG"),
            "htr": str_col(df, "HTR"),
            "hs": num_col(df, "HS"),
            "as_shots": num_col(df, "AS"),
            "hst": num_col(df, "HST"),
            "ast": num_col(df, "AST"),
            "hc": num_col(df, "HC"),
            "ac": num_col(df, "AC"),
            "hf": num_col(df, "HF"),
            "af": num_col(df, "AF"),
            "hy": num_col(df, "HY"),
            "ay": num_col(df, "AY"),
            "hr": num_col(df, "HR"),
            "ar": num_col(df, "AR"),
            "referee": str_col(df, "Referee"),
        }, index=df.index)
        frames.append(pd.concat([part, odds_df], axis=1))

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def parse_updated_other_leagues(raw_xlsx: Path, alias_cfg: dict[str, Any], min_year: int = 2025) -> pd.DataFrame:
    alias_map = alias_cfg["country_alias_to_team_id"]
    wb = openpyxl.load_workbook(raw_xlsx, read_only=True, data_only=True)
    sheets = wb.sheetnames
    wb.close()

    frames: list[pd.DataFrame] = []
    for sheet in sheets:
        df = pd.read_excel(raw_xlsx, sheet_name=sheet, dtype=str, engine="openpyxl").dropna(how="all")
        if df.empty or "Home" not in df.columns:
            continue
        dates = pd.to_datetime(df["Date"], format="mixed", errors="coerce", utc=True).dt.as_unit("us")
        recent_mask = dates.dt.year >= min_year
        df = df[recent_mask].copy()
        dates = dates[recent_mask]
        if df.empty:
            continue

        seasons = [
            parse_season_year(s_val, dt_val)
            for s_val, dt_val in zip(df["Season"].fillna(""), dates)
        ]
        home_id = _resolve_with_fallback(df["Home"], sheet, alias_map)
        away_id = _resolve_with_fallback(df["Away"], sheet, alias_map)
        odds_df = extract_odds_features(df, match_dates=dates)

        part = pd.DataFrame({
            "source_group": "football_data_other",
            "league_code": sheet,
            "country_code": sheet,
            "season_start_year": np.array(seasons, dtype=np.int16),
            "is_top5_eu": False,
            "match_date": dates,
            "kickoff_time": str_col(df, "Time"),
            "home_team_id": home_id,
            "away_team_id": away_id,
            "home_team_name": df["Home"].astype("string").str.strip(),
            "away_team_name": df["Away"].astype("string").str.strip(),
            "home_goals": pd.to_numeric(df.get("HG"), errors="coerce"),
            "away_goals": pd.to_numeric(df.get("AG"), errors="coerce"),
            "ftr": str_col(df, "Res"),
            "hthg": np.float32(np.nan),
            "htag": np.float32(np.nan),
            "htr": pd.Series(pd.NA, index=df.index, dtype="string"),
            "hs": np.float32(np.nan),
            "as_shots": np.float32(np.nan),
            "hst": np.float32(np.nan),
            "ast": np.float32(np.nan),
            "hc": np.float32(np.nan),
            "ac": np.float32(np.nan),
            "hf": np.float32(np.nan),
            "af": np.float32(np.nan),
            "hy": np.float32(np.nan),
            "ay": np.float32(np.nan),
            "hr": np.float32(np.nan),
            "ar": np.float32(np.nan),
            "referee": pd.Series(pd.NA, index=df.index, dtype="string"),
        }, index=df.index)
        frames.append(pd.concat([part, odds_df], axis=1))

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _dedup_key_series(df: pd.DataFrame) -> pd.Series:
    ymd = pd.to_datetime(df["match_date"], utc=True).dt.strftime("%Y-%m-%d")
    h_norm = df["home_team_name"].astype(str).map(normalize_text)
    a_norm = df["away_team_name"].astype(str).map(normalize_text)
    return ymd + "|" + h_norm + "|" + a_norm


def _dedup_id_key_series(df: pd.DataFrame) -> pd.Series:
    ymd = pd.to_datetime(df["match_date"], utc=True).dt.strftime("%Y-%m-%d")
    return ymd + "|" + df["home_team_id"].astype(str) + "|" + df["away_team_id"].astype(str)


def reingest_2627_incremental() -> dict[str, Any]:
    raw_eu_dir, raw_xlsx = sync_updated_base_to_raw()
    alias_cfg = load_alias_config()

    mc_path = resolve_matches_canonical_path()
    existing = pd.read_parquet(mc_path)
    before_rows = len(existing)
    before_max_date = pd.to_datetime(existing["match_date"], utc=True).max()

    eu_new = parse_updated_eu_2627(raw_eu_dir, alias_cfg)
    other_new = parse_updated_other_leagues(raw_xlsx, alias_cfg, min_year=2025)
    candidates = pd.concat([eu_new, other_new], ignore_index=True)

    # Keep only valid finished matches
    valid_mask = (
        candidates["match_date"].notna()
        & candidates["home_team_id"].notna()
        & candidates["away_team_id"].notna()
        & candidates["home_goals"].notna()
        & candidates["away_goals"].notna()
    )
    candidates = candidates[valid_mask].copy()
    candidates["home_goals"] = candidates["home_goals"].astype("int16")
    candidates["away_goals"] = candidates["away_goals"].astype("int16")
    derived_ftr = np.where(
        candidates["home_goals"] > candidates["away_goals"], "H",
        np.where(candidates["home_goals"] < candidates["away_goals"], "A", "D"),
    )
    candidates["ftr"] = candidates["ftr"].fillna(pd.Series(derived_ftr, index=candidates.index)).astype("string")

    ymd = candidates["match_date"].dt.strftime("%Y%m%d")
    candidates["match_id"] = (
        candidates["league_code"].astype(str)
        + "_" + ymd
        + "_" + candidates["home_team_id"].astype(str)
        + "_" + candidates["away_team_id"].astype(str)
    ).astype("string")

    # Strict deduplication against existing canonical table by:
    # 1) match_id
    # 2) (match_date, home_team_id, away_team_id)
    # 3) (match_date, normalized home_team_name, normalized away_team_name)
    existing_mids = set(existing["match_id"].astype(str))
    existing_id_keys = set(_dedup_id_key_series(existing))
    existing_name_keys = set(_dedup_key_series(existing))

    cand_id_keys = _dedup_id_key_series(candidates)
    cand_name_keys = _dedup_key_series(candidates)

    is_new = (
        ~candidates["match_id"].astype(str).isin(existing_mids)
        & ~cand_id_keys.isin(existing_id_keys)
        & ~cand_name_keys.isin(existing_name_keys)
    )
    new_rows = candidates[is_new].copy()
    new_rows["_nk"] = _dedup_key_series(new_rows)
    new_rows = (
        new_rows.sort_values(["match_date", "match_id"])
        .drop_duplicates(subset=["match_id"], keep="first")
        .drop_duplicates(subset=["_nk"], keep="first")
        .drop(columns=["_nk"])
    )

    # Align schema with existing matches_canonical.parquet
    for col in existing.columns:
        if col not in new_rows.columns:
            if col == "has_xg":
                new_rows[col] = False
            elif col == "xg_totals_unreliable":
                new_rows[col] = pd.NA
            else:
                new_rows[col] = np.nan
    new_rows = new_rows[existing.columns]

    combined = pd.concat([existing, new_rows], ignore_index=True)
    # Recompute sequential anti-leakage Elo across full canonical history
    enriched, current_elo = run_elo_engine(combined)

    target_mc = INTERIM_DIR / "matches_canonical.parquet"
    enriched.to_parquet(target_mc, index=False, compression="zstd")

    current_elo_path = PROCESSED_DIR / "team_elo_current.parquet"
    current_elo.to_parquet(current_elo_path, index=False, compression="zstd")

    after_max_date = pd.to_datetime(enriched["match_date"], utc=True).max()
    by_source = new_rows["source_group"].value_counts().to_dict() if not new_rows.empty else {}
    by_league = new_rows["league_code"].value_counts().head(15).to_dict() if not new_rows.empty else {}
    pinnacle_used_new = int(
        new_rows["odds_source_close"].astype(str).str.contains("pinnacle", case=False, na=False).sum()
    ) if not new_rows.empty else 0

    report = {
        "executed_at_utc": datetime.now(timezone.utc).isoformat(),
        "matches_canonical_path": str(target_mc.relative_to(INTERIM_DIR.parents[1]).as_posix()),
        "rows_before": int(before_rows),
        "rows_added": int(len(new_rows)),
        "rows_after": int(len(enriched)),
        "date_max_before": before_max_date.strftime("%Y-%m-%d"),
        "date_max_after": after_max_date.strftime("%Y-%m-%d"),
        "added_by_source_group": {str(k): int(v) for k, v in by_source.items()},
        "top_leagues_added": {str(k): int(v) for k, v in by_league.items()},
        "pinnacle_used_in_new_rows": pinnacle_used_new,
        "matches_canonical_mb": round(target_mc.stat().st_size / (1024 * 1024), 2),
        "team_elo_current_mb": round(current_elo_path.stat().st_size / (1024 * 1024), 2),
    }
    (INTERIM_DIR / "phase23_reingest_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def main() -> None:
    report = reingest_2627_incremental()
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
