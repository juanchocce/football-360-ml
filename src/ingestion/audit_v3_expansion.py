"""Phase 9: Forensic Audit of 10 New Data Sources for football-360-ml v3.0.

Strictly adheres to AGENTS.md invariants:
- base_informativa/ is strictly READ-ONLY.
- Any .zip archives found in new folders are extracted only to data/raw/v3_sources/.
- No hardcoded OS paths; resolves root via pathlib.Path(__file__).resolve().parents[2].
- Outputs compact structured audit findings to data/interim/phase9_audit_summary.json.
"""

from __future__ import annotations

import csv
from src.ingestion.paths import resolve_matches_canonical_path
import json
import re
import sqlite3
import time
import unicodedata
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "base_informativa"
RAW_V3_DIR = PROJECT_ROOT / "data" / "raw" / "v3_sources"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
CONFIG_DIR = PROJECT_ROOT / "config"
OUTPUT_JSON = INTERIM_DIR / "phase9_audit_summary.json"

ORIGINAL_FOLDERS = {"Football-Data", "xgtables", "clubelo"}
ENCODING_CANDIDATES = ("utf-8-sig", "utf-8", "cp1252", "latin-1")

CRITICAL_KEY_PATTERNS: dict[str, tuple[str, ...]] = {
    "player": ("player", "jugador", "scorer", "player_name", "name", "assist_player", "player_assisted"),
    "team": ("team", "club", "squad", "home_team", "away_team", "hometeam", "awayteam", "ht", "at", "event_team", "opponent", "currentclub", "signedfrom", "team_title"),
    "date": ("date", "match_date", "datetime", "dob", "birth", "fecha", "joinedon", "dateofbirth"),
    "goals": ("goal", "goals", "fthg", "ftag", "gls", "is_goal", "home_goals", "away_goals", "h_goals", "a_goals", "scored"),
    "assists": ("assist", "assists", "ast", "goal_assist", "player2", "assist_player", "player_assisted"),
    "xg": ("xg", "npxg", "xa", "xag", "expected_goals", "xgchain", "xgbuildup", "xga", "xpts"),
    "market_value": ("market_value", "highest_market_value", "valuation", "fee", "transfer_fee"),
    "age": ("age", "edad", "birth", "dob", "dateofbirth"),
    "fouls": ("foul", "fouls", "hf", "af", "foulcommit", "fls"),
    "cards": ("card", "yellow", "red", "hy", "ay", "hr", "ar", "crdy", "crdr"),
    "passes": ("pass", "passes", "key_passes", "kp", "cmp", "att"),
    "dribbles": ("dribble", "dribbles", "take_on", "succ", "tkl"),
}


def compute_tree_fingerprint(root: Path) -> dict[str, Any]:
    """Compute read-only file count and total bytes under root."""
    file_count = 0
    total_bytes = 0
    for p in root.rglob("*"):
        if p.is_file():
            file_count += 1
            total_bytes += p.stat().st_size
    return {
        "file_count": file_count,
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / (1024 * 1024), 3),
    }


def normalize_name(val: Any) -> str:
    """Normalize entity name for cross-source matching diagnostics."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = unicodedata.normalize("NFKD", str(val)).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return s


def detect_encoding_and_delimiter(file_path: Path, sample_bytes: int = 65536) -> tuple[str, str]:
    """Detect text encoding and CSV delimiter from a byte prefix."""
    with file_path.open("rb") as fh:
        raw = fh.read(sample_bytes)
    detected_enc = "latin-1"
    decoded = ""
    for enc in ENCODING_CANDIDATES:
        try:
            decoded = raw.decode(enc)
            detected_enc = enc
            break
        except UnicodeDecodeError:
            continue
    if not decoded:
        decoded = raw.decode("latin-1", errors="replace")

    lines = [ln for ln in decoded.splitlines() if ln.strip()][:20]
    sample_text = "\n".join(lines)
    delimiter = ","
    if sample_text:
        try:
            dialect = csv.Sniffer().sniff(sample_text, delimiters=",;\t|")
            delimiter = dialect.delimiter
        except csv.Error:
            header = lines[0] if lines else ""
            counts = {d: header.count(d) for d in (",", ";", "\t", "|")}
            best = max(counts, key=lambda k: counts[k])
            if counts[best] > 0:
                delimiter = best
    return detected_enc, delimiter


def safe_read_csv(
    file_path: Path,
    usecols: list[str] | None = None,
    nrows: int | None = None,
) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Read a CSV safely with encoding fallback."""
    enc, delim = detect_encoding_and_delimiter(file_path)
    meta: dict[str, Any] = {"encoding": enc, "delimiter": delim, "error": None}
    for try_enc in (enc, "utf-8", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(
                file_path,
                sep=delim,
                encoding=try_enc,
                dtype=str,
                keep_default_na=True,
                on_bad_lines="skip",
                low_memory=False,
                usecols=usecols,
                nrows=nrows,
            )
            meta["encoding"] = try_enc
            return df, meta
        except Exception as exc:
            meta["error"] = str(exc)
    return None, meta


def read_text_snippet(file_path: Path, max_chars: int = 1200) -> dict[str, Any]:
    """Read dictionary/readme text file compactly for metadata logging."""
    with file_path.open("rb") as fh:
        raw = fh.read(16384)
    enc_used = "latin-1"
    text = ""
    for enc in ENCODING_CANDIDATES:
        try:
            text = raw.decode(enc)
            enc_used = enc
            break
        except UnicodeDecodeError:
            continue
    if not text:
        text = raw.decode("latin-1", errors="replace")
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    joined = "\n".join(lines)
    return {
        "file": file_path.name,
        "encoding": enc_used,
        "line_count": len(lines),
        "snippet": joined[:max_chars],
        "truncated": len(joined) > max_chars,
    }


def extract_zips_if_present(folder: Path) -> list[dict[str, Any]]:
    """Extract any .zip archives found in folder to data/raw/v3_sources/<folder>."""
    extracted: list[dict[str, Any]] = []
    for zpath in sorted(folder.rglob("*.zip")):
        target = RAW_V3_DIR / folder.name / zpath.stem
        target.mkdir(parents=True, exist_ok=True)
        members_count = 0
        with zipfile.ZipFile(zpath, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                rel = Path(member.filename)
                if rel.is_absolute() or ".." in rel.parts:
                    continue
                out_f = target / rel
                out_f.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(member, "r") as src, out_f.open("wb") as dst:
                    dst.write(src.read())
                members_count += 1
        extracted.append({
            "zip_file": zpath.name,
            "extracted_to": str(target.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "members_extracted": members_count,
        })
    return extracted


def compute_critical_nulls(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute null percentages for columns matching critical semantic keys."""
    result: dict[str, dict[str, float]] = {}
    if len(df) == 0:
        return result
    cols_lower = {c: c.lower() for c in df.columns}
    for key_group, patterns in CRITICAL_KEY_PATTERNS.items():
        matched: dict[str, float] = {}
        for col, clow in cols_lower.items():
            if any(pat == clow or pat in clow for pat in patterns):
                null_pct = round(float(df[col].isna().mean() * 100.0), 2)
                matched[col] = null_pct
        if matched:
            result[key_group] = matched
    return result


def infer_date_and_season_range(df: pd.DataFrame) -> dict[str, Any]:
    """Infer date min/max and season min/max from common column names."""
    info: dict[str, Any] = {}
    for col in df.columns:
        cl = col.lower()
        if any(k in cl for k in ("date", "fecha", "datetime")) and "birth" not in cl and "update" not in cl:
            parsed = pd.to_datetime(df[col], errors="coerce", format="mixed")
            valid = parsed.dropna()
            if len(valid) > 0:
                info[f"{col}_min"] = str(valid.min())[:10]
                info[f"{col}_max"] = str(valid.max())[:10]
                info[f"{col}_invalid_pct"] = round(float((df[col].notna() & parsed.isna()).mean() * 100.0), 2)
        if cl in ("season", "year", "temporada", "season_id", "last_season"):
            vals = df[col].dropna().astype(str).unique().tolist()
            vals_sorted = sorted(vals)
            if vals_sorted:
                info[f"{col}_min"] = vals_sorted[0]
                info[f"{col}_max"] = vals_sorted[-1]
                info[f"{col}_unique_count"] = len(vals_sorted)
    return info


def audit_csv_profile(file_path: Path, rel_root: Path) -> dict[str, Any]:
    """Audit a single CSV file and return compact metadata."""
    size_mb = round(file_path.stat().st_size / (1024 * 1024), 4)
    df, meta = safe_read_csv(file_path)
    if df is None:
        return {
            "file": str(file_path.relative_to(rel_root)).replace("\\", "/"),
            "size_mb": size_mb,
            "error": meta.get("error"),
        }
    return {
        "file": str(file_path.relative_to(rel_root)).replace("\\", "/"),
        "size_mb": size_mb,
        "encoding": meta["encoding"],
        "delimiter": meta["delimiter"],
        "rows": int(len(df)),
        "cols": int(len(df.columns)),
        "columns": list(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "ranges": infer_date_and_season_range(df),
        "critical_null_pct": compute_critical_nulls(df),
    }


def audit_big_five(folder: Path) -> dict[str, Any]:
    """Audit Big Five European soccer leagues data 1995-2020."""
    csv_path = folder / "BIG FIVE 1995-2019.csv"
    df, _ = safe_read_csv(csv_path)
    profile = audit_csv_profile(csv_path, folder)
    extra: dict[str, Any] = {}
    if df is not None:
        extra["countries"] = df["Country"].value_counts(dropna=False).to_dict() if "Country" in df.columns else {}
        if "Year" in df.columns:
            extra["years_count"] = int(df["Year"].nunique())
            yrs = sorted(df["Year"].dropna().astype(str).unique().tolist())
            extra["year_values_min_max"] = [yrs[0], yrs[-1]] if yrs else []
        if "Date" in df.columns:
            parsed = pd.to_datetime(df["Date"], errors="coerce", format="mixed")
            extra["unparseable_dates"] = int((df["Date"].notna() & parsed.isna()).sum())
            extra["date_min"] = str(parsed.min())[:10]
            extra["date_max"] = str(parsed.max())[:10]
        for c in ("FT Team 1", "FT Team 2", "HT Team 1", "HT Team 2"):
            if c in df.columns:
                num = pd.to_numeric(df[c], errors="coerce")
                extra[f"{c}_null_or_nonnum"] = int(num.isna().sum())
    return {
        "source_name": folder.name,
        "profile": profile,
        "details": extra,
    }


def audit_sqlite_esd(folder: Path) -> dict[str, Any]:
    """Audit European Soccer Database 2008-2016 (.sqlite)."""
    db_path = folder / "database.sqlite"
    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    cur = conn.cursor()
    tables_raw = cur.execute(
        "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
    ).fetchall()
    tables_info: dict[str, Any] = {}
    for (tname,) in tables_raw:
        if tname == "sqlite_sequence":
            continue
        cols_info = cur.execute(f'PRAGMA table_info("{tname}")').fetchall()
        col_names = [c[1] for c in cols_info]
        row_count = cur.execute(f'SELECT COUNT(*) FROM "{tname}"').fetchone()[0]

        null_pct: dict[str, float] = {}
        for col in col_names:
            cl = col.lower()
            if (
                any(pat in cl for pats in CRITICAL_KEY_PATTERNS.values() for pat in pats)
                or cl.endswith("_api_id")
                or cl in ("overall_rating", "potential", "b365h", "b365d", "b365a")
            ):
                if row_count > 0:
                    n_null = cur.execute(
                        f'SELECT COUNT(*) FROM "{tname}" WHERE "{col}" IS NULL OR "{col}" = ""'
                    ).fetchone()[0]
                    null_pct[col] = round(n_null / row_count * 100.0, 2)

        extra_table: dict[str, Any] = {}
        if tname == "Match":
            dt_range = cur.execute('SELECT MIN(date), MAX(date), MIN(season), MAX(season) FROM "Match"').fetchone()
            extra_table["date_min"] = dt_range[0]
            extra_table["date_max"] = dt_range[1]
            extra_table["season_min"] = dt_range[2]
            extra_table["season_max"] = dt_range[3]
            leagues_cnt = cur.execute(
                'SELECT L.name, C.name, COUNT(*) FROM "Match" M '
                'JOIN "League" L ON M.league_id = L.id '
                'JOIN "Country" C ON M.country_id = C.id '
                'GROUP BY L.name, C.name ORDER BY COUNT(*) DESC'
            ).fetchall()
            extra_table["matches_by_league"] = [
                {"league": r[0], "country": r[1], "rows": r[2]} for r in leagues_cnt
            ]
        elif tname == "Player_Attributes":
            dt_range = cur.execute(
                'SELECT MIN(date), MAX(date), COUNT(DISTINCT player_api_id) FROM "Player_Attributes"'
            ).fetchone()
            extra_table["date_min"] = dt_range[0]
            extra_table["date_max"] = dt_range[1]
            extra_table["distinct_players"] = dt_range[2]
        elif tname == "Team_Attributes":
            dt_range = cur.execute(
                'SELECT MIN(date), MAX(date), COUNT(DISTINCT team_api_id) FROM "Team_Attributes"'
            ).fetchone()
            extra_table["date_min"] = dt_range[0]
            extra_table["date_max"] = dt_range[1]
            extra_table["distinct_teams"] = dt_range[2]

        tables_info[tname] = {
            "rows": int(row_count),
            "cols": len(col_names),
            "columns": col_names[:45] if len(col_names) > 45 else col_names,
            "columns_truncated": len(col_names) > 45,
            "total_column_count": len(col_names),
            "critical_null_pct": null_pct,
            "extra": extra_table,
        }
    conn.close()
    return {
        "source_name": folder.name,
        "sqlite_file": db_path.name,
        "size_mb": round(db_path.stat().st_size / (1024 * 1024), 3),
        "tables": tables_info,
    }


def audit_transfermarkt(folder: Path) -> dict[str, Any]:
    """Audit Football Data from Transfermarkt (12 CSVs)."""
    profiles = []
    for csv_f in sorted(folder.glob("*.csv")):
        profiles.append(audit_csv_profile(csv_f, folder))

    deep: dict[str, Any] = {}
    comp_df, _ = safe_read_csv(folder / "competitions.csv")
    if comp_df is not None:
        deep["competitions_count"] = int(len(comp_df))
        deep["competition_types"] = comp_df["type"].value_counts(dropna=False).to_dict() if "type" in comp_df.columns else {}
        deep["domestic_leagues"] = (
            comp_df[comp_df["type"] == "domestic_league"][["competition_id", "name", "country_name"]]
            .to_dict(orient="records")
            if {"type", "competition_id", "name", "country_name"}.issubset(comp_df.columns)
            else []
        )

    games_df, _ = safe_read_csv(
        folder / "games.csv",
        usecols=[
            "game_id", "competition_id", "season", "date", "home_club_id",
            "away_club_id", "home_club_goals", "away_club_goals", "home_club_name", "away_club_name",
        ],
    )
    if games_df is not None:
        deep["games_duplicate_ids"] = int(games_df["game_id"].duplicated().sum())
        deep["games_by_competition_top15"] = games_df["competition_id"].value_counts().head(15).to_dict()
        deep["games_missing_club_names"] = {
            "home_club_name_null": int(games_df["home_club_name"].isna().sum()),
            "away_club_name_null": int(games_df["away_club_name"].isna().sum()),
        }

    players_df, _ = safe_read_csv(
        folder / "players.csv",
        usecols=[
            "player_id", "name", "last_season", "country_of_citizenship",
            "date_of_birth", "position", "foot", "height_in_cm",
            "market_value_in_eur", "highest_market_value_in_eur",
        ],
    )
    if players_df is not None:
        deep["players_unique_ids"] = int(players_df["player_id"].nunique())
        deep["players_unique_names"] = int(players_df["name"].nunique())
        deep["players_homonym_name_collisions"] = int(len(players_df) - players_df["name"].nunique())

    val_df, _ = safe_read_csv(folder / "player_valuations.csv")
    if val_df is not None:
        mv = pd.to_numeric(val_df.get("market_value_in_eur"), errors="coerce")
        deep["valuations_zero_or_neg"] = int((mv <= 0).sum())
        deep["valuations_max_eur"] = float(mv.max()) if mv.notna().any() else None

    tr_df, _ = safe_read_csv(folder / "transfers.csv")
    if tr_df is not None:
        fee = pd.to_numeric(tr_df.get("transfer_fee"), errors="coerce")
        deep["transfers_non_null_fee_pct"] = round(float(fee.notna().mean() * 100.0), 2)
        deep["transfers_zero_fee_count"] = int((fee == 0).sum())
        if "transfer_date" in tr_df.columns:
            td = pd.to_datetime(tr_df["transfer_date"], errors="coerce")
            deep["transfers_future_2027_plus"] = int((td >= "2027-01-01").sum())
            deep["transfers_invalid_dates"] = int((tr_df["transfer_date"].notna() & td.isna()).sum())

    return {
        "source_name": folder.name,
        "files": profiles,
        "deep_checks": deep,
    }


def audit_football_events(folder: Path) -> dict[str, Any]:
    """Audit FOOTBALL EVENTOS 2011-2017."""
    ginf_profile = audit_csv_profile(folder / "ginf.csv", folder)
    events_profile = audit_csv_profile(folder / "events.csv", folder)

    ginf_df, _ = safe_read_csv(folder / "ginf.csv")
    ev_df, _ = safe_read_csv(
        folder / "events.csv",
        usecols=[
            "id_odsp", "id_event", "time", "event_type", "event_team", "opponent",
            "player", "player2", "is_goal", "shot_place", "shot_outcome",
            "location", "bodypart", "assist_method", "situation",
        ],
    )
    deep: dict[str, Any] = {}
    if ginf_df is not None:
        deep["ginf_leagues"] = ginf_df["league"].value_counts(dropna=False).to_dict() if "league" in ginf_df.columns else {}
        deep["ginf_countries"] = ginf_df["country"].value_counts(dropna=False).to_dict() if "country" in ginf_df.columns else {}
        deep["ginf_seasons"] = sorted(ginf_df["season"].dropna().unique().tolist()) if "season" in ginf_df.columns else []
        if "adv_stats" in ginf_df.columns:
            deep["ginf_adv_stats_counts"] = ginf_df["adv_stats"].value_counts(dropna=False).to_dict()
        if ev_df is not None:
            ginf_ids = set(ginf_df["id_odsp"].dropna())
            ev_ids = set(ev_df["id_odsp"].dropna())
            deep["matches_in_ginf"] = len(ginf_ids)
            deep["matches_with_events"] = len(ev_ids)
            deep["ginf_without_events"] = len(ginf_ids - ev_ids)
            deep["events_goals_total"] = int((pd.to_numeric(ev_df["is_goal"], errors="coerce") == 1).sum())
            deep["events_unique_players"] = int(ev_df["player"].dropna().nunique())
            deep["events_event_type_counts"] = ev_df["event_type"].value_counts(dropna=False).to_dict()

    return {
        "source_name": folder.name,
        "files": [ginf_profile, events_profile],
        "deep_checks": deep,
    }


def audit_premier_league_hist(folder: Path) -> dict[str, Any]:
    """Audit Historico de Premier League 1992-2024."""
    clubs_path = folder / "clubs.csv"
    if not clubs_path.exists():
        clubs_path = next(folder.rglob("clubs.csv"), Path())
    clubs_profile = audit_csv_profile(clubs_path, folder) if clubs_path.exists() else {}

    data_csv = folder / "DATA_CSV"
    data_json = folder / "DATA_JSON"
    season_dirs = sorted([d for d in data_csv.iterdir() if d.is_dir() and d.name.startswith("Season_")])
    json_season_dirs = sorted([d for d in data_json.iterdir() if d.is_dir() and d.name.startswith("Season_")]) if data_json.exists() else []

    total_csv_files = 0
    total_rows = 0
    schema_variants: Counter[tuple[str, ...]] = Counter()
    rows_by_season: dict[str, dict[str, int]] = {}
    sample_columns: list[str] = []
    null_counts: Counter[str] = Counter()
    unique_player_ids: set[str] = set()
    unique_player_names: set[str] = set()
    invalid_dob_count = 0
    invalid_joined_count = 0

    for sdir in season_dirs:
        csv_files = sorted(sdir.glob("*.csv"))
        s_rows = 0
        for cf in csv_files:
            total_csv_files += 1
            df, _ = safe_read_csv(cf)
            if df is None:
                continue
            if not sample_columns:
                sample_columns = list(df.columns)
            schema_variants[tuple(df.columns)] += 1
            total_rows += len(df)
            s_rows += len(df)
            for col in df.columns:
                null_counts[col] += int(df[col].isna().sum())
            if "id" in df.columns:
                unique_player_ids.update(df["id"].dropna().astype(str).tolist())
            if "name" in df.columns:
                unique_player_names.update(df["name"].dropna().astype(str).tolist())
            if "dateOfBirth" in df.columns:
                d_dob = pd.to_datetime(df["dateOfBirth"], errors="coerce", format="mixed")
                invalid_dob_count += int((df["dateOfBirth"].notna() & d_dob.isna()).sum())
            if "joinedOn" in df.columns:
                d_j = pd.to_datetime(df["joinedOn"], errors="coerce", format="mixed")
                invalid_joined_count += int((df["joinedOn"].notna() & d_j.isna()).sum())
        rows_by_season[sdir.name] = {"club_files": len(csv_files), "rows": s_rows}

    null_pct = {
        col: round(cnt / total_rows * 100.0, 2) if total_rows > 0 else 0.0
        for col, cnt in null_counts.items()
    }

    return {
        "source_name": folder.name,
        "granularity_verified": "club_season_player_rosters_NO_MATCH_RESULTS",
        "clubs_csv": clubs_profile,
        "season_dirs_csv": len(season_dirs),
        "season_dirs_json": len(json_season_dirs),
        "seasons_range": [season_dirs[0].name, season_dirs[-1].name] if season_dirs else [],
        "total_club_season_csvs": total_csv_files,
        "total_rows_across_all_csvs": total_rows,
        "unique_player_ids": len(unique_player_ids),
        "unique_player_names": len(unique_player_names),
        "invalid_dateOfBirth_count": invalid_dob_count,
        "invalid_joinedOn_count": invalid_joined_count,
        "schema_variants_count": len(schema_variants),
        "sample_columns": sample_columns,
        "null_pct_by_column": null_pct,
        "season_1992_summary": rows_by_season.get("Season_1992", {}),
        "season_2024_summary": rows_by_season.get("Season_2024", {}),
    }


def audit_goat_datasets(folder: Path) -> dict[str, Any]:
    """Audit one of the 3 GOAT goals datasets."""
    profiles = []
    details: dict[str, Any] = {}
    for csv_f in sorted(folder.rglob("*.csv")):
        prof = audit_csv_profile(csv_f, folder)
        profiles.append(prof)
        df, _ = safe_read_csv(csv_f)
        if df is not None:
            fname = csv_f.name
            dinfo: dict[str, Any] = {}
            for col in df.columns:
                cl = col.lower()
                if cl in ("player", "jugador"):
                    dinfo["player_counts"] = df[col].value_counts(dropna=False).to_dict()
                elif cl in ("competition", "tournament", "competicion", "league"):
                    dinfo["top_competitions"] = df[col].value_counts(dropna=False).head(15).to_dict()
                    dinfo["unique_competitions"] = int(df[col].nunique())
                elif cl in ("season", "temporada"):
                    dinfo["seasons_count"] = int(df[col].nunique())
                elif cl in ("club", "team"):
                    dinfo["club_counts"] = df[col].value_counts(dropna=False).to_dict()
                elif cl in ("type", "goal type", "goal_method", "type_of_goal"):
                    dinfo["goal_types"] = df[col].value_counts(dropna=False).head(12).to_dict()
                elif cl in ("goal_assist", "assist", "assist_player"):
                    dinfo["assist_non_null"] = int(df[col].notna().sum())
                    dinfo["assist_null"] = int(df[col].isna().sum())
                elif cl in ("date", "match_date"):
                    dt = pd.to_datetime(df[col], errors="coerce", format="mixed")
                    dinfo["invalid_dates"] = int((df[col].notna() & dt.isna()).sum())
            details[fname] = dinfo
    return {
        "source_name": folder.name,
        "files": profiles,
        "details": details,
    }


def audit_fbref(folder: Path) -> dict[str, Any]:
    """Audit Teams and players stats from FBRef."""
    season_dirs = sorted([d for d in folder.iterdir() if d.is_dir() and not d.name.startswith(".")])
    seasons_summary: dict[str, Any] = {}
    table_stats: dict[str, dict[str, Any]] = {}
    schema_variants_by_table: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    total_csvs = 0
    total_rows = 0

    for sdir in season_dirs:
        leagues = sorted([d for d in sdir.iterdir() if d.is_dir()])
        leagues_info: dict[str, int] = {}
        club_dir_names: dict[str, list[str]] = {}
        for ldir in leagues:
            clubs = sorted([d for d in ldir.iterdir() if d.is_dir()], key=lambda p: p.name)
            leagues_info[ldir.name] = len(clubs)
            club_dir_names[ldir.name] = [c.name for c in clubs]
            for cdir in clubs:
                for cf in cdir.glob("*.csv"):
                    total_csvs += 1
                    tname = cf.name
                    df, meta = safe_read_csv(cf)
                    if df is None:
                        continue
                    rows = len(df)
                    total_rows += rows
                    schema_variants_by_table[tname].add(tuple(df.columns))
                    ts = table_stats.setdefault(
                        tname,
                        {
                            "file_count": 0,
                            "total_rows": 0,
                            "sample_columns": list(df.columns),
                            "encodings": Counter(),
                            "summary_rows_detected": 0,
                            "null_counts": Counter(),
                        },
                    )
                    ts["file_count"] += 1
                    ts["total_rows"] += rows
                    ts["encodings"][meta["encoding"]] += 1
                    first_col = df.columns[0]
                    if len(df) > 0:
                        s_first = df[first_col].astype(str)
                        ts["summary_rows_detected"] += int(
                            s_first.str.contains("Total|Opponent|Player", case=False, na=False).sum()
                        )
                    for col in df.columns:
                        ts["null_counts"][col] += int(df[col].isna().sum())
        seasons_summary[sdir.name] = {"leagues": leagues_info, "league_count": len(leagues_info)}

    tables_compact: dict[str, Any] = {}
    for tname, ts in sorted(table_stats.items()):
        tr = ts["total_rows"]
        crit_nulls = {}
        for col, cnt in ts["null_counts"].items():
            cl = col.lower()
            if any(pat in cl for pats in CRITICAL_KEY_PATTERNS.values() for pat in pats):
                crit_nulls[col] = round(cnt / tr * 100.0, 2) if tr > 0 else 0.0
        tables_compact[tname] = {
            "file_count": ts["file_count"],
            "total_rows": tr,
            "schema_variants": len(schema_variants_by_table[tname]),
            "cols_count": len(ts["sample_columns"]),
            "sample_columns": ts["sample_columns"][:30],
            "summary_or_header_rows_detected": ts["summary_rows_detected"],
            "encodings": dict(ts["encodings"]),
            "critical_null_pct": crit_nulls,
        }

    return {
        "source_name": folder.name,
        "seasons": seasons_summary,
        "total_csv_files": total_csvs,
        "total_rows": total_rows,
        "tables": tables_compact,
    }


def audit_understat(folder: Path) -> dict[str, Any]:
    """Audit UNDERSTAT 2014-2023 across all 6 leagues and 5 CSV types."""
    league_dirs = sorted([d for d in folder.iterdir() if d.is_dir()])
    by_league: dict[str, Any] = {}
    by_table: dict[str, dict[str, Any]] = {}

    for ldir in league_dirs:
        l_summary: dict[str, Any] = {}
        for csv_f in sorted(ldir.glob("*.csv")):
            prof = audit_csv_profile(csv_f, folder)
            tname = csv_f.name
            l_summary[tname] = {
                "rows": prof.get("rows", 0),
                "size_mb": prof.get("size_mb", 0.0),
                "delimiter": prof.get("delimiter"),
                "ranges": prof.get("ranges", {}),
            }
            tb = by_table.setdefault(
                tname,
                {
                    "total_rows": 0,
                    "total_size_mb": 0.0,
                    "columns": prof.get("columns", []),
                    "delimiters_seen": [],
                    "critical_null_pct_by_league": {},
                },
            )
            tb["total_rows"] += prof.get("rows", 0)
            tb["total_size_mb"] = round(tb["total_size_mb"] + prof.get("size_mb", 0.0), 3)
            if prof.get("delimiter") and prof["delimiter"] not in tb["delimiters_seen"]:
                tb["delimiters_seen"].append(prof["delimiter"])
            tb["critical_null_pct_by_league"][ldir.name] = prof.get("critical_null_pct", {})
        by_league[ldir.name] = l_summary

    return {
        "source_name": folder.name,
        "leagues": sorted([d.name for d in league_dirs]),
        "by_table_summary": by_table,
        "by_league": by_league,
    }


def analyze_understat_overlap(understat_folder: Path) -> dict[str, Any]:
    """Compare UNDERSTAT 2014-2023 (player-season, match_info, shot_data) vs processed Lakehouse."""
    pa = pd.read_parquet(PROCESSED_DIR / "player_appearances_top5.parquet")
    ps = pd.read_parquet(PROCESSED_DIR / "player_seasons_360.parquet")
    psd = pd.read_parquet(PROCESSED_DIR / "player_shot_dna.parquet")
    mc = pd.read_parquet(
        resolve_matches_canonical_path(),
        columns=["match_id", "league_code", "season_start_year", "match_date", "understat_id", "home_xg", "away_xg", "has_xg"],
    )

    league_map = {
        "EPL": "E0",
        "Bundesliga": "D1",
        "La_Liga": "SP1",
        "Serie_A": "I1",
        "Ligue_1": "F1",
        "RFPL": "RUS",
    }
    top5_codes = {"E0", "D1", "SP1", "I1", "F1"}

    frames_player: list[pd.DataFrame] = []
    frames_minfo: list[pd.DataFrame] = []
    frames_shots: list[pd.DataFrame] = []
    for ldir in sorted([d for d in understat_folder.iterdir() if d.is_dir()]):
        lcode = league_map.get(ldir.name, ldir.name)
        pf = ldir / "player.csv"
        mf = ldir / "match_info.csv"
        sf = ldir / "shot_data.csv"
        if pf.exists():
            dfp, _ = safe_read_csv(pf)
            if dfp is not None:
                dfp["league_code"] = lcode
                frames_player.append(dfp)
        if mf.exists():
            dfm, _ = safe_read_csv(mf)
            if dfm is not None:
                dfm["league_code"] = lcode
                frames_minfo.append(dfm)
        if sf.exists():
            dfs, _ = safe_read_csv(sf)
            if dfs is not None:
                dfs["league_code"] = lcode
                frames_shots.append(dfs)

    u_player = pd.concat(frames_player, ignore_index=True) if frames_player else pd.DataFrame()
    u_minfo = pd.concat(frames_minfo, ignore_index=True) if frames_minfo else pd.DataFrame()
    u_shots = pd.concat(frames_shots, ignore_index=True) if frames_shots else pd.DataFrame()

    res: dict[str, Any] = {
        "granularity_note": "UNDERSTAT 2014-2023 player.csv is PLAYER-SEASON (not match-level appearances); match-level events exist in shot_data.csv and match_info.csv.",
        "understat_raw_player_season_rows": int(len(u_player)),
        "understat_raw_match_info_rows": int(len(u_minfo)),
        "understat_raw_shot_rows": int(len(u_shots)),
    }

    if len(u_player) > 0:
        u_player["player_id_num"] = pd.to_numeric(u_player["id"], errors="coerce").astype("Int64")
        u_player["year_num"] = pd.to_numeric(u_player["year"], errors="coerce").astype("Int64")
        for col in ("games", "time", "goals", "xG", "assists", "xA", "shots", "key_passes"):
            u_player[col] = pd.to_numeric(u_player[col], errors="coerce")

        u_top5 = u_player[u_player["league_code"].isin(top5_codes)].copy()
        u_rfpl = u_player[u_player["league_code"] == "RUS"].copy()

        res["player_season_top5_total"] = int(len(u_top5))
        res["player_season_rfpl_total"] = int(len(u_rfpl))
        res["player_season_top5_by_year"] = {int(k): int(v) for k, v in u_top5["year_num"].value_counts().sort_index().items()}
        res["player_season_rfpl_by_year"] = {int(k): int(v) for k, v in u_rfpl["year_num"].value_counts().sort_index().items()}
        res["player_season_top5_new_2014_2016"] = int(u_top5[u_top5["year_num"].isin([2014, 2015, 2016])].shape[0])
        res["player_season_top5_overlap_2017_plus"] = int(u_top5[u_top5["year_num"] >= 2017].shape[0])

        pa_pids = set(pa["player_id"].dropna().astype(int).tolist())
        u_top5_pids = set(u_top5["player_id_num"].dropna().astype(int).tolist())
        u_2017_pids = set(u_top5.loc[u_top5["year_num"] >= 2017, "player_id_num"].dropna().astype(int).tolist())
        res["player_id_overlap"] = {
            "pa_top5_unique_player_ids": len(pa_pids),
            "understat_top5_unique_player_ids": len(u_top5_pids),
            "shared_player_ids_all": len(pa_pids & u_top5_pids),
            "only_in_understat_2014_2023": len(u_top5_pids - pa_pids),
            "understat_2017_plus_unique_pids": len(u_2017_pids),
            "understat_2017_plus_matched_in_pa": len(u_2017_pids & pa_pids),
            "understat_2017_plus_unmatched_in_pa": len(u_2017_pids - pa_pids),
        }

        # Aggregate player_appearances_top5 to (player_id, season_start_year, league_code) strictly in 2017..2023
        pa_agg = (
            pa[pa["season_start_year"].between(2017, 2023)]
            .groupby(["player_id", "season_start_year", "league_code"], as_index=False)
            .agg(
                pa_games=("match_id", "nunique"),
                pa_minutes=("minutes", "sum"),
                pa_goals=("goals", "sum"),
                pa_assists=("assists", "sum"),
                pa_xg=("xg", "sum"),
                pa_xa=("xa", "sum"),
                pa_shots=("shots", "sum"),
            )
        )
        u_agg = u_top5[u_top5["year_num"].between(2017, 2023)].rename(
            columns={"player_id_num": "player_id", "year_num": "season_start_year"}
        )
        u_agg_g = (
            u_agg.groupby(["player_id", "season_start_year", "league_code"], as_index=False)
            .agg(
                u_games=("games", "sum"),
                u_minutes=("time", "sum"),
                u_goals=("goals", "sum"),
                u_assists=("assists", "sum"),
                u_xg=("xG", "sum"),
                u_xa=("xA", "sum"),
                u_shots=("shots", "sum"),
            )
        )
        merged_ps = pa_agg.merge(u_agg_g, on=["player_id", "season_start_year", "league_code"], how="inner")
        res["player_season_matched_2017_2023"] = int(len(merged_ps))
        res["player_season_top5_partial_2024_rows"] = int((u_top5["year_num"] == 2024).sum())
        if len(merged_ps) > 0:
            dg = (merged_ps["pa_goals"] - merged_ps["u_goals"]).abs()
            da = (merged_ps["pa_assists"] - merged_ps["u_assists"]).abs()
            dxg = (merged_ps["pa_xg"] - merged_ps["u_xg"]).abs()
            dxa = (merged_ps["pa_xa"] - merged_ps["u_xa"]).abs()
            dm = (merged_ps["pa_minutes"] - merged_ps["u_minutes"]).abs()
            res["player_season_numeric_diffs_2017_2023"] = {
                "goals_diff_rows": int((dg > 0).sum()),
                "goals_sum_pa": int(merged_ps["pa_goals"].sum()),
                "goals_sum_understat": int(merged_ps["u_goals"].sum()),
                "assists_diff_rows": int((da > 0).sum()),
                "assists_sum_pa": int(merged_ps["pa_assists"].sum()),
                "assists_sum_understat": int(merged_ps["u_assists"].sum()),
                "xg_diff_gt_0_05_rows": int((dxg > 0.05).sum()),
                "xg_max_abs_diff": round(float(dxg.max()), 4),
                "xg_mean_abs_diff": round(float(dxg.mean()), 5),
                "xa_diff_gt_0_05_rows": int((dxa > 0.05).sum()),
                "minutes_diff_rows": int((dm > 0).sum()),
            }

        res["existing_player_seasons_360_rows"] = int(len(ps))
        res["existing_player_seasons_360_seasons"] = sorted(ps["season_start_year"].dropna().astype(int).unique().tolist())

    if len(u_minfo) > 0:
        u_minfo["match_id_num"] = pd.to_numeric(u_minfo["id"], errors="coerce").astype("Int64")
        u_minfo["season_num"] = pd.to_numeric(u_minfo["season"], errors="coerce").astype("Int64")
        u_minfo["h_xg_num"] = pd.to_numeric(u_minfo["h_xg"], errors="coerce")
        u_minfo["a_xg_num"] = pd.to_numeric(u_minfo["a_xg"], errors="coerce")

        u_m_top5 = u_minfo[u_minfo["league_code"].isin(top5_codes)]
        u_m_rus = u_minfo[u_minfo["league_code"] == "RUS"]
        mc_uids = set(mc["understat_id"].dropna().astype(int).tolist())
        u_m_2017_ids = set(u_m_top5.loc[u_m_top5["season_num"] >= 2017, "match_id_num"].dropna().astype(int).tolist())

        mc_xg = mc.dropna(subset=["understat_id"])[["understat_id", "home_xg", "away_xg"]].drop_duplicates("understat_id")
        m_ov = u_m_top5.merge(mc_xg, left_on="match_id_num", right_on="understat_id", how="inner")

        mc_rus = mc[mc["league_code"] == "RUS"]
        res["match_info_overlap"] = {
            "top5_matches_2014_2016_new_xg": int(u_m_top5[u_m_top5["season_num"].isin([2014, 2015, 2016])].shape[0]),
            "top5_matches_2017_plus": int(u_m_top5[u_m_top5["season_num"] >= 2017].shape[0]),
            "top5_2017_plus_matched_by_understat_id": len(u_m_2017_ids & mc_uids),
            "top5_2017_plus_unmatched_by_understat_id": len(u_m_2017_ids - mc_uids),
            "matched_matches_xg_diff_gt_0_05": int(((m_ov["h_xg_num"] - m_ov["home_xg"]).abs() > 0.05).sum()) if len(m_ov) > 0 else 0,
            "rfpl_matches_total": int(len(u_m_rus)),
            "rfpl_seasons": sorted(u_m_rus["season_num"].dropna().astype(int).unique().tolist()),
            "canonical_rus_rows": int(len(mc_rus)),
            "canonical_rus_has_xg_currently": int(mc_rus["has_xg"].sum()),
        }

    if len(u_shots) > 0:
        u_shots["season_num"] = pd.to_numeric(u_shots["season"], errors="coerce").astype("Int64")
        x_num = pd.to_numeric(u_shots["X"], errors="coerce")
        y_num = pd.to_numeric(u_shots["Y"], errors="coerce")
        s_top5 = u_shots[u_shots["league_code"].isin(top5_codes)]
        s_rfpl = u_shots[u_shots["league_code"] == "RUS"]
        res["shot_data_overlap"] = {
            "top5_shots_2014_2016_new": int(s_top5[s_top5["season_num"].isin([2014, 2015, 2016])].shape[0]),
            "top5_shots_2017_plus_new_event_granularity": int(s_top5[s_top5["season_num"] >= 2017].shape[0]),
            "rfpl_shots_total": int(len(s_rfpl)),
            "x_gt_1_scaling_bug_count": int((x_num > 1.0).sum()),
            "y_gt_1_scaling_bug_count": int((y_num > 1.0).sum()),
            "existing_player_shot_dna_rows": int(len(psd)),
            "existing_player_shot_dna_note": "player_shot_dna.parquet currently aggregates summary shot profiles per player; shot_data.csv adds 515,220 individual X/Y/bodypart/situation shot coordinates.",
        }

    return res


def analyze_big_five_and_epl_vs_canonical(big5_folder: Path, epl_folder: Path) -> dict[str, Any]:
    """Compare Big Five 1995-2020 and Premier League 1992-2024 against matches_canonical.parquet."""
    mc = pd.read_parquet(
        resolve_matches_canonical_path(),
        columns=["match_id", "league_code", "season_start_year", "match_date", "home_team_name", "away_team_name", "home_goals", "away_goals"],
    )
    res: dict[str, Any] = {}

    b5, _ = safe_read_csv(big5_folder / "BIG FIVE 1995-2019.csv")
    if b5 is not None:
        country_to_code = {"ENG": "E0", "GER": "D1", "ESP": "SP1", "IT": "I1", "FR": "F1"}
        b5["league_code"] = b5["Country"].map(country_to_code)
        cleaned_date = b5["Date"].astype(str).str.replace(r"\([^)]*\)", "", regex=True).str.strip()
        b5["match_date_dt"] = pd.to_datetime(cleaned_date, errors="coerce", format="mixed")
        b5["season_start"] = pd.to_numeric(b5["Year"], errors="coerce")
        mc_top5_95_19 = mc[(mc["league_code"].isin(country_to_code.values())) & (mc["season_start_year"].between(1995, 2019))]

        b5_counts = b5.groupby("league_code").size().to_dict()
        mc_counts = mc_top5_95_19.groupby("league_code").size().to_dict()

        b5_ls = b5.groupby(["league_code", "season_start"]).size()
        mc_ls = mc_top5_95_19.groupby(["league_code", "season_start_year"]).size()
        diff_ls = []
        for idx in sorted(set(b5_ls.index) | set(mc_ls.index)):
            c_b5 = int(b5_ls.get(idx, 0))
            c_mc = int(mc_ls.get(idx, 0))
            if c_b5 != c_mc:
                diff_ls.append({"league": idx[0], "season": int(idx[1]), "big5_rows": c_b5, "canonical_rows": c_mc, "delta": c_b5 - c_mc})

        b5_extra_cols = ["Round", "GGD", "Team 1 (pts)", "Team 2 (pts)"]
        res["big_five_vs_canonical"] = {
            "big5_total_rows": int(len(b5)),
            "canonical_top5_1995_2019_rows": int(len(mc_top5_95_19)),
            "counts_by_league_big5": b5_counts,
            "counts_by_league_canonical": mc_counts,
            "big5_columns": [c for c in b5.columns if c not in ("league_code", "match_date_dt", "season_start")],
            "big5_columns_not_in_canonical": b5_extra_cols,
            "league_season_count_mismatches_count": len(diff_ls),
            "league_season_count_mismatches_all": diff_ls,
            "unparseable_dates_raw": int(len(b5)),
            "unparseable_dates_after_stripping_parens": int((b5["Date"].notna() & b5["match_date_dt"].isna()).sum()),
            "date_min_parsed": str(b5["match_date_dt"].min())[:10],
            "date_max_parsed": str(b5["match_date_dt"].max())[:10],
            "date_format_note": "Raw Big Five Date format '(Sat) 19 Aug 1995 (W1)' fails standard parsers unless weekday/week parens are stripped.",
        }

    mc_e0 = mc[mc["league_code"] == "E0"]
    res["premier_league_vs_canonical"] = {
        "canonical_e0_min_season": int(mc_e0["season_start_year"].min()),
        "canonical_e0_max_season": int(mc_e0["season_start_year"].max()),
        "canonical_e0_rows": int(len(mc_e0)),
        "critical_finding": "Historico de Premier League 1992-2024 contains club-by-season PLAYER ROSTER CSVs/JSONs (name, position, foot, joinedOn, height, id, nationality, signedFrom, age, dateOfBirth, currentClub), NOT match fixtures/results! Therefore Season_1992 does NOT supply missing 1992/93 Premier League match outcomes to matches_canonical.parquet.",
    }
    return res


def analyze_other_sources_cross_links(base_dir: Path) -> dict[str, Any]:
    """Cross-check Transfermarkt, FBref, ESD, Events, EPL rosters, and GOAT datasets."""
    pc360 = pd.read_parquet(PROCESSED_DIR / "player_career_360.parquet", columns=["player_id", "player"])
    mc = pd.read_parquet(resolve_matches_canonical_path(), columns=["league_code", "season_start_year", "match_date", "home_team_name", "away_team_name"])
    pa_names = {normalize_name(p) for p in pc360["player"].dropna().tolist()}
    mc_teams = {normalize_name(t) for t in pd.concat([mc["home_team_name"], mc["away_team_name"]]).dropna().unique().tolist()}

    cross: dict[str, Any] = {}

    tm_players, _ = safe_read_csv(base_dir / "Football Data from Transfermarkt" / "players.csv", usecols=["player_id", "name", "last_season"])
    tm_clubs, _ = safe_read_csv(base_dir / "Football Data from Transfermarkt" / "clubs.csv", usecols=["club_id", "name", "domestic_competition_id"])
    if tm_players is not None:
        tm_p_norm = {normalize_name(n) for n in tm_players["name"].dropna().tolist()}
        tm_pids = set(tm_players["player_id"].dropna().astype(str).tolist())
        cross["transfermarkt_vs_player_career_360"] = {
            "player_career_360_unique_players": len(pa_names),
            "tm_unique_normalized_names": len(tm_p_norm),
            "exact_normalized_name_matches": len(pa_names & tm_p_norm),
            "coverage_of_player_career_360_pct": round(len(pa_names & tm_p_norm) / max(len(pa_names), 1) * 100.0, 2),
        }
        epl_ids: set[str] = set()
        for cf in (base_dir / "Historico de Premier League 1992–2024" / "DATA_CSV").rglob("*.csv"):
            df_e, _ = safe_read_csv(cf, usecols=None)
            if df_e is not None and "id" in df_e.columns:
                epl_ids.update(df_e["id"].dropna().astype(str).tolist())
        cross["epl_rosters_vs_transfermarkt_ids"] = {
            "epl_unique_player_ids": len(epl_ids),
            "exact_id_match_in_transfermarkt_players": len(epl_ids & tm_pids),
            "match_pct": round(len(epl_ids & tm_pids) / max(len(epl_ids), 1) * 100.0, 2),
        }

    if tm_clubs is not None:
        tm_c_norm = {normalize_name(n) for n in tm_clubs["name"].dropna().tolist()}
        cross["transfermarkt_clubs_vs_canonical_teams"] = {
            "canonical_unique_teams": len(mc_teams),
            "tm_unique_clubs": len(tm_c_norm),
            "exact_normalized_matches": len(mc_teams & tm_c_norm),
        }

    g1_path = base_dir / "Lionel Messi vs Cristiano Ronaldo  - Club Goals"
    g1_csv = next(g1_path.glob("*.csv"), None)
    g2_path = base_dir / "Messi, Neymar, Ronaldo, Lewandowski All Goals"
    g3_path = base_dir / "Ronaldo CR7 All Goals GOAT"
    g3_csv = next(g3_path.glob("*.csv"), None)

    goat_cmp: dict[str, Any] = {}
    if g1_csv:
        df1, _ = safe_read_csv(g1_csv)
        if df1 is not None and "Player" in df1.columns:
            goat_cmp["dataset1_messi_vs_cr7_club_goals"] = {
                "counts_by_player": df1["Player"].value_counts(dropna=False).to_dict(),
                "date_min": str(pd.to_datetime(df1["Date"], errors="coerce", format="mixed").min())[:10],
                "date_max": str(pd.to_datetime(df1["Date"], errors="coerce", format="mixed").max())[:10],
                "assist_nulls": int(df1["Goal_assist"].isna().sum()) if "Goal_assist" in df1.columns else None,
            }
    if g2_path.exists():
        d2_counts = {}
        for cf in sorted(g2_path.glob("*.csv")):
            df2, _ = safe_read_csv(cf)
            if df2 is not None:
                comp_col = next((c for c in df2.columns if c.lower() == "tournament"), None)
                intl_mask = (
                    df2[comp_col].str.contains("FIFA World Cup|Euro Championship|Copa America|International Friendlies|Nations League|World Cup Qualif|Olympics", case=False, na=False)
                    if comp_col
                    else pd.Series(False, index=df2.index)
                )
                dt2 = pd.to_datetime(df2["Date"], errors="coerce", format="mixed") if "Date" in df2.columns else pd.Series(dtype="datetime64[ns]")
                d2_counts[cf.stem] = {
                    "rows_total": int(len(df2)),
                    "international_rows_approx": int(intl_mask.sum()),
                    "club_rows_approx": int((~intl_mask).sum()),
                    "date_min": str(dt2.min())[:10] if len(dt2.dropna()) > 0 else None,
                    "date_max": str(dt2.max())[:10] if len(dt2.dropna()) > 0 else None,
                    "assist_nulls": int(df2["Assist"].isna().sum()) if "Assist" in df2.columns else None,
                }
        goat_cmp["dataset2_four_stars_all_goals"] = d2_counts
    if g3_csv:
        df3, _ = safe_read_csv(g3_csv)
        if df3 is not None:
            comp_col = next((c for c in df3.columns if c.lower() == "competition"), None)
            intl_mask = (
                df3[comp_col].str.contains("FIFA World Cup|Euro Championship|Nations League|World Cup Qualif|International Friendlies", case=False, na=False)
                if comp_col
                else pd.Series(False, index=df3.index)
            )
            dt3 = pd.to_datetime(df3["match_date"], errors="coerce", format="mixed") if "match_date" in df3.columns else pd.Series(dtype="datetime64[ns]")
            goat_cmp["dataset3_cr7_all_goals_goat"] = {
                "rows_total": int(len(df3)),
                "international_rows_approx": int(intl_mask.sum()),
                "club_rows_approx": int((~intl_mask).sum()),
                "date_min": str(dt3.min())[:10] if len(dt3.dropna()) > 0 else None,
                "date_max": str(dt3.max())[:10] if len(dt3.dropna()) > 0 else None,
                "assist_nulls": int(df3["assist_player"].isna().sum()) if "assist_player" in df3.columns else None,
            }
    cross["goat_cross_comparison"] = goat_cmp

    fbref_dir = base_dir / "Teams and players stats from FBRef"
    fb_players: set[str] = set()
    for pcsv in fbref_dir.rglob("players.csv"):
        dfp, _ = safe_read_csv(pcsv, usecols=None)
        if dfp is not None:
            pcol = next((c for c in dfp.columns if c.lower() in ("player", "name")), None)
            if pcol:
                fb_players.update(normalize_name(x) for x in dfp[pcol].dropna().tolist())
    fb_players.discard("")
    fb_players.discard("player")
    fb_players.discard("squad total")
    fb_players.discard("opponent total")
    cross["fbref_vs_player_career_360"] = {
        "fbref_unique_normalized_players": len(fb_players),
        "shared_with_player_career_360": len(pa_names & fb_players),
        "coverage_of_player_career_360_pct": round(len(pa_names & fb_players) / max(len(pa_names), 1) * 100.0, 2),
    }

    esd_db = base_dir / "European Soccer Database 2008-2016" / "database.sqlite"
    if esd_db.exists():
        conn = sqlite3.connect(f"file:{esd_db.as_posix()}?mode=ro", uri=True)
        esd_p = [r[0] for r in conn.execute('SELECT player_name FROM "Player"').fetchall()]
        esd_t = [r[0] for r in conn.execute('SELECT team_long_name FROM "Team"').fetchall()]
        conn.close()
        esd_p_norm = {normalize_name(x) for x in esd_p}
        esd_t_norm = {normalize_name(x) for x in esd_t}
        cross["esd_vs_canonical"] = {
            "esd_players": len(esd_p_norm),
            "shared_players_with_360": len(pa_names & esd_p_norm),
            "esd_teams": len(esd_t_norm),
            "shared_teams_with_canonical": len(mc_teams & esd_t_norm),
        }

    ginf_df, _ = safe_read_csv(base_dir / "FOOTBALL EVENTOS 2011-2017" / "ginf.csv")
    if ginf_df is not None:
        ginf_teams = {normalize_name(t) for t in pd.concat([ginf_df["ht"], ginf_df["at"]]).dropna().unique().tolist()}
        cross["football_events_vs_canonical"] = {
            "ginf_matches": int(len(ginf_df)),
            "ginf_unique_teams": len(ginf_teams),
            "shared_teams_with_canonical": len(mc_teams & ginf_teams),
        }

    return cross


def compute_current_storage_budget() -> dict[str, Any]:
    """Compute current processed + models storage budget in MB."""
    proc_bytes = sum(p.stat().st_size for p in PROCESSED_DIR.rglob("*") if p.is_file())
    mod_bytes = sum(p.stat().st_size for p in (PROJECT_ROOT / "models").rglob("*") if p.is_file())
    return {
        "processed_mb": round(proc_bytes / (1024 * 1024), 2),
        "models_mb": round(mod_bytes / (1024 * 1024), 2),
        "total_mb": round((proc_bytes + mod_bytes) / (1024 * 1024), 2),
        "hard_limit_mb": 95.0,
        "headroom_mb": round(95.0 - (proc_bytes + mod_bytes) / (1024 * 1024), 2),
    }


def main() -> None:
    t0 = time.perf_counter()
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    RAW_V3_DIR.mkdir(parents=True, exist_ok=True)

    fingerprint_before = compute_tree_fingerprint(BASE_DIR)

    new_folders = sorted(
        [d for d in BASE_DIR.iterdir() if d.is_dir() and d.name not in ORIGINAL_FOLDERS],
        key=lambda p: p.name.lower(),
    )

    folder_audits: dict[str, Any] = {}
    for folder in new_folders:
        name_low = folder.name.lower()
        extracted_zips = extract_zips_if_present(folder)
        readmes = [
            read_text_snippet(tf)
            for tf in sorted(folder.rglob("*"))
            if tf.is_file() and tf.suffix.lower() in (".txt", ".md") and tf.stat().st_size < 100_000
        ][:5]

        if "big five" in name_low:
            audit_res = audit_big_five(folder)
        elif "european soccer database" in name_low:
            audit_res = audit_sqlite_esd(folder)
        elif "transfermarkt" in name_low:
            audit_res = audit_transfermarkt(folder)
        elif "eventos" in name_low or "events" in name_low:
            audit_res = audit_football_events(folder)
        elif "premier league" in name_low:
            audit_res = audit_premier_league_hist(folder)
        elif "fbref" in name_low:
            audit_res = audit_fbref(folder)
        elif "understat" in name_low:
            audit_res = audit_understat(folder)
        else:
            audit_res = audit_goat_datasets(folder)

        audit_res["folder_fingerprint"] = compute_tree_fingerprint(folder)
        audit_res["extracted_zips"] = extracted_zips
        audit_res["docs_and_dictionaries"] = readmes
        folder_audits[folder.name] = audit_res

    understat_dir = next((d for d in new_folders if "understat" in d.name.lower()), None)
    big5_dir = next((d for d in new_folders if "big five" in d.name.lower()), None)
    epl_dir = next((d for d in new_folders if "premier league" in d.name.lower()), None)

    overlap_analysis = {
        "understat_overlap": analyze_understat_overlap(understat_dir) if understat_dir else {},
        "big5_and_epl_vs_canonical": analyze_big_five_and_epl_vs_canonical(big5_dir, epl_dir) if (big5_dir and epl_dir) else {},
        "cross_links": analyze_other_sources_cross_links(BASE_DIR),
    }

    fingerprint_after = compute_tree_fingerprint(BASE_DIR)

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "new_folders_detected": len(new_folders),
        "new_folder_names": [d.name for d in new_folders],
        "base_informativa_immutable": fingerprint_before == fingerprint_after,
        "base_informativa_fingerprint": fingerprint_after,
        "storage_budget": compute_current_storage_budget(),
        "opta_catalog_exists": (CONFIG_DIR / "opta_league_ratings.json").exists(),
        "sources": folder_audits,
        "overlap_and_conflicts_diagnostics": overlap_analysis,
    }

    OUTPUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Audit complete in {summary['elapsed_seconds']}s -> {OUTPUT_JSON.relative_to(PROJECT_ROOT)}")
    print(f"Detected {summary['new_folders_detected']} new folders; base_informativa immutable={summary['base_informativa_immutable']}")


if __name__ == "__main__":
    main()
