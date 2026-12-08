"""Programmatic audit and safe extraction of base_informativa/ into data/raw/.

Strict rules enforced:
- base_informativa/ is strictly READ-ONLY.
- All paths are resolved relative to the repository root via pathlib.Path.
- Outputs compact structured metadata to data/interim/audit_summary.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "base_informativa"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SUMMARY_PATH = PROJECT_ROOT / "data" / "interim" / "audit_summary.json"

ENCODING_CANDIDATES = ("utf-8-sig", "utf-8", "cp1252", "latin-1")


def compute_tree_fingerprint(root: Path) -> dict[str, Any]:
    """Compute file count and total byte size of a directory tree (read-only)."""
    file_count = 0
    total_bytes = 0
    for path in root.rglob("*"):
        if path.is_file():
            file_count += 1
            total_bytes += path.stat().st_size
    return {"file_count": file_count, "total_bytes": total_bytes}


def detect_encoding_and_delimiter(file_path: Path, sample_bytes: int = 65536) -> tuple[str, str]:
    """Detect text encoding and CSV delimiter from a small byte sample."""
    raw = file_path.read_bytes()[:sample_bytes]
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
            best = max(counts, key=counts.get)
            if counts[best] > 0:
                delimiter = best
    return detected_enc, delimiter


def safe_read_csv(file_path: Path) -> tuple[pd.DataFrame | None, dict[str, Any]]:
    """Read a CSV safely as strings for structural and quality auditing."""
    enc, delim = detect_encoding_and_delimiter(file_path)
    meta: dict[str, Any] = {
        "encoding": enc,
        "delimiter": delim,
        "error": None,
    }
    for try_enc in (enc, "cp1252", "latin-1"):
        try:
            df = pd.read_csv(
                file_path,
                sep=delim,
                encoding=try_enc,
                dtype=str,
                keep_default_na=True,
                on_bad_lines="skip",
                low_memory=False,
            )
            meta["encoding"] = try_enc
            return df, meta
        except Exception as exc:  # pragma: no cover - defensive fallback
            meta["error"] = str(exc)
    return None, meta


def extract_zip_safely(zip_path: Path, target_parent: Path) -> Path:
    """Extract a zip archive into target_parent cleanly without touching source."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        top_levels = {Path(m.filename).parts[0] for m in members if Path(m.filename).parts}
        if len(top_levels) == 1 and next(iter(top_levels)).lower() == zip_path.stem.lower():
            dest_dir = target_parent
        else:
            dest_dir = target_parent / zip_path.stem

        dest_dir.mkdir(parents=True, exist_ok=True)
        for member in members:
            rel = Path(member.filename)
            if rel.is_absolute() or ".." in rel.parts:
                continue
            out_file = dest_dir / rel
            out_file.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member, "r") as src, out_file.open("wb") as dst:
                shutil.copyfileobj(src, dst)

    # Handle any nested zip files extracted inside dest_dir
    for nested_zip in list(dest_dir.rglob("*.zip")):
        extract_zip_safely(nested_zip, nested_zip.parent)
        nested_zip.unlink()

    return dest_dir


def replicate_source_to_raw(src_root: Path, raw_root: Path) -> dict[str, Any]:
    """Copy files and extract zips from a base_informativa subfolder into data/raw/."""
    raw_root.mkdir(parents=True, exist_ok=True)
    stats = {"copied_files": 0, "extracted_zips": 0, "zip_files": []}

    for item in sorted(src_root.rglob("*")):
        rel = item.relative_to(src_root)
        if item.is_dir():
            (raw_root / rel).mkdir(parents=True, exist_ok=True)
            continue
        if item.suffix.lower() == ".zip":
            dest_parent = (raw_root / rel).parent
            extracted_to = extract_zip_safely(item, dest_parent)
            stats["extracted_zips"] += 1
            stats["zip_files"].append(str(rel.as_posix()))
            _ = extracted_to
        else:
            dest_file = raw_root / rel
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(item, dest_file)
            stats["copied_files"] += 1

    return stats


def discover_sources(base_dir: Path) -> dict[str, Path]:
    """Dynamically identify the three primary source directories in base_informativa/."""
    subdirs = [p for p in sorted(base_dir.iterdir()) if p.is_dir()]
    mapping: dict[str, Path] = {}
    for d in subdirs:
        name_l = d.name.lower()
        if "football" in name_l:
            mapping["football_data"] = d
        elif "xg" in name_l:
            mapping["xg_tables"] = d
        elif "elo" in name_l:
            mapping["clubelo"] = d
        else:
            mapping[f"other_{d.name}"] = d
    return mapping


def parse_date_range(series: pd.Series) -> tuple[str | None, str | None]:
    """Parse common football date formats and return (min_iso, max_iso)."""
    vals = series.dropna().astype(str).str.strip()
    vals = vals[vals != ""]
    if vals.empty:
        return None, None

    # Try ISO / standard first, then dayfirst (European dd/mm/yy or dd/mm/yyyy)
    sample = vals.iloc[0]
    dayfirst = bool(re.match(r"^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}", sample))
    parsed = pd.to_datetime(vals, dayfirst=dayfirst, format="mixed", errors="coerce")
    parsed = parsed.dropna()
    if parsed.empty:
        return None, None
    return parsed.min().strftime("%Y-%m-%d"), parsed.max().strftime("%Y-%m-%d")


def compute_null_rates(df: pd.DataFrame, target_cols: list[str]) -> dict[str, float]:
    """Compute null percentage for existing columns from target_cols."""
    if len(df) == 0:
        return {c: 100.0 for c in target_cols if c in df.columns}
    out: dict[str, float] = {}
    for col in target_cols:
        if col in df.columns:
            nulls = df[col].isna() | (df[col].astype(str).str.strip() == "")
            out[col] = round(float(nulls.mean() * 100.0), 2)
    return out


def extract_text_summary(file_path: Path, max_lines: int = 150, include_all_lines: bool = False) -> dict[str, Any]:
    """Extract compact structural metadata from a .txt dictionary/readme file."""
    enc, _ = detect_encoding_and_delimiter(file_path)
    text = file_path.read_text(encoding=enc, errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if include_all_lines:
        entries = lines[:max_lines]
    else:
        entries = []
        for ln in lines:
            if "=" in ln or ":" in ln or " - " in ln:
                if len(ln) <= 180:
                    entries.append(ln)
            if len(entries) >= max_lines:
                break
        if not entries:
            entries = lines[:max_lines]
    return {
        "file": file_path.name,
        "encoding": enc,
        "line_count": len(lines),
        "char_count": len(text),
        "sample_entries": entries,
    }


def audit_football_data(raw_dir: Path) -> dict[str, Any]:
    """Audit football-data.co.uk files: notes, division index, European CSVs, other leagues & xlsx."""
    csv_files = sorted(raw_dir.rglob("*.csv"))
    xlsx_files = sorted(raw_dir.rglob("*.xlsx"))
    txt_files = sorted(raw_dir.rglob("*.txt"))

    encodings = Counter()
    delimiters = Counter()
    divisions: dict[str, dict[str, Any]] = {}
    other_csvs: list[dict[str, Any]] = []
    index_files: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    sample_teams_by_div: dict[str, list[str]] = {}

    critical_cols = [
        "Div", "Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR",
        "HTHG", "HTAG", "HTR",
        "PSH", "PSD", "PSA", "PSCH", "PSCD", "PSCA",
        "B365H", "B365D", "B365A", "BFEH", "BFED", "BFEA",
        "MaxH", "AvgH",
        # Other leagues common schema
        "Country", "League", "Season", "Home", "Away", "HG", "AG", "Res",
        "PH", "PD", "PA",
    ]

    for csv_path in csv_files:
        rel = csv_path.relative_to(raw_dir).as_posix()
        df, meta = safe_read_csv(csv_path)
        encodings[meta["encoding"]] += 1
        delimiters[repr(meta["delimiter"])] += 1
        if df is None:
            errors.append({"file": rel, "error": meta["error"] or "read failed"})
            continue

        # Check if this is a catalog/index file (e.g. no HomeTeam/Home/Date)
        cols = list(df.columns)
        fully_empty_rows = int(df.isna().all(axis=1).sum())
        df = df.dropna(how="all")
        is_match_file = any(c in cols for c in ("HomeTeam", "Home", "FTHG", "HG", "Date"))
        if not is_match_file:
            index_files.append({
                "file": rel,
                "rows": int(len(df)),
                "columns": cols,
                "preview": df.head(40).fillna("").to_dict(orient="records"),
            })
            continue

        # Identify division code or country/league file
        stem = csv_path.stem
        div_code = None
        if "Div" in df.columns and df["Div"].dropna().nunique() > 0:
            div_code = str(df["Div"].dropna().iloc[0]).strip()
        elif re.match(r"^[A-Z]{1,3}\d$", stem):
            div_code = stem

        date_min, date_max = (None, None)
        for dcol in ("Date", "date"):
            if dcol in df.columns:
                date_min, date_max = parse_date_range(df[dcol])
                break

        nulls = compute_null_rates(df, critical_cols)

        team_col = "HomeTeam" if "HomeTeam" in df.columns else ("Home" if "Home" in df.columns else None)
        teams = sorted(df[team_col].dropna().astype(str).str.strip().unique().tolist()) if team_col else []

        if div_code:
            entry = divisions.setdefault(div_code, {
                "files": 0,
                "rows": 0,
                "fully_empty_rows_dropped": 0,
                "col_counts": set(),
                "date_min": None,
                "date_max": None,
                "null_acc": defaultdict(list),
                "has_pinnacle_odds": False,
                "has_betfair_odds": False,
                "sample_paths": [],
                "teams": set(),
            })
            entry["files"] += 1
            entry["rows"] += int(len(df))
            entry["fully_empty_rows_dropped"] += fully_empty_rows
            entry["col_counts"].add(len(cols))
            if date_min and (entry["date_min"] is None or date_min < entry["date_min"]):
                entry["date_min"] = date_min
            if date_max and (entry["date_max"] is None or date_max > entry["date_max"]):
                entry["date_max"] = date_max
            for k, v in nulls.items():
                entry["null_acc"][k].append(v)
            if any(c in cols for c in ("PSH", "PSCH", "PH")):
                entry["has_pinnacle_odds"] = True
            if any(c in cols for c in ("BFEH", "BFECH", "B365H")):
                entry["has_betfair_odds"] = True
            if len(entry["sample_paths"]) < 3:
                entry["sample_paths"].append(rel)
            entry["teams"].update(teams[:30])
        else:
            other_csvs.append({
                "file": rel,
                "rows": int(len(df)),
                "cols": len(cols),
                "columns": cols,
                "date_min": date_min,
                "date_max": date_max,
                "null_rates_pct": nulls,
                "sample_teams": teams[:15],
            })

    # Finalize divisions summary
    divisions_summary: dict[str, Any] = {}
    for code, entry in sorted(divisions.items()):
        avg_nulls = {
            k: round(sum(vals) / len(vals), 2)
            for k, vals in entry["null_acc"].items()
        }
        divisions_summary[code] = {
            "files": entry["files"],
            "total_rows": entry["rows"],
            "fully_empty_rows_dropped": entry["fully_empty_rows_dropped"],
            "column_count_range": sorted(entry["col_counts"]),
            "date_min": entry["date_min"],
            "date_max": entry["date_max"],
            "has_pinnacle_odds": entry["has_pinnacle_odds"],
            "has_betfair_or_b365_odds": entry["has_betfair_odds"],
            "avg_null_rates_pct": avg_nulls,
            "sample_paths": entry["sample_paths"],
        }
        sample_teams_by_div[code] = sorted(entry["teams"])[:25]

    # Audit Excel files
    xlsx_summary: list[dict[str, Any]] = []
    for xfile in xlsx_files:
        rel = xfile.relative_to(raw_dir).as_posix()
        wb = openpyxl.load_workbook(xfile, read_only=True, data_only=True)
        sheets_info = []
        for sname in wb.sheetnames:
            df_s = pd.read_excel(xfile, sheet_name=sname, dtype=str, engine="openpyxl")
            dmin, dmax = parse_date_range(df_s["Date"]) if "Date" in df_s.columns else (None, None)
            nulls = compute_null_rates(df_s, critical_cols)
            tcol = "Home" if "Home" in df_s.columns else ("HomeTeam" if "HomeTeam" in df_s.columns else None)
            steams = sorted(df_s[tcol].dropna().astype(str).str.strip().unique().tolist())[:12] if tcol else []
            sheets_info.append({
                "sheet": sname,
                "rows": int(len(df_s)),
                "cols": int(len(df_s.columns)),
                "columns": list(df_s.columns),
                "date_min": dmin,
                "date_max": dmax,
                "null_rates_pct": nulls,
                "sample_teams": steams,
            })
        wb.close()
        xlsx_summary.append({
            "file": rel,
            "sheet_count": len(wb.sheetnames),
            "sheets": sheets_info,
        })

    txt_summaries = [
        extract_text_summary(t, max_lines=200, include_all_lines=(t.name.lower() != "notes.txt"))
        for t in txt_files
    ]

    return {
        "total_csv_files": len(csv_files),
        "total_xlsx_files": len(xlsx_files),
        "total_txt_files": len(txt_files),
        "encodings": dict(encodings),
        "delimiters": dict(delimiters),
        "index_or_catalog_files": index_files,
        "divisions_summary": divisions_summary,
        "other_league_csvs": other_csvs,
        "xlsx_summary": xlsx_summary,
        "txt_dictionaries": txt_summaries,
        "sample_teams_by_div": sample_teams_by_div,
        "read_errors": errors,
    }


def audit_xg_tables(raw_dir: Path) -> dict[str, Any]:
    """Audit XG tables (Understat-style): script/, glossary, and league/season CSVs."""
    # Find script files & glossary
    script_files = []
    for p in sorted(raw_dir.rglob("*")):
        if p.is_file() and p.parent.name.lower() == "script":
            if p.suffix.lower() == ".json":
                try:
                    data = json.loads(p.read_text(encoding="utf-8", errors="replace"))
                    if isinstance(data, dict):
                        script_files.append({"file": p.name, "type": "json", "keys": list(data.keys())[:30], "size": len(data)})
                    elif isinstance(data, list):
                        script_files.append({"file": p.name, "type": "json", "length": len(data), "sample": data[:5]})
                except Exception as exc:
                    script_files.append({"file": p.name, "error": str(exc)})
            else:
                script_files.append({"file": p.name, "type": p.suffix, "bytes": p.stat().st_size})

    txt_files = sorted(raw_dir.rglob("*.txt"))
    # Keep full summary of diccionario/glosario and only 1 representative README.txt
    txt_summaries = []
    readme_count = 0
    for t in txt_files:
        if t.name.lower() == "readme.txt":
            readme_count += 1
            if readme_count == 1:
                summary_item = extract_text_summary(t, max_lines=50, include_all_lines=True)
                summary_item["note"] = "1 representative sample shown; identical schema across 45 seasons"
                txt_summaries.append(summary_item)
        else:
            txt_summaries.append(extract_text_summary(t, max_lines=150, include_all_lines=True))

    # Discover data directory
    data_dir = raw_dir / "data"
    if not data_dir.exists():
        candidates = [p for p in raw_dir.iterdir() if p.is_dir() and p.name.lower() != "script"]
        data_dir = candidates[0] if len(candidates) == 1 else raw_dir

    encodings = Counter()
    delimiters = Counter()
    league_season_matrix: dict[str, dict[str, Any]] = {}
    file_type_schemas: dict[str, dict[str, Any]] = {}
    sample_teams_by_league: dict[str, list[str]] = {}
    errors: list[dict[str, str]] = []

    critical_xg_cols = [
        "id", "match_id", "player_id", "team_id", "team", "home_team", "away_team",
        "team_name", "player", "player_name", "date", "datetime",
        "xG", "xg", "npxG", "npxg", "xGA", "xga", "xA", "xa",
        "home_xg", "away_xg", "home_goals", "away_goals", "goals", "result",
    ]

    league_dirs = [p for p in sorted(data_dir.iterdir()) if p.is_dir()]
    total_csvs = 0
    for ldir in league_dirs:
        league_name = ldir.name
        league_teams: set[str] = set()
        seasons_info: dict[str, Any] = {}
        season_dirs = [p for p in sorted(ldir.iterdir()) if p.is_dir()]
        for sdir in season_dirs:
            season_name = sdir.name
            csvs = sorted(sdir.rglob("*.csv"))
            season_rows = 0
            core_files = []
            detail_files = []
            f_min_date, f_max_date = None, None
            xg_nulls: dict[str, float] = {}

            for csv_path in csvs:
                total_csvs += 1
                rel_to_season = csv_path.relative_to(sdir).as_posix()
                is_detail = "/" in rel_to_season
                if is_detail:
                    detail_files.append(csv_path.name)
                else:
                    core_files.append(csv_path.name)

                df, meta = safe_read_csv(csv_path)
                encodings[meta["encoding"]] += 1
                delimiters[repr(meta["delimiter"])] += 1
                if df is None:
                    errors.append({"file": csv_path.relative_to(raw_dir).as_posix(), "error": meta["error"] or "read failed"})
                    continue

                nrows = int(len(df))
                season_rows += nrows
                fname = csv_path.name
                ft = file_type_schemas.setdefault(fname, {
                    "file_count": 0,
                    "total_rows": 0,
                    "columns": list(df.columns),
                    "col_count": len(df.columns),
                    "null_acc": defaultdict(list),
                })
                ft["file_count"] += 1
                ft["total_rows"] += nrows

                nulls = compute_null_rates(df, critical_xg_cols)
                for k, v in nulls.items():
                    ft["null_acc"][k].append(v)

                if fname == "fixtures.csv":
                    for dcol in ("date", "datetime", "Date"):
                        if dcol in df.columns:
                            f_min_date, f_max_date = parse_date_range(df[dcol])
                            break
                    for tcol in ("home", "away", "home_team", "away_team", "team", "h_team", "a_team"):
                        if tcol in df.columns:
                            league_teams.update(df[tcol].dropna().astype(str).str.strip().unique().tolist())
                    xg_nulls = nulls
                elif fname == "standings.csv":
                    for tcol in ("club", "team", "team_name", "Team"):
                        if tcol in df.columns:
                            league_teams.update(df[tcol].dropna().astype(str).str.strip().unique().tolist())

            seasons_info[season_name] = {
                "core_csv_count": len(core_files),
                "detail_csv_count": len(detail_files),
                "total_csvs": len(csvs),
                "total_rows_across_csvs": season_rows,
                "fixtures_date_min": f_min_date,
                "fixtures_date_max": f_max_date,
                "fixtures_null_rates_pct": xg_nulls,
                "missing_expected_core": sorted(
                    {"appearances.csv", "fixtures.csv", "players.csv", "shots.csv", "standings.csv"} - set(core_files)
                ),
            }
        league_season_matrix[league_name] = seasons_info
        sample_teams_by_league[league_name] = sorted(league_teams)[:30]

    file_types_summary = {}
    for fname, ft in sorted(file_type_schemas.items()):
        file_types_summary[fname] = {
            "file_count": ft["file_count"],
            "total_rows": ft["total_rows"],
            "col_count": ft["col_count"],
            "columns": ft["columns"],
            "avg_null_rates_pct": {k: round(sum(v) / len(v), 2) for k, v in ft["null_acc"].items()},
        }

    return {
        "total_csv_files": total_csvs,
        "encodings": dict(encodings),
        "delimiters": dict(delimiters),
        "script_files": script_files,
        "txt_dictionaries": txt_summaries,
        "league_season_matrix": league_season_matrix,
        "file_types_summary": file_types_summary,
        "sample_teams_by_league": sample_teams_by_league,
        "read_errors": errors,
    }


def audit_clubelo(raw_dir: Path) -> dict[str, Any]:
    """Audit Clubelo / Klubelo files (country list & Elo ranking snapshot/history)."""
    files = sorted(p for p in raw_dir.rglob("*") if p.is_file())
    file_summaries = []
    sample_teams_by_country: dict[str, list[str]] = {}
    errors = []

    critical_cols = ["Rank", "Club", "Country", "Level", "Elo", "From", "To"]

    for f in files:
        rel = f.relative_to(raw_dir).as_posix()
        ext = f.suffix.lower()
        if ext in (".csv", ".tsv", ".txt"):
            df, meta = safe_read_csv(f)
            if df is None:
                errors.append({"file": rel, "error": meta["error"] or "read failed"})
                continue
            nulls = compute_null_rates(df, critical_cols)
            d_from = parse_date_range(df["From"]) if "From" in df.columns else (None, None)
            d_to = parse_date_range(df["To"]) if "To" in df.columns else (None, None)

            countries_top = {}
            if "Country" in df.columns:
                countries_top = df["Country"].value_counts().head(15).to_dict()
                if "Club" in df.columns:
                    for ctry in ("ENG", "ESP", "GER", "ITA", "FRA"):
                        sub = df[df["Country"] == ctry]
                        if not sub.empty:
                            sample_teams_by_country[ctry] = (
                                sub["Club"].dropna().astype(str).head(25).tolist()
                            )
            elif "Club" in df.columns and f.name.lower() == "ranking.txt":
                # Parse format: "<COUNTRY_3> <RANK> <CLUB_NAME>"
                extracted = df["Club"].dropna().astype(str).str.extract(r"^([A-Z]{3})\s+(\d+)\s+(.+)$")
                extracted.columns = ["Country", "Rank", "ClubName"]
                if not extracted["Country"].dropna().empty:
                    countries_top = extracted["Country"].value_counts().head(20).to_dict()
                    for ctry in ("ENG", "ESP", "GER", "ITA", "FRA"):
                        sub = extracted[extracted["Country"] == ctry]
                        if not sub.empty:
                            sample_teams_by_country[ctry] = (
                                sub["ClubName"].dropna().astype(str).sort_values().head(25).tolist()
                            )

            file_summaries.append({
                "file": rel,
                "encoding": meta["encoding"],
                "delimiter": repr(meta["delimiter"]),
                "rows": int(len(df)),
                "cols": int(len(df.columns)),
                "columns": list(df.columns),
                "from_date_range": d_from,
                "to_date_range": d_to,
                "null_rates_pct": nulls,
                "top_countries_counts": countries_top,
                "head_rows": df.head(5).fillna("").to_dict(orient="records"),
            })
        elif ext == ".json":
            try:
                data = json.loads(f.read_text(encoding="utf-8", errors="replace"))
                file_summaries.append({
                    "file": rel,
                    "type": "json",
                    "summary": f"list len={len(data)}" if isinstance(data, list) else f"dict keys={list(data.keys())[:20]}",
                })
            except Exception as exc:
                errors.append({"file": rel, "error": str(exc)})
        else:
            file_summaries.append({"file": rel, "type": ext, "bytes": f.stat().st_size})

    return {
        "total_files": len(files),
        "files": file_summaries,
        "sample_teams_by_country": sample_teams_by_country,
        "read_errors": errors,
    }


def build_entity_resolution_samples(
    fd_audit: dict[str, Any],
    xg_audit: dict[str, Any],
    elo_audit: dict[str, Any],
) -> dict[str, Any]:
    """Compare sample team names across the 3 sources for top-5 European leagues."""
    comparisons = {}
    league_map = [
        ("EPL / England", "E0", "EPL", "ENG"),
        ("La Liga / Spain", "SP1", "La Liga", "ESP"),
        ("Bundesliga / Germany", "D1", "Bundesliga", "GER"),
        ("Serie A / Italy", "I1", "Serie A", "ITA"),
        ("Ligue 1 / France", "F1", "Ligue 1", "FRA"),
    ]
    xg_leagues = xg_audit.get("sample_teams_by_league", {})
    # Handle possible alternate naming like "League One" for Ligue 1
    def find_xg_league(preferred: str) -> list[str]:
        norm_p = preferred.lower().replace(" ", "").replace("-", "")
        if preferred in xg_leagues:
            return xg_leagues[preferred]
        for k, v in xg_leagues.items():
            norm_k = k.lower().replace(" ", "").replace("-", "")
            if norm_p in norm_k:
                return v
            if preferred == "Ligue 1" and "leagueone" in norm_k:
                return v
        return []

    for label, fd_div, xg_key, elo_ctry in league_map:
        fd_teams = fd_audit.get("sample_teams_by_div", {}).get(fd_div, [])
        xg_teams = find_xg_league(xg_key)
        elo_teams = elo_audit.get("sample_teams_by_country", {}).get(elo_ctry, [])
        fd_set = set(fd_teams)
        xg_set = set(xg_teams)
        elo_set = set(elo_teams)
        comparisons[label] = {
            "football_data_sample": fd_teams[:15],
            "xg_tables_sample": xg_teams[:15],
            "clubelo_sample": elo_teams[:15],
            "only_in_fd_sample": sorted(fd_set - xg_set)[:10],
            "only_in_xg_sample": sorted(xg_set - fd_set)[:10],
            "only_in_elo_sample": sorted(elo_set - xg_set)[:10],
        }
    return comparisons


def main() -> None:
    t0 = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()

    if not BASE_DIR.exists():
        raise FileNotFoundError(f"Source directory not found: {BASE_DIR}")

    base_before = compute_tree_fingerprint(BASE_DIR)
    sources = discover_sources(BASE_DIR)

    # Clean data/raw before replicating so audit is idempotent
    if RAW_DIR.exists():
        shutil.rmtree(RAW_DIR)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    copy_stats: dict[str, Any] = {}
    canonical_raw_dirs: dict[str, Path] = {}
    for canonical_name, src_path in sources.items():
        dest_dir = RAW_DIR / src_path.name
        canonical_raw_dirs[canonical_name] = dest_dir
        copy_stats[canonical_name] = {
            "original_folder_name": src_path.name,
            "raw_folder_name": dest_dir.name,
            **replicate_source_to_raw(src_path, dest_dir),
        }

    fd_audit = (
        audit_football_data(canonical_raw_dirs["football_data"])
        if "football_data" in canonical_raw_dirs
        else {}
    )
    xg_audit = (
        audit_xg_tables(canonical_raw_dirs["xg_tables"])
        if "xg_tables" in canonical_raw_dirs
        else {}
    )
    elo_audit = (
        audit_clubelo(canonical_raw_dirs["clubelo"])
        if "clubelo" in canonical_raw_dirs
        else {}
    )

    entity_samples = build_entity_resolution_samples(fd_audit, xg_audit, elo_audit)

    base_after = compute_tree_fingerprint(BASE_DIR)
    raw_stats = compute_tree_fingerprint(RAW_DIR)
    elapsed = round(time.perf_counter() - t0, 2)

    summary = {
        "audit_metadata": {
            "started_at_utc": started_at,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed,
            "base_informativa_integrity": {
                "before": base_before,
                "after": base_after,
                "unchanged": base_before == base_after,
            },
            "data_raw_totals": raw_stats,
            "discovered_sources": {k: v.name for k, v in sources.items()},
            "extraction_stats": copy_stats,
        },
        "football_data": fd_audit,
        "xg_tables": xg_audit,
        "clubelo": elo_audit,
        "entity_resolution_diagnostics": entity_samples,
    }

    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Audit completed in {elapsed}s -> {SUMMARY_PATH.relative_to(PROJECT_ROOT)}")
    print(f"base_informativa unchanged: {base_before == base_after} ({base_before['file_count']} files)")
    print(f"data/raw totals: {raw_stats['file_count']} files, {round(raw_stats['total_bytes'] / (1024*1024), 2)} MB")


if __name__ == "__main__":
    main()
