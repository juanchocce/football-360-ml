"""Multi-source Entity Resolution & Master Team Catalog (`dim_teams.parquet`).

Homologates club names across:
1. Football-Data (22 European divisions + 16 sheets in new_leagues_data.xlsx)
2. xgtables (Top-5 European leagues, 2017/18-2025/26)
3. Clubelo (ranking.txt snapshot)

Outputs:
- data/interim/dim_teams.parquet
- data/interim/team_aliases.json
- data/interim/entity_resolution_report.json
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import openpyxl
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"

FD_DIV_TO_COUNTRY: dict[str, str] = {
    "E0": "ENG", "E1": "ENG", "E2": "ENG", "E3": "ENG", "EC": "ENG",
    "SC0": "SCO", "SC1": "SCO", "SC2": "SCO", "SC3": "SCO",
    "D1": "GER", "D2": "GER",
    "I1": "ITA", "I2": "ITA",
    "SP1": "ESP", "SP2": "ESP",
    "F1": "FRA", "F2": "FRA",
    "N1": "NED",
    "B1": "BEL",
    "P1": "POR",
    "T1": "TUR",
    "G1": "GRE",
}

XLSX_SHEET_TO_CLUBELO_COUNTRY: dict[str, str] = {
    "ARG": "ARG",
    "AUT": "AUT",
    "BRA": "BRA",
    "CHN": "CHN",
    "DNK": "DEN",
    "FIN": "FIN",
    "IRL": "IRL",
    "JPN": "JPN",
    "MEX": "MEX",
    "NOR": "NOR",
    "POL": "POL",
    "ROU": "ROU",
    "RUS": "RUS",
    "SWE": "SWE",
    "SWZ": "SUI",
    "USA": "USA",
}

XG_LEAGUE_TO_FD_DIV: dict[str, tuple[str, str]] = {
    "epl": ("E0", "ENG"),
    "bundesliga": ("D1", "GER"),
    "la-liga": ("SP1", "ESP"),
    "serie-a": ("I1", "ITA"),
    "ligue-1": ("F1", "FRA"),
}

# Explicit high-confidence aliases: (country_code, raw_name_normalized) -> canonical_key
EXPLICIT_ALIASES: dict[tuple[str, str], str] = {
    # ENG
    ("ENG", "man united"): "manchester united",
    ("ENG", "man utd"): "manchester united",
    ("ENG", "manchester utd"): "manchester united",
    ("ENG", "man city"): "manchester city",
    ("ENG", "nottm forest"): "nottingham forest",
    ("ENG", "nott m forest"): "nottingham forest",
    ("ENG", "forest"): "nottingham forest",
    ("ENG", "wolves"): "wolverhampton wanderers",
    ("ENG", "wolverhampton"): "wolverhampton wanderers",
    ("ENG", "newcastle"): "newcastle united",
    ("ENG", "west brom"): "west bromwich albion",
    ("ENG", "sheffield utd"): "sheffield united",
    ("ENG", "sheffield weds"): "sheffield wednesday",
    ("ENG", "qpr"): "queens park rangers",
    ("ENG", "spurs"): "tottenham",
    ("ENG", "tottenham hotspur"): "tottenham",
    ("ENG", "brighton and hove albion"): "brighton",
    ("ENG", "west ham united"): "west ham",
    ("ENG", "leeds united"): "leeds",
    ("ENG", "leicester city"): "leicester",
    ("ENG", "norwich city"): "norwich",
    ("ENG", "ipswich town"): "ipswich",
    ("ENG", "luton town"): "luton",
    ("ENG", "burnley fc"): "burnley",
    ("ENG", "cardiff city"): "cardiff",
    ("ENG", "stoke city"): "stoke",
    ("ENG", "swansea city"): "swansea",
    ("ENG", "hull city"): "hull",
    ("ENG", "huddersfield town"): "huddersfield",
    ("ENG", "middlesbrough"): "middlesbrough",
    # ESP
    ("ESP", "ath madrid"): "atletico madrid",
    ("ESP", "atletico"): "atletico madrid",
    ("ESP", "ath bilbao"): "athletic club",
    ("ESP", "betis"): "real betis",
    ("ESP", "espanol"): "espanyol",
    ("ESP", "celta"): "celta vigo",
    ("ESP", "sociedad"): "real sociedad",
    ("ESP", "vallecano"): "rayo vallecano",
    ("ESP", "la coruna"): "deportivo la coruna",
    ("ESP", "depor"): "deportivo la coruna",
    ("ESP", "valladolid"): "real valladolid",
    ("ESP", "oviedo"): "real oviedo",
    ("ESP", "huesca"): "sd huesca",
    ("ESP", "sp gijon"): "sporting gijon",
    ("ESP", "zaragoza"): "real zaragoza",
    ("ESP", "real murcia"): "murcia",
    ("ESP", "racing santander"): "santander",
    ("ESP", "gimnastic"): "gimnastic tarragona",
    ("ESP", "hercules"): "hercules",
    # GER
    ("GER", "ein frankfurt"): "eintracht frankfurt",
    ("GER", "frankfurt"): "eintracht frankfurt",
    ("GER", "fc koln"): "fc cologne",
    ("GER", "koln"): "fc cologne",
    ("GER", "m gladbach"): "borussia m gladbach",
    ("GER", "mgladbach"): "borussia m gladbach",
    ("GER", "gladbach"): "borussia m gladbach",
    ("GER", "borussia monchengladbach"): "borussia m gladbach",
    ("GER", "dortmund"): "borussia dortmund",
    ("GER", "leverkusen"): "bayer leverkusen",
    ("GER", "bayern munich"): "bayern munich",
    ("GER", "bayern munchen"): "bayern munich",
    ("GER", "rb leipzig"): "rasenballsport leipzig",
    ("GER", "leipzig"): "rasenballsport leipzig",
    ("GER", "mainz"): "mainz 05",
    ("GER", "hertha"): "hertha berlin",
    ("GER", "bielefeld"): "arminia bielefeld",
    ("GER", "stuttgart"): "vfb stuttgart",
    ("GER", "hamburg"): "hamburger sv",
    ("GER", "hannover"): "hannover 96",
    ("GER", "nurnberg"): "nuernberg",
    ("GER", "greuther furth"): "greuther fuerth",
    ("GER", "furth"): "greuther fuerth",
    ("GER", "fortuna dusseldorf"): "fortuna duesseldorf",
    ("GER", "dusseldorf"): "fortuna duesseldorf",
    ("GER", "heidenheim"): "fc heidenheim",
    ("GER", "holstein"): "holstein kiel",
    ("GER", "schalke"): "schalke 04",
    ("GER", "st pauli"): "st pauli",
    # ITA
    ("ITA", "inter"): "internazionale",
    ("ITA", "milan"): "ac milan",
    ("ITA", "parma"): "parma calcio 1913",
    ("ITA", "spal"): "spal 2013",
    ("ITA", "verona"): "hellas verona",
    ("ITA", "chievo"): "chievo verona",
    # FRA
    ("FRA", "paris sg"): "paris saint germain",
    ("FRA", "psg"): "paris saint germain",
    ("FRA", "st etienne"): "saint etienne",
    ("FRA", "clermont"): "clermont foot",
    ("FRA", "evian thonon gaillard"): "evian",
    ("FRA", "olympique lyonnais"): "lyon",
    ("FRA", "olympique marseille"): "marseille",
}

STRIP_TOKENS = {
    "fc", "cf", "ac", "as", "sc", "sv", "ssc", "ssd", "us", "ud", "sd", "cd",
    "ca", "rc", "aj", "ogc", "osc", "calcio", "calc", "rasenballsport", "rb",
    "vfb", "vfl", "fsv", "tsg", "spvgg", "bsc", "bv", "fk", "sk", "if", "ik",
    "bk", "1", "1913", "2013", "04", "05", "96", "98", "1899", "foot", "club",
}


def normalize_text(name: str) -> str:
    """NFKD ascii fold, lowercase, strip punctuation, normalize umlaut digrams."""
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode("ascii")
    text = text.lower().strip()
    text = text.replace("&", " and ").replace("'", " ").replace("’", " ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def clean_core_tokens(norm: str) -> str:
    """Strip common club prefixes/suffixes and normalize German umlaut spellings."""
    # Harmonize ue/ae/oe -> u/a/o for matching Duesseldorf/Dusseldorf, Fuerth/Furth, Nuernberg/Nurnberg
    s = norm.replace("ue", "u").replace("ae", "a").replace("oe", "o")
    tokens = [t for t in s.split() if t not in STRIP_TOKENS]
    return " ".join(tokens) if tokens else s


def canonical_key_for(country: str, raw_name: str) -> str:
    """Resolve raw team name within a country to an initial canonical key."""
    norm = normalize_text(raw_name)
    if (country, norm) in EXPLICIT_ALIASES:
        return EXPLICIT_ALIASES[(country, norm)]
    return norm


def read_csv_auto(path: Path) -> pd.DataFrame:
    """Read CSV trying utf-8-sig then cp1252 then latin-1."""
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc, dtype=str, keep_default_na=True, on_bad_lines="skip", low_memory=False)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding="latin-1", dtype=str, keep_default_na=True, on_bad_lines="skip", low_memory=False)


def season_start_from_folder(folder_name: str) -> int | None:
    m = re.match(r"^(\d{4})", folder_name)
    return int(m.group(1)) if m else None


def collect_football_data_teams() -> tuple[dict[tuple[str, str], set[str]], pd.DataFrame]:
    """Collect all team names from Football-Data EU CSVs and new_leagues_data.xlsx."""
    fd_dir = RAW_DIR / "Football-Data"
    teams_by_country: dict[tuple[str, str], set[str]] = defaultdict(set)
    top5_records: list[dict[str, Any]] = []

    eu_dir = fd_dir / "ligas europeas"
    for csv_path in sorted(eu_dir.rglob("*.csv")):
        df = read_csv_auto(csv_path).dropna(how="all")
        if "HomeTeam" not in df.columns and "HT" in df.columns:
            df = df.rename(columns={"HT": "HomeTeam", "AT": "AwayTeam"})
        if df.empty or "HomeTeam" not in df.columns or "AwayTeam" not in df.columns:
            continue
        div = str(df["Div"].dropna().iloc[0]).strip() if "Div" in df.columns and not df["Div"].dropna().empty else csv_path.stem
        country = FD_DIV_TO_COUNTRY.get(div, div)
        season_year = season_start_from_folder(csv_path.parent.name)

        homes = df["HomeTeam"].dropna().astype(str).str.strip()
        aways = df["AwayTeam"].dropna().astype(str).str.strip()
        for t in set(homes).union(set(aways)):
            teams_by_country[(country, div)].add(t)

        if div in {"E0", "D1", "SP1", "I1", "F1"} and season_year is not None and 2017 <= season_year <= 2025:
            dates = pd.to_datetime(df["Date"], dayfirst=True, format="mixed", errors="coerce")
            sub = pd.DataFrame({
                "div": div,
                "country": country,
                "season_start_year": season_year,
                "match_date": dates,
                "home_fd": df["HomeTeam"].astype(str).str.strip(),
                "away_fd": df["AwayTeam"].astype(str).str.strip(),
                "fthg": pd.to_numeric(df.get("FTHG"), errors="coerce"),
                "ftag": pd.to_numeric(df.get("FTAG"), errors="coerce"),
            }).dropna(subset=["match_date", "home_fd", "away_fd"])
            top5_records.append(sub)

    xlsx_path = fd_dir / "otra ligas" / "new_leagues_data.xlsx"
    if xlsx_path.exists():
        wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
        sheets = wb.sheetnames
        wb.close()
        for sheet in sheets:
            df_s = pd.read_excel(xlsx_path, sheet_name=sheet, dtype=str, engine="openpyxl").dropna(how="all")
            if "Home" in df_s.columns and "Away" in df_s.columns:
                homes = set(df_s["Home"].dropna().astype(str).str.strip())
                aways = set(df_s["Away"].dropna().astype(str).str.strip())
                teams_by_country[(sheet, sheet)].update(homes | aways)

    top5_df = pd.concat(top5_records, ignore_index=True) if top5_records else pd.DataFrame()
    return teams_by_country, top5_df


def collect_xg_tables_teams() -> tuple[dict[tuple[str, str], set[str]], pd.DataFrame]:
    """Collect team names and Top-5 fixtures from xgtables/data/."""
    xg_data_dir = RAW_DIR / "xgtables" / "data"
    teams_by_league: dict[tuple[str, str], set[str]] = defaultdict(set)
    fixtures_records: list[pd.DataFrame] = []

    for ldir in sorted(p for p in xg_data_dir.iterdir() if p.is_dir()):
        league = ldir.name
        if league not in XG_LEAGUE_TO_FD_DIV:
            continue
        fd_div, country = XG_LEAGUE_TO_FD_DIV[league]
        for sdir in sorted(p for p in ldir.iterdir() if p.is_dir()):
            season_year = season_start_from_folder(sdir.name)
            fpath = sdir / "fixtures.csv"
            if not fpath.exists() or season_year is None:
                continue
            df = read_csv_auto(fpath).dropna(how="all")
            homes = df["home"].dropna().astype(str).str.strip()
            aways = df["away"].dropna().astype(str).str.strip()
            teams_by_league[(country, fd_div)].update(set(homes) | set(aways))

            # Parse score "2-1" or "2 - 1"
            score_parts = df["score"].fillna("").astype(str).str.extract(r"^\s*(\d+)\s*[-:]\s*(\d+)\s*$")
            sub = pd.DataFrame({
                "div": fd_div,
                "country": country,
                "xg_league": league,
                "season_start_year": season_year,
                "match_date": pd.to_datetime(df["date"], format="mixed", errors="coerce"),
                "home_xg_name": df["home"].astype(str).str.strip(),
                "away_xg_name": df["away"].astype(str).str.strip(),
                "hg": pd.to_numeric(score_parts[0], errors="coerce"),
                "ag": pd.to_numeric(score_parts[1], errors="coerce"),
            }).dropna(subset=["match_date", "home_xg_name", "away_xg_name"])
            fixtures_records.append(sub)

    xg_df = pd.concat(fixtures_records, ignore_index=True) if fixtures_records else pd.DataFrame()
    return teams_by_league, xg_df


def collect_clubelo_teams() -> dict[str, list[dict[str, Any]]]:
    """Parse clubelo/ranking.txt (<COUNTRY_3> [<RANK>] <CLUB_NAME>) across all 1,757 rows."""
    rpath = RAW_DIR / "clubelo" / "ranking.txt"
    df = pd.read_csv(rpath, sep="\t", encoding="utf-8-sig", dtype=str)

    by_country: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in df.itertuples(index=False):
        raw_club = str(row[0]).strip()
        elo_val = pd.to_numeric(row[1], errors="coerce")
        golo_val = pd.to_numeric(row[3], errors="coerce")

        m = re.match(r"^([A-Z]{3})\s+(?:(\d+)\s+)?(.+)$", raw_club)
        if m:
            ctry, rank_str, club_name = m.group(1), m.group(2), m.group(3).strip()
        else:
            m2 = re.match(r"^(?:(\d+)\s+)?(.+)$", raw_club)
            ctry = "UNK"
            rank_str = m2.group(1) if m2 else None
            club_name = m2.group(2).strip() if m2 else raw_club

        by_country[ctry].append({
            "raw_name": club_name,
            "elo": float(elo_val) if pd.notna(elo_val) else None,
            "golo": float(golo_val) if pd.notna(golo_val) else None,
            "rank": int(rank_str) if rank_str else None,
        })
    return by_country


def discover_xg_aliases_by_match_date(fd_top5: pd.DataFrame, xg_top5: pd.DataFrame) -> dict[tuple[str, str], str]:
    """Assist team resolution in Top-5 leagues using exact date (+-2d) & score pairing."""
    discovered_votes: dict[tuple[str, str], Counter] = defaultdict(Counter)

    # Index xgtables fixtures by (div, season)
    xg_groups = {k: g for k, g in xg_top5.groupby(["div", "season_start_year"])}

    for (div, season), fd_g in fd_top5.groupby(["div", "season_start_year"]):
        xg_g = xg_groups.get((div, season))
        if xg_g is None or xg_g.empty:
            continue
        country = fd_g["country"].iloc[0]

        # Pre-resolve keys
        fd_h_keys = fd_g["home_fd"].map(lambda x: canonical_key_for(country, x))
        fd_a_keys = fd_g["away_fd"].map(lambda x: canonical_key_for(country, x))
        xg_h_keys = xg_g["home_xg_name"].map(lambda x: canonical_key_for(country, x))
        xg_a_keys = xg_g["away_xg_name"].map(lambda x: canonical_key_for(country, x))

        # Check already matched teams vs unmatched
        xg_key_set = set(xg_h_keys) | set(xg_a_keys)
        fd_key_set = set(fd_h_keys) | set(fd_a_keys)
        if fd_key_set.issubset(xg_key_set):
            continue

        # Attempt date+score pairing for unmatched teams
        for row_fd in fd_g.itertuples(index=False):
            kh = canonical_key_for(country, row_fd.home_fd)
            ka = canonical_key_for(country, row_fd.away_fd)
            if kh in xg_key_set and ka in xg_key_set:
                continue
            dt = row_fd.match_date
            cands = xg_g[
                (xg_g["match_date"] >= dt - pd.Timedelta(days=2))
                & (xg_g["match_date"] <= dt + pd.Timedelta(days=2))
            ]
            if pd.notna(row_fd.fthg) and pd.notna(row_fd.ftag):
                cands_score = cands[(cands["hg"] == row_fd.fthg) & (cands["ag"] == row_fd.ftag)]
                if len(cands_score) == 1:
                    cands = cands_score
            if len(cands) == 1:
                xr = cands.iloc[0]
                if kh not in xg_key_set:
                    discovered_votes[(country, normalize_text(row_fd.home_fd))][canonical_key_for(country, xr["home_xg_name"])] += 1
                if ka not in xg_key_set:
                    discovered_votes[(country, normalize_text(row_fd.away_fd))][canonical_key_for(country, xr["away_xg_name"])] += 1

    learned: dict[tuple[str, str], str] = {}
    for key, counter in discovered_votes.items():
        best_target, count = counter.most_common(1)[0]
        if count >= 2:
            learned[key] = best_target
    return learned


def main() -> None:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    fd_teams, fd_top5 = collect_football_data_teams()
    xg_teams, xg_top5 = collect_xg_tables_teams()
    clubelo_by_country = collect_clubelo_teams()

    # Step 1: Learn any missing Top-5 aliases via match-date+score triangulation
    learned_aliases = discover_xg_aliases_by_match_date(fd_top5, xg_top5)
    combined_aliases = {**EXPLICIT_ALIASES, **learned_aliases}

    def resolve_key(country: str, raw_name: str) -> str:
        norm = normalize_text(raw_name)
        if (country, norm) in combined_aliases:
            return combined_aliases[(country, norm)]
        return norm

    # Step 2: Build canonical team registry grouped by (country, canonical_key)
    # Use core-token index per country to unify minor spelling diffs (e.g. umlauts or FC suffix)
    registry: dict[tuple[str, str], dict[str, Any]] = {}
    core_index: dict[tuple[str, str], str] = {}

    def register_alias(country: str, div_or_league: str, source: str, raw_name: str) -> str:
        key = resolve_key(country, raw_name)
        core = clean_core_tokens(key)
        # Prefer explicit key; only collapse via core if same core already registered in same country
        if (country, key) not in registry and (country, core) in core_index:
            key = core_index[(country, core)]
        else:
            core_index.setdefault((country, core), key)

        entry = registry.setdefault((country, key), {
            "country_code": country,
            "canonical_key": key,
            "canonical_name": raw_name,
            "leagues": set(),
            "fd_names": set(),
            "xg_names": set(),
            "clubelo_names": set(),
            "clubelo_elo_snapshot": None,
            "clubelo_golo_snapshot": None,
        })
        entry["leagues"].add(div_or_league)
        if source == "football_data":
            entry["fd_names"].add(raw_name)
        elif source == "xg_tables":
            entry["xg_names"].add(raw_name)
            # Prefer full xgtables display name when available
            entry["canonical_name"] = raw_name
        elif source == "clubelo":
            entry["clubelo_names"].add(raw_name)
        return key

    # Register xgtables first (clean full names)
    for (country, div), names in sorted(xg_teams.items()):
        for nm in sorted(names):
            register_alias(country, div, "xg_tables", nm)

    # Register Football-Data
    for (country, div), names in sorted(fd_teams.items()):
        for nm in sorted(names):
            register_alias(country, div, "football_data", nm)

    # Match Clubelo entries against existing registry in same country (or register new)
    clubelo_matched = 0
    clubelo_total = 0
    for elo_ctry, items in sorted(clubelo_by_country.items()):
        # Map Clubelo country code back to canonical country key if needed (e.g. DEN->DNK, ROM->ROU, SUI->SWZ)
        rev_map = {v: k for k, v in XLSX_SHEET_TO_CLUBELO_COUNTRY.items()}
        canon_ctry = rev_map.get(elo_ctry, elo_ctry)
        existing_keys = [k for (c, k) in registry if c == canon_ctry]
        existing_cores = {clean_core_tokens(k): k for k in existing_keys}

        for item in items:
            clubelo_total += 1
            raw_nm = item["raw_name"]
            key = resolve_key(canon_ctry, raw_nm)
            core = clean_core_tokens(key)
            matched_key = None
            if (canon_ctry, key) in registry:
                matched_key = key
            elif core in existing_cores:
                matched_key = existing_cores[core]
            elif existing_keys:
                # High-threshold SequenceMatcher fallback within same country
                best_k, best_score = None, 0.0
                for ek in existing_keys:
                    score = SequenceMatcher(None, core, clean_core_tokens(ek)).ratio()
                    if score > best_score:
                        best_score = score
                        best_k = ek
                if best_score >= 0.88 and best_k is not None:
                    matched_key = best_k

            if matched_key is not None:
                clubelo_matched += 1
                entry = registry[(canon_ctry, matched_key)]
                entry["clubelo_names"].add(raw_nm)
                entry["clubelo_elo_snapshot"] = item["elo"]
                entry["clubelo_golo_snapshot"] = item["golo"]
            else:
                k_new = register_alias(canon_ctry, elo_ctry, "clubelo", raw_nm)
                registry[(canon_ctry, k_new)]["clubelo_elo_snapshot"] = item["elo"]
                registry[(canon_ctry, k_new)]["clubelo_golo_snapshot"] = item["golo"]

    # Step 3: Assign deterministic team_id and build alias lookup
    dim_rows = []
    alias_lookup: dict[str, dict[str, str]] = defaultdict(dict)  # country -> {raw_name: team_id}

    for (country, key), entry in sorted(registry.items()):
        slug = re.sub(r"[^a-z0-9]+", "_", key).strip("_")
        team_id = f"{country}_{slug}"
        all_raw = entry["fd_names"] | entry["xg_names"] | entry["clubelo_names"]
        for raw_nm in all_raw:
            alias_lookup[country][raw_nm] = team_id
            alias_lookup[country][normalize_text(raw_nm)] = team_id

        dim_rows.append({
            "team_id": team_id,
            "country_code": country,
            "canonical_key": key,
            "canonical_name": entry["canonical_name"],
            "leagues": "|".join(sorted(entry["leagues"])),
            "fd_aliases": "|".join(sorted(entry["fd_names"])),
            "xg_aliases": "|".join(sorted(entry["xg_names"])),
            "clubelo_aliases": "|".join(sorted(entry["clubelo_names"])),
            "in_football_data": len(entry["fd_names"]) > 0,
            "in_xg_tables": len(entry["xg_names"]) > 0,
            "in_clubelo": len(entry["clubelo_names"]) > 0,
            "clubelo_elo_snapshot": entry["clubelo_elo_snapshot"],
            "clubelo_golo_snapshot": entry["clubelo_golo_snapshot"],
        })

    dim_df = pd.DataFrame(dim_rows)

    # Step 4: Verify >= 99.5% fixture cross-match rate in Top-5 leagues (2017/18-2025/26)
    fd_top5 = fd_top5.copy()
    xg_top5 = xg_top5.copy()
    fd_top5["home_id"] = fd_top5.apply(lambda r: alias_lookup[r["country"]].get(r["home_fd"]), axis=1)
    fd_top5["away_id"] = fd_top5.apply(lambda r: alias_lookup[r["country"]].get(r["away_fd"]), axis=1)
    xg_top5["home_id"] = xg_top5.apply(lambda r: alias_lookup[r["country"]].get(r["home_xg_name"]), axis=1)
    xg_top5["away_id"] = xg_top5.apply(lambda r: alias_lookup[r["country"]].get(r["away_xg_name"]), axis=1)

    # Join by season + home_id + away_id and verify date within +-2 days
    merged = fd_top5.merge(
        xg_top5[["div", "season_start_year", "home_id", "away_id", "match_date"]].rename(
            columns={"match_date": "xg_date"}
        ),
        on=["div", "season_start_year", "home_id", "away_id"],
        how="left",
    )
    merged["date_diff_days"] = (merged["match_date"] - merged["xg_date"]).abs().dt.days
    valid_match = merged["xg_date"].notna() & (merged["date_diff_days"] <= 2)
    top5_cross_rate = float(valid_match.mean() * 100.0) if len(merged) > 0 else 0.0

    # Also compute reverse coverage from xgtables -> Football-Data
    rev_merged = xg_top5.merge(
        fd_top5[["div", "season_start_year", "home_id", "away_id", "match_date"]].rename(
            columns={"match_date": "fd_date"}
        ),
        on=["div", "season_start_year", "home_id", "away_id"],
        how="left",
    )
    rev_valid = rev_merged["fd_date"].notna() & ((rev_merged["match_date"] - rev_merged["fd_date"]).abs().dt.days <= 2)
    xg_to_fd_rate = float(rev_valid.mean() * 100.0) if len(rev_merged) > 0 else 0.0

    unmatched_sample = (
        merged[~valid_match][["div", "season_start_year", "match_date", "home_fd", "away_fd", "home_id", "away_id"]]
        .head(20)
        .astype(str)
        .to_dict(orient="records")
    )

    assert top5_cross_rate >= 99.5, (
        f"Top-5 cross-match rate {top5_cross_rate:.2f}% is below required 99.5%. "
        f"Sample unmatched: {unmatched_sample[:5]}"
    )

    # Persist artifacts
    dim_path = INTERIM_DIR / "dim_teams.parquet"
    aliases_path = INTERIM_DIR / "team_aliases.json"
    report_path = INTERIM_DIR / "entity_resolution_report.json"

    dim_df.to_parquet(dim_path, index=False, compression="zstd")
    aliases_payload = {
        "country_alias_to_team_id": dict(alias_lookup),
        "learned_top5_aliases": {f"{c}|{k}": v for (c, k), v in sorted(learned_aliases.items())},
        "fd_div_to_country": FD_DIV_TO_COUNTRY,
        "xlsx_sheet_to_clubelo_country": XLSX_SHEET_TO_CLUBELO_COUNTRY,
        "xg_league_to_fd_div": XG_LEAGUE_TO_FD_DIV,
    }
    aliases_path.write_text(json.dumps(aliases_payload, indent=2, ensure_ascii=False), encoding="utf-8")

    report = {
        "total_canonical_teams": int(len(dim_df)),
        "teams_in_football_data": int(dim_df["in_football_data"].sum()),
        "teams_in_xg_tables": int(dim_df["in_xg_tables"].sum()),
        "teams_in_clubelo": int(dim_df["in_clubelo"].sum()),
        "clubelo_snapshot_matched": clubelo_matched,
        "clubelo_snapshot_total": clubelo_total,
        "top5_fd_rows_2017_2025": int(len(fd_top5)),
        "top5_xg_rows_2017_2025": int(len(xg_top5)),
        "top5_fd_to_xg_match_rate_pct": round(top5_cross_rate, 4),
        "top5_xg_to_fd_match_rate_pct": round(xg_to_fd_rate, 4),
        "learned_aliases_count": len(learned_aliases),
        "learned_aliases": {f"{c}|{k}": v for (c, k), v in sorted(learned_aliases.items())},
        "unmatched_sample": unmatched_sample,
    }
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"dim_teams saved: {len(dim_df)} canonical clubs -> {dim_path.relative_to(PROJECT_ROOT)}")
    print(f"Top-5 cross-match rate (FD->xG): {top5_cross_rate:.4f}% | (xG->FD): {xg_to_fd_rate:.4f}%")
    print(f"Clubelo matched: {clubelo_matched}/{clubelo_total}")


if __name__ == "__main__":
    main()
