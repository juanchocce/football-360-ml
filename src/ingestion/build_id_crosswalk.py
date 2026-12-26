"""Build Multi-API Master ID Crosswalk (`data/processed/id_crosswalk.parquet`).

Maps active leagues and clubs across:
- Canonical Football-360-ML (`canonical_team_id`, `league_code`)
- Football-Data.co.uk (`fd_league_code`, `fd_team_name`)
- PitchAPI (`pitchapi_league_id` l_..., `pitchapi_team_id` t_...)
- Bzzoiro v2 (`bzzoiro_league_id`, numeric `bzzoiro_team_id` + transparent logo URL)
- ESPN Hidden API (`espn_league_slug`, `espn_team_id`, `espn_team_slug`)

Covers: Top-5 EU (E0, SP1, I1, D1, F1), UEFA Champions League (UCL),
Saudi Pro League (ksa.1), Liga 1 Peru (per.1), MLS (usa.1), Brasileirao (bra.1).
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from dotenv import load_dotenv

from src.ingestion.entity_resolution import clean_core_tokens, normalize_text
from src.ingestion.paths import INTERIM_DIR, PROCESSED_DIR, PROJECT_ROOT, resolve_matches_canonical_path


@dataclass(frozen=True)
class LeagueSpec:
    league_code: str
    league_name: str
    country_code: str
    is_top5_eu: bool
    fd_league_code: str | None
    pitchapi_league_id: str
    pitchapi_season: str
    bzzoiro_league_id: int
    espn_league_slug: str


TARGET_LEAGUES: tuple[LeagueSpec, ...] = (
    LeagueSpec("E0", "Premier League", "ENG", True, "E0", "l_4WFCIZ", "2026/2027", 1, "eng.1"),
    LeagueSpec("SP1", "LaLiga", "ESP", True, "SP1", "l_0ErfuF", "2026/2027", 3, "esp.1"),
    LeagueSpec("I1", "Serie A", "ITA", True, "I1", "l_0ALvwF", "2026/2027", 4, "ita.1"),
    LeagueSpec("D1", "Bundesliga", "GER", True, "D1", "l_1Isor4", "2026/2027", 5, "ger.1"),
    LeagueSpec("F1", "Ligue 1", "FRA", True, "F1", "l_3FJFUl", "2026/2027", 6, "fra.1"),
    LeagueSpec("UCL", "UEFA Champions League", "EUR", False, None, "l_0bfbkO", "2026/2027", 7, "uefa.champions"),
    LeagueSpec("KSA", "Saudi Pro League", "KSA", False, None, "l_0Lpz1f", "2026/2027", 17, "ksa.1"),
    LeagueSpec("PER", "Liga 1 Peru", "PER", False, None, "l_3uNwVX", "2026", 113, "per.1"),
    LeagueSpec("USA", "MLS", "USA", False, "USA", "l_0eg6C9", "2026", 18, "usa.1"),
    LeagueSpec("BRA", "Brasileirao Serie A", "BRA", False, "BRA", "l_1D8Xrl", "2026", 9, "bra.1"),
)

ESPN_HOSTS: tuple[str, ...] = (
    "https://site.api.espn.com",
    "https://site.web.api.espn.com",
    "https://partners.api.espn.com",
)

# Extra international synonym canonicalizations for cross-provider club matching
EXTRA_CLUB_SYNONYMS: dict[str, str] = {
    "afc bournemouth": "bournemouth",
    "brighton and hove albion": "brighton",
    "brighton hove albion": "brighton",
    "man united": "manchester united",
    "man utd": "manchester united",
    "man city": "manchester city",
    "nottm forest": "nottingham forest",
    "nott m forest": "nottingham forest",
    "tottenham hotspur": "tottenham",
    "spurs": "tottenham",
    "west ham united": "west ham",
    "wolverhampton wanderers": "wolves",
    "wolverhampton": "wolves",
    "newcastle united": "newcastle",
    "leeds united": "leeds",
    "leicester city": "leicester",
    "ipswich town": "ipswich",
    "ath madrid": "atletico madrid",
    "atletico de madrid": "atletico madrid",
    "club atletico de madrid": "atletico madrid",
    "ath bilbao": "athletic club",
    "athletic bilbao": "athletic club",
    "deportivo alaves": "alaves",
    "rc celta": "celta vigo",
    "rc celta de vigo": "celta vigo",
    "celta de vigo": "celta vigo",
    "celta": "celta vigo",
    "rcd espanyol": "espanyol",
    "espanyol barcelona": "espanyol",
    "espanol": "espanyol",
    "rcd mallorca": "mallorca",
    "real betis balompie": "real betis",
    "betis": "real betis",
    "sociedad": "real sociedad",
    "vallecano": "rayo vallecano",
    "oviedo": "real oviedo",
    "internazionale": "inter",
    "inter milan": "inter",
    "fc internazionale milano": "inter",
    "ac milan": "milan",
    "as roma": "roma",
    "ss lazio": "lazio",
    "hellas verona": "verona",
    "parma calcio 1913": "parma",
    "como 1907": "como",
    "bayern munchen": "bayern munich",
    "fc bayern munchen": "bayern munich",
    "fc bayern munich": "bayern munich",
    "borussia dortmund": "dortmund",
    "bayer 04 leverkusen": "bayer leverkusen",
    "leverkusen": "bayer leverkusen",
    "eintracht frankfurt": "frankfurt",
    "ein frankfurt": "frankfurt",
    "borussia monchengladbach": "monchengladbach",
    "borussia m gladbach": "monchengladbach",
    "m gladbach": "monchengladbach",
    "gladbach": "monchengladbach",
    "rasenballsport leipzig": "rb leipzig",
    "leipzig": "rb leipzig",
    "1 fsv mainz 05": "mainz 05",
    "fsv mainz 05": "mainz 05",
    "mainz": "mainz 05",
    "1 fc koln": "koln",
    "fc koln": "koln",
    "fc cologne": "koln",
    "cologne": "koln",
    "1 fc union berlin": "union berlin",
    "1 fc heidenheim 1846": "heidenheim",
    "fc heidenheim": "heidenheim",
    "tsg 1899 hoffenheim": "hoffenheim",
    "tsg hoffenheim": "hoffenheim",
    "sc freiburg": "freiburg",
    "vfb stuttgart": "stuttgart",
    "vfl wolfsburg": "wolfsburg",
    "sv werder bremen": "werder bremen",
    "fc augsburg": "augsburg",
    "fc st pauli": "st pauli",
    "hamburger sv": "hamburg",
    "paris saint germain": "psg",
    "paris sg": "psg",
    "olympique de marseille": "marseille",
    "olympique marseille": "marseille",
    "olympique lyonnais": "lyon",
    "olympique lyon": "lyon",
    "as monaco": "monaco",
    "losc lille": "lille",
    "stade rennais": "rennes",
    "stade brestois 29": "brest",
    "stade brestois": "brest",
    "rc strasbourg alsace": "strasbourg",
    "rc strasbourg": "strasbourg",
    "rc lens": "lens",
    "ogc nice": "nice",
    "fc nantes": "nantes",
    "fc lorient": "lorient",
    "fc metz": "metz",
    "le havre ac": "le havre",
    "aj auxerre": "auxerre",
    "angers sco": "angers",
    "toulouse fc": "toulouse",
    "paris fc": "paris fc",
    # UCL notable clubs
    "sporting cp": "sporting lisbon",
    "sporting clube de portugal": "sporting lisbon",
    "sl benfica": "benfica",
    "fc porto": "porto",
    "psv eindhoven": "psv",
    "feyenoord rotterdam": "feyenoord",
    "afc ajax": "ajax",
    "club brugge kv": "club brugge",
    "royale union saint gilloise": "union saint gilloise",
    "union st gilloise": "union saint gilloise",
    "celtic fc": "celtic",
    "galatasaray sk": "galatasaray",
    "fenerbahce sk": "fenerbahce",
    "olympiacos fc": "olympiacos",
    "olympiakos": "olympiacos",
    "sk slavia praha": "slavia prague",
    "slavia praha": "slavia prague",
    "ac sparta praha": "sparta prague",
    "sparta praha": "sparta prague",
    "fc kobenhavn": "copenhagen",
    "fc copenhagen": "copenhagen",
    "fk bodo glimt": "bodo glimt",
    "bodo glimt": "bodo glimt",
    "qarabag fk": "qarabag",
    "shakhtar donetsk": "shakhtar donetsk",
    "gnk dinamo zagreb": "dinamo zagreb",
    "fk crvena zvezda": "red star belgrade",
    "red star belgrade": "red star belgrade",
    "crvena zvezda": "red star belgrade",
    "pafos fc": "pafos",
    "kairat almaty": "kairat",
    # Saudi Pro League
    "al hilal sfc": "al hilal",
    "al hilal riyadh": "al hilal",
    "al nassr fc": "al nassr",
    "al nassr riyadh": "al nassr",
    "al ittihad club": "al ittihad",
    "al ittihad jeddah": "al ittihad",
    "al ahly saudi": "al ahli",
    "al ahli saudi": "al ahli",
    "al ahli jeddah": "al ahli",
    "al qadsiah": "al qadisiyah",
    "al qadisiya": "al qadisiyah",
    "al ettifaq": "al ittifaq",
    "ettifaq": "al ittifaq",
    "al shabab riyadh": "al shabab",
    "al taawoun": "al taawon",
    "al taawon": "al taawon",
    "al fateh": "al fateh",
    "al fayha": "al feiha",
    "al feiha": "al feiha",
    "al khaleej": "al khaleej",
    "al kholood": "al kholood",
    "al okhdood": "al akhdoud",
    "al akhdoud": "al akhdoud",
    "al riyadh": "al riyadh",
    "al hazem": "al hazm",
    "al hazm": "al hazm",
    "al najma": "al najma",
    "damac fc": "damac",
    "neom sc": "neom",
    # Peru Liga 1
    "universitario de deportes": "universitario",
    "club universitario de deportes": "universitario",
    "club alianza lima": "alianza lima",
    "club sporting cristal": "sporting cristal",
    "fbc melgar": "melgar",
    "club cienciano": "cienciano",
    "cusco fc": "cusco",
    "deportivo garcilaso": "deportivo garcilaso",
    "atletico grau": "atletico grau",
    "sport boys association": "sport boys",
    "sport huancayo": "sport huancayo",
    "asociacion deportiva tarma": "adt tarma",
    "adt": "adt tarma",
    "adt de tarma": "adt tarma",
    "los chankas cyc": "los chankas",
    "alianza atletico de sullana": "alianza atletico",
    "alianza atletico": "alianza atletico",
    "universidad tecnica de cajamarca": "utc cajamarca",
    "utc": "utc cajamarca",
    "utc de cajamarca": "utc cajamarca",
    "comerciantes unidos": "comerciantes unidos",
    "alianza universidad": "alianza universidad",
    "juan pablo ii college": "juan pablo ii",
    "ayacucho fc": "ayacucho",
    "deportivo binacional": "binacional",
    "fc cajamarca": "cajamarca",
    "cd moquegua": "moquegua",
    # Brasileirao
    "clube de regatas do flamengo": "flamengo",
    "flamengo rj": "flamengo",
    "cr flamengo": "flamengo",
    "sociedade esportiva palmeiras": "palmeiras",
    "se palmeiras": "palmeiras",
    "botafogo rj": "botafogo",
    "botafogo fr": "botafogo",
    "sao paulo fc": "sao paulo",
    "sc internacional": "internacional",
    "sport club internacional": "internacional",
    "atletico mg": "atletico mineiro",
    "clube atletico mineiro": "atletico mineiro",
    "athletico pr": "athletico paranaense",
    "club athletico paranaense": "athletico paranaense",
    "vasco da gama": "vasco",
    "cr vasco da gama": "vasco",
    "vasco": "vasco",
    "fluminense fc": "fluminense",
    "sc corinthians paulista": "corinthians",
    "corinthians sp": "corinthians",
    "cruzeiro ec": "cruzeiro",
    "gremio fbpa": "gremio",
    "esporte clube bahia": "bahia",
    "ec bahia": "bahia",
    "fortaleza ec": "fortaleza",
    "red bull bragantino": "bragantino",
    "rb bragantino": "bragantino",
    "ec vitoria": "vitoria",
    "vitoria ba": "vitoria",
    "ec juventude": "juventude",
    "santos fc": "santos",
    "ceara sc": "ceara",
    "sport recife": "sport recife",
    "sport club do recife": "sport recife",
    "mirassol fc": "mirassol",
    "coritiba fbc": "coritiba",
    "clube do remo": "remo",
    "chapecoense af": "chapecoense",
    # MLS
    "inter miami cf": "inter miami",
    "la galaxy": "los angeles galaxy",
    "los angeles fc": "lafc",
    "new york city fc": "new york city",
    "nycfc": "new york city",
    "new york red bulls": "ny red bulls",
    "atlanta united fc": "atlanta united",
    "seattle sounders fc": "seattle sounders",
    "columbus crew sc": "columbus crew",
    "fc cincinnati": "cincinnati",
    "philadelphia union": "philadelphia union",
    "orlando city sc": "orlando city",
    "minnesota united fc": "minnesota united",
    "real salt lake": "real salt lake",
    "houston dynamo fc": "houston dynamo",
    "sporting kansas city": "sporting kansas city",
    "st louis city sc": "st louis city",
    "san diego fc": "san diego",
    "cf montreal": "montreal",
    "toronto fc": "toronto",
    "vancouver whitecaps fc": "vancouver whitecaps",
    "dc united": "dc united",
    "d c united": "dc united",
    "chicago fire fc": "chicago fire",
    "nashville sc": "nashville",
    "charlotte fc": "charlotte",
    "austin fc": "austin",
    "fc dallas": "dallas",
    "colorado rapids": "colorado rapids",
    "portland timbers": "portland timbers",
    "san jose earthquakes": "san jose earthquakes",
    "new england revolution": "new england revolution",
}


def simplify_club_name(name: str) -> str:
    norm = normalize_text(name)
    if norm in EXTRA_CLUB_SYNONYMS:
        return EXTRA_CLUB_SYNONYMS[norm]
    core = clean_core_tokens(norm)
    if core in EXTRA_CLUB_SYNONYMS:
        return EXTRA_CLUB_SYNONYMS[core]
    return core or norm


def _espn_get_json(path: str, params: dict[str, Any] | None = None, timeout: int = 20) -> dict[str, Any] | None:
    """GET ESPN Hidden API without Chrome User-Agent and with 403 host fallback."""
    session = requests.Session()
    # Explicitly do NOT spoof Chrome User-Agent; keep requests default UA.
    for host in ESPN_HOSTS:
        url = f"{host}{path}"
        try:
            resp = session.get(url, params=params, timeout=timeout)
            if resp.status_code == 200:
                return resp.json()
            if resp.status_code == 403:
                continue
        except requests.RequestException:
            continue
    return None


def fetch_pitchapi_league_teams(spec: LeagueSpec, api_key: str) -> dict[str, dict[str, str]]:
    """Fetch active clubs (t_ IDs) for a league from PitchAPI in 1 request."""
    url = f"https://api.pitchapi.dev/v1/leagues/{spec.pitchapi_league_id}/matches"
    headers = {"X-API-KEY": api_key}
    teams: dict[str, dict[str, str]] = {}
    for season in [spec.pitchapi_season, "2025/2026" if "/" in spec.pitchapi_season else "2025"]:
        try:
            resp = requests.get(
                url,
                params={"season": season, "status": "all"},
                headers=headers,
                timeout=25,
            )
            if resp.status_code != 200:
                continue
            payload = resp.json().get("data", {})
            matches = payload.get("matches", []) if isinstance(payload, dict) else payload
            for m in matches:
                for side in ("home_team", "away_team"):
                    t = m.get(side) or {}
                    tid = t.get("id")
                    tname = t.get("name")
                    if tid and tname:
                        teams[str(tid)] = {"id": str(tid), "name": str(tname).strip()}
            if teams:
                break
        except requests.RequestException:
            continue
    return teams


def fetch_bzzoiro_league_teams(spec: LeagueSpec, token: str) -> dict[int, dict[str, Any]]:
    """Fetch active numeric team IDs from Bzzoiro v2 standings (or events fallback)."""
    headers = {"Authorization": f"Token {token}"}
    teams: dict[int, dict[str, Any]] = {}

    # 1) Standings (1 request)
    try:
        resp = requests.get(
            f"https://sports.bzzoiro.com/api/v2/leagues/{spec.bzzoiro_league_id}/standings/",
            headers=headers,
            timeout=25,
        )
        if resp.status_code == 200:
            data = resp.json()
            raw_st = data.get("standings", [])
            rows: list[dict[str, Any]] = []
            if isinstance(raw_st, list):
                for item in raw_st:
                    if isinstance(item, dict) and "rows" in item:
                        rows.extend(item.get("rows") or [])
                    elif isinstance(item, dict) and "standings" in item:
                        rows.extend(item.get("standings") or [])
                    elif isinstance(item, dict):
                        rows.append(item)
            for row in rows:
                tid = row.get("team_id") or (row.get("team", {}) or {}).get("id")
                tname = row.get("team_name") or (row.get("team", {}) or {}).get("name") or row.get("team")
                if isinstance(tname, dict):
                    tname = tname.get("name")
                if tid is not None and tname:
                    tid_int = int(tid)
                    teams[tid_int] = {"id": tid_int, "name": str(tname).strip()}
    except requests.RequestException:
        pass

    # 2) Events fallback if standings empty or incomplete (e.g. cups / off-season)
    if len(teams) < 10:
        try:
            params: dict[str, Any] = {"league_id": spec.bzzoiro_league_id, "limit": 200}
            if spec.league_code == "UCL":
                params["stage"] = "league-phase"
            resp = requests.get(
                "https://sports.bzzoiro.com/api/v2/events/",
                params=params,
                headers=headers,
                timeout=25,
            )
            if resp.status_code == 200:
                evs = resp.json().get("results", [])
                for ev in evs:
                    for id_k, nm_k in (("home_team_id", "home_team"), ("away_team_id", "away_team")):
                        tid = ev.get(id_k)
                        tname = ev.get(nm_k)
                        if tid is not None and tname:
                            tid_int = int(tid)
                            teams[tid_int] = {"id": tid_int, "name": str(tname).strip()}
        except requests.RequestException:
            pass

    return teams


def fetch_espn_league_teams(spec: LeagueSpec) -> dict[str, dict[str, str]]:
    """Fetch active ESPN team IDs and slugs for a league."""
    data = _espn_get_json(f"/apis/site/v2/sports/soccer/{spec.espn_league_slug}/teams", params={"limit": 100})
    teams: dict[str, dict[str, str]] = {}
    if not data:
        return teams
    try:
        raw_teams = data["sports"][0]["leagues"][0]["teams"]
    except (KeyError, IndexError, TypeError):
        raw_teams = []
    for entry in raw_teams:
        t = entry.get("team", entry) if isinstance(entry, dict) else {}
        tid = t.get("id")
        name = t.get("displayName") or t.get("name")
        slug = t.get("slug") or ""
        if tid and name:
            teams[str(tid)] = {
                "id": str(tid),
                "slug": str(slug),
                "name": str(name).strip(),
                "short_name": str(t.get("shortDisplayName") or name).strip(),
            }
    return teams


def _match_provider_entry(
    target_names: list[str],
    provider_items: list[dict[str, Any]],
) -> tuple[dict[str, Any] | None, str]:
    """Match a club against a provider's club list using exact, normalized, core-token, and fuzzy matching."""
    if not provider_items:
        return None, "unmatched"

    target_norms = [normalize_text(n) for n in target_names if n]
    target_simps = [simplify_club_name(n) for n in target_names if n]

    # Build lookup indexes
    for item in provider_items:
        p_norm = normalize_text(item["name"])
        if p_norm in target_norms:
            return item, "normalized"

    for item in provider_items:
        p_simp = simplify_club_name(item["name"])
        if p_simp in target_simps:
            return item, "core_token"

    # Fuzzy & token overlap within same league
    best_item: dict[str, Any] | None = None
    best_score = 0.0
    for item in provider_items:
        p_simp = simplify_club_name(item["name"])
        p_tokens = set(p_simp.split())
        for ts in target_simps:
            t_tokens = set(ts.split())
            if p_tokens and t_tokens and (p_tokens.issubset(t_tokens) or t_tokens.issubset(p_tokens)):
                min_len = min(len(p_simp), len(ts))
                if min_len >= 4:
                    score = 0.88 + 0.10 * (min_len / max(len(p_simp), len(ts)))
                else:
                    score = SequenceMatcher(None, ts, p_simp).ratio()
            else:
                score = SequenceMatcher(None, ts, p_simp).ratio()
            if score > best_score:
                best_score = score
                best_item = item

    if best_item is not None and best_score >= 0.78:
        return best_item, "fuzzy"
    return None, "unmatched"


def load_canonical_active_clubs() -> tuple[dict[str, list[dict[str, str]]], dict[str, dict[str, str]]]:
    """Load active clubs from matches_canonical (2025-2026 seasons) and global dim_teams lookup."""
    mc_path = resolve_matches_canonical_path()
    mc = pd.read_parquet(
        mc_path,
        columns=["league_code", "country_code", "season_start_year", "home_team_id", "away_team_id", "home_team_name", "away_team_name"],
    )
    recent = mc[mc["season_start_year"] >= 2025]
    by_league: dict[str, dict[str, dict[str, str]]] = {}

    for lg in ("E0", "SP1", "I1", "D1", "F1", "USA", "BRA"):
        sub = recent[recent["league_code"] == lg]
        # Prefer 2026 season if present (for EU 26/27), fallback to 2025+2026
        sub_26 = sub[sub["season_start_year"] == 2026]
        use = sub_26 if len(sub_26) >= 50 else sub
        clubs: dict[str, dict[str, str]] = {}
        for tid_col, nm_col in (("home_team_id", "home_team_name"), ("away_team_id", "away_team_name")):
            for tid, name in zip(use[tid_col].astype(str), use[nm_col].astype(str)):
                if tid not in clubs:
                    clubs[tid] = {"canonical_team_id": tid, "fd_team_name": name, "country_code": tid.split("_")[0]}
        by_league[lg] = clubs

    # Global lookup from dim_teams for UCL clubs (across all European countries)
    dim_path = INTERIM_DIR / "dim_teams.parquet"
    global_by_simp: dict[str, dict[str, str]] = {}
    if dim_path.exists():
        dt = pd.read_parquet(dim_path, columns=["team_id", "country_code", "canonical_name", "fd_aliases"])
        for row in dt.itertuples(index=False):
            rec = {
                "canonical_team_id": str(row.team_id),
                "canonical_name": str(row.canonical_name),
                "country_code": str(row.country_code),
                "fd_team_name": str(row.fd_aliases).split("|")[0].strip() if pd.notna(row.fd_aliases) and str(row.fd_aliases).strip() else None,
            }
            for cand_name in [row.canonical_name, *(str(row.fd_aliases).split("|") if pd.notna(row.fd_aliases) else [])]:
                cand_name = str(cand_name).strip()
                if not cand_name:
                    continue
                sk = simplify_club_name(cand_name)
                if sk not in global_by_simp:
                    global_by_simp[sk] = rec

    return {lg: list(v.values()) for lg, v in by_league.items()}, global_by_simp


def build_id_crosswalk() -> tuple[pd.DataFrame, dict[str, Any]]:
    load_dotenv(PROJECT_ROOT / ".env")
    pitch_key = os.getenv("PITCHAPI_API_KEY", "").strip()
    bzz_token = os.getenv("BZZOIRO_API_TOKEN", "").strip()

    fd_clubs_by_league, global_dim_lookup = load_canonical_active_clubs()
    rows: list[dict[str, Any]] = []
    league_stats: dict[str, Any] = {}

    for spec in TARGET_LEAGUES:
        pitch_teams = fetch_pitchapi_league_teams(spec, pitch_key) if pitch_key else {}
        bzz_teams = fetch_bzzoiro_league_teams(spec, bzz_token) if bzz_token else {}
        espn_teams = fetch_espn_league_teams(spec)

        pitch_list = list(pitch_teams.values())
        bzz_list = list(bzz_teams.values())
        espn_list = list(espn_teams.values())

        # Determine anchor club list for this league
        if spec.fd_league_code and spec.league_code in fd_clubs_by_league and fd_clubs_by_league[spec.league_code]:
            anchors = fd_clubs_by_league[spec.league_code]
            anchor_mode = "football_data"
        elif pitch_list:
            anchors = []
            for pt in pitch_list:
                simp = simplify_club_name(pt["name"])
                dim_hit = global_dim_lookup.get(simp) if spec.league_code == "UCL" else None
                if dim_hit:
                    cid = dim_hit["canonical_team_id"]
                    ccode = dim_hit["country_code"]
                    fd_name = dim_hit["fd_team_name"]
                else:
                    slug_id = re.sub(r"[^a-z0-9]+", "_", normalize_text(pt["name"])).strip("_")
                    cid = f"{spec.country_code}_{slug_id}"
                    ccode = spec.country_code
                    fd_name = None
                anchors.append({
                    "canonical_team_id": cid,
                    "fd_team_name": fd_name,
                    "seed_name": pt["name"],
                    "seed_pitch_id": pt["id"],
                    "country_code": ccode,
                })
            anchor_mode = "pitchapi"
        else:
            anchors = []
            for bt in bzz_list:
                slug_id = re.sub(r"[^a-z0-9]+", "_", normalize_text(bt["name"])).strip("_")
                anchors.append({
                    "canonical_team_id": f"{spec.country_code}_{slug_id}",
                    "fd_team_name": None,
                    "seed_name": bt["name"],
                    "seed_bzz_id": bt["id"],
                    "country_code": spec.country_code,
                })
            anchor_mode = "bzzoiro"

        matched_pitch = 0
        matched_bzz = 0
        matched_espn = 0
        seen_cids: set[str] = set()

        for anc in anchors:
            cid = anc["canonical_team_id"]
            if cid in seen_cids:
                continue
            seen_cids.add(cid)

            seed_names = [n for n in [anc.get("fd_team_name"), anc.get("seed_name"), cid.split("_", 1)[-1].replace("_", " ")] if n]

            if anc.get("seed_pitch_id"):
                p_hit = pitch_teams.get(anc["seed_pitch_id"])
                p_conf = "exact_seed"
            else:
                p_hit, p_conf = _match_provider_entry(seed_names, pitch_list)

            # Enrich target names with PitchAPI canonical name for higher-precision Bzzoiro/ESPN matching
            all_names = list(seed_names)
            if p_hit and p_hit["name"] not in all_names:
                all_names.insert(0, p_hit["name"])

            if anc.get("seed_bzz_id"):
                b_hit = bzz_teams.get(anc["seed_bzz_id"])
                b_conf = "exact_seed"
            else:
                b_hit, b_conf = _match_provider_entry(all_names, bzz_list)

            if b_hit and b_hit["name"] not in all_names:
                all_names.append(b_hit["name"])

            e_hit, e_conf = _match_provider_entry(all_names, espn_list)

            if p_hit:
                matched_pitch += 1
            if b_hit:
                matched_bzz += 1
            if e_hit:
                matched_espn += 1

            display_name = (
                (p_hit["name"] if p_hit else None)
                or (b_hit["name"] if b_hit else None)
                or (e_hit["name"] if e_hit else None)
                or anc.get("fd_team_name")
                or cid
            )
            bzz_id_val = int(b_hit["id"]) if b_hit else None
            bzz_logo = f"https://sports.bzzoiro.com/img/team/{bzz_id_val}/?bg=transparent" if bzz_id_val is not None else None

            confs = [c for c in (p_conf, b_conf, e_conf) if c != "unmatched"]
            overall_conf = "high" if len(confs) >= 2 else ("medium" if len(confs) == 1 else "low")

            rows.append({
                "canonical_team_id": cid,
                "canonical_team_name": display_name,
                "country_code": anc.get("country_code", spec.country_code),
                "league_code": spec.league_code,
                "league_name": spec.league_name,
                "is_top5_eu": spec.is_top5_eu,
                "fd_league_code": spec.fd_league_code,
                "fd_team_name": anc.get("fd_team_name"),
                "pitchapi_league_id": spec.pitchapi_league_id,
                "pitchapi_season": spec.pitchapi_season,
                "pitchapi_team_id": p_hit["id"] if p_hit else None,
                "pitchapi_team_name": p_hit["name"] if p_hit else None,
                "bzzoiro_league_id": spec.bzzoiro_league_id,
                "bzzoiro_team_id": bzz_id_val,
                "bzzoiro_team_name": b_hit["name"] if b_hit else None,
                "bzzoiro_logo_url": bzz_logo,
                "espn_league_slug": spec.espn_league_slug,
                "espn_team_id": e_hit["id"] if e_hit else None,
                "espn_team_slug": e_hit["slug"] if e_hit else None,
                "espn_team_name": e_hit["name"] if e_hit else None,
                "match_confidence": overall_conf,
            })

        league_stats[spec.league_code] = {
            "league_name": spec.league_name,
            "anchor_mode": anchor_mode,
            "clubs_total": len(seen_cids),
            "pitchapi_matched": matched_pitch,
            "bzzoiro_matched": matched_bzz,
            "espn_matched": matched_espn,
            "provider_pool_sizes": {
                "pitchapi": len(pitch_list),
                "bzzoiro": len(bzz_list),
                "espn": len(espn_list),
            },
        }

    xw = pd.DataFrame(rows)
    xw["bzzoiro_league_id"] = xw["bzzoiro_league_id"].astype("Int32")
    xw["bzzoiro_team_id"] = xw["bzzoiro_team_id"].astype("Int64")
    xw["is_top5_eu"] = xw["is_top5_eu"].astype(bool)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    out_path = PROCESSED_DIR / "id_crosswalk.parquet"
    xw.to_parquet(out_path, index=False, compression="zstd")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_rows": int(len(xw)),
        "unique_canonical_teams": int(xw["canonical_team_id"].nunique()),
        "leagues_covered": sorted(xw["league_code"].unique().tolist()),
        "pitchapi_coverage_pct": round(float(xw["pitchapi_team_id"].notna().mean() * 100.0), 2),
        "bzzoiro_coverage_pct": round(float(xw["bzzoiro_team_id"].notna().mean() * 100.0), 2),
        "espn_coverage_pct": round(float(xw["espn_team_id"].notna().mean() * 100.0), 2),
        "parquet_size_kb": round(out_path.stat().st_size / 1024.0, 2),
        "by_league": league_stats,
    }
    (INTERIM_DIR / "phase23_crosswalk_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return xw, report


def main() -> None:
    _, report = build_id_crosswalk()
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
