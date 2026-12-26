"""Phase 10 Step 1: Opta Imputation, Big Five Match Backfill & Master Player Crosswalk.

Resolves Phase 9 conflicts:
- C7: Linear regression imputation (league mean Elo -> Opta overall) for CHN, EC, SC1, SC2, SC3.
- C4: Parses '(Sat) 19 Aug 1995 (W1)' dates from Big Five 1995-2019 (FR->F1, IT->I1), backfills
      missing 2002-2004 Top-5 EU matches into matches_canonical.parquet, and recomputes sequential Elo.
- C1, C5, C6, C11: Builds unified data/processed/dim_players.parquet across Understat, Transfermarkt,
      Premier League 1992-2024 rosters, and deduplicated FBRef 2023/24, resolving homonyms via
      (norm_name, birth_year, club_overlap), fixing SC1->SC0 collision, and discarding future transfers (>2026).

Strictly read-only on base_informativa/ and cloud-portable (zero hardcoded OS paths).
"""

from __future__ import annotations

import json
from src.ingestion.paths import resolve_matches_canonical_path
import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.features.elo_engine import run_elo_engine
from src.ingestion.entity_resolution import normalize_text


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASE_DIR = PROJECT_ROOT / "base_informativa"
CONFIG_DIR = PROJECT_ROOT / "config"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

TOP5_LEAGUES = {"E0", "D1", "SP1", "I1", "F1"}

# Explicit Transfermarkt domestic competition -> canonical league_code map.
# Resolves Conflict C6: Transfermarkt 'SC1' is Scottish Premiership (= canonical 'SC0'),
# NOT Scottish Championship ('SC1').
TM_COMP_TO_CANONICAL: dict[str, str] = {
    "GB1": "E0",
    "L1": "D1",
    "ES1": "SP1",
    "IT1": "I1",
    "FR1": "F1",
    "NL1": "N1",
    "PO1": "P1",
    "BE1": "B1",
    "TR1": "T1",
    "GR1": "G1",
    "RU1": "RUS",
    "SC1": "SC0",
    "A1": "AUT",
    "C1": "SWZ",
    "DK1": "DNK",
    "PL1": "POL",
    "RO1": "ROU",
    "SE1": "SWE",
    "NO1": "NOR",
    "JAP1": "JPN",
    "ARG1": "ARG",
    "BRA1": "BRA",
    "MEX1": "MEX",
    "MLS1": "USA",
    "SA1": "SAU",
    "KR1": "HRV",
    "TS1": "CZE",
    "UKR1": "UKR",
    "SER1": "SRB",
    "AUS1": "AUS",
    "RSK1": "KOR",
}

BIG5_COUNTRY_TO_LEAGUE: dict[str, tuple[str, str]] = {
    "ENG": ("E0", "ENG"),
    "GER": ("D1", "GER"),
    "ESP": ("SP1", "ESP"),
    "IT": ("I1", "ITA"),
    "FR": ("F1", "FRA"),
}

# Explicit manual normalization bridge for Big Five 2002-2004 openfootball club names
BIG5_TEAM_BRIDGE: dict[str, str] = {
    "arsenal fc": "Arsenal",
    "aston villa fc": "Aston Villa",
    "birmingham city fc": "Birmingham",
    "blackburn rovers fc": "Blackburn",
    "bolton wanderers fc": "Bolton",
    "charlton athletic fc": "Charlton",
    "chelsea fc": "Chelsea",
    "crystal palace fc": "Crystal Palace",
    "everton fc": "Everton",
    "fulham fc": "Fulham",
    "leeds united fc": "Leeds",
    "leicester city fc": "Leicester",
    "liverpool fc": "Liverpool",
    "manchester city fc": "Man City",
    "manchester united fc": "Man United",
    "middlesbrough fc": "Middlesbrough",
    "newcastle united fc": "Newcastle",
    "norwich city fc": "Norwich",
    "portsmouth fc": "Portsmouth",
    "southampton fc": "Southampton",
    "sunderland afc": "Sunderland",
    "tottenham hotspur fc": "Tottenham",
    "west bromwich albion fc": "West Brom",
    "west ham united fc": "West Ham",
    "wolverhampton wanderers fc": "Wolves",
    "1 fc kaiserslautern": "Kaiserslautern",
    "1 fc koln": "FC Koln",
    "1 fc nurnberg": "Nurnberg",
    "1 fsv mainz 05": "Mainz",
    "bayer 04 leverkusen": "Leverkusen",
    "bor monchengladbach": "M'gladbach",
    "energie cottbus": "Cottbus",
    "fc schalke 04": "Schalke 04",
    "hertha bsc": "Hertha",
    "sc freiburg": "Freiburg",
    "tsv 1860 munchen": "Munich 1860",
    "vfl bochum": "Bochum",
    "vfl wolfsburg": "Wolfsburg",
    "albacete balompie": "Albacete",
    "athletic club bilbao": "Ath Bilbao",
    "ca osasuna": "Osasuna",
    "cd numancia": "Numancia",
    "deportivo alaves": "Alaves",
    "fc barcelona": "Barcelona",
    "getafe cf": "Getafe",
    "levante ud": "Levante",
    "malaga cf": "Malaga",
    "rc celta vigo": "Celta",
    "rcd espanyol": "Espanol",
    "rcd la coruna": "La Coruna",
    "rcd mallorca": "Mallorca",
    "real murcia cf": "Murcia",
    "real racing santander": "Santander",
    "real valladolid cf": "Valladolid",
    "real zaragoza": "Zaragoza",
    "recreativo huelva": "Recreativo",
    "sevilla fc": "Sevilla",
    "valencia cf": "Valencia",
    "villarreal cf": "Villarreal",
    "ac chievo verona": "Chievo",
    "acf fiorentina": "Fiorentina",
    "acr messina ssd": "Messina",
    "as livorno calcio": "Livorno",
    "as roma": "Roma",
    "atalanta bc": "Atalanta",
    "bologna fc": "Bologna",
    "cagliari calcio": "Cagliari",
    "como 1907": "Como",
    "fc internazionale milano": "Inter",
    "modena fc": "Modena",
    "piacenza calcio": "Piacenza",
    "ss lazio": "Lazio",
    "ss robur siena": "Siena",
    "torino fc": "Torino",
    "uc sampdoria": "Sampdoria",
    "us anconitana asd": "Ancona",
    "us lecce": "Lecce",
    "udinese calcio": "Udinese",
    "urbs reggina": "Reggina",
    "ac ajaccio": "Ajaccio",
    "aj auxerre": "Auxerre",
    "as monaco": "Monaco",
    "as saint etienne": "St Etienne",
    "cs sedan ardennes": "Sedan",
    "ea guingamp": "Guingamp",
    "es troyes ac": "Troyes",
    "fc istres": "Istres",
    "fc metz": "Metz",
    "fc nantes": "Nantes",
    "fc sochaux montbeliard": "Sochaux",
    "girondins de bordeaux": "Bordeaux",
    "le havre ac": "Le Havre",
    "le mans fc": "Le Mans",
    "lille osc": "Lille",
    "montpellier hsc": "Montpellier",
    "ogc nice": "Nice",
    "olympique lyonnais": "Lyon",
    "olympique de marseille": "Marseille",
    "rc lens": "Lens",
    "rc strasbourg": "Strasbourg",
    "sc bastia": "Bastia",
    "stade malherbe caen": "Caen",
    "stade rennais fc": "Rennes",
    "toulouse fc": "Toulouse",
}


def norm_nfkd(val: Any) -> str:
    """Strict NFKD ASCII lowercase normalization for person/club names."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return ""
    s = unicodedata.normalize("NFKD", str(val)).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()
    return s


def map_primary_position_4(pos: Any) -> str:
    """Normalize any source position token strictly to {'GK', 'DF', 'MF', 'FW'}."""
    if pos is None or (isinstance(pos, float) and np.isnan(pos)):
        return "MF"
    p = str(pos).strip().upper()
    if not p or p in ("NAN", "NONE", "SUB", "UNKNOWN"):
        return "MF"
    # Handle multi-position strings like 'F M', 'DF,MF', 'Attack'
    first = re.split(r"[,/\s-]+", p)[0]
    if "GOAL" in p or first == "GK":
        return "GK"
    if "DEFEND" in p or "BACK" in p or first in ("DF", "D", "DC", "DL", "DR", "DMC", "WB", "CB", "LB", "RB", "DEF"):
        if first == "DMC":
            return "MF"
        return "DF"
    if "ATTACK" in p or "FORW" in p or "STRIK" in p or "WING" in p or first in ("FW", "F", "ST", "CF", "LW", "RW", "SS", "FWD"):
        return "FW"
    if "MID" in p or first in ("MF", "M", "MC", "ML", "MR", "AMC", "AML", "AMR", "DM", "CM", "LM", "RM", "AM", "MID"):
        return "MF"
    return "MF"


def save_compact_parquet(df: pd.DataFrame, path: Path, preserve_float64_cols: set[str] | None = None) -> float:
    """Save Parquet with float32 quantization (except preserved float64 cols) and ZSTD level 9."""
    out = df.copy()
    keep64 = preserve_float64_cols or set()
    for col in out.select_dtypes(include=["float64", "float32"]).columns:
        if col in keep64:
            continue
        out[col] = out[col].round(4).astype("float32")
    out.to_parquet(path, index=False, engine="pyarrow", compression="zstd", compression_level=9)
    return round(path.stat().st_size / (1024 * 1024), 4)


# ---------------------------------------------------------------------------
# STEP 1A: Opta League Rating Imputation (Conflict C7)
# ---------------------------------------------------------------------------
def build_complete_opta_catalog() -> tuple[dict[str, Any], dict[str, Any]]:
    """Impute the 5 active leagues missing Opta ratings using simple linear regression on league mean Elo."""
    opta_cfg = json.loads((CONFIG_DIR / "opta_league_ratings.json").read_text(encoding="utf-8"))
    team_elo = pd.read_parquet(PROCESSED_DIR / "team_elo_current.parquet")

    elo_stats = (
        team_elo.groupby("last_league_code")["elo_current"]
        .agg(elo_mean="mean", elo_median="median", elo_max="max", club_count="count")
        .to_dict(orient="index")
    )

    active = opta_cfg["active_leagues"]
    x_train, y_train, mapped_codes = [], [], []
    for lg, info in active.items():
        if info.get("overall") is not None and lg in elo_stats:
            x_train.append(float(elo_stats[lg]["elo_mean"]))
            y_train.append(float(info["overall"]))
            mapped_codes.append(lg)

    x_arr = np.array(x_train, dtype=np.float64)
    y_arr = np.array(y_train, dtype=np.float64)
    slope, intercept = np.polyfit(x_arr, y_arr, 1)
    y_pred = slope * x_arr + intercept
    ss_res = float(np.sum((y_arr - y_pred) ** 2))
    ss_tot = float(np.sum((y_arr - np.mean(y_arr)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-9)
    mae = float(np.mean(np.abs(y_arr - y_pred)))

    ref_epl = float(opta_cfg["metadata"]["reference_overall"])
    complete_active: dict[str, Any] = {}
    imputed_summary: dict[str, Any] = {}

    for lg, info in active.items():
        entry = dict(info)
        e_mean = round(float(elo_stats[lg]["elo_mean"]), 2) if lg in elo_stats else None
        entry["elo_mean"] = e_mean
        if entry.get("overall") is None:
            pred = float(np.clip(slope * e_mean + intercept, 55.0, 92.0))
            entry["overall"] = round(pred, 2)
            entry["factor_vs_epl"] = round(pred / ref_epl, 6)
            entry["is_imputed"] = True
            entry["imputation_method"] = "ols_league_mean_elo_to_opta"
            imputed_summary[lg] = {
                "elo_mean": e_mean,
                "imputed_overall": entry["overall"],
                "factor_vs_epl": entry["factor_vs_epl"],
            }
        else:
            entry["is_imputed"] = False
        complete_active[lg] = entry

    complete_catalog = {
        "metadata": {
            **opta_cfg["metadata"],
            "active_leagues_complete": len(complete_active),
            "active_leagues_imputed_count": len(imputed_summary),
            "regression_fit": {
                "n_mapped_leagues": len(mapped_codes),
                "slope": round(float(slope), 6),
                "intercept": round(float(intercept), 4),
                "r2": round(float(r2), 4),
                "mae_points": round(float(mae), 3),
            },
        },
        "active_leagues": complete_active,
        "extended_opta_leagues": opta_cfg.get("extended_opta_leagues", {}),
    }

    out_path = INTERIM_DIR / "opta_league_ratings_complete.json"
    out_path.write_text(json.dumps(complete_catalog, indent=2, ensure_ascii=False), encoding="utf-8")
    return complete_catalog, {
        "regression_r2": round(float(r2), 4),
        "regression_mae": round(float(mae), 3),
        "imputed_leagues": imputed_summary,
    }


# ---------------------------------------------------------------------------
# STEP 1B: Repair matches_canonical.parquet with Big Five 2002-2004 (Conflict C4)
# ---------------------------------------------------------------------------
def repair_matches_canonical_with_big_five() -> dict[str, Any]:
    """Backfill the missing 2002-2004 Top-5 EU matches from Big Five 1995-2019 and recompute Elo."""
    mc_path = resolve_matches_canonical_path()
    mc = pd.read_parquet(mc_path)
    orig_rows = len(mc)

    # Idempotency guard: if already backfilled, strip previous backfill rows before re-inserting cleanly
    if "source_group" in mc.columns:
        mc = mc[mc["source_group"] != "big_five_backfill"].copy()
    base_rows = len(mc)

    alias_cfg = json.loads((INTERIM_DIR / "team_aliases.json").read_text(encoding="utf-8"))
    country_aliases = alias_cfg["country_alias_to_team_id"]
    dim_teams = pd.read_parquet(INTERIM_DIR / "dim_teams.parquet")
    tid_to_canon_name = dim_teams.set_index("team_id")["canonical_name"].to_dict()

    b5_path = BASE_DIR / "Big Five European soccer leagues data 1995-2020" / "BIG FIVE 1995-2019.csv"
    b5 = pd.read_csv(b5_path, encoding="utf-8-sig", dtype=str)

    b5["league_code"] = b5["Country"].map(lambda c: BIG5_COUNTRY_TO_LEAGUE.get(str(c).strip(), (None, None))[0])
    b5["country_code"] = b5["Country"].map(lambda c: BIG5_COUNTRY_TO_LEAGUE.get(str(c).strip(), (None, None))[1])
    b5["season_start_year"] = pd.to_numeric(b5["Year"], errors="coerce").astype("Int64")

    # Strip '(Sat)' and '(W1)' tokens so all 44,269 dates parse cleanly
    clean_date_str = b5["Date"].astype(str).str.replace(r"\([^)]*\)", "", regex=True).str.strip()
    b5["match_date"] = pd.to_datetime(clean_date_str, format="mixed", errors="coerce", utc=True).dt.as_unit("us")

    # Restrict strictly to 2002-2004 where canonical had historical deficits
    b5_target = b5[b5["season_start_year"].isin([2002, 2003, 2004])].copy()

    # Build lookup of existing (league, season) canonical teams to assist fuzzy resolution if needed
    def resolve_b5_team(raw_name: str, ccode: str) -> str | None:
        raw_s = str(raw_name).strip()
        cmap = country_aliases.get(ccode, {})
        if raw_s in cmap:
            return cmap[raw_s]
        n_raw = norm_nfkd(raw_s)
        bridged = BIG5_TEAM_BRIDGE.get(n_raw)
        if bridged:
            if bridged in cmap:
                return cmap[bridged]
            nb = normalize_text(bridged)
            for k, v in cmap.items():
                if normalize_text(k) == nb:
                    return v
        # Fallback: normalized match against country alias keys
        norm_cmap = {normalize_text(k): v for k, v in cmap.items()}
        if normalize_text(raw_s) in norm_cmap:
            return norm_cmap[normalize_text(raw_s)]
        # Strip common club suffixes/prefixes
        stripped = re.sub(r"\b(fc|afc|cf|ud|cd|ca|rc|rcd|ac|as|ss|uc|us|sc|sv|vfl|vfb|tsv|fsv|bsc|osc|hsc|ogc|aj|ea|es|cs|bc|acf|acr|ssd|asd|1)\b", " ", n_raw)
        stripped = re.sub(r"\s+", " ", stripped).strip()
        if stripped in norm_cmap:
            return norm_cmap[stripped]
        return None

    b5_target["home_team_id"] = [
        resolve_b5_team(t, c) for t, c in zip(b5_target["Team 1"], b5_target["country_code"])
    ]
    b5_target["away_team_id"] = [
        resolve_b5_team(t, c) for t, c in zip(b5_target["Team 2"], b5_target["country_code"])
    ]

    unresolved_teams = int(b5_target["home_team_id"].isna().sum() + b5_target["away_team_id"].isna().sum())
    b5_valid = b5_target.dropna(subset=["home_team_id", "away_team_id", "match_date"]).copy()

    # Existing keys in matches_canonical for 2002-2004 Top-5 EU
    mc_sub = mc[(mc["league_code"].isin(TOP5_LEAGUES)) & (mc["season_start_year"].isin([2002, 2003, 2004]))]
    existing_keys = set(
        zip(
            mc_sub["league_code"].astype(str),
            mc_sub["season_start_year"].astype(int),
            mc_sub["home_team_id"].astype(str),
            mc_sub["away_team_id"].astype(str),
        )
    )

    b5_keys = list(
        zip(
            b5_valid["league_code"].astype(str),
            b5_valid["season_start_year"].astype(int),
            b5_valid["home_team_id"].astype(str),
            b5_valid["away_team_id"].astype(str),
        )
    )
    missing_mask = [k not in existing_keys for k in b5_keys]
    b5_missing = b5_valid.loc[missing_mask].copy()

    # Deduplicate within Big Five itself on (league, season, home, away)
    b5_missing = b5_missing.drop_duplicates(
        subset=["league_code", "season_start_year", "home_team_id", "away_team_id"]
    ).copy()

    # Construct rows matching matches_canonical schema
    hg = pd.to_numeric(b5_missing["FT Team 1"], errors="coerce").fillna(0).astype("int16")
    ag = pd.to_numeric(b5_missing["FT Team 2"], errors="coerce").fillna(0).astype("int16")
    hthg = pd.to_numeric(b5_missing["HT Team 1"], errors="coerce").astype("float32")
    htag = pd.to_numeric(b5_missing["HT Team 2"], errors="coerce").astype("float32")
    ftr = np.where(hg > ag, "H", np.where(hg < ag, "A", "D"))
    htr = np.where(hthg.isna() | htag.isna(), None, np.where(hthg > htag, "H", np.where(hthg < htag, "A", "D")))

    date_yyyymmdd = b5_missing["match_date"].dt.strftime("%Y%m%d")
    new_match_ids = (
        b5_missing["league_code"].astype(str)
        + "_"
        + date_yyyymmdd
        + "_"
        + b5_missing["home_team_id"].astype(str)
        + "_"
        + b5_missing["away_team_id"].astype(str)
    )

    new_rows = pd.DataFrame(index=b5_missing.index)
    for col in mc.columns:
        new_rows[col] = np.nan

    new_rows["source_group"] = "big_five_backfill"
    new_rows["league_code"] = b5_missing["league_code"].astype(str)
    new_rows["country_code"] = b5_missing["country_code"].astype(str)
    new_rows["season_start_year"] = b5_missing["season_start_year"].astype("int16")
    new_rows["is_top5_eu"] = True
    new_rows["match_date"] = b5_missing["match_date"]
    new_rows["kickoff_time"] = None
    new_rows["home_team_id"] = b5_missing["home_team_id"].astype(str)
    new_rows["away_team_id"] = b5_missing["away_team_id"].astype(str)
    new_rows["home_team_name"] = b5_missing["home_team_id"].map(tid_to_canon_name).fillna(b5_missing["Team 1"].str.strip())
    new_rows["away_team_name"] = b5_missing["away_team_id"].map(tid_to_canon_name).fillna(b5_missing["Team 2"].str.strip())
    new_rows["home_goals"] = hg
    new_rows["away_goals"] = ag
    new_rows["ftr"] = ftr
    new_rows["hthg"] = hthg
    new_rows["htag"] = htag
    new_rows["htr"] = htr
    new_rows["match_id"] = new_match_ids
    new_rows["xg_totals_unreliable"] = False
    new_rows["has_xg"] = False

    # Exclude any match_id collision just in case
    existing_mids = set(mc["match_id"].astype(str))
    new_rows = new_rows[~new_rows["match_id"].isin(existing_mids)].copy()

    # Align dtypes cleanly before concat
    for col in mc.columns:
        if pd.api.types.is_bool_dtype(mc[col]):
            new_rows[col] = new_rows[col].fillna(False).astype(bool)
        elif str(mc[col].dtype) in ("Int64", "int64"):
            if col == "understat_id":
                new_rows[col] = pd.Series(pd.NA, index=new_rows.index, dtype="Int64")
        elif str(mc[col].dtype) == "int16":
            new_rows[col] = new_rows[col].astype("int16")

    inserted_by_ls = (
        new_rows.groupby(["league_code", "season_start_year"]).size().reset_index(name="added").to_dict(orient="records")
    )

    combined = pd.concat([mc, new_rows], ignore_index=True)

    # Re-run strictly sequential anti-leakage Elo engine on full 1993-2026 history
    combined_elo, _ = run_elo_engine(combined)

    # Preserve float64 for simplex probability columns so atol=1e-6 tests pass
    prob_float64_cols = {
        c for c in combined_elo.columns if c.startswith(("prob_", "overround_", "sharp_move_", "public_bias_", "elo_prob_"))
    }
    mc_mb = save_compact_parquet(combined_elo, mc_path, preserve_float64_cols=prob_float64_cols)

    return {
        "orig_rows_before_run": int(orig_rows),
        "base_rows_pre_backfill": int(base_rows),
        "big5_unresolved_teams_2002_2004": unresolved_teams,
        "backfilled_rows_inserted": int(len(new_rows)),
        "final_matches_canonical_rows": int(len(combined_elo)),
        "matches_canonical_size_mb": mc_mb,
        "inserted_by_league_season": inserted_by_ls,
    }


# ---------------------------------------------------------------------------
# STEP 1C: Master Player Crosswalk (dim_players.parquet, Conflicts C1, C5, C6, C11)
# ---------------------------------------------------------------------------
def build_dim_players_and_clean_tm() -> dict[str, Any]:
    """Unify Understat, Transfermarkt, EPL 1992-2024, and FBRef into dim_players.parquet."""
    tm_dir = BASE_DIR / "Football Data from Transfermarkt"
    us_dir = BASE_DIR / "UNDERSTAT 2014-2023"
    epl_dir = BASE_DIR / "Historico de Premier League 1992–2024" / "DATA_CSV"
    fbref_dir = BASE_DIR / "Teams and players stats from FBRef" / "2023-2024"

    # 1. Clean Transfermarkt transfers.csv (Conflict C6: discard 58 future transfers > 2026)
    tr_raw = pd.read_csv(tm_dir / "transfers.csv", encoding="utf-8-sig", low_memory=False)
    tr_dt = pd.to_datetime(tr_raw["transfer_date"], errors="coerce")
    future_mask = tr_dt > pd.Timestamp("2026-12-31")
    future_discarded = int(future_mask.sum())
    tr_clean = tr_raw.loc[~future_mask].copy()
    tr_clean["transfer_date"] = tr_dt.loc[~future_mask]
    tr_clean["transfer_year"] = tr_clean["transfer_date"].dt.year.astype("Int16")
    tr_clean["season_start_year"] = np.where(
        tr_clean["transfer_date"].dt.month >= 7,
        tr_clean["transfer_date"].dt.year,
        tr_clean["transfer_date"].dt.year - 1,
    ).astype("int16")
    # Also enforce season_start_year <= 2026
    extra_future = int((tr_clean["season_start_year"] > 2026).sum())
    tr_clean = tr_clean[tr_clean["season_start_year"] <= 2026].copy()
    tr_clean.to_parquet(INTERIM_DIR / "tm_transfers_clean.parquet", index=False, compression="zstd")

    # 2. Load Transfermarkt players.csv (50,149 players) & fix SC1 -> SC0
    tm_p = pd.read_csv(
        tm_dir / "players.csv",
        encoding="utf-8-sig",
        usecols=[
            "player_id",
            "name",
            "last_season",
            "country_of_citizenship",
            "date_of_birth",
            "position",
            "foot",
            "height_in_cm",
            "current_club_domestic_competition_id",
            "current_club_name",
            "market_value_in_eur",
            "highest_market_value_in_eur",
        ],
        low_memory=False,
    )
    tm_p["tm_player_id"] = pd.to_numeric(tm_p["player_id"], errors="coerce").astype("Int32")
    tm_p["norm_name"] = tm_p["name"].map(norm_nfkd)
    tm_p["birth_year"] = pd.to_datetime(tm_p["date_of_birth"], errors="coerce").dt.year.astype("Int16")
    tm_p["primary_position"] = tm_p["position"].map(map_primary_position_4)
    tm_p["preferred_foot"] = tm_p["foot"].fillna("").astype(str).str.strip().str.lower().replace({"": None})
    tm_p["height_cm"] = pd.to_numeric(tm_p["height_in_cm"], errors="coerce").astype("float32")
    tm_p["current_market_value_eur"] = pd.to_numeric(tm_p["market_value_in_eur"], errors="coerce").astype("float32")
    tm_p["peak_market_value_eur"] = pd.to_numeric(tm_p["highest_market_value_in_eur"], errors="coerce").astype("float32")
    tm_p["tm_league_code"] = tm_p["current_club_domestic_competition_id"].map(TM_COMP_TO_CANONICAL)
    sc1_fixed_count = int((tm_p["current_club_domestic_competition_id"] == "SC1").sum())

    # Build TM player -> club names set from transfers + current_club_name for homonym disambiguation
    tm_clubs_by_pid: dict[int, set[str]] = defaultdict(set)
    for pid, cname in zip(tm_p["tm_player_id"].dropna().astype(int), tm_p["current_club_name"].fillna("")):
        nc = norm_nfkd(cname)
        if nc:
            tm_clubs_by_pid[pid].add(nc)
    for pid, fc, tc in zip(
        pd.to_numeric(tr_clean["player_id"], errors="coerce").fillna(-1).astype(int),
        tr_clean["from_club_name"].fillna(""),
        tr_clean["to_club_name"].fillna(""),
    ):
        if pid > 0:
            nf, nt = norm_nfkd(fc), norm_nfkd(tc)
            if nf:
                tm_clubs_by_pid[pid].add(nf)
            if nt:
                tm_clubs_by_pid[pid].add(nt)

    # Index TM players by norm_name for fast homonym resolution
    tm_by_norm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in tm_p.itertuples(index=False):
        if row.norm_name:
            tm_by_norm[row.norm_name].append({
                "tm_player_id": int(row.tm_player_id),
                "name": str(row.name),
                "birth_year": int(row.birth_year) if pd.notna(row.birth_year) else None,
                "last_season": int(row.last_season) if pd.notna(row.last_season) else 0,
                "peak_mv": float(row.peak_market_value_eur) if pd.notna(row.peak_market_value_eur) else 0.0,
                "clubs": tm_clubs_by_pid.get(int(row.tm_player_id), set()),
            })

    def disambiguate_tm(
        n_name: str,
        target_clubs: set[str] | None = None,
        target_birth_year: int | None = None,
        target_max_season: int | None = None,
    ) -> int | None:
        cands = tm_by_norm.get(n_name)
        if not cands:
            return None
        if len(cands) == 1:
            c0 = cands[0]
            if target_birth_year is not None and c0["birth_year"] is not None:
                if abs(c0["birth_year"] - target_birth_year) > 2:
                    return None
            return c0["tm_player_id"]

        # Homonym resolution: score by birth_year exact/near, club token overlap, season recency, peak MV
        best_score = -1e9
        best_id: int | None = None
        t_tokens = set()
        if target_clubs:
            for cl in target_clubs:
                t_tokens.update(tok for tok in cl.split() if len(tok) >= 4)

        for c in cands:
            score = 0.0
            if target_birth_year is not None and c["birth_year"] is not None:
                diff_y = abs(c["birth_year"] - target_birth_year)
                if diff_y == 0:
                    score += 100.0
                elif diff_y == 1:
                    score += 60.0
                elif diff_y <= 2:
                    score += 20.0
                else:
                    score -= 100.0
            if t_tokens and c["clubs"]:
                c_tokens = set()
                for cl in c["clubs"]:
                    c_tokens.update(tok for tok in cl.split() if len(tok) >= 4)
                overlap = len(t_tokens & c_tokens)
                score += 25.0 * min(overlap, 3)
            if target_max_season is not None and c["last_season"] > 0:
                if abs(c["last_season"] - target_max_season) <= 3:
                    score += 10.0
            score += min(c["peak_mv"] / 1e8, 5.0)
            if score > best_score:
                best_score = score
                best_id = c["tm_player_id"]
        return best_id

    # 3. Load Understat players (player_career_360 2017-2025 + UNDERSTAT 2014-2023 Top-5 + RFPL)
    pc360 = pd.read_parquet(
        PROCESSED_DIR / "player_career_360.parquet",
        columns=["player_id", "player", "primary_position", "last_team_name", "last_season"],
    )
    us_players_map: dict[int, dict[str, Any]] = {}
    for row in pc360.itertuples(index=False):
        pid = int(row.player_id)
        us_players_map[pid] = {
            "understat_player_id": pid,
            "player_name": str(row.player),
            "norm_name": norm_nfkd(row.player),
            "primary_position": map_primary_position_4(row.primary_position),
            "clubs": {norm_nfkd(row.last_team_name)} if pd.notna(row.last_team_name) else set(),
            "max_season": int(row.last_season) if pd.notna(row.last_season) else 2024,
            "in_top5": True,
        }

    for ldir in sorted([d for d in us_dir.iterdir() if d.is_dir()]):
        pcsv = ldir / "player.csv"
        if not pcsv.exists():
            continue
        dfp = pd.read_csv(pcsv, encoding="utf-8-sig", low_memory=False)
        dfp["year_num"] = pd.to_numeric(dfp["year"], errors="coerce")
        dfp = dfp[dfp["year_num"] <= 2023]
        is_top5_dir = ldir.name != "RFPL"
        for row in dfp.itertuples(index=False):
            pid = int(row.id)
            t_set = {norm_nfkd(x) for x in str(row.team_title).split(",") if norm_nfkd(x)}
            if pid not in us_players_map:
                us_players_map[pid] = {
                    "understat_player_id": pid,
                    "player_name": str(row.player_name),
                    "norm_name": norm_nfkd(row.player_name),
                    "primary_position": map_primary_position_4(row.position),
                    "clubs": t_set,
                    "max_season": int(row.year_num),
                    "in_top5": is_top5_dir,
                }
            else:
                us_players_map[pid]["clubs"].update(t_set)
                us_players_map[pid]["max_season"] = max(us_players_map[pid]["max_season"], int(row.year_num))
                if is_top5_dir:
                    us_players_map[pid]["in_top5"] = True

    # Link Understat -> Transfermarkt
    us_to_tm: dict[int, int] = {}
    tm_to_us: dict[int, int] = {}
    homonyms_resolved_us = 0
    for pid, uinfo in us_players_map.items():
        nn = uinfo["norm_name"]
        if len(tm_by_norm.get(nn, [])) > 1:
            homonyms_resolved_us += 1
        tmid = disambiguate_tm(nn, target_clubs=uinfo["clubs"], target_max_season=uinfo["max_season"])
        if tmid is not None and tmid not in tm_to_us:
            us_to_tm[pid] = tmid
            tm_to_us[tmid] = pid

    # 4. Load Historico de Premier League 1992-2024 (6,807 IDs)
    epl_records: dict[int, dict[str, Any]] = {}
    for cf in sorted(epl_dir.rglob("*.csv")):
        try:
            dfe = pd.read_csv(cf, encoding="utf-8-sig", dtype=str)
        except Exception:
            continue
        if "id" not in dfe.columns or "name" not in dfe.columns:
            continue
        for row in dfe.itertuples(index=False):
            eid_str = getattr(row, "id", None)
            if pd.isna(eid_str):
                continue
            try:
                eid = int(float(eid_str))
            except ValueError:
                continue
            if eid not in epl_records:
                dob = pd.to_datetime(getattr(row, "dateOfBirth", None), errors="coerce", format="mixed")
                ht_raw = str(getattr(row, "height", "") or "")
                ht_m = re.search(r"(\d[\.,]\d+)", ht_raw)
                ht_cm = float(ht_m.group(1).replace(",", ".")) * 100.0 if ht_m else np.nan
                if pd.notna(ht_cm) and ht_cm < 120:
                    ht_cm = np.nan
                epl_records[eid] = {
                    "epl_hist_id": eid,
                    "player_name": str(getattr(row, "name", "")).strip(),
                    "norm_name": norm_nfkd(getattr(row, "name", "")),
                    "birth_year": int(dob.year) if pd.notna(dob) else None,
                    "nationality": str(getattr(row, "nationality", "")).strip() or None,
                    "primary_position": map_primary_position_4(getattr(row, "position", None)),
                    "preferred_foot": str(getattr(row, "foot", "") or "").strip().lower() or None,
                    "height_cm": ht_cm,
                }

    # 5. Load FBRef 2023-2024 players (Conflict C5: skip duplicate 'Wolverhampton' folder & Squad/Opponent Totals)
    fbref_players: list[dict[str, Any]] = []
    for ldir in sorted([d for d in fbref_dir.iterdir() if d.is_dir()]):
        for cdir in sorted([d for d in ldir.iterdir() if d.is_dir()]):
            if ldir.name == "EPL" and cdir.name == "Wolverhampton":
                continue  # Exact duplicate of Wolverhampton Wanderers
            pcsv = cdir / "players.csv"
            if not pcsv.exists():
                continue
            dff = pd.read_csv(pcsv, encoding="utf-8-sig", dtype=str)
            if "Player" not in dff.columns:
                continue
            dff = dff[~dff["Player"].astype(str).str.contains("Squad Total|Opponent Total|^Player$", case=False, na=True)]
            for row in dff.itertuples(index=False):
                pname = str(getattr(row, "Player", "")).strip()
                nn = norm_nfkd(pname)
                if not nn:
                    continue
                age_raw = str(getattr(row, "Age", "") or "")
                age_m = re.match(r"^(\d+)", age_raw)
                byear = (2023 - int(age_m.group(1))) if age_m else None
                nat_raw = str(getattr(row, "Nation", "") or "").strip()
                nat_parts = nat_raw.split()
                nat = nat_parts[-1] if nat_parts else None
                fbref_players.append({
                    "fbref_name": pname,
                    "norm_name": nn,
                    "birth_year": byear,
                    "nationality": nat,
                    "primary_position": map_primary_position_4(getattr(row, "Pos", None)),
                    "club": norm_nfkd(cdir.name),
                })

    # Deduplicate FBRef players by (norm_name, birth_year)
    fb_by_key: dict[tuple[str, int | None], dict[str, Any]] = {}
    for rec in fbref_players:
        k = (rec["norm_name"], rec["birth_year"])
        if k not in fb_by_key:
            fb_by_key[k] = {**rec, "clubs": {rec["club"]}}
        else:
            fb_by_key[k]["clubs"].add(rec["club"])

    # Link FBRef -> Transfermarkt & Understat
    tm_to_fbref: dict[int, str] = {}
    us_to_fbref: dict[int, str] = {}
    us_by_norm: dict[str, list[int]] = defaultdict(list)
    for pid, uinfo in us_players_map.items():
        us_by_norm[uinfo["norm_name"]].append(pid)

    fbref_unmatched: list[dict[str, Any]] = []
    for rec in fb_by_key.values():
        tmid = disambiguate_tm(
            rec["norm_name"],
            target_clubs=rec["clubs"],
            target_birth_year=rec["birth_year"],
            target_max_season=2023,
        )
        matched_any = False
        if tmid is not None:
            tm_to_fbref.setdefault(tmid, rec["fbref_name"])
            matched_any = True
            if tmid in tm_to_us:
                us_to_fbref.setdefault(tm_to_us[tmid], rec["fbref_name"])
        us_cands = us_by_norm.get(rec["norm_name"], [])
        if len(us_cands) == 1:
            us_to_fbref.setdefault(us_cands[0], rec["fbref_name"])
            matched_any = True
        if not matched_any:
            fbref_unmatched.append(rec)

    # 6. Assemble canonical dim_players.parquet
    tm_indexed = tm_p.set_index("tm_player_id").to_dict(orient="index")
    dim_rows: list[dict[str, Any]] = []
    used_tm_ids: set[int] = set()
    used_epl_ids: set[int] = set()

    # 6A. Start with all Transfermarkt players (primary demographic & market-value backbone)
    for tmid, trow in tm_indexed.items():
        tmid_int = int(tmid)
        used_tm_ids.add(tmid_int)
        us_id = tm_to_us.get(tmid_int)
        epl_match = epl_records.get(tmid_int)
        if epl_match is not None:
            used_epl_ids.add(tmid_int)
        fb_name = tm_to_fbref.get(tmid_int) or (us_to_fbref.get(us_id) if us_id else None)

        canon_pid = f"US_{us_id}" if us_id is not None else f"TM_{tmid_int}"
        dim_rows.append({
            "player_id": canon_pid,
            "understat_player_id": us_id,
            "tm_player_id": tmid_int,
            "epl_hist_id": tmid_int if epl_match is not None else None,
            "player_name": str(trow["name"]),
            "norm_name": str(trow["norm_name"]),
            "fbref_name": fb_name,
            "birth_year": int(trow["birth_year"]) if pd.notna(trow["birth_year"]) else (epl_match["birth_year"] if epl_match else None),
            "nationality": str(trow["country_of_citizenship"]) if pd.notna(trow["country_of_citizenship"]) else (epl_match["nationality"] if epl_match else None),
            "primary_position": str(trow["primary_position"]),
            "preferred_foot": trow["preferred_foot"] if trow["preferred_foot"] else (epl_match["preferred_foot"] if epl_match else None),
            "height_cm": float(trow["height_cm"]) if pd.notna(trow["height_cm"]) else (epl_match["height_cm"] if epl_match else np.nan),
            "peak_market_value_eur": float(trow["peak_market_value_eur"]) if pd.notna(trow["peak_market_value_eur"]) else np.nan,
            "current_market_value_eur": float(trow["current_market_value_eur"]) if pd.notna(trow["current_market_value_eur"]) else np.nan,
            "tm_league_code": trow["tm_league_code"] if pd.notna(trow["tm_league_code"]) else None,
            "in_understat": us_id is not None,
            "in_transfermarkt": True,
            "in_epl_hist": epl_match is not None,
            "in_fbref_2023": fb_name is not None,
        })

    # 6B. Add remaining Understat players not matched to TM
    for us_id, uinfo in us_players_map.items():
        if us_id in us_to_tm:
            continue
        fb_name = us_to_fbref.get(us_id)
        dim_rows.append({
            "player_id": f"US_{us_id}",
            "understat_player_id": us_id,
            "tm_player_id": None,
            "epl_hist_id": None,
            "player_name": uinfo["player_name"],
            "norm_name": uinfo["norm_name"],
            "fbref_name": fb_name,
            "birth_year": None,
            "nationality": None,
            "primary_position": uinfo["primary_position"],
            "preferred_foot": None,
            "height_cm": np.nan,
            "peak_market_value_eur": np.nan,
            "current_market_value_eur": np.nan,
            "tm_league_code": None,
            "in_understat": True,
            "in_transfermarkt": False,
            "in_epl_hist": False,
            "in_fbref_2023": fb_name is not None,
        })

    # 6C. Add remaining historical EPL 1992-2024 players not in TM
    for eid, einfo in epl_records.items():
        if eid in used_epl_ids:
            continue
        dim_rows.append({
            "player_id": f"EPL_{eid}",
            "understat_player_id": None,
            "tm_player_id": None,
            "epl_hist_id": eid,
            "player_name": einfo["player_name"],
            "norm_name": einfo["norm_name"],
            "fbref_name": None,
            "birth_year": einfo["birth_year"],
            "nationality": einfo["nationality"],
            "primary_position": einfo["primary_position"],
            "preferred_foot": einfo["preferred_foot"],
            "height_cm": einfo["height_cm"],
            "peak_market_value_eur": np.nan,
            "current_market_value_eur": np.nan,
            "tm_league_code": "E0",
            "in_understat": False,
            "in_transfermarkt": False,
            "in_epl_hist": True,
            "in_fbref_2023": False,
        })

    # 6D. Add remaining FBRef 2023-2024 players (e.g., Segunda Division / Brasil Serie A not in TM)
    for idx, frec in enumerate(fbref_unmatched, start=1):
        dim_rows.append({
            "player_id": f"FB_{idx}",
            "understat_player_id": None,
            "tm_player_id": None,
            "epl_hist_id": None,
            "player_name": frec["fbref_name"],
            "norm_name": frec["norm_name"],
            "fbref_name": frec["fbref_name"],
            "birth_year": frec["birth_year"],
            "nationality": frec["nationality"],
            "primary_position": frec["primary_position"],
            "preferred_foot": None,
            "height_cm": np.nan,
            "peak_market_value_eur": np.nan,
            "current_market_value_eur": np.nan,
            "tm_league_code": None,
            "in_understat": False,
            "in_transfermarkt": False,
            "in_epl_hist": False,
            "in_fbref_2023": True,
        })

    dim_df = pd.DataFrame(dim_rows)
    dim_df["understat_player_id"] = pd.to_numeric(dim_df["understat_player_id"], errors="coerce").astype("Int32")
    dim_df["tm_player_id"] = pd.to_numeric(dim_df["tm_player_id"], errors="coerce").astype("Int32")
    dim_df["epl_hist_id"] = pd.to_numeric(dim_df["epl_hist_id"], errors="coerce").astype("Int32")
    dim_df["birth_year"] = pd.to_numeric(dim_df["birth_year"], errors="coerce").astype("Int16")

    # Sanity assertion: NO SC1 Scottish Championship collision in tm_league_code
    assert "SC1" not in set(dim_df["tm_league_code"].dropna().unique()), "SC1 collision leaked into dim_players!"

    dim_path = PROCESSED_DIR / "dim_players.parquet"
    dim_mb = save_compact_parquet(dim_df, dim_path)

    return {
        "dim_players_rows": int(len(dim_df)),
        "dim_players_size_mb": dim_mb,
        "understat_players_total": int(dim_df["in_understat"].sum()),
        "understat_linked_to_tm": int((dim_df["in_understat"] & dim_df["in_transfermarkt"]).sum()),
        "understat_link_pct": round(
            float((dim_df["in_understat"] & dim_df["in_transfermarkt"]).sum()) / max(int(dim_df["in_understat"].sum()), 1) * 100.0,
            2,
        ),
        "epl_hist_total": int(dim_df["in_epl_hist"].sum()),
        "epl_hist_linked_to_tm": int((dim_df["in_epl_hist"] & dim_df["in_transfermarkt"]).sum()),
        "fbref_2023_linked_total": int(dim_df["in_fbref_2023"].sum()),
        "homonym_understat_candidates_resolved": homonyms_resolved_us,
        "tm_sc1_remapped_to_sc0_players": sc1_fixed_count,
        "tm_future_transfers_discarded": future_discarded + extra_future,
        "primary_position_distribution": dim_df["primary_position"].value_counts().to_dict(),
    }


def main() -> None:
    t0 = time.perf_counter()
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    _, opta_metrics = build_complete_opta_catalog()
    canonical_metrics = repair_matches_canonical_with_big_five()
    dim_metrics = build_dim_players_and_clean_tm()

    summary = {
        "step": "phase10_step1_lakehouse_v3",
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "opta_imputation": opta_metrics,
        "matches_canonical_repair": canonical_metrics,
        "dim_players": dim_metrics,
    }
    out_path = INTERIM_DIR / "phase10_step1_metrics.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Phase 10 Step 1 complete in {summary['elapsed_seconds']}s -> {out_path.relative_to(PROJECT_ROOT)}")
    print(f"matches_canonical={canonical_metrics['final_matches_canonical_rows']} (+{canonical_metrics['backfilled_rows_inserted']} rows, {canonical_metrics['matches_canonical_size_mb']} MB)")
    print(f"dim_players={dim_metrics['dim_players_rows']} rows ({dim_metrics['dim_players_size_mb']} MB, Understat->TM {dim_metrics['understat_link_pct']}%)")


if __name__ == "__main__":
    main()
