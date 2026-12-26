"""Canonical Match Ingestion, Market Devigging & xGTables Enrichment.

Produces:
- data/processed/matches_canonical.parquet
- data/processed/team_xg_logs.parquet
- data/processed/player_appearances_top5.parquet
- data/interim/canonical_build_metrics.json
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd


from src.ingestion.paths import INTERIM_DIR, PROCESSED_DIR, PROJECT_ROOT, RAW_DIR, resolve_matches_canonical_path

TOP5_EU_LEAGUES = {"E0", "D1", "SP1", "I1", "F1"}
PINNACLE_DEPRECATION_UTC = pd.Timestamp("2025-07-23", tz="UTC")

FD_TO_XG_LEAGUE = {
    "E0": "epl",
    "D1": "bundesliga",
    "SP1": "la-liga",
    "I1": "serie-a",
    "F1": "ligue-1",
}


def load_alias_config() -> dict[str, Any]:
    aliases_path = INTERIM_DIR / "team_aliases.json"
    return json.loads(aliases_path.read_text(encoding="utf-8"))


def read_csv_auto(path: Path) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return pd.read_csv(
                path, encoding=enc, dtype=str, keep_default_na=True, on_bad_lines="skip", low_memory=False
            )
        except UnicodeDecodeError:
            continue
    return pd.read_csv(
        path, encoding="latin-1", dtype=str, keep_default_na=True, on_bad_lines="skip", low_memory=False
    )


def resolve_team_series(series: pd.Series, country: str, alias_map: dict[str, dict[str, str]]) -> pd.Series:
    cmap = alias_map.get(country, {})
    cleaned = series.astype(str).str.strip()
    mapped = cleaned.map(cmap)
    missing_mask = mapped.isna()
    if missing_mask.any():
        # Normalized fallback
        from src.ingestion.entity_resolution import normalize_text
        norm_mapped = cleaned[missing_mask].map(lambda x: cmap.get(normalize_text(x)))
        mapped = mapped.where(~missing_mask, norm_mapped)
    return mapped


def devig_3way(
    df: pd.DataFrame,
    c_h: str,
    c_d: str,
    c_a: str,
) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Compute multiplicative devigged 1X2 probabilities (sum == 1.0) and overround."""
    n = len(df)
    nan_s = pd.Series(np.nan, index=df.index, dtype="float64")
    if c_h not in df.columns or c_d not in df.columns or c_a not in df.columns:
        return nan_s, nan_s, nan_s, nan_s

    oh = pd.to_numeric(df[c_h], errors="coerce").astype("float64")
    od = pd.to_numeric(df[c_d], errors="coerce").astype("float64")
    oa = pd.to_numeric(df[c_a], errors="coerce").astype("float64")

    valid = (oh > 1.0) & (od > 1.0) & (oa > 1.0)
    ih = np.where(valid, 1.0 / oh, np.nan)
    id_ = np.where(valid, 1.0 / od, np.nan)
    ia = np.where(valid, 1.0 / oa, np.nan)
    overround = ih + id_ + ia
    valid = valid & (overround > 0)

    ph = pd.Series(np.where(valid, ih / overround, np.nan), index=df.index, dtype="float64")
    pd_ = pd.Series(np.where(valid, id_ / overround, np.nan), index=df.index, dtype="float64")
    pa = pd.Series(np.where(valid, ia / overround, np.nan), index=df.index, dtype="float64")
    ov = pd.Series(np.where(valid, overround, np.nan), index=df.index, dtype="float64")
    return ph, pd_, pa, ov


def devig_2way(df: pd.DataFrame, c_over: str, c_under: str) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Compute multiplicative devigged 2-way probabilities (sum == 1.0) and overround."""
    nan_s = pd.Series(np.nan, index=df.index, dtype="float64")
    if c_over not in df.columns or c_under not in df.columns:
        return nan_s, nan_s, nan_s

    oo = pd.to_numeric(df[c_over], errors="coerce").astype("float64")
    ou = pd.to_numeric(df[c_under], errors="coerce").astype("float64")
    valid = (oo > 1.0) & (ou > 1.0)
    io = np.where(valid, 1.0 / oo, np.nan)
    iu = np.where(valid, 1.0 / ou, np.nan)
    overround = io + iu
    valid = valid & (overround > 0)

    po = pd.Series(np.where(valid, io / overround, np.nan), index=df.index, dtype="float64")
    pu = pd.Series(np.where(valid, iu / overround, np.nan), index=df.index, dtype="float64")
    ov = pd.Series(np.where(valid, overround, np.nan), index=df.index, dtype="float64")
    return po, pu, ov


def num_col(df: pd.DataFrame, col: str, dtype: str = "float32") -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").astype(dtype)
    return pd.Series(np.nan, index=df.index, dtype=dtype)


def str_col(df: pd.DataFrame, col: str) -> pd.Series:
    if col in df.columns:
        s = df[col].astype("string").str.strip()
        return s.where(s != "", pd.NA)
    return pd.Series(pd.NA, index=df.index, dtype="string")


def extract_odds_features(df: pd.DataFrame, match_dates: pd.Series | None = None) -> pd.DataFrame:
    """Extract closing/opening 1X2, line movement, public bias, and O/U 2.5 devigged probs.

    Post-2025-07-23 rule (Football-Data): ignore Pinnacle as benchmark and use Avg / BFE / Max.
    """
    out = pd.DataFrame(index=df.index)

    if match_dates is not None:
        dt_utc = pd.to_datetime(match_dates, utc=True, errors="coerce")
        post_pinnacle = dt_utc >= PINNACLE_DEPRECATION_UTC
    else:
        post_pinnacle = pd.Series(False, index=df.index, dtype=bool)

    # 1) Closing 1X2
    p_ch, p_cd, p_ca, p_cov = devig_3way(df, "PSCH", "PSCD", "PSCA")
    a_ch, a_cd, a_ca, a_cov = devig_3way(df, "AvgCH", "AvgCD", "AvgCA")
    bfe_ch, bfe_cd, bfe_ca, bfe_cov = devig_3way(df, "BFECH", "BFECD", "BFECA")
    mx_ch, mx_cd, mx_ca, mx_cov = devig_3way(df, "MaxCH", "MaxCD", "MaxCA")
    b_ch, b_cd, b_ca, b_cov = devig_3way(df, "B365CH", "B365CD", "B365CA")

    # Mask Pinnacle post-2025-07-23
    p_ch_eff = p_ch.where(~post_pinnacle, np.nan)
    p_cd_eff = p_cd.where(~post_pinnacle, np.nan)
    p_ca_eff = p_ca.where(~post_pinnacle, np.nan)
    p_cov_eff = p_cov.where(~post_pinnacle, np.nan)

    has_p = p_ch_eff.notna()
    has_a = (~has_p) & a_ch.notna()
    has_bfe = (~has_p) & (~has_a) & bfe_ch.notna()
    has_mx = (~has_p) & (~has_a) & (~has_bfe) & mx_ch.notna()
    has_b = (~has_p) & (~has_a) & (~has_bfe) & (~has_mx) & b_ch.notna()

    out["prob_close_H"] = p_ch_eff.fillna(a_ch).fillna(bfe_ch).fillna(mx_ch).fillna(b_ch)
    out["prob_close_D"] = p_cd_eff.fillna(a_cd).fillna(bfe_cd).fillna(mx_cd).fillna(b_cd)
    out["prob_close_A"] = p_ca_eff.fillna(a_ca).fillna(bfe_ca).fillna(mx_ca).fillna(b_ca)
    out["overround_close"] = p_cov_eff.fillna(a_cov).fillna(bfe_cov).fillna(mx_cov).fillna(b_cov)
    out["odds_source_close"] = pd.Series(
        np.select(
            [has_p, has_a, has_bfe, has_mx, has_b],
            ["pinnacle_close", "market_avg_close", "bfe_close", "market_max_close", "bet365_close"],
            default=None,
        ),
        index=df.index,
        dtype="string",
    )

    # 2) Opening 1X2 & Sharp Line Movement (use BFE/Avg post-2025-07-23 instead of Pinnacle)
    o_ph, o_pd, o_pa, o_ov = devig_3way(df, "PSH", "PSD", "PSA")
    o_bfeh, o_bfed, o_bfea, o_bfeov = devig_3way(df, "BFEH", "BFED", "BFEA")
    avg_oh, avg_od, avg_oa, avg_oov = devig_3way(df, "AvgH", "AvgD", "AvgA")
    mx_oh, mx_od, mx_oa, mx_oov = devig_3way(df, "MaxH", "MaxD", "MaxA")
    bb_oh, bb_od, bb_oa, _ = devig_3way(df, "BbAvH", "BbAvD", "BbAvA")

    o_sharp_h = o_ph.where(~post_pinnacle, o_bfeh.fillna(avg_oh).fillna(mx_oh))
    o_sharp_d = o_pd.where(~post_pinnacle, o_bfed.fillna(avg_od).fillna(mx_od))
    o_sharp_a = o_pa.where(~post_pinnacle, o_bfea.fillna(avg_oa).fillna(mx_oa))
    o_sharp_ov = o_ov.where(~post_pinnacle, o_bfeov.fillna(avg_oov).fillna(mx_oov))

    out["prob_open_H"] = o_sharp_h
    out["prob_open_D"] = o_sharp_d
    out["prob_open_A"] = o_sharp_a
    out["overround_open"] = o_sharp_ov

    both_p = p_ch_eff.notna() & o_sharp_h.notna()
    out["sharp_move_H"] = np.where(both_p, p_ch_eff - o_sharp_h, out["prob_close_H"] - o_sharp_h)
    out["sharp_move_D"] = np.where(both_p, p_cd_eff - o_sharp_d, out["prob_close_D"] - o_sharp_d)
    out["sharp_move_A"] = np.where(both_p, p_ca_eff - o_sharp_a, out["prob_close_A"] - o_sharp_a)

    # 3) Public vs Sharp Bias: Avg Open (AvgH or BbAvH) - Sharp Open
    mkt_open_h = avg_oh.fillna(bb_oh)
    mkt_open_d = avg_od.fillna(bb_od)
    mkt_open_a = avg_oa.fillna(bb_oa)

    out["prob_avg_open_H"] = mkt_open_h
    out["public_bias_H"] = mkt_open_h - o_sharp_h
    out["public_bias_D"] = mkt_open_d - o_sharp_d
    out["public_bias_A"] = mkt_open_a - o_sharp_a

    # 4) Over/Under 2.5 Closing (ignore Pinnacle post-2025-07-23 -> Avg / BFE / Max / B365)
    po_p, pu_p, ov_p = devig_2way(df, "PC>2.5", "PC<2.5")
    po_a, pu_a, ov_a = devig_2way(df, "AvgC>2.5", "AvgC<2.5")
    po_bfe, pu_bfe, ov_bfe = devig_2way(df, "BFEC>2.5", "BFEC<2.5")
    po_mx, pu_mx, ov_mx = devig_2way(df, "MaxC>2.5", "MaxC<2.5")
    po_b, pu_b, ov_b = devig_2way(df, "B365C>2.5", "B365C<2.5")

    po_p_eff = po_p.where(~post_pinnacle, np.nan)
    pu_p_eff = pu_p.where(~post_pinnacle, np.nan)
    ov_p_eff = ov_p.where(~post_pinnacle, np.nan)

    hp25 = po_p_eff.notna()
    ha25 = (~hp25) & po_a.notna()
    hbfe25 = (~hp25) & (~ha25) & po_bfe.notna()
    hmx25 = (~hp25) & (~ha25) & (~hbfe25) & po_mx.notna()
    hb25 = (~hp25) & (~ha25) & (~hbfe25) & (~hmx25) & po_b.notna()

    out["prob_over25_close"] = po_p_eff.fillna(po_a).fillna(po_bfe).fillna(po_mx).fillna(po_b)
    out["prob_under25_close"] = pu_p_eff.fillna(pu_a).fillna(pu_bfe).fillna(pu_mx).fillna(pu_b)
    out["overround_ou25_close"] = ov_p_eff.fillna(ov_a).fillna(ov_bfe).fillna(ov_mx).fillna(ov_b)
    out["odds_source_ou25"] = pd.Series(
        np.select(
            [hp25, ha25, hbfe25, hmx25, hb25],
            [
                "pinnacle_close_ou25",
                "market_avg_close_ou25",
                "bfe_close_ou25",
                "market_max_close_ou25",
                "bet365_close_ou25",
            ],
            default=None,
        ),
        index=df.index,
        dtype="string",
    )
    return out


def parse_season_year(val: Any, fallback_date: pd.Timestamp | None = None) -> int:
    s = str(val)
    m = re.match(r"^(\d{4})", s)
    if m:
        return int(m.group(1))
    if fallback_date is not None and pd.notna(fallback_date):
        return fallback_date.year if fallback_date.month >= 7 else fallback_date.year - 1
    return -1


def ingest_football_data(alias_cfg: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Ingest 711 EU CSVs + 16 sheets of new_leagues_data.xlsx into unified schema."""
    fd_dir = RAW_DIR / "Football-Data"
    alias_map = alias_cfg["country_alias_to_team_id"]
    div_to_country = alias_cfg["fd_div_to_country"]

    frames: list[pd.DataFrame] = []
    empty_rows_dropped = 0
    eu_raw_valid_rows = 0
    xlsx_raw_rows = 0

    # 1) European CSVs
    eu_dir = fd_dir / "ligas europeas"
    for csv_path in sorted(eu_dir.rglob("*.csv")):
        raw_df = read_csv_auto(csv_path)
        n_before = len(raw_df)
        df = raw_df.dropna(how="all").copy()
        empty_rows_dropped += n_before - len(df)
        if "HomeTeam" not in df.columns and "HT" in df.columns:
            df = df.rename(columns={"HT": "HomeTeam", "AT": "AwayTeam"})
        if df.empty or "HomeTeam" not in df.columns:
            continue

        eu_raw_valid_rows += len(df)
        div = (
            str(df["Div"].dropna().iloc[0]).strip()
            if "Div" in df.columns and not df["Div"].dropna().empty
            else csv_path.stem
        )
        country = div_to_country.get(div, div)
        season_year = parse_season_year(csv_path.parent.name)

        dates = pd.to_datetime(df["Date"], dayfirst=True, format="mixed", errors="coerce", utc=True).dt.as_unit("us")
        home_id = resolve_team_series(df["HomeTeam"], country, alias_map)
        away_id = resolve_team_series(df["AwayTeam"], country, alias_map)

        odds_df = extract_odds_features(df, match_dates=dates)
        part = pd.DataFrame({
            "source_group": "football_data_eu",
            "league_code": div,
            "country_code": country,
            "season_start_year": np.int16(season_year),
            "is_top5_eu": div in TOP5_EU_LEAGUES,
            "match_date": dates,
            "kickoff_time": str_col(df, "Time"),
            "home_team_id": home_id.astype("string"),
            "away_team_id": away_id.astype("string"),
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
        part = pd.concat([part, odds_df], axis=1)
        frames.append(part)

    # 2) Other leagues consolidated xlsx
    xlsx_path = fd_dir / "otra ligas" / "new_leagues_data.xlsx"
    if xlsx_path.exists():
        wb = openpyxl.load_workbook(xlsx_path, read_only=True, data_only=True)
        sheets = wb.sheetnames
        wb.close()
        for sheet in sheets:
            df = pd.read_excel(xlsx_path, sheet_name=sheet, dtype=str, engine="openpyxl").dropna(how="all")
            if df.empty or "Home" not in df.columns:
                continue
            xlsx_raw_rows += len(df)
            dates = pd.to_datetime(df["Date"], format="mixed", errors="coerce", utc=True).dt.as_unit("us")
            seasons = [
                parse_season_year(s_val, dt_val)
                for s_val, dt_val in zip(df["Season"].fillna(""), dates)
            ]
            home_id = resolve_team_series(df["Home"], sheet, alias_map)
            away_id = resolve_team_series(df["Away"], sheet, alias_map)
            odds_df = extract_odds_features(df, match_dates=dates)

            part = pd.DataFrame({
                "source_group": "football_data_other",
                "league_code": sheet,
                "country_code": sheet,
                "season_start_year": np.array(seasons, dtype=np.int16),
                "is_top5_eu": False,
                "match_date": dates,
                "kickoff_time": str_col(df, "Time"),
                "home_team_id": home_id.astype("string"),
                "away_team_id": away_id.astype("string"),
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
            part = pd.concat([part, odds_df], axis=1)
            frames.append(part)

    all_df = pd.concat(frames, ignore_index=True)

    # Filter incomplete/unplayed rows with null date, team_id, or goals
    incomplete_mask = (
        all_df["match_date"].isna()
        | all_df["home_team_id"].isna()
        | all_df["away_team_id"].isna()
        | all_df["home_goals"].isna()
        | all_df["away_goals"].isna()
    )
    dropped_incomplete = int(incomplete_mask.sum())
    all_df = all_df[~incomplete_mask].copy()

    all_df["home_goals"] = all_df["home_goals"].astype("int16")
    all_df["away_goals"] = all_df["away_goals"].astype("int16")
    # Ensure ftr consistency
    derived_ftr = np.where(
        all_df["home_goals"] > all_df["away_goals"], "H",
        np.where(all_df["home_goals"] < all_df["away_goals"], "A", "D"),
    )
    all_df["ftr"] = all_df["ftr"].fillna(pd.Series(derived_ftr, index=all_df.index)).astype("string")

    # Deterministic unique match_id
    ymd = all_df["match_date"].dt.strftime("%Y%m%d")
    all_df["match_id"] = (
        all_df["league_code"].astype(str)
        + "_" + ymd
        + "_" + all_df["home_team_id"].astype(str)
        + "_" + all_df["away_team_id"].astype(str)
    ).astype("string")

    before_dedup = len(all_df)
    all_df = all_df.sort_values(["match_date", "match_id"]).drop_duplicates(subset=["match_id"], keep="first")
    dropped_duplicates = before_dedup - len(all_df)

    stats = {
        "eu_raw_valid_rows": eu_raw_valid_rows,
        "xlsx_raw_rows": xlsx_raw_rows,
        "empty_rows_dropped": empty_rows_dropped,
        "dropped_incomplete_goals_or_date": dropped_incomplete,
        "dropped_duplicate_match_ids": dropped_duplicates,
        "canonical_matches_before_xg": int(len(all_df)),
    }
    return all_df.reset_index(drop=True), stats


def ingest_and_join_xgtables(
    matches_df: pd.DataFrame, alias_cfg: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load xgtables fixtures, team-match-logs, and appearances; enrich canonical matches."""
    xg_data_dir = RAW_DIR / "xgtables" / "data"
    alias_map = alias_cfg["country_alias_to_team_id"]
    xg_to_fd = alias_cfg["xg_league_to_fd_div"]

    fix_frames: list[pd.DataFrame] = []
    log_frames: list[pd.DataFrame] = []
    app_frames: list[pd.DataFrame] = []

    for ldir in sorted(p for p in xg_data_dir.iterdir() if p.is_dir()):
        league = ldir.name
        if league not in xg_to_fd:
            continue
        fd_div, country = xg_to_fd[league]
        for sdir in sorted(p for p in ldir.iterdir() if p.is_dir()):
            season_year = parse_season_year(sdir.name)
            fpath = sdir / "fixtures.csv"
            lpath = sdir / "details" / "team-match-logs.csv"
            apath = sdir / "appearances.csv"

            if fpath.exists():
                fdf = read_csv_auto(fpath).dropna(how="all")
                fdf["league_code"] = fd_div
                fdf["country_code"] = country
                fdf["season_start_year"] = np.int16(season_year)
                fix_frames.append(fdf)

            if lpath.exists():
                ldf = read_csv_auto(lpath).dropna(how="all")
                ldf["league_code"] = fd_div
                ldf["country_code"] = country
                ldf["season_start_year"] = np.int16(season_year)
                log_frames.append(ldf)

            if apath.exists():
                adf = read_csv_auto(apath).dropna(how="all")
                adf["league_code"] = fd_div
                adf["country_code"] = country
                adf["season_start_year"] = np.int16(season_year)
                app_frames.append(adf)

    fix_df = pd.concat(fix_frames, ignore_index=True)
    logs_df = pd.concat(log_frames, ignore_index=True)
    apps_df = pd.concat(app_frames, ignore_index=True)

    # Resolve team IDs on fixtures
    fix_df["xg_date"] = pd.to_datetime(fix_df["date"], format="mixed", errors="coerce", utc=True).dt.as_unit("us")
    fix_df["home_team_id"] = pd.Series(pd.NA, index=fix_df.index, dtype="string")
    fix_df["away_team_id"] = pd.Series(pd.NA, index=fix_df.index, dtype="string")
    for country, grp_idx in fix_df.groupby("country_code").groups.items():
        fix_df.loc[grp_idx, "home_team_id"] = resolve_team_series(fix_df.loc[grp_idx, "home"], country, alias_map)
        fix_df.loc[grp_idx, "away_team_id"] = resolve_team_series(fix_df.loc[grp_idx, "away"], country, alias_map)

    fix_df["xg_fixture_id"] = fix_df["fixture_id"].astype("string")
    fix_df["understat_id"] = pd.to_numeric(fix_df["understat_id"], errors="coerce").astype("Int64")
    fix_df["home_xg"] = pd.to_numeric(fix_df["home_xg"], errors="coerce").astype("float32")
    fix_df["away_xg"] = pd.to_numeric(fix_df["away_xg"], errors="coerce").astype("float32")
    fix_df["xg_totals_unreliable"] = fix_df["totals_unreliable"].astype(str).str.lower().isin({"true", "1", "yes"})

    # Extract home/away npxG, PPDA, deep from team-match-logs.csv via fixture_id + side
    logs_df["ppda_att_n"] = pd.to_numeric(logs_df["ppda_att"], errors="coerce")
    logs_df["ppda_def_n"] = pd.to_numeric(logs_df["ppda_def"], errors="coerce")
    logs_df["ppda_val"] = np.where(
        logs_df["ppda_def_n"] > 0, logs_df["ppda_att_n"] / logs_df["ppda_def_n"], np.nan
    ).astype("float32")
    logs_df["npxg_val"] = pd.to_numeric(logs_df["npxG"], errors="coerce").astype("float32")
    logs_df["deep_val"] = pd.to_numeric(logs_df["deep"], errors="coerce").astype("float32")

    h_logs = logs_df[logs_df["side"] == "h"][["fixture_id", "npxg_val", "ppda_val", "deep_val"]].rename(
        columns={"fixture_id": "xg_fixture_id", "npxg_val": "home_npxg", "ppda_val": "home_ppda", "deep_val": "home_deep"}
    ).drop_duplicates("xg_fixture_id")
    a_logs = logs_df[logs_df["side"] == "a"][["fixture_id", "npxg_val", "ppda_val", "deep_val"]].rename(
        columns={"fixture_id": "xg_fixture_id", "npxg_val": "away_npxg", "ppda_val": "away_ppda", "deep_val": "away_deep"}
    ).drop_duplicates("xg_fixture_id")

    fix_enriched = fix_df[[
        "xg_fixture_id", "understat_id", "league_code", "season_start_year",
        "xg_date", "home_team_id", "away_team_id", "home_xg", "away_xg", "xg_totals_unreliable",
    ]].merge(h_logs, on="xg_fixture_id", how="left").merge(a_logs, on="xg_fixture_id", how="left")

    # Left Join onto matches_canonical by (season_start_year, home_team_id, away_team_id) with +-2d tolerance
    cand = matches_df[["match_id", "match_date", "season_start_year", "home_team_id", "away_team_id"]].merge(
        fix_enriched,
        on=["season_start_year", "home_team_id", "away_team_id"],
        how="inner",
    )
    cand["date_diff_days"] = (cand["match_date"] - cand["xg_date"]).abs().dt.total_seconds() / 86400.0
    cand = cand[cand["date_diff_days"] <= 2.5].sort_values(["match_id", "date_diff_days"]).drop_duplicates("match_id")

    xg_cols_to_attach = [
        "match_id", "xg_fixture_id", "understat_id",
        "home_xg", "away_xg", "home_npxg", "away_npxg",
        "home_ppda", "away_ppda", "home_deep", "away_deep", "xg_totals_unreliable",
    ]
    matches_enriched = matches_df.merge(cand[xg_cols_to_attach], on="match_id", how="left")
    matches_enriched["has_xg"] = matches_enriched["home_xg"].notna() & matches_enriched["away_xg"].notna()

    # Build fixture_id -> match_id & home/away team_id lookup for team_xg_logs & appearances
    fix_link = cand[["xg_fixture_id", "match_id", "home_team_id", "away_team_id"]].drop_duplicates("xg_fixture_id")

    # Clean team_xg_logs.parquet (32,222 rows)
    logs_clean = logs_df.merge(
        fix_link.rename(columns={"xg_fixture_id": "fixture_id"}), on="fixture_id", how="left"
    )
    logs_clean["team_id"] = np.where(
        logs_clean["side"] == "h", logs_clean["home_team_id"], logs_clean["away_team_id"]
    )
    # Fallback resolve from club name if any fixture wasn't linked
    miss_tid = logs_clean["team_id"].isna()
    if miss_tid.any():
        for country, idx in logs_clean[miss_tid].groupby("country_code").groups.items():
            logs_clean.loc[idx, "team_id"] = resolve_team_series(logs_clean.loc[idx, "club"], country, alias_map)

    team_xg_out = pd.DataFrame({
        "match_id": logs_clean["match_id"].astype("string"),
        "fixture_id": logs_clean["fixture_id"].astype("string"),
        "understat_id": pd.to_numeric(logs_clean["understat_id"], errors="coerce").astype("Int64"),
        "league_code": logs_clean["league_code"].astype("string"),
        "country_code": logs_clean["country_code"].astype("string"),
        "season_start_year": logs_clean["season_start_year"].astype("int16"),
        "match_date": pd.to_datetime(logs_clean["date"], format="mixed", errors="coerce", utc=True).dt.as_unit("us"),
        "team_id": logs_clean["team_id"].astype("string"),
        "club_raw": logs_clean["club"].astype("string"),
        "side": logs_clean["side"].astype("string"),
        "goals_for": pd.to_numeric(logs_clean["scored"], errors="coerce").astype("Int16"),
        "goals_against": pd.to_numeric(logs_clean["missed"], errors="coerce").astype("Int16"),
        "result": logs_clean["result"].astype("string"),
        "pts": pd.to_numeric(logs_clean["pts"], errors="coerce").astype("Int16"),
        "xg": pd.to_numeric(logs_clean["xG"], errors="coerce").astype("float32"),
        "xga": pd.to_numeric(logs_clean["xGA"], errors="coerce").astype("float32"),
        "npxg": pd.to_numeric(logs_clean["npxG"], errors="coerce").astype("float32"),
        "npxga": pd.to_numeric(logs_clean["npxGA"], errors="coerce").astype("float32"),
        "xpts": pd.to_numeric(logs_clean["xpts"], errors="coerce").astype("float32"),
        "npxgd": pd.to_numeric(logs_clean["npxGD"], errors="coerce").astype("float32"),
        "ppda": logs_clean["ppda_val"].astype("float32"),
        "ppda_allowed": np.where(
            pd.to_numeric(logs_clean["ppda_allowed_def"], errors="coerce") > 0,
            pd.to_numeric(logs_clean["ppda_allowed_att"], errors="coerce")
            / pd.to_numeric(logs_clean["ppda_allowed_def"], errors="coerce"),
            np.nan,
        ).astype("float32"),
        "deep": pd.to_numeric(logs_clean["deep"], errors="coerce").astype("float32"),
        "deep_allowed": pd.to_numeric(logs_clean["deep_allowed"], errors="coerce").astype("float32"),
        "totals_unreliable": logs_clean["totals_unreliable"].astype(str).str.lower().isin({"true", "1", "yes"}),
    })

    # Clean player_appearances_top5.parquet strictly from appearances.csv
    apps_df["understat_team_id"] = pd.to_numeric(apps_df["team_id"], errors="coerce").astype("Int32")
    apps_clean = apps_df.merge(
        fix_link.rename(columns={"xg_fixture_id": "fixture_id"}), on="fixture_id", how="left"
    )
    apps_clean["team_id"] = np.where(
        apps_clean["side"] == "h", apps_clean["home_team_id"], apps_clean["away_team_id"]
    )
    pos_ord = pd.to_numeric(apps_clean["position_order"], errors="coerce")
    apps_out = pd.DataFrame({
        "match_id": apps_clean["match_id"].astype("string"),
        "fixture_id": apps_clean["fixture_id"].astype("string"),
        "understat_id": pd.to_numeric(apps_clean["understat_id"], errors="coerce").astype("Int64"),
        "league_code": apps_clean["league_code"].astype("string"),
        "season_start_year": apps_clean["season_start_year"].astype("int16"),
        "team_id": apps_clean["team_id"].astype("string"),
        "understat_team_id": apps_clean["understat_team_id"],
        "player_id": pd.to_numeric(apps_clean["player_id"], errors="coerce").astype("Int32"),
        "player": apps_clean["player"].astype("string"),
        "side": apps_clean["side"].astype("string"),
        "position": apps_clean["position"].astype("string"),
        "position_order": pos_ord.astype("Int16"),
        "is_starter": (apps_clean["position"].astype(str).str.strip() != "Sub").fillna(False),
        "minutes": pd.to_numeric(apps_clean["minutes"], errors="coerce").fillna(0).astype("Int16"),
        "goals": pd.to_numeric(apps_clean["goals"], errors="coerce").fillna(0).astype("Int16"),
        "own_goals": pd.to_numeric(apps_clean["own_goals"], errors="coerce").fillna(0).astype("Int16"),
        "shots": pd.to_numeric(apps_clean["shots"], errors="coerce").fillna(0).astype("Int16"),
        "key_passes": pd.to_numeric(apps_clean["key_passes"], errors="coerce").fillna(0).astype("Int16"),
        "assists": pd.to_numeric(apps_clean["assists"], errors="coerce").fillna(0).astype("Int16"),
        "xg": pd.to_numeric(apps_clean["xg"], errors="coerce").fillna(0.0).astype("float32"),
        "xa": pd.to_numeric(apps_clean["xa"], errors="coerce").fillna(0.0).astype("float32"),
        "xg_chain": pd.to_numeric(apps_clean["xg_chain"], errors="coerce").fillna(0.0).astype("float32"),
        "xg_buildup": pd.to_numeric(apps_clean["xg_buildup"], errors="coerce").fillna(0.0).astype("float32"),
        "yellow": pd.to_numeric(apps_clean["yellow"], errors="coerce").fillna(0).astype("Int16"),
        "red": pd.to_numeric(apps_clean["red"], errors="coerce").fillna(0).astype("Int16"),
    })

    # Pre-aggregate squad availability & quality metrics per (fixture_id, side) onto team_xg_out
    squad_agg = (
        apps_out.groupby(["fixture_id", "side"], as_index=False)
        .agg(
            squad_players_used=("player_id", "count"),
            starters_count=("is_starter", "sum"),
            total_minutes=("minutes", "sum"),
            squad_xg_sum=("xg", "sum"),
            squad_xa_sum=("xa", "sum"),
            squad_xg_chain_sum=("xg_chain", "sum"),
            squad_xg_buildup_sum=("xg_buildup", "sum"),
        )
    )
    team_xg_out = team_xg_out.merge(squad_agg, on=["fixture_id", "side"], how="left")

    xg_stats = {
        "xg_fixtures_total": int(len(fix_df)),
        "matches_joined_with_xg": int(matches_enriched["xg_fixture_id"].notna().sum()),
        "matches_with_non_null_xg": int(matches_enriched["has_xg"].sum()),
        "top5_2017_2025_matches": int(
            ((matches_enriched["is_top5_eu"]) & (matches_enriched["season_start_year"].between(2017, 2025))).sum()
        ),
        "top5_2017_2025_xg_joined": int(
            (
                (matches_enriched["is_top5_eu"])
                & (matches_enriched["season_start_year"].between(2017, 2025))
                & (matches_enriched["xg_fixture_id"].notna())
            ).sum()
        ),
        "team_xg_logs_rows": int(len(team_xg_out)),
        "player_appearances_rows": int(len(apps_out)),
    }
    return matches_enriched, team_xg_out, apps_out, xg_stats


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    alias_cfg = load_alias_config()
    matches_df, fd_stats = ingest_football_data(alias_cfg)
    matches_enriched, team_xg_out, apps_out, xg_stats = ingest_and_join_xgtables(matches_df, alias_cfg)

    matches_path = INTERIM_DIR / "matches_canonical.parquet"
    team_logs_path = PROCESSED_DIR / "team_xg_logs.parquet"
    apps_path = PROCESSED_DIR / "player_appearances_top5.parquet"

    matches_enriched.to_parquet(matches_path, index=False, compression="zstd")
    team_xg_out.to_parquet(team_logs_path, index=False, compression="zstd")
    apps_out.to_parquet(apps_path, index=False, compression="zstd")

    metrics = {
        **fd_stats,
        **xg_stats,
        "final_matches_canonical_rows": int(len(matches_enriched)),
        "unique_leagues": int(matches_enriched["league_code"].nunique()),
        "date_min": matches_enriched["match_date"].min().strftime("%Y-%m-%d"),
        "date_max": matches_enriched["match_date"].max().strftime("%Y-%m-%d"),
        "closing_odds_coverage_pct": round(float(matches_enriched["prob_close_H"].notna().mean() * 100.0), 2),
        "opening_pinnacle_coverage_pct": round(float(matches_enriched["prob_open_H"].notna().mean() * 100.0), 2),
        "ou25_closing_coverage_pct": round(float(matches_enriched["prob_over25_close"].notna().mean() * 100.0), 2),
        "odds_source_close_counts": {
            str(k): int(v) for k, v in matches_enriched["odds_source_close"].value_counts(dropna=False).items()
        },
        "parquet_sizes_mb": {
            "matches_canonical": round(matches_path.stat().st_size / (1024 * 1024), 2),
            "team_xg_logs": round(team_logs_path.stat().st_size / (1024 * 1024), 2),
            "player_appearances_top5": round(apps_path.stat().st_size / (1024 * 1024), 2),
        },
    }
    (INTERIM_DIR / "canonical_build_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"matches_canonical: {len(matches_enriched)} rows ({metrics['parquet_sizes_mb']['matches_canonical']} MB)")
    print(f"team_xg_logs: {len(team_xg_out)} rows ({metrics['parquet_sizes_mb']['team_xg_logs']} MB)")
    print(f"player_appearances_top5: {len(apps_out)} rows ({metrics['parquet_sizes_mb']['player_appearances_top5']} MB)")


if __name__ == "__main__":
    main()
