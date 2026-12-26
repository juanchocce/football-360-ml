"""Phase 28 Step 3: Quota-Guarded, Resumable PitchAPI Backfiller for 2026/27 Top-5 xG & PPDA.

Fills missing `home_xg`, `away_xg`, `home_ppda`, `away_ppda` (and updates `has_xg`) on
2026/27 Top-5 EU rows in `data/interim/matches_canonical.parquet` using PitchAPI
(`/v1/date/{YYYY-MM-DD}?status=played` + `/v1/matches/{id}/advanced` + `/v1/matches/{id}/shots`).

Safety Guarantees:
- `--max-requests` quota guard (default 1600, ~10% of 15,000 daily PitchAPI quota).
- Incremental resumable checkpoint in `data/interim/backfill_2627_xg_checkpoint.json`
  so re-running NEVER repeats already-fetched matchdays or matches.
- Preserves exact schema, dtypes, and `match_id.is_unique` of `matches_canonical.parquet`.
- Strictly read-only on `base_informativa/`; API key loaded solely from `.env` / `os.getenv`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

from src.ingestion.paths import INTERIM_DIR, PROCESSED_DIR, PROJECT_ROOT, resolve_matches_canonical_path
from src.ingestion.sync_daily_live import (
    LEAGUE_BY_PITCH_ID,
    PITCH_BASE_URL,
    CrosswalkResolver,
    _parse_pitchapi_advanced_and_shots,
    _update_pitchapi_quota,
)


TOP5_CODES = {"E0", "SP1", "I1", "D1", "F1"}
DEFAULT_CHECKPOINT = INTERIM_DIR / "backfill_2627_xg_checkpoint.json"


def _load_checkpoint(path: Path) -> dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"completed_dates": [], "records": {}, "total_requests_historical": 0}


def _save_checkpoint(path: Path, ckpt: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(ckpt, indent=2, ensure_ascii=False), encoding="utf-8")


def run_backfill_2627_xg(
    max_requests: int = 1600,
    *,
    checkpoint_path: Path = DEFAULT_CHECKPOINT,
    matches_canonical_path: Path | None = None,
    session: requests.Session | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Backfill missing Top-5 EU 2026/27 xG & PPDA with strict request guard and resumable checkpoint."""
    load_dotenv(PROJECT_ROOT / ".env")
    mc_path = matches_canonical_path or resolve_matches_canonical_path()
    mc = pd.read_parquet(mc_path)

    # Identify target 2026/27 Top-5 rows with missing xG
    mc_dates_str = pd.to_datetime(mc["match_date"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d")
    missing_mask = (
        (mc["season_start_year"] == 2026)
        & (mc["league_code"].isin(TOP5_CODES))
        & (mc["home_xg"].isna() | mc["away_xg"].isna())
    )
    missing_df = mc.loc[missing_mask, ["match_id", "league_code", "home_team_id", "away_team_id"]].copy()
    missing_df["ymd"] = mc_dates_str.loc[missing_mask]

    key_to_idx: dict[tuple[str, str, str], int] = {
        (str(ymd), str(h), str(a)): int(idx)
        for idx, ymd, h, a in zip(missing_df.index, missing_df["ymd"], missing_df["home_team_id"], missing_df["away_team_id"])
    }

    ckpt = _load_checkpoint(checkpoint_path)
    done_dates = set(ckpt.get("completed_dates", []))
    cached_records: dict[str, dict[str, Any]] = ckpt.get("records", {})
    prev_hist_calls = int(ckpt.get("total_requests_historical", 0))

    pending_dates = sorted(d for d in missing_df["ymd"].dropna().unique().tolist() if d not in done_dates)

    if dry_run:
        return {
            "dry_run": True,
            "missing_matches_before": int(len(missing_df)),
            "pending_dates": len(pending_dates),
            "already_checkpointed_dates": len(done_dates),
            "max_requests": int(max_requests),
        }

    api_key = os.getenv("PITCHAPI_API_KEY", "").strip()
    telemetry: dict[str, Any] = {
        "pitchapi": {"calls_made": 0, "quota_limit": 15000, "quota_remaining": None, "quota_reset": None}
    }

    xw_path = PROCESSED_DIR / "id_crosswalk.parquet"
    resolver = CrosswalkResolver(pd.read_parquet(xw_path) if xw_path.exists() else pd.DataFrame())
    http_sess = session or requests.Session()
    headers = {"X-API-KEY": api_key}

    fetched_now = 0
    dates_processed_now = 0
    stopped_by_guard = False

    if api_key:
        for d_str in pending_dates:
            # Need at least 1 call for date listing; stop cleanly if budget reached
            if telemetry["pitchapi"]["calls_made"] + 1 > max_requests:
                stopped_by_guard = True
                break

            try:
                telemetry["pitchapi"]["calls_made"] += 1
                resp = http_sess.get(
                    f"{PITCH_BASE_URL}/v1/date/{d_str}",
                    params={"status": "played"},
                    headers=headers,
                    timeout=20,
                )
                _update_pitchapi_quota(resp, telemetry)
                if resp.status_code != 200:
                    continue
                matches = (resp.json().get("data") or {}).get("matches") or []
            except requests.RequestException:
                continue

            date_complete = True
            for m in matches:
                lg_obj = m.get("league") or {}
                spec = LEAGUE_BY_PITCH_ID.get(str(lg_obj.get("id", "")))
                if spec is None or spec.league_code not in TOP5_CODES:
                    continue
                ht = m.get("home_team") or {}
                at = m.get("away_team") or {}
                h_res = resolver.resolve(spec.league_code, str(ht.get("name", "")), pitchapi_team_id=ht.get("id"))
                a_res = resolver.resolve(spec.league_code, str(at.get("name", "")), pitchapi_team_id=at.get("id"))
                mkey = (d_str, h_res["canonical_team_id"], a_res["canonical_team_id"])
                if mkey not in key_to_idx:
                    continue
                str_key = "|".join(mkey)
                if str_key in cached_records:
                    continue

                if telemetry["pitchapi"]["calls_made"] + 2 > max_requests:
                    stopped_by_guard = True
                    date_complete = False
                    break

                adv = _parse_pitchapi_advanced_and_shots(
                    str(m["id"]), ht.get("id"), at.get("id"), headers, http_sess, telemetry
                )
                cached_records[str_key] = {
                    "home_xg": adv["home_xg"] if np.isfinite(adv["home_xg"]) else None,
                    "away_xg": adv["away_xg"] if np.isfinite(adv["away_xg"]) else None,
                    "home_ppda": adv["home_ppda"] if np.isfinite(adv["home_ppda"]) else None,
                    "away_ppda": adv["away_ppda"] if np.isfinite(adv["away_ppda"]) else None,
                    "pitchapi_match_id": str(m["id"]),
                }
                fetched_now += 1

            if date_complete:
                done_dates.add(d_str)
                dates_processed_now += 1

            # Persist checkpoint after every matchday
            ckpt["completed_dates"] = sorted(done_dates)
            ckpt["records"] = cached_records
            ckpt["total_requests_historical"] = prev_hist_calls + telemetry["pitchapi"]["calls_made"]
            ckpt["last_run_utc"] = datetime.now(timezone.utc).isoformat()
            _save_checkpoint(checkpoint_path, ckpt)

            if stopped_by_guard:
                break

    # Apply ALL checkpointed records into matches_canonical.parquet safely
    rows_applied = 0
    for str_key, vals in cached_records.items():
        parts = str_key.split("|")
        if len(parts) != 3:
            continue
        mkey = (parts[0], parts[1], parts[2])
        if mkey not in key_to_idx:
            continue
        ridx = key_to_idx[mkey]
        hxg, axg = vals.get("home_xg"), vals.get("away_xg")
        if hxg is not None and axg is not None:
            mc.at[ridx, "home_xg"] = float(hxg)
            mc.at[ridx, "away_xg"] = float(axg)
            mc.at[ridx, "has_xg"] = True
            if vals.get("home_ppda") is not None:
                mc.at[ridx, "home_ppda"] = float(vals["home_ppda"])
            if vals.get("away_ppda") is not None:
                mc.at[ridx, "away_ppda"] = float(vals["away_ppda"])
            rows_applied += 1

    if rows_applied > 0:
        assert mc["match_id"].is_unique, "Canonical match_id uniqueness check failed!"
        mc.to_parquet(mc_path, index=False, compression="zstd")

    remaining_missing = int(
        (
            (mc["season_start_year"] == 2026)
            & (mc["league_code"].isin(TOP5_CODES))
            & (mc["home_xg"].isna() | mc["away_xg"].isna())
        ).sum()
    )
    summary = {
        "phase": 28,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "max_requests_guard": int(max_requests),
        "requests_used_this_run": int(telemetry["pitchapi"]["calls_made"]),
        "quota_remaining_pitchapi": telemetry["pitchapi"]["quota_remaining"],
        "stopped_by_guard": stopped_by_guard,
        "dates_processed_this_run": dates_processed_now,
        "matches_fetched_this_run": fetched_now,
        "rows_applied_to_canonical": rows_applied,
        "missing_top5_2627_before": int(len(missing_df)),
        "missing_top5_2627_after": remaining_missing,
        "canonical_total_rows": int(len(mc)),
        "canonical_match_id_unique": bool(mc["match_id"].is_unique),
    }
    (INTERIM_DIR / "phase28_backfill_2627_audit.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Quota-guarded resumable PitchAPI xG/PPDA backfiller for 2026/27 Top-5.")
    parser.add_argument("--max-requests", type=int, default=1600, help="Hard cap on PitchAPI calls per run (default 1600).")
    parser.add_argument("--dry-run", action="store_true", help="Inspect missing count without making API calls.")
    args = parser.parse_args()

    res = run_backfill_2627_xg(max_requests=args.max_requests, dry_run=args.dry_run)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
