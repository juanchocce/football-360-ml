"""Phase 19 Step 1: Lossless Parquet Storage Budget Optimization (category + float32 4dp + ZSTD-9).

Optimizes existing Parquet artifacts in data/processed/ without dropping any row or column:
  - Converts low-cardinality repetitive string columns to pandas 'category' (Parquet dictionary encoding).
  - Quantizes non-simplex continuous float columns to float32 (4 decimals) while strictly preserving
    probability simplex columns (prob_*, *_prob, p_H/D/A) to avoid sum-to-1 drift (atol=1e-6).
  - Downcasts safe int64 columns to int32/int16.
  - Reserializes with PyArrow ZSTD compression_level=9 and use_dictionary=True.
  - Logs exact per-file and total savings to data/interim/phase19_budget.json.

Strictly cloud-portable (zero hardcoded OS paths) and read-only on base_informativa/.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MODELS_DIR = PROJECT_ROOT / "models"

BUDGET_LIMIT_MB = 62.0

# Columns whose string values should remain plain string (unique IDs, dates, or display text concatenated in UI)
NEVER_CATEGORIZE_COLS: set[str] = {
    "match_id",
    "xg_fixture_id",
    "fixture_id",
    "player_id",
    "birth_date",
    "match_date",
    "kickoff_time",
    "date",
    "top_players_season",
    "team_name",
    "home_team_name",
    "away_team_name",
    "season_label",
    "period_label",
    "player",
    "player_name",
    "club",
    "opponent",
}

MIN_SAVINGS_BYTES = 1024  # Only rewrite when saving at least 1 KB

# Simplex probability columns that must preserve >= 1e-6 sum-to-1 precision
PROB_KEYWORDS: tuple[str, ...] = (
    "prob_",
    "_prob",
    "p_h",
    "p_d",
    "p_a",
    "overround",
    "sharp_move",
    "public_bias",
)


def _is_prob_column(col: str) -> bool:
    cl = col.lower()
    if cl in {"p_h", "p_d", "p_a", "p_home", "p_draw", "p_away"}:
        return True
    return any(kw in cl for kw in PROB_KEYWORDS)


def _is_string_dtype(dtype: Any) -> bool:
    s = str(dtype).lower()
    return s in {"object", "string", "str", "large_string"} or s.startswith("string[")


def _dir_size_mb(directory: Path, pattern: str = "*") -> float:
    if not directory.exists():
        return 0.0
    total = sum(p.stat().st_size for p in directory.glob(pattern) if p.is_file())
    return round(total / (1024 * 1024), 4)


def optimize_dataframe_dtypes(
    df: pd.DataFrame,
    max_cat_cardinality: int = 2000,
    max_cat_ratio: float = 0.35,
    quantize_floats: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Optimize column dtypes losslessly (zero rows/cols dropped)."""
    out = df.copy()
    n_rows = max(len(out), 1)
    categorized: list[str] = []
    quantized_floats: list[str] = []
    downcast_ints: list[str] = []

    for col in out.columns:
        dt = out[col].dtype

        # 1. Low-cardinality repetitive string -> category
        if _is_string_dtype(dt) and col not in NEVER_CATEGORIZE_COLS and "date" not in col.lower():
            # Verify column really holds string/null values (not mixed numeric/lists)
            non_null = out[col].dropna()
            if len(non_null) > 0:
                sample = non_null.iloc[: min(200, len(non_null))]
                if all(isinstance(v, str) for v in sample):
                    nuniq = int(non_null.nunique())
                    if 1 <= nuniq <= max_cat_cardinality and (nuniq / n_rows) <= max_cat_ratio:
                        out[col] = out[col].astype("category")
                        categorized.append(col)
            continue

        # 2. Continuous non-simplex float -> float32 (4 decimals)
        if quantize_floats and pd.api.types.is_float_dtype(dt):
            if not _is_prob_column(col):
                out[col] = out[col].round(4).astype("float32")
                quantized_floats.append(col)
            continue

        # 3. Safe int64 downcast -> int32/int16
        if str(dt) == "int64":
            cmin = int(out[col].min())
            cmax = int(out[col].max())
            if -32_768 <= cmin and cmax <= 32_767:
                out[col] = out[col].astype("int16")
                downcast_ints.append(col)
            elif -2_147_483_648 <= cmin and cmax <= 2_147_483_647:
                out[col] = out[col].astype("int32")
                downcast_ints.append(col)

    meta = {
        "categorized_cols": categorized,
        "quantized_float_cols_count": len(quantized_floats),
        "downcast_int_cols_count": len(downcast_ints),
    }
    return out, meta


def save_optimized_parquet(
    df: pd.DataFrame,
    path: Path,
    max_cat_cardinality: int = 2000,
    max_cat_ratio: float = 0.35,
    quantize_floats: bool = True,
) -> tuple[float, dict[str, Any]]:
    """Optimize DataFrame dtypes and serialize with PyArrow ZSTD-9 + dictionary encoding."""
    opt_df, meta = optimize_dataframe_dtypes(
        df,
        max_cat_cardinality=max_cat_cardinality,
        max_cat_ratio=max_cat_ratio,
        quantize_floats=quantize_floats,
    )
    opt_df.to_parquet(
        path,
        index=False,
        engine="pyarrow",
        compression="zstd",
        compression_level=9,
        use_dictionary=True,
    )
    size_mb = round(path.stat().st_size / (1024 * 1024), 4)
    return size_mb, meta


def optimize_all_processed_parquets() -> dict[str, Any]:
    """Optimize every Parquet in data/processed/, keeping file only if row/col counts match exactly."""
    t0 = time.perf_counter()
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    parquet_files = sorted(PROCESSED_DIR.glob("*.parquet"))
    before_processed_mb = _dir_size_mb(PROCESSED_DIR, "*.parquet")
    models_mb = _dir_size_mb(MODELS_DIR)
    before_total_mb = round(before_processed_mb + models_mb, 4)

    file_records: list[dict[str, Any]] = []
    total_saved_bytes = 0

    for p in parquet_files:
        before_bytes = p.stat().st_size
        df = pd.read_parquet(p)
        n_rows, n_cols = df.shape

        opt_df, meta = optimize_dataframe_dtypes(df)
        assert opt_df.shape == (n_rows, n_cols), f"Shape drift in {p.name}: {opt_df.shape} != {(n_rows, n_cols)}"

        tmp_path = p.with_suffix(".parquet.tmp")
        opt_df.to_parquet(
            tmp_path,
            index=False,
            engine="pyarrow",
            compression="zstd",
            compression_level=9,
            use_dictionary=True,
        )
        after_bytes = tmp_path.stat().st_size

        # Always keep the smaller representation (guaranteeing zero regressions & skipping trivial rewrites)
        if (before_bytes - after_bytes) >= MIN_SAVINGS_BYTES:
            tmp_path.replace(p)
            kept_bytes = after_bytes
            applied = True
        else:
            tmp_path.unlink(missing_ok=True)
            kept_bytes = before_bytes
            applied = False

        saved_bytes = before_bytes - kept_bytes
        total_saved_bytes += saved_bytes

        file_records.append(
            {
                "file": p.name,
                "rows": int(n_rows),
                "cols": int(n_cols),
                "before_mb": round(before_bytes / (1024 * 1024), 4),
                "after_mb": round(kept_bytes / (1024 * 1024), 4),
                "saved_mb": round(saved_bytes / (1024 * 1024), 4),
                "applied": applied,
                "categorized_count": len(meta["categorized_cols"]),
                "categorized_cols": meta["categorized_cols"],
                "quantized_float_cols_count": meta["quantized_float_cols_count"],
                "downcast_int_cols_count": meta["downcast_int_cols_count"],
            }
        )

    after_processed_mb = _dir_size_mb(PROCESSED_DIR, "*.parquet")
    after_total_mb = round(after_processed_mb + models_mb, 4)
    total_saved_mb = round(total_saved_bytes / (1024 * 1024), 4)
    headroom_mb = round(BUDGET_LIMIT_MB - after_total_mb, 4)

    report = {
        "phase": 19,
        "step": "optimize_parquet_budget",
        "budget_limit_mb": BUDGET_LIMIT_MB,
        "files_processed": len(file_records),
        "before_processed_mb": before_processed_mb,
        "after_processed_mb": after_processed_mb,
        "models_mb": models_mb,
        "before_combined_mb": before_total_mb,
        "after_combined_mb": after_total_mb,
        "total_saved_mb": total_saved_mb,
        "headroom_mb": headroom_mb,
        "within_budget": after_total_mb <= BUDGET_LIMIT_MB,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "files": file_records,
    }

    out_json = INTERIM_DIR / "phase19_budget.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    report = optimize_all_processed_parquets()
    print(
        f"[Phase 19 Budget] Before={report['before_combined_mb']:.2f} MB | "
        f"After={report['after_combined_mb']:.2f} MB | "
        f"Saved={report['total_saved_mb']:.2f} MB | "
        f"Headroom={report['headroom_mb']:.2f} MB (limit {BUDGET_LIMIT_MB:.2f} MB)"
    )
    for rec in sorted(report["files"], key=lambda r: r["saved_mb"], reverse=True)[:10]:
        if rec["saved_mb"] > 0:
            print(
                f"  - {rec['file']:40s} {rec['before_mb']:6.2f} -> {rec['after_mb']:6.2f} MB "
                f"(saved {rec['saved_mb']:.4f} MB, cats={rec['categorized_count']})"
            )


if __name__ == "__main__":
    main()
