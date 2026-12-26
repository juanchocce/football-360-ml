"""Centralized portable path resolution for football-360-ml ingestion and tests."""

from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_DIR = PROJECT_ROOT / "config"
APP_ASSETS_DIR = PROJECT_ROOT / "app" / "assets"
BASE_INFORMATIVA_DIR = PROJECT_ROOT / "base_informativa"


def resolve_matches_canonical_path() -> Path:
    """Resolve matches_canonical.parquet from data/interim/ (offline ETL) with fallback to data/processed/."""
    interim_path = INTERIM_DIR / "matches_canonical.parquet"
    if interim_path.exists():
        return interim_path
    processed_path = PROCESSED_DIR / "matches_canonical.parquet"
    if processed_path.exists():
        return processed_path
    return interim_path
