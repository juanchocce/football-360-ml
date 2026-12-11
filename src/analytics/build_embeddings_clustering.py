"""Phase 14 Step 2: Offline 2D/3D Embeddings (PCA + UMAP), Tactical Archetype Clustering & Cohort Curves.

Implements:
1. Strict per-position `StandardScaler` -> `PCA (2D)`, `UMAP (2D & 3D)` and `K-Means` over the
   19,244 qualified player-seasons in `player_seasons_360.parquet` (`FW`, `MF`, `DF`, `GK`),
   assigning deterministic Spanish tactical archetype labels and propagating them to
   `season_leaderboards_360.parquet`.
2. Strict `StandardScaler` -> `PCA (2D)`, `UMAP (2D & 3D)` and `K-Means (k=4)` over the
   Top-5 EU tactical club-seasons (2014/2015–2025/2026) in `club_seasons_360.parquet`:
   *Posesión Dominante*, *Gegenpressing Vertical*, *Bloque Bajo Contragolpeador*, *Juego Directo Físico*.
3. Precomputed age-position percentile curves (P10, P25, P50, P75, P90 for ages 17–38 on
   `opta_adjusted_zscore` and `npxg_xa_90`) plus linear (`npxG+xA` vs `npG+A`) and logarithmic
   regression coefficients saved in `app/assets/v4_cohort_curves.json`.
4. Consolidated Phase 14 metrics & Cloud storage budget audit (`<= 62.0 MB`) saved to
   `data/interim/phase14_metrics.json`.

Strictly cloud-portable (zero hardcoded OS paths), float32 quantized to 4 decimals + ZSTD level 9.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import umap
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.analytics.build_player_360 import save_compact_parquet


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
INTERIM_DIR = PROJECT_ROOT / "data" / "interim"
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "app" / "assets"

PLAYER_FEATURE_MAP: dict[str, list[str]] = {
    "FW": ["npxg_90", "xa_90", "shots_90", "key_passes_90", "xg_buildup_90", "creative_share", "xg_per_shot", "npg_90"],
    "MF": ["npxg_90", "xa_90", "shots_90", "key_passes_90", "xg_buildup_90", "xg_chain_90", "buildup_share", "cards_90"],
    "DF": ["xa_90", "key_passes_90", "xg_buildup_90", "xg_chain_90", "shots_90", "npxg_90", "buildup_share", "cards_90"],
    "GK": ["xg_buildup_90", "xg_chain_90", "cards_90", "position_zscore"],
}

PLAYER_K_MAP: dict[str, int] = {
    "FW": 4,
    "MF": 4,
    "DF": 4,
    "GK": 3,
}

CLUB_TACTICAL_FEATURES: list[str] = [
    "xg_for_pg",
    "xg_against_pg",
    "ppda_avg",
    "ppda_allowed_avg",
    "deep_avg",
    "deep_allowed_avg",
]


def _engineer_player_cluster_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create zero-NaN derived tactical ratios for positional clustering."""
    out = df.copy()
    out["xg_per_shot"] = np.where(out["shots"] > 0, out["npxg"] / out["shots"].clip(lower=1), 0.0)
    out["buildup_share"] = np.where(
        out["xg_chain_90"] > 1e-4, out["xg_buildup_90"] / out["xg_chain_90"], 0.0
    ).clip(0.0, 1.0)
    out["creative_share"] = np.where(
        (out["npxg_90"] + out["xa_90"]) > 1e-4,
        out["xa_90"] / (out["npxg_90"] + out["xa_90"]),
        0.0,
    ).clip(0.0, 1.0)
    return out


def _name_player_clusters(pos: str, centroids: pd.DataFrame) -> dict[int, str]:
    """Deterministically assign meaningful Spanish archetype labels based on centroid stats."""
    remaining = list(centroids.index)
    mapping: dict[int, str] = {}

    if pos == "FW":
        # 1. Extremo Invertido Generador: highest combined xa_90 + xg_buildup_90 + npxg_90
        c_gen = max(remaining, key=lambda c: centroids.at[c, "xa_90"] + centroids.at[c, "xg_buildup_90"] + 0.5 * centroids.at[c, "npxg_90"])
        mapping[c_gen] = "Extremo Invertido Generador"
        remaining.remove(c_gen)

        # 2. Finalizador de Área: highest npxg_90 among remaining (pure box finisher)
        c_fin = max(remaining, key=lambda c: centroids.at[c, "npxg_90"])
        mapping[c_fin] = "Finalizador de Área"
        remaining.remove(c_fin)

        # 3. Extremo Asociativo / Segundo Punta: highest creative_share among remaining
        c_asoc = max(remaining, key=lambda c: centroids.at[c, "creative_share"])
        mapping[c_asoc] = "Extremo Asociativo / Segundo Punta"
        remaining.remove(c_asoc)

        # 4. Remaining: Delantero de Referencia / Presión
        for c in remaining:
            mapping[c] = "Delantero de Referencia / Presión"

    elif pos == "MF":
        # 1. Mediapunta Creativo: highest xa_90 + npxg_90
        c_mp = max(remaining, key=lambda c: centroids.at[c, "xa_90"] + centroids.at[c, "npxg_90"])
        mapping[c_mp] = "Mediapunta Creativo"
        remaining.remove(c_mp)

        # 2. Pivote Organizador: highest xg_buildup_90 among remaining
        c_piv = max(remaining, key=lambda c: centroids.at[c, "xg_buildup_90"])
        mapping[c_piv] = "Pivote Organizador"
        remaining.remove(c_piv)

        # 3. Interior Box-to-Box: highest xg_chain_90 among remaining
        c_b2b = max(remaining, key=lambda c: centroids.at[c, "xg_chain_90"])
        mapping[c_b2b] = "Interior Box-to-Box"
        remaining.remove(c_b2b)

        # 4. Remaining: Mediocentro Recuperador
        for c in remaining:
            mapping[c] = "Mediocentro Recuperador"

    elif pos == "DF":
        # 1. Lateral Profundo: highest xa_90 + key_passes_90
        c_lat = max(remaining, key=lambda c: centroids.at[c, "xa_90"] + 0.1 * centroids.at[c, "key_passes_90"])
        mapping[c_lat] = "Lateral Profundo"
        remaining.remove(c_lat)

        # 2. Central Salida Limpia: highest xg_buildup_90 among remaining
        c_cb_ball = max(remaining, key=lambda c: centroids.at[c, "xg_buildup_90"])
        mapping[c_cb_ball] = "Central Salida Limpia"
        remaining.remove(c_cb_ball)

        # 3. Lateral Equilibrado / Carrilero: highest key_passes_90 among remaining
        c_wb = max(remaining, key=lambda c: centroids.at[c, "key_passes_90"])
        mapping[c_wb] = "Lateral Equilibrado / Carrilero"
        remaining.remove(c_wb)

        # 4. Remaining: Central Marcador / Bloque Bajo
        for c in remaining:
            mapping[c] = "Central Marcador / Bloque Bajo"

    elif pos == "GK":
        # 1. Arquero Líbero / Salida Jugada: highest xg_buildup_90
        c_sweeper = max(remaining, key=lambda c: centroids.at[c, "xg_buildup_90"])
        mapping[c_sweeper] = "Arquero Líbero / Salida Jugada"
        remaining.remove(c_sweeper)

        # 2. Arquero Atajador de Élite: highest position_zscore among remaining
        c_shot = max(remaining, key=lambda c: centroids.at[c, "position_zscore"])
        mapping[c_shot] = "Arquero Atajador de Élite"
        remaining.remove(c_shot)

        # 3. Remaining: Arquero Clásico / Bloque Exigido
        for c in remaining:
            mapping[c] = "Arquero Clásico / Bloque Exigido"

    return mapping


def _name_club_clusters(centroids: pd.DataFrame) -> dict[int, str]:
    """Deterministically assign the 4 Spanish club tactical archetypes from centroid stats."""
    remaining = list(centroids.index)
    mapping: dict[int, str] = {}

    # 1. Posesión Dominante: highest deep_avg + ppda_allowed_avg (controls territory & forces opponent deep)
    c_pos = max(remaining, key=lambda c: centroids.at[c, "deep_avg"] + 0.5 * centroids.at[c, "ppda_allowed_avg"])
    mapping[c_pos] = "Posesión Dominante"
    remaining.remove(c_pos)

    # 2. Gegenpressing Vertical: lowest ppda_avg + highest xg_for_pg among remaining
    c_geg = max(remaining, key=lambda c: centroids.at[c, "xg_for_pg"] - 0.1 * centroids.at[c, "ppda_avg"])
    mapping[c_geg] = "Gegenpressing Vertical"
    remaining.remove(c_geg)

    # 3. Juego Directo Físico: highest ppda_avg (least pressing) + highest xg_against_pg / deep_allowed_avg
    c_dir = max(remaining, key=lambda c: centroids.at[c, "ppda_avg"] + centroids.at[c, "xg_against_pg"])
    mapping[c_dir] = "Juego Directo Físico"
    remaining.remove(c_dir)

    # 4. Remaining: Bloque Bajo Contragolpeador (compact low block, lower deep_allowed & xGA than direct teams)
    for c in remaining:
        mapping[c] = "Bloque Bajo Contragolpeador"

    return mapping


def run_player_embeddings_and_clustering() -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Fit per-position StandardScaler -> PCA 2D, UMAP 2D/3D & K-Means on qualified player-seasons."""
    ps = pd.read_parquet(PROCESSED_DIR / "player_seasons_360.parquet")

    # Drop any previous embedding columns if re-running idempotently
    emb_cols = ["pca_x", "pca_y", "umap_x", "umap_y", "umap_z", "cluster_id", "cluster_label"]
    ps = ps.drop(columns=[c for c in emb_cols if c in ps.columns])

    for col in ("pca_x", "pca_y", "umap_x", "umap_y", "umap_z"):
        ps[col] = np.nan
    ps["cluster_id"] = pd.Series(pd.NA, index=ps.index, dtype="Int16")
    ps["cluster_label"] = "Muestra Insuficiente"

    qual_mask = ps["is_zscore_qualified"].fillna(False).astype(bool)
    qual_df = _engineer_player_cluster_features(ps.loc[qual_mask])

    pos_metrics: dict[str, Any] = {}
    archetype_profiles: dict[str, list[dict[str, Any]]] = {}
    global_cluster_offset = 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for pos in ("FW", "MF", "DF", "GK"):
            feats = PLAYER_FEATURE_MAP[pos]
            k = PLAYER_K_MAP[pos]
            sub = qual_df[qual_df["primary_position"] == pos].copy()
            idx = sub.index

            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(sub[feats].fillna(0.0).to_numpy(dtype="float64"))

            # 1. PCA 2D
            pca = PCA(n_components=2, random_state=42)
            X_pca = pca.fit_transform(X_scaled)

            # 2. UMAP 2D (for diagnostic quality comparison) and UMAP 3D (coherent 2D/3D coordinates)
            n_neighbors = 20 if len(sub) >= 2000 else 15
            umap_2d = umap.UMAP(
                n_components=2,
                n_neighbors=n_neighbors,
                min_dist=0.15,
                metric="euclidean",
                random_state=42,
            )
            X_umap_2d = umap_2d.fit_transform(X_scaled)

            umap_3d = umap.UMAP(
                n_components=3,
                n_neighbors=n_neighbors,
                min_dist=0.15,
                metric="euclidean",
                random_state=42,
            )
            X_umap_3d = umap_3d.fit_transform(X_scaled)

            # 3. K-Means in strictly scaled feature space
            km = KMeans(n_clusters=k, n_init=25, random_state=42)
            raw_labels = km.fit_predict(X_scaled)

            sil_feat = float(silhouette_score(X_scaled, raw_labels))
            ch_feat = float(calinski_harabasz_score(X_scaled, raw_labels))
            sil_umap2d = float(silhouette_score(X_umap_2d, raw_labels))
            sil_umap3d = float(silhouette_score(X_umap_3d, raw_labels))

            sub["_raw_c"] = raw_labels
            centroids = sub.groupby("_raw_c")[feats].mean()
            name_map = _name_player_clusters(pos, centroids)

            # Stable canonical ordering of cluster_id within position
            ordered_raw = sorted(name_map.keys(), key=lambda c: name_map[c])
            raw_to_global = {rc: global_cluster_offset + i for i, rc in enumerate(ordered_raw)}
            global_cluster_offset += len(ordered_raw)

            global_ids = pd.Series(raw_labels, index=idx).map(raw_to_global).astype("Int16")
            text_labels = pd.Series(raw_labels, index=idx).map(name_map)

            ps.loc[idx, "pca_x"] = X_pca[:, 0].astype("float32")
            ps.loc[idx, "pca_y"] = X_pca[:, 1].astype("float32")
            ps.loc[idx, "umap_x"] = X_umap_3d[:, 0].astype("float32")
            ps.loc[idx, "umap_y"] = X_umap_3d[:, 1].astype("float32")
            ps.loc[idx, "umap_z"] = X_umap_3d[:, 2].astype("float32")
            ps.loc[idx, "cluster_id"] = global_ids
            ps.loc[idx, "cluster_label"] = text_labels

            # Build profile cards & exemplar players per archetype
            sub["_global_id"] = global_ids
            sub["_label"] = text_labels
            pos_profiles: list[dict[str, Any]] = []
            for gid in sorted(sub["_global_id"].unique()):
                grp = sub[sub["_global_id"] == gid]
                lbl = str(grp["_label"].iloc[0])
                top_ex = (
                    grp.sort_values("opta_adjusted_zscore", ascending=False)
                    .drop_duplicates(subset=["player_id"])
                    .head(4)
                )
                pos_profiles.append(
                    {
                        "cluster_id": int(gid),
                        "cluster_label": lbl,
                        "count": int(len(grp)),
                        "share_pct": round(float(len(grp) / len(sub) * 100.0), 2),
                        "centroid_means": {f: round(float(grp[f].mean()), 4) for f in feats},
                        "exemplars": [
                            f"{r.player} ({r.season_label})" for r in top_ex.itertuples(index=False)
                        ],
                    }
                )
            archetype_profiles[pos] = pos_profiles

            pos_metrics[pos] = {
                "n_samples": int(len(sub)),
                "n_clusters": k,
                "features": feats,
                "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
                "pca_cumulative_variance": round(float(pca.explained_variance_ratio_.sum()), 4),
                "silhouette_scaled_features": round(sil_feat, 4),
                "calinski_harabasz_scaled_features": round(ch_feat, 2),
                "silhouette_umap_2d": round(sil_umap2d, 4),
                "silhouette_umap_3d": round(sil_umap3d, 4),
                "cluster_distribution": {p["cluster_label"]: p["count"] for p in pos_profiles},
            }

    ps_mb = save_compact_parquet(ps, PROCESSED_DIR / "player_seasons_360.parquet")

    # Propagate embeddings & archetypes to season_leaderboards_360.parquet
    lb = pd.read_parquet(PROCESSED_DIR / "season_leaderboards_360.parquet")
    lb = lb.drop(columns=[c for c in emb_cols if c in lb.columns])
    ps_dedup = (
        ps.loc[qual_mask, ["player_id", "season_start_year", "minutes"] + emb_cols]
        .sort_values(["player_id", "season_start_year", "minutes"], ascending=[True, True, False])
        .drop_duplicates(subset=["player_id", "season_start_year"], keep="first")
        .drop(columns=["minutes"])
    )
    lb = lb.merge(ps_dedup, on=["player_id", "season_start_year"], how="left")
    lb_mb = save_compact_parquet(lb, PROCESSED_DIR / "season_leaderboards_360.parquet")

    summary = {
        "total_qualified_embedded": int(qual_mask.sum()),
        "total_archetypes": global_cluster_offset,
        "player_seasons_360_size_mb": ps_mb,
        "season_leaderboards_360_size_mb": lb_mb,
        "by_position": pos_metrics,
    }
    return ps, summary, archetype_profiles


def run_club_embeddings_and_clustering() -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    """Fit StandardScaler -> PCA 2D, UMAP 2D/3D & K-Means (k=4) on club tactical styles."""
    cs = pd.read_parquet(PROCESSED_DIR / "club_seasons_360.parquet")
    emb_cols = ["pca_x", "pca_y", "umap_x", "umap_y", "umap_z", "cluster_id", "cluster_label"]
    cs = cs.drop(columns=[c for c in emb_cols if c in cs.columns])

    for col in ("pca_x", "pca_y", "umap_x", "umap_y", "umap_z"):
        cs[col] = np.nan
    cs["cluster_id"] = pd.Series(pd.NA, index=cs.index, dtype="Int16")
    cs["cluster_label"] = "Sin Datos Tácticos (Pre-2014 / No Top-5)"

    tac_mask = cs[CLUB_TACTICAL_FEATURES].notna().all(axis=1)
    ct = cs.loc[tac_mask].copy()
    idx = ct.index

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(ct[CLUB_TACTICAL_FEATURES].to_numpy(dtype="float64"))

        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X_scaled)

        umap_2d = umap.UMAP(
            n_components=2, n_neighbors=15, min_dist=0.15, metric="euclidean", random_state=42
        )
        X_umap_2d = umap_2d.fit_transform(X_scaled)

        umap_3d = umap.UMAP(
            n_components=3, n_neighbors=15, min_dist=0.15, metric="euclidean", random_state=42
        )
        X_umap_3d = umap_3d.fit_transform(X_scaled)

        km = KMeans(n_clusters=4, n_init=30, random_state=42)
        raw_labels = km.fit_predict(X_scaled)

    sil_feat = float(silhouette_score(X_scaled, raw_labels))
    ch_feat = float(calinski_harabasz_score(X_scaled, raw_labels))
    sil_umap2d = float(silhouette_score(X_umap_2d, raw_labels))
    sil_umap3d = float(silhouette_score(X_umap_3d, raw_labels))

    ct["_raw_c"] = raw_labels
    centroids = ct.groupby("_raw_c")[CLUB_TACTICAL_FEATURES].mean()
    name_map = _name_club_clusters(centroids)

    canonical_order = [
        "Posesión Dominante",
        "Gegenpressing Vertical",
        "Bloque Bajo Contragolpeador",
        "Juego Directo Físico",
    ]
    label_to_id = {lbl: i for i, lbl in enumerate(canonical_order)}
    raw_to_id = {rc: label_to_id[lbl] for rc, lbl in name_map.items()}

    cids = pd.Series(raw_labels, index=idx).map(raw_to_id).astype("Int16")
    clbls = pd.Series(raw_labels, index=idx).map(name_map)

    cs.loc[idx, "pca_x"] = X_pca[:, 0].astype("float32")
    cs.loc[idx, "pca_y"] = X_pca[:, 1].astype("float32")
    cs.loc[idx, "umap_x"] = X_umap_3d[:, 0].astype("float32")
    cs.loc[idx, "umap_y"] = X_umap_3d[:, 1].astype("float32")
    cs.loc[idx, "umap_z"] = X_umap_3d[:, 2].astype("float32")
    cs.loc[idx, "cluster_id"] = cids
    cs.loc[idx, "cluster_label"] = clbls

    ct["_cid"] = cids
    ct["_lbl"] = clbls
    club_profiles: list[dict[str, Any]] = []
    for cid in sorted(ct["_cid"].unique()):
        grp = ct[ct["_cid"] == cid]
        lbl = str(grp["_lbl"].iloc[0])
        top_ex = grp.sort_values("elo_season_peak", ascending=False).head(4)
        club_profiles.append(
            {
                "cluster_id": int(cid),
                "cluster_label": lbl,
                "count": int(len(grp)),
                "share_pct": round(float(len(grp) / len(ct) * 100.0), 2),
                "centroid_means": {
                    f: round(float(grp[f].mean()), 4) for f in CLUB_TACTICAL_FEATURES + ["ppg"]
                },
                "exemplars": [
                    f"{r.team_name} ({r.season_label})" for r in top_ex.itertuples(index=False)
                ],
            }
        )

    cs_mb = save_compact_parquet(cs, PROCESSED_DIR / "club_seasons_360.parquet")
    summary = {
        "n_club_seasons_tactical": int(len(ct)),
        "n_club_seasons_total": int(len(cs)),
        "n_clusters": 4,
        "features": CLUB_TACTICAL_FEATURES,
        "club_seasons_360_size_mb": cs_mb,
        "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "pca_cumulative_variance": round(float(pca.explained_variance_ratio_.sum()), 4),
        "silhouette_scaled_features": round(sil_feat, 4),
        "calinski_harabasz_scaled_features": round(ch_feat, 2),
        "silhouette_umap_2d": round(sil_umap2d, 4),
        "silhouette_umap_3d": round(sil_umap3d, 4),
        "cluster_distribution": {p["cluster_label"]: p["count"] for p in club_profiles},
    }
    return cs, summary, club_profiles


def _fit_ols_1d(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Fit simple linear OLS y = slope * x + intercept and return compact stats."""
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask], y[mask]
    n = int(len(xv))
    if n < 5 or np.std(xv) < 1e-9:
        return {"n": n, "slope": 0.0, "intercept": 0.0, "r2": 0.0, "pearson_r": 0.0, "residual_std": 0.0}
    slope, intercept = np.polyfit(xv, yv, 1)
    y_pred = slope * xv + intercept
    resid = yv - y_pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    corr = float(np.corrcoef(xv, yv)[0, 1]) if np.std(yv) > 1e-9 else 0.0
    return {
        "n": n,
        "slope": round(float(slope), 5),
        "intercept": round(float(intercept), 5),
        "r2": round(float(r2), 5),
        "pearson_r": round(corr, 5),
        "residual_std": round(float(np.std(resid, ddof=1)), 5),
    }


def _fit_log_1d(x: np.ndarray, y: np.ndarray, eps: float = 0.05) -> dict[str, Any]:
    """Fit logarithmic model y = a + b * ln(x + eps)."""
    mask = np.isfinite(x) & np.isfinite(y) & ((x + eps) > 0)
    xv, yv = x[mask], y[mask]
    n = int(len(xv))
    if n < 5:
        return {"n": n, "a": 0.0, "b": 0.0, "eps": eps, "r2": 0.0, "residual_std": 0.0}
    lx = np.log(xv + eps)
    b, a = np.polyfit(lx, yv, 1)
    y_pred = a + b * lx
    resid = yv - y_pred
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return {
        "n": n,
        "a": round(float(a), 5),
        "b": round(float(b), 5),
        "eps": eps,
        "r2": round(float(r2), 5),
        "residual_std": round(float(np.std(resid, ddof=1)), 5),
    }


def _fit_age_log_linear(age: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    """Fit classic sports aging curve y = a + b * ln(age) + c * age (concave peak at -b/c)."""
    mask = np.isfinite(age) & np.isfinite(y) & (age >= 17) & (age <= 38)
    av, yv = age[mask], y[mask]
    n = int(len(av))
    if n < 10:
        return {"n": n, "a": 0.0, "b_ln_age": 0.0, "c_age": 0.0, "r2": 0.0, "implied_peak_age": None}
    X = np.column_stack([np.ones(n), np.log(av), av])
    coef, _, _, _ = np.linalg.lstsq(X, yv, rcond=None)
    a, b, c = float(coef[0]), float(coef[1]), float(coef[2])
    y_pred = X @ coef
    ss_res = float(np.sum((yv - y_pred) ** 2))
    ss_tot = float(np.sum((yv - np.mean(yv)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    peak_age = round(-b / c, 2) if (c < -1e-6 and b > 0 and 17.0 <= (-b / c) <= 38.0) else None
    return {
        "n": n,
        "a": round(a, 5),
        "b_ln_age": round(b, 5),
        "c_age": round(c, 5),
        "r2": round(r2, 5),
        "implied_peak_age": peak_age,
    }


def build_v4_cohort_curves(
    ps: pd.DataFrame,
    player_archetypes: dict[str, list[dict[str, Any]]],
    club_archetypes: list[dict[str, Any]],
) -> dict[str, Any]:
    """Precompute age-position percentile curves (17–38) and linear/log regression coefficients."""
    qual = ps[ps["is_zscore_qualified"]].copy()
    qual["age_int"] = np.floor(qual["age_at_season_peak"]).astype("Int64")
    qual["npxg_plus_xa"] = qual["npxg"].astype("float64") + qual["xa"].astype("float64")
    qual["npg_plus_a"] = qual["np_goals"].astype("float64") + qual["assists"].astype("float64")

    age_curves: dict[str, dict[str, list[dict[str, Any]]]] = {}
    regressions: dict[str, dict[str, Any]] = {}

    for pos in ("ALL", "FW", "MF", "DF", "GK"):
        sub = qual if pos == "ALL" else qual[qual["primary_position"] == pos]
        sub_age = sub[sub["age_int"].between(17, 38)]

        z_rows: list[dict[str, Any]] = []
        prod_rows: list[dict[str, Any]] = []
        for age_val in range(17, 39):
            g = sub_age[sub_age["age_int"] == age_val]
            n = int(len(g))
            if n == 0:
                continue
            zv = g["opta_adjusted_zscore"].dropna().to_numpy(dtype="float64")
            pv = g["npxg_xa_90"].dropna().to_numpy(dtype="float64")
            if len(zv) > 0:
                p10, p25, p50, p75, p90 = np.percentile(zv, [10, 25, 50, 75, 90])
                z_rows.append(
                    {
                        "age": age_val,
                        "n": int(len(zv)),
                        "mean": round(float(np.mean(zv)), 4),
                        "P10": round(float(p10), 4),
                        "P25": round(float(p25), 4),
                        "P50": round(float(p50), 4),
                        "P75": round(float(p75), 4),
                        "P90": round(float(p90), 4),
                    }
                )
            if len(pv) > 0:
                p10, p25, p50, p75, p90 = np.percentile(pv, [10, 25, 50, 75, 90])
                prod_rows.append(
                    {
                        "age": age_val,
                        "n": int(len(pv)),
                        "mean": round(float(np.mean(pv)), 4),
                        "P10": round(float(p10), 4),
                        "P25": round(float(p25), 4),
                        "P50": round(float(p50), 4),
                        "P75": round(float(p75), 4),
                        "P90": round(float(p90), 4),
                    }
                )

        age_curves[pos] = {
            "opta_adjusted_zscore": z_rows,
            "npxg_xa_90": prod_rows,
        }

        regressions[pos] = {
            "linear_npxg_xa_vs_npg_a_90": _fit_ols_1d(
                sub["npxg_xa_90"].to_numpy(dtype="float64"),
                sub["npg_a_90"].to_numpy(dtype="float64"),
            ),
            "linear_npxg_xa_vs_npg_a_total": _fit_ols_1d(
                sub["npxg_plus_xa"].to_numpy(dtype="float64"),
                sub["npg_plus_a"].to_numpy(dtype="float64"),
            ),
            "logarithmic_npxg_xa_vs_npg_a_90": _fit_log_1d(
                sub["npxg_xa_90"].to_numpy(dtype="float64"),
                sub["npg_a_90"].to_numpy(dtype="float64"),
                eps=0.05,
            ),
            "logarithmic_age_curve_zscore": _fit_age_log_linear(
                sub_age["age_at_season_peak"].to_numpy(dtype="float64"),
                sub_age["opta_adjusted_zscore"].to_numpy(dtype="float64"),
            ),
            "logarithmic_age_curve_npxg_xa_90": _fit_age_log_linear(
                sub_age["age_at_season_peak"].to_numpy(dtype="float64"),
                sub_age["npxg_xa_90"].to_numpy(dtype="float64"),
            ),
        }

    payload = {
        "schema_version": "v4.0.0",
        "age_range": [17, 38],
        "age_reference": "floor(age_at_season_peak) at Feb 1 of season_start_year + 1",
        "percentiles": ["P10", "P25", "P50", "P75", "P90"],
        "cohort_curves_by_position": age_curves,
        "regressions_by_position": regressions,
        "player_archetype_profiles": player_archetypes,
        "club_archetype_profiles": club_archetypes,
    }
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = ASSETS_DIR / "v4_cohort_curves.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def audit_final_storage() -> dict[str, Any]:
    """Compute final combined MiB storage across data/processed/ and models/."""
    proc_files = {
        p.name: round(p.stat().st_size / (1024 * 1024), 4)
        for p in sorted(PROCESSED_DIR.glob("*.parquet"))
    }
    mod_files = {
        p.name: round(p.stat().st_size / (1024 * 1024), 4)
        for p in sorted(MODELS_DIR.iterdir())
        if p.is_file()
    }
    proc_mb = round(sum(proc_files.values()), 2)
    mod_mb = round(sum(mod_files.values()), 2)
    total_mb = round(proc_mb + mod_mb, 2)
    curves_kb = round((ASSETS_DIR / "v4_cohort_curves.json").stat().st_size / 1024.0, 2)
    return {
        "processed_mb": proc_mb,
        "models_mb": mod_mb,
        "total_combined_mb": total_mb,
        "budget_limit_mb": 62.0,
        "delta_vs_v3_baseline_mb": round(total_mb - 57.24, 2),
        "remaining_headroom_mb": round(62.0 - total_mb, 2),
        "under_62mb_limit": total_mb <= 62.0,
        "v4_cohort_curves_kb": curves_kb,
        "processed_files_mb": proc_files,
        "models_files_mb": mod_files,
    }


def main() -> None:
    t0 = time.perf_counter()
    ps, player_cluster_summary, player_archetypes = run_player_embeddings_and_clustering()
    _, club_cluster_summary, club_archetypes = run_club_embeddings_and_clustering()
    curves_payload = build_v4_cohort_curves(ps, player_archetypes, club_archetypes)
    storage = audit_final_storage()

    step1_path = INTERIM_DIR / "phase14_step1_metrics.json"
    step1 = json.loads(step1_path.read_text(encoding="utf-8")) if step1_path.exists() else {}

    consolidated = {
        "phase": "Phase 14 — Longitudinal v4.0 Enrichment, Dual Temporal Granularity & Offline 2D/3D Embeddings",
        "step2_elapsed_seconds": round(time.perf_counter() - t0, 2),
        "storage_audit": storage,
        "step1_temporal_age_clubs": step1,
        "step2_player_embeddings_clustering": player_cluster_summary,
        "step2_club_embeddings_clustering": club_cluster_summary,
        "step2_cohort_curves_summary": {
            "file": "app/assets/v4_cohort_curves.json",
            "size_kb": storage["v4_cohort_curves_kb"],
            "positions": list(curves_payload["cohort_curves_by_position"].keys()),
            "regressions_by_position": curves_payload["regressions_by_position"],
        },
    }
    out_path = INTERIM_DIR / "phase14_metrics.json"
    out_path.write_text(json.dumps(consolidated, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"Phase 14 Step 2 complete in {consolidated['step2_elapsed_seconds']}s -> "
        f"{out_path.relative_to(PROJECT_ROOT)}"
    )
    for pos, m in player_cluster_summary["by_position"].items():
        print(
            f"  PLAYER {pos} (n={m['n_samples']}, k={m['n_clusters']}): "
            f"Sil={m['silhouette_scaled_features']:.4f}, CH={m['calinski_harabasz_scaled_features']:.1f}, "
            f"PCA_var={m['pca_cumulative_variance']*100:.1f}%"
        )
    cm = club_cluster_summary
    print(
        f"  CLUBS (n={cm['n_club_seasons_tactical']}, k={cm['n_clusters']}): "
        f"Sil={cm['silhouette_scaled_features']:.4f}, CH={cm['calinski_harabasz_scaled_features']:.1f}, "
        f"PCA_var={cm['pca_cumulative_variance']*100:.1f}%"
    )
    print(
        f"TOTAL COMBINED STORAGE: {storage['total_combined_mb']} MB / 62.0 MB "
        f"(+{storage['delta_vs_v3_baseline_mb']} MB vs v3.0, headroom={storage['remaining_headroom_mb']} MB)"
    )


if __name__ == "__main__":
    main()
