"""Architecture 3: PyTorch Hybrid Tabular + Entity Embeddings Network (`FootballHybridNet`).

Trained on Top-5 EU xG dataset (features_top5_xg_360.parquet):
- Train: season_start_year <= 2022
- Validation & Temperature Scaling: season_start_year == 2023
- Blind Out-of-Time Test: season_start_year >= 2024

Saves compact float32 checkpoint: models/nn_top5_embeddings.pt (< 1.5 MB)
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.special import softmax
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, TensorDataset

from src.models.common import (
    INTERIM_DIR,
    MODELS_DIR,
    PROCESSED_DIR,
    assert_no_leakage_features,
    encode_target,
    evaluate_predictions,
    fit_temperature_scaling,
    multiclass_log_loss,
    normalize_simplex,
    temporal_split_masks,
)
from src.models.train_lgbm import (
    GLOBAL_STATS_FEATURES,
    OPENING_MARKET_FEATURES,
    TOP5_XG_EXTRA_FEATURES,
    attach_opening_overround,
)


NN_NUMERICAL_FEATURES = [
    c for c in (GLOBAL_STATS_FEATURES + OPENING_MARKET_FEATURES + TOP5_XG_EXTRA_FEATURES)
    if c != "league_id_cat"
]


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


class ResidualBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.25) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class FootballHybridNet(nn.Module):
    """Tabular + Team/League Entity Embeddings architecture with residual MLP blocks."""

    def __init__(
        self,
        num_features: int,
        num_teams: int,
        num_leagues: int,
        team_emb_dim: int = 12,
        league_emb_dim: int = 4,
        hidden_dim: int = 96,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.team_emb = nn.Embedding(num_teams, team_emb_dim, padding_idx=0)
        self.league_emb = nn.Embedding(num_leagues, league_emb_dim, padding_idx=0)

        in_dim = num_features + (3 * team_emb_dim) + league_emb_dim
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.res1 = ResidualBlock(hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(48, 3),
        )

    def forward(
        self,
        x_num: torch.Tensor,
        h_idx: torch.Tensor,
        a_idx: torch.Tensor,
        lg_idx: torch.Tensor,
    ) -> torch.Tensor:
        eh = self.team_emb(h_idx)
        ea = self.team_emb(a_idx)
        el = self.league_emb(lg_idx)
        z = torch.cat([x_num, eh, ea, eh - ea, el], dim=1)
        h = self.input_proj(z)
        h = self.res1(h)
        return self.head(h)


def build_vocab(values: pd.Series) -> dict[str, int]:
    """Build 1-based vocab with 0 reserved for <UNK>."""
    uniq = sorted(values.astype(str).unique().tolist())
    return {v: idx + 1 for idx, v in enumerate(uniq)}


def encode_vocab(series: pd.Series, vocab: dict[str, int]) -> np.ndarray:
    return series.astype(str).map(vocab).fillna(0).astype(np.int64).to_numpy()


def predict_nn_checkpoint(ckpt: dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    df_local = df.copy()
    if "overround_open" not in df_local.columns:
        df_local = attach_opening_overround(df_local)

    features = ckpt["features"]
    X_raw = df_local[features].to_numpy(dtype=np.float32)

    medians = np.asarray(ckpt["imputer_medians"], dtype=np.float32)
    center = np.asarray(ckpt["scaler_center"], dtype=np.float32)
    scale = np.asarray(ckpt["scaler_scale"], dtype=np.float32)

    X_imp = np.where(np.isnan(X_raw), medians[None, :], X_raw)
    X_scl = np.clip((X_imp - center[None, :]) / np.where(scale == 0, 1.0, scale)[None, :], -8.0, 8.0)

    h_idx = encode_vocab(df_local["home_team_id"], ckpt["team_vocab"])
    a_idx = encode_vocab(df_local["away_team_id"], ckpt["team_vocab"])
    lg_idx = encode_vocab(df_local["league_code"], ckpt["league_vocab"])

    cfg = ckpt["arch_config"]
    model = FootballHybridNet(**cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with torch.no_grad():
        logits = model(
            torch.from_numpy(X_scl.astype(np.float32)),
            torch.from_numpy(h_idx),
            torch.from_numpy(a_idx),
            torch.from_numpy(lg_idx),
        ).numpy()

    temp = float(ckpt["temperature"])
    return normalize_simplex(softmax(logits / temp, axis=1))


def main() -> None:
    t0 = time.perf_counter()
    seed_everything(42)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)

    assert_no_leakage_features(NN_NUMERICAL_FEATURES)
    df = attach_opening_overround(pd.read_parquet(PROCESSED_DIR / "features_top5_xg_360.parquet"))
    train_mask, val_mask, test_mask = temporal_split_masks(df)
    y = encode_target(df["ftr"])

    # Fit vocabs & numerical preprocessing EXCLUSIVELY on Train (<= 2022)
    train_teams = pd.concat([df.loc[train_mask, "home_team_id"], df.loc[train_mask, "away_team_id"]])
    team_vocab = build_vocab(train_teams)
    league_vocab = build_vocab(df.loc[train_mask, "league_code"])

    imputer = SimpleImputer(strategy="median")
    scaler = RobustScaler()

    X_train_raw = df.loc[train_mask, NN_NUMERICAL_FEATURES].to_numpy(dtype=np.float32)
    X_val_raw = df.loc[val_mask, NN_NUMERICAL_FEATURES].to_numpy(dtype=np.float32)
    X_test_raw = df.loc[test_mask, NN_NUMERICAL_FEATURES].to_numpy(dtype=np.float32)

    X_train = np.clip(scaler.fit_transform(imputer.fit_transform(X_train_raw)), -8.0, 8.0).astype(np.float32)
    X_val = np.clip(scaler.transform(imputer.transform(X_val_raw)), -8.0, 8.0).astype(np.float32)
    X_test = np.clip(scaler.transform(imputer.transform(X_test_raw)), -8.0, 8.0).astype(np.float32)

    h_train = encode_vocab(df.loc[train_mask, "home_team_id"], team_vocab)
    a_train = encode_vocab(df.loc[train_mask, "away_team_id"], team_vocab)
    lg_train = encode_vocab(df.loc[train_mask, "league_code"], league_vocab)

    h_val = encode_vocab(df.loc[val_mask, "home_team_id"], team_vocab)
    a_val = encode_vocab(df.loc[val_mask, "away_team_id"], team_vocab)
    lg_val = encode_vocab(df.loc[val_mask, "league_code"], league_vocab)

    h_test = encode_vocab(df.loc[test_mask, "home_team_id"], team_vocab)
    a_test = encode_vocab(df.loc[test_mask, "away_team_id"], team_vocab)
    lg_test = encode_vocab(df.loc[test_mask, "league_code"], league_vocab)

    y_train = y[train_mask]
    y_val = y[val_mask]
    y_test = y[test_mask]

    train_ds = TensorDataset(
        torch.from_numpy(X_train),
        torch.from_numpy(h_train),
        torch.from_numpy(a_train),
        torch.from_numpy(lg_train),
        torch.from_numpy(y_train),
    )
    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(42))

    arch_config = {
        "num_features": len(NN_NUMERICAL_FEATURES),
        "num_teams": len(team_vocab) + 1,
        "num_leagues": len(league_vocab) + 1,
        "team_emb_dim": 12,
        "league_emb_dim": 4,
        "hidden_dim": 96,
        "dropout": 0.25,
    }
    model = FootballHybridNet(**arch_config)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-5)

    t_x_val = torch.from_numpy(X_val)
    t_h_val = torch.from_numpy(h_val)
    t_a_val = torch.from_numpy(a_val)
    t_lg_val = torch.from_numpy(lg_val)

    best_val_ll = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_val_logits: np.ndarray | None = None
    no_improve = 0

    for epoch in range(1, 61):
        model.train()
        for bx, bh, ba, blg, by in train_loader:
            optimizer.zero_grad()
            logits = model(bx, bh, ba, blg)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(t_x_val, t_h_val, t_a_val, t_lg_val).numpy()
            val_probs = softmax(val_logits, axis=1)
            val_ll = multiclass_log_loss(y_val, val_probs)

        scheduler.step(val_ll)
        if val_ll < best_val_ll - 1e-5:
            best_val_ll = val_ll
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_logits = val_logits.copy()
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 10:
                break

    assert best_state is not None and best_val_logits is not None
    model.load_state_dict(best_state)

    # Temperature Scaling strictly on Val (2023)
    temp = fit_temperature_scaling(best_val_logits, y_val)
    val_ll_cal = multiclass_log_loss(y_val, softmax(best_val_logits / temp, axis=1))

    ckpt = {
        "name": "nn_top5_embeddings",
        "arch_config": arch_config,
        "state_dict": best_state,
        "features": NN_NUMERICAL_FEATURES,
        "team_vocab": team_vocab,
        "league_vocab": league_vocab,
        "imputer_medians": imputer.statistics_.astype(np.float32).tolist(),
        "scaler_center": scaler.center_.astype(np.float32).tolist(),
        "scaler_scale": scaler.scale_.astype(np.float32).tolist(),
        "temperature": temp,
        "best_epoch": best_epoch,
    }
    save_path = MODELS_DIR / "nn_top5_embeddings.pt"
    torch.save(ckpt, save_path)

    splits_eval = {}
    for sname, mask in [("train", train_mask), ("val", val_mask), ("test", test_mask)]:
        p = predict_nn_checkpoint(ckpt, df.loc[mask])
        splits_eval[sname] = evaluate_predictions(y[mask], p)

    # Count unseen teams in Val/Test mapped to <UNK>
    test_teams_all = set(df.loc[test_mask, "home_team_id"].astype(str)) | set(df.loc[test_mask, "away_team_id"].astype(str))
    unseen_test_teams = sorted(t for t in test_teams_all if t not in team_vocab)

    summary = {
        "name": "nn_top5_embeddings",
        "n_features": len(NN_NUMERICAL_FEATURES),
        "features": NN_NUMERICAL_FEATURES,
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "team_vocab_size_train": len(team_vocab),
        "unseen_test_teams_mapped_to_unk": unseen_test_teams,
        "best_epoch": best_epoch,
        "val_log_loss_raw": round(best_val_ll, 5),
        "val_log_loss_temp_scaled": round(val_ll_cal, 5),
        "temperature": round(temp, 5),
        "artifact_mb": round(save_path.stat().st_size / (1024 * 1024), 4),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "splits": splits_eval,
    }
    (INTERIM_DIR / "nn_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"PyTorch HybridNet saved ({summary['artifact_mb']} MB, params={summary['num_parameters']}, "
        f"best_ep={best_epoch}, T={temp:.3f})"
    )
    print("Val:", splits_eval["val"], "| Test:", splits_eval["test"])


if __name__ == "__main__":
    main()
