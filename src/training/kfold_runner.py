from __future__ import annotations
"""
K-Fold cross-validation orchestrator.
"""
from pathlib import Path

import mlflow
import pandas as pd
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, WeightedRandomSampler

from src.data.dataset import SpectrogramDataset, WaveformDataset
from src.models.model_factory import get_model
from src.training.trainer import Trainer
from src.utils.logger import get_logger
from src.utils.seed import set_seed

log = get_logger(__name__)


def _make_sampler(df: pd.DataFrame) -> WeightedRandomSampler:
    counts = df["label"].value_counts()
    weights = df["label"].map(lambda l: 1.0 / counts[l]).values
    return WeightedRandomSampler(weights, len(weights))


def run_kfold(cfg: DictConfig, spec_dir: str | Path, splits_dir: str | Path, wave_dir: str | Path | None = None) -> list[dict]:
    set_seed(cfg.training.seed)
    splits_dir = Path(splits_dir)
    spec_dir = Path(spec_dir)
    wave_dir = Path(wave_dir) if wave_dir else None
    model_name = cfg.model.name
    is_waveform = model_name == "wav2vec2"

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    fold_results = []

    with mlflow.start_run(run_name=f"{model_name}_kfold"):
        mlflow.log_params({"model": model_name, "k_folds": cfg.training.k_folds})

        for fold in range(cfg.training.k_folds):
            train_df = pd.read_csv(splits_dir / f"fold_{fold}_train.csv")
            val_df = pd.read_csv(splits_dir / f"fold_{fold}_val.csv")

            # Debug mode: limit to N samples per class to keep runs fast on CPU
            debug_n = cfg.data.get("debug_samples", None)
            if debug_n:
                train_df = (
                    train_df.groupby("label", group_keys=False)
                    .apply(lambda g: g.sample(min(debug_n, len(g)), random_state=42))
                    .reset_index(drop=True)
                )
                val_df = (
                    val_df.groupby("label", group_keys=False)
                    .apply(lambda g: g.sample(min(debug_n // 5, len(g)), random_state=42))
                    .reset_index(drop=True)
                )
                log.info(f"Debug mode: train={len(train_df)}, val={len(val_df)}")

            if is_waveform:
                train_ds = WaveformDataset(train_df, cfg.data.sample_rate, cfg.data.duration_seconds,
                                           spec_dir=spec_dir, wave_dir=wave_dir)
                val_ds   = WaveformDataset(val_df,   cfg.data.sample_rate, cfg.data.duration_seconds,
                                           spec_dir=spec_dir, wave_dir=wave_dir)
            else:
                spec_augment = cfg.data.get("spec_augment", False)
                freq_mask_param = cfg.data.get("freq_mask_param", 27)
                time_mask_param = cfg.data.get("time_mask_param", 100)
                train_ds = SpectrogramDataset(
                    train_df, spec_dir,
                    training=spec_augment,
                    freq_mask_param=freq_mask_param,
                    time_mask_param=time_mask_param,
                )
                val_ds = SpectrogramDataset(val_df, spec_dir)

            sampler = _make_sampler(train_df)
            train_loader = DataLoader(
                train_ds, batch_size=cfg.data.batch_size,
                sampler=sampler, num_workers=cfg.data.num_workers, pin_memory=True
            )
            val_loader = DataLoader(
                val_ds, batch_size=cfg.data.batch_size,
                shuffle=False, num_workers=cfg.data.num_workers, pin_memory=True
            )

            model = get_model(cfg)
            trainer = Trainer(model, train_loader, val_loader, cfg, fold=fold)
            metrics = trainer.fit()
            fold_results.append(metrics)
            log.info(f"Fold {fold} best val_f1: {metrics.get('val_f1', 0):.4f}")

    return fold_results
