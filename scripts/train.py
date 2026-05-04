#!/usr/bin/env python
"""
Entry point: train a model with K-Fold cross-validation.
Usage:
  python scripts/train.py --config configs/cnn_resnet18.yaml
  python scripts/train.py --config configs/transformer_wav2vec2.yaml --debug
  python scripts/train.py --config configs/cnn_resnet18.yaml training.learning_rate=5e-5
"""
import argparse
import sys

sys.path.insert(0, ".")
from pathlib import Path

import numpy as np

from src.evaluation.metrics import aggregate_fold_metrics, save_metrics
from src.training.kfold_runner import run_kfold
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.utils.seed import set_seed

log = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/cnn_resnet18.yaml")
    parser.add_argument("--debug", action="store_true", help="Use tiny dataset (100 samples/class, 2 epochs)")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args()

    overrides = args.overrides
    if args.debug:
        overrides += ["training.epochs=2", "data.batch_size=8", "data.debug_samples=100", "training.k_folds=1"]

    cfg = load_config(args.config, overrides)
    set_seed(cfg.training.seed)

    data_root = Path(cfg.paths.data_root)
    spec_dir = data_root / "processed" / "spectrograms"
    splits_dir = data_root / "processed" / "splits"
    wave_dir = data_root / "processed" / "waveforms_16k"
    wave_dir = wave_dir if wave_dir.exists() else None
    if wave_dir:
        log.info(f"Pre-computed waveforms found at {wave_dir} — skipping Griffin-Lim at runtime")
    else:
        log.warning("No pre-computed waveforms found — WaveformDataset will use slow Griffin-Lim fallback")

    log.info(f"Training model: {cfg.model.name} | debug={args.debug}")
    fold_results = run_kfold(cfg, spec_dir, splits_dir, wave_dir=wave_dir)

    agg = aggregate_fold_metrics(fold_results)
    log.info(f"Aggregate results: {agg}")

    out_path = Path(cfg.paths.metrics_dir) / f"{cfg.model.name}_kfold_results.json"
    save_metrics({"fold_results": fold_results, "aggregate": agg}, out_path)
    log.info(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
