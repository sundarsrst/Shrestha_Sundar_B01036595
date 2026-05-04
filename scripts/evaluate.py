#!/usr/bin/env python
"""
Entry point: full evaluation on held-out test set with confusion matrix.
Usage:
  python scripts/evaluate.py --config configs/cnn_resnet18.yaml --checkpoint outputs/checkpoints/resnet18_fold0_best.pt
"""
import argparse
import sys

sys.path.insert(0, ".")
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import confusion_matrix

from src.data.dataset import SpectrogramDataset
from src.evaluation.metrics import compute_metrics, save_metrics
from src.models.model_factory import get_model
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config
from src.utils.logger import get_logger

log = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = Path(cfg.paths.data_root)
    figures_dir = Path(cfg.paths.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(data_root / "processed" / "splits" / "test.csv")
    spec_dir = data_root / "processed" / "spectrograms"
    dataset = SpectrogramDataset(test_df, spec_dir)
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False)

    model = get_model(cfg)
    load_checkpoint(args.checkpoint, model, device)
    model.to(device).eval()

    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for inputs, labels in loader:
            logits = model(inputs.to(device)).squeeze(-1)
            probs = torch.sigmoid(logits).cpu().tolist()
            preds = [int(p > 0.5) for p in (probs if isinstance(probs, list) else [probs])]
            all_probs.extend(probs if isinstance(probs, list) else [probs])
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    metrics = compute_metrics(all_labels, all_preds, all_probs)
    log.info(f"Test metrics: {metrics}")

    # Save predictions CSV for notebook 03 McNemar test
    preds_df = pd.DataFrame({"y_true": all_labels, "y_pred": all_preds, "prob_fake": all_probs})
    preds_path = Path(cfg.paths.metrics_dir) / f"{cfg.model.name}_test_predictions.csv"
    preds_df.to_csv(preds_path, index=False)
    log.info(f"Predictions saved to {preds_path}")

    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"])
    ax.set_title(f"Confusion Matrix — {cfg.model.name}")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    cm_path = figures_dir / f"{cfg.model.name}_confusion_matrix.png"
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"Confusion matrix saved to {cm_path}")

    save_metrics(metrics, Path(cfg.paths.metrics_dir) / f"{cfg.model.name}_test_metrics.json")


if __name__ == "__main__":
    main()
