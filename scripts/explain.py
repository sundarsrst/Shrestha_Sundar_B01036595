#!/usr/bin/env python
"""
Entry point: generate Grad-CAM + SHAP explanations for test samples.
Also computes XAI Consistency Score.
Usage:
  python scripts/explain.py --config configs/cnn_resnet18.yaml --checkpoint outputs/checkpoints/resnet18_fold0_best.pt
"""
import argparse
import sys

sys.path.insert(0, ".")
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data.dataset import SpectrogramDataset
from src.models.model_factory import get_model
from src.utils.checkpoint import load_checkpoint
from src.utils.config import load_config
from src.utils.logger import get_logger
from src.xai.gradcam import compute_gradcam
from src.xai.shap_explainer import get_shap_values_cnn
from src.xai.visualizer import overlay_heatmap, xai_consistency_score

log = get_logger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--n_samples", type=int, default=50, help="Number of test samples to explain")
    parser.add_argument("--n_background", type=int, default=100, help="SHAP background samples")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = Path(cfg.paths.data_root)
    xai_dir = Path(cfg.paths.xai_dir)
    xai_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(data_root / "processed" / "splits" / "test.csv")
    train_df = pd.read_csv(data_root / "processed" / "splits" / "fold_0_train.csv")
    spec_dir = data_root / "processed" / "spectrograms"

    model = get_model(cfg)
    load_checkpoint(args.checkpoint, model, device)
    model.to(device).eval()

    # Background dataset for SHAP
    bg_df = train_df.sample(min(args.n_background, len(train_df)), random_state=42)
    bg_ds = SpectrogramDataset(bg_df, spec_dir)
    bg_tensors = torch.stack([bg_ds[i][0] for i in range(len(bg_ds))]).to(device)

    # Samples to explain
    explain_df = test_df.sample(min(args.n_samples, len(test_df)), random_state=0)
    explain_ds = SpectrogramDataset(explain_df, spec_dir)

    consistency_scores = []
    for i in range(len(explain_ds)):
        spec_tensor, label = explain_ds[i]
        inp = spec_tensor.unsqueeze(0).to(device)
        spec_np = spec_tensor.squeeze().numpy()

        # Grad-CAM
        gc_map = compute_gradcam(model, inp)
        gc_img = overlay_heatmap(spec_np, gc_map, title="Grad-CAM", save_path=xai_dir / f"gradcam_{i:04d}.png")

        # SHAP
        shap_vals = get_shap_values_cnn(model, bg_tensors, inp, device)
        shap_map = shap_vals[0].squeeze()  # (H, W)
        np.save(xai_dir / f"shap_{i:04d}.npy", shap_map)
        np.save(xai_dir / f"gradcam_{i:04d}.npy", gc_map)

        # XAI Consistency Score
        cs = xai_consistency_score(gc_map, shap_map)
        consistency_scores.append(cs)

        if i % 10 == 0:
            log.info(f"Sample {i}/{len(explain_ds)} | consistency_score={cs:.4f}")

    mean_cs = float(np.mean(consistency_scores))
    log.info(f"\nMean XAI Consistency Score: {mean_cs:.4f}")
    np.save(xai_dir / "consistency_scores.npy", np.array(consistency_scores))


if __name__ == "__main__":
    main()
