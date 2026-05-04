from __future__ import annotations
"""
Visualisation helpers: overlay Grad-CAM / SHAP maps on Mel-spectrograms.
Also computes the XAI Consistency Score (cosine similarity between maps).
"""
import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless-safe — works on GCP and local
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.spatial.distance import cosine


def overlay_heatmap(
    spectrogram: np.ndarray,
    heatmap: np.ndarray,
    title: str = "Grad-CAM",
    alpha: float = 0.5,
    save_path: str | Path | None = None,
) -> np.ndarray:
    """
    Overlay a (H, W) heatmap on a (H, W) spectrogram.
    Returns the RGBA image as uint8 numpy array.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].imshow(spectrogram, aspect="auto", origin="lower", cmap="magma")
    axes[0].set_title("Mel Spectrogram")
    axes[0].set_xlabel("Time")
    axes[0].set_ylabel("Mel Frequency")

    axes[1].imshow(spectrogram, aspect="auto", origin="lower", cmap="magma", alpha=1 - alpha)
    axes[1].imshow(heatmap, aspect="auto", origin="lower", cmap="jet", alpha=alpha)
    axes[1].set_title(title)
    axes[1].set_xlabel("Time")

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=100, bbox_inches="tight")
    buf.seek(0)
    img = np.array(Image.open(buf).convert("RGB"))
    plt.close(fig)
    return img


def xai_consistency_score(
    gradcam_map: np.ndarray,
    shap_map: np.ndarray,
) -> float:
    """
    Cosine similarity between flattened Grad-CAM and SHAP maps.
    Range [0, 1]. Higher = methods agree = more forensically reliable prediction.
    """
    gc = gradcam_map.flatten().astype(np.float64)
    sh = np.abs(shap_map).flatten().astype(np.float64)
    if gc.std() < 1e-8 or sh.std() < 1e-8:
        return 0.0
    return float(1.0 - cosine(gc, sh))


def plot_shap_bar(
    shap_values: np.ndarray,
    feature_names: list[str] | None = None,
    top_k: int = 20,
    save_path: str | Path | None = None,
) -> None:
    """Bar chart of top-k SHAP feature importances (mean absolute value)."""
    mean_abs = np.abs(shap_values).mean(axis=tuple(range(shap_values.ndim - 1)))
    if mean_abs.ndim > 1:
        mean_abs = mean_abs.flatten()
    top_idx = np.argsort(mean_abs)[-top_k:][::-1]

    fig, ax = plt.subplots(figsize=(8, 5))
    labels = [feature_names[i] if feature_names else f"Feature {i}" for i in top_idx]
    ax.barh(labels, mean_abs[top_idx])
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Top SHAP Features")
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
