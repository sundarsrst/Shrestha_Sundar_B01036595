"""
XAI quality / faithfulness metrics for audio deepfake detection.

Metrics:
  1. Insertion AUC  — progressively insert top-attributed regions; AUC of model confidence
  2. Deletion AUC   — progressively delete top-attributed regions; AUC of model confidence
  3. XAI Consistency Score — cosine similarity between Grad-CAM and SHAP maps 
  4. Explanation Stability — map similarity before/after audio post-processing
"""
import numpy as np
import torch
import torch.nn as nn
from scipy.spatial.distance import cosine

from src.utils.logger import get_logger

log = get_logger(__name__)


def _mask_spectrogram(spec: np.ndarray, mask: np.ndarray, mode: str = "zero") -> np.ndarray:
    """Apply a binary mask (1=keep, 0=remove) to a spectrogram."""
    out = spec.copy()
    if mode == "zero":
        out[mask == 0] = 0.0
    elif mode == "mean":
        out[mask == 0] = spec.mean()
    return out


def insertion_deletion_auc(
    model: nn.Module,
    spectrogram: np.ndarray,
    attribution_map: np.ndarray,
    device: torch.device,
    steps: int = 20,
    mode: str = "deletion",
) -> float:
    """
    Compute insertion or deletion AUC.
    mode='deletion': mask top-k attributed pixels progressively, measure confidence drop.
    mode='insertion': build image from top-k attributed pixels progressively.
    Returns AUC score (higher deletion-AUC = explanation identifies important regions).
    """
    model.eval()
    flat_attr = attribution_map.flatten()
    sorted_idx = np.argsort(flat_attr)[::-1]  # highest attribution first
    total_pixels = len(flat_attr)
    confidences = []

    for step in range(steps + 1):
        k = int((step / steps) * total_pixels)
        mask = np.ones(total_pixels, dtype=float)
        if mode == "deletion":
            mask[sorted_idx[:k]] = 0  # remove top-k
        else:
            mask[:] = 0
            mask[sorted_idx[:k]] = 1  # keep only top-k

        masked = _mask_spectrogram(spectrogram, mask.reshape(spectrogram.shape))
        tensor = torch.from_numpy(masked).float().unsqueeze(0).unsqueeze(0).to(device)

        with torch.no_grad():
            logit = model(tensor).squeeze()
            conf = torch.sigmoid(logit).item()
        confidences.append(conf)

    auc = float(np.trapz(confidences, dx=1 / steps))
    return auc


def explanation_stability(
    map_before: np.ndarray,
    map_after: np.ndarray,
) -> float:
    """
    Cosine similarity between explanation maps before/after audio post-processing.
    Range [0, 1]. High = explanations are stable under perturbation.
    """
    a = map_before.flatten().astype(np.float64)
    b = map_after.flatten().astype(np.float64)
    if a.std() < 1e-8 or b.std() < 1e-8:
        return 0.0
    return float(1.0 - cosine(a, b))
