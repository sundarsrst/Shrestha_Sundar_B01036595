"""
SHAP explanations for both CNN (DeepExplainer) and Wav2Vec2 (GradientExplainer).
Run as offline batch job only — 2-5 min/sample on CPU.
"""
import numpy as np
import shap
import torch
import torch.nn as nn

from src.utils.logger import get_logger

log = get_logger(__name__)


def get_shap_values_cnn(
    model: nn.Module,
    background: torch.Tensor,
    inputs: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """
    DeepExplainer for ResNet-18 (spectrogram).
    background: (N_bg, 1, H, W) — 50-100 samples
    inputs: (N, 1, H, W)
    Returns: SHAP values (N, 1, H, W)
    """
    model.eval()
    explainer = shap.DeepExplainer(model, background.to(device))
    shap_values = explainer.shap_values(inputs.to(device))
    return np.array(shap_values)


def get_shap_values_wav2vec2(
    model: nn.Module,
    background: torch.Tensor,
    inputs: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    """
    GradientExplainer for Wav2Vec2 (faster than DeepExplainer on long sequences).
    background: (N_bg, T)
    inputs: (N, T)
    Returns: SHAP values (N, T)
    """
    model.eval()
    explainer = shap.GradientExplainer(model, background.to(device))
    shap_values = explainer.shap_values(inputs.to(device))
    return np.array(shap_values)
