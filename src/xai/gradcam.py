from __future__ import annotations
"""
Grad-CAM via Captum for ResNet-18 spectrogram classifier.
Produces (H, W) attribution maps matching input spectrogram shape.
"""
import numpy as np
import torch
from captum.attr import LayerGradCam, LayerAttribution

from src.utils.logger import get_logger

log = get_logger(__name__)


def compute_gradcam(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
    target_class: int = 1,
) -> np.ndarray:
    """
    Args:
        model: ResNetClassifier with .gradcam_target_layer property
        input_tensor: (1, 1, H, W) — single spectrogram
        target_class: 1=fake, 0=real
    Returns:
        attribution: (H, W) numpy array, values in [0, 1]
    """
    model.eval()
    target_layer = model.gradcam_target_layer
    explainer = LayerGradCam(model, target_layer)

    attributions = explainer.attribute(
        input_tensor,
        target=None,   # binary — gradient flows through sigmoid automatically
        relu_attributions=True,
    )
    # Upsample to input spectrogram shape
    upsampled = LayerAttribution.interpolate(
        attributions, (input_tensor.shape[-2], input_tensor.shape[-1])
    )
    attr_np = upsampled.squeeze().detach().cpu().numpy()
    # Normalise to [0, 1]
    denom = attr_np.max() - attr_np.min() + 1e-8
    return (attr_np - attr_np.min()) / denom


def batch_gradcam(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
) -> list[np.ndarray]:
    results = []
    for i in range(0, len(inputs), batch_size):
        batch = inputs[i : i + batch_size].to(device)
        for j in range(len(batch)):
            attr = compute_gradcam(model, batch[j : j + 1])
            results.append(attr)
    return results
