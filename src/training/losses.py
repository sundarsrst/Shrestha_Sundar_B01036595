from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal loss for class imbalance. Falls back to BCE when gamma=0."""

    def __init__(self, gamma: float = 2.0, pos_weight: float | None = None):
        super().__init__()
        self.gamma = gamma
        self.pos_weight = torch.tensor([pos_weight]) if pos_weight else None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets = targets.float()
        bce = F.binary_cross_entropy_with_logits(
            logits.squeeze(), targets, pos_weight=self.pos_weight.to(logits.device) if self.pos_weight is not None else None, reduction="none"
        )
        probs = torch.sigmoid(logits.squeeze())
        p_t = probs * targets + (1 - probs) * (1 - targets)
        focal_weight = (1 - p_t) ** self.gamma
        return (focal_weight * bce).mean()
