"""
Wav2Vec2 fine-tuned for raw waveform deepfake classification.
Input: (B, 80000)  — 5s at 16kHz
Output: (B, 1) logit
Two-phase training: freeze feature extractor for first N epochs.
"""
import torch
import torch.nn as nn
from transformers import Wav2Vec2Model


class Wav2Vec2Classifier(nn.Module):
    def __init__(
        self,
        pretrained_model: str = "facebook/wav2vec2-base",
        dropout: float = 0.1,
        hidden_dim: int = 256,
    ):
        super().__init__()
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(pretrained_model)
        hidden_size = self.wav2vec2.config.hidden_size  # 768 for wav2vec2-base

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

        # Start with feature extractor frozen
        self.freeze_feature_extractor()

    def freeze_feature_extractor(self) -> None:
        for param in self.wav2vec2.feature_extractor.parameters():
            param.requires_grad = False

    def unfreeze_feature_extractor(self) -> None:
        for param in self.wav2vec2.feature_extractor.parameters():
            param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T)
        outputs = self.wav2vec2(x)
        hidden_states = outputs.last_hidden_state  # (B, seq_len, hidden_size)
        pooled = hidden_states.mean(dim=1)          # (B, hidden_size)
        return self.classifier(pooled)
