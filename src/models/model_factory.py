"""
Model factory — returns the appropriate model from config.
"""
import torch.nn as nn
from omegaconf import DictConfig

from src.models.cnn.resnet_classifier import ResNetClassifier
from src.models.transformer.wav2vec2_classifier import Wav2Vec2Classifier


def get_model(cfg: DictConfig) -> nn.Module:
    name = cfg.model.name.lower()
    if name == "resnet18":
        return ResNetClassifier(
            pretrained=cfg.model.pretrained,
            freeze_layers=cfg.model.freeze_layers,
            dropout=cfg.model.dropout,
        )
    elif name == "wav2vec2":
        return Wav2Vec2Classifier(
            pretrained_model=cfg.model.pretrained_model,
            dropout=cfg.model.dropout,
            hidden_dim=cfg.model.hidden_dim,
        )
    else:
        raise ValueError(f"Unknown model: {name}. Choose 'resnet18' or 'wav2vec2'.")
