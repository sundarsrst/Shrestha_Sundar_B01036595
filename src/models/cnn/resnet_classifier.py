"""
ResNet-18 fine-tuned for Mel-spectrogram deepfake classification.
Input: (B, 1, 128, 313)
Output: (B, 1) logit
GradCAM target layer: model.backbone.layer4[-1]
"""
import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class ResNetClassifier(nn.Module):
    def __init__(self, pretrained: bool = True, freeze_layers: int = 2, dropout: float = 0.5):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)

        # Replace conv1 to accept 1-channel (mono spectrogram) input directly
        backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

        # Replace FC head with identity — we apply our own classifier below
        backbone.fc = nn.Identity()

        self.backbone = backbone

        # Freeze early pretrained layers.
        # NOTE: conv1 was replaced with a random-init 1-channel layer, so its output
        # distribution is completely different from the 3-channel ImageNet conv1 that
        # bn1's gamma/beta were trained for. bn1 MUST remain trainable so it can adapt
        # its scale/shift to the new input distribution — freezing it causes gradient
        # instability (periodic val_f1 collapses to ~0.24 observed in training curves).
        # freeze_layers=1 → freeze layer1 + layer2 (ImageNet mid-level features)
        # freeze_layers=2 → same (bn1 always trainable regardless of freeze_layers)
        freeze_targets = []
        if freeze_layers >= 1:
            freeze_targets += [self.backbone.layer1, self.backbone.layer2]
        for module in freeze_targets:
            for param in module.parameters():
                param.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # backbone.forward() handles conv1→bn1→relu→maxpool→layer1-4→avgpool→flatten
        x = self.backbone(x)   # (B, 512)
        return self.classifier(x)

    @property
    def gradcam_target_layer(self):
        return self.backbone.layer4[-1]
