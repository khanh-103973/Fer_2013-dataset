from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torchvision import models

from src.logging_utils import load_checkpoint_state_dict


class EmotionCNN(nn.Module):
    """A custom four-block CNN, initialized randomly without external weights."""

    def __init__(self, num_classes: int = 7, dropout_rate: float = 0.4):
        super().__init__()
        layers = []
        in_channels = 3
        for channels in (32, 64, 128, 256):
            layers.extend([
                nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ])
            in_channels = channels
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(128, num_classes),
        )
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(images)))


def get_emotion_classifier(
    num_classes: int = 7,
    dropout_rate: float = 0.4,
    pretrained: bool = False,
    checkpoint_path: Optional[str] = None,
    device: Optional[torch.device] = None,
    architecture: str = "resnet50",
) -> nn.Module:
    """Build a custom CNN or ResNet-50; random initialization is the default."""
    if architecture == "cnn":
        if pretrained:
            raise ValueError("The custom CNN has no pretrained weights.")
        backbone: nn.Module = EmotionCNN(num_classes, dropout_rate)
    elif architecture == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate / 2),
            nn.Linear(512, num_classes),
        )
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    if checkpoint_path:
        target_device = device if device is not None else torch.device("cpu")
        state_dict = load_checkpoint_state_dict(Path(checkpoint_path), map_location=target_device)
        backbone.load_state_dict(state_dict)

    return backbone
