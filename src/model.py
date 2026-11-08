import os
from typing import Optional

import torch
import torch.nn as nn
from torchvision import models


class EmotionCNN(nn.Module):
    """A custom four-block CNN, initialized randomly without external weights."""

    def __init__(self, num_classes=7, dropout_rate=0.4):
        super().__init__()
        layers = []
        in_channels = 3
        for channels in (32, 64, 128, 256):
            layers.extend([
                nn.Conv2d(in_channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
                nn.Conv2d(channels, channels, 3, padding=1, bias=False),
                nn.BatchNorm2d(channels), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            ])
            in_channels = channels
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout_rate), nn.Linear(256, 128),
            nn.ReLU(inplace=True), nn.Dropout(dropout_rate / 2), nn.Linear(128, num_classes),
        )
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                nn.init.kaiming_normal_(layer.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, images):
        return self.classifier(self.pool(self.features(images)))


def get_emotion_classifier(
    num_classes: int = 7,
    dropout_rate: float = 0.4,
    pretrained: bool = False,
    checkpoint_path: Optional[str] = None,
    device: Optional[torch.device] = None,
    architecture: str = "resnet50",
) -> nn.Module:
    """Build a custom CNN or ResNet-50; random initialization is the default.

    Args:
        num_classes: Số lượng nhãn cảm xúc đầu ra (mặc định 7).
        dropout_rate: Tỷ lệ dropout để chống overfitting trên tập dữ liệu nhỏ.
        pretrained: Tải trọng số ImageNet tiền huấn luyện của ResNet50.
        checkpoint_path: Đường dẫn tới file trọng số .pth đã huấn luyện trước.
        device: Thiết bị tính toán (CPU hoặc GPU).

    Returns:
        Mô hình PyTorch sẵn sàng huấn luyện hoặc suy luận.
    """
    if architecture == "cnn":
        if pretrained:
            raise ValueError("The custom CNN has no pretrained weights.")
        backbone = EmotionCNN(num_classes, dropout_rate)
    elif architecture == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate), nn.Linear(in_features, 512),
            nn.BatchNorm1d(512), nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate / 2), nn.Linear(512, num_classes),
        )
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    if checkpoint_path:
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(checkpoint_path)
        target_device = device if device is not None else torch.device("cpu")
        state_dict = torch.load(checkpoint_path, map_location=target_device, weights_only=True)
        # Xử lý trường hợp checkpoint lưu dict dạng {'model_state_dict': ...} hoặc chỉ state_dict
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        backbone.load_state_dict(state_dict)
        print(f"[Model] Đã tải thành công trọng số từ: {checkpoint_path}")

    return backbone
