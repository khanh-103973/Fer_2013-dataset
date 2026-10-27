import os
from typing import Optional

import torch
import torch.nn as nn
from torchvision import models


def get_emotion_classifier(
    num_classes: int = 7,
    dropout_rate: float = 0.4,
    pretrained: bool = True,
    checkpoint_path: Optional[str] = None,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Xây dựng mạng phân loại cảm xúc dựa trên kiến trúc ResNet50 tiền huấn luyện.

    Args:
        num_classes: Số lượng nhãn cảm xúc đầu ra (mặc định 7).
        dropout_rate: Tỷ lệ dropout để chống overfitting trên tập dữ liệu nhỏ.
        pretrained: Tải trọng số ImageNet tiền huấn luyện của ResNet50.
        checkpoint_path: Đường dẫn tới file trọng số .pth đã huấn luyện trước.
        device: Thiết bị tính toán (CPU hoặc GPU).

    Returns:
        Mô hình PyTorch sẵn sàng huấn luyện hoặc suy luận.
    """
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

    if checkpoint_path and os.path.exists(checkpoint_path):
        target_device = device if device is not None else torch.device("cpu")
        state_dict = torch.load(checkpoint_path, map_location=target_device)
        # Xử lý trường hợp checkpoint lưu dict dạng {'model_state_dict': ...} hoặc chỉ state_dict
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        backbone.load_state_dict(state_dict)
        print(f"[Model] Đã tải thành công trọng số từ: {checkpoint_path}")

    return backbone
