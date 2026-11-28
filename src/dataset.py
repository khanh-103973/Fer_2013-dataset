from pathlib import Path
import random
from typing import Dict, List, Optional, Tuple

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.preprocessing import preprocess_face, resolve_preprocess_mode

DEFAULT_EMOTION_MAP: Dict[str, int] = {
    "angry": 0,
    "disgust": 1,
    "fear": 2,
    "happy": 3,
    "neutral": 4,
    "sad": 5,
    "surprise": 6,
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    # FER2013 numeric labels: 4=sad, 5=surprise, 6=neutral.
    "4": 5,
    "5": 6,
    "6": 4,
}


def build_transforms(img_size: int = 224, augmentation: str = "lighting") -> Tuple[A.Compose, A.Compose]:
    """Khởi tạo pipeline data augmentation cho tập huấn luyện và đánh giá.

    Tập trung mô phỏng các biến đổi ánh sáng bất lợi: đổ bóng, chói lóa, tương phản thấp.
    """
    if augmentation not in {"basic", "lighting"}:
        raise ValueError("augmentation must be 'basic' or 'lighting'")
    # Albumentations 2 warns and ignores old arguments instead of raising TypeError.
    if int(A.__version__.split(".")[0]) < 2:
        shadow_tf = A.RandomShadow(num_shadows_lower=1, num_shadows_upper=3, shadow_dimension=5, p=0.4)
        dropout_tf = A.CoarseDropout(max_holes=4, max_height=16, max_width=16, p=0.3)
    else:
        shadow_tf = A.RandomShadow(num_shadows_limit=(1, 3), shadow_dimension=5, p=0.4)
        dropout_tf = A.CoarseDropout(
            num_holes_range=(1, 4), hole_height_range=(8, 16), hole_width_range=(8, 16), p=0.3
        )

    train_transform = A.Compose(
        [
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            # Giả lập biến động sáng phức tạp
            A.RandomBrightnessContrast(brightness_limit=0.35, contrast_limit=0.35, p=0.6),
            shadow_tf,
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
            dropout_tf,
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )

    val_transform = A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )
    if augmentation == "basic":
        train_transform = A.Compose([
            A.Resize(img_size, img_size),
            A.HorizontalFlip(p=0.5),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
    return train_transform, val_transform


class RobustEmotionDataset(Dataset):
    """Dataset nhận diện cảm xúc tích hợp chuẩn hóa ánh sáng thích ứng."""

    def __init__(
        self,
        file_paths: List[str],
        labels: List[int],
        transform: Optional[A.Compose] = None,
        use_clahe: bool = True,
        use_gamma: bool = False,
        preprocess_mode: Optional[str] = None,
    ):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform
        self.preprocess_mode = resolve_preprocess_mode(preprocess_mode, use_clahe=use_clahe)
        self.use_clahe = self.preprocess_mode in {"lab_clahe", "hsv_clahe"}
        self.use_gamma = use_gamma

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        file_path = str(self.file_paths[idx])
        bgr_img = cv2.imread(file_path)
        if bgr_img is None:
            raise FileNotFoundError(f"Không thể đọc file ảnh: {file_path}")

        # Chuẩn hóa ánh sáng theo chế độ tiền xử lý (LAB CLAHE, HSV Histogram/CLAHE, RGB Histogram, hoặc RGB)
        rgb_img = preprocess_face(bgr_img, use_gamma=self.use_gamma, mode=self.preprocess_mode)

        if self.transform is not None:
            transformed = self.transform(image=rgb_img)
            tensor_img = transformed["image"]
        else:
            tensor_img = ToTensorV2()(image=rgb_img)["image"]

        target = torch.tensor(self.labels[idx], dtype=torch.long)
        return tensor_img, target


def scan_dataset_dir(split_dir: str) -> Tuple[List[str], List[int]]:
    """Tự động quét thư mục dataset dạng data/<split>/<class_name>/*.jpg|png.

    Returns:
        Tuple chứa danh sách đường dẫn file và nhãn số tương ứng.
    """
    valid_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    file_paths: List[str] = []
    labels: List[int] = []

    root_path = Path(split_dir)
    if not root_path.exists():
        return file_paths, labels

    # Tìm các thư mục con tương ứng với từng class
    subdirs = sorted([d for d in root_path.iterdir() if d.is_dir()])

    # Trường hợp thư mục rỗng hoặc ảnh nằm phẳng kèm CSV
    if not subdirs:
        return file_paths, labels

    for subdir in subdirs:
        folder_name = subdir.name.lower()
        # Some downloads contain both numeric and named copies of each class.
        # Prefer the named folder so each image is trained on only once.
        if folder_name.isdigit() and folder_name in DEFAULT_EMOTION_MAP:
            class_name = next(
                name for name, index in DEFAULT_EMOTION_MAP.items()
                if not name.isdigit() and index == DEFAULT_EMOTION_MAP[folder_name]
            )
            if any(d.name.lower() == class_name for d in subdirs):
                continue
        if folder_name in DEFAULT_EMOTION_MAP:
            class_id = DEFAULT_EMOTION_MAP[folder_name]
        else:
            continue

        for item in sorted(subdir.iterdir()):
            if item.is_file() and item.suffix.lower() in valid_exts:
                file_paths.append(str(item))
                labels.append(class_id)

    return file_paths, labels


def _seed_dataloader_worker(worker_id: int) -> None:
    """Ensure deterministic random/NumPy/Albumentations state inside each DataLoader worker."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def create_dataloader(
    split_dir: str,
    batch_size: int = 32,
    is_train: bool = True,
    img_size: int = 224,
    use_clahe: bool = True,
    use_gamma: bool = False,
    num_workers: int = 2,
    augmentation: str = "lighting",
    preprocess_mode: Optional[str] = None,
    seed: Optional[int] = None,
) -> Optional[DataLoader]:
    """Tạo DataLoader hoàn chỉnh từ đường dẫn thư mục tập train hoặc val."""
    file_paths, labels = scan_dataset_dir(split_dir)
    if not file_paths:
        return None

    train_tf, val_tf = build_transforms(img_size=img_size, augmentation=augmentation)
    tf = train_tf if is_train else val_tf

    dataset = RobustEmotionDataset(
        file_paths=file_paths,
        labels=labels,
        transform=tf,
        use_clahe=use_clahe,
        use_gamma=use_gamma,
        preprocess_mode=preprocess_mode,
    )

    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        worker_init_fn=_seed_dataloader_worker if num_workers > 0 else None,
        generator=generator,
        # The classifier uses BatchNorm1d, which cannot train on one sample.
        drop_last=is_train and len(dataset) % batch_size == 1,
    )
