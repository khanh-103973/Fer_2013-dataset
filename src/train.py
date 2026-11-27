import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from sklearn.metrics import f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from src.dataset import create_dataloader, scan_dataset_dir
from src.model import get_emotion_classifier
from src.preprocessing import PREPROCESS_MODES, resolve_preprocess_mode


class FocalLoss(nn.Module):
    """Focal Loss giải quyết bài toán mất cân bằng lớp và mẫu khó phân loại."""

    def __init__(self, alpha: Optional[torch.Tensor] = None, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_loss = ((1.0 - pt) ** self.gamma) * ce_loss

        if self.alpha is not None:
            alpha_t = self.alpha.to(inputs.device)[targets]
            focal_loss = alpha_t * focal_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


def calculate_class_weights(labels: list, num_classes: int = 7) -> torch.Tensor:
    """Tính trọng số nghịch đảo tần suất xuất hiện của từng lớp cảm xúc."""
    counts = np.bincount(labels, minlength=num_classes)
    total_samples = len(labels)
    # Tránh chia cho 0 nếu lớp nào đó tạm thời không có mẫu
    counts = np.maximum(counts, 1)
    weights = total_samples / (num_classes * counts.astype(np.float32))
    # Chuẩn hóa về trung bình là 1.0
    weights = weights / np.mean(weights)
    return torch.tensor(weights, dtype=torch.float32)


def train_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Tuple[float, float]:
    """Thực thi một epoch huấn luyện."""
    model.train()
    running_loss, correct_preds, total_samples = 0.0, 0, 0

    pbar = tqdm(loader, desc="Training", leave=False, disable=not sys.stderr.isatty())
    for step, (inputs, labels) in enumerate(pbar, start=1):
        inputs, labels = inputs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device.type, enabled=scaler is not None):
            outputs = model(inputs)
            loss = criterion(outputs, labels)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()

        # Ngăn chặn nổ gradient do dữ liệu nhiễu ánh sáng
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        batch_size = inputs.size(0)
        running_loss += loss.item() * batch_size
        _, preds = torch.max(outputs, 1)
        correct_preds += torch.sum(preds == labels.data).item()
        total_samples += batch_size

        pbar.set_postfix(loss=f"{loss.item():.4f}", acc=f"{correct_preds / total_samples:.3f}")
        if not sys.stderr.isatty() and (step == 1 or step % 100 == 0):
            print(f"    Batch {step}/{len(loader)} | loss={running_loss / total_samples:.4f} "
                  f"| acc={correct_preds / total_samples:.3f}", flush=True)

    return running_loss / total_samples, correct_preds / total_samples


def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, float]:
    """Đánh giá mô hình trên tập validation, trả về (loss, accuracy, macro_f1)."""
    model.eval()
    running_loss, correct_preds, total_samples = 0.0, 0, 0
    all_preds, all_targets = [], []

    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc="Evaluating", leave=False, disable=not sys.stderr.isatty()):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            batch_size = inputs.size(0)
            running_loss += loss.item() * batch_size
            _, preds = torch.max(outputs, 1)
            correct_preds += torch.sum(preds == labels.data).item()
            total_samples += batch_size

            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(labels.cpu().numpy().tolist())

    acc = correct_preds / total_samples if total_samples > 0 else 0.0
    macro_f1 = f1_score(all_targets, all_preds, average="macro", zero_division=0)
    avg_loss = running_loss / total_samples if total_samples > 0 else 0.0

    return avg_loss, acc, float(macro_f1)


def save_checkpoint(contents, path):
    """Keep the previous complete checkpoint if saving is interrupted."""
    temporary = str(path) + ".tmp"
    torch.save(contents, temporary)
    os.replace(temporary, path)


def validate_scratch_resume(config, architecture):
    if config.get("initialization") != "random":
        raise ValueError("Checkpoint is not verified as trained from scratch. Start a new run; do not resume old pretrained runs.")
    if config.get("model") != architecture:
        raise ValueError("Checkpoint architecture does not match --model.")


def main():
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình nhận diện cảm xúc kháng biến động ánh sáng")
    parser.add_argument("--data_dir", type=str, default="data", help="Thư mục gốc chứa train/ và val/")
    parser.add_argument("--model", choices=["cnn", "resnet50"], default="resnet50")
    parser.add_argument("--epochs", type=int, default=30, help="Số lượng epoch huấn luyện")
    parser.add_argument("--batch_size", type=int, default=32, help="Kích thước batch")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate khởi tạo")
    parser.add_argument("--weight_decay", type=float, default=1e-2, help="Hệ số suy giảm trọng số AdamW")
    parser.add_argument("--img_size", type=int, default=224, help="Kích thước ảnh đầu vào")
    parser.add_argument("--loss_type", type=str, choices=["ce", "weighted_ce", "focal"], default="focal", help="Hàm mất mát")
    parser.add_argument("--no_clahe", action="store_true", help="Không sử dụng CLAHE tiền xử lý")
    parser.add_argument(
        "--preprocess_mode",
        choices=PREPROCESS_MODES,
        default=None,
        help="Chế độ xử lý ảnh: lab_clahe, hsv_hist, hsv_clahe, rgb_hist, rgb (mặc định theo --no_clahe)",
    )
    parser.add_argument("--use_gamma", action="store_true", help="Kích hoạt dynamic gamma correction")
    parser.add_argument("--weights_dir", type=str, default=None, help="Mặc định weights/<model>_scratch")
    parser.add_argument("--num_workers", type=int, default=0, help="Số worker nạp dữ liệu")
    parser.add_argument("--device", type=str, default="", help="cuda hoặc cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default="", help="Checkpoint để tiếp tục huấn luyện")
    parser.add_argument("--no_amp", action="store_true", help="Tắt mixed precision trên GPU")
    parser.add_argument("--augmentation", choices=["basic", "lighting"], default="lighting",
                        help="basic: resize/flip; lighting: thêm biến đổi ánh sáng")
    args = parser.parse_args()

    if args.batch_size < 2 or args.epochs < 1:
        parser.error("batch_size must be >= 2 and epochs must be >= 1")
    args.initialization = "random"
    if args.weights_dir is None:
        args.weights_dir = str(Path(args.resume).parent) if args.resume else f"weights/{args.model}_scratch"
    if args.resume:
        if Path(args.resume).resolve().parent != Path(args.weights_dir).resolve():
            parser.error("Resume into the original checkpoint directory so the best model remains available.")
        saved_config_path = Path(args.resume).parent / "training_config.json"
        saved_config = json.loads(saved_config_path.read_text(encoding="utf-8")) if saved_config_path.exists() else {}
        validate_scratch_resume(saved_config, args.model)
    elif any((Path(args.weights_dir) / name).exists() for name in
             ("training_config.json", "best_emotion_model.pth", "training_checkpoint.pth")):
        parser.error("Output directory contains a previous run. Use --resume or a new --weights_dir.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.weights_dir, exist_ok=True)
    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[*] Sử dụng thiết bị tính toán: {device}")

    train_dir = os.path.join(args.data_dir, "train")
    val_dir = os.path.join(args.data_dir, "val")

    use_clahe = not args.no_clahe
    preprocess_mode = resolve_preprocess_mode(args.preprocess_mode, use_clahe=use_clahe)
    args.preprocess_mode = preprocess_mode
    use_clahe = preprocess_mode in {"lab_clahe", "hsv_clahe"}
    print(f"[*] Chế độ tiền xử lý ảnh: {preprocess_mode} (gamma={args.use_gamma})")

    print(f"[*] Đang quét dữ liệu tại '{train_dir}' và '{val_dir}'...")
    train_paths, train_labels = scan_dataset_dir(train_dir)
    val_paths, val_labels = scan_dataset_dir(val_dir)

    if not train_paths:
        print(f"[!] Cảnh báo: Không tìm thấy ảnh trong thư mục '{train_dir}'.")
        print("    Vui lòng đặt ảnh vào data/train/<class_name>/ và data/val/<class_name>/")
        print("    Ví dụ nhãn: angry, disgust, fear, happy, neutral, sad, surprise")
        return

    print(f"    - Tập train: {len(train_paths)} ảnh")
    print(f"    - Tập val:   {len(val_paths)} ảnh")
    if not val_paths:
        raise ValueError("Validation images are required to select the best model.")

    train_loader = create_dataloader(
        train_dir,
        batch_size=args.batch_size,
        is_train=True,
        img_size=args.img_size,
        use_clahe=use_clahe,
        use_gamma=args.use_gamma,
        num_workers=args.num_workers,
        augmentation=args.augmentation,
        preprocess_mode=preprocess_mode,
    )
    val_loader = create_dataloader(
        val_dir,
        batch_size=args.batch_size,
        is_train=False,
        img_size=args.img_size,
        use_clahe=use_clahe,
        use_gamma=args.use_gamma,
        num_workers=args.num_workers,
        preprocess_mode=preprocess_mode,
    )

    # Khởi tạo loss function
    class_weights = calculate_class_weights(train_labels, num_classes=7).to(device)
    if args.loss_type == "weighted_ce":
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print("[*] Áp dụng weighted CrossEntropyLoss")
    elif args.loss_type == "focal":
        criterion = FocalLoss(alpha=class_weights, gamma=2.0)
        print("[*] Áp dụng FocalLoss (chống mất cân bằng dữ liệu)")
    else:
        criterion = nn.CrossEntropyLoss()
        print("[*] Áp dụng chuẩn CrossEntropyLoss")

    print(f"[*] Model: {args.model}; initialization: random (no ImageNet weights)", flush=True)
    model = get_emotion_classifier(num_classes=7, dropout_rate=0.4, pretrained=False,
                                   architecture=args.model).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" and not args.no_amp else None

    best_val_acc = -1.0
    best_weights_path = os.path.join(args.weights_dir, "best_emotion_model.pth")
    last_weights_path = os.path.join(args.weights_dir, "last_emotion_model.pth")
    resume_path = os.path.join(args.weights_dir, "training_checkpoint.pth")
    history_path = Path(args.weights_dir) / "training_history.json"
    start_epoch = 1
    history = []
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        validate_scratch_resume(checkpoint.get("config", {}), args.model)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if scaler is not None and checkpoint["scaler_state_dict"] is not None:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_acc = checkpoint["best_val_acc"]
        history = checkpoint["history"]
    (Path(args.weights_dir) / "training_config.json").write_text(
        json.dumps(vars(args), indent=2), encoding="utf-8"
    )

    print("[*] Bắt đầu quá trình huấn luyện...")
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.monotonic()
        print(f"[*] Epoch {epoch}/{args.epochs} starting", flush=True)
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device, scaler)

        if val_loader:
            val_loss, val_acc, val_f1 = evaluate(model, val_loader, criterion, device)
            print(
                f"Epoch [{epoch:02d}/{args.epochs:02d}] "
                f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}% || "
                f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}% | Val F1: {val_f1*100:.2f}%"
            )

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                save_checkpoint(model.state_dict(), best_weights_path)
                print(f"  >>> Đã cập nhật mô hình tốt nhất với Val Acc = {best_val_acc*100:.2f}%")
        else:
            print(f"Epoch [{epoch:02d}/{args.epochs:02d}] Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")

        save_checkpoint(model.state_dict(), last_weights_path)
        scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_acc,
                        "val_loss": val_loss, "val_accuracy": val_acc, "val_macro_f1": val_f1,
                        "seconds": time.monotonic() - started})
        save_checkpoint({"epoch": epoch, "config": vars(args), "model_state_dict": model.state_dict(),
                         "optimizer_state_dict": optimizer.state_dict(),
                         "scheduler_state_dict": scheduler.state_dict(),
                         "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                         "best_val_acc": best_val_acc, "history": history}, resume_path)
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"[*] Saved epoch {epoch}; duration {history[-1]['seconds']:.1f}s", flush=True)

    print("[*] Quá trình huấn luyện hoàn tất!")
    if os.path.exists(best_weights_path):
        print(f"[*] Trọng số tốt nhất được lưu tại: {best_weights_path}")
        test_loader = create_dataloader(
            os.path.join(args.data_dir, "test"), batch_size=args.batch_size, is_train=False,
            img_size=args.img_size, use_clahe=use_clahe, use_gamma=args.use_gamma,
            num_workers=args.num_workers, preprocess_mode=preprocess_mode,
        )
        if test_loader is not None:
            model.load_state_dict(torch.load(best_weights_path, map_location=device, weights_only=True))
            test_loss, test_acc, test_f1 = evaluate(model, test_loader, criterion, device)
            report = {"test_loss": test_loss, "test_accuracy": test_acc, "test_macro_f1": test_f1,
                      "test_samples": len(test_loader.dataset), "best_val_accuracy": best_val_acc}
            (Path(args.weights_dir) / "test_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"[*] Test Acc: {test_acc*100:.2f}% | Test Macro F1: {test_f1*100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
