"""Chon va dong goi bo 7 anh mau tu FER-2013 da kiem chung qua pipeline API thuc te.

Chay:
    .\\venv\\Scripts\\python.exe -m src.prepare_demo_samples

Script se quet data/test/<emotion>/, phong to + them vien dem de MediaPipe Face Detection
phat hien on dinh tren tab "Anh tinh" cua FER Lab, va chon cho moi cam xuc 1 anh duoc
mo hinh du doan DUNG nhan voi do tin cay cao nhat.
"""

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.api_server import InferenceRegistry, resolve_default_cnn_weights
from src.logging_utils import EMOTION_LABELS, resolve_torch_device

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def frame_fer_image(bgr_img: np.ndarray, face_size: int = 256, pad: int = 72) -> np.ndarray:
    """Phong to anh 48x48 cua FER-2013 va them vien dem trung tinh de MediaPipe bat mat on dinh."""
    upscaled = cv2.resize(bgr_img, (face_size, face_size), interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(
        upscaled,
        pad,
        pad,
        pad,
        pad,
        borderType=cv2.BORDER_CONSTANT,
        value=(36, 36, 36),
    )


def find_class_files(split_dir: Path, label_name: str) -> List[Path]:
    """Tim danh sach anh cho mot lop cam xuc trong data/test/."""
    class_dir = split_dir / label_name.lower()
    if not class_dir.is_dir():
        return []
    return sorted(
        p for p in class_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


def select_best_sample_for_class(
    registry: InferenceRegistry,
    files: List[Path],
    target_label: str,
    arch: str,
    tta: bool,
    emotion_threshold: float,
    min_confidence: float,
    max_per_class: int,
    early_stop_score: float,
) -> Optional[Tuple[Path, np.ndarray, float, dict]]:
    """Tim anh duoc MediaPipe bat dung 1 khuon mat va model du doan dung nhan cao nhat."""
    best: Optional[Tuple[Path, np.ndarray, float, dict]] = None

    for img_path in files[:max_per_class]:
        raw = cv2.imread(str(img_path))
        if raw is None:
            continue
        framed = frame_fer_image(raw)
        result = registry.predict(
            frame_bgr=framed,
            arch=arch,
            tta=tta,
            emotion_threshold=emotion_threshold,
            smoothing_alpha=1.0,
            min_confidence=min_confidence,
            session_id=f"demo_sample_{target_label}",
            full_range_fallback=True,
        )
        faces = result.get("faces", [])
        if len(faces) != 1:
            continue
        face = faces[0]
        if face.get("top_label") != target_label:
            continue
        score = float(face.get("top_score", 0.0))
        if best is None or score > best[2]:
            best = (img_path, framed, score, face)
            if score >= early_stop_score:
                break

    return best


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tao bo 7 anh mau FER-2013 da kiem chung cho tab Anh tinh cua FER Lab."
    )
    parser.add_argument("--data_dir", type=str, default="data/test", help="Thu muc tap test FER-2013")
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Duong dan checkpoint CNN (mac dinh dung dung checkpoint mac dinh cua api_server)",
    )
    parser.add_argument("--output_dir", type=str, default="demo_samples", help="Thu muc luu 7 anh mau")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--tta", action="store_true", help="Bat TTA khi kiem chung anh mau")
    parser.add_argument("--emotion_threshold", type=float, default=0.45)
    parser.add_argument("--min_confidence", type=float, default=0.6)
    parser.add_argument("--max_per_class", type=int, default=150, help="So anh toi da quet moi lop")
    parser.add_argument("--early_stop_score", type=float, default=0.90)
    args = parser.parse_args()

    split_dir = Path(args.data_dir)
    if not split_dir.is_dir():
        raise SystemExit(f"Khong tim thay thu muc du lieu: {split_dir}")

    cnn_weights = Path(args.weights) if args.weights else resolve_default_cnn_weights()
    if not cnn_weights.is_file():
        raise SystemExit(f"Khong tim thay checkpoint: {cnn_weights}")

    device = resolve_torch_device("" if args.device == "auto" else args.device)
    registry = InferenceRegistry(
        cnn_weights=cnn_weights,
        resnet50_weights=Path("weights/resnet50_scratch/best_emotion_model.pth"),
        device=device,
        grayscale=True,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for stale in output_dir.glob("*.png"):
        stale.unlink()

    print(f"Checkpoint: {cnn_weights}")
    print(f"Thiet bi:   {device} | TTA: {args.tta} | Output: {output_dir.resolve()}")
    print("-" * 74)
    print(f"{'STT':<4} {'Cam xuc':<10} {'Do tin cay':>10}  {'File goc':<22} {'File xuat'}")
    print("-" * 74)

    summary: Dict[str, dict] = {}
    for idx, label in enumerate(EMOTION_LABELS, start=1):
        files = find_class_files(split_dir, label)
        if not files:
            print(f"{idx:02d}   {label:<10} {'THIEU':>10}  (Khong tim thay thu muc {split_dir / label.lower()})")
            continue

        selected = select_best_sample_for_class(
            registry=registry,
            files=files,
            target_label=label,
            arch="cnn",
            tta=args.tta,
            emotion_threshold=args.emotion_threshold,
            min_confidence=args.min_confidence,
            max_per_class=args.max_per_class,
            early_stop_score=args.early_stop_score,
        )
        if selected is None:
            print(f"{idx:02d}   {label:<10} {'KHONG DAT':>10}  (Thu tang --max_per_class)")
            continue

        src_path, framed_img, score, face = selected
        pct = int(round(score * 100))
        out_name = f"{idx:02d}_{label.lower()}_{pct}pct.png"
        out_path = output_dir / out_name
        cv2.imwrite(str(out_path), framed_img)
        summary[label] = {
            "source": str(src_path),
            "output": str(out_path),
            "score": round(score, 4),
            "uncertain": bool(face.get("uncertain", False)),
        }
        status_note = "" if not face.get("uncertain", False) else " [duoi nguong 45%]"
        print(f"{idx:02d}   {label:<10} {score * 100:>9.1f}%  {src_path.name:<22} {out_name}{status_note}")

    print("-" * 74)
    print(f"Hoan tat: da tao {len(summary)}/{len(EMOTION_LABELS)} anh mau trong {output_dir.resolve()}")


if __name__ == "__main__":
    main()
