import argparse
from contextlib import ExitStack
import os
from pathlib import Path
import time
from typing import List, Optional, Tuple

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import mediapipe as mp
import numpy as np
import torch

from src.logging_utils import (
    EMOTION_LABELS,
    configure_logging,
    get_logger,
    load_json_file,
    resolve_torch_device,
)
from src.model import get_emotion_classifier
from src.prediction import FaceSmoother, clip_face_box, predict_probabilities
from src.preprocessing import (
    PREPROCESS_MODES,
    preprocess_face,
    preprocess_mode_from_config,
    resolve_preprocess_mode,
)

logger = get_logger(__name__)

# Bảng màu hiển thị cho từng cảm xúc (BGR)
EMOTION_COLORS: List[Tuple[int, int, int]] = [
    (0, 0, 255),      # Angry: Đỏ
    (0, 140, 255),    # Disgust: Cam đậm
    (128, 0, 128),    # Fear: Tím
    (0, 255, 0),      # Happy: Xanh lá
    (200, 200, 200),  # Neutral: Xám sáng
    (255, 0, 0),      # Sad: Xanh dương
    (0, 255, 255),    # Surprise: Vàng
]


def build_inference_transform(img_size: int = 224) -> A.Compose:
    """Tạo pipeline resize và chuẩn hóa tensor khớp tập đánh giá."""
    return A.Compose(
        [
            A.Resize(img_size, img_size),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


def preprocess_face_roi(
    face_roi: np.ndarray,
    grayscale: bool = True,
    use_gamma: bool = False,
    use_clahe: bool = True,
    preprocess_mode: Optional[str] = None,
) -> np.ndarray:
    """Chuẩn hóa vùng khuôn mặt BGR theo cấu hình grayscale, Dynamic Gamma và không gian màu (LAB/HSV/RGB)."""
    processed_face = face_roi
    # FER2013 training images are grayscale, stored as 3 channels.
    if grayscale:
        processed_face = cv2.cvtColor(
            cv2.cvtColor(processed_face, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR
        )
    mode = resolve_preprocess_mode(preprocess_mode, use_clahe=use_clahe)
    return preprocess_face(processed_face, use_gamma=use_gamma, mode=mode)


def predict_frame_detections(
    frame: np.ndarray,
    detector,
    model,
    transform: A.Compose,
    device: torch.device,
    smoother: Optional[FaceSmoother] = None,
    tta: bool = False,
    grayscale: bool = True,
    use_gamma: bool = False,
    use_clahe: bool = True,
    preprocess_mode: Optional[str] = None,
    fallback_detector=None,
):
    """Phát hiện khuôn mặt và suy luận xác suất 7 biểu cảm cho một khung hình BGR."""
    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = detector.process(rgb_frame)
    if (not results or not results.detections) and fallback_detector is not None:
        results = fallback_detector.process(rgb_frame)

    boxes, probabilities = [], []
    if results.detections:
        for detection in results.detections:
            bbox = detection.location_data.relative_bounding_box
            x1, y1, x2, y2 = clip_face_box(
                bbox.xmin, bbox.ymin, bbox.width, bbox.height, w, h
            )
            face_roi = frame[y1:y2, x1:x2]
            if face_roi.size == 0 or face_roi.shape[0] < 10 or face_roi.shape[1] < 10:
                continue

            enhanced_face = preprocess_face_roi(
                face_roi,
                grayscale=grayscale,
                use_gamma=use_gamma,
                use_clahe=use_clahe,
                preprocess_mode=preprocess_mode,
            )
            tensor = transform(image=enhanced_face)["image"].unsqueeze(0).to(device)
            probabilities.append(
                predict_probabilities(model, tensor, tta).cpu().numpy()[0]
            )
            boxes.append((x1, y1, x2, y2))

    if smoother is not None:
        probabilities = smoother.update(boxes, probabilities)
    return boxes, probabilities


def draw_hud(frame: np.ndarray, fps: float, total_faces: int) -> None:
    """Vẽ thông tin trạng thái hệ thống góc trên màn hình."""
    info_text = f"FPS: {fps:.1f} | Phat hien: {total_faces} khuon mat | [Q]: Thoat"
    cv2.putText(frame, info_text, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3)
    cv2.putText(frame, info_text, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 1)


def draw_face_overlay(
    frame: np.ndarray,
    box: Tuple[int, int, int, int],
    probs: np.ndarray,
    emotion_threshold: float,
    has_weights: bool,
) -> None:
    """Vẽ khung khuôn mặt và nhãn biểu cảm lên khung hình BGR."""
    x1, y1, x2, y2 = box
    pred_idx = int(np.argmax(probs))
    confidence = float(probs[pred_idx])
    certain = has_weights and confidence >= emotion_threshold
    color = EMOTION_COLORS[pred_idx] if certain else (160, 160, 160)
    label_text = (
        f"{EMOTION_LABELS[pred_idx]}: {confidence * 100:.1f}%"
        if certain
        else ("Chua chac" if has_weights else "UNTRAINED DEMO")
    )
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (label_w, label_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    text_y = max(y1 - 10, label_h + 5)
    cv2.rectangle(frame, (x1, text_y - label_h - 4), (x1 + label_w + 6, text_y + 4), color, cv2.FILLED)
    cv2.putText(frame, label_text, (x1 + 3, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


def run_inference(
    source: str = "0",
    weights_path: str = "weights/resnet50_scratch/best_emotion_model.pth",
    device_str: str = "",
    use_gamma: bool = False,
    min_confidence: float = 0.6,
    emotion_threshold: float = 0.45,
    smoothing_alpha: float = 0.4,
    tta: bool = False,
    grayscale: bool = True,
    use_clahe: bool = True,
    img_size: int = 224,
    allow_untrained: bool = False,
    architecture: str = "resnet50",
    preprocess_mode: Optional[str] = None,
):
    """Chạy quy trình phát hiện và nhận diện cảm xúc thời gian thực."""
    if not hasattr(mp, "solutions"):
        raise RuntimeError(
            "MediaPipe legacy Solutions API is unavailable. "
            "Use Python 3.11 and run: python -m pip install -r requirements.txt"
        )
    device = resolve_torch_device(device_str, logger=logger)
    logger.info("Inference device: %s", device)

    smoother = FaceSmoother(alpha=smoothing_alpha)
    if not 0 <= emotion_threshold <= 1:
        raise ValueError("emotion_threshold must be between 0 and 1")
    has_weights = os.path.isfile(weights_path)
    if not has_weights and not allow_untrained:
        raise FileNotFoundError(f"Missing trained checkpoint: {weights_path}. Train first or supply --weights.")
    model = get_emotion_classifier(
        num_classes=7,
        dropout_rate=0.4,
        pretrained=False,
        checkpoint_path=weights_path if has_weights else None,
        device=device,
        architecture=architecture,
    )
    if not has_weights:
        logger.warning("No trained weights found at '%s'. Running untrained camera preview.", weights_path)

    model.to(device)
    model.eval()
    transform = build_inference_transform(img_size)

    is_webcam = source.isdigit()
    cap = cv2.VideoCapture(int(source) if is_webcam else source)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open camera or video. Check the device, permissions and source.")

    mp_face_detection = mp.solutions.face_detection
    prev_time = time.time()
    logger.info("Starting camera/video. Press 'q' in the preview window to exit.")

    with ExitStack() as resources:
        resources.callback(cv2.destroyAllWindows)
        resources.callback(cap.release)
        detector = resources.enter_context(
            mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=min_confidence)
        )
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                if is_webcam:
                    logger.warning("Camera stopped delivering frames. Check the device or try again.")
                break

            boxes, smoothed = predict_frame_detections(
                frame=frame,
                detector=detector,
                model=model,
                transform=transform,
                device=device,
                smoother=smoother,
                tta=tta,
                grayscale=grayscale,
                use_gamma=use_gamma,
                use_clahe=use_clahe,
                preprocess_mode=preprocess_mode,
            )
            for box, probs in zip(boxes, smoothed):
                draw_face_overlay(frame, box, probs, emotion_threshold, has_weights)

            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time + 1e-6)
            prev_time = curr_time

            draw_hud(frame, fps, len(boxes))
            cv2.imshow("Facial Emotion Recognition (Real-Time Under Complex Light)", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break


def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description="Nhận diện cảm xúc khuôn mặt thời gian thực")
    parser.add_argument("--source", type=str, default="0", help="Nguồn: '0' (Webcam), file video hoặc ảnh")
    parser.add_argument("--model", choices=["cnn", "resnet50"], default=None, help="Mặc định theo training_config.json")
    parser.add_argument("--weights", type=str, default=None, help="Mặc định weights/<model>_scratch/best_emotion_model.pth")
    parser.add_argument("--use_gamma", action=argparse.BooleanOptionalAction, default=None, help="Gamma; mặc định theo cấu hình train")
    parser.add_argument("--clahe", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--preprocess_mode",
        choices=PREPROCESS_MODES,
        default=None,
        help="Chế độ xử lý ảnh: lab_clahe, hsv_hist, hsv_clahe, rgb_hist, rgb",
    )
    parser.add_argument("--img_size", type=int, default=None)
    parser.add_argument("--grayscale", action=argparse.BooleanOptionalAction, default=True, help="Khớp ảnh xám FER2013")
    parser.add_argument("--tta", action="store_true", help="Trung bình dự đoán ảnh gốc và ảnh lật; tăng thời gian xử lý")
    parser.add_argument("--emotion_threshold", type=float, default=0.45, help="Dưới ngưỡng hiển thị Chua chac")
    parser.add_argument("--smoothing_alpha", type=float, default=0.4, help="Trọng số khung mới (0,1]; 1=tắt làm mượt")
    parser.add_argument("--allow_untrained", action="store_true", help="Chỉ demo camera khi chưa có trọng số")
    parser.add_argument("--min_confidence", type=float, default=0.6, help="Ngưỡng tin cậy nhận diện khuôn mặt")
    parser.add_argument("--device", type=str, default="", help="cuda hoặc cpu")
    args = parser.parse_args()
    if args.weights is None:
        args.weights = f"weights/{args.model or 'resnet50'}_scratch/best_emotion_model.pth"
    config = load_json_file(Path(args.weights).parent / "training_config.json", logger=logger)

    preprocess_mode = preprocess_mode_from_config(config, explicit_mode=args.preprocess_mode, explicit_clahe=args.clahe)
    run_inference(
        source=args.source,
        architecture=args.model or config.get("model", "resnet50"),
        weights_path=args.weights,
        device_str=args.device,
        use_gamma=args.use_gamma if args.use_gamma is not None else config.get("use_gamma", False),
        use_clahe=preprocess_mode in {"lab_clahe", "hsv_clahe"},
        preprocess_mode=preprocess_mode,
        img_size=args.img_size if args.img_size is not None else config.get("img_size", 224),
        grayscale=args.grayscale,
        tta=args.tta,
        emotion_threshold=args.emotion_threshold,
        smoothing_alpha=args.smoothing_alpha,
        allow_untrained=args.allow_untrained,
        min_confidence=args.min_confidence,
    )


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError, cv2.error) as exc:
        raise SystemExit(str(exc)) from None
