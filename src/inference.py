import argparse
import os
import time
from typing import List, Tuple

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import mediapipe as mp
import numpy as np
import torch

from src.model import get_emotion_classifier
from src.preprocessing import apply_clahe_lab, dynamic_gamma_correction

EMOTION_LABELS: List[str] = ["Angry", "Disgust", "Fear", "Happy", "Neutral", "Sad", "Surprise"]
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


def draw_hud(frame: np.ndarray, fps: float, total_faces: int):
    """Vẽ thông tin trạng thái hệ thống góc trên màn hình."""
    info_text = f"FPS: {fps:.1f} | Phat hien: {total_faces} khuon mat | [Q]: Thoat"
    cv2.putText(frame, info_text, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3)
    cv2.putText(frame, info_text, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 1)


def run_inference(
    source: str = "0",
    weights_path: str = "weights/best_emotion_model.pth",
    device_str: str = "",
    use_gamma: bool = False,
    min_confidence: float = 0.6,
):
    """Chạy quy trình phát hiện và nhận diện cảm xúc thời gian thực."""
    if not hasattr(mp, "solutions"):
        raise RuntimeError(
            "MediaPipe legacy Solutions API is unavailable. "
            "Use Python 3.11 and run: python -m pip install -r requirements.txt"
        )
    device = torch.device(device_str if device_str else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"[*] Thiết bị suy luận: {device}")

    # Tải mô hình
    pretrained = not os.path.exists(weights_path)
    model = get_emotion_classifier(
        num_classes=7,
        dropout_rate=0.4,
        pretrained=pretrained,
        checkpoint_path=weights_path if not pretrained else None,
        device=device,
    )
    if pretrained:
        print(f"[!] Lưu ý: Chưa tìm thấy '{weights_path}'. Đang chạy ở chế độ kiểm thử với trọng số khởi tạo.")

    model.to(device)
    model.eval()

    transform = A.Compose(
        [
            A.Resize(224, 224),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )

    # Khởi tạo nguồn video/ảnh/webcam
    is_webcam = source.isdigit()
    cap = cv2.VideoCapture(int(source) if is_webcam else source)

    if not cap.isOpened():
        print(f"[!] Lỗi: Không thể mở nguồn cấp dữ liệu: {source}")
        return

    mp_face_detection = mp.solutions.face_detection
    prev_time = time.time()

    print("[*] Đang khởi chạy camera/video. Bấm 'q' trên cửa sổ hiển thị để thoát.")

    with mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=min_confidence) as detector:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = detector.process(rgb_frame)

            face_count = 0

            if results.detections:
                face_count = len(results.detections)
                for detection in results.detections:
                    bbox = detection.location_data.relative_bounding_box
                    x1 = max(0, int(bbox.xmin * w))
                    y1 = max(0, int(bbox.ymin * h))
                    box_w = int(bbox.width * w)
                    box_h = int(bbox.height * h)
                    x2 = min(w, x1 + box_w)
                    y2 = min(h, y1 + box_h)

                    face_roi = frame[y1:y2, x1:x2]
                    if face_roi.size == 0 or face_roi.shape[0] < 10 or face_roi.shape[1] < 10:
                        continue

                    # 1. Cân bằng thích ứng ánh sáng
                    processed_face = face_roi
                    if use_gamma:
                        processed_face = dynamic_gamma_correction(processed_face)
                    enhanced_face = apply_clahe_lab(processed_face)

                    # 2. Tiền xử lý tensor
                    tensor = transform(image=enhanced_face)["image"].unsqueeze(0).to(device)

                    # 3. Dự đoán cảm xúc
                    with torch.no_grad():
                        logits = model(tensor)
                        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
                        pred_idx = int(np.argmax(probs))
                        confidence = float(probs[pred_idx])

                    color = EMOTION_COLORS[pred_idx]
                    label_text = f"{EMOTION_LABELS[pred_idx]}: {confidence * 100:.1f}%"

                    # Vẽ bounding box và nhãn
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                    # Nền chữ để dễ nhìn
                    (label_w, label_h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    text_y = max(y1 - 10, label_h + 5)
                    cv2.rectangle(
                        frame, (x1, text_y - label_h - 4), (x1 + label_w + 6, text_y + 4), color, cv2.FILLED
                    )
                    cv2.putText(
                        frame, label_text, (x1 + 3, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
                    )

            # Tính FPS
            curr_time = time.time()
            fps = 1.0 / (curr_time - prev_time + 1e-6)
            prev_time = curr_time

            draw_hud(frame, fps, face_count)
            cv2.imshow("Facial Emotion Recognition (Real-Time Under Complex Light)", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Nhận diện cảm xúc khuôn mặt thời gian thực")
    parser.add_argument("--source", type=str, default="0", help="Nguồn: '0' (Webcam), file video hoặc ảnh")
    parser.add_argument("--weights", type=str, default="weights/best_emotion_model.pth", help="Đường dẫn file .pth")
    parser.add_argument("--use_gamma", action="store_true", help="Áp dụng thêm dynamic gamma correction")
    parser.add_argument("--min_confidence", type=float, default=0.6, help="Ngưỡng tin cậy nhận diện khuôn mặt")
    parser.add_argument("--device", type=str, default="", help="cuda hoặc cpu")
    args = parser.parse_args()

    run_inference(
        source=args.source,
        weights_path=args.weights,
        device_str=args.device,
        use_gamma=args.use_gamma,
        min_confidence=args.min_confidence,
    )


if __name__ == "__main__":
    main()
