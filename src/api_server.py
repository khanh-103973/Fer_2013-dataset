"""Lightweight HTTP JSON inference server for FER Lab frontend.

Reuses single-frame detection and classification logic from `src.inference`
without altering existing CLI commands (`train`, `evaluate`, `inference`).
"""

import argparse
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Dict, Optional

import cv2
import mediapipe as mp
import numpy as np
import torch

from src.inference import (
    EMOTION_LABELS,
    build_inference_transform,
    predict_frame_detections,
)
from src.model import get_emotion_classifier
from src.prediction import FaceSmoother
from src.preprocessing import preprocess_mode_from_config


MODEL_DISPLAY_LABELS = {
    "cnn": "CNN tự thiết kế",
    "resnet50": "ResNet-50",
}

DEFAULT_CNN_WEIGHTS_CANDIDATES = (
    Path("weights/cnn_clahe_only_30ep/best_emotion_model.pth"),
    Path("weights/cnn_scratch/best_emotion_model.pth"),
)


def resolve_default_cnn_weights(root: Optional[Path] = None) -> Path:
    """Prefer the validation-selected CNN CLAHE-only checkpoint; fall back to cnn_scratch."""
    for candidate in DEFAULT_CNN_WEIGHTS_CANDIDATES:
        resolved = (root / candidate) if root is not None else candidate
        if resolved.is_file():
            return resolved
    return (root / DEFAULT_CNN_WEIGHTS_CANDIDATES[0]) if root is not None else DEFAULT_CNN_WEIGHTS_CANDIDATES[0]


def compute_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class InferenceRegistry:
    """Thread-safe model, checkpoint metadata, and per-session smoother store."""

    def __init__(
        self,
        cnn_weights: Path,
        resnet50_weights: Path,
        device: torch.device,
        grayscale: bool = True,
    ):
        if not hasattr(mp, "solutions"):
            raise RuntimeError(
                "MediaPipe legacy Solutions API is unavailable. "
                "Use Python 3.11 with mediapipe==0.10.21."
            )
        self.device = device
        self.grayscale = grayscale
        self.weight_paths = {
            "cnn": cnn_weights,
            "resnet50": resnet50_weights,
        }
        self._lock = threading.Lock()
        self._models: Dict[str, torch.nn.Module] = {}
        self._configs: Dict[str, dict] = {}
        self._transforms: Dict[str, object] = {}
        self._detectors: Dict[float, object] = {}
        self._smoothers: Dict[str, FaceSmoother] = {}
        self._inspect_checkpoints()

    def _inspect_checkpoints(self):
        for arch, path in self.weight_paths.items():
            config_path = path.parent / "training_config.json"
            config = (
                json.loads(config_path.read_text(encoding="utf-8"))
                if config_path.exists()
                else {}
            )
            self._configs[arch] = config

    def get_health_payload(self) -> dict:
        models_meta = {}
        for arch, path in self.weight_paths.items():
            cfg = self._configs.get(arch, {})
            available = path.is_file()
            sha = compute_sha256(path) if available else None
            preprocess_mode = preprocess_mode_from_config(cfg)
            models_meta[arch] = {
                "label": MODEL_DISPLAY_LABELS[arch],
                "available": available,
                "weights_path": str(path),
                "initialization": cfg.get("initialization", "random" if available else "untrained"),
                "sha256": sha,
                "preprocessing": {
                    "img_size": int(cfg.get("img_size", 224)),
                    "mode": preprocess_mode,
                    "clahe": preprocess_mode in {"lab_clahe", "hsv_clahe"},
                    "gamma": bool(cfg.get("use_gamma", False)),
                    "grayscale": self.grayscale,
                },
            }
        return {
            "status": "ok",
            "version": "1.0.0",
            "device": str(self.device),
            "models": models_meta,
            "supports_tta": True,
            "supports_threshold": True,
            "supports_smoothing": True,
            "supports_min_confidence": True,
            "default_emotion_threshold": 0.45,
            "default_smoothing_alpha": 0.4,
            "default_min_confidence": 0.6,
        }

    def _get_model_and_transform(self, arch: str):
        path = self.weight_paths[arch]
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {path}")
        if arch not in self._models:
            cfg = self._configs.get(arch, {})
            img_size = int(cfg.get("img_size", 224))
            model = get_emotion_classifier(
                num_classes=7,
                dropout_rate=0.4,
                pretrained=False,
                checkpoint_path=str(path),
                device=self.device,
                architecture=arch,
            )
            model.to(self.device).eval()
            self._models[arch] = model
            self._transforms[arch] = build_inference_transform(img_size)
        return self._models[arch], self._transforms[arch], self._configs.get(arch, {})

    def _get_detector(self, min_confidence: float):
        key = round(float(min_confidence), 2)
        if key not in self._detectors:
            self._detectors[key] = mp.solutions.face_detection.FaceDetection(
                model_selection=0, min_detection_confidence=key
            )
        return self._detectors[key]

    def _get_smoother(self, session_key: str, alpha: float) -> Optional[FaceSmoother]:
        if alpha >= 1.0:
            return None
        smoother = self._smoothers.get(session_key)
        if smoother is None or abs(smoother.alpha - alpha) > 1e-6:
            smoother = FaceSmoother(alpha=alpha)
            self._smoothers[session_key] = smoother
        return smoother

    def predict(
        self,
        frame_bgr: np.ndarray,
        arch: str,
        tta: bool,
        emotion_threshold: float,
        smoothing_alpha: float,
        min_confidence: float,
        session_id: str,
    ) -> dict:
        if arch not in self.weight_paths:
            raise ValueError(f"Unsupported model: {arch}")

        started = time.perf_counter()
        with self._lock:
            model, transform, cfg = self._get_model_and_transform(arch)
            detector = self._get_detector(min_confidence)
            smoother = self._get_smoother(f"{session_id}:{arch}", smoothing_alpha)
            preprocess_mode = preprocess_mode_from_config(cfg)
            use_clahe = preprocess_mode in {"lab_clahe", "hsv_clahe"}
            use_gamma = bool(cfg.get("use_gamma", False))

            boxes, probabilities = predict_frame_detections(
                frame=frame_bgr,
                detector=detector,
                model=model,
                transform=transform,
                device=self.device,
                smoother=smoother,
                tta=tta,
                grayscale=self.grayscale,
                use_gamma=use_gamma,
                use_clahe=use_clahe,
                preprocess_mode=preprocess_mode,
            )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        fps = 1000.0 / elapsed_ms if elapsed_ms > 0 else 0.0
        h, w, _ = frame_bgr.shape

        faces = []
        for idx, ((x1, y1, x2, y2), probs) in enumerate(zip(boxes, probabilities), start=1):
            prob_list = [float(p) for p in probs]
            top_idx = int(np.argmax(probs))
            top_score = float(probs[top_idx])
            faces.append(
                {
                    "id": idx,
                    "box": [int(x1), int(y1), int(x2), int(y2)],
                    "probabilities": prob_list,
                    "top_label": EMOTION_LABELS[top_idx],
                    "top_score": top_score,
                    "uncertain": top_score < emotion_threshold,
                }
            )

        return {
            "model": arch,
            "checkpoint_available": True,
            "checkpoint_origin": cfg.get("initialization", "random"),
            "frame_width": int(w),
            "frame_height": int(h),
            "labels": EMOTION_LABELS,
            "faces": faces,
            "latency_ms": round(elapsed_ms, 2),
            "fps": round(fps, 2),
        }


def decode_base64_frame(image_base64: str) -> np.ndarray:
    if not isinstance(image_base64, str) or not image_base64.strip():
        raise ValueError("Missing image data")
    payload = image_base64.split(",", 1)[1] if "," in image_base64 else image_base64
    raw_bytes = base64.b64decode(payload, validate=True)
    if not raw_bytes:
        raise ValueError("Empty image")
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Invalid image payload")
    return frame


def create_handler(registry: InferenceRegistry):
    class FerApiHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict):
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(body)

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self):
            if self.path.split("?")[0] == "/api/health":
                self._send_json(200, registry.get_health_payload())
                return
            self._send_json(404, {"error": "NOT_FOUND"})

        def do_POST(self):
            if self.path.split("?")[0] != "/api/predict":
                self._send_json(404, {"error": "NOT_FOUND"})
                return
            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                if content_len <= 0:
                    raise ValueError("Missing request body")
                self.connection.settimeout(10)
                raw_body = self.rfile.read(content_len)
                req = json.loads(raw_body.decode("utf-8"))
                if not isinstance(req, dict):
                    raise ValueError("Expected a JSON object")
                try:
                    frame = decode_base64_frame(req.get("image_base64"))
                except (ValueError, cv2.error):
                    self._send_json(422, {"error": "INVALID_IMAGE", "detail": "Cannot decode image"})
                    return
                result = registry.predict(
                    frame_bgr=frame,
                    arch=req.get("model", "resnet50"),
                    tta=bool(req.get("tta", False)),
                    emotion_threshold=float(req.get("emotion_threshold", 0.45)),
                    smoothing_alpha=float(req.get("smoothing_alpha", 0.4)),
                    min_confidence=float(req.get("min_confidence", 0.6)),
                    session_id=str(req.get("session_id", "default")),
                )
                self._send_json(200, result)
            except FileNotFoundError as exc:
                self._send_json(404, {"error": "MISSING_CHECKPOINT", "detail": str(exc)})
            except Exception as exc:
                self._send_json(422, {"error": "BAD_REQUEST", "detail": str(exc)})

        def log_message(self, format, *args):
            # Keep terminal clean while serving high-frequency frame requests
            return

    return FerApiHandler


def main():
    parser = argparse.ArgumentParser(description="FER Lab local inference API server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--cnn_weights",
        default=None,
        help="Mặc định ưu tiên weights/cnn_clahe_only_30ep/best_emotion_model.pth, fallback weights/cnn_scratch/best_emotion_model.pth",
    )
    parser.add_argument("--resnet50_weights", default="weights/resnet50_scratch/best_emotion_model.pth")
    parser.add_argument("--device", default="")
    parser.add_argument("--grayscale", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    cnn_weights = Path(args.cnn_weights) if args.cnn_weights else resolve_default_cnn_weights()
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    registry = InferenceRegistry(
        cnn_weights=cnn_weights,
        resnet50_weights=Path(args.resnet50_weights),
        device=device,
        grayscale=args.grayscale,
    )
    server = ThreadingHTTPServer((args.host, args.port), create_handler(registry))
    print(f"[FER Lab API] Listening on http://{args.host}:{args.port} (device={device})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[FER Lab API] Shutting down.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
