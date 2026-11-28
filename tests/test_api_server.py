import base64
import tempfile
import unittest
import json
import threading
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import torch

from src.api_server import (
    InferenceRegistry,
    MAX_REQUEST_BYTES,
    MAX_SMOOTHERS,
    create_handler,
    decode_base64_frame,
    resolve_default_cnn_weights,
)


class ApiServerChecks(unittest.TestCase):
    def test_resolve_default_cnn_weights_prefers_clahe_only_with_fallback(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            clahe_only = root / "weights/cnn_clahe_only_30ep/best_emotion_model.pth"
            scratch = root / "weights/cnn_scratch/best_emotion_model.pth"
            self.assertEqual(resolve_default_cnn_weights(root), clahe_only)

            scratch.parent.mkdir(parents=True)
            scratch.write_bytes(b"scratch")
            self.assertEqual(resolve_default_cnn_weights(root), scratch)

            clahe_only.parent.mkdir(parents=True)
            clahe_only.write_bytes(b"clahe-only")
            self.assertEqual(resolve_default_cnn_weights(root), clahe_only)
    def test_requests_recover_after_bad_image_and_missing_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / "missing.pth"
            registry = InferenceRegistry(missing, missing, torch.device("cpu"))
            with ThreadingHTTPServer(("127.0.0.1", 0), create_handler(registry)) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    image = cv2.imencode(".png", np.zeros((32, 32, 3), np.uint8))[1]
                    for value, status, code in [
                        ("", 422, "INVALID_IMAGE"), ("%%%", 422, "INVALID_IMAGE"),
                        ("dGV4dA==", 422, "INVALID_IMAGE"),
                        (base64.b64encode(image).decode(), 404, "MISSING_CHECKPOINT"),
                    ]:
                        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                        try:
                            conn.request("POST", "/api/predict", json.dumps({"image_base64": value}))
                            response = conn.getresponse()
                            self.assertEqual((response.status, json.load(response)["error"]), (status, code))
                        finally:
                            conn.close()
                finally:
                    server.shutdown()
                    thread.join()

    def test_decode_base64_data_url(self):
        image = np.full((32, 32, 3), 120, dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(ok)
        data_url = "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")
        decoded = decode_base64_frame(data_url)
        self.assertEqual(decoded.shape, (32, 32, 3))

    def test_health_reports_missing_checkpoints(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            registry = InferenceRegistry(
                cnn_weights=root / "cnn" / "best_emotion_model.pth",
                resnet50_weights=root / "resnet" / "best_emotion_model.pth",
                device=torch.device("cpu"),
            )
            health = registry.get_health_payload()
            self.assertEqual(health["status"], "ok")
            self.assertFalse(health["models"]["cnn"]["available"])
            self.assertFalse(health["models"]["resnet50"]["available"])
            self.assertEqual(health["default_emotion_threshold"], 0.45)
            self.assertEqual(health["default_smoothing_alpha"], 0.4)

    def test_predict_returns_uncertain_below_threshold(self):
        class UniformClassifier(torch.nn.Module):
            def forward(self, images):
                return torch.zeros((len(images), 7))

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights_path = root / "cnn" / "best_emotion_model.pth"
            weights_path.parent.mkdir(parents=True)
            weights_path.write_bytes(b"placeholder")

            registry = InferenceRegistry(
                cnn_weights=weights_path,
                resnet50_weights=root / "resnet" / "best_emotion_model.pth",
                device=torch.device("cpu"),
            )
            bbox = SimpleNamespace(xmin=0.1, ymin=0.1, width=0.8, height=0.8)
            detector = MagicMock()
            detector.process.return_value = SimpleNamespace(
                detections=[SimpleNamespace(location_data=SimpleNamespace(relative_bounding_box=bbox))]
            )
            frame = np.full((64, 64, 3), 90, dtype=np.uint8)

            with patch("src.api_server.get_emotion_classifier", return_value=UniformClassifier()), \
                 patch("src.api_server.mp.solutions.face_detection.FaceDetection", return_value=detector):
                result = registry.predict(
                    frame_bgr=frame,
                    arch="cnn",
                    tta=False,
                    emotion_threshold=0.45,
                    smoothing_alpha=1.0,
                    min_confidence=0.6,
                    session_id="unit-test",
                )

            self.assertEqual(result["model"], "cnn")
            self.assertEqual(len(result["faces"]), 1)
            self.assertTrue(result["faces"][0]["uncertain"])
            self.assertEqual(len(result["faces"][0]["probabilities"]), 7)

    def test_security_limits_cors_and_bounded_caches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weights_path = root / "cnn" / "best_emotion_model.pth"
            weights_path.parent.mkdir(parents=True)
            weights_path.write_bytes(b"checkpoint-bytes")

            registry = InferenceRegistry(
                cnn_weights=weights_path,
                resnet50_weights=root / "resnet" / "best_emotion_model.pth",
                device=torch.device("cpu"),
            )

            # Bounded smoother cache prevents unbounded session leaks
            for i in range(MAX_SMOOTHERS + 10):
                registry._get_smoother(f"session-{i}", 0.4)
            self.assertEqual(len(registry._smoothers), MAX_SMOOTHERS)

            # SHA-256 is cached across repeated /api/health calls
            with patch("src.api_server.compute_sha256", return_value="deadbeef") as hasher:
                first = registry.get_health_payload()
                second = registry.get_health_payload()
                self.assertEqual(first["models"]["cnn"]["sha256"], "deadbeef")
                self.assertEqual(second["models"]["cnn"]["sha256"], "deadbeef")
                hasher.assert_called_once()

            # Parameter range validation
            frame = np.full((32, 32, 3), 90, dtype=np.uint8)
            with self.assertRaises(ValueError):
                registry.predict(frame, "cnn", False, 1.5, 0.4, 0.6, "s")
            with self.assertRaises(ValueError):
                registry.predict(frame, "cnn", False, 0.45, 0.0, 0.6, "s")

            # HTTP CORS + 413 payload limit
            with ThreadingHTTPServer(("127.0.0.1", 0), create_handler(registry)) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                    try:
                        conn.request("GET", "/api/health", headers={"Origin": "http://localhost:5173"})
                        res = conn.getresponse()
                        self.assertEqual(res.status, 200)
                        self.assertEqual(res.getheader("Access-Control-Allow-Origin"), "http://localhost:5173")
                        res.read()
                    finally:
                        conn.close()

                    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                    try:
                        conn.request("GET", "/api/health", headers={"Origin": "https://evil.example"})
                        res = conn.getresponse()
                        self.assertEqual(res.status, 200)
                        self.assertIsNone(res.getheader("Access-Control-Allow-Origin"))
                        res.read()
                    finally:
                        conn.close()

                    conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                    try:
                        conn.putrequest("POST", "/api/predict")
                        conn.putheader("Content-Length", str(MAX_REQUEST_BYTES + 1))
                        conn.endheaders()
                        res = conn.getresponse()
                        self.assertEqual((res.status, json.load(res)["error"]), (413, "PAYLOAD_TOO_LARGE"))
                    finally:
                        conn.close()
                finally:
                    server.shutdown()
                    thread.join()


if __name__ == "__main__":
    unittest.main()
