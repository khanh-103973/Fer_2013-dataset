import base64
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import torch

from src.api_server import InferenceRegistry, decode_base64_frame


class ApiServerChecks(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
