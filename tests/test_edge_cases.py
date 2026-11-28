import base64
from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
import json
import logging
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import torch

from src.api_server import InferenceRegistry, create_handler
from src.dataset import RobustEmotionDataset, build_transforms, create_dataloader, scan_dataset_dir
from src.evaluate import change_lighting, make_metrics
from src.inference import run_inference
from src.logging_utils import resolve_torch_device
from src.prediction import FaceSmoother, clip_face_box
from src.preprocessing import (
    PREPROCESS_MODES,
    dynamic_gamma_correction,
    preprocess_face,
)


class EdgeCaseChecks(unittest.TestCase):
    def test_preprocessing_empty_none_invalid_shape_and_channel_normalization(self):
        for bad in (None, np.empty((0, 0, 3), dtype=np.uint8), np.zeros((8, 8, 5), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                preprocess_face(bad, mode="lab_clahe")
            with self.assertRaises(ValueError):
                dynamic_gamma_correction(bad)

        # 2D grayscale, (H, W, 1), and 4-channel BGRA should normalize cleanly to 3-channel RGB
        gray_2d = np.full((16, 16), 80, dtype=np.uint8)
        gray_3d = np.full((16, 16, 1), 80, dtype=np.uint8)
        bgra = np.full((16, 16, 4), 80, dtype=np.uint8)
        for sample in (gray_2d, gray_3d, bgra):
            for mode in PREPROCESS_MODES:
                out = preprocess_face(sample, use_gamma=True, mode=mode)
                self.assertEqual(out.shape, (16, 16, 3))
                self.assertEqual(out.dtype, np.uint8)

    def test_dynamic_gamma_solid_black_and_solid_white_do_not_invert(self):
        solid_black = np.zeros((16, 16, 3), dtype=np.uint8)
        solid_white = np.full((16, 16, 3), 255, dtype=np.uint8)
        near_white = np.full((16, 16, 3), 250, dtype=np.uint8)
        near_black = np.full((16, 16, 3), 5, dtype=np.uint8)

        self.assertEqual(dynamic_gamma_correction(solid_black).shape, (16, 16, 3))
        self.assertEqual(dynamic_gamma_correction(solid_white).shape, (16, 16, 3))
        # Near-white must be darkened (gamma > 1), near-black must be brightened (gamma < 1)
        self.assertLess(float(dynamic_gamma_correction(near_white).mean()), 250.0)
        self.assertGreater(float(dynamic_gamma_correction(near_black).mean()), 5.0)

    def test_clip_face_box_negative_dimensions_and_smoother_edge_cases(self):
        x1, y1, x2, y2 = clip_face_box(0.5, 0.5, -0.3, -0.2, 100, 100)
        self.assertLessEqual(x1, x2)
        self.assertLessEqual(y1, y2)

        with self.assertRaises(ValueError):
            FaceSmoother(alpha=0.0)
        with self.assertRaises(ValueError):
            FaceSmoother(alpha=1.5)

        smoother = FaceSmoother(alpha=0.5)
        self.assertEqual(smoother.update([], []), [])
        with self.assertRaises(ValueError):
            smoother.update([(0, 0, 10, 10)], [])

    def test_dataset_missing_empty_corrupt_and_invalid_augmentation(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = str(Path(directory) / "does_not_exist")
            self.assertEqual(scan_dataset_dir(missing), ([], []))
            self.assertIsNone(create_dataloader(missing))

            empty_dir = Path(directory) / "empty"
            empty_dir.mkdir()
            self.assertEqual(scan_dataset_dir(str(empty_dir)), ([], []))

            corrupt_img = Path(directory) / "corrupt.png"
            corrupt_img.write_bytes(b"")
            dataset = RobustEmotionDataset([str(corrupt_img)], [0])
            with self.assertRaises(FileNotFoundError):
                _ = dataset[0]

        with self.assertRaises(ValueError):
            build_transforms(augmentation="unsupported")

    def test_evaluate_empty_targets_and_invalid_condition(self):
        with self.assertRaises(ValueError):
            make_metrics([], [])
        with self.assertRaises(ValueError):
            make_metrics([0, 1], [0])
        with self.assertRaises(ValueError):
            change_lighting(np.zeros((8, 8, 3), dtype=np.uint8), "fog")

    def test_device_fallback_when_cuda_unavailable(self):
        test_logger = logging.getLogger("test_device_fallback")
        with patch("src.logging_utils.torch.cuda.is_available", return_value=False):
            self.assertEqual(resolve_torch_device("", logger=test_logger), torch.device("cpu"))
            with self.assertLogs(test_logger, level="WARNING") as logs:
                resolved = resolve_torch_device("cuda", logger=test_logger)
            self.assertEqual(resolved, torch.device("cpu"))
            self.assertTrue(any("falling back to CPU" in entry for entry in logs.output))

    def test_inference_missing_mediapipe_missing_checkpoint_and_unopened_camera(self):
        with patch("src.inference.mp", SimpleNamespace()):
            with self.assertRaisesRegex(RuntimeError, "MediaPipe legacy Solutions API"):
                run_inference(device_str="cpu")

        with tempfile.TemporaryDirectory() as directory:
            missing_weights = str(Path(directory) / "missing.pth")
            with self.assertRaises(FileNotFoundError):
                run_inference(weights_path=missing_weights, device_str="cpu", allow_untrained=False)

        closed_cap = MagicMock()
        closed_cap.isOpened.return_value = False
        with patch("src.inference.os.path.isfile", return_value=True), \
             patch("src.inference.get_emotion_classifier", return_value=MagicMock()), \
             patch("src.inference.cv2.VideoCapture", return_value=closed_cap):
            with self.assertRaisesRegex(RuntimeError, "Cannot open camera or video"):
                run_inference(device_str="cpu")
            closed_cap.release.assert_called_once()

    def test_api_server_end_to_end_edge_cases_and_fallback_detector(self):
        class ConstantModel(torch.nn.Module):
            def forward(self, images):
                logits = torch.zeros((len(images), 7))
                logits[:, 3] = 5.0  # Happy
                return logits

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cnn_path = root / "cnn" / "best_emotion_model.pth"
            cnn_path.parent.mkdir(parents=True)
            cnn_path.write_bytes(b"placeholder")
            registry = InferenceRegistry(
                cnn_weights=cnn_path,
                resnet50_weights=root / "resnet" / "best_emotion_model.pth",
                device=torch.device("cpu"),
            )

            short_range = MagicMock()
            short_range.process.return_value = SimpleNamespace(detections=None)
            full_range = MagicMock()
            full_range.process.return_value = SimpleNamespace(
                detections=[
                    SimpleNamespace(
                        location_data=SimpleNamespace(
                            relative_bounding_box=SimpleNamespace(xmin=0.1, ymin=0.1, width=0.5, height=0.5)
                        )
                    ),
                    # Tiny <10px box should be safely skipped without crashing
                    SimpleNamespace(
                        location_data=SimpleNamespace(
                            relative_bounding_box=SimpleNamespace(xmin=0.0, ymin=0.0, width=0.05, height=0.05)
                        )
                    ),
                ]
            )

            def detector_factory(model_selection=0, min_detection_confidence=0.6):
                return full_range if model_selection == 1 else short_range

            ok, png_bytes = cv2.imencode(".png", np.full((64, 64, 3), 100, dtype=np.uint8))
            self.assertTrue(ok)
            b64_img = base64.b64encode(png_bytes.tobytes()).decode("ascii")

            with patch("src.api_server.get_emotion_classifier", return_value=ConstantModel()), \
                 patch("src.api_server.mp.solutions.face_detection.FaceDetection", side_effect=detector_factory):
                with ThreadingHTTPServer(("127.0.0.1", 0), create_handler(registry)) as server:
                    thread = threading.Thread(target=server.serve_forever, daemon=True)
                    thread.start()
                    try:
                        # 1. Unknown GET/POST routes -> 404
                        for method, path in (("GET", "/api/unknown"), ("POST", "/api/unknown")):
                            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                            try:
                                conn.request(method, path)
                                res = conn.getresponse()
                                self.assertEqual((res.status, json.load(res)["error"]), (404, "NOT_FOUND"))
                            finally:
                                conn.close()

                        # 2. Malformed bodies (empty, corrupt JSON, JSON array, NaN threshold) -> 422
                        for raw_body in (b"", b"{not-json", b"[1, 2]", json.dumps({
                            "image_base64": b64_img, "model": "cnn", "emotion_threshold": float("nan")
                        }).encode("utf-8")):
                            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                            try:
                                conn.request("POST", "/api/predict", body=raw_body)
                                res = conn.getresponse()
                                self.assertEqual(res.status, 422)
                                res.read()
                            finally:
                                conn.close()

                        # 3. OPTIONS preflight -> 204 with localhost CORS
                        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                        try:
                            conn.request("OPTIONS", "/api/predict", headers={"Origin": "http://127.0.0.1:5173"})
                            res = conn.getresponse()
                            self.assertEqual(res.status, 204)
                            self.assertEqual(res.getheader("Access-Control-Allow-Origin"), "http://127.0.0.1:5173")
                            res.read()
                        finally:
                            conn.close()

                        # 4. Full-range fallback recovers face missed by short-range & skips tiny <10px box
                        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
                        try:
                            payload = json.dumps({
                                "image_base64": b64_img,
                                "model": "cnn",
                                "full_range_fallback": True,
                                "smoothing_alpha": 1.0,
                            })
                            conn.request("POST", "/api/predict", body=payload)
                            res = conn.getresponse()
                            self.assertEqual(res.status, 200)
                            body = json.load(res)
                            self.assertEqual(len(body["faces"]), 1)
                            self.assertEqual(body["faces"][0]["top_label"], "Happy")
                            self.assertFalse(body["faces"][0]["uncertain"])
                        finally:
                            conn.close()
                    finally:
                        server.shutdown()
                        thread.join()


if __name__ == "__main__":
    unittest.main()
