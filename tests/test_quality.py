import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import torch

from src.dataset import RobustEmotionDataset, scan_dataset_dir
from src.evaluate import change_lighting, make_metrics
from src.logging_utils import load_checkpoint_state_dict, load_json_file
from src.prediction import FaceSmoother, clip_face_box, predict_probabilities
from src.preprocessing import (
    PREPROCESS_MODES,
    apply_hsv_clahe,
    apply_hsv_hist_eq,
    apply_rgb_hist_eq,
    dynamic_gamma_correction,
    preprocess_face,
    preprocess_mode_from_config,
)


class QualityChecks(unittest.TestCase):
    def test_gamma_moves_brightness_toward_middle(self):
        for level in (20, 60, 200, 240):
            image = np.full((32, 32, 3), level, np.uint8)
            corrected = dynamic_gamma_correction(image)
            self.assertLess(abs(float(corrected.mean()) - 128), abs(level - 128))
            self.assertEqual(corrected.dtype, np.uint8)

    def test_gamma_without_clahe_is_applied(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dark.png"
            cv2.imwrite(str(path), np.full((16, 16, 3), 40, np.uint8))
            dataset = RobustEmotionDataset([str(path)], [0], use_clahe=False, use_gamma=True)
            self.assertGreater(float(dataset[0][0].float().mean()), 40)

    def test_hsv_and_rgb_histogram_modes_preserve_shape_and_expand_contrast(self):
        # Gradient BGR image with low contrast and distinct color hue
        ramp = np.linspace(30, 80, 32, dtype=np.uint8)
        dark_color = np.stack([
            np.tile(ramp, (32, 1)),               # B
            np.tile(ramp + 20, (32, 1)),          # G
            np.tile(ramp + 50, (32, 1)),          # R (warm skin-like tint)
        ], axis=2)

        hsv_eq = apply_hsv_hist_eq(dark_color)
        hsv_clahe = apply_hsv_clahe(dark_color)
        rgb_eq = apply_rgb_hist_eq(dark_color)

        for out in (hsv_eq, hsv_clahe, rgb_eq):
            self.assertEqual(out.shape, dark_color.shape)
            self.assertEqual(out.dtype, np.uint8)
            self.assertGreater(float(out.std()), float(dark_color.std()))

        # HSV histogram equalization preserves hue on color images better than per-channel RGB equalization
        orig_hue = cv2.cvtColor(dark_color, cv2.COLOR_BGR2HSV)[:, :, 0].astype(np.int16)
        hsv_hue = cv2.cvtColor(hsv_eq, cv2.COLOR_RGB2HSV)[:, :, 0].astype(np.int16)
        rgb_hue = cv2.cvtColor(rgb_eq, cv2.COLOR_RGB2HSV)[:, :, 0].astype(np.int16)
        self.assertLessEqual(float(np.abs(hsv_hue - orig_hue).mean()), float(np.abs(rgb_hue - orig_hue).mean()))

    def test_preprocess_modes_and_dataset_dispatch(self):
        image = np.full((16, 16, 3), 60, np.uint8)
        for mode in PREPROCESS_MODES:
            out = preprocess_face(image, mode=mode)
            self.assertEqual(out.shape, image.shape)
            self.assertEqual(out.dtype, np.uint8)
        with self.assertRaises(ValueError):
            preprocess_face(image, mode="invalid_mode")

        self.assertEqual(preprocess_mode_from_config({"no_clahe": True}), "rgb")
        self.assertEqual(preprocess_mode_from_config({"no_clahe": False}), "lab_clahe")
        self.assertEqual(preprocess_mode_from_config({"preprocess_mode": "hsv_hist"}), "hsv_hist")
        self.assertEqual(preprocess_mode_from_config({"no_clahe": False}, explicit_mode="rgb_hist"), "rgb_hist")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sample.png"
            gradient = np.tile(np.linspace(20, 70, 16, dtype=np.uint8), (16, 1))
            cv2.imwrite(str(path), np.stack([gradient, gradient, gradient], axis=2))
            ds_hsv = RobustEmotionDataset([str(path)], [0], preprocess_mode="hsv_hist")
            ds_rgb = RobustEmotionDataset([str(path)], [0], preprocess_mode="rgb_hist")
            self.assertGreater(float(ds_hsv[0][0].float().std()), float(gradient.std()))
            self.assertGreater(float(ds_rgb[0][0].float().std()), float(gradient.std()))

    def test_numeric_fer_labels_and_named_copy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("4", "5", "6", "sad"):
                (root / name).mkdir()
                (root / name / "image.png").touch()
            paths, labels = scan_dataset_dir(directory)
            self.assertEqual(len(paths), 3)
            self.assertEqual(set(labels), {4, 5, 6})
            self.assertNotIn("4", [Path(path).parent.name for path in paths])

    def test_clipping_does_not_shift_opposite_endpoint(self):
        self.assertEqual(clip_face_box(-0.1, 0.2, 0.4, 0.5, 100, 100), (0, 20, 30, 70))
        self.assertEqual(clip_face_box(-0.5, 0.2, 0.1, 0.5, 100, 100), (0, 20, 0, 70))

    def test_smoothing_tracks_faces_when_detection_order_changes(self):
        left, right = (0, 0, 20, 20), (100, 0, 120, 20)
        smoother = FaceSmoother(alpha=0.5, max_gap=2)
        smoother.update([left, right], [[1., 0.], [0., 1.]])
        result = smoother.update([right, left], [[0.2, 0.8], [0.8, 0.2]])
        np.testing.assert_allclose(result, [[0.1, 0.9], [0.9, 0.1]])
        for _ in range(3):
            smoother.update([], [])
        np.testing.assert_allclose(smoother.update([left], [[0., 1.]]), [[0., 1.]])

    def test_tta_averages_probabilities(self):
        class ToyModel(torch.nn.Module):
            def forward(self, inputs):
                score = inputs[:, 0, 0, 0]
                return torch.stack([score, -score], dim=1)
        image = torch.tensor([[[[1., -1.]]]])
        torch.testing.assert_close(predict_probabilities(ToyModel(), image, True), torch.tensor([[0.5, 0.5]]))

    def test_metrics_preserve_all_seven_classes(self):
        metrics = make_metrics(list(range(7)), list(range(7)))
        self.assertEqual(metrics["accuracy"], 1)
        self.assertEqual(metrics["macro_f1"], 1)
        np.testing.assert_array_equal(metrics["confusion_matrix"], np.eye(7, dtype=int))

    def test_stress_conditions_do_not_modify_original(self):
        image = np.full((8, 8, 3), 100, np.uint8)
        self.assertLess(change_lighting(image, "dark").mean(), image.mean())
        self.assertGreater(change_lighting(image, "bright").mean(), image.mean())
        shadow = change_lighting(image, "shadow")
        self.assertTrue(np.all(shadow[:, :4] == 35))
        self.assertTrue(np.all(shadow[:, 4:] == 100))
        self.assertTrue(np.all(image == 100))

    def test_camera_is_released_on_detector_failure(self):
        from src.inference import run_inference
        capture = MagicMock()
        capture.isOpened.return_value = True
        with patch("src.inference.os.path.isfile", return_value=True), \
             patch("src.inference.get_emotion_classifier", return_value=MagicMock()), \
             patch("src.inference.cv2.VideoCapture", return_value=capture), \
             patch("src.inference.cv2.destroyAllWindows") as destroy, \
             patch("src.inference.mp.solutions.face_detection.FaceDetection", side_effect=RuntimeError("detector failed")):
            with self.assertRaisesRegex(RuntimeError, "detector failed"):
                run_inference(device_str="cpu")
            capture.release.assert_called_once()
            destroy.assert_called_once()

    def test_webcam_frame_with_a_face_and_tta(self):
        from src.inference import run_inference
        class Classifier(torch.nn.Module):
            def forward(self, images):
                logits = torch.zeros((len(images), 7))
                logits[:, 3] = 8
                return logits
        capture = MagicMock()
        capture.isOpened.return_value = True
        capture.read.return_value = (True, np.full((64, 64, 3), 80, np.uint8))
        bbox = SimpleNamespace(xmin=0.1, ymin=0.1, width=0.8, height=0.8)
        detector = MagicMock()
        detector.process.return_value = SimpleNamespace(
            detections=[SimpleNamespace(location_data=SimpleNamespace(relative_bounding_box=bbox))])
        context = MagicMock()
        context.__enter__.return_value = detector
        with patch("src.inference.os.path.isfile", return_value=True), \
             patch("src.inference.get_emotion_classifier", return_value=Classifier()), \
             patch("src.inference.cv2.VideoCapture", return_value=capture), \
             patch("src.inference.cv2.destroyAllWindows"), \
             patch("src.inference.cv2.imshow") as show, \
             patch("src.inference.cv2.waitKey", return_value=ord("q")), \
             patch("src.inference.mp.solutions.face_detection.FaceDetection", return_value=context):
            run_inference(device_str="cpu", tta=True)
            show.assert_called_once()
            capture.release.assert_called_once()
            context.__exit__.assert_called_once()

    def test_logging_utils_safe_json_and_checkpoint_loading(self):
        import logging

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(load_json_file(root / "missing.json"), {})

            corrupt = root / "corrupt.json"
            corrupt.write_text("{bad json", encoding="utf-8")
            test_logger = logging.getLogger("test_logging_utils")
            with self.assertLogs(test_logger, level="WARNING") as captured:
                self.assertEqual(load_json_file(corrupt, logger=test_logger), {})
            self.assertTrue(any("Failed to read JSON file" in msg for msg in captured.output))

            ckpt = root / "nested.pth"
            torch.save({"model_state_dict": {"weight": torch.tensor([1.0])}}, ckpt)
            state = load_checkpoint_state_dict(ckpt)
            torch.testing.assert_close(state["weight"], torch.tensor([1.0]))


if __name__ == "__main__":
    unittest.main()
