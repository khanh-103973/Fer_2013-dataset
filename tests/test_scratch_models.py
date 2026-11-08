import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torchvision import models

from src.model import EmotionCNN, get_emotion_classifier
from src.train import validate_scratch_resume


class ScratchModelChecks(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_resnet_initialization_does_not_request_pretrained_weights(self):
        with patch("src.model.models.resnet50", wraps=models.resnet50) as factory:
            model = get_emotion_classifier()
            factory.assert_called_once_with(weights=None)
            self.assertEqual(model.fc[-1].out_features, 7)

    def test_both_models_learn_and_reload_without_external_weights(self):
        for architecture in ("cnn", "resnet50"):
            with self.subTest(model=architecture), tempfile.TemporaryDirectory() as directory:
                model = get_emotion_classifier(architecture=architecture)
                images = torch.randn(2, 3, 48, 48)
                optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
                before = next(model.parameters()).detach().clone()
                logits = model(images)
                self.assertEqual(tuple(logits.shape), (2, 7))
                loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 6]))
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                optimizer.step()
                self.assertFalse(torch.equal(before, next(model.parameters())))
                model.eval()
                with torch.inference_mode():
                    expected = model(images)
                path = Path(directory) / "model.pth"
                torch.save(model.state_dict(), path)
                loaded = get_emotion_classifier(architecture=architecture, checkpoint_path=str(path)).eval()
                with torch.inference_mode():
                    torch.testing.assert_close(loaded(images), expected)

    def test_custom_cnn_and_resume_origin_checks(self):
        self.assertIsInstance(get_emotion_classifier(architecture="cnn"), EmotionCNN)
        with self.assertRaises(ValueError):
            get_emotion_classifier(architecture="cnn", pretrained=True)
        with self.assertRaises(ValueError):
            validate_scratch_resume({}, "resnet50")
        with self.assertRaises(ValueError):
            validate_scratch_resume({"model": "cnn", "initialization": "random"}, "resnet50")
        validate_scratch_resume({"model": "cnn", "initialization": "random"}, "cnn")

    def test_train_and_evaluate_custom_cnn_end_to_end(self):
        # Temporary synthetic images exercise the pipeline, not model quality.
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rng = np.random.default_rng(42)
            for split, count in (("train", 2), ("val", 1), ("test", 1)):
                for label in ("angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"):
                    folder = root / "data" / split / label
                    folder.mkdir(parents=True)
                    for index in range(count):
                        cv2.imwrite(str(folder / f"{index}.png"), rng.integers(0, 256, (48, 48, 3), dtype=np.uint8))
            environment = dict(os.environ, NO_ALBUMENTATIONS_UPDATE="1", PYTHONUTF8="1")
            weights = root / "cnn"
            command = [sys.executable, "-m", "src.train", "--model", "cnn", "--data_dir", str(root / "data"),
                       "--weights_dir", str(weights), "--epochs", "1", "--batch_size", "4", "--img_size", "48",
                       "--device", "cpu", "--num_workers", "0"]
            trained = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", env=environment, timeout=120)
            self.assertEqual(trained.returncode, 0, trained.stdout + trained.stderr)
            config = json.loads((weights / "training_config.json").read_text(encoding="utf-8"))
            self.assertEqual(config["model"], "cnn")
            self.assertEqual(config["initialization"], "random")
            checkpoint = torch.load(weights / "training_checkpoint.pth", map_location="cpu", weights_only=True)
            self.assertEqual(checkpoint["config"]["initialization"], "random")
            self.assertTrue((weights / "test_metrics.json").exists())
            evaluated = subprocess.run(
                [sys.executable, "-m", "src.evaluate", "--weights", str(weights / "best_emotion_model.pth"),
                 "--data_dir", str(root / "data"), "--device", "cpu", "--output", str(root / "report")],
                capture_output=True, text=True, encoding="utf-8", env=environment, timeout=120)
            self.assertEqual(evaluated.returncode, 0, evaluated.stdout + evaluated.stderr)
            metrics = json.loads((root / "report" / "metrics.json").read_text(encoding="utf-8"))
            self.assertEqual(metrics["model"], "cnn")
            self.assertEqual(metrics["initialization"], "random")
            self.assertEqual(metrics["conditions"]["clean"]["samples"], 7)


if __name__ == "__main__":
    unittest.main()
