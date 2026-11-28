"""Measure single-face classification latency for scratch checkpoints."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
from time import perf_counter

import torch

from src.api_server import resolve_default_cnn_weights
from src.logging_utils import configure_logging, get_logger, load_checkpoint_state_dict
from src.model import get_emotion_classifier
from src.prediction import predict_probabilities

logger = get_logger(__name__)


@torch.inference_mode()
def main() -> None:
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cnn_weights",
        default=None,
        help="Đường dẫn checkpoint CNN (mặc định theo resolve_default_cnn_weights)",
    )
    parser.add_argument("--resnet50_weights", default="weights/resnet50_scratch/best_emotion_model.pth")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this GPU benchmark.")
    torch.manual_seed(42)
    gpu = torch.cuda.get_device_name()
    image = torch.randn(1, 3, 224, 224, device="cuda")
    targets = (
        ("cnn", Path(args.cnn_weights) if args.cnn_weights else resolve_default_cnn_weights()),
        ("resnet50", Path(args.resnet50_weights)),
    )
    rows = []
    for name, weights in targets:
        if not weights.is_file():
            raise SystemExit(f"Missing checkpoint for {name}: {weights}")
        state = load_checkpoint_state_dict(weights, map_location="cpu")
        model = get_emotion_classifier(pretrained=False, architecture=name)
        model.load_state_dict(state)
        model.to("cuda").eval()
        for tta in (False, True):
            for _ in range(20):
                predict_probabilities(model, image, tta)
            torch.cuda.synchronize()
            elapsed = 0.0
            for _ in range(100):
                start = perf_counter()
                predict_probabilities(model, image, tta)
                torch.cuda.synchronize()
                elapsed += perf_counter() - start
            row = {
                "model": name,
                "tta": tta,
                "gpu": gpu,
                "batch_size": 1,
                "img_size": 224,
                "precision": "FP32",
                "iterations": 100,
                "checkpoint": str(weights),
                "parameters": sum(p.numel() for p in model.parameters()),
                "checkpoint_MiB": round(weights.stat().st_size / 2**20, 3),
                "mean_ms_per_face": round(elapsed * 1000 / 100, 3),
            }
            rows.append(row)
            logger.info(
                "%s TTA=%s: %s parameters, %.3f MiB, %.3f ms/face",
                name,
                tta,
                f"{row['parameters']:,}",
                row["checkpoint_MiB"],
                row["mean_ms_per_face"],
            )
    timestamp = f"{datetime.now():%Y%m%d_%H%M%S_%f}"
    output = Path("reports") / f"benchmark_{timestamp}.csv"
    output.parent.mkdir(exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    logger.info("Report saved: %s", output.resolve())


if __name__ == "__main__":
    main()
