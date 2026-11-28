"""Export reproducible FER metrics and figures for a coursework report.

Use validation while choosing settings; use test only for the final comparison.
Lighting conditions are synthetic stress tests, not real-world guarantees.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from typing import List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
import torch
from torch.utils.data import DataLoader, Dataset

from src.dataset import build_transforms, scan_dataset_dir
from src.logging_utils import (
    EMOTION_LABELS,
    configure_logging,
    get_logger,
    load_json_file,
    resolve_torch_device,
)
from src.model import get_emotion_classifier
from src.prediction import predict_probabilities
from src.preprocessing import (
    PREPROCESS_MODES,
    preprocess_face,
    preprocess_mode_from_config,
    resolve_preprocess_mode,
)

logger = get_logger(__name__)
LABELS = EMOTION_LABELS
CONDITIONS = {
    "clean": "Original image",
    "dark": "Multiply pixel values by 0.45, before preprocessing",
    "bright": "Multiply pixel values by 1.65 and clip, before preprocessing",
    "shadow": "Multiply the left half by 0.35, before preprocessing",
}


def change_lighting(image: np.ndarray, condition: str) -> np.ndarray:
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    result = image.astype(np.float32)
    if condition == "dark":
        result *= 0.45
    elif condition == "bright":
        result *= 1.65
    elif condition == "shadow":
        result[:, : image.shape[1] // 2] *= 0.35
    return np.clip(result, 0, 255).astype(np.uint8)


class EvaluationDataset(Dataset):
    def __init__(self, paths, labels, condition, img_size, use_clahe, use_gamma, preprocess_mode=None):
        self.paths, self.labels = paths, labels
        self.condition = condition
        self.preprocess_mode = resolve_preprocess_mode(preprocess_mode, use_clahe=use_clahe)
        self.use_clahe = self.preprocess_mode in {"lab_clahe", "hsv_clahe"}
        self.use_gamma = use_gamma
        self.transform = build_transforms(img_size)[1]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = cv2.imread(self.paths[index])
        if image is None:
            raise ValueError(f"Unreadable image: {self.paths[index]}")
        image = change_lighting(image, self.condition)
        image = preprocess_face(image, use_gamma=self.use_gamma, mode=self.preprocess_mode)
        return self.transform(image=image)["image"], self.labels[index]


def make_metrics(targets, predictions) -> dict:
    if not targets or len(targets) != len(predictions):
        raise ValueError("targets and predictions must be non-empty and of equal length.")
    indices = list(range(len(LABELS)))
    return {
        "samples": len(targets),
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, labels=indices, average="macro", zero_division=0)),
        "per_class": classification_report(
            targets, predictions, labels=indices, target_names=LABELS, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(targets, predictions, labels=indices).tolist(),
    }


def save_confusion(matrix, path: Path, title: str) -> None:
    matrix = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(8, 7))
    plot = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(plot, ax=ax, label="Images")
    ax.set(
        xticks=range(7),
        yticks=range(7),
        xticklabels=LABELS,
        yticklabels=LABELS,
        xlabel="Predicted class",
        ylabel="True class",
        title=title,
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    for row in range(7):
        for col in range(7):
            ax.text(
                col,
                row,
                str(matrix[row, col]),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > matrix.max() / 2 else "black",
            )
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_curves(history_path: Path, output: Path) -> None:
    if not history_path.exists():
        return
    try:
        history = json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not parse training history '%s': %s", history_path, exc)
        return
    if not history:
        return
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    epochs = [row["epoch"] for row in history]
    for axis, suffix, title in zip(axes[:2], ["loss", "accuracy"], ["Loss", "Accuracy"]):
        for split in ["train", "val"]:
            axis.plot(epochs, [row[f"{split}_{suffix}"] for row in history], marker="o", label=split)
        axis.set(xlabel="Epoch", ylabel=title, title=title)
        axis.legend()
    axes[2].plot(epochs, [row["val_macro_f1"] for row in history], marker="o")
    axes[2].set(xlabel="Epoch", ylabel="Macro-F1", title="Validation macro-F1", ylim=(0, 1))
    axes[1].set_ylim(0, 1)
    for axis in axes:
        axis.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=180)
    plt.close(fig)
    (output / "history_snapshot.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


def sample_balanced_subset(
    paths: List[str], labels: List[int], samples_per_class: int, seed: int = 42
) -> Tuple[List[str], List[int]]:
    """Sample a small balanced subset strictly for smoke-testing the pipeline."""
    indices = []
    rng = np.random.default_rng(seed)
    for label in range(len(LABELS)):
        group = np.flatnonzero(np.asarray(labels) == label)
        indices.extend(rng.permutation(group)[:samples_per_class].tolist())
    return [paths[i] for i in indices], [labels[i] for i in indices]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=None, help="Mặc định weights/<model>_scratch/best_emotion_model.pth")
    parser.add_argument("--model", choices=["cnn", "resnet50"], default=None)
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--conditions", nargs="+", choices=list(CONDITIONS), default=["clean"])
    parser.add_argument("--output", required=True, help="New output directory (will not overwrite a report)")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tta", action="store_true", help="Average original and horizontal-flip probabilities")
    parser.add_argument("--img_size", type=int, default=None)
    parser.add_argument("--clahe", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument(
        "--preprocess_mode",
        choices=PREPROCESS_MODES,
        default=None,
        help="Ghi đè chế độ xử lý ảnh: lab_clahe, hsv_hist, hsv_clahe, rgb_hist, rgb",
    )
    parser.add_argument("--gamma", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--samples_per_class", type=int, default=0, help="0=all; >0=small smoke test only")
    return parser


def evaluate_condition(
    model: torch.nn.Module,
    paths: List[str],
    labels: List[int],
    condition: str,
    args: argparse.Namespace,
    img_size: int,
    use_clahe: bool,
    use_gamma: bool,
    preprocess_mode: str,
    device: torch.device,
    output: Path,
) -> dict:
    dataset = EvaluationDataset(
        paths, labels, condition, img_size, use_clahe, use_gamma, preprocess_mode=preprocess_mode
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, num_workers=args.num_workers, shuffle=False)
    targets, predictions = [], []
    with torch.inference_mode():
        for images, batch_labels in loader:
            preds = predict_probabilities(model, images.to(device), args.tta).argmax(dim=1).cpu().tolist()
            predictions.extend(preds)
            targets.extend(batch_labels.tolist())

    metrics = make_metrics(targets, predictions)
    metrics["description"] = CONDITIONS[condition]
    title = f"{args.split} / {condition} / n={len(targets)}"
    if args.samples_per_class:
        title += " (smoke test only)"
    save_confusion(metrics["confusion_matrix"], output / f"confusion_{condition}.png", title)
    with (output / f"predictions_{condition}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image", "true_label", "predicted_label"])
        writer.writerows((path, LABELS[t], LABELS[p]) for path, t, p in zip(paths, targets, predictions))
    logger.info(
        "%s: n=%d accuracy=%.4f macro_f1=%.4f",
        condition,
        len(targets),
        metrics["accuracy"],
        metrics["macro_f1"],
    )
    return metrics


def main() -> None:
    configure_logging()
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.batch_size < 1 or args.samples_per_class < 0:
        parser.error("Invalid batch size or samples_per_class")

    weights = Path(args.weights or f"weights/{args.model or 'resnet50'}_scratch/best_emotion_model.pth")
    config = load_json_file(weights.parent / "training_config.json", logger=logger)
    img_size = args.img_size if args.img_size is not None else config.get("img_size", 224)
    preprocess_mode = preprocess_mode_from_config(config, explicit_mode=args.preprocess_mode, explicit_clahe=args.clahe)
    use_clahe = preprocess_mode in {"lab_clahe", "hsv_clahe"}
    use_gamma = args.gamma if args.gamma is not None else config.get("use_gamma", False)

    paths, labels = scan_dataset_dir(str(Path(args.data_dir) / args.split))
    if not paths:
        parser.error("No images found for the requested split")
    if args.samples_per_class:
        paths, labels = sample_balanced_subset(paths, labels, args.samples_per_class)

    # Load and hash identical bytes even if a training job replaces the checkpoint.
    payload = weights.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    architecture = args.model or config.get("model", "resnet50")
    model = get_emotion_classifier(pretrained=False, architecture=architecture)
    model.load_state_dict(state)
    del payload, state

    torch.set_num_threads(2)
    device = resolve_torch_device(args.device, logger=logger)
    model.to(device).eval()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)

    try:
        checkpoint_ref = str(weights.resolve().relative_to(Path.cwd().resolve())).replace("\\", "/")
    except ValueError:
        checkpoint_ref = weights.name

    report = {
        "checkpoint": checkpoint_ref,
        "checkpoint_sha256": digest,
        "model": architecture,
        "initialization": config.get("initialization", "legacy/unspecified"),
        "split": args.split,
        "sampled_smoke_test": bool(args.samples_per_class),
        "labels": LABELS,
        "preprocessing": {"img_size": img_size, "mode": preprocess_mode, "clahe": use_clahe, "gamma": use_gamma},
        "horizontal_flip_tta": args.tta,
        "conditions": {},
    }
    for condition in dict.fromkeys(args.conditions):
        report["conditions"][condition] = evaluate_condition(
            model, paths, labels, condition, args, img_size, use_clahe, use_gamma, preprocess_mode, device, output
        )

    with (output / "per_class.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["condition", "class", "precision", "recall", "f1", "support"])
        for condition, metrics in report["conditions"].items():
            for name in LABELS:
                row = metrics["per_class"][name]
                writer.writerow([condition, name, row["precision"], row["recall"], row["f1-score"], row["support"]])

    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_curves(weights.parent / "training_history.json", output)
    logger.info("Report saved: %s", output.resolve())


if __name__ == "__main__":
    main()
