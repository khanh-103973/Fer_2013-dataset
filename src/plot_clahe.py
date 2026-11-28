"""Illustrate FER lighting stress tests and brightness histograms (LAB CLAHE, HSV Histogram, RGB Histogram)."""

import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluate import change_lighting
from src.logging_utils import configure_logging, get_logger
from src.preprocessing import preprocess_face

logger = get_logger(__name__)


def plot_single_method(image: np.ndarray, image_path: Path, mode: str, use_gamma: bool) -> Path:
    mode_labels = {
        "lab_clahe": "LAB CLAHE (kênh L)",
        "hsv_hist": "HSV Histogram (kênh V)",
        "hsv_clahe": "HSV CLAHE (kênh V)",
        "rgb_hist": "RGB Histogram",
        "rgb": "RGB gốc",
    }
    method = f"Gamma + {mode_labels[mode]}" if use_gamma else mode_labels[mode]
    conditions = [("dark", "Thiếu sáng"), ("bright", "Quá sáng"), ("shadow", "Bóng che")]
    fig, axes = plt.subplots(3, 3, figsize=(10, 8), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1, 2.2]})
    fig.suptitle(f"Ảnh {image_path.name} · Phân bố độ sáng trước và sau {method}", fontsize=14)
    for ax, title in zip(axes[0], ["Trước xử lý", f"Sau {method}", "Phân bố mức sáng"]):
        ax.set_title(title)

    use_hsv_channel = mode in {"hsv_hist", "hsv_clahe"}
    bins = np.arange(0, 257, 8)
    for row, (condition, label) in enumerate(conditions):
        before = change_lighting(image, condition)
        after = preprocess_face(before, use_gamma=use_gamma, mode=mode)
        first, second, histogram = axes[row]
        first.imshow(cv2.cvtColor(before, cv2.COLOR_BGR2RGB), interpolation="nearest")
        second.imshow(after, interpolation="nearest")
        first.set_ylabel(label)
        for ax in (first, second):
            ax.set_xticks([])
            ax.set_yticks([])
        for pixels, conversion, channel_idx, legend, color in [
            (before, cv2.COLOR_BGR2HSV if use_hsv_channel else cv2.COLOR_BGR2LAB,
             2 if use_hsv_channel else 0, "Trước", "#475569"),
            (after, cv2.COLOR_RGB2HSV if use_hsv_channel else cv2.COLOR_RGB2LAB,
             2 if use_hsv_channel else 0, "Sau", "#007e75"),
        ]:
            intensity = cv2.cvtColor(pixels, conversion)[:, :, channel_idx]
            counts, _ = np.histogram(intensity, bins=bins)
            histogram.stairs(100 * counts / intensity.size, bins, label=legend, color=color)
        histogram.set_xlim(0, 256)
        histogram.set_ylabel("Pixel (%)")
        histogram.grid(axis="y", alpha=0.2)
    max_y = max(ax.get_ylim()[1] for ax in axes[:, 2])
    for ax in axes[:, 2]:
        ax.set_ylim(0, max_y)
    axes[0, 2].legend()
    axes[-1, 2].set_xlabel("Kênh V của HSV (0–255)" if use_hsv_channel else "Kênh L của LAB (0–255)")
    suffix = f"gamma_{mode}" if use_gamma else ("clahe" if mode == "lab_clahe" else mode)
    output = Path("reports") / "figures" / f"histogram_{image_path.stem}_{suffix}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def plot_color_space_comparison(image: np.ndarray, image_path: Path, use_gamma: bool) -> Path:
    """So sánh trực quan RGB gốc, RGB Histogram, HSV Histogram (kênh V), HSV CLAHE và LAB CLAHE."""
    conditions = [("dark", "Thiếu sáng"), ("bright", "Quá sáng"), ("shadow", "Bóng che")]
    columns = [
        ("rgb", "Trước xử lý (RGB)"),
        ("rgb_hist", "RGB Histogram"),
        ("hsv_hist", "HSV Histogram (V)"),
        ("hsv_clahe", "HSV CLAHE (V)"),
        ("lab_clahe", "LAB CLAHE (L)"),
    ]
    fig, axes = plt.subplots(
        len(conditions), len(columns) + 1, figsize=(15, 8.2), constrained_layout=True,
        gridspec_kw={"width_ratios": [1, 1, 1, 1, 1, 2.0]},
    )
    title_suffix = " (kèm Dynamic Gamma)" if use_gamma else ""
    fig.suptitle(f"So sánh xử lý ảnh RGB / HSV Histogram / LAB CLAHE · {image_path.name}{title_suffix}", fontsize=14)
    for ax, title in zip(axes[0], [col[1] for col in columns] + ["Histogram kênh V (HSV)"]):
        ax.set_title(title, fontsize=10.5)

    bins = np.arange(0, 257, 8)
    hist_styles = [
        ("rgb", "Trước", "#475569", 1.4),
        ("rgb_hist", "RGB Hist", "#d97706", 1.4),
        ("hsv_hist", "HSV Hist (V)", "#2563eb", 1.6),
        ("lab_clahe", "LAB CLAHE (L)", "#007e75", 1.6),
    ]
    for row, (condition, label) in enumerate(conditions):
        degraded = change_lighting(image, condition)
        rendered = {}
        for col_idx, (mode, _) in enumerate(columns):
            rgb_out = (
                cv2.cvtColor(degraded, cv2.COLOR_BGR2RGB)
                if mode == "rgb"
                else preprocess_face(degraded, use_gamma=use_gamma, mode=mode)
            )
            rendered[mode] = rgb_out
            ax = axes[row, col_idx]
            ax.imshow(rgb_out, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if col_idx == 0:
                ax.set_ylabel(label, fontsize=11)

        hist_ax = axes[row, -1]
        for mode, legend, color, lw in hist_styles:
            v_channel = cv2.cvtColor(rendered[mode], cv2.COLOR_RGB2HSV)[:, :, 2]
            counts, _ = np.histogram(v_channel, bins=bins)
            hist_ax.stairs(100 * counts / v_channel.size, bins, label=legend, color=color, linewidth=lw)
        hist_ax.set_xlim(0, 256)
        hist_ax.set_ylabel("Pixel (%)")
        hist_ax.grid(axis="y", alpha=0.2)

    max_y = max(ax.get_ylim()[1] for ax in axes[:, -1])
    for ax in axes[:, -1]:
        ax.set_ylim(0, max_y)
    axes[0, -1].legend(fontsize=8.5)
    axes[-1, -1].set_xlabel("Cường độ kênh V trong HSV (0–255)")

    suffix = "gamma" if use_gamma else "no_gamma"
    output = Path("reports") / "figures" / f"compare_rgb_hsv_lab_{image_path.stem}_{suffix}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)
    return output


def main():
    configure_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=Path("data/test/happy/32307.png"))
    parser.add_argument("--gamma", action="store_true", help="Apply gamma before histogram equalization")
    parser.add_argument(
        "--mode",
        choices=("lab_clahe", "hsv_hist", "hsv_clahe", "rgb_hist", "rgb"),
        default="lab_clahe",
        help="Chế độ tiền xử lý cho biểu đồ đơn",
    )
    parser.add_argument(
        "--compare_spaces",
        action="store_true",
        help="Vẽ hình so sánh trực tiếp RGB, RGB Histogram, HSV Histogram, HSV CLAHE và LAB CLAHE",
    )
    args = parser.parse_args()
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Cannot read image: {args.image}")

    if args.compare_spaces:
        output = plot_color_space_comparison(image, args.image, use_gamma=args.gamma)
    else:
        output = plot_single_method(image, args.image, mode=args.mode, use_gamma=args.gamma)
    logger.info("Figure saved: %s", output.resolve())


if __name__ == "__main__":
    main()
