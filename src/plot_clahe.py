"""Illustrate FER lighting stress tests and their brightness histograms."""

import argparse
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.evaluate import change_lighting
from src.preprocessing import preprocess_face


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=Path("data/test/happy/32307.png"))
    parser.add_argument("--gamma", action="store_true", help="Apply gamma before CLAHE")
    args = parser.parse_args()
    image = cv2.imread(str(args.image))
    if image is None:
        parser.error(f"Cannot read image: {args.image}")

    method = "Gamma + CLAHE" if args.gamma else "CLAHE"
    conditions = [("dark", "Thiếu sáng"), ("bright", "Quá sáng"), ("shadow", "Bóng che")]
    fig, axes = plt.subplots(3, 3, figsize=(10, 8), constrained_layout=True,
                             gridspec_kw={"width_ratios": [1, 1, 2.2]})
    fig.suptitle(f"Ảnh {args.image.name} · Phân bố độ sáng trước và sau {method}", fontsize=15)
    for ax, title in zip(axes[0], ["Trước xử lý", f"Sau {method}", "Phân bố mức sáng"]):
        ax.set_title(title)

    bins = np.arange(0, 257, 8)
    for row, (condition, label) in enumerate(conditions):
        before = change_lighting(image, condition)
        after = preprocess_face(before, use_gamma=args.gamma)
        first, second, histogram = axes[row]
        first.imshow(cv2.cvtColor(before, cv2.COLOR_BGR2RGB), interpolation="nearest")
        second.imshow(after, interpolation="nearest")
        first.set_ylabel(label)
        for ax in (first, second):
            ax.set_xticks([])
            ax.set_yticks([])
        for pixels, conversion, legend, color in [
            (before, cv2.COLOR_BGR2LAB, "Trước", "#475569"),
            (after, cv2.COLOR_RGB2LAB, "Sau", "#007e75"),
        ]:
            lightness = cv2.cvtColor(pixels, conversion)[:, :, 0]
            counts, _ = np.histogram(lightness, bins=bins)
            histogram.stairs(100 * counts / lightness.size, bins, label=legend, color=color)
        histogram.set_xlim(0, 256)
        histogram.set_ylabel("Pixel (%)")
        histogram.grid(axis="y", alpha=0.2)
    max_y = max(ax.get_ylim()[1] for ax in axes[:, 2])
    for ax in axes[:, 2]:
        ax.set_ylim(0, max_y)
    axes[0, 2].legend()
    axes[-1, 2].set_xlabel("Kênh L của LAB (0–255)")
    suffix = "gamma_clahe" if args.gamma else "clahe"
    output = Path("reports") / "figures" / f"histogram_{args.image.stem}_{suffix}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=220)
    plt.close(fig)
    print(f"Figure saved: {output.resolve()}")


if __name__ == "__main__":
    main()
