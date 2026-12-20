#!/usr/bin/env python3
"""Plot measured KITTI-val A_ref / A10 / A30 3D AP_R40 metrics."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
RUNS = [
    ("A_ref (pretrained)", ROOT / "reports/A_ref_metrics_r40.json"),
    ("A10 (10 epochs)", ROOT / "reports/A10_metrics_r40.json"),
    ("A30 (30 epochs)", ROOT / "reports/A30_metrics_r40.json"),
]
CLASSES = ["Car", "Pedestrian", "Cyclist"]
LEVELS = [
    ("Easy", "easy"),
    ("Moderate", "moderate"),
    ("Hard", "hard"),
]


def main() -> None:
    data = [(label, json.loads(path.read_text())) for label, path in RUNS]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), sharey=True)
    colors = ["#6b7280", "#d97706", "#0f766e"]
    x = np.arange(len(CLASSES))
    width = 0.25
    for ax, (level_label, level_key) in zip(axes, LEVELS):
        for i, ((label, run), color) in enumerate(zip(data, colors)):
            values = [run[f"{cls}_3d"][level_key] for cls in CLASSES]
            bars = ax.bar(x + (i - 1) * width, values, width, label=label, color=color)
            ax.bar_label(bars, fmt="%.1f", fontsize=7.5, padding=2)
        ax.set_title(f"3D AP_R40 · {level_label}")
        ax.set_xticks(x)
        ax.set_xticklabels(CLASSES)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("AP (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.97))
    fig.suptitle(
        "KITTI official val (3769 frames) — PointPillars baselines, AP_R40 at IoU=0.70",
        y=0.995,
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    out = ROOT / "figures/baseline_3d_ap_r40.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
