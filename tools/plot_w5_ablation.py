#!/usr/bin/env python3
"""Plot the W5 one-factor augmentation ablation from the recorded metrics."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "reports/W5_ablation_metrics.json").read_text())
RUN_ORDER = [
    "A30",
    "abl_no_gt_sampling",
    "abl_no_flip",
    "abl_no_rotation",
    "abl_no_scaling",
    "abl_no_geometric",
]
LABELS = {
    "A30": "A30 (all)",
    "abl_no_gt_sampling": "− gt_sampling",
    "abl_no_flip": "− flip",
    "abl_no_rotation": "− rotation",
    "abl_no_scaling": "− scaling",
    "abl_no_geometric": "− all geometric",
}
CLASSES = ["Car", "Pedestrian", "Cyclist"]


def main() -> None:
    x = np.arange(len(RUN_ORDER))
    width = 0.25
    fig, ax = plt.subplots(figsize=(12.5, 5.0))
    colors = ["#0f766e", "#b45309", "#7c3aed"]
    for i, (cls, color) in enumerate(zip(CLASSES, colors)):
        values = [DATA["runs"][run]["3d_ap_r40"][cls][1] for run in RUN_ORDER]
        bars = ax.bar(x + (i - 1) * width, values, width, label=cls, color=color)
        ax.bar_label(bars, fmt="%.1f", fontsize=7.5, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels([LABELS[run] for run in RUN_ORDER], rotation=18, ha="right")
    ax.set_ylabel("3D AP_R40 Moderate (%)")
    ax.set_ylim(0, 80)
    ax.set_title("W5 augmentation ablation — 930-frame mini-train, 30 epochs, single seed")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(ncol=3, frameon=False, loc="upper right")
    fig.tight_layout()
    out = ROOT / "figures/w5_ablation_3d_ap_r40.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
