#!/usr/bin/env python3
"""Plot W6 LR / training-budget tuning from the recorded metrics."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "reports/W6_tuning_metrics.json").read_text())
RUNS = ["A30", "tune_lr001_e30", "tune_lr003_e60"]
LABELS = ["A30\nLR 0.003 · 30ep", "LR 0.001 · 30ep", "LR 0.003 · 60ep"]
CLASSES = ["Car", "Pedestrian", "Cyclist"]


def main() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), sharey=True)
    x = np.arange(len(RUNS))
    width = 0.25
    colors = ["#0f766e", "#b45309", "#7c3aed"]
    for ax, (field, title) in zip(
        axes,
        [("3d_ap_r40", "3D AP_R40 Moderate"), ("bev_ap_r40", "BEV AP_R40 Moderate")],
    ):
        for i, (cls, color) in enumerate(zip(CLASSES, colors)):
            values = [DATA["runs"][r][field][cls][1] for r in RUNS]
            bars = ax.bar(x + (i - 1) * width, values, width, label=cls, color=color)
            ax.bar_label(bars, fmt="%.1f", fontsize=7.5, padding=2)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(LABELS, fontsize=8.5)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("AP_R40 (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.925))
    fig.suptitle("W6 controlled tuning — KITTI official val 3769 frames, single seed", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    out = ROOT / "figures/w6_tuning_3d_ap_r40.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
