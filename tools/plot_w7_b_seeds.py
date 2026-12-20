#!/usr/bin/env python3
"""Plot the two-seed comparison that selected final B (W7)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
DATA = json.loads((ROOT / "reports/W7_B_metrics.json").read_text())
AGG = DATA["aggregate_3d_moderate"]
RUNS = ["A30_seed666", "A30_seed2027", "e60_seed666", "e60_seed2027"]
CLASSES = ["Car", "Pedestrian", "Cyclist"]


def main() -> None:
    x = np.arange(len(CLASSES))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    for i, (name, label, color) in enumerate(
        [("A30", "A30 · 30 epochs", "#6b7280"), ("e60", "B = e60 · 60 epochs", "#0f766e")]
    ):
        means = [AGG[name]["mean"][c] for c in CLASSES]
        sds = [AGG[name]["sample_sd"][c] for c in CLASSES]
        bars = ax.bar(x + (i - 0.5) * width, means, width, yerr=sds, capsize=4,
                      label=label, color=color, alpha=0.9)
        ax.bar_label(bars, fmt="%.1f", fontsize=8.5, padding=3)
    # overlay the two individual seed values on their candidate's bar
    for j, cls in enumerate(CLASSES):
        for i, cand in enumerate(["A30", "e60"]):
            center = j + (i - 0.5) * width
            for k, seed in enumerate(["666", "2027"]):
                value = DATA["runs"][f"{cand}_seed{seed}"]["full_3d_ap_r40"][cls][1]
                ax.scatter(center + (k - 0.5) * width * 0.28, value, s=14,
                           color="black", zorder=4, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES)
    ax.set_ylabel("3D AP_R40 Moderate (%)")
    ax.set_ylim(0, 90)
    ax.set_title("W7 B selection — two seeds (666, 2027), 930-frame mini-train")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.0, 0.92, "bars: mean of 2 seeds; error bars: sample SD; dots: individual seeds",
            transform=ax.transAxes, fontsize=8, color="#444444")
    fig.tight_layout()
    out = ROOT / "figures/w7_b_seed_comparison.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
