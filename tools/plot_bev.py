from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    path = Path("data/samples/000008.bin")
    points = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    print("points:", points.shape)

    x, y, z, intensity = points.T
    mask = (x > 0) & (x < 80) & (np.abs(y) < 40)

    fig, ax = plt.subplots(figsize=(9, 7))
    scatter = ax.scatter(
        x[mask],
        y[mask],
        c=z[mask],
        s=0.5,
        cmap="viridis",
        vmin=-3,
        vmax=3,
    )
    ax.set_xlabel("x forward (m)")
    ax.set_ylabel("y left (m)")
    ax.set_title("KITTI 000008 BEV (colored by height)")
    ax.set_aspect("equal")
    fig.colorbar(scatter, ax=ax, label="z (m)")

    Path("figures").mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig("figures/bev_000008.png", dpi=160)
    print("saved figures/bev_000008.png")


if __name__ == "__main__":
    main()
