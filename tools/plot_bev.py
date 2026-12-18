from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    path = Path("data/samples/000008.bin")
    points = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
    print("points:", points.shape)

    x, y, z, intensity = points.T
    mask = (x > 0) & (x < 80) & (np.abs(y) < 40)

    views = {
        "height": (z, -3, 3),
        "intensity": (intensity, 0, 1),
        "range": (np.sqrt(x**2 + y**2), 0, 80),
    }
    colorbar_labels = {
        "height": "z (m)",
        "intensity": "intensity",
        "range": "range (m)",
    }

    figures_dir = Path("figures")
    figures_dir.mkdir(exist_ok=True)

    for name, (values, vmin, vmax) in views.items():
        fig, ax = plt.subplots(figsize=(9, 7))
        scatter = ax.scatter(
            x[mask],
            y[mask],
            c=values[mask],
            s=0.5,
            cmap="viridis",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_xlabel("x forward (m)")
        ax.set_ylabel("y left (m)")
        ax.set_title(f"KITTI 000008 BEV (colored by {name})")
        ax.set_aspect("equal")
        fig.colorbar(scatter, ax=ax, label=colorbar_labels[name])

        fig.tight_layout()
        output_path = figures_dir / f"bev_000008_{name}.png"
        fig.savefig(output_path, dpi=160)
        plt.close(fig)
        print(f"saved {output_path}")


if __name__ == "__main__":
    main()
