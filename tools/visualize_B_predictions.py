#!/usr/bin/env python3
"""BEV qualitative view of B (e60 seed 666) on selected KITTI-val frames.

This is a visualization helper, not an evaluator. Prediction boxes are
top-k per class by score; GT boxes are all non-DontCare boxes in the frame.
"""

import argparse
import pickle
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon


RESULT = (
    "/home/featurize/work/OpenPCDet/output/kitti_models/tuning/tune_lr003_e60/"
    "W6/eval/eval_with_train/epoch_60/val/result.pkl"
)
INFOS = "/home/featurize/data/kitti/kitti_infos_val.pkl"
ROOT = Path("/home/featurize/data/kitti/training/velodyne")
CLASS_COLOR = {"Car": "#dc2626", "Pedestrian": "#2563eb", "Cyclist": "#059669", "Truck": "#6b7280"}


def box_corners(box):
    x, y, _, length, width, _, yaw = [float(v) for v in box[:7]]
    u = np.array([np.cos(yaw), np.sin(yaw)])
    v = np.array([-np.sin(yaw), np.cos(yaw)])
    c = np.array([x, y])
    return np.array([c - u * length / 2 - v * width / 2, c + u * length / 2 - v * width / 2,
                     c + u * length / 2 + v * width / 2, c - u * length / 2 + v * width / 2])


def add_box(ax, box, color, linestyle="-", linewidth=1.6, alpha=0.95):
    poly = Polygon(box_corners(box), closed=True, fill=False, edgecolor=color,
                   linestyle=linestyle, linewidth=linewidth, alpha=alpha + 0.05)
    ax.add_patch(poly)
    # short heading tick at the front-center
    x, y, _, length, width, _, yaw = [float(v) for v in box[:7]]
    c = np.array([x, y])
    u = np.array([np.cos(yaw), np.sin(yaw)])
    front = c + u * length / 2
    ax.plot([front[0], front[0] + u[0] * 0.9], [front[1], front[1] + u[1] * 0.9],
            color=color, lw=1.2, alpha=alpha)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", nargs="+", default=["000001"])
    ap.add_argument("--result", default=RESULT)
    ap.add_argument("--infos", default=INFOS)
    ap.add_argument("--velodyne-root", type=Path, default=ROOT)
    ap.add_argument("--out-dir", type=Path, default=Path("/home/featurize/work/kitti-pointpillars-3d-detection/figures"))
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--xlim", type=float, nargs=2, default=[0, 65])
    ap.add_argument("--ylim", type=float, nargs=2, default=[-30, 30])
    args = ap.parse_args()

    with open(args.result, "rb") as f:
        results = pickle.load(f)
    with open(args.infos, "rb") as f:
        infos = pickle.load(f)
    res_by_id = {d["frame_id"]: d for d in results}
    info_by_id = {x["image"]["image_idx"]: x for x in infos}
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for fid in args.frames:
        info = info_by_id[fid]
        pred = res_by_id[fid]
        pts = np.fromfile(args.velodyne_root / f"{fid}.bin", dtype=np.float32).reshape(-1, 4)
        mask = (pts[:, 0] >= args.xlim[0]) & (pts[:, 0] <= args.xlim[1]) & (pts[:, 1] >= args.ylim[0]) & (pts[:, 1] <= args.ylim[1])
        pts = pts[mask]
        gt_boxes = np.asarray(info["annos"]["gt_boxes_lidar"])
        gt_names = np.asarray(info["annos"]["name"])
        keep = gt_names != "DontCare"
        # OpenPCDet KITTI infos keep names including DontCare, but gt_boxes_lidar
        # already excludes them. Handle both already-filtered and unfiltered forms.
        if len(gt_boxes) == len(gt_names):
            gt_boxes, gt_names = gt_boxes[keep], gt_names[keep]
        else:
            gt_names = gt_names[keep]
            assert len(gt_boxes) == len(gt_names)
        pred_names = np.asarray(pred["name"])
        pred_scores = np.asarray(pred["score"])
        pred_boxes = np.asarray(pred["boxes_lidar"])

        # top-k per class by score for readable prediction overlays
        keep_pred = []
        for cls in ["Car", "Pedestrian", "Cyclist"]:
            idx = np.where(pred_names == cls)[0]
            idx = idx[np.argsort(pred_scores[idx])[::-1][: args.topk]]
            keep_pred.extend(idx.tolist())
        keep_pred = np.asarray(sorted(keep_pred), dtype=int)
        pred_boxes, pred_names, pred_scores = pred_boxes[keep_pred], pred_names[keep_pred], pred_scores[keep_pred]

        fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.1), sharex=True, sharey=True)
        for ax in axes:
            ax.scatter(pts[:, 0], pts[:, 1], c=pts[:, 2], cmap="viridis", s=0.12, alpha=0.45, linewidths=0)
            ax.set_xlim(args.xlim)
            ax.set_ylim(args.ylim)
            ax.set_aspect("equal")
            ax.set_xlabel("x forward (m)")
            ax.grid(alpha=0.2)

        axes[0].set_ylabel("y left (m)")
        for box, name in zip(gt_boxes, gt_names):
            add_box(axes[0], box, CLASS_COLOR.get(str(name), "#4b5563"), linestyle="--", linewidth=1.8)
            add_box(axes[1], box, CLASS_COLOR.get(str(name), "#4b5563"), linestyle="--", linewidth=1.8, alpha=0.6)
        for box, name, score in zip(pred_boxes, pred_names, pred_scores):
            add_box(axes[1], box, CLASS_COLOR.get(str(name), "#111827"), linestyle="-", linewidth=1.5)
            cx, cy = float(box[0]), float(box[1])
            axes[1].text(cx, cy + 1.3, f"{score:.2f}", color=CLASS_COLOR.get(str(name), "#111827"),
                         fontsize=6.5, ha="center", va="bottom", alpha=0.9)

        gt_counts = Counter(gt_names.tolist())
        pred_counts = Counter(pred_names.tolist())
        axes[0].set_title("Ground truth (dashed): " + ", ".join(f"{k}×{v}" for k, v in gt_counts.items()))
        axes[1].set_title(
            "B predictions (solid, top-5/class by score): "
            + ", ".join(f"{c}×{pred_counts.get(c, 0)}" for c in ["Car", "Pedestrian", "Cyclist"])
        )
        handles = [Patch(facecolor=CLASS_COLOR[c], label=c) for c in ["Car", "Pedestrian", "Cyclist"]]
        handles += [Line2D([0], [0], color="#4b5563", linestyle="--", label="GT"), Line2D([0], [0], color="#111827", label="Prediction")]
        axes[0].legend(handles=handles, loc="upper right", fontsize=7, framealpha=0.9)
        fig.suptitle(
            f"KITTI val frame {fid} — B (e60 seed 666) BEV qualitative overlay; raw LiDAR points colored by height",
            fontsize=11.5,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        out = args.out_dir / f"w8_case_{fid}.png"
        fig.savefig(out, dpi=170, bbox_inches="tight")
        plt.close(fig)
        print("saved", out, "gt", dict(gt_counts), "pred_total", len(pred["name"]), "shown", pred_counts)


if __name__ == "__main__":
    main()
