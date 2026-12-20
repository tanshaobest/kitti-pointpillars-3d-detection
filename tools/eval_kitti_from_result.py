#!/usr/bin/env python3
"""Evaluate a saved OpenPCDet KITTI result.pkl with a CPU rotated-IoU fallback.

The KITTI Python evaluator imports numba.cuda kernels for rotated IoU. On the
Featurize RTX 4090 image those kernels segfault, so we replace only the rotated
IoU entry point with OpenPCDet's already-compiled C++ CPU BEV-IoU operator.
The prediction result.pkl is untouched and inference is not rerun.
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch


def boxes5_to_bev7(boxes: np.ndarray) -> np.ndarray:
    """Map KITTI-eval (x, z, l, w, rotation_y) to OpenPCDet BEV (x,y,z,dx,dy,dz,heading)."""
    b = np.asarray(boxes, dtype=np.float32)
    out = np.zeros((b.shape[0], 7), dtype=np.float32)
    out[:, 0] = b[:, 0]
    out[:, 1] = b[:, 1]
    out[:, 3] = b[:, 2]
    out[:, 4] = b[:, 3]
    out[:, 5] = 1.0
    out[:, 6] = -b[:, 4]  # KITTI eval's corner formula rotates by -rotation_y
    return out


def rotate_iou_cpu_factory(iou3d_nms_utils):
    def rotate_iou_cpu(boxes, query_boxes, criterion=-1, device_id=0):
        boxes = np.asarray(boxes)
        query_boxes = np.asarray(query_boxes)
        dtype = boxes.dtype
        boxes_f = boxes.astype(np.float32)
        query_f = query_boxes.astype(np.float32)
        n, k = boxes_f.shape[0], query_f.shape[0]
        if n == 0 or k == 0:
            return np.zeros((n, k), dtype=dtype)

        iou = iou3d_nms_utils.boxes_bev_iou_cpu(
            torch.from_numpy(boxes5_to_bev7(boxes_f)),
            torch.from_numpy(boxes5_to_bev7(query_f)),
        ).cpu().numpy().astype(np.float32)
        iou = np.clip(iou, 0.0, 1.0)
        area1 = (boxes_f[:, 2] * boxes_f[:, 3])[:, None]
        area2 = (query_f[:, 2] * query_f[:, 3])[None, :]
        # BEV IoU -> intersection area; then reproduce the requested criterion.
        inter = iou * (area1 + area2) / (1.0 + iou)
        if criterion == -1:
            result = iou
        elif criterion == 0:
            result = inter / np.maximum(area1, 1e-12)
        elif criterion == 1:
            result = inter / np.maximum(area2, 1e-12)
        else:
            result = inter
        return result.astype(dtype)

    return rotate_iou_cpu


def _eval_corners(box: np.ndarray) -> np.ndarray:
    """Corners following OpenPCDet rotate_iou.rbbox_to_corners exactly."""
    x, y, dx, dy, angle = box
    c, s = np.cos(angle), np.sin(angle)
    xs = np.array([-dx / 2, -dx / 2, dx / 2, dx / 2])
    ys = np.array([-dy / 2, dy / 2, dy / 2, -dy / 2])
    px = c * xs + s * ys + x
    py = -s * xs + c * ys + y
    return np.stack([px, py], axis=1).astype(np.float32)


def self_test(iou3d_nms_utils) -> None:
    import cv2

    rng = np.random.default_rng(0)
    fn = rotate_iou_cpu_factory(iou3d_nms_utils)
    boxes = rng.uniform(-3, 3, (30, 5)).astype(np.float32)
    boxes[:, 2:4] = rng.uniform(0.5, 4.0, (30, 2)).astype(np.float32)
    boxes[:, 4] = rng.uniform(-1.5, 1.5, 30).astype(np.float32)
    queries = rng.uniform(-3, 3, (25, 5)).astype(np.float32)
    queries[:, 2:4] = rng.uniform(0.5, 4.0, (25, 2)).astype(np.float32)
    queries[:, 4] = rng.uniform(-1.5, 1.5, 25).astype(np.float32)
    inter = fn(boxes, queries, criterion=2)
    ref = np.zeros_like(inter)
    for i in range(len(boxes)):
        for j in range(len(queries)):
            ca, _ = cv2.intersectConvexConvex(_eval_corners(boxes[i]), _eval_corners(queries[j]))
            ref[i, j] = ca
    err = float(np.max(np.abs(inter - ref)))
    print(f"self-test random boxes: max abs area error = {err:.8f}")
    # Float32 intersection/IoU round-trips through the compiled BEV op differ
    # from OpenCV's double-precision polygon clipping by a few thousandths.
    if err > 0.02:
        raise AssertionError("CPU rotated-IoU fallback does not match KITTI geometry")
    print("self-test passed")


def load_cpu_kitti_eval(openpcdet_root: Path):
    """Execute upstream eval.py without importing its numba.cuda rotate_iou module."""
    eval_path = (
        openpcdet_root
        / "pcdet/datasets/kitti/kitti_object_eval_python/eval.py"
    )
    source = eval_path.read_text()
    old_import = "from .rotate_iou import rotate_iou_gpu_eval"
    if old_import not in source:
        raise RuntimeError(f"unexpected upstream eval.py: missing {old_import!r}")
    source = source.replace(old_import, "rotate_iou_gpu_eval = None")
    namespace = {"__name__": "openpcdet_kitti_eval_cpu", "__file__": str(eval_path)}
    exec(compile(source, str(eval_path), "exec"), namespace)
    return namespace


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--openpcdet-root", default="/home/featurize/work/OpenPCDet")
    parser.add_argument("--val-info", default="/home/featurize/data/kitti/kitti_infos_val.pkl")
    parser.add_argument(
        "--result",
        default="/home/featurize/work/OpenPCDet/output/kitti_models/pointpillar/A_ref/eval/epoch_7728/val/A_ref/result.pkl",
    )
    parser.add_argument("--out-dir", default="/home/featurize/work/kitti-pointpillars-3d-detection/reports")
    parser.add_argument("--tag", default="A_ref", help="prefix for saved metric files")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, str(Path(args.openpcdet_root).resolve()))
    from pcdet.ops.iou3d_nms import iou3d_nms_utils

    if args.self_test:
        self_test(iou3d_nms_utils)
        return

    kitti_eval = load_cpu_kitti_eval(Path(args.openpcdet_root).resolve())
    kitti_eval["rotate_iou_gpu_eval"] = rotate_iou_cpu_factory(iou3d_nms_utils)
    with open(args.result, "rb") as f:
        det_annos = pickle.load(f)
    with open(args.val_info, "rb") as f:
        val_infos = pickle.load(f)
    gt_annos = [info["annos"] for info in val_infos]
    gt_ids = [info["point_cloud"]["lidar_idx"] for info in val_infos]
    res_ids = [anno["frame_id"] for anno in det_annos]
    if gt_ids != res_ids:
        raise ValueError("result.pkl frame order does not match kitti_infos_val.pkl")
    print(f"Loaded {len(det_annos)} predictions and {len(gt_annos)} ground-truth records", flush=True)
    result_str, result_dict = kitti_eval["get_official_eval_result"](
        gt_annos, det_annos, ["Car", "Pedestrian", "Cyclist"]
    )
    print(result_str, flush=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{args.tag}_metrics.txt").write_text(result_str)
    (out_dir / f"{args.tag}_metrics.json").write_text(json.dumps(result_dict, indent=2) + "\n")
    print("saved metrics to", out_dir, flush=True)


if __name__ == "__main__":
    main()
