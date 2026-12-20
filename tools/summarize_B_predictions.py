#!/usr/bin/env python3
"""Sanity-check and summarize saved B (e60, seed 666) KITTI-val predictions."""

import argparse
import collections
import json
import pickle

import numpy as np


DEFAULT_RESULT = (
    "/home/featurize/work/OpenPCDet/output/kitti_models/tuning/tune_lr003_e60/"
    "W6/eval/eval_with_train/epoch_60/val/result.pkl"
)
DEFAULT_INFOS = "/home/featurize/data/kitti/kitti_infos_val.pkl"
CLASSES = ["Car", "Pedestrian", "Cyclist"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", default=DEFAULT_RESULT)
    parser.add_argument("--infos", default=DEFAULT_INFOS)
    parser.add_argument("--score-thr", type=float, default=0.3)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    with open(args.result, "rb") as f:
        results = pickle.load(f)
    with open(args.infos, "rb") as f:
        infos = pickle.load(f)
    assert len(results) == len(infos) == 3769
    ids_ok = [d["frame_id"] for d in results] == [x["image"]["image_idx"] for x in infos]
    assert ids_ok, "result frame order does not match val infos"

    all_counts = collections.Counter()
    conf_counts = collections.Counter()
    gt_counts = collections.Counter()
    score_sum = collections.defaultdict(float)
    score_min = {c: float("inf") for c in CLASSES}
    score_max = {c: float("-inf") for c in CLASSES}
    invalid_frames = 0
    empty_conf_frames = 0
    for d, info in zip(results, infos):
        names = np.asarray(d["name"])
        scores = np.asarray(d["score"], dtype=float)
        boxes = np.asarray(d["boxes_lidar"], dtype=float)
        if not (np.isfinite(scores).all() and np.isfinite(boxes).all()):
            invalid_frames += 1
        all_counts.update(names.tolist())
        kept = names[scores >= args.score_thr]
        conf_counts.update(kept.tolist())
        if len(kept) == 0:
            empty_conf_frames += 1
        for cls in CLASSES:
            mask = names == cls
            values = scores[mask]
            score_sum[cls] += float(values.sum())
            if len(values):
                score_min[cls] = min(score_min[cls], float(values.min()))
                score_max[cls] = max(score_max[cls], float(values.max()))
        gt_counts.update(x for x in info["annos"]["name"] if x != "DontCare")

    by_class = {}
    for cls in CLASSES:
        n = all_counts.get(cls, 0)
        by_class[cls] = {
            "all_predictions": n,
            f"predictions_score_ge_{args.score_thr}": conf_counts.get(cls, 0),
            "gt_all_difficulty": gt_counts.get(cls, 0),
            "mean_score": round(score_sum[cls] / n, 4) if n else None,
            "score_min": round(score_min[cls], 4) if n else None,
            "score_max": round(score_max[cls], 4) if n else None,
        }
    summary = {
        "result_file": args.result,
        "val_frames": len(results),
        "frame_ids_and_order_match_infos": ids_ok,
        "frames_with_nonfinite": invalid_frames,
        "total_predictions": sum(all_counts.values()),
        "avg_predictions_per_frame": round(sum(all_counts.values()) / len(results), 3),
        f"total_predictions_score_ge_{args.score_thr}": sum(conf_counts.values()),
        f"frames_with_no_prediction_score_ge_{args.score_thr}": empty_conf_frames,
        "by_class": by_class,
        "notes": [
            "Counts are not AP and do not count true positives directly.",
            "all_predictions after NMS from the saved result.pkl.",
        ],
    }
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
