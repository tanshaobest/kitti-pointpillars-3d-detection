#!/usr/bin/env python3
"""Create a deterministic KITTI mini-train split from OpenPCDet's official train list."""

import argparse
import json
import random
from pathlib import Path


def read_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kitti-root", default="/home/featurize/data/kitti")
    parser.add_argument("--num-train", type=int, default=930)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    kitti_root = Path(args.kitti_root).resolve()
    sets_dir = kitti_root / "ImageSets"
    official_train = read_ids(sets_dir / "train.txt")
    official_val = read_ids(sets_dir / "val.txt")

    if len(set(official_train)) != len(official_train):
        raise ValueError("duplicate IDs in official train.txt")
    if len(set(official_val)) != len(official_val):
        raise ValueError("duplicate IDs in official val.txt")
    if set(official_train) & set(official_val):
        raise ValueError("official train/val overlap")
    if not 0 < args.num_train <= len(official_train):
        raise ValueError("invalid --num-train")

    rng = random.Random(args.seed)
    mini_train = sorted(rng.sample(official_train, args.num_train))

    missing = []
    for sid in mini_train:
        for subdir, suffix in (
            ("velodyne", ".bin"),
            ("label_2", ".txt"),
            ("calib", ".txt"),
            ("image_2", ".png"),
        ):
            path = kitti_root / "training" / subdir / f"{sid}{suffix}"
            if not path.exists():
                missing.append(str(path))
    if missing:
        raise FileNotFoundError(f"{len(missing)} files missing; first: {missing[:3]}")

    (sets_dir / "mini_train.txt").write_text("\n".join(mini_train) + "\n")
    meta = {
        "dataset": "KITTI object detection (3D)",
        "official_train_count": len(official_train),
        "official_val_count": len(official_val),
        "mini_train_count": len(mini_train),
        "seed": args.seed,
        "sampling": "random.Random(seed).sample(sorted official train IDs); sorted output",
        "val_policy": "use official val.txt unchanged",
        "mini_train_file": "ImageSets/mini_train.txt",
        "note": "official test labels are not available; test set is not used for validation",
    }
    (kitti_root / "mini_split_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    print("first 10:", mini_train[:10])
    print("last 10:", mini_train[-10:])


if __name__ == "__main__":
    main()
