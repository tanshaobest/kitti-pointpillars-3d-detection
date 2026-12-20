#!/usr/bin/env python3
"""Build OpenPCDet KITTI info files for the mini-train split and official val."""

import argparse
import pickle
import sys
import time
from pathlib import Path

import yaml
from easydict import EasyDict

CLASS_NAMES = ["Car", "Pedestrian", "Cyclist"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--openpcdet-root", default="/home/featurize/work/OpenPCDet")
    parser.add_argument("--kitti-root", default="/home/featurize/data/kitti")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--gt-only", action="store_true", help="reuse existing info pickles and only build gt_database")
    args = parser.parse_args()

    openpcdet_root = Path(args.openpcdet_root).resolve()
    kitti_root = Path(args.kitti_root).resolve()
    sys.path.insert(0, str(openpcdet_root))

    import pcdet.datasets.kitti.kitti_dataset as kitti_module

    # Upstream's create_kitti_infos() imports Path only inside its CLI block;
    # create_groundtruth_database() expects that name at module scope.
    kitti_module.Path = Path
    KittiDataset = kitti_module.KittiDataset

    cfg_path = openpcdet_root / "tools/cfgs/dataset_configs/kitti_dataset.yaml"
    dataset_cfg = EasyDict(yaml.safe_load(cfg_path.read_text()))
    dataset_cfg.DATA_PATH = str(kitti_root)
    dataset = KittiDataset(
        dataset_cfg=dataset_cfg,
        class_names=CLASS_NAMES,
        training=False,
        root_path=kitti_root,
    )

    started = time.time()
    train_path = kitti_root / "kitti_infos_train.pkl"
    val_path = kitti_root / "kitti_infos_val.pkl"
    if args.gt_only:
        if not train_path.exists() or not val_path.exists():
            raise FileNotFoundError("--gt-only requires existing kitti_infos_train.pkl and kitti_infos_val.pkl")
        print("Reusing existing info pickles.", flush=True)
    else:
        dataset.set_split("mini_train")
        print("Generating mini-train infos (930 frames)...", flush=True)
        train_infos = dataset.get_infos(num_workers=args.workers, has_label=True, count_inside_pts=True)
        if len(train_infos) != 930:
            raise RuntimeError(f"expected 930 mini-train infos, got {len(train_infos)}")
        with train_path.open("wb") as f:
            pickle.dump(train_infos, f)
        print(f"Saved {len(train_infos)} train infos to {train_path} ({time.time() - started:.1f}s)", flush=True)

        # Keep kitti_infos_val.pkl as the full official val set for evaluation.
        dataset.set_split("val")
        print("Generating official-val infos (3769 frames)...", flush=True)
        val_infos = dataset.get_infos(num_workers=args.workers, has_label=True, count_inside_pts=True)
        if len(val_infos) != 3769:
            raise RuntimeError(f"expected 3769 val infos, got {len(val_infos)}")
        with val_path.open("wb") as f:
            pickle.dump(val_infos, f)
        print(f"Saved {len(val_infos)} val infos to {val_path} ({time.time() - started:.1f}s)", flush=True)

    print("Building gt_database for the mini-train split...", flush=True)
    dataset.set_split("mini_train")
    dataset.create_groundtruth_database(str(train_path), split="train")
    print(f"Done in {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
