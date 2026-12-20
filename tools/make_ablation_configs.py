#!/usr/bin/env python3
"""Generate one-factor-at-a-time augmentation ablation configs from the A30 config."""

import json
from copy import deepcopy
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "configs/pointpillar_mini.yaml"
OUT = ROOT / "configs/ablations"

ABLATIONS = {
    "abl_no_gt_sampling": ("gt_sampling",),
    "abl_no_flip": ("random_world_flip",),
    "abl_no_rotation": ("random_world_rotation",),
    "abl_no_scaling": ("random_world_scaling",),
    "abl_no_geometric": (
        "random_world_flip",
        "random_world_rotation",
        "random_world_scaling",
    ),
}


def main() -> None:
    base = yaml.safe_load(BASE.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, removed in ABLATIONS.items():
        cfg = deepcopy(base)
        cfg["DATA_CONFIG"]["DATA_AUGMENTOR"]["AUG_CONFIG_LIST"] = [
            aug
            for aug in cfg["DATA_CONFIG"]["DATA_AUGMENTOR"]["AUG_CONFIG_LIST"]
            if aug["NAME"] not in removed
        ]
        actual = [aug["NAME"] for aug in cfg["DATA_CONFIG"]["DATA_AUGMENTOR"]["AUG_CONFIG_LIST"]]
        (OUT / f"{name}.yaml").write_text(
            "# Generated from configs/pointpillar_mini.yaml; one-factor-at-a-time augmentation ablation.\n"
            f"# Removed: {', '.join(removed)}\n"
            + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
        )
        manifest[name] = {
            "removed_augmentations": list(removed),
            "remaining_augmentations": actual,
        }
        print(name, "->", actual)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
