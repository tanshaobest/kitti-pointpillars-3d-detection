#!/usr/bin/env python3
"""Generate W6 learning-rate / training-budget configs from the A30 baseline."""

import json
from copy import deepcopy
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "configs/pointpillar_mini.yaml"
OUT = ROOT / "configs/tuning"

# name -> (learning_rate or None to keep baseline 0.003, epochs)
TUNING = {
    "tune_lr001_e30": (0.001, 30),
    "tune_lr003_e60": (None, 60),
}


def main() -> None:
    base = yaml.safe_load(BASE.read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for name, (lr, epochs) in TUNING.items():
        cfg = deepcopy(base)
        if lr is not None:
            cfg["OPTIMIZATION"]["LR"] = lr
        (OUT / f"{name}.yaml").write_text(
            "# Generated from configs/pointpillar_mini.yaml for W6 controlled tuning.\n"
            f"# Learning rate: {lr if lr is not None else 'baseline 0.003'}; epochs: {epochs}\n"
            + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)
        )
        manifest[name] = {
            "learning_rate": cfg["OPTIMIZATION"]["LR"],
            "epochs": epochs,
            "changed_from_A30": "learning_rate" if lr is not None else "epochs",
        }
        print(name, manifest[name])
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
