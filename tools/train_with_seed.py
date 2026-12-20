#!/usr/bin/env python3
"""Run OpenPCDet train.py with a caller-selected seed (OPENPCDET_SEED).

Use with --fix_random_seed. OpenPCDet 233f849 hard-codes 666 in both
common_utils.set_random_seed(...) and build_dataloader(seed=...). This wrapper
keeps the same code path, replaces only the base seed, and is kept in the repo
so repeated-seed runs stay reproducible.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import train
from pcdet.utils import common_utils


target_seed = int(os.environ["OPENPCDET_SEED"])
_original_set_random_seed = common_utils.set_random_seed


def _set_random_seed(seed):
    # OpenPCDet 233f849: set_random_seed(seed) takes a single argument.
    return _original_set_random_seed(target_seed)


common_utils.set_random_seed = _set_random_seed
_original_build_dataloader = train.build_dataloader


def _build_dataloader(*args, **kwargs):
    kwargs["seed"] = target_seed
    return _original_build_dataloader(*args, **kwargs)


train.build_dataloader = _build_dataloader


if __name__ == "__main__":
    print(f"[W7] using seed override: {target_seed}", flush=True)
    train.main()
