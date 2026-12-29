"""Prepare expanded RIVA benchmark datasets from existing raw data.

Reuses the dataset preparers in scripts/run_riva_pathology.py without changing
them or any RIVA decision code. Each expanded dataset in the config reuses a
base preparer by passing a config view whose base entry carries the expanded
subset and domain settings.
"""

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_riva_pathology as riva


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "riva_pathology.json")
    parser.add_argument("--datasets", nargs="*", default=None)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    cfg = riva.load_config(args.config)
    expanded = cfg.get("expanded_from", {})
    names = args.datasets if args.datasets else list(expanded.keys())
    wd = riva.work_dir(cfg)
    for name in names:
        if name not in expanded:
            raise ValueError(f"{name} is not an expanded dataset in {args.config}")
        base_name = expanded[name]
        sub_cfg = copy.deepcopy(cfg)
        sub_cfg["datasets"][base_name] = copy.deepcopy(cfg["datasets"][name])
        out = wd / "data" / name
        man_path = out / "manifest.npz"
        img_path = out / "images.npy"
        if not args.force and man_path.exists() and img_path.exists():
            print(f"[skip] {name} already prepared at {out}", flush=True)
            continue
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        man, images = riva.PREPARERS[base_name](sub_cfg)
        np.save(img_path, images)
        np.savez(man_path, **man)
        counts = {int(r): int(np.sum(man["role"] == r)) for r in np.unique(man["role"])}
        print(f"[done] {name} from {base_name}: n={len(man['label'])} roles={counts} "
              f"images={images.shape} {time.time() - t0:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
