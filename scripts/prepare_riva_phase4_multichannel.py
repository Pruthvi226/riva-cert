"""Prepare Phase 4 multi-channel manifests, link existing datasets, and extract MIDOG features."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_riva_pathology as rp


def _link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return
    dst.symlink_to(src.resolve())


def link_existing(cfg):
    wd = rp.work_dir(cfg)
    source = Path(cfg["paths"].get("source_work", "runs/riva_pathology"))
    seen = set()
    for name, ds in cfg["datasets"].items():
        base = ds.get("base_dataset", name)
        if base not in seen and (source / "data" / base / "manifest.npz").exists():
            _link(source / "data" / base / "manifest.npz", wd / "data" / base / "manifest.npz")
            seen.add(base)
        for enc in ds.get("encoders", []):
            src = source / "features" / f"{base}__{enc}.npy"
            if src.exists():
                _link(src, wd / "features" / f"{name}__{enc}.npy")
                if base != name:
                    _link(src, wd / "features" / f"{base}__{enc}.npy")
            elif base != "midog25":
                raise FileNotFoundError(f"missing source features {src}")


def prepare_midog25(cfg):
    from PIL import Image

    ds = cfg["datasets"]["midog25"]
    wd = rp.work_dir(cfg)
    raw = Path(cfg["paths"]["raw"]) / "midog25_feasibility"
    csv_path = raw / "MIDOG25_Atypical_Classification_Train_Set.csv"
    img_root = raw / "MIDOG25_Atypical_Classification_Train_Set" / "MIDOG25_Binary_Classification_Train_Set"
    if not csv_path.exists():
        raise FileNotFoundError(f"missing MIDOG 2025 Track 2 table {csv_path}")
    df = pd.read_csv(csv_path)
    label_map = {"NMF": 0, "AMF": 1}
    df["label"] = df["majority"].map(label_map)
    experts = ["expert1", "expert2", "expert3"]
    for e in experts:
        df[e] = df[e].map(label_map)
    df["image_path"] = df["image_id"].map(lambda s: img_root / str(s))
    df = df[df["image_path"].map(lambda p: p.exists())].reset_index(drop=True)
    df = df[df[experts].notna().sum(axis=1) >= 2].reset_index(drop=True)
    tumor_names = sorted(df["Tumor"].unique().tolist())
    domain_of = {n: i for i, n in enumerate(tumor_names)}
    group_names = sorted(df["filename"].unique().tolist())
    group_of = {n: i for i, n in enumerate(group_names)}
    df["domain"] = df["Tumor"].map(domain_of).astype(int)
    df["group"] = df["filename"].map(group_of).astype(int)

    inner = list(ds["inner_domains"])
    outer = list(ds["outer_domains"])
    if set(inner) & set(outer):
        raise ValueError("inner and outer domains must be disjoint")
    seed = int(cfg["seed"])
    pool_cap = int(ds["subset"]["pool_per_domain"])
    dev_cap = int(ds["subset"]["dev_per_domain"])
    outer_cap = int(ds["subset"]["outer_per_domain"])
    dev_group_frac = float(ds["subset"].get("dev_group_fraction", 0.25))

    parts = []
    group_role = {}
    dev_acc = {}
    for d in inner:
        sub = df[df["domain"] == d]
        groups = np.array(sorted(sub["group"].unique().tolist()))
        rng = np.random.default_rng([seed, 410, int(d)])
        perm = rng.permutation(groups)
        n_dev_groups = max(1, int(round(dev_group_frac * len(perm))))
        n_dev_groups = min(n_dev_groups, len(perm) - 1)
        dev_groups = set(int(x) for x in perm[:n_dev_groups])
        pool_groups = [int(x) for x in perm[n_dev_groups:]]
        for g in sub["group"].unique():
            group_role[int(g)] = 1 if int(g) in dev_groups else 0
        pool_rows = sub[sub["group"].isin(pool_groups)]
        rng_p = np.random.default_rng([seed, 411, int(d)])
        if len(pool_rows) > pool_cap:
            pool_rows = pool_rows.iloc[np.sort(rng_p.choice(len(pool_rows), pool_cap, replace=False))]
        dev_rows = sub[sub["group"].isin(dev_groups)]
        rng_d = np.random.default_rng([seed, 412, int(d)])
        if len(dev_rows) > dev_cap:
            dev_rows = dev_rows.iloc[np.sort(rng_d.choice(len(dev_rows), dev_cap, replace=False))]
        pool_rows = pool_rows.assign(role=0)
        dev_rows = dev_rows.assign(role=1)
        parts.extend([pool_rows, dev_rows])
        v = dev_rows[experts].to_numpy(dtype=float)
        valid = ~np.isnan(v)
        rate = np.where(valid.any(axis=1), np.sum(v == 1, axis=1) / np.maximum(valid.sum(axis=1), 1), 0.5)
        y = dev_rows["label"].to_numpy(dtype=int)
        tpr = float(rate[y == 1].mean()) if (y == 1).any() else float("nan")
        tnr = float((1.0 - rate[y == 0]).mean()) if (y == 0).any() else float("nan")
        dev_acc[int(d)] = {"n_dev": int(len(dev_rows)), "cheap_tpr": tpr, "cheap_tnr": tnr}
    for d in outer:
        sub = df[df["domain"] == d]
        rng_o = np.random.default_rng([seed, 413, int(d)])
        rows = sub
        if len(rows) > outer_cap:
            rows = rows.iloc[np.sort(rng_o.choice(len(rows), outer_cap, replace=False))]
        rows = rows.assign(role=2)
        parts.append(rows)
        for g in rows["group"].unique():
            group_role[int(g)] = 2

    out = pd.concat(parts, ignore_index=True)
    n = len(out)
    votes = out[experts].fillna(-1).to_numpy(dtype=np.int8)
    n_raters = (votes >= 0).sum(axis=1).astype(np.int8)
    vote_count = (votes == 1).sum(axis=1).astype(np.int8)
    manifest = {
        "item_id": np.array([f"midog25:{s}" for s in out["image_id"].tolist()], dtype=object),
        "role": out["role"].to_numpy(dtype=np.int8),
        "domain": out["domain"].to_numpy(dtype=np.int8),
        "group": out["group"].to_numpy(dtype=np.int16),
        "label": out["label"].to_numpy(dtype=np.int8),
        "vote_count": vote_count,
        "n_raters": n_raters,
        "votes": votes,
        "domain_name": out["Tumor"].to_numpy(dtype=object),
        "group_name": out["filename"].to_numpy(dtype=object),
    }
    r = manifest["role"]
    g = manifest["group"]
    if set(g[r == 0]) & set(g[r == 1]):
        raise ValueError("MIDOG specimen groups leak across pool and dev roles")
    if set(g[r == 0]) & set(g[r == 2]) or set(g[r == 1]) & set(g[r == 2]):
        raise ValueError("MIDOG specimen groups leak across outer role")
    if set(g[r == 0]) & set(g[r == 1]) == set() and (r == 0).sum() > 0:
        pass
    ddir = wd / "data" / "midog25"
    ddir.mkdir(parents=True, exist_ok=True)
    np.savez(ddir / "manifest.npz", **manifest)

    img_size = int(ds.get("image_size", 224))
    images = np.zeros((n, img_size, img_size, 3), dtype=np.uint8)
    t0 = perf_counter()
    for i, p in enumerate(out["image_path"].tolist()):
        with Image.open(p) as im:
            images[i] = np.asarray(
                im.convert("RGB").resize((img_size, img_size), Image.BILINEAR), dtype=np.uint8)
    np.save(ddir / "images.npy", images)
    meta = {
        "dataset": "midog25",
        "source_csv": str(csv_path),
        "images_root": str(img_root),
        "n_rows_csv": int(len(pd.read_csv(csv_path))),
        "n_items": int(n),
        "counts_by_role": {str(k): int(v) for k, v in zip(*np.unique(r, return_counts=True))},
        "counts_by_label": {str(k): int(v) for k, v in zip(*np.unique(manifest["label"], return_counts=True))},
        "n_raters": {str(k): int(v) for k, v in zip(*np.unique(n_raters, return_counts=True))},
        "domain_names": tumor_names,
        "inner_domains": inner,
        "outer_domains": outer,
        "n_pool_groups": int(len(np.unique(g[r == 0]))),
        "n_dev_groups": int(len(np.unique(g[r == 1]))),
        "n_outer_groups": int(len(np.unique(g[r == 2]))),
        "dev_cheap_accuracy": dev_acc,
        "majority_table_disagreements_with_strict_vote_majority": int(
            ((votes == 1).sum(axis=1) > n_raters / 2.0).astype(int).__ne__(
                manifest["label"]).sum()),
        "prep_seconds": perf_counter() - t0,
    }
    with open(ddir / "provenance.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[prepare] midog25: {n} items, roles {meta['counts_by_role']}, "
          f"images {images.shape} in {meta['prep_seconds']:.1f}s", flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/riva_pathology_phase4_multichannel.json")
    ap.add_argument("--skip-extract", action="store_true")
    args = ap.parse_args()
    cfg = rp.load_config(args.config)
    link_existing(cfg)
    if "midog25" in cfg["datasets"]:
        ddir = rp.work_dir(cfg) / "data" / "midog25" / "manifest.npz"
        if not ddir.exists():
            prepare_midog25(cfg)
    if not args.skip_extract:
        encs = cfg["datasets"].get("midog25", {}).get("encoders", [])
        if encs:
            rp.do_extract(cfg, ["midog25"], encoders=encs)


if __name__ == "__main__":
    main()
