"""Prepare Phase 4B asymmetric multi-channel manifests, link CAMELYON17, stage NuCLS crops, extract features."""

import argparse
import json
import re
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_riva_pathology as rp

COMMON = {"tumor", "fibroblast", "lymphocyte"}
UNCOMMON = {
    "plasma_cell", "macrophage", "vascular_endothelium",
    "neutrophil", "mitotic_figure", "apoptotic_body",
}
VALID = COMMON | UNCOMMON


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
        if base == "nucls":
            continue
        if base not in seen:
            src_man = source / "data" / base / "manifest.npz"
            if not src_man.exists():
                raise FileNotFoundError(f"missing source manifest {src_man}")
            _link(src_man, wd / "data" / base / "manifest.npz")
            seen.add(base)
        for enc in ds.get("encoders", []):
            src = source / "features" / f"{base}__{enc}.npy"
            if not src.exists():
                raise FileNotFoundError(f"missing source features {src}")
            _link(src, wd / "features" / f"{name}__{enc}.npy")
            if base != name:
                _link(src, wd / "features" / f"{base}__{enc}.npy")


def _parse_anchor(fname):
    m = re.search(
        r"_(TCGA.*)_left-(\d+)_top-(\d+)_bottom-(\d+)_right-(\d+)\.png$", fname)
    if not m:
        raise ValueError(f"cannot parse anchor image name {fname}")
    return m.group(1), *(int(g) for g in m.groups()[1:])


def _parse_fov(name):
    m = re.match(
        r"^(.*)_left-(\d+)_top-(\d+)_bottom-(\d+)_right-(\d+)$", name)
    if not m:
        raise ValueError(f"cannot parse fovname {name}")
    return m.group(1), *(int(g) for g in m.groups()[1:])


def _binary_majority(df, cols):
    arr = df[cols]
    out = []
    for row in arr.itertuples(index=False):
        votes = [v for v in row if isinstance(v, str) and v in VALID]
        if not votes:
            out.append(np.nan)
            continue
        pos = sum(v in UNCOMMON for v in votes)
        out.append(1 if pos * 2 > len(votes) else 0)
    return np.array(out, dtype=float)


def prepare_nucls(cfg):
    ds = cfg["datasets"]["nucls"]
    wd = rp.work_dir(cfg)
    raw = Path(cfg["paths"]["raw"]) / "nucls_multirater"
    csv_path = raw / "eval_ptruth.csv"
    anchor_dir = raw / "anchors"
    if not csv_path.exists():
        raise FileNotFoundError(f"missing NuCLS multi-rater table {csv_path}")
    anchors = sorted(p.name for p in anchor_dir.glob("ANCHFOV-*.png"))
    if not anchors:
        raise FileNotFoundError(f"missing NuCLS anchor images under {anchor_dir}")
    info = {}
    for fname in anchors:
        slide, l, t, b, r = _parse_anchor(fname)
        with Image.open(anchor_dir / fname) as im:
            w, h = im.size
        info[fname] = (slide, l, t, b, r, w, h)

    df = pd.read_csv(csv_path)
    truth_em = df["EM_inferred_label_Ps"]
    df = df[truth_em.isin(VALID)].reset_index(drop=True)

    cheap_cols = [c for c in df.columns if c.startswith("NP.")]
    expert_cols = [c for c in df.columns if c.startswith("JP.") and int(c.split(".")[1]) <= 3]
    heldout_cols = (
        [f"JP.{i}" for i in range(4, 7)]
        + [c for c in df.columns if c.startswith("SP.")]
    )
    df["cheap_obs"] = _binary_majority(df, cheap_cols)
    df["reference_obs"] = _binary_majority(df, expert_cols)
    truth_held = _binary_majority(df, heldout_cols)
    # require at least two held-out pathologist class votes; otherwise unavailable
    n_held = df[heldout_cols].isin(VALID).sum(axis=1).to_numpy()
    df["label"] = truth_held
    df = df[n_held >= 2].reset_index(drop=True)
    df["cheap_obs"] = df["cheap_obs"].fillna(0.0).astype(int)
    df["reference_obs"] = df["reference_obs"].fillna(0.0).astype(int)
    df["label"] = df["label"].astype(int)

    mp = {}
    for fv in df["fovname"].unique():
        sl, l, t, b, r = _parse_fov(fv)
        best = (-1.0, None)
        for fname, (isl, il, it, ib, ir, w, h) in info.items():
            if isl != sl:
                continue
            ix = max(0, min(r, ir) - max(l, il))
            iy = max(0, min(b, ib) - max(t, it))
            inter = ix * iy
            union = (r - l) * (b - t) + (ir - il) * (ib - it) - inter
            iou = inter / union if union > 0 else 0.0
            if iou > best[0]:
                best = (iou, fname)
        mp[fv] = best
    df["anchor_file"] = df["fovname"].map(lambda fv: mp[fv][1])
    df["anchor_iou"] = df["fovname"].map(lambda fv: mp[fv][0])
    xs = df["anchor_id"].astype(str).str.split("_", n=1).str[0].str.split(",", expand=True).astype(float)
    df["abs_cx"] = 0.5 * (xs[0] + xs[2])
    df["abs_cy"] = 0.5 * (xs[1] + xs[3])
    keep = []
    pxs = []
    pys = []
    for row in df.itertuples(index=False):
        if row.anchor_file is None or row.anchor_iou < 0.1:
            keep.append(False)
            pxs.append(np.nan)
            pys.append(np.nan)
            continue
        _, il, it, ib, ir, w, h = info[row.anchor_file]
        px = (row.abs_cx - il) * w / max(1, ir - il)
        py = (row.abs_cy - it) * h / max(1, ib - it)
        pxs.append(px)
        pys.append(py)
        keep.append(0 <= px < w and 0 <= py < h)
    df["px"] = pxs
    df["py"] = pys
    dropped_anchor = df.loc[~np.array(keep), "fovname"].value_counts().to_dict()
    df = df[np.array(keep)].reset_index(drop=True)

    slide_names = sorted(df["fovname"].map(lambda s: _parse_fov(s)[0]).unique().tolist())
    domain_of = {s: i for i, s in enumerate(slide_names)}
    fov_names = sorted(df["fovname"].unique().tolist())
    group_of = {s: i for i, s in enumerate(fov_names)}
    df["slide"] = df["fovname"].map(lambda s: _parse_fov(s)[0])
    df["domain"] = df["slide"].map(domain_of).astype(int)
    df["group"] = df["fovname"].map(group_of).astype(int)

    inner = [int(x) for x in ds["inner_domains"]]
    outer = [int(x) for x in ds["outer_domains"]]
    dev_slides = [int(x) for x in ds.get("dev_domains", [])]
    if set(inner) & set(outer):
        raise ValueError("inner and outer domains must be disjoint")
    if not set(dev_slides).issubset(inner):
        raise ValueError("dev_domains must lie within inner_domains")

    out_parts = []
    for d in inner:
        sub = df[df["domain"] == d]
        role = 1 if d in dev_slides else 0
        out_parts.append(sub.assign(role=role))
    for d in outer:
        out_parts.append(df[df["domain"] == d].assign(role=2))
    out = pd.concat(out_parts, ignore_index=True)

    manifest = {
        "item_id": np.array(
            [f"nucls:{i}" for i in range(len(out))], dtype=object),
        "role": out["role"].to_numpy(dtype=np.int8),
        "domain": out["domain"].to_numpy(dtype=np.int8),
        "group": out["group"].to_numpy(dtype=np.int16),
        "label": out["label"].to_numpy(dtype=np.int8),
        "cheap_obs": out["cheap_obs"].to_numpy(dtype=np.int8),
        "reference_obs": out["reference_obs"].to_numpy(dtype=np.int8),
        "domain_name": out["slide"].to_numpy(dtype=object),
        "group_name": out["fovname"].to_numpy(dtype=object),
    }
    r = manifest["role"]
    g = manifest["group"]
    if set(g[r == 0]) & set(g[r == 1]):
        raise ValueError("NuCLS groups leak across pool and dev roles")
    if (set(g[r == 0]) | set(g[r == 1])) & set(g[r == 2]):
        raise ValueError("NuCLS groups leak across outer role")
    if set(manifest["domain"][r == 0]) & set(manifest["domain"][r == 2]):
        raise ValueError("NuCLS slides leak across outer role")

    ddir = wd / "data" / "nucls"
    ddir.mkdir(parents=True, exist_ok=True)
    np.savez(ddir / "manifest.npz", **manifest)

    size = int(ds.get("image_size", 96))
    crop = np.zeros((len(out), size, size, 3), dtype=np.uint8)
    t0 = perf_counter()
    cache = {}
    for i, row in enumerate(out.itertuples(index=False)):
        fname = mp[row.fovname][1]
        if fname not in cache:
            with Image.open(anchor_dir / fname) as im:
                cache[fname] = np.asarray(im.convert("RGB"), dtype=np.uint8)
        img = cache[fname]
        h, w = img.shape[:2]
        cx, cy = int(round(row.px)), int(round(row.py))
        half = size // 2
        x0, y0 = cx - half, cy - half
        xs0, ys0 = max(0, x0), max(0, y0)
        xs1, ys1 = min(w, x0 + size), min(h, y0 + size)
        if xs1 > xs0 and ys1 > ys0:
            crop[i, ys0 - y0:ys1 - y0, xs0 - x0:xs1 - x0] = img[ys0:ys1, xs0:xs1]
        if i % 200 == 0 and len(cache) > 8:
            cache.clear()
    np.save(ddir / "images.npy", crop)

    meta = {
        "dataset": "nucls",
        "source_csv": str(csv_path),
        "anchor_dir": str(anchor_dir),
        "n_anchor_images": len(anchors),
        "n_rows_source": int(len(pd.read_csv(csv_path))),
        "n_items": int(len(out)),
        "counts_by_role": {str(k): int(v) for k, v in zip(*np.unique(r, return_counts=True))},
        "counts_by_domain": {str(k): int(v) for k, v in zip(*np.unique(manifest["domain"], return_counts=True))},
        "counts_by_label": {str(k): int(v) for k, v in zip(*np.unique(manifest["label"], return_counts=True))},
        "label_by_role": {
            str(role): {
                "n": int((r == role).sum()),
                "positives": int(manifest["label"][r == role].sum()),
            } for role in (0, 1, 2)
        },
        "domain_names": slide_names,
        "inner_domains": inner,
        "outer_domains": outer,
        "dev_domains": dev_slides,
        "channel_definition": {
            "cheap": "majority binary vote of non-pathologist annotators (NP.1..NP.29); missing -> 0",
            "expert": "majority binary vote of pathologists JP.1..JP.3",
            "truth": "majority binary vote of held-out pathologists JP.4..JP.6 and SP.1..SP.3 (>=2 votes); strictly disjoint from queried JP.1..JP.3",
        },
        "anchor_match": {
            "method": "max IoU between fovname box and same-slide anchor image box",
            "min_iou_kept": float(out["anchor_iou"].min()) if len(out) else None,
            "dropped_by_fov": {str(k): int(v) for k, v in list(dropped_anchor.items())[:60]},
        },
        "crop_size": size,
        "prep_seconds": perf_counter() - t0,
    }
    with open(ddir / "provenance.json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[prepare] nucls: {len(out)} items, roles {meta['counts_by_role']}, "
          f"label_by_role {meta['label_by_role']}, crop {crop.shape} in {meta['prep_seconds']:.1f}s",
          flush=True)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/riva_pathology_phase4b.json")
    ap.add_argument("--skip-extract", action="store_true")
    args = ap.parse_args()
    cfg = rp.load_config(args.config)
    link_existing(cfg)
    if "nucls" in cfg["datasets"]:
        man = rp.work_dir(cfg) / "data" / "nucls" / "manifest.npz"
        if not man.exists():
            prepare_nucls(cfg)
        if not args.skip_extract:
            encs = cfg["datasets"]["nucls"].get("encoders", ["phikon"])
            rp.do_extract(cfg, ["nucls"], encoders=encs)
        base = rp.work_dir(cfg) / "features" / "nucls__phikon.npy"
        for name, ds in cfg["datasets"].items():
            if ds.get("base_dataset") == "nucls":
                dst = rp.work_dir(cfg) / "features" / f"{name}__phikon.npy"
                if base.exists():
                    _link(base, dst)
    if not args.skip_extract:
        for name, ds in cfg["datasets"].items():
            if ds.get("base_dataset", name) != "nucls":
                src_base = Path(cfg["paths"].get("source_work", "runs/riva_pathology"))
                for enc in ds.get("encoders", []):
                    dst = rp.work_dir(cfg) / "features" / f"{name}__{enc}.npy"
                    if not dst.exists():
                        raise FileNotFoundError(f"missing linked features {dst}")


if __name__ == "__main__":
    main()
