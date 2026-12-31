"""Config-driven RIVA active-learning benchmark on pathology and similar datasets.

Stages:
  prepare    build patient/domain manifests and decode images
  extract    extract frozen deep features (Phikon-distilled MobileNetV2 / DINOv2 ViT-S)
  experiment run paired RIVA vs baseline annotation-acquisition curves
  dl         train MLP heads on frozen features and fine-tune ResNet-18 end-to-end
  summarize  aggregate measured runs into tables and paired contrasts
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from scipy.optimize import minimize
from scipy.special import ndtr

from riva_cert.models.noisy_reference import fit_noisy, objective

ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path) as f:
        return json.load(f)


def work_dir(cfg):
    d = ROOT / cfg["paths"]["work"]
    d.mkdir(parents=True, exist_ok=True)
    return d


def raw_dir(cfg):
    return ROOT / cfg["paths"]["raw"]


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------

def _decode_image(data):
    from PIL import Image
    im = Image.open(io.BytesIO(data)).convert("RGB")
    return np.asarray(im, dtype=np.uint8)


def _parquet_meta(path):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    cols = [c for c in ["center", "patient", "slide", "label", "image_id", "node", "x_coord", "y_coord"] if c in pf.schema_arrow.names]
    t = pf.read(columns=cols)
    d = {c: t[c].to_numpy() for c in cols}
    return d, [pf.metadata.row_group(r).num_rows for r in range(pf.num_row_groups)]


def _parquet_rows_to_images(path, row_indices, decode=_decode_image, col="image"):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    nrg = pf.num_row_groups
    counts = [pf.metadata.row_group(r).num_rows for r in range(nrg)]
    starts = np.cumsum([0] + counts)
    row_indices = np.asarray(row_indices, dtype=np.int64)
    rg_of = np.searchsorted(starts, row_indices, side="right") - 1
    out = {}
    for rg in np.unique(rg_of):
        tbl = pf.read_row_group(int(rg), columns=[col])
        arr = tbl[col]
        local = row_indices[rg_of == rg] - starts[rg]
        for li, glob_idx in zip(local, row_indices[rg_of == rg]):
            cell = arr[int(li)].as_py()
            b = cell["bytes"] if isinstance(cell, dict) else cell
            out[int(glob_idx)] = decode(b)
    return out


def prepare_camelyon17(cfg):
    raw = raw_dir(cfg)
    data_dir = raw / "camelyon17"
    files = sorted(data_dir.glob("*.parquet"))
    assert files, "CAMELYON17 parquet files missing"
    seed = cfg["seed"]
    sub = cfg["datasets"]["camelyon17"]["subset"]
    inner = set(cfg["datasets"]["camelyon17"]["inner_domains"])
    outer = set(cfg["datasets"]["camelyon17"]["outer_domains"])

    by_file = {}
    groups = defaultdict(list)  # (split, center, patient) -> list of (file, row_idx)
    for f in files:
        split = f.name.split("-")[0]
        meta, _ = _parquet_meta(f)
        by_file[f] = meta
        for i in range(len(meta["center"])):
            c = int(meta["center"][i])
            if split == "train" and c not in inner:
                continue
            if split == "validation" and c not in outer:
                continue
            if split == "test" and c not in outer:
                continue
            p = int(meta["patient"][i])
            groups[(split, c, p)].append((f, i))

    selections = []  # dict role, domain, patient, file, row, label, item_id
    # train: split patients into pool vs dev_eval per inner domain
    train_centers = sorted({c for (s, c, p) in groups if s == "train"})
    patient_roles = {}
    for c in train_centers:
        pats = sorted({p for (s, cc, p) in groups if s == "train" and cc == c})
        rng = np.random.default_rng([seed, 101, c])
        perm = rng.permutation(pats)
        n_dev = max(2, int(round(0.3 * len(pats))))
        n_dev = min(n_dev, max(1, len(pats) - 1))
        for p in perm[:n_dev]:
            patient_roles[(c, int(p))] = "dev_eval"
        for p in perm[n_dev:]:
            patient_roles[(c, int(p))] = "pool"

    for (split, c, p), refs in sorted(groups.items()):
        if split == "train":
            role = patient_roles[(c, p)]
            k = int(sub["pool_per_patient"] if role == "pool" else sub["dev_per_patient"])
        else:
            role = "outer_eval"
            k = int(sub["outer_per_patient"])
        rng = np.random.default_rng([seed, 202, {"train": 0, "validation": 1, "test": 2}[split], c, p])
        take = min(k, len(refs))
        chosen = rng.choice(len(refs), size=take, replace=False)
        for idx in sorted(chosen.tolist()):
            f, r = refs[idx]
            label = int(by_file[f]["label"][r])
            iid = f"camelyon17:{split}:{c}:{p}:{int(by_file[f]['image_id'][r])}:{int(by_file[f]['node'][r])}:{int(by_file[f]['x_coord'][r])}:{int(by_file[f]['y_coord'][r])}"
            selections.append({
                "role": {"pool": 0, "dev_eval": 1, "outer_eval": 2}[role],
                "domain": c, "group": p, "file": str(f), "row": int(r),
                "label": label, "item_id": iid,
            })

    # load only selected images
    img_map = {}
    sel_by_file = defaultdict(list)
    for i, s in enumerate(selections):
        sel_by_file[s["file"]].append(i)
    images = None
    for f, idxs in sel_by_file.items():
        rows = [selections[i]["row"] for i in idxs]
        imgs = _parquet_rows_to_images(f, rows)
        if images is None:
            arr0 = next(iter(imgs.values()))
            images = np.zeros((len(selections),) + arr0.shape, dtype=np.uint8)
        for i, s in zip(idxs, rows):
            images[i] = imgs[s]

    man = {
        "item_id": np.array([s["item_id"] for s in selections]),
        "role": np.array([s["role"] for s in selections], dtype=np.int8),
        "domain": np.array([s["domain"] for s in selections], dtype=np.int16),
        "group": np.array([s["group"] for s in selections], dtype=np.int32),
        "label": np.array([s["label"] for s in selections], dtype=np.int8),
        "vote_count": np.full(len(selections), -1, dtype=np.int8),
        "votes": np.full((len(selections), 0), -1, dtype=np.int8),
    }
    return man, images


def prepare_mhist(cfg):
    import pandas as pd
    raw = raw_dir(cfg)
    base = raw / "mhist_raw" / "MHIST"
    ann = pd.read_csv(base / "annotations.csv").set_index("Image Name")
    out_dir = work_dir(cfg) / "data" / "mhist"
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = base / "images"
    records = []
    for split, role in [("train", 0), ("val", 1), ("test", 2)]:
        df = pd.read_csv(base / f"{split}.csv")
        for _, row in df.iterrows():
            name = row["dir"]
            a = ann.loc[name]
            y = 1 if a["Majority Vote Label"] == "SSA" else 0
            k = int(a["Number of Annotators who Selected SSA (Out of 7)"])
            assert y == int(k >= 4), (name, y, k)
            records.append({
                "item_id": f"mhist:{split}:{name}", "role": role, "domain": 0,
                "group": -1, "label": y, "vote_count": k, "path": str(img_dir / name),
            })
    images = None
    for i, r in enumerate(records):
        im = _decode_image(open(r["path"], "rb").read())
        if images is None:
            images = np.zeros((len(records),) + im.shape, dtype=np.uint8)
        images[i] = im
    man = {
        "item_id": np.array([r["item_id"] for r in records]),
        "role": np.array([r["role"] for r in records], dtype=np.int8),
        "domain": np.array([r["domain"] for r in records], dtype=np.int16),
        "group": np.array([r["group"] for r in records], dtype=np.int32),
        "label": np.array([r["label"] for r in records], dtype=np.int8),
        "vote_count": np.array([r["vote_count"] for r in records], dtype=np.int8),
        "votes": np.full((len(records), 0), -1, dtype=np.int8),
    }
    return man, images


def prepare_pcam(cfg):
    import pyarrow.parquet as pq
    raw = raw_dir(cfg)
    files = sorted((raw / "pcam").glob("*.parquet"))
    assert files, "PCam parquet files missing"
    sub = cfg["datasets"]["pcam"]["subset"]
    seed = cfg["seed"]
    file_rows = {}
    for f in files:
        split = f.name.split("-")[0]
        n = pq.ParquetFile(f).metadata.num_rows
        file_rows[f] = (split, n)
    by_split = defaultdict(list)
    for f, (split, n) in file_rows.items():
        by_split[split].extend([(f, i) for i in range(n)])
    rng = np.random.default_rng([seed, 303])
    picks = {}
    for split, role, k in [("train", 0, sub["pool"]), ("valid", 1, sub["dev"]), ("test", 2, sub["outer"])]:
        rows = by_split[split]
        idx = rng.choice(len(rows), size=min(k, len(rows)), replace=False)
        picks[split] = (role, [rows[i] for i in sorted(idx.tolist())])

    records = []
    for split in ["train", "valid", "test"]:
        role, rows = picks[split]
        for f, r in rows:
            records.append({"role": role, "domain": 0, "group": -1,
                            "item_id": f"pcam:{split}:{Path(f).name}:{r}", "file": str(f), "row": r})
    sel_by_file = defaultdict(list)
    for i, rec in enumerate(records):
        sel_by_file[rec["file"]].append(i)
    images = None
    labels = np.zeros(len(records), dtype=np.int8)
    for f, idxs in sel_by_file.items():
        pf = pq.ParquetFile(f)
        tbl = pf.read(columns=["label", "image"])
        rows = [records[i]["row"] for i in idxs]
        imgs_col = tbl["image"]
        lab_col = tbl["label"]
        for i, r in zip(idxs, rows):
            cell = imgs_col[int(r)].as_py()
            b = cell["bytes"] if isinstance(cell, dict) else cell
            im = _decode_image(b)
            if images is None:
                images = np.zeros((len(records),) + im.shape, dtype=np.uint8)
            images[i] = im
            labels[i] = int(lab_col[int(r)].as_py())
    man = {
        "item_id": np.array([r["item_id"] for r in records]),
        "role": np.array([r["role"] for r in records], dtype=np.int8),
        "domain": np.array([r["domain"] for r in records], dtype=np.int16),
        "group": np.array([r["group"] for r in records], dtype=np.int32),
        "label": labels,
        "vote_count": np.full(len(records), -1, dtype=np.int8),
        "votes": np.full((len(records), 0), -1, dtype=np.int8),
    }
    return man, images


def prepare_cifar10n(cfg):
    import py7zr
    import torch
    raw = raw_dir(cfg)
    img_root = raw / "cifar10_img"
    if not (img_root / "cifar_train").exists():
        img_root.mkdir(parents=True, exist_ok=True)
        for arc in ["cifar_train.7z", "cifar_test.7z"]:
            with py7zr.SevenZipFile(raw / "cifar10_student" / arc) as z:
                z.extractall(path=img_root)
    classes = {"plane": 0, "car": 1, "bird": 2, "cat": 3, "deer": 4,
               "dog": 5, "frog": 6, "horse": 7, "ship": 8, "truck": 9}
    idx_to_path = {"cifar_train": {}, "cifar_test": {}}
    for split in ["cifar_train", "cifar_test"]:
        for p in (img_root / split).glob("*.png"):
            c, i = p.stem.rsplit("_", 1)
            idx_to_path[split][int(i)] = (p, classes[c])
    assert len(idx_to_path["cifar_train"]) == 50000 and len(idx_to_path["cifar_test"]) == 10000
    d = torch.load(raw / "cifar10n" / "CIFAR-10_human.pt", map_location="cpu", weights_only=False)
    clean = np.asarray(d["clean_label"])
    votes_all = np.stack([np.asarray(d["random_label1"]), np.asarray(d["random_label2"]), np.asarray(d["random_label3"])], axis=1)
    # verify image-name labels agree with clean_label for all 50k
    name_lab = np.array([idx_to_path["cifar_train"][i][1] for i in range(50000)])
    assert (name_lab == clean).all(), "CIFAR-10 image/label alignment failed"
    veh = np.isin(clean, [0, 1, 8, 9]).astype(np.int8)
    votes_veh = np.isin(votes_all, [0, 1, 8, 9]).astype(np.int8)
    test_labels = np.load(raw / "cifar10n" / "test_labels.npy")
    assert (np.array([idx_to_path["cifar_test"][i][1] for i in range(10000)]) == test_labels).all()
    test_veh = np.isin(test_labels, [0, 1, 8, 9]).astype(np.int8)
    sub = cfg["datasets"]["cifar10n"]["subset"]
    rng = np.random.default_rng([cfg["seed"], 404])
    perm = rng.permutation(50000)
    pool_idx = perm[: sub["pool"]]
    dev_idx = perm[sub["pool"]: sub["pool"] + sub["dev"]]
    test_idx = np.sort(rng.choice(10000, size=min(sub["outer"], 10000), replace=False))
    records = []
    for role, name, idxs in [(0, "train", pool_idx), (1, "train", dev_idx), (2, "test", test_idx)]:
        for i in idxs:
            i = int(i)
            split_dir = "cifar_train" if name == "train" else "cifar_test"
            records.append({"role": role, "domain": 0, "group": -1,
                            "item_id": f"cifar10n:{name}:{i}", "split_dir": split_dir, "idx": i,
                            "label": int(veh[i]) if name == "train" else int(test_veh[i]),
                            "votes": votes_veh[i] if name == "train" else np.array([-1, -1, -1], dtype=np.int8)})
    images = np.zeros((len(records), 32, 32, 3), dtype=np.uint8)
    for j, r in enumerate(records):
        im = _decode_image(open(idx_to_path[r["split_dir"]][r["idx"]][0], "rb").read())
        images[j] = im
    man = {
        "item_id": np.array([r["item_id"] for r in records]),
        "role": np.array([r["role"] for r in records], dtype=np.int8),
        "domain": np.array([r["domain"] for r in records], dtype=np.int16),
        "group": np.array([r["group"] for r in records], dtype=np.int32),
        "label": np.array([r["label"] for r in records], dtype=np.int8),
        "vote_count": np.full(len(records), -1, dtype=np.int8),
        "votes": np.stack([r["votes"] for r in records]).astype(np.int8),
    }
    return man, images


PREPARERS = {
    "camelyon17": prepare_camelyon17,
    "mhist": prepare_mhist,
    "pcam": prepare_pcam,
    "cifar10n": prepare_cifar10n,
}


def do_prepare(cfg, datasets):
    wd = work_dir(cfg)
    for name in datasets:
        out = wd / "data" / name
        out.mkdir(parents=True, exist_ok=True)
        if (out / "manifest.npz").exists() and (out / "images.npy").exists():
            print(f"[prepare] {name}: exists, skipping", flush=True)
            continue
        t0 = time.time()
        man, images = PREPARERS[name](cfg)
        np.save(out / "images.npy", images)
        np.savez(out / "manifest.npz", **man)
        print(f"[prepare] {name}: {len(man['label'])} items, images {images.shape}, "
              f"roles {dict(zip(*np.unique(man['role'], return_counts=True)))}, "
              f"domains {dict(zip(*np.unique(man['domain'], return_counts=True)))}, {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# frozen deep feature extraction
# ---------------------------------------------------------------------------

def _build_encoder(encoder):
    import torch
    if encoder == "phikon":
        from transformers import AutoModelForImageClassification
        model = AutoModelForImageClassification.from_pretrained(
            "1aurent/phikon-distil-mobilenet_v2-kather2016")
        model.eval()
        size = 224

        def featurize(x):
            return model.mobilenet_v2(pixel_values=x).pooler_output
    elif encoder == "dinov2":
        import timm
        model = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True,
                                  num_classes=0, dynamic_img_size=True)
        model.eval()
        size = 98

        def featurize(x):
            return model(x)
    else:
        raise ValueError(f"unknown encoder {encoder}")
    return model, featurize, size


def _extract_slice(args):
    import torch
    name, wd, enc, start, end, device = args
    torch.set_num_threads(int(os.environ.get("RIVA_TORCH_THREADS", "1")))
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    model, feat_fn, size = _build_encoder(enc)
    model.to(device)
    images = np.load(wd / "data" / name / "images.npy", mmap_mode="r")
    bs = 64 if enc == "phikon" else 128
    n = end - start
    feats = None
    t0 = time.time()
    done = 0
    with torch.no_grad():
        for s in range(start, end, bs):
            e = min(s + bs, end)
            batch = np.asarray(images[s:e]).astype(np.float32) / 255.0
            x = torch.from_numpy(batch).permute(0, 3, 1, 2)
            if x.shape[-1] != size or x.shape[-2] != size:
                x = torch.nn.functional.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
            x = (x - mean) / std
            x = x.to(device)
            f = feat_fn(x).detach().cpu().numpy().astype(np.float32)
            if feats is None:
                feats = np.zeros((n, f.shape[1]), dtype=np.float32)
            feats[done:done + len(f)] = f
            done += len(f)
            if (done // bs) % 20 == 0:
                rate = done / max(time.time() - t0, 1e-6)
                print(f"[extract] {name}/{enc}[{start}:{end}]: {done}/{n} ({rate:.1f} img/s)", flush=True)
    return feats


def _extract_block(args):
    from pathlib import Path
    name, wd, enc, start, end, device, parts_dir = args
    parts = Path(parts_dir)
    part = parts / f"{start:06d}.npy"
    if part.exists():
        rows = np.load(part, mmap_mode="r").shape[0]
        if rows == end - start:
            return str(part)
        part.unlink()
    arr = _extract_slice((name, Path(wd), enc, start, end, device))
    tmp = parts / f"{start:06d}.tmp.npy"
    np.save(tmp, arr)
    os.replace(tmp, part)
    return str(part)


def do_extract(cfg, datasets, encoders=None, device="cpu"):
    import concurrent.futures
    wd = work_dir(cfg)
    (wd / "features").mkdir(parents=True, exist_ok=True)
    workers = max(1, int(os.environ.get("RIVA_EXTRACT_WORKERS", "1")))
    block = max(1, int(os.environ.get("RIVA_EXTRACT_BLOCK", "256")))
    for name in datasets:
        if encoders is None:
            enc_list = cfg["datasets"][name]["encoders"]
        else:
            enc_list = [e for e in encoders if e in cfg["datasets"][name]["encoders"]] or encoders
        man_path = wd / "data" / name / "manifest.npz"
        if not man_path.exists():
            raise FileNotFoundError(f"run prepare for {name} first")
        n = len(np.load(man_path, allow_pickle=True)["label"])
        for enc in enc_list:
            out = wd / "features" / f"{name}__{enc}.npy"
            if out.exists():
                print(f"[extract] {name}/{enc}: exists, skipping", flush=True)
                continue
            t0 = time.time()
            if workers > 1 and n >= 2 * workers:
                parts_dir = wd / "features" / f".parts_{name}__{enc}"
                parts_dir.mkdir(parents=True, exist_ok=True)
                bounds = [(s, min(s + block, n)) for s in range(0, n, block)]
                pending = [b for b in bounds if not (parts_dir / f"{b[0]:06d}.npy").exists()]
                stall = 0
                while pending:
                    done_before = len(bounds) - len(pending)
                    ex = concurrent.futures.ProcessPoolExecutor(
                        max_workers=min(workers, len(pending)))
                    try:
                        args = [(name, str(wd), enc, s, e, device, str(parts_dir))
                                for s, e in pending]
                        futs = [ex.submit(_extract_block, a) for a in args]
                        for fut in concurrent.futures.as_completed(futs):
                            fut.result()
                    except Exception as exc:
                        print(f"[extract] {name}/{enc}: pool interrupted ({exc}); "
                              "keeping completed blocks", flush=True)
                    finally:
                        ex.shutdown(wait=False, cancel_futures=True)
                    pending = [b for b in bounds if not (parts_dir / f"{b[0]:06d}.npy").exists()]
                    if len(bounds) - len(pending) == done_before:
                        stall += 1
                        if stall >= 3:
                            raise RuntimeError(
                                f"extract stalled for {name}/{enc} with {len(pending)} blocks left")
                    else:
                        stall = 0
                feats = np.concatenate(
                    [np.load(parts_dir / f"{s:06d}.npy") for s, _ in bounds], axis=0)
            else:
                parts_dir = wd / "features" / f".parts_{name}__{enc}"
                parts_dir.mkdir(parents=True, exist_ok=True)
                bounds = [(s, min(s + block, n)) for s in range(0, n, block)]
                for s, e in bounds:
                    part = parts_dir / f"{s:06d}.npy"
                    if part.exists():
                        rows = np.load(part, mmap_mode="r").shape[0]
                        if rows == e - s:
                            continue
                        part.unlink()
                    tmp = parts_dir / f"{s:06d}.tmp.npy"
                    np.save(tmp, _extract_slice((name, wd, enc, s, e, device)))
                    os.replace(tmp, part)
                    done = len([1 for s2, _ in bounds if (parts_dir / f"{s2:06d}.npy").exists()])
                    print(f"[extract] {name}/{enc}: block {done}/{len(bounds)} "
                          f"({time.time()-t0:.0f}s)", flush=True)
                feats = np.concatenate(
                    [np.load(parts_dir / f"{s:06d}.npy") for s, _ in bounds], axis=0)
            np.save(out, feats)
            print(f"[extract] {name}/{enc}: saved {feats.shape} in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# experiment stage
# ---------------------------------------------------------------------------

PENALTY = 0.1
RERANK_TOP = 4
HESSIAN_DAMPING = 1e-3
CERT_DELTA = 0.05
_EPS = 1e-12


def _softmax2(logits):
    z = logits - np.max(logits, axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _safe_log(p):
    out = np.full_like(p, -np.inf, dtype=float)
    mask = p > 0
    out[mask] = np.log(p[mask])
    return out


def _entropy(p):
    pc = np.clip(p, _EPS, 1.0)
    return -(pc * np.log(pc)).sum(axis=1)


def _norm_brier(probs, y):
    onehot = np.eye(2)[y.astype(int)]
    return float(np.square(probs - onehot).sum(axis=1).mean() / 2.0)


def _balanced_accuracy(probs, y):
    yhat = (probs[:, 1] >= 0.5).astype(int)
    y = y.astype(int)
    recalls = []
    for c in (0, 1):
        mask = y == c
        if mask.any():
            recalls.append(float(np.mean(yhat[mask] == c)))
    return float(np.mean(recalls)) if recalls else float("nan")


def _auroc(probs, y):
    from sklearn.metrics import roc_auc_score
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, probs[:, 1]))


def _conditional_params(cond, y, domain):
    key = (int(y), int(domain))
    if key in cond["by_cell"]:
        return cond["by_cell"][key]
    if int(domain) in cond["by_domain"]:
        return cond["by_domain"][int(domain)]
    if int(y) in cond["by_class"]:
        return cond["by_class"][int(y)]
    return cond["default"]


def _channel_info(cfg, name, man):
    spec = cfg["datasets"][name]["channel"]
    kind = spec["kind"]
    dev = man["role"] == 1
    conditional = None
    if kind == "synthetic":
        c, r = spec["cheap"], spec["reference"]
        tpr_c, tnr_c = float(c["tpr"]), float(c["tnr"])
        tpr_r, tnr_r = float(r["tpr"]), float(r["tnr"])
        source = "configured_synthetic_channel"
    elif kind == "clean":
        tpr_c = tnr_c = tpr_r = tnr_r = 1.0
        source = "exact_clean_channel"
    elif kind in ("mhist_votes", "cifar_human"):
        y = man["label"][dev].astype(int)
        if kind == "mhist_votes":
            rate = man["vote_count"][dev].astype(float) / 7.0
        else:
            rate = man["votes"][dev].astype(float).mean(axis=1)
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        tpr_c = float((rate[y == 1].sum() + 1.0) / (n_pos + 2.0))
        tnr_c = float(((1.0 - rate[y == 0]).sum() + 1.0) / (n_neg + 2.0))
        tpr_r = tnr_r = 1.0
        source = "beta1_smoothed_single_vote_accuracy_estimated_on_dev_eval_labels"
    elif kind == "panel_votes":
        votes = np.asarray(man["votes"], dtype=float)
        valid = votes >= 0
        rate_all = np.where(
            valid.any(axis=1),
            (np.where(valid, votes, 0.0) == 1).sum(axis=1)
            / np.maximum(valid.sum(axis=1), 1),
            0.5,
        )
        y = man["label"][dev].astype(int)
        rate = rate_all[dev]
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        tpr_c = float((np.where(y == 1, rate, 0.0).sum() + 1.0) / (n_pos + 2.0))
        tnr_c = float((np.where(y == 0, 1.0 - rate, 0.0).sum() + 1.0) / (n_neg + 2.0))
        tpr_r = tnr_r = 1.0
        source = "beta1_smoothed_single_panel_vote_accuracy_estimated_on_dev_eval_labels"
    elif kind == "empirical_votes":
        y = man["label"][dev].astype(int)
        c_obs = man["cheap_obs"][dev].astype(int)
        r_obs = man["reference_obs"][dev].astype(int)
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        tpr_c = float((np.where(y == 1, c_obs, 0.0).sum() + 1.0) / (n_pos + 2.0))
        tnr_c = float((np.where(y == 0, 1.0 - c_obs, 0.0).sum() + 1.0) / (n_neg + 2.0))
        tpr_r = float((np.where(y == 1, r_obs, 0.0).sum() + 1.0) / (n_pos + 2.0))
        tnr_r = float((np.where(y == 0, 1.0 - r_obs, 0.0).sum() + 1.0) / (n_neg + 2.0))
        source = "beta1_smoothed_dev_cheap_and_heldout_expert_vote_accuracy"
    elif kind == "synthetic_conditional":
        c, r = spec["cheap"], spec["reference"]
        by_class = {int(k): (float(v["tpr"]), float(v["tnr"]))
                    for k, v in c.get("by_class", {}).items()}
        by_domain = {int(k): (float(v["tpr"]), float(v["tnr"]))
                     for k, v in c.get("by_domain", {}).items()}
        by_cell = {}
        for key, v in c.get("by_cell", {}).items():
            k, d = (int(x) for x in str(key).split(","))
            by_cell[(k, d)] = (float(v["tpr"]), float(v["tnr"]))
        if "default" in c:
            default = (float(c["default"]["tpr"]), float(c["default"]["tnr"]))
        elif "tpr" in c and "tnr" in c:
            default = (float(c["tpr"]), float(c["tnr"]))
        else:
            raise KeyError("synthetic_conditional requires default tpr/tnr")
        conditional = {"default": default, "by_class": by_class,
                       "by_domain": by_domain, "by_cell": by_cell}
        if c.get("marginal_tpr") is not None:
            tpr_c, tnr_c = float(c["marginal_tpr"]), float(c["marginal_tnr"])
        else:
            pool = man["role"] == 0
            y_p = man["label"][pool].astype(int)
            d_p = man["domain"][pool].astype(int)
            tpr_vals, tnr_vals = [], []
            for yi, di in zip(y_p.tolist(), d_p.tolist()):
                tpr_i, tnr_i = _conditional_params(conditional, yi, di)
                if yi == 1:
                    tpr_vals.append(tpr_i)
                else:
                    tnr_vals.append(tnr_i)
            tpr_c = float(np.mean(tpr_vals)) if tpr_vals else default[0]
            tnr_c = float(np.mean(tnr_vals)) if tnr_vals else default[1]
        tpr_r, tnr_r = float(r["tpr"]), float(r["tnr"])
        source = "configured_class_domain_conditional_channel"
    else:
        raise ValueError(f"unknown channel kind {kind}")

    def _mat(tpr, tnr):
        return np.array([[tnr, 1.0 - tnr], [1.0 - tpr, tpr]], dtype=float)

    out = {
        "kind": kind,
        "cheap": _mat(tpr_c, tnr_c),
        "reference": _mat(tpr_r, tnr_r),
        "cheap_tpr": tpr_c,
        "cheap_tnr": tnr_c,
        "reference_tpr": tpr_r,
        "reference_tnr": tnr_r,
        "max_cheap": int(spec["cheap"]["max_votes"]),
        "cost_cheap": float(spec["cheap"]["cost"]),
        "cost_reference": float(spec["reference"]["cost"]),
        "estimate_source": source,
    }
    if conditional is not None:
        out["conditional"] = conditional
    return out


def _load_experiment_features(cfg, name, encoder, man):
    wd = work_dir(cfg)
    path = wd / "features" / f"{name}__{encoder}.npy"
    if not path.exists():
        base_name = cfg["datasets"].get(name, {}).get("base_dataset", name)
        path = wd / "features" / f"{base_name}__{encoder}.npy"
    if not path.exists():
        raise FileNotFoundError(f"run extract for {name} ({encoder}) first")
    feats = np.load(path).astype(np.float64)
    pool = man["role"] == 0
    pca_dim = int(min(cfg["features"]["pca_dim"], feats.shape[1], int(pool.sum())))
    from sklearn.decomposition import PCA
    pca = PCA(n_components=pca_dim, svd_solver="randomized", random_state=0)
    pca.fit(feats[pool])
    z = pca.transform(feats)
    z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    z *= np.sqrt(float(cfg["features"]["l2"]))
    return z


class _Oracle:
    """Deterministic seeded observation source; outcomes depend only on (seed, item, channel, repeat)."""

    def __init__(self, man, channel, seed):
        self.kind = channel["kind"]
        self.ch = channel
        self.seed = int(seed)
        self.man = man
        self.pool_idx = np.flatnonzero(man["role"] == 0)
        self.seqs = {}

    def _sequence(self, item):
        if item in self.seqs:
            return self.seqs[item]
        g = int(self.pool_idx[item])
        if self.kind == "mhist_votes":
            k = int(self.man["vote_count"][g])
            base = np.concatenate([np.ones(k, dtype=int), np.zeros(7 - k, dtype=int)])
        elif self.kind == "cifar_human":
            base = np.asarray(self.man["votes"][g], dtype=int).copy()
        elif self.kind == "panel_votes":
            row = np.asarray(self.man["votes"][g], dtype=int)
            base = row[row >= 0].copy()
        else:
            base = np.zeros(0, dtype=int)
        if len(base):
            base = np.random.default_rng([self.seed, 1009, int(item)]).permutation(base)
        self.seqs[item] = base
        return base

    def observe_cheap(self, item, repeat):
        g = int(self.pool_idx[item])
        y = int(self.man["label"][g])
        if self.kind == "clean":
            return y
        if self.kind == "synthetic":
            p1 = self.ch["cheap_tpr"] if y == 1 else 1.0 - self.ch["cheap_tnr"]
            rng = np.random.default_rng([self.seed, 1013, int(item), 0, int(repeat)])
            return int(rng.random() < p1)
        if self.kind == "synthetic_conditional":
            dom = int(self.man["domain"][g])
            tpr_i, tnr_i = _conditional_params(self.ch["conditional"], y, dom)
            p1 = tpr_i if y == 1 else 1.0 - tnr_i
            rng = np.random.default_rng([self.seed, 1013, int(item), 0, int(repeat)])
            return int(rng.random() < p1)
        if self.kind == "empirical_votes":
            return int(self.man["cheap_obs"][g])
        seq = self._sequence(item)
        if int(repeat) >= len(seq):
            raise RuntimeError("cheap channel votes exhausted for item")
        return int(seq[int(repeat)])

    def observe_reference(self, item):
        g = int(self.pool_idx[item])
        y = int(self.man["label"][g])
        if self.kind in ("synthetic", "synthetic_conditional"):
            p1 = self.ch["reference_tpr"] if y == 1 else 1.0 - self.ch["reference_tnr"]
            rng = np.random.default_rng([self.seed, 1019, int(item)])
            return int(rng.random() < p1)
        if self.kind == "empirical_votes":
            return int(self.man["reference_obs"][g])
        return y


class _State:
    """Per-method replay state over pool-local indices."""

    def __init__(self, channel, oracle, n_pool):
        self.ch = channel
        self.oracle = oracle
        self.lik = np.ones((n_pool, 2), dtype=float)
        self.has = np.zeros(n_pool, dtype=bool)
        self.n_cheap = np.zeros(n_pool, dtype=np.int16)
        self.ref_done = np.zeros(n_pool, dtype=bool)
        self.cheap_hist = {}
        self.ref_obs = {}
        self.soft_calib = False
        self.calib_q = None

    def cheap_left(self):
        return self.n_cheap < self.ch["max_cheap"]

    def ref_left(self):
        return ~self.ref_done

    def query(self, item, channel, trans=None):
        if channel == 0:
            rep = int(self.n_cheap[item])
            obs = self.oracle.observe_cheap(item, rep)
            if trans is None:
                trans = self.ch["cheap"]
            self.n_cheap[item] += 1
            self.cheap_hist.setdefault(int(item), []).append(int(obs))
            cost = self.ch["cost_cheap"]
        else:
            obs = self.oracle.observe_reference(item)
            if trans is None:
                trans = self.ch["reference"]
            self.ref_done[item] = True
            self.ref_obs[int(item)] = int(obs)
            cost = self.ch["cost_reference"]
        new = self.lik[item] * trans[:, obs]
        m = new.max()
        if m <= 0:
            raise RuntimeError("impossible observation under the channel model")
        self.lik[item] = new / m
        self.has[item] = True
        return int(obs), float(cost)


CAL_PRIOR_CLASS = 6.0
CAL_PRIOR_DOMAIN = 4.0


def _channel_calibration_tables(state):
    """Class- and domain-conditional channel noise counts.

    With soft EM responsibilities available (noise-corrected methods), counts are
    expected class memberships P(y=k | x) over every observed cheap label; paired
    expert audits alone are selection-biased by active acquisition and cannot
    identify the confusion matrix. Otherwise falls back to paired audit counts.
    """
    mg = np.asarray(state.ch["cheap"], dtype=float)
    pd = getattr(state, "pool_domain", None)
    c_cls = np.zeros((2, 2), dtype=float)
    c_dom = {}
    soft_q = getattr(state, "calib_q", None) if getattr(state, "soft_calib", False) else None
    if soft_q is not None:
        for item, obs_list in state.cheap_hist.items():
            it = int(item)
            dom = int(pd[it]) if pd is not None else 0
            q = np.asarray(soft_q[it], dtype=float)
            for obs in obs_list:
                o = int(obs)
                c_cls[:, o] += q
                for k in (0, 1):
                    key = (dom, k, o)
                    c_dom[key] = c_dom.get(key, 0.0) + float(q[k])
        return {"mg": mg, "c_cls": c_cls, "c_dom": c_dom, "soft": True}
    for item, ref in state.ref_obs.items():
        obs_list = state.cheap_hist.get(int(item), [])
        if not obs_list:
            continue
        k = int(ref)
        dom = int(pd[int(item)]) if pd is not None else 0
        for obs in obs_list:
            o = int(obs)
            c_cls[k, o] += 1.0
            key = (dom, k, o)
            c_dom[key] = c_dom.get(key, 0.0) + 1.0
    return {"mg": mg, "c_cls": c_cls, "c_dom": c_dom, "soft": False}


def _calib_priors(state=None):
    prior_class = float(getattr(state, "calib_prior_class", CAL_PRIOR_CLASS)) if state is not None else CAL_PRIOR_CLASS
    prior_domain = float(getattr(state, "calib_prior_domain", CAL_PRIOR_DOMAIN)) if state is not None else CAL_PRIOR_DOMAIN
    return prior_class, prior_domain


def _calib_matrices(tables, domains, exclude=None, prior_class=None, prior_domain=None):
    """Hierarchical Dirichlet-shrunk M[domain][k, obs] = P(cheap obs | true class k)."""
    pc = CAL_PRIOR_CLASS if prior_class is None else float(prior_class)
    pdm = CAL_PRIOR_DOMAIN if prior_domain is None else float(prior_domain)
    mg = tables["mg"]
    c_cls = tables["c_cls"].copy()
    c_dom = dict(tables["c_dom"])
    if exclude is not None:
        k0, d0, obs_list = exclude[:3]
        w = float(exclude[3]) if len(exclude) > 3 else 1.0
        for o in obs_list:
            o = int(o)
            c_cls[k0, o] = max(0.0, c_cls[k0, o] - w)
            key = (int(d0), int(k0), o)
            c_dom[key] = max(0.0, c_dom.get(key, 0.0) - w)
    M_cls = np.empty((2, 2))
    for k in (0, 1):
        n = float(c_cls[k].sum())
        M_cls[k] = (c_cls[k] + pc * mg[k]) / (n + pc)
    out = {}
    for d in domains:
        M = np.empty((2, 2))
        for k in (0, 1):
            cnt = np.array([c_dom.get((int(d), k, 0), 0.0),
                            c_dom.get((int(d), k, 1), 0.0)])
            n = float(cnt.sum())
            M[k] = (cnt + pdm * M_cls[k]) / (n + pdm)
        out[int(d)] = M
    return out


def _calib_exclude(state, tables, item, k0, dom, obs_list):
    """Leave-one-out exclusion tuple, weighting soft-EM counts by the item's responsibility."""
    if tables.get("soft") and getattr(state, "calib_q", None) is not None:
        w = float(np.asarray(state.calib_q[int(item)], dtype=float)[int(k0)])
        return (int(k0), int(dom), obs_list, w)
    return (int(k0), int(dom), obs_list)


def _calibrated_trans_for_item(state, item, n_pool):
    """Cross-fitted conditional cheap-channel matrix for one candidate item."""
    tables = _channel_calibration_tables(state)
    pc, pdm = _calib_priors(state)
    pd = getattr(state, "pool_domain", None)
    dom = int(pd[item]) if pd is not None else 0
    exclude = None
    ref = state.ref_obs.get(int(item))
    obs_list = state.cheap_hist.get(int(item), [])
    if ref is not None and obs_list:
        exclude = _calib_exclude(state, tables, item, int(ref), dom, obs_list)
    return _calib_matrices(tables, [dom], exclude=exclude,
                           prior_class=pc, prior_domain=pdm)[dom]


def _calibrated_trans_by_item(state, n_pool):
    """Per-item conditional cheap-channel matrices with leave-one-pair-out cross-fitting."""
    tables = _channel_calibration_tables(state)
    pc, pdm = _calib_priors(state)
    pd = getattr(state, "pool_domain", None)
    domains = np.zeros(n_pool, dtype=int) if pd is None else np.asarray(pd, dtype=int)
    uniq = sorted(int(d) for d in np.unique(domains))
    base = _calib_matrices(tables, uniq, exclude=None,
                           prior_class=pc, prior_domain=pdm)
    T = np.empty((n_pool, 2, 2), dtype=float)
    for d in uniq:
        T[domains == d] = base[d][None, :, :]
    for item, ref in state.ref_obs.items():
        item = int(item)
        obs_list = state.cheap_hist.get(item, [])
        if not obs_list:
            continue
        k0 = int(ref)
        d0 = int(domains[item])
        excl = _calib_exclude(state, tables, item, k0, d0, obs_list)
        T[item] = _calib_matrices(tables, [d0], exclude=excl,
                                  prior_class=pc, prior_domain=pdm)[d0]
    return T


def _active_lik(state):
    """Likelihood used by the current fit (noise-corrected refit overrides state.lik)."""
    return getattr(state, "fit_lik", state.lik)


def _calib_row_counts(tables, d, k, exclude=None):
    n = tables["c_dom"].get((int(d), int(k), 0), 0.0) + tables["c_dom"].get((int(d), int(k), 1), 0.0)
    if exclude is not None and int(exclude[1]) == int(d) and int(exclude[0]) == int(k):
        w = float(exclude[3]) if len(exclude) > 3 else 1.0
        n -= w * len(exclude[2])
    return max(float(n), 0.0)


def _shrink_calib_matrix(M, counts, kappa):
    out = np.empty((2, 2), dtype=float)
    for k in (0, 1):
        conf = counts[k] / (counts[k] + kappa) if kappa > 0 else 1.0
        out[k] = (1.0 - conf) * np.array([0.5, 0.5]) + conf * np.asarray(M[k], dtype=float)
    return out


def _calibrated_effective_by_item(state, n_pool, kappa):
    """Cross-fitted calibrated cheap matrices discounted toward uninformative by audit count.

    Rows of cells with few paired audits are shrunk toward [0.5, 0.5] by
    n / (n + kappa), so expected-information scoring treats under-audited
    domain/class cells as unreliable until expert audits arrive.
    """
    tables = _channel_calibration_tables(state)
    pc, pdm = _calib_priors(state)
    pd = getattr(state, "pool_domain", None)
    domains = np.zeros(n_pool, dtype=int) if pd is None else np.asarray(pd, dtype=int)
    uniq = sorted(int(d) for d in np.unique(domains))
    base = _calib_matrices(tables, uniq, exclude=None,
                           prior_class=pc, prior_domain=pdm)
    T = np.empty((n_pool, 2, 2), dtype=float)
    for d in uniq:
        counts = np.array([_calib_row_counts(tables, d, 0), _calib_row_counts(tables, d, 1)])
        T[domains == d] = _shrink_calib_matrix(base[d], counts, kappa)[None, :, :]
    for item, ref in state.ref_obs.items():
        item = int(item)
        obs_list = state.cheap_hist.get(item, [])
        if not obs_list:
            continue
        k0 = int(ref)
        d0 = int(domains[item])
        excl = _calib_exclude(state, tables, item, k0, d0, obs_list)
        M = _calib_matrices(tables, [d0], exclude=excl,
                            prior_class=pc, prior_domain=pdm)[d0]
        counts = np.array([_calib_row_counts(tables, d0, 0, excl),
                           _calib_row_counts(tables, d0, 1, excl)])
        T[item] = _shrink_calib_matrix(M, counts, kappa)
    return T


def _forward_likelihood(state, n_pool):
    """Recompute observation likelihood from raw history with current calibrated matrices.

    Forward noise correction: P(obs_cheap | latent class k, domain d) uses the latest
    Dirichlet-shrunk M_hat_{k,d} rather than the global cheap matrix frozen at query time.
    """
    T = _calibrated_trans_by_item(state, n_pool)
    lik = np.ones((n_pool, 2), dtype=float)
    for item, obs_list in state.cheap_hist.items():
        it = int(item)
        for obs in obs_list:
            lik[it] *= T[it][:, int(obs)]
    for item, ref in state.ref_obs.items():
        it = int(item)
        col = np.zeros(2, dtype=float)
        col[int(ref)] = 1.0
        lik[it] *= col
    mx = lik.max(axis=1, keepdims=True)
    valid = mx[:, 0] > 0
    lik[valid] = lik[valid] / mx[valid]
    return lik


def _cheap_reliability(state):
    agree = 0
    pairs = 0
    for item, ref in state.ref_obs.items():
        for v in state.cheap_hist.get(int(item), []):
            pairs += 1
            agree += int(int(v) == int(ref))
    prior_mean = 0.5 * (float(state.ch["cheap_tpr"]) + float(state.ch["cheap_tnr"]))
    return float((agree + 8.0 * prior_mean) / (pairs + 8.0))


def _prepare_domains(cfg, name, man, x_all):
    inner = list(cfg["datasets"][name]["inner_domains"])
    outer = list(cfg["datasets"][name]["outer_domains"])
    out = {}
    for key, role, doms in (("dev", 1, inner), ("outer", 2, outer)):
        groups = []
        for d in doms:
            idx = np.flatnonzero((man["role"] == role) & (man["domain"] == d))
            if len(idx) == 0:
                continue
            y = man["label"][idx].astype(int)
            groups.append({
                "domain": int(d), "x": x_all[idx], "y": y, "onehot": np.eye(2)[y],
                "groups": man["group"][idx].astype(int),
            })
        out[key] = groups
    return out


def _rho(r, lam):
    return float((1.0 - lam) * np.mean(r) + lam * np.max(r))


def _risk_vector(w, dev_groups):
    return np.array([
        float(np.square(_softmax2(g["x"] @ w) - g["onehot"]).sum(axis=1).mean() / 2.0)
        for g in dev_groups
    ])


def _macro_f1(probs, y):
    yhat = (probs[:, 1] >= 0.5).astype(int)
    y = y.astype(int)
    vals = []
    for c in (0, 1):
        tp = np.sum((y == c) & (yhat == c))
        fp = np.sum((y != c) & (yhat == c))
        fn = np.sum((y == c) & (yhat != c))
        denom = 2 * tp + fp + fn
        vals.append(float(2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(vals))


def _ece(probs, y, n_bins=10):
    p = probs[:, 1].astype(float)
    y = y.astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == n_bins - 1:
            m = (p >= lo) & (p <= hi)
        else:
            m = (p >= lo) & (p < hi)
        if m.any():
            ece += float(m.sum()) / n * abs(float(p[m].mean()) - float(y[m].mean()))
    return float(ece)


def _metrics_from_probs(groups, probs_list, lam):
    per = {}
    bs, accs, aurocs, f1s, eces = [], [], [], [], []
    for g, probs in zip(groups, probs_list):
        b = _norm_brier(probs, g["y"])
        ba = _balanced_accuracy(probs, g["y"])
        auc = _auroc(probs, g["y"])
        f1 = _macro_f1(probs, g["y"])
        ece = _ece(probs, g["y"])
        per[str(g["domain"])] = {"brier": b, "balanced_accuracy": ba, "auroc": auc,
                                 "macro_f1": f1, "ece": ece, "n": int(len(g["y"]))}
        bs.append(b)
        accs.append(ba)
        aurocs.append(auc)
        f1s.append(f1)
        eces.append(ece)
    ba_arr = np.array(accs, dtype=float)
    return {
        "per_domain": per,
        "brier_mean": float(np.mean(bs)),
        "brier_worst": float(np.max(bs)),
        "brier_robust": float(_rho(np.array(bs), lam)),
        "balanced_accuracy_mean": float(np.mean(ba_arr)),
        "balanced_accuracy_worst": float(np.min(ba_arr)),
        "balanced_accuracy_robust": float((1.0 - lam) * np.mean(ba_arr) + lam * np.min(ba_arr)),
        "auroc_mean": float(np.mean(aurocs)),
        "auroc_worst": float(np.min(aurocs)),
        "macro_f1_mean": float(np.mean(f1s)),
        "macro_f1_worst": float(np.min(f1s)),
        "ece_mean": float(np.mean(eces)),
        "ece_worst": float(np.max(eces)),
    }


def _metrics_for_groups(w, groups, lam):
    return _metrics_from_probs(groups, [_softmax2(g["x"] @ w) for g in groups], lam)


def _cluster_stats(w, groups, lam):
    """Per-cluster sufficient statistics for patient/slide-clustered bootstrap."""
    out = []
    for g in groups:
        probs = _softmax2(g["x"] @ w)
        y = g["y"].astype(int)
        pred = (probs[:, 1] >= 0.5).astype(int)
        brier = np.square(probs - np.eye(2)[y]).sum(axis=1) / 2.0
        grp = g["groups"].astype(int)
        if not np.any(grp >= 0):
            grp = np.arange(len(y))
        for c in sorted(int(x) for x in np.unique(grp)):
            m = grp == c
            out.append({
                "domain": int(g["domain"]),
                "cluster": int(c),
                "n0": int((y[m] == 0).sum()),
                "n1": int((y[m] == 1).sum()),
                "correct0": int(((y[m] == 0) & (pred[m] == 0)).sum()),
                "correct1": int(((y[m] == 1) & (pred[m] == 1)).sum()),
                "brier_sum": float(brier[m].sum()),
            })
    return out


def _certificate_eps(cfg, name, dev_groups):
    """Simultaneous Hoeffding half-widths on cluster-level losses for the declared union of bounds."""
    budgets = cfg["datasets"][name]["budgets"]
    max_rounds = int(max(budgets))
    shortlist = (int(cfg["features"]["shortlist_entropy"]) + int(cfg["features"]["shortlist_random"])
                 + int(cfg["features"]["shortlist_observed"]))
    n_bounds = max_rounds * (2 * shortlist * 2 + 1) * len(dev_groups)
    log_term = float(np.log(2.0 * n_bounds / CERT_DELTA))
    eps = []
    clusters = []
    for g in dev_groups:
        grp = g["groups"]
        n_clusters = len(np.unique(grp[grp >= 0])) if np.any(grp >= 0) else len(grp)
        clusters.append(int(max(n_clusters, 1)))
        eps.append(float(np.sqrt(log_term / (2.0 * max(n_clusters, 1)))))
    return np.array(eps), n_bounds, log_term, clusters


def _certificate_lcb(lam, r0, branch_risks, eps):
    r0_lcb = np.maximum(0.0, r0 - eps)
    worst_ucb = max(_rho(np.minimum(1.0, rv + eps), lam) for rv, _ in branch_risks)
    return _rho(r0_lcb, lam) - worst_ucb


def _hessian(x_ev, lik_ev, w, penalty):
    logits = x_ev @ w
    a = _softmax2(logits)
    b = _softmax2(logits + _safe_log(lik_ev))
    s = a[:, 0] * a[:, 1] - b[:, 0] * b[:, 1]
    block = (x_ev * s[:, None]).T @ x_ev
    m = np.array([[1.0, -1.0], [-1.0, 1.0]])
    h = np.kron(block, m)
    h[np.diag_indices_from(h)] += penalty
    return h


def _spectral_inverse(h, damping):
    evals, evecs = np.linalg.eigh((h + h.T) / 2.0)
    neg_frac = float(np.mean(evals < 0.0))
    clipped = np.maximum(evals, damping)
    h_inv = (evecs * (1.0 / clipped)) @ evecs.T
    h_sqrt_inv = (evecs * (1.0 / np.sqrt(clipped))) @ evecs.T
    return h_inv, h_sqrt_inv, neg_frac


def _approx_branches(x_pool, state, w, item, channel, h_inv):
    trans = state.ch["cheap"] if channel == 0 else state.ch["reference"]
    x = x_pool[item]
    prev = _active_lik(state)[item]
    logits = x @ w
    q = _softmax2((logits + _safe_log(prev))[None, :])[0]
    probs = q @ trans
    out = []
    for v in np.flatnonzero(probs > 0):
        upd = prev * trans[:, v]
        m = upd.max()
        if m <= 0:
            continue
        upd = upd / m
        q2 = _softmax2((logits + _safe_log(upd))[None, :])[0]
        grad = np.outer(x, q2 - q).ravel()
        delta = (h_inv @ grad).reshape(w.shape)
        out.append((float(probs[v]), w + delta))
    return out


def _fast_fit_noisy(features, likelihood, penalty, *, start=None, max_iter=80):
    x = np.asarray(features, dtype=float)
    ev = np.asarray(likelihood, dtype=float)
    if x.ndim != 2 or ev.ndim != 2 or not len(x) or len(x) != len(ev):
        raise ValueError("Require matching 2-D features and evidence")
    if not np.isfinite(x).all() or not np.isfinite(ev).all() or np.any((ev < 0) | (ev > 1)):
        raise ValueError("Require finite features and valid evidence")
    if np.any(ev.max(axis=1) == 0):
        raise ValueError("Require nonzero item evidence")
    shape = (x.shape[1], ev.shape[1])
    w = np.zeros(shape) if start is None else np.asarray(start, dtype=float).copy()
    log_ev = _safe_log(ev)
    sqrt2 = math.sqrt(2.0)

    def evaluate(weights):
        logits = x @ weights
        m1 = logits.max(axis=1, keepdims=True)
        lse1 = m1[:, 0] + np.log(np.exp(logits - m1).sum(axis=1))
        joint = logits + log_ev
        m2 = joint.max(axis=1, keepdims=True)
        lse2 = m2[:, 0] + np.log(np.exp(joint - m2).sum(axis=1))
        loss = float(np.sum(lse1 - lse2) + 0.5 * penalty * np.sum(weights ** 2))
        p = _softmax2(logits)
        q = _softmax2(joint)
        grad = x.T @ (p - q) + penalty * weights
        return loss, grad, p, q

    for _ in range(max_iter):
        loss, grad, p, q = evaluate(w)
        if np.max(np.abs(grad)) < 1e-5:
            return w
        s = p[:, 0] * p[:, 1] - q[:, 0] * q[:, 1]
        hess_s = (x * s[:, None]).T @ x
        g_sum = (grad[:, 0] + grad[:, 1]) / sqrt2
        g_diff = (grad[:, 0] - grad[:, 1]) / sqrt2
        d_sum = -g_sum / penalty
        a_mat = penalty * np.eye(x.shape[1]) + 2.0 * hess_s
        evals, evecs = np.linalg.eigh((a_mat + a_mat.T) / 2.0)
        evals = np.maximum(evals, 1e-6)
        d_diff = -evecs @ ((evecs.T @ g_diff) / evals)
        direction = np.stack([(d_sum + d_diff) / sqrt2, (d_sum - d_diff) / sqrt2], axis=1)
        slope = float(np.sum(grad * direction))
        if not np.isfinite(slope) or slope >= 0.0:
            direction = -grad
            slope = -float(np.sum(grad ** 2))
        alpha = 1.0
        accepted = False
        for _ in range(40):
            candidate = w + alpha * direction
            cand_loss, _, _, _ = evaluate(candidate)
            if np.isfinite(cand_loss) and cand_loss <= loss + 1e-4 * alpha * slope:
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            break
        w = candidate
        if alpha * np.max(np.abs(direction)) < 1e-11:
            break
    _, grad, _, _ = evaluate(w)
    if np.max(np.abs(grad)) <= 1e-4:
        return w
    raise RuntimeError("Fast noisy refit did not converge")


def _safe_fit_noisy(features, likelihood, penalty, *, start=None):
    x = np.asarray(features, dtype=float)
    ev = np.asarray(likelihood, dtype=float)
    shape = (x.shape[1], ev.shape[1])
    initial = np.zeros(shape) if start is None else np.asarray(start, dtype=float)
    try:
        return _fast_fit_noisy(x, ev, penalty, start=initial)
    except (RuntimeError, ValueError):
        pass
    try:
        return fit_noisy(x, ev, penalty, start=initial)
    except RuntimeError:
        pass

    def evaluate(flat):
        value, gradient = objective(flat.reshape(shape), x, ev, penalty)
        return value, np.asarray(gradient, dtype=float).ravel()

    best = None
    for init in (initial, np.zeros(shape)):
        res = minimize(evaluate, init.ravel(), jac=True, method="L-BFGS-B",
                       options={"gtol": 1e-9, "ftol": 1e-14, "maxiter": 4000})
        w = res.x.reshape(shape)
        g = float(np.linalg.norm(res.jac, ord=np.inf))
        if np.isfinite(res.fun) and np.isfinite(g) and (res.success or g <= 1e-4):
            return w
        if np.isfinite(res.fun) and np.isfinite(g) and (best is None or g < best[0]):
            best = (g, w)
    if best is not None and best[0] <= 1e-2:
        return best[1]
    raise RuntimeError(f"Noisy refit did not converge (grad inf {None if best is None else best[0]})")


def _exact_branches(x_pool, ev_map, item, w, trans, penalty):
    channel = np.asarray(trans, dtype=float)
    prev = np.asarray(ev_map.get(item, np.ones(channel.shape[0])), dtype=float)
    posterior = _softmax2((x_pool[item] @ w + _safe_log(prev))[None, :])[0]
    probs = posterior @ channel
    indices = sorted(set(ev_map) | {item})
    branches = []
    for obs in np.flatnonzero(probs > 0):
        upd = (prev / prev.max()) * channel[:, obs]
        upd = upd / upd.max()
        lik = np.stack([upd if j == item else ev_map[j] for j in indices])
        branches.append((float(probs[obs]),
                         _safe_fit_noisy(x_pool[indices], lik, penalty, start=w)))
    return branches


def _exact_risks(x_pool, ev_map, item, w, trans, penalty, dev_groups):
    branches = _exact_branches(x_pool, ev_map, item, w, trans, penalty)
    return [(prob, _risk_vector(weights, dev_groups)) for prob, weights in branches]


def _point_value(kind, lam, r0, branches):
    if kind == "eer_avg":
        return float(r0.mean() - sum(p * rv.mean() for p, rv in branches))
    if kind == "robust_eer":
        expected = sum(p * rv for p, rv in branches)
        return float(_rho(r0, lam) - _rho(expected, lam))
    if kind == "riva":
        return float(_rho(r0, lam) - sum(p * _rho(rv, lam) for p, rv in branches))
    raise ValueError(f"unknown EER kind {kind}")


# ---------------------------------------------------------------------------
# RIVA extensions: Laplace posterior-predictive EER and signed-cost-safe rule
# (isolated from Original RIVA; the original code path above is unchanged)
# ---------------------------------------------------------------------------

def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def _laplace_precision(x_ev, lik_ev, w, penalty):
    """Difference-parameter precision H_Delta for the noisy marginal likelihood."""
    delta = w[:, 0] - w[:, 1]
    logits = x_ev @ w
    a = _softmax2(logits)
    b = _softmax2(logits + _safe_log(lik_ev))
    s = a[:, 0] * a[:, 1] - b[:, 0] * b[:, 1]
    h = (x_ev * s[:, None]).T @ x_ev + 0.5 * penalty * np.eye(x_ev.shape[1])
    return delta, h


def _delta_eigen(h, damping):
    evals, evecs = np.linalg.eigh((h + h.T) / 2.0)
    clipped = np.maximum(evals, damping)
    return evals, evecs, clipped


def _delta_solve(evals, evecs, clipped, rhs):
    return (evecs * (1.0 / clipped)) @ (evecs.T @ rhs)


def _laplace_branch_approx(x_pool, state, w, item, channel, delta, h_delta, eig, n_iter=6,
                           trans=None):
    """Rank-one Newton branch refit in the difference parameterisation.

    Approximates the observed-data objective by its quadratic Laplace surrogate around the
    MAP and keeps the candidate observation term exact. Each Newton iteration uses the
    updated precision H0 + gain * x x^T through Sherman-Morrison.
    """
    if trans is None:
        trans = state.ch["cheap"] if channel == 0 else state.ch["reference"]
    x = x_pool[item]
    prev = _active_lik(state)[item]
    logits = np.array([x @ delta / 2.0, -x @ delta / 2.0])
    q = _softmax2((logits + _safe_log(prev))[None, :])[0]
    probs = q @ trans
    evals, evecs, clipped = eig
    u = _delta_solve(evals, evecs, clipped, x)
    out = []
    for obs in np.flatnonzero(probs > 0):
        upd = prev * trans[:, obs]
        m = upd.max()
        if m <= 0:
            continue
        upd = upd / m
        d = delta.copy()
        gain = 0.0
        for _ in range(n_iter):
            lg = np.array([x @ d / 2.0, -x @ d / 2.0])
            qo = _softmax2((lg + _safe_log(prev))[None, :])[0]
            qn = _softmax2((lg + _safe_log(upd))[None, :])[0]
            gain = max(0.0, float(qo[0] * qo[1] - qn[0] * qn[1]))
            grad = h_delta @ (d - delta) + x * (qo[0] - qn[0])
            v = _delta_solve(evals, evecs, clipped, grad)
            denom = 1.0 + gain * float(x @ u)
            step = v - (gain * float(u @ grad) / denom) * u
            d = d - step
            if float(np.max(np.abs(step))) < 1e-10:
                break
        out.append((float(probs[obs]), np.column_stack([d / 2.0, -d / 2.0]), gain))
    return out


def _cluster_loss_vector(g, w_model):
    probs = _softmax2(g["x"] @ w_model)
    loss = np.square(probs - g["onehot"]).sum(axis=1) / 2.0
    grp = g["groups"]
    if np.any(grp >= 0):
        ids = np.unique(grp[grp >= 0])
        return np.array([float(loss[grp == u].mean()) for u in ids])
    return loss


def _bernstein_eps(vals, log_term, range_max=1.0):
    n = len(vals)
    if n < 2:
        return float("inf")
    var = float(np.var(vals, ddof=1))
    return float(np.sqrt(2.0 * var * log_term / n) + 7.0 * range_max * log_term / (3.0 * (n - 1)))


def _eb_certificate_lcb(lam, dev_groups, w_current, branch_weights, log_term_eb):
    r0_lcb = []
    for g in dev_groups:
        r = float(np.square(_softmax2(g["x"] @ w_current) - g["onehot"]).sum(axis=1).mean() / 2.0)
        hw = _bernstein_eps(_cluster_loss_vector(g, w_current), log_term_eb)
        r0_lcb.append(max(0.0, r - hw))
    worst_ucb = -np.inf
    for w_branch in branch_weights:
        ub = []
        for g in dev_groups:
            r = float(np.square(_softmax2(g["x"] @ w_branch) - g["onehot"]).sum(axis=1).mean() / 2.0)
            hw = _bernstein_eps(_cluster_loss_vector(g, w_branch), log_term_eb)
            ub.append(min(1.0, r + hw))
        worst_ucb = max(worst_ucb, _rho(np.asarray(ub), lam))
    return float(_rho(np.asarray(r0_lcb), lam) - worst_ucb)


def _balanced_weights(y):
    y = np.asarray(y, dtype=int)
    pos = y == 1
    n1 = int(pos.sum())
    n0 = int(len(y) - n1)
    w = np.empty(len(y), dtype=float)
    if n1 > 0 and n0 > 0:
        w[pos] = 0.5 / n1
        w[~pos] = 0.5 / n0
    else:
        w[:] = 1.0 / max(len(y), 1)
    return w


def _risk_vector_balanced(w, dev_groups):
    out = []
    for g in dev_groups:
        probs = _softmax2(g["x"] @ w)
        loss = np.square(probs - g["onehot"]).sum(axis=1) / 2.0
        out.append(float(np.sum(_balanced_weights(g["y"]) * loss)))
    return np.array(out)


_GH_NODES, _GH_WEIGHTS = np.polynomial.hermite.hermgauss(5)
_GH_NODES = np.sqrt(2.0) * _GH_NODES
_GH_WEIGHTS = _GH_WEIGHTS / np.sqrt(np.pi)


def _posterior_risk_vector(dev_groups, delta, evecs, clipped, balanced=False):
    out = []
    for g in dev_groups:
        proj = g["x"] @ evecs
        var = np.sum((proj ** 2) / clipped[None, :], axis=1)
        z_mu = g["x"] @ delta
        z = z_mu[:, None] + np.sqrt(np.maximum(var, 0.0))[:, None] * _GH_NODES[None, :]
        p1 = _sigmoid(-z)
        loss = np.sum(((p1 - g["y"][:, None]) ** 2) * _GH_WEIGHTS[None, :], axis=1)
        if balanced:
            out.append(float(np.sum(_balanced_weights(g["y"]) * loss)))
        else:
            out.append(float(loss.mean()))
    return np.array(out)


def _posterior_ctx(dev_groups, eig, balanced=False):
    _, evecs, clipped = eig
    ctx = []
    for g in dev_groups:
        proj = g["x"] @ evecs
        var = np.sum((proj ** 2) / clipped[None, :], axis=1)
        ctx.append({
            "x": g["x"], "y": g["y"], "proj": proj, "v0": var,
            "wc": _balanced_weights(g["y"]) if balanced else None,
        })
    return ctx


def _posterior_branch_risk_approx(ctx, delta_b, q_cand, lev_cand, gain, balanced=False):
    denom = 1.0 + gain * lev_cand
    out = []
    for g in ctx:
        a = g["proj"] @ q_cand
        var = np.maximum(g["v0"] - gain * (a * a) / denom, 0.0)
        z_mu = g["x"] @ delta_b
        z = z_mu[:, None] + np.sqrt(var)[:, None] * _GH_NODES[None, :]
        p1 = _sigmoid(-z)
        loss = np.sum(((p1 - g["y"][:, None]) ** 2) * _GH_WEIGHTS[None, :], axis=1)
        if balanced:
            out.append(float(np.sum(g["wc"] * loss)))
        else:
            out.append(float(loss.mean()))
    return np.array(out)


# ---------------------------------------------------------------------------
# Phase 3 extension: RIVA-BR (balanced-risk Bayes acquisition).
# Endpoint-aligned posterior-predictive balanced 0-1 risk with two-stage
# full-pool Laplace screening and exact top-k branch re-ranking.
# Isolated from Original RIVA and all earlier RIVA variants.
# ---------------------------------------------------------------------------

BR_SCREEN_TOP = 8
BR_EXACT_TOP = 2
BR_DIRECT_SCREEN_TOP = 32
BR_DIRECT_EXACT_TOP = 4
BR_SOFTMAX_BETA = 25.0


def _brier_g1g2(mu, sd, y):
    z = mu[:, None] + sd[:, None] * _GH_NODES[None, :]
    s = _sigmoid(-z)
    q = s * (1.0 - s)
    diff = s - y[:, None]
    g1 = -2.0 * diff * q
    g2 = 2.0 * q * (q - diff * (2.0 * s - 1.0))
    return g1 @ _GH_WEIGHTS, g2 @ _GH_WEIGHTS


def _probit_g1g2(mu, sd, y):
    sy = np.where(y == 1, 1.0, -1.0)
    a = sy * mu / sd
    phi = np.exp(-0.5 * a * a) / np.sqrt(2.0 * np.pi)
    return phi * sy / sd, -a * phi / (sd * sd)


def _probit_risk_vector(dev_groups, delta, var, balanced=True):
    r = []
    for g in dev_groups:
        mu = g["x"] @ delta
        sd = np.sqrt(np.maximum(var, 1e-18))
        sy = np.where(g["y"] == 1, 1.0, -1.0)
        err = ndtr(sy * mu / sd)
        if balanced:
            r.append(float(np.sum(_balanced_weights(g["y"]) * err)))
        else:
            r.append(float(np.mean(err)))
    return np.array(r)


def _posterior_risk_vector_probit(dev_groups, delta, eig, balanced=True):
    _, evecs, clipped = eig
    var = []
    for g in dev_groups:
        proj = g["x"] @ evecs
        var.append(np.sum((proj ** 2) / clipped[None, :], axis=1))
    out = []
    for g, v in zip(dev_groups, var):
        mu = g["x"] @ delta
        sd = np.sqrt(np.maximum(v, 1e-18))
        sy = np.where(g["y"] == 1, 1.0, -1.0)
        err = ndtr(sy * mu / sd)
        if balanced:
            out.append(float(np.sum(_balanced_weights(g["y"]) * err)))
        else:
            out.append(float(np.mean(err)))
    return np.array(out)


def _posterior_branch_risk_probit(ctx, delta_b, q_cand, lev_cand, gain, balanced=True):
    denom = 1.0 + gain * lev_cand
    out = []
    for g in ctx:
        a = g["proj"] @ q_cand
        var = np.maximum(g["v0"] - gain * (a * a) / denom, 0.0)
        sd = np.sqrt(np.maximum(var, 1e-18))
        mu = g["x"] @ delta_b
        sy = np.where(g["y"] == 1, 1.0, -1.0)
        err = ndtr(sy * mu / sd)
        if balanced:
            out.append(float(np.sum(g["wc"] * err)))
        else:
            out.append(float(np.mean(err)))
    return np.array(out)


# ---------------------------------------------------------------------------
# Phase 4 isolated variants of RIVA-BR (Stage 3). Each variant adds exactly one
# objective-preserving component to riva_br_cheap and is selected by its own
# method name; existing variants are untouched.
#   riva_br_bal : class-balanced cross-entropy (decision-aligned) target matrix
#   riva_br_epi : k-NN density-gated gain (down-weight low-density artefacts)
#   riva_br_lse : smooth log-sum-exp minimax aggregation
#   riva_br_div : patient/slide group repulsion
# ---------------------------------------------------------------------------

_POOL_DENSITY_CACHE = {}


def _logsumexp_max(r, tau):
    r = np.asarray(r, dtype=float)
    if r.size <= 1:
        return float(r[0]) if r.size else 0.0
    m = float(np.max(r))
    return float(m + np.log(np.mean(np.exp(tau * (r - m)))) / tau)


def _rho_lse(r, lam, tau=BR_SOFTMAX_BETA):
    r = np.asarray(r, dtype=float)
    return float((1.0 - lam) * np.mean(r) + lam * _logsumexp_max(r, tau))


def _ce_loss_gh(mu, sd, y):
    z = mu[:, None] + sd[:, None] * _GH_NODES[None, :]
    loss = np.logaddexp(0.0, z) - y[:, None] * z
    return loss @ _GH_WEIGHTS


def _ce_g1g2(mu, sd, y):
    z = mu[:, None] + sd[:, None] * _GH_NODES[None, :]
    p = _sigmoid(z)
    g1 = (p - y[:, None]) @ _GH_WEIGHTS
    g2 = (p * (1.0 - p)) @ _GH_WEIGHTS
    return g1, g2


def _posterior_risk_vector_ce(dev_groups, delta, eig, balanced=True):
    _, evecs, clipped = eig
    out = []
    for g in dev_groups:
        proj = g["x"] @ evecs
        var = np.sum((proj ** 2) / clipped[None, :], axis=1)
        mu = g["x"] @ delta
        sd = np.sqrt(np.maximum(var, 1e-18))
        loss = _ce_loss_gh(mu, sd, g["y"])
        if balanced:
            out.append(float(np.sum(_balanced_weights(g["y"]) * loss)))
        else:
            out.append(float(np.mean(loss)))
    return np.array(out)


def _posterior_branch_risk_ce(ctx, delta_b, q_cand, lev_cand, gain, balanced=True):
    denom = 1.0 + gain * lev_cand
    out = []
    for g in ctx:
        a = g["proj"] @ q_cand
        var = np.maximum(g["v0"] - gain * (a * a) / denom, 0.0)
        mu = g["x"] @ delta_b
        sd = np.sqrt(np.maximum(var, 1e-18))
        loss = _ce_loss_gh(mu, sd, g["y"])
        if balanced:
            out.append(float(np.sum(g["wc"] * loss)))
        else:
            out.append(float(np.mean(loss)))
    return np.array(out)


def _pool_density_weights(x_pool):
    """Inverse k-NN radius weight relative to the dense core of the pool.

    Local density estimate f_i ~ 1 / d_i (5-NN radius); relative to the 90th
    percentile radius q90, w_i = min(1, q90 / d_i) in (0, 1]. Units cancel
    (scale invariant) and the 90% densest items receive full weight.
    """
    z = x_pool[:, :-1]
    key = (z.shape, float(np.sum(z)), float(z[0, 0]), float(z[-1, -1]))
    if key not in _POOL_DENSITY_CACHE:
        from sklearn.neighbors import NearestNeighbors
        nn = NearestNeighbors(n_neighbors=6, metric="euclidean").fit(z)
        d = nn.kneighbors(z)[0][:, -1]
        q90 = float(np.percentile(d, 90.0))
        _POOL_DENSITY_CACHE[key] = np.minimum(1.0, q90 / np.maximum(d, 1e-12))
    return _POOL_DENSITY_CACHE[key]


def _group_repulsion_weights(state, n_pool):
    """Patient/slide repulsion: weight = 1 / (1 + number of labelled items in the group)."""
    pg = getattr(state, "pool_group", None)
    if pg is None:
        return np.ones(n_pool, dtype=float)
    lab = np.flatnonzero(state.has)
    if lab.size == 0:
        return np.ones(n_pool, dtype=float)
    _, codes = np.unique(pg, return_inverse=True)
    counts = np.bincount(codes[lab])
    return 1.0 / (1.0 + counts[codes].astype(float))


def _choose_riva_br(method, cfg, x_pool, state, w, dev_groups, perm_pool,
                    eligible_mask, remaining, lam):
    variant = method[len("riva_br"):]
    no_repeat = variant in ("_nr", "_screen_nr")
    probit = variant in ("_probit",)
    unbal = variant in ("_unbal",)
    shortlist_mode = variant in ("_short",)
    loss_ce = variant in ("_bal",)
    smooth_max = variant in ("_lse",)
    density_gate = variant in ("_epi",)
    group_repulse = variant in ("_div",)
    direct_screen = variant in ("_screen", "_screen_nr", "_cheap",
                                "_bal", "_epi", "_lse", "_div", "_mc", "_cal", "_cal_v2")
    cheap_only = variant in ("_cheap", "_bal", "_epi", "_lse", "_div")
    calibrated = variant in ("_cal", "_cal_v2")
    v2 = variant == "_cal_v2"
    balanced = not unbal
    lik_cur = _active_lik(state)
    v2_cfg = cfg.get("features", {}).get("riva_v2", {}) if v2 else {}

    x_ev = x_pool[state.has]
    delta_hat, h_delta = _laplace_precision(x_ev, lik_cur[state.has], w, PENALTY)
    eig = _delta_eigen(h_delta, HESSIAN_DAMPING)
    _, evecs, clipped = eig
    inv = 1.0 / clipped
    sigma = (evecs * inv[None, :]) @ evecs.T

    rho_use = (lambda rv: _rho_lse(rv, lam)) if smooth_max else (lambda rv: _rho(rv, lam))
    post_ctx = _posterior_ctx(dev_groups, eig, balanced=balanced)
    if loss_ce:
        r0_vec = _posterior_risk_vector_ce(dev_groups, delta_hat, eig, balanced=balanced)
    elif probit:
        r0_vec = _posterior_risk_vector_probit(dev_groups, delta_hat, eig, balanced=balanced)
    else:
        r0_vec = _posterior_risk_vector(dev_groups, delta_hat, evecs, clipped, balanced=balanced)
    dens_w = _pool_density_weights(x_pool) if density_gate else None
    rep_w = _group_repulsion_weights(state, len(x_pool)) if group_repulse else None

    zt = BR_SOFTMAX_BETA * (r0_vec - np.max(r0_vec))
    ew = np.exp(zt)
    gw = ew / ew.sum()
    if v2:
        beta_w = float(v2_cfg.get("worst_domain_beta", 4.0))
        zd = beta_w * (r0_vec - np.max(r0_vec))
        dom_w = np.exp(zd)
        dom_w = dom_w / dom_w.sum()
        lam_v2 = float(lam)

        def rho_use(rv, _dw=dom_w, _lam=lam_v2):
            return float(_lam * float(_dw @ rv) + (1.0 - _lam) * float(np.mean(rv)))

        gw = dom_w
    r0 = rho_use(r0_vec)
    d = x_pool.shape[1]
    u = np.zeros(d)
    hmat = np.zeros((d, d))
    for gctx, wg in zip(post_ctx, gw):
        mu = gctx["x"] @ delta_hat
        var = gctx["v0"]
        sd = np.sqrt(np.maximum(var, 1e-18))
        if loss_ce:
            g1, g2 = _ce_g1g2(mu, sd, gctx["y"])
        elif probit:
            g1, g2 = _probit_g1g2(mu, sd, gctx["y"])
        else:
            g1, g2 = _brier_g1g2(mu, sd, gctx["y"])
        wc = gctx["wc"] if balanced else np.full(len(gctx["y"]), 1.0 / len(gctx["y"]))
        u += wg * (gctx["x"].T @ (wc * g1))
        hmat += wg * ((gctx["x"] * (wc * g2)[:, None]).T @ gctx["x"])

    xw = x_pool @ w
    q_old = _softmax2(xw + _safe_log(lik_cur))
    V = x_pool @ sigma
    lev = np.sum(V * x_pool, axis=1)
    lin = V @ u
    zm = V @ hmat
    quad = np.sum(zm * V, axis=1)

    sl = None
    if shortlist_mode:
        sl = set(_build_shortlist(cfg, q_old, state, perm_pool, eligible_mask))
    if v2:
        kappa_conf = float(v2_cfg.get("calibration_confidence_prior", 4.0))
        T_cal = _calibrated_trans_by_item(state, len(x_pool))
        T_score = _calibrated_effective_by_item(state, len(x_pool), kappa_conf)
        paired_only = bool(v2_cfg.get("paired_expert_only", True))
    elif calibrated:
        T_cal = _calibrated_trans_by_item(state, len(x_pool))
        T_score = T_cal
        paired_only = False
    else:
        T_cal = None
        T_score = None
        paired_only = False

    cand_idx, cand_ch, cand_cost, cand_red = [], [], [], []
    chans = ((0, state.ch["cheap"]),) if cheap_only else ((0, state.ch["cheap"]), (1, state.ch["reference"]))
    for channel, trans in chans:
        cost = float(state.ch["cost_cheap"] if channel == 0 else state.ch["cost_reference"])
        if cost > remaining + 1e-12:
            continue
        if channel == 0:
            ok = (state.n_cheap < state.ch["max_cheap"]) & eligible_mask
        else:
            ok = (~state.ref_done) & eligible_mask
            if paired_only:
                ok = ok & (state.n_cheap > 0)
        if no_repeat:
            ok = ok & ~state.has
        idx = np.flatnonzero(ok)
        if sl is not None:
            idx = np.array([i for i in idx if int(i) in sl], dtype=int)
        if len(idx) == 0:
            continue
        per_item = calibrated and channel == 0
        if per_item:
            T_idx = T_score[idx]
            probs = np.einsum("mk,mko->mo", q_old[idx], T_idx)
        else:
            T_idx = None
            probs = q_old[idx] @ trans
        e_alpha = np.zeros(len(idx))
        e_alpha2 = np.zeros(len(idx))
        e_c = np.zeros(len(idx))
        for obs in range(2):
            if probs[:, obs].max() <= 0:
                continue
            if per_item:
                upd = lik_cur[idx] * T_idx[:, :, obs]
            else:
                upd = lik_cur[idx] * trans[:, obs][None, :]
            mx = upd.max(axis=1, keepdims=True)
            valid = mx[:, 0] > 0
            upd = upd / np.where(mx > 0, mx, 1.0)
            with np.errstate(invalid="ignore"):
                qn = _softmax2(xw[idx] + _safe_log(upd))
            gain = np.where(valid, np.maximum(
                0.0, q_old[idx, 0] * q_old[idx, 1] - qn[:, 0] * qn[:, 1]), 0.0)
            denom = 1.0 + gain * lev[idx]
            alpha = np.where(valid, (q_old[idx, 0] - qn[:, 0]) / denom, 0.0)
            cterm = gain / denom
            p_o = np.where(valid, probs[:, obs], 0.0)
            e_alpha += p_o * alpha
            e_alpha2 += p_o * alpha * alpha
            e_c += p_o * cterm
        d_rho = -e_alpha * lin[idx] + 0.5 * (e_alpha2 - e_c) * quad[idx]
        red = -d_rho
        cand_idx.append(idx)
        cand_ch.append(np.full(len(idx), channel, dtype=int))
        cand_cost.append(np.full(len(idx), cost))
        cand_red.append(red)
    if not cand_idx:
        raise RuntimeError("no affordable action for RIVA-BR")
    idx_all = np.concatenate(cand_idx)
    ch_all = np.concatenate(cand_ch)
    cost_all = np.concatenate(cand_cost)
    red_all = np.concatenate(cand_red)
    flag = (red_all > 0).astype(float)
    val = np.where(red_all > 0, red_all / cost_all, red_all)
    if density_gate or group_repulse:
        wcand = np.ones(len(idx_all), dtype=float)
        if density_gate:
            wcand *= dens_w[idx_all]
        if group_repulse:
            wcand *= rep_w[idx_all]
        val = np.where(val > 0, val * wcand, val / np.maximum(wcand, 1e-12))
    screen_top = BR_DIRECT_SCREEN_TOP if direct_screen else BR_SCREEN_TOP
    order = np.lexsort((ch_all, idx_all, cost_all, -val, -flag))[:screen_top]

    prelim = []
    for k in order:
        item = int(idx_all[k])
        channel = int(ch_all[k])
        cost = float(cost_all[k])
        trans_item = T_score[item] if (calibrated and channel == 0) else None
        branches = _laplace_branch_approx(
            x_pool, state, w, item, channel, delta_hat, h_delta, eig, trans=trans_item)
        if not branches or max(g for _, _, g in branches) <= 0.0:
            continue
        proj_c = evecs.T @ x_pool[item]
        q_cand = proj_c * inv
        lev_cand = float(np.sum((proj_c ** 2) * inv))
        risks = []
        for p_b, w_b, g_b in branches:
            delta_b = w_b[:, 0] - w_b[:, 1]
            if loss_ce:
                rv = _posterior_branch_risk_ce(
                    post_ctx, delta_b, q_cand, lev_cand, g_b, balanced=balanced)
            elif probit:
                rv = _posterior_branch_risk_probit(
                    post_ctx, delta_b, q_cand, lev_cand, g_b, balanced=balanced)
            else:
                rv = _posterior_branch_risk_approx(
                    post_ctx, delta_b, q_cand, lev_cand, g_b, balanced=balanced)
            risks.append((p_b, rv))
        point = float(r0 - sum(p_b * rho_use(rv) for p_b, rv in risks))
        if density_gate:
            point = point * dens_w[item] if point > 0 else point / max(dens_w[item], 1e-12)
        if group_repulse:
            point = point * rep_w[item] if point > 0 else point / max(rep_w[item], 1e-12)
        prelim.append((item, channel, cost, point))
    if not prelim:
        j = int(order[0])
        return int(idx_all[j]), int(ch_all[j]), float(cost_all[j])
    prelim.sort(key=lambda a: (tuple(-v for v in _selection_rank(a[3], a[2], True)),
                               a[0], a[1]))
    ev_map = {int(j): lik_cur[j].copy() for j in np.flatnonzero(state.has)}
    exact_top = BR_DIRECT_EXACT_TOP if direct_screen else BR_EXACT_TOP
    exact = []
    for item, channel, cost, _ in prelim[:exact_top]:
        if calibrated and channel == 0:
            trans = T_score[item]
        else:
            trans = state.ch["cheap"] if channel == 0 else state.ch["reference"]
        branches = _exact_branch_posteriors(
            x_pool, ev_map, item, w, trans, PENALTY, need_eig=True)
        risks = []
        for p_b, w_b, delta_b, eig_b in branches:
            if loss_ce:
                rv = _posterior_risk_vector_ce(
                    dev_groups, delta_b, eig_b, balanced=balanced)
            elif probit:
                rv = _posterior_risk_vector_probit(dev_groups, delta_b, eig_b, balanced=balanced)
            else:
                rv = _posterior_risk_vector(dev_groups, delta_b, eig_b[1], eig_b[2],
                                            balanced=balanced)
            risks.append((p_b, rv))
        point = float(r0 - sum(p_b * rho_use(rv) for p_b, rv in risks))
        if density_gate:
            point = point * dens_w[item] if point > 0 else point / max(dens_w[item], 1e-12)
        if group_repulse:
            point = point * rep_w[item] if point > 0 else point / max(rep_w[item], 1e-12)
        exact.append((item, channel, cost, point))
    if not exact:
        raise RuntimeError("no exact branch for RIVA-BR")
    best = max(exact, key=lambda e: (tuple(_selection_rank(e[3], e[2], True)), -e[0], -e[1]))
    return best[0], best[1], best[2]


def _posterior_branch_risk_probit_proj(cache, delta_b, q_cand, lev_cand, gain):
    denom = 1.0 + gain * lev_cand
    out = []
    for g, proj, var0, mu0, sd0, sy, wc in cache:
        a = proj @ q_cand
        var = np.maximum(var0 - gain * (a * a) / denom, 0.0)
        sd = np.sqrt(np.maximum(var, 1e-18))
        mu = g["x"] @ delta_b
        out.append(float(np.sum(wc * ndtr(sy * mu / sd))))
    return np.array(out)


def _exact_branch_posteriors(x_pool, ev_map, item, w, trans, penalty, need_eig=False):
    channel = np.asarray(trans, dtype=float)
    prev = np.asarray(ev_map.get(item, np.ones(channel.shape[0])), dtype=float)
    posterior = _softmax2((x_pool[item] @ w + _safe_log(prev))[None, :])[0]
    probs = posterior @ channel
    indices = sorted(set(ev_map) | {item})
    out = []
    for obs in np.flatnonzero(probs > 0):
        upd = (prev / prev.max()) * channel[:, obs]
        upd = upd / upd.max()
        lik = np.stack([upd if j == item else ev_map[j] for j in indices])
        wb = _safe_fit_noisy(x_pool[indices], lik, penalty, start=w)
        delta_b = wb[:, 0] - wb[:, 1]
        eig_b = None
        if need_eig:
            _, h_b = _laplace_precision(x_pool[indices], lik, wb, penalty)
            eig_b = _delta_eigen(h_b, HESSIAN_DAMPING)
        out.append((float(probs[obs]), wb, delta_b, eig_b))
    return out


def _selection_rank(point, cost, safe):
    """Cost-normalised value for positive gains; plain value (cheapest tie-break) otherwise."""
    if safe:
        if point > 0:
            return (1.0, point / cost, -cost)
        return (0.0, point, -cost)
    return (0.0, point / cost, -cost)


def _desc_key(k):
    vals = k if isinstance(k, tuple) else (k,)
    return tuple(-v for v in vals)


def _build_shortlist(cfg, q_all, state, perm_pool, eligible_mask):
    f = cfg["features"]
    ent = _entropy(q_all)
    unlabeled = eligible_mask & ~state.has
    repeatable = eligible_mask & state.has
    order_un = np.flatnonzero(unlabeled)
    s_ent = order_un[np.lexsort((order_un, -ent[order_un]))][: int(f["shortlist_entropy"])]
    chosen = set(int(i) for i in s_ent)
    s_rand = []
    for i in perm_pool:
        if len(s_rand) >= int(f["shortlist_random"]):
            break
        if unlabeled[i] and int(i) not in chosen:
            s_rand.append(int(i))
            chosen.add(int(i))
    order_rep = np.flatnonzero(repeatable)
    s_obs = order_rep[np.lexsort((order_rep, -ent[order_rep]))][: int(f["shortlist_observed"])]
    return sorted(chosen | set(int(i) for i in s_obs))


def _action_table(state, items, remaining, no_repeat=False):
    acts = []
    for i in items:
        if no_repeat and state.has[i]:
            continue
        if state.n_cheap[i] < state.ch["max_cheap"] and state.ch["cost_cheap"] <= remaining + 1e-12:
            acts.append((int(i), 0, float(state.ch["cost_cheap"])))
        if not state.ref_done[i] and state.ch["cost_reference"] <= remaining + 1e-12:
            acts.append((int(i), 1, float(state.ch["cost_reference"])))
    return acts


def _fit_current(x_pool, state, start):
    idx = np.flatnonzero(state.has)
    return _safe_fit_noisy(x_pool[idx], _active_lik(state)[idx], PENALTY, start=start)


def _balanced_decision_weights(w, x_pool):
    """Prior-corrected decision rule aligned with balanced accuracy (threshold at empirical class prior)."""
    q = _softmax2(x_pool @ w)
    pi1 = float(np.clip(q[:, 1].mean(), 1e-3, 1.0 - 1e-3))
    out = np.array(w, dtype=float, copy=True)
    out[-1, 1] += math.log((1.0 - pi1) / pi1)
    return out


def _choose_eer(method, cfg, x_pool, state, w, dev_groups, perm_pool, eligible_mask, remaining,
                r0, lam, eps, cert_stats, name=None):
    if method.startswith("riva_br"):
        return _choose_riva_br(method, cfg, x_pool, state, w, dev_groups, perm_pool,
                               eligible_mask, remaining, lam)
    x_ev = x_pool[state.has]
    h = _hessian(x_ev, state.lik[state.has], w, PENALTY)
    h_inv, _, neg_frac = _spectral_inverse(h, HESSIAN_DAMPING)
    cert_stats["neg_hessian_frac_sum"] += neg_frac
    cert_stats["hessian_steps"] += 1
    q_all = _softmax2(x_pool @ w + _safe_log(state.lik))
    shortlist = _build_shortlist(cfg, q_all, state, perm_pool, eligible_mask)
    no_repeat = method in ("riva_no_repeat", "riva_cb_nr", "riva_pi_nr", "riva_cbpi_nr")
    base_variant = method[:-3] if method.endswith("_nr") else method
    variant = base_variant in ("riva_cb", "riva_pi", "riva_cbpi")
    use_balanced = base_variant in ("riva_cb", "riva_cbpi")
    use_post = base_variant in ("riva_pi", "riva_cbpi")
    laplace = method in ("riva_lap", "riva_lap_eb", "riva_cb", "riva_pi", "riva_cbpi",
                         "riva_cb_nr", "riva_pi_nr", "riva_cbpi_nr")
    safe = method in ("riva_safe", "riva_lap", "riva_lap_eb", "riva_cb", "riva_pi",
                      "riva_cbpi", "riva_cb_nr", "riva_pi_nr", "riva_cbpi_nr")
    kind = "riva" if method in ("riva", "riva_no_repeat", "riva_safe", "riva_lap",
                                "riva_lap_eb", "riva_cb", "riva_pi", "riva_cbpi",
                                "riva_cb_nr", "riva_pi_nr", "riva_cbpi_nr") else method
    if laplace:
        delta_hat, h_delta = _laplace_precision(x_ev, state.lik[state.has], w, PENALTY)
        eig = _delta_eigen(h_delta, HESSIAN_DAMPING)
    r0_use = r0
    if variant:
        if use_post:
            r0_use = _posterior_risk_vector(dev_groups, delta_hat, eig[1], eig[2],
                                            balanced=use_balanced)
        elif use_balanced:
            r0_use = _risk_vector_balanced(w, dev_groups)
    post_ctx = _posterior_ctx(dev_groups, eig, balanced=use_balanced) if (variant and use_post) else None
    actions = _action_table(state, shortlist, remaining, no_repeat=no_repeat)
    if not actions:
        raise RuntimeError("no affordable action in shortlist")
    log_term_eb = None
    if method == "riva_lap_eb" and name is not None:
        n_bounds_eb = int(max(cfg["datasets"][name]["budgets"])) * (RERANK_TOP * 2 + 1) * len(dev_groups)
        log_term_eb = float(np.log(2.0 * n_bounds_eb / CERT_DELTA))

    prelim = []
    for item, channel, cost in actions:
        trans = state.ch["cheap"] if channel == 0 else state.ch["reference"]
        if laplace:
            branches = _laplace_branch_approx(x_pool, state, w, item, channel,
                                              delta_hat, h_delta, eig)
            if not branches or max(g for _, _, g in branches) <= 0.0:
                continue
            if variant:
                if use_post:
                    x_cand = x_pool[item]
                    proj_c = eig[1].T @ x_cand
                    q_cand = proj_c / eig[2]
                    lev_cand = float(np.sum((proj_c ** 2) / eig[2]))
                    risks = [
                        (p, _posterior_branch_risk_approx(
                            post_ctx, w_b[:, 0] - w_b[:, 1], q_cand, lev_cand, g,
                            balanced=use_balanced))
                        for p, w_b, g in branches
                    ]
                elif use_balanced:
                    risks = [(p, _risk_vector_balanced(w_b, dev_groups))
                             for p, w_b, _ in branches]
                else:
                    risks = [(p, _risk_vector(w_b, dev_groups))
                             for p, w_b, _ in branches]
                point = _point_value("riva", lam, r0_use, risks)
            else:
                risks = [(p, _risk_vector(w_b, dev_groups)) for p, w_b, _ in branches]
                point = _point_value("riva", lam, r0, risks)
            lcb = -np.inf
        else:
            apx = _approx_branches(x_pool, state, w, item, channel, h_inv)
            risks = [(p, _risk_vector(w_apx, dev_groups)) for p, w_apx in apx]
            point = _point_value(kind, lam, r0, risks)
            lcb = _certificate_lcb(lam, r0, risks, eps) if method == "riva" else -np.inf
        prelim.append((item, channel, cost, trans, point, lcb))
    if not prelim:
        raise RuntimeError("no informative affordable action in shortlist")
    if method in ("riva", "riva_safe", "riva_lap", "riva_lap_eb",
                  "riva_cb", "riva_pi", "riva_cbpi",
                  "riva_cb_nr", "riva_pi_nr", "riva_cbpi_nr"):
        p_lcb = [x[5] / x[2] for x in prelim]
        has_pos = any(lcb > 0 for lcb in p_lcb)
        if method == "riva":
            key = p_lcb if has_pos else [x[4] / x[2] for x in prelim]
        else:
            key = p_lcb if has_pos else [_selection_rank(x[4], x[2], safe) for x in prelim]
    else:
        key = [x[4] / x[2] for x in prelim]
    top_idx = sorted(range(len(prelim)),
                     key=lambda k: (_desc_key(key[k]), prelim[k][0], prelim[k][1]))[:RERANK_TOP]

    ev_map = {int(j): state.lik[j].copy() for j in np.flatnonzero(state.has)}
    exact = []
    for k in top_idx:
        item, channel, cost, trans, _, _ = prelim[k]
        if laplace:
            if variant:
                branches = _exact_branch_posteriors(
                    x_pool, ev_map, item, w, trans, PENALTY, need_eig=use_post)
                risks = []
                for p_b, w_b, delta_b, eig_b in branches:
                    if use_post:
                        rv = _posterior_risk_vector(
                            dev_groups, delta_b, eig_b[1], eig_b[2], balanced=use_balanced)
                    elif use_balanced:
                        rv = _risk_vector_balanced(w_b, dev_groups)
                    else:
                        rv = _risk_vector(w_b, dev_groups)
                    risks.append((p_b, rv))
                point = _point_value("riva", lam, r0_use, risks)
            else:
                branches = _exact_branches(x_pool, ev_map, item, w, trans, PENALTY)
                risks = [(p, _risk_vector(w_b, dev_groups)) for p, w_b in branches]
                point = _point_value("riva", lam, r0, risks)
        else:
            risks = _exact_risks(x_pool, ev_map, item, w, trans, PENALTY, dev_groups)
            point = _point_value(kind, lam, r0, risks)
        lcb = -np.inf
        if method == "riva":
            lcb = _certificate_lcb(lam, r0, risks, eps)
        elif method == "riva_lap_eb" and log_term_eb is not None:
            lcb = _eb_certificate_lcb(lam, dev_groups, w, [wb for _, wb in branches],
                                      log_term_eb)
        exact.append((item, channel, cost, point, lcb))

    def _exact_key(e):
        if safe:
            return (_selection_rank(e[3], e[2], safe), -e[0], -e[1])
        return (e[3] / e[2], -e[0], -e[1])

    if method in ("riva", "riva_lap_eb"):
        feasible = [e for e in exact if e[4] > 0]
        if feasible:
            best = max(feasible, key=lambda e: (e[4] / e[2], -e[0], -e[1]))
            cert_stats["certified_steps"] += 1
            chosen = (best[0], best[1], best[2])
        else:
            best = max(exact, key=_exact_key)
            cert_stats["fallback_steps"] += 1
            chosen = (best[0], best[1], best[2])
    else:
        best = max(exact, key=_exact_key)
        chosen = (best[0], best[1], best[2])
    return chosen


def _badge_update(aux, x_pool, q_all, item):
    eye = np.eye(2)
    d_all = q_all - eye[np.argmax(q_all, axis=1)]
    di2 = np.sum(d_all ** 2, axis=1)
    dj = d_all[item]
    dj2 = float(np.sum(dj ** 2))
    xn = np.sum(x_pool ** 2, axis=1)
    dotx = x_pool @ x_pool[item]
    dotd = d_all @ dj
    dist2 = np.maximum(xn * di2 + xn[item] * dj2 - 2.0 * dotx * dotd, 0.0)
    aux["badge_min2"] = dist2 if aux["badge_min2"] is None else np.minimum(aux["badge_min2"], dist2)


def _bald_scores(cfg, state, x_pool, w, seed, step_idx):
    idx = np.flatnonzero(state.has)
    h = _hessian(x_pool[idx], state.lik[idx], w, PENALTY)
    _, h_sqrt_inv, _ = _spectral_inverse(h, HESSIAN_DAMPING)
    n_s = int(cfg["features"]["bald_samples"])
    rng = np.random.default_rng([int(seed), 880, int(step_idx), 0])
    z = rng.standard_normal((w.size, n_s))
    ws = w.ravel()[:, None] + h_sqrt_inv @ z
    log_lik = _safe_log(state.lik)
    q_sum = np.zeros((len(x_pool), 2))
    ent_sum = np.zeros(len(x_pool))
    for s in range(n_s):
        qs = _softmax2(x_pool @ ws[:, s].reshape(w.shape) + log_lik)
        q_sum += qs
        ent_sum += _entropy(qs)
    q_bar = q_sum / n_s
    return np.maximum(_entropy(q_bar) - ent_sum / n_s, 0.0)


def _choose_active_lab(cfg, state, x_pool, q_all, any_ok, cheap_ok, ref_ok, perm_pool, w):
    from cleanlab.multiannotator import get_active_learning_scores

    def _clip_probs(p):
        p = np.clip(p, 1e-6, 1.0)
        return p / p.sum(axis=1, keepdims=True)

    lab_items = np.flatnonzero(state.has)
    shortlist = _build_shortlist(cfg, q_all, state, perm_pool, any_ok)
    unl_short = [int(i) for i in shortlist if not state.has[i] and any_ok[i]]
    max_cheap = int(state.ch["max_cheap"])
    labels = np.full((len(lab_items), max_cheap + 1), np.nan)
    for r, i in enumerate(lab_items):
        i = int(i)
        hist = state.cheap_hist.get(i, [])
        for c, v in enumerate(hist):
            labels[r, c] = float(v)
        if i in state.ref_obs:
            labels[r, max_cheap] = float(state.ref_obs[i])
    try:
        if len(lab_items) == 0:
            raise ValueError("no labeled rows for ActiveLab")
        s_lab, s_unl = get_active_learning_scores(
            labels_multiannotator=labels,
            pred_probs=_clip_probs(q_all[lab_items]),
            pred_probs_unlabeled=_clip_probs(q_all[unl_short]) if unl_short else None,
        )
    except Exception:
        return _choose_score_action(
            _entropy(q_all), state, cheap_ok, ref_ok)
    best = None
    for r, i in enumerate(lab_items):
        i = int(i)
        for chn, ok, cost in ((0, cheap_ok[i], state.ch["cost_cheap"]), (1, ref_ok[i], state.ch["cost_reference"])):
            if ok:
                v = float(s_lab[r]) / cost
                if best is None or v < best[0]:
                    best = (v, i, chn, float(cost))
    if unl_short:
        for u, i in enumerate(unl_short):
            for chn, ok, cost in ((0, cheap_ok[i], state.ch["cost_cheap"]), (1, ref_ok[i], state.ch["cost_reference"])):
                if ok:
                    v = float(s_unl[u]) / cost
                    if best is None or v < best[0]:
                        best = (v, i, chn, float(cost))
    if best is None:
        raise RuntimeError("ActiveLab produced no affordable action")
    return best[1], best[2], best[3]


def _choose_score_action(score, state, cheap_ok, ref_ok):
    ch = state.ch
    n_pool = len(score)
    val_cheap = np.where(cheap_ok, score / ch["cost_cheap"], -np.inf)
    val_ref = np.where(ref_ok, score / ch["cost_reference"], -np.inf)
    both = np.concatenate([val_cheap, val_ref])
    k = int(np.argmax(both))
    if not np.isfinite(both[k]):
        raise RuntimeError("no affordable action")
    if k < n_pool:
        return int(k), 0, float(ch["cost_cheap"])
    return int(k - n_pool), 1, float(ch["cost_reference"])


def _expected_gain_by_channel(state, x_pool, w):
    prev = state.lik
    base = x_pool @ w
    log_prev = _safe_log(prev)
    qo = _softmax2(base + log_prev)
    out = {}
    for chn, trans in (("cheap", state.ch["cheap"]), ("reference", state.ch["reference"])):
        probs = qo @ trans
        eg = np.zeros(len(x_pool), dtype=float)
        for obs in (0, 1):
            upd = prev * trans[:, obs]
            valid = upd.sum(axis=1) > 0
            m = np.maximum(upd.max(axis=1, keepdims=True), 1e-300)
            safe_upd = np.where(valid[:, None], upd / m, prev)
            qn = _softmax2(base + _safe_log(safe_upd))
            g = np.maximum(0.0, qo[:, 0] * qo[:, 1] - qn[:, 0] * qn[:, 1])
            g = np.where(valid, g, 0.0)
            eg += probs[:, obs] * g
        out[chn] = eg
    return out


def _best_action_from_channel_scores(score_cheap, score_ref, state, cheap_ok, ref_ok):
    ch = state.ch
    best = None
    for score, ok, cost, chn in (
        (score_cheap, cheap_ok, float(ch["cost_cheap"]), 0),
        (score_ref, ref_ok, float(ch["cost_reference"]), 1),
    ):
        vals = np.where(ok, score / max(cost, 1e-12), -np.inf)
        k = int(np.argmax(vals))
        if np.isfinite(vals[k]) and (best is None or vals[k] > best[0]):
            best = (float(vals[k]), k, chn, cost)
    if best is None:
        raise RuntimeError("no affordable action")
    return int(best[1]), int(best[2]), float(best[3])


def _choose_bait(state, x_pool, w, q_all, cheap_ok, ref_ok):
    idx = np.flatnonzero(state.has)
    delta, h_delta = _laplace_precision(x_pool[idx], state.lik[idx], w, PENALTY)
    _, evecs, clipped = _delta_eigen(h_delta, HESSIAN_DAMPING)
    s_pool = q_all[:, 0] * q_all[:, 1]
    hd = (x_pool * s_pool[:, None]).T @ x_pool + 0.5 * PENALTY * np.eye(x_pool.shape[1])
    b_mat = evecs.T @ hd @ evecs
    inv = 1.0 / clipped
    m_mat = evecs @ (b_mat * inv[:, None] * inv[None, :]) @ evecs.T
    quad = np.maximum(np.sum((x_pool @ m_mat) * x_pool, axis=1), 0.0)
    lev = np.sum(((x_pool @ evecs) ** 2) * inv[None, :], axis=1)
    gains = _expected_gain_by_channel(state, x_pool, w)
    score_c = gains["cheap"] * quad / (1.0 + gains["cheap"] * lev)
    score_r = gains["reference"] * quad / (1.0 + gains["reference"] * lev)
    return _best_action_from_channel_scores(score_c, score_r, state, cheap_ok, ref_ok)


def _choose_epig(cfg, state, x_pool, w, q_all, dev_groups, seed, step_idx, cheap_ok, ref_ok):
    idx = np.flatnonzero(state.has)
    delta, h_delta = _laplace_precision(x_pool[idx], state.lik[idx], w, PENALTY)
    _, evecs, clipped = _delta_eigen(h_delta, HESSIAN_DAMPING)
    rng = np.random.default_rng([int(seed), 977, int(step_idx), 0])
    k_s = int(cfg["features"].get("epig_samples", 8))
    z = rng.standard_normal((len(delta), k_s))
    ds = delta[:, None] + (evecs * (1.0 / np.sqrt(clipped))[:, None]) @ z
    dev_x = np.vstack([g["x"] for g in dev_groups]) if dev_groups else x_pool
    t_n = int(min(cfg["features"].get("epig_targets", 16), len(dev_x)))
    t_idx = rng.choice(len(dev_x), t_n, replace=False)
    b = _sigmoid(-(dev_x[t_idx] @ ds))
    a = _sigmoid(-(x_pool @ ds))
    a0, a1 = 1.0 - a, a
    pa1 = np.mean(a1, axis=1)
    pa0 = 1.0 - pa1

    def _mi_from_obs_prob(obs1):
        o1 = obs1
        o0 = 1.0 - o1
        scores = np.zeros(len(x_pool), dtype=float)
        for t in range(t_n):
            b1 = b[t]
            b0 = 1.0 - b1
            j00 = np.mean(o0 * b0[None, :], axis=1)
            j01 = np.mean(o0 * b1[None, :], axis=1)
            j10 = np.mean(o1 * b0[None, :], axis=1)
            j11 = np.mean(o1 * b1[None, :], axis=1)
            pb1 = float(np.mean(b1))
            pb0 = 1.0 - pb1
            for j, pa, pb in ((j00, pa0, pb0), (j01, pa0, pb1),
                              (j10, pa1, pb0), (j11, pa1, pb1)):
                denom = np.maximum(pa * pb, 1e-15)
                scores += np.where(j > 1e-15, j * np.log(np.maximum(j, 1e-15) / denom), 0.0)
        return scores / max(t_n, 1)

    trans_c = state.ch["cheap"]
    trans_r = state.ch["reference"]
    obs1_c = a1 * trans_c[1, 1] + a0 * trans_c[0, 1]
    obs1_r = a1 * trans_r[1, 1] + a0 * trans_r[0, 1]
    score_c = _mi_from_obs_prob(obs1_c)
    score_r = _mi_from_obs_prob(obs1_r)
    return _best_action_from_channel_scores(score_c, score_r, state, cheap_ok, ref_ok)


_BASELINE_BASES = {"random", "domain_random", "entropy", "margin", "coreset", "badge",
                   "bald", "bald_laplace", "bait", "epig", "active_lab"}


def _parse_baseline_method(method):
    """Split a baseline name into (base_method, channel_policy)."""
    if method == "bait_channel":
        return "bait", None
    if method.endswith("_nc"):
        base = method[:-3]
        if base in ("entropy_routed", "active_lab"):
            return base, "nc"
    for suffix, policy in (("_cheap", "cheap"), ("_expert", "expert")):
        if method.endswith(suffix):
            base = method[: -len(suffix)]
            if base in _BASELINE_BASES:
                return ("bald_laplace" if base == "bald" else base), policy
    return method, None


def _expected_entropy_gain(q, trans):
    """Expected entropy reduction for per-item channel matrices trans (n, 2, 2)."""
    logq = np.log(np.clip(q, 1e-12, 1.0))
    h0 = _entropy(q)
    probs = np.einsum("nk,nko->no", q, trans)
    gain = np.zeros(len(q), dtype=float)
    for obs in (0, 1):
        T = np.clip(trans[:, :, obs], 1e-12, None)
        z = logq + np.log(T)
        z = z - np.max(z, axis=1, keepdims=True)
        pn = np.exp(z)
        pn = pn / pn.sum(axis=1, keepdims=True)
        gain += probs[:, obs] * (h0 - _entropy(pn))
    return gain


def _choose_entropy_routed_nc(state, x_pool, q_all, cheap_ok, ref_ok):
    """Noise-aware entropy routing: pick the action with max expected entropy gain per cost."""
    T_cal = _calibrated_trans_by_item(state, len(x_pool))
    eye = np.broadcast_to(np.eye(2), (len(x_pool), 2, 2))
    gain_cheap = _expected_entropy_gain(q_all, T_cal)
    gain_ref = _expected_entropy_gain(q_all, eye)
    val_cheap = np.where(cheap_ok, gain_cheap / float(state.ch["cost_cheap"]), -np.inf)
    val_ref = np.where(ref_ok, gain_ref / float(state.ch["cost_reference"]), -np.inf)
    both = np.concatenate([val_cheap, val_ref])
    k = int(np.argmax(both))
    if not np.isfinite(both[k]):
        raise RuntimeError("no affordable action")
    if k < len(x_pool):
        return k, 0, float(state.ch["cost_cheap"])
    return int(k - len(x_pool)), 1, float(state.ch["cost_reference"])


def _choose_entropy_routed(cfg, state, x_pool, q_all, cheap_ok, ref_ok):
    ent = _entropy(q_all)
    routed_cfg = cfg.get("features", {}).get("routed", {})
    thr_ent = float(routed_cfg.get("entropy_threshold", 0.60))
    thr_rel = float(routed_cfg.get("reliability_threshold", 0.60))
    reliable = _cheap_reliability(state)
    escalate = (ent >= thr_ent) | (reliable < thr_rel)
    desired = np.where(escalate, 1, 0)
    ok_mat = np.vstack([cheap_ok, ref_ok])
    rows = np.arange(len(ent))
    use_chn = np.where(ok_mat[desired, rows], desired, 1 - desired)
    ok = ok_mat[use_chn, rows]
    if not ok.any():
        raise RuntimeError("no affordable action")
    costs = np.where(use_chn == 1, state.ch["cost_reference"], state.ch["cost_cheap"])
    vals = np.where(ok, ent / costs, -np.inf)
    k = int(np.argmax(vals))
    chn = int(use_chn[k])
    return k, chn, float(state.ch["cost_cheap"] if chn == 0 else state.ch["cost_reference"])


def _choose_baseline(method, cfg, state, x_pool, z_pool, w, seed, step_idx,
                     pool_domain, inner_domains, perm_pool, aux, remaining, dev_groups=None):
    base_method, chan_policy = _parse_baseline_method(method)
    ch = state.ch
    cheap_ok = (state.n_cheap < ch["max_cheap"]) & (ch["cost_cheap"] <= remaining + 1e-12)
    ref_ok = (~state.ref_done) & (ch["cost_reference"] <= remaining + 1e-12)
    if chan_policy == "cheap":
        ref_ok = np.zeros_like(ref_ok)
    elif chan_policy == "expert":
        cheap_ok = np.zeros_like(cheap_ok)
    any_ok = cheap_ok | ref_ok
    if not any_ok.any():
        raise RuntimeError("no eligible items")
    n_pool = len(x_pool)
    if base_method == "random":
        rng = np.random.default_rng([int(seed), 811, int(step_idx), 0])
        idx = np.flatnonzero(any_ok)
        item = int(idx[rng.integers(len(idx))])
        chans = ([0] if cheap_ok[item] else []) + ([1] if ref_ok[item] else [])
        chn = int(chans[rng.integers(len(chans))])
        return item, chn, float(ch["cost_cheap"] if chn == 0 else ch["cost_reference"])
    if base_method == "domain_random":
        rng = np.random.default_rng([int(seed), 823, int(step_idx), 0])
        doms = [int(d) for d in inner_domains if np.any(any_ok & (pool_domain == int(d)))]
        if not doms:
            idx = np.flatnonzero(any_ok)
            item = int(idx[rng.integers(len(idx))])
        else:
            d = doms[int(rng.integers(len(doms)))]
            idx = np.flatnonzero(any_ok & (pool_domain == d))
            item = int(idx[rng.integers(len(idx))])
        chans = ([0] if cheap_ok[item] else []) + ([1] if ref_ok[item] else [])
        chn = int(chans[rng.integers(len(chans))])
        return item, chn, float(ch["cost_cheap"] if chn == 0 else ch["cost_reference"])
    q_all = None if base_method in ("coreset", "badge") else _softmax2(x_pool @ w + _safe_log(_active_lik(state)))
    if base_method == "entropy_routed":
        if chan_policy == "nc":
            return _choose_entropy_routed_nc(state, x_pool, q_all, cheap_ok, ref_ok)
        return _choose_entropy_routed(cfg, state, x_pool, q_all, cheap_ok, ref_ok)
    if base_method == "entropy":
        score = _entropy(q_all)
    elif base_method == "margin":
        score = 2.0 * np.minimum(q_all[:, 1], q_all[:, 0])
    elif base_method == "coreset":
        min2 = aux["coreset_min2"]
        score = np.sqrt(np.maximum(np.where(np.isfinite(min2), min2, 0.0), 0.0))
    elif base_method == "badge":
        min2 = aux["badge_min2"]
        score = np.zeros(n_pool) if min2 is None else np.sqrt(np.maximum(min2, 0.0))
    elif base_method == "bald_laplace":
        score = _bald_scores(cfg, state, x_pool, w, seed, step_idx)
    elif base_method == "active_lab":
        return _choose_active_lab(cfg, state, x_pool, q_all, any_ok, cheap_ok, ref_ok, perm_pool, w)
    elif base_method == "bait":
        return _choose_bait(state, x_pool, w, q_all, cheap_ok, ref_ok)
    elif base_method == "epig":
        return _choose_epig(cfg, state, x_pool, w, q_all, dev_groups, seed, step_idx,
                            cheap_ok, ref_ok)
    else:
        raise ValueError(f"unknown method {method}")
    return _choose_score_action(score, state, cheap_ok, ref_ok)


def _run_method(cfg, name, encoder, seed, method, base, res_dir):
    import time as _time
    started = _time.time()
    (man, x_pool, z_pool, dev_groups, outer_groups, channel, oracle, initial,
     targets, pool_domain, perm_pool, lam, eps, n_bounds, log_term, clusters) = base
    n_pool = len(x_pool)
    state = _State(channel, oracle, n_pool)
    state.pool_group = man["group"][np.flatnonzero(man["role"] == 0)].astype(int)
    state.pool_domain = np.asarray(pool_domain, dtype=int)
    acq_items, acq_channels, acq_obs, acq_costs = [], [], [], []
    spent = 0.0
    for i in initial:
        obs, cost = state.query(int(i), 0)
        spent += cost
        acq_items.append(int(i))
        acq_channels.append(0)
        acq_obs.append(int(obs))
        acq_costs.append(float(cost))
    if abs(spent - targets[0]) > 1e-9:
        raise ValueError(f"initial budget {spent} does not match first budget {targets[0]}")
    base_method, _ = _parse_baseline_method(method)
    noise_corrected = method in ("riva_br_cal_v2", "entropy_routed_nc", "active_lab_nc")
    model_free = base_method in ("random", "domain_random", "coreset")
    if method == "riva_br_cal_v2":
        v2 = cfg.get("features", {}).get("riva_v2", {})
        state.calib_prior_class = float(v2.get("calibration_prior_class", CAL_PRIOR_CLASS))
        state.calib_prior_domain = float(v2.get("calibration_prior_domain", CAL_PRIOR_DOMAIN))
    if noise_corrected:
        state.soft_calib = True
        state.fit_lik = _forward_likelihood(state, n_pool)
    w = None if model_free else _fit_current(x_pool, state, None)
    if noise_corrected and w is not None:
        state.calib_q = _softmax2(x_pool @ w)
    warm = w
    aux = {"coreset_min2": None, "badge_min2": None}
    if base_method == "coreset":
        min2 = np.full(n_pool, np.inf)
        for j in initial:
            min2 = np.minimum(min2, np.maximum(2.0 - 2.0 * (z_pool @ z_pool[int(j)]), 0.0))
        aux["coreset_min2"] = min2
    elif base_method == "badge":
        q0 = _softmax2(x_pool @ w + _safe_log(state.lik))
        for j in dict.fromkeys(int(i) for i in initial):
            _badge_update(aux, x_pool, q0, j)

    curves = []
    cert_stats = {"certified_steps": 0, "fallback_steps": 0, "neg_hessian_frac_sum": 0.0, "hessian_steps": 0}
    target_idx = 0
    step_idx = 0
    while target_idx < len(targets):
        if abs(spent - targets[target_idx]) < 1e-9:
            if w is None:
                w = _fit_current(x_pool, state, warm)
                warm = w
            w_eval = _balanced_decision_weights(w, x_pool) if method == "riva_br_cal_v2" else w
            curves.append({
                "budget": targets[target_idx],
                "spent": spent,
                "n_evidence_items": int(state.has.sum()),
                "n_cheap_votes": int(state.n_cheap.sum()),
                "n_reference": int(state.ref_done.sum()),
                "n_cal_pairs": int(sum(
                    1 for i, r in state.ref_obs.items() if state.cheap_hist.get(int(i)))),
                "dev": _metrics_for_groups(w_eval, dev_groups, lam),
                "outer": _metrics_for_groups(w_eval, outer_groups, lam),
                "dev_clusters": _cluster_stats(w_eval, dev_groups, lam),
                "outer_clusters": _cluster_stats(w_eval, outer_groups, lam),
                "certified_steps": cert_stats["certified_steps"],
                "fallback_steps": cert_stats["fallback_steps"],
            })
            target_idx += 1
            if target_idx >= len(targets):
                break
        remaining = targets[target_idx] - spent
        if remaining <= 0:
            raise RuntimeError("budget checkpoint overshoot")
        if method in ("eer_avg", "robust_eer", "riva", "riva_no_repeat",
                      "riva_safe", "riva_lap", "riva_lap_eb",
                      "riva_cb", "riva_pi", "riva_cbpi",
                      "riva_cb_nr", "riva_pi_nr", "riva_cbpi_nr",
                      "riva_br", "riva_br_nr", "riva_br_probit",
                      "riva_br_unbal", "riva_br_short",
                      "riva_br_screen", "riva_br_screen_nr", "riva_br_cheap",
                      "riva_br_bal", "riva_br_epi", "riva_br_lse", "riva_br_div",
                      "riva_br_mc", "riva_br_cal", "riva_br_cal_v2"):
            eligible = ((state.n_cheap < channel["max_cheap"]) | (~state.ref_done))
            r0 = _risk_vector(w, dev_groups)
            item, chn, cost = _choose_eer(
                method, cfg, x_pool, state, w, dev_groups, perm_pool, eligible,
                remaining, r0, lam, eps, cert_stats, name=name)
        else:
            item, chn, cost = _choose_baseline(
                method, cfg, state, x_pool, z_pool, w, seed, step_idx,
                pool_domain, list(cfg["datasets"][name]["inner_domains"]), perm_pool, aux,
                remaining, dev_groups=dev_groups)
        was_new = not bool(state.has[item])
        if method == "riva_br_cal" and int(chn) == 0:
            trans_cal = _calibrated_trans_for_item(state, int(item), n_pool)
            obs, cost = state.query(int(item), int(chn), trans=trans_cal)
        else:
            obs, cost = state.query(int(item), int(chn))
        spent += cost
        acq_items.append(int(item))
        acq_channels.append(int(chn))
        acq_obs.append(int(obs))
        acq_costs.append(float(cost))
        if noise_corrected:
            state.fit_lik = _forward_likelihood(state, n_pool)
        if model_free:
            w = None
        else:
            w = _fit_current(x_pool, state, w)
            if noise_corrected:
                state.calib_q = _softmax2(x_pool @ w)
        if was_new and base_method == "coreset":
            aux["coreset_min2"] = np.minimum(
                aux["coreset_min2"], np.maximum(2.0 - 2.0 * (z_pool @ z_pool[int(item)]), 0.0))
        elif was_new and base_method == "badge":
            q_now = _softmax2(x_pool @ w + _safe_log(state.lik))
            _badge_update(aux, x_pool, q_now, int(item))
        step_idx += 1

    payload = {
        "dataset": name,
        "encoder": encoder,
        "seed": int(seed),
        "method": method,
        "channel": {k: channel[k] for k in ("kind", "cheap_tpr", "cheap_tnr", "reference_tpr",
                                            "reference_tnr", "max_cheap", "cost_cheap",
                                            "cost_reference", "estimate_source")},
        "penalty": PENALTY,
        "lambda_worst": lam,
        "certificate": {
            "delta": CERT_DELTA, "n_declared_bounds": int(n_bounds), "log_term": log_term,
            "eps": eps.tolist(), "clusters": clusters,
            "certified_steps": cert_stats["certified_steps"],
            "fallback_steps": cert_stats["fallback_steps"],
            "hessian_steps": cert_stats["hessian_steps"],
            "mean_negative_hessian_fraction": (
                cert_stats["neg_hessian_frac_sum"] / cert_stats["hessian_steps"]
                if cert_stats["hessian_steps"] else None),
        },
        "initial_items": [int(i) for i in initial],
        "curves": curves,
        "wall_seconds": _time.time() - started,
    }
    json_path = res_dir / f"{name}__{encoder}__seed{seed}__{method}.json"
    npz_path = res_dir / f"{name}__{encoder}__seed{seed}__{method}.npz"
    with open(json_path, "w") as f:
        json.dump(payload, f, indent=1)
    np.savez(
        npz_path,
        acq_items=np.array(acq_items, dtype=np.int32),
        acq_channels=np.array(acq_channels, dtype=np.int8),
        acq_obs=np.array(acq_obs, dtype=np.int8),
        acq_costs=np.array(acq_costs, dtype=np.float32),
        acq_spent=np.cumsum(np.array(acq_costs, dtype=np.float64)).astype(np.float64),
    )
    return method, payload["wall_seconds"]


def _run_spec(cfg, name, encoder, seed, methods, force=False):
    wd = work_dir(cfg)
    res_dir = wd / "results"
    res_dir.mkdir(parents=True, exist_ok=True)
    pending = [m for m in methods
               if force or not (res_dir / f"{name}__{encoder}__seed{seed}__{m}.json").exists()
               or not (res_dir / f"{name}__{encoder}__seed{seed}__{m}.npz").exists()]
    if not pending:
        return []
    base_name = cfg["datasets"][name].get("base_dataset", name)
    man = dict(np.load(wd / "data" / base_name / "manifest.npz", allow_pickle=True))
    z_all = _load_experiment_features(cfg, name, encoder, man)
    x_all = np.column_stack([z_all, np.ones(len(z_all))])
    channel = _channel_info(cfg, name, man)
    ds_cfg = cfg["datasets"][name]
    lam = float(cfg["features"].get("lambda_worst", 1.0))
    pool_global = np.flatnonzero(man["role"] == 0)
    x_pool = x_all[pool_global]
    z_pool = z_all[pool_global]
    pool_domain = man["domain"][pool_global].astype(int)
    domains = _prepare_domains(cfg, name, man, x_all)
    dev_groups, outer_groups = domains["dev"], domains["outer"]
    eps, n_bounds, log_term, clusters = _certificate_eps(cfg, name, dev_groups)
    oracle = _Oracle(man, channel, seed)
    perm_pool = np.random.default_rng([int(seed), 17]).permutation(len(pool_global))
    initial = []
    for d in ds_cfg["inner_domains"]:
        idx = np.flatnonzero(pool_domain == int(d))
        rng = np.random.default_rng([int(seed), 5, int(d)])
        picks = idx[rng.permutation(len(idx))[: int(ds_cfg["initial_per_domain"])]]
        initial.extend(int(i) for i in picks)
    targets = [float(b) for b in ds_cfg["budgets"]]
    base = (man, x_pool, z_pool, dev_groups, outer_groups, channel, oracle, initial,
            targets, pool_domain, perm_pool, lam, eps, n_bounds, log_term, clusters)
    done = []
    for method in pending:
        done.append(_run_method(cfg, name, encoder, seed, method, base, res_dir))
    return done


def _spec_task(args):
    cfg, name, encoder, seed, methods, force = args
    t0 = time.time()
    out = _run_spec(cfg, name, encoder, seed, methods, force=force)
    return name, encoder, int(seed), [m for m, _ in out], time.time() - t0


def do_experiment(cfg, datasets=None, encoders=None, seeds=None, methods=None,
                  workers=1, force=False):
    ds_cfg = cfg["datasets"]
    datasets = list(datasets) if datasets else list(ds_cfg.keys())
    seeds = list(seeds) if seeds is not None else list(cfg["seeds"])
    methods = list(methods) if methods else list(cfg["methods"])
    tasks = []
    for name in datasets:
        encs = list(encoders) if encoders else list(ds_cfg[name]["encoders"])
        for enc in encs:
            for seed in seeds:
                for method in methods:
                    tasks.append((cfg, name, enc, int(seed), [method], bool(force)))
    if workers <= 1:
        for task in tasks:
            print("finished", _spec_task(task), flush=True)
        return
    import multiprocessing as mp
    with mp.get_context("spawn").Pool(workers) as pool:
        for res in pool.imap_unordered(_spec_task, tasks):
            print("finished", res, flush=True)


# ---------------------------------------------------------------------------
# deep-learning stage (MLP heads on frozen features; ResNet-18 end-to-end)
# ---------------------------------------------------------------------------

def _domain_index_sets(cfg, name, man):
    out = {}
    for key, role, doms in (("dev", 1, cfg["datasets"][name]["inner_domains"]),
                            ("outer", 2, cfg["datasets"][name]["outer_domains"])):
        groups = []
        for d in doms:
            idx = np.flatnonzero((man["role"] == role) & (man["domain"] == int(d)))
            if len(idx) == 0:
                continue
            y = man["label"][idx].astype(int)
            groups.append({"domain": int(d), "idx": idx, "y": y, "onehot": np.eye(2)[y]})
        out[key] = groups
    return out


def _evidence_at_budget(man, channel, acq_npz, target):
    pool_global = np.flatnonzero(man["role"] == 0)
    n_pool = len(pool_global)
    lik = np.ones((n_pool, 2), dtype=float)
    has = np.zeros(n_pool, dtype=bool)
    items = acq_npz["acq_items"]
    chans = acq_npz["acq_channels"]
    obs = acq_npz["acq_obs"]
    costs = acq_npz["acq_costs"]
    spent = 0.0
    for t in range(len(items)):
        if spent + float(costs[t]) > float(target) + 1e-9:
            break
        i = int(items[t])
        c = int(chans[t])
        v = int(obs[t])
        trans = channel["cheap"] if c == 0 else channel["reference"]
        new = lik[i] * trans[:, v]
        lik[i] = new / new.max()
        has[i] = True
        spent += float(costs[t])
    idx = np.flatnonzero(has)
    return pool_global[idx], lik[idx], spent


def _log_likelihood_tensor(lik_ev, device):
    import torch
    lik = torch.tensor(lik_ev, dtype=torch.float32, device=device)
    return torch.where(lik > 0, torch.log(lik.clamp_min(1e-30)),
                       torch.full_like(lik, float("-inf")))


def _marginal_loss(logits, loglik):
    import torch
    return (torch.logsumexp(logits, dim=1) - torch.logsumexp(logits + loglik, dim=1)).mean()


def _train_mlp_torch(z_ev, lik_ev, mcfg, seed, device):
    import torch
    import torch.nn as nn
    torch.manual_seed(int(seed))
    model = nn.Sequential(nn.Linear(z_ev.shape[1], int(mcfg["hidden"])), nn.ReLU(),
                          nn.Linear(int(mcfg["hidden"]), 2)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(mcfg["lr"]),
                           weight_decay=float(mcfg["weight_decay"]))
    x = torch.tensor(z_ev, dtype=torch.float32, device=device)
    loglik = _log_likelihood_tensor(lik_ev, device)
    for _ in range(int(mcfg["epochs"])):
        opt.zero_grad()
        loss = _marginal_loss(model(x), loglik)
        loss.backward()
        opt.step()
    model.eval()
    return model


def do_dl_mlp(cfg, datasets=None, encoders=None, seeds=None, methods=None, device="cpu", force=False):
    import torch
    mcfg = cfg["dl"]["mlp"]
    wd = work_dir(cfg)
    out_dir = wd / "results" / "dl_mlp"
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = list(datasets) if datasets else list(cfg["datasets"].keys())
    seeds = list(seeds) if seeds is not None else list(cfg["seeds"])
    methods = list(methods) if methods else list(cfg["methods"])
    lam = float(cfg["features"].get("lambda_worst", 1.0))
    for name in datasets:
        man = dict(np.load(wd / "data" / name / "manifest.npz", allow_pickle=True))
        channel = _channel_info(cfg, name, man)
        ds_groups = _domain_index_sets(cfg, name, man)
        budgets = [int(b) for b in cfg["datasets"][name]["budgets"]]
        encs = list(encoders) if encoders else list(cfg["datasets"][name]["encoders"])
        for enc in encs:
            if not (wd / "features" / f"{name}__{enc}.npy").exists():
                continue
            z_all = _load_experiment_features(cfg, name, enc, man)
            for seed in seeds:
                for method in methods:
                    npz_path = wd / "results" / f"{name}__{enc}__seed{seed}__{method}.npz"
                    out_path = out_dir / f"{name}__{enc}__seed{seed}__{method}.json"
                    if not npz_path.exists() or (out_path.exists() and not force):
                        continue
                    acq_npz = np.load(npz_path)
                    curves = []
                    for b in budgets:
                        g_idx, lik_ev, spent = _evidence_at_budget(man, channel, acq_npz, b)
                        if len(g_idx) == 0 or abs(spent - b) > 1e-6:
                            continue
                        model = _train_mlp_torch(z_all[g_idx], lik_ev, mcfg, seed, device)
                        with torch.no_grad():
                            def _probs(idx):
                                xx = torch.tensor(z_all[idx], dtype=torch.float32, device=device)
                                return torch.softmax(model(xx), dim=1).cpu().numpy()
                            dev_p = [_probs(g["idx"]) for g in ds_groups["dev"]]
                            outer_p = [_probs(g["idx"]) for g in ds_groups["outer"]]
                        curves.append({
                            "budget": b, "spent": spent,
                            "dev": _metrics_from_probs(ds_groups["dev"], dev_p, lam),
                            "outer": _metrics_from_probs(ds_groups["outer"], outer_p, lam),
                        })
                    with open(out_path, "w") as f:
                        json.dump({"dataset": name, "encoder": enc, "seed": int(seed),
                                   "method": method, "head": "mlp", "config": mcfg,
                                   "curves": curves}, f, indent=1)
                    print(f"[dl_mlp] {name}/{enc}/s{seed}/{method} done", flush=True)


def _prep_cnn_batch(images_u8, size, device):
    import torch
    import torch.nn.functional as F
    x = torch.from_numpy(np.ascontiguousarray(images_u8)).to(device).float()
    x = x.permute(0, 3, 1, 2) / 255.0
    if x.shape[-2] != size or x.shape[-1] != size:
        x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def _train_cnn_model(images_u8, lik_ev, ccfg, seed, device):
    import torch
    import torch.nn as nn
    import timm
    torch.manual_seed(int(seed))
    model = timm.create_model("resnet18", pretrained=True)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=float(ccfg["lr"]))
    x = _prep_cnn_batch(images_u8, int(ccfg["input_size"]), device)
    loglik = _log_likelihood_tensor(lik_ev, device)
    n = x.shape[0]
    bs = int(ccfg["batch_size"])
    rng = np.random.default_rng([int(seed), 4703])
    model.train()
    for _ in range(int(ccfg["epochs"])):
        perm = rng.permutation(n)
        for s in range(0, n, bs):
            b = torch.as_tensor(perm[s:s + bs], dtype=torch.long, device=device)
            logits = model(x[b])
            loss = _marginal_loss(logits, loglik[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def _predict_cnn(model, images_mmap, idx, size, device, batch=256):
    import torch
    probs = []
    with torch.no_grad():
        for s in range(0, len(idx), batch):
            x = _prep_cnn_batch(np.asarray(images_mmap[idx[s:s + batch]]), size, device)
            logits = model(x)
            probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def do_dl_cnn(cfg, datasets=None, seeds=None, methods=None, device="cpu", force=False):
    import torch
    ccfg = cfg["dl"]["cnn"]
    wd = work_dir(cfg)
    out_dir = wd / "results" / "dl_cnn"
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = list(datasets) if datasets else list(ccfg.get("datasets") or cfg["datasets"].keys())
    seeds = list(seeds) if seeds is not None else list(ccfg["seeds"])
    methods = list(methods) if methods else list(ccfg["methods"])
    lam = float(cfg["features"].get("lambda_worst", 1.0))
    size = int(ccfg["input_size"])
    for name in datasets:
        man = dict(np.load(wd / "data" / name / "manifest.npz", allow_pickle=True))
        channel = _channel_info(cfg, name, man)
        ds_groups = _domain_index_sets(cfg, name, man)
        budgets = [int(b) for b in cfg["datasets"][name]["budgets"]]
        enc = ccfg.get("encoder") or cfg["datasets"][name]["encoders"][0]
        images = np.load(wd / "data" / name / "images.npy", mmap_mode="r")
        eval_probs_cache = {}
        for seed in seeds:
            for method in methods:
                npz_path = wd / "results" / f"{name}__{enc}__seed{seed}__{method}.npz"
                out_path = out_dir / f"{name}__seed{seed}__{method}.json"
                if not npz_path.exists() or (out_path.exists() and not force):
                    continue
                acq_npz = np.load(npz_path)
                curves = []
                for b in budgets:
                    g_idx, lik_ev, spent = _evidence_at_budget(man, channel, acq_npz, b)
                    if len(g_idx) == 0 or abs(spent - b) > 1e-6:
                        continue
                    model = _train_cnn_model(np.asarray(images[g_idx]), lik_ev, ccfg, seed, device)
                    dev_p = [_predict_cnn(model, images, g["idx"], size, device) for g in ds_groups["dev"]]
                    outer_p = [_predict_cnn(model, images, g["idx"], size, device) for g in ds_groups["outer"]]
                    curves.append({
                        "budget": b, "spent": spent,
                        "dev": _metrics_from_probs(ds_groups["dev"], dev_p, lam),
                        "outer": _metrics_from_probs(ds_groups["outer"], outer_p, lam),
                    })
                    del model
                    if device.startswith("cuda"):
                        torch.cuda.empty_cache()
                with open(out_path, "w") as f:
                    json.dump({"dataset": name, "encoder": enc,
                               "seed": int(seed), "method": method, "head": "resnet18_e2e",
                               "config": ccfg, "curves": curves}, f, indent=1)
                print(f"[dl_cnn] {name}/s{seed}/{method} done", flush=True)


# ---------------------------------------------------------------------------
# summary stage
# ---------------------------------------------------------------------------

def _trapz(y, x):
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(np.asarray(y, dtype=float), np.asarray(x, dtype=float)))


def _curve_metric(curves, key_path):
    vals = []
    for c in curves:
        v = c
        for k in key_path:
            v = v[k]
        vals.append(float(v))
    return vals


def _aulc(curves, key_path):
    xs = [float(c["budget"]) for c in curves]
    ys = _curve_metric(curves, key_path)
    if len(xs) < 2:
        return float("nan")
    return _trapz(ys, xs) / (xs[-1] - xs[0])


def _load_results(res_dir, pattern="*__seed*__*.json"):
    out = {}
    for p in sorted(res_dir.glob(pattern)):
        with open(p) as f:
            payload = json.load(f)
        if "method" not in payload or "curves" not in payload:
            continue
        out[(payload["dataset"], payload["encoder"], payload["method"], int(payload["seed"]))] = payload
    return out


def do_summarize(cfg):
    from scipy import stats
    wd = work_dir(cfg)
    res_dir = wd / "results"
    lam = float(cfg["features"].get("lambda_worst", 1.0))

    exp = _load_results(res_dir)
    summary = {"experiment": {}, "dl_mlp": {}, "dl_cnn": {}, "certificate": {}}

    def _agg(records):
        # records: dict method -> {seed: payload}
        methods = sorted(records)
        out = {}
        for m in methods:
            payloads = records[m]
            seeds = sorted(payloads)
            budgets = [float(c["budget"]) for c in payloads[seeds[0]]["curves"]]
            curves_by_seed = {s: payloads[s]["curves"] for s in seeds}
            per_budget = []
            for i, b in enumerate(budgets):
                rec = {"budget": b, "n_seeds": len(seeds)}
                for name_path in (
                    ("dev", "brier_robust"), ("dev", "balanced_accuracy_worst"),
                    ("dev", "balanced_accuracy_mean"), ("dev", "brier_mean"),
                    ("outer", "brier_robust"), ("outer", "brier_mean"),
                    ("outer", "balanced_accuracy_worst"), ("outer", "balanced_accuracy_mean"),
                    ("outer", "auroc_worst"), ("outer", "auroc_mean"),
                ):
                    vals = [float(curves_by_seed[s][i][name_path[0]][name_path[1]]) for s in seeds]
                    rec["_".join(name_path) + "_mean"] = float(np.mean(vals))
                    rec["_".join(name_path) + "_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                per_budget.append(rec)
            aulc_metrics = {}
            for name_path in (
                ("outer", "balanced_accuracy_worst"), ("outer", "balanced_accuracy_mean"),
                ("outer", "brier_robust"), ("outer", "brier_mean"),
                ("outer", "auroc_mean"), ("dev", "brier_robust"),
                ("dev", "balanced_accuracy_worst"),
            ):
                vals = [_aulc(curves_by_seed[s], name_path) for s in seeds]
                aulc_metrics["aulc_" + "_".join(name_path)] = {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                    "per_seed": {str(s): float(v) for s, v in zip(seeds, vals)},
                }
            out[m] = {"per_budget": per_budget, "aulc": aulc_metrics, "seeds": [int(s) for s in seeds]}
        return out

    by_ds_enc = {}
    for (name, enc, method, seed), payload in exp.items():
        by_ds_enc.setdefault((name, enc), {}).setdefault(method, {})[seed] = payload
    for (name, enc), records in sorted(by_ds_enc.items()):
        agg = _agg(records)
        summary["experiment"][f"{name}__{enc}"] = agg
        for ref in ("riva", "riva_cbpi"):
            if ref not in records:
                continue
            contrasts = {}
            for other in sorted(records):
                if other == ref:
                    continue
                entry = {"reference": ref, "per_metric": {}}
                for name_path, higher_better in (
                    (("outer", "balanced_accuracy_worst"), True),
                    (("outer", "balanced_accuracy_mean"), True),
                    (("outer", "brier_robust"), False),
                    (("outer", "brier_mean"), False),
                    (("outer", "auroc_mean"), True),
                    (("dev", "brier_robust"), False),
                    (("dev", "balanced_accuracy_worst"), True),
                ):
                    key = "aulc_" + "_".join(name_path)
                    a = agg[ref]["aulc"][key]["per_seed"]
                    b = agg[other]["aulc"][key]["per_seed"]
                    common = sorted(set(a) & set(b), key=int)
                    if not common:
                        continue
                    diffs = [a[k] - b[k] if higher_better else b[k] - a[k] for k in common]  # >0 favours reference
                    mean_d = float(np.mean(diffs))
                    sd = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0
                    p = float(stats.ttest_1samp(diffs, 0.0).pvalue) if len(diffs) > 1 and sd > 0 else float("nan")
                    entry["per_metric"][key] = {
                        "mean_riva_minus_baseline_favourable": mean_d,
                        "std": sd,
                        "wins": int(sum(d > 0 for d in diffs)),
                        "n": len(diffs),
                        "paired_p": p,
                    }
                contrasts[other] = entry
            summary["experiment"][f"{name}__{enc}"][f"paired_contrasts_vs_{ref}"] = contrasts

    # certificate diagnostics
    cert = {}
    for (name, enc, method, seed), payload in sorted(exp.items()):
        c = payload.get("certificate", {})
        key = f"{name}__{enc}__{method}"
        d = cert.setdefault(key, {"certified_steps": 0, "fallback_steps": 0, "eps": c.get("eps"),
                                  "clusters": c.get("clusters"), "n_declared_bounds": c.get("n_declared_bounds"),
                                  "neg_hessian_fracs": []})
        d["certified_steps"] += int(c.get("certified_steps", 0))
        d["fallback_steps"] += int(c.get("fallback_steps", 0))
        if c.get("mean_negative_hessian_fraction") is not None:
            d["neg_hessian_fracs"].append(float(c["mean_negative_hessian_fraction"]))
    for d in cert.values():
        fr = d.pop("neg_hessian_fracs")
        d["mean_negative_hessian_fraction"] = float(np.mean(fr)) if fr else None
    summary["certificate"] = cert

    dl_mlp = _load_results(res_dir / "dl_mlp", pattern="*__seed*__*.json") if (res_dir / "dl_mlp").exists() else {}
    by_ds_enc = {}
    for (name, enc, method, seed), payload in dl_mlp.items():
        by_ds_enc.setdefault((name, enc), {}).setdefault(method, {})[seed] = payload
    for (name, enc), records in sorted(by_ds_enc.items()):
        summary["dl_mlp"][f"{name}__{enc}"] = _agg(records)

    dl_cnn = _load_results(res_dir / "dl_cnn", pattern="*__seed*__*.json") if (res_dir / "dl_cnn").exists() else {}
    by_ds = {}
    for (name, enc, method, seed), payload in dl_cnn.items():
        by_ds.setdefault(name, {}).setdefault(method, {})[seed] = payload
    for name, records in sorted(by_ds.items()):
        summary["dl_cnn"][name] = _agg(records)

    out_path = res_dir / "summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=1)
    print(f"[summarize] wrote {out_path}")
    for key, agg in summary["experiment"].items():
        print(f"\n=== {key} (AULC over budgets; seeds={len(next(iter(agg.values()))['seeds'])}) ===")
        header = f"{'method':16s} {'outer_bacc_worst':>18s} {'outer_brier':>12s} {'outer_bacc_mean':>16s} {'dev_brier':>10s}"
        print(header)
        rows = []
        for m, d in agg.items():
            if not isinstance(d, dict) or "aulc" not in d:
                continue
            a = d["aulc"]
            rows.append((m, a["aulc_outer_balanced_accuracy_worst"]["mean"],
                         a["aulc_outer_brier_robust"]["mean"],
                         a["aulc_outer_balanced_accuracy_mean"]["mean"],
                         a["aulc_dev_brier_robust"]["mean"]))
        for m, bw, br, bmean, db in sorted(rows, key=lambda r: -r[1]):
            print(f"{m:16s} {bw:18.4f} {br:12.4f} {bmean:16.4f} {db:10.4f}")
        contrasts = agg.get("paired_contrasts_vs_riva", {})
        if contrasts:
            print(f"{'vs riva (favourable>0)':24s} {'bacc_worst':>12s} {'p':>8s} {'brier_robust':>14s} {'p':>8s}")
            for m, d in sorted(contrasts.items()):
                pm = d["per_metric"]
                c1 = pm.get("aulc_outer_balanced_accuracy_worst", {})
                c2 = pm.get("aulc_outer_brier_robust", {})
                print(f"{m:24s} {c1.get('mean_riva_minus_baseline_favourable', float('nan')):12.4f} "
                      f"{c1.get('paired_p', float('nan')):8.3f} "
                      f"{c2.get('mean_riva_minus_baseline_favourable', float('nan')):14.4f} "
                      f"{c2.get('paired_p', float('nan')):8.3f}")
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_device(device):
    if device in (None, "auto"):
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["prepare", "extract", "experiment", "dl_mlp", "dl_cnn", "summarize"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "riva_pathology.json"))
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--encoders", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--methods", nargs="*")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.stage == "prepare":
        do_prepare(cfg, args.datasets or list(cfg["datasets"].keys()))
    elif args.stage == "extract":
        do_extract(cfg, args.datasets or list(cfg["datasets"].keys()), args.encoders,
                   _parse_device(args.device))
    elif args.stage == "experiment":
        do_experiment(cfg, args.datasets, args.encoders, args.seeds, args.methods,
                      workers=args.workers, force=args.force)
    elif args.stage == "dl_mlp":
        do_dl_mlp(cfg, args.datasets, args.encoders, args.seeds, args.methods,
                  _parse_device(args.device), force=args.force)
    elif args.stage == "dl_cnn":
        do_dl_cnn(cfg, args.datasets, args.seeds, args.methods,
                  _parse_device(args.device), force=args.force)
    elif args.stage == "summarize":
        do_summarize(cfg)


if __name__ == "__main__":
    main()
