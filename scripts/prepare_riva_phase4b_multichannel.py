"""Stage CrowdGleason (+SICAPv2 external outer) multi-channel manifests, images and features.

Sources (Zenodo record 14178894, CC BY 4.0, md5-verified):
- NormalizedPatches.zip  (CrowdGleason patches, 224x224)
- Annotations.zip        (train/val/test CSVs; marker1..7 trainee grades 0-3, MV, test 'ground truth')
- NormalizedSICAPv2.zip + NormalizedSICAPv2_Annotations.zip (external test set)

Manifest layout (roles follow scripts/run_riva_pathology.py):
- role 0 (pool, domain 0): CrowdGleason train  (oracle truth = majority vote MV>=1)
- role 1 (dev-eval, domain 0): CrowdGleason val (channel accuracy estimated here, per panel_votes)
- role 2 (outer, domain 0): CrowdGleason test  (oracle truth = expert 'ground truth')
- role 2 (outer, domain 1): SICAPv2 test       (oracle truth = G4|G5|G4C binary; strictly external)

Channels (panel_votes): cheap = one binarized trainee marker grade (>=1 -> tumour), sampled per
query; expert/reference = oracle truth (tpr=tnr=1) billed at reference.cost.
"""

import argparse
import hashlib
import io
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from time import perf_counter

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DL = REPO / "datasets" / "crowdgleason_dl"
WORK = REPO / "runs" / "riva_pathology_phase4b"
DATA_OUT = WORK / "data" / "crowdgleason"
NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

MARKERS = [f"marker{i}" for i in range(1, 8)]
MD5 = {
    "NormalizedPatches.zip": "74ebb5ceed5a8d8a0b0e2df960f7bd94",
    "Annotations.zip": "7dc40c923f77a251ae564977647938b1",
    "NormalizedSICAPv2.zip": "61be06796ede2d8c48f01b45b7306a16",
    "NormalizedSICAPv2_Annotations.zip": "0cbd85834d5ba72cdceb2d76066c1914",
}


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(name: str) -> None:
    p = DL / name
    got = md5_of(p)
    if got != MD5[name]:
        raise ValueError(f"md5 mismatch {name}: {got} != {MD5[name]}")
    print(f"[md5] {name} OK", flush=True)


def _xlsx_rows(zip_path: Path, member: str) -> list:
    with zipfile.ZipFile(zip_path) as z:
        inner = zipfile.ZipFile(io.BytesIO(z.read(member)))
    shared = []
    if "xl/sharedStrings.xml" in inner.namelist():
        sroot = ET.fromstring(inner.read("xl/sharedStrings.xml"))
        shared = ["".join(t.text or "" for t in si.iter(NS + "t")) for si in sroot.iter(NS + "si")]
    sheet = [n for n in inner.namelist() if re.match(r"xl/worksheets/sheet\d*\.xml", n)][0]
    root = ET.fromstring(inner.read(sheet))
    out = []
    for row in root.iter(NS + "row"):
        cells = {}
        for c in row:
            col = "".join(ch for ch in c.attrib["r"] if ch.isalpha())
            v = c.find(NS + "v")
            if v is None:
                isv = c.find(NS + "is")
                cells[col] = "".join(t.text or "" for t in isv.iter(NS + "t")) if isv is not None else None
            else:
                cells[col] = shared[int(v.text)] if c.attrib.get("t") == "s" else v.text
        cols = sorted(cells, key=lambda s: (len(s), s))
        out.append([cells.get(chr(64 + i + 1)) for i in range(len(cols))])
    return out


def wsi_group_cg(filename: str) -> str:
    return filename.rsplit("_row_", 1)[0]


def wsi_group_sicap(name: str) -> str:
    left = name.split("_xini")[0]
    return left.rsplit("_", 3)[0]


def group_id(wsi: str) -> int:
    digest = hashlib.blake2b(wsi.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & ((1 << 63) - 1)


def load_cg() -> dict:
    import pandas as pd
    out = {}
    with zipfile.ZipFile(DL / "Annotations.zip") as z:
        for split in ("train", "val", "test"):
            with z.open(f"{split}.csv") as fh:
                df = pd.read_csv(fh)
            votes = df[MARKERS].to_numpy(dtype=np.int8)
            bin_votes = np.where(votes < 0, -1, (votes >= 1).astype(np.int8))
            if split == "test":
                grade = df["ground truth"].to_numpy(dtype=np.int8)
            else:
                grade = df["MV"].to_numpy(dtype=np.int8)
            names = df["Patch filename"].to_numpy().astype(str)
            wsis = np.array([wsi_group_cg(n) for n in names], dtype=str)
            out[split] = {
                "names": names,
                "votes": bin_votes,
                "label": (grade >= 1).astype(np.int8),
                "group": np.array([group_id(w) for w in wsis], dtype=np.int64),
                "grade": grade,
                "wsi": wsis,
            }
    return out


def load_sicap() -> dict:
    rows = _xlsx_rows(DL / "NormalizedSICAPv2_Annotations.zip", "Test.xlsx")
    header = rows[0]
    assert header == ["image_name", "NC", "G3", "G4", "G5", "G4C"], header
    names, labels, groups, wsis = [], [], [], []
    for r in rows[1:]:
        name = r[0]
        onehot = [int(v) for v in r[1:6]]
        labels.append(1 if (onehot[2] or onehot[3] or onehot[4]) else 0)
        names.append(name)
        wsi = wsi_group_sicap(name)
        wsis.append(wsi)
        groups.append(group_id(wsi))
    votes = np.full((len(names), 7), -1, dtype=np.int8)
    return {
        "names": np.array(names, dtype=str),
        "votes": votes,
        "label": np.array(labels, dtype=np.int8),
        "group": np.array(groups, dtype=np.int64),
        "wsi": np.array(wsis, dtype=str),
    }


def build_order(cg: dict, sicap: dict) -> tuple:
    names, votes, labels, roles, domains, groups = [], [], [], [], [], []
    pool_dev_wsi = set(cg["train"]["wsi"].tolist()) | set(cg["val"]["wsi"].tolist())
    for split, role, dom in (("train", 0, 0), ("val", 1, 0), ("test", 2, 0)):
        d = cg[split]
        keep = np.ones(len(d["label"]), dtype=bool)
        if split == "test":
            keep = np.array([w not in pool_dev_wsi for w in d["wsi"].tolist()], dtype=bool)
            dropped_wsi = set(d["wsi"][~keep].tolist())
            print(f"[cg] outer test: dropped {int((~keep).sum())} patches from "
                  f"{len(dropped_wsi)} source-split WSIs also present in pool/dev", flush=True)
        names.extend(d["names"][keep].tolist())
        votes.append(d["votes"][keep])
        labels.append(d["label"][keep])
        n_keep = int(keep.sum())
        roles.extend([role] * n_keep)
        domains.extend([dom] * n_keep)
        groups.append(d["group"][keep])
    assert not (set(sicap["wsi"].tolist()) & pool_dev_wsi)
    assert not (set(sicap["wsi"].tolist()) & set(cg["test"]["wsi"].tolist()))
    names.extend(sicap["names"].tolist())
    votes.append(sicap["votes"])
    labels.append(sicap["label"])
    roles.extend([2] * len(sicap["label"]))
    domains.extend([1] * len(sicap["label"]))
    groups.append(sicap["group"])
    return (names, np.concatenate(votes), np.concatenate(labels),
            np.array(roles, dtype=np.int8), np.array(domains, dtype=np.int16),
            np.concatenate(groups).astype(np.int64))


_ZIPS: dict = {}
_FD = None
_OFF = 0
_ROW_BYTES = 224 * 224 * 3


def _decode_init(zip_names, out_path, data_offset):
    global _ZIPS, _FD, _OFF
    _ZIPS = {z: zipfile.ZipFile(DL / z) for z in zip_names}
    _FD = os.open(out_path, os.O_RDWR)
    _OFF = data_offset


def _decode_task(task):
    from PIL import Image
    zname, member, row = task
    im = Image.open(io.BytesIO(_ZIPS[zname].read(member)))
    im.draft("RGB", (224, 224))
    im = im.convert("RGB")
    if im.size != (224, 224):
        im = im.resize((224, 224))
    arr = np.ascontiguousarray(np.asarray(im, dtype=np.uint8))
    os.pwrite(_FD, arr.tobytes(), _OFF + row * _ROW_BYTES)
    return row


def _header_offset(path: Path, shape: tuple) -> int:
    header = {"descr": "|u1", "fortran_order": False, "shape": shape}
    buf = io.BytesIO()
    np.lib.format.write_array_header_1_0(buf, header)
    data = buf.getvalue()
    total = len(data) + int(np.prod(shape))
    if path.exists() and path.stat().st_size == total:
        with open(path, "rb") as f:
            if f.read(len(data)) == data:
                return len(data)
    with open(path, "wb") as f:
        f.write(data)
        f.truncate(total)
    return len(data)


def decode_images(names: list, out_path: Path) -> None:
    from multiprocessing import Pool
    n = len(names)
    tasks = []
    for zname in ("NormalizedPatches.zip", "NormalizedSICAPv2.zip"):
        with zipfile.ZipFile(DL / zname) as z:
            base = {}
            for m in z.namelist():
                if not m.lower().endswith(".jpg"):
                    continue
                key = Path(m).name
                base[key] = m
                base[key[: -len(".jpg")]] = m
            rows = [(i, nm) for i, nm in enumerate(names) if nm in base]
            print(f"[images] {zname}: {len(base) // 2} members, matching {len(rows)}", flush=True)
            tasks.extend((zname, base[nm], i) for i, nm in rows)
    if len(tasks) < n:
        raise FileNotFoundError(f"{n - len(tasks)} annotation rows without images")
    off = _header_offset(out_path, (n, 224, 224, 3))
    workers = max(1, int(os.environ.get("RIVA_STAGE_WORKERS", str(min(12, os.cpu_count() or 1)))))
    zip_names = ("NormalizedPatches.zip", "NormalizedSICAPv2.zip")
    done_file = out_path.with_suffix(".done")
    done_rows = set()
    if done_file.exists():
        done_rows = {int(x) for x in done_file.read_text().split()}
    pending = [t for t in tasks if t[2] not in done_rows]
    done = len(done_rows)
    print(f"[images] {done}/{n} already decoded, {len(pending)} to go", flush=True)
    if pending:
        with open(done_file, "a") as df:
            with Pool(workers, initializer=_decode_init, initargs=(zip_names, str(out_path), off)) as pool:
                next_print = (done // 4000 + 1) * 4000
                for row in pool.imap_unordered(_decode_task, pending, chunksize=32):
                    df.write(f"{row}\n")
                    done += 1
                    if done % 500 == 0 or done >= next_print:
                        df.flush()
                    if done >= next_print:
                        print(f"[images] {done}/{n} decoded", flush=True)
                        next_print = (done // 4000 + 1) * 4000
            df.flush()
    if done < n:
        raise FileNotFoundError(f"{n - done} annotation rows without images")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-md5", action="store_true")
    args = ap.parse_args()
    t0 = perf_counter()
    for n in MD5:
        if args.skip_md5:
            print(f"[md5] {n} skipped", flush=True)
        else:
            verify(n)
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    WORK.joinpath("features").mkdir(exist_ok=True)
    cg = load_cg()
    sicap = load_sicap()
    for split in ("train", "val", "test"):
        d = cg[split]
        print(f"[cg] {split}: n={len(d['label'])} pos={int(d['label'].sum())} "
              f"markers/patch={(d['votes'] >= 0).sum() / len(d['label']):.2f} wsi={len(set(d['group'].tolist()))}", flush=True)
    print(f"[sicap] test: n={len(sicap['label'])} pos={int(sicap['label'].sum())} "
          f"slides={len(set(sicap['group'].tolist()))}", flush=True)
    names, votes, labels, roles, domains, groups = build_order(cg, sicap)
    decode_images(list(names), DATA_OUT / "images.npy")
    man = {
        "item_id": np.array(names, dtype=np.str_),
        "role": roles,
        "domain": domains,
        "group": groups,
        "label": labels.astype(np.int8),
        "vote_count": np.array([(v >= 0).sum() for v in votes], dtype=np.int8),
        "votes": votes.astype(np.int8),
    }
    np.savez(DATA_OUT / "manifest.npz", **man)
    (DATA_OUT / "images.done").unlink(missing_ok=True)
    print(f"[stage] manifest rows={len(labels)} elapsed={perf_counter() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
