"""Encode checked DomainNet subsets and audit image overlap before training."""

from collections import defaultdict
from hashlib import sha256, file_digest
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageOps

from multidomain_data import ASSETS, ROOT, SPEC, domainnet_manifest, save_json


def fingerprint(image):
    grey = image.convert("L").resize((9,8), Image.Resampling.LANCZOS)
    a = np.asarray(grey)
    bits = np.packbits((a[:,1:] > a[:,:-1]).ravel())
    return int.from_bytes(bits), sha256(image.size[0].to_bytes(4,"big")+image.size[1].to_bytes(4,"big")
                                     +image.tobytes()).hexdigest()


def encode(domain, rows):
    import torch
    from torchvision.models import ResNet50_Weights, resnet50

    started = perf_counter()
    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.hub.set_dir(str((Path("runs/scaled/assets")/"torch").resolve()))
    weights = ResNet50_Weights.IMAGENET1K_V2
    encoder = resnet50(weights=weights)
    encoder.fc = torch.nn.Identity()
    encoder.eval().to(device)
    transform = weights.transforms()
    output, valid, perceptual, pixels = [], [], [], []
    pending = []
    unreadable = 0
    with ZipFile(ASSETS/f"domainnet-{domain}.zip") as archive, torch.inference_mode():
        for row in rows:
            with archive.open(row["path"]) as f:
                try:
                    with Image.open(BytesIO(f.read())) as original:
                        image = ImageOps.exif_transpose(original).convert("RGB")
                except OSError:
                    unreadable += 1
                    continue
            d, h = fingerprint(image)
            valid.append(row)
            perceptual.append(d)
            pixels.append(h)
            pending.append(transform(image))
            if len(pending) == 64:
                output.append(encoder(torch.stack(pending).to(device)).cpu().numpy())
                pending.clear()
        if pending:
            output.append(encoder(torch.stack(pending).to(device)).cpu().numpy())
    dest = ASSETS/f"domainnet-features-{domain}.npz"
    with dest.with_suffix(".part").open("wb") as f:
        np.savez(f, features=np.concatenate(output), ids=[r["path"] for r in valid], categories=[r["category"] for r in valid],
                 labels=[r["label"] for r in valid], roles=[r["role"] for r in valid],
                 dhash=np.asarray(perceptual,np.uint64), pixels=pixels)
    dest.with_suffix(".part").replace(dest)
    with dest.open("rb") as stream:
        digest = file_digest(stream,"sha256").hexdigest()
    weight_file = Path(torch.hub.get_dir())/"checkpoints/resnet50-11ad3fa6.pth"
    with weight_file.open("rb") as stream:
        weights_digest = file_digest(stream,"sha256").hexdigest()
    ledger = dict(domain=domain, rows=len(valid), unreadable=unreadable, seconds=perf_counter()-started,
                  sha256=digest, weights_sha256=weights_digest, device=str(device), torch=str(torch.__version__))
    save_json(dest.with_suffix(".json"), ledger)
    print(json.dumps(ledger),flush=True)


def merge(domains, cfg):
    arrays = defaultdict(list)
    transfer = []
    for domain in domains:
        path = ASSETS/f"domainnet-features-{domain}.npz"
        details = json.loads(path.with_suffix(".json").read_bytes())
        with path.open("rb") as stream:
            if file_digest(stream,"sha256").hexdigest() != details["sha256"]:
                raise ValueError("Unverified feature archive")
        transfer.append(details | json.loads((ASSETS/f"domainnet-{domain}-zip-index.json").read_bytes()))
        with np.load(path,allow_pickle=False) as data:
            for k in data.files:
                arrays[k].append(data[k])
            arrays["domains"].append(np.repeat(domain, len(data["ids"])))
    data = {k:np.concatenate(v) for k,v in arrays.items()}
    parent = list(range(len(data["ids"])))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i,j):
        a,b = find(i), find(j)
        parent[max(a,b)] = min(a,b)

    pixel_owner, hash_owner, buckets = {}, {}, defaultdict(list)
    for i,(pixel,value) in enumerate(zip(data["pixels"],data["dhash"],strict=True)):
        if pixel in pixel_owner:
            union(i,pixel_owner[pixel])
        pixel_owner[pixel] = i
        code = int(value)
        if code in hash_owner:
            union(i,hash_owner[code])
            continue
        # At distance at most 3, at least one of four 16-bit blocks is unchanged.
        for block in range(4):
            token = block, (code>>(16*block)) & 65535
            for other,j in buckets[token]:
                if (other^code).bit_count() <= 3:
                    union(i,j)
            buckets[token].append((code,i))
        hash_owner[code] = i
    clusters = defaultdict(list)
    for i in range(len(parent)):
        clusters[find(i)].append(i)
    excluded_role = excluded_label = cross_domain = 0
    selected = []
    for ids in clusters.values():
        roles, labels, group_domains = (np.unique(data[k][ids]) for k in ("roles","labels","domains"))
        cross_domain += len(group_domains)>1
        if len(roles)>1 or len(group_domains)>1:
            excluded_role += len(ids)
        elif len(labels)>1:
            excluded_label += len(ids)
        else:
            selected.append(ids[0])
    subset = {k:v[selected] for k,v in data.items() if k not in {"dhash","pixels","categories"}}
    support = {d: {role:[int(np.count_nonzero((subset["domains"]==d)&(subset["roles"]==role)&(subset["labels"]==y)))
                         for y in (0,1)] for role in ("pool","scoring","outcome")} for d in domains}
    if min(min(r["outcome"]) for r in support.values()) < cfg["min_dev_groups_per_class_domain"]:
        raise ValueError(f"Development outcome class support fell below the frozen gate: {support}")
    dest = ROOT/"domainnet-verified.npz"
    with dest.with_suffix(".part").open("wb") as f:
        np.savez(f,**subset)
    dest.with_suffix(".part").replace(dest)
    with dest.open("rb") as stream:
        digest = file_digest(stream,"sha256").hexdigest()
    save_json(ROOT/"domainnet-assets.json",dict(cache_sha256=digest, support=support, decoded=len(parent),
              admitted=len(selected), duplicate_clusters=sum(len(x)>1 for x in clusters.values()),
              exact_duplicate_rows=len(parent)-len(set(data["pixels"])), excluded_role_or_domain=excluded_role,
              excluded_label=excluded_label,cross_domain_clusters=cross_domain, encoding=transfer))


def stage_mirror(selected, domains):
    """Recover the missing selected paths from pinned complete training shards."""
    import pyarrow.parquet as pq
    from contextlib import ExitStack

    pin = "ee20570ae7a29c51571e55a9a17983f7625295d6"
    mirrors = ["37dfda4256254a53d58352ba6f3ea8a1ae24d13f3d39eb27a143b859f73b3e5a",
               "c5d86606a2fa7b1418895717803cfa7c3e7adad37454ee7b1ad44f1ec0eb3e15",
               "bb3dd680e02ac1cf539fb6d32959b096a06535892aa8c494e31378762f02613c"]
    wanted = {r["path"]:d for d in domains for r in selected[d]}
    found = set()
    counts = defaultdict(int)
    with ExitStack() as stack:
        outputs = {d:stack.enter_context(ZipFile(ASSETS/f"domainnet-{d}.mirror-part","w")) for d in domains}
        for i,digest in enumerate(mirrors):
            source = ASSETS/f"train-{i:05d}-of-00003.parquet"
            with source.open("rb") as stream:
                if file_digest(stream,"sha256").hexdigest() != digest:
                    raise ValueError(f"Fallback mirror checksum mismatch: {source.name}")
            parquet=pq.ParquetFile(source)
            for group in range(parquet.num_row_groups):
                paths=parquet.read_row_group(group,columns=["image_path"])["image_path"].to_pylist()
                matches=[(j,n) for j,n in enumerate(paths) if n in wanted and n not in found]
                if matches:
                    images=parquet.read_row_group(group,columns=["image"])["image"]
                    for j,name in matches:
                        if name in found:
                            continue
                        d=wanted[name]
                        outputs[d].writestr(name,images[j].as_py()["bytes"])
                        found.add(name)
                        counts[d]+=1
            print(source.name,dict(counts),flush=True)
    if found != set(wanted):
        raise ValueError(f"Training mirror misses {len(set(wanted)-found)} frozen paths")
    for d in domains:
        destination=ASSETS/f"domainnet-{d}-zip-index.json"
        save_json(destination,dict(source=f"https://huggingface.co/datasets/wltjr1007/DomainNet/tree/{pin}/data",
                                   training_sha256=mirrors, selected_members=counts[d],training_only=True))
        (ASSETS/f"domainnet-{d}.mirror-part").replace(ASSETS/f"domainnet-{d}.zip")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("domain")
    args = p.parse_args()
    cfg = json.loads(SPEC.read_bytes())
    selected,_ = domainnet_manifest(cfg)
    if args.domain == "merge":
        merge(cfg["domains"], cfg)
    elif args.domain == "stage-mirror":
        stage_mirror(selected, ["painting","real"])
    else:
        encode(args.domain,selected[args.domain])
