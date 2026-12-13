"""Expand CIFAR-10N using only the five published training batches."""

from hashlib import file_digest, sha256
import json
from pathlib import Path
import tarfile
from time import perf_counter

import numpy as np
import torch
from torchvision.models import ResNet50_Weights, resnet50


ROOT = Path("runs/scaled/assets")
ARCHIVE = ROOT/"cifar-10-binary.tar.gz"
ANNOTATIONS = Path("runs/information_risk_sources/CIFAR-10_human.pt")
PREVIOUS = Path("runs/information_risk_sources/cifar10n-development-labels.npz")
CACHE = Path("checkpoints/recovered_cps_v2/restored/artifacts/cifar10n_channel/features.npz")


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return file_digest(stream, algorithm).hexdigest()


def main():
    tick = perf_counter()
    if digest(ARCHIVE, "md5") != "c32a1d4ab5d03f1284b67883e8d87530":
        raise ValueError("CIFAR binary archive differs from the publisher checksum")
    if digest(ANNOTATIONS) != "873e69c39cb9b5e97fb6bae2d60bb59b38a5cbc31d2b868f7903dcb2b9dd2310":
        raise ValueError("CIFAR-10N annotation provenance failed")
    with tarfile.open(ARCHIVE, "r:gz") as archive:
        full = np.concatenate([np.frombuffer(archive.extractfile(f"cifar-10-batches-bin/data_batch_{i}.bin").read(),
                                               np.uint8).reshape(10000, 3073) for i in range(1, 6)])
    with torch.serialization.safe_globals([(np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
                                           np.ndarray, np.dtype, np.dtypes.Int64DType, np.dtypes.Int32DType]):
        labels = torch.load(ANNOTATIONS, map_location="cpu", weights_only=True)
    if not np.array_equal(full[:, 0], labels["clean_label"]):
        raise ValueError("CIFAR binary batches and human annotations differ in image ordering")
    animal = np.arange(2, 8)
    observations = np.column_stack([np.isin(labels[key], animal)
                                    for key in ("random_label1", "random_label2", "clean_label")]).astype(np.int8)
    old = np.load(CACHE, allow_pickle=False)
    ids = old["ids"]
    audit = np.load(PREVIOUS, allow_pickle=False)
    if not np.array_equal(ids, audit["ids"]) or not np.array_equal(observations[ids], np.column_stack(
            [audit[k] for k in ("first", "repeat", "truth")])):
        raise ValueError("Expansion would change the existing CIFAR replay responses")
    pictures = full[:, 1:]
    known = {sha256(pictures[i]).digest() for i in ids}
    fresh = []
    for i, row in enumerate(pictures):
        checksum = sha256(row).digest()
        if checksum not in known:
            fresh.append(i)
            known.add(checksum)
    new_ids = np.array(fresh)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(1)
    torch.hub.set_dir(str((ROOT/"torch").resolve()))
    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    sd = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
    blocks = [old["features"]]
    with torch.inference_mode():
        for offset in range(0, len(new_ids), 4096):
            batch_ids = new_ids[offset:offset+4096]
            checkpoint = ROOT/f"cifar-resnet-{offset:05}.npz"
            if checkpoint.exists():
                with np.load(checkpoint, allow_pickle=False) as block:
                    if not np.array_equal(block["ids"], batch_ids):
                        raise ValueError("Feature checkpoint IDs differ")
                    blocks.append(block["features"])
                    continue
            output = []
            for batch in range(0, len(batch_ids), 192):
                x = torch.from_numpy(pictures[batch_ids[batch:batch+192]].reshape(-1, 3, 32, 32))
                x = torch.nn.functional.interpolate(x.to(device).float()/255, (96, 96), mode="bilinear", align_corners=False)
                output.append(model((x-mean)/sd).cpu().numpy())
            encoded = np.concatenate(output)
            with checkpoint.with_suffix(".tmp").open("wb") as stream:
                np.savez(stream, ids=batch_ids, features=encoded)
            checkpoint.with_suffix(".tmp").replace(checkpoint)
            blocks.append(encoded)
            print(offset+len(batch_ids), len(new_ids), flush=True)
    all_ids = np.r_[ids, new_ids]
    role = np.r_[old["role"], np.repeat("pool", len(new_ids))]
    destination = ROOT/"cifar-expanded.npz"
    with destination.with_suffix(".tmp").open("wb") as stream:
        np.savez(stream, ids=all_ids, role=role, features=np.concatenate(blocks), responses=observations[all_ids])
    destination.with_suffix(".tmp").replace(destination)
    report = dict(rows=len(all_ids), pool=int((role=="pool").sum()), added=len(new_ids), device=device,
                  image_md5=digest(ARCHIVE, "md5"), annotations_sha256=digest(ANNOTATIONS),
                  cache_sha256=digest(destination), seconds=perf_counter()-tick, torch=str(torch.__version__),
                  weights_sha256=digest(ROOT/"torch/checkpoints/resnet50-11ad3fa6.pth"))
    (ROOT/"cifar-expanded.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(report, flush=True)


if __name__ == "__main__":
    main()
