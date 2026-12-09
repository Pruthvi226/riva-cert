"""Verify CIFAR-10N provenance and cache label-blind development image features."""

import argparse
import hashlib
import json
from pathlib import Path
import pickle
import tarfile
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torchvision.models import ResNet50_Weights, resnet50


SOURCE = "49df7d8a69e355470c77c1c2f2424916325a394b"
SHA256 = {
    "CIFAR-10_human.pt": "873e69c39cb9b5e97fb6bae2d60bb59b38a5cbc31d2b868f7903dcb2b9dd2310",
    "side_info_cifar10N.csv": "50fcbe619a003d0b804a20ece51447dcdb48978c60e1202371d08302b2e14351",
    "image_order_c10.npy": "db41bd6c919c154739e796d50ea811feffc77a8ab13a72639b9806cf708f1724",
}
TRAIN_MD5 = "c58f30108f718f92721af3b95e74349a"


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


class CIFARUnpickler(pickle.Unpickler):
    """Read the numeric data layout of the verified official archive."""

    def find_class(self, module, name):
        allowed = {
            ("numpy.core.multiarray", "_reconstruct"): np._core.multiarray._reconstruct,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unexpected CIFAR archive global {module}.{name}")
        return allowed[module, name]


def load_sources(root):
    for name, expected in SHA256.items():
        if digest(root / name) != expected:
            raise ValueError(f"Source fingerprint failed: {name}")
    archive = root / "cifar-10-python.tar.gz"
    if digest(archive, "md5") != TRAIN_MD5:
        raise ValueError("Official image checksum failed")
    data, labels = [], []
    with tarfile.open(archive, "r:gz") as source:
        for batch in range(1, 6):
            with source.extractfile(f"cifar-10-batches-py/data_batch_{batch}") as stream:
                row = CIFARUnpickler(stream, encoding="bytes").load()
            data.append(row[b"data"])
            labels.extend(row[b"labels"])
    safe = [
        (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
        np.ndarray, np.dtype, np.dtypes.Int64DType, np.dtypes.Int32DType,
    ]
    with torch.serialization.safe_globals(safe):
        annotations = torch.load(root / "CIFAR-10_human.pt", weights_only=True, map_location="cpu")
    labels = np.array(labels)
    if not np.array_equal(labels, annotations["clean_label"]):
        raise ValueError("CIFAR image order and CIFAR-10N reference order disagree")
    votes = np.stack([np.asarray(annotations[f"random_label{i}"]) for i in range(1, 4)], axis=1)
    order = np.load(root / "image_order_c10.npy", allow_pickle=False)
    workers = pd.read_csv(root / "side_info_cifar10N.csv")
    expected_batches = [f"{i}--{i+9}" for i in range(0, 50_000, 10)]
    worker_ids = workers[[f"Worker{i}-id" for i in range(1, 4)]].to_numpy()
    if (votes.shape != (50_000, 3) or not np.isin(votes, np.arange(10)).all()
            or not np.array_equal(np.sort(order), np.arange(50_000))
            or workers["Image-batch"].tolist() != expected_batches
            or not np.isfinite(worker_ids).all()):
        raise ValueError("Official vote or worker table structure failed validation")
    return np.concatenate(data), labels, votes, worker_ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("datasets/cifar10n"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/cifar10n_channel"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    start = perf_counter()
    images, labels, votes, workers = load_sources(args.source)
    selected = []
    seen = set()
    for index in np.random.default_rng(413).permutation(len(images)):
        checksum = hashlib.sha256(images[index]).digest()
        if checksum not in seen:
            selected.append(index)
            seen.add(checksum)
        if len(selected) == 8000:
            break
    selected = np.array(selected)
    role = np.repeat(["pool", "scoring", "outcome"], [4800, 1200, 2000])
    args.output.mkdir(parents=True, exist_ok=True)
    restricted = args.output / "restricted"
    restricted.mkdir(exist_ok=True)
    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval().to(args.device)
    mean = torch.tensor([.485, .456, .406], device=args.device)[None, :, None, None]
    sd = torch.tensor([.229, .224, .225], device=args.device)[None, :, None, None]
    features = []
    with torch.inference_mode():
        for batch in np.array_split(selected, 80):
            x = torch.from_numpy(images[batch].reshape(-1, 3, 32, 32)).to(args.device).float() / 255
            x = torch.nn.functional.interpolate(x, size=(96, 96), mode="bilinear", align_corners=False)
            features.append(model((x - mean) / sd).cpu().numpy())
    x = np.concatenate(features)
    cache = args.output / "features.npz"
    np.savez(cache, ids=selected, role=role, features=x)
    # Vehicle versus animal, fixed before the role split, with a pooled first vote channel.
    animal = [2, 3, 4, 5, 6, 7]
    np.savez(restricted / "observations.npz", ids=selected, reference=np.isin(labels[selected], animal),
             votes=np.isin(votes[selected], animal))
    published_model = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[-1]
    report = {
        "source_git_sha": SOURCE, "source_sha256": SHA256,
        "image_sha256": digest(args.source / "cifar-10-python.tar.gz"),
        "image_md5": TRAIN_MD5, "reference_order_matches": int(len(labels)),
        "worker_rows": len(workers), "worker_unique_ids": int(len(np.unique(workers))),
        "cache_sha256": digest(cache), "split_sha256": hashlib.sha256(selected.tobytes()).hexdigest(),
        "split_seed": 413, "task": "animal versus vehicle, first vote pooled over workers",
        "representation": "ImageNet ResNet-50 V2, 96px bilinear resize, no crop",
        "weights_sha256": digest(published_model), "device": torch.cuda.get_device_name(args.device)
        if args.device.startswith("cuda") else "CPU", "torch": str(torch.__version__),
        "elapsed_seconds": perf_counter() - start,
    }
    (args.output / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
