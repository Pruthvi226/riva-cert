"""Cache label-blind known-mitosis patches with specimen-disjoint development roles."""

import argparse
import json
from pathlib import Path, PurePosixPath
from time import perf_counter
from zipfile import ZipFile

from PIL import Image
import numpy as np
import pandas as pd
import torch
from torchvision.models import ResNet50_Weights, resnet50

from prepare_cifar10n_channel import digest


FILES = {"train.csv": "73afb530b32854568e14262190d8544a",
         "train.zip": "c68b09c51dda154aef798e8df094b8dc"}


def assign_roles(frame):
    rng = np.random.default_rng(2025)
    roles = {}
    for _, group in frame.groupby("Tumor", sort=True):
        specimens = rng.permutation(sorted(group.filename.unique()))
        a, b = int(.6 * len(specimens)), int(.75 * len(specimens))
        for name, items in zip(("pool", "scoring", "outcome"), np.split(specimens, [a, b]), strict=True):
            roles.update(dict.fromkeys(items, name))
    return frame.filename.map(roles)


def check_parent(root, frame):
    source = root / "MIDOGpp.json"
    if digest(source, "md5") != "686c91bcabcc079a000a5be13cc2f542":
        raise ValueError("Parent MIDOG++ annotation checksum disagrees")
    parent = json.loads(source.read_text())
    identifiers = {row["id"]: row["file_name"] for row in parent["images"]}
    centers = set()
    for row in parent["annotations"]:
        if row["category_id"] == 1:
            left, top, right, bottom = row["bbox"]
            centers.add((identifiers[row["image_id"]], (left + right) / 2, (top + bottom) / 2))
    coordinates = set(frame[["filename", "coordinateX", "coordinateY"]].itertuples(index=False, name=None))
    result = {"known_mitosis_coordinates_matching_parent": len(coordinates & centers),
              "unique_training_coordinates": len(coordinates)}
    shard = root / "547.tiff"
    if shard.exists():
        if digest(shard, "md5") != "9784fe8eddf0fae921cf6183df2c3024":
            raise ValueError("Selected MIDOG++ specimen checksum disagrees")
        with Image.open(shard) as image:
            checked = [(x, y) for name, x, y in coordinates & centers if name == "547.tiff"]
            for x, y in checked:
                if not (0 <= x < image.width and 0 <= y < image.height):
                    raise ValueError("Matched parent coordinate outside the verified shard")
            result["checked_shard"] = {
                "filename": shard.name, "shape": [image.height, image.width],
                "matched_in_bounds": len(checked), "sha256": digest(shard)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("datasets/midog25_feasibility"))
    parser.add_argument("--parent", type=Path, default=Path("datasets/midogpp_feasibility"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/midog25_channel"))
    parser.add_argument("--device", default="cuda:1")
    args = parser.parse_args()
    started = perf_counter()
    for name, expected in FILES.items():
        if digest(args.source / name, "md5") != expected:
            raise ValueError(f"MIDOG 2025 checksum failed: {name}")
    frame = pd.read_csv(args.source / "train.csv")
    duplicates = frame.image_id.duplicated(keep=False)
    parent = check_parent(args.parent, frame)
    frame = frame.loc[~duplicates].reset_index(drop=True)
    if (frame.groupby("filename").Tumor.nunique().gt(1).any()
            or not frame[["expert1", "expert2", "majority"]].isin(["AMF", "NMF"]).all().all()):
        raise ValueError("Unverified specimen or panel categories")
    roles = assign_roles(frame)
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
    with ZipFile(args.source / "train.zip") as archive, torch.inference_mode():
        members = {}
        collisions = set()
        for member in archive.infolist():
            name = PurePosixPath(member.filename).name
            if name in members:
                collisions.add(name)
            members[name] = member
        if set(frame.image_id) & collisions or not set(frame.image_id).issubset(members):
            raise ValueError("Crops cannot be mapped uniquely to the published metadata")
        for indices in np.array_split(np.arange(len(frame)), 120):
            batch = []
            for key in frame.image_id.iloc[indices]:
                with archive.open(members[key]) as stream, Image.open(stream) as image:
                    batch.append(np.asarray(image.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR)))
            tensor = torch.from_numpy(np.stack(batch)).to(args.device).permute(0, 3, 1, 2).float() / 255
            features.append(model((tensor - mean) / sd).cpu().numpy())
    x = np.concatenate(features)
    cache = args.output / "features.npz"
    ids = frame.image_id.to_numpy(dtype=str)
    np.savez(cache, ids=ids, role=roles.to_numpy(dtype=str), domain=frame.Tumor.to_numpy(dtype=str),
             specimen=frame.filename.to_numpy(dtype=str), features=x)
    np.savez(restricted / "observations.npz", ids=ids, reference=(frame.majority == "AMF").to_numpy(),
             votes=(frame.expert1 == "AMF").to_numpy())
    published_model = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[-1]
    report = {
        "source": "10.5281/zenodo.15188326", "license": "CC-BY-NC-4.0", "source_md5": FILES,
        "dropped_duplicate_id_rows": int(duplicates.sum()), "parent": parent,
        "split_seed": 2025, "specimens_by_role": frame.assign(role=roles).groupby("role").filename.nunique().to_dict(),
        "crops": len(frame), "domains": len(frame.Tumor.unique()),
        "third_expert_missing": int(frame.expert3.isna().sum()),
        "task": "Atypical versus normal conditional on provided mitotic figure locations",
        "cache_sha256": digest(cache),
        "representation": "ImageNet ResNet-50 V2, 96px bilinear resize, no crop",
        "weights_sha256": digest(published_model), "device": torch.cuda.get_device_name(args.device)
        if args.device.startswith("cuda") else "CPU", "torch": str(torch.__version__),
        "elapsed_seconds": perf_counter() - started,
    }
    (args.output / "provenance.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
