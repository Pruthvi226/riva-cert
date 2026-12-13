"""Verify training-only CAMELYON17 mirror shards and expand preserved patient roles."""

from hashlib import file_digest, sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
import torch
from torchvision.models import ResNet50_Weights, resnet50


ROOT = Path("runs/scaled/assets")
BASE = Path("checkpoints/recovered_cps_v2/restored/artifacts/camelyon17_development/manifest.parquet")
LABELS = Path("runs/information_risk_sources/camelyon17-development-labels.csv")
CHUNKS = Path("checkpoints/recovered_replay_v1/restored/artifacts/camelyon17_resnet50")
PIN = "d784d5344ba6c967f83f9f3d9b2f1e2a4d6eb78f"


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def main():
    import csv
    started = perf_counter()
    manifest = pq.read_table(BASE).to_pylist()
    manifest.sort(key=lambda r: r["sample_id"])
    with LABELS.open(newline="", encoding="utf-8") as source:
        labels = {r["sample_id"]: int(r["label"]) for r in csv.DictReader(source)}
    roles = {int(r["patient_id"]): (r["role"], r["hospital"]) for r in manifest}
    old_checksums = {r["checksum"]: r for r in manifest}
    old_slides = {(int(r["patient_id"]), int(r["slide_id"])) for r in manifest}
    original = {}
    for shard in sorted(CHUNKS.glob("*.npz")):
        with np.load(shard, allow_pickle=False) as f:
            original.update(zip(f["sample_ids"], f["features"], strict=True))
    shards = json.loads((ROOT/"camelyon-train-shards.json").read_bytes())
    chosen_shards = [s for s in shards if (p := ROOT/Path(s["path"]).name).exists() and p.stat().st_size == s["size"]]
    if len(chosen_shards) < 2:
        raise ValueError("Need at least two complete pinned training shards")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.hub.set_dir(str((ROOT/"torch").resolve()))
    torch.set_num_threads(1)
    weights = ResNet50_Weights.IMAGENET1K_V2
    model = resnet50(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    preprocess = weights.transforms()
    fields = ("image", "label", "center", "patient", "slide")
    encoded, accepted, overlap = [], set(), 0
    records = [(r["sample_id"], r["role"], r["hospital"], str(r["patient_id"]), labels[r["sample_id"]]) for r in manifest]
    for entry in chosen_shards:
        path = ROOT/Path(entry["path"]).name
        if "train-" not in path.name or digest(path) != entry["sha256"]:
            raise ValueError("An unverified shard was supplied")
        block, images = [], []
        with torch.inference_mode():
            for group in pq.ParquetFile(path).iter_batches(batch_size=256, columns=fields):
                batch = []
                for row in group.to_pylist():
                    patient, center = int(row["patient"]), int(row["center"])
                    if patient not in roles:
                        continue
                    role, hospital = roles[patient]
                    if (patient, int(row["slide"])) not in old_slides or center != hospital or center not in {0, 3, 4}:
                        raise ValueError("Mirror shard patient, slide or hospital disagrees with the original development manifest")
                    payload = row["image"]["bytes"]
                    token = sha256(payload).hexdigest()
                    y = int(row["label"])
                    if token in old_checksums:
                        old = old_checksums[token]
                        if old["role"] != role or labels[old["sample_id"]] != y:
                            raise ValueError("Existing official training patch disagrees with the mirror")
                        overlap += 1
                        continue
                    if token in accepted or role == "outcome":
                        continue
                    accepted.add(token)
                    with Image.open(BytesIO(payload)) as image:
                        batch.append(preprocess(image.convert("RGB")))
                    block.append((token, role, center, f"{patient:03}", y))
                if batch:
                    x = torch.stack(batch)
                    images.extend(model(chunk.to(device)).cpu().numpy() for chunk in x.split(64))
        if images:
            records.extend(block)
            encoded.extend(images)
        print(path.name, len(block), overlap, flush=True)
    if overlap < 20:
        raise ValueError("Insufficient exact identity matches to the official training subset")
    ids, role, domains, units, truth = map(np.asarray, zip(*records))
    x = np.concatenate([np.stack([original[r["sample_id"]] for r in manifest]), *encoded])
    dest = ROOT/"camelyon-expanded.npz"
    np.savez(dest, ids=ids, role=role, domains=domains.astype(int), units=units, truth=truth.astype(np.int8), features=x)
    results = dict(revision=PIN, shards=[s["sha256"] for s in chosen_shards], matched_original_pixels=overlap,
                   added_rows=len(accepted), role_counts={v: int((role==v).sum()) for v in np.unique(role)},
                   checksum=digest(dest), encoding_seconds=perf_counter()-started, device=device)
    dest.with_suffix(".json").write_text(json.dumps(results, indent=2)+"\n", encoding="utf-8")
    print(results, flush=True)


if __name__ == "__main__":
    main()
