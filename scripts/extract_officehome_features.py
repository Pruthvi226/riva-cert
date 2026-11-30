"""Extract resumable, label-blind ImageNet ResNet-50 embeddings."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models import ResNet50_Weights, resnet50


class Images(Dataset):
    def __init__(self, records, root, transform):
        self.paths = [root / name for name in records.image_path]
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if min(args.batch_size, args.chunk_size) <= 0:
        parser.error("batch and chunk sizes must be positive")
    records = pd.read_parquet(args.manifest, columns=["sample_id", "image_path"])
    weights = ResNet50_Weights.IMAGENET1K_V2
    transform = weights.transforms()
    provenance = {
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "weights_url": weights.url,
        "weights_sha256": None,
        "transform": repr(transform),
        "chunk_size": args.chunk_size,
        "batch_size": args.batch_size,
        "dtype": "float32",
        "device": args.device,
        "hardware": torch.cuda.get_device_name(args.device) if args.device.startswith("cuda") else "CPU",
        "torch_version": str(torch.__version__),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    marker = args.output / "provenance.json"
    state = weights.get_state_dict(progress=True, check_hash=True)
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / weights.url.rsplit("/", 1)[-1]
    with checkpoint.open("rb") as source:
        provenance["weights_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    if marker.exists() and json.loads(marker.read_text()) != provenance:
        raise ValueError("Existing cache has different provenance")
    if not marker.exists():
        temporary = marker.with_suffix(".tmp")
        temporary.write_text(json.dumps(provenance, indent=2) + "\n")
        temporary.replace(marker)
    model = resnet50()
    model.load_state_dict(state)
    model.fc = torch.nn.Identity()
    model.eval().to(args.device)
    with torch.inference_mode():
        for start in range(0, len(records), args.chunk_size):
            batch = records.iloc[start:start + args.chunk_size]
            path = args.output / f"{start:08d}.npz"
            ids = batch.sample_id.to_numpy(dtype=str)
            if path.exists():
                with np.load(path) as cached:
                    features = cached["features"]
                    if (np.array_equal(cached["sample_ids"], ids)
                            and features.shape == (len(ids), 2048)
                            and features.dtype == np.float32 and np.isfinite(features).all()):
                        continue
            loader = DataLoader(Images(batch, args.image_root, transform), batch_size=args.batch_size,
                                num_workers=2, pin_memory=args.device.startswith("cuda"))
            features = np.concatenate([model(x.to(args.device, non_blocking=True)).cpu().numpy()
                                       for x in loader])
            if not np.isfinite(features).all():
                raise ValueError("Encoder produced non-finite features")
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as stream:
                np.savez(stream, sample_ids=ids, features=features)
            temporary.replace(path)
            print(f"{min(start + len(batch), len(records))}/{len(records)}", flush=True)


if __name__ == "__main__":
    main()
