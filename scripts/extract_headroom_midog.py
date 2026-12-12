"""Encode exactly the verified MIDOG development crops with a pinned local model."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch
from transformers import AutoModel


ARCHIVE_MD5 = "c68b09c51dda154aef798e8df094b8dc"
MODEL = "facebook/dinov2-small"
REVISION = "8c0210022ead0e9012784aecff426ff6613bf835"
MODEL_SHA256 = "ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1"
CONFIG_SHA256 = "1809f83e3bdb1609a501a610ad4a742f4fd8ae44d72ca4aa0df52d1f2ac8628d"


def digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    model_hash = digest(args.weights/"model.safetensors")
    if model_hash != MODEL_SHA256 or digest(args.weights/"config.json") != CONFIG_SHA256:
        raise ValueError("DINOv2 checkpoint checksum mismatch")
    if digest(args.archive, "md5") != ARCHIVE_MD5:
        raise ValueError("MIDOG training-image checksum mismatch")
    base = Path("checkpoints/recovered_cps_v2/restored")
    expected = json.loads((base/"runs/cps_development_2026_12_09/midog/midog25-42.json").read_bytes())
    archive = base/"artifacts/midog25_channel/features.npz"
    if digest(archive) != expected["provenance"]["cache_sha256"]:
        raise ValueError("MIDOG feature ID cache changed")
    with np.load(archive, allow_pickle=False) as frozen:
        ids = frozen["ids"]
    size = 112
    torch.set_num_threads(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    started = perf_counter()
    model = AutoModel.from_pretrained(args.weights, local_files_only=True).to(device).eval()
    mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
    std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]
    chunks = []
    with ZipFile(args.archive) as source, torch.inference_mode():
        candidates = {}
        for member in source.infolist():
            key = PurePosixPath(member.filename).name
            candidates[key] = None if key in candidates else member
        if any(candidates.get(i) is None for i in ids):
            raise ValueError("Archived images do not uniquely cover the frozen samples")
        width = 48
        for start in range(0, len(ids), width):
            batch = []
            for key in ids[start:start+width]:
                with source.open(candidates[key]) as stream, Image.open(stream) as image:
                    batch.append(np.array(image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)))
            v = torch.from_numpy(np.stack(batch)).to(device).permute(0, 3, 1, 2).float()/255
            v = model(pixel_values=(v-mean)/std).last_hidden_state[:, 0]
            chunks.append(v.float().cpu().numpy())
            if start % (width*48) == 0:
                print("dino", start, len(ids), flush=True)
    features = np.concatenate(chunks)
    np.savez(args.output, ids=ids, features=features)
    report = dict(model=MODEL, revision=REVISION, model_sha256=model_hash, config_sha256=CONFIG_SHA256,
                  image_archive_md5=ARCHIVE_MD5, preprocessing=f"direct RGB resize {size}px, CLS token",
                  rows=len(ids), width=features.shape[1], elapsed_seconds=perf_counter()-started, device=device)
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
