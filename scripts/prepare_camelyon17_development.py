"""Extract a label-blind patient-grouped subset from official WILDS training hospitals."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np
import pandas as pd
from PIL import Image

from download_camelyon17 import SHA256, URL, verify


TRAINING_CENTERS = {0, 3, 4}
METADATA_COLUMNS = ["patient", "node", "x_coord", "y_coord", "slide", "center", "split"]


def archive_metadata(archive):
    with tarfile.open(archive, "r|gz") as bundle:
        for member in bundle:
            path = PurePosixPath(member.name)
            if member.isfile() and path.name == "metadata.csv" and len(path.parts) <= 2:
                return path.parent, bundle.extractfile(member).read()
    raise ValueError("WILDS metadata.csv is missing")


def subset(metadata, seed, patches_per_patient):
    data = pd.read_csv(BytesIO(metadata), usecols=METADATA_COLUMNS, dtype={"patient": str})
    development = data.loc[data.center.isin(TRAINING_CENTERS) & data.split.eq(0)].copy()
    if (set(development.center) != TRAINING_CENTERS or development[METADATA_COLUMNS].isna().any().any()
            or development.groupby("patient").center.nunique().gt(1).any()
            or development.groupby("slide").patient.nunique().gt(1).any()):
        raise ValueError("Unexpected official training hospitals or patient/slide correspondence")
    rng = np.random.default_rng(seed)
    sampled = []
    for _, hospital in development.groupby("center", sort=True):
        patients = rng.permutation(sorted(hospital.patient.unique()))
        reserved = max(len(patients) // 4, 2)
        if len(patients) - 2 * reserved < 2:
            raise ValueError("A training hospital cannot support disjoint patient groups")
        for role, group in [("scoring", patients[:reserved]),
                            ("outcome", patients[reserved:2 * reserved]),
                            ("pool", patients[2 * reserved:])]:
            for patient in group:
                instances = hospital.loc[hospital.patient == patient]
                choice = rng.choice(instances.index, min(len(instances), patches_per_patient), replace=False)
                sampled.append(instances.loc[choice].assign(role=role))
    result = pd.concat(sampled).sort_index()
    if not result.index.is_unique:
        raise ValueError("The subset repeats patches")
    return result


def extract_images(archive, prefix, records, image_root):
    requested = {}
    for row in records.itertuples(index=False):
        stem = f"patient_{row.patient}_node_{row.node}"
        name = f"patch_{stem}_x_{row.x_coord}_y_{row.y_coord}.png"
        source = prefix / "patches" / stem / name
        sample = hashlib.sha256(str(source).encode()).hexdigest()
        if source in requested:
            raise ValueError("Duplicate WILDS filename")
        requested[source] = sample
    image_root.mkdir(parents=True, exist_ok=True)
    checksums = {}
    with tarfile.open(archive, "r|gz") as bundle:
        for member in bundle:
            source = PurePosixPath(member.name)
            if source not in requested:
                continue
            if not member.isfile() or member.size > 256 * 1024:
                raise ValueError("Unexpected patch member")
            sample = requested.pop(source)
            payload = bundle.extractfile(member).read()
            with Image.open(BytesIO(payload)) as image:
                image.load()
                if image.size != (96, 96):
                    raise ValueError("WILDS patch dimensions differ from the official release")
            destination = image_root / f"{sample}.png"
            digest = hashlib.sha256(payload).hexdigest()
            if destination.exists():
                if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Existing patch checksum differs: {destination.name}")
            else:
                temporary = destination.with_suffix(".tmp")
                temporary.write_bytes(payload)
                temporary.replace(destination)
            checksums[source] = sample, digest
            if not requested:
                return checksums
    raise ValueError(f"Archive is missing {len(requested)} selected patches")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("datasets/wilds/camelyon17_v1.0.tar.gz"))
    parser.add_argument("--image-root", type=Path, default=Path("datasets/wilds/subset"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/camelyon17_development"))
    parser.add_argument("--patches-per-patient", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.patches_per_patient < 8:
        parser.error("Use at least eight patches per patient")
    verify(args.archive)
    prefix, metadata = archive_metadata(args.archive)
    chosen = subset(metadata, args.seed, args.patches_per_patient)
    images = extract_images(args.archive, prefix, chosen, args.image_root / "images")
    sample_ids = []
    checksums = []
    for row in chosen.itertuples(index=False):
        stem = f"patient_{row.patient}_node_{row.node}"
        source = prefix / "patches" / stem / f"patch_{stem}_x_{row.x_coord}_y_{row.y_coord}.png"
        sample_id, digest = images[source]
        sample_ids.append(sample_id)
        checksums.append(digest)

    selected_rows = set(chosen.index + 1)
    labels = pd.read_csv(BytesIO(metadata), usecols=["tumor"],
                         skiprows=lambda row: row != 0 and row not in selected_rows)
    if len(labels) != len(sample_ids) or not set(labels.tumor).issubset({0, 1}):
        raise ValueError("Invalid selected training-set labels")
    manifest = pd.DataFrame({
        "sample_id": sample_ids, "image_path": [f"images/{sample}.png" for sample in sample_ids],
        "patient_id": chosen.patient.to_numpy(), "slide_id": chosen.slide.to_numpy(),
        "hospital": chosen.center.to_numpy(), "role": chosen.role.to_numpy(), "checksum": checksums,
    })
    truth = pd.DataFrame({"sample_id": sample_ids, "label": labels.tumor})
    duplicate = manifest.groupby("checksum").patient_id.transform("nunique").gt(1)
    kept = manifest.loc[~duplicate].drop_duplicates("checksum")
    if set(kept.patient_id) != set(manifest.patient_id):
        raise ValueError("Exact duplicate removal erased an entire patient")
    removed = len(manifest) - len(kept)
    manifest = kept
    output = args.output
    restricted = output / "restricted"
    restricted.mkdir(mode=0o700, parents=True, exist_ok=True)
    manifest.to_parquet(output / "manifest.parquet", index=False)
    truth.loc[truth.sample_id.isin(manifest.sample_id)].to_parquet(restricted / "labels.parquet", index=False)
    report = {
        "source": URL, "source_sha256": SHA256, "seed": args.seed,
        "patches_per_patient_cap": args.patches_per_patient, "patients": int(manifest.patient_id.nunique()),
        "slides": int(manifest.slide_id.nunique()), "patches": len(manifest), "removed_exact_duplicates": removed,
        "strata": [
            {"hospital": int(hospital), "role": role, "patients": int(group.patient_id.nunique()),
             "slides": int(group.slide_id.nunique()), "patches": len(group)}
            for (hospital, role), group in manifest.groupby(["hospital", "role"])
        ],
    }
    (output / "subset.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
