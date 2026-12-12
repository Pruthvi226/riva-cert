"""Prepare the corrected NuCLS single-rater Kaggle mirror."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import tempfile
from zipfile import ZipFile

import pandas as pd
from PIL import Image

from dataset_paths import dataset_root

ROOT = dataset_root() / "nucls-single"
MIRROR = "https://www.kaggle.com/datasets/andreacamilloni/nucls-single-rater"
FOV = re.compile(r"(?P<slide>TCGA-(?P<site>[A-Z0-9]+)-[A-Z0-9]+-DX\d+)_id-[a-f0-9]+_left-.*")
CLASS_MAP = {"tumor_any": "tumor", "nonTIL_stromal": "stromal", "sTIL": "sTIL"}


def checksum(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def extract(archive: Path, destination: Path) -> None:
    with ZipFile(archive) as files:
        entries = files.infolist()
        seen = set()
        for entry in entries:
            name = entry.orig_filename
            path = PurePosixPath(name)
            if (path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name or "\0" in name
                    or path in seen or stat.S_ISLNK(entry.external_attr >> 16)):
                raise ValueError(f"Unsafe or duplicate ZIP member: {name}")
            seen.add(path)
        if sum(entry.file_size for entry in entries) + 256 * 1024**2 > shutil.disk_usage(destination.parent).free:
            raise OSError("Insufficient disk for extraction and verification")
        with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
            stage = Path(temporary) / "release"
            files.extractall(stage)
            stage.rename(destination)


def inspect(root: Path, archive: Path, reference: Path, output: Path) -> dict:
    base = root / "NuCLS" / "single rater"
    images = {path.stem: path for path in (base / "rgb").glob("*.png")}
    masks = {path.stem: path for path in (base / "mask").glob("*.png")}
    annotations = {path.stem: path for path in (base / "csv").glob("*.csv")}
    if images.keys() != masks.keys() or images.keys() != annotations.keys() or len(images) != 1744:
        raise ValueError("Unexpected corrected single-rater FOV coverage")
    metadata = []
    labels = []
    splits = sorted((base / "train_test_splits").glob("*.csv"))
    version = "archive-sha256:" + checksum(archive)
    hashes = Counter()
    patients = set()
    quality = Counter()
    for fov, image in sorted(images.items()):
        match = FOV.fullmatch(fov)
        if not match:
            raise ValueError("Unrecognized TCGA FOV identifier")
        slide = match["slide"]
        patient = slide.rsplit("-", 1)[0]
        patients.add(patient)
        with Image.open(image) as rgb, Image.open(masks[fov]) as mask:
            rgb.load()
            mask.load()
            aligned = rgb.size == mask.size
            quality["mask_dimension_mismatches"] += int(not aligned)
            width, height = rgb.size
        digest = checksum(image)
        hashes[digest] += 1
        records = pd.read_csv(annotations[fov])
        for index, record in enumerate(records.itertuples(index=False)):
            sample = hashlib.sha256(f"{fov}:{index}".encode()).hexdigest()
            valid = record.xmin < record.xmax and record.ymin < record.ymax
            inside = 0 <= record.xmin and 0 <= record.ymin and record.xmax <= width and record.ymax <= height
            quality["invalid_boxes"] += int(not valid)
            quality["out_of_bounds_boxes"] += int(not inside)
            metadata.append({
                "sample_id": sample, "dataset_name": "nucls_single", "dataset_version": version,
                "image_path": str(image.relative_to(root)), "domain_id": match["site"],
                "hospital_id": None, "patient_id": patient, "slide_id": slide,
                "field_of_view_id": fov, "annotator_id": None, "annotation_fidelity": None,
                "annotation_cost": None, "split": None, "source_url": MIRROR, "checksum": digest,
                "xmin": record.xmin, "ymin": record.ymin, "xmax": record.xmax, "ymax": record.ymax,
                "image_width": width, "image_height": height,
                "crop_geometry_valid": bool(valid and inside), "mask_dimensions_match": aligned,
            })
            labels.append({"sample_id": sample, "label": record.main_classification,
                           "raw_classification": record.raw_classification,
                           "super_classification": record.super_classification,
                           "label_three_class": CLASS_MAP.get(record.super_classification)})
    manifest = pd.DataFrame(metadata)
    truth = pd.DataFrame(labels)
    if len(manifest) != 59485 or not manifest.sample_id.is_unique:
        raise ValueError("Unexpected corrected single-rater nucleus coverage")
    output.mkdir(parents=True, exist_ok=True)
    restricted = output / "restricted"
    restricted.mkdir(mode=0o700, exist_ok=True)
    for frame, path in [(manifest, output / "nucls_single_manifest.parquet"),
                        (truth, restricted / "nucls_single_labels.parquet")]:
        temporary = path.with_suffix(".tmp")
        frame.to_parquet(temporary, index=False)
        temporary.replace(path)
    anchors = pd.read_csv(reference)
    votes = anchors.filter(regex=r"^(SP|JP|NP)\.\d+$")
    if len(anchors) != 1358 or not anchors.anchor_id.is_unique or votes.empty:
        raise ValueError("Unexpected NuCLS evaluation reference schema")
    ref_patients = set()
    for fov in anchors.fovname.unique():
        found = re.search(r"TCGA-[A-Z0-9]+-[A-Z0-9]+", fov)
        if found:
            ref_patients.add(found.group())
    return {
        "nucls_single": {
            "version": version, "archive_bytes": archive.stat().st_size, "fovs": len(images),
            "samples": len(manifest), "sites": manifest.domain_id.nunique(), "patients": len(patients),
            "slides": manifest.slide_id.nunique(), "main_class_counts": truth.label.value_counts().to_dict(),
            "three_class_counts": truth.label_three_class.fillna("excluded").value_counts().to_dict(),
            "super_class_counts": truth.super_classification.value_counts().to_dict(),
            "duplicate_rgb_hash_groups": sum(count > 1 for count in hashes.values()),
            "author_split_files_preserved": len(splits),
            "geometry": dict(quality),
            "geometry_valid_crops": int(manifest.crop_geometry_valid.sum()),
        },
        "nucls_multi_reference": {
            "bytes": reference.stat().st_size, "sha256": checksum(reference), "anchors": len(anchors),
            "fovs": anchors.fovname.nunique(), "rater_columns": len(votes.columns),
            "populated_vote_cells": int(votes.notna().sum().sum()), "identified_patients": len(ref_patients),
            "patient_overlap_with_single": len(ref_patients & patients) if ref_patients else None,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=Path("artifacts/data_manifests"))
    args = parser.parse_args()
    archive = args.root / "nucls-single-rater.zip"
    root = args.root / "release"
    if not root.exists():
        extract(archive, root)
    reference = args.root.parent / "nucls-multi-reference" / "anchors.csv"
    report = inspect(root, archive, reference, args.output)
    report_file = args.output / "validation.json"
    report_file.write_text(json.dumps(report, indent=2) + "\n")
    print(report_file.read_text(), end="")


if __name__ == "__main__":
    main()
