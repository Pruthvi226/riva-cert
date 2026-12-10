"""Decode OfficeHome images and materialize label-free paths for the planner."""
import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import shutil
import tempfile
from zipfile import ZipFile

import pandas as pd
from PIL import Image

from dataset_paths import dataset_root
from download_domainbed import OFFICE_HOME_URL
from prepare_datasets import checksum

ROOT = dataset_root() / "officehome"
DOMAINS = {"Art", "Clipart", "Product", "Real World"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "OfficeHomeDataset_10072016.zip")
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/data_manifests"))
    args = parser.parse_args()
    archive, output = args.archive, args.output
    image_root = args.image_root or archive.parent
    image_root.mkdir(parents=True, exist_ok=True)
    release = image_root / "images"
    version = "archive-sha256:" + checksum(archive)
    labels, manifest = [], []
    classes_by_domain = {domain: set() for domain in DOMAINS}
    image_hashes = Counter()
    with ZipFile(archive) as zipped, tempfile.TemporaryDirectory(dir=image_root) as temporary:
        entries = [
            item for item in zipped.infolist()
            if PurePosixPath(item.filename).suffix.lower() in {".jpg", ".jpeg", ".png"}
            and len(PurePosixPath(item.filename).parts) == 4
            and PurePosixPath(item.filename).parts[0] == "OfficeHomeDataset_10072016"
        ]
        if not release.exists() and sum(item.file_size for item in entries) + 256 * 1024**2 > shutil.disk_usage(image_root).free:
            raise OSError("Insufficient disk for OfficeHome images")
        staged = Path(temporary) / "images"
        staged.mkdir()
        for item in entries:
            _, domain, label, filename = PurePosixPath(item.filename).parts
            classes_by_domain[domain].add(label)
            image_bytes = zipped.read(item)
            with Image.open(BytesIO(image_bytes)) as image:
                image.load()
            sample = hashlib.sha256(item.filename.encode()).hexdigest()
            name = sample + Path(filename).suffix.lower()
            digest = hashlib.sha256(image_bytes).hexdigest()
            if release.exists():
                if checksum(release / name) != digest:
                    raise ValueError("Existing image checksum mismatch")
            else:
                with (staged / name).open("xb") as image:
                    image.write(image_bytes)
            image_hashes[digest] += 1
            manifest.append({"sample_id": sample, "dataset_name": "officehome", "dataset_version": version,
                             "image_path": f"images/{name}", "domain_id": domain, "hospital_id": None,
                             "patient_id": None, "slide_id": None, "field_of_view_id": None,
                             "annotator_id": None, "annotation_fidelity": None, "annotation_cost": None,
                             "split": None, "source_url": OFFICE_HOME_URL, "checksum": digest})
            labels.append({"sample_id": sample, "label": label})
        if len(manifest) != 15588 or any(len(classes) != 65 for classes in classes_by_domain.values()):
            raise ValueError("OfficeHome counts differ from expected release")
        if not release.exists():
            staged.rename(release)
    output.mkdir(parents=True, exist_ok=True)
    (output / "restricted").mkdir(mode=0o700, exist_ok=True)
    pool = pd.DataFrame(manifest)
    pool.to_parquet(output / "officehome_manifest.parquet", index=False)
    taxonomy = sorted(classes_by_domain["Art"])
    if any(classes != set(taxonomy) for classes in classes_by_domain.values()):
        raise ValueError("OfficeHome domain taxonomies differ")
    (output / "officehome_classes.json").write_text(json.dumps(taxonomy, indent=2) + "\n")
    pd.DataFrame(labels).to_parquet(output / "restricted/officehome_labels.parquet", index=False)
    report = {"samples": len(manifest), "domain_counts": dict(Counter(row["domain_id"] for row in manifest)),
              "classes": len(classes_by_domain["Art"]), "bytes": archive.stat().st_size,
              "version": version, "duplicate_hash_groups": sum(n > 1 for n in image_hashes.values()),
              "cross_domain_duplicate_hash_groups": int(pool.groupby("checksum").domain_id.nunique().gt(1).sum())}
    (output / "officehome_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
