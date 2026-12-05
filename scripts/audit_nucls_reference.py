"""Inventory public NuCLS multi-rater anchors without loading consensus labels."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
import re

import pandas as pd


RATER = re.compile(r"^(SP|JP|NP)\.\d+$")
STATUS = {"DidNotAnnotateFOV", "undetected", "unlabeled", ""}
CLASSES = {"tumor", "lymphocyte", "fibroblast", "plasma_cell", "vascular_endothelium",
           "macrophage", "apoptotic_body", "mitotic_figure", "neutrophil", "myoepithelium"}


def inventory(path):
    anchor_ids = {"anchor_id", "fovname"}
    table = pd.read_csv(path, usecols=lambda name: name in anchor_ids or RATER.fullmatch(name),
                        keep_default_na=False)
    votes = table.filter(regex=RATER)
    groups = table.fovname.str.extract(r"(TCGA-([A-Z0-9]+)-[A-Z0-9]+)")
    counts = votes.stack().value_counts()
    if (votes.empty or not table.anchor_id.is_unique or groups.isna().any().any()
            or not set(counts.index).issubset(STATUS | CLASSES)):
        raise ValueError("Unexpected NuCLS table, grouping or vote statuses")
    with path.open("rb") as source:
        digest = file_digest(source, "sha256").hexdigest()
    return {
        "bytes": path.stat().st_size, "sha256": digest, "anchors": len(table),
        "fovs": int(table.fovname.nunique()), "patients": int(groups[0].nunique()),
        "sites": int(groups[1].nunique()),
        "patients_per_site_distribution": {int(k): int(v)
                                           for k, v in groups.groupby(1)[0].nunique().value_counts().items()},
        "rater_columns": len(votes.columns), "raw_class_votes": sum(int(counts.get(label, 0)) for label in CLASSES),
        "rater_cell_status_counts": {str(name): int(count) for name, count in counts.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("anchors", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.anchors.resolve() == args.output.resolve():
        parser.error("Inventory output must differ from the source table")
    result = inventory(args.anchors)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
