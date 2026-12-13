"""Inventory metadata columns without opening mirror images or outcome labels."""

import json
from pathlib import Path

import pyarrow.parquet as pq

from riva_cert.prototype import checksum


ASSETS = Path("runs/scaled/assets")


def local_training_groups():
    registry = json.loads((ASSETS/"camelyon-train-shards.json").read_bytes())
    shards, units = [], set()
    for spec in registry:
        file = ASSETS/Path(spec["path"]).name
        if not file.name.startswith("train-") or checksum(file) != spec["sha256"]:
            raise ValueError("Expected a verified training-only shard")
        table = pq.read_table(file, columns=["center", "patient", "slide"])
        values = set(zip(*(map(int, table[field].to_pylist()) for field in ("center", "patient", "slide")), strict=True))
        if {r[0] for r in values} - {0, 3, 4}:
            raise ValueError("Unexpected hospital in training metadata")
        units.update(values)
        shards.append(dict(file=file.name, sha256=spec["sha256"], rows=len(table), patient_slide_keys=len(values)))
    return shards, units
