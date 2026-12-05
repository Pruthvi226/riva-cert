"""Compare independent dense and matrix-free Newton benchmark artifacts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def comparison(root):
    rows = []
    for dense_path in sorted(root.glob("*_newton.json"), key=lambda path: int(path.stem.split("_")[0])):
        dimension = int(dense_path.stem.split("_")[0])
        cg_path = root / f"{dimension}_newton_cg.json"
        dense, cg = (json.loads(path.read_text()) for path in (dense_path, cg_path))
        for key in ("source_run_sha256", "projected_dimension", "candidate_ids", "dense_hessian_bytes"):
            if dense[key] != cg[key]:
                raise ValueError(f"Benchmark mismatch in {key} at dimension {dimension}")
        with np.load(dense_path.with_suffix(".npz")) as a, np.load(cg_path.with_suffix(".npz")) as b:
            if a["weights"].shape != b["weights"].shape:
                raise ValueError("Newton branch-weight shapes differ")
            weight_error = float(np.max(np.abs(a["weights"] - b["weights"])))
        rows.append({
            "dimension": dimension, "candidates": dense["candidate_count"],
            "dense_seconds": sum(dense["approximation_seconds"]),
            "matrix_free_seconds": sum(cg["approximation_seconds"]),
            "dense_rss_kib": dense["peak_process_rss_kib"], "matrix_free_rss_kib": cg["peak_process_rss_kib"],
            "dense_hessian_bytes": dense["dense_hessian_bytes"], "max_abs_weight_difference": weight_error,
            "max_abs_utility_difference": float(np.max(np.abs(np.array(dense["utilities"]) - cg["utilities"]))),
            "artifacts": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (dense_path, cg_path)},
        })
    if not rows:
        raise ValueError("No dense/matrix-free benchmark pairs found")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("runs/officehome_newton"))
    args = parser.parse_args()
    rows = comparison(args.directory)
    destination = args.directory / "comparison.json"
    destination.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
