"""Measure dense or matrix-free Newton on recorded development purchases."""
import argparse
import json
from pathlib import Path
import resource
from time import perf_counter

import numpy as np
import pandas as pd

from riva_cert.acquisition.approximation import approximate_branches
from riva_cert.acquisition.point import fit_evidence
from riva_cert.models.convex_reference import risk_vectors
from run_officehome_development import digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--features", required=True, type=Path)
    parser.add_argument("--labels", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--method", required=True, choices=("newton", "newton_cg"))
    parser.add_argument("--dimension", required=True, type=int)
    parser.add_argument("--candidates", default=4, type=int)
    args = parser.parse_args()
    if not 1 <= args.dimension <= 96 or args.candidates < 1:
        parser.error("Use 1 to 96 projection dimensions and at least one candidate")
    if args.output.resolve() in {args.run.resolve(), args.labels.resolve()}:
        parser.error("Output must differ from both input artifacts")

    run = json.loads(args.run.read_text())
    purchased = run["initial_observations"]
    training_ids = [entry["sample_id"] for entry in purchased]
    scoring = run["audit_sample_ids"]
    scoring_ids = [sample for samples in scoring.values() for sample in samples]
    candidates = run["approximation_benchmark"]["sample_ids"][:args.candidates]
    sample_ids = set(training_ids + scoring_ids + candidates)
    if len(sample_ids) != len(training_ids) + len(scoring_ids) + len(candidates):
        raise ValueError("Expected disjoint training, scoring, and candidate samples")

    vectors = {}
    provenance = json.loads((args.features / "provenance.json").read_text())
    if provenance != run["feature_provenance"]:
        raise ValueError("Encoder provenance differs from the source run")
    for filename, expected in run["feature_chunk_sha256"].items():
        shard = args.features / filename
        if digest(shard) != expected:
            raise ValueError(f"Feature checksum mismatch for {shard}")
        with np.load(shard) as array:
            for sample, feature in zip(array["sample_ids"], array["features"], strict=True):
                if sample in sample_ids:
                    vectors[sample] = feature
    if set(vectors) != sample_ids:
        raise ValueError("Required development features are incomplete")

    projection = np.random.default_rng(run["projection_seed"]).normal(
        0, args.dimension ** -0.5, (2048, args.dimension)
    )

    def project(ids):
        features = np.stack([vectors[sample] for sample in ids]) @ projection
        normalized = features / np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
        return np.column_stack([normalized, np.ones(len(features))])

    classes = {name: index for index, name in enumerate(run["classes"])}
    one_hot = np.eye(len(classes))
    training = project(training_ids)
    evidence = {index: one_hot[entry["observed_label"]] for index, entry in enumerate(purchased)}
    weights = fit_evidence(training, evidence, run["penalty"])
    label_rows = pd.read_parquet(args.labels, filters=[("sample_id", "in", scoring_ids)])
    if not label_rows.sample_id.is_unique or set(label_rows.sample_id) != set(scoring_ids):
        raise ValueError("Expected only the source run's purchased scoring labels")
    observed = dict(zip(label_rows.sample_id, label_rows.label.map(classes), strict=True))
    scoring_sets = [(project(ids), one_hot[[observed[sample] for sample in ids]])
                    for ids in scoring.values()]
    baseline = risk_vectors(weights, scoring_sets).max()
    branches = []
    elapsed = []
    utility = []
    for candidate in project(candidates):
        started = perf_counter()
        outcomes = approximate_branches(weights, training, candidate, run["penalty"],
                                        args.method, damping=1e-3)
        utility.append(float(baseline - sum(
            branch.probability * risk_vectors(branch.weights, scoring_sets).max()
            for branch in outcomes.values()
        )))
        elapsed.append(perf_counter() - started)
        branches.append([branch.weights for branch in outcomes.values()])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.with_suffix(".npz").open("wb") as stream:
        np.savez_compressed(stream, weights=np.array(branches))
    report = {
        "source_run": str(args.run), "source_run_sha256": digest(args.run), "method": args.method,
        "projected_dimension": args.dimension, "candidate_count": len(candidates),
        "candidate_ids": candidates, "approximation_seconds": elapsed, "utilities": utility,
        "peak_process_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "dense_hessian_bytes": weights.size**2 * weights.itemsize,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
