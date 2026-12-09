"""Measure exact partner searches at fixed precision, separately from predictive replays."""

import argparse
import json
from pathlib import Path
import platform
import resource
from statistics import median
import subprocess
from time import perf_counter

import numpy as np

from riva_cert.acquisition.partners import PartnerDesign, scalar_residual


def run(size, scenario, seed, queries, chunk_size, dimension, profile_method=None):
    rng = np.random.default_rng(seed)
    variance = np.geomspace(.2, 5, dimension)
    precision = np.diag(variance)
    targets = rng.normal(size=(3, 8, dimension)) / np.sqrt(dimension)
    if scenario == "restricted":
        targets[:, :, dimension // 2:] = 0
    partners = rng.normal(size=(size, dimension)) / np.sqrt(dimension)
    if scenario == "restricted":
        partners[:, :dimension // 2] = 0
    partner_costs = rng.integers(1, 6, size)
    training = rng.normal(size=(queries, dimension)) / np.sqrt(dimension)
    started = perf_counter()
    design = PartnerDesign(precision, targets, partners, partner_costs)
    setup_seconds = perf_counter() - started
    methods = {"dense": design.exhaustive,
               "chunked": lambda q, b, c: design.exhaustive(q, b, c, chunk_size=chunk_size),
               "screened": lambda q, b, c: design.screened(q, b, c, chunk_size=chunk_size),
               "screened_batch": design.screened_batch}
    if scenario == "restricted":
        methods["restricted"] = design.restricted
    if profile_method:
        choice = methods[profile_method](training[0], 5, 2)
        return {"size": size, "scenario": scenario, "seed": seed, "dimension": dimension,
                "method": profile_method, "choice": vars(choice),
                "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}

    results = {name: [] for name in methods}
    scalar = []
    eligible = np.flatnonzero(partner_costs <= 3)
    for step, query in enumerate(training):
        for name, select in methods.items():
            start = perf_counter()
            choice = select(query, 5, 2)
            results[name].append({**vars(choice), "seconds": perf_counter() - start})
        reference = results["dense"][-1]
        for name in methods:
            chosen = results[name][-1]
            if not np.isclose(chosen["risk"], reference["risk"], atol=1e-12, rtol=1e-13):
                raise AssertionError((size, scenario, step, name, chosen, reference))
            if partner_costs[chosen["index"]] > 3:
                raise AssertionError("Budget violation")
        if size <= 1_000 and dimension <= 48:
            start = perf_counter()
            values = [scalar_residual(precision, targets, query, partners[index]) for index in eligible]
            pos = int(np.argmin(values))
            scalar.append({"seconds": perf_counter() - start, "index": int(eligible[pos]),
                           "risk": values[pos], "evaluated": len(eligible)})
            if not np.isclose(values[pos], reference["risk"], rtol=1e-13, atol=1e-12):
                raise AssertionError("Scalar solve mismatch")
    if scalar:
        results["scalar"] = scalar
    summary = {name: {
        "median_seconds": median(row["seconds"] for row in rows),
        "mean_exact_evaluated_fraction": np.mean([row["evaluated"] / len(eligible) for row in rows]),
        "exact_optimum_recall": np.mean([np.isclose(a["risk"], b["risk"], rtol=1e-13, atol=1e-12)
                                        for a, b in zip(rows, results["dense"], strict=True)]),
        "dense_index_match": np.mean([a["index"] == b["index"]
                                     for a, b in zip(rows, results["dense"], strict=True)]),
        "max_objective_error": max(abs(a["risk"] - b["risk"])
                                   for a, b in zip(rows, results["dense"], strict=True)),
    } for name, rows in results.items()}
    return {"size": size, "scenario": scenario, "seed": seed, "eligible": len(eligible),
            "dimension": dimension, "target_ranks": [len(t) for t in targets],
            "setup_seconds": setup_seconds, "summary": summary, "queries": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 1_000, 10_000, 100_000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--queries", type=int, default=12)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument("--dimensions", type=int, nargs="+", default=[48])
    parser.add_argument("--profile-method", choices=["dense", "chunked", "screened", "screened_batch", "restricted"])
    parser.add_argument("--profile-worker", choices=["general", "restricted"])
    args = parser.parse_args()
    if args.profile_worker:
        print(json.dumps(run(args.sizes[0], args.profile_worker, args.seeds[0], 1, args.chunk_size,
                             args.dimensions[0], args.profile_method)))
        return
    if args.profile_method:
        import sys

        scenario = "restricted" if args.profile_method == "restricted" else "general"
        records = []
        for dimension in args.dimensions:
            for size in args.sizes:
                command = [sys.executable, __file__, "--sizes", str(size), "--dimensions", str(dimension),
                           "--profile-worker", scenario, "--profile-method", args.profile_method,
                           "--output", str(args.output)]
                records.append(json.loads(subprocess.check_output(command, text=True)))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(records, indent=2) + "\n")
        return
    data = {
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "python": platform.python_version(), "platform": platform.platform(),
        "numpy": np.__version__, "chunk_size": args.chunk_size,
        "cases": [
            run(size, scenario, seed, args.queries, args.chunk_size, dimension)
            for dimension in args.dimensions for size in args.sizes
            for scenario in ("restricted", "general") for seed in args.seeds
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
