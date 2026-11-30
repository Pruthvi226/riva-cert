"""Simulate simultaneous audit coverage and positive-gain detection."""
import argparse
import json
from pathlib import Path

import numpy as np

from riva_cert.uncertainty.audit import branch_bounds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    settings = {
        "shared_cluster_noise": [[0.56, 0.46, 0.49], [0.51, 0.41, 0.44]],
        "worst_domain_switch": [[0.60, 0.20, 0.25], [0.20, 0.43, 0.48]],
        "harmful_outcomes": [[0.56, 0.64, 0.58], [0.51, 0.59, 0.53]],
    }
    rows = []
    for name, means in settings.items():
        risks = np.array(means).max(axis=0)
        true_gains = risks[0] - risks[1:]
        for n in (32, 128, 512, 2048):
            summaries = {key: {"covered": 0, "positive": 0, "total_bound": 0}
                         for key in ("rectangular", "paired", "point", "combined")}
            for _ in range(args.replicates):
                audit = [np.array(row) + rng.uniform(-0.15, 0.15, (n, 1)) for row in means]
                bounds = branch_bounds(audit, weight=1, delta=0.05)
                bounds["combined"] = branch_bounds(audit, weight=1, delta=0.05, joint=True)["combined"]
                for key, bound in bounds.items():
                    summary = summaries[key]
                    summary["covered"] += bool(np.all(bound <= true_gains + 1e-12))
                    summary["positive"] += bool(bound.mean() > 0)
                    summary["total_bound"] += float(bound.mean())
            for method, summary in summaries.items():
                rows.append({
                    "scenario": name, "clusters_per_domain": n, "method": method,
                    "population_gain": float(true_gains.mean()),
                    "simultaneous_coverage": summary["covered"] / args.replicates,
                    "positive_gain_fraction": summary["positive"] / args.replicates,
                    "mean_gain_score": summary["total_bound"] / args.replicates,
                })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "seed": args.seed, "replicates": args.replicates, "audit_delta": 0.05,
        "outcome_probabilities": [0.5, 0.5], "cluster_noise": "shared additive Uniform[-0.15,0.15]",
        "domain_mean_losses": settings, "results": rows,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
