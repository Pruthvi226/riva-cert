"""Audit collective redundancy on the first eligible query of each development fit."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_cps_joint_real import DATASETS, evaluate
from benchmark_cps_officehome_geometry import benchmark
from riva_cert.acquisition.collective_dominance import convex_collective_margin, rank_aware_certificate
from riva_cert.prototype import ReplayData


TOLERANCE = 1e-8


def audit_query(design, query, budget, training_cost):
    start = perf_counter()
    query = design._query(query)
    eligible = design._eligible(budget, training_cost)
    dim = len(query)
    query_norm = float(query @ query)
    alpha = 1 / (1 + query_norm)
    direction = np.outer(query, query) / query_norm if query_norm else np.zeros((dim, dim))
    root = np.eye(dim) - (1 - np.sqrt(alpha)) * direction
    factors = [t @ root for t in design.targets]
    matrices = np.stack([t.T @ t for t in factors])
    matrices = (matrices + matrices.swapaxes(-1, -2)) / 2
    pairs = design.vectors[eligible]
    norms = np.einsum("ij,ij->i", pairs, pairs)
    bound = float(norms.max(initial=0))
    cap = (bound / (1 + bound)) * np.eye(dim)
    cap += (bound * alpha / (1 + bound * alpha) - bound / (1 + bound)) * direction
    conditioned = pairs @ root
    conditioned = np.vstack((np.zeros(dim), conditioned))
    scale = 1 + np.einsum("ij,ij->i", conditioned, conditioned)
    exact_scores = np.stack([np.sum(t*t) - np.sum((conditioned @ t.T)**2, axis=1) / scale
                             for t in factors], axis=1)
    checks = []
    for i, target in enumerate(matrices):
        mask = np.arange(len(factors)) != i
        if not mask.any():
            break
        start_domain = perf_counter()
        remaining_scores = exact_scores[:, mask].max(axis=1)
        finite = float(np.max(exact_scores[:, i] - remaining_scores))
        lo, hi, steps = convex_collective_margin(target, matrices[mask], cap, 1, tolerance=TOLERANCE)
        attempted = bool(mask.sum() >= 3 and finite < -TOLERANCE and lo > TOLERANCE)
        cert = rank_aware_certificate(target, matrices[mask], 1) if attempted else None
        checks.append(dict(domain=i, finite_margin=finite, convex_interval=[lo, hi], convex_steps=steps,
                           attempted=attempted, rank_margin=float(cert) if cert is not None else None,
                           objective_error_if_removed=float(np.max(abs(exact_scores.max(axis=1) - remaining_scores))),
                           elapsed_ms=(perf_counter() - start_domain) * 1000))
    return dict(width=dim, eligible=len(eligible), domains=len(factors), budget=budget, training_cost=training_cost,
                eligible_costs=sorted(set(design.costs[eligible].tolist())), checks=checks,
                elapsed_ms=(perf_counter() - start) * 1000)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("version-one", "version-two", "officehome", "checkpoint", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        results = {dataset: evaluate(dataset, args.version_two, args.version_one, geometry_audit=audit_query)
                   for dataset in DATASETS}
        officehome = benchmark(ReplayData(args.officehome), args.checkpoint, geometry_audit=audit_query)
    args.output.write_text(json.dumps(dict(tolerance=TOLERANCE, channel=results, officehome=officehome),
                                     indent=2, allow_nan=False) + "\n", encoding="utf-8")
