"""Cross-check the frozen near-parallel cases against an augmented QR solve."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, qr, solve_triangular
from threadpoolctl import threadpool_limits

from benchmark_cps_release import instance


def cross_check(raw):
    config = raw["config"]
    results = []
    with threadpool_limits(limits=1):
        for case in raw["cases"]:
            if case["scenario"] != "near_parallel":
                continue
            precision, targets, partners, queries, _, _ = instance(
                case["seed"], case["width"], case["size"], case["scenario"], config)
            factor = cholesky(precision, lower=True)
            for check in case["queries"][0]["direct_solve_checks"]:
                index = check["index"]
                rows = np.vstack((factor.T, queries[0], partners[index]))
                _, triangular = qr(rows, mode="economic")
                risk = float(max(np.linalg.norm(solve_triangular(
                    triangular.T, target.T, lower=True, check_finite=False))**2
                    for target in targets))
                results.append({
                    "seed": case["seed"], "width": case["width"], "size": case["size"],
                    "index": index, "updated_condition_estimate": float(np.linalg.cond(rows)**2),
                    "qr_risk": risk, "cached_risk": check["cached_risk"], "direct_risk": check["direct_risk"],
                    "qr_matches_cached": math.isclose(
                        risk, check["cached_risk"], abs_tol=config["absolute_tolerance"],
                        rel_tol=config["relative_tolerance"]),
                })
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    results = cross_check(json.loads(args.raw.read_text(encoding="utf-8")))
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
