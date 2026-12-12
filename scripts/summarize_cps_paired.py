"""Summarize paired development effects and exploratory seed-level tests."""

import argparse
import csv
from itertools import pairwise, product
import json
import math
from pathlib import Path
from statistics import fmean, stdev


# The same comparator family used by the existing conditional bootstrap.
COMPARISONS = {
    "camelyon17": ("entropy", "fixed"),
    "cifar10n": ("entropy", "greedy"),
    "midog25": ("entropy", "greedy"),
}
BUDGETS = (48, 68, 96, 130)
SEEDS = tuple(range(42, 47))


def sign_flip_p_value(differences):
    observed = abs(math.fsum(differences))
    extremes = 0
    for signs in product((-1, 1), repeat=len(differences)):
        score = abs(math.fsum(d * s for d, s in zip(differences, signs, strict=True)))
        extremes += score >= observed or math.isclose(score, observed, rel_tol=1e-12, abs_tol=1e-15)
    return extremes / 2**len(differences)


def paired_rows(data):
    results = []
    for dataset, comparators in COMPARISONS.items():
        observed = {(row["seed"], row["method"], row["budget"]): row for row in data["replay"][dataset]}
        if len(observed) != len(data["replay"][dataset]):
            raise ValueError(f"Duplicate replay coordinates for {dataset}")
        for comparator in comparators:
            effects = {}
            for metric in ("worst_brier", "worst_balanced_accuracy", "average_domain_brier"):
                curves = [[
                    observed[seed, "pair_dense", budget][metric]
                    - observed[seed, comparator, budget][metric]
                    for budget in BUDGETS
                ] for seed in SEEDS]
                endpoints = [curve[-1] for curve in curves]
                areas = [
                    math.fsum((y0 + y1) * (b1 - b0) / 2
                              for (y0, y1), (b0, b1) in zip(pairwise(curve), pairwise(BUDGETS), strict=True))
                    / (BUDGETS[-1] - BUDGETS[0])
                    for curve in curves
                ]
                effects.update({
                    f"{metric}_mean_endpoint_delta": fmean(endpoints),
                    f"{metric}_mean_auc_delta": fmean(areas),
                })
                if metric == "worst_brier":
                    effects.update({
                        "worst_brier_seed_sd": stdev(endpoints),
                        "worst_brier_sign_flip_p": sign_flip_p_value(endpoints),
                        **{f"worst_brier_delta_seed_{seed}": delta
                           for seed, delta in zip(SEEDS, endpoints, strict=True)},
                    })
            results.append({"dataset": dataset, "pair_minus": comparator, **effects})

    prior_adjusted = 0.0
    for rank, row in enumerate(sorted(results, key=lambda r: r["worst_brier_sign_flip_p"])):
        p = row["worst_brier_sign_flip_p"]
        adjusted = min(1.0, max(prior_adjusted, (len(results) - rank) * p))
        row["worst_brier_holm_p"] = adjusted
        prior_adjusted = adjusted
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aggregate", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = paired_rows(json.loads(args.aggregate.read_text(encoding="utf-8")))
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
