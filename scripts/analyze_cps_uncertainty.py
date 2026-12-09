"""Calculate paired conditional bootstrap intervals on fixed development outcomes."""

import argparse
import json
from pathlib import Path

import numpy as np

from run_channel_replay import load_camelyon, load_cifar, load_midog


def compare(records, source, method, repetitions):
    _, ids, _, domains, units, reference, _, _ = source
    ids_to_index = dict(zip(ids.tolist(), range(len(ids)), strict=True))
    idx = np.array([ids_to_index[i] for i in records[0]["outcome_ids"]])
    if any(run["outcome_ids"] != records[0]["outcome_ids"] for run in records):
        raise ValueError("Paired runs do not share the same fixed outcomes")
    labels = reference[idx]
    brier = np.stack([np.vstack([2 * (np.array(run["results"][m]["final_probabilities"]) - labels)**2
                                 for m in ("pair_dense", method)]) for run in records])
    clusters = []
    for domain in np.unique(domains[idx]):
        mask = domains[idx] == domain
        groups = units[idx][mask]
        scores = brier[..., mask]
        clusters.append(np.stack([scores[..., groups == g].mean(axis=-1) for g in np.unique(groups)], axis=-1))
    observed = np.max([values.mean(axis=-1) for values in clusters], axis=0)
    paired = observed[:, 0] - observed[:, 1]
    rng = np.random.default_rng(20261209)
    worst = np.zeros((repetitions, *observed.shape))
    for cluster in clusters:
        n = cluster.shape[-1]
        # One shared resampling of the evaluation units for both methods and all seeds.
        weights = rng.multinomial(n, np.full(n, 1/n), size=repetitions) / n
        sampled = np.einsum("bc,smc->bsm", weights, cluster)
        worst = np.maximum(worst, sampled)
    differences = (worst[:, :, 0] - worst[:, :, 1]).mean(axis=1)
    return {"pair_minus": method, "mean_difference": float(paired.mean()), "paired_values": paired.tolist(),
            "conditional_interval": np.quantile(differences, [.025, .975]).tolist(),
            "evaluation_clusters_per_domain": [c.shape[-1] for c in clusters]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=4_000)
    args = parser.parse_args()
    comparisons = {
        "camelyon17": ("replay", load_camelyon, ["entropy", "fixed"]),
        "cifar10n": ("replay", load_cifar, ["entropy", "greedy"]),
        "midog25": ("midog", load_midog, ["entropy", "greedy"]),
    }
    outputs = {}
    for dataset, (directory, load, methods) in comparisons.items():
        files = sorted((args.root / directory).glob(f"{dataset}-*.json"))
        records = [json.loads(p.read_text()) for p in files]
        if len(records) != 5:
            raise ValueError("Expected five paired development files")
        inputs = load()
        outputs[dataset] = {"sources": [str(p) for p in files],
                            "comparisons": [compare(records, inputs, m, args.replicates) for m in methods]}
    args.output.write_text(json.dumps({"budget": 130, "replicates": args.replicates,
        "scope": "conditional on fitted models and observed domains; unadjusted descriptive intervals",
        "results": outputs}, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
