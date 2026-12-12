"""Analyze approved enumerated outer predictions using the locked primary endpoint."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from run_final_consolidation import domain_metrics


SEEDS = (61421, 61441, 61463, 61469, 61471, 61483, 61507, 61511, 61519, 61543)
BUDGETS = (0, 18, 36, 72)
METHODS = ("adaptive_info", "training_riva", "random", "bait", "robust_eer", "fixed_reference")
PRIMARY = "normalized area under worst-domain balanced accuracy"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def areas(counts):
    metrics = domain_metrics(counts)
    worst = metrics[..., 1].min(axis=-1)
    return np.trapezoid(worst, x=BUDGETS, axis=-1)/BUDGETS[-1]


def holm(p_values):
    order = np.argsort(p_values)
    ordered = np.minimum(1., np.maximum.accumulate(np.asarray(p_values)[order]
                                                  * np.arange(len(order), 0, -1)))
    return dict(zip(order.tolist(), ordered.tolist(), strict=True))


def analyze(data, minimum_units, replicates):
    """Require a complete paired grid of specimen-level evaluator statistics."""
    records = data["records"]
    ids = sorted({(row["domain"], row["unit"]) for row in records})
    if len({unit for _, unit in ids}) != len(ids):
        raise ValueError("Each independent unit must have one evaluation domain")
    expected = {(m, s, b, d, u) for m in METHODS for s in SEEDS for b in BUDGETS for d, u in ids}
    observed = {}
    for row in records:
        key = tuple(row[k] for k in ("method", "seed", "budget", "domain", "unit"))
        values = np.asarray(row["brier_positive_tp_tn"], float)
        if (key in observed or values.shape != (4,) or not np.isfinite(values).all()
                or (values < 0).any() or (values > 1).any() or values[2] > values[1]+1e-14
                or values[3] > 1-values[1]+1e-14):
            raise ValueError("Invalid or duplicate sufficient-statistic row")
        observed[key] = values
    if set(observed) != expected or not ids:
        raise ValueError("Missing or unexpected method, seed, cost or paired unit")
    domain_ids = sorted({d for d, _ in ids})
    groups = {}
    for d in domain_ids:
        units = [u for domain, u in ids if d == domain]
        groups[d] = np.array([[[[observed[m, s, b, d, u] for u in units] for b in BUDGETS]
                              for s in SEEDS] for m in METHODS])
    counts = np.stack([groups[d].mean(axis=-2) for d in domain_ids], axis=-2)
    values = areas(counts)
    if not np.isfinite(values).all():
        raise ValueError("A domain lacks one class for the primary analysis")
    checks = len(METHODS)-2  # The fixed-reference contrast is secondary.
    rng = np.random.default_rng(28059)
    deltas = None
    if min(d.shape[-2] for d in groups.values()) >= minimum_units:
        draws = []
        for _ in range(replicates):
            means = [x[..., rng.integers(x.shape[-2], size=x.shape[-2]), :].mean(axis=-2)
                     for x in groups.values()]
            estimate = areas(np.stack(means, axis=-2)).mean(axis=-1)
            if np.isfinite(estimate).all():
                draws.append(estimate[0]-estimate[1:])
        if len(draws) >= .95*replicates:
            deltas = np.array(draws)
    effects = (values[0]-values[1:]).mean(axis=1)
    adjusted = {}
    if deltas is not None:
        # Recenter the paired cluster bootstrap at the prespecified effect threshold.
        p_values = (1+np.sum(deltas[:, :checks]-effects[:checks] >= effects[:checks]-.01, axis=0))/(1+len(deltas))
        adjusted = holm(p_values)

    def interval(i, tail):
        return None if deltas is None else np.quantile(deltas[:, i], [tail, 1-tail]).tolist()
    endpoints = domain_metrics(counts)
    return {
        "primary_endpoint": PRIMARY, "threshold": .01,
        "positive_effect_favors": METHODS[0], "methods": dict(zip(METHODS, values.mean(axis=1).tolist())),
        "independent_units": {d: int(x.shape[-2]) for d, x in groups.items()},
        "paired_effects": {
            m: dict(by_seed=(values[0]-values[i+1]).tolist(),
                    mean=float((values[0]-values[i+1]).mean()), conditional_ci=interval(i, .025),
                    conditional_bonferroni_ci=interval(i, .05/(2*checks)) if i < checks else None,
                    conditional_one_sided_holm_p=adjusted.get(i))
            for i, m in enumerate(METHODS[1:])
        },
        "worst_domain_brier_curves": dict(zip(METHODS, endpoints[..., 0].max(axis=-1).mean(axis=1).tolist())),
        "balanced_accuracy_curves": dict(zip(METHODS, endpoints[..., 1].min(axis=-1).mean(axis=1).tolist())),
        "macro_f1_curves": dict(zip(METHODS, endpoints[..., 2].mean(axis=(1, 3)).tolist())),
        "minority_recall_curves": dict(zip(METHODS, endpoints[..., 3].mean(axis=(1, 3)).tolist())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--approval", type=Path, required=True, help="Supervisor authorization record")
    parser.add_argument("--predictions", type=Path, required=True, help="Approved evaluator statistics JSON")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    approval = json.loads(args.approval.read_text(encoding="utf-8"))
    if (approval.get("status") != "approved" or not approval.get("approval_reference")
            or not approval.get("frozen_protocol_sha256") or not approval.get("partition_sha256")
            or not approval.get("minimum_outcome_units_per_domain", 0) >= 5
            or not approval.get("bootstrap_replicates", 0) >= 2000):
        raise SystemExit("Outer evaluation requires an approved frozen protocol and precision target")
    if sha256(args.predictions) != approval.get("evaluator_sha256"):
        raise SystemExit("Evaluator artifact fails the approved digest")
    data = json.loads(args.predictions.read_text(encoding="utf-8"))
    for key in ("frozen_protocol_sha256", "partition_sha256"):
        if data.get(key) != approval[key]:
            raise SystemExit(f"Evaluator artifact fails the approved {key}")
    output = analyze(data, approval["minimum_outcome_units_per_domain"], approval["bootstrap_replicates"])
    args.output.write_text(json.dumps(output, allow_nan=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
