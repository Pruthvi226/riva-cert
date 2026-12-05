"""Compare clean-channel policies using OfficeHome development partitions only."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter
from importlib.metadata import version

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import spearmanr
from sklearn.metrics import balanced_accuracy_score

from riva_cert.acquisition.approximation import approximate_branches
from riva_cert.acquisition.point import fit_evidence, select
from riva_cert.models.convex_reference import refit_branches, risk_vectors
from riva_cert.oracle.replay import ReplayOracle


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", type=Path, required=True)
    parser.add_argument("--classes", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--held-out", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--initial", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--scoring-per-domain", "--audit-per-domain", dest="audit_per_domain",
                        type=int, default=32, help="Purchased scoring labels per development domain")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--audit-free-controls", action="store_true")
    parser.add_argument("--shortlist", type=int, default=4)
    parser.add_argument("--policies", nargs="+", default=["random", "entropy", "eer", "robust_eer"],
                        choices=["random", "entropy", "eer", "robust_eer"])
    args = parser.parse_args()
    if min(args.initial, args.rounds, args.audit_per_domain, args.shortlist) <= 0:
        parser.error("Initial size, rounds, scoring per domain, and shortlist must be positive")
    if len(set(args.policies)) != len(args.policies):
        parser.error("Policies must be unique")

    started = perf_counter()
    rng = np.random.default_rng(args.seed)
    folds = pd.read_parquet(args.folds, filters=[("held_out_domain", "==", args.held_out),
                                                ("split", "in", ["pool", "audit", "fit"])])
    if folds.empty or (folds.domain_id == args.held_out).any():
        raise ValueError("Require valid development records and an excluded outer domain")
    if (not folds.sample_id.is_unique or folds.checksum.isna().any()
            or folds.groupby("checksum").split.nunique().gt(1).any()
            or folds.groupby("checksum").domain_id.nunique().gt(1).any()):
        raise ValueError("Development roles must have unique IDs and disjoint image-hash groups")
    folds = folds.sort_values("sample_id").drop_duplicates(["split", "checksum"])
    pool = folds[folds.split == "pool"].sample_id.tolist()
    audit = {
        domain: rng.choice(group.sample_id.to_list(), args.audit_per_domain, replace=False).tolist()
        for domain, group in folds[folds.split == "audit"].groupby("domain_id")
    }
    fit = {
        domain: group.sample_id.tolist()
        for domain, group in folds[folds.split == "fit"].groupby("domain_id")
    }
    if not audit or set(audit) != set(fit):
        raise ValueError("Missing audit or development evaluation domains")
    audit_ids = [sample for ids in audit.values() for sample in ids]
    control_rounds = args.rounds + len(audit_ids) if args.audit_free_controls else args.rounds
    if args.initial + control_rounds > len(pool):
        raise ValueError("Training budget exceeds the replay pool")
    allowed_ids = pool + audit_ids + [sample for ids in fit.values() for sample in ids]
    if len(set(allowed_ids)) != len(allowed_ids):
        raise ValueError("Development roles overlap")
    allowed = set(allowed_ids)
    # Restrict the reader to development roles before loading any oracle labels.
    labels = pd.read_parquet(args.labels, filters=[("sample_id", "in", list(allowed))])
    if not labels.sample_id.is_unique or set(labels.sample_id) != allowed:
        raise ValueError("Restricted reader returned unexpected sample identities")
    taxonomy = json.loads(args.classes.read_text())
    classes = {name: i for i, name in enumerate(taxonomy)}
    if len(classes) != 65 or len(taxonomy) != 65 or not set(labels.label).issubset(classes):
        raise ValueError("Require the declared OfficeHome taxonomy")
    truth = dict(zip(labels.sample_id, labels.label.map(classes), strict=True))

    vectors = {}
    cache_chunks = sorted(args.features.glob("*.npz"))
    for path in cache_chunks:
        with np.load(path) as chunk:
            for sample, feature in zip(chunk["sample_ids"], chunk["features"], strict=True):
                if sample in allowed:
                    if sample in vectors:
                        raise ValueError("Duplicate feature sample ID")
                    vectors[sample] = feature
    if vectors.keys() != allowed:
        raise ValueError("Feature cache is incomplete for this fold")
    # Fixed, label-independent projection avoids fitting preprocessing to evaluation data.
    projection = np.random.default_rng(0).normal(0, 32 ** -0.5, (2048, 32))
    x = np.stack([vectors[sample] for sample in allowed_ids]) @ projection
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    x = np.column_stack([x, np.ones(len(x))])
    index = {sample: i for i, sample in enumerate(allowed_ids)}
    one_hot = np.eye(len(classes))

    def evaluator_inputs(groups):
        return {domain: (x[[index[sample] for sample in ids]], one_hot[[truth[sample] for sample in ids]])
                for domain, ids in groups.items()}

    audit_inputs = list(evaluator_inputs(audit).values())
    fit_inputs = evaluator_inputs(fit)
    initial = rng.permutation(len(pool))[:args.initial].tolist()
    initial_ids = [pool[i] for i in initial]
    initial_observations = None
    candidate_orders = [rng.permutation(len(pool)).tolist() for _ in range(control_rounds)]
    penalty = 0.1
    results = {}
    benchmark = {}
    for policy in args.policies:
        audit_free = args.audit_free_controls and policy in {"random", "entropy"}
        rounds = control_rounds if audit_free else args.rounds
        scoring_cost = 0 if audit_free else len(audit_ids)
        oracle = ReplayOracle({sample: truth[sample] for sample in pool}, args.initial + rounds)
        initial_labels = [oracle.purchase(sample) for sample in initial_ids]
        evidence = {i: one_hot[label] for i, label in zip(initial, initial_labels, strict=True)}
        if initial_observations is None:
            initial_observations = [
                {"sample_id": sample, "observed_label": label, "cost": 1}
                for sample, label in zip(initial_ids, initial_labels, strict=True)
            ]
        classes_seen = set(initial_labels)
        rows = []
        acquisitions = []

        def score(weights):
            risks = risk_vectors(weights, audit_inputs)
            return float(risks.max() if policy == "robust_eer" else risks.mean())

        for round_index in range(rounds + 1):
            weights = fit_evidence(x[:len(pool)], evidence, penalty)
            brier = risk_vectors(weights, list(fit_inputs.values()))
            accuracy = {}
            balanced = {}
            for domain, (features, targets) in fit_inputs.items():
                predictions = (features @ weights).argmax(axis=1)
                actual = targets.argmax(axis=1)
                accuracy[domain] = float(np.mean(predictions == actual))
                balanced[domain] = float(balanced_accuracy_score(actual, predictions))
            # Point policies may reuse development scores. No certificate is computed.
            rows.append({"train_cost": oracle.spent, "audit_cost": scoring_cost,
                         "scoring_cost": scoring_cost, "initial_cost": args.initial,
                         "new_training_cost": round_index, "reannotation_cost": 0,
                         "total_cost": oracle.spent + scoring_cost, "training_classes_seen": len(classes_seen),
                         "development_accuracy": accuracy,
                         "development_balanced_accuracy": balanced, "development_brier": dict(zip(fit_inputs, brier.tolist(), strict=True))})
            if round_index == rounds:
                break
            candidates = [i for i in candidate_orders[round_index] if i not in evidence][:args.shortlist]
            if args.benchmark and policy == "robust_eer" and round_index == 0:
                scores = {}
                benchmark["sample_ids"] = [pool[item] for item in candidates]
                baseline = score(weights)
                for method in ("exact", "gradient", "newton"):
                    method_start = perf_counter()
                    values = []
                    for item in candidates:
                        candidate = x[item]
                        if method == "exact":
                            branches = refit_branches(x, evidence, item, softmax(candidate @ weights),
                                                      one_hot, penalty)
                        else:
                            branches = approximate_branches(weights, x[sorted(evidence)], candidate, penalty,
                                                            method, damping=1e-3)
                        values.append(baseline - sum(b.probability * score(b.weights) for b in branches.values()))
                    scores[method] = np.asarray(values)
                    benchmark[method] = {"utilities": values, "seconds": perf_counter() - method_start}
                exact = scores["exact"]
                for method in ("gradient", "newton"):
                    approx = scores[method]
                    order = np.argsort(-approx, kind="stable")
                    k = min(3, len(order))
                    top_exact = np.argsort(-exact, kind="stable")[:k]
                    correlation = (float(spearmanr(exact, approx).statistic)
                                   if len(set(exact)) > 1 and len(set(approx)) > 1 else None)
                    benchmark[method].update({
                        "mean_absolute_error": float(np.abs(approx - exact).mean()),
                        "spearman": correlation,
                        "sign_mismatches": int(np.count_nonzero(np.sign(approx) != np.sign(exact))),
                        "top_k": k,
                        "top_k_recall": len(set(order[:k]) & set(top_exact)) / k,
                        "exact_utility_regret": float(exact.max() - exact[order[0]]),
                    })
            step_start = perf_counter()
            choice, utility = select(policy, x[:len(pool)], evidence, candidates, weights, penalty, score)
            label = oracle.purchase(pool[choice])
            evidence[choice] = one_hot[label]
            classes_seen.add(label)
            acquisitions.append({"sample_id": pool[choice], "observed_label": label, "class_name": list(classes)[label],
                                 "utility": utility, "cost": 1, "selection_seconds": perf_counter() - step_start})
        results[policy] = {"metrics": rows, "acquisitions": acquisitions,
                           "final_weights": weights.tolist()}

    artifact = {
        "schema_version": 2,
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
        "runner_sha256": digest(Path(__file__)),
        "runtime": {"python": sys.version.split()[0],
                    **{pkg: version(pkg) for pkg in ("numpy", "scipy", "pandas", "pyarrow", "scikit-learn")}},
        "fold_sha256": digest(args.folds), "feature_provenance": json.loads((args.features / "provenance.json").read_text()),
        "feature_chunk_sha256": {path.name: digest(path) for path in cache_chunks},
        "held_out_domain": args.held_out, "seed": args.seed, "initial": args.initial, "rounds": args.rounds,
        "audit_per_domain": args.audit_per_domain, "shortlist": args.shortlist, "penalty": penalty,
        "audit_free_controls": args.audit_free_controls, "classes": taxonomy, "projection_seed": 0,
        "initial_sample_ids": initial_ids, "initial_observations": initial_observations,
        "audit_sample_ids": audit, "offline_evaluation_label_count": sum(map(len, fit.values())),
        "evaluation_label_role": "fixed offline development outcome measurement, unavailable to policies",
        "cost_kind": "simulated unit label costs", "status": "completed", "elapsed_seconds": perf_counter() - started,
        "results": results, "approximation_benchmark": benchmark,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(artifact, indent=2) + "\n")
    temporary.replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
