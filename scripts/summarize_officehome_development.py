"""Validate paired budget ledgers and aggregate OfficeHome development artifacts."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import mean


BASELINES = ("random", "entropy")
LOOKAHEAD = ("eer", "robust_eer")


def validated_curves(run):
    initial = run["initial_observations"]
    initial_ids = [entry["sample_id"] for entry in initial]
    if (initial_ids != run["initial_sample_ids"] or len(set(initial_ids)) != run["initial"]
            or any(entry["cost"] != 1 for entry in initial)):
        raise ValueError("Invalid shared initial purchases")
    scoring = run["audit_sample_ids"]
    scoring_ids = {sample for samples in scoring.values() for sample in samples}
    if (len(scoring_ids) != sum(map(len, scoring.values())) or scoring_ids.intersection(initial_ids)
            or any(len(samples) != run["audit_per_domain"] for samples in scoring.values())):
        raise ValueError("Scoring purchases must be distinct and separate from training")

    curves = {}
    for policy, result in run["results"].items():
        expected_scoring = 0 if run["audit_free_controls"] and policy in BASELINES else len(scoring_ids)
        expected_rounds = run["rounds"] + len(scoring_ids) - expected_scoring
        metrics = result["metrics"]
        acquisitions = result["acquisitions"]
        if len(metrics) != expected_rounds + 1 or len(acquisitions) != expected_rounds:
            raise ValueError(f"Incomplete curve for {policy}")
        bought = set(initial_ids)
        labels = {entry["observed_label"] for entry in initial}
        curve = {}
        for step, row in enumerate(metrics):
            if step:
                purchase = acquisitions[step - 1]
                sample = purchase["sample_id"]
                if purchase["cost"] != 1 or sample in bought or sample in scoring_ids:
                    raise ValueError(f"Invalid training purchase in {policy} at step {step}")
                bought.add(sample)
                labels.add(purchase["observed_label"])
            train_cost = len(bought)
            total = train_cost + expected_scoring
            balanced = row["development_balanced_accuracy"]
            brier = row["development_brier"]
            if (row["train_cost"] != train_cost or row["scoring_cost"] != expected_scoring
                    or row["audit_cost"] != expected_scoring or row["total_cost"] != total
                    or row["initial_cost"] != len(initial) or row["new_training_cost"] != step
                    or row["reannotation_cost"] != 0 or row["training_classes_seen"] != len(labels)
                    or set(balanced) != set(scoring) or set(brier) != set(scoring)
                    or run["held_out_domain"] in scoring
                    or not all(0 <= value <= 1 for value in (*balanced.values(), *brier.values()))):
                raise ValueError(f"Invalid ledger or outcomes in {policy} at step {step}")
            curve[total] = {"training": train_cost, "classes_seen": len(labels),
                            "worst_balanced_accuracy": min(balanced.values()),
                            "worst_brier": max(brier.values())}
        curves[policy] = curve
    return curves


def summarize(paths):
    cohorts = defaultdict(list)
    observed = set()
    for path in paths:
        raw = path.read_bytes()
        run = json.loads(raw)
        if run.get("schema_version") != 2 or run.get("status") != "completed":
            raise ValueError(f"Expected a complete v2 artifact at {path}")
        config = {key: run[key] for key in ("initial", "rounds", "audit_per_domain", "shortlist",
                                             "penalty", "audit_free_controls", "fold_sha256",
                                             "git_sha", "runner_sha256", "feature_provenance")}
        config["policies"] = sorted(run["results"])
        key = json.dumps(config, sort_keys=True)
        identity = (key, run["held_out_domain"], run["seed"])
        if identity in observed:
            raise ValueError(f"Duplicate fold and seed in {path}")
        observed.add(identity)
        curves = validated_curves(run)
        budget_grid = sorted(set.intersection(*(set(curve) for curve in curves.values())))
        if len(budget_grid) < 2:
            raise ValueError(f"Expected at least two shared total budgets in {path}")
        budget = budget_grid[-1]
        endpoint = {policy: curve[budget] for policy, curve in curves.items()}
        for policy, curve in curves.items():
            area = sum((right - left) * (curve[left]["worst_balanced_accuracy"]
                                         + curve[right]["worst_balanced_accuracy"]) / 2
                       for left, right in zip(budget_grid, budget_grid[1:]))
            endpoint[policy]["shared_window_normalized_aubc"] = area / (budget - budget_grid[0])
        paired = {}
        for lookahead in LOOKAHEAD:
            if lookahead not in endpoint:
                continue
            for baseline in BASELINES:
                if baseline not in endpoint:
                    continue
                equal_training = next(
                    row for row in curves[baseline].values()
                    if row["training"] == endpoint[lookahead]["training"]
                )
                target = endpoint[lookahead]["worst_balanced_accuracy"]
                matched_total = endpoint[baseline]["worst_balanced_accuracy"]
                matched_training = equal_training["worst_balanced_accuracy"]
                paired[f"{lookahead} - {baseline}"] = {
                    "equal_total_delta": target - matched_total,
                    "equal_training_delta": target - matched_training,
                    "baseline_extra_training_delta": matched_total - matched_training,
                    "baseline_equal_training_score": matched_training,
                }
        cohorts[key].append({"held_out_domain": run["held_out_domain"], "seed": run["seed"],
                             "artifact": str(path), "sha256": hashlib.sha256(raw).hexdigest(),
                             "budget": budget, "budget_grid": budget_grid, "endpoint": endpoint, "paired": paired,
                             "approximation_benchmark": run["approximation_benchmark"]})

    reports = []
    for key, runs in sorted(cohorts.items()):
        reports.append({
            "config": json.loads(key),
            "fold_seed_count": len(runs),
            "mean_endpoints": {
                policy: {metric: mean(run["endpoint"][policy][metric] for run in runs)
                         for metric in runs[0]["endpoint"][policy]}
                for policy in runs[0]["endpoint"]
            },
            "mean_paired_deltas": {
                comparison: {metric: mean(run["paired"][comparison][metric] for run in runs)
                             for metric in runs[0]["paired"][comparison]}
                for comparison in runs[0]["paired"]
            },
            "runs": runs,
        })
    return {"scope": "Descriptive development comparisons; folds and seeds share data.", "cohorts": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.resolve() in {path.resolve() for path in args.artifacts}:
        parser.error("Output must differ from the input artifacts")
    report = summarize(sorted(args.artifacts))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
