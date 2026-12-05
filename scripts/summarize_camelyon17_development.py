"""Validate matched-cost Camelyon17 runs and report patient-macro development outcomes."""
import argparse
import json
from pathlib import Path
from statistics import mean

from run_officehome_development import digest


def summarize(paths):
    pairing = []
    configs = set()
    seen = set()
    for path in paths:
        run = json.loads(path.read_text())
        if run["seed"] in seen:
            raise ValueError(f"Duplicate seed {run['seed']}")
        seen.add(run["seed"])
        configs.add((run["manifest_sha256"], run["runner_sha256"]))
        initial = run["initial_sample_ids"]
        scoring = run["scoring_sample_ids"]
        if (len(initial) != len(set(initial)) or len(scoring) != len(set(scoring))
                or set(initial).intersection(scoring)):
            raise ValueError(f"Shared initial and scoring purchases overlap or repeat in {path}")
        endpoints, fallback, training_curves = {}, {}, {}
        paired_labels = None
        for policy, record in run["results"].items():
            ledger = record["metrics"]
            acquisitions = record["acquisitions"]
            initial_labels = record["initial_labels"]
            if paired_labels is None:
                paired_labels = initial_labels
            if paired_labels != initial_labels or len(ledger) != len(acquisitions) + 1:
                raise ValueError(f"Invalid paired initial observations or curve in {path}")
            buys = {item["sample_id"] for item in acquisitions}
            if len(buys) != len(acquisitions) or buys.intersection(initial + scoring):
                raise ValueError(f"An acquisition was reused or had a non-pool identity in {path}")
            score_units = len(scoring) if policy in {"eer", "robust_eer"} else 0
            for step, row in enumerate(ledger):
                if (row["training_cost"] != len(initial) + step or row["scoring_cost"] != score_units
                        or row["reannotation_cost"] or row["total_cost"] != len(initial) + step + score_units):
                    raise ValueError(f"Incorrect annotation ledger in {path}")
                for cohort in row["outcomes"].values():
                    if (not cohort["patients"] or not all(0 <= value <= 1 for value in cohort["patients"].values())
                            or abs(cohort["brier"] - mean(cohort["patients"].values())) > 1e-12):
                        raise ValueError(f"Incorrect patient-macro loss in {path}")
            row = ledger[-1]
            endpoints[policy] = {"budget": row["total_cost"], "training": row["training_cost"],
                                 "scoring": score_units,
                                 "worst_patient_macro_brier": max(group["brier"] for group in row["outcomes"].values()),
                                 "hospitals": row["outcomes"]}
            training_curves[policy] = {
                entry["training_cost"]: max(group["brier"] for group in entry["outcomes"].values())
                for entry in ledger
            }
            fallback[policy] = sum(item["selection_rule"] == "entropy_fallback" for item in acquisitions)
        budgets = {endpoint["budget"] for endpoint in endpoints.values()}
        if len(budgets) != 1:
            raise ValueError(f"Policies have different total budget endpoints in {path}")
        same_training = {}
        for paid in ("eer", "robust_eer"):
            count = endpoints[paid]["training"]
            for comparator in ("random", "entropy", "entropy_full", "crossfit_robust_eer"):
                at_training = training_curves[comparator][count]
                at_total = endpoints[comparator]["worst_patient_macro_brier"]
                paid_loss = endpoints[paid]["worst_patient_macro_brier"]
                same_training[f"{paid} - {comparator}"] = {
                    "equal_training_delta": paid_loss - at_training,
                    "equal_total_delta": paid_loss - at_total,
                    "comparator_loss_change_with_extra_training": at_total - at_training,
                }
        pairing.append({"seed": run["seed"], "budget": budgets.pop(), "policies": endpoints,
                        "training_matched_comparison": same_training,
                        "fallback_rounds": fallback, "path": str(path), "sha256": digest(path)})
    if len(configs) != 1 or len({row["budget"] for row in pairing}) != 1:
        raise ValueError("Compare a single manifest, runner revision and budget")
    return {
        "scope": "Official training hospitals, patient-disjoint development outcomes",
        "seeds": [row["seed"] for row in pairing], "budget": pairing[0]["budget"],
        "means": {policy: mean(row["policies"][policy]["worst_patient_macro_brier"] for row in pairing)
                  for policy in pairing[0]["policies"]},
        "paired_deltas_to_entropy": {
            policy: [row["policies"][policy]["worst_patient_macro_brier"]
                     - row["policies"]["entropy"]["worst_patient_macro_brier"] for row in pairing]
            for policy in pairing[0]["policies"] if policy != "entropy"
        },
        "mean_training_matched_comparison": {
            contrast: {metric: mean(run["training_matched_comparison"][contrast][metric] for run in pairing)
                       for metric in pairing[0]["training_matched_comparison"][contrast]}
            for contrast in pairing[0]["training_matched_comparison"]
        },
        "runs": pairing,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in {path.resolve() for path in args.runs}:
        parser.error("Output must differ from the source runs")
    report = summarize(sorted(args.runs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
