"""Aggregate matched development effects with specimen-level paired resampling."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np


RUNS = Path("runs/final_consolidation")
DEST = Path("docs/evidence/final_consolidation")
CONFIG = Path("configs/final_consolidation.json")
METRICS = ("worst_brier", "worst_balanced_accuracy", "balanced_accuracy", "macro_f1", "minority_recall")
CONTRASTS = {
    "calibration_cost_information": [(1, "information", "calibration_blind"), (-1, "information", "training")],
    "scoring_cost_risk": [(1, "risk", "scoring_blind"), (-1, "risk", "training")],
    "calibration_use_information": [(1, "information", "calibration"), (-1, "information", "calibration_blind")],
    "calibration_use_risk": [(1, "risk", "calibration"), (-1, "risk", "calibration_blind")],
    "scoring_use_risk": [(1, "risk", "scoring"), (-1, "risk", "scoring_blind")],
    "risk_selection_training": [(1, "risk", "training"), (-1, "information", "training")],
    "calibration_scoring_interaction": [(1, "risk", "both"), (-1, "risk", "both_calibration"),
                                       (-1, "risk", "both_scoring"), (1, "risk", "both_blind")],
    "risk_with_scoring_total": [(1, "risk", "scoring"), (-1, "information", "training")],
}


def write_csv(name, rows):
    with (DEST/name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_effect(sets, terms, config, rng):
    """Resample units jointly within a fold, holding fitted models fixed."""
    domains = sorted(sets[0])
    sizes = [len(sets[0][domain]) for domain in domains]
    if min(sizes) < config["minimum_outcome_units_per_domain"]:
        return None
    n = config["bootstrap_replicates"]
    block = np.stack([
        np.stack([np.asarray(outcomes[domain], float)[draws, 0].mean(axis=1) for outcomes in sets])
        for domain, size in zip(domains, sizes, strict=True)
        for draws in (rng.integers(size, size=(n, size)),)
    ], axis=0)
    sampled = block.max(axis=0)
    return (np.asarray(terms)[:, None]*sampled).sum(axis=0)


def mean_available(values):
    available = [x for x in values if x is not None]
    return mean(available) if len(available) == len(values) else None


def analyze():
    frozen = CONFIG.read_bytes()
    config = json.loads(frozen)
    hashes = hashlib.sha256(frozen).hexdigest()
    summary, curves, effects, public, provenance = [], [], [], [], {}
    for dataset in config["datasets"]:
        payload = (RUNS/f"{dataset}.json").read_bytes()
        artifact = json.loads(payload)
        if artifact["config_sha256"] != hashes:
            raise ValueError("Run artifacts do not match the frozen configuration")
        provenance[dataset] = {k: artifact[k] for k in ("cpu", "peak_rss_kib", "provenance")}
        provenance[dataset]["sha256"] = hashlib.sha256(payload).hexdigest()
        rows = artifact["records"]
        index = {(r["fold"], r["seed"], r["lane"], r["method"], r["allocation"]): r for r in rows}
        if len(index) != len(rows):
            raise ValueError("Duplicate completed trajectories")
        grouped = defaultdict(list)
        for row in rows:
            data = {k: v for k, v in row.items() if k != "endpoints"}
            data["endpoints"] = {b: v["metrics"] for b, v in row["endpoints"].items()}
            public.append(data)
            grouped[row["lane"], row["method"], row["allocation"]].append(row)
            if row["total_cost"] != config["budgets"][-1] or (
                row["ledger"][0]+row["ledger"][1]+2*row["ledger"][2]+row["scoring_cost"] != row["total_cost"]
            ):
                raise ValueError("Annotation budget failed the independent ledger check")
        for (lane, method, allocation), group in grouped.items():
            for budget in config["budgets"]:
                summary.append(dict(dataset=dataset, lane=lane, method=method, allocation=allocation,
                                    budget=budget, runs=len(group),
                                    **{k: mean_available([r["curve"][budget][k] for r in group]) for k in METRICS},
                                    seconds=mean(r["wall_seconds"] for r in group),
                                    cpu_seconds=mean(r["cpu_seconds"] for r in group),
                                    selection_ms=mean(r["selection_ms"] for r in group),
                                    refit_ms=mean(r["refit_ms"] for r in group),
                                    repeat_purchases=mean(r["ledger"][1] for r in group)))
            for budget in range(len(group[0]["curve"])):
                curves.append(dict(dataset=dataset, lane=lane, method=method, allocation=allocation, budget=budget,
                                   **{k: mean_available([r["curve"][budget][k] for r in group]) for k in METRICS}))
        keys = sorted({(r["fold"], r["seed"]) for r in rows})
        budget = str(config["budgets"][-1])
        comparisons = {name: ("factorial", terms) for name, terms in CONTRASTS.items()}
        comparisons.update({f"baseline_{method}": ("baselines", [(1, method, "training"), (-1, "random", "training")])
                            for lane, method, _ in grouped if lane == "baselines" and method != "random"})
        for comparison, (lane, terms) in comparisons.items():
            deltas, change_counts, fold_draws = [], [], defaultdict(list)
            for fold, seed in keys:
                arms = [index[fold, seed, lane, m, a] for _, m, a in terms]
                deltas.append(sum(w*r["endpoints"][budget]["metrics"]["worst_brier"]
                                  for (w, _, _), r in zip(terms, arms, strict=True)))
                if len(arms) == 2:
                    first, second = map(lambda row: dict(row["choices"]), arms)
                    change_counts.append(sum(first[i] != second[i] for i in first.keys() & second.keys()))
                draws = bootstrap_effect([r["endpoints"][budget]["specimens"] for r in arms],
                                         [w for w, _, _ in terms], config,
                                         np.random.default_rng([62497, fold]))
                if draws is not None:
                    fold_draws[fold].append(draws)
            intervals = {str(fold): np.quantile(np.mean(draws, axis=0), [.025, .975]).tolist()
                         for fold, draws in fold_draws.items()}
            tail = .05/(2*len(comparisons)*len(config["seeds_by_role"]))
            adjusted = {str(fold): np.quantile(np.mean(draws, axis=0), [tail, 1-tail]).tolist()
                        for fold, draws in fold_draws.items()}
            effects.append(dict(dataset=dataset, comparison=comparison, lane=lane, mean=mean(deltas),
                                sd=stdev(deltas), deltas=deltas, changed_common_choices=change_counts,
                                conditional_fold_ci=intervals, conditional_fold_bonferroni_ci=adjusted))
    write_csv("endpoints.csv", summary)
    write_csv("curves.csv", curves)
    output = dict(config_sha256=hashes, provenance=provenance, effects=effects, trajectories=public)
    (DEST/"report.json").write_text(json.dumps(output, allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")
    return summary, curves, effects


def figures(curves, effects):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = {"camelyon17": "CAMELYON17", "midog25": "MIDOG 2025"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    pairs = [("information", "training", "Information, training"), ("risk", "training", "Risk, training"),
             ("risk", "scoring_blind", "Risk, blinded audit"), ("risk", "scoring", "Risk, used audit")]
    for (dataset, caption), ax in zip(names.items(), axes, strict=True):
        for method, allocation, label in pairs:
            rows = sorted((r for r in curves if (r["dataset"], r["lane"], r["method"], r["allocation"])
                           == (dataset, "factorial", method, allocation)), key=lambda r: r["budget"])
            ax.plot([r["budget"] for r in rows], [r["worst_brier"] for r in rows], label=label)
        ax.set(title=caption, xlabel="Added annotation units", ylabel="Mean worst-domain Brier")
        ax.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(DEST/"learning_curves.png", dpi=180)
    fig.savefig(Path("paper/overleaf/figures")/"consolidation_curves.pdf", metadata={"CreationDate": None})
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    labels = [name.replace("_", " ") for name in CONTRASTS]
    for j, (dataset, caption) in enumerate(names.items()):
        rows = {r["comparison"]: r for r in effects if r["dataset"] == dataset}
        ax.scatter([rows[name]["mean"] for name in CONTRASTS], np.arange(len(labels))+(j-.5)*.25, label=caption)
    ax.axvline(0, color=".5", lw=1)
    ax.set(yticks=range(len(labels)), yticklabels=labels, xlabel="Paired change in worst-domain Brier")
    ax.invert_yaxis()
    ax.legend(frameon=False)
    ax.grid(axis="x", alpha=.2)
    fig.savefig(DEST/"allocation_effects.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    _, curves, effects = analyze()
    figures(curves, effects)
