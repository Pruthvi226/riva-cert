"""Build optimizer and acquisition evidence from completed development runs."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np


RUNS = Path("runs/competitive_release")
DEST = Path("docs/evidence/competitive_release")
DATASETS = ("officehome", "camelyon17", "cifar10n", "midog25")
PREDICTIVE = ("camelyon17", "midog25")
METRICS = ("worst_brier", "worst_balanced_accuracy", "macro_f1", "minority_recall")


def table(filename, records):
    with (DEST/filename).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for record in records for k in record)))
        writer.writeheader()
        writer.writerows(records)


def load(name, digests):
    raw = (RUNS/f"{name}.json").read_bytes()
    digests[name] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw)


def interval_for_pair(left, right, rng, replicates=2000):
    domains = sorted(left)
    if min(len(left[key]) for key in domains) < 5:
        return None
    a, b = [], []
    for domain in domains:
        x, y = np.asarray(left[domain]), np.asarray(right[domain])
        draws = rng.integers(len(x), size=(replicates, len(x)))
        a.append(x[draws, 0].mean(axis=1))
        b.append(y[draws, 0].mean(axis=1))
    return (np.max(a, axis=0)-np.max(b, axis=0)).tolist()


def annotation_target(curve, metric, target):
    if metric == "worst_brier":
        return next((row["cost"] for row in curve if row[metric] <= target), None)
    return next((row["cost"] for row in curve if row[metric] is not None and row[metric] >= target), None)


def analyze():
    config_path = Path("configs/competitive_benchmark.json")
    spec = json.loads(config_path.read_bytes())
    digests, opt, optimizer_runs, traces, predictive, effects, target_hits = {}, [], [], [], [], [], []
    for name in DATASETS:
        observed = load(name, digests)
        optimizer_runs.append(observed)
        for case in observed["rows"]:
            for method, result in case["methods"].items():
                row = {k: v for k, v in case.items() if k != "methods"}
                opt.append(dict(dataset=name, **row, method=method, peak_process_rss_kib=observed["peak_rss_kib"],
                                **{k: v for k, v in result.items() if not isinstance(v, list)}))
    for name in PREDICTIVE:
        observed = load("predictive-"+name, digests)
        rows = observed["records"]
        methods = sorted({r["method"] for r in rows})
        for method in methods:
            series = [r for r in rows if r["method"] == method]
            for r in series:
                traces.append(dict(dataset=name, **{k: v for k, v in r.items() if k != "outcome_specimens"}))
                for metric, goal in spec["predictive_targets"][name].items():
                    hit = annotation_target(r["curve"], metric, goal)
                    target_hits.append(dict(dataset=name, method=method, fold=r["fold"], seed=r["seed"],
                                            metric=metric, target=goal, first_hit=hit,
                                            censor_cost=r["curve"][-1]["cost"]))
            for comparison, cap, cpu in (
                *[(f"annotation_{n}", n, np.inf) for n in spec["budgets"]],
                ("planning_cpu", spec["budgets"][-1], spec["planning_cpu_seconds"]),
                ("joint_caps", spec["budgets"][1], spec["planning_cpu_seconds"]),
            ):
                selected = [[r for r in run["curve"] if r["cost"] <= cap and r["planning_cpu"]+r["refit_cpu"] <= cpu]
                            for run in series]
                endpoints = [r[-1] for r in selected]
                auc = [np.trapezoid([r[METRICS[0]] for r in curve])/curve[-1]["cost"]
                       for curve in selected if curve[-1]["cost"] > 0]
                metrics = {k: mean([r[k] for r in endpoints]) if all(r[k] is not None for r in endpoints) else None
                           for k in METRICS}
                predictive.append(dict(dataset=name, method=method, regime=comparison,
                                       mean_cost=mean([r["cost"] for r in endpoints]),
                                       mean_planning_cpu=mean([r["planning_cpu"] for r in endpoints]),
                                       mean_planning_and_refit_cpu=mean([r["planning_cpu"]+r["refit_cpu"] for r in endpoints]),
                                       mean_brier_curve_area=mean(auc) if len(auc) == len(endpoints) else None,
                                       **metrics))
            if method == "information_wide":
                continue
            alternatives = {(r["fold"], r["seed"]): r for r in rows if r["method"] == "information_wide"}
            paired, by_fold = [], {}
            for r in series:
                other = alternatives[r["fold"], r["seed"]]
                paired.append(other["curve"][-1]["worst_brier"]-r["curve"][-1]["worst_brier"])
                draws = interval_for_pair(other["outcome_specimens"], r["outcome_specimens"],
                                          np.random.default_rng([10539, r["fold"]]))
                if draws is not None:
                    by_fold.setdefault(str(r["fold"]), []).append(draws)
            tail = .05/(2*(len(methods)-1)*len(spec["seeds_by_role"]))
            adjusted = {fold: np.quantile(np.mean(draws, axis=0), [tail, 1-tail]).tolist()
                        for fold, draws in by_fold.items()}
            effects.append(dict(dataset=name, control=method, differences=paired,
                                mean=mean(paired), conditional_bonferroni=adjusted))
    table("optimization.csv", opt)
    table("predictive.csv", predictive)
    table("target_hits.csv", target_hits)
    hit_keys = {(r["dataset"], r["method"], r["fold"], r["seed"], r["metric"]): r for r in target_hits}
    matched_costs = []
    for row in target_hits:
        if row["method"] == "information_wide":
            continue
        reference = hit_keys[row["dataset"], "information_wide", row["fold"], row["seed"], row["metric"]]
        cost, wide_cost = row["first_hit"], reference["first_hit"]
        matched_costs.append(dict(dataset=row["dataset"], control=row["method"], fold=row["fold"],
                                  seed=row["seed"], metric=row["metric"], control_hit=cost, wide_hit=wide_cost,
                                  annotation_units_saved=cost-wide_cost if cost is not None and wide_cost is not None else None))
    table("paired_target_costs.csv", matched_costs)
    output = dict(inputs=digests, config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                  optimizers=optimizer_runs, paired_effects=effects, curves=traces)
    (DEST/"run_summary.json").write_text(json.dumps(output, allow_nan=False, separators=(",", ":"))+"\n",
                                         encoding="utf-8")
    return opt, predictive


def plots(opt, predictive):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    labels = {"exhaustive": "Vectorized exhaustive", "exchange": "Domain exchange",
              "cached_exchange": "Exchange with cached factorizations"}
    for dataset, ax in zip(DATASETS, axes.flat, strict=True):
        for method, label in labels.items():
            rows = sorted((r for r in opt if r["dataset"] == dataset and r["method"] == method
                           and r["case"].startswith("catalog")), key=lambda r: r["batches"])
            ax.plot([r["batches"] for r in rows], [r["total_ms"] for r in rows], marker="o", label=label)
        caption = {"officehome": "OfficeHome", "camelyon17": "CAMELYON17", "cifar10n": "CIFAR-10N", "midog25": "MIDOG 2025"}
        ax.set(title=caption[dataset], xscale="log", yscale="log", xlabel="Feasible catalog batches", ylabel="Total wall time (ms)")
        ax.grid(alpha=.2)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(DEST/"optimization.png", dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4), layout="constrained")
    for dataset, ax in zip(PREDICTIVE, axes, strict=True):
        rows = sorted((r for r in predictive if r["dataset"] == dataset and r["regime"] == "annotation_18"),
                      key=lambda r: r["worst_brier"])
        base = next(r["worst_brier"] for r in rows if r["method"] == "random")
        ax.barh([r["method"].replace("_", " ") for r in rows],
                [r["worst_brier"]-base for r in rows],
                color=["#16636c" if r["method"].startswith("information_") else "#8a7252" for r in rows])
        ax.axvline(0, color=".3", lw=1)
        ax.invert_yaxis()
        ax.set(title=caption[dataset], xlabel="Worst-domain Brier difference vs. random")
        ax.grid(axis="x", alpha=.2)
    fig.savefig(DEST/"predictions.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    plots(*analyze())
