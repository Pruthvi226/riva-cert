"""Summarize an expanded-supervision replay using paired development units."""

import csv
from hashlib import sha256
import json
from pathlib import Path

import matplotlib
import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_expanded_supervision import CONFIG, DATASETS, DEST, protocol
from run_final_consolidation import domain_metrics

matplotlib.use("Agg")
import matplotlib.pyplot as plt


EVIDENCE = Path("docs/evidence/expanded_supervision")
KEYS = ("worst_balanced_accuracy", "worst_brier", "macro_f1", "minority_recall", "auprc", "total_cpu")
TITLES = dict(zip(DATASETS, ("CAMELYON17", "MIDOG 2025", "CIFAR-10N", "OfficeHome"), strict=True))


def write_csv(filename, rows):
    with (EVIDENCE/filename).open("w", newline="", encoding="utf-8") as stream:
        out = csv.DictWriter(stream, list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def ba_area(values, stops):
    return np.trapezoid(values, stops, axis=0)/(stops[-1]-stops[0])


def boot_area(row, draws, stops):
    means = []
    for domain, weights in enumerate(draws):
        stats = np.asarray([stop[domain] for stop in row["group_stats"]])
        product = weights@stats.transpose(1, 0, 2).reshape(len(stats[0]), -1)
        means.append(product.reshape(len(weights), len(stops), 4).transpose(1, 0, 2))
    return ba_area(domain_metrics(np.stack(means))[..., 1].min(axis=0), stops)


def summarize(dataset, cfg, digest, all_curves, all_pairs):
    source = DEST/f"{dataset}.json"
    data = source.read_bytes().replace(b"\r\n", b"\n")
    run = json.loads(data)
    rows = {(r["opening_votes"], r["seed"], r["method"]): r for r in run["rows"]}
    sizes = [cfg["opening_votes"], cfg["expanded_opening_votes"]]
    methods = cfg["methods"]
    seeds = cfg["seeds"]
    stops = cfg["checkpoints"]
    expected = {(size, seed, method) for size in sizes for seed in seeds for method in methods}
    if run["protocol_sha256"] != digest or rows.keys() != expected or len(rows) != len(run["rows"]):
        raise ValueError(f"Missing, duplicate or nonmatching trajectories for {dataset}")
    for seed in seeds:
        if len({rows[size, seed, m]["menu_sha256"] for size in sizes for m in methods}) != 1:
            raise ValueError("Candidate inventories differ across supervision arms")
        for size in sizes:
            for field in ("paid_opening", "threshold"):
                if len({rows[size, seed, m][field] for m in methods}) != 1:
                    raise ValueError(f"Unmatched {field}")
    sizes_by_domain = list(run["outcome_domains"].values())
    rng = np.random.default_rng(cfg["bootstrap_seed"])
    draws = [rng.multinomial(n, np.full(n, 1/n), size=cfg["bootstrap_draws"])/n
             for n in sizes_by_domain] if min(sizes_by_domain) >= 5 else []
    score, boot, summary = {}, {}, {}
    for size in sizes:
        results = {}
        for method in methods:
            selected = [rows[size, seed, method] for seed in seeds]
            hits = []
            for seed, row in zip(seeds, selected, strict=True):
                curve = row["curve"]
                if [v["cost"] for v in curve] != list(range(cfg["updates"]+1)):
                    raise ValueError("Incorrect observed vote budget")
                score[size, seed, method] = float(ba_area([curve[k]["worst_balanced_accuracy"] for k in stops], stops))
                if draws:
                    boot[size, seed, method] = boot_area(row, draws, stops)
                hits.append(next((r["cost"]+row["paid_opening"] for r in curve
                                  if r["worst_balanced_accuracy"] >= cfg["target_balanced_accuracy"]
                                  and r["minority_recall"] >= cfg["target_minority_recall"]), None))
                all_curves.extend(dict(cohort=dataset, opening_votes=size, seed=seed, method=method,
                                       total_paid=row["paid_opening"]+r["cost"], **r) for r in curve)
            results[method] = dict(area=float(np.mean([score[size, seed, method] for seed in seeds])),
                                   opening_ba=float(np.mean([r["curve"][0]["worst_balanced_accuracy"] for r in selected])),
                                   **{key: float(np.mean([r["curve"][-1][key] for r in selected])) for key in KEYS},
                                   target_total_costs=hits, retries=sum(r["retries"] for r in selected))
        top = max(methods[1:], key=lambda m: results[m]["area"])
        summary[size] = dict(results=results, best_control=top, gap=results["E"]["area"]-results[top]["area"],
                             opening_cost=int(rows[size, seeds[0], "E"]["paid_opening"]))
    family = len(sizes)*len(methods[1:])*len(DATASETS)
    tail = .05/(2*family)
    for size in sizes:
        for method in methods[1:]:
            differences = [score[size, seed, "E"]-score[size, seed, method] for seed in seeds]
            lower = upper = None
            valid = 0
            if draws:
                effect = np.mean([boot[size, seed, "E"]-boot[size, seed, method] for seed in seeds], axis=0)
                finite = effect[np.isfinite(effect)]
                valid = len(finite)
                if valid >= .99*len(effect):
                    lower, upper = np.quantile(finite, [tail, 1-tail])
            all_pairs.append(dict(cohort=dataset, opening_votes=size, comparator=method,
                                  riva_minus_control=float(np.mean(differences)), lower=lower, upper=upper,
                                  paired_seed_effects=json.dumps(differences), valid_bootstraps=valid))
    return dict(arms=summary, outcome_domains=run["outcome_domains"], pool_rows=run["pool_rows"],
                pool_units=run["pool_units"], scoring_units=run["scoring_units"], representation=run["representation"],
                width=run["width"], cpu_seconds=run["cpu_seconds"], hardware=run["hardware"],
                local_source_sha256=sha256(data).hexdigest(),
                trajectories=len(rows), additional_adaptive_votes=len(rows)*cfg["updates"],
                modeled_paid_cost=sum(r["paid_opening"]+cfg["updates"] for r in rows.values()))


def plot(report, curves, cfg):
    fig, panels = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for ax, dataset in zip(panels.flat, DATASETS, strict=True):
        styles = [("#75669a", cfg["opening_votes"]), ("#007675", cfg["expanded_opening_votes"])]
        for color, size in styles:
            best = report[dataset]["arms"][size]["best_control"]
            for method, style, label in (("E", "-", "RIVA"), (best, "--", best.upper())):
                ys = [np.mean([r["worst_balanced_accuracy"] for r in curves if
                               (r["cohort"], r["opening_votes"], r["method"], r["cost"]) == (dataset, size, method, step)])
                      for step in range(cfg["updates"]+1)]
                ax.plot(range(cfg["updates"]+1), ys, color=color, ls=style, label=f"{size} opening votes, {label}")
        ax.set_title(TITLES[dataset])
        ax.set_xlabel("Additional acquisition votes")
        ax.set_ylabel("Worst-domain balanced accuracy")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False)
    fig.savefig(EVIDENCE/"learning_curves.pdf")
    fig.savefig(EVIDENCE/"learning_curves.png", dpi=200)
    plt.close(fig)


def main():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    cfg, digest = protocol()
    curves, pairs = [], []
    with threadpool_limits(cfg["threads"]):
        results = {dataset: summarize(dataset, cfg, digest, curves, pairs) for dataset in DATASETS}
    write_csv("curves.csv", curves)
    write_csv("paired_area.csv", pairs)
    plot(results, curves, cfg)
    report = dict(protocol=str(CONFIG), protocol_sha256=digest, cohorts=results, paired_area=pairs)
    (EVIDENCE/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
