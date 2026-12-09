"""Generate paper figures and traceable CSVs from validated development evidence."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


LABEL = {"camelyon17": "CAMELYON17", "cifar10n": "CIFAR-10N", "midog25": "MIDOG 2025",
         "dense": "Dense", "chunked": "Chunked", "screened": "Streaming bound",
         "screened_batch": "Batched bound", "restricted": "Restricted inner product",
         "scalar": "Direct solves", "pair_dense": "Exact pair", "pair_screened": "Screened pair",
         "pair_myopic": "Myopic pair", "pair_no_nuisance": "Pair without nuisance",
         "random": "Random", "entropy": "Full-pool entropy", "fixed": "Fixed reference schedule",
         "greedy": "Greedy information", "badge": "Frozen-head BADGE"}
COLORS = ["#566780", "#007d86", "#a5532f", "#5b4596", "#1a7046", "#b01f63", "#7f671b"]


def save(figure, root, stem):
    for suffix in ("pdf", "svg", "png"):
        figure.savefig(root / f"{stem}.{suffix}", dpi=300)
    plt.close(figure)


def csv_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def benchmark(data, out):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    for col, scenario in enumerate(("restricted", "general")):
        rows = [r for r in data["search"] if r["dimension"] == 48 and r["scenario"] == scenario]
        for i, method in enumerate(dict.fromkeys(r["method"] for r in rows)):
            values = [r for r in rows if r["method"] == method]
            n = [r["size"] for r in values]
            axes[0, col].loglog(n, [r["median_query_ms"] for r in values], "o-", label=LABEL[method],
                               color=COLORS[i], markersize=4)
            axes[1, col].loglog(n, [r["exact_scores_fraction"] for r in values], "o-",
                               color=COLORS[i], markersize=4)
        axes[0, col].set(title=scenario.capitalize() + " partners", ylabel="Query time (ms)")
        axes[1, col].set(xlabel="Candidate count", ylabel="Fraction scored exactly")
        axes[0, col].legend(fontsize=8)
    save(fig, out, "cps_search_scaling")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    memory = data["search_memory"]
    for i, method in enumerate(dict.fromkeys(r["method"] for r in memory)):
        rows = [r for r in memory if r["method"] == method]
        axes[0].semilogx([r["size"] for r in rows], [r["peak_rss_kib"] / 1024 for r in rows],
                         "o-", label=LABEL[method], color=COLORS[i], markersize=4)
    axes[0].set(xlabel="Candidate count", ylabel="Peak process RSS (MiB)", title="Memory including cached design")
    axes[0].legend(fontsize=8)
    for scenario, marker in (("restricted", "o"), ("general", "s")):
        rows = [r for r in data["search"] if r["scenario"] == scenario and r["method"] == "screened_batch"]
        counts = sorted({r["size"] for r in rows})
        axes[1].semilogx(counts, [min(r["optimum_recall"] for r in rows if r["size"] == n) for n in counts],
                         marker=marker, label=scenario.capitalize())
    axes[1].set(xlabel="Candidate count", ylabel="Exact optimum recall", ylim=(.95, 1.012),
                title="Minimum recall across matrix widths")
    axes[1].legend(fontsize=8)
    save(fig, out, "cps_search_validation")


def learning(data, out):
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for ax, (dataset, rows) in zip(axs.flat, data["replay"].items()):
        for i, method in enumerate(("random", "entropy", "fixed", "greedy", "pair_dense")):
            x = sorted({r["budget"] for r in rows})
            y = [mean(r["worst_brier"] for r in rows if r["budget"] == b and r["method"] == method) for b in x]
            ax.plot(x, y, "o-", label=LABEL[method], color=COLORS[i], markersize=4)
        ax.set(title=LABEL[dataset], ylabel="Mean worst-domain Brier", xlabel="Simulated annotation units")
    axs[0, 0].legend(fontsize=8)
    ax = axs[1, 1]
    rows = data["officehome"]
    x = sorted({r["budget"] for r in rows})
    for i, method in enumerate(("random", "entropy", "badge")):
        y = [100 * mean(r["worst_balanced_accuracy"] for r in rows
                        if r["budget"] == b and r["method"] == method) for b in x]
        ax.plot(x, y, "o-", label=LABEL[method], color=COLORS[i], markersize=4)
    ax.set(title="OfficeHome", xlabel="Simulated annotation units", ylabel="Mean worst balanced accuracy (%)")
    ax.legend(fontsize=8)
    save(fig, out, "cps_learning_curves")


def ablations(data, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.1), sharey=True, layout="constrained")
    methods = ("entropy", "fixed", "greedy", "pair_myopic", "pair_no_nuisance")
    for ax, (dataset, rows) in zip(axes, data["replay"].items(), strict=True):
        rows = [r for r in rows if r["budget"] == 130]
        keyed = {(r["seed"], r["method"]): r["worst_brier"] for r in rows}
        ax.axvline(0, linewidth=1, color="#677587")
        for i, method in enumerate(methods):
            diff = [keyed[s, "pair_dense"] - keyed[s, method] for s in range(42, 47)]
            ax.scatter(diff, np.full(len(diff), i), s=13, alpha=.65, color=COLORS[0])
            ax.scatter([mean(diff)], [i], s=53, marker="D", color=COLORS[1])
        ax.set(title=LABEL[dataset], xlabel="Pair minus comparator Brier")
    axes[0].set_yticks(range(len(methods)), [LABEL[m] for m in methods])
    axes[0].invert_yaxis()
    save(fig, out, "cps_paired_effects")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    for ax, (dataset, rows) in zip(axes, data["surrogate_association"].items(), strict=True):
        for row in rows:
            if row["method"] == "pair_dense":
                ax.scatter(row["gains"], row["changes"], s=9, alpha=.34, label=f"Seed {row['seed']}")
        ax.axhline(0, color="#677587", linewidth=1)
        ax.set(title=LABEL[dataset], xlabel="Predicted variance reduction", ylabel="Observed Brier reduction")
    save(fig, out, "cps_surrogate_and_brier")


def export(data, tables):
    search = [{**row, "artifact": data["run_root"] + "/search_batched.json"} for row in data["search"]]
    csv_table(tables / "cps_search.csv", search)
    memory = [{k: v for k, v in row.items() if k != "choice"} for row in data["search_memory"]]
    csv_table(tables / "cps_memory.csv",
              [{**r, "artifact": f"{data['run_root']}/memory/{r['method']}.json"} for r in memory])
    replay = []
    for dataset, rows in data["replay"].items():
        for row in rows:
            group = ("midog" if dataset == "midog25" else "ablations" if row["method"] in
                     ("pair_myopic", "pair_no_nuisance") else "replay")
            artifact = f"{data['run_root']}/{group}/{dataset}-{row['seed']}.json"
            for d, values in row["domains"].items():
                replay.append({**{k: v for k, v in row.items() if k != "domains"},
                               "dataset": dataset, "domain": d, **values, "artifact": artifact})
    csv_table(tables / "cps_replay_by_domain.csv", replay)
    office = []
    for row in data["officehome"]:
        fold = row["fold"].replace(" ", "_")
        source = f"{data['run_root']}/officehome/{fold}-{row['seed']}.json"
        for domain, values in row["scores"].items():
            office.append({**{k: v for k, v in row.items() if k != "scores"},
                           "domain": domain, **values, "artifact": source})
    csv_table(tables / "officehome_larger_budgets.csv", office)
    curves = []
    for dataset, rows in data["replay"].items():
        for method, seed in sorted({(r["method"], r["seed"]) for r in rows}):
            series = sorted((r["budget"], r["worst_brier"]) for r in rows
                            if r["method"] == method and r["seed"] == seed)
            costs, losses = np.array(series).T
            group = ("midog" if dataset == "midog25" else "ablations" if method in
                     ("pair_myopic", "pair_no_nuisance") else "replay")
            curves.append({"dataset": dataset, "method": method, "seed": seed, "budget_start": int(costs[0]),
                           "budget_end": int(costs[-1]), "mean_integrated_worst_brier":
                           float(np.trapezoid(losses, costs) / (costs[-1] - costs[0])),
                           "artifact": f"{data['run_root']}/{group}/{dataset}-{seed}.json"})
    csv_table(tables / "cps_learning_curve_area.csv", curves)


def domain_and_cost(data, out):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.7), layout="constrained")
    methods = ("random", "entropy", "fixed", "greedy", "pair_dense")
    panels = []
    for dataset, rows in data["replay"].items():
        endpoint = [r for r in rows if r["budget"] == 130]
        domains = list(endpoint[0]["domains"])
        values = np.array([[mean(r["domains"][d]["brier"] for r in endpoint if r["method"] == method)
                            for d in domains] for method in methods])
        panels.append((dataset, endpoint, domains, values))
    maximum = max(float(np.max(p[3])) for p in panels)
    for column, (dataset, rows, domains, matrix) in enumerate(panels):
        top, bottom = axes[:, column]
        image = top.imshow(matrix, aspect="auto", cmap="viridis", vmin=0, vmax=maximum)
        labels = [d if len(d) <= 16 else "\n".join(d.split()[:2]) for d in domains]
        top.set_xticks(range(len(domains)), labels, rotation=30, ha="right", fontsize=7)
        top.set_yticks(range(len(methods)), [LABEL[m] for m in methods] if column == 0 else [])
        top.set_title(LABEL[dataset])
        price = data["scope"][dataset]["reference_cost"]
        for i, method in enumerate(methods):
            chosen = [r for r in rows if r["method"] == method]
            bottom.scatter([price * r["references"] for r in chosen], [r["worst_brier"] for r in chosen],
                           label=LABEL[method], color=COLORS[i], s=16, alpha=.55)
        bottom.set(xlabel="Units spent on references", ylabel="Worst-domain Brier")
    fig.colorbar(image, ax=axes[0], label="Mean domain Brier", shrink=.8)
    axes[1, 0].legend(fontsize=7)
    save(fig, out, "cps_domains_and_spend")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--figures", type=Path, default=Path("paper/figures"))
    parser.add_argument("--tables", type=Path, default=Path("paper/tables"))
    args = parser.parse_args()
    data = json.loads(args.evidence.read_text())
    for root in (args.figures, args.tables):
        root.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    benchmark(data, args.figures)
    learning(data, args.figures)
    ablations(data, args.figures)
    domain_and_cost(data, args.figures)
    export(data, args.tables)


if __name__ == "__main__":
    main()
