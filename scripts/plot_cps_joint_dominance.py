"""Plot and tabulate the frozen joint screening results."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", type=Path, required=True)
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    args = parser.parse_args()
    synthetic = json.loads(args.synthetic.read_text(encoding="utf-8"))["summary"]
    real = json.loads(args.real.read_text(encoding="utf-8"))
    rows = []
    for setting in synthetic:
        methods = setting["methods"]
        comparator = min((k for k in methods if k != "joint" and not k.startswith("eps_")),
                         key=lambda k: methods[k]["query_ms"])
        for name, values in methods.items():
            rows.append(dict(**{key: setting[key] for key in (
                "scenario", "rank", "candidates", "domains", "queries", "setup_ms"
            )}, method=name, fastest_exact_comparator=comparator, **values))
    with args.table.open("w", newline="", encoding="utf-8") as stream:
        keys = dict.fromkeys(key for row in rows for key in row)
        writer = csv.DictWriter(stream, fieldnames=list(keys))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
    old, new, all_domains = "#a65c24", "#16667e", "#dce4e9"
    correlated = [r for r in synthetic if r["scenario"] == "correlated" and r["domains"] < 32]
    for domain_count in sorted({r["domains"] for r in correlated}):
        group = sorted((r for r in correlated if r["domains"] == domain_count), key=lambda r: r["candidates"])
        axes[0, 0].semilogx([r["candidates"] for r in group],
                           [r["speedup_vs_fastest"] for r in group], marker="o",
                           label=f"{domain_count} domains")
    axes[0, 0].axhline(1, color="#606b73", linestyle=":")
    axes[0, 0].set(title="Correlated rank-one workloads", xlabel="Candidate count",
                   ylabel="Query speedup vs. fastest baseline")
    axes[0, 0].legend(frameon=False, fontsize=8)

    rank_k = [r for r in synthetic if r["scenario"] == "rank-k correlated"]
    location = np.arange(len(rank_k))
    axes[0, 1].bar(location - .17, [r["speedup_vs_fastest"] for r in rank_k], .34,
                   label="Query only", color=new)
    axes[0, 1].bar(location + .17, [r["amortized_speedup"] for r in rank_k], .34,
                   label="With setup across 4 queries", color=old)
    axes[0, 1].axhline(1, color="#606b73", linestyle=":")
    axes[0, 1].set_xticks(location, [f"{r['rank']}\n{r['candidates']:,}" for r in rank_k])
    axes[0, 1].set(title="Actual batch information updates", xlabel="Update rank and candidate count",
                   ylabel="Speedup vs. fastest baseline")
    axes[0, 1].set_ylim(0, 1.23 * max(r["speedup_vs_fastest"] for r in rank_k))
    axes[0, 1].legend(frameon=False, fontsize=8)

    picked = [r for r in synthetic if (r["candidates"], r["domains"]) in
              {(100000, 16), (10000, 32), (1000, 64)} or r["scenario"] == "near_parallel"]
    location = np.arange(len(picked))
    axes[1, 0].barh(location, [r["domains"] for r in picked], height=.7, color=all_domains, label="Full")
    for offset, name, color in ((-.14, "independent", old), (.14, "joint", new)):
        axes[1, 0].barh(location + offset, [r["methods"][name]["active_domains"] for r in picked],
                        height=.23, color=color, label=name.title())
    axes[1, 0].set_yticks(location, [f"{r['candidates']:,} / {r['domains']} domains" for r in picked])
    axes[1, 0].invert_yaxis()
    axes[1, 0].set(title="Rank-one domain elimination", xlabel="Median active domains")
    axes[1, 0].legend(frameon=False, fontsize=8)

    location = np.arange(len(real))
    for offset, name, color in ((-.24, "dense", "#465462"), (0, "independent", old), (.24, "joint", new)):
        medians = [median(r["methods"][name]["query_ms"] for r in rows if r["queries"])
                   for rows in real.values()]
        axes[1, 1].bar(location + offset, medians, width=.23, color=color, label=name.title())
    axes[1, 1].set_xticks(location, ["CAMELYON17", "CIFAR-10N", "MIDOG 2025"])
    axes[1, 1].set(title="Small real calibration pools", ylabel="Median query time (ms)")
    axes[1, 1].legend(frameon=False, fontsize=8)
    for ax in axes.flat:
        ax.grid(alpha=.16, axis="y")
        ax.set_axisbelow(True)
    fig.savefig(args.figure, dpi=240)


if __name__ == "__main__":
    main()
