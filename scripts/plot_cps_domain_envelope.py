"""Plot the measured crossover and spectral-bound ablation."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np


def plot(source, output):
    evidence = json.loads(source.read_text(encoding="utf-8"))
    config = evidence["config"]
    results = {(r["scenario"], r["target_rank"], r["size"]): r for r in evidence["summary"]}
    scenarios = list(config["targets"])
    sizes = config["sizes"]
    ranks = config["target_ranks"]
    row_names = [f"{scenario.replace('_', ' ').title()}, rank {rank}"
                 for scenario in scenarios for rank in ranks]
    ratios = np.array([[results[scenario, rank, n]["speed_vs_best_comparator"] for n in sizes]
                       for scenario in scenarios for rank in ranks])
    n = max(sizes)
    spectral = [results[scenario, rank, n]["median_active_domains"]
                for scenario in scenarios for rank in ranks]
    trace = [results[scenario, rank, n]["median_trace_cap_domains"]
             for scenario in scenarios for rank in ranks]
    total = [config["targets"][scenario] for scenario in scenarios for _ in ranks]
    fig, (speed, domains) = plt.subplots(1, 2, figsize=(9.5, 4.6), layout="constrained",
                                        gridspec_kw={"width_ratios": [1.12, 1]})
    norm = TwoSlopeNorm(vmin=min(.4, float(ratios.min())), vcenter=1, vmax=max(2., float(ratios.max())))
    cmap = plt.get_cmap("RdBu")
    speed.imshow(ratios, aspect="auto", cmap=cmap, norm=norm)
    for row, line in enumerate(ratios):
        for col, value in enumerate(line):
            rgb = cmap(norm(value))[:3]
            luminance = sum(channel * weight for channel, weight in zip(rgb, (.213, .715, .072)))
            speed.text(col, row, f"{value:.2f}×", ha="center", va="center",
                       color="black" if luminance > .55 else "white")
    speed.set(title="Query speed vs. fastest comparator", xlabel="Candidate count")
    speed.set_xticks(range(len(sizes)), [f"{size:,}" for size in sizes])
    speed.set_yticks(range(len(row_names)), row_names)
    positions = np.arange(len(row_names))
    domains.barh(positions, total, height=.66, color="#e1e6ec", label="All domains")
    domains.barh(positions + .15, trace, height=.24, color="#a35e22", label="Trace bound")
    domains.barh(positions - .15, spectral, height=.24, color="#175c74", label="Spectral bound")
    domains.set(title=f"Domains retained at {n:,} candidates", xlabel="Median active domain count")
    domains.set_yticks(positions, [])
    domains.set_xlim(0, max(total) + .25)
    domains.set_ylim(speed.get_ylim())
    domains.legend(frameon=False, loc="lower right")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=240)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("figure", type=Path)
    args = parser.parse_args()
    plot(args.evidence, args.figure)
