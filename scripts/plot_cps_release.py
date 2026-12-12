"""Generate the independent holdout scaling figure from the released table."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot(table, output):
    with table.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    methods = {
        "dense": ("Dense", "#333333"),
        "chunked": ("Chunked dense", "#6b7280"),
        "batched": ("Batched bounds", "#b45407"),
        "cascade": ("Domain screening", "#146781"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    panels = [
        ("isotropic", "width", "48", "candidates", "query_ms", "Isotropic, width 48",
         "Candidates", "Median query time (ms)"),
        ("shared", "width", "48", "candidates", "query_ms", "Shared direction, width 48",
         "Candidates", "Median query time (ms)"),
        ("shared", "candidates", "100000", "width", "query_ms", "Shared direction, 100,000 candidates",
         "Parameter width", "Median query time (ms)"),
        ("shared", "width", "48", "candidates", "amortized_6_ms", "Shared direction, setup and six queries",
         "Candidates", "Amortized time per query (ms)"),
    ]
    for axis, (scenario, fixed, value, x, y, title, xlabel, ylabel) in zip(
        axes.flat, panels, strict=True
    ):
        positions = set()
        for method, (label, color) in methods.items():
            points = sorted((int(row[x]), float(row[y])) for row in rows if row["threads"] == "1"
                            and row["scenario"] == scenario and row["method"] == method
                            and row[fixed] == value)
            xx, yy = zip(*points)
            positions.update(xx)
            axis.loglog(xx, yy, marker="o", color=color, label=label)
        axis.set_xticks(sorted(positions), [f"{position:,}" for position in sorted(positions)])
        axis.tick_params(axis="x", which="minor", labelbottom=False)
        axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
        axis.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8, frameon=False)
    fig.savefig(output, dpi=240)


def plot_diagnostics(table, summary, qr_checks, output):
    with table.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    profiles = json.loads(summary.read_text(encoding="utf-8"))["memory"]
    checks = json.loads(qr_checks.read_text(encoding="utf-8"))
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for axis, scenario, title in (
        (axes[0, 0], "isotropic", "Isotropic timing crossover"),
        (axes[0, 1], "shared", "Shared-direction timing crossover"),
    ):
        counts = [100, 1_000, 10_000, 100_000]
        widths = [24, 48, 96, 192, 384]
        timings = {(int(row["width"]), int(row["candidates"]), row["method"]): float(row["query_ms"])
                   for row in rows if row["threads"] == "1" and row["scenario"] == scenario}
        ratios = [[min(timings[width, count, "dense"], timings[width, count, "chunked"]) /
                   timings[width, count, "cascade"] for count in counts] for width in widths]
        axis.imshow(ratios, aspect="auto", cmap="RdBu", vmin=0, vmax=2)
        for i, line in enumerate(ratios):
            for j, value in enumerate(line):
                axis.text(j, i, f"{value:.2f}×", ha="center", va="center",
                          color="white" if value < 0.45 or value > 1.55 else "#252525")
        axis.set(title=title, xlabel="Candidates", ylabel="Parameter width")
        axis.set_xticks(range(len(counts)), [f"{count:,}" for count in counts])
        axis.set_yticks(range(len(widths)), widths)

    memory = axes[1, 0]
    sizes = sorted({profile["size"] for profile in profiles})
    for key, divisor, label in (("peak_rss_kib", 1024, "Maximum process peak"),
                                ("cache_bytes", 2**20, "Design cache")):
        maxima = [max(p[key] for p in profiles if p["size"] == size) / divisor for size in sizes]
        memory.loglog(sizes, maxima, marker="o", label=label)
    memory.set(title="Memory, shared direction at width 96", xlabel="Candidates", ylabel="MiB")
    memory.set_xticks(sizes, [f"{size:,}" for size in sizes])
    memory.tick_params(axis="x", which="minor", labelbottom=False)
    memory.legend(fontsize=8, frameon=False)

    stability = axes[1, 1]
    for field, label, marker in (("direct_risk", "Direct precision solve", "o"),
                                 ("qr_risk", "Augmented QR", "x")):
        stability.scatter([row["updated_condition_estimate"] for row in checks],
                          [max(abs(row[field] - row["cached_risk"]), 1e-16) for row in checks],
                          label=label, s=14, marker=marker)
    stability.set(yscale="log", title="Near-parallel reference checks", xlabel="Estimated condition number",
                  ylabel="Absolute error vs. cached risk")
    stability.legend(fontsize=8, frameon=False)
    fig.savefig(output, dpi=240)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--diagnostics", type=Path, nargs=3, metavar=("SUMMARY", "QR_CHECKS", "FIGURE"))
    args = parser.parse_args()
    plot(args.table, args.output)
    if args.diagnostics:
        plot_diagnostics(args.table, *args.diagnostics)
