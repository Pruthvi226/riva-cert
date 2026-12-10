"""Generate the independent holdout scaling figure from the released table."""

import argparse
import csv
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.table, args.output)
