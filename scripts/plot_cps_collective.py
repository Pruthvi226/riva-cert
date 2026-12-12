"""Render vector figures from the frozen collective-screening evidence."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT = Path("docs/evidence")
BLUE, RED, GREEN, GREY = "#225B8E", "#B64037", "#257A64", "#667884"
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "cps-collective-v1",
                     "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left"})


def save(figure, name):
    path = OUT / name
    figure.savefig(path, bbox_inches="tight", metadata={"Date": None})
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join(line.rstrip() for line in lines) + "\n", encoding="utf-8", newline="\n")
    plt.close(figure)


def benchmark(result):
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7), layout="constrained")
    strict, gap, strength, runtime, crossover, memory = axes.flat
    strict.bar(["Rank one", "Convex hull"], [-.01, .09], color=[GREEN, RED])
    strict.axhline(0, color=GREY, linewidth=.8)
    strict.set(title="Separation with three retained domains", ylabel="Normalized max–min advantage")

    ks = range(7)
    p, beta = 7, .5
    witnesses = [beta*k/(4*p*(k+1)) if 1 <= k <= p-2 else 0 for k in ks]
    gap.bar(list(ks), witnesses, color=BLUE)
    gap.set(title="Constructed gap at width seven", xlabel="Rank allowance", ylabel="Relaxed violation witness")
    gap.annotate("Completeness at rank 6", (6, 0), xytext=(3.1, .003),
                 arrowprops={"arrowstyle": "->", "color": GREY}, fontsize=9)

    rows = result["records"]
    labels = ["Independent", "Pairwise", "Mixture", "Rank-aware", "Finite full"]
    totals = [sum(bool(r[k]) for r in rows) for k in ("independent", "pairwise", "mixture")]
    totals += [sum(r["rank_margin"] is not None for r in rows), sum(r["finite_margin"] < 0 for r in rows)]
    strength.barh(labels[::-1], totals[::-1], color=[GREY, GREEN, BLUE, BLUE, BLUE])
    strength.set(title="Strict deletions across 54 runs", xlabel="Runs allowing one deletion", xlim=(0, 55))
    for index, count in enumerate(totals[::-1]):
        strength.text(count + 1, index, str(count), va="center", fontsize=9)

    subset = [r for r in result["summary"] if r["case"] == "entry" and r["rank"] == 4]
    sizes = [r["candidates"] for r in subset]
    for field, label, color in (("dense", "Dense", GREY), ("chunked", "Chunked", BLUE),
                                ("rank_reduced_search", "Reduced scoring", GREEN),
                                ("rank_certificate", "Certificate setup", RED)):
        runtime.loglog(sizes, [r["timings_ms"][field] for r in subset], "o-", label=label, color=color)
    runtime.set(title="Rank-four runtime", xlabel="Candidates", ylabel="Median milliseconds")
    runtime.legend(frameon=False, fontsize=8)

    largest = [r for r in result["summary"] if r["candidates"] == 100000]
    names = ["Three (1)", "Entry (1)", "Entry (2)", "Entry (4)", "Rotated (2)", "Control (1)"]
    ratios = []
    for row in largest:
        times = row["timings_ms"]
        ratios.append((times["rank_certificate"] + times["rank_reduced_search"]) /
                      min(times["dense"], times["chunked"]))
    crossover.barh(names[::-1], ratios[::-1], color=RED)
    crossover.axvline(1, color=GREY, linewidth=1, linestyle="--")
    crossover.set(title="Single-use crossover at 100,000", xlabel="New / fastest full runtime")

    memory.loglog(sizes, [n * 57 * 8 / 1e6 for n in sizes], "o-", color=BLUE, label="Dense")
    memory.loglog(sizes, [min(n, 512) * 57 * 8 / 1e6 for n in sizes], "o-", color=GREEN, label="Chunked")
    memory.set(title="Temporary score-table storage", xlabel="Candidates", ylabel="Calculated MB, 57 domains")
    memory.legend(frameon=False, fontsize=8)
    save(fig, "cps_collective_benchmark.svg")


def model(result, synthetic):
    fig, (ax, failure, agreement) = plt.subplots(1, 3, figsize=(13, 3.9), layout="constrained")
    audited = {name: [r["audit"] for r in runs if r.get("audit")]
               for name, runs in result["channel"].items()}
    audited["officehome"] = [r["audit"] for r in result["officehome"]["records"]]
    names = ["CAMELYON17", "CIFAR-10N", "MIDOG", "OfficeHome"]
    tol = result["tolerance"]
    for index, queries in enumerate(audited.values()):
        checks = [c for q in queries for c in q["checks"]]
        ax.barh(index - .15, sum(c["finite_margin"] < -tol for c in checks), height=.28, color=BLUE,
                label="Finite full" if index == 0 else None)
        ax.barh(index + .15, sum(c["convex_interval"][1] < -tol for c in checks), height=.28, color=GREEN,
                label="Mixture" if index == 0 else None)
    ax.set(yticks=range(4), yticklabels=names, title="Real-model strict deletions", xlabel="Single-target checks")
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=8)

    attempt = next(c for qs in audited.values() for q in qs for c in q["checks"] if c["attempted"])
    failure.bar(["Finite pool", "Convex ball"], [attempt["finite_margin"], attempt["convex_interval"][0]],
                color=[BLUE, RED])
    failure.axhline(0, color=GREY, linewidth=.8)
    failure.set(title="MIDOG case left undecided", ylabel="Violation margin")

    records = synthetic["records"]
    agreement.bar(["Full vector", "All ties", "Original CPS"],
                  [sum(r["objective_error"] == 0 for r in records), sum(r["ties_preserved"] for r in records),
                   sum(r["original_cps_error"] is not None and r["original_cps_error"] <= 1e-10 for r in records)],
                  color=[BLUE, GREEN, GREY])
    agreement.set(title="Synthetic objective agreement", ylabel="Successful runs", ylim=(0, 60))
    agreement.tick_params(axis="x", rotation=12)
    save(fig, "cps_collective_real.svg")


if __name__ == "__main__":
    rank = json.loads((OUT / "cps_collective_rank.json").read_text(encoding="utf-8"))
    real = json.loads((OUT / "cps_collective_real.json").read_text(encoding="utf-8"))
    benchmark(rank)
    model(real, rank)
