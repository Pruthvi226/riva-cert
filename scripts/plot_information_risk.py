"""Render figures from the grouped information–risk replay evidence."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from plot_cps_collective import BLUE, GREEN, GREY, OUT, RED, plt, save


DATASETS = {"officehome": "OfficeHome", "camelyon17": "CAMELYON17",
            "cifar10n": "CIFAR-10N", "midog25": "MIDOG 2025"}
PURPLE = "#744D88"
GOLD = "#9A6618"
plt.rcParams["svg.hashsalt"] = "information-risk-v1"


def read(name):
    path = OUT / f"information_risk_{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def finish(figure, name, preview):
    if preview:
        preview.mkdir(parents=True, exist_ok=True)
        figure.savefig(preview / f"{name}.png", dpi=120, bbox_inches="tight")
    save(figure, f"{name}.svg")


def alignment(diagnostic, controls, native, preview):
    groups = defaultdict(list)
    for row in diagnostic:
        groups[row["dataset"], row["known_channel"]].append(row)
    cohorts = [*[(dataset, False) for dataset in DATASETS], ("camelyon17", True)]
    labels = [*(DATASETS.values()), "CAMELYON17\nknown channel"]
    methods = (("riva", "Local RIVA", BLUE), ("refit_trace", "Full-refit trace", GREEN),
               ("paid_residual", "Paid residual", PURPLE))
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.5), layout="constrained")
    rank, regret, mechanism, joint = axes.flat
    for ax, field, aggregate, title, ylabel in (
        (rank, "spearman", median, "One-step ranking by cohort", "Median Spearman correlation"),
        (regret, "regret", mean, "Missed one-step Brier improvement", "Mean acquisition regret"),
    ):
        for i, (method, label, color) in enumerate(methods):
            values = [aggregate(r["method_alignment"][method][field] for r in groups[key]) for key in cohorts]
            ax.bar([j + .23 * (i - 1) for j in range(len(labels))], values, width=.21,
                   label=label, color=color)
        ax.set(title=title, ylabel=ylabel, xticks=range(len(labels)), xticklabels=labels)
        ax.tick_params(axis="x", labelsize=8)
        ax.axhline(0, color=GREY, linewidth=.7)
    rank.legend(frameon=False, fontsize=8, loc="upper right")
    variants = (("riva", "Local RIVA", BLUE), ("refit_trace", "Full-refit", GREEN),
                ("refit_precision_only", "Precision only", GREY),
                ("refit_targets_only", "Gradients only", GOLD))
    for i, (name, label, color) in enumerate(variants):
        values = [r["method_alignment"][name]["spearman"] for r in controls]
        mechanism.scatter(values, [i] * len(values), s=19, alpha=.42, color=color)
        mechanism.scatter([median(values)], [i], color=color, marker="D", s=56, edgecolor="white")
    mechanism.set(title="MIDOG refit components on the same states", xlabel="Spearman correlation",
                  yticks=range(len(variants)), yticklabels=[label for _, label, _ in variants])
    mechanism.invert_yaxis()
    mechanism.axvline(0, color=GREY, linewidth=.7)
    for i, (method, label, color) in enumerate((("riva_native", "Native RIVA", BLUE),
                                                 ("native_refit", "Native full-refit", GREEN))):
        values = [median(r["realized"][method]["spearman"] for r in native if r["dataset"] == dataset)
                  for dataset in tuple(DATASETS)[1:]]
        joint.bar([j + .29 * (i - .5) for j in range(3)], values, width=.27, label=label, color=color)
    joint.set(title="Original joint classifier and channel", ylabel="Median Spearman correlation",
              xticks=range(3), xticklabels=list(DATASETS.values())[1:], ylim=(-.27, .47))
    joint.axhline(0, color=GREY, linewidth=.7)
    joint.legend(frameon=False, fontsize=8, loc="upper left")
    finish(fig, "information_risk_alignment", preview)


def fixed_state(diagnostic, preview):
    midog = next(r for r in diagnostic if r["dataset"] == "midog25" and r["initial_votes"] == 64)
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4), sharey=True, layout="constrained")
    for ax, (method, label, color) in zip(axes, (("riva", "Local RIVA", BLUE),
                                               ("refit_trace", "Full-refit trace", GREEN)), strict=True):
        correlation = midog["method_alignment"][method]["spearman"]
        ax.scatter(midog["scores"][method], midog["realized_gains"], s=27, color=color, alpha=.74)
        ax.axhline(0, color=GREY, linewidth=.7)
        ax.set(title=f"{label} (Spearman {correlation:+.2f})", xlabel="Predicted information trace reduction")
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 2), useMathText=True)
    axes[0].set_ylabel("Realized Brier improvement")
    fig.suptitle(f"MIDOG: 32 candidate responses, 64 opening votes, seed {midog['seed']}", fontsize=11)
    finish(fig, "information_risk_fixed_state", preview)


def learning_curve(rows, budget=18):
    curves = []
    for row in rows:
        purchases = {r["spent"]: r["metrics"]["worst_brier"] for r in row["records"]}
        risk = purchases[0]
        curve = []
        for unit in range(budget + 1):
            risk = purchases.get(unit, risk)
            curve.append(risk)
        curves.append(curve)
    return [mean(values) for values in zip(*curves, strict=True)]


def adaptive(rows, preview):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6), layout="constrained")
    handles = []
    methods = (("riva", "Local RIVA", BLUE, "-"), ("riva_refit", "Full-refit trace", GREEN, "-"),
               ("paid_residual", "Paid residual", PURPLE, "-"), ("bait", "BAIT", GREY, "--"),
               ("dapa", "Matched DAPA", GOLD, "--"))
    for ax, (dataset, label) in zip(axes.flat, DATASETS.items(), strict=True):
        handles = []
        for method, name, color, style in methods:
            subset = [r for r in rows if r["dataset"] == dataset and not r["known_channel"] and r["method"] == method]
            curve = learning_curve(subset)
            handles.extend(ax.step(range(len(curve)), curve, where="post", label=name, color=color, linestyle=style))
        ax.set(title=label, xlabel="Additional paid annotation units", ylabel="Mean worst-domain Brier",
               xticks=(0, 3, 6, 9, 12, 15, 18))
        ax.grid(axis="y", alpha=.26)
        ax.yaxis.set_major_formatter("{x:.4f}" if dataset == "officehome" else "{x:.3f}")
    fig.legend(handles=handles, loc="outside lower center", ncols=5, frameon=False)
    finish(fig, "information_risk_adaptive", preview)


def allocation(rows, effects, preview):
    fig, (costs, paired) = plt.subplots(1, 2, figsize=(11.6, 4.8), layout="constrained")
    policies = {"riva": "Training-only RIVA", "riva_paid": "RIVA with scoring spend",
                "paid_residual": "Paid residual", "fixed_repeat": "Fixed repeat",
                "fixed_reference": "Fixed reference", "adaptive_mix": "Adaptive mix"}
    midog = [r for r in rows if r["dataset"] == "midog25"]
    components = [("vote", "First votes", BLUE, 1), ("repeat", "Repeat votes", GREEN, 1),
                  ("reference", "References", GOLD, 2), ("audit", "Scoring labels", PURPLE, 1)]
    for i, method in enumerate(policies):
        subset = [r for r in midog if r["method"] == method]
        left = 0
        for key, label, color, price in components:
            units = mean(r["paid_scoring_cost"] if key == "audit" else r["purchases"][key] * price for r in subset)
            costs.barh(i, units, left=left, color=color, label=label if i == 0 else None)
            left += units
    costs.set(title="How MIDOG policies spent the budget", xlabel="Mean additional annotation units",
              yticks=range(len(policies)), yticklabels=policies.values(), xlim=(0, 18.2), xticks=range(0, 19, 3))
    costs.invert_yaxis()
    costs.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncols=2, frameon=False, fontsize=8)
    pairs = [r for r in effects if r["dataset"] == "midog25" and r["comparator"] == ["riva", False]]
    for method, label, color, offset in (("riva_refit", "Full-refit trace", GREEN, -.12),
                                         ("adaptive_mix", "Adaptive mix", BLUE, .12)):
        subset = sorted((r for r in pairs if r["method"] == [method, False]), key=lambda r: r["seed"])
        for i, row in enumerate(subset):
            y = i + offset
            paired.hlines(y, *row["interval"], color=color)
            paired.scatter(row["delta_worst"], y, color=color, label=label if i == 0 else None, zorder=3)
    paired.axvline(0, color=GREY, linewidth=.8)
    paired.axvline(-.005, color=GREY, linewidth=.8, linestyle="--")
    paired.set(title="Paired MIDOG final Brier effects", xlabel="Policy minus RIVA (lower is better)",
               yticks=range(4), yticklabels=[f"Seed {r['seed']}" for r in subset])
    paired.invert_yaxis()
    paired.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncols=2, frameon=False, fontsize=8)
    finish(fig, "information_risk_allocation", preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", type=Path, help="Also write PNGs to this local directory")
    args = parser.parse_args()
    adaptive_data = read("adaptive")
    diagnostic = read("diagnostic")["records"]
    alignment(diagnostic, read("controls")["records"], read("native")["records"], args.preview)
    fixed_state(diagnostic, args.preview)
    adaptive(adaptive_data["records"], args.preview)
    allocation(adaptive_data["records"], adaptive_data["paired_effects"], args.preview)


if __name__ == "__main__":
    main()
