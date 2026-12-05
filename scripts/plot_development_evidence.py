"""Render publication draft figures from validated development reports."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


DISPLAY = {"random": "Random", "entropy": "Entropy", "entropy_full": "Full-pool entropy",
           "eer": "EER", "robust_eer": "Robust EER", "crossfit_robust_eer": "Cross-fitted robust EER"}
COLORS = ["#38675b", "#6b5248", "#335a8c", "#b46229", "#74498b", "#b94a55"]


def officehome(report, output):
    cohorts = sorted(report["cohorts"], key=lambda item: item["runs"][0]["budget"])
    fig, axes = plt.subplots(1, len(cohorts), sharey=True, squeeze=False, figsize=(8.5, 3.8),
                             layout="constrained")
    for ax, cohort in zip(axes[0], cohorts, strict=True):
        robust = cohort["mean_endpoints"]["robust_eer"]["worst_balanced_accuracy"]
        for index, control in enumerate(("random", "entropy")):
            pairing = cohort["mean_paired_deltas"][f"robust_eer - {control}"]
            at_training = pairing["baseline_equal_training_score"]
            at_total = cohort["mean_endpoints"][control]["worst_balanced_accuracy"]
            ax.plot([0, 1], [100 * at_training, 100 * at_total], "o-", label=DISPLAY[control],
                    color=COLORS[index])
        ax.axhline(100 * robust, color=COLORS[3], linestyle="--", label="Robust EER")
        budget = cohort["runs"][0]["budget"]
        ax.set_title(f"{budget} simulated units · {cohort['fold_seed_count']} fold–seed pairs")
        ax.set_xticks([0, 1], ["Equal training labels", "Equal total spend"])
        ax.grid(axis="y", alpha=0.25)
    axes[0][0].set_ylabel("Worst development balanced accuracy (%)")
    axes[0][-1].legend(frameon=False, fontsize=9)
    fig.savefig(output / "officehome_cost_matching.pdf")
    plt.close(fig)


def camelyon17(report, output):
    fig, ax = plt.subplots(figsize=(7.4, 4.2), layout="constrained")
    methods = list(report["means"])
    for index, policy in enumerate(methods):
        observations = [run["policies"][policy]["worst_patient_macro_brier"] for run in report["runs"]]
        ax.scatter(observations, np.full(len(observations), index), color=COLORS[index], alpha=.55,
                   s=27, zorder=2)
        ax.scatter(report["means"][policy], index, facecolor="white", edgecolor=COLORS[index],
                   linewidth=2, marker="D", s=55, zorder=3)
    ax.set_yticks(range(len(methods)), [DISPLAY[method] for method in methods])
    ax.invert_yaxis()
    ax.set_xlabel("Worst-hospital patient-macro Brier (lower is better)")
    ax.set_title(f"CAMELYON17-WILDS development at {report['budget']} simulated units")
    ax.grid(axis="x", alpha=.25)
    fig.savefig(output / "camelyon17_development_brier.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--officehome", type=Path, required=True)
    parser.add_argument("--camelyon17", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    officehome(json.loads(args.officehome.read_text()), args.output)
    camelyon17(json.loads(args.camelyon17.read_text()), args.output)


if __name__ == "__main__":
    main()
