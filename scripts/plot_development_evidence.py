"""Render publication draft figures from validated development reports."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


DISPLAY = {"random": "Random", "entropy": "Entropy", "entropy_full": "Full-pool entropy",
           "eer": "EER", "robust_eer": "Robust EER", "crossfit_robust_eer": "Cross-fitted robust EER"}
COLORS = ["#38675b", "#6b5248", "#335a8c", "#b46229", "#74498b", "#b94a55"]


def save_figure(figure, output, name, formats):
    for extension in formats:
        path = output / f"{name}.{extension}"
        figure.savefig(path, dpi=300)
        if extension == "svg":
            path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    plt.close(figure)


def officehome(report, output, formats=("pdf",)):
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
    save_figure(fig, output, "officehome_cost_matching", formats)


def camelyon17(report, output, formats=("pdf",)):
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
    fig.legend(handles=[
        Line2D([], [], marker="o", color="#444444", linestyle="none", label="Paired seed"),
        Line2D([], [], marker="D", markerfacecolor="white", color="#444444", linestyle="none", label="Mean"),
    ], loc="outside lower center", ncol=2, frameon=False)
    save_figure(fig, output, "camelyon17_development_brier", formats)


def newton(rows, output, formats):
    rows = sorted(rows, key=lambda row: row["dimension"])
    widths = [row["dimension"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.6), layout="constrained")
    for key, label, color, marker in (("dense", "Dense", COLORS[2], "o"),
                                       ("matrix_free", "Matrix-free", COLORS[3], "s")):
        axes[0].plot(widths, [row[f"{key}_seconds"] for row in rows], marker=marker, color=color, label=label)
        axes[1].plot(widths, [row[f"{key}_rss_kib"] / 1024 for row in rows], marker=marker, color=color)
    axes[0].set_ylabel("Candidate scoring time (s)")
    axes[1].set_ylabel("Peak process RSS (MiB)")
    for ax in axes:
        ax.set_xticks(widths)
        ax.set_xlabel("Projected feature width")
        ax.grid(axis="y", alpha=.25)
    axes[0].legend(frameon=False)
    fig.suptitle("Newton updates for four OfficeHome candidates")
    save_figure(fig, output, "officehome_newton_resources", formats)


def budget_curves(officehome_report, camelyon_report, output, formats):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    office_runs = [run for cohort in officehome_report["cohorts"] for run in cohort["runs"]]
    for ax, entries, path_key, title, ylabel in (
        (axes[0], office_runs, "artifact", "OfficeHome", "Worst-domain balanced accuracy (%)"),
        (axes[1], camelyon_report["runs"], "path", "CAMELYON17-WILDS", "Worst-hospital patient-macro Brier"),
    ):
        runs = []
        for entry in entries:
            raw = Path(entry[path_key]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
                raise ValueError(f"Run fingerprint differs from its summary: {entry[path_key]}")
            runs.append(json.loads(raw))
        curves = {}
        for method in runs[0]["results"]:
            replicate_curves = []
            for run in runs:
                curve = {}
                for row in run["results"][method]["metrics"]:
                    if path_key == "artifact":
                        score = 100 * min(row["development_balanced_accuracy"].values())
                    else:
                        score = max(hospital["brier"] for hospital in row["outcomes"].values())
                    curve[row["total_cost"]] = score
                replicate_curves.append(curve)
            curves[method] = replicate_curves
        budget = sorted(set.intersection(*(set(curve) for replicates in curves.values() for curve in replicates)))
        if len(budget) < 2:
            raise ValueError(f"{title} needs at least two common spend points")
        for method, replicates in curves.items():
            color = COLORS[list(DISPLAY).index(method)]
            ax.plot(budget, [np.mean([curve[cost] for curve in replicates]) for cost in budget],
                    marker="o", markersize=2.7, label=DISPLAY[method], color=color)
        ax.set(title=title, xlabel="Total simulated annotation units", ylabel=ylabel)
        ax.grid(axis="y", alpha=.22)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    save_figure(fig, output, "matched_budget_learning_curves", formats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--officehome", type=Path, required=True)
    parser.add_argument("--camelyon17", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--newton", type=Path)
    parser.add_argument("--learning-curves", action="store_true")
    parser.add_argument("--formats", nargs="+", choices=("pdf", "svg", "png"), default=("pdf",))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    officehome_summary = json.loads(args.officehome.read_text())
    camelyon_summary = json.loads(args.camelyon17.read_text())
    officehome(officehome_summary, args.output, args.formats)
    camelyon17(camelyon_summary, args.output, args.formats)
    if args.newton:
        newton(json.loads(args.newton.read_text()), args.output, args.formats)
    if args.learning_curves:
        budget_curves(officehome_summary, camelyon_summary, args.output, args.formats)


if __name__ == "__main__":
    main()
