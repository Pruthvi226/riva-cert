"""Export measured RIVA pathology benchmark results into paper tables and a report."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats


DATASET_DISPLAY = {
    "camelyon17": "CAMELYON17",
    "camelyon17_expanded": "CAMELYON17 (expanded)",
    "mhist": "MHIST",
    "pcam": "PCam",
    "pcam_expanded": "PCam (expanded)",
    "cifar10n": "CIFAR-10N",
    "cifar10n_expanded": "CIFAR-10N (expanded)",
}
ENCODER_DISPLAY = {
    "dinov2": "DINOv2",
    "phikon": "PHIKON",
}
METHOD_DISPLAY = {
    "random": "Random",
    "domain_random": "Domain random",
    "entropy": "Entropy",
    "margin": "Margin",
    "coreset": "Coreset",
    "badge": "BADGE",
    "bald_laplace": "BALD (Laplace)",
    "active_lab": "Active lab",
    "eer_avg": "EER avg",
    "robust_eer": "Robust EER",
    "riva": "RIVA",
    "riva_no_repeat": "RIVA (no repeat)",
    "riva_safe": "RIVA safe-cost",
    "riva_lap": "RIVA-L (Laplace branch)",
    "riva_lap_eb": "RIVA-L + EB cert",
    "bait": "BAIT (V-optimal)",
    "epig": "EPIG",
    "riva_cb": "RIVA-CB (balanced risk)",
    "riva_pi": "RIVA-PI (posterior risk)",
    "riva_cbpi": "RIVA-CBPI (balanced posterior risk)",
    "riva_cb_nr": "RIVA-CB (no repeat)",
    "riva_pi_nr": "RIVA-PI (no repeat)",
    "riva_cbpi_nr": "RIVA-CBPI (no repeat)",
    "riva_br": "RIVA-BR",
    "riva_br_screen": "RIVA-BR (direct screen)",
    "riva_br_screen_nr": "RIVA-BR (direct screen, no repeat)",
    "riva_br_cheap": "RIVA-BR (cheap channel)",
    "riva_br_probit": "RIVA-BR (probit)",
    "riva_br_unbal": "RIVA-BR (unbalanced)",
    "riva_br_short": "RIVA-BR (shortlist)",
}
EXCLUDED_BASELINES = {"riva", "riva_no_repeat", "riva_safe", "riva_lap", "riva_lap_eb",
                      "riva_cb", "riva_pi", "riva_cbpi", "riva_cb_nr", "riva_pi_nr",
                      "riva_cbpi_nr", "riva_br", "riva_br_screen", "riva_br_screen_nr",
                      "riva_br_cheap", "riva_br_probit", "riva_br_unbal", "riva_br_short"}
HIGHER_IS_BETTER = {
    "aulc_outer_balanced_accuracy_worst": True,
    "aulc_outer_balanced_accuracy_mean": True,
    "aulc_outer_brier_robust": False,
    "aulc_outer_brier_mean": False,
    "aulc_outer_auroc_mean": True,
    "aulc_dev_brier_robust": False,
    "aulc_dev_balanced_accuracy_worst": True,
}
METRIC_ORDER = list(HIGHER_IS_BETTER)
PRIMARY_METRICS = ["aulc_outer_balanced_accuracy_worst", "aulc_outer_brier_robust"]
METRIC_DISPLAY = {
    "aulc_outer_balanced_accuracy_worst": "Outer worst BAcc",
    "aulc_outer_balanced_accuracy_mean": "Outer mean BAcc",
    "aulc_outer_brier_robust": "Outer robust Brier",
    "aulc_outer_brier_mean": "Outer mean Brier",
    "aulc_outer_auroc_mean": "Outer AUROC",
    "aulc_dev_brier_robust": "Dev robust Brier",
    "aulc_dev_balanced_accuracy_worst": "Dev worst BAcc",
}


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fmt(value, digits=4):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NA"
    return f"{float(value):.{digits}f}"


def fmt_p(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NA"
    return f"{float(value):.3f}"


def escape_tex(text):
    out = str(text)
    for old, new in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                     ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"),
                     ("^", r"\textasciicircum{}")):
        out = out.replace(old, new)
    return out


def write_table(directory, name, columns, rows, note="", md_rows=None):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    shown = rows if md_rows is None else md_rows
    markdown = ["| " + " | ".join(columns) + " |",
                "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in shown:
        markdown.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    if note:
        markdown.extend(["", note])
    (directory / f"{name}.md").write_text("\n".join(markdown) + "\n")
    latex = [r"\begin{tabular}{" + "l" + "r" * (len(columns) - 1) + "}", r"\hline"]
    latex.append(" & ".join(escape_tex(column) for column in columns) + r" \\")
    latex.append(r"\hline")
    for row in shown:
        latex.append(" & ".join(escape_tex(row[column]) for column in columns) + r" \\")
    latex.extend([r"\hline", r"\end{tabular}"])
    (directory / f"{name}.tex").write_text("\n".join(latex) + "\n")


def configure_orders(summary, config):
    datasets_order = [name for name in config.get("datasets", {}) if any(
        key.startswith(f"{name}__") for key in summary["experiment"])]
    settings = []
    for dataset in datasets_order:
        encoders = list(config.get("datasets", {}).get(dataset, {}).get("encoders", []))
        present = [enc for enc in encoders if f"{dataset}__{enc}" in summary["experiment"]]
        extras = sorted({key.split("__")[1] for key in summary["experiment"]
                         if key.startswith(f"{dataset}__")} - set(present))
        for encoder in present + extras:
            settings.append((dataset, encoder, f"{dataset}__{encoder}"))
    if not settings:
        settings = [(key.split("__")[0], key.split("__")[1], key) for key in sorted(summary["experiment"])]
    experiment_methods = list(config.get("methods") or next(iter(summary["experiment"].values())).keys())
    experiment_methods = [m for m in experiment_methods
                          if not m.startswith("paired_contrasts_vs_")]
    for key in summary["experiment"]:
        for method in summary["experiment"][key]:
            if not method.startswith("paired_contrasts_vs_") and method not in experiment_methods:
                experiment_methods.append(method)
    dl_mlp_methods = list(experiment_methods)
    dl_cnn_methods = list(config.get("dl", {}).get("cnn", {}).get("methods") or [])
    for key in summary["dl_cnn"]:
        for method in summary["dl_cnn"][key]:
            if method not in dl_cnn_methods:
                dl_cnn_methods.append(method)
    dl_cnn_datasets = [name for name in datasets_order if name in summary["dl_cnn"]]
    for key in sorted(summary["dl_cnn"]):
        if key not in dl_cnn_datasets:
            dl_cnn_datasets.append(key)
    return settings, experiment_methods, dl_mlp_methods, dl_cnn_methods, dl_cnn_datasets


def method_metrics(entry):
    return {metric: {"mean": float(values["mean"]), "std": float(values["std"])}
            for metric, values in entry["aulc"].items()}


def paired_contrasts(aggregate, methods):
    contrasts = {}
    riva = aggregate.get("riva")
    if not riva:
        return contrasts
    for method in methods:
        if method == "riva" or method not in aggregate:
            continue
        baseline = aggregate[method]
        per_metric = {}
        for metric in METRIC_ORDER:
            if metric not in riva["aulc"] or metric not in baseline["aulc"]:
                continue
            riva_seed = riva["aulc"][metric]["per_seed"]
            base_seed = baseline["aulc"][metric]["per_seed"]
            keys = sorted(set(riva_seed) & set(base_seed), key=lambda key: int(key))
            diffs = [
                (riva_seed[key] - base_seed[key]) if HIGHER_IS_BETTER[metric]
                else (base_seed[key] - riva_seed[key])
                for key in keys
            ]
            n = len(diffs)
            mean_diff = sum(diffs) / n if n else float("nan")
            std_diff = (math.sqrt(sum((d - mean_diff) ** 2 for d in diffs) / (n - 1))
                        if n > 1 else float("nan"))
            if n > 1 and any(abs(d - mean_diff) > 1e-15 for d in diffs):
                _, p_value = stats.ttest_rel([riva_seed[k] for k in keys],
                                             [base_seed[k] for k in keys])
                p_value = float(p_value) if not math.isnan(p_value) else float("nan")
            else:
                p_value = float("nan")
            per_metric[metric] = {
                "mean_riva_minus_baseline_favourable": mean_diff,
                "std": std_diff,
                "wins": sum(1 for d in diffs if d > 0),
                "n": n,
                "paired_p": p_value,
            }
        contrasts[method] = {"per_metric": per_metric}
    return contrasts


def summarize_aggregates(aggregate, methods):
    out = {}
    for method in methods:
        if method not in aggregate:
            continue
        entry = aggregate[method]
        out[method] = {
            "n_seeds": len(next(iter(entry["aulc"].values()))["per_seed"]),
            "aulc": method_metrics(entry),
        }
    return out


def setting_label(dataset, encoder):
    return f"{DATASET_DISPLAY.get(dataset, dataset)} / {ENCODER_DISPLAY.get(encoder, encoder)}"


def build_aulc_rows(summary, settings, methods, stage):
    rows = []
    for dataset, encoder, key in settings:
        aggregate = summary[stage][key]
        metric_rows = []
        for method in methods:
            if method not in aggregate:
                continue
            metrics = method_metrics(aggregate[method])
            worst = metrics["aulc_outer_balanced_accuracy_worst"]
            robust = metrics["aulc_outer_brier_robust"]
            mean_bacc = metrics["aulc_outer_balanced_accuracy_mean"]
            auroc = metrics["aulc_outer_auroc_mean"]
            seeds = len(aggregate[method]["aulc"]["aulc_outer_balanced_accuracy_worst"]["per_seed"])
            metric_rows.append({
                "Setting": setting_label(dataset, encoder),
                "Dataset": DATASET_DISPLAY.get(dataset, dataset),
                "Encoder": ENCODER_DISPLAY.get(encoder, encoder),
                "Method": METHOD_DISPLAY.get(method, method),
                "Seeds": str(seeds),
                "OuterWorstBAcc_Mean": fmt(worst["mean"]),
                "OuterWorstBAcc_SD": fmt(worst["std"]),
                "OuterRobustBrier_Mean": fmt(robust["mean"]),
                "OuterRobustBrier_SD": fmt(robust["std"]),
                "OuterMeanBAcc_Mean": fmt(mean_bacc["mean"]),
                "OuterAUROC_Mean": fmt(auroc["mean"]),
            })
        metric_rows.sort(key=lambda row: (-float(row["OuterWorstBAcc_Mean"]), row["Method"]))
        rows.extend(metric_rows)
    return rows


def build_dl_cnn_rows(summary, datasets, methods):
    rows = []
    for dataset in datasets:
        aggregate = summary["dl_cnn"][dataset]
        metric_rows = []
        for method in methods:
            if method not in aggregate:
                continue
            metrics = method_metrics(aggregate[method])
            worst = metrics["aulc_outer_balanced_accuracy_worst"]
            robust = metrics["aulc_outer_brier_robust"]
            mean_bacc = metrics["aulc_outer_balanced_accuracy_mean"]
            auroc = metrics["aulc_outer_auroc_mean"]
            seeds = len(aggregate[method]["aulc"]["aulc_outer_balanced_accuracy_worst"]["per_seed"])
            metric_rows.append({
                "Dataset": DATASET_DISPLAY.get(dataset, dataset),
                "Method": METHOD_DISPLAY.get(method, method),
                "Seeds": str(seeds),
                "OuterWorstBAcc_Mean": fmt(worst["mean"]),
                "OuterWorstBAcc_SD": fmt(worst["std"]),
                "OuterRobustBrier_Mean": fmt(robust["mean"]),
                "OuterRobustBrier_SD": fmt(robust["std"]),
                "OuterMeanBAcc_Mean": fmt(mean_bacc["mean"]),
                "OuterAUROC_Mean": fmt(auroc["mean"]),
            })
        metric_rows.sort(key=lambda row: (-float(row["OuterWorstBAcc_Mean"]), row["Method"]))
        rows.extend(metric_rows)
    return rows


def build_budget_rows(summary, settings, experiment_methods, dl_mlp_methods,
                      dl_cnn_datasets, dl_cnn_methods):
    rows = []
    for stage, summary_key, entries in (
        ("acquisition", "experiment", [(key, setting_label(dataset, encoder), experiment_methods)
                                       for dataset, encoder, key in settings]),
        ("dl_mlp", "dl_mlp", [(key, setting_label(dataset, encoder), dl_mlp_methods)
                              for dataset, encoder, key in settings]),
    ):
        for key, label, methods in entries:
            for method in methods:
                if method not in summary[summary_key][key]:
                    continue
                for row in summary[summary_key][key][method]["per_budget"]:
                    rows.append({
                        "Stage": stage,
                        "Setting": label,
                        "Method": METHOD_DISPLAY.get(method, method),
                        "Budget": fmt(row["budget"], 0),
                        "NSeeds": str(row["n_seeds"]),
                        "OuterWorstBAcc_Mean": fmt(row["outer_balanced_accuracy_worst_mean"]),
                        "OuterWorstBAcc_SD": fmt(row["outer_balanced_accuracy_worst_std"]),
                        "OuterRobustBrier_Mean": fmt(row["outer_brier_robust_mean"]),
                        "OuterRobustBrier_SD": fmt(row["outer_brier_robust_std"]),
                        "OuterMeanBAcc_Mean": fmt(row["outer_balanced_accuracy_mean_mean"]),
                        "OuterMeanBrier_Mean": fmt(row["outer_brier_mean_mean"]),
                        "OuterAUROC_Mean": fmt(row["outer_auroc_mean_mean"]),
                    })
    for dataset in dl_cnn_datasets:
        for method in dl_cnn_methods:
            if method not in summary["dl_cnn"][dataset]:
                continue
            for row in summary["dl_cnn"][dataset][method]["per_budget"]:
                rows.append({
                    "Stage": "dl_cnn",
                    "Setting": DATASET_DISPLAY.get(dataset, dataset),
                    "Method": METHOD_DISPLAY.get(method, method),
                    "Budget": fmt(row["budget"], 0),
                    "NSeeds": str(row["n_seeds"]),
                    "OuterWorstBAcc_Mean": fmt(row["outer_balanced_accuracy_worst_mean"]),
                    "OuterWorstBAcc_SD": fmt(row["outer_balanced_accuracy_worst_std"]),
                    "OuterRobustBrier_Mean": fmt(row["outer_brier_robust_mean"]),
                    "OuterRobustBrier_SD": fmt(row["outer_brier_robust_std"]),
                    "OuterMeanBAcc_Mean": fmt(row["outer_balanced_accuracy_mean_mean"]),
                    "OuterMeanBrier_Mean": fmt(row["outer_brier_mean_mean"]),
                    "OuterAUROC_Mean": fmt(row["outer_auroc_mean_mean"]),
                })
    return rows


def best_and_rank(aggregate, methods):
    means = {method: float(aggregate[method]["aulc"]["aulc_outer_balanced_accuracy_worst"]["mean"])
             for method in methods if method in aggregate}
    riva_mean = means["riva"]
    baselines = {m: v for m, v in means.items() if m not in EXCLUDED_BASELINES}
    best_method = max(baselines, key=baselines.get)
    rank = 1 + sum(1 for value in means.values() if value > riva_mean + 1e-12)
    return {
        "riva": riva_mean,
        "best_baseline_method": best_method,
        "best_baseline_value": baselines[best_method],
        "delta_vs_best_baseline": riva_mean - baselines[best_method],
        "rank": rank,
        "n_methods": len(means),
    }


def plot_acquisition(summary, settings, experiment_methods, figures_dir):
    figures_dir.mkdir(parents=True, exist_ok=True)
    rows = len(settings)
    columns = 2
    grid_rows = (rows + columns - 1) // columns
    fig, axes = plt.subplots(grid_rows, columns, figsize=(13, 3.4 * grid_rows), constrained_layout=True)
    axes = list(axes.flat) if hasattr(axes, "flat") else [axes]
    for axis, (dataset, encoder, key) in zip(axes, settings):
        aggregate = summary["experiment"][key]
        methods = [m for m in experiment_methods if m in aggregate]
        items = sorted(
            ((METHOD_DISPLAY.get(m, m), float(aggregate[m]["aulc"]["aulc_outer_balanced_accuracy_worst"]["mean"]),
              float(aggregate[m]["aulc"]["aulc_outer_balanced_accuracy_worst"]["std"]))
             for m in methods),
            key=lambda item: item[1], reverse=True,
        )
        names = [item[0] for item in items][::-1]
        values = [item[1] for item in items][::-1]
        errors = [item[2] for item in items][::-1]
        colors = []
        for name in names:
            if name == METHOD_DISPLAY["riva"]:
                colors.append("#c1121f")
            elif name == METHOD_DISPLAY["robust_eer"]:
                colors.append("#f4a261")
            else:
                colors.append("#457b9d")
        axis.barh(range(len(names)), values, xerr=errors, color=colors, height=0.7,
                  error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": "#333333"})
        axis.set_yticks(range(len(names)))
        axis.set_yticklabels(names, fontsize=7)
        axis.set_xlim(0.0, 1.0)
        axis.set_xlabel("Outer worst balanced accuracy AULC", fontsize=8)
        axis.set_title(setting_label(dataset, encoder), fontsize=10)
        axis.tick_params(axis="x", labelsize=7)
        axis.grid(axis="x", alpha=0.3, linewidth=0.5)
        axis.set_axisbelow(True)
    for axis in axes[len(settings):]:
        axis.axis("off")
    fig.suptitle("RIVA pathology benchmark: acquisition surface (mean +/- SD over seeds)", fontsize=13)
    fig.savefig(figures_dir / "riva_acquisition_aulc.png", dpi=150)
    fig.savefig(figures_dir / "riva_acquisition_aulc.pdf")
    plt.close(fig)


def plot_gaps(summary, settings, experiment_methods, dl_mlp_methods,
              dl_cnn_datasets, dl_cnn_methods, figures_dir):
    figures_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for dataset, encoder, key in settings:
        info = best_and_rank(summary["experiment"][key], experiment_methods)
        entries.append((f"acquisition - {setting_label(dataset, encoder)}",
                        info["delta_vs_best_baseline"]))
    for dataset, encoder, key in settings:
        info = best_and_rank(summary["dl_mlp"][key], dl_mlp_methods)
        entries.append((f"DL-MLP - {setting_label(dataset, encoder)}",
                        info["delta_vs_best_baseline"]))
    for dataset in dl_cnn_datasets:
        info = best_and_rank(summary["dl_cnn"][dataset], dl_cnn_methods)
        entries.append((f"DL-CNN - {DATASET_DISPLAY.get(dataset, dataset)}",
                        info["delta_vs_best_baseline"]))
    labels = [entry[0] for entry in entries][::-1]
    values = [entry[1] for entry in entries][::-1]
    colors = ["#2a9d8f" if value > 1e-12 else ("#d62828" if value < -1e-12 else "#8d99ae")
              for value in values]
    fig, axis = plt.subplots(figsize=(10, 8), constrained_layout=True)
    axis.barh(range(len(values)), values, color=colors, height=0.7)
    axis.axvline(0.0, color="#222222", linewidth=0.8)
    axis.set_yticks(range(len(values)))
    axis.set_yticklabels(labels, fontsize=8)
    axis.set_xlabel("RIVA minus best non-RIVA baseline (outer worst balanced accuracy AULC)", fontsize=9)
    axis.set_title("RIVA difference from the best baseline across stages", fontsize=12)
    axis.grid(axis="x", alpha=0.3, linewidth=0.5)
    axis.set_axisbelow(True)
    axis.tick_params(axis="x", labelsize=8)
    fig.savefig(figures_dir / "riva_gap_to_best_baseline.png", dpi=150)
    fig.savefig(figures_dir / "riva_gap_to_best_baseline.pdf")
    plt.close(fig)


def build_report(summary, config, settings, experiment_methods, dl_mlp_methods,
                 dl_cnn_methods, dl_cnn_datasets, report_path, evidence_path,
                 config_path, summary_path, certificate_total, extended=None):
    def max_seeds(stage_key):
        return max(
            len(entry["riva"]["aulc"]["aulc_outer_balanced_accuracy_worst"]["per_seed"])
            for entry in summary[stage_key].values() if "riva" in entry
        )
    acquisition_seeds = max_seeds("experiment")
    dl_mlp_seeds = max_seeds("dl_mlp")
    dl_cnn_seeds = max_seeds("dl_cnn")
    acq_cells = sum(
        len([m for m in experiment_methods if m in agg])
        * len(agg["riva"]["aulc"]["aulc_outer_balanced_accuracy_worst"]["per_seed"])
        for agg in summary["experiment"].values()
    )
    mlp_cells = sum(
        len([m for m in dl_mlp_methods if m in agg])
        * len(agg["riva"]["aulc"]["aulc_outer_balanced_accuracy_worst"]["per_seed"])
        for agg in summary["dl_mlp"].values()
    )
    cnn_cells = sum(
        len([m for m in dl_cnn_methods if m in agg])
        * len(agg["riva"]["aulc"]["aulc_outer_balanced_accuracy_worst"]["per_seed"])
        for agg in summary["dl_cnn"].values()
    )
    lines = [
        "# RIVA pathology benchmark results",
        "",
        "Supporting report generated from measured run artifacts. Values are means over seeds; "
        "AULC is the area under the learning curve on the fixed outer evaluation domains. "
        "Higher balanced accuracy and AUROC are better; lower Brier is better.",
        "",
        "## Provenance and coverage",
        "",
        f"- Configuration: `{config_path}` (SHA-256 `{sha256_file(config_path)}`).",
        f"- Summary artifact: `{summary_path}` (SHA-256 `{sha256_file(summary_path)}`).",
        f"- Acquisition cells: {acq_cells} result files across {len(summary['experiment'])} settings "
        f"(up to {acquisition_seeds} seeds per method).",
        f"- DL-MLP cells: {mlp_cells} result files across {len(summary['dl_mlp'])} settings (up to {dl_mlp_seeds} seeds per method).",
        f"- DL-CNN cells: {cnn_cells} result files across {len(summary['dl_cnn'])} datasets (up to {dl_cnn_seeds} seeds per method).",
        "- DL-CNN provenance: local CPU rerun under the locked configuration (`runs/riva_pathology/results/dl_cnn/`); "
        "the Kaggle kernel output host remained blocked by the workspace network allowlist.",
        f"- Compact evidence export: `{evidence_path}`. Full tables: `paper/tables/riva_*.csv/.md/.tex`.",
        "",
        "## Experimental design",
        "",
        "| Dataset | Encoders | Inner domains | Outer domains | Budgets | Annotation channel |",
        "|---|---|---|---|---|---|",
    ]
    for dataset, dcfg in config.get("datasets", {}).items():
        channel = dcfg.get("channel", {})
        lines.append(
            f"| {DATASET_DISPLAY.get(dataset, dataset)} | {', '.join(ENCODER_DISPLAY.get(e, e) for e in dcfg.get('encoders', []))} "
            f"| {dcfg.get('inner_domains')} | {dcfg.get('outer_domains')} | {dcfg.get('budgets')} | {channel.get('kind', 'NA')} |"
        )
    lines.extend([
        "",
        f"Acquisition surface methods ({len(experiment_methods)}): " + ", ".join(METHOD_DISPLAY.get(m, m) for m in experiment_methods) + ".",
        "Deep-learning heads: DL-MLP uses the frozen features with a 128-unit hidden layer; "
        "DL-CNN trains a ResNet-18 end-to-end at 96 px for 6 epochs with methods "
        + ", ".join(METHOD_DISPLAY.get(m, m) for m in dl_cnn_methods) + ".",
        "",
        "## Acquisition results",
        "",
        "| Setting | Seeds | RIVA AULC | Best non-RIVA baseline | Best AULC | RIVA - best | RIVA rank |",
        "|---|---|---|---|---|---|---|",
    ])
    for dataset, encoder, key in settings:
        info = best_and_rank(summary["experiment"][key], experiment_methods)
        seeds = len(summary["experiment"][key]["riva"]["aulc"]["aulc_outer_balanced_accuracy_worst"]["per_seed"])
        lines.append(
            f"| {setting_label(dataset, encoder)} | {seeds} | {fmt(info['riva'])} "
            f"| {METHOD_DISPLAY.get(info['best_baseline_method'], info['best_baseline_method'])} "
            f"| {fmt(info['best_baseline_value'])} | {fmt(info['delta_vs_best_baseline'])} "
            f"| {info['rank']}/{info['n_methods']} |"
        )
    lines.extend([
        "",
        "Full per-method acquisition table: `paper/tables/riva_acquisition_aulc.csv` "
        "(Markdown: `riva_acquisition_aulc.md`, LaTeX: `riva_acquisition_aulc.tex`). "
        "Budget curves: `paper/tables/riva_budget_curves.csv`. "
        "Figure: `paper/figures/riva_acquisition_aulc.png`.",
        "",
        "### Paired contrasts versus RIVA",
        "",
        "Favourable differences are RIVA minus baseline for balanced accuracy and AUROC, "
        "and baseline minus RIVA for Brier (positive favours RIVA). Paired p-values are "
        "two-sided paired t-tests over seeds.",
        "",
        "| Setting | Baseline | Outer worst BAcc delta (wins/n) | p | Outer robust Brier delta (wins/n) | p |",
        "|---|---|---|---|---|---|",
    ])
    for dataset, encoder, key in settings:
        aggregate = summary["experiment"][key]
        contrasts = aggregate.get("paired_contrasts_vs_riva", {})
        if not contrasts:
            contrasts = paired_contrasts(aggregate, experiment_methods)
        info = best_and_rank(aggregate, experiment_methods)
        selected = ["random", "entropy", "robust_eer", "riva_safe", "riva_lap", "riva_lap_eb",
                    info["best_baseline_method"]]
        seen = []
        for baseline in selected:
            if baseline in seen or baseline not in contrasts:
                continue
            seen.append(baseline)
            per_metric = contrasts[baseline]["per_metric"]
            bacc = per_metric.get("aulc_outer_balanced_accuracy_worst", {})
            brier = per_metric.get("aulc_outer_brier_robust", {})
            lines.append(
                f"| {setting_label(dataset, encoder)} | {METHOD_DISPLAY.get(baseline, baseline)} "
                f"| {fmt(bacc.get('mean_riva_minus_baseline_favourable'))} ({bacc.get('wins')}/{bacc.get('n')}) "
                f"| {fmt_p(bacc.get('paired_p'))} "
                f"| {fmt(brier.get('mean_riva_minus_baseline_favourable'))} ({brier.get('wins')}/{brier.get('n')}) "
                f"| {fmt_p(brier.get('paired_p'))} |"
            )
    lines.extend([
        "",
        "All baselines and metrics: `paper/tables/riva_paired_contrasts.csv`.",
        "",
        "## Deep-learning results",
        "",
        "### DL-MLP head",
        "",
        "| Setting | Seeds | RIVA AULC | Best non-RIVA baseline | Best AULC | RIVA - best | RIVA rank |",
        "|---|---|---|---|---|---|---|",
    ])
    for dataset, encoder, key in settings:
        info = best_and_rank(summary["dl_mlp"][key], dl_mlp_methods)
        seeds = len(summary["dl_mlp"][key]["riva"]["aulc"]["aulc_outer_balanced_accuracy_worst"]["per_seed"])
        lines.append(
            f"| {setting_label(dataset, encoder)} | {seeds} | {fmt(info['riva'])} "
            f"| {METHOD_DISPLAY.get(info['best_baseline_method'], info['best_baseline_method'])} "
            f"| {fmt(info['best_baseline_value'])} | {fmt(info['delta_vs_best_baseline'])} "
            f"| {info['rank']}/{info['n_methods']} |"
        )
    lines.extend([
        "",
        "Full per-method table: `paper/tables/riva_dl_mlp_aulc.csv`.",
        "",
        "### DL-CNN end-to-end ResNet-18",
        "",
        "| Dataset | Seeds | RIVA AULC | Best non-RIVA baseline | Best AULC | RIVA - best | RIVA rank |",
        "|---|---|---|---|---|---|---|",
    ])
    for dataset in dl_cnn_datasets:
        info = best_and_rank(summary["dl_cnn"][dataset], dl_cnn_methods)
        seeds = len(summary["dl_cnn"][dataset]["riva"]["aulc"]["aulc_outer_balanced_accuracy_worst"]["per_seed"])
        lines.append(
            f"| {DATASET_DISPLAY.get(dataset, dataset)} | {seeds} | {fmt(info['riva'])} "
            f"| {METHOD_DISPLAY.get(info['best_baseline_method'], info['best_baseline_method'])} "
            f"| {fmt(info['best_baseline_value'])} | {fmt(info['delta_vs_best_baseline'])} "
            f"| {info['rank']}/{info['n_methods']} |"
        )
    lines.extend([
        "",
        "Full per-method table: `paper/tables/riva_dl_cnn_aulc.csv`. "
        "Figure: `paper/figures/riva_gap_to_best_baseline.png`.",
        "",
        "## Certificate diagnostics",
        "",
        f"Across {len(summary['certificate'])} setting/method diagnostics, "
        f"`certified_steps` totalled {certificate_total['certified_steps']} and "
        f"`fallback_steps` totalled {certificate_total['fallback_steps']}. "
        "Look-ahead branch bounds were never certified; fallback was used for every RIVA look-ahead step.",
        "",
        "| Setting | Certified steps | Fallback steps | Declared bounds | Eps per budget | Clusters | Mean negative Hessian fraction |",
        "|---|---|---|---|---|---|---|",
    ])
    for dataset, encoder, key in settings:
        cert_key = f"{key}__riva"
        if cert_key not in summary["certificate"]:
            continue
        cert = summary["certificate"][cert_key]
        lines.append(
            f"| {setting_label(dataset, encoder)} | {cert['certified_steps']} | {cert['fallback_steps']} "
            f"| {cert['n_declared_bounds']} | {', '.join(fmt(x, 4) for x in cert.get('eps', []))} "
            f"| {', '.join(str(x) for x in cert.get('clusters', []))} "
            f"| {fmt(cert.get('mean_negative_hessian_fraction'), 4)} |"
        )
    acq_infos = [
        (setting_label(dataset, encoder), best_and_rank(summary["experiment"][key], experiment_methods))
        for dataset, encoder, key in settings
    ]
    mlp_infos = [
        (setting_label(dataset, encoder), best_and_rank(summary["dl_mlp"][key], dl_mlp_methods))
        for dataset, encoder, key in settings
    ]
    cnn_infos = [
        (DATASET_DISPLAY.get(dataset, dataset), best_and_rank(summary["dl_cnn"][dataset], dl_cnn_methods))
        for dataset in dl_cnn_datasets
    ]

    def rank_summary(infos):
        first = [label for label, info in infos if info["rank"] == 1]
        mean_rank = sum(info["rank"] for _, info in infos) / max(len(infos), 1)
        return first, mean_rank

    acq_first, acq_mean_rank = rank_summary(acq_infos)
    mlp_first, mlp_mean_rank = rank_summary(mlp_infos)
    cnn_first, cnn_mean_rank = rank_summary(cnn_infos)
    same_domain = [
        name for name, dcfg in config.get("datasets", {}).items()
        if set(dcfg.get("inner_domains", [])) == set(dcfg.get("outer_domains", []))
    ]

    extended = extended or {}
    diag = extended.get("action_diagnostics", {})

    def mean_diag(method, metric):
        values = [methods[method]["metrics"][metric]["mean"]
                  for methods in diag.values() if method in methods]
        return sum(values) / len(values) if values else float("nan")

    uncertainty = extended.get("uncertainty", {}).get("acquisition", {})

    def ci_positive_count(metric, baseline):
        positive = 0
        total = 0
        means = []
        for setting_metrics in uncertainty.values():
            record = setting_metrics.get(metric, {}).get(baseline)
            if not record:
                continue
            total += 1
            delta = record["delta_favourable"]
            means.append(delta["mean"])
            if delta["ci95_low"] > 0:
                positive += 1
        return positive, total, (sum(means) / len(means) if means else float("nan"))

    coverage = extended.get("coverage", {})
    expanded_from = config.get("expanded_from", {})
    expanded_labels = []
    for name in expanded_from:
        if name in coverage:
            entry = coverage[name]
            expanded_labels.append(
                f"{DATASET_DISPLAY.get(name, name)} ({entry.get('n_total', 'NA')} items: "
                f"{entry.get('n_pool', 'NA')} pool/{entry.get('n_dev', 'NA')} dev/"
                f"{entry.get('n_outer', 'NA')} outer)"
            )
    cert_zero = int(certificate_total["certified_steps"]) == 0
    cert_sentence = (
        f"The simultaneous lower-confidence-bound certificate certified {certificate_total['certified_steps']} "
        f"switch steps across {certificate_total['n_diagnostics']} diagnostics"
        + ("; look-ahead branches were never certified and RIVA fallback was invoked for every RIVA look-ahead step."
           if cert_zero else
           f"; fallback was invoked for {certificate_total['fallback_steps']} RIVA look-ahead steps.")
    )
    lines.extend([
        "",
        "Full diagnostics table: `paper/tables/riva_certificate_diagnostics.csv`.",
        "",
        "## Extended estimates",
        "",
        "- Per-domain outer AULC and final-budget metrics for every domain, method and seed aggregate: "
        "`paper/tables/riva_per_domain_aulc.csv` (`.md`, `.tex`).",
        "- Replay action/audit diagnostics (unique items, repeats, reference audits, cost per unique item): "
        "`paper/tables/riva_action_diagnostics.csv`.",
        "- Paired 95% t-confidence intervals for RIVA, each baseline and the favourable paired difference: "
        "`paper/tables/riva_uncertainty_ci.csv`.",
        f"- Extended evidence export: `{extended.get('evidence_path', 'docs/evidence/riva_pathology_extended_2026_12_29.json')}`.",
        "",
        f"Mean replay diagnostics across acquisition settings: RIVA repeat rate {fmt(mean_diag('riva', 'repeat_rate'))} "
        f"vs Robust EER {fmt(mean_diag('robust_eer', 'repeat_rate'))} and Random {fmt(mean_diag('random', 'repeat_rate'))}; "
        f"reference-audit share {fmt(mean_diag('riva', 'reference_share'))} vs "
        f"{fmt(mean_diag('robust_eer', 'reference_share'))} and {fmt(mean_diag('random', 'reference_share'))}; "
        f"cost per unique item {fmt(mean_diag('riva', 'cost_per_unique_item'))} vs "
        f"{fmt(mean_diag('robust_eer', 'cost_per_unique_item'))} and {fmt(mean_diag('random', 'cost_per_unique_item'))}.",
        "",
        "Paired 95% CI positive-favourable counts (acquisition): "
        + "; ".join(
            f"{METRIC_DISPLAY.get(metric, metric)} vs {METHOD_DISPLAY.get(baseline, baseline)}: "
            f"{ci_positive_count(metric, baseline)[0]}/{ci_positive_count(metric, baseline)[1]} settings "
            f"(mean delta {fmt(ci_positive_count(metric, baseline)[2])})"
            for metric in PRIMARY_METRICS for baseline in ("robust_eer", "random")
        ) + ".",
        "",
        "## Findings",
        "",
        "- RIVA does not show general predictive superiority over the baselines on the measured grids. "
        f"On the acquisition surface it ranks first (including ties) in {len(acq_first)} of {len(acq_infos)} "
        f"settings ({', '.join(acq_first) if acq_first else 'none'}) with mean rank "
        f"{acq_mean_rank:.2f}/{len(experiment_methods)}; its paired deltas versus the best baseline are shown above.",
        f"- With DL-MLP heads RIVA ranks first (including ties) in {len(mlp_first)} of {len(mlp_infos)} "
        f"settings ({', '.join(mlp_first) if mlp_first else 'none'}) with mean rank "
        f"{mlp_mean_rank:.2f}/{len(dl_mlp_methods)}; with end-to-end DL-CNN it ranks first in "
        f"{len(cnn_first)} of {len(cnn_infos)} datasets ({', '.join(cnn_first) if cnn_first else 'none'}) "
        f"with mean rank {cnn_mean_rank:.2f}/{len(dl_cnn_methods)}.",
        f"- Expanded dataset coverage: {'; '.join(expanded_labels) if expanded_labels else 'none'}. "
        f"Expanded acquisition settings contribute {len([s for s in settings if s[0] in expanded_from])} "
        f"of {len(settings)} acquisition/DL-MLP settings; DL-CNN remains on the {len(dl_cnn_datasets)} base datasets.",
        f"- {cert_sentence}",
        f"- These are development-protocol measurements with limited seed counts ({acquisition_seeds} acquisition, "
        f"{dl_mlp_seeds} DL-MLP, {dl_cnn_seeds} CNN), fixed annotation channels, and outer domains equal to "
        f"development domains for {len(same_domain)} of {len(config.get('datasets', {}))} datasets. "
        "They are not confirmatory evidence of superiority.",
        "",
        "## Reproduction",
        "",
        "```bash",
        ".venv/bin/python scripts/prepare_riva_expanded.py",
        ".venv/bin/python scripts/run_riva_pathology.py summarize",
        ".venv/bin/python scripts/export_riva_pathology_results.py",
        "```",
        "",
    ])
    report_path.write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("runs/riva_pathology/results/summary.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/riva_pathology.json"))
    parser.add_argument("--tables", type=Path, default=Path("paper/tables"))
    parser.add_argument("--figures", type=Path, default=Path("paper/figures"))
    parser.add_argument("--evidence", type=Path, default=Path("docs/evidence/riva_pathology_2026_12_29.json"))
    parser.add_argument("--extended-evidence", type=Path,
                        default=Path("docs/evidence/riva_pathology_extended_2026_12_29.json"))
    parser.add_argument("--report", type=Path, default=Path("docs/RIVA_PATHOLOGY_RESULTS.md"))
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    config = json.loads(args.config.read_text())

    configured_settings = {
        f"{name}__{encoder}"
        for name, dcfg in config.get("datasets", {}).items()
        for encoder in dcfg.get("encoders", [])
    }
    for stage_name, stage_key in (("acquisition", "experiment"), ("dl_mlp", "dl_mlp")):
        missing = sorted(configured_settings - set(summary.get(stage_key, {})))
        if missing:
            raise ValueError(f"Summary is missing {stage_name} settings: {missing}")
    expected_cnn = set(config.get("dl", {}).get("cnn", {}).get("datasets", []))
    if set(summary.get("dl_cnn", {})) != expected_cnn:
        raise ValueError("Summary DL-CNN grid does not match config dl.cnn.datasets")
    settings, experiment_methods, dl_mlp_methods, dl_cnn_methods, dl_cnn_datasets = \
        configure_orders(summary, config)

    acquisition_rows = build_aulc_rows(summary, settings, experiment_methods, "experiment")
    dl_mlp_rows = build_aulc_rows(summary, settings, dl_mlp_methods, "dl_mlp")
    dl_cnn_rows = build_dl_cnn_rows(summary, dl_cnn_datasets, dl_cnn_methods)
    columns = ["Setting", "Dataset", "Encoder", "Method", "Seeds", "OuterWorstBAcc_Mean",
               "OuterWorstBAcc_SD", "OuterRobustBrier_Mean", "OuterRobustBrier_SD",
               "OuterMeanBAcc_Mean", "OuterAUROC_Mean"]
    cnn_columns = ["Dataset", "Method", "Seeds", "OuterWorstBAcc_Mean", "OuterWorstBAcc_SD",
                   "OuterRobustBrier_Mean", "OuterRobustBrier_SD", "OuterMeanBAcc_Mean", "OuterAUROC_Mean"]
    acq_n = max(len(summary["experiment"][key]["riva"]["aulc"][
        "aulc_outer_balanced_accuracy_worst"]["per_seed"]) for key in summary["experiment"])
    mlp_n = max(len(summary["dl_mlp"][key]["riva"]["aulc"][
        "aulc_outer_balanced_accuracy_worst"]["per_seed"]) for key in summary["dl_mlp"])
    cnn_n = max(len(summary["dl_cnn"][key]["riva"]["aulc"][
        "aulc_outer_balanced_accuracy_worst"]["per_seed"]) for key in summary["dl_cnn"])
    write_table(args.tables, "riva_acquisition_aulc", columns, acquisition_rows,
                f"Outer evaluation AULC on the acquisition surface "
                f"({len(experiment_methods)} methods, up to {acq_n} seeds).")
    write_table(args.tables, "riva_dl_mlp_aulc", columns, dl_mlp_rows,
                f"Outer evaluation AULC with DL-MLP heads "
                f"({len(dl_mlp_methods)} methods, up to {mlp_n} seeds).")
    write_table(args.tables, "riva_dl_cnn_aulc", cnn_columns, dl_cnn_rows,
                f"Outer evaluation AULC with end-to-end ResNet-18 heads "
                f"({len(dl_cnn_methods)} methods, {cnn_n} seeds, local CPU run).")

    contrast_rows = []
    all_contrast_rows = []
    for stage, method_list, stage_settings in (
        ("acquisition", experiment_methods, settings),
        ("dl_mlp", dl_mlp_methods, settings),
    ):
        for dataset, encoder, key in stage_settings:
            aggregate = summary["experiment" if stage == "acquisition" else "dl_mlp"][key]
            contrasts = (aggregate.get("paired_contrasts_vs_riva")
                         if stage == "acquisition" else None) or paired_contrasts(aggregate, method_list)
            for baseline in method_list:
                if baseline not in contrasts:
                    continue
                for metric in METRIC_ORDER:
                    if metric not in contrasts[baseline]["per_metric"]:
                        continue
                    values = contrasts[baseline]["per_metric"][metric]
                    row = {
                        "Stage": stage,
                        "Setting": setting_label(dataset, encoder),
                        "Baseline": METHOD_DISPLAY.get(baseline, baseline),
                        "Metric": METRIC_DISPLAY.get(metric, metric),
                        "RivaMinusBaseline_Favourable": fmt(values["mean_riva_minus_baseline_favourable"]),
                        "SD": fmt(values["std"]),
                        "Wins": str(values["wins"]),
                        "N": str(values["n"]),
                        "PairedP": fmt_p(values["paired_p"]),
                        "RivaMean": fmt(float(aggregate["riva"]["aulc"][metric]["mean"])),
                        "BaselineMean": fmt(float(aggregate[baseline]["aulc"][metric]["mean"])),
                    }
                    all_contrast_rows.append(row)
                    if metric in PRIMARY_METRICS:
                        contrast_rows.append(row)
    for dataset in dl_cnn_datasets:
        aggregate = summary["dl_cnn"][dataset]
        contrasts = paired_contrasts(aggregate, dl_cnn_methods)
        for baseline in dl_cnn_methods:
            if baseline not in contrasts:
                continue
            for metric in METRIC_ORDER:
                if metric not in contrasts[baseline]["per_metric"]:
                    continue
                values = contrasts[baseline]["per_metric"][metric]
                row = {
                    "Stage": "dl_cnn",
                    "Setting": DATASET_DISPLAY.get(dataset, dataset),
                    "Baseline": METHOD_DISPLAY.get(baseline, baseline),
                    "Metric": METRIC_DISPLAY.get(metric, metric),
                    "RivaMinusBaseline_Favourable": fmt(values["mean_riva_minus_baseline_favourable"]),
                    "SD": fmt(values["std"]),
                    "Wins": str(values["wins"]),
                    "N": str(values["n"]),
                    "PairedP": fmt_p(values["paired_p"]),
                    "RivaMean": fmt(float(aggregate["riva"]["aulc"][metric]["mean"])),
                    "BaselineMean": fmt(float(aggregate[baseline]["aulc"][metric]["mean"])),
                }
                all_contrast_rows.append(row)
                if metric in PRIMARY_METRICS:
                    contrast_rows.append(row)
    contrast_columns = ["Stage", "Setting", "Baseline", "Metric", "RivaMinusBaseline_Favourable", "SD",
                        "Wins", "N", "PairedP", "RivaMean", "BaselineMean"]
    directory = args.tables
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "riva_paired_contrasts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=contrast_columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(all_contrast_rows)
    write_table(directory, "riva_paired_contrasts_primary", contrast_columns, contrast_rows,
                "Paired contrasts versus RIVA for the two primary metrics; positive values favour RIVA.")

    budget_rows = build_budget_rows(summary, settings, experiment_methods, dl_mlp_methods,
                                    dl_cnn_datasets, dl_cnn_methods)
    budget_columns = ["Stage", "Setting", "Method", "Budget", "NSeeds", "OuterWorstBAcc_Mean",
                      "OuterWorstBAcc_SD", "OuterRobustBrier_Mean", "OuterRobustBrier_SD",
                      "OuterMeanBAcc_Mean", "OuterMeanBrier_Mean", "OuterAUROC_Mean"]
    write_table(directory, "riva_budget_curves", budget_columns, budget_rows,
                "Mean and SD outer metrics at each purchased budget checkpoint.")

    certificate_rows = []
    certificate_total = {"certified_steps": 0, "fallback_steps": 0}
    for key in sorted(summary["certificate"]):
        parts = key.split("__")
        dataset, encoder, method = parts[0], parts[1], parts[2]
        cert = summary["certificate"][key]
        certificate_total["certified_steps"] += int(cert["certified_steps"])
        certificate_total["fallback_steps"] += int(cert["fallback_steps"])
        certificate_rows.append({
            "Setting": setting_label(dataset, encoder),
            "Dataset": DATASET_DISPLAY.get(dataset, dataset),
            "Encoder": ENCODER_DISPLAY.get(encoder, encoder),
            "Method": METHOD_DISPLAY.get(method, method),
            "CertifiedSteps": str(cert["certified_steps"]),
            "FallbackSteps": str(cert["fallback_steps"]),
            "TotalLookAheadSteps": str(int(cert["certified_steps"]) + int(cert["fallback_steps"])),
            "DeclaredBounds": str(cert["n_declared_bounds"]),
            "Eps": ", ".join(fmt(x, 4) for x in cert.get("eps", [])),
            "Clusters": ", ".join(str(x) for x in cert.get("clusters", [])),
            "MeanNegativeHessianFraction": fmt(cert.get("mean_negative_hessian_fraction"), 4),
        })
    cert_columns = ["Setting", "Dataset", "Encoder", "Method", "CertifiedSteps", "FallbackSteps",
                    "TotalLookAheadSteps", "DeclaredBounds", "Eps", "Clusters", "MeanNegativeHessianFraction"]
    write_table(directory, "riva_certificate_diagnostics", cert_columns, certificate_rows,
                "Certificate diagnostics per setting and method.")
    certificate_total["n_diagnostics"] = len(certificate_rows)
    certificate_total["n_with_certified_steps"] = sum(
        1 for row in certificate_rows if int(row["CertifiedSteps"]) > 0)
    certificate_total["riva_fallback_steps"] = sum(
        int(row["FallbackSteps"]) for row in certificate_rows if row["Method"] == METHOD_DISPLAY["riva"])

    experiment_export = {}
    for dataset, encoder, key in settings:
        aggregate = summary["experiment"][key]
        contrasts = aggregate.get("paired_contrasts_vs_riva") or paired_contrasts(aggregate, experiment_methods)
        experiment_export[key] = {
            "dataset": dataset,
            "encoder": encoder,
            "methods": summarize_aggregates(aggregate, experiment_methods),
            "paired_contrasts_vs_riva": contrasts,
        }
    dl_mlp_export = {}
    for dataset, encoder, key in settings:
        aggregate = summary["dl_mlp"][key]
        dl_mlp_export[key] = {
            "dataset": dataset,
            "encoder": encoder,
            "methods": summarize_aggregates(aggregate, dl_mlp_methods),
            "paired_contrasts_vs_riva": paired_contrasts(aggregate, dl_mlp_methods),
        }
    dl_cnn_export = {}
    for dataset in dl_cnn_datasets:
        aggregate = summary["dl_cnn"][dataset]
        dl_cnn_export[dataset] = {
            "dataset": dataset,
            "methods": summarize_aggregates(aggregate, dl_cnn_methods),
            "paired_contrasts_vs_riva": paired_contrasts(aggregate, dl_cnn_methods),
        }
    evidence = {
        "study": "RIVA pathology benchmark",
        "generated": "2026-12-29",
        "provenance": {
            "config": str(args.config),
            "config_sha256": sha256_file(args.config),
            "summary": str(args.summary),
            "summary_sha256": sha256_file(args.summary),
            "counts": {
                "experiment_files": len(summary["experiment"]) * len(experiment_methods) * 10,
                "dl_mlp_files": len(summary["dl_mlp"]) * len(dl_mlp_methods) * 10,
                "dl_cnn_files": len(summary["dl_cnn"]) * len(dl_cnn_methods) * 3,
                "certificate_diagnostics": len(summary["certificate"]),
            },
            "dl_cnn_provenance": "local CPU rerun under the locked configuration; remote Kaggle output host blocked",
        },
        "methods": {
            "experiment": experiment_methods,
            "dl_mlp": dl_mlp_methods,
            "dl_cnn": dl_cnn_methods,
        },
        "experiment": experiment_export,
        "dl_mlp": dl_mlp_export,
        "dl_cnn": dl_cnn_export,
        "certificate": {
            "totals": certificate_total,
            "per_diagnostic": {
                key: {
                    "certified_steps": cert["certified_steps"],
                    "fallback_steps": cert["fallback_steps"],
                    "eps": cert.get("eps", []),
                    "clusters": cert.get("clusters", []),
                    "n_declared_bounds": cert["n_declared_bounds"],
                    "mean_negative_hessian_fraction": cert.get("mean_negative_hessian_fraction"),
                }
                for key, cert in summary["certificate"].items()
            },
        },
    }
    args.evidence.parent.mkdir(parents=True, exist_ok=True)
    args.evidence.write_text(json.dumps(evidence, indent=1) + "\n")

    plot_acquisition(summary, settings, experiment_methods, args.figures)
    plot_gaps(summary, settings, experiment_methods, dl_mlp_methods,
              dl_cnn_datasets, dl_cnn_methods, args.figures)
    from analyze_riva_extended import export_extended
    extended = export_extended(summary, config, args.summary.parent.parent,
                               args.tables, args.extended_evidence,
                               config_path=args.config, summary_path=args.summary)
    build_report(summary, config, settings, experiment_methods, dl_mlp_methods,
                 dl_cnn_methods, dl_cnn_datasets, args.report, args.evidence,
                 args.config, args.summary, certificate_total, extended=extended)
    print(f"wrote {len(acquisition_rows)} acquisition rows, {len(dl_mlp_rows)} DL-MLP rows, "
          f"{len(dl_cnn_rows)} DL-CNN rows, {len(contrast_rows)} primary contrast rows, "
          f"{len(budget_rows)} budget rows, {len(certificate_rows)} certificate rows, "
          f"{len(extended['per_domain_rows'])} per-domain rows, "
          f"{len(extended['action_rows'])} action rows, "
          f"{len(extended['uncertainty_rows'])} uncertainty rows")
    print(f"wrote {args.report}, {args.evidence}, and {args.extended_evidence}")


if __name__ == "__main__":
    main()
