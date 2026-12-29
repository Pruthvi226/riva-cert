"""Extended measured estimates for the RIVA pathology benchmark.

Reads the saved run artifacts (summary.json, per-seed result JSONs and replay
NPZs) and writes additional tables/evidence: per-domain outer metrics, replay
action/audit diagnostics and paired 95% confidence intervals. It never changes
RIVA decisions or the stored run results.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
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
ENCODER_DISPLAY = {"dinov2": "DINOv2", "phikon": "PHIKON"}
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
PRIMARY_METRICS = ("aulc_outer_balanced_accuracy_worst", "aulc_outer_brier_robust")
HIGHER_IS_BETTER = {
    "aulc_outer_balanced_accuracy_worst": True,
    "aulc_outer_brier_robust": False,
}


def sha256_file(path):
    import hashlib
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


def _trapz(y, x):
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(np.asarray(y, dtype=float), np.asarray(x, dtype=float)))


def _aulc(xs, ys):
    xs = np.asarray(xs, dtype=float)
    if len(xs) < 2 or xs[-1] <= xs[0]:
        return float("nan")
    return _trapz(ys, xs) / (xs[-1] - xs[0])


def _mean_std(values):
    vals = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not vals:
        return float("nan"), float("nan")
    if len(vals) == 1:
        return vals[0], 0.0
    return float(np.mean(vals)), float(np.std(vals, ddof=1))


def _ci95(values):
    vals = [float(v) for v in values if v is not None and not math.isnan(float(v))]
    if not vals:
        return float("nan"), float("nan"), float("nan")
    mean = float(np.mean(vals))
    if len(vals) == 1:
        return mean, mean, mean
    sd = float(np.std(vals, ddof=1))
    half = float(stats.t.ppf(0.975, len(vals) - 1) * sd / math.sqrt(len(vals)))
    return mean, mean - half, mean + half


def _result_files(directory, pattern="*__seed*__*.json"):
    out = []
    for path in sorted(Path(directory).glob(pattern)):
        with path.open() as stream:
            payload = json.load(stream)
        if "method" not in payload or "curves" not in payload or not payload["curves"]:
            continue
        out.append(payload)
    return out


def _setting_display(stage, dataset, encoder):
    if stage == "dl_cnn":
        return DATASET_DISPLAY.get(dataset, dataset)
    return f"{DATASET_DISPLAY.get(dataset, dataset)} / {ENCODER_DISPLAY.get(encoder, encoder)}"


def _collect_stage_results(wd):
    stages = {
        "acquisition": _result_files(wd / "results"),
        "dl_mlp": _result_files(wd / "results" / "dl_mlp"),
        "dl_cnn": _result_files(wd / "results" / "dl_cnn", "*__seed*__*.json"),
    }
    collected = {}
    for stage, payloads in stages.items():
        for payload in payloads:
            dataset = payload["dataset"]
            encoder = payload.get("encoder")
            if stage == "dl_cnn":
                key = dataset
                display = _setting_display(stage, dataset, None)
            else:
                key = f"{dataset}__{encoder}"
                display = _setting_display(stage, dataset, encoder)
            method = payload["method"]
            seed = int(payload["seed"])
            collected.setdefault(stage, {}).setdefault(key, {}).setdefault(method, {})[seed] = payload
            collected.setdefault("_display", {}).setdefault(stage, {})[key] = display
    return collected


def _per_domain_summary(collected):
    per_domain = {}
    rows = []
    for stage in ("acquisition", "dl_mlp", "dl_cnn"):
        stage_data = collected.get(stage, {})
        for key, methods in stage_data.items():
            display = collected["_display"][stage][key]
            for method, seeds in methods.items():
                domain_seed_metrics = {}
                for seed, payload in seeds.items():
                    curves = payload["curves"]
                    xs = [float(c["budget"]) for c in curves]
                    domains = sorted(
                        {d for c in curves for d in c["outer"].get("per_domain", {})},
                        key=lambda d: (int(d) if str(d).isdigit() else str(d)),
                    )
                    for domain in domains:
                        ys = {
                            "brier": [float(c["outer"]["per_domain"][domain]["brier"]) for c in curves],
                            "balanced_accuracy": [
                                float(c["outer"]["per_domain"][domain]["balanced_accuracy"]) for c in curves],
                            "auroc": [float(c["outer"]["per_domain"][domain]["auroc"]) for c in curves],
                        }
                        entry = domain_seed_metrics.setdefault(domain, {})
                        for metric, values in ys.items():
                            entry.setdefault(f"{metric}_aulc", {})[seed] = _aulc(xs, values)
                            entry.setdefault(f"{metric}_final", {})[seed] = values[-1]
                for domain, metrics in sorted(
                        domain_seed_metrics.items(),
                        key=lambda item: (int(item[0]) if str(item[0]).isdigit() else str(item[0]))):
                    agg = {}
                    for metric_name, seed_values in metrics.items():
                        mean, sd = _mean_std(seed_values.values())
                        agg[metric_name] = {"mean": mean, "std": sd}
                    for metric_name in ("balanced_accuracy", "brier", "auroc"):
                        per_domain.setdefault(stage, {}).setdefault(key, {}).setdefault(
                            method, {})[domain] = {
                            "aulc": agg[f"{metric_name}_aulc"],
                            "final": agg[f"{metric_name}_final"],
                        }
                    rows.append({
                        "Stage": stage,
                        "Setting": display,
                        "Domain": str(domain),
                        "Method": METHOD_DISPLAY.get(method, method),
                        "Seeds": str(len(seeds)),
                        "OuterBAccAULC_Mean": fmt(agg["balanced_accuracy_aulc"]["mean"]),
                        "OuterBAccAULC_SD": fmt(agg["balanced_accuracy_aulc"]["std"]),
                        "OuterBrierAULC_Mean": fmt(agg["brier_aulc"]["mean"]),
                        "OuterBrierAULC_SD": fmt(agg["brier_aulc"]["std"]),
                        "OuterAUROCAULC_Mean": fmt(agg["auroc_aulc"]["mean"]),
                        "FinalBAcc_Mean": fmt(agg["balanced_accuracy_final"]["mean"]),
                        "FinalBrier_Mean": fmt(agg["brier_final"]["mean"]),
                        "FinalAUROC_Mean": fmt(agg["auroc_final"]["mean"]),
                    })
    return per_domain, rows


def _action_diagnostics(wd, collected):
    diagnostics = {}
    rows = []
    for key, methods in collected.get("acquisition", {}).items():
        dataset, encoder = key.split("__", 1)
        display = collected["_display"]["acquisition"][key]
        for method, seeds in methods.items():
            per_seed = {}
            for seed in seeds:
                npz_path = wd / "results" / f"{dataset}__{encoder}__seed{seed}__{method}.npz"
                if not npz_path.exists():
                    continue
                replay = np.load(npz_path)
                items = np.asarray(replay["acq_items"])
                channels = np.asarray(replay["acq_channels"])
                costs = np.asarray(replay["acq_costs"], dtype=float)
                n_items = int(len(items))
                unique = int(len(np.unique(items)))
                reference = int(np.sum(channels == 1))
                total_cost = float(np.sum(costs))
                per_seed[seed] = {
                    "unique_items": float(unique),
                    "repeat_rate": float(1.0 - unique / n_items) if n_items else float("nan"),
                    "reference_audits": float(reference),
                    "reference_share": float(reference / n_items) if n_items else float("nan"),
                    "cheap_votes": float(n_items - reference),
                    "total_cost": total_cost,
                    "cost_per_unique_item": float(total_cost / unique) if unique else float("nan"),
                    "n_items": float(n_items),
                }
            if not per_seed:
                continue
            agg = {}
            for metric_name in per_seed[next(iter(per_seed))]:
                vals = [entry[metric_name] for entry in per_seed.values()]
                mean, sd = _mean_std(vals)
                agg[metric_name] = {"mean": mean, "std": sd}
            diagnostics.setdefault(key, {})[method] = {"seeds": len(per_seed), "metrics": agg}
            rows.append({
                "Stage": "acquisition",
                "Setting": display,
                "Method": METHOD_DISPLAY.get(method, method),
                "Seeds": str(len(per_seed)),
                "UniqueItems_Mean": fmt(agg["unique_items"]["mean"], 2),
                "RepeatRate_Mean": fmt(agg["repeat_rate"]["mean"], 4),
                "ReferenceAudits_Mean": fmt(agg["reference_audits"]["mean"], 2),
                "ReferenceShare_Mean": fmt(agg["reference_share"]["mean"], 4),
                "TotalCost_Mean": fmt(agg["total_cost"]["mean"], 2),
                "CostPerUniqueItem_Mean": fmt(agg["cost_per_unique_item"]["mean"], 4),
            })
    return diagnostics, rows


def _seed_stats(per_seed):
    values = [float(per_seed[key]) for key in sorted(per_seed, key=lambda x: int(x))]
    mean, low, high = _ci95(values)
    _, sd = _mean_std(values)
    return {"mean": mean, "std": sd, "ci95_low": low, "ci95_high": high, "n": len(values)}, values


def _uncertainty(summary):
    rows = []
    output = {}
    for stage, summary_key in (("acquisition", "experiment"), ("dl_mlp", "dl_mlp"), ("dl_cnn", "dl_cnn")):
        for key, aggregate in summary.get(summary_key, {}).items():
            if "riva" not in aggregate:
                continue
            if stage == "dl_cnn":
                display = DATASET_DISPLAY.get(key, key)
            else:
                dataset, encoder = key.split("__", 1)
                display = f"{DATASET_DISPLAY.get(dataset, dataset)} / {ENCODER_DISPLAY.get(encoder, encoder)}"
            for metric in PRIMARY_METRICS:
                if metric not in aggregate["riva"]["aulc"]:
                    continue
                riva_stats, riva_values = _seed_stats(aggregate["riva"]["aulc"][metric]["per_seed"])
                for baseline, entry in aggregate.items():
                    if baseline == "riva" or not isinstance(entry, dict) or "aulc" not in entry:
                        continue
                    if metric not in entry["aulc"]:
                        continue
                    base_stats, base_values = _seed_stats(entry["aulc"][metric]["per_seed"])
                    riva_map = aggregate["riva"]["aulc"][metric]["per_seed"]
                    base_map = entry["aulc"][metric]["per_seed"]
                    keys = sorted(set(riva_map) & set(base_map), key=lambda x: int(x))
                    diffs = [
                        (float(riva_map[k]) - float(base_map[k])) if HIGHER_IS_BETTER[metric]
                        else (float(base_map[k]) - float(riva_map[k]))
                        for k in keys
                    ]
                    delta_mean, delta_low, delta_high = _ci95(diffs)
                    if len(keys) > 1 and any(abs(d - delta_mean) > 1e-15 for d in diffs):
                        _, p_value = stats.ttest_rel([float(riva_map[k]) for k in keys],
                                                     [float(base_map[k]) for k in keys])
                        p_value = float(p_value) if not math.isnan(float(p_value)) else float("nan")
                    else:
                        p_value = float("nan")
                    record = {
                        "stage": stage,
                        "setting": display,
                        "metric": metric,
                        "baseline": baseline,
                        "riva": riva_stats,
                        "baseline_stats": base_stats,
                        "delta_favourable": {
                            "mean": delta_mean,
                            "ci95_low": delta_low,
                            "ci95_high": delta_high,
                            "wins": sum(1 for d in diffs if d > 0),
                            "n": len(keys),
                            "paired_p": p_value,
                        },
                    }
                    output.setdefault(stage, {}).setdefault(key, {}).setdefault(metric, {})[baseline] = record
                    rows.append({
                        "Stage": stage,
                        "Setting": display,
                        "Baseline": METHOD_DISPLAY.get(baseline, baseline),
                        "Metric": metric,
                        "Seeds": str(len(keys)),
                        "RivaMean": fmt(riva_stats["mean"]),
                        "RivaCI95Low": fmt(riva_stats["ci95_low"]),
                        "RivaCI95High": fmt(riva_stats["ci95_high"]),
                        "BaselineMean": fmt(base_stats["mean"]),
                        "BaselineCI95Low": fmt(base_stats["ci95_low"]),
                        "BaselineCI95High": fmt(base_stats["ci95_high"]),
                        "DeltaFavourableMean": fmt(delta_mean),
                        "DeltaFavourableCI95Low": fmt(delta_low),
                        "DeltaFavourableCI95High": fmt(delta_high),
                        "Wins": str(sum(1 for d in diffs if d > 0)),
                        "N": str(len(keys)),
                        "PairedP": fmt_p(p_value),
                    })
    return output, rows


def _best_baseline_per_setting(summary, stage, key, methods):
    aggregate = summary.get(stage, {}).get(key, {})
    means = {}
    for method in methods:
        if method in aggregate and method not in EXCLUDED_BASELINES:
            metric = aggregate[method].get("aulc", {}).get("aulc_outer_balanced_accuracy_worst")
            if metric is not None:
                means[method] = float(metric["mean"])
    return max(means, key=means.get) if means else None


def _coverage(wd, config):
    coverage = {}
    for name, dcfg in config.get("datasets", {}).items():
        entry = {
            "encoders": dcfg.get("encoders", []),
            "inner_domains": dcfg.get("inner_domains", []),
            "outer_domains": dcfg.get("outer_domains", []),
            "budgets": dcfg.get("budgets", []),
            "subset": dcfg.get("subset", {}),
            "channel_kind": dcfg.get("channel", {}).get("kind"),
            "expanded_from": config.get("expanded_from", {}).get(name),
        }
        man_path = wd / "data" / name / "manifest.npz"
        if man_path.exists():
            man = np.load(man_path, allow_pickle=True)
            roles = man["role"]
            entry["n_total"] = int(len(man["label"]))
            entry["n_pool"] = int(np.sum(roles == 0))
            entry["n_dev"] = int(np.sum(roles == 1))
            entry["n_outer"] = int(np.sum(roles == 2))
            entry["n_domains"] = int(len(np.unique(man["domain"])))
        coverage[name] = entry
    return coverage


def export_extended(summary, config, wd, tables_dir, evidence_path, config_path=None,
                    summary_path=None):
    wd = Path(wd)
    collected = _collect_stage_results(wd)
    per_domain, per_domain_rows = _per_domain_summary(collected)
    action_diagnostics, action_rows = _action_diagnostics(wd, collected)
    uncertainty, uncertainty_rows = _uncertainty(summary)
    coverage = _coverage(wd, config)

    experiment_methods = list(config.get("methods") or [])
    for key in summary.get("experiment", {}):
        for method in summary["experiment"][key]:
            if method != "paired_contrasts_vs_riva" and method not in experiment_methods:
                experiment_methods.append(method)

    def md_filter_selected(rows, key_field="Setting", method_field="Method", summary_stage="experiment"):
        selected = {"RIVA", "Robust EER", "Entropy", "Random"}
        row_stage = "acquisition" if summary_stage == "experiment" else summary_stage
        for key in summary.get(summary_stage, {}):
            dataset, *rest = key.split("__")
            best = _best_baseline_per_setting(summary, summary_stage, key, experiment_methods)
            if best:
                selected.add(METHOD_DISPLAY.get(best, best))
        return [row for row in rows if row[method_field] in selected and row["Stage"] == row_stage]

    per_domain_columns = [
        "Stage", "Setting", "Domain", "Method", "Seeds",
        "OuterBAccAULC_Mean", "OuterBAccAULC_SD",
        "OuterBrierAULC_Mean", "OuterBrierAULC_SD", "OuterAUROCAULC_Mean",
        "FinalBAcc_Mean", "FinalBrier_Mean", "FinalAUROC_Mean",
    ]
    write_table(
        tables_dir, "riva_per_domain_aulc", per_domain_columns, per_domain_rows,
        "Per-domain outer evaluation estimates from the measured runs (mean over seeds). "
        "Full per-method rows are in the CSV; the Markdown/LaTeX view keeps RIVA, Robust EER, "
        "Entropy, Random and the best baseline per setting.",
        md_rows=md_filter_selected(per_domain_rows, "Setting", "Method", "experiment"),
    )

    action_columns = [
        "Stage", "Setting", "Method", "Seeds", "UniqueItems_Mean", "RepeatRate_Mean",
        "ReferenceAudits_Mean", "ReferenceShare_Mean", "TotalCost_Mean",
        "CostPerUniqueItem_Mean",
    ]
    write_table(
        tables_dir, "riva_action_diagnostics", action_columns, action_rows,
        "Replay action/audit diagnostics aggregated over paired seeds.",
        md_rows=md_filter_selected(action_rows, "Setting", "Method", "experiment"),
    )

    uncertainty_columns = [
        "Stage", "Setting", "Baseline", "Metric", "Seeds",
        "RivaMean", "RivaCI95Low", "RivaCI95High",
        "BaselineMean", "BaselineCI95Low", "BaselineCI95High",
        "DeltaFavourableMean", "DeltaFavourableCI95Low", "DeltaFavourableCI95High",
        "Wins", "N", "PairedP",
    ]
    md_uncertainty = []
    for row in uncertainty_rows:
        if row["Metric"] not in PRIMARY_METRICS:
            continue
        if row["Baseline"] not in {"RIVA", "Robust EER", "Random"}:
            continue
        if row["Stage"] not in {"acquisition", "dl_mlp"}:
            continue
        if row["Baseline"] == "RIVA":
            continue
        md_uncertainty.append(row)
    write_table(
        tables_dir, "riva_uncertainty_ci", uncertainty_columns, uncertainty_rows,
        "Paired 95% t-confidence intervals over seeds for RIVA and each baseline, and for the "
        "favourable paired difference (RIVA minus baseline for balanced accuracy; baseline minus "
        "RIVA for Brier).",
        md_rows=md_uncertainty,
    )

    evidence = {
        "study": "RIVA pathology benchmark - extended estimates",
        "generated": "2026-12-29",
        "provenance": {
            "config": str(config_path) if config_path else None,
            "config_sha256": sha256_file(config_path) if config_path else None,
            "summary": str(summary_path) if summary_path else None,
            "summary_sha256": sha256_file(summary_path) if summary_path else None,
            "source": "saved run artifacts under runs/riva_pathology/results",
        },
        "coverage": coverage,
        "per_domain": per_domain,
        "action_diagnostics": action_diagnostics,
        "uncertainty": uncertainty,
    }
    evidence_path = Path(evidence_path)
    evidence_path.parent.mkdir(parents=True, exist_ok=True)
    evidence_path.write_text(json.dumps(evidence, indent=1) + "\n")
    return {
        "per_domain": per_domain,
        "per_domain_rows": per_domain_rows,
        "action_diagnostics": action_diagnostics,
        "action_rows": action_rows,
        "uncertainty": uncertainty,
        "uncertainty_rows": uncertainty_rows,
        "coverage": coverage,
        "evidence_path": evidence_path,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("runs/riva_pathology/results/summary.json"))
    parser.add_argument("--config", type=Path, default=Path("configs/riva_pathology.json"))
    parser.add_argument("--work", type=Path, default=Path("runs/riva_pathology"))
    parser.add_argument("--tables", type=Path, default=Path("paper/tables"))
    parser.add_argument("--evidence", type=Path,
                        default=Path("docs/evidence/riva_pathology_extended_2026_12_29.json"))
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    config = json.loads(args.config.read_text())
    out = export_extended(summary, config, args.work, args.tables, args.evidence,
                          args.config, args.summary)
    print(f"wrote {len(out['per_domain_rows'])} per-domain rows, {len(out['action_rows'])} action rows, "
          f"{len(out['uncertainty_rows'])} uncertainty rows, {args.evidence}")


if __name__ == "__main__":
    main()
