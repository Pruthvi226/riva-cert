"""Phase 3 measured estimates for the RIVA-BR pathology variants.

Reads saved acquisition result JSONs (never changes them) and compares RIVA-BR
against RIVA-CBPI, RIVA-L, Original RIVA and every complete baseline on the two
primary outer metrics. Writes JSON evidence plus CSV/Markdown/LaTeX tables.
"""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]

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
    "bait": "BAIT (V-optimal)",
    "epig": "EPIG",
    "riva": "RIVA",
    "riva_no_repeat": "RIVA (no repeat)",
    "riva_safe": "RIVA safe-cost",
    "riva_lap": "RIVA-L (Laplace branch)",
    "riva_lap_eb": "RIVA-L + EB cert",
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
RIVA_FAMILY = {
    "riva", "riva_no_repeat", "riva_safe", "riva_lap", "riva_lap_eb",
    "riva_cb", "riva_pi", "riva_cbpi", "riva_cb_nr", "riva_pi_nr", "riva_cbpi_nr",
    "riva_br", "riva_br_screen", "riva_br_screen_nr", "riva_br_cheap",
    "riva_br_probit", "riva_br_unbal", "riva_br_short",
}
TARGET = "riva_br_cheap"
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
METRICS = {
    "aulc_outer_balanced_accuracy_worst": ("Outer worst BAcc AULC", True),
    "aulc_outer_brier_robust": ("Outer robust Brier AULC", False),
}


def _aulc(xs, ys):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if len(xs) < 2 or xs[-1] <= xs[0]:
        return float("nan")
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(ys, xs) / (xs[-1] - xs[0]))


def payload_aulc(payload, metric):
    if metric == "aulc_outer_balanced_accuracy_worst":
        key = "balanced_accuracy_worst"
    elif metric == "aulc_outer_brier_robust":
        key = "brier_robust"
    else:
        raise ValueError(f"unknown metric {metric}")
    curves = payload["curves"]
    xs = [float(c["budget"]) for c in curves]
    ys = [float(c["outer"][key]) for c in curves]
    return _aulc(xs, ys)


def paired_summary(diffs):
    arr = np.asarray(list(diffs), dtype=float)
    n = len(arr)
    if n == 0:
        return {"mean": float("nan"), "sd": float("nan"), "ci_low": float("nan"),
                "ci_high": float("nan"), "p": float("nan"), "wins": 0, "n": 0}
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else float("nan")
    if n > 1 and sd > 0:
        tcrit = float(stats.t.ppf(0.975, n - 1))
        half = tcrit * sd / math.sqrt(n)
        p = float(stats.ttest_1samp(arr, 0.0).pvalue)
    else:
        half = float("nan")
        p = float("nan")
    return {"mean": mean, "sd": sd, "ci_low": mean - half, "ci_high": mean + half,
            "p": p, "wins": int(np.sum(arr > 0)), "n": int(n)}


def _setting_label(setting):
    dataset, encoder = setting.split("__", 1)
    return f"{DATASET_DISPLAY.get(dataset, dataset)} / {ENCODER_DISPLAY.get(encoder, encoder)}"


_RESULT_NAME = re.compile(
    r"^(?P<dataset>.+?)__(?P<encoder>.+?)__seed(?P<seed>\d+)__(?P<method>.+)$")


def load_results(res_dir):
    data = {}
    for path in sorted(Path(res_dir).glob("*__seed*__*.json")):
        match = _RESULT_NAME.match(path.stem)
        if match is None:
            continue
        dataset = match.group("dataset")
        encoder = match.group("encoder")
        seed = int(match.group("seed"))
        method = match.group("method")
        payload = json.loads(path.read_text())
        data.setdefault(f"{dataset}__{encoder}", {}).setdefault(method, {})[seed] = payload
    return data


def _complete_methods(methods_by_seed, target):
    if target not in methods_by_seed:
        return []
    n_target = len(methods_by_seed[target])
    return sorted(m for m, seeds in methods_by_seed.items() if len(seeds) == n_target)


def contrast_for(values, metric, target, baseline):
    """Paired differences favourable to the target (positive favours target)."""
    higher = METRICS[metric][1]
    a = values[target]
    b = values[baseline]
    keys = sorted(set(a) & set(b))
    return [a[k] - b[k] if higher else b[k] - a[k] for k in keys]


def analyze(data, target=TARGET):
    target_settings = {s: m for s, m in data.items() if target in m}
    if not target_settings:
        return {"target": target, "settings": {}, "pooled_contrasts": {}}
    global_complete = set.intersection(*[
        set(_complete_methods(methods, target)) for methods in target_settings.values()])
    settings_out = {}
    pooled_diffs = {}
    for setting, methods in sorted(target_settings.items()):
        complete = sorted(global_complete)
        if target not in complete:
            continue
        per_metric = {}
        for metric in METRICS:
            values = {m: {s: payload_aulc(methods[m][s], metric) for s in methods[m]}
                      for m in complete}
            means = {m: float(np.mean(list(values[m].values()))) for m in complete}
            higher = METRICS[metric][1]
            baselines = [m for m in complete if m not in RIVA_FAMILY]
            best_baseline = max(baselines, key=lambda m: means[m] if higher else -means[m])
            order = sorted(complete, key=lambda m: means[m], reverse=higher)
            contrasts = {}
            for baseline in complete:
                if baseline == target:
                    continue
                diffs = contrast_for(values, metric, target, baseline)
                contrasts[baseline] = paired_summary(diffs)
                pooled_diffs.setdefault((metric, baseline), []).extend(diffs)
            delta = means[target] - means[best_baseline]
            per_metric[metric] = {
                "means": means,
                "seeds": {m: len(methods[m]) for m in complete},
                "best_baseline": best_baseline,
                "best_baseline_mean": means[best_baseline],
                "delta_vs_best_baseline": delta if higher else -delta,
                "rank": order.index(target) + 1,
                "n_methods": len(complete),
                "riva_rank": order.index("riva") + 1 if "riva" in order else None,
                "contrasts": contrasts,
            }
        settings_out[setting] = {
            "label": _setting_label(setting),
            "methods": complete,
            "metric": per_metric,
        }
    pooled = {}
    for (metric, baseline), diffs in sorted(pooled_diffs.items()):
        pooled.setdefault(baseline, {})[metric] = paired_summary(diffs)
    diagnostics = {}
    diagnostic_keys = ("n_cheap_votes", "n_reference", "n_evidence_items")
    for method in sorted(global_complete):
        rows = []
        for setting, methods in sorted(target_settings.items()):
            for seed, payload in methods[method].items():
                curve = payload["curves"][-1]
                if not all(key in curve for key in diagnostic_keys):
                    continue
                observations = float(curve["n_cheap_votes"]) + float(curve["n_reference"])
                unique = float(curve["n_evidence_items"])
                rows.append({
                    "unique_rate": unique / observations if observations else float("nan"),
                    "reference_share": float(curve["n_reference"]) / observations if observations else float("nan"),
                    "wall_seconds": float(payload.get("wall_seconds", float("nan"))),
                })
        diagnostics[method] = {
            key: (float(np.nanmean([row[key] for row in rows])) if rows else float("nan"))
            for key in ("unique_rate", "reference_share", "wall_seconds")
        }
        diagnostics[method]["n"] = len(rows)
    return {
        "target": target,
        "settings": settings_out,
        "pooled_contrasts": pooled,
        "action_diagnostics": diagnostics,
    }


def _fmt(value, digits=4):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "NA"
    return f"{float(value):.{digits}f}"


def _fmt_p(p):
    if p is None or (isinstance(p, float) and math.isnan(p)):
        return "NA"
    return f"{p:.3g}"


def _escape_tex(text):
    out = str(text)
    for old, new in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"),
                     ("#", r"\#"), ("_", r"\_"), ("{", r"\{"), ("}", r"\}"),
                     ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")):
        out = out.replace(old, new)
    return out


def write_table(directory, name, columns, rows, note=""):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    markdown = ["| " + " | ".join(columns) + " |",
                "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in rows:
        markdown.append("| " + " | ".join(str(row[c]) for c in columns) + " |")
    if note:
        markdown.extend(["", note])
    (directory / f"{name}.md").write_text("\n".join(markdown) + "\n")
    latex = [r"\begin{tabular}{" + "l" + "r" * (len(columns) - 1) + "}", r"\hline"]
    latex.append(" & ".join(_escape_tex(c) for c in columns) + r" \\")
    latex.append(r"\hline")
    for row in rows:
        latex.append(" & ".join(_escape_tex(row[c]) for c in columns) + r" \\")
    latex.extend([r"\hline", r"\end{tabular}"])
    (directory / f"{name}.tex").write_text("\n".join(latex) + "\n")


def build_tables(result, tables_dir, target=TARGET):
    summary_rows = []
    for setting, entry in result["settings"].items():
        bacc = entry["metric"]["aulc_outer_balanced_accuracy_worst"]
        brier = entry["metric"]["aulc_outer_brier_robust"]
        summary_rows.append({
            "Setting": entry["label"],
            "Seeds": bacc["seeds"][target],
            "Methods": bacc["n_methods"],
            "Riva": _fmt(bacc["means"].get("riva")),
            "RivaL": _fmt(bacc["means"].get("riva_lap")),
            "RivaCBPI": _fmt(bacc["means"].get("riva_cbpi")),
            "RivaBR": _fmt(bacc["means"][target]),
            "BestBaseline": METHOD_DISPLAY.get(bacc["best_baseline"], bacc["best_baseline"]),
            "BestBaselineAULC": _fmt(bacc["best_baseline_mean"]),
            "BRMinusBest": _fmt(bacc["delta_vs_best_baseline"]),
            "BRRank": f"{bacc['rank']}/{bacc['n_methods']}",
            "RivaRank": f"{bacc['riva_rank']}/{bacc['n_methods']}" if bacc["riva_rank"] else "NA",
            "BRBrier": _fmt(brier["means"][target]),
            "BestBaselineBrier": _fmt(brier["best_baseline_mean"]),
        })
    write_table(tables_dir, "riva_br_aulc", list(summary_rows[0].keys()), summary_rows,
                "RIVA-BR versus RIVA-CBPI, RIVA-L, Original RIVA and the best non-RIVA "
                "baseline (outer worst balanced accuracy AULC; higher is better).")

    contrast_rows = []
    for setting, entry in result["settings"].items():
        for metric, (label, _higher) in METRICS.items():
            stats_by_baseline = entry["metric"][metric]["contrasts"]
            for baseline in sorted(stats_by_baseline):
                s = stats_by_baseline[baseline]
                contrast_rows.append({
                    "Scope": entry["label"],
                    "Metric": label,
                    "Baseline": METHOD_DISPLAY.get(baseline, baseline),
                    "MeanDiffFavourable": _fmt(s["mean"]),
                    "SD": _fmt(s["sd"]),
                    "CI95Low": _fmt(s["ci_low"]),
                    "CI95High": _fmt(s["ci_high"]),
                    "Wins": str(s["wins"]),
                    "N": str(s["n"]),
                    "PairedP": _fmt_p(s["p"]),
                })
    for metric, (label, _higher) in METRICS.items():
        for baseline in sorted(result["pooled_contrasts"]):
            s = result["pooled_contrasts"][baseline][metric]
            contrast_rows.append({
                "Scope": "All settings (pooled)",
                "Metric": label,
                "Baseline": METHOD_DISPLAY.get(baseline, baseline),
                "MeanDiffFavourable": _fmt(s["mean"]),
                "SD": _fmt(s["sd"]),
                "CI95Low": _fmt(s["ci_low"]),
                "CI95High": _fmt(s["ci_high"]),
                "Wins": str(s["wins"]),
                "N": str(s["n"]),
                "PairedP": _fmt_p(s["p"]),
            })
    write_table(tables_dir, "riva_br_contrasts", list(contrast_rows[0].keys()), contrast_rows,
                "Paired differences over seeds favouring RIVA-BR (positive means RIVA-BR is "
                "better); 95% CI from the paired t distribution.")
    diagnostic_rows = []
    for method, values in sorted(result.get("action_diagnostics", {}).items()):
        diagnostic_rows.append({
            "Method": METHOD_DISPLAY.get(method, method),
            "UniqueRate": _fmt(values["unique_rate"]),
            "ReferenceShare": _fmt(values["reference_share"]),
            "MeanWallSeconds": _fmt(values["wall_seconds"], 2),
            "N": str(values["n"]),
        })
    if diagnostic_rows:
        write_table(tables_dir, "riva_br_action_diagnostics",
                    list(diagnostic_rows[0].keys()), diagnostic_rows,
                    "Mean final-checkpoint action and runtime diagnostics over all frozen "
                    "settings and seeds (unique evidence items per purchased observation, "
                    "reference share and wall-clock seconds per run).")
    return summary_rows, contrast_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=ROOT / "runs" / "riva_pathology")
    parser.add_argument("--tables", type=Path, default=ROOT / "paper" / "tables")
    parser.add_argument("--evidence", type=Path,
                        default=ROOT / "docs" / "evidence" / "riva_phase3.json")
    parser.add_argument("--target", default=TARGET)
    args = parser.parse_args()
    data = load_results(args.work / "results")
    result = analyze(data, target=args.target)
    summary_rows, contrast_rows = build_tables(result, args.tables, target=args.target)
    args.evidence.parent.mkdir(parents=True, exist_ok=True)
    result["tables"] = {"riva_br_aulc": summary_rows, "riva_br_contrasts": contrast_rows,
                        "riva_br_action_diagnostics": result.get("action_diagnostics", {})}
    args.evidence.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(summary_rows)} settings, {len(contrast_rows)} contrast rows, {args.evidence}")


if __name__ == "__main__":
    main()
