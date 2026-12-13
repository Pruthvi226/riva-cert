"""Summarize the paired scaling pilot without publishing local patient-level artifacts."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import matplotlib
import numpy as np
from scipy.stats import norm
from threadpoolctl import threadpool_limits

from run_final_consolidation import domain_metrics
from scaled_batch_methods import greedy

matplotlib.use("Agg")
import matplotlib.pyplot as plt


RUN = Path("runs/scaled")
OUT = Path("docs/evidence/original_riva_scaling")
CHECKPOINTS = np.arange(0, 65, 16)
METRICS = ["worst_balanced_accuracy", "minority_recall", "specificity", "macro_f1", "worst_brier", "auroc", "auprc"]


def save_csv(name, data):
    if not data:
        return
    with (OUT/name).open("w", encoding="utf-8", newline="") as handle:
        keys = list(dict.fromkeys(k for row in data for k in row))
        result = csv.DictWriter(handle, keys)
        result.writeheader()
        result.writerows(data)


def resample(rows, draws):
    result = []
    for domain, weights in enumerate(draws):
        stats = np.asarray([point[domain] for point in rows])
        means = weights@stats.transpose(1, 0, 2).reshape(len(stats[0]), -1)
        result.append(means.reshape(len(weights), len(CHECKPOINTS), 4))
    worst = domain_metrics(np.stack(result))[..., 1].min(axis=0)
    return np.trapezoid(worst, CHECKPOINTS, axis=1)/64


def summarize_replay(payload, cfg):
    source = payload["protocol"]
    fixed = [r for r in payload["records"] if r["width"] != "full"]
    names = cfg["methods"]+["bait_clean"] if source["mode"] == "noisy" else cfg["methods"]
    actual = {(r["seed"], r["method"]) for r in fixed}
    if len(actual) != len(fixed) or actual != {(s, m) for s in cfg["seeds"] for m in names}:
        raise ValueError(f"Missing or duplicate rows in {source['cohort']} {source['lane']}")
    counts = list(source["domains"].values())
    rng = np.random.default_rng(96561)
    draws = [rng.multinomial(n, np.full(n, 1/n), size=cfg["bootstrap_draws"])/n
             for n in counts] if min(counts)>=5 else []
    arms, pairs, curves = [], [], []
    for width in sorted({str(r["width"]) for r in payload["records"]}):
        rows = [r for r in payload["records"] if str(r["width"]) == width]
        grouped = {}
        for row in rows:
            end = row["points"][-1]
            if row["opening_cost"]+64 != end["cost"]:
                raise ValueError("The final ledger differs across compared trajectories")
            for record in row["points"]:
                curves.append(dict(dataset=source["cohort"], lane=source["lane"], width=width, seed=row["seed"],
                                   method=row["method"], **record))
            points = {p["added"]: p["worst_balanced_accuracy"] for p in row["points"]}
            area = float(np.trapezoid([points[k] for k in CHECKPOINTS], CHECKPOINTS)/64)
            prefix = float(np.trapezoid([points[k] for k in (0, 4, 8, 12, 16)], dx=4)/16)
            grouped.setdefault(row["method"], {})[row["seed"]] = (area, row)
            row["area"] = area
            row["area16"] = prefix
            row["target_cost"] = next((p["cost"] for p in row["points"]
                                       if p["worst_balanced_accuracy"] >= .55 and p["minority_recall"] >= .30), None)
        for method, entries in grouped.items():
            records = [r for _, r in entries.values()]
            solves = [v for r in records for v in r["solve"]]
            arm = dict(width=width, method=method, trajectories=len(records), paid_cost=records[0]["points"][-1]["cost"],
                       area=mean(r["area"] for r in records), area16=mean(r["area16"] for r in records),
                       wall=mean(r["wall"] for r in records),
                       acquisition_wall=mean(r["acquisition_wall"] for r in records),
                       refit_wall=mean(r["refit_wall"] for r in records),
                       target_costs=[r["target_cost"] for r in records])
            arm.update({k: mean(vals) if (vals := [r["points"][-1].get(k) for r in records if r["points"][-1].get(k) is not None])
                        else None for k in METRICS})
            if solves:
                arm.update(certified=sum(s["certified"] for s in solves), solves=len(solves),
                           timed_out=sum(s["timed_out"] for s in solves), max_gap=max(s["gap"] for s in solves),
                           median_gap=float(np.median([s["gap"] for s in solves])))
            arms.append(arm)
        control = grouped["riva_joint"]
        bootstrap = {}
        if draws and width != "full":
            bootstrap = {name: {s: resample(r["statistics"], draws) for s, (_, r) in entries.items()}
                         for name, entries in grouped.items()}
        for name, entries in grouped.items():
            if name == "riva_joint":
                continue
            seeds = sorted(set(control)&set(entries))
            diffs = [control[s][0]-entries[s][0] for s in seeds]
            grouped_interval = None
            valid = 0
            if bootstrap:
                boot = np.mean([bootstrap["riva_joint"][s]-bootstrap[name][s] for s in seeds], axis=0)
                boot = boot[np.isfinite(boot)]
                valid = len(boot)
                if valid >= .99*cfg["bootstrap_draws"]:
                    # Up to six planned lanes and thirteen non-primary controls.
                    tail = .05/(2*6*13)
                    grouped_interval = np.quantile(boot, [tail, 1-tail]).tolist()
            pairs.append(dict(width=width, comparator=name, mean_difference=mean(diffs), seed_differences=diffs,
                              interval=grouped_interval, valid_draws=valid))
    return dict(arms=arms, comparisons=pairs, peak_rss_kib=payload["peak_rss_kib"]), curves


def main():
    cfg = json.loads(Path("configs/original_riva_scaling.json").read_bytes())
    OUT.mkdir(exist_ok=True, parents=True)
    destination, combined, widths, channels, convergence = {}, [], [], [], []
    with threadpool_limits(1):
        for source in sorted(RUN.glob("*-*-*.json")):
            data = source.read_bytes()
            raw = json.loads(data)
            spec = raw.get("protocol")
            if spec is None:
                continue
            category = spec["command"]
            label = f"{spec['cohort']}-{spec['lane']}"
            report = destination.setdefault(label, {})
            report[category+"_sha256"] = sha256(data).hexdigest()
            report["protocol"] = spec
            report[category+"_runtime"] = dict(process_cpu_seconds=raw["cpu_seconds"], peak_rss_kib=raw["peak_rss_kib"])
            if category == "replay":
                report["replay"], curves = summarize_replay(raw, cfg)
                combined.extend(curves)
            else:
                report[category] = raw["records"]
                if category == "profile":
                    for row in raw["records"]:
                        key = dict(cohort=label, seed=row["seed"])
                        widths.extend(key | dict(preparation_wall=row["preparation_wall"]) | x for x in row["optimizer"])
                        convergence.extend(key | x for x in row["convergence"])
                if category == "diagnostic":
                    channels.extend(dict(cohort=label, **x) for x in raw["records"][0]["calibration"])
                if category in {"eer", "exact"}:
                    for row in report[category]:
                        for method in row["methods"]:
                            for protected in ("final_stats", "statistics", "checkpoints"):
                                method.pop(protected, None)
        bake = json.loads((RUN/"bait_reference.json").read_bytes())
        with np.load(RUN/"bait_reference_inputs.npz", allow_pickle=False) as fixtures:
            for case in bake["cases"]:
                i, k = case["case"], case["size"]
                atoms, h, initial = (fixtures[f"{tag}_{i}"] for tag in ("input", "target", "initial"))
                precision = np.eye(len(initial))+60/(60+k)*initial
                scale = np.sqrt(k/(60+k))
                chosen = greedy(precision, h[None], atoms*scale, k, backward=True)
                case.update(cpu=chosen.tolist(), same_set=set(chosen)==set(case["official"]))
    save_csv("curves.csv", combined)
    save_csv("optimizer.csv", widths)
    save_csv("scoring_convergence.csv", convergence)
    save_csv("calibration.csv", channels)
    fig, panels = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    labels = {
        "camelyon17-cache": "CAMELYON17 archival, simulated", "camelyon17-clean": "CAMELYON17 archival, clean",
        "camelyon17-expanded": "CAMELYON17 expanded, simulated", "cifar10n-expanded": "CIFAR-10N expanded",
        "midog25-cache": "MIDOG25", "officehome-cache": "OfficeHome",
        "riva_joint": "Joint RIVA", "bait_paper": "BAIT", "mean_fisher": "Mean Fisher",
        "batch_epig": "Batch EPIG", "bemps": "BEMPS",
    }
    for ax, (label, report) in zip(panels.flat, [(k, v) for k, v in destination.items() if "replay" in v]):
        rows = report["replay"]["arms"]
        fixed = [r for r in rows if r["width"] != "full"]
        strongest = max((r for r in fixed if r["method"] != "riva_joint"), key=lambda r: r["area"])
        width = strongest["width"]
        for name, line in dict.fromkeys((("riva_joint", "-"), ("bait_paper", "--"), (strongest["method"], ":"))):
            r = [v for v in combined if f"{v['dataset']}-{v['lane']}"==label and v["width"]==width and v["method"]==name]
            ticks = sorted({v["added"] for v in r})
            ax.plot(ticks, [mean(v["worst_balanced_accuracy"] for v in r if v["added"]==t) for t in ticks],
                    line, label=labels.get(name, name))
        low, high = ax.get_ylim()
        if high-low < .025:
            center = (high+low)/2
            ax.set_ylim(center-.0125, center+.0125)
        ax.set(title=labels[label], xlabel="Additional paid votes", ylabel="Worst-domain balanced accuracy")
        ax.legend(fontsize=7)
    fig.savefig(OUT/"learning_curves.pdf")
    fig.savefig(OUT/"learning_curves.png", dpi=160)
    effect, sigma = .01, (.10, .20, .30)
    report = dict(pilot=destination, bait_reference=bake, practical_difference=effect, power_sensitivity=[
        dict(assumed_independent_unit_sd=s, units_for_80pct_at_effect_0_01=int(np.ceil(((norm.ppf(1-.05/4)+norm.ppf(.8))*s/effect)**2)),
        units_for_simultaneous_half_width_0_01=int(np.ceil((norm.ppf(1-.05/8)*s/effect)**2))) for s in sigma])
    (OUT/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
