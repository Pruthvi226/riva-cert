"""Summarize equal-resource development artifacts without specimen-level release."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np


RUN = Path("runs/equal_resource")
DEST = Path("docs/evidence/equal_resource")
METRICS = ("worst_brier", "worst_balanced_accuracy", "macro_f1", "minority_recall")


def table(name, rows):
    with (DEST/name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap(a, b, rng, tail):
    if (a.keys() != b.keys() or any(len(a[key]) != len(b[key]) for key in a)
            or min(map(len, a.values())) < 5):
        return None
    blocks = []
    for domain, x in a.items():
        y = b[domain]
        draw = rng.integers(len(x), size=(3000, len(x)))
        blocks.append([np.asarray(v)[draw, 0].mean(axis=1) for v in (x, y)])
    sampled = np.max(blocks, axis=0)
    return np.quantile(sampled[0]-sampled[1], [tail, 1-tail]).tolist()


def aggregate():
    payload = Path("configs/equal_resource_validation.json").read_bytes()
    spec = json.loads(payload)
    config_hash = hashlib.sha256(payload).hexdigest()
    opt, ranks, curves, comparison, paired, ledgers = [], [], [], [], [], []
    source_hashes, diagnostics = {}, {}

    def load(name):
        raw = (RUN/f"{name}.json").read_bytes()
        source_hashes[name] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    optimizer_runs = []
    for dataset, filename in [*((d, f"opt-{d}") for d in spec["optimization_datasets"]),
                              ("midog25", "opt-large-midog25")]:
        source = load(filename)
        optimizer_runs.append(source)
        for r in source["runs"]:
            for case in r["optimization"]:
                for method, result in case["methods"].items():
                    opt.append(dict(dataset=dataset, seed=r["seed"], method=method, **{
                        key: case[key] for key in ("actions", "width", "domains", "batches")},
                        cpu=source["cpu"], rss_kib=source["rss_kib"],
                        **{k: v for k, v in result.items() if not isinstance(v, list)}))
            for row in r["rank_audit"]:
                ranks.append(dict(dataset=dataset, seed=r["seed"], **{k: v for k, v in row.items() if k != "tests"},
                                  domains_tested=len(row["tests"])))
    for dataset in spec["prediction_datasets"]:
        source = load(f"pred-{dataset}")
        if source["config_sha256"] != config_hash:
            raise ValueError("Predictive artifacts use different frozen configurations")
        diagnostics[dataset] = source["diagnostics"]
        rows = source["runs"]
        methods = sorted({r["method"] for r in rows})
        for width in spec["widths"]:
            block = [r for r in rows if r["width"] == width]
            index = {(r["fold"], r["method"]): r for r in block}
            for fold in range(len(spec["seeds_by_role"])):
                state = [r for r in block if r["fold"] == fold]
                if len(state) != len(methods) or len({r["menu_sha256"] for r in state}) != 1:
                    raise ValueError("A method used different candidate access")
            for method in methods:
                selected = [r for r in block if r["method"] == method]
                for row in selected:
                    ledgers.append(dict(dataset=dataset, method=method, width=width, fold=row["fold"],
                                        opening_cost=row["opening_cost"], menu_sha256=row["menu_sha256"],
                                        refit_retries=row["refit_retries"]))
                    for metrics in row["curve"]:
                        curves.append(dict(dataset=dataset, method=method, width=width, fold=row["fold"],
                                           seed=row["seed"], opening_cost=row["opening_cost"], **metrics))
                    if method == "riva":
                        continue
                    riva = index[row["fold"], "riva"]
                    tail = .05/(2*(len(methods)-1)*len(spec["widths"])*len(spec["seeds_by_role"]))
                    paired.append(dict(dataset=dataset, method=method, width=width, fold=row["fold"],
                                       brier_delta=riva["curve"][-1]["worst_brier"]-row["curve"][-1]["worst_brier"],
                                       conditional_bonferroni=bootstrap(riva["final_stats"], row["final_stats"],
                                                                       np.random.default_rng([441, row["fold"]]), tail)))
                for regime, cap, cpu_limit in (
                    ("equal_annotation", spec["updates"], np.inf),
                    ("equal_cpu", spec["updates"], spec["cpu_cap"]),
                    ("joint", spec["joint_updates"], spec["cpu_cap"]),
                ):
                    end = [next(x for x in reversed(r["curve"]) if x["cost"] <= cap and
                                x["total_cpu"] <= cpu_limit) for r in selected]
                    auc = [np.trapezoid([x["worst_brier"] for x in row["curve"][:e["cost"]+1]])/e["cost"]
                           for row, e in zip(selected, end) if e["cost"]]
                    measures = {}
                    for k in (*METRICS, "cost", "total_cpu", "total_wall", "acquisition_cpu", "fit_cpu"):
                        values = [r[k] for r in end]
                        measures[k] = mean(values) if None not in values else None
                    comparison.append(dict(dataset=dataset, width=width, method=method, regime=regime,
                                           opening_cost=mean(r["opening_cost"] for r in selected),
                                           opening_cpu=mean(r["opening_cpu"] for r in selected),
                                           brier_area=mean(auc) if len(auc) == len(end) else None, **measures))
    table("optimization.csv", opt)
    table("rank_audit.csv", ranks)
    table("learning_curves.csv", curves)
    table("predictive.csv", comparison)
    table("audit_ledger.csv", ledgers)
    (DEST/"analysis.json").write_text(json.dumps(dict(config_sha256=config_hash, sources=source_hashes,
                                                       diagnostics=diagnostics, paired=paired,
                                                       optimizer_runs=optimizer_runs),
                                                 allow_nan=False, indent=2)+"\n", encoding="utf-8")
    return opt, comparison, curves


def plots(opt, comp, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    display = {"midog25": "MIDOG 2025", "cifar10n": "CIFAR-10N", "camelyon17": "CAMELYON17"}
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    for method in sorted({r["method"] for r in opt}):
        counts = sorted({r["actions"] for r in opt})
        ax.plot(counts, [np.median([r["total_ms"] for r in opt if r["method"] == method and r["actions"] == n])
                         for n in counts], "-o", label=method.replace("_", " "))
    ax.set(xlabel="Candidate actions", ylabel="Median solver wall time (ms)", yscale="log",
           xticks=counts)
    ax.set_title("Four development cohorts through 64 actions, MIDOG only at 80", fontsize=10)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", frameon=False, ncols=3, fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(DEST/"optimization.png", dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for name, (brier_axis, cost_axis) in zip(display, axes.T, strict=True):
        for method in sorted({r["method"] for r in comp}):
            rows = [r for r in comp if r["dataset"] == name and r["method"] == method]
            brier = [r for r in rows if r["regime"] == "equal_annotation"]
            compute = [r for r in rows if r["regime"] == "equal_cpu"]
            brier_axis.plot([r["width"] for r in brier], [r["worst_brier"] for r in brier], "-o", label=method)
            cost_axis.plot([r["width"] for r in compute], [r["cost"] for r in compute], "-o")
        brier_axis.set(title=display[name], ylabel="Worst-domain Brier", xscale="log")
        cost_axis.set(xlabel="Shared candidate width", ylabel="Updates within CPU cap", xscale="log")
        brier_axis.grid(alpha=.2)
        cost_axis.grid(alpha=.2)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="outside lower center", frameon=False, ncols=5)
    fig.savefig(DEST/"candidate_width.png", dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), layout="constrained")
    for name, ax in zip(display, axes, strict=True):
        for method in ("riva", "bait", "epig", "eer", "activelab", "random"):
            rows = [r for r in curves if r["dataset"] == name and r["method"] == method and r["width"] == 64]
            steps = sorted({r["cost"] for r in rows})
            ax.plot(steps, [mean([r["worst_brier"] for r in rows if r["cost"] == i]) for i in steps], label=method)
        ax.set(title=display[name], xlabel="Added votes", ylabel="Worst-domain Brier")
        ax.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", frameon=False, ncols=6)
    fig.savefig(DEST/"learning_curves.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    plots(*aggregate())
