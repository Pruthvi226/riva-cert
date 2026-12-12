"""Generate aggregate evidence, paired grouped intervals and factorial figures."""

import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_balanced_factorial import BASELINES, CELLS, CONFIG
from run_final_consolidation import domain_metrics


RUN = Path("runs/balanced_factorial")
DEST = Path("docs/evidence/balanced_factorial")
TITLES = {"camelyon17": "CAMELYON17", "midog25": "MIDOG 2025", "cifar10n": "CIFAR-10N", "officehome": "OfficeHome"}
METRICS = ("ba_area", "worst_balanced_accuracy", "worst_brier", "macro_f1", "minority_recall", "specificity", "auprc")
FACTORIAL = {"Balance at mean": {"C": 1, "A": -1}, "Balance at minimax": {"D": 1, "B": -1},
             "Minimax at ordinary": {"B": 1, "A": -1}, "Minimax at balanced": {"D": 1, "C": -1},
             "Interaction": {"D": 1, "C": -1, "B": -1, "A": 1}, "Balanced vs legacy": {"D": 1, "E": -1}}


def write_csv(name, rows):
    with (DEST/name).open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)


def area(rows, checkpoints):
    scores = [rows[k]["worst_balanced_accuracy"] for k in checkpoints]
    return None if None in scores else float(np.trapezoid(scores, checkpoints)/(checkpoints[-1]-checkpoints[0]))


def ap_bootstrap(meta, probability, draws):
    items = np.argsort(-np.array(probability)[meta["indices"]], kind="stable")
    y = np.asarray(meta["truth"])[items]
    units = np.asarray(meta["unit_index"])[items]
    group_size = np.asarray(meta["sizes"])[units]
    sorted_p = np.array(probability)[np.asarray(meta["indices"])[items]]
    ends = np.flatnonzero(np.r_[sorted_p[:-1] != sorted_p[1:], True])
    out = []
    for mult in np.array_split(draws, 40):
        weight = mult[:, units]/group_size
        tp = np.cumsum(weight*y, axis=1)[:, ends]
        total = np.cumsum(weight, axis=1)[:, ends]
        precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
        denom = tp[:, -1]
        mass = np.diff(tp, prepend=0, axis=1)
        ap = np.divide((mass*precision).sum(axis=1), denom, out=np.full(len(denom), np.nan), where=denom > 0)
        ap[total[:, -1]-denom <= 1e-14] = np.nan
        out.append(ap)
    return np.concatenate(out)


def boot(row, metadata, draws, checkpoints):
    stats = np.asarray(row["group_stats"], dtype=object)
    domains = np.stack([np.stack([mult@np.asarray(stats[step][j], dtype=float)/mult.shape[1]
                                  for step in checkpoints])
                        for j, mult in enumerate(draws)])
    metrics = domain_metrics(domains)
    worst_ba = metrics[..., 1].min(axis=0)
    ba_area = np.trapezoid(worst_ba, checkpoints, axis=0)/(checkpoints[-1]-checkpoints[0])
    final = metrics[:, -1]
    _, prevalence, _, tn = np.moveaxis(domains[:, -1], -1, 0)
    specificity = np.divide(tn, 1-prevalence, out=np.full_like(tn, np.nan), where=prevalence < 1-1e-14)
    ap = np.stack([ap_bootstrap(meta, row["checkpoint_probability"][-1], mult)
                   for meta, mult in zip(metadata, draws, strict=True)]).mean(axis=0)
    return np.column_stack([ba_area, worst_ba[-1], final[..., 0].max(axis=0), final[..., 2].mean(axis=0),
                            final[..., 3].mean(axis=0), specificity.mean(axis=0), ap])


def interval(samples, tail):
    values = samples[np.isfinite(samples)]
    if len(values) < .99*len(samples):
        return None, None, len(values)
    lower, upper = np.quantile(values, [tail, 1-tail])
    return float(lower), float(upper), len(values)


def validate(source, config, digest):
    if source["config_sha256"] != digest:
        raise ValueError("Mismatched frozen design")
    methods = {*CELLS, *BASELINES, *config["prevalence_sensitivity"]}
    records = source["results"]
    for seed in config["seeds"]:
        block = [r for r in records if r["seed"] == seed]
        if len(block) != len(methods) or {r["method"] for r in block} != methods:
            raise ValueError("A prespecified trajectory is missing")
        for field in ("menu_sha256", "threshold", "paid_opening"):
            if len({r[field] for r in block}) != 1:
                raise ValueError(f"Mismatched {field} in paired trajectories")
        if any([v["cost"] for v in r["curve"]] != list(range(config["updates"]+1)) for r in block):
            raise ValueError("A trajectory violates the matched cost grid")
    return records


def summarize():
    config_bytes = CONFIG.read_bytes()
    digest = hashlib.sha256(config_bytes).hexdigest()
    cfg = json.loads(config_bytes)
    checkpoints = cfg["checkpoints"]
    all_curves, run_summary, paired, sensitivity, target_costs, manifest = [], [], [], [], [], {}
    external = [f"D vs {m}" for m in ("A", *BASELINES)]
    contrasts = FACTORIAL | {name: {"D": 1, name[5:]: -1} for name in external}
    tail = .05/(2*len(contrasts)*len(METRICS))
    for dataset in ("cifar10n", "midog25", "officehome", "camelyon17"):
        payload = (RUN/f"{dataset}.json").read_bytes()
        source = json.loads(payload)
        records = validate(source, cfg, digest)
        metadata = source["outcome"]
        counts = [len(m["sizes"]) for m in metadata]
        manifest[dataset] = dict(sha256=hashlib.sha256(payload).hexdigest(),
                                 domains={m["domain"]: len(m["sizes"]) for m in metadata},
                                 width=source["width"], hardware=source["hardware"],
                                 representation_setup_wall=source["representation_setup_wall"], provenance=source["scope"])
        draws = []
        if min(counts) >= 5:
            rng = np.random.default_rng(23187)
            draws = [rng.multinomial(n, np.full(n, 1/n), size=cfg["bootstrap_draws"]).astype(float) for n in counts]
        sampled = {m: [] for m in {*CELLS, *BASELINES}}
        values = {}
        for row in records:
            method, seed = row["method"], row["seed"]
            bag = dict(dataset=dataset, seed=seed, method=method, opening_cost=row["paid_opening"],
                       menu_sha256=row["menu_sha256"], threshold=row["threshold"])
            curve = row["curve"]
            all_curves.extend(bag | x | dict(total_annotation_cost=row["paid_opening"]+x["cost"]) for x in curve)
            target = next((v["cost"] for v in curve if (v["worst_balanced_accuracy"] or 0)
                           >= cfg["balanced_accuracy_target"] and (v["minority_recall"] or 0)
                           >= cfg["minority_recall_target"]), None)
            for regime, limit, cap in (("annotation", cfg["updates"], np.inf),
                                        ("cpu", cfg["updates"], cfg["cpu_cap_seconds"]),
                                        ("joint", cfg["joint_cap"], cfg["cpu_cap_seconds"])):
                end = [v for v in curve if v["cost"] <= limit and v["total_cpu"] <= cap][-1]
                reached = target if target is not None and target <= end["cost"] else None
                # The complete observed grid is used for the primary. Under caps the last
                # observed endpoint is reported without extrapolating its learning curve.
                ba_area = area(curve, checkpoints) if regime == "annotation" else None
                full_wall = source["representation_setup_wall"]+row["opening_wall"]+end["total_wall"]
                run_summary.append(bag | end | dict(regime=regime, ba_area=ba_area, target_extra_cost=reached,
                                                    target_total_cost=None if reached is None else reached+row["paid_opening"],
                                                    opening_wall=row["opening_wall"], complete_wall=full_wall,
                                                    retries=row["retries"]))
                if regime == "annotation":
                    values[seed, method] = np.array([ba_area, *(end[k] for k in METRICS[1:])], dtype=float)
            if draws and method in sampled:
                sampled[method].append(boot(row, metadata, draws, checkpoints))
            if method in {"D", *cfg["prevalence_sensitivity"]}:
                primary = next(r for r in records if r["seed"] == seed and r["method"] == "D")
                for t, (current, default) in enumerate(zip(row["prevalences"], primary["prevalences"], strict=True)):
                    for d, m in enumerate(metadata):
                        sensitivity.append(dict(dataset=dataset, seed=seed, method=method, step=t+1,
                                                domain=m["domain"], estimated_prevalence=current[d],
                                                primary_estimate=default[d],
                                                same_action_as_primary=row["choices"][t] == primary["choices"][t]))
        boot_means = {m: np.mean(draw, axis=0) for m, draw in sampled.items()} if draws else {}
        for label, terms in contrasts.items():
            per_seed = np.array([sum(sign*values[seed, method] for method, sign in terms.items())
                                 for seed in cfg["seeds"]])
            comparison = (sum(sign*boot_means[method] for method, sign in terms.items()) if draws else None)
            for col, key in enumerate(METRICS):
                lower, upper, valid = interval(comparison[:, col], tail) if draws else (None, None, 0)
                points = per_seed[:, col]
                paired.append(dict(dataset=dataset, contrast=label, metric=key,
                                   effect=float(points.mean()) if np.isfinite(points).all() else None,
                                   seed_sd=float(points.std(ddof=1)) if np.isfinite(points).all() else None,
                                   conditional_lower=lower, conditional_upper=upper, valid_draws=valid,
                                   family=len(contrasts)*len(METRICS),
                                   **{f"seed_{seed}": (value if np.isfinite(value) else None)
                                      for seed, value in zip(cfg["seeds"], points, strict=True)}))
        print("Aggregated", dataset, flush=True)
    lookup = {(r["dataset"], r["seed"], r["regime"], r["method"]): r for r in run_summary}
    for (dataset, seed, regime, method), row in lookup.items():
        if method not in {"A", "B", "C", "E", *BASELINES}:
            continue
        d = lookup[dataset, seed, regime, "D"]
        a, b = d["target_total_cost"], row["target_total_cost"]
        target_costs.append(dict(dataset=dataset, seed=seed, regime=regime, comparator=method,
                                 balanced_cost=a, comparator_cost=b, cost_difference=a-b if a is not None and b is not None else None,
                                 balanced_observed_extra=d["cost"], comparator_observed_extra=row["cost"]))
    for name, rows in (("curves.csv", all_curves), ("budget_results.csv", run_summary),
                       ("paired_effects.csv", paired), ("prevalence.csv", sensitivity), ("paired_target_costs.csv", target_costs)):
        write_csv(name, rows)
    (DEST/"manifest.json").write_text(json.dumps(dict(config_sha256=digest, datasets=manifest), indent=2)+"\n",
                                    encoding="utf-8")
    return all_curves, run_summary, paired


def figures(curves, summary, effects):
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout="constrained", sharex=True)
    for (dataset, title), ax in zip(TITLES.items(), axes.flat, strict=True):
        for method in (*CELLS, "random", "entropy", "cbal", "epig", "medial_entropy"):
            rows = [r for r in curves if r["dataset"] == dataset and r["method"] == method]
            n = max(r["cost"] for r in rows)+1
            ax.plot(range(n), [np.mean([r["worst_balanced_accuracy"] for r in rows if r["cost"] == t])
                               for t in range(n)], label=method, linewidth=2.4 if method == "D" else 1.1)
        ax.set(title=title, ylabel="Worst-domain balanced accuracy", xlabel="Additional label units")
        ax.grid(alpha=.25)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), ncols=10, loc="outside lower center", frameon=False,
               fontsize=9)
    fig.savefig(DEST/"learning_curves.pdf")
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.0), layout="constrained", sharey=True)
    for (dataset, title), ax in zip(TITLES.items(), axes, strict=True):
        es = [r for r in effects if r["dataset"] == dataset and r["metric"] == "ba_area" and r["contrast"] in FACTORIAL]
        for j, r in enumerate(es):
            ax.scatter(r["effect"], j, color="#245889")
            if r["conditional_lower"] is not None:
                ax.hlines(j, r["conditional_lower"], r["conditional_upper"], color="#245889")
        ax.set(title=title, xlabel="Difference in BA area", yticks=range(len(es)),
               yticklabels=[r["contrast"] for r in es])
        ax.axvline(0, color="black", linewidth=.8)
        ax.axvline(.01, color="#a54a25", linestyle="--", linewidth=.8)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.grid(axis="x", alpha=.2)
    fig.savefig(DEST/"factorial_effects.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    for j, (dataset, title) in enumerate(TITLES.items()):
        for k, method in enumerate(("D", "E", "entropy", "cbal")):
            rows = [r for r in summary if r["dataset"] == dataset and r["method"] == method
                    and r["regime"] == "annotation"]
            ax.scatter([j+(k-1.5)*.16]*len(rows), [r["total_wall"] for r in rows], label=method if j == 0 else None,
                       marker=("o", "s", "^", "D")[k], color=("#175789", "#bd5b18", "#228150", "#a73249")[k])
    ax.set(yscale="log", xticks=range(len(TITLES)), xticklabels=list(TITLES.values()),
           ylabel="Post-opening end-to-end wall time (s)")
    ax.grid(axis="y", alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(DEST/"runtime.pdf")
    plt.close(fig)


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        figures(*summarize())
