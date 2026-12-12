"""Release grouped headroom and matched acquisition results without item-level labels."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from benchmark_predictive_headroom import CONFIG
from run_final_consolidation import domain_metrics


RUN = Path("runs/predictive_headroom")
DEST = Path("docs/evidence/predictive_headroom")
METRICS = ("worst_brier", "worst_balanced_accuracy", "macro_f1", "minority_recall")
NAMES = {"camelyon17": "CAMELYON17", "midog25": "MIDOG 2025", "cifar10n": "CIFAR-10N",
         "officehome": "OfficeHome"}


def write_csv(name, rows):
    with (DEST/name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def resample_endpoints(records, seed):
    reference = records[0]["final_stats"]
    if min(map(len, reference.values())) < 5:
        return {}
    rng = np.random.default_rng(seed)
    draws = {d: rng.integers(len(x), size=(12000, len(x))) for d, x in reference.items()}
    samples = {}
    for record in records:
        values = record["final_stats"]
        if list(values) != list(reference) or any(len(values[d]) != len(x) for d, x in reference.items()):
            raise ValueError("Paired methods use different evaluation groups")
        means = [np.concatenate([np.array(values[d])[block].mean(axis=1) for block in np.array_split(idx, 24)])
                 for d, idx in draws.items()]
        domains = domain_metrics(np.stack(means))
        samples[record["arm"], record["method"]] = np.column_stack(
            (domains[:, :, 0].max(axis=0), domains[:, :, 1].min(axis=0),
             domains[:, :, 2].mean(axis=0), domains[:, :, 3].mean(axis=0)))
    return samples


def paired_interval(terms, tail, samples):
    if not samples:
        return {}
    delta = np.sum([sign*samples[r["arm"], r["method"]] for sign, r in terms], axis=0)
    return {k: np.quantile(values[np.isfinite(values)], [tail, 1-tail]).tolist()
            for k, values in zip(METRICS, delta.T, strict=True) if np.isfinite(values).mean() >= .99}


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    hashes, oracles, backend, ranks, curves, budgets, paired, configs = {}, [], [], [], [], [], [], []
    config = json.loads(CONFIG.read_bytes())

    def read(path):
        raw = path.read_bytes()
        hashes[path.name] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    details = {}
    for path in sorted(RUN.glob("oracle-*.json")):
        source = read(path)
        details[path.name] = source
        for row in source["models"]:
            outcome = row["outcome"]
            oracles.append(dict(dataset=source["dataset"],
                                **{k: v for k, v in row.items() if k not in ("outcome", "default")},
                                **{k: v for k, v in outcome.items() if k != "domains"},
                                default_worst_ba=row["default"]["worst_balanced_accuracy"],
                                default_minority_recall=row["default"]["minority_recall"]))
    for dataset in ("camelyon17", "midog25", "cifar10n"):
        release = read(RUN/f"active-{dataset}.json")
        records = release["records"]
        index = {(r["seed"], r["arm"], r["method"]): r for r in records}
        arms = {r["arm"] for r in records}
        methods = {r["method"] for r in records}
        seeds = {r["seed"] for r in records}
        bootstrap = {}
        for seed in seeds:
            shared = [r for r in records if r["seed"] == seed]
            if (len(shared) != len(arms)*len(methods) or len({r["menu_sha256"] for r in shared}) != 1
                    or len({r["opening_cost"] for r in shared}) != 1):
                raise ValueError("Replay resources differ across arms")
            bootstrap[seed] = resample_endpoints(shared, seed)
        configs.extend(dict(dataset=dataset, hardware=release["hardware"], cleanlab=release["cleanlab"], **r)
                       for r in release["configurations"])
        for row in release["backend"]:
            base = dict(dataset=dataset, arm=row["arm"], seed=row["seed"], width=row["width"],
                        domains=row["domains"], setup_ms=row["setup_ms"])
            backend.extend(base | dict(solver=k, **{f: v for f, v in val.items() if f != "index"})
                           for k, val in row["solvers"].items())
            ranks.extend(base | {k: v for k, v in r.items() if k != "tests"} for r in row["screening"])
        for row in records:
            seed, arm, method = (row[k] for k in ("seed", "arm", "method"))
            base = dict(dataset=dataset, seed=seed, arm=arm, method=method,
                        opening_cost=row["opening_cost"], threshold=row["threshold"], menu_sha256=row["menu_sha256"],
                        refit_retries=row["refit_retries"])
            curve = row["curve"]
            curves.extend(base | values for values in curve)
            hit = next((v["cost"] for v in curve if (v["worst_balanced_accuracy"] or 0)
                        >= config["balanced_accuracy_target"] and (v["minority_recall"] or 0)
                        >= config["minority_target"]), None)
            for regime, cap, cpu in (("annotation", 16, np.inf),
                                     ("cpu", 16, config["cpu_cap_seconds"]),
                                     ("joint", 8, config["cpu_cap_seconds"])):
                valid = [v for v in curve if v["cost"] <= cap and v["total_cpu"] <= cpu]
                end = valid[-1]
                budgets.append(base | dict(regime=regime, target_cost=hit if hit is not None and hit <= end["cost"]
                                           else None) | end)
            if method == "riva":
                continue
            riva = index[seed, arm, "riva"]
            comparisons = [("riva_minus_baseline", [(1, riva), (-1, row)])]
            if arm == "selected":
                comparisons.append(("representation_interaction", [(1, riva), (-1, row),
                                    (-1, index[seed, "legacy", "riva"]), (1, index[seed, "legacy", method])]))
            for contrast, terms in comparisons:
                # Dataset family covers both arms, both openings, seven alternatives and all endpoints.
                tests = (len(arms)+1)*len(seeds)*(len(methods)-1)*len(METRICS)
                intervals = paired_interval(terms, .05/(2*tests), bootstrap[seed])
                for label in METRICS:
                    paired.append(base | dict(contrast=contrast, endpoint=label,
                                              estimate=sum(s*r["curve"][-1][label] for s, r in terms),
                                              lower=intervals.get(label, [None, None])[0],
                                              upper=intervals.get(label, [None, None])[1],
                                              family_size=tests, draws=12000 if intervals else 0))
    for name, rows in (("oracle_models.csv", oracles), ("learning_curves.csv", curves),
                       ("budget_results.csv", budgets), ("paired_effects.csv", paired),
                       ("solver_profiles.csv", backend), ("screening_profiles.csv", ranks),
                       ("active_configurations.csv", configs)):
        write_csv(name, rows)
    slides = read(RUN/"slides.json")
    (DEST/"oracle_confusion_and_metrics.json").write_text(
        json.dumps(details, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    # Applying this report's Owkin-derived outputs is subject to the linked Owkin licence.
    (DEST/"slides_owkin_noncommercial.json").write_text(
        json.dumps(dict(licensor="Owkin, Inc.", licenses={
            "phikon": "https://github.com/owkin/HistoSSLscaling/blob/main/LICENSE.txt",
            "phikon_v2": "https://huggingface.co/owkin/phikon-v2/blob/2ae989a9c40cffaa27f0a6cb29cc94d1d6f9a5fd/LICENSE.pdf",
        }, results=slides),
                   indent=2, allow_nan=False)+"\n", encoding="utf-8")
    (DEST/"source_hashes.json").write_text(json.dumps(hashes, indent=2)+"\n", encoding="utf-8")
    plot(curves)
    plot_backend(backend)


def plot(curves):
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), sharex=True, layout="constrained")
    for row, (dataset, targets) in enumerate(zip(("camelyon17", "midog25", "cifar10n"), axes, strict=True)):
        selected = [r for r in curves if r["dataset"] == dataset and r["arm"] == "selected"]
        for axis, key, label in zip(targets, ("worst_balanced_accuracy", "minority_recall", "worst_brier"),
                                    ("Worst-domain BA", "Mean minority recall", "Worst-domain Brier"), strict=True):
            for method in sorted({r["method"] for r in selected}):
                points = [r for r in selected if r["method"] == method]
                steps = sorted({r["cost"] for r in points})
                axis.plot(steps, [mean(r[key] for r in points if r["cost"] == t) for t in steps],
                          label=method.upper(), linewidth=2 if method == "riva" else 1)
            axis.set_title(f"{NAMES[dataset]} · {label}", fontsize=10)
            axis.grid(alpha=.2)
            if row == 2:
                axis.set_xlabel("Additional annotation units")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", frameon=False, ncols=8)
    fig.savefig(DEST/"learning_curves.png", dpi=180)
    plt.close(fig)


def plot_backend(rows):
    fig, ax = plt.subplots(figsize=(7.3, 4.2), layout="constrained")
    datasets = ("camelyon17", "midog25", "cifar10n")
    for offset, dataset in enumerate(datasets):
        for arm, shift in (("legacy", -.18), ("selected", .18)):
            series = {r["seed"]: r for r in rows if r["dataset"] == dataset and r["arm"] == arm
                      and r["solver"] == "frank_wolfe"}
            for branch in (r for r in rows if r["dataset"] == dataset and r["arm"] == arm and r["solver"] == "branch"):
                fw = series[branch["seed"]]
                color = "#1F77B4" if arm == "legacy" else "#B94F24"
                ax.plot([offset+shift-.08, offset+shift+.08], [branch["complete_ms"], fw["complete_ms"]],
                        color=color, alpha=.65)
                ax.scatter(offset+shift-.08, branch["complete_ms"], color=color, marker="o")
                ax.scatter(offset+shift+.08, fw["complete_ms"], color=color, marker="s" if fw["certified"] else "x")
    ax.set(xticks=range(len(datasets)), xticklabels=[NAMES[d] for d in datasets],
           ylabel="Complete wall time (ms)", yscale="log",
           title="48-action batch acquisition with verification and refitting")
    ax.set_xlabel("Blue: legacy projection. Orange: selected representation.")
    ax.plot([], [], "ko", label="Exact branch")
    ax.plot([], [], "ks", label="Frank–Wolfe certified")
    ax.plot([], [], "kx", label="Frank–Wolfe timeout")
    ax.grid(axis="y", alpha=.25)
    ax.legend(frameon=False)
    fig.savefig(DEST/"solver_runtime.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
