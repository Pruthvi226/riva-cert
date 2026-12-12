"""Validate and export the two fixed-state diagnostic releases."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

from benchmark_refit_approximation import CONFIG, DATASETS


MARGIN_CONFIG = Path("configs/refit_margin_diagnostic.json")
DEST = Path("docs/evidence/refit_approximation")
CONTROLS = ("weighted_epig", "mezl", "entropy", "bait", "legacy", "balanced", "random",
            "epig", "badge", "bemps", "activelab", "cbal", "medial_entropy", "decision", "fixed_reference")


def write(name, rows):
    with (DEST/name).open("w", encoding="utf-8", newline="") as stream:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def examine(records, primary, cfg):
    gaps, regrets = {}, {}
    for control in CONTROLS:
        paired = [(r["results"][primary], r["results"][control]) for r in records]
        rho = [a["spearman"]-b["spearman"] for a, b in paired
               if a["spearman"] is not None and b["spearman"] is not None]
        if len(rho) >= 2:
            gaps[control] = mean(rho)
        regrets[control] = mean(b["regret"]-a["regret"] for a, b in paired)
    gain, regret = min(gaps.values()) if gaps else None, min(regrets.values())
    return dict(spearman_gain=gain, regret_gain=regret, worst_regret_comparison=min(regrets, key=regrets.get),
                passed=bool(gain is not None and gain >= cfg["minimum_paired_spearman_gain"]
                            and regret >= cfg["minimum_realized_regret_gain"]))


def main():
    raw, raw_margin = CONFIG.read_bytes(), MARGIN_CONFIG.read_bytes()
    cfg, margin = json.loads(raw), json.loads(raw_margin)
    config_hash, margin_hash = hashlib.sha256(raw).hexdigest(), hashlib.sha256(raw_margin).hexdigest()
    metrics, geometry, cost, hashes, summaries = [], [], [], {}, {}
    total_cpu = 0.
    for cycle, seeds, primary in (
        ("refit_approximation", cfg["reused_seeds"]+cfg["new_seeds"], "newton_worst"),
        ("refit_margin", margin["new_seeds"], margin["primary"]),
    ):
        cohort_gate = {}
        for dataset in DATASETS:
            path = Path("runs")/cycle/f"{dataset}.json"
            payload = path.read_bytes()
            source = json.loads(payload)
            rows = source["records"]
            if (source["config_sha256"] != config_hash or [r["seed"] for r in rows] != seeds
                    or cycle == "refit_margin" and source["margin_sha256"] != margin_hash):
                raise ValueError(f"Incomplete or inconsistent run for {dataset}")
            hashes[f"{cycle}/{dataset}"] = hashlib.sha256(payload).hexdigest()
            total_cpu += source["cpu_seconds"]
            for row in rows:
                record = dict(cycle=cycle, dataset=dataset, seed=row["seed"], lane=row["lane"],
                              opening_cost=row["opening_cost"], cutoff=row["cutoff"], menu_sha256=row["menu_sha256"])
                metrics.extend(record | dict(method=method, **result) for method, result in row["results"].items())
                shape = dict(width=source["width"], **row["geometry"])
                geometry.extend(record | shape | dict(method=m, **a) for m, a in row["approximation"].items())
                cost.append(record | dict(cpu=source["cpu"], cohort_cpu_seconds=source["cpu_seconds"],
                                          peak_rss_kib=source["peak_rss_kib"], setup_wall=source["setup_wall"],
                                          observation_brier=row["observation_brier"], observed_rate=row["observed_rate"],
                                          estimated_rate=row["estimated_rate"], **row["clocks"]))
            cohort_gate[dataset] = examine([r for r in rows if r["lane"] == "new"], primary, cfg)
        passed = [d for d, v in cohort_gate.items() if v["passed"]]
        summaries[cycle] = dict(primary=primary, cohorts=cohort_gate, gate_passed=bool(
            cfg["required_cohort"] in passed and len(passed) >= cfg["qualifying_cohorts"]))
    DEST.mkdir(parents=True, exist_ok=True)
    write("paired_actions.csv", metrics)
    write("approximation.csv", geometry)
    write("resources.csv", cost)
    report = dict(config_sha256=config_hash, margin_config_sha256=margin_hash, source_sha256=hashes,
                  states=len(cost), candidate_checks=len(cost)*cfg["width"], total_cpu_seconds=total_cpu,
                  cycles=summaries)
    (DEST/"verdict.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    figures(metrics, geometry)


def figures(metrics, geometry):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
    x = list(range(len(DATASETS)))
    for name, color in (("influence", "#006d77"), ("newton", "#bc6c25")):
        actual = [mean(r["probability_mae"] for r in geometry if r["cycle"] == "refit_approximation"
                       and r["method"] == name and r["lane"] == "new" and r["dataset"] == d) for d in DATASETS]
        axes[0].plot(x, actual, "o-", label=name.title(), color=color)
    for name, color in (("newton_worst", "#006d77"), ("newton_probit_worst", "#bc6c25"), ("weighted_epig", "#6a4c93")):
        rows = [r for r in metrics if r["cycle"] == "refit_margin" and r["method"] == name]
        actual = [mean(r["regret"] for r in rows if r["dataset"] == d) for d in DATASETS]
        axes[1].plot(x, actual, "o-", label=name.replace("_", " "), color=color)
    for ax, title, ylabel in zip(axes, ("Refit prediction", "Decision selection"),
                                 ("Group-weighted probability MAE", "Realized top-action regret"), strict=True):
        ax.set(title=title, ylabel=ylabel, xticks=x, xticklabels=("CAMELYON17", "MIDOG", "CIFAR-10N", "OfficeHome"))
        ax.tick_params(axis="x", rotation=20)
        ax.legend(frameon=False, fontsize=8)
        ax.grid(axis="y", alpha=.25)
    fig.savefig(DEST/"refit_and_decision.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
