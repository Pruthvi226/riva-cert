"""Verify source checkpoints and summarize frozen annotation diagnostics."""

import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

ROOT = Path("docs/evidence/pair_complementarity")
RUNS = Path("runs")
DATASETS = ("camelyon17", "midog25", "cifar10n", "officehome")
PUBLISHED_SINGLE = ("entropy", "bait", "weighted_epig", "epig", "badge", "bemps",
                    "activelab", "cbal", "medial_entropy", "mezl")
PUBLISHED_BATCH = ("batchbald", "batch_epig", "batch_mezl", "batch_bait", "batch_badge", "activelab")
BATCH_CONTROLS = (*PUBLISHED_BATCH, "joint_information_riva", "entropy", "random", "top_two_singleton")
METRICS = ("balanced_accuracy", "minority_recall", "specificity", "macro_f1", "brier_change")


def corr(a, b):
    return float(spearmanr(a, b).statistic) if np.ptp(a) and np.ptp(b) else None


def valid_mean(values):
    valid = [v for v in values if v is not None]
    return mean(valid) if valid else None


def write_csv(filename, rows):
    with (ROOT/filename).open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def singles(cfg):
    sources = json.loads(Path("docs/evidence/refit_approximation/verdict.json").read_bytes())["source_sha256"]
    by_opening, summaries = [], {}
    for path, digest in sources.items():
        era, dataset = path.split("/")
        local = RUNS/f"{path}.json"
        archived = ROOT/"singleton_sources"/f"{era}-{dataset}.json.gz"
        data = local.read_bytes() if local.exists() else gzip.decompress(archived.read_bytes())
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Archived single-refit source changed: {path}")
        records = json.loads(data)["records"]
        openings = []
        for row in records:
            expected, realized = (np.asarray(row[k], float)[:, 0].round(12) for k in ("expected", "realized"))
            selected = {k: row["results"][k]["selected"] for k in (*PUBLISHED_SINGLE, "legacy", "balanced")}
            openings.append((row, expected, realized, selected))
        comparator = max(PUBLISHED_SINGLE, key=lambda k: mean(r[s[k]] for _, _, r, s in openings))
        rows = []
        for row, e, r, s in openings:
            best = int(e.argmax())
            gap = float(e[best]-e[s[comparator]])
            rows.append(dict(cohort=dataset, era=era, seed=row["seed"], lane=row["lane"],
                             comparison_method=comparator, best_realized=float(r.max()), best_expected=float(e[best]),
                             comparator_realized=float(r[s[comparator]]), comparator_expected=float(e[s[comparator]]),
                             riva_legacy_realized=float(r[s["legacy"]]), riva_legacy_expected=float(e[s["legacy"]]),
                             riva_balanced_realized=float(r[s["balanced"]]), riva_balanced_expected=float(e[s["balanced"]]),
                             random_realized=float(r.mean()), random_expected=float(e.mean()),
                             realized_of_expected_best=float(r[best]), expected_gap=gap,
                             meaningful=bool(e[best] >= cfg["meaningful_single_gain"] and gap >= cfg["meaningful_single_gain"]),
                             realized_tie_at_expected_best=bool(r[best] == r.max()), expected_realized_rho=corr(e, r)))
        by_opening.extend(rows)
        summaries[path] = dict(openings=len(rows), comparator=comparator,
                               **{f: valid_mean([r[f] for r in rows]) for f in list(rows[0])[5:]})
    if len(by_opening) != 48:
        raise ValueError("Expected all 48 archived single-vote menus")
    return by_opening, summaries


def batches(cfg, digest):
    results, rows, hashes = {}, [], {}
    for dataset in DATASETS:
        path = RUNS/"pair_complementarity"/f"{dataset}.json"
        archived = ROOT/f"{dataset}.json"
        if not path.exists() and not archived.exists():
            results[dataset] = {"openings": 0, "gate": False}
            continue
        data = (path if path.exists() else archived).read_bytes().replace(b"\r\n", b"\n")
        source = json.loads(data)
        checkpoints = source["rows"]
        seeds = [r["seed"] for r in checkpoints]
        if digest != source["config"] or seeds != cfg["seeds"][:len(seeds)]:
            raise ValueError(f"Nonmatching pair protocol for {dataset}")
        if any(r["pair_count"] != 120 for r in checkpoints):
            raise ValueError(f"Incomplete pair catalog for {dataset}")
        hashes[dataset] = sha256(data).hexdigest()
        (ROOT/f"{dataset}.json").write_bytes(data)
        methods = list(checkpoints[0]["action"])
        metrics = {m: {k: np.mean([r["action"][m][k] for r in checkpoints], axis=0).tolist()
                       for k in ("expected", "realized")} for m in methods}
        strongest = max(PUBLISHED_BATCH, key=lambda m: metrics[m]["realized"][0])
        strongest_control = max(BATCH_CONTROLS, key=lambda m: metrics[m]["realized"][0])
        candidate = "newton_joint_worst"
        cost_exact = sum(r["refit_wall"]+r["explicit_score_wall"] for r in checkpoints)
        cost_newton = sum(r["newton_wall"] for r in checkpoints)
        cost_shared = sum(r["opening_wall"]+r["posterior_wall"] for r in checkpoints)
        selected = [r["action"][candidate] for r in checkpoints]
        paired = [r["action"][candidate]["realized"][0]-r["action"][strongest]["realized"][0] for r in checkpoints]
        oracle_gap = mean(r["best_expected"]-r["action"]["top_two_singleton"]["expected"][0] for r in checkpoints)
        results[dataset] = values = dict(
            openings=len(seeds), pairs=len(seeds)*120, cpu=source["cpu"], strongest_published=strongest,
            strongest_control=strongest_control,
            best_expected=mean(r["best_expected"] for r in checkpoints),
            best_realized=mean(r["best_realized"] for r in checkpoints),
            best_interaction=mean(r["best_interaction"] for r in checkpoints),
            large_interactions=sum(r["count_positive_interaction"] for r in checkpoints),
            oracle_gap=oracle_gap, selected_interaction=np.mean([r["interaction"] for r in selected], axis=0).tolist(),
            selected_expected_gap=metrics[candidate]["expected"][0]-metrics["top_two_singleton"]["expected"][0],
            exact_rank=valid_mean([r["exact_approx_rank"] for r in checkpoints]),
            expected_outcome_rank=valid_mean([r["expected_rank"] for r in selected]),
            information_outcome_rank=valid_mean([r["action"]["joint_information_riva"]["expected_rank"] for r in checkpoints]),
            realized_outcome_rank=valid_mean([r["realized_rank"] for r in selected]),
            realized_regret_gain=mean(paired), paired_effects=paired,
            realized_regret_gain_vs_all=metrics[candidate]["realized"][0]-metrics[strongest_control]["realized"][0],
            newton_expected_regret=mean(r["expected_regret"] for r in selected),
            newton_realized_regret=mean(r["realized_regret"] for r in selected),
            surrogate_regret=mean(r["surrogate_regret"] for r in checkpoints),
            runtime_ratio=cost_newton/cost_exact, complete_runtime_ratio=(cost_shared+cost_newton)/(cost_shared+cost_exact),
            exact_wall=cost_exact, newton_wall=cost_newton, shared_wall=cost_shared,
            all_baselines_wall=sum(r["baseline_wall"] for r in checkpoints),
            sequential_eval_wall=sum(r["sequential_score_wall"]+r["sequential_two_diagnostic_refits_wall"] for r in checkpoints),
            approximation={k: mean(r["approximation"][k] for r in checkpoints) for k in checkpoints[0]["approximation"]},
            max_mass_difference=max(r["max_response_mass_difference"] for r in checkpoints),
            max_independence_difference=max(r["max_independence_difference"] for r in checkpoints), methods=metrics)
        values["criteria"] = {
            "complete": seeds == cfg["seeds"],
            "cpu_budget": source["cpu"] <= cfg["max_cpu_seconds_per_cohort"],
            "interaction": values["selected_interaction"][0] >= cfg["minimum_interaction"],
            "predictable_gap": values["selected_expected_gap"] >= cfg["minimum_predictable_gap"],
            "ranking": values["expected_outcome_rank"] is not None and
                       values["expected_outcome_rank"] >= cfg["minimum_refit_rank_correlation"],
            "regret": values["realized_regret_gain_vs_all"] >= cfg["minimum_realized_regret_gain"],
            "runtime": values["runtime_ratio"] <= cfg["maximum_newton_to_exact_wall_ratio"],
        }
        values["gate"] = all(values["criteria"].values())
        for row in checkpoints:
            for method, action in row["action"].items():
                rows.append(dict(cohort=dataset, seed=row["seed"], method=method,
                                 expected_regret=action["expected_regret"], realized_regret=action["realized_regret"],
                                 **{f"{kind}_{k}": v for kind in ("expected", "realized")
                                    for k, v in zip(METRICS, action[kind])},
                                 paired_ba_vs_published=action["realized"][0]-row["action"][strongest]["realized"][0]))
    write_csv("paired_results.csv", rows)
    return results, hashes


def plot(rows, batch):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for i, dataset in enumerate(DATASETS):
        openings = [v for v in rows if v["cohort"] == dataset]
        axes[0].scatter(np.full(len(openings), i)-.1, [v["best_realized"] for v in openings], s=19, color="#6b7280",
                        alpha=.65, label="Hindsight best" if i == 0 else None)
        axes[0].scatter(np.full(len(openings), i)+.1, [v["expected_gap"] for v in openings], s=19, color="#007b78",
                        alpha=.65, label="Expected gap vs. comparator" if i == 0 else None)
        values = batch[dataset]
        if values["openings"]:
            axes[1].scatter(np.full(values["openings"], i), values["paired_effects"], color="#1c4e80", s=35, zorder=3)
    for ax in axes:
        ax.axhline(0, color="#6b7280", linewidth=.7)
        ax.axhline(.005, color="#007b78", linewidth=.8, linestyle="--")
        ax.set_xticks(range(4), ["CAM17", "MIDOG25", "CIFAR-10N", "OfficeHome"], rotation=18)
        ax.set_ylabel("Worst-domain balanced accuracy difference")
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_title("One additional annotation")
    axes[1].set_title("Two annotations\nNewton minus strongest published batch adaptation")
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(ROOT/"headroom_and_pair_effects.pdf")
    fig.savefig(ROOT/"headroom_and_pair_effects.png", dpi=160)
    plt.close(fig)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    config = Path("configs/pair_complementarity.json").read_bytes().replace(b"\r\n", b"\n")
    cfg = json.loads(config)
    digest = sha256(config).hexdigest()
    rows, singles_by_cohort = singles(cfg)
    write_csv("singleton_openings.csv", rows)
    batch, hashes = batches(cfg, digest)
    qualifying = [k for k, v in batch.items() if v["gate"]]
    report = dict(config_sha256=digest, pair_sources=hashes, singleton_openings=len(rows),
                  singleton_refits=len(rows)*16*2, meaningful_single_menus=sum(r["meaningful"] for r in rows),
                  singleton=singles_by_cohort, pairs=batch, qualifying_cohorts=qualifying,
                  gate_passed=cfg["required_cohort"] in qualifying and len(qualifying) >= cfg["minimum_qualifying_cohorts"])
    (ROOT/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    plot(rows, batch)


if __name__ == "__main__":
    main()
