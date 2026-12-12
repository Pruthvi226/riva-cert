"""Publish decision-identification results without per-item or per-patient records."""

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


RUNS = Path("runs/decision_identification")
DEST = Path("docs/evidence/decision_identification")
DATASETS = ("camelyon17", "midog25", "cifar10n", "officehome")
METHODS = ("bound_references", "bound", "bound_extra_votes", "plugin", "plugin_extra_votes", "paid_one",
           "paid_two", "random", "bait", "epig", "bayes_brier", "expected_loss", "adaptive_info", "activelab_vote_only")


def write_table(name, rows):
    with (DEST / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    inputs = {}

    def source(name):
        raw = (RUNS / f"{name}.json").read_bytes()
        inputs[name] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    trials = source("synthetic")
    by_condition = defaultdict(list)
    for row in trials:
        by_condition[row["condition"]].append(row)
    synth = []
    for name, group in by_condition.items():
        usable = [row for row in group if not row["infeasible"]]
        synth.append(dict(condition=name, trials=len(group), feasible=len(usable),
                          identified=sum(r["identified"] for r in usable),
                          covered=sum(r["covered"] for r in usable),
                          wrong=sum(r["wrong"] for r in usable),
                          mean_width=mean(r["hi"]-r["lo"] for r in usable),
                          mean_regret=mean(r["regret"] for r in usable),
                          mean_upper=mean(r["upper"] for r in usable),
                          references=usable[0]["references"], repeats=usable[0]["repeats"],
                          annotation_cost=usable[0]["annotation_cost"], seconds=group[-1]["cumulative_ms"]/1000))
    write_table("controlled.csv", synth)
    (DEST / "controlled_trials.json").write_text(json.dumps(trials, allow_nan=False, separators=(",", ":"))+"\n",
                                                 encoding="utf-8")
    public, summary = [], []
    for dataset in DATASETS:
        runs = source(dataset)
        extra = f"{dataset}-activelab"
        if (RUNS / f"{extra}.json").is_file():
            runs += source(extra)
        records = [row for run in runs for row in run["records"]]
        matched = {(row["seed"], row["fold"], row["method"]): row for row in records}
        choices_changed = 0
        for blinded in (row for row in records if row["method"] == "bound"):
            with_refs = matched[blinded["seed"], blinded["fold"], "bound_references"]
            choices_changed += sum(a["menu_position"] != b["menu_position"]
                                   for a, b in zip(blinded["steps"], with_refs["steps"], strict=True))
        for method in METHODS:
            rows = [r for r in records if r["method"] == method]
            if not rows:
                continue
            if len({(r["fold"], r["seed"]) for r in rows}) != len(rows):
                raise ValueError(f"Duplicate development runs for {dataset}/{method}")
            steps = [step for r in rows for step in r["steps"]]
            certified = [s for s in steps if s["upper"] is not None]
            summary.append(dict(dataset=dataset, method=method, runs=len(rows),
                                additional_cost=rows[0]["additional_cost"], references=rows[0]["scoring_references"],
                                worst_brier=mean(r["final"]["worst_brier"] for r in rows),
                                mean_brier=mean(r["final"]["mean_brier"] for r in rows),
                                mean_scoring_regret=mean(s["regret"] for s in steps),
                                mean_upper=mean(s["upper"] for s in certified) if certified else None,
                                decisions_certified=sum(s["identified"] for s in certified) if certified else None,
                                bound_violations=sum(s["regret"] > s["upper"]+1e-12 for s in certified) if certified else None,
                                choices_changed_from_audit_blind=choices_changed if method == "bound_references" else None,
                                mean_ms_per_two_steps=mean(r["milliseconds"] for r in rows)))
            for row in rows:
                public.append({k: row[k] for k in ("dataset", "method", "seed", "fold", "opening_cost",
                                                   "opening_counts", "additional_cost", "scoring_references", "steps",
                                                   "milliseconds")} | dict(worst_brier=row["final"]["worst_brier"],
                                                                           mean_brier=row["final"]["mean_brier"]))
    write_table("development.csv", summary)
    (DEST / "development_runs.json").write_text(json.dumps(public, allow_nan=False, separators=(",", ":"))+"\n",
                                                encoding="utf-8")
    (DEST / "input_digests.json").write_text(json.dumps(inputs, indent=2)+"\n", encoding="utf-8")

    labels = [r["condition"].replace("_", " ") for r in synth]
    y = list(range(len(labels)))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), constrained_layout=True)
    axes[0].barh(y, [r["identified"]/r["trials"] for r in synth], color="#26667c")
    axes[0].set(yticks=y, yticklabels=labels, xlim=(0, 1.04), xlabel="Fraction of decisions identified")
    axes[1].barh(y, [r["mean_width"] for r in synth], color="#87653d")
    axes[1].set(yticks=y, yticklabels=[], xlabel="Mean Brier contrast interval width")
    for ax in axes:
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
    fig.savefig(DEST / "controlled.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.1), constrained_layout=True)
    table = {(r["dataset"], r["method"]): r for r in summary}
    for i, (label, reference, control) in enumerate([
        ("Regret bound with scoring labels vs. same bound, no scoring labels", "bound_references", "bound"),
        ("Regret bound with scoring labels vs. extra training votes", "bound_references", "bound_extra_votes"),
        ("Regret bound with scoring labels vs. plug-in with extra votes", "bound_references", "plugin_extra_votes"),
    ]):
        ax.scatter([table[d, reference]["worst_brier"]-table[d, control]["worst_brier"] for d in DATASETS],
                   [j+(i-1)*.14 for j in range(len(DATASETS))], label=label, s=33)
    ax.axvline(0, color="#555555", lw=.9)
    ax.set(yticks=range(len(DATASETS)), yticklabels=DATASETS,
           xlabel="Change in mean final worst-domain Brier (negative favors scoring-bound policy)")
    ax.invert_yaxis()
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.grid(axis="x", alpha=.2)
    fig.savefig(DEST / "development.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
