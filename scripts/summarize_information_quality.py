"""Release aggregate development metrics and paired factorial effects."""

import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import matplotlib
import numpy as np

from benchmark_information_quality import ROOT, SPEC
from run_final_consolidation import domain_metrics

matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUT = Path("docs/evidence/information_quality")
NAMES = {"riva_joint": "Joint RIVA", "bait_paper": "BAIT", "batch_epig": "Batch EPIG",
         "greedy_minimax": "Greedy minimax", "mean_same_target": "Mean, same targets",
         "mean_fisher": "Mean Fisher", "bemps": "BEMPS"}


def read(name, expected=None):
    raw = (ROOT/f"{name}.json").read_bytes()
    result = json.loads(raw)
    if expected is not None and (not result.get("complete") or
                                 result["protocol"]["configuration"] != expected or
                                 result["protocol"]["revision"] != 2):
        raise ValueError(f"Incomplete or incompatible archive {name}")
    return result, sha256(raw).hexdigest()


def export_csv(name, rows):
    with (OUT/name).open("w", encoding="utf-8", newline="") as f:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def normalized_area(points, grid):
    values = {p["added"]: p["worst_balanced_accuracy"] for p in points}
    return float(np.trapezoid([values[k] for k in grid], grid)/(grid[-1]-grid[0]))


def flattened(rows, lane):
    curves = []
    for key, row in rows.items():
        if key.endswith("/diagnostic"):
            continue
        seed, arm, method = key.split("/")
        curves.extend(dict(lane=lane, arm=arm, method=method, seed=int(seed), **p) for p in row["points"])
    return curves


def factorial(cfg, datasets):
    seeds = cfg["seeds"]
    methods = cfg["methods"]
    cells = "ABCD"
    arms, contrasts, pairs = [], [], []
    grid = cfg["area_checkpoints"]
    if any(len(ds["rows"]) != len(methods)*len(seeds) for ds in datasets.values()):
        raise ValueError("A factorial cell is missing a planned method/seed trajectory")
    if any(min(ds["metadata"]["outcome_groups"]) >= 5 for ds in datasets.values()):
        raise ValueError("The current analysis is configured for insufficient grouped support")
    for seed in seeds:
        openings = [ds["rows"][f"{seed}/primary/{m}"]["checkpoints"][0]
                    for ds in datasets.values() for m in methods]
        if any(x != openings[0] for x in openings[1:]):
            raise ValueError("The fitted opening differs across arms")
        starts = [ds["rows"][f"{seed}/primary/{m}"]["points"][0]["cost"]
                  for ds in datasets.values() for m in methods]
        if len(set(starts)) != 1:
            raise ValueError("Opening tariff differs across arms")
    areas = {}
    for m in methods:
        for c in cells:
            rows = [datasets[c]["rows"][f"{s}/primary/{m}"] for s in seeds]
            if any([p["added"] for p in r["points"]] != list(range(0, 65, 4)) for r in rows):
                raise ValueError("Incomplete factorial budget grid")
            areas[c, m] = np.array([normalized_area(r["points"], grid) for r in rows])
            objectives = [k for r in rows for k in r["solve"]]
            arms.append(dict(cell=c, method=m, area=mean(areas[c, m]), seed_areas=areas[c, m].tolist(),
                             end_worst_ba=mean(r["points"][-1]["worst_balanced_accuracy"] for r in rows),
                             end_cost=rows[0]["points"][-1]["cost"], mean_wall=mean(r["wall"] for r in rows),
                             acquisition_wall=mean(r["acquisition_wall"] for r in rows),
                             refit_wall=mean(r["refit_wall"] for r in rows), decisions=len(objectives),
                             certified=sum(r["certified"] for r in objectives),
                             max_gap=max((r["gap"] for r in objectives), default=None)))
    for m in methods:
        a, b, c, d = (areas[v, m] for v in cells)
        effects = {"pool_at_original_scoring": b-a, "pool_at_expanded_scoring": d-c,
                   "scoring_at_original_pool": c-a, "scoring_at_expanded_pool": d-b,
                   "pool_average": (b-a+d-c)/2, "scoring_average": (c-a+d-b)/2, "interaction": d-c-b+a}
        contrasts.extend(dict(method=m, effect=key, mean=mean(delta), seed_differences=delta.tolist())
                         for key, delta in effects.items())
        if m == "riva_joint":
            continue
        for cell in cells:
            diff = areas[cell, "riva_joint"]-areas[cell, m]
            pairs.append(dict(cell=cell, comparator=m, mean=mean(diff), seed_differences=diff.tolist(),
                              patient_interval=None, reason="two development patients per hospital"))
    disproportionate = []
    for m in methods[1:]:
        minus = lambda c: areas[c, "riva_joint"]-areas[c, m]
        for effect, delta in (("scoring_at_original_pool", minus("C")-minus("A")),
                              ("scoring_at_expanded_pool", minus("D")-minus("B")),
                              ("interaction", minus("D")-minus("C")-minus("B")+minus("A"))):
            disproportionate.append(dict(comparator=m, effect=effect, mean=mean(delta), seed_differences=delta.tolist()))
    # BAIT, BADGE, ActiveLab, entropy and random do not consult the scoring feature matrix.
    for method in ("bait_paper", "badge", "activelab", "entropy", "random"):
        for a, b in (("A", "C"), ("B", "D")):
            if not np.array_equal(areas[a, method], areas[b, method]):
                raise ValueError(f"Scoring-independent control varied for {method}")
    leave_one_domain = []
    for c in cells:
        for j in range(3):
            for m in methods:
                curves = []
                for seed in seeds:
                    stats = datasets[c]["rows"][f"{seed}/primary/{m}"]["statistics"]
                    per_budget = [[np.mean(p, axis=0) for d, p in enumerate(stop) if d != j] for stop in stats]
                    worst = domain_metrics(np.asarray(per_budget))[..., 1].min(axis=-1)
                    curves.append(np.trapezoid(worst, grid)/grid[-1])
                leave_one_domain.append(dict(cell=c, excluded_domain_index=j, method=m, area=mean(curves)))
    return dict(arms=arms, effects=contrasts, pairs=pairs, differential_scoring=disproportionate,
                leave_one_domain=leave_one_domain)


def main():
    protocol = SPEC.read_bytes().replace(b"\r\n", b"\n")
    cfg, digest = json.loads(protocol), sha256(protocol).hexdigest()
    OUT.mkdir(exist_ok=True, parents=True)
    cells = {}
    sources = {}
    for cell in "ABCD":
        name = f"factorial-{cell}"
        cells[cell], sources[name] = read(name, digest)
    caps, sources["caps-D"] = read("caps-D", digest)
    compute, sources["compute-D"] = read("compute-D", digest)
    audits = {}
    for topic in ("groups", "midog25", "officehome", "cifar10n", "numerical"):
        audits[topic], sources[f"audit-{topic}"] = read(f"audit-{topic}")
    if len(caps["rows"]) != 2*(1+len(cfg["scoring_caps"])*len(cfg["cap_methods"])) or len(compute["rows"]) != 10:
        raise ValueError("A prespecified cap/compute control is missing")
    analysis = factorial(cfg, cells)
    all_curves = [p for c, data in cells.items() for p in flattened(data["rows"], c)]
    all_curves.extend(flattened(caps["rows"], "caps"))
    all_curves.extend(flattened(compute["rows"], "compute"))
    cap_diagnostics = {k.split("/")[0]: v for k,v in caps["rows"].items() if k.endswith("/diagnostic")}
    profile = [dict(seed=int(k.split("/")[0]), **s) for k,v in compute["rows"].items() if k.endswith("/diagnostic") for s in v]
    cap_areas = [dict(seed=int(k.split("/")[0]), cap=k.split("/")[1], method=r["method"],
                      area=normalized_area(r["points"], cfg["area_checkpoints"])) for k,r in caps["rows"].items()
                 if not k.endswith("/diagnostic")]
    compute_rows = []
    compute_budgets = []
    for key, row in compute["rows"].items():
        if key.endswith("/diagnostic"):
            continue
        compute_rows.append(dict(seed=int(key.split("/")[0]), method=row["method"],
                                 area=normalized_area(row["points"], cfg["area_checkpoints"]),
                                 wall=row["wall"], scoring_and_search=row["acquisition_wall"], refit=row["refit_wall"],
                                 algorithm_cpu=row["points"][-1]["algorithm_cpu"],
                                 verified_batches=sum(s["certified"] for s in row["solve"]),
                                 maximum_gap=max((s["gap"] for s in row["solve"] if s["gap"] is not None), default=None)))
        for limit in cfg["compute_times_cpu_seconds"]:
            end = [p for p in row["points"] if p["algorithm_cpu"] <= limit][-1]
            compute_budgets.append(dict(seed=int(key.split("/")[0]), method=row["method"], seconds=limit, **end))
    export_csv("curves.csv", all_curves)
    export_csv("factorial_effects.csv", analysis["effects"])
    export_csv("solver_profiles.csv", profile)
    export_csv("equal_compute.csv", compute_budgets)
    export_csv("target_caps.csv", cap_areas)
    report = dict(factorial=analysis, cap_diagnostics=cap_diagnostics, cap_areas=cap_areas, solver_profiles=profile,
                  equal_annotation_compute_rows=compute_rows, equal_compute=compute_budgets, audits=audits, sources=sources,
                  provenance=cells["A"]["metadata"], resources={label: dict(process_cpu=q["process_cpu"],
                  peak_rss_kib=q["peak_rss_kib"], setup_cpu=q["metadata"]["setup_cpu"])
                  for label,q in list(cells.items())+[("caps",caps),("compute",compute)]})
    (OUT/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True, layout="constrained")
    selected = ("riva_joint", "bait_paper", "batch_epig", "mean_same_target", "bemps")
    for c, ax in zip(cells, axes.flat, strict=True):
        for method in selected:
            points = [p for p in all_curves if p["lane"] == c and p["method"] == method]
            ticks = sorted({p["added"] for p in points})
            ax.plot(ticks, [mean(p["worst_balanced_accuracy"] for p in points if p["added"] == t)
                           for t in ticks], label=NAMES[method])
        ax.set_title(f"{c} · {'Expanded' if c in 'BD' else 'Original'} pool, "
                     f"{'expanded' if c in 'CD' else 'original'} scoring")
        ax.legend(fontsize=7)
    fig.supxlabel("Additional paid first votes")
    fig.supylabel("Worst-hospital balanced accuracy")
    fig.savefig(OUT/"factorial_learning_curves.pdf")
    fig.savefig(OUT/"factorial_learning_curves.png", dpi=160)


if __name__ == "__main__":
    main()
