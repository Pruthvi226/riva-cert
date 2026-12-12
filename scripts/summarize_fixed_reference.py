"""Apply the outcome-blind draw rule and the original development continuation gate."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import spearmanr

from benchmark_decision_diagnostic import evaluate
from benchmark_fixed_reference import CONFIG, EXTERNAL, GATE_CONFIG, MECHANISMS


ROOT = Path("runs/fixed_reference")
DEST = Path("docs/evidence/fixed_reference")
DATASETS = ("camelyon17", "midog25", "cifar10n", "officehome")


def table(name, rows):
    with (DEST/name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def top(values, tol):
    return np.asarray(values) >= max(values)-tol


def compare_grid(source, cfg):
    output = []
    tol = cfg["tie_tolerance"]
    for case in source["cases"]:
        reference = case["grid"][str(cfg["reference_draws"])]["scores"]
        for draw, grid in case["grid"].items():
            for i, method in enumerate(MECHANISMS):
                now, high = np.array(grid["scores"][i]), np.array(reference[i])
                stable = np.asarray(grid["unchanged"])
                rho = (float(spearmanr(now.round(12), high.round(12)).statistic)
                       if np.ptp(now.round(12)) and np.ptp(high.round(12)) else None)
                output.append(dict(dataset=source["dataset"], sample=case["sample"], seed=case["seed"],
                                   draws=int(draw), method=method, same_top_set=bool(np.array_equal(top(now, tol), top(high, tol))),
                                   same_first_top=bool(top(now, tol).argmax() == top(high, tol).argmax()), spearman=rho,
                                   max_absolute_difference=float(np.max(abs(now-high))),
                                   unchanged=int(stable.sum()), unchanged_nonzero=int((stable & (abs(now) > tol)).sum()),
                                   prediction_wall=grid["prediction_wall"], scoring_wall=grid["scoring_wall"],
                                   combined_cpu=grid["combined_cpu"], setup_wall=case["setup_wall"]))
    return output


def fixed_cases(source, draws, tol):
    output = []
    for case in source["cases"]:
        grid = case["grid"][str(draws)]
        methods = dict(zip(MECHANISMS, grid["scores"], strict=True)) | case["external"]
        methods = {m: np.array(s) for m, s in methods.items()}
        realized, expected = np.array(case["realized"]), np.array(case["expected"])
        metrics = evaluate(methods, realized, expected)
        fixed = methods["fixed_max_expected"]-methods["fixed_worst"]
        variable = methods["variable_max_expected"]-methods["variable_worst"]
        if min(fixed.min(), variable.min()) < -tol:
            raise ArithmeticError("The switched maximum must dominate the maximum of expected losses")
        for m, row in metrics.items():
            selected = row["selected"]
            output.append(dict(dataset=source["dataset"], sample=case["sample"], seed=case["seed"],
                               method=m, draws=draws, opening_cost=case["paid_opening"], menu_sha256=case["menu_sha256"],
                               **row, expected_refit_regret=float(expected[:, 0].max()-expected[selected, 0]),
                               expected_refit_gain=float(expected[selected, 0]), refit_wall=case["refit_wall"],
                               acquisition_wall=case["external_wall"].get(m), fixed_switching_max=float(fixed.max()),
                               variable_switching_max=float(variable.max())))
    return output


def apply_gate(rows, cfg):
    picked = [r for r in rows if r["sample"] == "new_opening"]
    index = {(r["seed"], r["method"]): r for r in picked}
    seeds = sorted({r["seed"] for r in picked})
    comparators = ("mezl", "weighted_epig", *EXTERNAL)
    primary = [index[s, "fixed_worst"] for s in seeds]
    gaps = {}
    regrets = {}
    for m in comparators:
        other = [index[s, m] for s in seeds]
        rho = [a["spearman"]-b["spearman"] for a, b in zip(primary, other, strict=True)
               if a["spearman"] is not None and b["spearman"] is not None]
        if len(rho) >= 2:
            gaps[m] = mean(rho)
        regrets[m] = mean(r["regret"] for r in other)
    regret_gain = min(regrets.values())-mean(r["regret"] for r in primary)
    rho_gain = min(gaps.values()) if gaps else None
    return dict(spearman_gain=rho_gain, regret_gain=regret_gain, comparator_regret=regrets,
                qualified_pairwise_spearman_gain=gaps,
                passed=bool(gaps and rho_gain >= cfg["minimum_spearman_improvement"]
                            and regret_gain >= cfg["minimum_mean_regret_improvement"]))


def main():
    raw = CONFIG.read_bytes()
    cfg = json.loads(raw)
    raw_gate = GATE_CONFIG.read_bytes()
    old = json.loads(raw_gate)
    sources, hashes, convergence, pairs, gate = {}, {}, [], [], {}
    for d in DATASETS:
        payload = (ROOT/f"{d}.json").read_bytes()
        source = sources[d] = json.loads(payload)
        hashes[d] = hashlib.sha256(payload).hexdigest()
        if (source["config_sha256"] != hashlib.sha256(raw).hexdigest() or
                source["gate_sha256"] != hashlib.sha256(raw_gate).hexdigest()):
            raise ValueError("The run used a different configuration")
        if [c["seed"] for c in source["cases"]] != old["seeds"]+cfg["additional_development_seeds"]:
            raise ValueError("The run is missing paired openings")
        convergence.extend(compare_grid(source, cfg))
    agreement = {}
    for n in cfg["draw_grid"]:
        subset = [r for r in convergence if r["method"] == "fixed_worst" and r["draws"] == n]
        agreement[n] = {sample: mean(r["same_top_set"] for r in subset if r["sample"] == sample)
                        for sample in ("reused", "new_opening")}
    selected = next(n for n, r in agreement.items() if min(r.values()) >= cfg["minimum_top_set_agreement"])
    for d in DATASETS:
        rows = fixed_cases(sources[d], selected, cfg["tie_tolerance"])
        pairs.extend(rows)
        gate[d] = apply_gate(rows, old["continuation"])
    passed = [d for d, r in gate.items() if r["passed"]]
    design = old["continuation"]
    report = dict(config_sha256=hashlib.sha256(raw).hexdigest(), source_sha256=hashes,
                  selected_draws=selected, top_set_agreement=agreement, cohort_gate=gate,
                  passed=design["required_cohort"] in passed and len(passed) >= design["qualifying_cohorts"])
    DEST.mkdir(exist_ok=True, parents=True)
    table("sample_stability.csv", convergence)
    table("paired_results.csv", pairs)
    (DEST/"gate.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
