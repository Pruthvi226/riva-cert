"""Release only aggregate paired diagnostics and apply the frozen gate."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import spearmanr

from benchmark_decision_diagnostic import CONFIG, METHODS


def average(values):
    values = [x for x in values if x is not None]
    return mean(values) if values else None


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    raw = CONFIG.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    config = json.loads(raw)
    root = Path("runs/decision_diagnostic")
    dest = Path("docs/evidence/decision_diagnostic")
    dest.mkdir(parents=True, exist_ok=True)
    measurements, convergence, gate, hashes = [], [], {}, {}
    criteria = config["continuation"]
    for dataset in ("camelyon17", "cifar10n", "midog25", "officehome"):
        payload = (root/f"{dataset}.json").read_bytes()
        source = json.loads(payload)
        hashes[dataset] = hashlib.sha256(payload).hexdigest()
        cases = source["cases"]
        if source["config_sha256"] != digest or [r["seed"] for r in cases] != config["seeds"]:
            raise ValueError("Run configuration does not match the frozen diagnostic")
        by_method = {m: [r["results"][m] for r in cases] for m in METHODS}
        for case in cases:
            seed = case["seed"]
            for method, results in case["results"].items():
                measurements.append(dict(dataset=dataset, seed=seed, method=method, width=source["width"],
                                         cutoff=case["threshold"], candidates=case["candidates"],
                                         opening_cost=case["opening_cost"], menu_sha256=case["menu_sha256"],
                                         **results))
            grid = case["timing"]["draws"]
            reference = np.round(grid[-1]["scores"][1], 13)
            for row in grid:
                scores = np.round(row["scores"][1], 13)
                rho = (float(spearmanr(scores, reference).statistic)
                       if np.ptp(scores) and np.ptp(reference) else None)
                convergence.append(dict(dataset=dataset, seed=seed, draws=row["draws"],
                                        relative_to_256_spearman=rho,
                                        same_top_as_256=bool(scores.argmax() == reference.argmax()),
                                        max_error=float(np.max(np.abs(scores-reference))),
                                        prediction_cpu=row["prediction_cpu"], scoring_cpu=row["scoring_cpu"],
                                        total_grid_cpu=case["timing"]["posterior_grid_cpu"],
                                        refit_cpu=case["expected_refit_cpu"]))
        primary = by_method["decision_worst"]
        comparator = {k: v for k, v in by_method.items() if not k.startswith("decision")}
        # Compare correlations on the same openings whenever both rankings are defined.
        paired_rho = {m: [p["spearman"]-b["spearman"] for p, b in zip(primary, values, strict=True)
                          if p["spearman"] is not None and b["spearman"] is not None]
                      for m, values in comparator.items()}
        gaps = [mean(v) for v in paired_rho.values() if len(v) >= 2]
        best_regret = min(mean(r["regret"] for r in values) for values in comparator.values())
        regret_gain = best_regret-mean(r["regret"] for r in primary)
        limiting_gap = min(gaps) if gaps else None
        gate[dataset] = dict(worst_paired_spearman_gain=limiting_gap, regret_gain=regret_gain,
                             paired_spearman_counts={m: len(v) for m, v in paired_rho.items()},
                             passed=bool(gaps and limiting_gap >= criteria["minimum_spearman_improvement"]
                                         and regret_gain >= criteria["minimum_mean_regret_improvement"]))
    passed = [d for d, v in gate.items() if v["passed"]]
    verdict = dict(config_sha256=digest, source_sha256=hashes, cohorts=gate,
                   adaptive_gate_passed=criteria["required_cohort"] in passed and len(passed) >= criteria["qualifying_cohorts"])
    write(dest/"paired_fixed_states.csv", measurements)
    write(dest/"sample_convergence.csv", convergence)
    (dest/"gate.json").write_text(json.dumps(verdict, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(verdict["cohorts"], indent=2))


if __name__ == "__main__":
    main()
