"""Replay both normalization mechanisms on old and frozen new development menus."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit
from threadpoolctl import threadpool_limits

from benchmark_decision_diagnostic import (
    CONFIG as GATE_CONFIG, Outcome, REPRESENTATION_CONFIG, calibrate, cohort, diagnostic, evaluate, purchase_scoring,
)
from benchmark_balanced_factorial import score_menu
from riva_cert.risk.annotation_alignment import VOTE, fit_evidence, information_precision
from riva_cert.risk.decision_acquisition import normalization_scores
from riva_cert.risk.information_alignment import Groups


CONFIG = Path("configs/fixed_reference_decision.json")
MECHANISMS = ("variable_mean", "fixed_mean", "variable_worst", "fixed_worst", "mezl", "weighted_epig",
              "variable_max_expected", "fixed_max_expected")
EXTERNAL = {"entropy": "entropy", "bait": "A", "legacy": "E", "balanced": "D"}


def acquire(study, evidence, model, ids, seed, threshold, config, representation, chunk):
    clock = perf_counter()
    x, scoring = study.pool.features, study.scoring
    precision = information_precision(x, evidence, model)
    factor = np.linalg.cholesky(precision)
    normals = np.random.default_rng([seed, 8321]).normal(size=(max(config["draw_grid"]), len(factor)))
    rates = np.array([0., 1.]) if study.mode == "clean" else model.first
    setup_wall = perf_counter()-clock
    grid = {}
    for n in config["draw_grid"]:
        wall, cpu = perf_counter(), process_time()
        samples = model.coefficients+solve_triangular(factor.T, normals[:n].T, lower=False).T
        p = expit(x[ids]@samples.T)
        target = expit(scoring.features@samples.T)
        prediction_wall = perf_counter()-wall
        q = (1-p)*rates[0]+p*rates[1]
        values, stable, pi = normalization_scores(q, target, scoring, np.ones(len(ids)), threshold,
                                                  clip=config["prevalence_clip"], chunk=chunk)
        grid[str(n)] = dict(scores=values.tolist(), unchanged=stable.tolist(), prevalence=pi.tolist(),
                            prediction_wall=prediction_wall, scoring_wall=perf_counter()-wall-prediction_wall,
                            combined_cpu=process_time()-cpu)
    external, external_wall = {}, {}
    for label, method in EXTERNAL.items():
        start = perf_counter()
        external[label] = score_menu(method, study.pool, scoring, evidence, model, ids,
                                     np.random.default_rng(seed), None, representation)[0].tolist()
        external_wall[label] = perf_counter()-start
    return grid, external, dict(setup_wall=setup_wall, external_wall=external_wall)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("camelyon17", "cifar10n", "midog25", "officehome"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config_bytes = CONFIG.read_bytes()
    config = json.loads(config_bytes)
    gate_bytes = GATE_CONFIG.read_bytes()
    gate = json.loads(gate_bytes)
    representation = json.loads(REPRESENTATION_CONFIG.read_bytes())
    replay = json.loads(Path("configs/final_development_replay.json").read_bytes())
    previous = json.loads((Path("runs/decision_diagnostic")/f"{args.dataset}.json").read_bytes())
    history = {r["seed"]: r["menu_sha256"] for r in previous["cases"]}
    output = []
    with threadpool_limits(1):
        study, width, _ = cohort(args.dataset, representation, replay)
        outcome = Outcome(study.outcome, study.outcome_reference)
        for seed in (*gate["seeds"], *config["additional_development_seeds"]):
            state, paid, _ = study.opening(seed, representation["opening_votes"])
            model = fit_evidence(study.pool.features, state, study.mode)
            available = study.available[state[study.available, VOTE] < 0]
            menu = np.random.default_rng([seed, 71241]).permutation(available)[:gate["candidate_width"]]
            menu_hash = hashlib.sha256(menu.astype("<i8").tobytes()).hexdigest()
            if seed in history and history[seed] != menu_hash:
                raise ValueError("The earlier candidate menu changed")
            audit, y = purchase_scoring(study, np.random.default_rng([seed, 313]), representation["scoring_references_per_domain"])
            calibration = Groups(study.scoring.features[audit], study.scoring.domains[audit], study.scoring.units[audit])
            cutoff, _ = calibrate(calibration, y, expit(calibration.features@model.coefficients))
            grid, external, timers = acquire(study, state, model, menu, seed, cutoff, config, representation, gate["chunk"])
            started = perf_counter()
            realized, expected, refit_cpu = diagnostic(study, state, model, menu, seed, cutoff, outcome)
            if seed in history:
                record = next(r for r in previous["cases"] if r["seed"] == seed)
                np.testing.assert_allclose(realized, record["realized"], atol=1e-12)
                np.testing.assert_allclose(expected, record["expected"], atol=1e-12)
            output.append(dict(seed=seed, sample="reused" if seed in history else "new_opening", cutoff=cutoff,
                               menu_sha256=menu_hash, paid_opening=paid+len(audit)*study.reference_cost,
                               refit_cpu=refit_cpu, refit_wall=perf_counter()-started, grid=grid, external=external,
                               realized=realized.tolist(), expected=expected.tolist(), **timers))
            print(args.dataset, seed, flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(dataset=args.dataset, width=width, cases=output,
                                          config_sha256=hashlib.sha256(config_bytes).hexdigest(),
                                          gate_sha256=hashlib.sha256(gate_bytes).hexdigest()),
                                      allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
