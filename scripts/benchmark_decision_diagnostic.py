"""Fixed-opening diagnostic. Development outcomes are evaluated after scoring."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from balanced_factorial_statistics import Outcome, endpoints
from benchmark_balanced_factorial import CONFIG as REPRESENTATION_CONFIG, cohort, score_menu
from benchmark_information_risk import purchase_scoring
from benchmark_predictive_headroom import calibrate
from riva_cert.risk.annotation_alignment import VOTE, candidate_information, fit_evidence, information_precision
from riva_cert.risk.decision_acquisition import decision_scores
from riva_cert.risk.information_alignment import Groups


CONFIG = Path("configs/decision_diagnostic.json")
METHODS = ("decision_mean", "decision_worst", "mezl", "entropy", "bait", "legacy", "balanced")


def acquisition(study, state, model, menu, seed, cut, config, representation):
    shared_start = process_time()
    parts = []
    precision = information_precision(study.pool.features, state, model)
    factor = np.linalg.cholesky(precision)
    draws = config["posterior_draws"]
    normals = np.random.default_rng([seed, 8321]).normal(size=(max(draws), len(factor)))
    sensitivity = np.array([0., 1.]) if study.mode == "clean" else model.first
    targets = study.scoring.features
    candidates = study.pool.features[menu]
    scores, timing = {}, {}
    for n in draws:
        start = process_time()
        samples = model.coefficients + solve_triangular(factor.T, normals[:n].T, lower=False).T
        p = expit(candidates@samples.T)
        target = expit(targets@samples.T)
        prediction_cpu = process_time()-start
        response = (1-p)*sensitivity[0]+p*sensitivity[1]
        values = decision_scores(response, target, study.scoring, np.ones(len(menu)), cut, chunk=config["chunk"])
        parts.append(dict(draws=n, prediction_cpu=prediction_cpu, scoring_cpu=process_time()-start-prediction_cpu,
                          scores=values.tolist()))
        if n == config["primary_draws"]:
            scores.update(zip(METHODS[:3], values, strict=True))
    sampling_total = process_time()-shared_start
    for label, method in zip(METHODS[3:], ("entropy", "A", "E", "D"), strict=True):
        start = process_time()
        scores[label] = score_menu(method, study.pool, study.scoring, state, model, menu,
                                   np.random.default_rng(seed), None, representation)[0]
        timing[label] = process_time()-start
    return scores, dict(posterior_grid_cpu=sampling_total, draws=parts, baselines_cpu=timing)


def diagnostic(study, state, model, menu, seed, cut, outcome):
    x, mode = study.pool.features, study.mode
    post = study.outcome.features
    base = endpoints(outcome.collapse(expit(post@model.coefficients), cut), None)
    refits = np.empty((len(menu), 2, 3))
    realized = np.empty((len(menu), 3))
    metrics = ("worst_balanced_accuracy", "minority_recall", "specificity")
    start = process_time()
    for i, item in enumerate(menu):
        for label in (0, 1):
            changed = state.copy()
            changed[item, VOTE] = label
            fitted = fit_evidence(x, changed, mode, start=model.coefficients)
            values = endpoints(outcome.collapse(expit(post@fitted.coefficients), cut), None)
            refits[i, label] = [values[m]-base[m] for m in metrics]
        # Each fixed-state probe pays for a single response on its own isolated ledger.
        oracle = study.open_pool(1, seed, state)
        label = oracle.purchase(item, VOTE)
        if oracle.spent != 1:
            raise ArithmeticError("The diagnostic purchase violated the action ledger")
        realized[i] = refits[i, label]
    observation = candidate_information(x, state, model, menu, np.full(len(menu), VOTE))[0]
    expected = np.einsum("ij,ijk->ik", np.column_stack([1-observation, observation]), refits)
    return realized, expected, process_time()-start


def evaluate(scores, realized, expected):
    result = {}
    for method, values in scores.items():
        ranking = values.round(13)
        i = int(ranking.argmax())
        gain = realized[:, 0]
        rho = None if len(set(ranking)) < 2 or np.ptp(gain) == 0 else float(spearmanr(ranking, gain).statistic)
        ex = expected[:, 0]
        rho_refit = None if len(set(ranking)) < 2 or np.ptp(ex) == 0 else float(spearmanr(ranking, ex).statistic)
        result[method] = dict(spearman=rho, expected_refit_spearman=rho_refit, regret=float(gain.max()-gain[i]),
                              realized_ba=float(gain[i]), minority_recall=float(realized[i, 1]),
                              specificity=float(realized[i, 2]), harmful=bool(gain[i] < -1e-12),
                              choices=len(set(ranking)), selected=i)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("camelyon17", "cifar10n", "midog25", "officehome"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    config_bytes = CONFIG.read_bytes()
    config = json.loads(config_bytes)
    representation = json.loads(REPRESENTATION_CONFIG.read_bytes())
    replay = json.loads(Path("configs/final_development_replay.json").read_bytes())
    cases = []
    with threadpool_limits(1):
        study, width, _ = cohort(args.dataset, representation, replay)
        outcome = Outcome(study.outcome, study.outcome_reference)
        for seed in config["seeds"]:
            state, opening_cost, _ = study.opening(seed, representation["opening_votes"])
            model = fit_evidence(study.pool.features, state, study.mode)
            avail = study.available[state[study.available, VOTE] < 0]
            menu = np.random.default_rng([seed, 71241]).permutation(avail)[:config["candidate_width"]]
            audit, y = purchase_scoring(study, np.random.default_rng([seed, 313]), representation["scoring_references_per_domain"])
            calibration = Groups(study.scoring.features[audit], study.scoring.domains[audit], study.scoring.units[audit])
            cut, _ = calibrate(calibration, y, expit(calibration.features@model.coefficients))
            scores, timing = acquisition(study, state, model, menu, seed, cut, config, representation)
            realized, expected, elapsed = diagnostic(study, state, model, menu, seed, cut, outcome)
            cases.append(dict(seed=seed, threshold=cut, opening_cost=opening_cost+len(audit)*study.reference_cost,
                              menu_sha256=hashlib.sha256(menu.astype("<i8").tobytes()).hexdigest(),
                              candidates=len(menu), expected_refit_cpu=elapsed,
                              results=evaluate(scores, realized, expected), timing=timing,
                              realized=realized.tolist(), expected=expected.tolist()))
            print(args.dataset, seed, flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(dataset=args.dataset, width=width,
                                          config_sha256=hashlib.sha256(config_bytes).hexdigest(),
                                          cases=cases), indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
