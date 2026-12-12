"""Matched response-conditioned refit, approximation and decision diagnostic."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.special import expit, logit, ndtr
from threadpoolctl import threadpool_limits

from benchmark_balanced_factorial import BASELINES, CONFIG as REP_CONFIG, cohort, score_menu
from benchmark_decision_diagnostic import Outcome, calibrate, endpoints, evaluate, purchase_scoring
from benchmark_fixed_reference import CONFIG as FIXED_CONFIG, MECHANISMS, acquire
from benchmark_platform import cpu_model, peak_rss_kib
from riva_cert.risk.annotation_alignment import VOTE, candidate_information, fit_evidence
from riva_cert.risk.decision_acquisition import fixed_reference_risk, weighted_log_risk
from riva_cert.risk.information_alignment import Groups
from riva_cert.risk.refit_approximation import fresh_vote_updates


CONFIG = Path("configs/refit_approximation.json")
DATASETS = ("camelyon17", "midog25", "cifar10n", "officehome")


def target_scores(groups, baseline, future, cutoff, masses, eps, *, logit_sd=None):
    w = groups.weights
    pi = np.clip(baseline@w, eps, 1-eps)
    def risk(p):
        if logit_sd is None:
            return fixed_reference_risk(p, w, cutoff, pi)
        threshold_margin = logit(np.clip(p, eps, 1-eps))-logit(np.clip(cutoff, eps, 1-eps))
        decision = ndtr(threshold_margin/np.maximum(logit_sd, np.finfo(float).tiny))
        return .5*(((p*(1-decision))@w)/pi+(((1-p)*decision)@w)/(1-pi))

    before, after = risk(baseline), risk(future)
    weighted = np.einsum("ir,ird->id", masses, after)
    return {
        "mean": before.mean()-weighted.mean(axis=1),
        "worst": before.max()-(masses*after.max(axis=-1)).sum(axis=-1),
        "max_expected": before.max()-weighted.max(axis=-1),
    }


def fit_branches(study, state, model, ids):
    params = []
    for item in ids:
        row = []
        for vote in (0, 1):
            branch = state.copy()
            branch[item, VOTE] = vote
            row.append(fit_evidence(study.pool.features, branch, study.mode, start=model.coefficients).coefficients)
        params.append(row)
    return np.array(params)


def approximation_metrics(groups, base, estimate, exact, cutoff):
    error = abs(estimate-exact)
    change = abs(exact-base)
    decisions = (estimate >= cutoff) != (exact >= cutoff)
    switching = (base >= cutoff) != (exact >= cutoff)
    w = groups.weights.mean(axis=1)
    return dict(probability_mae=float((error@w).mean()), refit_movement=float((change@w).mean()),
                threshold_disagreement=float((decisions@w).mean()), refit_switch=float((switching@w).mean()),
                missed_switch=float(((decisions & switching)@w).mean()))


def refit_outcomes(study, outcome, state, model, ids, seed, cutoff, masses, exact):
    x = study.outcome.features
    keys = ("worst_balanced_accuracy", "minority_recall", "specificity", "worst_brier")
    initial = endpoints(outcome.collapse(expit(x@model.coefficients), cutoff), None)
    results, realized, votes = [], [], []
    for item, branch in zip(ids, exact, strict=True):
        metrics = [endpoints(outcome.collapse(expit(x@params), cutoff), None) for params in branch]
        values = [[m[k]-initial[k] for k in keys] for m in metrics]
        oracle = study.open_pool(1, seed, state)
        vote = oracle.purchase(item, VOTE)
        if oracle.spent != 1:
            raise ArithmeticError("Candidate diagnostic requires one charged vote")
        votes.append(vote)
        realized.append(values[vote])
        results.append(values)
    return np.asarray(realized), np.einsum("ir,irk->ik", masses, np.asarray(results)), np.asarray(votes)


def run_case(study, outcome, cfg, representation, fixed, seed, reused=None, *, margins=False):
    clocks = {}
    started = perf_counter()
    state, cost, _ = study.opening(seed, representation["opening_votes"])
    model = fit_evidence(study.pool.features, state, study.mode)
    eligible = study.available[state[study.available, VOTE] < 0]
    ids = np.random.default_rng([seed, 71241]).permutation(eligible)[:cfg["width"]]
    menu_hash = hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()
    audit, truth = purchase_scoring(study, np.random.default_rng([seed, 313]), representation["scoring_references_per_domain"])
    calibration = Groups(study.scoring.features[audit], study.scoring.domains[audit], study.scoring.units[audit])
    cutoff, _ = calibrate(calibration, truth, expit(calibration.features@model.coefficients))
    clocks["opening_wall"] = perf_counter()-started
    if reused and (reused["menu_sha256"] != menu_hash or reused["cutoff"] != cutoff):
        raise ValueError("Prior fixed state failed the matching check")
    started = perf_counter()
    observed = candidate_information(study.pool.features, state, model, ids, np.full(len(ids), VOTE))[0]
    masses = np.column_stack([1-observed, observed])
    baseline = expit(study.scoring.features@model.coefficients)
    clocks["common_wall"] = perf_counter()-started
    started = perf_counter()
    influence, newton, geometry = fresh_vote_updates(study.pool.features, state, model, ids,
                                                     minimum_curvature_fraction=cfg["minimum_curvature_fraction"],
                                                     target_features=study.scoring.features if margins else None)
    uncertainty = geometry.pop("target_logit_sd", None)
    if margins:
        geometry["median_logit_sd"] = float(np.median(uncertainty))
    clocks["local_shared_wall"] = perf_counter()-started
    started = perf_counter()
    params = fit_branches(study, state, model, ids)
    clocks["full_refits_wall"] = perf_counter()-started

    targets = study.scoring.features
    exact = expit(params@targets.T)
    scores, approximation = {}, {}
    for family, delta in (("influence", influence), ("newton", newton), ("exact", None)):
        started = perf_counter()
        future = exact if delta is None else expit(delta@targets.T+model.coefficients@targets.T)
        values = target_scores(study.scoring, baseline, future, cutoff, masses, cfg["prevalence_clip"])
        clocks[f"{family}_target_wall"] = perf_counter()-started
        scores.update({f"{family}_{key}": value for key, value in values.items()})
        if margins and family in {"newton", "exact"}:
            started = perf_counter()
            smooth = target_scores(study.scoring, baseline, future, cutoff, masses, cfg["prevalence_clip"],
                                   logit_sd=uncertainty)
            scores.update({f"{family}_probit_{key}": value for key, value in smooth.items()})
            if family == "newton":
                w = study.scoring.weights
                pi = np.clip(baseline@w, cfg["prevalence_clip"], 1-cfg["prevalence_clip"])
                scores["newton_weighted_log"] = weighted_log_risk(baseline, w, pi)-(masses*weighted_log_risk(future, w, pi)).sum(axis=1)
            clocks[f"{family}_margin_wall"] = perf_counter()-started
        if delta is not None:
            approximation[family] = approximation_metrics(study.scoring, baseline, future, exact, cutoff)
            reference = target_scores(study.scoring, baseline, exact, cutoff, masses, cfg["prevalence_clip"])
            approximation[family]["exact_top_match"] = int(values["worst"].round(13).argmax()
                                                           == reference["worst"].round(13).argmax())
    if reused:
        draw = reused["grid"][str(cfg["weighted_epig_draws"])]
        clocks["posterior_comparator_wall"] = reused["setup_wall"]+draw["prediction_wall"]+draw["scoring_wall"]
    else:
        started = perf_counter()
        grid, _, _ = acquire(study, state, model, ids, seed, cutoff,
                             fixed | {"draw_grid": [cfg["weighted_epig_draws"]]}, representation, 8)
        clocks["posterior_comparator_wall"] = perf_counter()-started
        draw = grid[str(cfg["weighted_epig_draws"])]
    post = dict(zip(MECHANISMS, draw["scores"], strict=True))
    scores.update({key: np.asarray(post[method]) for key, method in
                   (("fixed_reference", "fixed_worst"), ("weighted_epig", "weighted_epig"),
                    ("mezl", "mezl"), ("decision", "variable_worst"))})
    for method in ("A", "D", "E", *BASELINES):
        started = perf_counter()
        values, _ = score_menu(method, study.pool, study.scoring, state, model, ids,
                               np.random.default_rng([seed, 1, 5884]), None, representation)
        key = {"A": "bait", "D": "balanced", "E": "legacy"}.get(method, method)
        clocks[f"{key}_wall"] = perf_counter()-started
        scores[key] = values
    realized, expected, votes = refit_outcomes(study, outcome, state, model, ids, seed, cutoff, masses, params)
    if reused:
        np.testing.assert_allclose(realized[:, :3], reused["realized"], atol=1.e-12)
        np.testing.assert_allclose(expected[:, :3], reused["expected"], atol=1.e-12)
    results = evaluate(scores, realized, expected)
    for method, row in results.items():
        i = row["selected"]
        row["expected_regret"] = float(expected[:, 0].max()-expected[i, 0])
        row["worst_brier_change"] = float(realized[i, 3])
    return dict(seed=seed, lane="reused" if reused else "new", menu_sha256=menu_hash,
                opening_cost=cost+len(audit)*study.reference_cost, cutoff=cutoff, approximation=approximation,
                geometry=geometry, clocks=clocks, results=results,
                realized=realized.tolist(), expected=expected.tolist(),
                observation_brier=float(np.mean((observed-votes)**2)),
                observed_rate=float(votes.mean()), estimated_rate=float(observed.mean()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--margin-config", type=Path)
    args = parser.parse_args()
    raw = CONFIG.read_bytes()
    cfg = json.loads(raw)
    margin_raw = args.margin_config.read_bytes() if args.margin_config else None
    margin = json.loads(margin_raw) if margin_raw else None
    fixed = json.loads(FIXED_CONFIG.read_bytes())
    representation = json.loads(REP_CONFIG.read_bytes())
    replay = json.loads(Path("configs/final_development_replay.json").read_bytes())
    prior = json.loads((Path("runs/fixed_reference")/f"{args.dataset}.json").read_bytes())
    cases = {r["seed"]: r for r in prior["cases"]}
    original_seeds = cfg["reused_seeds"]+cfg["new_seeds"]
    seeds = margin["new_seeds"] if margin else original_seeds
    total_seeds = len(original_seeds)+(len(seeds) if margin else 0)
    if total_seeds*len(DATASETS) > cfg["maximum_diagnostic_states"] or (margin and set(seeds) & set(original_seeds)):
        raise ValueError("The configured designs exceed the state limit")
    output = []
    previous_cpu = 0.
    checksum = hashlib.sha256(raw).hexdigest()
    margin_checksum = hashlib.sha256(margin_raw).hexdigest() if margin_raw else None
    if args.output.exists():
        progress = json.loads(args.output.read_bytes())
        if (progress["dataset"] != args.dataset or progress["config_sha256"] != checksum
                or progress.get("margin_sha256") != margin_checksum):
            raise ValueError("Cannot resume from a different experiment")
        output = progress["records"]
        if [r["seed"] for r in output] != seeds[:len(output)]:
            raise ValueError("The checkpoint is not a prefix of the frozen seed list")
        if len(output) == len(seeds):
            return
        previous_cpu = progress["cpu_seconds"]
    begin = process_time()
    earlier_cpu = 0.
    if margin:
        original = Path("runs/refit_approximation")/f"{args.dataset}.json"
        earlier_cpu = json.loads(original.read_bytes())["cpu_seconds"]
    with threadpool_limits(cfg["threads_per_process"]):
        study, width, setup_wall = cohort(args.dataset, representation, replay)
        outcome = Outcome(study.outcome, study.outcome_reference)
        for seed in seeds[len(output):]:
            used_cpu = earlier_cpu+previous_cpu+process_time()-begin
            if used_cpu >= cfg["maximum_total_cpu_seconds"]/len(DATASETS):
                raise RuntimeError("The development CPU budget was exhausted")
            result = run_case(study, outcome, cfg, representation, fixed, seed, cases.get(seed), margins=bool(margin))
            output.append(result)
            args.output.parent.mkdir(exist_ok=True, parents=True)
            tmp = args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(dataset=args.dataset, width=width, setup_wall=setup_wall,
                                           config_sha256=checksum, records=output, margin_sha256=margin_checksum,
                                           cpu=cpu_model(), cpu_seconds=previous_cpu+process_time()-begin,
                                           peak_rss_kib=peak_rss_kib()),
                                      allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")
            tmp.replace(args.output)
            print(args.dataset, seed, flush=True)


if __name__ == "__main__":
    main()
