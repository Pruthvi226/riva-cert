"""Run controlled identification and matched-spend development acquisition."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit
from scipy.linalg import block_diag
from threadpoolctl import threadpool_limits

from benchmark_final_development import activelab_scores, brier_scores
from benchmark_information_risk import outcome_metrics, planning_scores, purchase_scoring, refit_candidates
from information_risk_data import load_channel, load_office
from riva_cert.risk.annotation_alignment import VOTE, fit_evidence
from riva_cert.risk.decision_identification import (
    Region, brier_affine, contrast_bounds, deterministic_regret, expected_first_vote, inverse_channel_region,
    unrestricted_response_bounds,
)
from riva_cert.risk.information_alignment import expected_brier


CONFIG = Path("configs/final_development_replay.json")
DEVELOPMENT_METHODS = ("bound", "bound_references", "plugin", "plugin_extra_votes", "random",
                       "bait", "epig", "bayes_brier", "expected_loss", "adaptive_info", "paid_two")


def interval(mean, n, family=2):
    radius = np.sqrt(np.log(2*family/.05)/(2*n))
    return np.stack([np.clip(mean-radius, 0, 1), np.clip(mean+radius, 0, 1)], axis=-1)


def synthetic():
    # Two first-vote acquisitions, exact one-observation ridge refits.
    branch = np.array([[[.25], [.75]], [[.75], [.25]]])
    conditions = {
        "known": (.60, .60, .10, .1),
        "unknown_asymmetric": (.60, .60, .10, .1),
        "symmetric": (.25, .80, .20, .1),
        "weak": (.60, .421, .371, .02),
        "repeated": (.60, .60, .10, .1),
        "trusted": (.60, .60, .10, .1),
    }
    records = []
    for scenario, (name, (p, s, f, gap)) in enumerate(conditions.items()):
        rng = np.random.default_rng([901271, scenario])
        start = perf_counter()
        q = f + (s-f)*p
        # The design supplies the acquisition response chance independently.
        # The scoring prevalence is measured separately and need not share it.
        offsets, coeff = expected_first_vote(*brier_affine(branch, [[1]], [0], 1), np.repeat(q, 2))
        actual = offsets[:, 0] + p*coeff[:, 0, 2]
        exact_q = inverse_channel_region([[q, q]], gap)
        exact = contrast_bounds(exact_q, coeff[0, 0]-coeff[1, 0], offsets[0, 0]-offsets[1, 0])
        for trial in range(120):
            pair = None
            if name == "repeated":
                both = p*s*s+(1-p)*f*f
                pair = rng.multinomial(400, [1-2*q+both, q-both, q-both, both])
            sample = rng.binomial(400, q)/400 if pair is None else (pair[2]+pair[3])/400
            qbox = interval(np.array([sample]), 400, family=2)
            kwargs = {}
            references = 0
            repeats = 0
            if name == "known":
                kwargs = dict(sensitivity=(s, s), false_positive=(f, f))
            if name == "symmetric":
                # The exact symmetric population projection for the given q interval
                # is an interval in p because q and channel strength can vary continuously.
                lo, hi = (qbox[0]-.5)
                qbox = [[0, 1]]
                kwargs = dict(trusted=[[max(0, .5+min(lo, lo/gap)), min(1, .5+max(hi, hi/gap))]])
            if name == "trusted":
                references = 160
                kwargs["trusted"] = interval(np.array([rng.binomial(references, p)/references]), references)
            if name == "repeated":
                # Moment band from independent units with two conditionally independent votes.
                # Use a conservative projection over all admissible (p,s,f) via moment inequality
                # cov(Z1,Z2) <= p(1-p), independent of q and of the unknown gap.
                repeats = 400
                both = pair[3]/repeats
                lower_cov = max(0., interval(both, repeats)[0] - qbox[0, 1]**2)
                root = np.sqrt(1 - 4*min(.25, lower_cov))
                kwargs["trusted"] = [[(1-root)/2, (1+root)/2]]
            try:
                region = inverse_channel_region(qbox, gap, **kwargs)
            except ValueError:
                records.append(dict(condition=name, trial=trial, infeasible=True))
                continue
            lo, hi = contrast_bounds(region, coeff[0, 0]-coeff[1, 0], offsets[0, 0]-offsets[1, 0])
            upper = deterministic_regret(region, offsets, coeff)
            tied = np.flatnonzero(upper <= upper.min()+1e-12)
            choice = int(tied[trial % len(tied)])
            truth = actual[0]-actual[1]
            records.append(dict(condition=name, trial=trial, infeasible=False, lo=lo, hi=hi,
                                population_noisy_only=exact, identified=lo >= 0 or hi <= 0,
                                wrong=bool(actual[choice] > actual.min()), covered=bool(lo-1e-12 <= truth <= hi+1e-12),
                                regret=float(actual[choice]-actual.min()), upper=float(upper[choice]),
                                references=references, repeats=repeats, annotation_cost=400+2*references+repeats,
                                cumulative_ms=(perf_counter()-start)*1000))
    # Swap the two ridge heads across strata. The mean Brier contrast
    # depends on p_1-p_2, whose sign is identified under a shared channel.
    offsets, shared = expected_first_vote(
        *brier_affine(np.concatenate([branch, branch[::-1]], axis=2), [[.5], [.5]], [0, 1], 2),
        [.4, .4],
    )
    p = np.array([.2, .8])
    q = .2+.6*p
    actual = offsets[:, 0]+shared[:, 0, 2:]@p
    for name in ("shared_channel", "separate_channels"):
        rng = np.random.default_rng([901271, 6])
        start = perf_counter()
        for trial in range(120):
            noisy = interval(rng.binomial(400, q)/400, 400)
            regions = []
            for limits in (noisy, np.column_stack([q, q])):
                if name == "shared_channel":
                    region = inverse_channel_region(limits, .1)
                    coeff = shared
                else:
                    left, right = (inverse_channel_region([row], .1) for row in limits)
                    region = Region(block_diag(left.matrix, right.matrix), np.r_[left.limits, right.limits],
                                    (*left.bounds, *right.bounds))
                    coeff = np.zeros((*shared.shape[:-1], 6))
                    coeff[..., [2, 5]] = shared[..., 2:]
                regions.append(region)
            delta = coeff[0, 0]-coeff[1, 0]
            offset = offsets[0, 0]-offsets[1, 0]
            lo, hi = contrast_bounds(regions[0], delta, offset)
            upper = deterministic_regret(regions[0], offsets, coeff)
            tied = np.flatnonzero(upper <= upper.min()+1e-12)
            choice = int(tied[trial % len(tied)])
            truth = actual[0]-actual[1]
            records.append(dict(condition=name, trial=trial, infeasible=False, lo=lo, hi=hi,
                                population_noisy_only=contrast_bounds(regions[1], delta, offset),
                                identified=lo >= 0 or hi <= 0,
                                wrong=bool(actual[choice] > actual.min()), covered=bool(lo-1e-12 <= truth <= hi+1e-12),
                                regret=float(actual[choice]-actual.min()), upper=float(upper[choice]),
                                references=0, repeats=0, annotation_cost=800,
                                cumulative_ms=(perf_counter()-start)*1000))
    return records


def select_actions(study, seed, evidence, scoring_audit, model, ids, kinds, fits):
    x = study.pool.features
    groups = study.scoring
    predictions = expit(np.array([[fit.coefficients for fit in pair] for pair in fits]) @ groups.features.T)
    controls = ("random", "bait", "epig", "bayes_brier", "expected_loss", "riva")
    rng = np.random.default_rng([seed, 17029])
    scores, weights = planning_scores(x, study.pool.domains, groups, evidence, model, ids, kinds,
                                     np.ones(len(ids)), controls, rng, ([], []), fits=fits)
    scores["adaptive_info"] = scores.pop("riva")
    proxy = expit(groups.features@model.coefficients)
    plugin = -(expected_brier(predictions, proxy, groups).max(axis=-1)*weights).sum(axis=1)
    scores["plugin"] = plugin
    bounds = {}
    for method, audit in (("bound", ([], [])), ("bound_references", scoring_audit)):
        values = unrestricted_response_bounds(predictions, groups.weights, *audit)
        bounds[method] = values
        scores[method] = -values
    scores["paid_one"] = planning_scores(
        x, study.pool.domains, groups, evidence, model, ids, kinds, np.ones(len(ids)),
        ("paid_residual",), rng, scoring_audit, fits=fits,
    )[0]["paid_residual"]
    if study.name in {"midog25", "cifar10n"}:
        try:
            scores["activelab_vote_only"] = activelab_scores(x, evidence, model, ids, kinds)
        except ModuleNotFoundError as exc:
            if exc.name != "cleanlab":
                raise
    return scores, bounds, predictions


def development(study, config, seed, *, activelab_only=False):
    start = perf_counter()
    opening = config["office_initial" if study.mode == "clean" else "initial_votes"][-1]
    evidence, initial_cost, counts = study.opening(seed, opening)
    score_reference_count = len(study.scoring.names)
    paid = score_reference_count*study.reference_cost
    # Matched opportunities: one shared initial vote, then either audit references
    # or extra training votes, two final training votes on a shared menu.
    full_cost = paid+3
    rng = np.random.default_rng([seed, 57583])
    options = study.available[evidence[study.available, VOTE] < 0]
    chosen_order = rng.permutation(options)
    extra = chosen_order[1:1+paid]
    common = chosen_order[0]
    initial_menu = chosen_order[1+paid:1+paid+5]
    rows = []
    methods = (*DEVELOPMENT_METHODS, "paid_one", "bound_extra_votes")
    if study.name in {"midog25", "cifar10n"}:
        methods += ("activelab_vote_only",)
    if activelab_only:
        methods = ("activelab_vote_only",)
    for method in methods:
        audited = method in {"bound", "bound_references", "plugin", "paid_one", "paid_two"}
        audit = (purchase_scoring(study, np.random.default_rng([seed, 33109]), 1)
                 if audited else ([], []))
        menu = initial_menu
        oracle = study.open_pool(full_cost - (paid if audited else 0), seed, evidence)
        state = evidence.copy()
        state[common, VOTE] = oracle.purchase(common, VOTE)
        if not audited:
            for item in extra:
                state[item, VOTE] = oracle.purchase(item, VOTE)
        model = fit_evidence(study.pool.features, state, study.mode)
        step_rows = []
        started = perf_counter()
        for step in range(2):
            remaining = 2-step
            fit_start = perf_counter()
            kinds = np.full(len(menu), VOTE)
            fits = refit_candidates(study.pool.features, state, model, menu, kinds, None)
            method_scores, bounds, predictions = select_actions(study, seed+step, state, audit, model, menu, kinds, fits)
            if method == "activelab_vote_only" and method not in method_scores:
                break
            selection = {"plugin_extra_votes": "plugin", "bound_extra_votes": "bound", "bound": "bound"}.get(method, method)
            if method == "paid_two":
                values = brier_scores(study, config, seed, full_cost-remaining, state, model,
                                      menu, kinds, np.ones(len(menu)), remaining, audit, depth=2)
            else:
                values = method_scores[selection]
            chosen = int(np.argmax(values))
            vote = oracle.purchase(menu[chosen], VOTE)
            state[menu[chosen], VOTE] = vote
            model = fits[chosen][vote]
            elapsed = (perf_counter()-fit_start)*1000
            # Evaluator-only menu replay. These responses and scoring truth never enter policy state.
            diagnostic_oracle = study.open_pool(len(menu), seed)
            recorded = [diagnostic_oracle.purchase(item, VOTE) for item in menu]
            realized_risks = study.scoring.reduce(
                (predictions[np.arange(len(menu)), recorded]-study.score_reference)**2
            ).max(axis=1)
            evaluation_regret = float(realized_risks[chosen] - realized_risks.min())
            upper = float(bounds[selection][chosen]) if selection in bounds else None
            if upper is not None and evaluation_regret > upper + 1e-12:
                raise ArithmeticError("Scoring replay exceeded its regret upper bound")
            step_rows.append(dict(menu_position=chosen, regret=evaluation_regret, upper=upper,
                                  identified=None if upper is None else upper <= 1e-12,
                                  milliseconds=elapsed))
            menu = np.delete(menu, chosen)
        if not step_rows:
            continue
        spent = oracle.spent + (paid if audited else 0)
        if spent != full_cost or (audited and len(audit[0]) != score_reference_count):
            raise ArithmeticError("Methods must spend the same annotation budget")
        rows.append(dict(dataset=study.name, fold=study.provenance["fold"], seed=seed, method=method,
                         steps=step_rows, opening_cost=initial_cost, opening_counts=counts,
                         additional_cost=spent, scoring_references=len(audit[0]) if audited else 0,
                         final=outcome_metrics(study, expit(study.outcome.features@model.coefficients)),
                         milliseconds=(perf_counter()-started)*1000))
    if activelab_only and not rows:
        raise RuntimeError("ActiveLab requires the optional cleanlab dependency")
    return dict(provenance=study.provenance, records=rows, milliseconds=(perf_counter()-start)*1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("synthetic", "camelyon17", "midog25", "cifar10n", "officehome"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--activelab-only", action="store_true")
    args = parser.parse_args()
    if args.activelab_only and args.dataset not in {"cifar10n", "midog25"}:
        parser.error("ActiveLab requires recorded human or expert votes")
    config = json.loads(CONFIG.read_bytes())
    with threadpool_limits(limits=1):
        if args.dataset == "synthetic":
            output = synthetic()
        else:
            output = []
            for fold, seeds in enumerate(config["seeds_by_role"]):
                if args.dataset == "officehome":
                    study = load_office(Path("checkpoints/officehome_workbench"), fold)
                else:
                    study = load_channel(args.dataset, Path("checkpoints/recovered_cps_v2/restored"),
                                         Path("checkpoints/recovered_replay_v1/restored"),
                                         Path("runs/information_risk_sources"), fold, None, config)
                for seed in seeds:
                    output.append(development(study, config, seed, activelab_only=args.activelab_only))
                    print(args.dataset, fold, seed, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
