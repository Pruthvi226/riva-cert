"""Enumerate all two-vote branches on frozen development menus."""

import argparse
import hashlib
from itertools import combinations, product
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit, xlogy
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from benchmark_refit_approximation import (
    DATASETS, REP_CONFIG, Outcome, approximation_metrics, calibrate, cohort, endpoints,
    fit_branches, purchase_scoring, score_menu, target_scores,
)
from riva_cert.acquisition.inventory_batches import BatchDesign
from riva_cert.risk.annotation_alignment import VOTE, candidate_information, fit_evidence, information_precision
from riva_cert.risk.information_alignment import Groups
from riva_cert.risk.refit_approximation import fresh_vote_updates

CONFIG = Path("configs/pair_complementarity.json")
RESPONSES = np.array(list(product((0, 1), repeat=2)))
KEYS = ("worst_balanced_accuracy", "minority_recall", "specificity", "macro_f1", "worst_brier")


def joint_likelihood(response_probabilities, pairs):
    """Combine conditionally independent responses given each shared particle."""
    bernoulli = np.stack([1-response_probabilities, response_probabilities], axis=1)
    return bernoulli[pairs[:, None, 0], RESPONSES[None, :, 0]]*bernoulli[pairs[:, None, 1], RESPONSES[None, :, 1]]


def entropy(probabilities, axis):
    return -xlogy(probabilities, probabilities).sum(axis=axis)


def posterior_controls(study, model, precision, menu, pairs, seed, cfg):
    n = cfg["response_sensitivity_draws"]
    normals = np.random.default_rng([seed, 9421]).normal(size=(n, len(precision)))
    samples = model.coefficients+solve_triangular(np.linalg.cholesky(precision).T, normals.T, lower=False).T
    rates = np.array([0., 1.]) if model.mode == "clean" else model.first
    c = expit(study.pool.features[menu]@samples.T)
    q = (1-c)*rates[0]+c*rates[1]
    size = cfg["response_posterior_draws"]
    joint = joint_likelihood(q[:, :size], pairs)
    mass = joint.mean(axis=-1)
    reference = joint_likelihood(q, pairs).mean(axis=-1)
    rows = study.scoring
    rng = np.random.default_rng([seed, 1145])
    take = [rng.choice(ix, min(len(ix), cfg["matched_target_rows_per_domain"]), replace=False)
            for d in rows.names if len(ix := np.flatnonzero(rows.domains == d))]
    t = expit(rows.features[np.concatenate(take)]@samples[:size].T)
    weights = np.concatenate([np.repeat(1/(len(take)*len(v)), len(v)) for v in take])
    positive = (joint@t.T)/size
    conditional = np.divide(positive, mass[..., None], out=np.zeros_like(positive), where=mass[..., None] > 0)
    target_prior = t.mean(axis=-1)
    epig = entropy(np.stack([target_prior, 1-target_prior]), 0)@weights
    epig -= (mass*(entropy(np.stack([conditional, 1-conditional]), 0)@weights)).sum(axis=-1)
    bald = entropy(mass, 1)-entropy(joint, 1).mean(axis=-1)
    # Ordinary batch MEZL uses class-action minimum independently at each target.
    mezl = -((mass[..., None]*np.minimum(conditional, 1-conditional))@weights).sum(axis=-1)
    return mass, q[:, :size].mean(axis=-1), dict(batchbald=bald, batch_epig=epig, batch_mezl=mezl), float(abs(mass-reference).max())


def evaluate_probabilities(outcome, x, params, cutoff, base):
    probabilities = expit(params@x.T)
    return np.array([[endpoints(outcome.collapse(p, cutoff), None)[k] for k in KEYS]
                     for p in probabilities]) - base


def priority(values):
    return int(np.argmax(np.round(values, 12)))


def score_chunks(groups, baseline, coefficients, cutoff, masses):
    result = {"mean": [], "worst": []}
    for start in range(0, len(coefficients), 12):
        block = slice(start, start+12)
        p = expit(coefficients[block]@groups.features.T)
        scores = target_scores(groups, baseline, p, cutoff, masses[block], 1e-8)
        for key in result:
            result[key].extend(scores[key])
    return {k: np.array(v) for k, v in result.items()}


def case(study, seed, cfg, representation):
    started = perf_counter()
    state, paid, _ = study.opening(seed, representation["opening_votes"])
    model = fit_evidence(study.pool.features, state, study.mode)
    eligible = study.available[state[study.available, VOTE] < 0]
    menu = np.random.default_rng([seed, 71241]).permutation(eligible)[:cfg["candidate_width"]]
    pairs = np.array(list(combinations(range(len(menu)), 2)))
    audit, references = purchase_scoring(study, np.random.default_rng([seed, 313]), representation["scoring_references_per_domain"])
    calibration = Groups(study.scoring.features[audit], study.scoring.domains[audit], study.scoring.units[audit])
    cutoff, _ = calibrate(calibration, references, expit(calibration.features@model.coefficients))
    opening_wall = perf_counter()-started
    x, targets = study.pool.features, study.scoring.features
    clock = perf_counter()
    precision = information_precision(x, state, model)
    mass, single_q, info, mass_difference = posterior_controls(study, model, precision, menu, pairs, seed, cfg)
    posterior_wall = perf_counter()-clock
    # The fitted-model conditional independence assumption is integrated over shared draws.
    np.testing.assert_allclose(mass.sum(axis=1), 1, atol=1e-12)
    np.testing.assert_allclose(mass[:, 2:].sum(axis=1), single_q[pairs[:, 0]], atol=1e-12)
    np.testing.assert_allclose(mass[:, [1, 3]].sum(axis=1), single_q[pairs[:, 1]], atol=1e-12)
    singles_mass = np.column_stack([1-single_q, single_q])
    independence_difference = float(abs(mass[:, 3]-single_q[pairs].prod(axis=1)).max())
    baseline = expit(targets@model.coefficients)
    clock = perf_counter()
    _, newton, geometry = fresh_vote_updates(x, state, model, menu, pair_indices=pairs)
    approx = model.coefficients+geometry.pop("pair_deltas")
    local = score_chunks(study.scoring, baseline, approx, cutoff, mass)
    newton_wall = perf_counter()-clock
    clock = perf_counter()
    single = fit_branches(study, state, model, menu)
    exact = []
    for pair in menu[pairs]:
        branches = []
        for labels in RESPONSES:
            branch = state.copy()
            branch[pair, VOTE] = labels
            branches.append(fit_evidence(x, branch, study.mode, start=model.coefficients).coefficients)
        exact.append(branches)
    exact = np.array(exact)
    refit_wall = perf_counter()-clock
    clock = perf_counter()
    exact_scores = score_chunks(study.scoring, baseline, exact, cutoff, mass)
    singleton_local = score_chunks(study.scoring, baseline, model.coefficients+newton, cutoff, singles_mass)
    singleton_exact = score_chunks(study.scoring, baseline, single, cutoff, singles_mass)
    explicit_score_wall = perf_counter()-clock
    approximation = []
    for start in range(0, len(exact), 12):
        sl = slice(start, start+12)
        approximation.append(approximation_metrics(study.scoring, baseline, expit(approx[sl]@targets.T),
                                                   expit(exact[sl]@targets.T), cutoff))
    approximation = {k: float(np.mean([r[k] for r in approximation])) for k in approximation[0]}
    interaction_error = abs((local["worst"]-singleton_local["worst"][pairs].sum(axis=1))-
                            (exact_scores["worst"]-singleton_exact["worst"][pairs].sum(axis=1)))
    clock = perf_counter()
    _, atoms, _ = candidate_information(x, state, model, menu, np.full(len(menu), VOTE))
    fisher = baseline*(1-baseline)
    goal = np.einsum("id,ij,ik->djk", study.scoring.weights*fisher[:, None], targets, targets)
    bait = BatchDesign(precision, goal, atoms, np.ones(len(menu), dtype=int))
    riva_goal = np.einsum("id,ij,ik->djk", study.scoring.weights*fisher[:, None]**2, targets, targets)
    riva = BatchDesign(precision, riva_goal, atoms, np.ones(len(menu), dtype=int))
    scores = dict(info, batch_bait=-bait.scores(pairs, mean=True), joint_information_riva=-riva.scores(pairs),
                  newton_joint_worst=local["worst"], newton_joint_mean=local["mean"],
                  exact_joint_worst=exact_scores["worst"], exact_joint_mean=exact_scores["mean"],
                  top_two_singleton=singleton_exact["worst"][pairs].sum(axis=1))
    p = expit(x[menu]@model.coefficients)
    pseudo_gradient = (p-(p >= .5))[:, None]*x[menu]
    first = int(np.argmax(np.linalg.norm(pseudo_gradient, axis=1)))
    distances = ((pseudo_gradient-pseudo_gradient[first])**2).sum(axis=1)
    rng = np.random.default_rng([seed, 179])
    second = int(rng.choice(len(menu), p=distances/distances.sum())) if distances.sum() else (first+1)%len(menu)
    badge = np.all(pairs == sorted([first, second]), axis=1)
    first_vote = entropy(singles_mass, 1)
    scores.update(batch_badge=badge.astype(float), entropy=first_vote[pairs].sum(axis=1),
                  random=rng.random(len(pairs)))
    active, _ = score_menu("activelab", study.pool, study.scoring, state, model, menu, rng, None, representation)
    scores["activelab"] = active[pairs].sum(axis=1)
    baseline_wall = perf_counter()-clock

    # Sequential entropy has the same two-vote budget and sees the first response.
    clock = perf_counter()
    first = priority(first_vote)
    after_first = []
    selectable = np.flatnonzero(np.arange(len(menu)) != first)
    rates = np.array([0., 1.]) if study.mode == "clean" else model.first
    for params in single[first]:
        z = expit(x[menu[selectable]]@params)
        r = (1-z)*rates[0]+z*rates[1]
        after_first.append(int(selectable[priority(entropy(np.column_stack([1-r, r]), 1))]))
    sequential_wall = perf_counter()-clock
    sequential_first_refit_start = perf_counter()
    for response in (0, 1):
        branch = state.copy()
        branch[menu[first], VOTE] = response
        fit_evidence(x, branch, study.mode, start=model.coefficients)
    sequential_two_diagnostic_refits_wall = perf_counter()-sequential_first_refit_start

    # Outcome labels enter below. All acquisition scores and branch decisions are frozen.
    outcome = Outcome(study.outcome, study.outcome_reference)
    outcome_x = study.outcome.features
    base = np.array([endpoints(outcome.collapse(expit(outcome_x@model.coefficients), cutoff), None)[k] for k in KEYS])
    single_gains = evaluate_probabilities(outcome, outcome_x, single.reshape(-1, x.shape[1]), cutoff, base).reshape(len(menu), 2, -1)
    gains = evaluate_probabilities(outcome, outcome_x, exact.reshape(-1, x.shape[1]), cutoff, base).reshape(len(pairs), 4, -1)
    votes = []
    for item in menu:
        oracle = study.open_pool(1, seed, state)
        votes.append(oracle.purchase(item, VOTE))
        if oracle.spent != 1:
            raise ArithmeticError("One response must cost one annotation unit")
    index = 2*np.array(votes)[pairs[:, 0]]+np.array(votes)[pairs[:, 1]]
    realized = gains[np.arange(len(pairs)), index]
    expected = np.einsum("ir,irk->ik", mass, gains)
    single_expected = np.einsum("ir,irk->ik", singles_mass, single_gains)
    interactions = expected-single_expected[pairs].sum(axis=1)
    action = {}
    for method, values in scores.items():
        selected = priority(values)
        corr = lambda v: float(spearmanr(values.round(12), v.round(12)).statistic) if np.ptp(values.round(12)) and np.ptp(v.round(12)) else None
        action[method] = dict(expected=expected[selected].tolist(), realized=realized[selected].tolist(),
                              interaction=interactions[selected].tolist(), pair_index=selected,
                              realized_regret=float(realized[:, 0].max()-realized[selected, 0]),
                              expected_regret=float(expected[:, 0].max()-expected[selected, 0]),
                              expected_rank=corr(expected[:, 0]), realized_rank=corr(realized[:, 0]))
    sequential_pair = [int(np.flatnonzero(np.all(pairs == sorted([first, other]), axis=1))[0]) for other in after_first]
    sequential_gain = sum(mass[i, r*2:r*2+2]@gains[i, r*2:r*2+2] if pairs[i, 0] == first
                          else mass[i, r::2]@gains[i, r::2] for r, i in enumerate(sequential_pair))
    chosen = sequential_pair[votes[first]]
    action["sequential_entropy"] = dict(expected=sequential_gain.tolist(), realized=realized[chosen].tolist(),
                                        interaction=None, pair_index=chosen, realized_regret=None, expected_regret=None,
                                        expected_rank=None, realized_rank=None)
    for row in action.values():
        # Reopen isolated paid ledger and verify the selected pair consumes exactly two units.
        oracle = study.open_pool(2, seed, state)
        a, b = pairs[row["pair_index"]]
        if [oracle.purchase(menu[j], VOTE) for j in (a, b)] != [votes[a], votes[b]] or oracle.spent != 2:
            raise ArithmeticError("Pair purchase differs from its recorded response or total cost")
    local_worst, full_worst = local["worst"].round(12), exact_scores["worst"].round(12)
    return dict(seed=seed, menu_sha256=hashlib.sha256(menu.astype("<i8").tobytes()).hexdigest(),
                opening_cost=paid+len(audit)*study.reference_cost, pair_count=len(pairs), cutoff=cutoff,
                max_response_mass_difference=mass_difference, max_independence_difference=independence_difference,
                exact_approx_rank=float(spearmanr(local_worst, full_worst).statistic) if np.ptp(local_worst) and np.ptp(full_worst) else None,
                surrogate_regret=float(full_worst.max()-full_worst[priority(local_worst)]),
                best_expected=float(expected[:, 0].max()), best_realized=float(realized[:, 0].max()),
                best_interaction=float(interactions[:, 0].max()), count_positive_interaction=int((interactions[:, 0] >= cfg["minimum_interaction"]).sum()),
                approximation=approximation | dict(interaction_proxy_mae=float(interaction_error.mean())),
                geometry=geometry, action=action, opening_wall=opening_wall, posterior_wall=posterior_wall,
                refit_wall=refit_wall, explicit_score_wall=explicit_score_wall, newton_wall=newton_wall,
                baseline_wall=baseline_wall, sequential_score_wall=sequential_wall,
                sequential_two_diagnostic_refits_wall=sequential_two_diagnostic_refits_wall)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    args = parser.parse_args()
    data = CONFIG.read_bytes().replace(b"\r\n", b"\n")
    config = json.loads(data)
    representation = json.loads(REP_CONFIG.read_bytes())
    replay = json.loads(Path("configs/final_development_replay.json").read_bytes())
    output = Path("runs/pair_complementarity")/f"{args.dataset}.json"
    output.parent.mkdir(exist_ok=True, parents=True)
    digest = hashlib.sha256(data).hexdigest()
    archive = json.loads(output.read_bytes()) if output.exists() else dict(dataset=args.dataset, config=digest, rows=[], cpu=0.)
    if archive["config"] != digest or [r["seed"] for r in archive["rows"]] != config["seeds"][:len(archive["rows"])]:
        raise ValueError("The checkpoint disagrees with the frozen pair protocol")
    initial_cpu = archive["cpu"]
    start = process_time()
    with threadpool_limits(1):
        study, width, setup = cohort(args.dataset, representation, replay)
        for seed in config["seeds"][len(archive["rows"]):]:
            if initial_cpu+process_time()-start >= config["max_cpu_seconds_per_cohort"]:
                raise RuntimeError("Frozen CPU budget exhausted")
            archive["rows"].append(case(study, seed, config, representation))
            archive.update(cpu=initial_cpu+process_time()-start, width=width, setup_wall=setup)
            tmp = output.with_suffix(".tmp")
            tmp.write_text(json.dumps(archive, allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")
            tmp.replace(output)
            print(args.dataset, seed, flush=True)


if __name__ == "__main__":
    main()
