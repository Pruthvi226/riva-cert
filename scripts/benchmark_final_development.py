"""Run the frozen development-only allocation and baseline comparison."""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.linalg import solve_triangular
from scipy.special import expit, xlogy
from threadpoolctl import threadpool_limits

from benchmark_information_risk import (
    NAMES, outcome_metrics, planning_scores, purchase_scoring, refit_candidates, shortlist, timed, unit_losses,
)
from benchmark_platform import cpu_model, peak_rss_kib
from information_risk_data import load_channel, load_office
from riva_cert.risk.annotation_alignment import (
    REFERENCE, REPEAT, VOTE, candidate_information, fit_evidence, information_precision,
)
from riva_cert.risk.information_alignment import expected_brier, paid_residual_risk


CONFIG = Path('configs/final_development_replay.json')
MIXED = {'adaptive_info', 'brier_one', 'brier_two', 'brier_two_paid'}


def fixed_score(groups, audit, proxy):
    def score(probabilities):
        return paid_residual_risk(probabilities, proxy, groups, *audit).max(axis=-1)
    return score


def endpoint_cost(study, evidence, model, indices, kinds, risk):
    """Evaluate exact local refits, with the proxy held fixed across branches."""
    features = study.pool.features
    fits = refit_candidates(features, evidence, model, indices, kinds, None)
    response, _, _ = candidate_information(features, evidence, model, indices, kinds)
    weights = np.stack([1-response, response], axis=1)
    coefficients = np.array([[fit.coefficients for fit in pair] for pair in fits])
    losses = risk(expit(coefficients@study.scoring.features.T))
    return fits, weights, losses


def brier_scores(study, config, seed, spent, evidence, model, ids, kinds, prices, remaining, audit, depth):
    current = expit(study.scoring.features@model.coefficients)
    risk = fixed_score(study.scoring, audit, current)
    fits, weights, losses = endpoint_cost(study, evidence, model, ids, kinds, risk)
    expected = np.sum(weights*losses, axis=1)
    single = (risk(current)-expected)/prices
    if depth == 1 or remaining < 2:
        return single
    window = min(remaining, config['lookahead_cost_window'])
    branches = []
    for kind in np.unique(kinds[prices <= window]):
        indices = np.flatnonzero((kinds == kind) & (prices <= window))
        order = np.argsort(-single[indices], kind='stable')
        branches.extend(indices[order[:config['lookahead_root_beam_per_action']]])
    values = np.full(len(ids), -np.inf)
    for j in sorted(branches):
        left = window-prices[j]
        future = losses[j].copy()
        if left:
            for value in (0, 1):
                updated = evidence.copy()
                updated[ids[j], kinds[j]] = value
                rng = np.random.default_rng([seed, spent+int(prices[j]), 92029])
                followups = (REPEAT, REFERENCE) if study.mode != 'clean' else ()
                next_ids, next_kinds, next_costs = shortlist(
                    study, updated, rng, config['shortlist_per_action'], left, followups,
                    repeat_cost=config['repeat_cost'],
                )
                if len(next_ids):
                    if len(next_costs) and np.any(next_costs != left):
                        raise ValueError('The frozen window requires full-window continuation')
                    _, conditional_weights, terminal = endpoint_cost(
                        study, updated, fits[j][value], next_ids, next_kinds, risk,
                    )
                    future[value] = np.min(np.sum(conditional_weights*terminal, axis=1))
        values[j] = risk(current)-weights[j]@future
    return values


def entropy(probability):
    return -xlogy(probability, probability)-xlogy(1-probability, 1-probability)


def activelab_scores(features, evidence, model, ids, kinds):
    from cleanlab.multiannotator import get_active_learning_scores

    # Annotation columns represent recorded response slots. Disallow references in this arm.
    labeled = np.flatnonzero(evidence[:, VOTE] >= 0)
    unseen = ids[kinds == VOTE]
    p_labeled = expit(features[labeled]@model.coefficients)
    p_unseen = expit(features[unseen]@model.coefficients)
    responses = evidence[labeled, :2].astype(float)
    responses[responses < 0] = np.nan
    responses = responses[:, np.isfinite(responses).any(axis=0)]
    labeled_value, unlabeled_value = get_active_learning_scores(
        labels_multiannotator=responses, pred_probs=np.column_stack([1-p_labeled, p_labeled]),
        pred_probs_unlabeled=np.column_stack([1-p_unseen, p_unseen]),
    )
    scores = np.empty(len(ids))
    scores[kinds == VOTE] = -unlabeled_value
    scores[kinds == REPEAT] = -labeled_value[np.searchsorted(labeled, ids[kinds == REPEAT])]
    if not np.isfinite(scores).all():
        raise ArithmeticError('Nonfinite ActiveLab score')
    return scores


def select(study, config, method, seed, spent, evidence, model, ids, kinds, prices, remaining, audit, rng):
    features = study.pool.features
    if method.startswith('brier_'):
        depth = 1 if method == 'brier_one' else 2
        scores = brier_scores(study, config, seed, spent, evidence, model, ids, kinds, prices, remaining, audit, depth)
    elif method == 'activelab':
        scores = activelab_scores(features, evidence, model, ids, kinds)
    elif method in {'margin', 'bald', 'eer_mean', 'domain_uncertainty'}:
        response, _, rates = candidate_information(features, evidence, model, ids, kinds)
        scores = np.minimum(response, 1-response)
        if method == 'bald':
            precision = information_precision(features, evidence, model)
            factor = np.linalg.cholesky(precision)
            offsets = solve_triangular(factor.T, rng.normal(size=(len(factor), config['posterior_draws'])))
            samples = expit(features[ids]@(model.coefficients[:, None]+offsets))
            predicted = rates[:, :1]+(rates[:, 1:]-rates[:, :1])*samples
            scores = entropy(predicted.mean(axis=1))-entropy(predicted).mean(axis=1)
        elif method == 'eer_mean':
            fits = refit_candidates(features, evidence, model, ids, kinds, None)
            coefficients = np.array([[fit.coefficients for fit in pair] for pair in fits])
            hypotheses = expit(coefficients@study.scoring.features.T)
            risk = study.scoring.reduce(np.minimum(hypotheses, 1-hypotheses)).mean(axis=-1)
            scores = -np.sum(risk*np.stack([1-response, response], axis=1), axis=1)
        elif method == 'domain_uncertainty':
            predictions = expit(study.scoring.features@model.coefficients)
            mass = study.scoring.reduce(entropy(predictions))
            priority = dict(zip(study.scoring.names, mass, strict=True))
            scores *= np.array([priority.get(d, 0.) for d in study.pool.domains[ids]])
    else:
        criterion = method if method == 'random' else 'riva'
        scores = planning_scores(features, study.pool.domains, study.scoring, evidence, model,
                                 ids, kinds, prices, (criterion,), rng, audit)[0][criterion]
    return int(np.argmax(scores))


def full_metrics(study, probabilities):
    from sklearn.metrics import average_precision_score, roc_auc_score

    results = outcome_metrics(study, probabilities)
    y = study.outcome_reference
    decision = probabilities >= .5
    p = np.clip(probabilities, 1e-12, 1-1e-12)
    log_loss = -xlogy(y, p)-xlogy(1-y, 1-p)
    for i, row in enumerate(results['domains']):
        w = study.outcome.weights[:, i]
        mask = w > 0
        tp = w@((y == 1) & decision)
        predicted = w@decision
        positive = w@y
        supported = 0 < positive < 1-1e-14
        row.update(accuracy=float(w@(decision == y)), precision=float(tp/predicted) if predicted else 0.,
                   recall=float(tp/positive) if positive else None, nll=float(w@log_loss),
                   auroc=float(roc_auc_score(y[mask], p[mask], sample_weight=w[mask])) if supported else None,
                   auprc=float(average_precision_score(y[mask], p[mask], sample_weight=w[mask])) if supported else None)
    for measure in ('accuracy', 'precision', 'recall', 'nll', 'auroc', 'auprc'):
        available = [r[measure] for r in results['domains'] if r[measure] is not None]
        results[measure] = float(np.mean(available)) if available else None
    return results


def trajectory(study, config, method, seed, opening, grid, checkpoints):
    started = perf_counter()
    evidence, initial_cost, opening_counts = study.opening(seed, opening)
    audit = ([], [])
    if method in {'brier_two_paid', 'audit_spend_riva'}:
        audit = purchase_scoring(study, np.random.default_rng([seed, 92873]), config['scoring_labels_per_domain'])
    scoring_cost = len(audit[0])*study.reference_cost
    oracle = study.open_pool(grid[-1]-scoring_cost, seed, evidence)
    model, initial_ms = timed(lambda: fit_evidence(study.pool.features, evidence, study.mode))
    evaluation = lambda: expit(study.outcome.features@model.coefficients)
    curve = [outcome_metrics(study, evaluation())['worst_brier']]*(scoring_cost+1)
    ledger = []
    entries = {}
    for target in grid:
        while scoring_cost+oracle.spent < target:
            tick = perf_counter()
            spent = scoring_cost+oracle.spent
            remaining = target-spent
            followup = (REPEAT, REFERENCE) if method in MIXED and study.mode == 'noisy' else ()
            if method == 'activelab':
                followup = (REPEAT,)
            if method == 'repeat_first':
                followup = (REPEAT,)
            elif method == 'fixed_reference' and oracle.spent in {4, 10, 20, 30}:
                followup = (REFERENCE,)
            rng = np.random.default_rng([seed, spent, 92029])
            ids, kinds, costs = shortlist(study, evidence, rng, config['shortlist_per_action'], remaining, followup,
                                          repeat_cost=config['repeat_cost'])
            if method in {'fixed_reference', 'repeat_first'} and followup:
                force = kinds == followup[0]
                if force.any():
                    ids, kinds, costs = ids[force], kinds[force], costs[force]
            if not len(ids):
                raise ValueError('The permitted inventory cannot fill the frozen budget')
            j = select(study, config, method, seed, spent, evidence, model, ids, kinds, costs, remaining, audit, rng)
            choice_time = perf_counter()-tick
            index, kind = int(ids[j]), int(kinds[j])
            evidence[index, kind] = oracle.purchase(index, kind)
            if scoring_cost+oracle.spent != spent+costs[j]:
                raise ValueError('Planner and oracle have different annotation prices')
            model, fit_ms = timed(lambda: fit_evidence(study.pool.features, evidence, study.mode, start=model.coefficients))
            probabilities = evaluation()
            curve.extend([curve[-1]]*(int(costs[j])-1))
            curve.append(outcome_metrics(study, probabilities)['worst_brier'])
            ledger.append(dict(kind=NAMES[kind], cost=int(costs[j]), spent=scoring_cost+oracle.spent,
                               fit_ms=fit_ms, acquisition_ms=1000*choice_time))
        path = checkpoints/f'{study.name}-{study.provenance["fold"]}-{seed}-{opening}-{method}-{target}.npz'
        np.savez(path, coefficients=model.coefficients, first=model.first, repeat=model.repeat)
        entries[str(target)] = dict(metrics=full_metrics(study, probabilities), unit_loss=unit_losses(study, probabilities),
                                    area=float(np.trapezoid(curve)/target), checkpoint=path.name,
                                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        for domain, losses in entries[str(target)]['unit_loss'].items():
            entries[str(target)]['unit_loss'][domain] = losses.tolist()
    return dict(dataset=study.name, fold=study.provenance['fold'], seed=seed, opening=opening,
                initial_cost=initial_cost, opening_counts=opening_counts, method=method, scoring_cost=scoring_cost,
                parameters=len(model.coefficients), initial_fit_ms=initial_ms, wall_ms=1000*(perf_counter()-started),
                ledger=ledger, worst_brier_by_cost=curve, endpoints=entries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('version-one', 'version-two', 'officehome', 'sources', 'output', 'checkpoints'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--dataset', required=True, choices=('officehome', 'camelyon17', 'cifar10n', 'midog25'))
    parser.add_argument('--arm', default='core', choices=('core', 'paid', 'price', 'relabeling'))
    args = parser.parse_args()
    raw = CONFIG.read_bytes()
    config = json.loads(raw)
    grid = config['budgets']
    if args.arm == 'relabeling':
        if args.dataset not in ('midog25', 'cifar10n'):
            parser.error('The relabeling test requires recorded first and repeat responses')
        methods, grid = ['activelab'], [18, 36]
    else:
        methods = config['core_methods'] if args.arm == 'core' else config['additional_arms'][args.arm]
    if args.arm == 'price':
        if args.dataset == 'officehome':
            parser.error('OfficeHome has only clean labels in this benchmark')
        config.update(config['price_sensitivity'])
        grid = [config['budget']]
    args.checkpoints.mkdir(exist_ok=True, parents=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    records, provenance = [], []
    with threadpool_limits(limits=config['thread_limit']):
        for fold, seeds in enumerate(config['seeds_by_role']):
            study = (load_office(args.officehome, fold) if args.dataset == 'officehome' else
                     load_channel(args.dataset, args.version_two, args.version_one, args.sources, fold, None, config))
            provenance.append(study.provenance | dict(pool=len(study.pool.features), scoring=len(study.scoring.features),
                                                     outcome=len(study.outcome.features)))
            openings = config['office_initial' if study.mode == 'clean' else 'initial_votes']
            if args.arm != 'core':
                openings = openings[-1:]
            for seed in seeds:
                for opening in openings:
                    for method in methods:
                        records.append(trajectory(study, config, method, seed, opening, grid, args.checkpoints))
                    print(f'{args.dataset} {args.arm} role {fold} seed {seed} opening {opening}', flush=True)
    result = dict(protocol_sha256=hashlib.sha256(raw).hexdigest(), dataset=args.dataset, arm=args.arm,
                  cpu=cpu_model(), platform=platform.platform(), peak_rss_kib=peak_rss_kib(),
                  versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__),
                  provenance=provenance, records=records)
    args.output.write_text(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
