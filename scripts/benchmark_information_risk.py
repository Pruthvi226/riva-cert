"""Diagnose information–risk alignment and assess priced corrective acquisition."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit
from threadpoolctl import threadpool_limits

from benchmark_platform import cpu_model, peak_rss_kib
from information_risk_data import load_channel, load_office
from riva_cert.risk.annotation_alignment import (
    REFERENCE, REPEAT, VOTE, candidate_information, fit_evidence, information_precision,
    information_scores, predictive_information,
)
from riva_cert.risk.information_alignment import (
    alignment_scores, brier_gain_parts, expected_brier, paid_residual_risk, robust_gain,
)


CONFIG = Path('configs/information_risk_protocol.json')
METHODS = ('riva', 'random', 'entropy', 'badge', 'bait', 'epig', 'expected_loss', 'robust_eer',
           'dapa', 'paid_residual', 'riva_paid')
FOLLOWUP = ('fixed_reference', 'fixed_repeat', 'adaptive_mix', 'adaptive_eer')
NAMES = ('vote', 'repeat', 'reference')


def outcome_metrics(study, probabilities):
    groups, y = study.outcome, study.outcome_reference
    decision = probabilities >= .5
    brier = groups.reduce((probabilities-y)**2)
    bin_index = np.minimum((probabilities*10).astype(int), 9)
    rows = []
    for i, key in enumerate(groups.names):
        positions = groups.weights[:, i] > 0
        w = groups.weights[:, i]
        positives = w@y
        negatives = 1-positives
        tp, tn = w@(decision & (y == 1)), w@(~decision & (y == 0))
        predicted_positive = w@decision
        f1 = None if positives <= 1e-14 or negatives <= 1e-14 else (
            tp/(predicted_positive+positives) + tn/(2-predicted_positive-positives))
        ece = sum(abs(w@np.where(bin_index == j, probabilities-y, 0)) for j in range(10))
        rows.append(dict(domain=str(key), units=len(np.unique(groups.units[positions])), samples=int(positions.sum()),
                         positive=int(y[positions].sum()), brier=float(brier[i]), ece=float(ece),
                         balanced_accuracy=None if f1 is None else float((tp/positives+tn/negatives)/2),
                         macro_f1=None if f1 is None else float(f1)))
    ba = [r['balanced_accuracy'] for r in rows if r['balanced_accuracy'] is not None]
    f1 = [r['macro_f1'] for r in rows if r['macro_f1'] is not None]
    return dict(worst_brier=float(max(brier)), mean_brier=float(np.mean(brier)),
                balanced_accuracy=None if not ba else float(np.mean(ba)), macro_f1=None if not f1 else float(np.mean(f1)),
                mean_ece=float(np.mean([r['ece'] for r in rows])), domains=rows)


def purchase_scoring(study, rng, count):
    indices = []
    for domain in study.scoring.names:
        d = np.flatnonzero(study.scoring.domains == domain)
        units = np.unique(study.scoring.units[d])
        for unit in rng.choice(units, min(count, len(units)), replace=False):
            indices.append(int(rng.choice(d[study.scoring.units[d] == unit])))
    # Scoring responses enter the correction. No outcome response is read here.
    return np.array(indices, dtype=int), study.score_reference[indices]


def shortlist(study, evidence, rng, count, remaining, followup=(), *, repeat_cost=1):
    candidate_ids, candidate_kinds, prices = [], [], []
    allowed = study.available
    for k in (VOTE, *followup):
        eligible = evidence[allowed, k] < 0
        if k != VOTE:
            eligible &= (evidence[allowed, VOTE] >= 0) & (evidence[allowed, REFERENCE] < 0)
        price = (1, repeat_cost, study.reference_cost)[k]
        if price <= remaining:
            options = allowed[eligible]
            selected = rng.permutation(options)[:count]
            candidate_ids.extend(selected)
            candidate_kinds.extend([k]*len(selected))
            prices.extend([price]*len(selected))
    return np.asarray(candidate_ids, dtype=int), np.asarray(candidate_kinds, dtype=int), np.asarray(prices, dtype=int)


def refit_candidates(features, evidence, model, ids, kinds, known):
    fits = []
    for index, kind in zip(ids, kinds, strict=True):
        pair = []
        for value in (0, 1):
            updated = evidence.copy()
            updated[index, kind] = value
            pair.append(fit_evidence(features, updated, model.mode, known=known, start=model.coefficients))
        fits.append(pair)
    return fits


def planning_scores(features, domains, groups, evidence, model, ids, kinds, costs, methods, rng, audit,
                    known=None, fits=None):
    predicted = expit(groups.features@model.coefficients)
    observation, factors, rates = candidate_information(features, evidence, model, ids, kinds)
    weights = np.stack([1-observation, observation], axis=1)
    probability = expit(features[ids]@model.coefficients)
    values = {}
    if 'random' in methods:
        values['random'] = rng.random(len(ids))
    if 'entropy' in methods:
        p = np.clip(observation, 1e-14, 1-1e-14)
        values['entropy'] = -p*np.log(p)-(1-p)*np.log1p(-p)
    if 'badge' in methods:
        values['badge'] = np.minimum(probability, 1-probability)*np.linalg.norm(features[ids], axis=1)
    if 'dapa' in methods:
        used = (evidence >= 0).any(axis=1)
        coverage = {d: int(np.sum(used & (domains == d))) for d in groups.names}
        most = max(1, *coverage.values())
        need = np.array([1-coverage[d]/most if d in coverage else .5 for d in domains[ids]])
        fidelity = np.ones(len(ids)) if model.mode == 'clean' else np.array([.8, .92, 1.])[kinds]
        values['dapa'] = .4*need+.4*np.minimum(probability, 1-probability)+.2*fidelity
    if set(methods) & {'riva', 'riva_paid', 'bait', 'epig', 'bayes_brier'}:
        precision = information_precision(features, evidence, model)
        if set(methods) & {'riva', 'riva_paid', 'bait'}:
            worst, mean, _ = information_scores(precision, groups, predicted, factors)
            for method in ('riva', 'riva_paid', 'bait'):
                if method in methods:
                    values[method] = mean if method == 'bait' else worst
        if 'epig' in methods:
            values['epig'] = predictive_information(features, groups, model, precision, ids, rates, rng)
        if 'bayes_brier' in methods:
            values['bayes_brier'] = predictive_information(features, groups, model, precision, ids, rates, rng, brier=True)
    if set(methods) & {'expected_loss', 'robust_eer', 'paid_residual'}:
        if fits is None:
            fits = refit_candidates(features, evidence, model, ids, kinds, known)
        coefficients = np.array([[fit.coefficients for fit in pair] for pair in fits])
        hypothetical = expit(coefficients@groups.features.T)
        if 'expected_loss' in methods:
            before = expected_brier(predicted, predicted, groups)
            after = expected_brier(hypothetical, predicted, groups)
            values['expected_loss'] = before.mean()-(after.mean(axis=-1)*weights).sum(axis=-1)
        if 'robust_eer' in methods:
            before = groups.reduce(np.minimum(predicted, 1-predicted))
            after = groups.reduce(np.minimum(hypothetical, 1-hypothetical))
            values['robust_eer'] = robust_gain(before, after, weights)
        if 'paid_residual' in methods:
            before = paid_residual_risk(predicted, predicted, groups, *audit)
            after = paid_residual_risk(hypothetical, predicted, groups, *audit)
            values['paid_residual'] = robust_gain(before, after, weights)
    if 'riva_refit' in methods:
        if fits is None:
            fits = refit_candidates(features, evidence, model, ids, kinds, known)
        values.update(trace_reestimation(groups, model, features, evidence, ids, kinds, weights, fits))
    return {m: v/costs for m,v in values.items()}, weights


def information_trace(group, precision, probability):
    factor = np.linalg.cholesky(precision)
    x = solve_triangular(factor, group.features.T, lower=True).T
    return group.reduce(np.sum(x*x, axis=1)*(probability*(1-probability))**2)


def trace_reestimation(groups, model, features, evidence, ids, kinds, weights, fits, *, controls=False):
    initial = information_precision(features, evidence, model)
    probability = expit(groups.features@model.coefficients)
    before = max(information_trace(groups, initial, probability))
    traces = np.zeros((len(ids),2))
    if controls:
        fitted_precision, fitted_targets = np.empty_like(traces), np.empty_like(traces)
        _, factors, _ = candidate_information(features, evidence, model, ids, kinds)
    for j, (i,k) in enumerate(zip(ids,kinds,strict=True)):
        if controls:
            linearized = initial+np.outer(factors[j],factors[j])
        for v in (0,1):
            updated = evidence.copy()
            updated[i,k] = v
            refit = fits[j][v]
            precision = information_precision(features, updated, refit)
            current = expit(groups.features@refit.coefficients)
            traces[j,v] = max(information_trace(groups,precision,current))
            if controls:
                fitted_precision[j,v] = max(information_trace(groups,precision,probability))
                fitted_targets[j,v] = max(information_trace(groups,linearized,current))
    result = {'riva_refit':before-np.sum(weights*traces,axis=1)}
    if controls:
        result['refit_precision_only'] = before-np.sum(weights*fitted_precision,axis=1)
        result['refit_targets_only'] = before-np.sum(weights*fitted_targets,axis=1)
    return result


def diagnose(study, config, seed, count, known=None, controls=False):
    started = perf_counter()
    x = study.pool.features
    evidence, initial, paid = study.opening(seed, count)
    rng = np.random.default_rng([seed, 66397])
    ids, kinds, costs = shortlist(study, evidence, rng, config['diagnostic_candidates'], 1)
    model = fit_evidence(x, evidence, study.mode, known=known)
    audit = purchase_scoring(study, rng, config['score_draws_per_domain'])
    fits = refit_candidates(x, evidence, model, ids, kinds, known)
    methods = tuple(m for m in METHODS if m not in {'random','riva_paid'})
    scores, weights = planning_scores(x, study.pool.domains, study.scoring, evidence, model,
                                      ids, kinds, costs, methods, rng, audit, known, fits)
    traces = trace_reestimation(study.scoring, model, x, evidence, ids, kinds, weights, fits, controls=controls)
    scores['refit_trace'] = traces.pop('riva_refit')
    scores.update(traces)

    # Planning finishes before the disposable oracle or outcome labels enter the analysis.
    model_stack = np.array([[m.coefficients for m in pair] for pair in fits])
    evaluation = study.outcome
    previous = expit(evaluation.features@model.coefficients)
    predicted = expit(model_stack@evaluation.features.T)
    base = expected_brier(previous, study.outcome_reference, evaluation)
    after = expected_brier(predicted, study.outcome_reference, evaluation)
    gain = base.max()-after.max(axis=2)
    oracle = study.open_pool(len(ids), seed, evidence)
    observed = np.array([oracle.purchase(i, k) for i,k in zip(ids, kinds, strict=True)])
    realized = gain[np.arange(len(ids)), observed]
    simulations = (weights*gain).sum(axis=1)
    expected_domain = (weights[..., None]*after).sum(axis=1)
    switching = (weights*after.max(axis=2)).sum(axis=1)-expected_domain.max(axis=1)
    pair = after[np.arange(len(ids)), observed]
    benefit, movement = brier_gain_parts(previous, predicted[np.arange(len(ids)), observed], study.outcome_reference, evaluation)
    alignment_intervention = {}
    for fraction in (0., .5, 1.):
        risk = expected_brier(previous, previous+fraction*(study.outcome_reference-previous), evaluation)
        changed = risk-fraction*benefit+movement
        deltas = risk.max()-changed.max(axis=1)
        alignment_intervention[str(fraction)] = dict(mean_gain=float(deltas.mean()),
                                                     harmful=int(np.sum(deltas<0)))
    return dict(dataset=study.name, fold=study.provenance['fold'], seed=seed, initial_votes=count,
                initial_cost=initial, initial_purchased=paid,
                scoring_cost=len(audit[0])*study.reference_cost, diagnostic_cost=oracle.spent,
                known_channel=known is not None, baseline=outcome_metrics(study, previous),
                diagnostic_switches=int(np.sum(pair.argmax(axis=1)!=base.argmax())),
                mean_expected_switch_penalty=float(switching.mean()),
                alignment_intervention=alignment_intervention,
                method_alignment={m: alignment_scores(s, realized, config['top_k']) for m,s in scores.items()},
                hypothetical_alignment={m: alignment_scores(s, simulations, config['top_k']) for m,s in scores.items()},
                realized_gains=realized.tolist(), hypothesis_gains=simulations.tolist(),
                risk_alignment=benefit.mean(axis=1).tolist(), risk_movement=movement.mean(axis=1).tolist(),
                squared_coefficient_change=np.sum((model_stack[np.arange(len(ids)), observed]-model.coefficients)**2,
                                                  axis=1).tolist(),
                scores={m:s.tolist() for m,s in scores.items()}, elapsed_ms=(perf_counter()-started)*1000)


def unit_losses(study, probabilities):
    evaluation, y = study.outcome, study.outcome_reference
    loss = (probabilities-y)**2
    result = {}
    for domain in evaluation.names:
        mask = evaluation.domains == domain
        _, inv, count = np.unique(evaluation.units[mask], return_inverse=True, return_counts=True)
        result[str(domain)] = np.bincount(inv, weights=loss[mask])/count
    return result


def adaptive(study, config, seed, method, checkpoint, known=None):
    started = perf_counter()
    x = study.pool.features
    initial_size = config['office_initial'][-1] if study.mode == 'clean' else config['initial_votes'][-1]
    evidence, initial, purchased = study.opening(seed, initial_size)
    rng = np.random.default_rng([93149, seed])
    audit = purchase_scoring(study, rng, config['score_draws_per_domain']) if method in {'paid_residual','riva_paid'} else ([], [])
    audit_cost = len(audit[0])*study.reference_cost
    budget = config['additional_cost']-audit_cost
    oracle = study.open_pool(budget, seed, evidence)
    model, fit_ms = timed(lambda: fit_evidence(x, evidence, study.mode, known=known))
    counts = np.zeros(3, dtype=int)
    p = expit(study.outcome.features@model.coefficients)
    rows = [dict(total=initial, spent=0, fit_ms=fit_ms, choose_ms=0., metrics=outcome_metrics(study, p))]
    if audit_cost:
        rows.append(dict(total=initial+audit_cost, spent=audit_cost, fit_ms=0., choose_ms=0.,
                         kind='score', metrics=rows[0]['metrics']))
    selection = dict(fixed_reference='riva', fixed_repeat='riva', adaptive_mix='riva', adaptive_eer='robust_eer').get(method, method)
    while oracle.spent < budget:
        enter = perf_counter()
        left = budget-oracle.spent
        step_rng = np.random.default_rng([seed, oracle.spent, 71571])
        followup = (REPEAT, REFERENCE) if method in {'adaptive_mix','adaptive_eer'} else ()
        force = {'fixed_repeat': REPEAT, 'fixed_reference': REFERENCE}.get(method)
        if force is not None and oracle.spent in {4, 10}:
            followup = (force,)
        ids, kinds, costs = shortlist(study, evidence, step_rng, config['adaptive_shortlist'], left, followup)
        if force is not None and followup and (kinds == force).any():
            forced = kinds == force
            ids, kinds, costs = ids[forced], kinds[forced], costs[forced]
        scores, _ = planning_scores(x, study.pool.domains, study.scoring, evidence, model,
                                    ids, kinds, costs, (selection,), step_rng, audit, known)
        chosen = int(np.argmax(scores[selection]))
        candidate, kind = ids[chosen], kinds[chosen]
        choose_ms = (perf_counter()-enter)*1000
        evidence[candidate, kind] = oracle.purchase(candidate, kind)
        counts[kind] += 1
        previous_coefficient = model.coefficients
        model, fit_ms = timed(lambda: fit_evidence(x, evidence, study.mode, known=known, start=previous_coefficient))
        p = expit(study.outcome.features@model.coefficients)
        rows.append(dict(total=initial+audit_cost+oracle.spent, spent=audit_cost+oracle.spent,
                         kind=NAMES[kind], price=int(costs[chosen]), fit_ms=fit_ms, choose_ms=choose_ms,
                         metrics=outcome_metrics(study, p)))
    series = [next(row['metrics']['worst_brier'] for row in reversed(rows) if row['spent']<=cost)
              for cost in range(config['additional_cost']+1)]
    area = np.trapezoid(series)/config['additional_cost']
    checkpoint.mkdir(parents=True, exist_ok=True)
    suffix = '-known' if known is not None else ''
    final_path = checkpoint/f'{study.name}-fold{study.provenance["fold"]}-{seed}-{method}{suffix}.npz'
    np.savez(final_path, coefficients=model.coefficients, first=model.first, repeat=model.repeat)
    return dict(dataset=study.name, fold=study.provenance['fold'], seed=seed, method=method,
                known_channel=known is not None, initial_cost=initial, initial_counts=purchased,
                annotation_cost=audit_cost+oracle.spent, paid_scoring_cost=audit_cost,
                purchases={name:int(count) for name,count in zip(NAMES,counts,strict=True)},
                wall_ms=(perf_counter()-started)*1000, parameter_count=len(model.coefficients),
                model_sha256=hashlib.sha256(final_path.read_bytes()).hexdigest(), final_channel=model.first.tolist(),
                records=rows, area=area, final_unit_losses=unit_losses(study, p))


def timed(operation):
    start = perf_counter()
    out = operation()
    return out, (perf_counter()-start)*1000


def paired_effect(units_a, units_b, rng):
    values = [(k, units_a[k], units_b[k]) for k in units_a]
    points = max(np.mean(u) for _,u,_ in values)-max(np.mean(v) for _,_,v in values)
    result = dict(delta_worst=float(points), per_domain={k:float(np.mean(u-v)) for k,u,v in values},
                  sampling_units={k:len(u) for k,u,v in values}, interval=None)
    if all(len(u)>=5 for _,u,v in values):
        aa, bb = [], []
        for _, u, v in values:
            indices = rng.integers(0,len(u),size=(1500,len(u)))
            aa.append(u[indices].mean(axis=1))
            bb.append(v[indices].mean(axis=1))
        result['interval'] = np.quantile(np.max(aa, axis=0)-np.max(bb, axis=0), [.025,.975]).tolist()
    return result


def summarize_effects(trajectories):
    blocks = {}
    for row in trajectories:
        key = row['dataset'], row['fold'], row['seed']
        blocks.setdefault(key,{})[row['method'],row['known_channel']] = row['final_unit_losses']
    rows = []
    comparisons = [(('riva_refit',False),('riva',False)), (('riva_refit',False),('bait',False)),
                   (('paid_residual',False),('riva',False)), (('paid_residual',False),('riva_paid',False)),
                   (('paid_residual',False),('bait',False)), (('dapa',False),('riva',False)),
                   (('fixed_reference',False),('riva',False)), (('fixed_repeat',False),('riva',False)),
                   (('adaptive_mix',False),('riva',False)), (('adaptive_eer',False),('riva',False)),
                   (('riva',True),('riva',False))]
    for (dataset, fold, seed), data in blocks.items():
        for a,b in comparisons:
            if a in data and b in data:
                effect = paired_effect(data[a],data[b],np.random.default_rng([seed,fold,873]))
                if a[0] == 'paid_residual' and b[0] == 'riva' and dataset in {'midog25','camelyon17'}:
                    effect['ordinal_unit_effects'] = {d: (data[a][d]-data[b][d]).tolist() for d in data[a]}
                rows.append(dict(dataset=dataset, fold=fold, seed=seed, method=list(a), comparator=list(b), **effect))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['diagnostic','mechanism','adaptive'], required=True)
    parser.add_argument('--datasets', nargs='+', default=['officehome','camelyon17','cifar10n','midog25'])
    for name in ('version-one','version-two','officehome','sources','output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--checkpoints', type=Path, default=Path('runs/information_risk_models'))
    args = parser.parse_args()
    raw = CONFIG.read_bytes()
    config = json.loads(raw)
    rows, provenance = [], []
    with threadpool_limits(limits=config['threads']):
        for name in args.datasets:
            for fold in (0,1):
                study = load_office(args.officehome, fold) if name == 'officehome' else load_channel(
                    name, args.version_two, args.version_one, args.sources, fold, None, config)
                provenance.append(dict(dataset=name, **study.provenance, pool=len(study.pool.features),
                                       scoring=len(study.scoring.features), outcome=len(study.outcome.features)))
                errors = config['error_rates_simulated']
                known = np.array([errors[0],1-errors[1]]) if name=='camelyon17' else None
                if args.phase in ('diagnostic','mechanism'):
                    budgets = config['office_initial'] if name == 'officehome' else config['initial_votes']
                    for count in budgets:
                        for seed in config['diagnostic_seeds']:
                            rows.append(diagnose(study, config, seed, count, controls=args.phase=='mechanism'))
                            if known is not None:
                                rows.append(diagnose(study, config, seed, count, known))
                else:
                    policies = METHODS + ('bayes_brier','riva_refit') + (FOLLOWUP if name != 'officehome' else ())
                    for seed in config['adaptive_seeds'][fold*2:(fold+1)*2]:
                        for method in policies:
                            rows.append(adaptive(study, config, seed, method, args.checkpoints))
                        if known is not None:
                            rows.append(adaptive(study, config, seed, 'riva', args.checkpoints, known))
                print(f'Completed {args.phase} {name} development fold {fold}', flush=True)
    effects = summarize_effects(rows) if args.phase=='adaptive' else []
    for row in rows:
        row.pop('final_unit_losses', None)
    output = dict(phase=args.phase, cpu=cpu_model(), peak_rss_kib=peak_rss_kib(),
                  config_sha256=hashlib.sha256(raw).hexdigest(), provenance=provenance, records=rows, paired_effects=effects)
    args.output.write_text(json.dumps(output, separators=(',',':'), allow_nan=False)+'\n', encoding='utf-8')
