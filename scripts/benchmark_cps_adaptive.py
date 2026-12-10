"""Run budget-matched adaptive purchases using verified development-only observations."""

import argparse
import hashlib
from itertools import combinations, islice
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit, xlogy
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from benchmark_cps_joint_real import DATASETS, fit_budget, recovered_features
from benchmark_cps_persistent import timed
from benchmark_cps_support import CONFIG
from benchmark_platform import cpu_model, peak_rss_kib
from run_channel_replay import group_targets
from riva_cert.acquisition.inventory_batches import BatchDesign
from riva_cert.models.binary_channel import fit, noisy_rows, precision, predictive_targets
from riva_cert.oracle.replay import ReplayOracle
from riva_cert.prototype import ReplayData


CORE = ('exhaustive', 'joint', 'branch', 'greedy', 'beam', 'random', 'entropy', 'mean_design')
OFFICE = CORE + ('badge', 'bait_forward_backward', 'marginal_epig', 'robust_eer')
CAP_POLICIES = ('cap_dense', 'cap_inventory', 'cap_beam')


def capped_plan(method, design, spec, planning_start, report=None):
    size = spec['batch']
    deadline = planning_start+spec['planning_ms']/1000
    greedy = design.beam(size, size, 1)
    if report is not None:
        report(greedy)
    if method == 'cap_beam':
        beam = design.beam(size, size, spec['beam'])
        return beam if perf_counter() <= deadline else greedy
    domains = None
    if method == 'cap_inventory':
        domains = design.inventory_domains(size, size, design.joint_domains(size, size))
    best, batch, count = greedy['risk'], greedy['ties'][0], greedy['evaluated']
    remaining = combinations(range(design.size), size)
    while perf_counter() < deadline and (block := list(islice(remaining, spec['chunk']))):
        values = design.scores(block, domains)
        count += len(block)
        if perf_counter() > deadline:
            break
        index = int(values.argmin())
        if (values[index], block[index]) < (best, batch):
            best, batch = float(values[index]), block[index]
            if report is not None:
                report(dict(risk=best, ties=[batch], evaluated=count))
    return dict(risk=best, ties=[batch], evaluated=count, active_domains=len(design.targets) if domains is None else len(domains))


def select(method, design, probabilities, rng, size, beam):
    if method == 'exhaustive':
        return design.exhaustive(size, size)
    if method == 'joint':
        return design.exhaustive(size, size, design.joint_domains(size, size))
    if method == 'branch':
        return design.branch(size, size)
    if method in {'greedy', 'beam', 'mean_design'}:
        return design.beam(size, size, beam if method == 'beam' else 1, mean=method == 'mean_design')
    index = (rng.choice(design.size, size, replace=False) if method == 'random' else
             np.argsort(abs(probabilities-.5), kind='stable')[:size])
    return dict(ties=[tuple(sorted(map(int, index)))], evaluated=0)


def logistic(x, y):
    return LogisticRegression(C=1, fit_intercept=False, tol=1e-9, max_iter=1000).fit(x, y)


def badge(features, p, size, rng):
    embedded = features*(p-(p >= .5))[:, None]
    chosen = [int(np.argmax(np.sum(embedded*embedded, axis=1)))]
    dist = np.sum((embedded-embedded[chosen[-1]])**2, axis=1)
    for _ in range(size-1):
        dist[chosen] = 0
        if dist.sum():
            chosen.append(int(rng.choice(len(features), p=dist/dist.sum())))
        else:
            chosen.append(min(set(range(len(features)))-set(chosen)))
        dist = np.minimum(dist, np.sum((embedded-embedded[chosen[-1]])**2, axis=1))
    return chosen


def epig(features, groups, coef, info, size, rng):
    target = np.vstack([x[rng.choice(len(x), min(32, len(x)), replace=False)] for x in groups])
    draws = coef + np.linalg.solve(np.linalg.cholesky(info).T, rng.normal(size=(len(coef), 64))).T
    p, q = expit(features@draws.T), expit(target@draws.T)
    out = np.zeros((len(p), len(q)))
    for train in (p, 1-p):
        for prediction in (q, 1-q):
            joint = train@prediction.T/train.shape[1]
            marginal = train.mean(axis=1)[:, None]*prediction.mean(axis=1)
            out += xlogy(joint, joint/np.maximum(marginal, 1e-300))
    return np.argsort(-out.mean(axis=1), kind='stable')[:size]


def eer(features, groups, train, labels, p, size):
    losses = []
    for candidate, v in zip(features, p, strict=True):
        trials = []
        for value in (False, True):
            head = logistic(np.vstack([train, candidate]), np.r_[labels, value])
            probabilities = [head.predict_proba(g)[:, 1] for g in groups]
            trials.append(max(np.mean(np.minimum(q, 1-q)) for q in probabilities))
        losses.append((1-v)*trials[0]+v*trials[1])
    return np.argsort(losses, kind='stable')[:size]


def office_trajectory(data, spec, seed, method, supervisor=None):
    start = perf_counter()
    size = spec['batch']
    oracle = data.development_oracle(size*spec['rounds'])
    observed = [data.pool_index[sample] for sample in data.initial]
    labels = list(data.initial.values())
    positive = np.bincount(labels).argmax()
    groups = [x for x, _ in data.outcomes.values()]
    rows = []
    for step in range(spec['rounds']):
        x = data.pool_features[observed]
        y = np.asarray(labels) == positive
        head, fit_ms = timed(lambda: logistic(x, y))
        planning_start = perf_counter()
        rng = np.random.default_rng([seed, step])
        order = rng.permutation(len(data.pool))
        paid = set(observed)
        available = np.array([i for i in order if i not in paid])[:spec['shortlist']]
        features = data.pool_features[available]
        p = head.predict_proba(features)[:, 1]

        def geometry():
            old = head.predict_proba(x)[:, 1]
            information = np.eye(x.shape[1])+x.T@((old*(1-old))[:, None]*x)
            grams = []
            for group in groups:
                q = head.predict_proba(group)[:, 1]
                f = (q*(1-q))[:, None]*group/np.sqrt(len(group))
                grams.append(f.T@f)
            return information, grams, features*np.sqrt(p*(1-p))[:, None]

        geometry_ms = 0.
        selected_risk = active_domains = None
        deadline_record = None
        if method in {'random', 'entropy'}:
            ids, compute_ms = timed(lambda: rng.choice(len(features), size, replace=False) if method == 'random'
                                    else np.argsort(abs(p-.5), kind='stable')[:size])
            setup_ms, evaluated = 0., 0
        elif method == 'badge':
            ids, compute_ms = timed(lambda: badge(features, p, size, rng))
            setup_ms, evaluated = 0., 0
        elif method == 'marginal_epig':
            (info, _, _), geometry_ms = timed(geometry)
            ids, compute_ms = timed(lambda: epig(features, groups, head.coef_[0], info, size, rng))
            setup_ms, evaluated = 0., len(features)
        elif method == 'robust_eer':
            ids, compute_ms = timed(lambda: eer(features, groups, x, y, p, size))
            setup_ms, evaluated = 0., 2*len(features)
        elif method == 'bait_forward_backward':
            (info, _, actions), geometry_ms = timed(geometry)
            def bait():
                fisher = actions.T@actions/len(actions)
                design = BatchDesign(info, [fisher], actions, np.ones(len(actions), dtype=int))
                wider = min(2*size, len(actions))
                forward = design.beam(wider, wider, 1)
                initial = forward['ties'][0]
                evaluated = forward['evaluated']
                while len(initial) > size:
                    options = [initial[:i]+initial[i+1:] for i in range(len(initial))]
                    initial = options[int(np.argmin(design.scores(options)))]
                    evaluated += len(options)
                return initial, evaluated

            (ids, evaluated), compute_ms = timed(bait)
            setup_ms = 0.
        else:
            (info, grams, actions), geometry_ms = timed(geometry)
            if supervisor is not None:
                fallback = tuple(sorted(np.argsort(abs(p-.5), kind='stable')[:size].tolist()))
                result, deadline_record = supervisor.plan(method, info, grams, actions, fallback)
                compute_ms, setup_ms = deadline_record['optimizer_ms'], 0.
            else:
                design, setup_ms = timed(lambda: BatchDesign(info, grams, actions, np.ones(len(actions), dtype=int)))
                if method in CAP_POLICIES:
                    result, compute_ms = timed(lambda: capped_plan(method, design, spec, planning_start))
                else:
                    result, compute_ms = timed(lambda: select(method, design, p, rng, size, spec['beam']))
            ids, evaluated = result['ties'][0], result['evaluated']
            selected_risk, active_domains = result.get('risk'), result.get('active_domains')
        planning_wall = (perf_counter()-planning_start)*1000
        selected = available[list(ids)].tolist()
        labels.extend(oracle.purchase(data.pool[i]) for i in selected)
        observed.extend(selected)
        post, validation_fit_ms = timed(lambda: logistic(data.pool_features[observed], np.asarray(labels) == positive))
        briers, outcome_ms = timed(lambda: [float(np.mean((post.predict_proba(g)[:, 1]-y[:, positive])**2))
                                          for g, y in data.outcomes.values()])
        rows.append(dict(round=step, spent=oracle.spent, count=len(available), evaluated=evaluated,
                         brier=briers, worst_brier=max(briers), fit_ms=fit_ms, geometry_ms=geometry_ms,
                         setup_ms=setup_ms, compute_ms=compute_ms, evaluation_ms=validation_fit_ms+outcome_ms,
                         planning_wall_ms=planning_wall, selected_risk=selected_risk, active_domains=active_domains,
                         deadline=deadline_record,
                         choice_hash=hashlib.sha256(','.join(map(str, selected)).encode()).hexdigest()))
    return dict(seed=seed, method=method, records=rows, wall_ms=(perf_counter()-start)*1000)


def channel_source(dataset, data, clean, seed, fit_limit):
    root = data/'runs/cps_development_2026_12_09'/('midog' if dataset == 'midog25' else 'replay')
    archived = json.loads((root/f'{dataset}-{seed}.json').read_text(encoding='utf-8'))
    ids, features, roles, domains, units = recovered_features(dataset, data, clean, archived['provenance'])
    lookup = {key: i for i, key in enumerate(ids)}
    d = archived['dimensions']
    features = features@np.random.default_rng(0).normal(0, d**-.5, (features.shape[1], d))
    features /= np.maximum(np.linalg.norm(features, axis=1, keepdims=True), 1e-12)
    features = np.column_stack([features, np.ones(len(features))])
    pool = np.array([lookup[i] for i in archived['pool_ids']])
    targets = np.array([lookup[i] for i in archived['target_ids']])
    if len(np.intersect1d(pool, targets)) or set(roles[targets]) != {'scoring'}:
        raise ValueError('Unexpected archived scoring roles')
    _, votes, refs, _, spent = fit_budget(archived, fit_limit, features[pool])
    # The record contains only previously purchased votes. Membership may be
    # used to define the stock, and the oracle keeps their values private.
    replay = {str(i): a['value'] for a in archived['results']['pair_dense']['ledger']
              if a['action'] == 'vote' and (i := a['index']) >= 0 and votes[i] < 0 and roles[pool[i]] == 'pool'}
    return features[pool], votes, refs, group_targets(features[targets], domains[targets], units[targets]), replay, spent


def channel_trajectory(data, spec, seed, method):
    start = perf_counter()
    features, initial_votes, refs, groups, recorded, spent = data
    size = spec['batch']
    if len(recorded) < size*spec['rounds']:
        raise ValueError('Archive cannot support the frozen vote budget')
    oracle = ReplayOracle(recorded, size*spec['rounds'])
    inventory = np.array(sorted(int(i) for i in recorded))
    votes = initial_votes.copy()
    rows = []
    for step in range(spec['rounds']):
        purchased = votes >= 0
        params, fit_ms = timed(lambda: fit(features[purchased], votes[purchased], refs[purchased]))
        rng = np.random.default_rng([seed, step])
        members = rng.permutation(inventory[votes[inventory] < 0])[:spec['shortlist']]

        def geometry():
            info = precision(params, features[purchased], votes[purchased], refs[purchased])
            targets = [g.T@g for g in predictive_targets(params, groups)]
            p, actions = noisy_rows(params, features[members])
            return p, BatchDesign(info, targets, actions, np.ones(len(actions), dtype=int))

        diagnostic_ms = 0.
        if method in {'random', 'entropy'}:
            p, prep_ms = timed(lambda: noisy_rows(params, features[members])[0])
            ids, compute_ms = timed(lambda: rng.choice(len(members), size, replace=False) if method == 'random'
                                    else np.argsort(abs(p-.5), kind='stable')[:size])
            (_, design), diagnostic_ms = timed(geometry)
            evaluated = 0
        else:
            (p, design), prep_ms = timed(geometry)
            result, compute_ms = timed(lambda: select(method, design, p, rng, size, spec['beam']))
            ids, evaluated = result['ties'][0], result['evaluated']
        picked = members[list(ids)]
        utility = float(design.scores([ids])[0])
        for i in picked:
            votes[i] = oracle.purchase(str(i))
        rows.append(dict(round=step, total_spent=spent+oracle.spent, shortlist=len(members),
                         evaluated=evaluated, fitted_channel_errors=expit(params[-2:]).tolist(),
                         predicted_objective=utility, fit_ms=fit_ms, preparation_ms=prep_ms, compute_ms=compute_ms,
                         diagnostic_ms=diagnostic_ms,
                         choice_hash=hashlib.sha256(','.join(map(str, picked)).encode()).hexdigest()))
    paid = votes >= 0
    _, final_fit_ms = timed(lambda: fit(features[paid], votes[paid], refs[paid]))
    return dict(seed=seed, method=method, inventory=len(inventory), records=rows, final_fit_ms=final_fit_ms,
                wall_ms=(perf_counter()-start)*1000)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('version-one', 'version-two', 'officehome', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    raw = CONFIG.read_bytes()
    config = json.loads(raw)
    spec = config['adaptive']
    with threadpool_limits(limits=config['threads']):
        office, office_load_ms = timed(lambda: ReplayData(args.officehome))
        result = {'officehome': [office_trajectory(office, spec, seed, method) for seed in spec['seeds'] for method in OFFICE]}
        for dataset in DATASETS:
            source = channel_source(dataset, args.version_two, args.version_one, config['batch']['seed'],
                                    config['batch']['fit_budget'])
            result[dataset] = [channel_trajectory(source, spec, seed, method) for seed in spec['seeds'] for method in CORE]
    for dataset, rows in result.items():
        for seed in spec['seeds']:
            exact = [r for r in rows if r['seed'] == seed and r['method'] in {'exhaustive', 'joint', 'branch'}]
            choices = {tuple(q['choice_hash'] for q in r['records']) for r in exact}
            if len(choices) != 1:
                raise ArithmeticError(f'Exact methods disagree on adaptive choices for {dataset}, {seed}')
    args.output.write_text(json.dumps(dict(config_sha256=hashlib.sha256(raw).hexdigest(), cpu=cpu_model(),
                                      peak_rss_kib=peak_rss_kib(), office_load_ms=office_load_ms,
                                      trajectories=result), separators=(',', ':'), allow_nan=False)+'\n', encoding='utf-8')
