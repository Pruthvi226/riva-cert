"""Benchmark distinct available actions and certify the archived MIDOG inventory."""

import argparse
import hashlib
from itertools import combinations, islice
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from benchmark_cps_joint_real import DATASETS, evaluate
from benchmark_cps_persistent import timed
from benchmark_cps_support import CONFIG
from benchmark_platform import cpu_model, peak_rss_kib
from check_cps_midog_witness import exact_advantage
from riva_cert.acquisition.inventory_batches import BatchDesign, gram_radius
from riva_cert.prototype import ReplayData


def benchmark(precision, factors, actions, costs, spec):
    targets = np.stack([x.T@x for x in factors])
    design, setup = timed(lambda: BatchDesign(precision, targets, actions, costs))
    rows = []
    for size in spec['ranks']:
        budget = size+int(np.max(costs) > 1)
        if size > len(actions) or sum(sorted(costs)[:size]) > budget:
            continue
        (joint, joint_ms) = timed(lambda: design.joint_domains(size, budget))
        (inventory, inventory_ms) = timed(lambda: design.inventory_domains(size, budget, joint))
        methods = {}
        for name, method in (
            ('exhaustive', lambda: design.exhaustive(size, budget)),
            ('greedy', lambda: design.beam(size, budget, 1)),
            ('beam', lambda: design.beam(size, budget, spec['beam'])),
            ('branch', lambda: design.branch(size, budget)),
            ('joint', lambda: design.exhaustive(size, budget, joint)),
            ('inventory', lambda: design.exhaustive(size, budget, inventory)),
            ('inventory_branch', lambda: design.branch(size, budget, inventory)),
        ):
            value, elapsed = timed(method)
            methods[name] = dict(**value, ms=elapsed)
        dense = methods['exhaustive']
        verified = all(methods[m]['ties'] == dense['ties'] and abs(methods[m]['risk']-dense['risk']) < 1e-10
                       for m in ('branch', 'joint', 'inventory', 'inventory_branch'))
        batch = (row for row in combinations(range(len(costs)), size) if sum(costs[i] for i in row) <= budget)
        error = 0.
        while block := list(islice(batch, 4096)):
            expected = design.scores(block)
            error = max(error, float(np.max(abs(expected-design.scores(block, inventory)))))
        if not verified or error > 1e-10:
            raise ArithmeticError('An exact batch method disagreed with enumeration')
        rows.append(dict(size=size, budget=budget, feasible=dense['evaluated'], methods=methods,
                         scans_agree=True, objective_error=error, joint_domains=len(joint),
                         inventory_domains=len(inventory), joint_ms=joint_ms, inventory_ms=inventory_ms,
                         trace_cap=float(sum(sorted(np.diag(design.gram), reverse=True)[:size])),
                         gram_cap=float(gram_radius(design.gram, costs, size, budget))))
    return dict(actions=len(actions), prices=sorted(set(map(int, costs))), domains=len(targets), setup_ms=setup, rows=rows)


def audit_midog_inventory(design, training, budget, training_cost):
    z = design._query(training)
    partner = design.vectors[design._eligible(budget, training_cost)]
    candidates = np.vstack([np.zeros(len(z)), partner])
    target = 5

    def exhaustive():
        alpha = 1 + z@z
        a = candidates@z/alpha
        denom = 1 + np.sum(candidates*candidates, axis=1) - alpha*a*a
        risk = []
        for f in design.targets:
            z0 = z@f.T
            u0 = candidates@f.T-a[:, None]*z0
            risk.append(np.sum(f*f)-z0@z0/alpha-np.sum(u0*u0, axis=1)/denom)
        return np.stack(risk, axis=1)

    scores, dense_ms = timed(exhaustive)
    keep = [i for i in range(len(design.targets)) if i != target]

    def certificate():
        witnesses = np.asarray(keep)[scores[:, keep].argmax(axis=1)]
        margin = min(-exact_advantage([design.targets[target], design.targets[i]], z, u, 0)
                     for u, i in zip(candidates, witnesses, strict=True))
        return margin, len(set(witnesses))

    (margin, count), proof_ms = timed(certificate)
    if margin <= 0:
        raise ArithmeticError('Archived MIDOG inventory proof failed')
    finite_margin = float(np.max(scores[:, target]-scores[:, keep].max(axis=1)))
    return dict(eligible=len(partner), finite_margin=finite_margin, exact_margin=float(margin),
                covering_domains=count, dense_ms=dense_ms, certificate_ms=dense_ms+proof_ms)


def run(args, spec):
    result = {}
    for dataset in DATASETS:
        def compute(_metadata, precision, factors, training, calibration, _ids, cost, _params):
            left = min(len(calibration), spec['shortlist']//2)
            right = min(len(training), spec['shortlist']-left)
            actions = np.vstack([training[:right], calibration[:left]])
            return benchmark(precision, factors, actions, np.r_[np.ones(right, dtype=int),
                                                                 np.full(left, cost, dtype=int)], spec)

        kwargs = dict(seed_filter=(spec['seed'],), budgets=(spec['fit_budget'],))
        result[dataset] = evaluate(dataset, args.version_two, args.version_one, trajectory_audit=compute, **kwargs)
    result['midog_inventory'] = evaluate('midog25', args.version_two, args.version_one,
                                        geometry_audit=audit_midog_inventory, **kwargs)
    data = ReplayData(args.officehome)
    observed = [data.pool_index[sample] for sample in data.initial]
    labels = np.array(list(data.initial.values()))
    y = labels == np.bincount(labels).argmax()
    x = data.pool_features[observed]
    head = LogisticRegression(C=1, fit_intercept=False, tol=1e-9, max_iter=1000).fit(x, y)
    p = head.predict_proba(x)[:, 1]
    precision = np.eye(x.shape[1])+x.T@((p*(1-p))[:, None]*x)
    factors = []
    for features, _ in data.outcomes.values():
        p = head.predict_proba(features)[:, 1]
        factors.append((p*(1-p))[:, None]*features/np.sqrt(len(features)))
    available = np.setdiff1d(np.arange(len(data.pool)), observed)
    features = data.pool_features[available]
    p = head.predict_proba(features)[:, 1]
    keep = np.argsort(abs(p-.5), kind='stable')[:spec['shortlist']]
    actions = features[keep]*np.sqrt(p[keep]*(1-p[keep]))[:, None]
    result['officehome'] = benchmark(precision, factors, actions, np.ones(len(keep), dtype=int), spec)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('version-one', 'version-two', 'officehome', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    raw = CONFIG.read_bytes()
    config = json.loads(raw)
    with threadpool_limits(limits=config['threads']):
        result = run(args, config['batch'])
    args.output.write_text(json.dumps(dict(config_sha256=hashlib.sha256(raw).hexdigest(), cpu=cpu_model(),
                                      peak_rss_kib=peak_rss_kib(), data=result), separators=(',', ':'),
                                     allow_nan=False)+'\n', encoding='utf-8')
