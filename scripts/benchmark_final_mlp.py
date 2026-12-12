"""Run a matched nonlinear-head sensitivity study on frozen development features."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from benchmark_final_development import CONFIG, full_metrics
from benchmark_information_risk import shortlist
from benchmark_platform import cpu_model, peak_rss_kib
from information_risk_data import load_channel, load_office
from riva_cert.risk.annotation_alignment import fit_evidence, likelihood
from riva_cert.risk.information_alignment import expected_brier


def logits(features, params, width):
    input_weights = params[:features.shape[1]*width].reshape(features.shape[1], width)
    hidden = np.tanh(features@input_weights)
    return hidden@params[-width-1:-1]+params[-1], hidden


def fit(features, evidence, mode, config, start):
    used = (evidence >= 0).any(axis=1)
    x = features[used]
    if mode == 'clean':
        positive = evidence[used, 0]
        emission = (positive[:, None] == np.arange(2)).astype(float)
        rates = np.array([0., 1.])
    else:
        channel = fit_evidence(features, evidence, mode)
        rates = channel.first
        emission = likelihood(evidence[used], rates, channel.repeat, mode)
    width = config['width']
    ridge = config['ridge']

    def loss(params):
        g, hidden = logits(x, params, width)
        p = expit(g)
        den = np.maximum((1-p)*emission[:, 0]+p*emission[:, 1], 1e-300)
        diff = p-p*emission[:, 1]/den
        chain = (diff[:, None]*params[-width-1:-1])*(1-hidden**2)
        gradient = np.r_[(x.T@chain).ravel(), hidden.T@diff, diff.sum()]
        return -np.log(den).sum()+ridge/2*(params@params), gradient+ridge*params

    result = minimize(loss, start, jac=True, method='L-BFGS-B',
                      options={k: config[k] for k in ('maxiter', 'ftol', 'gtol')})
    if not result.success:
        raise ArithmeticError(result.message)
    return result.x, rates, result.nit


def replay(study, spec, seed, opening, method, checkpoint_dir):
    rng = np.random.default_rng([seed, 91943])
    x = study.pool.features
    config = spec['mlp']
    width = config['width']
    initial = rng.normal(0, .2, x.shape[1]*width+width+1)
    evidence, opening_cost, opening_counts = study.opening(seed, opening)
    oracle = study.open_pool(18, seed, evidence)
    before = perf_counter()
    params, rates, iterations = fit(x, evidence, study.mode, config, initial)
    initial_ms = 1000*(perf_counter()-before)
    ledger = []
    for spent in range(18):
        tick = perf_counter()
        rng = np.random.default_rng([seed, spent, 92029])
        ids, _, _ = shortlist(study, evidence, rng, spec['shortlist_per_action'], 18-spent)
        probability = expit(logits(x[ids], params, width)[0])
        response = rates[0]+(rates[1]-rates[0])*probability
        if method == 'random':
            score = rng.random(len(ids))
        elif method == 'margin':
            score = np.minimum(response, 1-response)
        else:
            baseline = expit(logits(study.scoring.features, params, width)[0])
            terminal = []
            for index in ids:
                branches = []
                for value in (0, 1):
                    hypothesis = evidence.copy()
                    hypothesis[index, 0] = value
                    hypothetical, _, _ = fit(x, hypothesis, study.mode, config, params)
                    p = expit(logits(study.scoring.features, hypothetical, width)[0])
                    branches.append(max(expected_brier(p, baseline, study.scoring)))
                terminal.append(branches)
            score = -np.sum(np.array(terminal)*np.stack([1-response, response], axis=1), axis=1)
        acquisition_ms = 1000*(perf_counter()-tick)
        index = int(ids[np.argmax(score)])
        evidence[index, 0] = oracle.purchase(index, 0)
        tick = perf_counter()
        params, rates, nit = fit(x, evidence, study.mode, config, params)
        ledger.append(dict(spent=oracle.spent, acquisition_ms=acquisition_ms,
                           fit_ms=1000*(perf_counter()-tick), solver_iterations=nit))
    path = checkpoint_dir/f'{study.name}-{study.provenance["fold"]}-{seed}-{method}.npz'
    np.savez(path, coefficients=params, first=rates)
    outcome = expit(logits(study.outcome.features, params, width)[0])
    return dict(dataset=study.name, fold=study.provenance['fold'], seed=seed, method=method, parameters=len(params),
                opening=opening, opening_cost=opening_cost, opening_counts=opening_counts, initial_ms=initial_ms,
                initial_iterations=iterations, ledger=ledger, metrics=full_metrics(study, outcome),
                checkpoint=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('version-one', 'version-two', 'officehome', 'sources', 'output', 'checkpoints'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    raw = CONFIG.read_bytes()
    spec = json.loads(raw)
    args.checkpoints.mkdir(exist_ok=True, parents=True)
    records = []
    with threadpool_limits(limits=spec['thread_limit']):
        for dataset in ('officehome', 'midog25'):
            for fold, seeds in enumerate(spec['seeds_by_role']):
                study = (load_office(args.officehome, fold) if dataset == 'officehome' else
                         load_channel(dataset, args.version_two, args.version_one, args.sources, fold, None, spec))
                opening = spec['office_initial' if study.mode == 'clean' else 'initial_votes'][-1]
                for seed in seeds:
                    for method in spec['additional_arms']['architecture']:
                        records.append(replay(study, spec, seed, opening, method, args.checkpoints))
                    print(f'{dataset} MLP role {fold} seed {seed}', flush=True)
    result = dict(protocol_sha256=hashlib.sha256(raw).hexdigest(), cpu=cpu_model(), peak_rss_kib=peak_rss_kib(), records=records)
    args.output.write_text(json.dumps(result, allow_nan=False, separators=(',', ':'))+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
