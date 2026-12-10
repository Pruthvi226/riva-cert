"""Check observed alignment with RIVA's original joint binary-channel head."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit
from threadpoolctl import threadpool_limits

from benchmark_information_risk import CONFIG, shortlist
from information_risk_data import load_channel
from riva_cert.acquisition.partners import PartnerDesign
from riva_cert.models.binary_channel import fit, noisy_rows, precision, predictive_targets
from riva_cert.risk.information_alignment import alignment_scores, expected_brier


def target_groups(groups):
    rows = []
    for i in range(len(groups.names)):
        selected = groups.weights[:, i] > 0
        rows.append((groups.features[selected],groups.weights[selected,i]))
    return rows


def trace(matrix, targets):
    factor = np.linalg.cholesky(matrix)
    return max(float(np.sum(solve_triangular(factor, t.T, lower=True)**2)) for t in targets)


def evaluate(study, cfg, seed, count):
    start = perf_counter()
    # Native RIVA models only the first vote and subsequent panel reference.
    evidence, spent, _ = study.opening(seed,count,buy_repeat=False)
    x = study.pool.features
    votes, _, refs = evidence.T
    selected = votes >= 0
    ids, kinds, _ = shortlist(study, evidence, np.random.default_rng([seed,66397]), cfg['diagnostic_candidates'], 1)
    groups = target_groups(study.scoring)
    model = fit(x[selected], votes[selected], refs[selected])
    weights, candidates = noisy_rows(model, x[ids])
    matrix = precision(model, x[selected], votes[selected], refs[selected])
    targets = predictive_targets(model, groups)
    design = PartnerDesign(matrix, targets, candidates, np.ones(len(ids)))
    information = max(design.prior)-design.residuals(np.zeros(len(matrix)),np.arange(len(ids)))
    baseline = expected_brier(expit(study.outcome.features@model[:-2]),study.outcome_reference,study.outcome).max()
    gains = np.zeros((len(ids),2))
    refit = np.zeros_like(gains)
    for j,i in enumerate(ids):
        available = np.append(np.flatnonzero(selected),i)
        for response in (0,1):
            y = np.append(votes[selected],response)
            known = refs[available]
            updated = fit(x[available],y,known,model)
            future = expit(study.outcome.features@updated[:-2])
            gains[j,response] = baseline-expected_brier(future,study.outcome_reference,study.outcome).max()
            refit[j,response] = trace(precision(updated,x[available],y,known),predictive_targets(updated,groups))
    proposed = trace(matrix,targets)-np.sum(refit*np.stack([1-weights,weights],axis=1),axis=1)
    oracle = study.open_pool(len(ids),seed,evidence)
    observed = [oracle.purchase(i,k) for i,k in zip(ids,kinds,strict=True)]
    realized = gains[np.arange(len(ids)),observed]
    expected = (1-weights)*gains[:,0]+weights*gains[:,1]
    methods = {'riva_native':information,'native_refit':proposed}
    return dict(dataset=study.name,fold=study.provenance['fold'],seed=seed,initial_votes=count,
                initial_cost=spent,candidates=len(ids),
                realized={m:alignment_scores(s,realized,cfg['top_k']) for m,s in methods.items()},
                expected={m:alignment_scores(s,expected,cfg['top_k']) for m,s in methods.items()},
                elapsed_ms=(perf_counter()-start)*1000)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('version-one','version-two','sources','output'):
        parser.add_argument(f'--{name}',type=Path,required=True)
    args = parser.parse_args()
    raw = CONFIG.read_bytes()
    cfg = json.loads(raw)
    record, failures = [], []
    with threadpool_limits(limits=cfg['threads']):
        for dataset in ('camelyon17','cifar10n','midog25'):
            for fold in (0,1):
                study = load_channel(dataset,args.version_two,args.version_one,args.sources,fold,None,cfg)
                for count in cfg['initial_votes']:
                    for seed in cfg['diagnostic_seeds']:
                        try:
                            record.append(evaluate(study,cfg,seed,count))
                        except ArithmeticError as exc:
                            failures.append(dict(dataset=dataset,fold=fold,seed=seed,count=count,error=str(exc)))
            print(f'Completed native-head sensitivity for {dataset}',flush=True)
    result = dict(config_sha256=hashlib.sha256(raw).hexdigest(),records=record,failures=failures)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
