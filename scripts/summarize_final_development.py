"""Validate completed replay ledgers and build publication tables without retraining."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np
from scipy.stats import permutation_test

from benchmark_final_development import CONFIG


def paired_interval(a, b, seed, n):
    if min(map(len, a.values())) < 5:
        return None
    rng = np.random.default_rng(seed)
    ranks = {d: rng.integers(0, len(a[d]), (n, len(a[d]))) for d in a}
    aa = np.stack([np.asarray(a[d])[i].mean(axis=1) for d, i in ranks.items()])
    bb = np.stack([np.asarray(b[d])[i].mean(axis=1) for d, i in ranks.items()])
    return np.quantile(aa.max(axis=0)-bb.max(axis=0), [.025, .975]).tolist()


def summarize(source, config):
    summary, paired, groups = [], [], {}
    records = source['records']
    for row in records:
        for budget in row['endpoints']:
            key = row['opening'], int(budget), row['method']
            groups.setdefault(key, []).append(row)
        spent = row['scoring_cost']
        for purchase in row['ledger']:
            spent += purchase['cost']
            if spent != purchase['spent']:
                raise ValueError('Corrupt budget ledger')
        if spent != max(map(int, row['endpoints'])) or len(row['worst_brier_by_cost']) != spent+1:
            raise ValueError('Missing trajectory cost or outcome')
    for (opening, budget, method), rows in sorted(groups.items()):
        endpoints = [r['endpoints'][str(budget)] for r in rows]
        key = dict(dataset=source['dataset'], arm=source['arm'], opening=opening, budget=budget, method=method)
        results = {}
        for metric in sorted(endpoints[0]['metrics'].keys()-{'domains'}):
            values = [e['metrics'][metric] for e in endpoints if e['metrics'][metric] is not None]
            results[metric] = mean(values) if values else None
        risks = [e['metrics']['worst_brier'] for e in endpoints]
        ledgers = [[p for p in r['ledger'] if p['spent'] <= budget] for r in rows]
        summary.append(key | results | dict(n=len(rows), median_brier=median(risks), sd_brier=stdev(risks),
                       area=mean(e['area'] for e in endpoints), scoring_cost=mean(r['scoring_cost'] for r in rows),
                       acquisition_ms=median(sum(p['acquisition_ms'] for p in ledger) for ledger in ledgers),
                       fit_ms=median(r['initial_fit_ms']+sum(p['fit_ms'] for p in ledger)
                                     for r, ledger in zip(rows, ledgers, strict=True)),
                       **{kind+'_units': mean(sum(p['cost'] for p in ledger if p['kind'] == kind) for ledger in ledgers)
                          for kind in ('vote', 'repeat', 'reference')}))
        if source['arm'] != 'core' or method != 'brier_two' or budget != 36:
            continue
        for control in ('brier_one', 'adaptive_info'):
            comparator = {r['seed']: r for r in groups[opening, budget, control]}
            differences, intervals = [], []
            for row, endpoint in zip(rows, endpoints, strict=True):
                other = comparator[row['seed']]['endpoints'][str(budget)]
                differences.append(endpoint['metrics']['worst_brier']-other['metrics']['worst_brier'])
                intervals.append(paired_interval(endpoint['unit_loss'], other['unit_loss'], row['seed'],
                                                 config['bootstrap_replicates']))
            p = permutation_test((np.asarray(differences),), np.mean, permutation_type='samples',
                                 n_resamples=np.inf, alternative='two-sided').pvalue
            sd = stdev(differences)
            baseline = mean(r['endpoints'][str(budget)]['metrics']['worst_brier'] for r in comparator.values())
            paired.append(key | dict(comparator=control, seeds=[r['seed'] for r in rows],
                          differences=differences, conditional_intervals=intervals, mean_delta=mean(differences),
                          sd_delta=sd, paired_dz=mean(differences)/sd if sd else None,
                          relative_improvement=-mean(differences)/baseline, exploratory_sign_flip_p=float(p)))
    return summary, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    raw = CONFIG.read_bytes()
    config = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    sources, rows, pairs = [], [], []
    expected = {(cohort, 'core') for cohort in ('officehome', 'camelyon17', 'cifar10n', 'midog25')}
    expected |= {(cohort, arm) for cohort in ('camelyon17', 'midog25') for arm in ('paid', 'price')}
    expected |= {(cohort, 'relabeling') for cohort in ('cifar10n', 'midog25')}
    args.output.mkdir(parents=True, exist_ok=True)
    raw_dir = args.output/'trajectories'
    raw_dir.mkdir(exist_ok=True)
    checkpoints = []
    for path in sorted(args.results.glob('*.json')):
        content = path.read_bytes()
        data = json.loads(content)
        if data['protocol_sha256'] != digest:
            raise ValueError(f'Unexpected protocol for {path}')
        if path.name == 'mlp.json':
            for record in data['records']:
                filename = record['checkpoint']
                checkpoint = args.results/'models'/'mlp'/filename
                if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != record['sha256']:
                    raise ValueError(f'Invalid checkpoint {filename}')
                checkpoints.append(dict(arm='mlp', filename=filename, sha256=record['sha256']))
            (args.output/'final_mlp.json').write_bytes(content)
            continue
        expected.remove((data['dataset'], data['arm']))
        for record in data['records']:
            for endpoint in record['endpoints'].values():
                checkpoint = args.results/'models'/path.stem/endpoint['checkpoint']
                if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != endpoint['sha256']:
                    raise ValueError(f'Invalid checkpoint {checkpoint.name}')
                checkpoints.append(dict(arm=path.stem, filename=checkpoint.name, sha256=endpoint['sha256']))
        cs, ps = summarize(data, config)
        archive = gzip.compress(content, mtime=0)
        (raw_dir/(path.name+'.gz')).write_bytes(archive)
        sources.append(dict(file=path.name, sha256=hashlib.sha256(content).hexdigest(),
                            archive_sha256=hashlib.sha256(archive).hexdigest(),
                            cpu=data['cpu'], peak_rss_kib=data['peak_rss_kib'], runs=len(data['records']),
                            provenance=data['provenance']))
        rows.extend(cs)
        pairs.extend(ps)
    if expected or len(checkpoints) != 984:
        raise ValueError(f'Incomplete benchmark data. Missing runs: {sorted(expected)}. Checkpoints: {len(checkpoints)}')
    running = 0.
    for i, row in enumerate(sorted(pairs, key=lambda r: r['exploratory_sign_flip_p'])):
        running = max(running, min(1., (len(pairs)-i)*row['exploratory_sign_flip_p']))
        row['exploratory_holm_p'] = running
    with (args.output/'final_development_metrics.csv').open('w', encoding='utf-8', newline='') as output:
        keys = list(rows[0].keys())
        writer = csv.DictWriter(output, fieldnames=keys, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    result = dict(protocol_sha256=digest, sources=sources, paired=pairs)
    (args.output/'final_development_summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    (args.output/'checkpoint_hashes.json').write_text(json.dumps(checkpoints, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
