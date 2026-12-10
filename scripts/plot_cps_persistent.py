"""Render perturbation and sequential benchmark evidence as SVG figures."""

import json

import matplotlib.pyplot as plt
import numpy as np

from plot_cps_collective import BLUE, GREEN, GREY, RED, OUT, save


def stress_summary(trajectory):
    totals = []
    for fields in (('dense',), ('chunked',), ('fresh_score', 'fresh_verify'), ('persistent_score', 'persistent_verify')):
        terms = ('geometry', 'whitening', 'candidate_setup') + fields
        totals.append(sum(sum(row['ms'][f] for f in terms) for row in trajectory['rounds']))
    return min(totals[:2]), totals[2], totals[3]


def plot_synthetic(synthetic):
    figure, axes = plt.subplots(2, 3, figsize=(13.2, 7), layout='constrained')
    support, reuse, elapsed, relative, lifetime, fidelity = axes.flat
    eps = np.linspace(0., .8, 121)
    exact = 1/(1+eps)-2/(5-eps)
    outer = 1/(1+eps)-2/(5*(1-eps))
    support.plot(eps, exact, color=GREEN, label='Exact interval')
    support.plot(eps, outer, color=RED, label='Outer interval')
    support.axhline(0, color=GREY, linewidth=.7)
    support.set(title='Strict support improvement', xlabel='Relative precision radius', ylabel='Worst contrast')
    support.legend(frameon=False, fontsize=8)

    scenarios = ['stable', 'fast_drift', 'higher_rank', 'low_target_rank']
    labels = ['Stable', 'Fast drift', 'Rank two', 'Low target rank']
    sets = [[t for t in synthetic['trajectories'] if t['scenario'] == s] for s in scenarios]
    flat = [[r for t in group for r in t['rounds']] for group in sets]
    for j, key in enumerate(('reused', 'expired')):
        reuse.barh(np.arange(len(labels))+(j-.5)*.32, [sum(r['counts'][key] for r in group) for group in flat],
                   height=.3, color=(GREEN, RED)[j], label=key.title())
    reuse.set(yticks=range(4), yticklabels=labels, title='Proof replay and invalidation', xlabel='Proof decisions')
    reuse.invert_yaxis()
    reuse.legend(frameon=False, fontsize=8)

    groups = [[t for t in sets[0] if t['pool_size'] == n] for n in (128, 4096, 32768)]
    times = np.array([np.median(list(map(stress_summary, group)), axis=0) for group in groups])
    for j, (name, color) in enumerate((('Fastest full', GREY), ('Fresh proofs', RED), ('Persistent proofs', GREEN))):
        elapsed.loglog([128, 4096, 32768], times[:, j], 'o-', color=color, label=name)
    elapsed.set(title='Stable trajectory runtime', xlabel='Candidate pool size', ylabel='Median ms across eight rounds')
    elapsed.legend(frameon=False, fontsize=8)

    largest = [np.median([stress_summary(t) for t in group if t['pool_size'] == 32768], axis=0) for group in sets]
    relative.barh(labels, [t[2]/t[0] for t in largest], color=RED)
    relative.axvline(1, color=GREY, linewidth=1, linestyle='--')
    relative.invert_yaxis()
    relative.set(title='Crossover at largest pool', xlabel='Persistent / fastest full runtime')

    for group, name, color in zip(flat, labels, (GREEN, RED, BLUE, GREY), strict=True):
        lifetime.plot(range(8), [sum(r['deleted'] for r in group if r['round'] == step) for step in range(8)],
                      'o-', color=color, label=name)
    lifetime.set(title='Deletion lifetime', xlabel='Round', ylabel='Successful target deletions')
    lifetime.legend(frameon=False, fontsize=8)

    rows = sum(flat, [])
    fidelity.bar(['Whole score vector', 'All optimal ties'],
                 [sum(r['objective_error'] == 0 for r in rows), sum(r['ties_preserved'] for r in rows)], color=[BLUE, GREEN])
    fidelity.set(title='Objective agreement', ylabel='Synthetic rounds', ylim=(0, 320))
    save(figure, 'cps_persist_synthetic.svg')


def plot_real(real):
    figure, axes = plt.subplots(1, 3, figsize=(13.2, 4.0), layout='constrained')
    precision, targets, deletion = axes
    labels = ['CAMELYON17', 'CIFAR-10N', 'MIDOG', 'OfficeHome']
    datasets = [*real['channel'].values(), real['officehome']['records']]
    audits = [[r['audit'] for r in rows if r.get('audit')] for rows in datasets]
    for axis, key, label in ((precision, 'precision_drift', 'Relative operator norm'), (targets, 'target_drift', 'Maximum Gram Frobenius change')):
        axis.boxplot([[r[key] for r in rows if r[key] is not None] for rows in audits], orientation='horizontal',
                     tick_labels=labels, showfliers=True, medianprops=dict(color=BLUE))
        axis.set_xscale('log')
        axis.set(xlabel=label, title='Precision drift' if key == 'precision_drift' else 'Target drift')
        axis.invert_yaxis()
    for j, field in enumerate(('finite_deleted', 'new')):
        deletion.barh(np.arange(4)+(j-.5)*.32, [sum(r[field] for r in rows) for rows in audits], height=.3,
                      color=(BLUE, GREEN)[j], label=('Finite enumeration', 'Rank proof')[j])
    deletion.set(yticks=range(4), yticklabels=labels, title='Real-model deletion checks', xlabel='Successful deletions')
    deletion.invert_yaxis()
    deletion.legend(frameon=False, fontsize=8)
    save(figure, 'cps_persist_real.svg')


if __name__ == '__main__':
    plot_synthetic(json.loads((OUT/'cps_persist_synthetic.json').read_text(encoding='utf-8')))
    plot_real(json.loads((OUT/'cps_persist_real.json').read_text(encoding='utf-8')))
