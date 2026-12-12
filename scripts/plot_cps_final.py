"""Render vector figures from the checked support, inventory and adaptive evidence."""

import json
from statistics import mean, median

import matplotlib.pyplot as plt
import numpy as np

from plot_cps_collective import BLUE, GREEN, GREY, RED, OUT, save


def read(name):
    return json.loads((OUT/name).read_text(encoding='utf-8'))


def validation():
    support = read('cps_final_support.json')['trajectories']
    batch = read('cps_final_batches.json')['data']
    fig, (deletions, runtime, search) = plt.subplots(1, 3, figsize=(13.3, 4.2), layout='constrained')
    for index, shared in enumerate((False, True)):
        rounds = [r for t in support if t['shared'] == shared for r in t['records']]
        methods = ['Uncompressed', 'Target support', 'Contrast support']
        counts = [sum(r['uncompressed'] for r in rounds), sum(r['target']['deleted'] for r in rounds),
                  sum(r['contrast']['deleted'] for r in rounds)]
        deletions.bar(np.arange(3)+(index-.5)*.35, counts, width=.31, color=(BLUE, GREEN)[index],
                      label=('Original', 'Shared component')[index])
    deletions.set(xticks=range(3), xticklabels=methods, ylim=(0, 240), ylabel='Verified deletions',
                  title='Recovery with checked support')
    deletions.tick_params(axis='x', rotation=15)
    deletions.legend(frameon=False, fontsize=8)

    cases = [batch['camelyon17'][0]['audit'], batch['cifar10n'][0]['audit'], batch['midog25'][0]['audit'],
             batch['officehome']]
    final = [r['rows'][-1] for r in cases]
    labels = ['CAMELYON17', 'CIFAR-10N', 'MIDOG', 'OfficeHome']
    for j, method in enumerate(('exhaustive', 'branch', 'inventory_branch')):
        values = [r['methods'][method]['ms'] + (r['joint_ms']+r['inventory_ms'] if j == 2 else 0) for r in final]
        runtime.bar(np.arange(4)+(j-1)*.23, values, width=.21, color=[GREY, BLUE, RED][j],
                    label=['Exhaustive', 'Branch', 'Screened branch'][j])
    runtime.set(xticks=range(4), xticklabels=labels, yscale='log', ylim=(3, 6500),
                title='Size-eight exact runtime', ylabel='Milliseconds')
    runtime.tick_params(axis='x', rotation=18)
    runtime.legend(frameon=False, fontsize=8)

    for j in range(2):
        values = [r['feasible'] if j == 0 else r['methods']['branch']['leaves_scored'] for r in final]
        search.barh(np.arange(4)+(j-.5)*.33, values, height=.3, color=(GREY, BLUE)[j],
                    label=('All feasible', 'Exact branch leaves')[j])
    search.set(yticks=range(4), yticklabels=labels, xscale='log', title='Batch leaves scored', xlabel='Subsets')
    search.invert_yaxis()
    search.legend(frameon=False, fontsize=8, ncol=2, loc='upper center', bbox_to_anchor=(.5, -.16))
    save(fig, 'cps_final_validation.svg')


def adaptive():
    office = read('cps_final_adaptive.json')['trajectories']['officehome']
    budget = read('cps_final_supervised_budget.json')['trajectories']
    fig, (brier, elapsed, deadline) = plt.subplots(1, 3, figsize=(13.5, 4.2), layout='constrained')
    choices = [('exhaustive', 'Exact', BLUE), ('greedy', 'Greedy', GREY), ('random', 'Random', RED),
               ('bait_forward_backward', 'BAIT adaptation', GREEN)]
    for method, label, color in choices:
        if method == 'greedy':
            continue
        cohort = [r['records'] for r in office if r['method'] == method]
        labels = [r['spent'] for r in cohort[0]]
        line = [mean(t[j]['worst_brier'] for t in cohort) for j in range(len(labels))]
        brier.plot(labels, line, marker='o', label='Exact and greedy' if method == 'exhaustive' else label, color=color)
    brier.set(title='OfficeHome budget curves', xlabel='Additional annotations', ylabel='Worst-group Brier')
    brier.legend(frameon=False, fontsize=8)

    for method, label, color in choices:
        cohort = [r['wall_ms'] for r in office if r['method'] == method]
        elapsed.barh(label, median(cohort), color=color)
    elapsed.set(title='Adaptive run time', xlabel='Median milliseconds across four rounds')
    elapsed.invert_yaxis()

    for index, method in enumerate(('cap_dense', 'cap_inventory', 'cap_beam')):
        records = [q for r in budget if r['method'] == method for q in r['records']]
        accepted = [q['deadline']['accepted_ms'] for q in records if q['deadline']['accepted_ms'] is not None]
        deadline.scatter(accepted, [index]*len(accepted), color=(BLUE, RED, GREEN)[index], s=23)
        if len(accepted) != len(records):
            deadline.text(1, index+.23, f'{len(records)-len(accepted)} fallbacks', fontsize=8)
    deadline.axvline(50, linestyle='--', color=GREY)
    deadline.set(yticks=range(3), yticklabels=['Dense', 'Inventory', 'Beam'], xlim=(0, 55), ylim=(-.5, 2.5),
                 title='Last accepted result by deadline', xlabel='Optimizer milliseconds')
    deadline.invert_yaxis()
    save(fig, 'cps_final_adaptive.svg')


if __name__ == '__main__':
    validation()
    adaptive()
