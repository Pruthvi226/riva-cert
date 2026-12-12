"""Build the publication figures and LaTeX tables from verified results."""

import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


PAPER = Path('paper/overleaf')
EVIDENCE = Path('docs/evidence/final_release')
DATASETS = dict(officehome='OfficeHome', camelyon17='CAMELYON17', cifar10n='CIFAR-10N', midog25='MIDOG 2025')
METHODS = dict(riva='Local RIVA', random='Random', margin='Margin', bald='Laplace BALD',
               eer_mean='Mean EER', domain_uncertainty='Domain uncertainty', adaptive_info='Adaptive information',
               brier_one='One-step Brier', brier_two='Two-step Brier', brier_two_paid='Paid two-step Brier',
               audit_spend_riva='Scoring-spend RIVA', fixed_reference='Fixed references',
               repeat_first='Repeat priority', activelab='Adapted ActiveLab')
COLORS = dict(riva='#3f688e', random='#727782', bald='#5c619d', adaptive_info='#187b66',
              brier_one='#b74336', brier_two='#a76c22', activelab='#586022')


def write_table(name, caption, headers, data):
    line_end = r'\\'+'\n'
    body = ''.join(' & '.join(map(str, row))+line_end for row in data)
    spec = '@{}l'+'r'*(len(headers)-1)+'@{}'
    (PAPER/'tables'/f'{name}.tex').write_text(
        '\\begin{table}[!htbp]\\centering\\small\n'
        f'\\caption{{{caption}}}\\label{{tab:{name}}}\n'
        f'\\begin{{tabular}}{{{spec}}}\\toprule\n'
        +' & '.join(headers)+line_end+'\\midrule\n'+body
        +'\\bottomrule\\end{tabular}\n\\end{table}\n', encoding='utf-8',
    )


def save(figure, name):
    figure.savefig(PAPER/'figures'/f'{name}.pdf', metadata={'CreationDate': None, 'ModDate': None}, bbox_inches='tight')
    figure.savefig(EVIDENCE/f'{name}.png', dpi=250, bbox_inches='tight')
    plt.close(figure)


def performance(rows):
    methods = ('riva', 'random', 'bald', 'adaptive_info', 'brier_one', 'brier_two')
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.3), layout='constrained')
    for ax, (key, country) in zip(axes.flat, DATASETS.items(), strict=True):
        for method in methods:
            values = sorted((int(r['budget']), float(r['worst_brier'])) for r in rows
                            if r['arm'] == 'core' and r['dataset'] == key and r['method'] == method
                            and int(r['opening']) == (94 if key == 'officehome' else 64))
            x, y = zip(*values, strict=True)
            ax.plot(x, y, '-o', label=METHODS[method], color=COLORS[method], markersize=3)
        ax.set(title=country, xlabel='Additional annotation units', ylabel='Mean worst-domain Brier', xticks=(18, 36, 72))
        ax.grid(axis='y', alpha=.22)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside lower center', ncols=3, frameon=False)
    save(fig, 'release_learning')


def costs(endpoint):
    pairs = [(key, m) for key in ('camelyon17', 'midog25') for m in ('adaptive_info', 'brier_one', 'brier_two')]
    fig, (allocation, select) = plt.subplots(1, 2, figsize=(9, 4.3), layout='constrained')
    labels = [f'{DATASETS[key]} · {METHODS[m]}' for key, m in pairs]
    y = np.arange(len(pairs))
    left = np.zeros(len(pairs))
    for key, legend, color in [('vote_units', 'First responses', '#3f688e'),
                                ('repeat_units', 'Repeat responses', '#aa702b'),
                                ('reference_units', 'References', '#187b66')]:
        values = np.array([float(endpoint[k, m][key]) for k, m in pairs])
        allocation.barh(y, values, left=left, label=legend, color=color)
        left += values
    allocation.set(yticks=y, yticklabels=labels, xlabel='Mean annotation units', title='How each policy spent 36 units')
    allocation.invert_yaxis()
    allocation.legend(loc='upper center', bbox_to_anchor=(.5, -.15), frameon=False, fontsize=8)
    select.barh(y, [float(endpoint[k, m]['acquisition_ms']) for k, m in pairs],
                color=[COLORS[m] for _, m in pairs])
    select.set(yticks=y, yticklabels=[], xlabel='Median total scoring time (ms)', title='Acquisition computation', xscale='log')
    select.invert_yaxis()
    save(fig, 'release_allocation')


def predictive_panels(endpoint):
    methods = ('riva', 'random', 'bald', 'adaptive_info', 'brier_one', 'brier_two')
    metrics = [('worst_brier', 'Worst-domain Brier'), ('balanced_accuracy', 'Balanced accuracy'),
               ('macro_f1', 'Macro-F1'), ('mean_brier', 'Mean-domain Brier')]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.8), layout='constrained')
    slots = np.arange(len(DATASETS))
    for ax, (metric, title) in zip(axes.flat, metrics, strict=True):
        for i, m in enumerate(methods):
            values = [float(endpoint[d,m][metric]) for d in DATASETS]
            ax.bar(slots+.13*(i-2.5), values, width=.125, color=COLORS[m], label=METHODS[m])
        ax.set(title=title, xticks=slots, xticklabels=DATASETS.values())
        ax.grid(axis='y', alpha=.25)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside lower center', ncols=3, frameon=False)
    save(fig, 'release_predictive_metrics')


def strata(summary):
    fig, (use, peak) = plt.subplots(1, 2, figsize=(9, 4.2), layout='constrained')
    core = {r['file'].split('-')[0]: r for r in summary['sources'] if r['file'].endswith('-core.json')}
    index = np.arange(len(DATASETS))
    offset = np.zeros(len(DATASETS))
    for role, color in [('pool','#3f688e'), ('scoring','#aa702b'), ('outcome','#187b66')]:
        counts = np.array([core[d]['provenance'][0][role] for d in DATASETS])
        use.barh(index, counts, left=offset, label=role.title(), color=color)
        offset += counts
    use.invert_yaxis()
    use.set(title='Development role assignment 1', xlabel='Feature rows', yticks=index, yticklabels=DATASETS.values())
    use.legend(loc='upper center', bbox_to_anchor=(.5, -.15), ncols=3, frameon=False, fontsize=8)
    peak.barh(index, [core[d]['peak_rss_kib']/1024 for d in DATASETS], color='#556f85')
    peak.set(title='Core replay process peak', xlabel='Peak resident memory (MiB)', yticks=index, yticklabels=[])
    peak.invert_yaxis()
    save(fig, 'release_roles_memory')


def predictive_panels(endpoint):
    methods = ('riva', 'random', 'bald', 'adaptive_info', 'brier_one', 'brier_two')
    metrics = [('worst_brier', 'Worst-domain Brier'), ('balanced_accuracy', 'Balanced accuracy'),
               ('macro_f1', 'Macro-F1'), ('mean_brier', 'Mean-domain Brier')]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.8), layout='constrained')
    slots = np.arange(len(DATASETS))
    for ax, (metric, title) in zip(axes.flat, metrics, strict=True):
        for i, m in enumerate(methods):
            values = [float(endpoint[d,m][metric]) for d in DATASETS]
            ax.bar(slots+.13*(i-2.5), values, width=.125, color=COLORS[m], label=METHODS[m])
        ax.set(title=title, xticks=slots, xticklabels=DATASETS.values())
        ax.grid(axis='y', alpha=.25)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='outside lower center', ncols=3, frameon=False)
    save(fig, 'release_predictive_metrics')


def strata(summary):
    fig, (use, peak) = plt.subplots(1, 2, figsize=(9, 4.2), layout='constrained')
    core = {r['file'].split('-')[0]: r for r in summary['sources'] if r['file'].endswith('-core.json')}
    index = np.arange(len(DATASETS))
    offset = np.zeros(len(DATASETS))
    for role, color in [('pool','#3f688e'), ('scoring','#aa702b'), ('outcome','#187b66')]:
        counts = np.array([core[d]['provenance'][0][role] for d in DATASETS])
        use.barh(index, counts, left=offset, label=role.title(), color=color)
        offset += counts
    use.invert_yaxis()
    use.set(title='Development role assignment 1', xlabel='Feature rows', yticks=index, yticklabels=DATASETS.values())
    use.legend(loc='upper center', bbox_to_anchor=(.5, -.15), ncols=3, frameon=False, fontsize=8)
    peak.barh(index, [core[d]['peak_rss_kib']/1024 for d in DATASETS], color='#556f85')
    peak.set(title='Core replay process peak', xlabel='Peak resident memory (MiB)', yticks=index, yticklabels=[])
    peak.invert_yaxis()
    save(fig, 'release_roles_memory')


def main():
    with (EVIDENCE/'final_development_metrics.csv').open(newline='', encoding='utf-8') as stream:
        rows = list(csv.DictReader(stream))
    summary = json.loads((EVIDENCE/'final_development_summary.json').read_text(encoding='utf-8'))
    endpoint = {(r['dataset'], r['method']): r for r in rows
                if r['arm'] in ('core', 'relabeling') and int(r['budget']) == 36
                and int(r['opening']) == (94 if r['dataset'] == 'officehome' else 64)}
    for metric, caption in [('worst_brier', 'Worst-domain Brier after 36 added units at the larger opening.'),
                            ('mean_brier', 'Mean-domain Brier after 36 added units at the larger opening.'),
                            ('balanced_accuracy', 'Domain-macro balanced accuracy after 36 added units.'),
                            ('macro_f1', 'Domain-macro F1 after 36 added units.'),
                            ('area', 'Normalized area under the worst-domain Brier curve through 36 added units.')]:
        methods = [m for m in METHODS if any((d, m) in endpoint for d in DATASETS)]
        write_table('release_'+metric, caption, ['Policy', *DATASETS.values()],
                    [[METHODS[m], *[f'{float(endpoint[d,m][metric]):.5f}' if (d,m) in endpoint else '--'
                                    for d in DATASETS]] for m in methods])
    write_table('release_compute', 'Median total scoring and real refitting time through 36 units (ms).',
                ['Cohort / policy', 'Scoring', 'Fitting'],
                [[f'{DATASETS[d]} / {METHODS[m]}', f'{float(endpoint[d,m]["acquisition_ms"]):.1f}',
                  f'{float(endpoint[d,m]["fit_ms"]):.1f}'] for d in DATASETS for m in ('adaptive_info','brier_one','brier_two')])
    pairs = [r for r in summary['paired'] if r['comparator'] == 'brier_one']
    write_table('release_paired', 'Fixed 36-unit endpoint. Differences are two-step minus one-step Brier.',
                ['Cohort', 'Opening', 'Seed 1', 'Seed 2', 'Seed 3', 'Seed 4', 'Mean'],
                [[DATASETS[r['dataset']], r['opening'], *[f'{v:+.5f}' for v in r['differences']],
                  f'{r["mean_delta"]:+.5f}'] for r in pairs])
    mlp = json.loads((EVIDENCE/'final_mlp.json').read_text(encoding='utf-8'))
    data = []
    for d in ('officehome', 'midog25'):
        for m in ('random', 'margin', 'brier_one'):
            subset = [r['metrics'] for r in mlp['records'] if r['dataset'] == d and r['method'] == m]
            data.append([DATASETS[d], METHODS[m], *[f'{mean(r[k] for r in subset):.5f}'
                         for k in ('worst_brier', 'balanced_accuracy', 'macro_f1')]])
    write_table('release_mlp', 'Nonlinear head replay at 18 added units, first votes only.',
                ['Cohort', 'Policy', 'Worst Brier', 'Balanced acc.', 'Macro-F1'], data)
    performance(rows)
    costs(endpoint)
    predictive_panels(endpoint)
    strata(summary)
    predictive_panels(endpoint)
    strata(summary)


if __name__ == '__main__':
    main()
