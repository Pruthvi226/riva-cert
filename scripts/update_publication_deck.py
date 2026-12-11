"""Update the supplied 18-slide native deck without rewriting its master or theme."""

import argparse
import csv
import re
from pathlib import Path
from xml.sax.saxutils import escape, unescape
from zipfile import ZipFile


RUN_TEXT = re.compile(r'(<a:t(?: [^>]*)?>)(.*?)(</a:t>)', re.DOTALL)
ROWS = ('officehome', 'camelyon17', 'cifar10n', 'midog25')
METHODS = ('adaptive_info', 'brier_one', 'brier_two')


def update_text(source, updates):
    count = 0
    changed = set()

    def replace(match):
        nonlocal count
        index = count
        count += 1
        if index not in updates:
            return match[0]
        old, new = updates[index]
        if unescape(match[2]) != old:
            raise ValueError(f'Unexpected source run at {index}: {match[2]!r}')
        changed.add(index)
        return match[1]+escape(new)+match[3]

    result = RUN_TEXT.sub(replace, source)
    if changed != updates.keys():
        raise ValueError('The supplied slide has a different text-run layout')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    with Path('docs/evidence/final_release/final_development_metrics.csv').open(encoding='utf-8') as stream:
        metrics = {(r['dataset'], r['method']): float(r['worst_brier']) for r in csv.DictReader(stream)
                   if r['arm'] == 'core' and r['budget'] == '36'
                   and int(r['opening']) == (94 if r['dataset'] == 'officehome' else 64)}
    old_values = ('0.015633','0.015731','0.015750','0.424273','0.406233','0.432361',
                  '0.107941','0.107149','0.111109','0.203028','0.208999','0.207607')
    updates = {
        11: {
            4: ('Native joint sensitivity head adds 2 channel parameters.', 'Native joint head adds 2 rates. MLP has 273 coefficients.'),
            5: ('13 policies; four paired trajectories per policy/cohort.', 'Nine core policies, two openings and four paired seeds.'),
            6: ('260 adaptive trajectories; 4,680 extra cost units.', '344 logistic and 24 nonlinear trajectories in this release.'),
            9: ('Acquisition baselines: BADGE, BAIT, EPIG, EER, entropy and random.',
                'New controls: margin, BALD, EER and adapted ActiveLab.'),
            19: ('94', '64 / 94'),
            20: ('18 units', '18 / 36 / 72'),
            24: ('76', '36 / 76'),
            25: ('18 units', '18 / 36 / 72'),
        },
        12: {0: ('Experimental Results — Published Methods', 'Published-method adapters at 18 added units')},
        14: {
            3: ('RIVA','Adaptive info'), 4: ('BAIT*','One-step'), 5: ('EPIG*','Two-step'),
            22: ('Final Brier Score','Brier at 36 units'),
            32: ('*Matched adaptations; lower Brier is better.', 'Four matched development seeds per policy. Lower Brier is better.'),
        },
        16: {
            3: ('Across four development cohorts, RIVA achieved lower mean Brier than EPIG and robust EER adaptations. BAIT won on two cohorts.',
                'Two-step Brier gains stayed below 0.005 versus one step at both openings.'),
            4: ('MIDOG information ranking showed a negative association (−0.611); gradient re-estimation reversed the ranking but did not improve adaptive results.',
                'MIDOG information ranked negatively. Recomputing gradients improved rank but failed to improve adaptive Brier.'),
            6: ('Future work: risk-aligned allocation, larger independent pathology evaluation and stronger baseline implementations.',
                'Paid scoring looks promising in the CAMELYON17 simulator. Independent pathology validation is required.'),
        },
        17: {
            0: ('Freeze the mathematical contribution and complete the manuscript with full proofs and verified references.',
                'Review the manuscript, supplement and completed development evidence.'),
            2: ('Improve the acquisition objective using risk-aware new, repeat and reference annotation allocation.',
                'Test whether independently scored risk can improve paid annotation decisions.'),
            3: ('Compare canonical BAIT, BADGE, EPIG and multi-annotator methods under matched costs.',
                'Assess canonical batch methods where data roles and budgets are comparable.'),
            7: ('Finalize statistical analysis, limitations, ethics and journal-specific submission package.',
                'Confirm author declarations, ethics and journal submission requirements.'),
        },
    }
    transforms = [7,8,9,11,12,13,15,16,17,19,20,21]
    for index, old, (dataset, method) in zip(transforms, old_values,
                                             [(d,m) for d in ROWS for m in METHODS], strict=True):
        updates[14][index] = old, f'{metrics[dataset,method]:.5f}'
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(args.source) as reference, ZipFile(args.output, 'w') as final:
        slides = [path for path in reference.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml', path)]
        if len(slides) != 18:
            raise ValueError('Expected the 18-slide institutional deck')
        for item in reference.infolist():
            data = reference.read(item)
            match = re.fullmatch(r'ppt/slides/slide(\d+)\.xml', item.filename)
            if match and int(match[1]) in updates:
                data = update_text(data.decode('utf-8'), updates[int(match[1])]).encode('utf-8')
            final.writestr(item, data)


if __name__ == '__main__':
    main()
