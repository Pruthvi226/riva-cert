"""Grouped development metrics for the balanced-target experiments."""

import numpy as np
from sklearn.metrics import average_precision_score

from run_final_consolidation import domain_metrics


class Outcome:
    def __init__(self, groups, truth):
        self.rows = []
        for name in groups.names:
            mask = groups.domains == name
            _, ix, sizes = np.unique(groups.units[mask], return_inverse=True, return_counts=True)
            self.rows.append((str(name), mask, truth[mask], ix, sizes))

    def collapse(self, p, cut):
        data = []
        for _, mask, y, ix, sizes in self.rows:
            probabilities = p[mask]
            pred = probabilities >= cut
            values = ((probabilities-y)**2, y, y*pred, (1-y)*~pred)
            data.append(np.column_stack([np.bincount(ix, weights=v)/sizes for v in values]))
        return data

    def average_precision(self, p):
        values = []
        for _, mask, y, ix, sizes in self.rows:
            if len(np.unique(y)) < 2:
                return None
            weight = 1/sizes[ix]
            values.append(average_precision_score(y, p[mask], sample_weight=weight))
        return float(np.mean(values))

    def metadata(self):
        return [dict(domain=name, indices=np.flatnonzero(mask).tolist(), truth=y.tolist(),
                     unit_index=ix.tolist(), sizes=sizes.tolist()) for name, mask, y, ix, sizes in self.rows]


def endpoints(stats, ap):
    means = np.array([v.mean(axis=0) for v in stats])
    metrics = domain_metrics(means)
    ba, f1, minority = [float(fn(column)) if np.isfinite(column).all() else None
                        for fn, column in zip((np.min, np.mean, np.mean), metrics[:, 1:].T, strict=True)]
    specificity = means[:, 3]/np.maximum(1-means[:, 1], 1e-15)
    return dict(worst_brier=float(metrics[:, 0].max()), worst_balanced_accuracy=ba, macro_f1=f1,
                minority_recall=minority, specificity=float(specificity.mean()) if (means[:, 1] < 1).all() else None,
                auprc=ap)
