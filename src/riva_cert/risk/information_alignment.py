"""Grouped Brier risk, its exact refit decomposition, and paid residual scoring."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import kendalltau, spearmanr


@dataclass(frozen=True)
class Groups:
    """Outcome-blind domain and evaluation-unit weights."""

    features: np.ndarray
    domains: np.ndarray
    units: np.ndarray

    def __post_init__(self):
        names, domain = np.unique(self.domains, return_inverse=True)
        if not len(names) or len(self.features) != len(domain) or len(self.units) != len(domain):
            raise ValueError('Each scoring row must have a domain and sampling unit')
        weights = np.zeros((len(domain), len(names)))
        for i in range(len(names)):
            mask = domain == i
            _, groups, sizes = np.unique(self.units[mask], return_inverse=True, return_counts=True)
            weights[mask, i] = 1/(len(sizes)*sizes[groups])
        object.__setattr__(self, 'names', names)
        object.__setattr__(self, 'weights', weights)

    def reduce(self, values):
        return np.asarray(values) @ self.weights


def expected_brier(predictions, label_probability, groups):
    """Group-weighted Brier for a binary label probability or its realization."""
    predictions = np.asarray(predictions)
    return groups.reduce(predictions**2+(1-2*predictions)*label_probability)


def brier_gain_parts(previous, current, label_probability, groups):
    change = np.asarray(current)-previous
    return groups.reduce(2*(label_probability-previous)*change), groups.reduce(change**2)


def paid_residual_risk(predictions, proxy, groups, audited_indices, audited_labels):
    """Impute on all scoring features, then correct with paid scoring labels."""
    risk = expected_brier(predictions, proxy, groups)
    if not len(audited_indices):
        return risk
    chosen = np.asarray(audited_indices, dtype=int)
    ownership = groups.weights[chosen] > 0
    shares = ownership/np.maximum(1, ownership.sum(axis=0))
    residual = (1-2*np.asarray(predictions)[..., chosen])*(np.asarray(audited_labels)-proxy[chosen])
    return risk + residual@shares


def robust_gain(baseline, future, probabilities):
    """Evaluate the worst domain separately after each possible observation."""
    return np.max(baseline)-np.sum(np.asarray(future).max(axis=-1)*probabilities, axis=-1)


def alignment_scores(predicted, realized, k):
    """Compare finite-pool rankings and greedy opportunity costs."""
    predicted, realized = np.asarray(predicted), np.asarray(realized)
    k = min(k, len(predicted))
    if not k or len(predicted) != len(realized):
        raise ValueError('Predicted and realized utilities must cover a common nonempty pool')
    order = np.argsort(-predicted, kind='stable')
    reference = np.argsort(-realized, kind='stable')
    constant = np.ptp(predicted) == 0 or np.ptp(realized) == 0
    return dict(spearman=None if constant else float(spearmanr(predicted, realized).statistic),
                kendall=None if constant else float(kendalltau(predicted, realized).statistic),
                top_k=float(len(set(order[:k]) & set(reference[:k]))/k),
                regret=float(realized[reference[0]]-realized[order[0]]),
                chosen_gain=float(realized[order[0]]), oracle_gain=float(realized[reference[0]]))
