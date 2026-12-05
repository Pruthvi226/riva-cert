"""Exact EER using a fixed cross-fit of already purchased initial evidence."""
from collections.abc import Mapping, Sequence

import numpy as np
from scipy.special import softmax

from riva_cert.acquisition.point import fit_evidence, select
from riva_cert.models.convex_reference import refit_branches, risk_vectors


def initial_folds(initial: Sequence[int], domains: Sequence[int]):
    """Split random initial purchases within each domain without label stratification."""
    groups = [[item for item in initial if domains[item] == domain] for domain in sorted(set(domains))]
    if any(len(group) < 2 for group in groups):
        return None
    return tuple(tuple(group[offset::2] for group in groups) for offset in range(2))


def select_crossfit(features, evidence: Mapping[int, np.ndarray], candidates, weights, penalty, folds):
    """Rank a shared shortlist using a cross-fitted worst-domain Brier proxy."""
    if folds is None:
        item, score = select("entropy", features, evidence, candidates, weights, penalty, None)
        return item, score, "entropy_fallback"
    views = []
    for validation in folds:
        held_out = {item for group in validation for item in group}
        training = {item: target for item, target in evidence.items() if item not in held_out}
        fit = fit_evidence(features, training, penalty)
        groups = [(features[group], np.stack([evidence[item] for item in group]))
                  for group in validation]
        counts = np.array([len(group) for group in validation])
        views.append((training, fit, groups, counts))
    combined_counts = sum(view[3] for view in views)
    baseline = (sum(counts * risk_vectors(fit, groups) for _, fit, groups, counts in views)
                / combined_counts).max()

    classes = np.eye(weights.shape[1])
    priors = softmax(features[list(candidates)] @ weights, axis=1)
    scores = []
    for item, prior in zip(candidates, priors, strict=True):
        branch_risks = np.zeros((len(prior), len(combined_counts)))
        for training, _, groups, counts in views:
            outcomes = refit_branches(features, training, item, prior, classes, penalty)
            for label, branch in outcomes.items():
                branch_risks[label] += counts * risk_vectors(branch.weights, groups)
        terminal = (branch_risks / combined_counts).max(axis=1)
        scores.append(float(baseline - prior @ terminal))
    chosen = int(np.argmax(scores))
    return candidates[chosen], scores[chosen], "crossfit_robust_eer"
