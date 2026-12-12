"""One-step Bayesian EER for a fixed decision threshold and noisy binary votes."""

import numpy as np
from scipy.special import xlogy


def conditioned_predictions(response, target):
    """Return branch probabilities and predictive means under shared particles."""
    response, target = np.asarray(response, float), np.asarray(target, float)
    if (response.ndim != 2 or target.ndim != 2 or response.shape[1] != target.shape[1]
            or response.shape[1] == 0):
        raise ValueError("Candidate and target arrays need the same nonempty particle axis")
    for values in (response, target):
        if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
            raise ValueError("Posterior predictions must be probabilities")
    branches = np.stack((1-response, response))
    mass = branches.sum(axis=-1)
    means = np.broadcast_to(target.mean(axis=1), (*mass.shape, len(target))).copy()
    posterior = np.divide(branches, mass[..., None], out=np.zeros_like(branches), where=mass[..., None] > 0)
    np.copyto(means, posterior@target.T, where=mass[..., None] > 0)
    return mass/response.shape[-1], np.clip(means, 0, 1)


def balanced_risk(probability, weights, threshold):
    """Compute the ratio of expected confusion masses in each domain."""
    prediction = probability >= threshold
    positive, negative = probability@weights, (1-probability)@weights
    fn = (probability*~prediction)@weights
    fp = ((1-probability)*prediction)@weights
    fn_rate = np.divide(fn, positive, out=np.zeros_like(fn), where=positive > 0)
    fp_rate = np.divide(fp, negative, out=np.zeros_like(fp), where=negative > 0)
    return (fn_rate+fp_rate)/((positive > 0).astype(int)+(negative > 0))


def fixed_reference_risk(probability, weights, threshold, prevalence):
    """Expected fixed class-cost loss for the deployed cutoff in each domain."""
    prediction = probability >= threshold
    fn = (probability*~prediction)@weights
    fp = ((1-probability)*prediction)@weights
    return .5*(fn/prevalence+fp/(1-prevalence))


def weighted_log_risk(probability, weights, prevalence):
    """Bayes risk for class-weighted logarithmic loss, retaining weight mass."""
    positive = .5*probability[..., None]/prevalence
    negative = .5*(1-probability[..., None])/(1-prevalence)
    mass = positive+negative
    entropy = -xlogy(positive, positive/mass)-xlogy(negative, negative/mass)
    return (entropy*weights).sum(axis=-2).mean(axis=-1)


def normalization_scores(response, target, groups, costs, threshold, *, clip, chunk):
    """Compare normalization and worst-domain ordering using identical particles."""
    w = groups.weights
    baseline = target.mean(axis=1)
    prevalence = np.clip(baseline@w, clip, 1-clip)
    before = balanced_risk(baseline, w, threshold)
    fixed = fixed_reference_risk(baseline, w, threshold, prevalence)
    log_before = weighted_log_risk(baseline, w, prevalence)
    ordinary = np.minimum(baseline, 1-baseline)@w.mean(axis=1)
    scores, unchanged = [], []
    for start in range(0, len(response), chunk):
        j = slice(start, start+chunk)
        mass, p = conditioned_predictions(response[j], target)
        same = ((p >= threshold) == (baseline >= threshold)).all(axis=-1)
        unchanged.extend((same | (mass == 0)).all(axis=0))
        variable = balanced_risk(p, w, threshold)
        frozen = fixed_reference_risk(p, w, threshold, prevalence)
        mean_var = mass[..., None]*variable
        mean_fixed = mass[..., None]*frozen
        scores.append(np.stack([
            before.mean()-mean_var.sum(axis=0).mean(axis=-1),
            fixed.mean()-mean_fixed.sum(axis=0).mean(axis=-1),
            before.max()-(mass*variable.max(axis=-1)).sum(axis=0),
            fixed.max()-(mass*frozen.max(axis=-1)).sum(axis=0),
            ordinary-(mass*(np.minimum(p, 1-p)@w.mean(axis=1))).sum(axis=0),
            log_before-(mass*weighted_log_risk(p, w, prevalence)).sum(axis=0),
            before.max()-mean_var.sum(axis=0).max(axis=-1),
            fixed.max()-mean_fixed.sum(axis=0).max(axis=-1),
        ])/costs[j])
    return np.concatenate(scores, axis=1), np.asarray(unchanged), prevalence


def decision_scores(response, target, groups, costs, threshold, *, chunk=8):
    """Evaluate balanced mean and minimax loss, and ordinary MEZL, with common draws."""
    costs = np.asarray(costs, float)
    target = np.asarray(target, float)
    if costs.shape != (len(response),) or not np.isfinite(costs).all() or (costs <= 0).any() or chunk < 1:
        raise ValueError("Each query needs a positive finite price and a positive chunk size")
    if not 0 <= threshold <= 1:
        raise ValueError("The deployed threshold must be a probability")
    baseline = target.mean(axis=1)
    w = groups.weights
    rb = balanced_risk(baseline, w, threshold)
    ordinary = np.minimum(baseline, 1-baseline)@w.mean(axis=1)
    result = np.empty((3, len(response)))
    for i in range(0, len(response), chunk):
        j = slice(i, i+chunk)
        mass, probability = conditioned_predictions(response[j], target)
        rb_future = balanced_risk(probability, w, threshold)
        ordinary_future = np.minimum(probability, 1-probability)@w.mean(axis=1)
        after = np.stack(((mass*rb_future.mean(axis=-1)).sum(axis=0),
                          (mass*rb_future.max(axis=-1)).sum(axis=0),
                          (mass*ordinary_future).sum(axis=0)))
        result[:, j] = (np.array([rb.mean(), rb.max(), ordinary])[:, None]-after)/costs[j]
    return result
