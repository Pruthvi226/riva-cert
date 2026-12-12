"""One-step Bayesian EER for a fixed decision threshold and noisy binary votes."""

import numpy as np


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
