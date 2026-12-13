"""Shared-head controls for the unchanged posterior trace objective."""

from itertools import product

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import expit, xlogy

from riva_cert.acquisition.frank_wolfe import optimize_batch
from riva_cert.risk.annotation_alignment import posterior_target_weights


def moments(groups, model, target):
    x = groups.features
    weights = posterior_target_weights(groups, expit(x@model.coefficients), target)
    return np.stack([x.T@(x*w[:, None]) for w in weights.T])


def residual(precision, targets, atoms=()):
    updated = precision if len(atoms) == 0 else precision+atoms.T@atoms
    return np.einsum("dij,ji->d", targets, np.linalg.inv(updated))


def rank_one(covariance, targets, atoms, sign=1):
    effect = atoms@covariance
    variance = np.einsum("ni,ni->n", effect, atoms)
    reduction = np.stack([np.einsum("ni,ni->n", effect@target, effect) for target in targets], axis=1)
    return reduction/(1+sign*variance[:, None])


def greedy(precision, targets, atoms, size, *, backward=False):
    """Compose exact rank-one trace evaluations, with BAIT pruning for one target."""
    chosen = []
    for _ in range(min(2*size if backward else size, len(atoms))):
        current = precision+atoms[chosen].T@atoms[chosen]
        covariance = np.linalg.inv(current)
        before = np.einsum("dij,ji->d", targets, covariance)
        values = (before-rank_one(covariance, targets, atoms)).max(axis=1)
        values[chosen] = np.inf
        chosen.append(int(np.argmin(values)))
    while len(chosen) > size:
        covariance = np.linalg.inv(precision+atoms[chosen].T@atoms[chosen])
        delta = rank_one(covariance, targets, atoms[chosen], sign=-1)
        del chosen[int(np.argmin(delta[:, 0]))]
    return np.asarray(chosen)


def capped(precision, targets, atoms, size, cfg):
    if size == 1:
        chosen = greedy(precision, targets, atoms, 1)
        value = float(residual(precision, targets, atoms[chosen]).max())
        return chosen, dict(objective=value, lower_bound=value, gap=0., certified=True, timed_out=False)
    result = optimize_batch(precision, targets, atoms, np.ones(len(atoms), dtype=int), size, size,
                            backend="frank_wolfe", seconds=cfg["runtime_seconds"], tolerance=cfg["tolerance"])
    return np.asarray(result.pop("index")), result


def diverse(features, probabilities, size, rng, *, labeled=None):
    if labeled is None:
        x = features*(probabilities-(probabilities >= .5))[:, None]
        first = int(np.argmax(np.einsum("ni,ni->n", x, x)))
        distance = ((x-x[first])**2).sum(axis=1)
    else:
        x = features
        reference = labeled
        distance = np.full(len(x), np.inf)
        for start in range(0, len(reference), 128):
            z = reference[start:start+128]
            d = (x*x).sum(axis=1)[:, None]+(z*z).sum(axis=1)-2*x@z.T
            distance = np.minimum(distance, d.min(axis=1))
        first = int(distance.argmax())
    chosen = [first]
    distance = np.maximum(0, np.minimum(distance, ((x-x[first])**2).sum(axis=1)))
    while len(chosen) < size:
        ids = np.setdiff1d(np.arange(len(x)), chosen)
        scores = distance[ids]
        index = int(rng.choice(ids, p=scores/scores.sum())) if labeled is None and scores.sum() else int(ids[scores.argmax()])
        chosen.append(index)
        distance = np.minimum(distance, ((x-x[index])**2).sum(axis=1))
    return np.asarray(chosen)


def entropy(probability):
    return -xlogy(probability, probability)-xlogy(1-probability, 1-probability)


def posterior_batch(precision, coefficients, x, targets, rates, size, rng, method):
    """Greedy conditional batch information using exact response sums at size at most four."""
    root = np.linalg.cholesky(precision)
    weights = coefficients+solve_triangular(root.T, rng.normal(size=(len(root), 32))).T
    post = expit(x@weights.T)
    q = rates[:, :1]+(rates[:, 1:]-rates[:, :1])*post
    chosen = []
    joint = np.ones((1, len(weights)))
    predictive = expit(targets@weights.T)
    prior_entropy = entropy(predictive.mean(axis=1)).mean()
    particle_entropy = entropy(q).mean(axis=1)
    for _ in range(size):
        if method == "batchbald":
            plus = q@joint.T/len(weights)
            minus = (1-q)@joint.T/len(weights)
            values = -(xlogy(plus, plus)+xlogy(minus, minus)).sum(axis=1)-particle_entropy
        else:
            values = np.full(len(q), prior_entropy)
            for branch in joint:
                for likelihood in (q, 1-q):
                    w = likelihood*branch
                    mass = w.mean(axis=1)
                    positive = w@predictive.T/len(weights)
                    cond = np.divide(positive, mass[:, None], out=np.zeros_like(positive), where=mass[:, None]>0)
                    values -= mass*entropy(cond.clip(0., 1.)).mean(axis=1)
        values[chosen] = -np.inf
        i = int(values.argmax())
        chosen.append(i)
        joint = np.concatenate([joint*(1-q[i]), joint*q[i]])
    return np.asarray(chosen)


def bait_inputs(pool, head, state, ids, size):
    """Published BAIT Fisher target and regularization for the common observed channel."""
    from riva_cert.risk.annotation_alignment import VOTE, candidate_information

    x = pool.features
    bought = np.flatnonzero(state[:, VOTE] >= 0)
    fresh = np.full_like(state, -1)
    _, factors, _ = candidate_information(x, fresh, head, np.arange(len(x)), np.zeros(len(x), int))
    design = factors.T@factors/len(x)
    labeled_fisher = factors[bought].T@factors[bought]/len(bought)
    scale = size/(len(bought)+size)
    return np.eye(x.shape[1])+(1-scale)*labeled_fisher, design[None], np.sqrt(scale)*factors[ids], factors[ids], labeled_fisher
