"""Numerical refits for the protocol's item-level noisy marginal likelihood."""
from collections.abc import Mapping

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from riva_cert.models.convex_reference import Branch


def _log_likelihood(likelihood):
    with np.errstate(divide="ignore"):
        return np.log(likelihood)


def objective(weights, features, likelihood, penalty):
    """Return the penalized marginal loss and its analytic gradient."""
    logits = features @ weights
    joint = logits + _log_likelihood(likelihood)
    loss = np.sum(logsumexp(logits, axis=1) - logsumexp(joint, axis=1))
    loss += 0.5 * penalty * np.sum(weights**2)
    gradient = features.T @ (softmax(logits, axis=1) - softmax(joint, axis=1)) + penalty * weights
    return float(loss), gradient


def fit_noisy(features, likelihood, penalty, *, start=None):
    """Find a stationary fit. No global optimum is assumed under noisy channels."""
    x, evidence = np.asarray(features, dtype=float), np.asarray(likelihood, dtype=float)
    if (x.ndim != 2 or evidence.ndim != 2 or not len(x) or len(x) != len(evidence)
            or evidence.shape[1] < 2 or not np.isfinite(x).all() or not np.isfinite(evidence).all()
            or np.any((evidence < 0) | (evidence > 1)) or np.any(evidence.max(axis=1) == 0)
            or not np.isfinite(penalty) or penalty <= 0):
        raise ValueError("Require valid item evidence, finite features and positive regularization")
    shape = (x.shape[1], evidence.shape[1])
    initial = np.zeros(shape) if start is None else np.asarray(start, dtype=float)
    if initial.shape != shape or not np.isfinite(initial).all():
        raise ValueError("Invalid starting weights")

    def evaluate(flat):
        value, gradient = objective(flat.reshape(shape), x, evidence, penalty)
        return value, gradient.ravel()

    result = minimize(evaluate, initial.ravel(), jac=True, method="L-BFGS-B",
                      options={"gtol": 1e-9, "ftol": 1e-14})
    if not result.success or np.linalg.norm(result.jac, ord=np.inf) > 1e-5:
        raise RuntimeError(f"Noisy refit did not converge: {result.message}")
    return result.x.reshape(shape)


def refit_noisy_branches(features, evidence: Mapping[int, np.ndarray], item,
                         weights, transition, penalty):
    """Enumerate observations, conditioning on already purchased independent votes."""
    channel = np.asarray(transition, dtype=float)
    if (channel.ndim != 2 or channel.shape[0] != weights.shape[1]
            or not np.isfinite(channel).all() or np.any(channel < 0)
            or not np.allclose(channel.sum(axis=1), 1) or not 0 <= item < len(features)):
        raise ValueError("Invalid annotation channel or item")
    previous = np.asarray(evidence.get(item, np.ones(channel.shape[0])), dtype=float)
    if (previous.shape != (channel.shape[0],) or not np.isfinite(previous).all()
            or np.any((previous < 0) | (previous > 1)) or previous.max() == 0):
        raise ValueError("Invalid existing item evidence")
    posterior = softmax(features[item] @ weights + _log_likelihood(previous))
    probabilities = posterior @ channel
    indices = sorted(set(evidence) | {item})
    branches = {}
    for observation in np.flatnonzero(probabilities > 0):
        updated = (previous / previous.max()) * channel[:, observation]
        updated /= updated.max()
        likelihood = np.stack([updated if index == item else evidence[index] for index in indices])
        branches[int(observation)] = Branch(float(probabilities[observation]),
                                           fit_noisy(features[indices], likelihood, penalty, start=weights))
    return branches
