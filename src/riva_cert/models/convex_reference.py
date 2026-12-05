"""Exact regularized soft-label refits for the named convex reference ablation."""
from dataclasses import dataclass
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

Vector = NDArray[np.float64]


@dataclass(frozen=True)
class Branch:
    probability: float
    weights: Vector


def fit(features: Vector, targets: Vector, penalty: float) -> Vector:
    """Fit on fixed soft targets using a sum objective with L2 on all coefficients."""
    x, q = np.asarray(features, dtype=float), np.asarray(targets, dtype=float)
    if (x.ndim != 2 or q.ndim != 2 or len(x) != len(q) or not len(x)
            or q.shape[1] < 2 or not np.isfinite(x).all() or not np.isfinite(q).all()
            or np.any(q < 0) or not np.allclose(q.sum(axis=1), 1)
            or not np.isfinite(penalty) or penalty <= 0):
        raise ValueError("Require finite features, soft labels, and positive regularization")
    shape = (x.shape[1], q.shape[1])

    def objective(flat: Vector) -> tuple[float, Vector]:
        w = flat.reshape(shape)
        log_prob = log_softmax(x @ w, axis=1)
        loss = -np.sum(q * log_prob) + 0.5 * penalty * np.sum(w**2)
        gradient = x.T @ (np.exp(log_prob) - q) + penalty * w
        return float(loss), gradient.ravel()

    result = minimize(objective, np.zeros(np.prod(shape)), jac=True, method="L-BFGS-B",
                      options={"gtol": 1e-9, "ftol": 1e-14})
    # A line search may stop at machine precision even at a stationary solution.
    value, gradient = (result.fun, result.jac) if result.success else objective(result.x)
    residual = np.linalg.norm(gradient, ord=np.inf)
    if np.isfinite(value) and np.isfinite(residual) and residual > 1e-5:
        # Recover when the relative objective tolerance fires before stationarity.
        result = minimize(objective, result.x, jac=True, method="L-BFGS-B",
                          options={"gtol": 1e-8, "ftol": 0.0, "maxls": 50})
        value, gradient = objective(result.x)
        residual = np.linalg.norm(gradient, ord=np.inf)
    if not np.isfinite(value) or not np.isfinite(residual) or residual > 1e-5:
        raise RuntimeError(f"Reference optimization failed: {result.message} (gradient residual {residual:g})")
    return result.x.reshape(shape)


def refit_branches(
    features: Vector, evidence: Mapping[int, Vector], item: int,
    posterior: Vector, transition: Vector, penalty: float,
) -> dict[int, Branch]:
    """Refit on each observable outcome, replacing an existing item's target."""
    q, t = np.asarray(posterior, dtype=float), np.asarray(transition, dtype=float)
    if (q.ndim != 1 or t.ndim != 2 or t.shape[0] != q.size or not t.shape[1]
            or not np.isfinite(q).all() or not np.isfinite(t).all()
            or np.any(q < 0) or np.any(t < 0) or not np.isclose(q.sum(), 1)
            or not np.allclose(t.sum(axis=1), 1) or not 0 <= item < len(features)):
        raise ValueError("Require a valid posterior, annotation channel and item")
    weighted = q[:, None] * t
    probabilities = weighted.sum(axis=0)
    indices = sorted(set(evidence) | {item})
    branches = {}
    for outcome in np.flatnonzero(probabilities > 0):
        updated = weighted[:, outcome] / probabilities[outcome]
        targets = np.stack([updated if index == item else evidence[index] for index in indices])
        branches[int(outcome)] = Branch(
            probability=float(probabilities[outcome]),
            weights=fit(features[indices], targets, penalty),
        )
    return branches


def risk_vectors(weights: Vector, domains: Sequence[tuple[Vector, Vector]]) -> Vector:
    """Compute normalized Brier risk separately on labeled development domains."""
    result = []
    for features, truth in domains:
        probabilities = softmax(features @ weights, axis=1)
        result.append(float(np.square(probabilities - truth).sum(axis=1).mean() / 2))
    return np.asarray(result)
