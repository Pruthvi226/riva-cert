"""Simultaneous lower gain bounds for fixed models on independent audit clusters."""
from collections.abc import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linprog


def branch_bounds(
    domains: Sequence[ArrayLike], weight: float, delta: float, *, joint: bool = False
) -> dict[str, NDArray[np.float64]]:
    """Audit one baseline and all distinct branch models across domains.

    Each matrix contains one row per cluster and one column per model.
    Column zero is the common baseline. Clusters share rows across models.
    With joint=False each bound has failure probability at most delta on its own.
    Joint mode divides delta across events and includes the switch-sensitive bound.
    """
    matrices = [np.asarray(values, dtype=float) for values in domains]
    if not matrices or not 0 <= weight <= 1 or not 0 < delta < 1:
        raise ValueError("Require domains, weight in [0, 1], and delta in (0, 1)")
    if matrices[0].ndim != 2 or matrices[0].shape[1] < 2:
        raise ValueError("Require one baseline and at least one branch")
    if joint:
        delta /= 2
    models = matrices[0].shape[1]
    means, radii, paired = [], [], []
    comparisons = len(matrices) * (models - 1)
    log_term = np.log(2 * comparisons / delta)
    for loss in matrices:
        if (loss.ndim != 2 or loss.shape[1] != models or loss.shape[0] < 2
                or not np.isfinite(loss).all() or np.any((loss < 0) | (loss > 1))):
            raise ValueError("Require aligned finite bounded losses and at least two clusters per domain")
        n = len(loss)
        means.append(loss.mean(axis=0))
        radii.append(np.sqrt(np.log(2 * len(matrices) * models / delta) / (2 * n)))
        difference = loss[:, [0]] - loss[:, 1:]
        penalty = np.sqrt(2 * difference.var(axis=0, ddof=1) * log_term / n)
        penalty += 14 * log_term / (3 * (n - 1))
        paired.append(np.maximum(-1, difference.mean(axis=0) - penalty))

    estimates = np.asarray(means)
    radius = np.asarray(radii)[:, None]
    lower = np.maximum(0, estimates - radius)
    upper = np.minimum(1, estimates + radius)

    def risk(values: NDArray[np.float64]) -> NDArray[np.float64]:
        return (1 - weight) * values.mean(axis=0) + weight * values.max(axis=0)

    difference_lower = np.asarray(paired)
    bounds = {
        "rectangular": risk(lower[:, [0]])[0] - risk(upper[:, 1:]),
        "paired": (1 - weight) * difference_lower.mean(axis=0)
        + weight * difference_lower.min(axis=0),
        "point": risk(estimates[:, [0]])[0] - risk(estimates[:, 1:]),
    }

    if joint:
        offsets = lower[:, [0]] - upper[:, [0]].T
        np.fill_diagonal(offsets, 0.0)
        worst_gain = (offsets[:, :, None] + difference_lower[None, :, :]).min(axis=1).max(axis=0)
        shift_sensitive = (1 - weight) * difference_lower.mean(axis=0) + weight * worst_gain
        bounds["combined"] = np.maximum.reduce([bounds["rectangular"], bounds["paired"], shift_sensitive])
    return bounds


def action_lower_bound(branches: ArrayLike, center: ArrayLike, radius: float = 0) -> float:
    """Minimize expected branch gain over an L1 ball intersected with the simplex."""
    gains = np.asarray(branches, dtype=float)
    p = np.asarray(center, dtype=float)
    if (p.ndim != 1 or not p.size or gains.shape != p.shape or not np.isfinite(gains).all()
            or not np.isfinite(p).all() or np.any(p < 0) or abs(p.sum() - 1) > 1e-12
            or not 0 <= radius <= 2):
        raise ValueError("Require finite matching gains, a simplex center, and radius in [0, 2]")
    if radius == 0:
        return float(p @ gains)

    n = len(p)
    identity = np.eye(n)
    inequalities = np.block([[identity, -identity], [-identity, -identity],
                             [np.zeros((1, n)), np.ones((1, n))]])
    result = linprog(
        np.r_[gains, np.zeros(n)], A_ub=inequalities, b_ub=np.r_[p, -p, radius],
        A_eq=np.r_[np.ones(n), np.zeros(n)][None, :], b_eq=[1],
        bounds=(0, None), method="highs",
    )
    if not result.success:
        raise RuntimeError(result.message)
    return float(result.fun)
