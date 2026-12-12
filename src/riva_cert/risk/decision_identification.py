"""Partial identification of clean risks and finite-menu acquisition regret."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import product
from math import inf, nextafter

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class Region:
    matrix: np.ndarray
    limits: np.ndarray
    bounds: tuple

    def __post_init__(self):
        matrix, limits = np.asarray(self.matrix, float), np.asarray(self.limits, float)
        box = np.asarray(self.bounds, float)
        if (box.ndim != 2 or box.shape[1] != 2 or not np.isfinite(box).all()
                or (box[:, 0] > box[:, 1]).any()
                or matrix.shape != (limits.size, len(box)) or limits.ndim != 1
                or not np.isfinite(matrix).all() or not np.isfinite(limits).all()):
            raise ValueError("Expected finite halfspaces and a finite enclosing box")
        object.__setattr__(self, "matrix", matrix)
        object.__setattr__(self, "limits", limits)


def _intervals(values, name):
    values = np.asarray(values, float)
    if (values.ndim == 0 or values.shape[-1] != 2 or not np.isfinite(values).all()
            or (values[..., 0] > values[..., 1]).any()
            or (values < 0).any() or (values > 1).any()):
        raise ValueError(f"Invalid probability intervals for {name}")
    return values


def inverse_channel_region(noisy, gap, *, sensitivity=(0, 1), false_positive=(0, 1), trusted=None):
    """Use coordinates (inverse gap, inverse intercept, clean prevalence by stratum).

    The noisy and trusted inputs hold simultaneous lower and upper bounds.
    """
    noisy = _intervals(noisy, "noisy prevalence")
    if noisy.ndim != 2 or not len(noisy) or not 0 < gap <= 1 or not np.isfinite(1 / gap):
        raise ValueError("Need at least one stratum and a positive minimum channel gap")
    sl, su = _intervals(sensitivity, "sensitivity")
    fl, fu = _intervals(false_positive, "false-positive rate")
    n = len(noisy)
    trusted = np.tile((0., 1.), (n, 1)) if trusted is None else _intervals(trusted, "clean prevalence")
    if trusted.shape != noisy.shape:
        raise ValueError("Trusted prevalence must use the same strata")
    a = np.zeros((4 + 2 * n, 2 + n))
    a[:4, :2] = [[sl, 1], [-su, -1], [fl, 1], [-fu, -1]]
    for j, (lo, hi) in enumerate(noisy):
        a[4 + 2*j, [0, 1, 2+j]] = [lo, 1, -1]
        a[5 + 2*j, [0, 1, 2+j]] = [-hi, -1, 1]
    region = Region(a, np.r_[1., -1., 0., 0., np.zeros(2*n)],
                    ((1., 1 / gap), (1 - 1 / gap, 0.), *map(tuple, trusted)))
    _maximize(region, np.zeros(2+n))
    return region


def _maximize(region, coeff, allow_empty=False):
    fit = linprog(-coeff, A_ub=region.matrix, b_ub=region.limits, bounds=region.bounds, method="highs")
    if allow_empty and fit.status == 2:
        return None
    if not fit.success:
        raise ValueError(f"Cannot optimize over the stated region: {fit.message}")
    return fit


def _upper(region, coeff, offset, fit):
    # Lift the LP dual into an exact rational upper bound with a box residual.
    dual = [Fraction(float(max(0., x))) for x in -fit.ineqlin.marginals]
    residual = [Fraction(float(x)) for x in coeff]
    upper = Fraction(float(offset))
    for multiplier, row, limit in zip(dual, region.matrix, region.limits, strict=True):
        if multiplier:
            upper += multiplier * Fraction(float(limit))
            for j in np.flatnonzero(row):
                residual[j] -= multiplier * Fraction(float(row[j]))
    for value, (lo, hi) in zip(residual, region.bounds, strict=True):
        upper += value * Fraction(float(hi if value > 0 else lo))
    rounded = float(upper)
    return nextafter(rounded, inf) if Fraction(rounded) < upper else rounded


def contrast_bounds(region, coeff, offset=0.):
    """Return outward-verified bounds for an affine contrast on the supplied LP."""
    coeff = np.asarray(coeff, float)
    lower_fit, upper_fit = _maximize(region, -coeff), _maximize(region, coeff)
    return -_upper(region, -coeff, -offset, lower_fit), _upper(region, coeff, offset, upper_fit)


def brier_affine(predictions, weights, strata, n_strata):
    """Return offsets and coefficients for Brier risk, keeping prediction axes."""
    p = np.asarray(predictions, float)
    w = np.asarray(weights, float)
    strata = np.asarray(strata)
    if (p.ndim == 0 or w.ndim != 2 or p.shape[-1] != len(w) or strata.shape != (len(w),)
            or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any()
            or not np.isfinite(w).all() or (w < 0).any() or not np.allclose(w.sum(axis=0), 1)
            or not np.issubdtype(strata.dtype, np.integer) or (strata < 0).any() or (strata >= n_strata).any()):
        raise ValueError("Invalid probabilities, domain weights or stratum ids")
    offsets = (p**2) @ w
    coeff = np.zeros((*offsets.shape, n_strata + 2))
    for j in range(n_strata):
        mask = strata == j
        coeff[..., j + 2] = (1 - 2*p[..., mask]) @ w[mask]
    return offsets, coeff


def expected_first_vote(offsets, coeff, probabilities):
    """Average domain risks over fixed first-vote probabilities before domain maximization."""
    q = np.asarray(probabilities, float)
    if (q.shape != offsets.shape[:-2] or offsets.shape[-2] != 2 or coeff.shape[:-1] != offsets.shape
            or not np.isfinite(q).all() or (q < 0).any() or (q > 1).any()):
        raise ValueError("Expected one response probability and two refits per action")
    return ((1-q[..., None])*offsets[..., 0, :] + q[..., None]*offsets[..., 1, :],
            (1-q[..., None, None])*coeff[..., 0, :, :] + q[..., None, None]*coeff[..., 1, :, :])


def unrestricted_response_bounds(branches, domain_weights, audited_indices, audited_labels):
    """Bound regret of E[max-domain Brier] without a response law or a scoring channel.

    Audited labels refer to the fixed scoring cohort. The result maximizes
    over possible response branches and upper-bounds each branch contrast by
    comparing with every competitor domain. Uses ordinary floating arithmetic.
    """
    branches = np.asarray(branches, float)
    w = np.asarray(domain_weights, float)
    indices, labels = np.asarray(audited_indices, int), np.asarray(audited_labels, float)
    if (branches.ndim != 3 or branches.shape[1] != 2 or w.ndim != 2 or branches.shape[2] != len(w)
            or not len(branches) or not w.shape[1] or not np.isfinite(branches).all()
            or (branches < 0).any() or (branches > 1).any() or not np.isfinite(w).all()
            or (w < 0).any() or not np.allclose(w.sum(axis=0), 1)
            or indices.ndim != 1 or labels.shape != indices.shape
            or (indices < 0).any() or (indices >= len(w)).any()
            or len(np.unique(indices)) != len(indices) or not np.isin(labels, (0, 1)).all()):
        raise ValueError("Invalid scoring cohort, branch predictions or purchased labels")
    known = np.zeros(len(w), dtype=bool)
    known[indices] = True
    score = (branches**2)@w
    linear = (1-2*branches[..., None])*w
    score += labels @ linear[..., indices, :]
    linear = linear[..., ~known, :]
    bounds = np.zeros(len(branches))
    for a, b in product(range(len(branches)), repeat=2):
        if a == b:
            continue
        for z, other in product(range(2), repeat=2):
            delta = linear[a, z, :, :, None]-linear[b, other, :, None, :]
            upper = score[a, z, :, None]-score[b, other, None, :] + np.maximum(delta, 0).sum(axis=0)
            bounds[a] = max(bounds[a], upper.min(axis=1).max())
    return bounds


def deterministic_regret(region, offsets, coeff):
    """Upper bounds on worst-case regret for max-domain expected risk.

    Each competitor/domain LP admits a weak-dual bound even when the
    numerical optimizer's objective is slightly below the true maximum.
    """
    offsets, coeff = _risk_inputs(region, offsets, coeff)
    results = np.zeros(len(offsets))
    low = np.array([b[0] for b in region.bounds])
    high = np.array([b[1] for b in region.bounds])
    for a, b in product(range(len(offsets)), repeat=2):
        if a == b:
            continue
        for d in range(offsets.shape[1]):
            # Form each contrast as exact differences of supplied binary floats.
            # Keep the subtraction in the LP by using one epigraph variable per risk.
            t_bounds = (_affine_box(offsets[a, d], coeff[a, d], low, high, False),
                        _affine_box(offsets[a, d], coeff[a, d], low, high, True))
            l_bounds = (min(_affine_box(o, c, low, high, False) for o, c in zip(offsets[b], coeff[b])),
                        max(_affine_box(o, c, low, high, True) for o, c in zip(offsets[b], coeff[b])))
            constraints = np.vstack((np.pad(region.matrix, ((0, 0), (0, 2))),
                                     np.r_[-coeff[a, d], 1., 0.],
                                     np.column_stack((coeff[b], np.zeros(offsets.shape[1]),
                                                      -np.ones(offsets.shape[1])))))
            lifted = Region(constraints, np.r_[region.limits, offsets[a, d], -offsets[b]],
                            (*region.bounds, t_bounds, l_bounds))
            objective = np.r_[np.zeros(len(low)), 1., -1.]
            fit = _maximize(lifted, objective)
            results[a] = max(results[a], _upper(lifted, objective, 0., fit))
    return results


def _affine_box(offset, coeff, lo, hi, upper):
    value = Fraction(float(offset))
    for c, x in zip(coeff, np.where((coeff > 0) == upper, hi, lo), strict=True):
        value += Fraction(float(c)) * Fraction(float(x))
    return nextafter(float(value), inf if upper else -inf)


def _risk_inputs(region, offsets, coeff):
    offsets, coeff = np.asarray(offsets, float), np.asarray(coeff, float)
    if (offsets.ndim != 2 or not offsets.size or coeff.shape != (*offsets.shape, len(region.bounds))
            or not np.isfinite(offsets).all() or not np.isfinite(coeff).all()):
        raise ValueError("Need a nonempty menu of finite affine domain risks")
    return offsets, coeff


def mixed_regret(region, offsets, coeff, *, tolerance=1e-9):
    """Solve the small-menu ex-ante randomized game by LP separation.

    Returns a numerical optimum. Each action is drawn once before evaluation.
    The exponential domain-assignment loop is intended for tractable fixtures.
    """
    offsets, coeff = _risk_inputs(region, offsets, coeff)
    n, domains = offsets.shape
    rows = np.arange(n)
    bounds = [(0, 1)]*n + [(0, None)]
    cells = []
    for active in product(range(domains), repeat=n):
        active = np.asarray(active)
        c, o = coeff[rows, active], offsets[rows, active]
        cell = Region(np.vstack([region.matrix, (coeff-c[:, None]).reshape(-1, c.shape[1])]),
                      np.r_[region.limits, (o[:, None]-offsets).ravel()], region.bounds)
        if _maximize(cell, np.zeros(c.shape[1]), allow_empty=True) is not None:
            cells.append((cell, c, o))
    if not cells:
        raise ValueError("Empty risk region")
    constraints = []
    while True:
        fit = linprog(np.r_[np.zeros(n), 1.], A_ub=constraints or None,
                      b_ub=np.zeros(len(constraints)) if constraints else None,
                      A_eq=[np.r_[np.ones(n), 0.]], b_eq=[1.], bounds=bounds, method="highs")
        if not fit.success:
            raise ArithmeticError(fit.message)
        weights, value = fit.x[:-1], fit.x[-1]
        worst = 0.
        for cell, c, o in cells:
            for competitor in range(n):
                solve = _maximize(cell, weights@c-c[competitor])
                risk = o + c@solve.x
                regret = risk-risk[competitor]
                worst = max(worst, weights@regret)
                if weights@regret > value + tolerance:
                    constraints.append(np.r_[regret, -1.])
        if worst <= value + tolerance:
            return weights, worst
        if len(constraints) > 20_000:
            raise ArithmeticError("Mixed regret separation exceeded its small-menu limit")
