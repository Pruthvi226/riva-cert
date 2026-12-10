"""Rank-aware redundancy certificates with independently checked LP multipliers."""

from fractions import Fraction
from itertools import product

import numpy as np
from scipy.optimize import linprog


def _linear_payoff(target, retained):
    target, retained = np.asarray(target, dtype=float), np.asarray(retained, dtype=float)
    if (target.ndim != 2 or target.shape[0] != target.shape[1] or not target.shape[0]
            or retained.ndim != 3 or retained.shape[1:] != target.shape or not len(retained)
            or any(not np.isfinite(q).all() or not np.array_equal(q, q.swapaxes(-1, -2))
                   for q in (target, retained))):
        raise ValueError("Supply finite symmetric objective matrices and at least one retained domain")
    return target, retained


def finite_collective_margin(target, retained, decrements):
    """Full evaluation reference for the maximum violation in a finite pool."""
    target, retained = _linear_payoff(target, retained)
    differences = target[None, :, :] - retained
    payoff = np.trace(differences, axis1=1, axis2=2) - np.einsum(
        "dij,nij->nd", differences, decrements, optimize=True)
    return float(payoff.min(axis=1).max())


def convex_collective_margin(target, retained, cap, rank, *, tolerance=1e-9, iterations=64):
    """Numerical bracket for the convexified margin via simplex cutting planes."""
    target, retained = _linear_payoff(target, retained)
    values, vectors = np.linalg.eigh(cap)
    root = (vectors * np.sqrt(values)) @ vectors.T
    difference = target[None, :, :] - retained
    intercept = np.trace(difference, axis1=1, axis2=2)
    coefficients = -(root @ difference @ root)
    size = len(retained)
    payoff = [intercept]
    upper = np.inf
    lower = -np.inf
    for step in range(1, iterations + 1):
        result = linprog(np.r_[np.zeros(size), 1.], A_ub=np.c_[payoff, -np.ones(len(payoff))],
                         b_ub=np.zeros(len(payoff)), A_eq=[np.r_[np.ones(size), 0.]],
                         b_eq=[1.], bounds=[(0, 1)] * size + [(None, None)], method="highs")
        if not result.success:
            raise ArithmeticError("Convex reference master LP failed")
        weights = np.maximum(result.x[:-1], 0)
        weights /= weights.sum()
        eigenvalues, eigenvectors = np.linalg.eigh(np.einsum("d,dij->ij", weights, coefficients))
        positive = np.flatnonzero(eigenvalues > 0)
        chosen = eigenvectors[:, positive[-rank:]] if rank else eigenvectors[:, :0]
        row = intercept + np.einsum("dij,ij->d", coefficients, chosen @ chosen.T)
        mixing = np.maximum(-result.ineqlin.marginals, 0)
        mixing /= mixing.sum()
        lower = max(lower, float((mixing @ payoff).min()))
        upper = min(upper, float(weights @ row))
        if upper - lower <= tolerance:
            break
        payoff.append(row)
    return lower, upper, step


def _certified_lower(c, constraints, diagonal, bounds, result):
    """Check an LP lower bound over the exact rational coefficient data."""
    lam = [Fraction(float(max(0, -w))) for w in result.ineqlin.marginals]
    nu = Fraction(float(result.eqlin.marginals[0]))
    total = nu
    for j, value in enumerate(c):
        tail = value + sum(w * row[j] for w, row in zip(lam, constraints, strict=True))
        if diagonal[j]:
            tail -= nu
        low, high = bounds[j]
        total += tail * (low if tail >= 0 else high)
    return total


def _verify_subspace(basis, rank, packed, a, constraints, box):
    ii, jj, weights, diag = packed
    # Quantization affects discovery only. Verification uses these exact vectors.
    v = [Fraction(int(x), 256) for x in np.rint(256 * basis[:, -1])]
    q = [[Fraction(int(x), 256) for x in column]
         for column in np.rint(256 * basis[:, :rank + 1]).T]
    vnorm = sum(x*x for x in v)
    margin = None
    for row, qi in enumerate(q):
        rest = [j for j in range(len(q)) if j != row]
        for signs in product((-1, 1), repeat=len(rest)):
            combo = [x + sum(s * q[j][i] for s, j in zip(signs, rest, strict=True))
                     for i, x in enumerate(qi)]
            cross = sum(x*y for x, y in zip(qi, combo, strict=True))
            objective = [
                int(w) * (cross*v[i]*v[j] - vnorm*(qi[i]*combo[j] + combo[i]*qi[j])/2)
                for i, j, w in zip(ii, jj, weights, strict=True)
            ]
            result = linprog(np.asarray(objective, dtype=float), A_ub=a, b_ub=np.zeros(len(a)),
                             A_eq=[diag.astype(float)], b_eq=[1.], bounds=box, method="highs")
            if not result.success:
                return None
            lower = _certified_lower(objective, constraints, diag, box, result)
            if lower <= 0:
                return None
            margin = lower if margin is None else min(margin, lower)
    return margin


def rank_aware_certificate(target, retained, rank, *, max_rank=3):
    """Verify impossibility of an all-retained-domain violation.

    Input floats are interpreted as exact binary rationals. A positive returned
    margin certifies redundancy. A missing certificate makes no decision.
    """
    target, retained = _linear_payoff(target, retained)
    p = len(target)
    if rank < 1 or rank > max_rank or rank >= p - 1 or len(retained) < 3:
        return None
    ii, jj = np.triu_indices(p)
    diag = ii == jj
    weights = np.where(diag, 1, 2)
    box = [(Fraction(0), Fraction(1)) if d else (Fraction(-1, 2), Fraction(1, 2)) for d in diag]
    constraints = [
        [int(w) * (Fraction(float(h[i, j])) - Fraction(float(target[i, j])))
         for i, j, w in zip(ii, jj, weights, strict=True)] for h in retained
    ]
    a = np.array(constraints, dtype=float)
    seed = linprog(np.r_[np.zeros(len(ii)), -1.], A_ub=np.c_[a, np.ones(len(a))],
                   b_ub=np.zeros(len(a)), A_eq=[np.r_[diag, 0]], b_eq=[1.],
                   bounds=box + [(None, None)], method="highs")
    if not seed.success or seed.x[-1] <= 0:
        return None
    point = np.zeros((p, p))
    point[ii, jj] = point[jj, ii] = seed.x[:-1]
    packed = ii, jj, weights, diag
    coordinate_basis = np.eye(p)[:, np.argsort(point.diagonal(), kind="stable")]
    verified = _verify_subspace(coordinate_basis, rank, packed, a, constraints, box)
    if verified is not None:
        return verified
    _, basis = np.linalg.eigh(point)
    return _verify_subspace(basis, rank, packed, a, constraints, box)
