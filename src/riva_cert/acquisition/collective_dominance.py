"""Rank-aware redundancy certificates with independently checked LP multipliers."""

from dataclasses import dataclass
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


@dataclass(frozen=True)
class _SignedProof:
    objective: tuple
    weights: tuple
    trace_multiplier: Fraction
    margin: Fraction


@dataclass(frozen=True)
class RankProof:
    """Checked signed Rayleigh inequalities for a fixed subspace and rank."""

    width: int
    rank: int
    constraints: tuple
    rows: tuple

    @property
    def margin(self):
        return min(row.margin for row in self.rows)


def _certified_lower(c, constraints, diagonal, bounds, lam, nu):
    """Check an LP lower bound over the exact rational coefficient data."""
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
    proofs = []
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
            lam = tuple(Fraction(float(max(0, -w))) for w in result.ineqlin.marginals)
            nu = Fraction(float(result.eqlin.marginals[0]))
            lower = _certified_lower(objective, constraints, diag, box, lam, nu)
            if lower <= 0:
                return None
            proofs.append(_SignedProof(tuple(objective), lam, nu, lower))
    return RankProof(len(basis), rank, constraints, tuple(proofs))


def _packed_constraints(target, retained):
    ii, jj = np.triu_indices(len(target))
    diag = ii == jj
    weights = np.where(diag, 1, 2)
    constraints = tuple(
        tuple(int(w) * (Fraction(float(h[i, j])) - Fraction(float(target[i, j])))
              for i, j, w in zip(ii, jj, weights, strict=True)) for h in retained
    )
    box = [(Fraction(0), Fraction(1)) if d else (Fraction(-1, 2), Fraction(1, 2)) for d in diag]
    return (ii, jj, weights, diag), constraints, box


def rank_aware_certificate(target, retained, rank, *, max_rank=3):
    """Verify impossibility of an all-retained-domain violation.

    Input floats are interpreted as exact binary rationals. A positive returned
    margin certifies redundancy. A missing certificate makes no decision.
    """
    proof = find_rank_proof(target, retained, rank, max_rank=max_rank)
    return proof.margin if proof is not None else None


def find_rank_proof(target, retained, rank, *, max_rank=3):
    """Find a verified proof with reusable signed-subspace LP multipliers."""
    target, retained = _linear_payoff(target, retained)
    p = len(target)
    if rank < 1 or rank > max_rank or rank >= p - 1 or len(retained) < 3:
        return None
    packed, constraints, box = _packed_constraints(target, retained)
    ii, jj, _, diag = packed
    a = np.array(constraints, dtype=float)
    seed = linprog(np.r_[np.zeros(len(ii)), -1.], A_ub=np.c_[a, np.ones(len(a))],
                   b_ub=np.zeros(len(a)), A_eq=[np.r_[diag, 0]], b_eq=[1.],
                   bounds=box + [(None, None)], method="highs")
    if not seed.success or seed.x[-1] <= 0:
        return None
    point = np.zeros((p, p))
    point[ii, jj] = point[jj, ii] = seed.x[:-1]
    coordinate_basis = np.eye(p)[:, np.argsort(point.diagonal(), kind="stable")]
    verified = _verify_subspace(coordinate_basis, rank, packed, a, constraints, box)
    if verified is not None:
        return verified
    _, basis = np.linalg.eigh(point)
    return _verify_subspace(basis, rank, packed, a, constraints, box)


def transfer_rank_proof(proof, target, retained, rank, *, contrast_radii=None):
    """Recheck old multipliers on current whitened matrices without a new LP.

    The result covers every PSD update of rank at most ``rank``. An undecided
    result keeps the domain active. Optional exact radii bound additional
    operator-norm errors in individual retained-minus-target contrasts.
    """
    target, retained = _linear_payoff(target, retained)
    if rank < 0 or rank > proof.rank or len(target) != proof.width or len(retained) != len(proof.constraints):
        return None
    errors = tuple(contrast_radii) if contrast_radii is not None else (0,) * len(retained)
    if len(errors) != len(retained) or any(error < 0 for error in errors):
        raise ValueError('Supply one nonnegative error radius for each contrast')
    packed, constraints, box = _packed_constraints(target, retained)
    if constraints == proof.constraints and not any(errors):
        return proof.margin
    ii, jj, _, diag = packed
    # A Gershgorin bound is valid on the trace-one PSD slice. Each retained
    # contrast is bounded once and reused across all signed rows.
    drift = []
    for old, new in zip(proof.constraints, constraints, strict=True):
        diagonal = [Fraction(0)] * proof.width
        radii = diagonal.copy()
        for i, j, a, b in zip(ii, jj, old, new, strict=True):
            if i == j:
                diagonal[i] = b-a
            else:
                radius = abs(b-a)/2
                radii[i] += radius
                radii[j] += radius
        drift.append(min(a-b for a, b in zip(diagonal, radii, strict=True)))

    margin = None
    for row in proof.rows:
        uncertainty = sum(w*error for w, error in zip(row.weights, errors, strict=True))
        lower = row.margin + sum(w*b for w, b in zip(row.weights, drift, strict=True)) - uncertainty
        if lower <= 0:
            # Aggregate signed coefficients before minimizing their box support.
            # This can recover cancellation across retained domains.
            lower = _certified_lower(row.objective, constraints, diag, box, row.weights, row.trace_multiplier) - uncertainty
        if lower <= 0:
            return None
        margin = lower if margin is None else min(margin, lower)
    return margin
