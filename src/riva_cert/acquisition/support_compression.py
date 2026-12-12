"""Exact coordinate-support discovery and checked posterior compression."""

from fractions import Fraction

import numpy as np

from .collective_dominance import find_rank_proof, transfer_rank_proof


def coordinate_support(targets, *, contrasts=False):
    """Find structural support by exact equality of the represented entries."""
    targets = np.asarray(targets)
    present = targets != (targets[0] if contrasts else 0)
    return np.flatnonzero(present.any(axis=(0, 1)) | present.any(axis=(0, 2)))


def _rationals(matrix):
    return [[Fraction(float(x)) for x in row] for row in matrix]


def _solve(a, b):
    """Solve a small rational system with an exact nonzero pivot search."""
    n = len(a)
    rows = [list(left)+list(right) for left, right in zip(a, b, strict=True)]
    for col in range(n):
        pivot = next((j for j in range(col, n) if rows[j][col]), None)
        if pivot is None:
            raise ArithmeticError('Singular precision or transform')
        rows[col], rows[pivot] = rows[pivot], rows[col]
        rows[col] = [x/rows[col][col] for x in rows[col]]
        for j in range(n):
            if j != col and rows[j][col]:
                scale = rows[j][col]
                rows[j] = [x-scale*y for x, y in zip(rows[j], rows[col], strict=True)]
    return [row[n:] for row in rows]


def _multiply(a, b):
    columns = list(zip(*b, strict=True))
    return [[sum(x*y for x, y in zip(row, col, strict=True)) for col in columns] for row in a]


def _congruence(a, b):
    return _multiply(_multiply(a, b), list(zip(*a, strict=True)))


def _subtract(a, b):
    return [[x-y for x, y in zip(left, right, strict=True)] for left, right in zip(a, b, strict=True)]


def _row_bound(a):
    return max(sum(map(abs, row)) for row in a)


def _compress_precision(precision, support):
    outside = np.setdiff1d(np.arange(len(precision)), support)
    main = _rationals(precision[np.ix_(support, support)])
    if len(outside):
        cross = _rationals(precision[np.ix_(outside, support)])
        eliminated = _solve(_rationals(precision[np.ix_(outside, outside)]), cross)
        main = _subtract(main, _multiply(list(zip(*cross, strict=True)), eliminated))
    return main


class CompressedPosterior:
    """Check contrast projection and rounding in a structural target support."""

    def __init__(self, precision, targets, *, contrasts=False, max_width=10):
        if (not np.isfinite(precision).all() or not np.array_equal(precision, precision.T)
                or not np.isfinite(targets).all() or not np.array_equal(targets, targets.swapaxes(-1, -2))):
            raise ValueError('Compression requires finite symmetric precision and target inputs')
        support = coordinate_support(targets, contrasts=contrasts)
        self.width = len(support)
        self.transform = None
        if not 0 < self.width < len(precision) or len(precision) > max_width:
            return
        compressed = _compress_precision(precision, support)
        identity = _rationals(np.eye(self.width))
        approx = np.linalg.cholesky(np.asarray(compressed, dtype=float))
        self.transform = _solve(_rationals(approx), identity)
        self.residual = _row_bound(_subtract(_congruence(self.transform, compressed), identity))
        self.targets = [_rationals(h[np.ix_(support, support)]) for h in targets]

    def check(self, target, retained, rank, proof=None):
        """Return a proof and a positive input-level margin, or remain undecided."""
        if self.transform is None or self.residual > Fraction(1, 2):
            return None, None
        contrasts = [_congruence(self.transform, _subtract(self.targets[i], self.targets[target]))
                     for i in retained]
        represented = np.array(contrasts, dtype=float)
        bounds = [5*self.residual*_row_bound(original)+_row_bound(_subtract(original, _rationals(h)))
                  for original, h in zip(contrasts, represented, strict=True)]
        zero = np.zeros((self.width, self.width))
        if proof is not None:
            lower = transfer_rank_proof(proof, zero, represented, rank, contrast_radii=bounds)
            if lower is not None:
                return proof, lower
        proof = find_rank_proof(zero, represented, rank)
        if proof is None:
            return None, None
        lower = min(row.margin-sum(a*b for a, b in zip(row.weights, bounds, strict=True)) for row in proof.rows)
        return (proof, lower) if lower > 0 else (None, None)
