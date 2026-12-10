"""Posterior drift references and pointwise-preserving rank-proof replay."""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import linprog

from .collective_dominance import find_rank_proof, transfer_rank_proof


def _symmetric(a):
    return (a + a.swapaxes(-1, -2)) / 2


def covariance_interval(precision, update, epsilon):
    """Numerical endpoints for the exact Loewner image of relative precision drift."""
    if not 0 <= epsilon < 1:
        raise ValueError("Precision drift must lie in [0, 1)")
    # A solve against identity is needed because the reference returns both matrices.
    eye = np.eye(len(precision))
    return tuple(_symmetric(np.linalg.solve((1+s*epsilon)*precision + update, eye)) for s in (1, -1))


def _interval_factor(lower, upper):
    eigenvalues, eigenvectors = np.linalg.eigh(_symmetric(upper - lower))
    scale = max(np.linalg.norm(lower, ord=np.inf), np.linalg.norm(upper, ord=np.inf))
    if eigenvalues[0] < -32 * len(lower) * np.finfo(float).eps * scale:
        raise ValueError("Upper covariance bound must dominate the lower bound")
    return eigenvectors * np.sqrt(np.maximum(eigenvalues, 0))


def _minimize_interval(contrast, lower, factor):
    eigenvalues, eigenvectors = np.linalg.eigh(_symmetric(factor.T @ contrast @ factor))
    factor = factor @ eigenvectors[:, eigenvalues < 0]
    witness = lower + factor @ factor.T
    return float(np.sum(contrast * witness)), witness


def interval_minimum(contrast, lower, upper):
    """Numerical support minimum and a minimizing covariance for a Loewner interval."""
    return _minimize_interval(contrast, lower, _interval_factor(lower, upper))


def collective_interval_bounds(contrasts, lower, upper, *, tolerance=1e-10, iterations=64):
    """Numerical interval for the minimum of the largest retained contrast."""
    factor = _interval_factor(lower, upper)
    domain_count = len(contrasts)
    rows = [np.einsum('dij,ij->d', contrasts, lower)]
    lower_bound, upper_bound = -np.inf, np.inf
    for _ in range(iterations):
        master = linprog(np.r_[np.zeros(domain_count), -1.],
                         A_ub=np.c_[-np.asarray(rows), np.ones(len(rows))], b_ub=np.zeros(len(rows)),
                         A_eq=[np.r_[np.ones(domain_count), 0.]], b_eq=[1.],
                         bounds=[(0, 1)]*domain_count+[(None, None)], method='highs')
        if not master.success:
            raise ArithmeticError('Collective drift reference LP failed')
        weights = np.maximum(master.x[:-1], 0)
        weights /= weights.sum()
        value, witness = _minimize_interval(np.einsum('d,dij->ij', weights, contrasts), lower, factor)
        mixes = np.maximum(-master.ineqlin.marginals, 0)
        mixes /= mixes.sum()
        lower_bound = max(lower_bound, value)
        upper_bound = min(upper_bound, float((mixes @ rows).max()))
        if upper_bound-lower_bound <= tolerance:
            break
        rows.append(np.einsum('dij,ij->d', contrasts, witness))
    return lower_bound, upper_bound


def whiten_targets(precision, targets):
    """Return whitened Gram matrices and the Cholesky factor for candidate scoring."""
    cholesky = np.linalg.cholesky(precision)
    whitened = []
    for matrix in targets:
        left = solve_triangular(cholesky, matrix, lower=True)
        whitened.append(solve_triangular(cholesky, left.T, lower=True).T)
    return _symmetric(np.stack(whitened)), cholesky


class PersistentRankScreen:
    """Screen against a common retained set, replaying proofs before LP discovery."""

    def __init__(self, retained, max_rank=3):
        self.retained = tuple(retained)
        self.max_rank = max_rank
        self.proofs = {}

    def screen(self, matrices, rank, *, refresh=True):
        core = matrices[list(self.retained)]
        active = np.ones(len(matrices), dtype=bool)
        reused = expired = new = attempted = 0
        for domain in sorted(set(range(len(matrices))) - set(self.retained)):
            old = self.proofs.get(domain)
            if old is not None:
                margin = transfer_rank_proof(old, matrices[domain], core, rank)
                if margin is not None:
                    active[domain] = False
                    reused += 1
                    continue
                self.proofs.pop(domain)
                expired += 1
            if refresh:
                attempted += 1
                proof = find_rank_proof(matrices[domain], core, rank, max_rank=self.max_rank)
                if proof is not None:
                    self.proofs[domain] = proof
                    active[domain] = False
                    new += 1
        return active, dict(reused=reused, expired=expired, new=new, attempted=attempted)
