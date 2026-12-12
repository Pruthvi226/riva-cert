"""Exhaustive and domain-screened search over a finite list of low-rank batches."""

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from riva_cert.acquisition.domain_dominance import positive_top_sum, refine_domains
from riva_cert.acquisition.partners import DomainEnvelopeChoice


class BatchPartnerDesign:
    """Cache the fixed precision and explicitly supplied candidate information factors."""

    def __init__(self, precision, targets, updates, costs):
        self.factor = cholesky(precision, lower=True)
        self.targets = tuple(solve_triangular(self.factor, np.atleast_2d(t).T, lower=True).T
                             for t in targets)
        updates = np.asarray(updates, dtype=float)
        self.costs = np.asarray(costs, dtype=float)
        if (updates.ndim != 3 or updates.shape[1] != len(self.factor) or updates.shape[2] == 0
                or not np.isfinite(updates).all() or self.costs.shape != updates.shape[:1]
                or not np.isfinite(self.costs).all() or np.any(self.costs < 0)
                or not self.targets or any(not t.size for t in self.targets)):
            raise ValueError("Expected finite batch factors and nonnegative costs")
        n, width, k = updates.shape
        if n:
            rhs = updates.transpose(1, 0, 2).reshape(width, n * k)
            self.updates = solve_triangular(self.factor, rhs, lower=True).reshape(width, n, k).transpose(1, 0, 2)
        else:
            self.updates = updates.copy()
        # The Frobenius norm is a conservative cap on each batch operator norm.
        self.norms = np.linalg.norm(self.updates, axis=(1, 2))
        self.prior = np.array([np.sum(t * t) for t in self.targets])

    def select(self, training, budget, training_cost=0, *, method="dense", chunk_size=None, epsilon=0.0):
        if (method not in {"dense", "trace", "independent", "joint", "finite_anchor"} or not np.isfinite(epsilon)
                or epsilon < 0 or (epsilon and method != "joint")
                or not np.isfinite([budget, training_cost]).all() or min(budget, training_cost) < 0
                or (chunk_size is not None and chunk_size <= 0)):
            raise ValueError("Invalid search method, budget, chunk size or epsilon")
        eligible = np.flatnonzero(self.costs + training_cost <= budget)
        if not len(eligible):
            return None
        z = solve_triangular(self.factor, training, lower=True)
        alpha = 1 + z @ z
        direct = tuple(t @ z / np.sqrt(alpha) for t in self.targets)
        residual = self.prior - np.array([g @ g for g in direct])
        rank = min(len(z), self.updates.shape[-1])
        domains = np.arange(len(residual))
        if method in {"trace", "independent", "joint"}:
            anchor = int(np.argmax(residual))
            cap = float(np.max(self.norms[eligible]))
            leverage = (cap / np.hypot(1, cap))**2
            margin = 128 * np.finfo(float).eps * len(z) * max(1, self.prior.max())
            if method == "trace":
                decrement = leverage * max(0., residual[anchor])
            else:
                target, g = self.targets[anchor], direct[anchor]
                decrement = leverage * positive_top_sum(np.linalg.eigvalsh(target @ target.T - np.outer(g, g)), rank)
            domains = np.flatnonzero(residual >= residual[anchor] - decrement - margin)
            if method == "joint":
                domains = refine_domains(self.targets, z, cap, rank, residual, domains, margin,
                                         epsilon=epsilon)
        projected = np.concatenate([self.targets[d] for d in domains], axis=0)
        starts = np.cumsum([0] + [len(self.targets[d]) for d in domains[:-1]])
        block_size = chunk_size or len(eligible)
        winner = (np.inf, int(eligible[0]))
        finite_active = np.zeros(len(domains), dtype=bool)
        anchor_column = int(np.argmax(residual))
        for start in range(0, len(eligible), block_size):
            block = eligible[start:start + block_size]
            u = self.updates[block]
            a_u = u - z[:, None] * ((z @ u) / alpha)[:, None, :]
            gram = np.eye(u.shape[-1]) + u.transpose(0, 2, 1) @ a_u
            target_update = projected @ a_u
            solved = np.linalg.solve(gram, target_update.transpose(0, 2, 1)).transpose(0, 2, 1)
            reduction = np.add.reduceat(np.sum(solved * target_update, axis=-1), starts, axis=-1)
            full = residual[domains] - reduction
            if method == "finite_anchor":
                finite_active |= (full > full[:, anchor_column:anchor_column + 1]).any(axis=0)
            risks = full.max(axis=1)
            index = int(np.argmin(risks))
            winner = min(winner, (float(risks[index]), int(block[index])))
        retained = 1 + int(finite_active.sum()) if method == "finite_anchor" else len(domains)
        return DomainEnvelopeChoice(winner[1], winner[0], len(eligible), len(eligible) * len(domains),
                                    len(eligible), retained)
