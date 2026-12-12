"""Fixed-information partner selection for grouped predictive variance."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from riva_cert.acquisition.domain_dominance import refine_domains


@dataclass(frozen=True)
class PartnerChoice:
    index: int
    risk: float
    evaluated: int


@dataclass(frozen=True)
class DomainCascadeChoice(PartnerChoice):
    domain_evaluations: int
    bound_survivors: int


@dataclass(frozen=True)
class DomainEnvelopeChoice(DomainCascadeChoice):
    active_domains: int


class PartnerDesign:
    """Cache row-wise rank-one actions and target factors W_d = T_d.T @ T_d."""

    def __init__(self, precision, targets, partners, costs):
        precision = np.asarray(precision, dtype=float)
        partners = np.asarray(partners, dtype=float)
        costs = np.asarray(costs, dtype=float)
        if (precision.ndim != 2 or precision.shape[0] != precision.shape[1]
                or not np.isfinite(precision).all()
                or not np.allclose(precision, precision.T, rtol=1e-12, atol=0)):
            raise ValueError("Precision must be symmetric and finite")
        if (partners.ndim != 2 or partners.shape[1] != len(precision)
                or not np.isfinite(partners).all()):
            raise ValueError("Partners must be finite compatible row vectors")
        if costs.shape != (len(partners),) or not np.isfinite(costs).all() or (costs < 0).any():
            raise ValueError("Costs must be finite nonnegative values")
        self.factor = cholesky(precision, lower=True)
        self.costs = costs.copy()
        self.vectors = solve_triangular(self.factor, partners.T, lower=True).T.copy()
        self.scales = np.sqrt(1 + np.einsum("ij,ij->i", self.vectors, self.vectors))
        self.normalized = self.vectors / self.scales[:, None]
        self.targets = tuple(solve_triangular(self.factor, np.atleast_2d(t).T, lower=True).T
                             for t in targets)
        if not self.targets or any(t.size == 0 for t in self.targets):
            raise ValueError("Supply at least one nonempty target factor")
        self.prior = np.array([np.sum(t * t) for t in self.targets])
        self.projections = tuple(self.normalized @ t.T for t in self.targets)
        self.magnitudes = np.stack([np.linalg.norm(g, axis=1) for g in self.projections])
        tolerance = 32 * np.finfo(float).eps * len(self.factor)
        self.zero_target = np.all(self.magnitudes <= tolerance * np.sqrt(self.prior[:, None]), axis=0)

    def _query(self, training):
        query = solve_triangular(self.factor, np.asarray(training, dtype=float), lower=True)
        if query.ndim != 1:
            raise ValueError("Training action must be a single vector")
        return query

    def _eligible(self, budget, training_cost):
        if not np.isfinite([budget, training_cost]).all() or min(budget, training_cost) < 0:
            raise ValueError("Budget and training cost must be finite nonnegative values")
        return np.flatnonzero(self.costs + training_cost <= budget)

    def _reductions(self, query, indices, domains=None):
        alpha = 1 + query @ query
        coupling = self.normalized[indices] @ query
        denominator = 1 - coupling**2 / alpha
        # The equivalent positive sum avoids subtracting nearly parallel directions.
        unstable = denominator < 1e-5
        if unstable.any():
            unit = query / np.linalg.norm(query)
            block = self.normalized[indices[unstable]]
            parallel = block @ unit
            residual = block - parallel[:, None] * unit
            denominator[unstable] = (self.scales[indices[unstable]]**-2
                                     + np.einsum("ij,ij->i", residual, residual)
                                     + parallel**2 / alpha)
            conditional = residual + (parallel / alpha)[:, None] * unit
        for domain in range(len(self.targets)) if domains is None else domains:
            target, projected = self.targets[domain], self.projections[domain]
            direct = target @ query
            residual = projected[indices] - (coupling / alpha)[:, None] * direct
            if unstable.any():
                residual[unstable] = conditional @ target.T
            yield direct @ direct / alpha + np.einsum("ij,ij->i", residual, residual) / denominator

    def _scores(self, query, indices, domains=None):
        worst = np.zeros(len(indices))
        prior_values = self.prior if domains is None else self.prior[domains]
        for prior, reduction in zip(prior_values, self._reductions(query, indices, domains), strict=True):
            worst = np.maximum(worst, prior - reduction)
        return worst

    def residuals(self, training, indices):
        """Return worst-domain residual variances in input index order."""
        return self._scores(self._query(training), np.asarray(indices, dtype=int))

    def training_risk(self, training):
        query = self._query(training)
        alpha = 1 + query @ query
        reductions = [np.linalg.norm(target @ query)**2 / alpha for target in self.targets]
        return float(np.maximum(0, self.prior - reductions).max())

    def interaction(self, training, indices):
        """Return domain-by-partner reductions beyond both singleton reductions."""
        query = self._query(training)
        indices = np.asarray(indices, dtype=int)
        alpha = 1 + query @ query
        training_gain = np.array([np.linalg.norm(target @ query)**2 / alpha for target in self.targets])
        return (np.stack(tuple(self._reductions(query, indices))) - training_gain[:, None]
                - self.magnitudes[:, indices]**2)

    def exhaustive(self, training, budget, training_cost=0, *, chunk_size=None):
        """Exact vectorized search. Use a chunk size to bound temporary memory."""
        eligible = self._eligible(budget, training_cost)
        if chunk_size is not None and chunk_size <= 0:
            raise ValueError("Chunk size must be positive")
        if not len(eligible):
            return None
        query = self._query(training)
        size = chunk_size or len(eligible)
        winner = None
        for start in range(0, len(eligible), size):
            block = eligible[start:start + size]
            scores = self._scores(query, block)
            position = int(np.argmin(scores))
            proposal = PartnerChoice(int(block[position]), float(scores[position]), len(eligible))
            if winner is None or proposal.risk < winner.risk:
                winner = proposal
        return winner

    def restricted(self, training, budget, training_cost=0):
        """Maximize absolute normalized coupling for zero-target partners.

        Equal coupling selects the first pool index. A constant worst-domain
        trace can also make smaller couplings optimal.
        """
        eligible = self._eligible(budget, training_cost)
        if not len(eligible):
            return None
        if not self.zero_target[eligible].all():
            raise ValueError("Restricted retrieval requires zero direct target value")
        query = self._query(training)
        scores = np.abs((self.normalized @ query)[eligible])
        index = int(eligible[np.argmax(scores)])
        return PartnerChoice(index, float(self._scores(query, [index])[0]), 1)

    def _bound(self, direct, coupling, indices, domains=None):
        coupling = np.minimum(np.abs(coupling), 1)
        denominator = np.maximum(1 - coupling**2, np.finfo(float).tiny)
        other = self.magnitudes[:, indices] if domains is None else self.magnitudes[np.ix_(domains, indices)]
        prior = self.prior if domains is None else self.prior[domains]
        with np.errstate(over="ignore", invalid="ignore"):
            gain = (direct**2 + other**2 + 2 * coupling * direct * other) / denominator
        return np.max(prior[:, None] - gain, axis=0), denominator < 1e-5

    def screened(self, training, budget, training_cost=0, *, chunk_size=1024):
        """Apply a per-pair Cauchy lower bound and score survivors exactly."""
        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive")
        eligible = self._eligible(budget, training_cost)
        if not len(eligible):
            return None
        query = self._query(training)
        scaled_query = query / np.sqrt(1 + query @ query)
        direct = np.array([np.linalg.norm(t @ scaled_query) for t in self.targets])[:, None]
        evaluated = 0
        index, risk = int(eligible[0]), np.inf
        tolerance = 64 * np.finfo(float).eps * len(query) * max(1, self.prior.max())
        for start in range(0, len(eligible), chunk_size):
            block = eligible[start:start + chunk_size]
            lower, unstable = self._bound(direct, self.normalized[block] @ scaled_query, block)
            survivors = block[(lower <= risk + tolerance) | unstable]
            if len(survivors):
                values = self._scores(query, survivors)
                position = int(np.argmin(values))
                if values[position] < risk:
                    index, risk = int(survivors[position]), float(values[position])
                evaluated += len(survivors)
        return PartnerChoice(index, risk, evaluated)

    def screened_batch(self, training, budget, training_cost=0, *, seed_size=32):
        """Batch the bounds and seed the incumbent with the strongest lower bounds."""
        if seed_size <= 0:
            raise ValueError("Seed size must be positive")
        eligible = self._eligible(budget, training_cost)
        if not len(eligible):
            return None
        query = self._query(training)
        scaled = query / np.sqrt(1 + query @ query)
        direct = np.array([np.linalg.norm(t @ scaled) for t in self.targets])[:, None]
        lower, unstable = self._bound(direct, (self.normalized @ scaled)[eligible], eligible)
        size = min(seed_size, len(eligible))
        seed = np.sort(np.argpartition(lower, size - 1)[:size])
        values = self._scores(query, eligible[seed])
        pos = int(np.argmin(values))
        winner = (float(values[pos]), int(eligible[seed[pos]]))
        tolerance = 64 * np.finfo(float).eps * len(query) * max(1, self.prior.max())
        retain = (lower <= winner[0] + tolerance) | unstable
        retain[seed] = False
        survivors = eligible[retain]
        if len(survivors):
            values = self._scores(query, survivors)
            pos = int(np.argmin(values))
            winner = min(winner, (float(values[pos]), int(survivors[pos])))
        return PartnerChoice(winner[1], winner[0], size + len(survivors))

    def _envelope_domains(self, direct, gain, alpha, eligible, tolerance):
        """Keep every domain whose training residual can reach the leader's floor."""
        residual = self.prior - gain
        leader = int(np.argmax(residual))
        factor = self.targets[leader]
        g = direct[leader] / np.sqrt(alpha)
        conditional_target_covariance = factor @ factor.T - np.outer(g, g)
        if not np.isfinite(conditional_target_covariance).all():
            return np.arange(len(residual))
        try:
            spectral_ceiling = np.linalg.eigvalsh(conditional_target_covariance)[-1]
        except np.linalg.LinAlgError:
            return np.arange(len(residual))
        if not np.isfinite(spectral_ceiling):
            return np.arange(len(residual))
        leverage_ceiling = 1 - np.max(self.scales[eligible])**-2
        floor = residual[leader] - leverage_ceiling * max(0., spectral_ceiling)
        active = residual >= floor - tolerance
        active[leader] = True
        return np.flatnonzero(active)

    def screened_domains(self, training, budget, training_cost=0, *, seed_size=32, cascade_min=128,
                         domain_envelope=False, joint_envelope=False):
        """Run the domain cascade with optional independent or joint elimination."""
        if min(seed_size, cascade_min) <= 0:
            raise ValueError("Seed size and cascade threshold must be positive")
        eligible = self._eligible(budget, training_cost)
        if not len(eligible):
            return None
        query = self._query(training)
        alpha = 1 + query @ query
        coupling = (self.normalized @ query)[eligible]
        direct = tuple(target @ query for target in self.targets)
        gain = np.array([g @ g for g in direct]) / alpha
        tolerance = 128 * np.finfo(float).eps * len(query) * max(1, self.prior.max())
        domains = None
        active = np.arange(len(direct))
        if (domain_envelope or joint_envelope) and len(active) > 1:
            active = self._envelope_domains(direct, gain, alpha, eligible, tolerance)
            if joint_envelope and len(active) > 1:
                budget_norm = np.sqrt(np.max(self.scales[eligible])**2 - 1)
                active = refine_domains(self.targets, query, budget_norm, 1, self.prior - gain,
                                        active, tolerance)
            if len(active) < len(direct):
                domains = active
        lower, unstable = self._bound(np.sqrt(gain[active])[:, None], coupling / np.sqrt(alpha),
                                      eligible, domains)
        size = min(seed_size, len(eligible))
        seed = np.sort(np.argpartition(lower, size - 1)[:size])
        values = self._scores(query, eligible[seed], domains)
        pos = int(np.argmin(values))
        winner = (float(values[pos]), int(eligible[seed[pos]]))
        retain = (lower <= winner[0] + tolerance) | unstable | ~np.isfinite(lower)
        retain[seed] = False
        bound_survivors = int(retain.sum())
        candidates = np.flatnonzero(retain & ~unstable)
        domain_evaluations = size * len(active)
        if len(candidates) >= cascade_min:
            # Any exact domain residual lower-bounds the worst-domain residual.
            order = active[np.argsort(-(self.prior - gain)[active], kind="stable")]
            denom = 1 - (coupling / np.sqrt(alpha))**2
            for domain in order[:-1]:
                block = self.projections[domain][eligible[candidates]]
                h = coupling[candidates]
                residual = block - (h / alpha)[:, None] * direct[domain]
                reduction = np.einsum("ij,ij->i", residual, residual) / denom[candidates]
                loss = self.prior[domain] - gain[domain] - reduction
                threshold = winner[0] + tolerance / denom[candidates]
                keep = (loss <= threshold) | ~np.isfinite(loss)
                domain_evaluations += len(candidates)
                retain[candidates[~keep]] = False
                candidates = candidates[keep]
                if len(candidates) < cascade_min:
                    break
        survivors = eligible[retain]
        if len(survivors):
            values = self._scores(query, survivors, domains)
            pos = int(np.argmin(values))
            winner = min(winner, (float(values[pos]), int(survivors[pos])))
            domain_evaluations += len(survivors) * len(active)
        if domain_envelope or joint_envelope:
            return DomainEnvelopeChoice(winner[1], winner[0], size + len(survivors),
                                        domain_evaluations, bound_survivors, len(active))
        return DomainCascadeChoice(winner[1], winner[0], size + len(survivors),
                                   domain_evaluations, bound_survivors)


def scalar_residual(precision, targets, training, partner):
    """Direct solve reference, independent of the two-action rank-one formula."""
    updated = precision + np.outer(training, training) + np.outer(partner, partner)
    return float(max(np.sum(factor * np.linalg.solve(updated, factor.T).T)
                     for factor in (np.atleast_2d(t) for t in targets)))
