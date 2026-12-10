"""Batch scoring and inventory-dependent bounds for rank-one information items."""

from fractions import Fraction
from itertools import combinations, islice

import numpy as np
from scipy.linalg import solve_triangular

from .domain_dominance import positive_top_sum
from .persistent_dominance import whiten_targets


def knapsack_upper(values, costs, size, budget):
    """Best additive reward under integer price and cardinality limits."""
    table = {(0, 0): 0}
    for value, price in zip(values, costs, strict=True):
        if value <= 0 or price > budget:
            continue
        for (used, paid), previous in tuple(table.items()):
            if used < size and paid+price <= budget:
                key = used+1, paid+price
                table[key] = max(table.get(key, 0), previous+value)
    return max(table.values())


def gram_radius(gram, costs, size, budget):
    """Bound the largest Gram eigenvalue over all affordable sub-batches."""
    indices = [i for i, price in enumerate(costs) if price <= budget]
    largest = sorted((gram[i][i] for i in indices), reverse=True)
    norm_sum = sum(largest[:size])
    row_bound = max((gram[i][i] + sum(sorted((abs(gram[i][j]) for j in indices
                                            if i != j and costs[i]+costs[j] <= budget), reverse=True)[:size-1])
                     for i in indices), default=0)
    return min(norm_sum, row_bound)


def _contrast_upper(actions, contrast, costs, size, budget, radius):
    shift = max(0, max(sum(abs(x) for j, x in enumerate(row) if i != j) - row[i]
                       for i, row in enumerate(contrast)))
    loss = shift*radius/(1+radius)
    contributions = [sum(row[i]*row[j]*entry for i, line in enumerate(contrast) for j, entry in enumerate(line))
                     + loss*sum(x*x for x in row) for row in actions]
    return knapsack_upper(contributions, costs, size, budget)


def _exact_inventory_anchor(actions, targets, costs, size, budget, anchor, proposals):
    rational = lambda a: [[Fraction(float(x)) for x in row] for row in a]
    assets = rational(actions)
    gram = [[sum(x*y for x, y in zip(a, b, strict=True)) for b in assets] for a in assets]
    radius = gram_radius(gram, costs, size, budget)
    leader = rational(targets[anchor])
    removed = []
    for i in proposals:
        other = rational(targets[i])
        contrast = [[x-y for x, y in zip(a, b, strict=True)] for a, b in zip(leader, other, strict=True)]
        margin = sum(row[j] for j, row in enumerate(contrast))
        if margin >= _contrast_upper(assets, contrast, costs, size, budget, radius):
            removed.append(i)
    return removed, radius


class BatchDesign:
    """Reuse atom inner products across exhaustive, greedy, and bounded search."""

    def __init__(self, precision, targets, actions, costs):
        self.targets, factor = whiten_targets(precision, targets)
        self.actions = solve_triangular(factor, np.asarray(actions).T, lower=True).T
        self.costs = np.asarray(costs, dtype=int)
        if not np.all(self.costs == costs) or (self.costs <= 0).any() or len(self.costs) != len(actions):
            raise ValueError('Expected one strictly positive integer price per item')
        self.size = len(actions)
        self.gram = self.actions @ self.actions.T
        self.projections = self.actions @ self.targets @ self.actions.T
        self.prior = np.trace(self.targets, axis1=1, axis2=2)

    def scores(self, candidates, domains=None, *, mean=False):
        ids = np.asarray(candidates, dtype=int)
        prior = self.prior if domains is None else self.prior[domains]
        if ids.size == 0:
            return np.full(len(ids), prior.mean() if mean else prior.max())
        selected = self.projections if domains is None else self.projections[domains]
        left, right = ids[:, :, None], ids[:, None, :]
        inverse = np.linalg.solve(np.eye(ids.shape[1])+self.gram[left, right],
                                  np.broadcast_to(np.eye(ids.shape[1]), (len(ids), ids.shape[1], ids.shape[1])))
        residuals = prior[:, None] - np.einsum('bnm,dbnm->db', inverse, selected[:, left, right])
        return residuals.mean(axis=0) if mean else residuals.max(axis=0)

    def joint_domains(self, size, budget):
        anchor = int(self.prior.argmax())
        trace_cap = sum(sorted(self.gram.diagonal()[self.costs <= budget], reverse=True)[:size])
        cap = trace_cap/(1+trace_cap)
        keep = [i for i, target in enumerate(self.targets)
                if i == anchor or self.prior[anchor]-self.prior[i] <= cap*positive_top_sum(
                    np.linalg.eigvalsh(self.targets[anchor]-target), size)+1e-11]
        return np.asarray(keep, dtype=int)

    def inventory_domains(self, size, budget, eligible_domains):
        anchor = int(self.prior.argmax())
        radius = gram_radius(self.gram, self.costs, size, budget)
        proposals = [i for i in eligible_domains if i != anchor and self.prior[anchor]-self.prior[i] >
                     _contrast_upper(self.actions, self.targets[anchor]-self.targets[i], self.costs,
                                     size, budget, radius)+1e-11]
        verified, _ = _exact_inventory_anchor(self.actions, self.targets, self.costs, size, budget, anchor,
                                              proposals) if proposals else ([], None)
        return np.asarray([i for i in eligible_domains if i not in verified], dtype=int)

    def exhaustive(self, size, budget, domains=None, *, chunk=4096, tolerance=1e-11):
        eligible = (row for row in combinations(range(self.size), size) if sum(self.costs[i] for i in row) <= budget)
        evaluated, best, ties = 0, np.inf, []
        while batch := list(islice(eligible, chunk)):
            evaluated += len(batch)
            scores = self.scores(batch, domains)
            best = min(best, scores.min())
            ties = [x for x in ties if x[1] <= best+tolerance]
            ties += [(row, float(score)) for row, score in zip(batch, scores, strict=True) if score <= best+tolerance]
        return _solution(best, ties, evaluated)

    def beam(self, size, budget, width, *, mean=False):
        if size < 0 or size > self.size or sum(sorted(self.costs)[:size]) > budget:
            return _solution(np.inf, [], 0)
        states = [()]
        count = 0
        for step in range(size):
            proposed = set()
            for partial in states:
                outside = set(range(self.size))-set(partial)
                paid = sum(self.costs[i] for i in partial)
                for i in outside:
                    remaining = sorted(self.costs[j] for j in outside if j != i)[:size-step-1]
                    if paid+self.costs[i]+sum(remaining) <= budget:
                        proposed.add(tuple(sorted((*partial, i))))
            options = sorted(proposed)
            if not options:
                return _solution(np.inf, [], count)
            values = self.scores(options, mean=mean)
            count += len(options)
            states = [options[j] for j in np.argsort(values, kind='stable')[:width]]
        scored = self.scores(states[:1])
        return _solution(float(scored[0]), [(states[0], float(scored[0]))], count+1)

    def branch(self, size, budget, domains=None, *, tolerance=1e-11):
        start = self.beam(size, budget, 1)
        if not start['ties']:
            return start
        current = self.actions[list(start['ties'][0])]
        posterior = np.linalg.inv(np.eye(current.shape[1])+current.T@current)
        active = self.targets if domains is None else self.targets[domains]
        factors = self.actions@posterior
        gains = np.einsum('ni,dij,nj->dn', factors, active, factors)
        constant = np.einsum('dij,ij->d', active, posterior) + gains[:, list(start['ties'][0])].sum(axis=1)
        upper = np.zeros((self.size+1, size+1, len(active)))
        cheapest = np.full((self.size+1, size+1), np.inf)
        cheapest[:, 0] = 0
        for i in range(self.size):
            valid = min(size, self.size-i)
            upper[i, 1:valid+1] = np.cumsum(np.sort(gains[:, i:], axis=1)[:, -valid:][:, ::-1], axis=1).T
            cheapest[i, 1:valid+1] = np.cumsum(sorted(self.costs[i:])[:valid])
        incumbent, ties = start['risk'], []
        nodes = pruned = scored = 0

        def visit(first, items, paid, affine):
            nonlocal incumbent, ties, nodes, pruned, scored
            nodes += 1
            left = size-len(items)
            if paid+cheapest[first, left] > budget or max(affine-upper[first, left]) > incumbent+tolerance:
                pruned += 1
                return
            if not left:
                value = float(self.scores([items], domains)[0])
                scored += 1
                if value <= incumbent+tolerance:
                    incumbent = min(value, incumbent)
                    ties = [x for x in ties if x[1] <= incumbent+tolerance] + [(items, value)]
                return
            for i in range(first, self.size-left+1):
                visit(i+1, (*items, i), paid+self.costs[i], affine-gains[:, i])

        visit(0, (), 0, constant)
        return _solution(incumbent, ties, scored+start['evaluated']) | dict(nodes=nodes, pruned=pruned,
                                                                           leaves_scored=scored)


def _solution(best, ties, evaluated):
    return dict(risk=float(best), ties=[row for row, _ in sorted(ties)], evaluated=evaluated)
