"""Frank–Wolfe node relaxations for a cardinality/price-constrained binary design."""

import heapq
from time import perf_counter

import numpy as np
from scipy.special import logsumexp


def linear_oracle(gradient, costs, size, budget, fixed, banned):
    """Exact linear oracle for two integer prices, with inherited binary fixings."""
    indices = np.flatnonzero(~(fixed | banned))
    prices = sorted(set(costs))
    if len(prices) != 2:
        raise ValueError("This oracle requires two prices")
    left = size-int(fixed.sum())
    money = budget-int(costs[fixed].sum())
    if left < 0 or money < 0 or left > len(indices):
        return None
    parts = [indices[costs[indices] == p] for p in prices]
    parts = [p[np.argsort(gradient[p], kind="stable")] for p in parts]
    prefix = [np.r_[0., np.cumsum(gradient[p])] for p in parts]
    options = [(prefix[0][j]+prefix[1][left-j], j) for j in range(left+1)
               if j <= len(parts[0]) and left-j <= len(parts[1])
               and j*prices[0]+(left-j)*prices[1] <= money]
    if not options:
        return None
    _, j = min(options)
    vertex = fixed.astype(float)
    vertex[parts[0][:j]] = 1.
    vertex[parts[1][:left-j]] = 1.
    return vertex


def solve_fw(precision, goals, atoms, costs, size, budget, seconds, tolerance):
    """Bound the original max by a smooth convex lower envelope at every node."""
    start = perf_counter()
    n = len(atoms)
    tau = tolerance/20
    risk_calls = fw_calls = processed = 0

    def oracle(gradient, fixed, banned):
        nonlocal fw_calls
        fw_calls += 1
        return linear_oracle(gradient, costs, size, budget, fixed, banned)

    def evaluate(x):
        nonlocal risk_calls
        risk_calls += 1
        covariance = np.linalg.inv(precision+atoms.T@(x[:, None]*atoms))
        scores = np.einsum("dij,ji->d", goals, covariance)
        max_score = float(scores.max())
        scaled = (scores-max_score)/tau
        normalizer = logsumexp(scaled)
        mix = np.exp(scaled-normalizer)
        moment = atoms@covariance
        gradient = -np.einsum("ni,ij,nj->n", moment, np.tensordot(mix, goals, axes=1), moment)
        return max_score, max_score+tau*(normalizer-np.log(len(goals))), gradient

    zero = np.zeros(n, bool)
    incumbent = oracle(np.zeros(n), zero, zero)
    if incumbent is None:
        raise ValueError("Infeasible optimization benchmark")
    upper = evaluate(incumbent)[0]
    first = perf_counter()-start
    queue = [(0., 0, zero, zero, incumbent)]
    serial = 0
    # Any node whose explained gap falls below tolerance can be closed at its bound.
    closed_lower = np.inf
    while queue and perf_counter()-start < seconds:
        inherited, _, fixed, banned, x = heapq.heappop(queue)
        if inherited >= upper-tolerance:
            closed_lower = min(closed_lower, inherited)
            continue
        processed += 1
        bound = inherited
        for iteration in range(12):
            _, envelope, gradient = evaluate(x)
            vertex = oracle(gradient, fixed, banned)
            tangent = envelope + gradient@(vertex-x)
            bound = max(bound, float(tangent))
            value = evaluate(vertex)[0]
            if value < upper:
                upper, incumbent = value, vertex
            if bound >= upper-tolerance or perf_counter()-start >= seconds:
                break
            if np.abs(vertex-x).max() <= 1e-12:
                break
            # Backtracking on the smooth objective keeps every iterate feasible.
            step = 2/(iteration+2)
            for _ in range(8):
                trial = x+step*(vertex-x)
                if evaluate(trial)[1] <= envelope or step <= .015625:
                    x = trial
                    break
                step *= .5
        if bound >= upper-tolerance:
            closed_lower = min(closed_lower, bound)
            continue
        if perf_counter()-start >= seconds:
            heapq.heappush(queue, (bound, serial, fixed, banned, x))
            break
        undecided = np.flatnonzero(~(fixed | banned))
        if not len(undecided):
            closed_lower = min(closed_lower, evaluate(x)[0])
            continue
        j = undecided[np.argmin(abs(x[undecided]-.5))]
        for take in (False, True):
            child_fixed, child_banned = fixed.copy(), banned.copy()
            (child_fixed if take else child_banned)[j] = True
            child = oracle(gradient, child_fixed, child_banned)
            if child is not None:
                serial += 1
                heapq.heappush(queue, (bound, serial, child_fixed, child_banned, child))
    lower = min(upper, closed_lower, queue[0][0] if queue else np.inf)
    elapsed = perf_counter()-start
    return dict(index=np.flatnonzero(incumbent).tolist(), objective=upper, lower_bound=lower,
                gap=upper-lower, certified=upper-lower <= tolerance, timed_out=bool(queue and elapsed >= seconds),
                total_ms=1000*elapsed, first_feasible_ms=1000*first, nodes=processed,
                domain_evaluations=risk_calls*len(goals), linear_oracle_calls=fw_calls)
