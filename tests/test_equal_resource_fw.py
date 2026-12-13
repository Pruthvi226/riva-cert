from itertools import chain, combinations, repeat
from pathlib import Path

import numpy as np


def test_frank_wolfe_bounds_same_minimax_objective(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    from equal_resource_fw import linear_oracle, solve_fw

    m = np.array([[2., .3], [.3, 1.5]])
    a = np.array([[.4, .9], [-.2, .6], [.7, -.5], [.4, .1], [-.6, .2]])
    h = np.array([[[1., .3], [.3, .4]], [[.4, -.1], [-.1, 1.]]])
    costs = np.array([1, 2, 2, 1, 1])
    feasible = [s for s in combinations(range(len(a)), 2) if sum(costs[list(s)]) <= 3]
    optimum = min(np.einsum("dij,ji->d", h, np.linalg.inv(m+a[list(s)].T@a[list(s)])).max()
                  for s in feasible)
    result = solve_fw(m, h, a, costs, 2, 3, 5., 1e-8)
    assert result["certified"]
    assert result["lower_bound"] <= optimum+1e-12 <= result["objective"]+1e-8
    assert abs(result["objective"]-optimum) < 1e-8
    timeout = solve_fw(m, h, a, costs, 2, 3, 0., 1e-8)
    assert timeout["lower_bound"] <= optimum <= timeout["objective"]
    gradient = np.array([1., -7., -6., -.1, 1.])
    forced = np.array([False, False, True, False, False])
    skipped = np.array([False, False, False, True, False])
    best = linear_oracle(gradient, costs, 2, 3, forced, skipped)
    assert gradient@best == min(sum(gradient[list(s)]) for s in feasible if 2 in s and 3 not in s)


def test_optional_batch_backend_matches_exact_branch_at_one_price():
    from riva_cert.acquisition.frank_wolfe import optimize_batch

    m = np.array([[2., .3], [.3, 1.5]])
    atoms = np.array([[.4, .9], [-.2, .6], [.7, -.5], [.4, .1], [-.6, .2]])
    goals = np.array([[[1., .3], [.3, .4]], [[.4, -.1], [-.1, 1.]]])
    args = (m, goals, atoms, np.ones(len(atoms), dtype=int), 2, 2)
    exact = optimize_batch(*args)
    optional = optimize_batch(*args, backend="frank_wolfe")
    timed = optimize_batch(*args, backend="frank_wolfe", seconds=0.)
    assert optional["certified"]
    assert abs(optional["objective"]-exact["objective"]) <= 1e-8
    assert timed["timed_out"]
    assert timed["lower_bound"] <= exact["objective"] <= timed["objective"]+1e-8


def test_timeout_requeues_node_with_its_unique_ticket(monkeypatch):
    from riva_cert.acquisition import frank_wolfe

    # Force timeout after the first child starts. The two children share a bound.
    clock = chain(repeat(0., 20), repeat(10.))
    monkeypatch.setattr(frank_wolfe, "perf_counter", lambda: next(clock))
    original = frank_wolfe.heapq.heappush
    seen = []

    def checked_push(queue, record):
        assert record[1] not in {entry[1] for entry in queue}
        seen.append(record[1])
        original(queue, record)

    monkeypatch.setattr(frank_wolfe.heapq, "heappush", checked_push)
    rng = np.random.default_rng(92)
    atoms = rng.normal(size=(10, 5))
    roots = rng.normal(size=(3, 5, 5))
    result = frank_wolfe.solve_fw(np.eye(5), roots @ roots.swapaxes(1, 2), atoms,
                                 np.ones(10, dtype=int), 4, 4, 1., 1e-8)
    assert result["timed_out"]
    assert len(seen) >= 3
    assert result["lower_bound"] <= result["objective"]
