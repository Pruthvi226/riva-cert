"""Domain constraint generation for a finite inventory of annotation batches."""

from time import perf_counter

import numpy as np


def solve_catalog(domain_count, batch_count, evaluate, *, method, start_domain, chunk_size=512,
                  tolerance=1e-11, seconds=None):
    """Minimize the maximum of domain scores supplied by a shared batched evaluator.

    An unfinished solve returns a feasible incumbent and the best available
    lower bound. Certificates refer to the supplied numeric scores.
    """
    if (domain_count < 1 or batch_count < 1 or not 0 <= start_domain < domain_count or chunk_size < 1
            or method not in {"exhaustive", "exchange", "cached_exchange"}
            or not np.isfinite(tolerance) or tolerance < 0
            or (seconds is not None and (not np.isfinite(seconds) or seconds < 0))):
        raise ValueError("Invalid catalog solver parameters")
    started = perf_counter()
    cutoff = np.inf if seconds is None else started+seconds
    scored = domain_evals = 0
    visited = np.zeros(batch_count, dtype=bool)
    scans = 0

    def fetch(indices, domains):
        nonlocal scored, domain_evals
        values = np.asarray(evaluate(indices, domains), dtype=float)
        if values.shape != (len(indices), len(domains)) or not np.isfinite(values).all():
            raise ValueError("Evaluator did not return finite domain scores for the requested batches")
        visited[indices] = True
        scored += len(indices)
        domain_evals += values.size
        return values

    original = np.arange(domain_count)
    incumbent = 0
    initial = fetch(np.array([incumbent]), original)[0]
    upper = float(initial.max())
    first_ms = 1000*(perf_counter()-started)
    lower = -np.inf
    active = list(original) if method == "exhaustive" else [start_domain]
    if method == "cached_exchange":
        cache = np.empty((batch_count, domain_count))
        known = np.zeros_like(cache, dtype=bool)
        known[0] = True
        cache[0] = initial
    while True:
        restricted = np.inf
        selected = None
        for begin in range(0, batch_count, chunk_size):
            if perf_counter() >= cutoff:
                break
            indices = np.arange(begin, min(begin+chunk_size, batch_count))
            if method == "cached_exchange":
                pending = indices[~known[indices][:, active].all(axis=1)]
                if len(pending):
                    # At most one omitted domain is appended on each iteration.
                    cache[pending, active[-1]] = fetch(pending, [active[-1]])[:, 0]
                    known[pending, active[-1]] = True
                values = cache[indices][:, active]
            else:
                values = fetch(indices, active)
            risks = values.max(axis=1)
            choice = int(risks.argmin())
            if risks[choice] < restricted:
                selected = int(indices[choice])
                restricted = float(risks[choice])
                if method == "exhaustive" and restricted < upper:
                    upper, incumbent = restricted, selected
        else:
            scans += 1
            lower = max(lower, restricted)
            if method == "exhaustive":
                break
            location = np.array([selected])
            if method == "cached_exchange":
                omitted = original[~known[selected]]
                if len(omitted):
                    cache[selected, omitted] = fetch(location, omitted)[0]
                    known[selected, omitted] = True
                scores = cache[selected]
            else:
                scores = fetch(location, original)[0]
            full = float(scores.max())
            if full < upper:
                upper, incumbent = full, selected
            if upper-lower <= tolerance:
                break
            worst = int(scores.argmax())
            if worst in active:
                raise ArithmeticError("Restricted and full scores violate the domain-exchange invariant")
            active.append(worst)
            continue
        break
    gap = upper-lower
    return dict(index=incumbent, objective=upper, lower_bound=None if not np.isfinite(lower) else lower,
                gap=None if not np.isfinite(gap) else max(0., gap), certified=gap <= tolerance,
                elapsed_ms=1000*(perf_counter()-started), first_feasible_ms=first_ms,
                scans=scans, unique_batches=int(visited.sum()), batch_evaluations=scored, domain_evaluations=domain_evals,
                active_domains=list(map(int, active)))
