"""Compare finite-domain exchange and published mathematical formulations."""

import argparse
from itertools import combinations
import json
from math import comb
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from scipy.special import expit
from threadpoolctl import threadpool_limits

from benchmark_platform import cpu_model, peak_rss_kib
from information_risk_data import load_channel, load_office
from riva_cert.acquisition.domain_exchange import solve_catalog
from riva_cert.acquisition.inventory_batches import BatchDesign
from riva_cert.acquisition.persistent_dominance import whiten_targets
from riva_cert.risk.annotation_alignment import (
    VOTE, candidate_information, fit_evidence, information_precision,
)


PATHS = (Path("checkpoints/recovered_cps_v2/restored"), Path("checkpoints/recovered_replay_v1/restored"),
         Path("runs/information_risk_sources"))
TOL = 1e-8
EPIGRAPH_SCALE = 10_000.


def setup_study(name):
    spec = json.loads(Path("configs/final_development_replay.json").read_bytes())
    if name == "officehome":
        return load_office(Path("checkpoints/officehome_workbench"), 0)
    return load_channel(name, *PATHS, 0, None, spec)


def information_geometry(name):
    study = setup_study(name)
    evidence, _, _ = study.opening(95731, 94 if name == "officehome" else 64)
    x, g = study.pool.features, study.scoring
    model = fit_evidence(x, evidence, study.mode)
    precision = information_precision(x, evidence, model)
    available = study.available[evidence[study.available, VOTE] < 0]
    _, actions, _ = candidate_information(x, evidence, model, available, np.full(len(available), VOTE))
    p = expit(g.features@model.coefficients)
    factors = (p*(1-p))[:, None]*g.features
    targets = np.einsum("ni,nd,nj->dij", factors, g.weights, factors)
    # The scope is one first-vote inventory. Transfer cost stress uses fixed assigned prices.
    costs = np.ones(len(actions), dtype=int)
    return precision, targets, actions, costs, study.provenance


class PosteriorMenu:
    def __init__(self, precision, targets, actions, catalog, *, persist_posterior=False):
        self.targets, factor = whiten_targets(precision, targets)
        self.actions = solve_triangular(factor, actions.T, lower=True).T
        self.prior = self.targets.trace(axis1=1, axis2=2)
        self.catalog = catalog
        self.factors = None
        if persist_posterior:
            self.factors = np.empty((len(catalog), catalog.shape[1], catalog.shape[1]))
            self.seen = np.zeros(len(catalog), bool)
        self.factorizations = 0

    def scores(self, indices, domains):
        values = self.actions[self.catalog[indices]]
        size = values.shape[1]
        if self.factors is None:
            inv = np.linalg.inv(np.eye(size)+values@values.swapaxes(-1, -2))
            self.factorizations += len(indices)
        else:
            unknown = ~self.seen[indices]
            selected = values[unknown]
            self.factors[indices[unknown]] = np.linalg.inv(np.eye(size)+selected@selected.swapaxes(-1, -2))
            self.seen[indices[unknown]] = True
            inv = self.factors[indices]
            self.factorizations += int(unknown.sum())
        # Project only requested targets. Hold the identical Woodbury kernel fixed.
        projections = (values[:, None]@self.targets[None, domains])@values[:, None].swapaxes(-1, -2)
        return self.prior[domains]-np.einsum("bij,bdij->bd", inv, projections)


def finite_menu(n, size, count, seed):
    rng = np.random.default_rng(seed)
    if size == 1:
        return rng.permutation(n)[:count, None]
    if comb(n, size) < count:
        raise ValueError("Catalog exceeds the number of distinct possible batches")
    rows = {}
    while len(rows) < count:
        rows[tuple(sorted(rng.choice(n, size, replace=False)))] = None
    return np.asarray(list(rows))


def timed_catalog(precision, targets, actions, catalog, method, seconds):
    start = perf_counter()
    design = PosteriorMenu(precision, targets, actions, catalog, persist_posterior=method == "cached_exchange")
    prep = perf_counter()-start
    row = solve_catalog(len(targets), len(catalog), design.scores, method=method,
                        start_domain=int(design.prior.argmax()), tolerance=TOL, seconds=max(0., seconds-prep))
    return row | dict(setup_ms=1000*prep, total_ms=1000*(perf_counter()-start),
                      first_feasible_ms=row["first_feasible_ms"]+1000*prep, posterior_solves=design.factorizations,
                      nodes=None, timed_out=not row["certified"])


def risk_and_tangents(precision, goals, actions, selected):
    covariance = np.linalg.inv(precision+actions[selected].T@actions[selected])
    values = np.einsum("dij,ji->d", goals, covariance)
    weighted = actions@covariance
    slopes = -np.einsum("ni,dij,nj->dn", weighted, goals, weighted)
    return values, slopes, values-slopes[:, selected].sum(axis=1)


def outer_approximation(precision, goals, actions, costs, size, budget, seconds):
    start = perf_counter()
    count = len(actions)
    chosen = np.argsort(costs, kind="stable")[:size]
    f, slopes, offsets = risk_and_tangents(precision, goals, actions, chosen)
    upper, lower = float(max(f)), 0.
    best = chosen.copy()
    first = 1000*(perf_counter()-start)
    constraints = [np.r_[np.ones(count), 0.], np.r_[costs, 0.]]
    cap, low = [size, budget], [size, -np.inf]
    scans, nodes = 0, 0
    seen = {tuple(sorted(chosen))}
    while upper-lower > TOL:
        remaining = seconds-(perf_counter()-start)
        if remaining <= 0:
            break
        constraints.extend(np.c_[EPIGRAPH_SCALE*slopes, -np.ones(len(goals))])
        cap.extend(-EPIGRAPH_SCALE*offsets)
        low.extend([-np.inf]*len(goals))
        result = milp(np.r_[np.zeros(count), 1.], integrality=np.r_[np.ones(count), 0],
                      bounds=Bounds(np.zeros(count+1), np.r_[np.ones(count), np.inf]),
                      constraints=LinearConstraint(constraints, low, cap),
                      options={"mip_rel_gap": 0., "time_limit": remaining, "threads": 1})
        nodes += int(getattr(result, "mip_node_count", None) or 0)
        dual = getattr(result, "mip_dual_bound", None)
        if dual is not None and np.isfinite(dual):
            lower = max(lower, float(dual)/EPIGRAPH_SCALE)
        if result.x is None:
            break
        chosen = np.flatnonzero(result.x[:count] > .5)
        if len(chosen) != size or costs[chosen].sum() > budget:
            raise ArithmeticError("MILP returned an invalid design")
        f, slopes, offsets = risk_and_tangents(precision, goals, actions, chosen)
        scans += 1
        full = float(max(f))
        if full < upper:
            upper, best = full, chosen
        key = tuple(chosen)
        if key in seen:
            break
        seen.add(key)
    elapsed = 1000*(perf_counter()-start)
    return dict(index=best.tolist(), objective=upper, lower_bound=lower, gap=max(0., upper-lower),
                certified=upper-lower <= TOL, total_ms=elapsed, first_feasible_ms=first,
                domain_evaluations=(scans+1)*len(goals), batch_evaluations=scans+1, nodes=nodes,
                scans=scans, timed_out=elapsed >= seconds*1000 and upper-lower > TOL)


def covariance_milp(precision, goals, atoms, costs, size, budget, seconds):
    """Inverse information identity and binary McCormick products."""
    start = perf_counter()
    f, _, _ = risk_and_tangents(precision, goals, atoms, np.argsort(costs)[:size])
    first = (perf_counter()-start)*1000
    n, p = atoms.shape
    products = np.einsum("ni,nj->nij", atoms, atoms)
    nz = n+(n+1)*p*p+1
    cov = np.arange(n, n+p*p).reshape(p, p)
    mixed = np.arange(n+p*p, nz-1).reshape(n, p, p)
    # Each covariance entry is bounded in absolute value by ||precision^-1||_2.
    width = float(np.trace(np.linalg.inv(precision)))
    matrix = lil_matrix((2+p*p+len(goals)+4*n*p*p, nz))
    lo = np.full(matrix.shape[0], -np.inf)
    hi = np.full(matrix.shape[0], np.inf)
    matrix[0, :n], lo[0], hi[0] = np.ones(n), size, size
    matrix[1, :n], hi[1] = costs, budget
    row = 2
    for i in range(p):
        for j in range(p):
            matrix[row, cov[:, j]] = precision[i]
            matrix[row, mixed[:, :, j].ravel()] = products[:, i].ravel()
            lo[row] = hi[row] = int(i == j)
            row += 1
    for goal in goals:
        matrix[row, cov.ravel()] = EPIGRAPH_SCALE*goal.T.ravel()
        matrix[row, -1], hi[row] = -1., 0.
        row += 1
    for i in range(n):
        for j, k in np.ndindex(p, p):
            w, v = mixed[i, j, k], cov[j, k]
            matrix[row, [w, i]], hi[row] = [1., -width], 0.
            matrix[row+1, [w, i]], hi[row+1] = [-1., -width], 0.
            matrix[row+2, [w, v, i]], hi[row+2] = [1., -1., width], width
            matrix[row+3, [w, v, i]], hi[row+3] = [-1., 1., width], width
            row += 4
    objective = np.r_[np.zeros(nz-1), 1.]
    limit = max(.001, seconds-(perf_counter()-start))
    result = milp(objective, integrality=np.r_[np.ones(n), np.zeros(nz-n)],
                  bounds=Bounds(np.r_[np.zeros(n), np.full(nz-n-1, -width), 0.],
                                np.r_[np.ones(n), np.full(nz-n-1, width), np.inf]),
                  constraints=LinearConstraint(matrix.tocsr(), lo, hi),
                  options={"mip_rel_gap": 0., "time_limit": limit, "threads": 1})
    chosen = np.argsort(costs)[:size] if result.x is None else np.flatnonzero(result.x[:n] > .5)
    if len(chosen) != size or costs[chosen].sum() > budget:
        raise ArithmeticError("Invalid McCormick MILP incumbent")
    upper = min(float(max(f)), float(max(risk_and_tangents(precision, goals, atoms, chosen)[0])))
    dual = getattr(result, "mip_dual_bound", None)
    lower = max(0., float(dual)/EPIGRAPH_SCALE) if dual is not None and np.isfinite(dual) else 0.
    return dict(objective=upper, lower_bound=lower, gap=max(0., upper-lower), certified=upper-lower <= TOL,
                total_ms=1000*(perf_counter()-start), first_feasible_ms=first,
                batch_evaluations=2, domain_evaluations=2*len(goals),
                nodes=int(getattr(result, "mip_node_count", None) or 0), timed_out=result.status == 1)


def run(name):
    precision, goals, actions, costs, provenance = information_geometry(name)
    rows = []
    cases = [(100, 1), (1000, 2), (10000, 4), (30000, 4)]
    for n, size in cases:
        batches = finite_menu(len(actions), size, n, 5883+n)
        models = {}
        for name_key in ("exhaustive", "exchange", "cached_exchange"):
            samples = [timed_catalog(precision, goals, actions, batches, name_key, 20) for _ in range(3)]
            sorted_samples = sorted(samples, key=lambda x: x["total_ms"])
            models[name_key] = sorted_samples[1] | dict(runtime_samples_ms=[x["total_ms"] for x in samples])
        rows.append(dict(case=f"catalog_{n}", batches=len(batches), items=len(actions), size=size,
                         domains=len(goals), width=len(precision), budget=size, methods=models))
    if name == "midog25":
        rng = np.random.default_rng(118737)
        # Stress test domain switching using actual trained-model atoms with constructed PSD targets.
        vectors = rng.normal(size=(24, 3, len(precision)))
        stress_goals = np.einsum("drp,drq->dpq", vectors, vectors)
        covariance = np.linalg.inv(precision)
        stress_goals /= np.einsum("dij,ji->d", stress_goals, covariance)[:, None, None]
        batches = finite_menu(len(actions), 6, 10000, 230981)
        models = {key: timed_catalog(precision, stress_goals, actions, batches, key, 20)
                  for key in ("exhaustive", "exchange", "cached_exchange")}
        rows.append(dict(case="synthetic_targets_24", batches=len(batches), items=len(actions), size=6,
                         domains=len(stress_goals), width=len(precision), budget=6, methods=models))
    # Same small complete feasible set for the two published MILP adaptations.
    for dim, n, size in ((3, 18, 3), (5, 24, 4)):
        a, g, p = actions[:n, :dim], goals[:, :dim, :dim], precision[:dim, :dim]
        prices = costs[:n].copy()
        prices[::3] = 2
        budget = size+1
        batches = np.array([b for b in combinations(range(n), size) if prices[list(b)].sum() <= budget])
        dense = timed_catalog(p, g, a, batches, "exhaustive", 20)
        methods = {"exhaustive": dense, "exchange": timed_catalog(p, g, a, batches, "exchange", 20),
                   "cached_exchange": timed_catalog(p, g, a, batches, "cached_exchange", 20),
                   "outer_approximation": outer_approximation(p, g, a, prices, size, budget, 12),
                   "covariance_milp": covariance_milp(p, g, a, prices, size, budget, 12)}
        start = perf_counter()
        branch = BatchDesign(p, g, a, prices).branch(size, budget)
        methods["riva_branch"] = dict(objective=branch["risk"], lower_bound=branch["risk"], gap=0.,
                                      certified=True, total_ms=1000*(perf_counter()-start), nodes=branch["nodes"],
                                      batch_evaluations=branch["evaluated"], timed_out=False)
        rows.append(dict(case=f"complete_{n}", batches=len(batches), items=n, size=size, domains=len(g),
                         width=dim, budget=budget, methods=methods))
    for case in rows:
        dense = case["methods"]["exhaustive"]
        verified = [m["objective"] for m in case["methods"].values() if m["certified"]]
        reference = dense["objective"] if dense["certified"] else min(verified, default=dense["objective"])
        for method in case["methods"].values():
            if (method["certified"] and abs(method["objective"]-reference) > TOL
                    or method["lower_bound"] is not None and method["lower_bound"] > reference+TOL):
                raise ArithmeticError(f"Incorrect result on {case['case']}, exhaustive {reference}: {method}")
    return dict(dataset=name, source=provenance, cpu=cpu_model(), peak_rss_kib=peak_rss_kib(), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("officehome", "camelyon17", "cifar10n", "midog25"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        result = run(args.dataset)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
