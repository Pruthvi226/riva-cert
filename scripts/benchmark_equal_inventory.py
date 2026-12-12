"""Complete-inventory comparison and rank-screen audits on independent frozen fits."""

import argparse
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from benchmark_platform import cpu_model, peak_rss_kib
from benchmark_published_optimizers import (
    PosteriorMenu, covariance_milp, outer_approximation, setup_study, timed_catalog,
)
from equal_resource_fw import solve_fw
from riva_cert.acquisition.collective_dominance import convex_collective_margin, rank_aware_certificate
from riva_cert.acquisition.domain_exchange import solve_catalog
from riva_cert.acquisition.inventory_batches import BatchDesign
from riva_cert.acquisition.persistent_dominance import whiten_targets
from riva_cert.acquisition.support_compression import coordinate_support
from riva_cert.risk.annotation_alignment import VOTE, candidate_information, fit_evidence, information_precision


CONFIG = Path("configs/equal_resource_validation.json")


def geometry(study, seed):
    evidence, _, _ = study.opening(seed, 94 if study.name == "officehome" else 64)
    x, g = study.pool.features, study.scoring
    model = fit_evidence(x, evidence, study.mode)
    m = information_precision(x, evidence, model)
    available = study.available[evidence[study.available, VOTE] < 0]
    available = np.random.default_rng(seed).permutation(available)
    _, a, _ = candidate_information(x, evidence, model, available, np.full(len(available), VOTE))
    p = expit(g.features@model.coefficients)
    f = (p*(1-p))[:, None]*g.features
    h = np.einsum("ni,nd,nj->dij", f, g.weights, f)
    return m, h, a


def catalog_of(cost, size, budget):
    return np.asarray([b for b in combinations(range(len(cost)), size) if sum(cost[i] for i in b) <= budget])


def compare(m, h, a, cost, size, budget, spec):
    methods = {}
    seconds, tol = spec["optimizer_seconds"], spec["tolerance"]
    for name in ("exhaustive", "exchange", "cached_exchange"):
        start = perf_counter()
        catalog = catalog_of(cost, size, budget)
        construction = perf_counter()-start
        row = timed_catalog(m, h, a, catalog, name, seconds)
        methods[name] = row | dict(catalog_ms=construction*1000,
                                   total_ms=row["total_ms"]+1000*construction,
                                   first_feasible_ms=row["first_feasible_ms"]+1000*construction)
    ref = methods["exhaustive"]
    for name, fn in (
        ("outer_approximation", lambda: outer_approximation(m, h, a, cost, size, budget, seconds)),
        ("covariance_milp", lambda: covariance_milp(m, h, a, cost, size, budget, seconds)),
        ("frank_wolfe_integer", lambda: solve_fw(m, h, a, cost, size, budget, seconds, tol)),
        ("riva_branch", lambda: BatchDesign(m, h, a, cost).branch(size, budget, tolerance=tol)),
    ):
        start = perf_counter()
        row = fn()
        elapsed = (perf_counter()-start)*1000
        if name == "riva_branch":
            row = row | dict(objective=row["risk"], lower_bound=row["risk"]-tol, gap=tol, certified=True,
                             timed_out=False, batch_evaluations=row["evaluated"])
        methods[name] = row | dict(total_ms=elapsed, catalog_ms=0.)
    optimum = ref["objective"]
    for row in methods.values():
        if row.get("lower_bound") is not None and row["lower_bound"] > optimum+tol:
            raise ArithmeticError("Lower bound exceeds enumerated optimum")
        if row["objective"] < optimum-tol or row["certified"] and row["objective"] > optimum+tol:
            raise ArithmeticError("Solver disagrees with independent enumeration")
    return dict(actions=len(a), width=len(m), domains=len(h), batches=len(catalog), methods=methods)


def rank_audit(m, h, a):
    """Test finite redundancy and compare existing convex and rank certificates."""
    if len(h) < 2:
        return []
    audits = []
    for rank in (1, 2):
        atom_count = 48
        atoms = a[:atom_count]
        batches = catalog_of(np.ones(atom_count, int), rank, rank)
        design = PosteriorMenu(m, h, atoms, batches)
        start = perf_counter()
        score = design.scores(np.arange(len(batches)), list(range(len(h))))
        full_ms = (perf_counter()-start)*1000
        whitened, _ = whiten_targets(m, h)
        largest = np.sort(np.sum(design.actions**2, axis=1))[-rank:].sum()
        cap = np.eye(len(m))*(largest/(1+largest))
        support = coordinate_support(whitened, contrasts=True)
        start = perf_counter()
        bounds, rank_proofs, kept = [], 0, list(range(len(h)))
        finite_only = 0
        # Remove sequentially to avoid circular dependencies among deletions.
        for d in range(len(h)):
            keep = [i for i in kept if i != d]
            if not keep:
                break
            finite_margin = float(np.max(score[:, d]-score[:, keep].max(axis=1)))
            lo, hi, _ = convex_collective_margin(whitened[d], whitened[keep], cap, rank, iterations=24)
            extra = None
            if finite_margin < -1e-8 and lo > 1e-8 and len(keep) >= 3:
                cert = rank_aware_certificate(whitened[d], whitened[keep], rank)
                extra = None if cert is None else float(cert)
                if extra is not None and extra > 0:
                    rank_proofs += 1
            if hi <= -1e-8 or extra is not None and extra > 0:
                kept.remove(d)
            elif finite_margin < -1e-8:
                finite_only += 1
            bounds.append([int(d), finite_margin, float(lo), float(hi), extra])
        proof_ms = (perf_counter()-start)*1000
        start = perf_counter()
        reduced = design.scores(np.arange(len(batches)), kept).max(axis=1)
        reduced_ms = (perf_counter()-start)*1000
        if not np.allclose(reduced, score.max(axis=1), atol=1e-8, rtol=0):
            raise ArithmeticError("Rank audit changed a finite objective")
        audits.append(dict(rank=rank, domains=len(h), candidate_batches=len(batches), support=len(support),
                           tests=bounds, removed=len(h)-len(kept), rank_specific=rank_proofs,
                           finite_only=finite_only, proof_ms=proof_ms, full_ms=full_ms, reduced_ms=reduced_ms))
    return audits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("output", type=Path)
    parser.add_argument("--larger", action="store_true", help="Run the additional 80-action feasibility check")
    args = parser.parse_args()
    spec = json.loads(CONFIG.read_bytes())
    out = []
    with threadpool_limits(limits=1):
        study = setup_study(args.dataset)
        for seed in spec["optimization_seeds"]:
            m, h, a = geometry(study, seed)
            p = spec["optimizer_projection"]
            cases = []
            for n in ([80] if args.larger else spec["optimizer_actions"]):
                cost = np.ones(n, int)
                cost[::3] = 2
                cases.append(compare(m[:p, :p], h[:, :p, :p], a[:n, :p], cost, 3, 4, spec))
            out.append(dict(seed=seed, optimization=cases, rank_audit=[] if args.larger else rank_audit(m, h, a)))
            print(args.dataset, seed, flush=True)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(dict(dataset=args.dataset, cpu=cpu_model(), rss_kib=peak_rss_kib(), runs=out),
                                      separators=(",", ":"), allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
