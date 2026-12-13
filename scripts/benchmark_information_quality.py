"""Run a paired factorial on the original CAMELYON17 development roles."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace

import numpy as np
from scipy.special import expit
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from balanced_factorial_statistics import Outcome
from benchmark_original_riva_scaling import archive, open_state, trajectory
from benchmark_platform import cpu_model, peak_rss_kib
from benchmark_predictive_headroom import calibrate, transform
from information_risk_data import PaidObservations
from riva_cert.acquisition.frank_wolfe import optimize_batch
from riva_cert.acquisition.inventory_batches import BatchDesign
from riva_cert.acquisition.support_compression import coordinate_support
from riva_cert.prototype import checksum
from riva_cert.risk.annotation_alignment import VOTE, candidate_information, fit_evidence, information_precision
from riva_cert.risk.information_alignment import Groups
from scaled_batch_methods import greedy, moments, rank_one, residual


SPEC = Path("configs/original_riva_information_quality.json")
CACHE = Path("runs/scaled/assets/camelyon-expanded.npz")
ROOT = Path("runs/information_quality")
CELLS = {"A": (False, False), "B": (True, False), "C": (False, True), "D": (True, True)}


def subset(groups, ids):
    return Groups(groups.features[ids], groups.domains[ids], groups.units[ids])


def study_data(cfg, replay):
    """Use the same transformation, paid evidence and simulated draws in all cells."""
    start = perf_counter()
    cpu_start = process_time()
    manifest = json.loads(CACHE.with_suffix(".json").read_bytes())
    if checksum(CACHE) != manifest["checksum"]:
        raise ValueError("Expanded training cache has changed")
    with np.load(CACHE, allow_pickle=False) as data:
        domain, units, role, labels = (data[k] for k in ("domains", "units", "role", "truth"))
        features = data["features"]
    original = np.arange(len(role)) < len(role)-manifest["added_rows"]
    fit_roles = np.where(original & (role == "pool"), "pool", "other")
    x = transform(SimpleNamespace(x=features, role=fit_roles), "pca128")
    all_groups = Groups(np.c_[x, np.ones(len(x))], domain, units)
    pool, scoring, outcome = [subset(all_groups, role == s) for s in ("pool", "scoring", "outcome")]
    pool_old, score_old = original[role == "pool"], original[role == "scoring"]
    for g, h in ((pool, scoring), (scoring, outcome), (pool, outcome)):
        if np.intersect1d(g.units, h.units).size:
            raise ValueError("CAMELYON17 patient crosses roles")
    truth = labels[role == "pool"]
    prices = (1, replay["repeat_cost"], replay["reference_cost"])
    rates = np.asarray(replay["error_rates_simulated"])[truth]
    def make_study(seed):
        draws = np.random.default_rng([seed, 98177]).random((len(truth), 2))
        observations = np.column_stack([truth[:, None] ^ (draws < rates[:, None]), truth])

        def oracle(indices):
            def purchase(budget, _seed=0, existing=None):
                access = PaidObservations(observations[indices], prices, budget)
                if existing is not None:
                    access.bought.update(map(tuple, np.argwhere(existing >= 0)))
                return access
            return purchase

        def view(wide, targets):
            ids = np.arange(len(truth)) if wide else np.flatnonzero(pool_old)
            return SimpleNamespace(pool=subset(pool, ids), scoring=targets, outcome=outcome, mode="noisy",
                                   open_pool=oracle(ids), reference_cost=prices[2], available=np.arange(len(ids)),
                                   outcome_reference=labels[role == "outcome"],
                                   score_reference=labels[role == "scoring"][score_old])

        archived = subset(scoring, score_old)
        initial = view(False, archived)
        paid, cost, _, paid_scoring, ratings = open_state(initial, seed, cfg["opening_votes"], cfg, replay)
        if not np.array_equal(np.flatnonzero(pool_old), np.arange(len(paid))):
            raise ValueError("Original acquisition inventory is not a prefix")
        head = fit_evidence(initial.pool.features, paid, initial.mode)
        cutoff, _ = calibrate(paid_scoring, ratings, expit(paid_scoring.features@head.coefficients))
        opening = np.full((len(truth), 3), -1, np.int8)
        opening[:len(paid)] = paid
        priority = np.random.default_rng([seed, 9081]).permutation(len(truth))
        order = priority[opening[priority, VOTE] < 0]
        return view, archived, opening, cost, head, cutoff, order

    metadata = dict(cache=manifest, setup_wall=perf_counter()-start, setup_cpu=process_time()-cpu_start,
                    cpu=cpu_model(), original_pool=int(pool_old.sum()), expanded_pool=len(pool.features),
                    original_scoring=int(score_old.sum()), expanded_scoring=len(scoring.features),
                    outcome_groups=[len(np.unique(outcome.units[outcome.domains == name])) for name in outcome.names])
    return make_study, scoring, Outcome(outcome, labels[role == "outcome"]), metadata


def scoring_samples(scoring, seed, caps):
    order = np.random.default_rng([seed, 944]).permutation(len(scoring.units))
    patients = np.unique(scoring.units)
    per_patient = [order[scoring.units[order] == p] for p in patients]
    for cap in caps:
        yield str(cap), np.concatenate([x if cap == "all" else x[:cap] for x in per_patient])
    for i, p in enumerate(patients):
        yield f"drop-{i+1}", np.flatnonzero(scoring.units != p)


def matrix_probe(study, head, state, order, scoring, seed, cfg):
    start = perf_counter()
    x = study.pool.features
    precision = information_precision(x, state, head)
    _, atoms, _ = candidate_information(x, state, head, order[:cfg["width"]], np.full(cfg["width"], VOTE))
    covariance = np.linalg.inv(precision)
    base = moments(scoring, head, "legacy")
    prior = np.einsum("dij,ji->d", base, covariance)
    reference = (prior-rank_one(covariance, base, atoms)).max(axis=1)
    full_pick = greedy(precision, base, atoms, cfg["batch_size"])
    eig = np.linalg.eigvalsh(base)
    rows = []
    for label, ids in scoring_samples(scoring, seed, cfg["scoring_caps"]):
        group = subset(scoring, ids)
        approx = moments(group, head, "legacy")
        difference = approx-base
        value = np.einsum("dij,ji->d", approx, covariance)
        scores = (value-rank_one(covariance, approx, atoms)).max(axis=1)
        picked = greedy(precision, approx, atoms, cfg["batch_size"])
        objective = float(residual(precision, base, atoms[picked]).max())
        rows.append(dict(sample=label, rows=len(ids), patients=len(np.unique(group.units)),
                         frobenius=(np.linalg.norm(difference, axis=(1, 2))/np.linalg.norm(base, axis=(1, 2))).tolist(),
                         relative_operator=(np.abs(np.linalg.eigvalsh(difference)).max(axis=1)/eig[:, -1]).tolist(),
                         max_eigen_drift=(np.abs(np.linalg.eigvalsh(approx)-eig).max(axis=1)/eig[:, -1]).tolist(),
                         support=len(coordinate_support(approx, contrasts=True)),
                         domain_order=group.names[np.argsort(-value)].tolist(),
                         same_domain_order=bool(np.array_equal(np.argsort(value), np.argsort(prior))),
                         rank_correlation=float(spearmanr(reference, scores).statistic),
                         same_top=int(reference.argmin()) == int(scores.argmin()),
                         batch_overlap=int(np.intersect1d(full_pick, picked).size), full_target_trace=objective))
    return dict(rows=rows, wall=perf_counter()-start)


def select_backend(method, study, head, state, ids, size, rng, cfg):
    started = perf_counter()
    x = study.pool.features
    goals = moments(study.scoring, head, "legacy")
    precision = information_precision(x, state, head)
    _, atoms, _ = candidate_information(x, state, head, ids, np.full(len(ids), VOTE))
    prep_wall = perf_counter()-started
    return solve_backend(method, precision, goals, atoms, size, cfg, prep_wall=prep_wall)[:2]


def solve_backend(method, precision, goals, atoms, size, cfg, *, prep_wall=0.):
    start = perf_counter()
    costs = np.ones(len(atoms), int)
    screening_wall = 0.
    support = len(precision)
    removed = 0
    info = dict(certified=False, lower_bound=None, gap=None, timed_out=False)
    if method == "greedy":
        choice = greedy(precision, goals, atoms, size)
    elif method in ("branch", "screened_branch", "exhaustive"):
        design = BatchDesign(precision, goals, atoms, costs)
        keep = None
        if method == "screened_branch":
            tick = perf_counter()
            support = len(coordinate_support(design.targets, contrasts=True))
            if 0 < support < len(precision):
                raise ValueError("This fitted audit assumes no structural compression")
            keep = design.joint_domains(size, size)
            removed = len(goals)-len(keep)
            screening_wall = perf_counter()-tick
        search = design.exhaustive if method == "exhaustive" else design.branch
        row = search(size, size, keep, tolerance=cfg["tolerance"])
        choice = np.asarray(row["ties"][0])
        info.update(objective=row["risk"], evaluations=row["evaluated"], certified=True,
                    lower_bound=row["risk"]-cfg["tolerance"], gap=cfg["tolerance"])
    else:
        info = optimize_batch(precision, goals, atoms, costs, size, size, backend="frank_wolfe",
                              seconds=cfg["runtime_seconds"], tolerance=cfg["tolerance"])
        choice = np.asarray(info.pop("index"))
    search_wall = perf_counter()-start
    tick = perf_counter()
    value = float(residual(precision, goals, atoms[choice]).max())
    if abs(value-info.get("objective", value)) > cfg["tolerance"] or len(np.unique(choice)) != size:
        raise ArithmeticError("Mismatch against unreduced objective")
    summary = info | dict(objective=value, preparation_wall=prep_wall, search_wall=search_wall,
                          screening_wall=screening_wall, verify_wall=perf_counter()-tick,
                          support=support, removed=removed)
    return choice, summary, value


def profiles(study, head, state, order, cfg):
    rows = []
    for width in cfg["compute_widths"]:
        ids = order if width == "full" else order[:width]
        tick = perf_counter()
        precision = information_precision(study.pool.features, state, head)
        goals = moments(study.scoring, head, "legacy")
        _, atoms, _ = candidate_information(study.pool.features, state, head, ids, np.full(len(ids), VOTE))
        prep = perf_counter()-tick
        methods = (["exhaustive", "greedy", "frank_wolfe", "branch", "screened_branch"]
                   if len(ids) <= 32 else ["greedy", "frank_wolfe"])
        optimum = None
        for method in methods:
            _, row, value = solve_backend(method, precision, goals, atoms, cfg["batch_size"], cfg, prep_wall=prep)
            if method == "exhaustive":
                optimum = value
            if optimum is not None and (value < optimum-cfg["tolerance"] or
                                        (row["certified"] and abs(value-optimum) > cfg["tolerance"])):
                raise ArithmeticError("Solver disagrees with complete finite catalog")
            if optimum is not None and row["lower_bound"] is not None and row["lower_bound"] > optimum+cfg["tolerance"]:
                raise ArithmeticError("Solver bound exceeds complete finite catalog")
            rows.append(dict(width=width, candidates=len(ids), method=method, regret=None if optimum is None else
                             value-optimum, **row))
    return rows


def run(command, cell):
    config = SPEC.read_bytes().replace(b"\r\n", b"\n")
    cfg = json.loads(config)
    replay = json.loads(Path("configs/final_development_replay.json").read_bytes())
    start = process_time()
    make_study, scoring, outcome, metadata = study_data(cfg, replay)
    protocol = dict(configuration=sha256(config).hexdigest(), cache=metadata["cache"]["checksum"], revision=2,
                    command=command, cell=cell)
    path = ROOT/f"{command}-{cell}.json"
    result = json.loads(path.read_bytes()) if path.exists() else dict(protocol=protocol, metadata=metadata, rows={})
    if result["protocol"] != protocol:
        raise ValueError("Refusing to use a checkpoint from a different protocol")
    for seed in cfg["seeds"] if command == "factorial" else cfg["seeds"][:2]:
        view, archived, opening, cost, head, cutoff, global_order = make_study(seed)
        wide, rich = CELLS[cell]
        if command == "factorial":
            targets = [("primary", scoring if rich else archived, cfg["methods"])]
        elif command == "caps":
            targets = [(label, subset(scoring, ids), cfg["cap_methods"])
                       for label, ids in scoring_samples(scoring, seed, cfg["scoring_caps"])
                       if not label.startswith("drop")]
        elif command == "compute":
            targets = [("width24", scoring, cfg["compute_methods"])]
        else:
            targets = []
        order = global_order if wide else global_order[global_order < metadata["original_pool"]]
        ids = slice(None) if wide else slice(metadata["original_pool"])
        study = view(wide, scoring)
        if command in {"compute", "caps"}:
            key = f"{seed}/diagnostic"
            if key not in result["rows"]:
                result["rows"][key] = profiles(study, head, opening[ids], order, cfg) if command == "compute" else (
                    matrix_probe(study, head, opening[ids], order, scoring, seed, cfg))
                archive(path, result)
        for label, target, methods in targets:
            study = view(wide, target)
            for method in methods:
                key = f"{seed}/{label}/{method}"
                if key in result["rows"]:
                    continue
                if process_time()-start > cfg["max_cpu_seconds_per_job"]:
                    raise RuntimeError("Reached the process CPU cap after the last complete trajectory")
                args = (method, study, seed, opening[ids], cost, order, cutoff, head)
                if command == "compute":
                    row = trajectory(*args, 24, cfg, outcome, selector=select_backend)
                else:
                    row = trajectory(*args, cfg["width"], cfg, outcome)
                if row["points"][-1]["cost"] != cost+cfg["horizon"]:
                    raise ValueError("Unexpected annotation cost")
                result["rows"][key] = row
                archive(path, result)
                print(cell, key, flush=True)
    result.update(process_cpu=process_time()-start, peak_rss_kib=peak_rss_kib(), complete=True)
    archive(path, result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("factorial", "caps", "compute"))
    parser.add_argument("cell", choices=CELLS)
    options = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1):
        run(options.command, options.cell)
