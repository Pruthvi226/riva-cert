"""Replay fixed-width and expanded predictive searches on common development roles."""

import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from benchmark_platform import cpu_model, peak_rss_kib
from benchmark_published_optimizers import PATHS, PosteriorMenu
from information_risk_data import load_channel
from riva_cert.acquisition.domain_exchange import solve_catalog
from riva_cert.risk.annotation_alignment import VOTE, candidate_information, fit_evidence, information_precision
from run_final_consolidation import evaluate, expanded_roles, scores_for


CONFIG = Path("configs/competitive_benchmark.json")
REPLAY = Path("configs/final_development_replay.json")
METHODS = ("random", "entropy", "badge", "bait", "epig", "bemps", "eer", "activelab",
           "information_narrow", "information_wide")


def buy(study, seed, spec, opening, menus, method):
    x, groups = study.pool.features, study.scoring
    state, initial_cost, _ = opening
    state = state.copy()
    model = fit_evidence(x, state, study.mode)
    oracle = study.open_pool(len(menus), seed, state)
    curve = [evaluate(study, model)[0] | dict(cost=0, planning_cpu=0., planning_wall=0., refit_cpu=0.)]
    cpu_total = wall_total = refit_total = 0.
    for unit, broad in enumerate(menus, 1):
        ids = broad if method == "information_wide" else broad[:spec["narrow_candidates"]]
        kinds = np.full(len(ids), VOTE)
        start_cpu, start_wall = process_time(), perf_counter()
        if method.startswith("information_"):
            _, atoms, _ = candidate_information(x, state, model, ids, kinds)
            precision = information_precision(x, state, model)
            p = expit(groups.features@model.coefficients)
            target_rows = (p*(1-p))[:, None]*groups.features
            targets = np.einsum("ni,nd,nj->dij", target_rows, groups.weights, target_rows)
            design = PosteriorMenu(precision, targets, atoms, np.arange(len(ids))[:, None],
                                   persist_posterior=method == "information_wide")
            result = solve_catalog(len(targets), len(ids), design.scores,
                                   method="cached_exchange" if method == "information_wide" else "exhaustive",
                                   start_domain=int(design.prior.argmax()))
            if not result["certified"]:
                raise ArithmeticError("A finite shortlist did not converge")
            choice = result["index"]
        else:
            score = scores_for(method, study, state, model, ids, kinds,
                               np.random.default_rng([seed, unit]), ([], []))
            if not np.isfinite(score).all():
                raise ArithmeticError(f"Invalid score for {method}")
            choice = int(np.argmax(score))
        cpu_total += process_time()-start_cpu
        wall_total += perf_counter()-start_wall
        index = ids[choice]
        state[index, VOTE] = oracle.purchase(index, VOTE)
        refit_start = process_time()
        model = fit_evidence(x, state, study.mode, start=model.coefficients)
        refit_total += process_time()-refit_start
        metrics, clusters = evaluate(study, model)
        curve.append(metrics | dict(cost=unit, planning_cpu=cpu_total, planning_wall=wall_total,
                                    refit_cpu=refit_total, menu_position=choice))
    return dict(method=method, seed=seed, opening_cost=initial_cost, curve=curve,
                outcome_specimens=clusters)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("camelyon17", "midog25"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    spec = json.loads(CONFIG.read_bytes())
    replay = json.loads(REPLAY.read_bytes())
    runs = []
    with threadpool_limits(limits=1):
        for fold, seeds in enumerate(spec["seeds_by_role"]):
            study = expanded_roles(load_channel(args.dataset, *PATHS, 0, None, replay), fold)
            for seed in seeds:
                opening = study.opening(seed, 64)
                available = study.available[opening[0][study.available, VOTE] < 0].copy()
                rng = np.random.default_rng([seed, 61573])
                rng.shuffle(available)
                # The narrow menu is a prefix of each wider disjoint menu.
                n_steps, wide = spec["budgets"][-1], spec["wide_candidates"]
                n = min(len(available)//n_steps, wide)
                menus = available[:n*n_steps].reshape(n_steps, n)
                if n < spec["narrow_candidates"]:
                    raise ValueError("Insufficient distinct candidates for frozen menus")
                for name in METHODS:
                    runs.append(buy(study, seed, spec, opening, menus, name) | dict(fold=fold))
                print(args.dataset, fold, seed, len(runs), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(dataset=args.dataset, cpu=cpu_model(), peak_rss_kib=peak_rss_kib(),
                                           wide_candidates=n, records=runs),
                                      allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
