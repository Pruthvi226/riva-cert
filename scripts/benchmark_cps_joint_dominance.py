"""Frozen competitive comparison for pairwise spectral domain elimination."""

import argparse
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from benchmark_cps_release import instance
from benchmark_platform import cpu_model, peak_rss_kib
from riva_cert.acquisition.batch_partners import BatchPartnerDesign
from riva_cert.acquisition.partners import PartnerDesign


def matrices(config, seed, scenario, n, domains):
    if scenario == "correlated":
        rng = np.random.default_rng(seed)
        p, r = config["width"], config["target_rank"]
        common = rng.normal(size=(r, p)) / np.sqrt(r * p)
        targets = np.stack([common] + [(.985 - .0002 * d) * common
                                      + .005 * rng.normal(size=(r, p)) / np.sqrt(r * p)
                                      for d in range(1, domains)])
        return (np.eye(p), targets, rng.normal(size=(n, p)) / np.sqrt(p),
                rng.normal(size=(config["queries"], p)) / np.sqrt(p), rng.integers(1, 5, n))
    source = "isotropic" if scenario == "separated" else scenario
    generated = {**config, "targets": {source: domains}}
    m, t, v, q, costs, _ = instance(seed, config["width"], n, source, generated)
    if scenario == "separated":
        t[0] *= 2
    return m, t, v, q, costs


def time_searches(methods, queries, budgets, seed, audit):
    for method in methods.values():
        method(queries[0], budgets[0])
    observations = []
    names = list(methods)
    for step, q in enumerate(queries):
        b = budgets[step % len(budgets)]
        timing, results = {}, {}
        shift = (seed + step) % len(names)
        for name in names[shift:] + names[:shift]:
            start = perf_counter()
            results[name] = methods[name](q, b)
            timing[name] = (perf_counter() - start) * 1000
        exact = results["dense"]
        row = {}
        for name, result in results.items():
            actual = audit(q, result.index) if audit is not None else result.risk
            row[name] = dict(query_ms=timing[name], same_index=result.index == exact.index,
                             error=abs(actual - exact.risk), actual_regret=max(0., actual - exact.risk),
                             domains=getattr(result, "active_domains", None),
                             domain_evaluations=getattr(result, "domain_evaluations", None))
        observations.append(row)
    return observations


def rank_one(config, scenario, n, domains, seed):
    m, t, v, q, costs = matrices(config, seed, scenario, n, domains)
    costs[0] = 1
    start = perf_counter()
    design = PartnerDesign(m, t, v, costs)
    setup_ms = (perf_counter() - start) * 1000
    methods = {
        "dense": lambda u, b: design.exhaustive(u, b, 1),
        "chunked": lambda u, b: design.exhaustive(u, b, 1, chunk_size=config["chunk_size"]),
        "streaming": lambda u, b: design.screened(u, b, 1),
        "batched": lambda u, b: design.screened_batch(u, b, 1),
        "cascade": lambda u, b: design.screened_domains(u, b, 1),
        "independent": lambda u, b: design.screened_domains(u, b, 1, domain_envelope=True),
        "joint": lambda u, b: design.screened_domains(u, b, 1, joint_envelope=True),
    }
    return setup_ms, time_searches(methods, q, config["budgets"], seed, None)


def batch_case(config, rank, n, domains, seed, *, enumerated=False):
    m, t, _, queries, _ = matrices(config, seed, "correlated", 1, domains)
    rng = np.random.default_rng(seed + 9)
    p = config["width"]
    if enumerated:
        action_count = config["enumerated_actions"]
        actions = rng.normal(size=(action_count, p)) / np.sqrt(p * rank)
        combos = np.array(list(combinations(range(action_count), rank)))
        factors = actions[combos].transpose(0, 2, 1)
        costs = rng.integers(1, 3, action_count)[combos].sum(axis=1)
        budgets = [1 + int(costs.min()), 1 + rank * 2]
    else:
        factors = rng.normal(size=(n, p, rank)) / np.sqrt(p * rank)
        costs = rng.integers(1, 5, n)
        costs[0] = 1
        budgets = config["budgets"]
    start = perf_counter()
    design = BatchPartnerDesign(m, t, factors, costs)
    setup_ms = (perf_counter() - start) * 1000
    methods = {kind: (lambda q, b, method=kind: design.select(q, b, 1, method=method,
                                                             chunk_size=config["chunk_size"]))
               for kind in ("trace", "independent", "joint")}
    methods["dense"] = lambda q, b: design.select(q, b, 1)
    methods["chunked"] = lambda q, b: design.select(q, b, 1, chunk_size=config["chunk_size"])
    if enumerated:
        methods["finite_anchor"] = lambda q, b: design.select(q, b, 1, method="finite_anchor",
                                                              chunk_size=config["chunk_size"])
    for fraction in config["epsilon_fractions"]:
        eps = fraction * design.prior.max()
        methods[f"eps_{fraction}"] = lambda q, b, epsilon=eps: design.select(
            q, b, 1, method="joint", chunk_size=config["chunk_size"], epsilon=epsilon)

    def audit(q, index):
        u = factors[index]
        precision = m + np.outer(q, q) + u @ u.T
        return max(np.trace(target @ np.linalg.solve(precision, target.T)) for target in t)

    observations = time_searches(methods, queries, budgets, seed, audit)
    for row in observations:
        for fraction in config["epsilon_fractions"]:
            row[f"eps_{fraction}"]["epsilon"] = float(fraction * design.prior.max())
    return len(costs), setup_ms, observations


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["scenario"], row["rank"], row["candidates"], row["domains"]), []).append(row)
    summary = []
    for (scenario, rank, n, domains), items in groups.items():
        observations = [obs for item in items for obs in item["observations"]]
        setup = median(x["setup_ms"] for x in items)
        methods = {}
        for name in observations[0]:
            records = [r[name] for r in observations]
            values = dict(query_ms=median(r["query_ms"] for r in records),
                          index_matches=sum(r["same_index"] for r in records),
                          max_error=max(r["error"] for r in records))
            if records[0]["domains"] is not None:
                values["active_domains"] = median(r["domains"] for r in records)
                values["domain_evaluations"] = median(r["domain_evaluations"] for r in records)
            if name.startswith("eps_"):
                values["max_regret_fraction_of_certificate"] = max(
                    r["actual_regret"] / r["epsilon"] for r in records)
            methods[name] = values
        previous = min(v["query_ms"] for key, v in methods.items() if key not in {"joint"} and not key.startswith("eps_"))
        new = methods["joint"]["query_ms"]
        shared = setup / len(items[0]["observations"])
        summary.append(dict(scenario=scenario, rank=rank, candidates=n, domains=domains,
                            queries=len(observations), setup_ms=setup, speedup_vs_fastest=previous/new,
                            amortized_speedup=(previous + shared)/(new + shared), methods=methods))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    args = parser.parse_args()
    payload = Path("configs/cps_joint_dominance.json").read_bytes()
    config = json.loads(payload)
    rows = []
    with threadpool_limits(limits=config["threads"]):
        for scenario, n, d in config["rank_one_cases"]:
            for seed in config["seeds"]:
                setup, obs = rank_one(config, scenario, n, d, seed)
                rows.append(dict(scenario=scenario, rank=1, candidates=n, domains=d,
                                 seed=seed, setup_ms=setup, observations=obs))
        for rank, n, d in [*config["batch_cases"], [config["enumerated_rank"], 0, 8]]:
            for seed in config["seeds"]:
                size, setup, obs = batch_case(config, rank, n, d, seed, enumerated=n == 0)
                rows.append(dict(scenario="enumerated" if n == 0 else "rank-k correlated", rank=rank,
                                 candidates=size, domains=d, seed=seed, setup_ms=setup, observations=obs))
        blas = [{k: v for k, v in item.items() if k != "filepath"} for item in threadpool_info()]
    result = dict(config=config, config_sha256=hashlib.sha256(payload).hexdigest(), processor=cpu_model(),
                  numpy=np.__version__, whole_run_peak_rss_kib=peak_rss_kib(), blas=blas,
                  summary=summarize(rows))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({**result, "cases": rows}, indent=2, allow_nan=False) + "\n")
    args.summary.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if any(not math.isclose(row["methods"]["joint"]["max_error"], 0,
                            abs_tol=config["absolute_tolerance"]) for row in result["summary"]):
        raise SystemExit("Exact objective agreement check failed; preserve evidence for diagnosis")


if __name__ == "__main__":
    main()
