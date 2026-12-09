"""Run the frozen, label-free RIVA-CPS computational holdout."""

import argparse
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import platform
import resource
import subprocess
import sys
from time import perf_counter

import numpy as np
from scipy.linalg import cholesky
from threadpoolctl import threadpool_info, threadpool_limits

from riva_cert.acquisition.partners import PartnerDesign, scalar_residual


def instance(seed, width, size, scenario, config):
    rng = np.random.default_rng(seed)
    domains = config["targets"][scenario]
    rank = config["target_rank"]
    condition = 1e8 if scenario == "conditioned" else 1e4 if scenario == "near_parallel" else 16
    eig = np.geomspace(1 / condition, 1, width)
    if scenario == "restricted":
        matrix = np.diag(eig)
    else:
        axes, _ = np.linalg.qr(rng.normal(size=(width, width)))
        matrix = (axes * eig) @ axes.T
        matrix = .5 * (matrix + matrix.T)
    factor = cholesky(matrix, lower=True)
    targets = rng.normal(size=(domains, rank, width)) / np.sqrt(width * rank)
    partners = rng.normal(size=(size, width)) / np.sqrt(width)
    queries = rng.normal(size=(config["queries"], width)) / np.sqrt(width)
    costs = rng.integers(1, 9, size).astype(float)
    if scenario == "isotropic":
        costs.fill(1)
    if scenario == "restricted":
        targets[..., width // 2:] = 0
        partners[:, :width // 2] = 0
    if scenario == "shared":
        partners[:, 0] += rng.uniform(2, 7, size)
        queries[:, 0] += 5
        targets[:, :, 0] += .6
        targets[0] *= 1.25
    if scenario == "near_parallel":
        partners *= .02
        queries *= .02
        partners[:, 0] += rng.uniform(8e2, 1.2e3, size)
        queries[:, 0] += 1e3
    if scenario == "sparse":
        costs[:int(.95 * size)] = 20
        rng.shuffle(costs)
    costs[0] = 1
    return matrix, targets @ factor.T, partners @ factor.T, queries @ factor.T, costs, condition


def setup_case(config, seed, width, size, scenario):
    matrix, targets, partners, queries, costs, condition = instance(seed, width, size, scenario, config)
    start = perf_counter()
    design = PartnerDesign(matrix, targets, partners, costs)
    setup = perf_counter() - start
    cache_bytes = sum(x.nbytes for x in vars(design).values() if isinstance(x, np.ndarray))
    cache_bytes += sum(x.nbytes for x in design.targets) + sum(x.nbytes for x in design.projections)
    options = {"seed_size": config["incumbent_seed_size"]}
    methods = {
        "dense": design.exhaustive,
        "chunked": lambda q, b, c: design.exhaustive(q, b, c, chunk_size=config["chunk_size"]),
        "streaming": lambda q, b, c: design.screened(q, b, c, chunk_size=config["chunk_size"]),
        "batched": lambda q, b, c: design.screened_batch(q, b, c, **options),
        "cascade": lambda q, b, c: design.screened_domains(q, b, c, cascade_min=config["cascade_min"], **options),
    }
    if scenario == "restricted":
        methods["restricted"] = design.restricted
    return matrix, targets, partners, queries, costs, condition, design, methods, setup, cache_bytes


def run_case(config, seed, width, size, scenario, threads):
    M, targets, partners, queries, costs, cond, design, methods, setup, cache = setup_case(
        config, seed, width, size, scenario)
    allowed = np.flatnonzero(costs + 1 <= 4)
    runs = []
    for select in methods.values():
        # Warm-up outside timing; any deterministic failure is recorded below.
        try:
            select(queries[0], 4, 1)
        except (ArithmeticError, ValueError):
            pass
    keys = list(methods)
    for step, query in enumerate(queries):
        row = {}
        offset = (seed + step) % len(keys)
        for name in keys[offset:] + keys[:offset]:
            start = perf_counter()
            try:
                result = methods[name](query, 4, 1)
                row[name] = {"seconds": perf_counter() - start, **vars(result)}
            except (ArithmeticError, ValueError) as error:
                row[name] = {"seconds": perf_counter() - start, "error": str(error)}
        reference = row["dense"]
        if "risk" in reference:
            for name, result in row.items():
                if "risk" in result:
                    result["absolute_error"] = abs(result["risk"] - reference["risk"])
                    result["relative_error"] = result["absolute_error"] / max(abs(reference["risk"]), 1e-15)
                    result["same_index"] = result["index"] == reference["index"]
                    result["feasible"] = bool(costs[result["index"]] + 1 <= 4)
                    result["optimum_match"] = result["feasible"] and math.isclose(
                        result["risk"], reference["risk"], abs_tol=config["absolute_tolerance"],
                        rel_tol=config["relative_tolerance"])
                    result["domain_evaluations"] = result.get("domain_evaluations",
                                                              result["evaluated"] * len(targets))
        direct = []
        if step == 0 and "risk" in reference:
            checked = np.unique(np.r_[reference["index"], allowed[:config["direct_reference_candidates"]]])
            observed = design.residuals(query, checked)
            for idx, value in zip(checked, observed, strict=True):
                solved = scalar_residual(M, targets, query, partners[idx])
                direct.append({"index": int(idx), "direct_risk": solved, "cached_risk": float(value),
                               "absolute_error": abs(solved - value)})
        runs.append({"query": step, "methods": row, "direct_solve_checks": direct})
    return {"seed": seed, "width": width, "size": size, "scenario": scenario, "condition": cond,
            "domains": len(targets), "eligible": len(allowed), "setup_seconds": setup,
            "cache_bytes": cache, "threads": threads, "queries": runs}


def memory(config, method, size):
    width, scenario = config["memory_width"], config["memory_scenario"]
    _, _, _, queries, _, _, _, methods, setup, cache = setup_case(
        config, config["seeds"][0], width, size, scenario)
    methods[method](queries[0], 4, 1)
    return {"method": method, "size": size, "width": width, "scenario": scenario,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "setup_seconds": setup, "cache_bytes": cache}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cps_release_benchmark.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--memory-worker", nargs=2)
    args = parser.parse_args()
    payload = args.config.read_bytes()
    config = json.loads(payload)
    if args.memory_worker:
        method, size = args.memory_worker
        with threadpool_limits(limits=1):
            print(json.dumps(memory(config, method, int(size))))
        return
    if args.output is None:
        parser.error("--output is required")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cases = list(product(config["widths"], config["sizes"], config["primary_scenarios"]))
    cases.extend(product(config["stress_widths"], config["stress_sizes"], config["stress_scenarios"]))
    cases.append((config["extra_width"], config["extra_size"], "shared"))
    results = []
    for threads in config["threads"]:
        with threadpool_limits(limits=threads):
            print(f"Threads {threads}", threadpool_info(), flush=True)
            for width, size, scenario in cases:
                if threads != 1 and (width != config["thread_sensitivity_width"] or size < 10_000):
                    continue
                for seed in config["seeds"]:
                    try:
                        result = run_case(config, seed, width, size, scenario, threads)
                    except (ArithmeticError, ValueError) as error:
                        result = {"seed": seed, "width": width, "size": size, "scenario": scenario,
                                  "threads": threads, "error": str(error)}
                    results.append(result)
                print(threads, width, size, scenario, flush=True)
    profiles = []
    for method, size in product(("dense", "chunked", "streaming", "batched", "cascade"), config["memory_sizes"]):
        command = [sys.executable, __file__, "--config", str(args.config), "--memory-worker", method, str(size)]
        profiles.append(json.loads(subprocess.check_output(command, text=True)))
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.machine())
    result = {"git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "config_sha256": hashlib.sha256(payload).hexdigest(), "config": config,
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "hardware": cpu, "platform": platform.platform(), "python": platform.python_version(),
              "numpy": np.__version__, "blas": threadpool_info(), "cases": results, "memory": profiles}
    temp = args.output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    temp.replace(args.output)


if __name__ == "__main__":
    main()
