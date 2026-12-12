"""Measure affordable-domain elimination against the existing exact solvers."""

import argparse
import hashlib
from itertools import product
import json
import math
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from benchmark_cps_release import instance
from benchmark_platform import cpu_model
from riva_cert.acquisition.partners import PartnerDesign


def run_case(config, scenario, rank, size, seed):
    width = config["width"]
    generator = {**config, "target_rank": rank}
    source_scenario = "isotropic" if scenario == "separated" else scenario
    matrix, targets, partners, queries, costs, condition = instance(
        seed, width, size, source_scenario, generator
    )
    if scenario == "separated":
        targets[0] *= 2
        costs = np.random.default_rng(seed + 1).integers(1, 9, size)
        costs[0] = 1
    start = perf_counter()
    design = PartnerDesign(matrix, targets, partners, costs)
    setup_ms = (perf_counter() - start) * 1000
    common = (config["budget"], config["training_cost"])
    cascade_options = {"seed_size": config["seed_size"], "cascade_min": config["cascade_min"]}
    methods = {
        "dense": lambda q: design.exhaustive(q, *common),
        "chunked": lambda q: design.exhaustive(q, *common, chunk_size=config["chunk_size"]),
        "cascade": lambda q: design.screened_domains(q, *common, **cascade_options),
        "envelope": lambda q: design.screened_domains(q, *common, domain_envelope=True, **cascade_options),
    }
    for method in methods.values():
        method(queries[0])

    observations = []
    for step, query in enumerate(queries):
        timings = {}
        keys = list(methods)
        offset = (seed + step) % len(keys)
        for name in keys[offset:] + keys[:offset]:
            start = perf_counter()
            result = methods[name](query)
            timings[name] = {**vars(result), "query_ms": (perf_counter() - start) * 1000}
        exact = timings["dense"]
        for result in timings.values():
            result["same_partner"] = result["index"] == exact["index"]
            result["absolute_error"] = abs(result["risk"] - exact["risk"])
            result["same_objective"] = math.isclose(
                result["risk"], exact["risk"], abs_tol=config["absolute_tolerance"],
                rel_tol=config["relative_tolerance"])
        # Untimed ablation of just the spectral cap, holding feasibility and anchor fixed.
        eligible = design._eligible(*common)
        z = design._query(query)
        alpha = 1 + z @ z
        training_variance = design.prior - np.array([np.linalg.norm(t @ z)**2 / alpha
                                                     for t in design.targets])
        leverage = 1 - np.max(design.scales[eligible])**-2
        margin = 128 * np.finfo(float).eps * len(z) * max(1, design.prior.max())
        floor = training_variance.max() * (1 - leverage)
        timings["envelope"]["trace_cap_active_domains"] = int(np.sum(training_variance >= floor - margin))
        observations.append(timings)
    return dict(scenario=scenario, target_rank=rank, size=size, seed=seed, domains=len(targets),
                condition=condition, setup_ms=setup_ms, observations=observations)


def summarize(cases):
    groups = {}
    for case in cases:
        key = (case["scenario"], case["target_rank"], case["size"])
        groups.setdefault(key, []).append(case)
    summary = []
    for (scenario, rank, size), group in sorted(groups.items()):
        timings = [item for case in group for item in case["observations"]]
        medians = {method: median(item[method]["query_ms"] for item in timings)
                   for method in timings[0]}
        setup = median(case["setup_ms"] for case in group)
        fast = min(medians["dense"], medians["chunked"], medians["cascade"])
        summary.append(dict(
            scenario=scenario, target_rank=rank, size=size, queries=len(timings),
            setup_ms=setup, median_query_ms=medians,
            speed_vs_best_comparator=fast / medians["envelope"],
            speed_with_setup=(fast + setup / len(group[0]["observations"])) /
            (medians["envelope"] + setup / len(group[0]["observations"])),
            median_active_domains=median(item["envelope"]["active_domains"] for item in timings),
            median_trace_cap_domains=median(item["envelope"]["trace_cap_active_domains"] for item in timings),
            median_candidate_domain_evaluations={name: median(item[name]["domain_evaluations"]
                                                               for item in timings)
                                                  for name in ("cascade", "envelope")},
            partner_mismatches=sum(not item["envelope"]["same_partner"] for item in timings),
            objective_mismatches=sum(not item["envelope"]["same_objective"] for item in timings),
            max_absolute_error=max(item["envelope"]["absolute_error"] for item in timings),
        ))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/cps_domain_envelope_benchmark.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path)
    args = parser.parse_args()
    payload = args.config.read_bytes()
    config = json.loads(payload)
    with threadpool_limits(limits=config["threads"]):
        cases = [run_case(config, *case) for case in product(config["targets"], config["target_ranks"],
                                                              config["sizes"], config["seeds"])]
        blas = [{k: v for k, v in library.items() if k != "filepath"} for library in threadpool_info()]
    result = dict(config=config, config_sha256=hashlib.sha256(payload).hexdigest(),
                  implementation_sha256=hashlib.sha256(
                      Path(__file__).resolve().parents[1].joinpath(
                          "src/riva_cert/acquisition/partners.py").read_bytes()).hexdigest(),
                  hardware=cpu_model(), python=platform.python_version(), numpy=np.__version__,
                  blas=blas, summary=summarize(cases), cases=cases)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    if args.summary_output:
        summary = {key: value for key, value in result.items() if key != "cases"}
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output.write_text(json.dumps(summary, allow_nan=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
