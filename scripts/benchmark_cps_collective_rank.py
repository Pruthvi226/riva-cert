"""Frozen finite-pool and norm-ball audit of rank-constrained domain redundancy."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_platform import cpu_model, peak_rss_kib
from riva_cert.acquisition.collective_dominance import (
    convex_collective_margin, finite_collective_margin, rank_aware_certificate,
)
from riva_cert.acquisition.domain_dominance import positive_top_sum
from riva_cert.acquisition.partners import PartnerDesign


def construction(case, p, rank, rng):
    cap = np.eye(p) * .5
    if case == "rotated":
        cap[-1, -1] = .3
    target = 4 * np.eye(p)
    inner_cap = min(cap.diagonal())
    p0 = np.diag(np.r_[np.full(rank + 1, inner_cap * rank / (rank + 1)),
                       np.zeros(p - rank - 1)])
    x0 = (np.eye(p) - p0) / (p - p0.trace())
    if case == "three":
        h = np.diag([-.5, -.5, 1.])
        a = np.diag([-.5, .5, 0.])
        b = np.zeros((3, 3))
        b[0, 1] = b[1, 0] = -.5
        retained = target - (np.stack([h-2*a, h+2*a-4*b, h+2*a+4*b]) - .01*np.eye(3))
    elif case == "no_gap":
        retained = np.stack([target - delta * np.eye(p) for delta in (.01, .02, .03)])
    else:
        gap = inner_cap * rank / ((rank+1) * (p - inner_cap*rank))
        retained = []
        for i, j in zip(*np.triu_indices(p), strict=True):
            e = np.zeros((p, p))
            e[i, j] += .5
            e[j, i] += .5
            for sign in (-1, 1):
                retained.append(target + sign * (e - x0[i, j]*np.eye(p)) - gap/(4*p)*np.eye(p))
        retained = np.stack(retained)
        if case == "rotated":
            q, _ = np.linalg.qr(rng.normal(size=(p, p)))
            target, retained, cap, p0 = (q @ a @ q.T for a in (target, retained, cap, p0))
            target = (target + target.T) / 2
            retained = (retained + retained.swapaxes(-1, -2)) / 2
    return target, retained, cap, p0


def feasible_pool(cap, rank, count, rng):
    p = len(cap)
    values, vectors = np.linalg.eigh(cap)
    root = (vectors * np.sqrt(values)) @ vectors.T
    a = rng.normal(size=(count, p, rank)) / np.sqrt(p * rank)
    # Rank-k factor contractions have operator norm <= their Frobenius norm.
    a /= np.maximum(1, np.linalg.norm(a, axis=(1, 2)))[:, None, None]
    a = root @ a
    return a @ a.swapaxes(-1, -2)


def score(domains, candidates, chunk):
    blocks = []
    for start in range(0, len(candidates), chunk):
        block = candidates[start:start+chunk]
        values = np.trace(domains, axis1=1, axis2=2) - np.einsum("dij,nij->nd", domains, block, optimize=True)
        blocks.append(values.max(axis=1))
    return np.concatenate(blocks)


def screen_comparators(target, retained, cap, rank, tolerance):
    gain = np.trace(retained, axis1=1, axis2=2) - np.trace(target)
    values, vectors = np.linalg.eigh(cap)
    root = (vectors * np.sqrt(values)) @ vectors.T
    old = max(g - values[-1] * positive_top_sum(np.linalg.eigvalsh(h), rank)
              for g, h in zip(gain, retained, strict=True))
    pair = max(g - positive_top_sum(np.linalg.eigvalsh(root @ (h - target) @ root), rank)
               for g, h in zip(gain, retained, strict=True))
    lo, hi, steps = convex_collective_margin(target, retained, cap, rank, tolerance=tolerance)
    return {"independent": bool(old > tolerance), "pairwise": bool(pair > tolerance),
            "mixture": hi < -tolerance, "convex_interval": [lo, hi], "convex_steps": steps}


def experiment(config, case, p, rank, n, seed, *, use_original):
    rng = np.random.default_rng(seed)
    target, retained, cap, violating = construction(case, p, rank, rng)
    full = np.concatenate([retained, target[None]])
    start = perf_counter()
    pool = feasible_pool(cap, rank, n, rng)
    setup = (perf_counter() - start) * 1000
    time = {}

    def timed(name, execute):
        start = perf_counter()
        result = execute()
        time[name] = (perf_counter()-start)*1000
        return result

    dense = timed("dense", lambda: score(full, pool, n))
    chunked = timed("chunked", lambda: score(full, pool, config["chunk_size"]))
    comparators = timed("envelopes_and_mixture", lambda: screen_comparators(
        target, retained, cap, rank, config["convex_tolerance"]))
    finite = timed("finite_collective", lambda: finite_collective_margin(target, retained, pool))
    certificate = timed("rank_certificate", lambda: rank_aware_certificate(
        target, retained, rank, max_rank=config["rank_certificate_max_rank"]))
    reduced = timed("rank_reduced_search", lambda: score(
        retained if certificate is not None else full, pool, config["chunk_size"]))
    # The true finite-pool comparator scores all domains for every candidate.
    error = max(float(np.max(abs(dense - chunked))), float(np.max(abs(dense - reduced))))
    ties = bool(np.array_equal(np.flatnonzero(dense <= dense.min() + config["score_tolerance"]),
                               np.flatnonzero(reduced <= reduced.min() + config["score_tolerance"])))

    original_error = None
    if use_original:
        # For rank one in the isotropic cap, invert each decrement to an actual action factor.
        values, vectors = np.linalg.eigh(pool)
        principal = np.maximum(0, values[:, -1])
        actions = vectors[:, :, -1] * np.sqrt(principal/(1-principal))[:, None]
        costs = np.ones(n)
        start = perf_counter()
        factors = np.linalg.cholesky(full).swapaxes(-1, -2)
        design = PartnerDesign(np.eye(p), factors, actions, costs)
        original_setup = (perf_counter() - start)*1000
        original = timed("original_cps", lambda: design.screened_batch(np.zeros(p), 1))
        joint = timed("joint_cps", lambda: design.screened_domains(np.zeros(p), 1, joint_envelope=True))
        original_error = max(abs(original.risk - dense.min()), abs(joint.risk - dense.min()))
        time["original_extra_setup"] = original_setup

    return dict(case=case, width=p, rank=rank, candidates=n, domains=len(full), seed=seed, setup_ms=setup,
                milliseconds=time, **comparators, finite_margin=finite,
                explicit_convex_margin=finite_collective_margin(target, retained, [violating]),
                rank_margin=float(certificate) if certificate is not None else None,
                objective_error=error, ties_preserved=ties, original_cps_error=original_error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = Path("configs/cps_collective_rank.json").read_bytes()
    config = json.loads(payload)
    with threadpool_limits(limits=config["timing_threads"]):
        rows = [experiment(config, case, p, rank, n, seed, use_original=rank == 1)
                for case, p, rank in config["cases"] for n in config["candidate_sizes"]
                for seed in config["seeds"]]
    groups = {}
    for row in rows:
        groups.setdefault((row["case"], row["width"], row["rank"], row["candidates"]), []).append(row)
    summary = [dict(case=case, width=p, rank=rank, candidates=n,
                    certified=sum(x["rank_margin"] is not None for x in records),
                    beyond_mixture=sum(x["rank_margin"] is not None and not x["mixture"] for x in records),
                    timings_ms={k: median(x["milliseconds"][k] for x in records) for k in records[0]["milliseconds"]})
               for (case, p, rank, n), records in groups.items()]
    result = dict(config=config, config_sha256=hashlib.sha256(payload).hexdigest(), cpu=cpu_model(),
                  peak_rss_kib=peak_rss_kib(), summary=summary, records=rows)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if any(r["objective_error"] > config["score_tolerance"] or not r["ties_preserved"]
           or (r["original_cps_error"] or 0) > config["score_tolerance"] for r in rows):
        raise SystemExit("Objective or tie check failed")
