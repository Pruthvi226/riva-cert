"""Run the frozen sequential rank-proof replay benchmark on synthetic trajectories."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import solve_triangular
from threadpoolctl import threadpool_limits

from benchmark_cps_collective_rank import construction
from benchmark_platform import cpu_model, peak_rss_kib
from riva_cert.acquisition.collective_dominance import convex_collective_margin
from riva_cert.acquisition.domain_dominance import positive_top_sum
from riva_cert.acquisition.partners import PartnerDesign
from riva_cert.acquisition.persistent_dominance import PersistentRankScreen, whiten_targets


CONFIG = Path('configs/cps_persist_benchmark.json')


def timed(operation):
    start = perf_counter()
    value = operation()
    return value, (perf_counter()-start)*1000


def decrement(factor, actions):
    width, rank = actions.shape[1:]
    whitened = solve_triangular(factor, actions.transpose(1, 0, 2).reshape(width, -1), lower=True)
    whitened = whitened.reshape(width, -1, rank).transpose(1, 0, 2)
    update = np.linalg.solve(np.eye(rank)+whitened.swapaxes(-1, -2)@whitened, whitened.swapaxes(-1, -2))
    cap = np.max(np.linalg.eigvalsh(whitened.swapaxes(-1, -2)@whitened), initial=0.)
    return whitened@update, cap/(1+cap)


def score_blocks(matrices, updates, chunk):
    priors = np.trace(matrices, axis1=1, axis2=2)
    packed = matrices.reshape(len(matrices), -1).T
    result = np.empty(len(updates))
    for start in range(0, len(updates), chunk):
        block = updates[start:start+chunk]
        result[start:start+len(block)] = (priors-block.reshape(len(block), -1)@packed).max(axis=1)
    return result


def spectral_comparators(matrices, core, cap, rank):
    keep = matrices[list(core)]
    keep_trace = np.trace(keep, axis1=1, axis2=2)
    lower = np.array([t-cap*positive_top_sum(np.linalg.eigvalsh(h), rank) for t, h in zip(keep_trace, keep)])
    independently, pairwise, mixture = [np.ones(len(matrices), dtype=bool) for _ in range(3)]
    elapsed = dict(independent=0., pairwise=0., mixture=0.)
    for j in sorted(set(range(len(matrices)))-set(core)):
        start = perf_counter()
        independently[j] = max(lower) <= np.trace(matrices[j])+1e-10
        elapsed['independent'] += (perf_counter()-start)*1000
        start = perf_counter()
        safe = max(np.trace(d)-cap*positive_top_sum(np.linalg.eigvalsh(d), rank) for d in keep-matrices[j])
        pairwise[j] = safe <= 1e-10
        elapsed['pairwise'] += (perf_counter()-start)*1000
        start = perf_counter()
        _, upper, _ = convex_collective_margin(matrices[j], keep, cap*np.eye(len(keep[0])), rank,
                                               tolerance=1e-8, iterations=12)
        mixture[j] = upper >= -1e-10
        elapsed['mixture'] += (perf_counter()-start)*1000
    return independently, pairwise, mixture, elapsed


def run_trajectory(config, scenario, n, seed):
    rng = np.random.default_rng(seed)
    width, rank = scenario['width'], scenario['rank']
    base_width = 3 if scenario['retained'] == 'three' else width
    target, keep, _, _ = construction(scenario['retained'], base_width, rank, rng)
    matrices = np.concatenate([keep, np.array([target*(1-.001*i) for i in range(scenario['extras'])])])
    if width > base_width:
        matrices = np.pad(matrices, ((0, 0), (0, width-base_width), (0, width-base_width)))
    core = tuple(range(len(keep)))
    persistent = PersistentRankScreen(core)
    base = rng.normal(size=(n, width, rank))*.19
    costs = rng.integers(1, 5, size=n)
    base[0] = 0
    costs[0] = 0
    old_mask, old_matrices, old_available = None, None, None
    records = []
    for step in range(config['rounds']):
        start = perf_counter()
        drift = step*scenario['drift']
        shape = rng.normal(size=(width, width))
        precision = np.eye(width) + drift*(shape+shape.T)/(2*width)
        motion = rng.normal(size=(len(matrices), width, 2))
        targets = matrices + drift*(motion@motion.swapaxes(-1, -2))*.12
        if width > base_width:
            targets[:, base_width:, :] = 0
            targets[:, :, base_width:] = 0
        budget = 4-step//3 if scenario['nested'] else [4, 2, 4, 3][step % 4]
        available = np.flatnonzero(costs <= budget)
        scaled = base[available] * (1 + .025*step*np.sin(available)[:, None, None])
        factor_cost = (perf_counter()-start)*1000
        (whitened, chol), whiten_ms = timed(lambda: whiten_targets(precision, targets))
        (updates, cap), setup = timed(lambda: decrement(chol, scaled))
        dense, dense_ms = timed(lambda: score_blocks(whitened, updates, len(available)))
        chunked, chunk_ms = timed(lambda: score_blocks(whitened, updates, config['chunk_size']))
        (mask, counts), verify_ms = timed(lambda: persistent.screen(whitened, rank))
        reduced, reduced_ms = timed(lambda: score_blocks(whitened[mask], updates, config['chunk_size']))
        (fresh_mask, _), fresh_ms = timed(lambda: PersistentRankScreen(core).screen(whitened, rank))
        fresh, fresh_score_ms = timed(lambda: score_blocks(whitened[fresh_mask], updates, config['chunk_size']))
        (independent, pairwise, mixture, passes), spectral_ms = timed(
            lambda: spectral_comparators(whitened, core, cap, rank))
        comparable = [chunked, reduced, fresh]
        method_times = {}
        for name, screen in zip(('independent', 'pairwise', 'mixture'), (independent, pairwise, mixture), strict=True):
            outcome, elapsed = timed(lambda: score_blocks(whitened[screen], updates, config['chunk_size']))
            comparable.append(outcome)
            method_times[name] = {'deleted': int((~screen).sum()), 'score_ms': elapsed, 'screen_ms': passes[name]}
        reused_nested = bool(old_mask is not None and np.array_equal(old_matrices, whitened)
                             and np.isin(available, old_available).all())
        nested_mask = old_mask if reused_nested else fresh_mask
        nested, nested_score_ms = timed(lambda: score_blocks(whitened[nested_mask], updates, config['chunk_size']))
        comparable.append(nested)
        old_mask, old_matrices, old_available = nested_mask, whitened, available

        def finite_reference():
            core_score = score_blocks(whitened[list(core)], updates, config['chunk_size'])
            return sum(np.all(score_blocks(whitened[j:j+1], updates, config['chunk_size']) <= core_score)
                       for j in range(len(core), len(whitened)))

        finite, finite_ms = timed(finite_reference)
        cps_setup = cps_ms = cps_error = None
        if rank == 1 and np.linalg.eigvalsh(targets).min() > 0:
            design, cps_setup = timed(lambda: PartnerDesign(precision, np.linalg.cholesky(targets).swapaxes(-1, -2),
                                                           scaled[:, :, 0], costs[available]))
            choice, cps_ms = timed(lambda: design.screened_domains(np.zeros(width), budget, joint_envelope=True))
            # The legacy API also permits purchase of no partner.
            cps_error = abs(choice.risk-min(dense.min(), np.trace(whitened, axis1=1, axis2=2).max()))
        tolerance = config['score_tolerance']
        error = max(np.max(abs(a-dense)) for a in comparable)
        ties = all(np.array_equal(dense <= dense.min()+tolerance, a <= a.min()+tolerance) for a in comparable)
        records.append(dict(round=step, budget=budget, eligible=len(available), domains=len(matrices),
                            deleted=int((~mask).sum()), evaluations_saved=int((~mask).sum()*len(available)),
                            counts=counts, finite_deleted=int(finite), nested_reuse=reused_nested,
                            drift_op=float(np.linalg.norm(precision-np.eye(width), 2)),
                            target_drift=float(np.max(np.linalg.norm(targets-matrices, axis=(1, 2)))),
                            objective_error=float(error), ties_preserved=ties, spectral=method_times,
                            ms=dict(geometry=factor_cost, whitening=whiten_ms, candidate_setup=setup,
                                    dense=dense_ms, chunked=chunk_ms, persistent_verify=verify_ms,
                                    persistent_score=reduced_ms, fresh_verify=fresh_ms, fresh_score=fresh_score_ms,
                                    spectral_screen=spectral_ms, finite=finite_ms,
                                    nested_score=nested_score_ms, legacy_setup=cps_setup, legacy_query=cps_ms),
                            legacy_error=cps_error))
    return dict(scenario=scenario['name'], width=width, rank=rank, pool_size=n, seed=seed, rounds=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = CONFIG.read_bytes()
    config = json.loads(raw)
    with threadpool_limits(limits=config['threads']):
        results = [run_trajectory(config, scenario, n, seed) for scenario in config['scenarios']
                   for n in config['candidate_sizes'] for seed in config['seeds']]
    args.output.write_text(json.dumps(dict(config_sha256=hashlib.sha256(raw).hexdigest(), cpu=cpu_model(),
                                      peak_rss_kib=peak_rss_kib(), trajectories=results),
                                     separators=(',', ':'), allow_nan=False)+'\n', encoding='utf-8')
    if any(r['objective_error'] > config['score_tolerance'] or not r['ties_preserved']
           or (r['legacy_error'] or 0) > config['score_tolerance'] for t in results for r in t['rounds']):
        raise SystemExit('Objective verification failed')
