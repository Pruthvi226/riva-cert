"""Frozen re-execution of low-rank target screening with checked support compression."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark_cps_collective_rank import construction
from benchmark_cps_persistent import decrement, score_blocks, spectral_comparators, timed
from benchmark_platform import cpu_model, peak_rss_kib
from riva_cert.acquisition.persistent_dominance import PersistentRankScreen, whiten_targets
from riva_cert.acquisition.support_compression import CompressedPosterior


CONFIG = Path('configs/cps_final_validation.json')


def trajectory(spec, n, seed, shared):
    rng = np.random.default_rng(seed)
    width = spec['width']
    target, keep, _, _ = construction('three', 3, 1, rng)
    matrices = np.pad(np.concatenate([keep, np.array([target*(1-.001*i) for i in range(3)])]),
                      ((0, 0), (0, width-3), (0, width-3)))
    base = rng.normal(size=(n, width, 1))*.19
    prices = rng.integers(1, 5, size=n)
    base[0], prices[0] = 0, 0
    independent, persistent = PersistentRankScreen((0, 1, 2)), {'target': {}, 'contrast': {}}
    core, extras = (0, 1, 2), (3, 4, 5)
    records = []
    for step in range(spec['rounds']):
        scale = step*spec['drift']
        shape = rng.normal(size=(width, width))
        precision = np.eye(width) + scale*(shape+shape.T)/(2*width)
        motion = rng.normal(size=(len(matrices), width, 2))
        targets = matrices + scale*(motion@motion.swapaxes(-1, -2))*.12
        targets[:, 3:, :] = targets[:, :, 3:] = 0
        if shared:
            targets += np.diag([0, 0, 0, 1, 2, 4])
        ids = np.flatnonzero(prices <= 4-step//3)
        actions = base[ids] * (1 + .025*step*np.sin(ids)[:, None, None])
        (whitened, factor), whiten_ms = timed(lambda: whiten_targets(precision, targets))
        (updates, cap), prep_ms = timed(lambda: decrement(factor, actions))
        full, dense_ms = timed(lambda: score_blocks(whitened, updates, len(updates)))
        chunked, chunk_ms = timed(lambda: score_blocks(whitened, updates, spec['chunk']))
        (plain, _), plain_ms = timed(lambda: independent.screen(whitened, 1))
        (*masks, _), spectral_ms = timed(lambda: spectral_comparators(whitened, core, cap, 1))
        core_scores = score_blocks(whitened[list(core)], updates, spec['chunk'])
        finite = sum((score_blocks(whitened[e:e+1], updates, spec['chunk']) <= core_scores).all() for e in extras)
        record = {'round': step, 'candidates': len(ids), 'finite_deleted': int(finite),
                  'ms': dict(whiten=whiten_ms, prepare=prep_ms, dense=dense_ms, chunk=chunk_ms,
                             uncompressed=plain_ms, spectral_combined=spectral_ms),
                  'uncompressed': int((~plain).sum()), 'joint': int((~masks[1]).sum()),
                  'mixture': int((~masks[2]).sum())}
        observed = [chunked]
        for kind in persistent:
            engine, build_ms = timed(lambda: CompressedPosterior(precision, targets, contrasts=kind == 'contrast'))
            active = np.ones(len(targets), dtype=bool)

            def check_all():
                for e in extras:
                    checked, margin = engine.check(e, core, 1, persistent[kind].get(e))
                    if checked is not None:
                        persistent[kind][e] = checked
                        active[e] = False

            _, verify_ms = timed(check_all)
            output, score_ms = timed(lambda: score_blocks(whitened[active], updates, spec['chunk']))
            observed.append(output)
            record[kind] = dict(width=engine.width, deleted=int((~active).sum()),
                                build_ms=build_ms, verify_ms=verify_ms, score_ms=score_ms)
        observed += [score_blocks(whitened[mask], updates, spec['chunk']) for mask in [plain, *masks]]
        record['objective_error'] = float(max(np.max(abs(full-x)) for x in observed))
        record['ties'] = all(np.array_equal(full <= full.min()+1e-10, x <= x.min()+1e-10) for x in observed)
        records.append(record)
    return dict(shared=shared, seed=seed, pool_size=n, records=records)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = CONFIG.read_bytes()
    config = json.loads(raw)
    spec = config['compression']
    with threadpool_limits(limits=config['threads']):
        rows = [trajectory(spec, n, seed, shared) for shared, seeds in [(False, spec['seeds']), (True, spec['contrast_seeds'])]
                for n in spec['pool_sizes'] for seed in seeds]
    args.output.write_text(json.dumps(dict(config_sha256=hashlib.sha256(raw).hexdigest(), cpu=cpu_model(),
                                      peak_rss_kib=peak_rss_kib(), trajectories=rows),
                                     separators=(',', ':'), allow_nan=False)+'\n', encoding='utf-8')
    if any(r['objective_error'] > 1e-10 or not r['ties'] for t in rows for r in t['records']):
        raise SystemExit('A compressed solution disagreed with full scoring')
