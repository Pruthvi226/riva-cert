"""Verify persistent screening on purchase-prefix refits using authorized development data."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import eigvalsh
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from benchmark_cps_joint_real import DATASETS, evaluate
from benchmark_cps_persistent import CONFIG, decrement, score_blocks, spectral_comparators, timed
from benchmark_platform import cpu_model, peak_rss_kib
from riva_cert.acquisition.partners import PartnerDesign
from riva_cert.acquisition.persistent_dominance import PersistentRankScreen, whiten_targets
from riva_cert.prototype import ReplayData


class ReplayAudit:
    def __init__(self, chunk, tolerance):
        self.chunk = chunk
        self.tolerance = tolerance
        self.state = {}

    def query(self, seed, precision, factors, actions, ids, costs, remaining):
        prep = perf_counter()
        targets = np.stack([f.T@f for f in factors])
        matrices, chol = whiten_targets(precision, targets)
        use = costs <= remaining
        eligible, identifiers, prices = actions[use], ids[use], costs[use]
        if not len(eligible):
            return None
        updates, cap = decrement(chol, np.vstack([np.zeros(precision.shape[0]), eligible])[:, :, None])
        prep_ms = (perf_counter()-prep)*1000
        state = self.state.get(seed)
        if state is None:
            keep = np.argsort(-np.trace(matrices, axis1=1, axis2=2), kind='stable')[:min(3, len(matrices)-1)]
            screen = PersistentRankScreen(sorted(keep.tolist())) if len(keep) else None
            previous = None
        else:
            screen, previous = state
        dense, dense_ms = timed(lambda: score_blocks(matrices, updates, len(updates)))
        chunked, chunk_ms = timed(lambda: score_blocks(matrices, updates, self.chunk))
        if screen is None:
            verify_ms = fresh_verify = spectral_ms = finite_ms = 0.
            mask = fresh_mask = np.ones(len(matrices), dtype=bool)
            counts = dict(reused=0, expired=0, new=0, attempted=0)
            finite_deleted = 0
            spectral_deleted = [0, 0, 0]
        else:
            (mask, counts), verify_ms = timed(lambda: screen.screen(matrices, 1))
            (fresh_mask, _), fresh_verify = timed(lambda: PersistentRankScreen(screen.retained).screen(matrices, 1))
            (*compare, _), spectral_ms = timed(lambda: spectral_comparators(matrices, screen.retained, cap, 1))
            spectral_deleted = [int((~m).sum()) for m in compare]
            if any(np.max(abs(score_blocks(matrices[m], updates, self.chunk)-dense)) > self.tolerance for m in compare):
                raise ArithmeticError('Spectral baseline changed a finite score')

            def finite_reference():
                keep = score_blocks(matrices[list(screen.retained)], updates, self.chunk)
                return sum(np.all(score_blocks(matrices[j:j+1], updates, self.chunk) <= keep)
                           for j in set(range(len(matrices)))-set(screen.retained))

            finite_deleted, finite_ms = timed(finite_reference)
        reduced, reduced_ms = timed(lambda: score_blocks(matrices[mask], updates, self.chunk))
        fresh, fresh_ms = timed(lambda: score_blocks(matrices[fresh_mask], updates, self.chunk))
        design, legacy_setup = timed(lambda: PartnerDesign(precision, factors, eligible, prices))
        old_choice, legacy_ms = timed(lambda: design.screened_domains(np.zeros(len(precision)), remaining,
                                                                     joint_envelope=True))
        error = max(float(np.max(abs(v-dense))) for v in (reduced, fresh, chunked))
        ties = all(np.array_equal(v <= v.min()+self.tolerance, dense <= dense.min()+self.tolerance)
                   for v in (reduced, fresh, chunked))
        old_error = abs(old_choice.risk-dense.min())
        if error > self.tolerance or old_error > self.tolerance or not ties:
            raise ArithmeticError(f'Exact method disagreement: score={error}, legacy={old_error}, ties={ties}')

        def compute_drift():
            if previous is None:
                return [None]*3, None
            previous_precision, previous_targets, previous_actions = previous
            radii = eigvalsh(precision, previous_precision)-1
            target_change = np.max(np.linalg.norm(targets-previous_targets, axis=(1, 2)))
            action_change = max((float(np.linalg.norm(x-previous_actions[i])) for i, x in zip(identifiers, eligible)
                                 if i in previous_actions), default=None)
            return [float(max(abs(radii))), float(target_change), action_change], all(i in previous_actions for i in identifiers)

        (drift, nested), drift_ms = timed(compute_drift)
        self.state[seed] = screen, (precision, targets, dict(zip(identifiers.tolist(), eligible, strict=True)))
        return dict(eligible=len(eligible), budget=remaining, domains=len(factors), precision_drift=drift[0],
                    target_drift=drift[1], action_drift=drift[2], nested_inventory=nested, **counts,
                    finite_deleted=int(finite_deleted), spectral_deleted=spectral_deleted,
                    evaluations_saved=int(len(updates)*(~mask).sum()), error=error, legacy_error=float(old_error), ties=ties,
                    ms=dict(preparation=prep_ms, dense=dense_ms, chunked=chunk_ms, persistent_verify=verify_ms,
                            persistent_score=reduced_ms, fresh_verify=fresh_verify, fresh_score=fresh_ms,
                            spectral_screen=spectral_ms, finite=finite_ms, legacy_setup=legacy_setup,
                            legacy_query=legacy_ms, drift_diagnostic=drift_ms))


def run_channels(config, base, clean):
    results, elapsed = {}, {}
    budgets = tuple(config['development_fit_budgets'])
    for dataset in DATASETS:
        audit = ReplayAudit(config['chunk_size'], config['score_tolerance'])

        def query(metadata, precision, factors, options, actions, ids, reference_cost, params):
            budget = budgets[-1]-metadata['spent']
            if not len(options) or budget < 1+reference_cost:
                return None
            conditioned = precision + np.outer(options[0], options[0])
            result = audit.query(metadata['seed'], conditioned, factors, actions, ids,
                                 np.full(len(ids), reference_cost), budget-1)
            if result is not None:
                result['spending_available'] = budget
                result['channel_error_probabilities'] = expit(params[-2:]).tolist()
            return result

        results[dataset], elapsed[dataset] = timed(lambda: evaluate(
            dataset, base, clean, trajectory_audit=query, seed_filter=tuple(config['development_seeds']),
            budgets=budgets))
    return results, elapsed


def run_officehome(config, root):
    data, input_ms = timed(lambda: ReplayData(root))
    source = json.loads(data.source_path.read_text(encoding='utf-8'))
    ledger = source['initial_observations'] + source['results']['random']['acquisitions']
    costs = np.array([row['cost'] for row in ledger])
    prefix = len(source['initial_observations'])
    labels = np.array([row['observed_label'] for row in ledger])
    chosen = int(np.bincount(labels[:prefix], minlength=len(data.classes)).argmax())
    indices = np.array([data.pool_index[row['sample_id']] for row in ledger])
    audit = ReplayAudit(config['chunk_size'], config['score_tolerance'])
    rows = []
    for n in config['officehome_purchase_prefixes']:
        start = perf_counter()
        x = data.pool_features[indices[:n]]
        y = labels[:n] == chosen
        model = LogisticRegression(C=1, fit_intercept=False, solver='lbfgs', tol=1e-9, max_iter=1000)
        model.fit(x, y)
        p = model.predict_proba(x)[:, 1]
        precision = np.eye(x.shape[1]) + x.T @ ((p*(1-p))[:, None]*x)
        factors = []
        for features, _ in data.outcomes.values():
            q = model.predict_proba(features)[:, 1]
            factors.append(np.linalg.qr((q*(1-q))[:, None]*features/np.sqrt(len(features)), mode='r'))
        available = np.setdiff1d(np.arange(len(data.pool)), indices[:n])
        features = data.pool_features[available]
        p = model.predict_proba(features)[:, 1]
        actions = features*np.sqrt(p*(1-p))[:, None]
        fit_ms = (perf_counter()-start)*1000
        spent, maximum = int(costs[:n].sum()), int(costs.sum())
        result = audit.query(42, precision, factors, actions, available, np.ones(len(available)), maximum-spent)
        rows.append(dict(purchases=n, spent=spent, fit_geometry_ms=fit_ms, audit=result))
    return dict(source_sha256=data.source_hash, positive_class=chosen, input_ms=input_ms, records=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('version-one', 'version-two', 'officehome', 'output'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    args = parser.parse_args()
    raw = CONFIG.read_bytes()
    configuration = json.loads(raw)
    with threadpool_limits(limits=configuration['threads']):
        (results, elapsed) = run_channels(configuration, args.version_two, args.version_one)
        officehome, elapsed['officehome'] = timed(lambda: run_officehome(configuration, args.officehome))
    args.output.write_text(json.dumps(dict(config_sha256=hashlib.sha256(raw).hexdigest(), cpu=cpu_model(),
                                      peak_rss_kib=peak_rss_kib(), source_wall_ms=elapsed,
                                      channel=results, officehome=officehome),
                                     separators=(',', ':'), allow_nan=False)+'\n', encoding='utf-8')
