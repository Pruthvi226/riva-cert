"""Load verified development-only features and separate paid and outcome labels."""

from dataclasses import dataclass
import hashlib
import json

import numpy as np
import pandas as pd

from benchmark_cps_joint_real import recovered_features
from riva_cert.prototype import ReplayData
from riva_cert.risk.information_alignment import Groups


@dataclass(frozen=True)
class Study:
    name: str
    pool: Groups
    scoring: Groups
    outcome: Groups
    score_reference: np.ndarray
    outcome_reference: np.ndarray
    available: np.ndarray
    provenance: dict
    open_pool: object
    opening: object
    mode: str
    reference_cost: int


class PaidObservations:
    """Expose only authorized indices and only after an action is charged."""

    def __init__(self, values, prices, budget):
        self._observations = values
        self._prices = prices
        self._budget = budget
        self.spent = 0
        self.bought = set()

    def purchase(self, index, channel):
        key = (int(index), int(channel))
        cost = self._prices[channel]
        if key in self.bought or self.spent+cost > self._budget:
            raise ValueError('Invalid repeat or annotation overspend')
        if channel != 0 and (key[0], 0) not in self.bought:
            raise ValueError('Follow-up acquisitions require an existing first annotation')
        self.spent += cost
        self.bought.add(key)
        return int(self._observations[key])


class OfficePurchases:
    def __init__(self, data, positive, budget):
        self._data = data
        self._oracle = data.development_oracle(budget)
        self._positive = positive

    @property
    def spent(self):
        return self._oracle.spent

    def purchase(self, index, channel):
        if channel != 0:
            raise ValueError('OfficeHome has only the clean-label channel here')
        return int(self._oracle.purchase(self._data.pool[int(index)]) == self._positive)


def load_office(root, fold):
    data = ReplayData(root)
    initial = list(data.initial.items())
    positive = int(np.bincount([label for _, label in initial[:64]], minlength=len(data.classes)).argmax())
    sides = [[], []]
    for i, (domain, (x, y)) in enumerate(data.outcomes.items()):
        order = np.random.default_rng([74119, i]).permutation(len(x))
        blocks = np.array_split(order, 2)
        for j in range(2):
            indices = blocks[(j+fold) % 2]
            sides[j].append((x[indices], np.repeat(domain, len(indices)),
                             np.array([f'{i}-{v}' for v in indices]), y[indices, positive].astype(int)))
    groups, truth = [], []
    for side in sides:
        x, d, u, labels = (np.concatenate(values) for values in zip(*side, strict=True))
        groups.append(Groups(x, d, u))
        truth.append(labels)
    pool = Groups(data.pool_features, np.asarray(data.pool_domains), np.arange(len(data.pool)))
    possible = np.setdiff1d(np.arange(len(data.pool)), [data.pool_index[key] for key, _ in initial])

    def opening(seed, count, *, buy_repeat=True):
        del seed, buy_repeat
        evidence = np.full((len(pool.features), 3), -1, dtype=np.int8)
        for key, y in initial[:count]:
            evidence[data.pool_index[key], 0] = int(y == positive)
        return evidence, count, (count, 0, 0)

    def open_pool(budget, rng_seed=0, existing=None):
        del rng_seed, existing
        return OfficePurchases(data, positive, budget)

    return Study('officehome', pool, *groups, *truth, possible,
                 dict(archive_sha256=data.source_hash, fold=fold, positive_class=positive,
                      scope='Development fit split divided within domain before studying outcomes'),
                 open_pool, opening, 'clean', 1)


def midog_observations(path, ids, domains, units):
    if hashlib.md5(path.read_bytes()).hexdigest() != '73afb530b32854568e14262190d8544a':
        raise ValueError('MIDOG train CSV does not match the pinned research release')
    table = pd.read_csv(path, dtype={'image_id': str})
    source = table.loc[~table.image_id.duplicated(keep=False)].set_index('image_id')
    if set(ids) != set(source.index):
        raise ValueError('MIDOG cached and public training patch identifiers differ')
    source = source.loc[ids]
    if not (np.array_equal(source.filename.to_numpy(), units) and np.array_equal(source.Tumor.to_numpy(), domains)):
        raise ValueError('MIDOG specimen provenance failed')
    columns = ['expert1', 'expert2', 'majority']
    if not source[columns].isin(['AMF', 'NMF']).all().all():
        raise ValueError('Unexpected published MIDOG majority or expert category')
    return (source[columns] == 'AMF').to_numpy(dtype=np.int8)


def channel_labels(name, root, ids, domains, units):
    if name == 'midog25':
        source = root/'midog25-train.csv'
        return midog_observations(source, ids, domains, units), False, source
    if name == 'cifar10n':
        source = root/'cifar10n-development-labels.npz'
        with np.load(source, allow_pickle=False) as table:
            if not np.array_equal(ids, table['ids']):
                raise ValueError('CIFAR observation and cached identifier order differ')
            return np.column_stack([table['first'], table['repeat'], table['truth']]), False, source
    source = root/'camelyon17-development-labels.csv'
    table = pd.read_csv(source).set_index('sample_id')
    if not table.index.is_unique or set(ids) != set(table.index):
        raise ValueError('CAMELYON17 source does not match the development-only scope')
    y = table.loc[ids, 'label'].to_numpy(dtype=np.int8)
    return np.stack([y, y, y], axis=1), True, source


def load_channel(name, base, clean, sources, fold, known, spec):
    archive_dir = base/'runs/cps_development_2026_12_09'/('midog' if name == 'midog25' else 'replay')
    archived = json.loads((archive_dir/f'{name}-42.json').read_text(encoding='utf-8'))
    ids, x, roles, domains, units = recovered_features(name, base, clean, archived['provenance'])
    outcomes, simulated, source = channel_labels(name, sources, ids, domains, units)
    d = archived['dimensions']
    projected = x@np.random.default_rng(0).normal(0, d**-.5, (x.shape[1], d))
    projected /= np.maximum(np.linalg.norm(projected, axis=1, keepdims=True), 1e-12)
    x = np.column_stack([projected, np.ones(len(projected))])
    order = ('pool', 'scoring', 'outcome') if fold == 0 else ('pool', 'outcome', 'scoring')
    masks = [roles == role for role in order]
    for i, before in enumerate(masks):
        for after in masks[i+1:]:
            if np.intersect1d(units[before], units[after]).size:
                raise ValueError('Patient/specimen crossed the predictive evaluation roles')
    pool, scoring, outcome = [Groups(x[mask], domains[mask], units[mask]) for mask in masks]
    values = outcomes[masks[0]]
    if known is not None and not simulated:
        raise ValueError('A known response channel is supported only for the declared simulator')
    prices = [1, spec['repeat_cost'], spec['reference_cost']]

    def actual_values(seed):
        if not simulated:
            return values
        y = values[:, 2]
        noise = np.asarray(spec['error_rates_simulated'])[y]
        rng = np.random.default_rng([88181, seed])
        return np.column_stack([y^(rng.random(len(y)) < noise), y^(rng.random(len(y)) < noise), y])

    def open_pool(budget, rng_seed=0, existing=None):
        oracle = PaidObservations(actual_values(rng_seed), prices, budget)
        if existing is not None:
            oracle.bought.update(map(tuple, np.argwhere(existing >= 0).tolist()))
        return oracle

    def opening(seed, count, *, buy_repeat=True):
        selected = np.random.default_rng([seed, 85591]).choice(len(pool.features), count, replace=False)
        evidence = np.full((len(pool.features), 3), -1, dtype=np.int8)
        n_calibration = 4
        oracle = open_pool(count+n_calibration*(prices[2]+int(buy_repeat)*prices[1]), seed)
        for i in selected:
            evidence[i, 0] = oracle.purchase(i, 0)
        chosen = sorted(selected, key=lambda i: evidence[i, 0])
        calibrate = chosen[:n_calibration//2]+chosen[-n_calibration//2:]
        for i in calibrate:
            if buy_repeat:
                evidence[i, 1] = oracle.purchase(i, 1)
            evidence[i, 2] = oracle.purchase(i, 2)
        return evidence, oracle.spent, (count, n_calibration*int(buy_repeat), n_calibration)

    return Study(name, pool, scoring, outcome, outcomes[masks[1], 2], outcomes[masks[2], 2],
                 np.arange(len(pool.features)),
                 dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), fold=fold,
                      feature_provenance=archived['provenance'], simulated_votes=simulated,
                      known_channel=known is not None, group_unit='specimen or patient' if name != 'cifar10n' else 'image'),
                 open_pool, opening, 'noisy', spec['reference_cost'])
