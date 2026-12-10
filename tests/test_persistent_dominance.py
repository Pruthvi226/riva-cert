from fractions import Fraction

import numpy as np
import pytest

from riva_cert.acquisition.collective_dominance import find_rank_proof, transfer_rank_proof
from riva_cert.acquisition.persistent_dominance import (
    PersistentRankScreen, collective_interval_bounds, covariance_interval, interval_minimum, whiten_targets,
)

from test_collective_dominance import triangle_case


def test_exact_precision_interval_improves_strictly_over_relative_covariance():
    precision = np.eye(2)
    update = np.diag([0., 4.])
    contrast = np.diag([1., -2.])
    old = np.linalg.inv(precision + update)
    lower, upper = covariance_interval(precision, update, .5)
    exact, minimizing = interval_minimum(contrast, lower, upper)
    relaxed, _ = interval_minimum(contrast, old / 1.5, old / .5)
    assert exact == pytest.approx(float(Fraction(2, 9)))
    assert relaxed == pytest.approx(float(Fraction(-2, 15)))
    assert np.allclose(np.linalg.inv(minimizing)-update, np.diag([1.5, .5]))


def test_singular_interval_and_collective_strictness():
    val, witness = interval_minimum(np.diag([1., -2.]), np.eye(2), np.diag([1., 2.]))
    assert val == -3 and np.array_equal(witness, np.diag([1., 2.]))
    targets = np.stack([.1*np.eye(2)+np.diag([1., -1.]), .1*np.eye(2)-np.diag([1., -1.])])
    lower, upper = covariance_interval(np.eye(2), np.zeros((2, 2)), .5)
    assert max(interval_minimum(x, lower, upper)[0] for x in targets) < 0
    lo, hi = collective_interval_bounds(targets, lower, upper)
    assert lo == pytest.approx(2/15) and hi == pytest.approx(lo)


def test_rank_proof_transport_zero_drift_common_shift_and_failure(monkeypatch):
    target, retained = triangle_case()
    proof = find_rank_proof(target, retained, 1)
    assert proof is not None
    from riva_cert.acquisition import collective_dominance

    def fail(*args, **kwargs):
        pytest.fail('Transfer called a numerical optimizer')

    monkeypatch.setattr(collective_dominance, 'linprog', fail)
    assert transfer_rank_proof(proof, target, retained, 1) == proof.margin
    common = 32*np.eye(3)
    assert transfer_rank_proof(proof, target+common, retained+common, 1) > 0
    assert transfer_rank_proof(proof, target, retained + 1e-5*np.eye(3), 1) > 0
    # Each signed proof assigns either one quarter or three quarters to the
    # first retained domain. Opposing changes halve the weighted perturbation.
    drift = np.diag([3/256, -3/256, 0.])
    moved = retained + np.array([drift, -drift, -drift])
    assert proof.margin < 3/256
    assert transfer_rank_proof(proof, target, moved, 1) > 0
    assert transfer_rank_proof(proof, target, retained - np.eye(3), 1) is None
    assert transfer_rank_proof(proof, target, retained, 2) is None


def test_screen_reuses_proof_after_refit_and_keeps_domain_after_invalidation():
    target, retained = triangle_case()
    matrices = np.concatenate([retained, target[None]])
    screen = PersistentRankScreen((0, 1, 2))
    first, record = screen.screen(matrices, 1)
    assert first.tolist() == [True, True, True, False] and record['new'] == 1
    updated, _ = whiten_targets(np.diag([1.00001, .99999, 1.]), matrices)
    mask, record = screen.screen(updated, 1)
    assert np.array_equal(mask, first) and record['reused'] == 1 and record['attempted'] == 0
    updated[-1] += np.eye(3)
    mask, record = screen.screen(updated, 1, refresh=False)
    assert mask.all() and record['expired'] == 1
