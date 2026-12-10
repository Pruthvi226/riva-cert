from decimal import Decimal, localcontext

import numpy as np
import pytest

from riva_cert.acquisition.batch_partners import BatchPartnerDesign
from riva_cert.acquisition.domain_dominance import pairwise_spectral_cap, transform_targets
from riva_cert.acquisition.partners import PartnerDesign


def test_strict_improvement_and_ties():
    a = np.diag(np.sqrt([2., 1.]))
    e = np.diag(np.sqrt([1.7, 1.1]))
    targets = [a, e]
    factors = transform_targets(targets, np.zeros(2), 1.)
    assert pairwise_spectral_cap(*factors, 1) == pytest.approx(.15)
    with localcontext() as context:
        context.prec = 70
        high_precision_gap = Decimal("2") + Decimal("1") - Decimal("1.7") - Decimal("1.1")
        high_precision_advantage = high_precision_gap - (Decimal("2") - Decimal("1.7")) / 2
    assert high_precision_advantage == Decimal("0.05")
    design = PartnerDesign(np.eye(2), targets, [[1, 0], [-1, 0], [0, 1]], [1, 1, 1])
    old = design.screened_domains([0, 0], 1, seed_size=1, domain_envelope=True)
    new = design.screened_domains([0, 0], 1, seed_size=1, joint_envelope=True)
    assert (old.active_domains, new.active_domains) == (2, 1)
    assert old.index == new.index == 0
    assert old.risk == new.risk


@pytest.mark.parametrize("rank", [1, 2, 4, 8, 16])
def test_relaxed_witness_and_compressed_bound(rank):
    rng = np.random.default_rng(802)
    q = rng.normal(size=19)
    a = np.eye(len(q)) - np.outer(q, q) / (1 + q @ q)
    targets = [rng.normal(size=(6, len(q))), rng.normal(size=(4, len(q)))]
    b = .9
    values, vectors = np.linalg.eigh(a)
    root = (vectors * np.sqrt(values)) @ vectors.T
    inverse_root = (vectors / np.sqrt(values)) @ vectors.T
    kroot = (vectors * np.sqrt(b**2 * values / (1 + b**2 * values))) @ vectors.T
    raw = targets[0].T @ targets[0] - targets[1].T @ targets[1]
    gap = root @ raw @ root
    eigenvalues, eigenvectors = np.linalg.eigh(kroot @ gap @ kroot)
    selected = eigenvectors[:, np.flatnonzero(eigenvalues > 1e-12)[-rank:]]
    p = kroot @ selected @ selected.T @ kroot
    h = np.linalg.solve(np.eye(len(q)) - p, p)
    uu = inverse_root @ h @ inverse_root
    assert np.linalg.matrix_rank(uu, tol=1e-10) <= rank
    assert np.linalg.eigvalsh(uu)[-1] <= b**2 + 1e-12
    full_cap = np.maximum(eigenvalues[-rank:], 0).sum()
    assert np.trace(gap @ p) == pytest.approx(full_cap)
    assert pairwise_spectral_cap(*transform_targets(targets, q, b), rank) == pytest.approx(full_cap)


def test_batch_approximation_retains_objective_regret_bound():
    targets = [np.diag(np.sqrt([2., 0.])), np.diag(np.sqrt([0., 1.9]))]
    updates = np.array([[[1., 0.], [0., 0.]], [[.5, -.1], [.5, .1]]])
    design = BatchPartnerDesign(np.eye(2), targets, updates, [1, 1])
    exact = design.select([0, 0], 1)
    joint = design.select([0, 0], 1, method="joint")
    approximate = design.select([0, 0], 1, method="joint", epsilon=1.)
    assert exact.index == joint.index == 1
    assert approximate.index == 0
    assert approximate.active_domains == 1
    u = updates[approximate.index]
    actual = max(np.trace(t @ np.linalg.solve(np.eye(2) + u @ u.T, t.T)) for t in targets)
    assert 0 < actual - exact.risk < 1.


def test_convex_mixture_strictly_contains_pairwise_certificates():
    a, b, e = np.diag([2., 0.]), np.diag([0., 2.]), np.eye(2)
    # At B=1, K=I/2. Cholesky is unnecessary for these diagonal factors.
    root = lambda h: np.diag(np.sqrt(h.diagonal() / 2))
    assert pairwise_spectral_cap(root(a), root(e), 1) == pytest.approx(.5)
    assert pairwise_spectral_cap(root(b), root(e), 1) == pytest.approx(.5)
    assert pairwise_spectral_cap(root((a + b) / 2), root(e), 1) == pytest.approx(0)


def test_near_equal_domains_and_tiny_costs_retain_the_optimum():
    covariance = np.diag([1e-10, 1., 1.])
    targets = [np.eye(3), np.diag([1., 1., 1. + 1e-14])]
    actions = np.array([[1e4, .001, 0], [-1e4, .001, 0], [0, 0, .01]], dtype=np.float32)
    design = PartnerDesign(covariance, targets, actions, [1e-14, 2e-14, 3e-14])
    query = np.array([1., .001, 0])
    exact = design.exhaustive(query, 2e-14)
    joint = design.screened_domains(query, 2e-14, joint_envelope=True, seed_size=1)
    assert joint.index == exact.index
    assert joint.risk == pytest.approx(exact.risk, rel=1e-12)
