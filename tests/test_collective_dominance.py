import numpy as np
import pytest

from riva_cert.acquisition.collective_dominance import (
    convex_collective_margin,
    finite_collective_margin,
    rank_aware_certificate,
)


def triangle_case(delta=.01):
    target = 4 * np.eye(3)
    h = np.diag([-.5, -.5, 1.])
    a = np.diag([-.5, .5, 0.])
    b = np.zeros((3, 3))
    b[0, 1] = b[1, 0] = -.5
    differences = np.stack([h - 2*a, h + 2*a - 4*b, h + 2*a + 4*b]) - delta * np.eye(3)
    return target, target - differences


def test_three_domain_strict_separation():
    target, retained = triangle_case()
    assert np.linalg.eigvalsh(retained).min() > 0
    p0 = np.diag([.25, .25, 0.])
    assert finite_collective_margin(target, retained, [p0]) == pytest.approx(.225)
    lo, hi, _ = convex_collective_margin(target, retained, .5*np.eye(3), 1)
    assert lo > .2 and hi >= lo - 1e-8
    assert rank_aware_certificate(target, retained, 1) > 0
    directions = np.random.default_rng(902).normal(size=(300, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    updates = .5 * np.einsum("ni,nj->nij", directions, directions)
    assert finite_collective_margin(target, retained, updates) < 0


def test_two_retained_or_failed_rank_witness_keeps_domain():
    target, retained = triangle_case()
    assert rank_aware_certificate(target, retained[:2], 1) is None
    assert rank_aware_certificate(target, retained, 2) is None
    assert rank_aware_certificate(target, retained - np.eye(3), 1) is None


def test_supplied_twelve_domain_construction():
    p0 = np.diag([.25, .25, 0.])
    x0 = (np.eye(3) - p0) / 2.5
    target = np.eye(3)
    retained = []
    for i, j in zip(*np.triu_indices(3), strict=True):
        e = np.zeros((3, 3))
        e[i, j] += .5
        e[j, i] += .5
        for sign in (-1, 1):
            retained.append(target + sign * (e - x0[i, j]*target) - .01*target)
    assert np.linalg.eigvalsh(retained).min() > 0
    assert finite_collective_margin(target, retained, [p0]) == pytest.approx(.025)
    assert rank_aware_certificate(target, retained, 1) > 0


def test_three_domain_anisotropic_rank_two_extension():
    cap = np.array([.35, .4, .6, .8])
    beta = .4
    target, retained = triangle_case(beta / (4 * (3 - beta)))
    coefficients = target[None] - retained
    bound = np.max(abs(np.linalg.eigvalsh(coefficients)))
    penalty = 7 * bound / cap[0]
    extended = np.zeros((3, 4, 4))
    extended[:, 1:, 1:] = coefficients
    extended[:, 0, 0] = -penalty
    extended[:, 3, 3] += penalty * (1 - cap[0])
    target = (1 + abs(np.linalg.eigvalsh(extended)).max()) * np.eye(4)
    retained = target[None] - extended
    assert np.linalg.eigvalsh(retained).min() > 0

    endpoints = np.array([np.diag([cap[0], beta, 0, 0]), np.diag([cap[0], 0, beta, 0])])
    assert finite_collective_margin(target, retained, [endpoints.mean(axis=0)]) == pytest.approx(beta / 4)
    lo, _, _ = convex_collective_margin(target, retained, np.diag(cap), 2)
    assert lo >= beta / 4 - 1e-8

    rotations, _ = np.linalg.qr(np.random.default_rng(904).normal(size=(300, 4, 2)))
    factors = np.sqrt(cap)[:, None] * rotations
    rank_feasible = np.concatenate([endpoints, factors @ factors.swapaxes(-1, -2)])
    assert finite_collective_margin(target, retained, rank_feasible) < 0
