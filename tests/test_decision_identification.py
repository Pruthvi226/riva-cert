from itertools import product

import numpy as np
import pytest

from riva_cert.risk.decision_identification import (
    Region, brier_affine, contrast_bounds, deterministic_regret, expected_first_vote,
    inverse_channel_region, mixed_regret, unrestricted_response_bounds,
)


def test_same_observations_reverse_fixed_and_refitted_choices():
    p = np.array([.6, .2])
    s, f = np.array([.6, .8]), np.array([.1, .3])
    np.testing.assert_allclose(f+(s-f)*p, .4)
    np.testing.assert_allclose(p*s*s+(1-p)*f*f, [.22, .20])
    predictions = np.array([.2, .6])
    np.testing.assert_allclose(predictions**2+(1-2*predictions)*p[:, None], [[.40, .24], [.16, .32]])
    x, z = np.array([1, -1])[:, None], np.array([0, 1])
    branches = .5+x*(z-.5)/2
    offsets, coeff = expected_first_vote(*brier_affine(branches[..., None], [[1]], [0], 1), [.4, .4])
    np.testing.assert_allclose(offsets[0]-offsets[1]+p*(coeff[0, 0, 2]-coeff[1, 0, 2]), [.02, -.06])


def test_sharp_channel_projection_and_rank_without_channel_identification():
    region = inverse_channel_region([[.4, .4], [.5, .5]], .2, sensitivity=(.6, .8), false_positive=(.1, .3))
    alpha = contrast_bounds(region, [1, 0, 0, 0])
    assert alpha[1] > alpha[0]
    lo, hi = contrast_bounds(region, [0, 0, -1, 1])
    np.testing.assert_allclose([lo, hi], [1/7, 1/3])
    exact = inverse_channel_region([[.4, .4]], .1)
    assert contrast_bounds(exact, [0, 0, 1]) == (0., 1.)
    with pytest.raises(ValueError, match="Cannot optimize"):
        inverse_channel_region([[.4, .4]], .1, sensitivity=(.8, .8), false_positive=(.5, .5))


def test_regret_can_maximize_inside_channel_polytope():
    region = Region(np.empty((0, 1)), [], ((0., 1.),))
    offsets = [[1., 1.], [0., 1.]]
    coeff = [[[0.], [0.]], [[1.], [-1.]]]
    np.testing.assert_allclose(deterministic_regret(region, offsets, coeff), [.5, 0], atol=1e-14)


def test_mixed_regret_against_exhaustive_action_probabilities():
    region = Region(np.empty((0, 1)), [], ((.2, .6),))
    offsets = np.array([[.04], [.36]])
    coeff = np.array([[[.6]], [[-.2]]])
    np.testing.assert_allclose(deterministic_regret(region, offsets, coeff), [.16, .16])
    weight, regret = mixed_regret(region, offsets, coeff)
    candidates = np.linspace(0, 1, 101)
    np.testing.assert_allclose(weight, [.5, .5])
    assert regret == pytest.approx(np.min(.16*np.maximum(candidates, 1-candidates)))


def test_multidomain_mixed_value_and_active_domain_switch():
    region = Region(np.empty((0, 1)), [], ((0., 1.),))
    offsets = np.array([[0., .4], [1., .4]])
    coeff = np.array([[[1.], [0.]], [[-1.], [0.]]])
    weights, regret = mixed_regret(region, offsets, coeff)
    np.testing.assert_allclose(weights, [.5, .5])
    assert regret == pytest.approx(.3)


def test_unrestricted_response_bound_against_exact_label_and_response_enumeration():
    rng = np.random.default_rng(5771)
    predictions = rng.random((3, 2, 4))
    domain_weights = np.array([[.5, 0], [.5, 0], [0, .7], [0, .3]])
    audited = unrestricted_response_bounds(predictions, domain_weights, [0], [1])
    unaudited = unrestricted_response_bounds(predictions, domain_weights, [], [])
    exact = np.zeros(3)
    for hidden in product((0, 1), repeat=3):
        risks = ((predictions-np.array([1, *hidden]))**2@domain_weights).max(axis=-1)
        for votes in product((0, 1), repeat=3):
            realized = risks[np.arange(3), votes]
            exact = np.maximum(exact, realized-realized.min())
    assert (audited >= exact-1e-12).all()
    assert (audited <= unaudited+1e-12).all()
