from itertools import product

import numpy as np
from numpy.testing import assert_allclose
from scipy.special import expit

from riva_cert.risk.annotation_alignment import fit_evidence, likelihood
from riva_cert.risk.refit_approximation import fresh_vote_updates, logit_terms


def test_noisy_logit_gradient_and_curvature_agree_with_difference_quotients():
    z = np.array([-2., -.2, .3, 1.8])
    e = np.array([[.8, .15], [.2, .8], [0., 1.], [1., 0.]])
    h = 1e-4

    def loss(t):
        p = expit(t)
        return -np.log((1-p)*e[:, 0]+p*e[:, 1])

    g, c = logit_terms(z, e)
    assert_allclose(g, (loss(z+h)-loss(z-h))/(2*h), atol=1e-8)
    assert_allclose(c, (loss(z+h)+loss(z-h)-2*loss(z))/h**2, atol=1e-7)


def test_low_rank_newton_matches_direct_branch_system_for_clean_and_noisy_heads():
    x = np.random.default_rng(98).normal(size=(9, 12))*.2
    state = np.full((len(x), 3), -1)
    state[:6, 0] = [0, 1, 0, 1, 0, 1]
    state[:4, 2] = [0, 1, 0, 1]
    for mode, ridge in (("clean", 1.), ("noisy", .5)):
        model = fit_evidence(x, state, mode)
        influence, newton, details = fresh_vote_updates(x, state, model, np.array([6, 7, 8]), target_features=x)
        paid = x[:6]
        c = logit_terms(paid@model.coefficients, likelihood(state[:6], model.first, model.repeat, mode))[1]
        h0 = ridge*np.eye(x.shape[1]) + (paid.T*c)@paid
        assert_allclose(details["target_logit_sd"]**2, np.sum(x*np.linalg.solve(h0, x.T).T, axis=1))
        rates = np.array([0., 1.]) if mode == "clean" else model.first
        for i, u in enumerate(x[6:]):
            for r, e in enumerate([1-rates, rates]):
                g, h = logit_terms(u@model.coefficients, e)
                assert_allclose(influence[i, r], np.linalg.solve(h0, -g*u), atol=1e-11)
                assert_allclose(newton[i, r], np.linalg.solve(h0+h*np.outer(u, u), -g*u), atol=1e-11)
        assert details["newton_fallbacks"] == 0


def test_rank_two_newton_matches_dense_response_conditioned_updates():
    x = np.random.default_rng(121).normal(size=(9, 12))*.3
    state = np.full((len(x), 3), -1)
    state[:6, 0] = [0, 1, 0, 1, 0, 1]
    state[:4, 2] = [0, 1, 0, 1]
    menu = np.array([6, 7, 8])
    pairs = np.array([[0, 1], [0, 2], [1, 2]])
    for mode, ridge in (("clean", 1.), ("noisy", .5)):
        model = fit_evidence(x, state, mode)
        _, _, details = fresh_vote_updates(x, state, model, menu, pair_indices=pairs)
        paid = x[:6]
        c = logit_terms(paid@model.coefficients, likelihood(state[:6], model.first, model.repeat, mode))[1]
        h0 = ridge*np.eye(x.shape[1]) + (paid.T*c)@paid
        rates = np.array([0., 1.]) if mode == "clean" else model.first
        emissions = np.stack([1-rates, rates])
        for i, u in enumerate(x[menu[pairs]]):
            for j, response in enumerate(product((0, 1), repeat=2)):
                g, h = logit_terms(u@model.coefficients, emissions[list(response)])
                dense = np.linalg.solve(h0+(u.T*h)@u, -u.T@g)
                assert_allclose(details["pair_deltas"][i, j], dense, atol=1e-11)
        assert details["pair_fallbacks"] == 0
