import numpy as np
from numpy.testing import assert_allclose

from riva_cert.risk.decision_acquisition import balanced_risk, conditioned_predictions, decision_scores
from riva_cert.risk.information_alignment import Groups


def test_exact_particle_enumeration_and_total_expectation():
    target = np.array([[.1, .4, .9], [.65, .4, .7]])
    clean = np.array([[0., .2, 1.], [1., 1., 1.], [.3, .3, .3]])
    noisy = .12+.64*clean
    for response in (clean, noisy):
        mass, future = conditioned_predictions(response, target)
        assert_allclose(mass.sum(axis=0), 1)
        assert_allclose(np.einsum("ri,rij->ij", mass, future),
                        np.broadcast_to(target.mean(axis=1), future.shape[1:]))
        for branch, likelihood in enumerate((1-response, response)):
            for i, weights in enumerate(likelihood):
                if weights.sum():
                    assert_allclose(future[branch, i], sum(w*t for w, t in zip(weights, target.T))/sum(weights))
        assert np.all((future >= 0) & (future <= 1))
    assert mass[0, 1] > 0
    assert conditioned_predictions(clean, target)[0][0, 1] == 0


def test_no_information_cost_normalization_and_single_domain():
    groups = Groups(np.eye(2), np.zeros(2), np.arange(2))
    predictions = np.array([[.9, .1], [.1, .9]])
    response = np.array([[.05, .95], [.05, .95], [.3, .3]])
    score = decision_scores(response, predictions, groups, [1, 2, 1], .5)
    assert_allclose(score[0], score[1])
    assert_allclose(score[:, 0], 2*score[:, 1])
    assert_allclose(score[:, 2], 0, atol=1e-15)
    assert_allclose(score, decision_scores(response, predictions, groups, [1, 2, 1], .5, chunk=1))


def test_grouped_risk_and_negative_value_without_threshold_switch():
    groups = Groups(np.eye(3), np.zeros(3), np.array([0, 0, 1]))
    assert_allclose(balanced_risk(np.array([1e-310, 1e-310, 1e-310]), groups.weights, .5), .5)
    assert_allclose(balanced_risk(np.zeros(3), groups.weights, .5), 0.)
    assert_allclose(balanced_risk(np.array([.8, .8, .25]), groups.weights, .5), .22431077694235585)
    score = decision_scores(np.array([[1., 0.]]), np.array([[.85, .99], [.49, .16]]),
                            Groups(np.eye(2), np.zeros(2), np.arange(2)), [1], .5)
    assert score[1, 0] < 0 and abs(score[2, 0]) < 1e-15
