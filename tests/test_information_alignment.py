import numpy as np

from riva_cert.risk.information_alignment import (
    Groups, alignment_scores, brier_gain_parts, expected_brier, paid_residual_risk, robust_gain,
)
from riva_cert.risk.annotation_alignment import (
    FittedEvidence, REFERENCE, REPEAT, VOTE, candidate_information, fit_evidence, information_precision,
    information_scores, posterior_target_scores, posterior_target_weights,
)


def test_brier_gain_and_paid_control_variate_agree_with_direct_brier():
    groups = Groups(np.eye(3), np.array([0, 0, 1]), np.arange(3))
    old = np.array([.4, .7, .2])
    new = np.array([[.6, .6, .1], [.3, .8, .4]])
    label = np.array([0, 1, 1])
    align, movement = brier_gain_parts(old, new, label, groups)
    expected = expected_brier(new, label, groups)
    assert np.allclose(align-movement, expected_brier(old, label, groups)-expected)
    assert np.allclose(paid_residual_risk(new, old, groups, np.arange(3), label), expected)


def test_worst_domain_switch_and_rank_reversal():
    future = np.array([[[.1, .9], [.9, .1]], [[.55, .55], [.55, .55]]])
    values = robust_gain([.6, .6], future, [.5, .5])
    assert np.allclose(values, [-.3, .05])
    result = alignment_scores([.1, .05], values, 1)
    assert result['kendall'] == -1 and result['top_k'] == 0
    assert np.isclose(result['regret'], .35)


def test_repeat_is_conditioned_on_the_first_vote_and_added_once():
    features = np.ones((2, 1))
    evidence = np.array([[1, -1, -1], [-1, -1, -1]])
    model = FittedEvidence(np.zeros(1), np.array([.2, .8]), np.array([[.1,.3],[.7,.9]]), 'noisy')
    q, u, _ = candidate_information(features, evidence, model, [0,0,1], [REPEAT,REFERENCE,VOTE])
    assert np.allclose(q, [.78, .8, .5])
    s = information_precision(features, evidence, model)
    assert np.allclose(s, .5+u[-1]**2)
    evidence[0, REPEAT] = 1
    assert np.allclose(information_precision(features, evidence, model), s+u[0]**2)


def test_clean_regime_fits_the_purchased_values_only():
    features = np.array([[1.,0],[0,1],[10,10]])
    known = np.array([[1,-1,-1],[0,-1,-1],[-1,-1,-1]])
    a = fit_evidence(features, known, 'clean')
    b = fit_evidence(features[:2], known[:2], 'clean')
    assert np.allclose(a.coefficients, b.coefficients)


def test_posterior_targets_match_direct_inversion_and_existing_scores():
    rng = np.random.default_rng(31)
    x = rng.normal(size=(7, 4))
    groups = Groups(x, np.array([0, 0, 0, 1, 1, 1, 1]), np.array([0, 0, 1, 2, 2, 3, 4]))
    p = np.array([.05, .12, .2, .31, .5, .64, .88])
    precision = np.eye(4)+x.T@x
    atoms = rng.normal(size=(5, 4))
    for target in ("ordinary", "balanced", "legacy"):
        weights = posterior_target_weights(groups, p, target)
        goals = np.einsum("id,ij,ik->djk", weights, x, x)
        before = np.einsum("dij,ji->d", goals, np.linalg.inv(precision))
        after = np.array([np.einsum("dij,ji->d", goals, np.linalg.inv(precision+np.outer(a, a))) for a in atoms])
        for aggregation, reduce in (("mean", np.mean), ("minimax", np.max)):
            got = posterior_target_scores(precision, groups, p, atoms, target=target, aggregation=aggregation)
            assert np.allclose(got, reduce(before)-reduce(after, axis=1))
    legacy, mean, _ = information_scores(precision, groups, p, atoms)
    assert np.allclose(legacy, posterior_target_scores(precision, groups, p, atoms, target="legacy", aggregation="minimax"))
    assert np.allclose(mean, posterior_target_scores(precision, groups, p, atoms, target="ordinary", aggregation="mean"))
    ordinary = posterior_target_weights(groups, p, "ordinary")
    assert np.allclose(ordinary, posterior_target_weights(groups, p, "balanced", prevalence=[.5, .5]))


def test_balanced_target_is_finite_at_degenerate_and_nearly_degenerate_priors():
    groups = Groups(np.eye(4), np.array([0, 0, 1, 1]), np.arange(4))
    weights = posterior_target_weights(groups, np.array([1e-310, 2e-310, 1., 1.]), "balanced")
    assert np.isfinite(weights).all() and (weights >= 0).all()
    assert 0 < weights[0, 0] < .25
    assert not weights[:, 1].any()
