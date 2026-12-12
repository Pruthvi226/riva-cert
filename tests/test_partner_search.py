import numpy as np
import pytest

from riva_cert.acquisition.partners import PartnerDesign, scalar_residual


def test_general_search_and_heterogeneous_costs():
    rng = np.random.default_rng(31)
    factor = rng.normal(size=(9, 9))
    precision = factor @ factor.T + np.eye(9)
    targets = (rng.normal(size=(2, 9)), rng.normal(size=(3, 9)))
    actions = rng.normal(size=(217, 9))
    costs = rng.integers(1, 6, len(actions))
    design = PartnerDesign(precision, targets, actions, costs)
    for _ in range(10):
        query = rng.normal(size=9)
        risks = np.array([scalar_residual(precision, targets, query, a) for a in actions])
        np.testing.assert_allclose(design.residuals(query, np.arange(len(actions))), risks)
        viable = np.flatnonzero(costs <= 3)
        expected = viable[np.argmin(risks[viable])]
        for method in (design.exhaustive, design.screened):
            result = method(query, 5, 2, chunk_size=8)
            assert result.index == expected
            assert result.risk == pytest.approx(risks[expected])
            assert method(query, 1, 2) is None
        batched = design.screened_batch(query, 5, 2, seed_size=3)
        assert (batched.index, batched.risk) == (expected, pytest.approx(risks[expected]))
        cascade = design.screened_domains(query, 5, 2, seed_size=3, cascade_min=1)
        assert (cascade.index, cascade.risk) == (expected, pytest.approx(risks[expected]))
        envelope = design.screened_domains(query, 5, 2, seed_size=3, cascade_min=1, domain_envelope=True)
        assert (envelope.index, envelope.risk) == (expected, pytest.approx(risks[expected]))
        with pytest.raises(ValueError, match="zero direct"):
            design.restricted(query, 5, 2)


def test_restricted_partner_sign_ties_and_flat_domain():
    query = np.array([1., 0., 1.])
    partners = [[0, 0, 4], [0, 0, 2], [0, 0, -2], [0, 0, 0]]
    design = PartnerDesign(np.eye(3), [[1, 0, 0], [0, 1, 0]], partners, [3, 1, 1, 1])
    best = design.restricted(query, 2, 1)
    assert best.index == 1
    assert best.risk == design.exhaustive(query, 2, 1).risk == 1
    assert design.training_risk(query) == 1
    assert design.interaction(query, [1, 3])[0, 0] > 0
    assert design.interaction(query, [1, 3])[0, 1] == pytest.approx(0)
    assert design.restricted(query, 1, 1) is None
    redundant = PartnerDesign(np.eye(2), [[1, 0]], [[1, 0]], [1])
    assert redundant.interaction([1, 0], [0])[0, 0] == pytest.approx(-1/3)


def test_nearly_parallel_whitened_actions():
    precision = np.diag([1e-12, 0.1, 1.0])
    target = np.array([[1e-6, 1., 0], [0, 0, 1]])
    query = np.array([1., 0, 0])
    partners = np.array([[1., 0.02, 0], [-1., 0.01, 0], [0., 0, 1]])
    design = PartnerDesign(precision, [target], partners, [1, 1, 1])
    risks = [scalar_residual(precision, [target], query, p) for p in partners]
    np.testing.assert_allclose(design.residuals(query, [0, 1, 2]), risks, rtol=1e-12)
    assert design.screened(query, 2, chunk_size=1).index == int(np.argmin(risks))
    assert design.screened_domains(query, 2, seed_size=1, cascade_min=1).index == int(np.argmin(risks))
    assert design.screened_domains(query, 2, seed_size=1, cascade_min=1,
                                   domain_envelope=True).index == int(np.argmin(risks))


def test_domain_envelope_affordability_and_switch():
    # A strong partner can switch the worst domain. When it is unaffordable,
    # the weak affordable partner cannot bring the leader below domain 1.
    design = PartnerDesign(np.eye(2), [[2., 0.], [0., 1.]],
                           [[.1, 0.], [6., 0.], [-6., 0.]], [1, 4, 4])
    for budget, domains in ((2, 1), (5, 2)):
        screened = design.screened_domains([0., 0.], budget, 1, seed_size=1,
                                           cascade_min=1, domain_envelope=True)
        exact = design.exhaustive([0., 0.], budget, 1)
        assert screened.active_domains == domains
        assert (screened.index, screened.risk) == (exact.index, exact.risk)


def test_domain_envelope_retains_near_tied_domains():
    design = PartnerDesign(np.eye(2), [[1., 0.], [0., 1. + 1e-15]],
                           [[0., 0.], [0., 0.]], [1, 1])
    screened = design.screened_domains([0., 0.], 1, seed_size=1, domain_envelope=True)
    assert screened.active_domains == 2
    assert screened.index == 0


def test_domain_envelope_preserves_each_feasible_objective():
    rng = np.random.default_rng(4402)
    width = 12
    matrix = rng.normal(size=(width, width))
    precision = np.eye(width) + matrix @ matrix.T
    targets = [rng.normal(size=(5, width)) * scale for scale in (3., 1., .5)]
    actions = rng.normal(size=(100, width)) / 2
    costs = rng.integers(1, 5, len(actions))
    design = PartnerDesign(precision, targets, actions, costs)
    indices = np.flatnonzero(costs <= 2)
    query = rng.normal(size=width)
    whitened = design._query(query)
    alpha = 1 + whitened @ whitened
    direct = tuple(target @ whitened for target in design.targets)
    gain = np.array([g @ g for g in direct]) / alpha
    active = design._envelope_domains(direct, gain, alpha, indices, 1e-12)
    assert 0 < len(active) < len(targets)
    full = [scalar_residual(precision, targets, query, actions[i]) for i in indices]
    reduced = [scalar_residual(precision, [targets[d] for d in active], query, actions[i])
               for i in indices]
    np.testing.assert_allclose(full, reduced, atol=1e-12, rtol=1e-12)


def test_domain_cascade_prunes_loose_unsigned_bounds_and_preserves_ties():
    x = np.r_[np.linspace(1., 4., 255), [5., 5.]]
    partners = np.column_stack([x, np.zeros((len(x), 2))])
    targets = ([[1., 0., 0.]], [[0., .01, 0.]], [[0., 0., .01]])
    design = PartnerDesign(np.eye(3), targets, partners, np.ones(len(x)))
    training = np.array([5., 0., 0.])
    exact = design.exhaustive(training, 2, 1)
    batch = design.screened_batch(training, 2, 1)
    cascade = design.screened_domains(training, 2, 1)
    assert cascade.index == exact.index == 255
    assert cascade.risk == exact.risk
    assert cascade.evaluated < batch.evaluated / 2
    assert cascade.domain_evaluations < batch.evaluated * len(targets)
    assert design.screened_domains(training, 1, 1) is None
