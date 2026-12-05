import numpy as np
import pytest

from riva_cert.acquisition.point import select
from riva_cert.oracle.replay import ReplayOracle


def test_oracle_only_reveals_purchases_and_conserves_budget():
    oracle = ReplayOracle({"first": 1, "second": 0}, 1)
    with pytest.raises(ValueError, match="outside"):
        oracle.purchase("evaluation")
    assert oracle.spent == 0
    assert oracle.purchase("first") == 1
    with pytest.raises(ValueError, match="repeat"):
        oracle.purchase("first")
    with pytest.raises(ValueError, match="exhausted"):
        oracle.purchase("second")
    assert oracle.spent == 1


def test_entropy_does_not_request_audit_risks():
    def forbidden(_):
        pytest.fail("Entropy has no access to the audit scorer")

    x = np.array([[1.0], [0.0]])
    selected, _ = select("entropy", x, {}, [0, 1], np.array([[1.0, -1.0]]), 1.0, forbidden)
    assert selected == 1


@pytest.mark.parametrize("method", ["gradient", "newton", "newton_cg"])
def test_matching_channel_updates_cancel_at_first_order(method):
    from riva_cert.acquisition.approximation import approximate_branches

    weights = np.array([[0.3, -0.3], [-0.1, 0.1]])
    design = np.array([[1., 2.], [0., 1.]])
    branches = approximate_branches(weights, design, np.array([0.5, 1.]), 0.1, method)
    expected = sum(branch.probability * branch.weights for branch in branches.values())
    np.testing.assert_allclose(expected, weights, atol=1e-12)


def test_matrix_free_and_dense_newton_match_on_nonuniform_multiclass_problem():
    from riva_cert.acquisition.approximation import approximate_branches

    rng = np.random.default_rng(42)
    weights = rng.normal(size=(8, 5))
    design = rng.normal(size=(13, 8))
    candidate = rng.normal(size=8)
    dense = approximate_branches(weights, design, candidate, 0.08, "newton", damping=0.01)
    matrix_free = approximate_branches(weights, design, candidate, 0.08, "newton_cg", damping=0.01)
    for outcome, branch in dense.items():
        assert matrix_free[outcome].probability == branch.probability
        np.testing.assert_allclose(matrix_free[outcome].weights, branch.weights, atol=1e-9)
