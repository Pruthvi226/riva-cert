import numpy as np
import pytest

from riva_cert.models import convex_reference
from riva_cert.models.convex_reference import fit, refit_branches, risk_vectors


def test_repeat_identity_updates_one_target_exactly():
    x = np.array([[1, -1], [1, 1]], dtype=float)
    evidence = {0: np.array([0.3, 0.7]), 1: np.array([0.0, 1.0])}
    branches = refit_branches(x, evidence, 0, evidence[0], np.eye(2), 1.0)
    assert branches[0].probability == pytest.approx(0.3)
    expected = fit(x, np.eye(2), 1.0)
    np.testing.assert_allclose(branches[0].weights, expected)
    assert len(evidence) == 2 and evidence[0][0] == 0.3


def test_uninformative_repeat_preserves_refit_and_risks():
    x = np.array([[1, -1], [1, 1]], dtype=float)
    q = np.array([[0.8, 0.2], [0.1, 0.9]])
    baseline = fit(x, q, 1.0)
    branches = refit_branches(x, dict(enumerate(q)), 0, q[0], np.full((2, 2), 0.5), 1.0)
    for branch in branches.values():
        np.testing.assert_allclose(branch.weights, baseline)
    risk = risk_vectors(baseline, [(x, np.eye(2))])
    assert 0 <= risk.item() <= 1


def test_line_search_failure_requires_finite_stationary_solution(monkeypatch):
    original = convex_reference.minimize

    def report_abnormal(*args, **kwargs):
        result = original(*args, **kwargs)
        result.success = False
        result.message = "ABNORMAL"
        return result

    features = np.array([[1., -1.], [1., 1.]])
    expected = fit(features, np.eye(2), 0.2)
    monkeypatch.setattr(convex_reference, "minimize", report_abnormal)
    np.testing.assert_array_equal(fit(features, np.eye(2), 0.2), expected)

    def report_nonstationary(*args, **kwargs):
        result = report_abnormal(*args, **kwargs)
        result.x = np.zeros_like(result.x)
        return result

    monkeypatch.setattr(convex_reference, "minimize", report_nonstationary)
    with pytest.raises(RuntimeError, match="gradient residual"):
        fit(features, np.eye(2), 0.2)

    attempts = []

    def recover(*args, **kwargs):
        attempts.append(kwargs["options"])
        return (report_nonstationary if len(attempts) == 1 else original)(*args, **kwargs)

    monkeypatch.setattr(convex_reference, "minimize", recover)
    np.testing.assert_allclose(fit(features, np.eye(2), 0.2), expected, atol=1e-7)
    assert len(attempts) == 2 and attempts[-1]["ftol"] == 0
