import numpy as np
from scipy.optimize import check_grad

from riva_cert.models.convex_reference import fit
from riva_cert.models.noisy_reference import fit_noisy, objective, refit_noisy_branches


def test_marginal_gradient_and_clean_limit():
    features = np.array([[1., -1.], [1., 1.]])
    noisy = np.array([[0.8, 0.1], [0.3, 0.7]])
    err = check_grad(
        lambda w: objective(w.reshape(2, 2), features, noisy, 0.2)[0],
        lambda w: objective(w.reshape(2, 2), features, noisy, 0.2)[1].ravel(),
        np.array([0.2, -0.1, 0.3, 0.7]),
    )
    assert err < 1e-6
    np.testing.assert_allclose(fit_noisy(features, np.eye(2), 0.2),
                               fit(features, np.eye(2), 0.2), atol=1e-7)


def test_noisy_repeat_uninformative_preserves_stationary_fit():
    features = np.array([[1., -1.], [1., 1.]])
    likelihood = np.array([[0.8, 0.1], [0.3, 0.7]])
    weights = fit_noisy(features, likelihood, 0.2)
    branches = refit_noisy_branches(features, dict(enumerate(likelihood)), 0, weights,
                                  np.array([[0.7, 0.3], [0.7, 0.3]]), 0.2)
    np.testing.assert_allclose([branch.probability for branch in branches.values()], [0.7, 0.3])
    for branch in branches.values():
        np.testing.assert_allclose(branch.weights, weights, atol=1e-7)
