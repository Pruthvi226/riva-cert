import numpy as np
from scipy.special import expit

from riva_cert.models.binary_channel import fit, noisy_rows, precision, reference_rows


def test_conditional_fisher_recovers_joint_information_in_expectation():
    x = np.array([[1., -0.2]])
    parameters = np.array([.2, -.5, -1.9, -1.2])
    vote, noisy = noisy_rows(parameters, x)
    expected = noisy.T @ noisy
    for v, chance in enumerate([1 - vote[0], vote[0]]):
        _, reference = reference_rows(parameters, x, np.array([v]))
        expected += chance * (reference.T @ reference)
    truth = expit(x @ parameters[:-2])[0]
    fpr, fnr = expit(parameters[-2:])
    joint = np.zeros((4, 4))
    joint[:2, :2] = truth * (1 - truth) * (x.T @ x)
    joint[2, 2] = (1 - truth) * fpr * (1 - fpr)
    joint[3, 3] = truth * fnr * (1 - fnr)
    np.testing.assert_allclose(expected, joint, atol=1e-15)


def test_estimation_and_precision_use_paid_references():
    rng = np.random.default_rng(101)
    x = np.column_stack((rng.normal(size=6000), np.ones(6000)))
    truth = (rng.random(len(x)) < expit(x @ [1.1, .2])).astype(int)
    rates = np.array([.14, .25])
    votes = truth ^ (rng.random(len(x)) < rates[truth])
    refs = np.where(rng.random(len(x)) < .4, truth, -1)
    result = fit(x, votes, refs)
    np.testing.assert_allclose(expit(result[-2:]), rates, atol=.03)
    assert np.all(np.linalg.eigvalsh(precision(result, x, votes, refs)) > 0)
