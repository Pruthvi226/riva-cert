"""Reference-supported binary annotation likelihood and local observation information."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def noisy_rows(parameters, features):
    """Observed vote probabilities and expected rank-one Fisher vectors."""
    probability = expit(features @ parameters[:-2])
    false_positive, false_negative = expit(parameters[-2:])
    vote = false_positive * (1 - probability) + (1 - false_negative) * probability
    gradient = np.column_stack((
        features * ((1 - false_positive - false_negative) * probability * (1 - probability))[:, None],
        (1 - probability) * false_positive * (1 - false_positive),
        -probability * false_negative * (1 - false_negative),
    ))
    return vote, gradient / np.sqrt(np.maximum(vote * (1 - vote), 1e-15))[:, None]


def reference_rows(parameters, features, votes):
    """Class probability and conditional information after observing the item's vote."""
    false_positive, false_negative = expit(parameters[-2:])
    log_ratio = np.where(votes == 1, np.log1p(-false_negative) - np.log(false_positive),
                         np.log(false_negative) - np.log1p(-false_positive))
    posterior = expit(features @ parameters[:-2] + log_ratio)
    gradient_log_odds = np.column_stack((features, false_positive - votes, 1 - votes - false_negative))
    return posterior, gradient_log_odds * np.sqrt(posterior * (1 - posterior))[:, None]


def fit(features, votes, references, start=None):
    """Fit the joint likelihood with a fixed weak ridge and aligned channel constraints."""
    size = features.shape[1]
    ridge = np.r_[np.full(size, .5), [.25, .25]]
    center = np.r_[np.zeros(size), [logit(.15), logit(.15)]]
    paid = references >= 0
    hidden = ~paid

    def loss(parameters):
        errors = expit(parameters[-2:])
        probability = expit(features @ parameters[:-2])
        posterior, _ = reference_rows(parameters, features, votes)
        membership = np.where(paid, references, posterior)
        marginal, _ = noisy_rows(parameters, features[hidden])
        observed = np.where(votes[hidden] == 1, marginal, 1 - marginal)
        y, z = references[paid], votes[paid]
        class_likelihood = np.where(y == 1, probability[paid], 1 - probability[paid])
        channel_likelihood = np.where(y == 0, np.where(z == 1, errors[0], 1 - errors[0]),
                                      np.where(z == 0, errors[1], 1 - errors[1]))
        delta = parameters - center
        nll = (-np.log(observed).sum() - np.log(np.maximum(class_likelihood, 1e-15)).sum()
               - np.log(channel_likelihood).sum() + .5 * (ridge * delta) @ delta)
        gradient = np.r_[features.T @ (probability - membership),
                         (1 - membership) @ (errors[0] - votes),
                         membership @ (errors[1] - (1 - votes))]
        return nll, gradient + ridge * delta

    result = minimize(loss, center if start is None else start, jac=True, method="L-BFGS-B",
                      bounds=[(None, None)] * size + [(-7, -.02), (-7, -.02)],
                      options={"ftol": 1e-11, "gtol": 1e-6, "maxiter": 120})
    if not result.success:
        raise ArithmeticError(f"Channel fit failed: {result.message}")
    return result.x


def precision(parameters, features, votes, references):
    """Use observed-history local information, counting every vote once."""
    _, initial = noisy_rows(parameters, features)
    paid = references >= 0
    _, extra = reference_rows(parameters, features[paid], votes[paid])
    prior = np.r_[np.full(features.shape[1], .5), [.25, .25]]
    return np.diag(prior) + initial.T @ initial + extra.T @ extra


def predictive_targets(parameters, groups):
    """Compress grouped label-free delta-method gradients without changing their Gram matrices."""
    targets = []
    for features, weights in groups:
        probability = expit(features @ parameters[:-2])
        gradients = features * (np.sqrt(weights) * probability * (1 - probability))[:, None]
        factor = np.linalg.qr(gradients, mode="r")
        targets.append(np.pad(factor, ((0, 0), (0, 2))))
    return targets
