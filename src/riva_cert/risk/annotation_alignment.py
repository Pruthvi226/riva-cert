"""Binary local-information and exact refit tools for paid annotation studies."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import expit, xlogy


VOTE, REPEAT, REFERENCE = range(3)


@dataclass(frozen=True)
class FittedEvidence:
    coefficients: np.ndarray
    first: np.ndarray
    repeat: np.ndarray
    mode: str


def likelihood(evidence, first, repeat, mode):
    """One joint per-item likelihood in latent class order [0, 1]."""
    out = np.ones((len(evidence), 2))
    votes, second, reference = evidence.T
    seen = votes >= 0
    likelihood_positive = np.asarray(first)[None]
    out[seen] *= np.where(votes[seen, None], likelihood_positive, 1-likelihood_positive)
    twice = second >= 0
    if twice.any():
        probabilities = repeat[:, votes[twice]].T
        out[twice] *= np.where(second[twice, None], probabilities, 1-probabilities)
    trusted = (votes if mode == 'clean' else reference) >= 0
    values = votes if mode == 'clean' else reference
    out[trusted] *= values[trusted, None] == np.arange(2)
    return out


def fit_evidence(features, evidence, mode, *, known=None, start=None):
    """Fit a regularized binary head with paid plug-in channel estimates."""
    votes, repeat, reference = evidence.T
    prior = np.array([.18, .78])
    table = np.broadcast_to(prior[:, None], (2, 2)).copy()
    first = prior.copy()
    if mode == 'clean':
        first = np.array([.5, .5])
    elif known is not None:
        first = np.asarray(known)
        table = np.broadcast_to(first[:, None], (2, 2)).copy()
    else:
        for y in range(2):
            paid = (reference == y) & (votes >= 0)
            first[y] = (votes[paid].sum()+4*prior[y])/(paid.sum()+4)
            for first_vote in range(2):
                second = (reference == y) & (votes == first_vote) & (repeat >= 0)
                table[y, first_vote] = (repeat[second].sum()+4*prior[y])/(second.sum()+4)
    used = (evidence >= 0).any(axis=1)
    x = features[used]
    emission = likelihood(evidence[used], first, table, mode)
    ridge = .5 if mode != 'clean' else 1.

    def loss(coefficients):
        linear = x@coefficients
        p = expit(linear)
        den = (1-p)*emission[:, 0]+p*emission[:, 1]
        q = p*emission[:, 1]/np.maximum(den, 1e-300)
        value = -np.log(np.maximum(den, 1e-300)).sum()+ridge/2*(coefficients@coefficients)
        return value, x.T@(p-q)+ridge*coefficients

    result = minimize(loss, np.zeros(features.shape[1]) if start is None else start, jac=True,
                      method='L-BFGS-B', options=dict(ftol=1e-13, gtol=1e-7, maxiter=250))
    if not result.success:
        raise ArithmeticError(f'Exact annotation refit failed: {result.message}')
    return FittedEvidence(result.x, first, table, mode)


def conditional_probability(features, evidence, model):
    p = expit(features@model.coefficients)
    emission = likelihood(evidence, model.first, model.repeat, model.mode)
    posterior = p*emission[:, 1]/np.maximum((1-p)*emission[:, 0]+p*emission[:, 1], 1e-300)
    return posterior


def candidate_information(features, evidence, model, index, kind):
    index, kind = np.asarray(index), np.asarray(kind)
    x = features[index]
    state = evidence[index]
    p = conditional_probability(x, state, model)
    rates = np.repeat(np.array([[0., 1.]]), len(index), axis=0)
    if model.mode != 'clean':
        rates[kind == VOTE] = model.first
        repeated = kind == REPEAT
        if repeated.any():
            rates[repeated] = model.repeat[:, state[repeated, VOTE]].T
    change = rates[:, 1]-rates[:, 0]
    observed = rates[:, 0]+change*p
    derivative = change*p*(1-p)
    row = x*(derivative/np.sqrt(np.maximum(observed*(1-observed), 1e-15)))[:, None]
    return observed, row, rates


def information_precision(features, evidence, model):
    """Add expected conditional information once for each purchased response."""
    history = np.full_like(evidence, -1)
    result = np.eye(features.shape[1]) * (1 if model.mode == 'clean' else .5)
    for action in (VOTE, REPEAT, REFERENCE):
        ids = np.flatnonzero(evidence[:, action] >= 0)
        if len(ids):
            _, rows, _ = candidate_information(features, history, model, ids, np.full(len(ids), action))
            result += rows.T @ rows
            history[ids, action] = evidence[ids, action]
    return result


def information_scores(precision, groups, p, actions):
    """Rank-one minimax posterior trace and mean predictive Fisher criteria."""
    factor = np.linalg.cholesky(precision)
    x = solve_triangular(factor, groups.features.T, lower=True).T
    u = solve_triangular(factor, actions.T, lower=True).T
    denom = 1+np.sum(u*u, axis=1)
    gradient = x*(p*(1-p))[:, None]
    start = groups.reduce(np.sum(gradient**2, axis=1))
    by_domain = groups.reduce((u@gradient.T)**2)/denom[:, None]
    fisher = x*np.sqrt(p*(1-p))[:, None]
    mean_fisher = (groups.reduce((u@fisher.T)**2)/denom[:, None]).mean(axis=1)
    return start.max()-(start-by_domain).max(axis=1), mean_fisher, by_domain


def posterior_target_weights(groups, p, target, *, prevalence=None):
    """Group-weighted target curvature with fixed plug-in prevalence."""
    p = np.asarray(p, dtype=float)
    if p.shape != (len(groups.features),) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Each target row needs a finite probability in [0, 1]")
    fisher = p*(1-p)
    if target == "legacy":
        return groups.weights*fisher[:, None]**2
    if target == "ordinary":
        return groups.weights*fisher[:, None]
    if target != "balanced":
        raise ValueError("Unknown posterior target")
    pi = groups.reduce(p) if prevalence is None else np.asarray(prevalence, dtype=float)
    if pi.shape != (len(groups.names),) or not np.isfinite(pi).all() or np.any((pi < 0) | (pi > 1)):
        raise ValueError("Each domain needs a finite prevalence in [0, 1]")
    positive, negative = p[:, None], (1-p)[:, None]
    denominator = positive*(1-pi)+negative*pi
    # Give degenerate domains zero curvature and retain the ratio for tiny
    # positive denominators without imposing a numerical floor.
    coefficient = np.divide(fisher[:, None], denominator, out=np.zeros_like(denominator), where=denominator > 0)/2
    return groups.weights*coefficient


def posterior_target_scores(precision, groups, p, actions, *, target, aggregation, prevalence=None):
    """Evaluate all singleton posterior objectives with one Cholesky factorization."""
    weights = posterior_target_weights(groups, p, target, prevalence=prevalence)
    factor = np.linalg.cholesky(precision)
    x = solve_triangular(factor, groups.features.T, lower=True).T
    u = solve_triangular(factor, actions.T, lower=True).T
    reduction = ((u@x.T)**2@weights)/(1+np.sum(u*u, axis=1))[:, None]
    if aggregation == "mean":
        return reduction.mean(axis=1)
    if aggregation != "minimax":
        raise ValueError("Unknown posterior target aggregation")
    start = np.sum(x*x, axis=1)@weights
    return start.max()-(start-reduction).max(axis=1)


def predictive_information(features, groups, model, precision, index, rates, rng, *, brier=False):
    """Singleton EPIG or proper Brier reduction under a Laplace posterior."""
    factor = np.linalg.cholesky(precision)
    draws = model.coefficients+solve_triangular(factor.T, rng.normal(size=(len(factor), 32))).T
    train = expit(features[index]@draws.T)
    vote = rates[:, 0, None]+(rates[:, 1]-rates[:, 0])[:, None]*train
    positions = np.concatenate([rng.choice(k, size=min(len(k), 16), replace=False)
                                for d in groups.names if len(k := np.flatnonzero(groups.domains == d))])
    target = expit(groups.features[positions]@draws.T)
    if brier:
        response = vote.mean(axis=1)[:, None]
        joint = vote@target.T/len(draws)
        center = target.mean(axis=1)
        covariance = joint-response*center[None]
        return (covariance**2/np.maximum(response*(1-response), 1e-15)).mean(axis=1)
    info = np.zeros((len(vote), len(target)))
    for response in (vote, 1-vote):
        for interested in (target, 1-target):
            joint = response@interested.T/len(draws)
            product = response.mean(axis=1)[:, None]*interested.mean(axis=1)
            info += xlogy(joint, joint/np.maximum(product, 1e-300))
    return info.mean(axis=1)
