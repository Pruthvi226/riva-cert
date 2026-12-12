"""Local responses of the existing regularized binary annotation likelihood."""

import numpy as np
from scipy.special import expit

from .annotation_alignment import likelihood


def logit_terms(logits, emission):
    """Return derivatives of negative log marginal evidence with respect to logits."""
    p = expit(logits)
    q = expit(logits + np.log(emission[..., 1], where=emission[..., 1] > 0,
                             out=np.full_like(emission[..., 1], -np.inf))
              - np.log(emission[..., 0], where=emission[..., 0] > 0,
                       out=np.full_like(emission[..., 0], -np.inf)))
    return p-q, p*(1-p)-q*(1-q)


def fresh_vote_updates(features, evidence, model, menu, *, minimum_curvature_fraction=1e-6,
                       target_features=None):
    """Return influence and rank-one Newton coefficient deltas, in response order."""
    if (evidence[menu] >= 0).any():
        raise ValueError("The rank-one shortcut requires fresh vote candidates")
    used = np.any(evidence >= 0, axis=1)
    paid = features[used]
    ridge = 1. if model.mode == "clean" else .5
    emission = likelihood(evidence[used], model.first, model.repeat, model.mode)
    gradient, curvature = logit_terms(paid@model.coefficients, emission)
    # Restrict the data curvature to the span of paid feature vectors.
    basis, projected = np.linalg.qr(paid.T, mode="reduced")
    block = ridge*np.eye(len(projected)) + (projected*curvature)@projected.T
    eigenvalues, vectors = np.linalg.eigh(block)
    floor = ridge*minimum_curvature_fraction
    components = basis@vectors
    x = features[menu]
    coordinates = x@components
    directions = x/ridge+(coordinates*(1/np.maximum(eigenvalues, floor)-1/ridge))@components.T
    leverage = np.einsum("ij,ij->i", x, directions)
    rates = np.array([0., 1.]) if model.mode == "clean" else model.first
    branches = np.stack([1-rates, rates])
    g, h = logit_terms((x@model.coefficients)[:, None], branches)
    denom = 1+h*leverage[:, None]
    valid = denom > minimum_curvature_fraction
    influence = -g[..., None]*directions[:, None, :]
    newton = influence/np.where(valid, denom, 1)[..., None]
    residual = paid.T@gradient + ridge*model.coefficients
    details = dict(minimum_paid_eigenvalue=float(min(eigenvalues.min(initial=ridge), ridge)),
                   damped_eigenvalues=int((eigenvalues < floor).sum()),
                   newton_fallbacks=int((~valid).sum()), stationarity=float(np.linalg.norm(residual)))
    if target_features is not None:
        coordinates = target_features@components
        orthogonal = np.maximum(np.einsum("ij,ij->i", target_features, target_features)
                                -np.einsum("ij,ij->i", coordinates, coordinates), 0)
        variance = orthogonal/ridge+(coordinates**2)@(1/np.maximum(eigenvalues, floor))
        details["target_logit_sd"] = np.sqrt(variance)
    return influence, newton, details
