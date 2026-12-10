"""Spectral certificates for pointwise redundancy of target domains."""

import numpy as np
from scipy.linalg import eigvalsh, qr


def positive_top_sum(values, rank):
    """Sum the largest at most rank positive eigenvalues in ascending input."""
    return float(np.maximum(values[-rank:], 0).sum()) if rank else 0.0


def pairwise_spectral_cap(anchor, domain, rank):
    """Support of a signed Gram difference on rank-limited contractions.

    Both factors already include the query-conditioned right transform.
    Rows may be dependent. The reduced QR retains their complete span.
    """
    stacked = np.concatenate((anchor, domain), axis=0)
    if not np.isfinite(stacked).all():
        return np.inf
    try:
        (r,) = qr(stacked.T, mode="r", check_finite=False)
        r = r[:min(stacked.shape)]
        a, e = r[:, :len(anchor)], r[:, len(anchor):]
        signed_gram = a @ a.T - e @ e.T
        if not np.isfinite(signed_gram).all():
            return np.inf
        return positive_top_sum(eigvalsh(signed_gram, check_finite=False), rank)
    except np.linalg.LinAlgError:
        return np.inf


def transform_targets(targets, query, budget_norm):
    """Apply A^(1/2) K_B^(1/2) through one parallel and one orthogonal scale."""
    norm = np.linalg.norm(query)
    a = 1 / (1 + norm**2)
    perp = budget_norm / np.hypot(1, budget_norm)
    if not norm:
        return tuple(perp * target for target in targets)
    parallel = (budget_norm * a) / np.hypot(1, budget_norm * np.sqrt(a))
    unit = query / norm
    return tuple(perp * target + (parallel - perp) * np.outer(target @ unit, unit)
                 for target in targets)


def refine_domains(targets, query, budget_norm, rank, residuals, active, margin, *, epsilon=0.0):
    """Prune domains against one guaranteed retained anchor.

    An exact-arithmetic epsilon bounds the pointwise difference between the
    full and retained maxima. The margin is an empirical roundoff safeguard.
    """
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Epsilon must be finite and nonnegative")
    if len(active) < 2 or not np.isfinite(budget_norm):
        return active
    anchor_index = int(active[np.argmax(residuals[active])])
    transformed = transform_targets(tuple(targets[d] for d in active), query, budget_norm)
    anchor = transformed[np.searchsorted(active, anchor_index)]
    keep = []
    for domain, factor in zip(active, transformed, strict=True):
        if domain == anchor_index:
            keep.append(domain)
            continue
        cap = pairwise_spectral_cap(anchor, factor, rank)
        if not np.isfinite(cap) or residuals[anchor_index] - residuals[domain] + epsilon <= cap + margin:
            keep.append(domain)
    return np.asarray(keep, dtype=int)
