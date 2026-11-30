"""One-step refits for the clean-label, regularized sum objective."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import softmax

from riva_cert.models.convex_reference import Branch


def approximate_branches(weights: np.ndarray, training: np.ndarray, candidate: np.ndarray,
                         penalty: float, method: str, *, damping: float = 0.) -> dict[int, Branch]:
    """Use baseline curvature and exact gradients for an appended clean label."""
    if penalty <= 0 or damping < 0:
        raise ValueError("Require positive regularization and nonnegative damping")
    probabilities = softmax(candidate @ weights)
    gradients = candidate[:, None, None] * (probabilities - np.eye(len(probabilities))).T[None, :, :]
    if method == "gradient":
        # Upper bound on curvature of multinomial cross-entropy for the augmented design.
        step = 1 / (penalty + 0.5 * (np.linalg.norm(training, ord=2)**2 + candidate @ candidate))
        updates = -step * gradients
    elif method == "newton":
        design = np.vstack([training, candidate])
        model_probabilities = softmax(design @ weights, axis=1)
        covariance = (-model_probabilities[:, :, None] * model_probabilities[:, None, :])
        diagonal = np.arange(weights.shape[1])
        covariance[:, diagonal, diagonal] += model_probabilities
        hessian = np.einsum("ni,nkl,nj->ikjl", design, covariance, design, optimize=True)
        hessian = hessian.reshape(weights.size, weights.size)
        hessian.flat[::weights.size + 1] += penalty + damping
        factor = cho_factor(hessian, check_finite=False)
        updates = -cho_solve(factor, gradients.reshape(weights.size, -1),
                             check_finite=False).reshape(gradients.shape)
    else:
        raise ValueError(f"Unknown approximation: {method}")
    return {i: Branch(float(p), weights + updates[..., i]) for i, p in enumerate(probabilities) if p > 0}
