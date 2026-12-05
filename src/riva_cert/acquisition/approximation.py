"""One-step refits for the clean-label, regularized sum objective."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import LinearOperator, cg
from scipy.special import softmax

from riva_cert.models.convex_reference import Branch


def _matrix_free_newton(design, model_probabilities, gradients, ridge):
    shape = gradients.shape[:2]
    size = shape[0] * shape[1]
    diagonal = (np.square(design).T @ (model_probabilities * (1 - model_probabilities)) + ridge).ravel()

    def matvec(flat):
        direction = flat.reshape(shape)
        logits = design @ direction
        centered = logits - np.sum(model_probabilities * logits, axis=1, keepdims=True)
        return (design.T @ (model_probabilities * centered) + ridge * direction).ravel()

    hessian = LinearOperator((size, size), matvec=matvec, dtype=design.dtype)
    preconditioner = LinearOperator((size, size), matvec=lambda flat: flat / diagonal, dtype=design.dtype)
    columns = []
    for gradient in gradients.reshape(size, -1).T:
        solution, status = cg(hessian, -gradient, M=preconditioner, rtol=1e-10)
        if status != 0:
            raise RuntimeError(f"Matrix-free Newton solve did not converge (CG status {status})")
        columns.append(solution)
    return np.column_stack(columns).reshape(gradients.shape)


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
    elif method in {"newton", "newton_cg"}:
        design = np.vstack([training, candidate])
        model_probabilities = softmax(design @ weights, axis=1)
        if method == "newton_cg":
            updates = _matrix_free_newton(design, model_probabilities, gradients, penalty + damping)
        else:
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
