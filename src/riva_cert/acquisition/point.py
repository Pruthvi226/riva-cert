"""Label-free ranking and clean-channel one-step expected error reduction."""
from collections.abc import Callable, Mapping, Sequence

import numpy as np
from scipy.special import softmax

from riva_cert.models.convex_reference import fit, refit_branches


def select(policy: str, features: np.ndarray, evidence: Mapping[int, np.ndarray],
           candidates: Sequence[int], weights: np.ndarray, penalty: float,
           risk: Callable[[np.ndarray], float] | None) -> tuple[int, float | None]:
    if not candidates or any(index in evidence for index in candidates):
        raise ValueError("Require a nonempty shortlist of unpurchased items")
    if policy == "random":
        return candidates[0], None
    if policy not in {"entropy", "eer", "robust_eer"}:
        raise ValueError(f"Unknown policy: {policy}")
    probabilities = softmax(features[list(candidates)] @ weights, axis=1)
    if policy == "entropy":
        scores = -np.sum(probabilities * np.log(np.maximum(probabilities, 1e-300)), axis=1)
    else:
        if risk is None:
            raise ValueError("EER policies require a development scorer")
        current = risk(weights)
        channel = np.eye(weights.shape[1])
        scores = [
            current - sum(branch.probability * risk(branch.weights)
                          for branch in refit_branches(features, evidence, item, prior, channel,
                                                       penalty).values())
            for item, prior in zip(candidates, probabilities, strict=True)
        ]
    winner = int(np.argmax(scores))
    return candidates[winner], float(scores[winner])


def fit_evidence(features: np.ndarray, evidence: Mapping[int, np.ndarray], penalty: float) -> np.ndarray:
    indices = sorted(evidence)
    return fit(features[indices], np.stack([evidence[index] for index in indices]), penalty)
