import numpy as np

from riva_cert.acquisition.crossfit import initial_folds, select_crossfit
from riva_cert.acquisition.point import fit_evidence


def test_crossfit_uses_each_initial_purchase_as_validation_once():
    initial = [4, 3, 1, 0]
    domains = [0, 1, 0, 0, 1, 1]
    folds = initial_folds(initial, domains)
    assert folds == (([3], [4]), ([0], [1]))
    assert initial_folds([4, 3, 1], domains) is None
    design = np.column_stack([np.linspace(-1, 1, len(domains)), np.ones(len(domains))])
    evidence = {item: np.eye(2)[item % 2] for item in initial}
    weights = fit_evidence(design, evidence, 0.1)
    choice, gain, rule = select_crossfit(design, evidence, [2, 5], weights, 0.1, folds)
    assert choice in {2, 5} and np.isfinite(gain) and rule == "crossfit_robust_eer"
    choice, gain, rule = select_crossfit(design, evidence, [2, 5], weights, 0.1, None)
    assert choice in {2, 5} and np.isfinite(gain) and rule == "entropy_fallback"
