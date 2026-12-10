from fractions import Fraction
from itertools import combinations

import numpy as np

from riva_cert.acquisition.inventory_batches import BatchDesign, _contrast_upper, gram_radius, knapsack_upper


def test_price_and_direction_bounds_are_strict_on_orthogonal_inventory():
    actions = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]]
    gram = actions
    assert gram_radius(gram, [1, 1], 2, 2) == 1
    assert knapsack_upper([1, 3, 5], [1, 2, 3], 2, 3) == 5
    contrast = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(-1, 4)]]
    assert _contrast_upper(actions, contrast, [1, 1], 2, 2, Fraction(1)) < _contrast_upper(
        actions, contrast, [1, 1], 2, 2, Fraction(2))


def test_vectorized_batch_and_branch_preserve_all_ties_under_budget():
    precision = np.diag([1., 2., 1.])
    targets = np.stack([np.eye(3), np.diag([1., 1., .5])])
    actions = np.stack([np.eye(3)[i] for i in (0, 1, 2, 0, 2)])
    costs = np.array([1, 3, 1, 1, 1])
    design = BatchDesign(precision, targets, actions, costs)
    options = [ids for ids in combinations(range(5), 2) if costs[list(ids)].sum() <= 3]
    direct = [max(np.sum(h*np.linalg.inv(precision+actions[list(ids)].T@actions[list(ids)])) for h in targets)
              for ids in options]
    assert np.allclose(design.scores(options), direct)
    dense = design.exhaustive(2, 3)
    branch = design.branch(2, 3)
    assert branch['risk'] == dense['risk'] and branch['ties'] == dense['ties']
    assert len(branch['ties']) > 1


def test_inventory_rational_certificate_is_stricter_than_a_scalar_rank_cap():
    targets = np.array([np.diag([2., 1.]), np.diag([2.01, .97])])
    design = BatchDesign(np.eye(2), targets, np.array([[2., 0.], [.125, 0.]]), np.array([1, 1]))
    # Affordable candidates vary along a coordinate that cannot cause the
    # worst decrement allowed by the isotropic cap.
    assert design.inventory_domains(1, 1, design.joint_domains(1, 1)).tolist() == [0]
