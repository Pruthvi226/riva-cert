"""Check the published review equations on fixed, label-free matrices."""

import numpy as np


def trace_reduction(precision, goal, *actions):
    updated = precision + sum((np.outer(action, action) for action in actions), start=0)
    return np.trace(np.linalg.solve(precision, goal) - np.linalg.solve(updated, goal))


def test_pair_interaction_matches_direct_covariance_losses():
    basis = np.array([[1.0, 0.3, -0.2], [0.5, 0.8, 0.1], [0.1, -0.4, 0.7]])
    precision = basis.T @ basis + np.eye(3)
    goal = np.diag([1.0, 0.5, 0.0])
    training = np.array([0.5, -0.3, 1.2])
    calibration = np.array([0.0, 0.0, 1.5])
    solved_training = np.linalg.solve(precision, training)
    solved_calibration = np.linalg.solve(precision, calibration)
    alpha = 1 + training @ solved_training
    beta = 1 + calibration @ solved_calibration
    gamma = training @ solved_calibration
    left = solved_training @ goal @ solved_training
    right = solved_calibration @ goal @ solved_calibration
    cross = solved_training @ goal @ solved_calibration
    interaction = (gamma**2 * (left / alpha + right / beta) - 2 * gamma * cross) / (
        alpha * beta - gamma**2
    )
    actual = (
        trace_reduction(precision, goal, training, calibration)
        - trace_reduction(precision, goal, training)
        - trace_reduction(precision, goal, calibration)
    )
    np.testing.assert_allclose(actual, interaction, atol=1e-14)


def test_nuisance_only_pair_increases_variance_reduction():
    precision, goal = np.eye(2), np.diag([1.0, 0.0])
    training, calibration = np.array([1.0, 1.0]), np.array([0.0, 1.0])
    a = trace_reduction(precision, goal, training)
    b = trace_reduction(precision, goal, calibration)
    joint = trace_reduction(precision, goal, training, calibration)
    np.testing.assert_allclose([1 - a, 1 - b, 1 - joint, joint - a - b], [2 / 3, 1, 3 / 5, 1 / 15])


def test_repeat_direction_has_negative_interaction():
    precision, goal = np.eye(2), np.diag([1.0, 0.0])
    action = np.array([1.0, 0.0])
    solo = trace_reduction(precision, goal, action)
    joint = trace_reduction(precision, goal, action, action)
    np.testing.assert_allclose(joint - 2 * solo, -1 / 3)


def test_local_complementarity_can_leave_worst_domain_unchanged():
    precision = np.eye(3)
    domains = [np.diag([1.0, 0.0, 0.0]), np.diag([0.0, 1.0, 0.0])]
    training, calibration = np.array([1.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0])
    solo = [1 - trace_reduction(precision, goal, training) for goal in domains]
    joint = [1 - trace_reduction(precision, goal, training, calibration) for goal in domains]
    assert joint[0] < solo[0]
    assert max(joint) == max(solo) == 1
