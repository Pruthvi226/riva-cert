import numpy as np
import pytest

from riva_cert.uncertainty.audit import action_lower_bound, branch_bounds


def test_ambiguity_matches_binary_endpoint():
    assert action_lower_bound([0.1, -0.3], [0.8, 0.2]) == pytest.approx(0.02)
    assert action_lower_bound([0.1, -0.3], [0.8, 0.2], 0.4) == pytest.approx(-0.06)
    assert action_lower_bound([0.1, -0.3], [0.8, 0.2], 2) == pytest.approx(-0.3)


def test_common_cluster_noise_can_cancel():
    shared = np.linspace(0.2, 0.8, 512)
    one = np.column_stack([shared, shared - 0.1])
    audit = branch_bounds([one, one], weight=1, delta=0.05)
    assert audit["point"][0] == pytest.approx(0.1)
    assert audit["paired"][0] > 0.05
    assert audit["rectangular"][0] < 0


def test_paired_bound_can_lose_gain_under_domain_switch():
    audit = branch_bounds([np.tile([0.6, 0.2], (1000, 1)),
                           np.tile([0.1, 0.4], (1000, 1))], weight=1, delta=0.05)
    assert audit["point"][0] == pytest.approx(0.2)
    assert audit["paired"][0] < 0
    assert audit["rectangular"][0] > 0


def test_reject_missing_cluster_replication():
    with pytest.raises(ValueError):
        branch_bounds([[[0.5, 0.4]]], weight=1, delta=0.05)


def test_joint_bound_uses_baseline_domain_gap():
    domains = [np.tile([0.6, 0.2], (2048, 1)), np.tile([0.1, 0.4], (2048, 1))]
    bounds = branch_bounds(domains, weight=1, delta=0.05, joint=True)
    assert bounds["combined"][0] >= bounds["rectangular"][0]
    assert bounds["combined"][0] > bounds["paired"][0]
    assert bounds["combined"][0] <= bounds["point"][0]
