from types import SimpleNamespace

import numpy as np


def test_two_step_compares_one_reference_to_two_single_units(monkeypatch):
    import sys
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    import benchmark_final_development as replay

    group = SimpleNamespace(features=np.ones((1, 1)))
    study = SimpleNamespace(scoring=group, mode='noisy')
    root = SimpleNamespace(coefficients=np.zeros(1))
    evidence = np.full((2, 3), -1)
    config = dict(lookahead_cost_window=2, lookahead_root_beam_per_action=1, shortlist_per_action=3, repeat_cost=1)
    monkeypatch.setattr(replay, 'fixed_score', lambda *args: lambda p: .4)

    def endpoint(study, state, model, ids, kinds, risk):
        weight = np.repeat([[.5, .5]], len(ids), axis=0)
        if (state < 0).all():
            return [[root, root], [root, root]], weight, np.array([[.30, .34], [.28, .28]])
        assert (state == 0).sum() + (state == 1).sum() == 1
        loss = [.15, .17] if state[0, 0] == 0 else [.31, .35]
        return [(root, root)], weight, np.array([loss])

    monkeypatch.setattr(replay, 'endpoint_cost', endpoint)
    monkeypatch.setattr(replay, 'shortlist', lambda *a, **k: (np.array([0]), np.array([1]), np.array([1])))
    args = (study, config, 12, 0, evidence, root, np.array([0, 1]), np.array([0, 2]),
            np.array([1, 2]), 2, ([], []))
    np.testing.assert_allclose(replay.brier_scores(*args, depth=1), [.08, .06])
    np.testing.assert_allclose(replay.brier_scores(*args, depth=2), [.155, .12])
    assert (evidence == -1).all()


def test_shortlist_respects_nonunit_repeat_price(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts'))
    from benchmark_information_risk import shortlist

    study = SimpleNamespace(available=np.arange(2), reference_cost=3)
    evidence = np.array([[1, -1, -1], [-1, -1, -1]])
    first_only = shortlist(study, evidence, np.random.default_rng(1), 3, 1, (1, 2), repeat_cost=2)
    np.testing.assert_array_equal(first_only[1], [0])
    first_and_repeat = shortlist(study, evidence, np.random.default_rng(1), 3, 2, (1, 2), repeat_cost=2)
    np.testing.assert_array_equal(first_and_repeat[1], [0, 1])
    np.testing.assert_array_equal(first_and_repeat[2], [1, 2])
