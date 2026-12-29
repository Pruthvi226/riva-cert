import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_data_manifests import officehome_folds


def test_duplicates_are_grouped_or_removed_without_labels():
    pool = pd.DataFrame({
        "sample_id": list("abcdef"), "checksum": ["x", "x", "y", "y", "z", "w"],
        "domain_id": ["a", "b", "a", "a", "b", "b"],
    })
    folds, summary = officehome_folds(pool, 42)
    assert summary["removed_samples"] == 2
    assert "x" not in set(folds.checksum)
    assert folds.groupby(["held_out_domain", "checksum"]).split.nunique().eq(1).all()
    assert (folds.split.eq("test") == folds.domain_id.eq(folds.held_out_domain)).all()


def test_model_free_baselines_select_actions_without_fitted_weights():
    import numpy as np
    from run_riva_pathology import _State, _choose_baseline

    channel = {"max_cheap": 2, "cost_cheap": 1.0, "cost_reference": 3.0}
    x_pool = np.linspace(-1.0, 1.0, num=18, dtype=float).reshape(6, 3)
    pool_domain = np.array([0, 0, 0, 1, 1, 1])
    perm_pool = np.arange(6)
    state0 = _State(channel, oracle=None, n_pool=6)
    for method in ("random", "domain_random", "coreset"):
        state = _State(channel, oracle=None, n_pool=6)
        aux = {"coreset_min2": np.zeros(6), "badge_min2": None}
        item, chn, cost = _choose_baseline(
            method, {}, state, x_pool, x_pool, None, 0, 0, pool_domain,
            [0, 1], perm_pool, aux, 10.0)
        assert 0 <= int(item) < 6
        assert int(chn) in (0, 1)
        assert cost in (1.0, 3.0)


def test_vote_channel_smoothing_keeps_transitions_positive():
    import numpy as np
    from run_riva_pathology import _channel_info, _State

    cfg = {"datasets": {"mhist": {"channel": {
        "kind": "mhist_votes",
        "cheap": {"max_votes": 2, "cost": 1.0},
        "reference": {"cost": 3.0},
    }}}}
    man = {
        "role": np.array([1] * 10),
        "label": np.array([1] * 5 + [0] * 5),
        "vote_count": np.array([7.0] * 5 + [0.0] * 5),
    }
    info = _channel_info(cfg, "mhist", man)
    assert 0.0 < info["cheap_tpr"] < 1.0
    assert 0.0 < info["cheap_tnr"] < 1.0
    assert np.all(info["cheap"] > 0.0)

    class _Oracle:
        def observe_cheap(self, item, rep):
            return 0 if rep == 0 else 1

    state = _State(info, _Oracle(), n_pool=1)
    assert state.query(0, 0)[0] == 0
    assert state.query(0, 0)[0] == 1
    assert np.all(state.lik > 0.0)
