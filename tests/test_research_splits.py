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


def _synthetic_eer_problem(seed=7):
    import numpy as np
    from run_riva_pathology import _State, _channel_info, _safe_fit_noisy, PENALTY

    rng = np.random.default_rng(seed)
    n, d = 60, 3
    x = rng.normal(size=(n, d))
    w_true = np.array([1.2, -0.8, 0.5])
    p = 1.0 / (1.0 + np.exp(-(x @ w_true)))
    y = (rng.random(n) < p).astype(int)
    cfg = {"datasets": {"syn": {"channel": {
        "kind": "synthetic",
        "cheap": {"tpr": 0.8, "tnr": 0.85, "max_votes": 2, "cost": 1.0},
        "reference": {"tpr": 0.97, "tnr": 0.97, "cost": 3.0},
    }}}}
    man = {"role": np.ones(n, dtype=int), "label": y}
    ch = _channel_info(cfg, "syn", man)
    state = _State(ch, None, n)
    obs_y = rng.random(18) < 0.8
    obs = np.where(obs_y, y[:18], 1 - y[:18])
    for i in range(18):
        state.lik[i] = ch["cheap"][:, obs[i]] / ch["cheap"][:, obs[i]].max()
        state.has[i] = True
        state.n_cheap[i] = 1
    w = _safe_fit_noisy(x[state.has], state.lik[state.has], PENALTY)
    dev = [
        {"domain": 0, "x": x[40:50], "y": y[40:50], "onehot": np.eye(2)[y[40:50]],
         "groups": np.arange(10)},
        {"domain": 1, "x": x[50:60], "y": y[50:60], "onehot": np.eye(2)[y[50:60]],
         "groups": np.arange(10)},
    ]
    return x, state, w, dev, cfg


def test_laplace_branch_approx_matches_exact_refits_and_zero_info_gain():
    import numpy as np
    from run_riva_pathology import (
        _exact_branches, _laplace_precision, _delta_eigen, _laplace_branch_approx,
        _risk_vector, PENALTY, HESSIAN_DAMPING,
    )

    x, state, w, dev, _ = _synthetic_eer_problem()
    delta, h = _laplace_precision(x[state.has], state.lik[state.has], w, PENALTY)
    eig = _delta_eigen(h, HESSIAN_DAMPING)
    ev_map = {int(j): state.lik[j].copy() for j in np.flatnonzero(state.has)}
    item = 25
    approx = _laplace_branch_approx(x, state, w, item, 0, delta, h, eig)
    exact = _exact_branches(x, ev_map, item, w, state.ch["cheap"], PENALTY)
    assert len(approx) == len(exact) > 0
    for (p_a, w_a, gain), (p_e, w_e) in zip(approx, exact):
        assert abs(p_a - p_e) < 1e-6
        assert gain > 0.0
        ra = _risk_vector(w_a, dev)
        re = _risk_vector(w_e, dev)
        assert np.max(np.abs(ra - re)) < 5e-3

    zero_state = type(state)({**state.ch, "reference": np.eye(2)}, None, len(x))
    zero_state.has[5] = True
    zero_state.lik[5] = np.array([1.0, 0.0])
    zero_state.ref_done[5] = True
    d0, h0 = _laplace_precision(x[zero_state.has], zero_state.lik[zero_state.has], w, PENALTY)
    eig0 = _delta_eigen(h0, HESSIAN_DAMPING)
    branches = _laplace_branch_approx(x, zero_state, w, 5, 1, d0, h0, eig0)
    assert len(branches) == 1
    assert branches[0][2] == 0.0


def test_selection_rank_does_not_invert_negative_gains():
    from run_riva_pathology import _selection_rank

    assert _selection_rank(0.02, 1.0, True) > _selection_rank(0.01, 1.0, True)
    # Positive gains are divided by cost, so the cheaper action can rank higher.
    assert _selection_rank(0.02, 3.0, True) < _selection_rank(0.01, 1.0, True)
    assert _selection_rank(0.001, 3.0, True) > _selection_rank(0.0, 1.0, True)
    # Unsafe rule divides negative values by cost, ranking an expensive harmful action first.
    assert _selection_rank(-0.01, 3.0, False) > _selection_rank(-0.02, 1.0, False)
    # Safe rule keeps raw negative values and prefers the cheaper action on ties.
    assert _selection_rank(-0.01, 1.0, True) > _selection_rank(-0.02, 3.0, True)
    assert _selection_rank(-0.01, 3.0, True) < _selection_rank(-0.01, 1.0, True)


def test_empirical_bernstein_bound_shrinks_and_certificate_is_conservative():
    import numpy as np
    from run_riva_pathology import (
        _bernstein_eps, _cluster_loss_vector, _eb_certificate_lcb, _point_value,
        _exact_branches, _risk_vector, _laplace_precision, _delta_eigen,
        _laplace_branch_approx, PENALTY, HESSIAN_DAMPING,
    )

    small = np.array([0.1, 0.3, 0.2, 0.25, 0.15])
    large = np.repeat(small, 20) + np.tile(np.linspace(-0.01, 0.01, 20), 5)
    assert _bernstein_eps(large, 5.0) < _bernstein_eps(small, 5.0)
    assert _bernstein_eps(small, 5.0) > 0.0
    assert np.isinf(_bernstein_eps(small[:1], 5.0))

    x, state, w, dev, _ = _synthetic_eer_problem()
    delta, h = _laplace_precision(x[state.has], state.lik[state.has], w, PENALTY)
    eig = _delta_eigen(h, HESSIAN_DAMPING)
    branches = _laplace_branch_approx(x, state, w, 25, 0, delta, h, eig)
    risks = [(p, _risk_vector(wb, dev)) for p, wb, _ in branches]
    r0 = _risk_vector(w, dev)
    point = _point_value("riva", 1.0, r0, risks)
    lcb = _eb_certificate_lcb(1.0, dev, w, [wb for _, wb, _ in branches], 5.0)
    assert lcb <= point + 1e-12
    for g in dev:
        assert np.all((_cluster_loss_vector(g, w) >= 0.0) & (_cluster_loss_vector(g, w) <= 1.0))
