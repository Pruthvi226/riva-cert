import sys
from pathlib import Path

import pandas as pd
import pytest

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


def test_riva_phase2_paired_contrasts_respect_metric_direction():
    import numpy as np
    from analyze_riva_phase2 import contrast_for, paired_summary

    payload = {"curves": [
        {"budget": 0.0, "outer": {"balanced_accuracy_worst": 0.5, "brier_robust": 0.3}},
        {"budget": 1.0, "outer": {"balanced_accuracy_worst": 0.7, "brier_robust": 0.1}},
    ]}
    from analyze_riva_phase2 import payload_aulc
    assert abs(payload_aulc(payload, "aulc_outer_balanced_accuracy_worst") - 0.6) < 1e-12
    assert abs(payload_aulc(payload, "aulc_outer_brier_robust") - 0.2) < 1e-12

    # Higher-is-better: target above baseline is a positive difference.
    values = {"riva_cbpi": {0: 0.8, 1: 0.9}, "entropy": {0: 0.7, 1: 0.8}}
    assert contrast_for(values, "aulc_outer_balanced_accuracy_worst", "riva_cbpi", "entropy") == [
        pytest.approx(0.1), pytest.approx(0.1)]
    # Lower-is-better: target Brier below baseline is also a positive (favourable) difference.
    values_brier = {"riva_cbpi": {0: 0.1, 1: 0.2}, "entropy": {0: 0.2, 1: 0.2}}
    assert contrast_for(values_brier, "aulc_outer_brier_robust", "riva_cbpi", "entropy") == [
        pytest.approx(0.1), pytest.approx(0.0)]

    summary = paired_summary([0.1, 0.3, 0.2])
    assert summary["wins"] == 3 and summary["n"] == 3
    assert summary["ci_low"] < summary["mean"] < summary["ci_high"]
    assert paired_summary([])["wins"] == 0


def test_riva_phase2_analysis_uses_only_complete_methods():
    from analyze_riva_phase2 import analyze

    def curve(bacc, brier=0.2):
        return {"curves": [
            {"budget": 0.0, "outer": {"balanced_accuracy_worst": bacc - 0.1, "brier_robust": brier}},
            {"budget": 1.0, "outer": {"balanced_accuracy_worst": bacc, "brier_robust": brier}},
        ]}

    def method(values):
        return {seed: curve(value) for seed, value in enumerate(values)}

    data = {"pcam__dinov2": {
        "riva_cbpi": method([0.8, 0.9]),
        "riva_lap": method([0.7, 0.8]),
        "riva": method([0.6, 0.7]),
        "entropy": method([0.75, 0.85]),
        "badge": {0: curve(0.99)},  # incomplete: one seed only
    }, "mhist__dinov2": {
        "riva_cbpi": method([0.8, 0.9]),
        "riva_lap": method([0.7, 0.8]),
        "riva": method([0.6, 0.7]),
        "entropy": method([0.75, 0.85]),
        "badge": method([0.7, 0.8]),  # complete here but incomplete in the other setting
    }}
    result = analyze(data)
    entry = result["settings"]["pcam__dinov2"]
    bacc = entry["metric"]["aulc_outer_balanced_accuracy_worst"]
    assert "badge" not in entry["methods"]
    assert "badge" not in result["settings"]["mhist__dinov2"]["methods"]
    assert bacc["best_baseline"] == "entropy"
    assert bacc["rank"] == 1 and bacc["n_methods"] == 4
    assert abs(bacc["delta_vs_best_baseline"] - 0.05) < 1e-9
    assert result["pooled_contrasts"]["riva_lap"]["aulc_outer_balanced_accuracy_worst"]["mean"] == pytest.approx(0.1)


def test_riva_phase3_cheap_variant_gates_reference_channel_and_analysis_tables(tmp_path):
    import numpy as np
    from run_riva_pathology import _choose_riva_br

    x, state, w, dev, cfg = _synthetic_eer_problem()
    perm = np.arange(len(x))
    eligible = np.ones(len(x), dtype=bool)
    item, channel, cost = _choose_riva_br(
        "riva_br_cheap", cfg, x, state, w, dev, perm, eligible, remaining=12.0, lam=1.0)
    assert channel == 0 and cost == 1.0 and 0 <= item < len(x)
    item2, channel2, cost2 = _choose_riva_br(
        "riva_br_screen", cfg, x, state, w, dev, perm, eligible, remaining=12.0, lam=1.0)
    assert channel2 in (0, 1) and cost2 in (1.0, 3.0)

    from analyze_riva_phase3 import TARGET, analyze, build_tables

    assert TARGET == "riva_br_cheap"

    def curve(bacc, brier=0.2):
        return {"curves": [
            {"budget": 0.0, "outer": {"balanced_accuracy_worst": bacc - 0.1, "brier_robust": brier}},
            {"budget": 1.0, "outer": {"balanced_accuracy_worst": bacc, "brier_robust": brier}},
        ]}

    def method(values):
        return {seed: curve(value) for seed, value in enumerate(values)}

    data = {"pcam__dinov2": {
        "riva_br_cheap": method([0.80, 0.90]),
        "riva_br_screen": method([0.78, 0.88]),
        "riva": method([0.60, 0.70]),
        "entropy": method([0.75, 0.85]),
    }, "mhist__dinov2": {
        "riva_br_cheap": method([0.70, 0.80]),
        "riva_br_screen": method([0.66, 0.76]),
        "riva": method([0.60, 0.65]),
        "entropy": method([0.72, 0.82]),
    }}
    result = analyze(data)
    entry = result["settings"]["pcam__dinov2"]["metric"]["aulc_outer_balanced_accuracy_worst"]
    assert entry["best_baseline"] == "entropy"
    assert entry["rank"] == 1
    assert entry["delta_vs_best_baseline"] == pytest.approx(0.05)
    pooled = result["pooled_contrasts"]["entropy"]["aulc_outer_balanced_accuracy_worst"]
    assert pooled["n"] == 4 and pooled["wins"] == 2
    assert pooled["mean"] == pytest.approx((0.05 * 2 - 0.02 * 2) / 4)
    summary_rows, contrast_rows = build_tables(result, tmp_path)
    assert len(summary_rows) == 2 and len(contrast_rows) > 0
    assert (tmp_path / "riva_br_aulc.csv").exists()
    assert (tmp_path / "riva_br_contrasts.md").exists()
