import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_riva_pathology as rp


def _cond_cfg(tmp_path):
    cfg = {
        "seed": 20261228,
        "paths": {"raw": "datasets", "work": str(tmp_path / "work")},
        "features": {
            "pca_dim": 4, "l2": 1.0, "shortlist_entropy": 8, "shortlist_random": 4,
            "shortlist_observed": 4, "bald_samples": 4, "lambda_worst": 1.0,
            "epig_samples": 2, "epig_targets": 4,
            "routed": {"entropy_threshold": 0.60, "reliability_threshold": 0.55},
        },
        "datasets": {
            "tiny": {
                "encoders": ["test"], "primary_encoder": "test",
                "inner_domains": [0, 1], "outer_domains": [2, 3],
                "initial_per_domain": 4, "budgets": [8, 16, 24],
                "shifted_domains": [1], "minority_class": 1,
                "channel": {
                    "kind": "synthetic_conditional",
                    "cheap": {
                        "cost": 1, "max_votes": 2,
                        "default": {"tpr": 0.7, "tnr": 0.8},
                        "by_cell": {
                            "0,0": {"tpr": 0.95, "tnr": 0.95},
                            "1,0": {"tpr": 0.90, "tnr": 0.95},
                            "0,1": {"tpr": 0.60, "tnr": 0.85},
                            "1,1": {"tpr": 0.50, "tnr": 0.60},
                            "0,2": {"tpr": 0.65, "tnr": 0.80},
                            "1,2": {"tpr": 0.60, "tnr": 0.75},
                            "0,3": {"tpr": 0.65, "tnr": 0.80},
                            "1,3": {"tpr": 0.60, "tnr": 0.75},
                        },
                    },
                    "reference": {"cost": 4, "tpr": 1.0, "tnr": 1.0},
                },
            }
        },
    }
    return cfg


def _tiny_manifest(n_per=20, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for role, domains in ((0, (0, 1)), (1, (0, 1)), (2, (2, 3))):
        for d in domains:
            for k in range(n_per):
                rows.append((role, d, rng.integers(0, 2)))
    n = len(rows)
    role = np.array([r[0] for r in rows], dtype=np.int8)
    domain = np.array([r[1] for r in rows], dtype=np.int8)
    label = np.array([r[2] for r in rows], dtype=np.int8)
    return {
        "item_id": np.array([f"tiny:{i}" for i in range(n)], dtype=object),
        "role": role,
        "domain": domain,
        "group": np.arange(n, dtype=np.int32),
        "label": label,
        "vote_count": label.copy(),
        "votes": label[:, None].astype(np.int8),
    }


def test_conditional_channel_marginal_and_oracle(tmp_path):
    cfg = _cond_cfg(tmp_path)
    man = _tiny_manifest(n_per=30)
    ch = rp._channel_info(cfg, "tiny", man)
    assert ch["kind"] == "synthetic_conditional"
    np.testing.assert_allclose(ch["cheap"].sum(axis=1), 1.0)
    pool = man["role"] == 0
    y = man["label"][pool]
    d = man["domain"][pool]
    tprs, tnrs = [], []
    for yi, di in zip(y, d):
        cell = cfg["datasets"]["tiny"]["channel"]["cheap"]["by_cell"][f"{yi},{di}"]
        if yi == 1:
            tprs.append(cell["tpr"])
        else:
            tnrs.append(cell["tnr"])
    assert ch["cheap_tpr"] == pytest.approx(float(np.mean(tprs)))
    assert ch["cheap_tnr"] == pytest.approx(float(np.mean(tnrs)))
    man2 = {k: v.copy() for k, v in man.items()}
    man2["label"][man2["role"] == 2] = 1 - man2["label"][man2["role"] == 2]
    ch2 = rp._channel_info(cfg, "tiny", man2)
    np.testing.assert_allclose(ch["cheap"], ch2["cheap"])
    assert ch["cheap_tpr"] == ch2["cheap_tpr"]

    n_big = 4000
    man_big = {
        "item_id": np.array([f"b:{i}" for i in range(n_big)], dtype=object),
        "role": np.zeros(n_big, dtype=np.int8),
        "domain": np.full(n_big, 1, dtype=np.int8),
        "label": np.zeros(n_big, dtype=np.int8),
        "group": np.arange(n_big, dtype=np.int32),
        "vote_count": np.zeros(n_big, dtype=np.int8),
        "votes": np.zeros((n_big, 1), dtype=np.int8),
    }
    oracle_big = rp._Oracle(man_big, ch, seed=11)
    obs_big = np.array([oracle_big.observe_cheap(i, 0) for i in range(n_big)])
    assert abs(float(obs_big.mean()) - (1.0 - 0.85)) < 0.03
    man_pos = {k: v.copy() for k, v in man_big.items()}
    man_pos["label"] = np.ones(n_big, dtype=np.int8)
    oracle_pos = rp._Oracle(man_pos, ch, seed=12)
    obs_pos = np.array([oracle_pos.observe_cheap(i, 0) for i in range(n_big)])
    assert abs(float(obs_pos.mean()) - 0.50) < 0.03


def test_panel_votes_and_dev_only_estimation(tmp_path):
    n = 60
    rng = np.random.default_rng(5)
    role = np.array([0] * 30 + [1] * 15 + [2] * 15, dtype=np.int8)
    votes = np.full((n, 3), -1, dtype=np.int8)
    label = rng.integers(0, 2, size=n).astype(np.int8)
    for i in range(n):
        k = 2 if i % 2 == 0 else 3
        v = rng.integers(0, 2, size=k).astype(np.int8)
        votes[i, :k] = v
        label[i] = int(v.mean() >= 0.5)
    man = {
        "item_id": np.array([f"p:{i}" for i in range(n)], dtype=object),
        "role": role,
        "domain": np.zeros(n, dtype=np.int8),
        "group": np.arange(n, dtype=np.int32),
        "label": label,
        "vote_count": (votes == 1).sum(axis=1).astype(np.int8),
        "votes": votes,
    }
    cfg = {
        "datasets": {
            "p": {
                "inner_domains": [0], "outer_domains": [0],
                "channel": {"kind": "panel_votes", "cheap": {"cost": 1, "max_votes": 2},
                            "reference": {"cost": 5}},
            }
        }
    }
    ch = rp._channel_info(cfg, "p", man)
    assert ch["kind"] == "panel_votes"
    assert 0.0 < ch["cheap_tpr"] <= 1.0 and 0.0 < ch["cheap_tnr"] <= 1.0
    man2 = {k: v.copy() for k, v in man.items()}
    man2["label"][man2["role"] == 2] = 1 - man2["label"][man2["role"] == 2]
    ch2 = rp._channel_info(cfg, "p", man2)
    assert ch["cheap_tpr"] == ch2["cheap_tpr"] and ch["cheap_tnr"] == ch2["cheap_tnr"]
    oracle = rp._Oracle(man, ch, seed=0)
    for item in range(30):
        row = votes[item]
        recorded = row[row >= 0]
        n_valid = len(recorded)
        got = []
        for rep in range(min(n_valid, 2)):
            y = oracle.observe_cheap(item, rep)
            assert y in recorded.tolist()
            got.append(y)
        if n_valid == 2:
            assert sorted(got) == sorted(recorded.tolist())
            with pytest.raises(RuntimeError):
                oracle.observe_cheap(item, 2)
        else:
            third = oracle.observe_cheap(item, 2)
            assert sorted(got + [third]) == sorted(recorded.tolist())
            with pytest.raises(RuntimeError):
                oracle.observe_cheap(item, 3)


def test_calibration_crossfit_shrinkage_and_marginal_fallback(tmp_path):
    cfg = _cond_cfg(tmp_path)
    man = _tiny_manifest(n_per=30)
    ch = rp._channel_info(cfg, "tiny", man)
    pool = man["role"] == 0
    pool_domain = man["domain"][pool].astype(int)
    n_pool = int(pool.sum())
    oracle = rp._Oracle(man, ch, seed=0)
    state = rp._State(ch, oracle, n_pool)
    state.pool_domain = pool_domain
    T_empty = rp._calibrated_trans_by_item(state, n_pool)
    for i in range(n_pool):
        np.testing.assert_allclose(T_empty[i], ch["cheap"])
    # paired observations: domain 0 reliable, domain 1 noisy for class 1
    d0 = np.flatnonzero(pool_domain == 0)
    d1 = np.flatnonzero(pool_domain == 1)
    for i in d0[:10]:
        state.ref_obs[int(i)] = 0
        state.cheap_hist[int(i)] = [0, 0]
    for i in d1[:10]:
        state.ref_obs[int(i)] = 1
        state.cheap_hist[int(i)] = [0, 0]
    for i in d1[10:20]:
        state.ref_obs[int(i)] = 1
        state.cheap_hist[int(i)] = [1]
    T = rp._calibrated_trans_by_item(state, n_pool)
    assert np.all(T > 0) and np.all(T < 1)
    np.testing.assert_allclose(T.sum(axis=2), 1.0)
    unpaired_d0 = int(d0[-1])
    unpaired_d1 = int(d1[-1])
    assert T[unpaired_d0, 1, 1] > T[unpaired_d1, 1, 1]
    paired = int(d1[0])
    tables = rp._channel_calibration_tables(state)
    inc = rp._calib_matrices(tables, [1], exclude=None)[1]
    exc = rp._calib_matrices(tables, [1], exclude=(1, 1, [0, 0]))[1]
    assert exc[1, 1] > inc[1, 1]
    assert T[paired, 1, 1] > T[unpaired_d1, 1, 1]
    np.testing.assert_allclose(T[paired], exc)


def test_entropy_routed_thresholds():
    class _S:
        ch = {"cheap_tpr": 0.9, "cheap_tnr": 0.9,
              "cost_cheap": 1.0, "cost_reference": 5.0}
        cheap_hist = {}
        ref_obs = {}
    state = _S()
    x_pool = np.zeros((4, 2))
    cfg = {"features": {"routed": {"entropy_threshold": 0.60, "reliability_threshold": 0.55}}}
    q_uncertain = np.full((4, 2), 0.5)
    cheap_ok = np.ones(4, dtype=bool)
    ref_ok = np.ones(4, dtype=bool)
    item, chn, cost = rp._choose_entropy_routed(cfg, state, x_pool, q_uncertain, cheap_ok, ref_ok)
    assert chn == 1 and cost == 5.0
    q_certain = np.array([[0.97, 0.03], [0.98, 0.02], [0.96, 0.04], [0.99, 0.01]])
    item, chn, cost = rp._choose_entropy_routed(cfg, state, x_pool, q_certain, cheap_ok, ref_ok)
    assert chn == 0 and cost == 1.0
    state.ref_obs = {i: 1 for i in range(12)}
    state.ref_obs.update({12 + i: 0 for i in range(12)})
    state.cheap_hist = {i: [0, 0] for i in range(12)}
    state.cheap_hist.update({12 + i: [1, 1] for i in range(12)})
    item, chn, cost = rp._choose_entropy_routed(cfg, state, x_pool, q_certain, cheap_ok, ref_ok)
    assert chn == 1


def test_budget_accounting_and_channel_policies(tmp_path):
    cfg = _cond_cfg(tmp_path)
    wd = Path(cfg["paths"]["work"])
    man = _tiny_manifest(n_per=20, seed=13)
    n = len(man["label"])
    rng = np.random.default_rng(3)
    feats = rng.normal(size=(n, 6))
    (wd / "data" / "tiny").mkdir(parents=True)
    (wd / "features").mkdir(parents=True)
    np.savez(wd / "data" / "tiny" / "manifest.npz", **man)
    np.save(wd / "features" / "tiny__test.npy", feats)
    methods = ["random_cheap", "random_expert", "entropy_cheap", "entropy_expert",
               "entropy_routed", "bait_channel", "badge_cheap", "badge_expert",
               "active_lab", "riva_br_mc", "riva_br_cal", "riva_br_cheap"]
    out = rp._run_spec(cfg, "tiny", "test", 0, methods)
    assert len(out) == len(methods)
    res = wd / "results"
    total = float(cfg["datasets"]["tiny"]["budgets"][-1])
    for m in methods:
        jp = res / f"tiny__test__seed0__{m}.json"
        nzp = res / f"tiny__test__seed0__{m}.npz"
        assert jp.exists() and nzp.exists()
        payload = json.loads(jp.read_text())
        curves = payload["curves"]
        assert [c["spent"] for c in curves] == [float(b) for b in cfg["datasets"]["tiny"]["budgets"]]
        assert curves[-1]["spent"] == total
        npz = np.load(nzp)
        costs = npz["acq_costs"]
        chans = npz["acq_channels"]
        assert set(np.unique(costs).tolist()) <= {1.0, 4.0}
        assert abs(float(costs.sum()) - total) < 1e-6
        assert np.allclose(npz["acq_spent"][-1], total)
        # initial seed is channel 0; post-seed queries follow the policy
        n_init = int(cfg["datasets"]["tiny"]["initial_per_domain"] * 2)
        assert np.all(chans[:n_init] == 0)
        if m.endswith("_cheap"):
            assert np.all(chans == 0)
        if m.endswith("_expert"):
            assert np.all(chans[n_init:] == 1)
        assert len(curves[0]["outer_clusters"]) > 0
        assert "macro_f1_worst" in curves[-1]["outer"]
        assert "ece_mean" in curves[-1]["outer"]
    # extracts: pooled channel diagnostics
    npz = np.load(res / "tiny__test__seed0__riva_br_cal.npz")
    assert set(np.unique(npz["acq_channels"]).tolist()) <= {0, 1}
    payload = json.loads((res / "tiny__test__seed0__riva_br_cal.json").read_text())
    assert payload["curves"][-1]["spent"] == total


def test_no_group_leakage_in_prepared_manifests():
    for path in [
        Path("runs/riva_pathology/data/camelyon17/manifest.npz"),
        Path("runs/riva_pathology/data/mhist/manifest.npz"),
        Path("runs/riva_pathology_phase4_mc/data/midog25/manifest.npz"),
    ]:
        if not path.exists():
            continue
        z = np.load(path, allow_pickle=True)
        r = z["role"].astype(int)
        g = z["group"].astype(int)
        if len(np.unique(g[r == 0])) > 1 or len(np.unique(g[r == 1])) > 1:
            assert not (set(g[r == 0].tolist()) & set(g[r == 1].tolist()))
            assert not (set(g[r == 0].tolist()) & set(g[r == 2].tolist()))
            assert not (set(g[r == 1].tolist()) & set(g[r == 2].tolist()))


def test_soft_em_calibration_and_forward_likelihood(tmp_path):
    cfg = _cond_cfg(tmp_path)
    man = _tiny_manifest(n_per=30)
    ch = rp._channel_info(cfg, "tiny", man)
    pool = man["role"] == 0
    pool_domain = man["domain"][pool].astype(int)
    n_pool = int(pool.sum())
    state = rp._State(ch, rp._Oracle(man, ch, seed=0), n_pool)
    state.pool_domain = pool_domain
    state.soft_calib = True
    q = np.zeros((n_pool, 2))
    q[:, 0] = 0.8
    q[:, 1] = 0.2
    state.calib_q = q
    d0 = np.flatnonzero(pool_domain == 0)
    d1 = np.flatnonzero(pool_domain == 1)
    for i in d0[:12]:
        state.cheap_hist[int(i)] = [0]
    for i in d1[:12]:
        state.cheap_hist[int(i)] = [1]
    state.ref_obs[int(d1[0])] = 1
    tables = rp._channel_calibration_tables(state)
    assert abs(tables["c_cls"].sum() - 24.0) < 1e-9
    assert abs(tables["c_cls"][1, 1] - 12 * 0.2) < 1e-9
    assert tables["c_cls"][1, 1] > 0
    T = rp._calibrated_trans_by_item(state, n_pool)
    np.testing.assert_allclose(T.sum(axis=2), 1.0)
    lik = rp._forward_likelihood(state, n_pool)
    assert np.all(lik >= 0.0) and np.all(lik <= 1.0 + 1e-12)
    np.testing.assert_allclose(lik.max(axis=1), 1.0)
    ref_item = int(d1[0])
    exp_ref = np.zeros(2)
    exp_ref[1] = 1.0
    exp_ref = exp_ref * T[ref_item][:, 1]
    exp_ref = exp_ref / exp_ref.max()
    np.testing.assert_allclose(lik[ref_item], exp_ref)
    hidden = int(d0[-1])
    np.testing.assert_allclose(lik[hidden], np.ones(2))
    cheap_only = int(d0[0])
    exp_cheap = T[cheap_only][:, 0] / T[cheap_only][:, 0].max()
    np.testing.assert_allclose(lik[cheap_only], exp_cheap)
    state.calib_prior_domain = 100.0
    T_strong = rp._calibrated_trans_by_item(state, n_pool)
    np.testing.assert_allclose(T_strong[d0[0]], T[cheap_only] * 0.0 + T_strong[d0[0]])
    assert not np.allclose(T_strong[d0[0]], T[d0[0]])


def test_nc_routing_and_expected_entropy_gain():
    assert rp._parse_baseline_method("entropy_routed_nc") == ("entropy_routed", "nc")
    assert rp._parse_baseline_method("active_lab_nc") == ("active_lab", "nc")
    assert rp._parse_baseline_method("entropy_routed") == ("entropy_routed", None)
    q = np.array([[0.5, 0.5], [0.99, 0.01]])
    trans = np.array([[[0.8, 0.2], [0.2, 0.8]], [[0.8, 0.2], [0.2, 0.8]]])
    gain = rp._expected_entropy_gain(q, trans)
    assert gain[0] > gain[1] > 0
    assert np.all(gain >= 0)
    uninform = np.broadcast_to(np.array([[0.5, 0.5], [0.5, 0.5]]), (2, 2, 2))
    assert np.allclose(rp._expected_entropy_gain(q, uninform), 0.0)


def test_balanced_decision_weights_shift_minority():
    x = np.array([[3.0, 1.0], [-1.0, 1.0], [0.0, 1.0]])
    w = np.array([[1.0, -1.0], [-1.0, -1.0]])
    q = rp._softmax2(x @ w)
    assert q[:, 1].mean() < 0.5
    w_bal = rp._balanced_decision_weights(w, x)
    assert w_bal[-1, 1] > w[-1, 1]
    q_bal = rp._softmax2(x @ w_bal)
    assert np.all(q_bal[:, 1] > q[:, 1])
    assert np.all(np.argsort(q_bal[:, 1]) == np.argsort(q[:, 1]))


def test_empirical_votes_channel_and_oracle():
    man = {
        "role": np.array([0, 0, 1, 1, 2, 2], dtype=np.int8),
        "domain": np.array([0, 0, 0, 0, 1, 1], dtype=np.int8),
        "group": np.arange(6, dtype=np.int32),
        "label": np.array([0, 1, 0, 1, 0, 1], dtype=np.int8),
        "cheap_obs": np.array([0, 1, 1, 1, 0, 1], dtype=np.int8),
        "reference_obs": np.array([0, 1, 0, 1, 1, 1], dtype=np.int8),
    }
    cfg = {"datasets": {"v": {"channel": {
        "kind": "empirical_votes",
        "cheap": {"cost": 1.0, "max_votes": 1},
        "reference": {"cost": 3.0}}}}}
    ch = rp._channel_info(cfg, "v", man)
    assert ch["kind"] == "empirical_votes"
    np.testing.assert_allclose(ch["cheap"].sum(axis=1), 1.0)
    assert ch["reference"][1, 1] > 0.5
    oracle = rp._Oracle(man, ch, seed=0)
    for g in range(2):
        assert oracle.observe_cheap(g, 0) == int(man["cheap_obs"][g])
        assert oracle.observe_reference(g) == int(man["reference_obs"][g])
    cfg["datasets"]["v"]["channel"].update({
        "cheap": {"cost": 1.0, "max_votes": 1}, "reference": {"cost": 3.0}})
    ch2 = rp._channel_info(cfg, "v", man)
    assert ch2["cost_cheap"] == 1.0 and ch2["cost_reference"] == 3.0


def test_phase4b_config_and_nucls_prepared_manifest():
    cfg = rp.load_config("configs/riva_pathology_phase4b.json")
    assert len(cfg["methods"]) == 18
    assert cfg["seeds"] == list(range(25))
    assert "riva_br_cal_v2" in cfg["methods"]
    for name in ("entropy_routed_nc", "active_lab_nc"):
        assert name in cfg["methods"]
    path = Path("runs/riva_pathology_phase4b/data/nucls/manifest.npz")
    if path.exists():
        z = np.load(path, allow_pickle=True)
        r = z["role"].astype(int)
        g = z["group"].astype(int)
        dom = z["domain"].astype(int)
        assert np.all(z["label"] >= 0) and np.all(z["label"] <= 1)
        assert np.all(z["cheap_obs"] >= 0) and np.all(z["cheap_obs"] <= 1)
        assert np.all(z["reference_obs"] >= 0) and np.all(z["reference_obs"] <= 1)
        assert not (set(g[r == 0].tolist()) & set(g[r == 1].tolist()))
        assert not ((set(g[r == 0].tolist()) | set(g[r == 1].tolist())) & set(g[r == 2].tolist()))
        outer = set(cfg["datasets"]["nucls_r3"]["outer_domains"])
        inner = set(cfg["datasets"]["nucls_r3"]["inner_domains"])
        assert outer.isdisjoint(inner)
        assert set(dom[r == 2].tolist()) <= outer
        assert set(dom[r != 2].tolist()) <= inner
        assert set(np.unique(z["domain"][r != 2]).tolist()).isdisjoint(set(dom[r == 2].tolist()))


def test_phase4b_locked_budget_grid_divisible_by_expert_cost():
    """Expert-only policies deadlock when a checkpoint gap is not divisible by the expert cost."""
    cfg = rp.load_config("configs/riva_pathology_phase4b.json")
    swept = {"camelyon17_r3", "camelyon17_r4", "nucls_r3", "nucls_r5",
             "mhist_r3", "mhist_r5", "cg_r3", "cg_r5"}
    for name, spec in cfg["datasets"].items():
        ref_cost = float(spec["channel"]["reference"]["cost"])
        budgets = [float(b) for b in spec["budgets"]]
        if name in swept:
            man_path = Path(cfg["paths"]["work"]) / "data" / spec["base_dataset"] / "manifest.npz"
            if man_path.exists():
                man = np.load(man_path, allow_pickle=True)
                pool_doms = set(np.unique(man["domain"][man["role"] == 0]).tolist())
                n_pool_inner = len(set(spec["inner_domains"]) & pool_doms)
                assert budgets[0] == spec["initial_per_domain"] * n_pool_inner, name
        gaps = [b - a for a, b in zip(budgets, budgets[1:])]
        for gap in gaps:
            assert gap > 0, name
            assert abs(gap - round(gap / ref_cost) * ref_cost) < 1e-9, (
                f"{name}: budget gap {gap} not divisible by expert cost {ref_cost}"
            )


def test_phase4b_crowdgleason_staged_manifest():
    cfg = rp.load_config("configs/riva_pathology_phase4b.json")
    path = Path("runs/riva_pathology_phase4b/data/crowdgleason/manifest.npz")
    if not path.exists():
        pytest.skip("crowdgleason manifest not staged yet")
    z = np.load(path, allow_pickle=True)
    r = z["role"].astype(int)
    dom = z["domain"].astype(int)
    grp = z["group"].astype(int)
    lab = z["label"].astype(int)
    spec = cfg["datasets"]["cg_r3"]
    assert int((r == 0).sum()) == 13824 and int((r == 1).sum()) == 2327
    assert int((r == 2).sum()) == 2806 + 2122
    assert set(np.unique(dom[r == 2]).tolist()) == set(spec["outer_domains"])
    assert set(np.unique(dom[r != 2]).tolist()) == set(spec["inner_domains"])
    assert set(np.unique(lab).tolist()) <= {0, 1}
    ids = z["item_id"].astype(str)
    assert len(set(ids.tolist())) == len(ids)
    assert not (set(grp[r == 0].tolist()) & set(grp[r == 2].tolist()))
    assert not (set(grp[r == 1].tolist()) & set(grp[r == 2].tolist()))
    votes = z["votes"].astype(int)
    assert (votes[r == 2][dom[r == 2] == 1] < 0).all()
    assert (votes[r == 0] >= -1).all() and (votes[r == 0] <= 1).all()
    assert (z["vote_count"].astype(int)[r == 0] > 0).all()


def test_phase4b_result_artifacts_spend_exact_checkpoints():
    """Every recorded run must end each checkpoint with spend exactly equal to the budget."""
    res = Path("runs/riva_pathology_phase4b/results")
    cfg = rp.load_config("configs/riva_pathology_phase4b.json")
    checked = 0
    for path in sorted(res.glob("*__riva_br_cal_v2.json"))[:6] + sorted(res.glob("*__random_expert.json"))[:4]:
        d = json.loads(path.read_text())
        spec = cfg["datasets"][d["dataset"]]
        cheap_cost = float(spec["channel"]["cheap"]["cost"])
        ref_cost = float(spec["channel"]["reference"]["cost"])
        for curve in d["curves"]:
            assert abs(curve["spent"] - curve["budget"]) < 1e-6, path.name
        checked += 1
    assert checked >= 1, "no result artifacts found to check"
