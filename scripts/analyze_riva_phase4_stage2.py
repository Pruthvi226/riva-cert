#!/usr/bin/env python
"""Phase 4 Stage 2: counterfactual oracle attribution of the riva_br_cheap gap.

On development seeds (0-2) of CAMELYON17 and PCam, at the early and mid
acquisition checkpoints of the riva_br_cheap trajectory, rank candidate actions
by riva_br_cheap, Entropy and BADGE, then compute the exact fresh-refit
counterfactual gain in worst-inner-domain balanced accuracy on the development
splits for the union of each policy's top-50 actions.

Reports:
  * Spearman rank correlation between policy score and realized worst-domain
    balanced-accuracy gain;
  * top-10 policy disagreements broken down by domain, true class, k-NN outlier
    distance and patient/slide overlap with already-labelled items.

Never reads or uses outer-split labels or outer metrics.
Outputs docs/evidence/riva_phase4_stage2.json.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_riva_pathology as rp  # noqa: E402

DEFAULT_SETTINGS = ["camelyon17__phikon", "camelyon17__dinov2", "pcam__dinov2"]
DEFAULT_SEEDS = [0, 1, 2]
ROUNDS = {"early": 1, "mid": 2}
TOP_K = 50
TOP_DISAGREE = 10


def _knntools(z_pool, k=5):
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(z_pool)
    dist, _ = nn.kneighbors(z_pool)
    d = dist[:, k]
    order = np.argsort(np.argsort(d))
    pct = order / max(len(d) - 1, 1)
    return d, pct


def _riva_br_cheap_scores(x_pool, state, w, dev_groups, lam):
    """Mirror of the cheap-only posterior screening score in _choose_riva_br."""
    delta_hat, h_delta = rp._laplace_precision(
        x_pool[state.has], state.lik[state.has], w, rp.PENALTY)
    eig = rp._delta_eigen(h_delta, rp.HESSIAN_DAMPING)
    _, evecs, clipped = eig
    inv = 1.0 / clipped
    sigma = (evecs * inv[None, :]) @ evecs.T

    post_ctx = rp._posterior_ctx(dev_groups, eig, balanced=True)
    r0_vec = rp._posterior_risk_vector(dev_groups, delta_hat, evecs, clipped, balanced=True)
    r0 = rp._rho(r0_vec, lam)
    zt = rp.BR_SOFTMAX_BETA * (r0_vec - np.max(r0_vec))
    ew = np.exp(zt)
    gw = ew / ew.sum()
    d = x_pool.shape[1]
    u = np.zeros(d)
    hmat = np.zeros((d, d))
    for gctx, wg in zip(post_ctx, gw):
        mu = gctx["x"] @ delta_hat
        var = gctx["v0"]
        sd = np.sqrt(np.maximum(var, 1e-18))
        g1, g2 = rp._brier_g1g2(mu, sd, gctx["y"])
        wc = gctx["wc"]
        u += wg * (gctx["x"].T @ (wc * g1))
        hmat += wg * ((gctx["x"] * (wc * g2)[:, None]).T @ gctx["x"])

    xw = x_pool @ w
    q_old = rp._softmax2(xw + rp._safe_log(state.lik))
    V = x_pool @ sigma
    lev = np.sum(V * x_pool, axis=1)
    lin = V @ u
    zm = V @ hmat
    quad = np.sum(zm * V, axis=1)

    trans = state.ch["cheap"]
    cost = float(state.ch["cost_cheap"])
    idx = np.flatnonzero(state.n_cheap < state.ch["max_cheap"])
    probs = q_old @ trans
    e_alpha = np.zeros(len(idx))
    e_alpha2 = np.zeros(len(idx))
    e_c = np.zeros(len(idx))
    for obs in range(2):
        if probs[idx, obs].max() <= 0:
            continue
        upd = state.lik[idx] * trans[:, obs][None, :]
        mx = upd.max(axis=1, keepdims=True)
        valid = mx[:, 0] > 0
        upd = upd / np.where(mx > 0, mx, 1.0)
        with np.errstate(invalid="ignore"):
            qn = rp._softmax2(xw[idx] + rp._safe_log(upd))
        gain = np.where(valid, np.maximum(
            0.0, q_old[idx, 0] * q_old[idx, 1] - qn[:, 0] * qn[:, 1]), 0.0)
        denom = 1.0 + gain * lev[idx]
        alpha = np.where(valid, (q_old[idx, 0] - qn[:, 0]) / denom, 0.0)
        cterm = gain / denom
        p_o = np.where(valid, probs[idx, obs], 0.0)
        e_alpha += p_o * alpha
        e_alpha2 += p_o * alpha * alpha
        e_c += p_o * cterm
    d_rho = -e_alpha * lin[idx] + 0.5 * (e_alpha2 - e_c) * quad[idx]
    red = -d_rho
    val = np.where(red > 0, red / cost, red)
    return idx, val


def _entropy_actions(state, w, x_pool):
    q_all = rp._softmax2(x_pool @ w + rp._safe_log(state.lik))
    score = rp._entropy(q_all)
    items, chans, costs, vals = [], [], [], []
    cheap_ok = state.n_cheap < state.ch["max_cheap"]
    ref_ok = ~state.ref_done
    c_c, c_r = float(state.ch["cost_cheap"]), float(state.ch["cost_reference"])
    for i in np.flatnonzero(cheap_ok):
        items.append(int(i)); chans.append(0); costs.append(c_c); vals.append(score[i] / c_c)
    for i in np.flatnonzero(ref_ok):
        items.append(int(i)); chans.append(1); costs.append(c_r); vals.append(score[i] / c_r)
    return (np.array(items, dtype=int), np.array(chans, dtype=int),
            np.array(costs), np.array(vals))


def _badge_actions(state, w, x_pool):
    q_all = rp._softmax2(x_pool @ w + rp._safe_log(state.lik))
    eye = np.eye(2)
    d_all = q_all - eye[np.argmax(q_all, axis=1)]
    di2 = np.sum(d_all ** 2, axis=1)
    xn = np.sum(x_pool ** 2, axis=1)
    lab = np.flatnonzero(state.has)
    if len(lab) == 0:
        score = np.zeros(len(x_pool))
    else:
        dotx = x_pool @ x_pool[lab].T
        dotd = d_all @ d_all[lab].T
        dist2 = np.maximum(
            xn[:, None] * di2[:, None] + xn[None, lab] * di2[None, lab]
            - 2.0 * dotx * dotd, 0.0)
        score = np.sqrt(np.min(dist2, axis=1))
    items, chans, costs, vals = [], [], [], []
    cheap_ok = state.n_cheap < state.ch["max_cheap"]
    ref_ok = ~state.ref_done
    c_c, c_r = float(state.ch["cost_cheap"]), float(state.ch["cost_reference"])
    for i in np.flatnonzero(cheap_ok):
        items.append(int(i)); chans.append(0); costs.append(c_c); vals.append(score[i] / c_c)
    for i in np.flatnonzero(ref_ok):
        items.append(int(i)); chans.append(1); costs.append(c_r); vals.append(score[i] / c_r)
    return (np.array(items, dtype=int), np.array(chans, dtype=int),
            np.array(costs), np.array(vals))


def _rank_actions(items, chans, costs, vals):
    order = np.lexsort((chans, items, -np.asarray(vals, dtype=float)))
    return [(int(items[k]), int(chans[k]), float(costs[k]), float(vals[k])) for k in order]


def _dev_worst_ba(w, dev_groups, lam):
    return float(rp._metrics_for_groups(w, dev_groups, lam)["balanced_accuracy_worst"])


def _replay_to_checkpoint(setup, payload, npz, round_idx):
    state = rp._State(setup["channel"], setup["oracle"], len(setup["x_pool"]))
    targets = setup["targets"]
    spent = 0.0
    for i in payload["initial_items"]:
        _, cost = state.query(int(i), 0)
        spent += cost
    w = rp._fit_current(setup["x_pool"], state, None)
    ti = 0
    step = len(payload["initial_items"])
    saved_dev = payload["curves"][round_idx]["dev"]
    while True:
        if abs(spent - targets[ti]) < 1e-9:
            if ti == round_idx:
                diff = max(
                    abs(rp._metrics_for_groups(w, setup["dev_groups"], setup["lam"])[
                        "per_domain"][str(g["domain"])]["brier"]
                        - saved_dev["per_domain"][str(g["domain"])]["brier"])
                    for g in setup["dev_groups"])
                if diff < 1e-4:
                    return state, w, spent, float(diff)
                # Fresh refit differed from the warm chain: replay warm exactly.
                state = rp._State(setup["channel"], setup["oracle"], len(setup["x_pool"]))
                spent2 = 0.0
                for i in payload["initial_items"]:
                    _, cost = state.query(int(i), 0)
                    spent2 += cost
                w2 = rp._fit_current(setup["x_pool"], state, None)
                ti2 = 0
                step2 = len(payload["initial_items"])
                while True:
                    if abs(spent2 - targets[ti2]) < 1e-9:
                        if ti2 == round_idx:
                            diff2 = max(
                                abs(rp._metrics_for_groups(
                                    w2, setup["dev_groups"], setup["lam"])[
                                    "per_domain"][str(g["domain"])]["brier"]
                                    - saved_dev["per_domain"][str(g["domain"])]["brier"])
                                for g in setup["dev_groups"])
                            return state, w2, spent2, float(diff2)
                        ti2 += 1
                    item = int(npz["acq_items"][step2])
                    chn = int(npz["acq_channels"][step2])
                    state.query(item, chn)
                    spent2 += float(npz["acq_costs"][step2])
                    step2 += 1
                    w2 = rp._fit_current(setup["x_pool"], state, w2)
            ti += 1
        item = int(npz["acq_items"][step])
        chn = int(npz["acq_channels"][step])
        state.query(item, chn)
        spent += float(npz["acq_costs"][step])
        step += 1
        w = rp._fit_current(setup["x_pool"], state, w)


def _setup(cfg, setting, seed):
    name, encoder = setting.split("__")
    wd = rp.work_dir(cfg)
    man = dict(np.load(wd / "data" / name / "manifest.npz", allow_pickle=True))
    z_all = rp._load_experiment_features(cfg, name, encoder, man)
    x_all = np.column_stack([z_all, np.ones(len(z_all))])
    channel = rp._channel_info(cfg, name, man)
    pool_global = np.flatnonzero(man["role"] == 0)
    x_pool = x_all[pool_global]
    z_pool = z_all[pool_global]
    domains = rp._prepare_domains(cfg, name, man, x_all)
    ds_cfg = cfg["datasets"][name]
    pool_domain = man["domain"][pool_global].astype(int)
    pool_group = man["group"][pool_global].astype(int)
    pool_label = man["label"][pool_global].astype(int)
    # Minority class per domain from the development/pool label distribution.
    minority = {}
    for d in np.unique(pool_domain):
        mask = pool_domain == d
        minority[int(d)] = 1 if np.mean(pool_label[mask]) < 0.5 else 0
    knn_d, knn_pct = _knntools(z_pool, k=5)
    return {
        "man": man, "x_pool": x_pool, "z_pool": z_pool,
        "dev_groups": domains["dev"], "outer_groups": None,
        "channel": channel, "oracle": rp._Oracle(man, channel, seed),
        "lam": float(cfg["features"].get("lambda_worst", 1.0)),
        "targets": [float(b) for b in ds_cfg["budgets"]],
        "pool_global": pool_global, "pool_domain": pool_domain,
        "pool_group": pool_group, "pool_label": pool_label,
        "minority": minority, "knn_d": knn_d, "knn_pct": knn_pct,
    }


def _candidate_features(setup, state, item, channel):
    d = int(setup["pool_domain"][item])
    y = int(setup["pool_label"][item])
    g = int(setup["pool_group"][item])
    lab_mask = state.has
    same_pat = int(np.sum(lab_mask & (setup["pool_group"] == g)))
    return {
        "domain": d, "label": y,
        "is_minority": bool(y == setup["minority"][d]),
        "group": g,
        "same_patient_labeled_count": same_pat,
        "same_patient_labeled": bool(same_pat > 0),
        "knn5_distance": float(setup["knn_d"][item]),
        "knn5_percentile": float(setup["knn_pct"][item]),
        "channel": int(channel),
    }


def _summarize_list(rows):
    if not rows:
        return {"n": 0}
    gains = np.array([r["gain"] for r in rows], dtype=float)
    return {
        "n": len(rows),
        "mean_gain": float(np.mean(gains)),
        "median_gain": float(np.median(gains)),
        "frac_positive": float(np.mean(gains > 0)),
        "frac_negative": float(np.mean(gains < 0)),
        "domain_counts": {str(d): int(sum(1 for r in rows if r["features"]["domain"] == d))
                          for d in sorted({r["features"]["domain"] for r in rows})},
        "minority_fraction": float(np.mean([r["features"]["is_minority"] for r in rows])),
        "label_pos_fraction": float(np.mean([r["features"]["label"] == 1 for r in rows])),
        "mean_knn5_distance": float(np.mean([r["features"]["knn5_distance"] for r in rows])),
        "mean_knn5_percentile": float(np.mean([r["features"]["knn5_percentile"] for r in rows])),
        "same_patient_overlap_fraction": float(
            np.mean([r["features"]["same_patient_labeled"] for r in rows])),
        "reference_channel_fraction": float(
            np.mean([r["features"]["channel"] == 1 for r in rows])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/riva_pathology.json")
    ap.add_argument("--out", default="docs/evidence/riva_phase4_stage2.json")
    ap.add_argument("--settings", default=",".join(DEFAULT_SETTINGS))
    ap.add_argument("--seeds", default=",".join(str(s) for s in DEFAULT_SEEDS))
    ap.add_argument("--top-k", type=int, default=TOP_K)
    args = ap.parse_args()
    settings = [s for s in args.settings.split(",") if s]
    seeds = [int(s) for s in args.seeds.split(",") if s]
    cfg = rp.load_config(args.config)
    res_dir = rp.work_dir(cfg) / "results"

    conditions = []
    pooled_corr = {p: [] for p in ("riva_br_cheap", "entropy", "badge")}
    pooled_top = {p: [] for p in ("riva_br_cheap", "entropy", "badge")}
    pooled_diag = {}

    for setting in settings:
        for seed in seeds:
            setup = _setup(cfg, setting, seed)
            payload = json.load(open(res_dir / f"{setting}__seed{seed}__riva_br_cheap.json"))
            npz = np.load(res_dir / f"{setting}__seed{seed}__riva_br_cheap.npz")
            for rname, ridx in ROUNDS.items():
                state, w, spent, replay_diff = _replay_to_checkpoint(
                    setup, payload, npz, ridx)
                base_ba = _dev_worst_ba(w, setup["dev_groups"], setup["lam"])
                i_idx, i_val = _riva_br_cheap_scores(
                    setup["x_pool"], state, w, setup["dev_groups"], setup["lam"])
                br_items = i_idx
                br_ranked = _rank_actions(
                    br_items, np.zeros(len(br_items), dtype=int),
                    np.full(len(br_items), float(state.ch["cost_cheap"])), i_val)
                ent_items, ent_ch, ent_costs, ent_vals = _entropy_actions(
                    state, w, setup["x_pool"])
                ent_ranked = _rank_actions(ent_items, ent_ch, ent_costs, ent_vals)
                bd_items, bd_ch, bd_costs, bd_vals = _badge_actions(
                    state, w, setup["x_pool"])
                bd_ranked = _rank_actions(bd_items, bd_ch, bd_costs, bd_vals)
                ranked = {"riva_br_cheap": br_ranked, "entropy": ent_ranked, "badge": bd_ranked}
                rank_maps = {
                    p: {(it, ch): rk for rk, (it, ch, _, _) in enumerate(r)
                        for it, ch in [(it, ch)]}
                    for p, r in ranked.items()
                }
                # Validation: the action actually taken by riva_br_cheap next.
                next_step = len(payload["initial_items"]) + ridx
                # locate step index by spent rather than assumption
                cum = np.cumsum(npz["acq_costs"].astype(float))
                off = len(payload["initial_items"])
                spent_array = float(np.sum(npz["acq_costs"][:off]))
                next_action = None
                s_acc = spent_array
                for t in range(off, len(npz["acq_items"])):
                    if abs(s_acc - spent) < 1e-9:
                        next_action = (int(npz["acq_items"][t]), int(npz["acq_channels"][t]))
                        break
                    s_acc += float(npz["acq_costs"][t])
                saved_next_rank = (rank_maps["riva_br_cheap"].get(next_action)
                                   if next_action is not None else None)

                # Evaluate the union of each policy's top-k actions.
                union = {}
                for p, r in ranked.items():
                    for it, ch, cost, score in r[: args.top_k]:
                        key = (it, ch)
                        if key not in union:
                            union[key] = {"item": it, "channel": ch, "cost": cost,
                                          "scores": {}, "ranks": {}}
                        union[key]["scores"][p] = float(score)
                        union[key]["ranks"][p] = int(rank_maps[p][key])
                for key, rec in union.items():
                    it, ch = rec["item"], rec["channel"]
                    st2 = copy.deepcopy(state)
                    obs, cost = st2.query(it, ch)
                    w_new = rp._fit_current(setup["x_pool"], st2, None)
                    gain = _dev_worst_ba(w_new, setup["dev_groups"], setup["lam"]) - base_ba
                    f = _candidate_features(setup, state, it, ch)
                    f["realized_obs"] = int(obs)
                    rec["gain"] = float(gain)
                    rec["features"] = f

                # Spearman correlations on the evaluated union.
                union_rows = list(union.values())
                corr = {}
                for p in ("riva_br_cheap", "entropy", "badge"):
                    pts = [(r["scores"][p], r["gain"]) for r in union_rows
                           if p in r["scores"]]
                    if len(pts) >= 3:
                        xs = np.array([q[0] for q in pts])
                        ys = np.array([q[1] for q in pts])
                        if np.std(xs) > 0 and np.std(ys) > 0:
                            rho, pv = stats.spearmanr(xs, ys)
                        else:
                            rho, pv = float("nan"), float("nan")
                        corr[p] = {"spearman_rho": float(rho), "p": float(pv), "n": len(pts)}
                        pooled_corr[p].append(float(rho))
                top_summaries = {}
                for p in ("riva_br_cheap", "entropy", "badge"):
                    rows_top = [union[(it, ch)] for it, ch, _, _ in ranked[p][: args.top_k]]
                    top_summaries[p] = _summarize_list(rows_top)
                    pooled_top[p].extend(r["gain"] for r in rows_top)

                disagreements = {}
                for a in ("entropy", "badge"):
                    a_high = []
                    for it, ch, _, _ in ranked[a][:TOP_DISAGREE]:
                        rk_b = rank_maps["riva_br_cheap"].get((it, ch), len(br_ranked))
                        r = dict(union[(it, ch)])
                        r["rank_other"] = int(rk_b)
                        a_high.append(r)
                    a_high.sort(key=lambda r: -r["rank_other"])
                    b_high = []
                    for it, ch, _, _ in ranked["riva_br_cheap"][:TOP_DISAGREE]:
                        rk_a = rank_maps[a].get((it, ch), len(ranked[a]))
                        r = dict(union[(it, ch)])
                        r["rank_other"] = int(rk_a)
                        b_high.append(r)
                    b_high.sort(key=lambda r: -r["rank_other"])
                    key_ah = f"{a}_high_br_low"
                    key_bh = f"br_high_{a}_low"
                    disagreements[key_ah] = {
                        "summary": _summarize_list(a_high),
                        "candidates": [{"item": r["item"], "channel": r["channel"],
                                        "gain": r["gain"], "rank_other": r["rank_other"],
                                        "features": r["features"]} for r in a_high],
                    }
                    disagreements[key_bh] = {
                        "summary": _summarize_list(b_high),
                        "candidates": [{"item": r["item"], "channel": r["channel"],
                                        "gain": r["gain"], "rank_other": r["rank_other"],
                                        "features": r["features"]} for r in b_high],
                    }
                    pooled_diag.setdefault(key_ah, []).extend(r["gain"] for r in a_high)
                    pooled_diag.setdefault(key_bh, []).extend(r["gain"] for r in b_high)

                conditions.append({
                    "setting": setting, "seed": seed, "round": rname,
                    "budget": float(setup["targets"][ridx]),
                    "spent": float(spent),
                    "base_dev_worst_ba": float(base_ba),
                    "replay_brier_diff": replay_diff,
                    "next_action": list(next_action) if next_action else None,
                    "saved_next_action_br_rank": saved_next_rank,
                    "spearman": corr,
                    "top50": top_summaries,
                    "disagreements": disagreements,
                    "n_union": len(union_rows),
                })
                print(f"[{setting} seed{seed} {rname}] base={base_ba:.4f} "
                      f"union={len(union_rows)} "
                      f"rho(BR/Ent/Badge)="
                      f"{corr.get('riva_br_cheap', {}).get('spearman_rho', float('nan')):.3f}/"
                      f"{corr.get('entropy', {}).get('spearman_rho', float('nan')):.3f}/"
                      f"{corr.get('badge', {}).get('spearman_rho', float('nan')):.3f} "
                      f"top50gain(BR/Ent/Badge)="
                      f"{top_summaries['riva_br_cheap']['mean_gain']:+.4f}/"
                      f"{top_summaries['entropy']['mean_gain']:+.4f}/"
                      f"{top_summaries['badge']['mean_gain']:+.4f}", flush=True)

    pooled = {
        "spearman_rho": {
            p: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                "min": float(np.min(v)), "max": float(np.max(v)), "n_conditions": len(v)}
            for p, v in pooled_corr.items() if v},
        "top50_mean_gain": {
            p: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                "frac_positive": float(np.mean(np.array(v) > 0)), "n_candidates": len(v)}
            for p, v in pooled_top.items()},
        "disagreement_mean_gain": {
            k: {"mean": float(np.mean(v)), "sd": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0,
                "frac_positive": float(np.mean(np.array(v) > 0)), "n_candidates": len(v)}
            for k, v in pooled_diag.items()},
    }
    out = {"settings": settings, "seeds": seeds, "rounds": ROUNDS,
           "top_k": args.top_k, "conditions": conditions, "pooled": pooled}
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {out_path}")
    print(json.dumps(pooled, indent=1))


if __name__ == "__main__":
    main()
