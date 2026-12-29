#!/usr/bin/env python
"""Counterfactual analysis of why RIVA-L trails strong acquisition baselines on pathology.

Combines (1) acquisition-trajectory mechanism statistics over all saved pathology runs with
(2) candidate-level fresh refits at matched states, comparing RIVA-L, Entropy, BADGE, Robust EER.
Never mutates saved experiment artifacts; writes a JSON evidence file plus a CSV summary.
"""
import argparse
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_riva_pathology as rp  # noqa: E402


DEFAULT_METHODS = [
    "riva", "riva_lap", "riva_cbpi", "riva_no_repeat", "riva_cbpi_nr", "entropy",
    "badge", "coreset", "margin", "bald_laplace", "active_lab", "robust_eer", "random",
]
COUNTERFACTUAL_SETTINGS = [
    "camelyon17__dinov2", "camelyon17_expanded__dinov2",
    "mhist__dinov2", "pcam__dinov2",
]


def _all_settings(cfg, res_dir):
    out = set()
    for p in res_dir.glob("*__seed*__*.json"):
        parts = p.name.split("__")
        if len(parts) >= 4:
            out.add(f"{parts[0]}__{parts[1]}")
    return sorted(out)


def _aulc_curve(curves, section, key):
    xs = np.array([float(c["budget"]) for c in curves], dtype=float)
    ys = np.array([float(c[section][key]) for c in curves], dtype=float)
    if len(xs) < 2 or xs[-1] <= xs[0]:
        return float("nan")
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(ys, xs) / (xs[-1] - xs[0]))


def _setup(cfg, setting, seed):
    name, encoder = setting.split("__")
    wd = rp.work_dir(cfg)
    man = dict(np.load(wd / "data" / name / "manifest.npz", allow_pickle=True))
    z_all = rp._load_experiment_features(cfg, name, encoder, man)
    x_all = np.column_stack([z_all, np.ones(len(z_all))])
    channel = rp._channel_info(cfg, name, man)
    ds_cfg = cfg["datasets"][name]
    lam = float(cfg["features"].get("lambda_worst", 1.0))
    pool_global = np.flatnonzero(man["role"] == 0)
    x_pool = x_all[pool_global]
    z_pool = z_all[pool_global]
    pool_domain = man["domain"][pool_global].astype(int)
    domains = rp._prepare_domains(cfg, name, man, x_all)
    dev_groups, outer_groups = domains["dev"], domains["outer"]
    oracle = rp._Oracle(man, channel, seed)
    pool_labels = man["label"][pool_global].astype(int)
    return {
        "name": name, "encoder": encoder, "seed": int(seed), "man": man,
        "x_pool": x_pool, "z_pool": z_pool, "pool_domain": pool_domain,
        "pool_labels": pool_labels, "channel": channel, "oracle": oracle,
        "dev_groups": dev_groups, "outer_groups": outer_groups, "lam": lam,
        "ds_cfg": ds_cfg, "wd": wd,
    }


def _replay_state(base, npz, target_budget):
    state = rp._State(base["channel"], base["oracle"], len(base["x_pool"]))
    items = npz["acq_items"]
    chans = npz["acq_channels"]
    costs = npz["acq_costs"]
    spent = 0.0
    used = 0
    for t in range(len(items)):
        c = float(costs[t])
        if spent + c > float(target_budget) + 1e-9:
            break
        obs, cost = state.query(int(items[t]), int(chans[t]))
        if int(obs) != int(npz["acq_obs"][t]):
            raise RuntimeError("replay observation mismatch")
        spent += cost
        used += 1
    if abs(spent - float(target_budget)) > 1e-6:
        raise RuntimeError(f"replay spent {spent} != target {target_budget}")
    return state, used


def _action_at_budget(npz, target_budget):
    spent = np.cumsum(npz["acq_costs"].astype(float))
    idx = int(np.searchsorted(spent, float(target_budget) - 1e-9))
    if idx >= len(npz["acq_items"]):
        return None
    return int(npz["acq_items"][idx]), int(npz["acq_channels"][idx])


def _cos_dist_matrix(z):
    zz = z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
    return np.clip(1.0 - zz @ zz.T, 0.0, 2.0)


def _positive_recall(groups, probs_list):
    vals = []
    for g, p in zip(groups, probs_list):
        y = g["y"]
        pos = y == 1
        if not np.any(pos):
            continue
        vals.append(float(np.mean((p[pos, 1] >= 0.5).astype(float))))
    return float(np.mean(vals)) if vals else float("nan")


def _mechanism_stats(cfg, res_dir, settings, methods, seeds):
    out = {"settings": {}, "correlations": {}}
    rows = []
    for setting in settings:
        base_meta = _setup(cfg, setting, 0)
        pool_labels = base_meta["pool_labels"]
        pool_domain = base_meta["pool_domain"]
        dist = _cos_dist_matrix(base_meta["z_pool"])
        pool_pos = float(pool_labels.mean())
        dom_counts = {int(d): int((pool_domain == d).sum()) for d in np.unique(pool_domain)}
        setting_out = {}
        for method in methods:
            vals = []
            for seed in seeds:
                jp = res_dir / f"{setting}__seed{seed}__{method}.json"
                zp = res_dir / f"{setting}__seed{seed}__{method}.npz"
                if not (jp.exists() and zp.exists()):
                    continue
                payload = json.load(open(jp))
                npz = np.load(zp)
                init_n = len(payload["initial_items"])
                items = npz["acq_items"]
                chans = npz["acq_channels"]
                costs = npz["acq_costs"].astype(float)
                seen = set(int(i) for i in items[:init_n])
                new_items, ref_obs, repeat_cost, total_cost = [], 0, 0.0, 0.0
                n_repeat = 0
                for t in range(init_n, len(items)):
                    it = int(items[t])
                    ch = int(chans[t])
                    c = float(costs[t])
                    total_cost += c
                    is_repeat = it in seen
                    if is_repeat:
                        n_repeat += 1
                        repeat_cost += c
                    else:
                        new_items.append(it)
                        seen.add(it)
                    if ch == 1 and is_repeat:
                        ref_obs += 1
                new_arr = np.array(sorted(set(new_items)), dtype=int)
                n_actions = max(len(items) - init_n, 1)
                unique_rate = float(len(new_arr)) / n_actions
                repeat_rate = float(n_repeat) / n_actions
                sel_pos = float(pool_labels[new_arr].mean()) if len(new_arr) else float("nan")
                if len(new_arr):
                    d90 = float(np.quantile(dist[:, new_arr].min(axis=1), 0.90))
                    mean_nn = float(dist[:, new_arr].min(axis=1).mean())
                    dom_sel = np.array([float(np.mean(pool_domain[new_arr] == d)) for d in dom_counts])
                    dom_pool = np.array([dom_counts[d] / len(pool_domain) for d in dom_counts])
                    # KL of selected domain distribution from pool domain distribution
                    dom_kl = float(np.sum(dom_sel * np.log(np.maximum(dom_sel, 1e-12) / dom_pool)))
                    dom_lift_min = float(dom_sel.min() / max(dom_pool.min(), 1e-12))
                else:
                    d90 = mean_nn = dom_kl = dom_lift_min = float("nan")
                curves = payload["curves"]
                vals.append({
                    "seed": int(seed),
                    "aulc_outer_worst_bacc": _aulc_curve(curves, "outer", "balanced_accuracy_worst"),
                    "aulc_outer_mean_bacc": _aulc_curve(curves, "outer", "balanced_accuracy_mean"),
                    "final_outer_worst_bacc": float(curves[-1]["outer"]["balanced_accuracy_worst"]),
                    "final_outer_mean_bacc": float(curves[-1]["outer"]["balanced_accuracy_mean"]),
                    "final_dev_brier_robust": float(curves[-1]["dev"]["brier_robust"]),
                    "final_dev_bacc_worst": float(curves[-1]["dev"]["balanced_accuracy_worst"]),
                    "n_actions": int(len(items) - init_n),
                    "n_unique_new": int(len(new_arr)),
                    "unique_rate": unique_rate,
                    "repeat_rate": repeat_rate,
                    "repeat_cost_share": float(repeat_cost / max(total_cost, 1e-12)),
                    "cost_per_unique": float(total_cost / max(len(new_arr), 1)),
                    "selected_pos_rate": sel_pos,
                    "positive_enrichment": float(sel_pos / max(pool_pos, 1e-12)),
                    "positive_unique_coverage": float(np.sum(pool_labels[new_arr] == 1) / max(np.sum(pool_labels == 1), 1)),
                    "reference_actions": int((chans[init_n:] == 1).sum()),
                    "reference_on_observed": int(ref_obs),
                    "reference_share_on_observed": float(ref_obs / max(int((chans[init_n:] == 1).sum()), 1)),
                    "coverage_q90_cosine_nn": d90,
                    "mean_nn_cosine_distance": mean_nn,
                    "domain_kl_from_pool": dom_kl,
                    "minority_domain_lift": dom_lift_min,
                })
            if not vals:
                continue
            agg = {}
            for k in vals[0]:
                if k == "seed":
                    continue
                arr = np.array([v[k] for v in vals], dtype=float)
                agg[k] = float(np.nanmean(arr))
                agg[k + "_sd"] = float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0
            setting_out[method] = agg
            for v in vals:
                rows.append({"setting": setting, "method": method, **v})
        out["settings"][setting] = setting_out
    if rows:
        keys = [
            "unique_rate", "repeat_rate", "selected_pos_rate", "positive_enrichment",
            "coverage_q90_cosine_nn", "domain_kl_from_pool", "reference_on_observed",
            "cost_per_unique", "aulc_outer_worst_bacc", "final_outer_worst_bacc",
        ]
        corr = {}
        for k in keys[:-1]:
            xs = [r[k] for r in rows if np.isfinite(r[k])]
            ys = [r["aulc_outer_worst_bacc"] for r in rows if np.isfinite(r[k])]
            if len(xs) > 3 and np.std(xs) > 0 and np.std(ys) > 0:
                rho, p = stats.spearmanr(xs, ys)
                corr[k] = {"spearman_rho_vs_aulc": float(rho), "p": float(p), "n": len(xs)}
        out["correlations"] = corr
    return out, rows


def _action_legal(state, item, channel):
    if channel == 0:
        return bool(state.n_cheap[item] < state.ch["max_cheap"])
    return bool(not state.ref_done[item])


def _candidate_eval(base, state, w, item, channel, r0, ev_map):
    before_dev = rp._metrics_for_groups(w, base["dev_groups"], base["lam"])
    before_outer = rp._metrics_for_groups(w, base["outer_groups"], base["lam"])
    x = base["x_pool"][item]
    prev = state.lik[item]
    logits = x @ w
    q = rp._softmax2((logits + rp._safe_log(prev))[None, :])[0]
    probs = q @ (state.ch["cheap"] if channel == 0 else state.ch["reference"])
    trans = state.ch["cheap"] if channel == 0 else state.ch["reference"]
    se = copy.deepcopy(state)
    obs, cost = se.query(item, channel)
    idx = np.flatnonzero(se.has)
    w2 = rp._safe_fit_noisy(base["x_pool"][idx], se.lik[idx], rp.PENALTY, start=w)
    after_dev = rp._metrics_for_groups(w2, base["dev_groups"], base["lam"])
    after_outer = rp._metrics_for_groups(w2, base["outer_groups"], base["lam"])
    # exact RIVA expected-risk-reduction point value under current state
    branches = rp._exact_branches(base["x_pool"], ev_map, item, w, trans, rp.PENALTY)
    risks = [(p, rp._risk_vector(wb, base["dev_groups"])) for p, wb in branches]
    eer_point = rp._point_value("riva", base["lam"], r0, risks)
    # Bayes leverage / expected posterior variance reduction for this candidate outcome
    ha = np.flatnonzero(state.has)
    h_delta = rp._laplace_precision(base["x_pool"][ha], state.lik[ha], w, rp.PENALTY)[1]
    evals, evecs, clipped = rp._delta_eigen(h_delta, rp.HESSIAN_DAMPING)
    xd = x
    pred_variance = 0.0
    for o in np.flatnonzero(probs > 0):
        gain_obs = probs[o] * (1.0 - probs[o])
        pred_variance += float(probs[o]) * gain_obs * float(
            np.sum((evecs.T @ xd) ** 2 / clipped))
    zd = base["z_pool"][item]
    zz = base["z_pool"] / np.maximum(np.linalg.norm(base["z_pool"], axis=1, keepdims=True), 1e-12)
    zdn = zd / max(float(np.linalg.norm(zd)), 1e-12)
    nn_dist = float(np.min(1.0 - zz[ha] @ zdn)) if len(ha) else float("nan")
    return {
        "item": int(item), "channel": int(channel), "cost": float(cost),
        "is_repeat": bool(state.has[item]),
        "n_cheap_before": int(state.n_cheap[item]),
        "ref_done_before": bool(state.ref_done[item]),
        "pool_label": int(base["pool_labels"][item]),
        "pool_domain": int(base["pool_domain"][item]),
        "entropy": float(rp._entropy(np.asarray(probs, dtype=float)[None, :])[0]),
        "margin": float(abs(q[1] - q[0])),
        "p1": float(q[1]),
        "feature_norm": float(np.linalg.norm(zd)),
        "logit_abs": float(abs(x @ w[:, 0] - x @ w[:, 1])),
        "bayes_leverage": pred_variance,
        "nn_cosine_distance_to_selected": nn_dist,
        "riva_eer_point": float(eer_point),
        "eer_per_cost": float(eer_point / max(cost, 1e-12)),
        "realized_obs": int(obs),
        "delta_dev_brier_robust": float(after_dev["brier_robust"] - before_dev["brier_robust"]),
        "delta_dev_bacc_worst": float(after_dev["balanced_accuracy_worst"] - before_dev["balanced_accuracy_worst"]),
        "delta_dev_bacc_mean": float(after_dev["balanced_accuracy_mean"] - before_dev["balanced_accuracy_mean"]),
        "delta_outer_worst_bacc": float(after_outer["balanced_accuracy_worst"] - before_outer["balanced_accuracy_worst"]),
        "delta_outer_mean_bacc": float(after_outer["balanced_accuracy_mean"] - before_outer["balanced_accuracy_mean"]),
        "delta_outer_worst_auroc": float(after_outer["auroc_worst"] - before_outer["auroc_worst"]),
        "outer_positive_recall_after": _positive_recall(
            base["outer_groups"], [rp._softmax2(g["x"] @ w2) for g in base["outer_groups"]]),
    }


def _counterfactual(cfg, res_dir, settings, seeds, methods, budgets_idx=2):
    states_out = []
    summary_rows = []
    for setting in settings:
        for seed in seeds:
            base = _setup(cfg, setting, seed)
            targets = [float(b) for b in base["ds_cfg"]["budgets"]]
            budget = targets[min(budgets_idx, len(targets) - 1)]
            for state_method in methods:
                jp = res_dir / f"{setting}__seed{seed}__{state_method}.json"
                zp = res_dir / f"{setting}__seed{seed}__{state_method}.npz"
                if not (jp.exists() and zp.exists()):
                    continue
                npz = np.load(zp)
                state, used = _replay_state(base, npz, budget)
                w = rp._fit_current(base["x_pool"], state, None)
                r0 = rp._risk_vector(w, base["dev_groups"])
                ev_map = {int(j): state.lik[j].copy() for j in np.flatnonzero(state.has)}
                cur_dev = rp._metrics_for_groups(w, base["dev_groups"], base["lam"])
                cur_outer = rp._metrics_for_groups(w, base["outer_groups"], base["lam"])
                candidates = {}
                for m in methods:
                    mp = res_dir / f"{setting}__seed{seed}__{m}.npz"
                    if not mp.exists():
                        continue
                    mnz = np.load(mp)
                    act = _action_at_budget(mnz, budget)
                    if act is None:
                        continue
                    item, ch = act
                    if not _action_legal(state, item, ch):
                        continue
                    rec = _candidate_eval(base, state, w, item, ch, r0, ev_map)
                    rec["method_whose_action"] = m
                    candidates[m] = rec
                    summary_rows.append({
                        "setting": setting, "seed": int(seed), "state_method": state_method,
                        "action_method": m, "budget": budget, "is_repeat": rec["is_repeat"],
                        "pool_label": rec["pool_label"], "entropy": rec["entropy"],
                        "riva_eer_point": rec["riva_eer_point"],
                        "delta_dev_brier_robust": rec["delta_dev_brier_robust"],
                        "delta_dev_bacc_worst": rec["delta_dev_bacc_worst"],
                        "delta_dev_bacc_mean": rec["delta_dev_bacc_mean"],
                        "delta_outer_worst_bacc": rec["delta_outer_worst_bacc"],
                        "delta_outer_mean_bacc": rec["delta_outer_mean_bacc"],
                        "delta_outer_worst_auroc": rec["delta_outer_worst_auroc"],
                        "bayes_leverage": rec["bayes_leverage"],
                        "nn_cosine_distance_to_selected": rec["nn_cosine_distance_to_selected"],
                    })
                states_out.append({
                    "setting": setting, "seed": int(seed), "state_method": state_method,
                    "budget": budget, "used_actions": int(used),
                    "n_selected": int(state.has.sum()), "n_reference": int(state.ref_done.sum()),
                    "dev": cur_dev, "outer": cur_outer, "candidates": candidates,
                })
    summary = {"by_action_method": {}, "by_state_method": {}, "prediction_quality": {},
               "repeat_vs_new": {}, "swap_tests": {}}
    if summary_rows:
        for m in methods:
            rows = [r for r in summary_rows if r["action_method"] == m]
            if rows:
                summary["by_action_method"][m] = {
                    k: float(np.mean([r[k] for r in rows])) for k in [
                        "delta_dev_brier_robust", "delta_dev_bacc_worst", "delta_outer_worst_bacc",
                        "delta_outer_mean_bacc", "delta_outer_worst_auroc", "entropy",
                        "riva_eer_point", "bayes_leverage"]
                }
        for sm in methods:
            for m in methods:
                rows = [r for r in summary_rows if r["state_method"] == sm and r["action_method"] == m]
                if rows:
                    summary["by_state_method"].setdefault(sm, {})[m] = {
                        "mean_delta_outer_worst_bacc": float(np.mean([r["delta_outer_worst_bacc"] for r in rows])),
                        "mean_delta_dev_brier_robust": float(np.mean([r["delta_dev_brier_robust"] for r in rows])),
                        "n": len(rows),
                    }
        for label, cond in (("repeat", lambda r: r["is_repeat"]), ("new", lambda r: not r["is_repeat"])):
            rows = [r for r in summary_rows if cond(r)]
            if rows:
                summary["repeat_vs_new"][label] = {
                    "n": len(rows),
                    "mean_delta_outer_worst_bacc": float(np.mean([r["delta_outer_worst_bacc"] for r in rows])),
                    "mean_delta_dev_brier_robust": float(np.mean([r["delta_dev_brier_robust"] for r in rows])),
                    "mean_entropy": float(np.mean([r["entropy"] for r in rows])),
                    "mean_riva_eer_point": float(np.mean([r["riva_eer_point"] for r in rows])),
                }
        for pred in ("riva_eer_point", "entropy", "bayes_leverage"):
            xs = [r[pred] for r in summary_rows]
            for target in ("delta_dev_brier_robust", "delta_outer_worst_bacc"):
                ys = [r[target] for r in summary_rows]
                if np.std(xs) > 0 and np.std(ys) > 0:
                    rho, p = stats.spearmanr(xs, ys)
                    summary["prediction_quality"][f"{pred}__{target}"] = {
                        "spearman_rho": float(rho), "p": float(p), "n": len(xs)}
        # paired swap test: RIVA-L state, action RIVA-L vs Entropy/BADGE/Robust EER
        by_state = {}
        for r in summary_rows:
            by_state.setdefault((r["setting"], r["seed"], r["state_method"], r["budget"]), {})[r["action_method"]] = r
        for other in ("entropy", "badge", "robust_eer"):
            diffs_out, diffs_dev = [], []
            for (setting, seed, sm, b), d in by_state.items():
                if sm != "riva_lap" or "riva_lap" not in d or other not in d:
                    continue
                diffs_out.append(d["riva_lap"]["delta_outer_worst_bacc"] - d[other]["delta_outer_worst_bacc"])
                diffs_dev.append(d["riva_lap"]["delta_dev_brier_robust"] - d[other]["delta_dev_brier_robust"])
            if diffs_out:
                summary["swap_tests"][f"riva_lap_vs_{other}"] = {
                    "n_states": len(diffs_out),
                    "mean_delta_outer_worst_bacc_riva_minus_other": float(np.mean(diffs_out)),
                    "mean_delta_dev_brier_riva_minus_other": float(np.mean(diffs_dev)),
                    "riva_lap_better_outer": int(np.sum(np.array(diffs_out) > 0)),
                    "riva_lap_better_dev_brier": int(np.sum(np.array(diffs_dev) < 0)),
                }
    return summary, states_out, summary_rows


def _write_csv(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/riva_pathology.json")
    ap.add_argument("--out", default="docs/evidence/riva_counterfactual.json")
    ap.add_argument("--csv-dir", default="paper/tables")
    ap.add_argument("--seeds", nargs="*", type=int, default=list(range(10)))
    ap.add_argument("--cf-seeds", nargs="*", type=int, default=[0, 1])
    ap.add_argument("--settings", nargs="*", default=None)
    ap.add_argument("--cf-settings", nargs="*", default=COUNTERFACTUAL_SETTINGS)
    ap.add_argument("--methods", nargs="*", default=DEFAULT_METHODS)
    ap.add_argument("--cf-methods", nargs="*",
                    default=["riva_lap", "riva_cbpi", "entropy", "badge", "robust_eer"])
    ap.add_argument("--budget-index", type=int, default=2)
    args = ap.parse_args()
    cfg = json.load(open(args.config))
    res_dir = rp.work_dir(cfg) / "results"
    settings = args.settings or _all_settings(cfg, res_dir)
    mech, mech_rows = _mechanism_stats(cfg, res_dir, settings, args.methods, args.seeds)
    cf_summary, cf_states, cf_rows = _counterfactual(
        cfg, res_dir, args.cf_settings, args.cf_seeds, args.cf_methods, args.budget_index)
    payload = {
        "config": {
            "settings": settings, "methods": args.methods, "seeds": args.seeds,
            "cf_settings": args.cf_settings, "cf_seeds": args.cf_seeds,
            "cf_methods": args.cf_methods, "budget_index": args.budget_index,
        },
        "mechanism": mech,
        "counterfactual_summary": cf_summary,
        "counterfactual_states": cf_states,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(payload, f, indent=1)
    csv_dir = Path(args.csv_dir)
    _write_csv(csv_dir / "riva_counterfactual_mechanism.csv", mech_rows)
    _write_csv(csv_dir / "riva_counterfactual_candidates.csv", cf_rows)
    print(json.dumps({"mechanism_settings": len(mech["settings"]),
                      "counterfactual_states": len(cf_states),
                      "candidate_rows": len(cf_rows),
                      "out": str(out)}, indent=1))


if __name__ == "__main__":
    main()
