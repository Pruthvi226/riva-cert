#!/usr/bin/env python
"""Phase 4 Stage 1: regime decomposition of the Phase 3 tie (zero GPU hours).

Reads the saved pathology acquisition artifacts (never modifies them), replays
each run to verify the saved model checkpoint metrics, and disaggregates the
riva_br_cheap vs Entropy / BADGE contrast along four axes:

  1. multi-hospital (CAMELYON17) vs single-domain (PCam, MHIST);
  2. budget horizon: early (first 20% of the acquisition budget range),
     mid (20-60%) and late (60-100%) AULC;
  3. class-conditional behaviour: per-domain minority-class recall,
     worst-domain balanced accuracy and worst-domain Brier score;
  4. channel / cost structure: clean uniform-cost channels vs noisy or
     vote-based channels, and realized repeat / reference spending.

Outputs docs/evidence/riva_phase4_stage1.json and prints summary tables.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_riva_pathology as rp  # noqa: E402

PATHOLOGY_SETTINGS = {
    "camelyon17__phikon": {"regime": "multi_hospital", "channel": "synthetic"},
    "camelyon17__dinov2": {"regime": "multi_hospital", "channel": "synthetic"},
    "camelyon17_expanded__dinov2": {"regime": "multi_hospital", "channel": "synthetic"},
    "pcam__dinov2": {"regime": "single_domain", "channel": "clean"},
    "pcam__phikon": {"regime": "single_domain", "channel": "clean"},
    "pcam_expanded__dinov2": {"regime": "single_domain", "channel": "clean"},
    "mhist__phikon": {"regime": "single_domain", "channel": "mhist_votes"},
    "mhist__dinov2": {"regime": "single_domain", "channel": "mhist_votes"},
}
TRACKED_METHODS = [
    "riva_br_cheap", "entropy", "badge", "active_lab", "epig", "bait",
    "bald_laplace", "robust_eer", "coreset", "margin", "random",
    "riva", "riva_lap",
]
REPLAY_METHODS = ["riva_br_cheap", "entropy", "badge", "active_lab", "riva_lap", "riva"]
CONTRAST_BASELINES = ["entropy", "badge", "active_lab", "epig", "bait", "bald_laplace",
                      "robust_eer", "coreset", "margin", "random", "riva", "riva_lap"]


def _trapz(y, x):
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(np.asarray(y, dtype=float), np.asarray(x, dtype=float)))


def _aulc_curve(curves, section, key):
    xs = np.array([float(c["budget"]) for c in curves], dtype=float)
    ys = np.array([float(c[section][key]) for c in curves], dtype=float)
    if len(xs) < 2 or xs[-1] <= xs[0]:
        return float("nan")
    return _trapz(ys, xs) / (xs[-1] - xs[0])


def _slice_curve(xs, ys):
    """AULC (mean value) over the interval [xs[0], xs[-1]] with linear interpolation."""
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if xs[-1] <= xs[0]:
        return float(ys[0])
    return _trapz(ys, xs) / (xs[-1] - xs[0])


def _interp_curve(xs, ys, lo, hi):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    grid = sorted(set([lo] + [float(x) for x in xs if lo < x < hi] + [hi]))
    gy = np.interp(grid, xs, ys)
    return grid, gy


def _horizon_boundaries(targets):
    lo, hi = float(targets[0]), float(targets[-1])
    span = hi - lo
    return lo + 0.2 * span, lo + 0.6 * span


def _paired_summary(diffs):
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "sd": float("nan"), "ci95": [float("nan")] * 2,
                "p": float("nan"), "wins": 0}
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=1)) if n > 1 else 0.0
    se = sd / np.sqrt(n) if n > 1 else float("nan")
    tcrit = float(stats.t.ppf(0.975, n - 1)) if n > 1 else float("nan")
    p = float(stats.ttest_1samp(d, 0.0).pvalue) if n > 1 and sd > 0 else float("nan")
    return {"n": int(n), "mean": mean, "sd": sd,
            "ci95": [mean - tcrit * se, mean + tcrit * se],
            "p": p, "wins": int(np.sum(d > 0))}


def _setting_setup(cfg, setting):
    name, encoder = setting.split("__")
    wd = rp.work_dir(cfg)
    man = dict(np.load(wd / "data" / name / "manifest.npz", allow_pickle=True))
    z_all = rp._load_experiment_features(cfg, name, encoder, man)
    x_all = np.column_stack([z_all, np.ones(len(z_all))])
    channel = rp._channel_info(cfg, name, man)
    pool_global = np.flatnonzero(man["role"] == 0)
    x_pool = x_all[pool_global]
    domains = rp._prepare_domains(cfg, name, man, x_all)
    return {"man": man, "x_pool": x_pool, "outer_groups": domains["outer"],
            "channel": channel, "lam": float(cfg["features"].get("lambda_worst", 1.0))}


def _replay_class_conditional(cfg, setting, seed, method, res_dir, setup):
    """Replay one saved run and recompute per-domain class-conditional metrics."""
    name, encoder = setting.split("__")
    x_pool = setup["x_pool"]
    outer_groups = setup["outer_groups"]
    channel = setup["channel"]
    man = setup["man"]
    lam = setup["lam"]
    oracle = rp._Oracle(man, channel, seed)
    payload = json.load(open(res_dir / f"{setting}__seed{seed}__{method}.json"))
    npz = np.load(res_dir / f"{setting}__seed{seed}__{method}.npz")
    targets = [float(b) for b in cfg["datasets"][name]["budgets"]]
    state = rp._State(channel, oracle, len(x_pool))
    spent = 0.0
    ti = 0
    rows = []

    def _snapshot(tidx):
        w = rp._fit_current(x_pool, state, None)
        saved = payload["curves"][tidx]["outer"]["per_domain"]
        max_diff = 0.0
        per_dom = {}
        for g in outer_groups:
            probs = rp._softmax2(g["x"] @ w)
            y = g["y"].astype(int)
            yhat = (probs[:, 1] >= 0.5).astype(int)
            recalls = {}
            for c in (0, 1):
                mask = y == c
                recalls[str(c)] = float(np.mean(yhat[mask] == c)) if mask.any() else float("nan")
            counts = {str(c): int(np.sum(y == c)) for c in (0, 1)}
            minority = 1 if counts["1"] < counts["0"] else 0
            ba = float(np.nanmean([recalls["0"], recalls["1"]]))
            brier = rp._norm_brier(probs, y)
            dkey = str(g["domain"])
            if dkey in saved:
                max_diff = max(max_diff, abs(brier - float(saved[dkey]["brier"])))
            per_dom[dkey] = {
                "n": int(len(y)), "prevalence_pos": float(np.mean(y)),
                "balanced_accuracy": ba, "brier": brier,
                "recall_pos": recalls["1"], "recall_neg": recalls["0"],
                "minority_class": int(minority),
                "minority_recall": recalls[str(minority)],
                "majority_recall": recalls[str(1 - minority)],
            }
        systems = lambda key: float(np.nanmean([per_dom[d][key] for d in per_dom]))
        worst = lambda key: float(np.nanmin([per_dom[d][key] for d in per_dom]))
        rows.append({
            "budget": targets[tidx],
            "max_brier_replay_diff": float(max_diff),
            "per_domain": per_dom,
            "worst_domain_balanced_accuracy": worst("balanced_accuracy"),
            "mean_domain_balanced_accuracy": systems("balanced_accuracy"),
            "worst_domain_brier": float(np.nanmax([per_dom[d]["brier"] for d in per_dom])),
            "worst_domain_minority_recall": worst("minority_recall"),
            "mean_domain_minority_recall": systems("minority_recall"),
            "mean_domain_majority_recall": systems("majority_recall"),
        })

    for t in range(len(npz["acq_items"])):
        item = int(npz["acq_items"][t])
        chn = int(npz["acq_channels"][t])
        obs, cost = state.query(item, chn)
        if int(obs) != int(npz["acq_obs"][t]):
            raise RuntimeError(f"replay observation mismatch {setting} seed{seed} {method}")
        spent += cost
        while ti < len(targets) and spent >= targets[ti] - 1e-9:
            _snapshot(ti)
            ti += 1
            if ti >= len(targets):
                break
        if ti >= len(targets):
            break
    return rows


def _snapshot_metrics(w, outer_groups, saved):
    max_diff = 0.0
    per_dom = {}
    for g in outer_groups:
        probs = rp._softmax2(g["x"] @ w)
        y = g["y"].astype(int)
        yhat = (probs[:, 1] >= 0.5).astype(int)
        recalls = {}
        for c in (0, 1):
            mask = y == c
            recalls[str(c)] = float(np.mean(yhat[mask] == c)) if mask.any() else float("nan")
        counts = {str(c): int(np.sum(y == c)) for c in (0, 1)}
        minority = 1 if counts["1"] < counts["0"] else 0
        ba = float(np.nanmean([recalls["0"], recalls["1"]]))
        brier = rp._norm_brier(probs, y)
        dkey = str(g["domain"])
        if saved is not None and dkey in saved:
            max_diff = max(max_diff, abs(brier - float(saved[dkey]["brier"])))
        per_dom[dkey] = {
            "n": int(len(y)), "prevalence_pos": float(np.mean(y)),
            "balanced_accuracy": ba, "brier": brier,
            "recall_pos": recalls["1"], "recall_neg": recalls["0"],
            "minority_class": int(minority),
            "minority_recall": recalls[str(minority)],
            "majority_recall": recalls[str(1 - minority)],
        }
    mean = lambda key: float(np.nanmean([per_dom[d][key] for d in per_dom]))
    worst = lambda key: float(np.nanmin([per_dom[d][key] for d in per_dom]))
    return {
        "max_brier_replay_diff": float(max_diff),
        "per_domain": per_dom,
        "worst_domain_balanced_accuracy": worst("balanced_accuracy"),
        "mean_domain_balanced_accuracy": mean("balanced_accuracy"),
        "worst_domain_brier": float(np.nanmax([per_dom[d]["brier"] for d in per_dom])),
        "worst_domain_minority_recall": worst("minority_recall"),
        "mean_domain_minority_recall": mean("minority_recall"),
        "mean_domain_majority_recall": mean("majority_recall"),
    }


def _replay_warm_class_conditional(cfg, setting, seed, method, res_dir, setup):
    """Exact warm-start replay mirroring the runner's fit chain (used when fresh refit
    found a different local optimum)."""
    name, _ = setting.split("__")
    x_pool = setup["x_pool"]
    outer_groups = setup["outer_groups"]
    channel = setup["channel"]
    man = setup["man"]
    oracle = rp._Oracle(man, channel, seed)
    payload = json.load(open(res_dir / f"{setting}__seed{seed}__{method}.json"))
    npz = np.load(res_dir / f"{setting}__seed{seed}__{method}.npz")
    targets = [float(b) for b in cfg["datasets"][name]["budgets"]]
    state = rp._State(channel, oracle, len(x_pool))
    initial = payload["initial_items"]
    n_initial = len(initial)
    spent = 0.0
    for i in initial:
        _, cost = state.query(int(i), 0)
        spent += cost
    w = rp._fit_current(x_pool, state, None)
    ti = 0
    step = n_initial
    rows = []
    while ti < len(targets):
        if abs(spent - targets[ti]) < 1e-9:
            saved = payload["curves"][ti]["outer"]["per_domain"]
            snap = _snapshot_metrics(w, outer_groups, saved)
            snap["budget"] = targets[ti]
            rows.append(snap)
            ti += 1
            if ti >= len(targets):
                break
        if step >= len(npz["acq_items"]):
            raise RuntimeError("replay ran out of actions")
        item = int(npz["acq_items"][step])
        chn = int(npz["acq_channels"][step])
        obs, cost = state.query(item, chn)
        if int(obs) != int(npz["acq_obs"][step]):
            raise RuntimeError(f"warm replay observation mismatch {setting} seed{seed} {method}")
        spent += cost
        step += 1
        w = rp._fit_current(x_pool, state, w)
    return rows


def _channel_stats(npz, n_initial):
    items = npz["acq_items"]
    chans = npz["acq_channels"].astype(int)
    costs = npz["acq_costs"].astype(float)
    seen = set(int(i) for i in items[:n_initial])
    n_new, n_repeat, repeat_cost, ref_count, total_cost = 0, 0, 0.0, 0, 0.0
    for t in range(n_initial, len(items)):
        it = int(items[t])
        c = float(costs[t])
        total_cost += c
        if it in seen:
            n_repeat += 1
            repeat_cost += c
        else:
            n_new += 1
            seen.add(it)
        if chans[t] == 1:
            ref_count += 1
    n_actions = max(len(items) - n_initial, 1)
    ref_cost = float(np.sum(costs[n_initial:][chans[n_initial:] == 1]))
    return {
        "n_actions": int(n_actions),
        "unique_rate": float(n_new / n_actions),
        "repeat_rate": float(n_repeat / n_actions),
        "repeat_cost_share": float(repeat_cost / max(total_cost, 1e-12)),
        "reference_action_share": float(ref_count / n_actions),
        "reference_cost_share": float(ref_cost / max(total_cost, 1e-12)),
        "mean_action_cost": float(np.mean(costs[n_initial:])) if n_actions else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/riva_pathology.json")
    ap.add_argument("--out", default="docs/evidence/riva_phase4_stage1.json")
    args = ap.parse_args()
    cfg = rp.load_config(args.config)
    res_dir = rp.work_dir(cfg) / "results"
    seeds = sorted(int(s) for s in cfg["seeds"])

    per_setting = {}
    cells = []
    # Cache setup per setting (PCA is the expensive part) while replaying.
    for setting, meta in PATHOLOGY_SETTINGS.items():
        name, encoder = setting.split("__")
        targets = [float(b) for b in cfg["datasets"][name]["budgets"]]
        b1, b2 = _horizon_boundaries(targets)
        per_setting[setting] = {"meta": meta, "budgets": targets,
                                "horizon_boundaries": [b1, b2], "methods": {}}
        curves_by_method = {}
        for method in TRACKED_METHODS:
            rows = []
            for seed in seeds:
                jp = res_dir / f"{setting}__seed{seed}__{method}.json"
                zp = res_dir / f"{setting}__seed{seed}__{method}.npz"
                if not (jp.exists() and zp.exists()):
                    continue
                payload = json.load(open(jp))
                npz = np.load(zp)
                curves = payload["curves"]
                xs = np.array([float(c["budget"]) for c in curves])
                worst_ba = np.array([float(c["outer"]["balanced_accuracy_worst"]) for c in curves])
                mean_ba = np.array([float(c["outer"]["balanced_accuracy_mean"]) for c in curves])
                worst_brier = np.array([float(c["outer"]["brier_worst"]) for c in curves])
                rec = {
                    "seed": int(seed),
                    "aulc_outer_worst_bacc": _aulc_curve(curves, "outer", "balanced_accuracy_worst"),
                    "aulc_outer_mean_bacc": _aulc_curve(curves, "outer", "balanced_accuracy_mean"),
                    "aulc_outer_worst_brier": _aulc_curve(curves, "outer", "brier_worst"),
                    "aulc_outer_auroc_worst": _aulc_curve(curves, "outer", "auroc_worst"),
                    "final_outer_worst_bacc": float(worst_ba[-1]),
                    "final_outer_mean_bacc": float(mean_ba[-1]),
                    "final_outer_worst_brier": float(worst_brier[-1]),
                    "channel_stats": _channel_stats(npz, len(payload["initial_items"])),
                }
                for label, lo, hi in (("early", targets[0], b1),
                                      ("mid", b1, b2),
                                      ("late", b2, targets[-1])):
                    gx, gy = _interp_curve(xs, worst_ba, lo, hi)
                    rec[f"aulc_{label}_worst_bacc"] = _slice_curve(gx, gy)
                    gx, gy = _interp_curve(xs, mean_ba, lo, hi)
                    rec[f"aulc_{label}_mean_bacc"] = _slice_curve(gx, gy)
                    gx, gy = _interp_curve(xs, worst_brier, lo, hi)
                    rec[f"aulc_{label}_worst_brier"] = _slice_curve(gx, gy)
                rows.append(rec)
            curves_by_method[method] = rows
        # Replay the class-conditional metrics for the key methods.
        setup = None
        need_replay = [m for m in REPLAY_METHODS if m in curves_by_method]
        if need_replay:
            setup = _setting_setup(cfg, setting)
        for method in need_replay:
            for seed in seeds:
                jp = res_dir / f"{setting}__seed{seed}__{method}.json"
                if not jp.exists():
                    continue
                snap = _replay_class_conditional(cfg, setting, seed, method, res_dir, setup)
                replay_mode = "fresh"
                if max(s["max_brier_replay_diff"] for s in snap) > 1e-4:
                    snap = _replay_warm_class_conditional(cfg, setting, seed, method,
                                                          res_dir, setup)
                    replay_mode = "warm"
                xs = np.array([s["budget"] for s in snap])
                cc = {
                    "replay_mode": replay_mode,
                    "max_brier_replay_diff": float(max(s["max_brier_replay_diff"] for s in snap)),
                    "aulc_worst_brier": _slice_curve(xs, [s["worst_domain_brier"] for s in snap]),
                    "aulc_worst_minority_recall": _slice_curve(
                        xs, [s["worst_domain_minority_recall"] for s in snap]),
                    "aulc_mean_minority_recall": _slice_curve(
                        xs, [s["mean_domain_minority_recall"] for s in snap]),
                    "aulc_mean_majority_recall": _slice_curve(
                        xs, [s["mean_domain_majority_recall"] for s in snap]),
                    "final_worst_domain_brier": float(snap[-1]["worst_domain_brier"]),
                    "final_worst_domain_balanced_accuracy": float(
                        snap[-1]["worst_domain_balanced_accuracy"]),
                    "final_worst_domain_minority_recall": float(
                        snap[-1]["worst_domain_minority_recall"]),
                    "final_mean_domain_minority_recall": float(
                        snap[-1]["mean_domain_minority_recall"]),
                    "final_per_domain": snap[-1]["per_domain"],
                    "per_budget": snap,
                }
                for rec in curves_by_method[method]:
                    if rec["seed"] == seed:
                        rec["class_conditional"] = cc
        for method, rows in curves_by_method.items():
            if not rows:
                continue
            agg = {}
            keys = [k for k in rows[0] if k not in ("seed", "channel_stats", "class_conditional")]
            for k in keys:
                arr = np.array([r[k] for r in rows], dtype=float)
                agg[k] = {"mean": float(np.nanmean(arr)),
                          "sd": float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0}
            if "channel_stats" in rows[0]:
                cs = {}
                for k in rows[0]["channel_stats"]:
                    arr = np.array([r["channel_stats"][k] for r in rows], dtype=float)
                    cs[k] = {"mean": float(np.nanmean(arr)),
                             "sd": float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0}
                agg["channel_stats"] = cs
            if "class_conditional" in rows[0] and rows[0].get("class_conditional"):
                cc_keys = ["max_brier_replay_diff", "aulc_worst_brier",
                           "aulc_worst_minority_recall", "aulc_mean_minority_recall",
                           "aulc_mean_majority_recall", "final_worst_domain_brier",
                           "final_worst_domain_balanced_accuracy",
                           "final_worst_domain_minority_recall",
                           "final_mean_domain_minority_recall"]
                cc_agg = {}
                for k in cc_keys:
                    arr = np.array([r["class_conditional"][k] for r in rows
                                    if r.get("class_conditional")], dtype=float)
                    cc_agg[k] = {"mean": float(np.nanmean(arr)),
                                 "sd": float(np.nanstd(arr, ddof=1)) if len(arr) > 1 else 0.0}
                agg["class_conditional"] = cc_agg
                agg["max_brier_replay_diff"] = cc_agg["max_brier_replay_diff"]["mean"]
                agg["warm_replay_count"] = int(sum(
                    1 for r in rows if r.get("class_conditional", {}).get("replay_mode") == "warm"))
            per_setting[setting]["methods"][method] = agg
            for r in rows:
                cells.append({"setting": setting, "method": method, **r})

    # Paired contrasts: riva_br_cheap minus each baseline, paired by seed.
    index = {}
    for c in cells:
        index[(c["setting"], c["method"], c["seed"])] = c
    paired = {}
    for baseline in CONTRAST_BASELINES:
        entry = {"by_setting": {}, "by_regime": {}, "by_channel_kind": {},
                 "by_slice": {}, "pooled": {}}
        all_diffs, regime_diffs, chan_diffs = [], {}, {}
        slice_diffs = {"early": [], "mid": [], "late": []}
        for setting, meta in PATHOLOGY_SETTINGS.items():
            diffs = []
            for seed in seeds:
                a = index.get((setting, "riva_br_cheap", seed))
                b = index.get((setting, baseline, seed))
                if a and b:
                    diffs.append(float(a["aulc_outer_worst_bacc"]
                                       - b["aulc_outer_worst_bacc"]))
            if diffs:
                entry["by_setting"][setting] = _paired_summary(diffs)
                all_diffs.extend(diffs)
                regime_diffs.setdefault(meta["regime"], []).extend(diffs)
                chan_diffs.setdefault(meta["channel"], []).extend(diffs)
                for label in ("early", "mid", "late"):
                    sdiff = []
                    for seed in seeds:
                        a = index.get((setting, "riva_br_cheap", seed))
                        b = index.get((setting, baseline, seed))
                        if a and b:
                            sdiff.append(float(a[f"aulc_{label}_worst_bacc"]
                                               - b[f"aulc_{label}_worst_bacc"]))
                    slice_diffs[label].extend(sdiff)
        entry["pooled"] = _paired_summary(all_diffs)
        entry["by_regime"] = {k: _paired_summary(v) for k, v in regime_diffs.items()}
        entry["by_channel_kind"] = {k: _paired_summary(v) for k, v in chan_diffs.items()}
        entry["by_slice"] = {k: _paired_summary(v) for k, v in slice_diffs.items()}
        paired[baseline] = entry

    # Ranking of riva_br_cheap among the tracked methods per setting (mean AULC).
    rankings = {}
    for setting in PATHOLOGY_SETTINGS:
        means = {}
        for m, agg in per_setting[setting]["methods"].items():
            if "aulc_outer_worst_bacc" in agg:
                means[m] = agg["aulc_outer_worst_bacc"]["mean"]
        order = sorted(means, key=lambda m: -means[m])
        rankings[setting] = {
            "order": order,
            "riva_br_cheap_rank": order.index("riva_br_cheap") + 1 if "riva_br_cheap" in order else None,
            "n_methods": len(order),
            "means": means,
        }

    out = {
        "reference_method": "riva_br_cheap",
        "tracked_methods": TRACKED_METHODS,
        "replay_methods": REPLAY_METHODS,
        "settings": per_setting,
        "paired_contrasts": paired,
        "rankings": rankings,
        "cells": cells,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)

    # Console summary.
    print(f"wrote {out_path}")
    print("\nPer-setting AULC worst-domain balanced accuracy (mean over seeds):")
    header = f"{'setting':30s}" + "".join(f"{m[:11]:>12s}" for m in ["riva_br_cheap", "entropy", "badge", "riva_lap", "riva"])
    print(header)
    for setting in PATHOLOGY_SETTINGS:
        ms = per_setting[setting]["methods"]
        row = f"{setting:30s}"
        for m in ["riva_br_cheap", "entropy", "badge", "riva_lap", "riva"]:
            if m in ms:
                row += f"{ms[m]['aulc_outer_worst_bacc']['mean']:12.4f}"
            else:
                row += f"{'--':>12s}"
        print(row)
    print("\nPaired contrast riva_br_cheap - baseline (worst-domain balanced-accuracy AULC):")
    for baseline in CONTRAST_BASELINES:
        p = paired[baseline]
        print(f"{baseline:14s} pooled {p['pooled']['mean']:+.4f} "
              f"[{p['pooled']['ci95'][0]:+.4f}, {p['pooled']['ci95'][1]:+.4f}] p={p['pooled']['p']:.4f} "
              f"| multi {p['by_regime'].get('multi_hospital', {}).get('mean', float('nan')):+.4f} "
              f"| single {p['by_regime'].get('single_domain', {}).get('mean', float('nan')):+.4f}"
              f" | early {p['by_slice']['early']['mean']:+.4f} mid {p['by_slice']['mid']['mean']:+.4f} "
              f"late {p['by_slice']['late']['mean']:+.4f}")
    print("\nChannel/cost structure (mean over seeds, riva_br_cheap vs entropy vs badge):")
    for setting in PATHOLOGY_SETTINGS:
        ms = per_setting[setting]["methods"]
        parts = [f"{setting:28s}"]
        for m in ("riva_br_cheap", "entropy", "badge"):
            cs = ms.get(m, {}).get("channel_stats", {})
            if cs:
                parts.append(f"{m[:3]}: uniq={cs['unique_rate']['mean']:.2f} "
                             f"repcost={cs['repeat_cost_share']['mean']:.2f} "
                             f"refcost={cs['reference_cost_share']['mean']:.2f}")
        print(" | ".join(parts))


if __name__ == "__main__":
    main()
