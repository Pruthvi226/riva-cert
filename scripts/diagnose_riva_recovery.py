#!/usr/bin/env python
"""Stage 0-2 verification and failure-attribution diagnostics for RIVA pathology results.

Reads the saved experiment artifacts (never re-runs training for the artifact audit) and
replays a small number of RIVA decisions to measure the one-step expected-error-reduction
signal directly. Writes docs/evidence/riva_recovery_diagnostics.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_riva_pathology as R  # noqa: E402

PATHOLOGY = ("camelyon17", "camelyon17_expanded", "mhist", "pcam", "pcam_expanded")
CIFAR = ("cifar10n", "cifar10n_expanded")


def _trapz(y, x):
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(np.asarray(y, dtype=float), np.asarray(x, dtype=float)))


def _audit_metrics(cfg):
    wd = R.work_dir(cfg)
    res_dir = wd / "results"
    exp = R._load_results(res_dir)
    summary_path = res_dir / "summary.json"
    summary = json.load(open(summary_path)) if summary_path.exists() else {}

    settings = {}
    mismatches = []
    for setting, agg in summary.get("experiment", {}).items():
        name, enc = setting.split("__", 1)
        for method, md in agg.items():
            if method in ("paired_contrasts_vs_riva",) or not isinstance(md, dict):
                continue
            aulc = md.get("aulc", {}).get("aulc_outer_balanced_accuracy_worst")
            if not aulc:
                continue
            recomputed = []
            for seed_str, reported in aulc.get("per_seed", {}).items():
                seed = int(seed_str)
                payload = exp.get((name, enc, method, seed))
                if payload is None:
                    mismatches.append({"setting": setting, "method": method, "seed": seed,
                                       "issue": "missing result payload"})
                    continue
                curves = payload["curves"]
                xs = [float(c["budget"]) for c in curves]
                ys = [float(c["outer"]["balanced_accuracy_worst"]) for c in curves]
                val = _trapz(ys, xs) / (xs[-1] - xs[0])
                recomputed.append(val)
                if abs(val - float(reported)) > 1e-6:
                    mismatches.append({"setting": setting, "method": method, "seed": seed,
                                       "reported": reported, "recomputed": val})
            if recomputed:
                settings.setdefault(setting, {})[method] = float(np.mean(recomputed))

    # Ranks and headline checks
    ranks = {}
    for setting, methods in settings.items():
        for m, v in methods.items():
            ranks.setdefault(m, {})[setting] = 1 + sum(1 for other in methods.values()
                                                       if other > v + 1e-12)

    def _headline(adict):
        out = {}
        for label, subset in (("all", [s for s in adict if s.split("__")[0] in PATHOLOGY + CIFAR]),
                              ("pathology", [s for s in adict if s.split("__")[0] in PATHOLOGY])):
            subset = [s for s in subset if "riva" in adict[s]]
            common = None
            for s in subset:
                common = set(adict[s]) if common is None else common & set(adict[s])
            common = sorted(common or [])
            riva_wins = 0
            riva_ranks = []
            riva_ranks_common = []
            n_methods = set()
            for s in subset:
                methods = adict[s]
                n_methods.add(len(methods))
                best = max(methods.values())
                if methods["riva"] >= best - 1e-12:
                    riva_wins += 1
                riva_ranks.append(1 + sum(1 for o in methods.values()
                                          if o > methods["riva"] + 1e-12))
                riva_ranks_common.append(1 + sum(1 for k in common
                                                 if methods[k] > methods["riva"] + 1e-12))
            out[label] = {
                "settings": len(riva_ranks),
                "riva_first": riva_wins,
                "mean_rank": float(np.mean(riva_ranks)) if riva_ranks else None,
                "mean_rank_common_methods": float(np.mean(riva_ranks_common)) if riva_ranks_common else None,
                "common_methods": common,
                "methods_per_setting": sorted(n_methods),
            }
        return out

    # dl_mlp settings
    dlp = {}
    for setting, agg in summary.get("dl_mlp", {}).items():
        for method, md in agg.items():
            if not isinstance(md, dict) or "aulc" not in md:
                continue
            a = md["aulc"]["aulc_outer_balanced_accuracy_worst"]
            dlp.setdefault(setting, {})[method] = float(a["mean"])

    # Certificate aggregate
    cert = summary.get("certificate", {})
    riva_cert = {k: v for k, v in cert.items() if k.endswith("__riva")}
    cert_tot = {
        "riva_certified_steps": int(sum(v.get("certified_steps", 0) for v in riva_cert.values())),
        "riva_fallback_steps": int(sum(v.get("fallback_steps", 0) for v in riva_cert.values())),
        "riva_settings": len(riva_cert),
    }
    all_cert = {k: v for k, v in cert.items() if "certified_steps" in v}
    cert_tot["all_certified_steps"] = int(sum(v["certified_steps"] for v in all_cert.values()))
    cert_tot["all_fallback_steps"] = int(sum(v["fallback_steps"] for v in all_cert.values()))

    # RIVA vs robust_eer paired gap
    riva_vs_eer = []
    for setting in settings:
        if "riva" in settings[setting] and "robust_eer" in settings[setting]:
            riva_vs_eer.append({
                "setting": setting,
                "riva": settings[setting]["riva"],
                "robust_eer": settings[setting]["robust_eer"],
                "diff": settings[setting]["riva"] - settings[setting]["robust_eer"],
            })

    # Key numbers requested for verification
    def _val(setting, method):
        return settings.get(setting, {}).get(method)

    checks = {
        "riva_aulc_camelyon17_expanded_dinov2": _val("camelyon17_expanded__dinov2", "riva"),
        "entropy_aulc_camelyon17_expanded_dinov2": _val("camelyon17_expanded__dinov2", "entropy"),
        "riva_aulc_pcam_expanded_dinov2": _val("pcam_expanded__dinov2", "riva"),
        "entropy_aulc_pcam_expanded_dinov2": _val("pcam_expanded__dinov2", "entropy"),
        "riva_vs_robust_eer": riva_vs_eer,
        "headline_acquisition": _headline(settings),
        "headline_dl_mlp": _headline(dlp),
        "certificate_totals": cert_tot,
        "aulc_recompute_mismatches": mismatches,
    }

    # Action-level diagnostics from saved NPZ files
    action_stats = {}
    npz_files = sorted(res_dir.glob("*__seed*__*.npz"))
    for p in npz_files:
        payload_path = p.with_suffix(".json")
        if not payload_path.exists():
            continue
        payload = json.load(open(payload_path))
        name, enc, method = payload["dataset"], payload["encoder"], payload["method"]
        if name not in PATHOLOGY:
            continue
        z = np.load(p)
        if "acq_items" not in z:
            continue
        items = z["acq_items"]
        chans = z["acq_channels"]
        costs = z["acq_costs"]
        seen = set()
        repeats = 0
        redundant = 0
        n = len(items)
        channel = R._channel_info(cfg, name, dict(np.load(R.work_dir(cfg) / "data" / name / "manifest.npz",
                                                         allow_pickle=True)))
        clean = channel["kind"] == "clean"
        for it, ch, c in zip(items.tolist(), chans.tolist(), costs.tolist()):
            if it in seen:
                repeats += 1
            if ch == 1 and clean and it in seen:
                redundant += 1
            seen.add(it)
        key = f"{name}__{enc}"
        rec = action_stats.setdefault(key, {}).setdefault(method, {
            "actions": 0, "unique_items": 0, "repeats": 0, "reference": 0,
            "redundant_reference": 0, "cost": 0.0, "runs": 0,
        })
        rec["actions"] += n
        rec["unique_items"] += len(seen)
        rec["repeats"] += repeats
        rec["reference"] += int((chans == 1).sum())
        rec["redundant_reference"] += redundant
        rec["cost"] += float(np.sum(costs))
        rec["runs"] += 1
    for setting, methods in action_stats.items():
        for m, rec in methods.items():
            runs = max(rec["runs"], 1)
            rec["repeat_rate"] = rec["repeats"] / max(rec["actions"], 1)
            rec["reference_rate"] = rec["reference"] / max(rec["actions"], 1)
            rec["redundant_reference_rate"] = rec["redundant_reference"] / max(rec["actions"], 1)
            rec["unique_fraction"] = rec["unique_items"] / max(rec["actions"], 1)
            rec["cost_per_unique"] = rec["cost"] / max(rec["unique_items"], 1)
            rec["actions"] = rec["actions"] / runs
            rec["unique_items"] = rec["unique_items"] / runs
            rec["cost"] = rec["cost"] / runs

    # Structural certificate feasibility per setting (dev domain eps)
    cert_feasibility = {}
    for name in PATHOLOGY:
        data_dir = R.work_dir(cfg) / "data" / name
        if not (data_dir / "manifest.npz").exists():
            continue
        man = dict(np.load(data_dir / "manifest.npz", allow_pickle=True))
        if name not in cfg["datasets"]:
            continue
        dev = R._prepare_domains(cfg, name, man, np.zeros((len(man["label"]), 1)))
        eps, n_bounds, log_term, clusters = R._certificate_eps(cfg, name, dev["dev"])
        max_r0_lcb = float(np.max(np.maximum(0.0, 1.0 - eps)))
        min_worst_ucb = float(np.max(eps)) if len(eps) else float("nan")
        cert_feasibility[name] = {
            "eps": [float(x) for x in eps],
            "clusters": clusters,
            "n_declared_bounds": int(n_bounds),
            "max_possible_lcb_upper_bound": max_r0_lcb - min_worst_ucb,
            "structurally_impossible": bool(max_r0_lcb - min_worst_ucb <= 0.0),
            "required_gain_for_neutral_eps": float(2.0 * np.max(eps)),
        }

    return {
        "settings": settings,
        "ranks": ranks,
        "checks": checks,
        "action_stats": action_stats,
        "certificate_feasibility": cert_feasibility,
    }


def _replay_diagnostics(cfg, dataset, encoder, seed, steps):
    """Replay Original RIVA and measure exact one-step EER values and realized risk changes."""
    name, enc = dataset, encoder
    wd = R.work_dir(cfg)
    man = dict(np.load(wd / "data" / name / "manifest.npz", allow_pickle=True))
    z_all = R._load_experiment_features(cfg, name, enc, man)
    x_all = np.column_stack([z_all, np.ones(len(z_all))])
    channel = R._channel_info(cfg, name, man)
    ds_cfg = cfg["datasets"][name]
    lam = float(cfg["features"].get("lambda_worst", 1.0))
    pool_global = np.flatnonzero(man["role"] == 0)
    x_pool = x_all[pool_global]
    pool_domain = man["domain"][pool_global].astype(int)
    domains = R._prepare_domains(cfg, name, man, x_all)
    dev_groups = domains["dev"]
    eps, n_bounds, log_term, clusters = R._certificate_eps(cfg, name, dev_groups)
    oracle = R._Oracle(man, channel, seed)
    perm_pool = np.random.default_rng([seed, 17]).permutation(len(pool_global))
    state = R._State(channel, oracle, len(pool_global))
    initial = []
    for d in ds_cfg["inner_domains"]:
        idx = np.flatnonzero(pool_domain == int(d))
        rng = np.random.default_rng([seed, 5, int(d)])
        initial.extend(int(i) for i in idx[rng.permutation(len(idx))[:int(ds_cfg["initial_per_domain"])]])
    for i in initial:
        state.query(i, 0)
    w = R._fit_current(x_pool, state, None)
    cert_stats = {"certified_steps": 0, "fallback_steps": 0, "neg_hessian_frac_sum": 0.0,
                  "hessian_steps": 0}
    records = []
    max_step = max(steps) if steps else 0
    target_steps = set(steps)
    for step in range(max_step + 1):
        r0 = R._risk_vector(w, dev_groups)
        eligible = (state.n_cheap < channel["max_cheap"]) | (~state.ref_done)
        if step in target_steps:
            q_all = R._softmax2(x_pool @ w + R._safe_log(state.lik))
            shortlist = R._build_shortlist(cfg, q_all, state, perm_pool, eligible)
            actions = R._action_table(state, shortlist, 1e9, no_repeat=False)
            ev_map = {int(j): state.lik[j].copy() for j in np.flatnonzero(state.has)}
            cand = []
            for item, ch, cost in actions:
                trans = channel["cheap"] if ch == 0 else channel["reference"]
                prev = state.lik[item]
                posterior = R._softmax2((x_pool[item] @ w + R._safe_log(prev))[None, :])[0]
                probs = posterior @ trans
                branches = R._exact_branches(x_pool, ev_map, item, w, trans, R.PENALTY)
                branch_obs = [int(o) for o in np.flatnonzero(probs > 0)]
                risks = [(float(p), R._risk_vector(wa, dev_groups)) for p, wa in branches]
                point = R._point_value("riva", lam, r0, risks)
                is_fresh = not bool(state.has[item])
                # realized observation under the oracle (deterministic; does not mutate state)
                if ch == 0:
                    obs_real = oracle.observe_cheap(item, int(state.n_cheap[item]))
                else:
                    obs_real = oracle.observe_reference(item)
                realized = None
                for o, (p, rv) in zip(branch_obs, risks):
                    if o == obs_real:
                        realized = float(R._rho(r0, lam) - R._rho(rv, lam))
                cand.append({
                    "item": int(item), "channel": int(ch), "cost": float(cost),
                    "fresh": bool(is_fresh), "point": float(point),
                    "realized_dev_brier_change": realized,
                })
            fresh = [c for c in cand if c["fresh"] and c["channel"] == 0]
            observed = [c for c in cand if not c["fresh"]]
            ref_fresh = [c for c in cand if c["fresh"] and c["channel"] == 1]
            # compare decision rules on this exact decision set
            def _pick(rule):
                if not cand:
                    return None
                if rule == "original":
                    return max(cand, key=lambda c: (c["point"] / c["cost"], -c["item"], -c["channel"]))
                if rule == "safe":
                    pos = [c for c in cand if c["point"] > 0]
                    if pos:
                        return max(pos, key=lambda c: (c["point"] / c["cost"], -c["item"], -c["channel"]))
                    return max(cand, key=lambda c: (c["point"], -c["cost"], -c["item"]))
                if rule == "argmax_value":
                    return max(cand, key=lambda c: (c["point"], -c["cost"], -c["item"]))
                if rule == "entropy_fresh_cheap":
                    # highest entropy fresh cheap item: proxy = point distribution over fresh cheap? use max point
                    pool_fc = [c for c in fresh]
                    return max(pool_fc, key=lambda c: (c["point"], -c["item"])) if pool_fc else None
                raise ValueError(rule)
            picks = {rule: _pick(rule) for rule in ("original", "safe", "argmax_value")}
            records.append({
                "step": int(step),
                "n_actions": len(cand),
                "n_fresh_cheap": len(fresh),
                "n_fresh_reference": len(ref_fresh),
                "n_observed": len(observed),
                "fresh_cheap_point_mean": float(np.mean([c["point"] for c in fresh])) if fresh else None,
                "fresh_cheap_point_frac_nonpositive": (
                    float(np.mean([c["point"] <= 0 for c in fresh])) if fresh else None),
                "fresh_ref_point_mean": float(np.mean([c["point"] for c in ref_fresh])) if ref_fresh else None,
                "observed_point_mean": float(np.mean([c["point"] for c in observed])) if observed else None,
                "observed_point_frac_nonpositive": (
                    float(np.mean([c["point"] <= 0 for c in observed])) if observed else None),
                "all_frac_nonpositive": float(np.mean([c["point"] <= 0 for c in cand])) if cand else None,
                "max_point": float(np.max([c["point"] for c in cand])) if cand else None,
                "picks": {k: v for k, v in picks.items() if v is not None},
                "oracle_realized_best_fresh_cheap": (
                    float(max(c["realized_dev_brier_change"] for c in fresh
                              if c["realized_dev_brier_change"] is not None))
                    if fresh else None),
            })
            if step == max_step:
                break
        item, chn, cost = R._choose_eer(
            "riva", cfg, x_pool, state, w, dev_groups, perm_pool, eligible, 1e9,
            r0, lam, eps, cert_stats)
        state.query(int(item), int(chn))
        w = R._fit_current(x_pool, state, w)
        if step == max_step:
            break
    return records


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "riva_pathology.json"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "evidence" / "riva_recovery_diagnostics.json"))
    ap.add_argument("--skip-replay", action="store_true")
    args = ap.parse_args(argv)
    cfg = R.load_config(args.config)
    out = _audit_metrics(cfg)
    if not args.skip_replay:
        replays = {}
        specs = [
            ("pcam", "dinov2", 0, [0, 1, 10, 50]),
            ("mhist", "dinov2", 0, [0, 10, 50]),
            ("camelyon17", "phikon", 0, [0, 10, 50]),
            ("camelyon17", "dinov2", 0, [0, 3]),
        ]
        for name, enc, seed, steps in specs:
            if not (R.work_dir(cfg) / "features" / f"{name}__{enc}.npy").exists():
                continue
            key = f"{name}__{enc}__seed{seed}"
            print(f"[replay-diagnostics] {key} steps={steps}", flush=True)
            replays[key] = _replay_diagnostics(cfg, name, enc, seed, steps)
        out["replay"] = replays
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    print(f"wrote {out_path}")
    c = out["checks"]
    print("headline acquisition:", json.dumps(c["headline_acquisition"]))
    print("headline dl_mlp:", json.dumps(c["headline_dl_mlp"]))
    print("certificate:", json.dumps(c["certificate_totals"]))
    print("AULC mismatches:", len(c["aulc_recompute_mismatches"]))
    for k, v in c.items():
        if k.startswith("riva_aulc") or k.startswith("entropy_aulc"):
            print(k, v)
    print("feasibility:", json.dumps({k: {"eps": v["eps"], "impossible": v["structurally_impossible"],
                                           "max_lcb_bound": v["max_possible_lcb_upper_bound"]}
                                      for k, v in out["certificate_feasibility"].items()}))
    return out


if __name__ == "__main__":
    main()
