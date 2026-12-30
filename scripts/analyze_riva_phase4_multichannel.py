#!/usr/bin/env python
"""Phase 4 multi-channel measured analysis for RIVA-BR.

Reads locked Phase 4 multi-channel results (never modifies them), writes JSON
evidence, CSV/Markdown/LaTeX tables, figures and a measured results report.
"""

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats as sstats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "riva_pathology_phase4_multichannel.json"
DEFAULT_EVIDENCE = ROOT / "docs" / "evidence" / "riva_phase4_multichannel.json"
DEFAULT_REPORT = ROOT / "docs" / "RIVA_PHASE4_MULTICHANNEL_RESULTS.md"
TABLES_DIR = ROOT / "paper" / "tables"
FIGURES_DIR = ROOT / "paper" / "figures"

CANDIDATE = "riva_br_cal"
B_BOOT = 2000
BOOT_SEED = 20261228

CLASS_METHODS = {
    "cheap_only": [
        "random_cheap", "entropy_cheap", "margin_cheap", "badge_cheap",
        "bald_cheap", "bait_cheap", "epig_cheap",
    ],
    "expert_only": [
        "random_expert", "entropy_expert", "margin_expert", "badge_expert",
        "bald_expert", "bait_expert", "epig_expert",
    ],
    "routed": ["entropy_routed"],
    "active_lab": ["active_lab"],
}
EXTRA_COMPARISONS = ["bait_channel", "riva_br_mc", "riva", "riva_lap", "riva_br_cheap"]
TARGETS = [0.55, 0.60, 0.65, 0.70]

DATASET_LABELS = {
    "midog25": "MIDOG 2025 Track 2",
    "camelyon17": "CAMELYON17-WILDS",
    "mhist": "MHIST",
}
METHOD_SHORT = {
    "riva": "Original RIVA",
    "riva_lap": "RIVA-L",
    "riva_br_cheap": "RIVA-BR-cheap",
    "riva_br_mc": "RIVA-BR-MC",
    "riva_br_cal": "RIVA-BR-CAL",
}


def _aulc(xs, ys):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if len(xs) < 2 or xs[-1] <= xs[0]:
        return float("nan")
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(ys, xs) / (xs[-1] - xs[0]))


def _mean(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(np.mean(vals)) if vals else float("nan")


def _sd(vals):
    vals = [v for v in vals if v is not None and not (isinstance(v, float) and math.isnan(v))]
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")


def _safe_div(num, den):
    out = np.zeros_like(num, dtype=np.float64)
    mask = den > 0
    out[mask] = num[mask] / den[mask]
    return out


def _holm(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        val = min(1.0, (m - i) * p[idx])
        running = max(running, val)
        adj[idx] = running
    return adj


def _settings(cfg):
    out = []
    for key, spec in cfg["datasets"].items():
        if "channel" in spec:
            out.append(key)
    return out


def _result_base(cfg, setting, seed, method):
    wd = ROOT / cfg["paths"]["work"]
    enc = cfg["datasets"][setting]["primary_encoder"]
    return wd / "results" / f"{setting}__{enc}__seed{seed}__{method}"


def _load_result(cfg, setting, seed, method):
    base = _result_base(cfg, setting, seed, method)
    jp = base.with_suffix(".json")
    nzp = base.with_suffix(".npz")
    if not jp.exists() or not nzp.exists():
        raise FileNotFoundError(f"missing result artifact {jp} or {nzp}")
    with open(jp) as f:
        payload = json.load(f)
    return payload, nzp


def _load_manifest(cfg, setting):
    spec = cfg["datasets"][setting]
    base = spec.get("base_dataset", setting)
    wd = ROOT / cfg["paths"]["work"]
    return np.load(wd / "data" / base / "manifest.npz", allow_pickle=True)


def _curve_vals(payload, split, key):
    return [float(c[split][key]) for c in payload["curves"]]


def _cost_to_target(xs, ys, target):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if ys[0] >= target:
        return float(xs[0])
    for i in range(1, len(xs)):
        if ys[i] >= target:
            if ys[i] == ys[i - 1]:
                return float(xs[i])
            frac = (target - ys[i - 1]) / (ys[i] - ys[i - 1])
            return float(xs[i - 1] + frac * (xs[i] - xs[i - 1]))
    return None


def _observed_summaries(cfg, setting, seed, method, payload, nzp):
    spec = cfg["datasets"][setting]
    budgets = [float(c["budget"]) for c in payload["curves"]]
    outer = {
        "aulc_ba_worst": _aulc(budgets, _curve_vals(payload, "outer", "balanced_accuracy_worst")),
        "aulc_ba_mean": _aulc(budgets, _curve_vals(payload, "outer", "balanced_accuracy_mean")),
        "aulc_auroc_worst": _aulc(budgets, _curve_vals(payload, "outer", "auroc_worst")),
        "aulc_macro_f1_worst": _aulc(budgets, _curve_vals(payload, "outer", "macro_f1_worst")),
        "aulc_brier_worst": _aulc(budgets, _curve_vals(payload, "outer", "brier_worst")),
        "aulc_ece_worst": _aulc(budgets, _curve_vals(payload, "outer", "ece_worst")),
        "dev_aulc_ba_worst": _aulc(budgets, _curve_vals(payload, "dev", "balanced_accuracy_worst")),
    }
    last = payload["curves"][-1]
    final = {
        "final_ba_worst": float(last["outer"]["balanced_accuracy_worst"]),
        "final_ba_mean": float(last["outer"]["balanced_accuracy_mean"]),
        "final_auroc_worst": float(last["outer"]["auroc_worst"]),
        "final_macro_f1_worst": float(last["outer"]["macro_f1_worst"]),
        "final_brier_worst": float(last["outer"]["brier_worst"]),
        "final_ece_worst": float(last["outer"]["ece_worst"]),
        "final_dev_ba_worst": float(last["dev"]["balanced_accuracy_worst"]),
    }
    curve_outer_ba = _curve_vals(payload, "outer", "balanced_accuracy_worst")
    c2t = {}
    for t in TARGETS:
        c2t[t] = _cost_to_target(budgets, curve_outer_ba, t)

    ch = spec["channel"]
    cost_cheap = float(ch["cheap"]["cost"])
    cost_ref = float(ch["reference"]["cost"])
    curve_alloc = []
    for c in payload["curves"]:
        spent = float(c["spent"])
        n_cheap = float(c["n_cheap_votes"])
        n_ref = float(c["n_reference"])
        b_cheap = n_cheap * cost_cheap
        b_ref = n_ref * cost_ref
        curve_alloc.append({
            "budget": float(c["budget"]),
            "spent": spent,
            "cheap_cost_share": b_cheap / spent if spent > 0 else float("nan"),
            "expert_cost_share": b_ref / spent if spent > 0 else float("nan"),
            "n_cheap": n_cheap,
            "n_ref": n_ref,
            "n_cal_pairs": int(c.get("n_cal_pairs", 0)),
        })
    last_alloc = curve_alloc[-1]

    z = np.load(nzp, allow_pickle=True)
    man = _load_manifest(cfg, setting)
    pool_global = np.flatnonzero(man["role"] == 0)
    labels = man["label"]
    domains = man["domain"]
    acq_items = z["acq_items"].astype(int)
    acq_ch = z["acq_channels"].astype(int)
    acq_obs = z["acq_obs"].astype(int)
    acq_costs = z["acq_costs"].astype(float)
    acq_spent = z["acq_spent"].astype(float)
    g = pool_global[acq_items]
    y = labels[g].astype(int)
    dom = domains[g].astype(int)
    minority = int(spec.get("minority_class", 1))
    shifted = set(int(x) for x in spec.get("shifted_domains", []))
    cheap_mask = acq_ch == 0
    ref_mask = acq_ch == 1
    if int(cheap_mask.sum()) > 0:
        cheap_acc = float(np.mean(acq_obs[cheap_mask] == y[cheap_mask]))
        cheap_minority = float(np.mean(y[cheap_mask] == minority))
        cheap_shifted = float(np.mean(np.isin(dom[cheap_mask], list(shifted)))) if shifted else float("nan")
    else:
        cheap_acc = cheap_minority = cheap_shifted = float("nan")
    if int(ref_mask.sum()) > 0:
        expert_minority = float(np.mean(y[ref_mask] == minority))
        expert_shifted = float(np.mean(np.isin(dom[ref_mask], list(shifted)))) if shifted else float("nan")
    else:
        expert_minority = expert_shifted = float("nan")
    spent_total = float(acq_spent[-1]) if len(acq_spent) else 0.0
    accounting_ok = bool(
        np.allclose(acq_spent, np.cumsum(acq_costs))
        and abs(spent_total - float(last["spent"])) < 1e-6
    )
    cert = payload.get("certificate", {})
    allocation = {
        "cheap_cost_share": last_alloc["cheap_cost_share"],
        "expert_cost_share": last_alloc["expert_cost_share"],
        "cheap_queries": int(cheap_mask.sum()),
        "expert_queries": int(ref_mask.sum()),
        "expert_share_minority": expert_minority,
        "expert_share_shifted": expert_shifted,
        "cheap_share_minority": cheap_minority,
        "cheap_share_shifted": cheap_shifted,
        "cheap_acc_vs_label": cheap_acc,
        "n_cal_pairs": last_alloc["n_cal_pairs"],
        "accounting_ok": accounting_ok,
        "curve_alloc": curve_alloc,
    }
    return {
        "budgets": budgets,
        "outer_ba_curve": curve_outer_ba,
        "dev_ba_curve": _curve_vals(payload, "dev", "balanced_accuracy_worst"),
        "observed": outer,
        "final": final,
        "cost_to_target": c2t,
        "allocation": allocation,
        "wall_seconds": float(payload.get("wall_seconds", float("nan"))),
        "certified_steps": int(cert.get("certified_steps", 0)),
        "fallback_steps": int(cert.get("fallback_steps", 0)),
        "peak_memory": "not_measured",
    }


def _clusters_first_curve(payload, split):
    return payload["curves"][0][f"{split}_clusters"]


def _bootstrap_aulc(cfg, setting, seeds, methods, split, B, boot_seed=BOOT_SEED):
    """Paired cluster bootstrap AULC distributions.

    Returns auc_seed array with shape (len(seeds), len(methods), B).
    Resamples slide/patient clusters within each domain, recomputing per-domain
    balanced accuracy from stored cluster sufficient statistics at every budget.
    """
    auc_seed = np.empty((len(seeds), len(methods), B), dtype=np.float64)
    for si, seed in enumerate(seeds):
        payloads = {}
        for m in methods:
            payload = _load_result(cfg, setting, seed, m)[0]
            payloads[m] = payload
        first = payloads[methods[0]]
        budgets = np.array([float(c["budget"]) for c in first["curves"]], dtype=float)
        split_key = f"{split}_clusters"
        dom_keys = {}
        for rec in _clusters_first_curve(first, split):
            dom_keys.setdefault(int(rec["domain"]), []).append(int(rec["cluster"]))
        dom_keys = {d: sorted(v) for d, v in dom_keys.items()}
        domains = sorted(dom_keys)
        dom_index = {d: {c: i for i, c in enumerate(dom_keys[d])} for d in domains}
        n_dom = len(domains)
        n_budget = len(budgets)

        # Shared cluster resampling weights per (seed, domain).
        Ws = {}
        for d in domains:
            n_c = len(dom_keys[d])
            rng = np.random.default_rng([int(boot_seed), int(seed) + 1, int(d) + 1, 7001])
            probs = np.full(n_c, 1.0 / n_c)
            Ws[d] = rng.multinomial(n_c, probs, size=B).astype(np.float32)

        worst = np.full((n_budget, len(methods), B), np.nan, dtype=np.float64)
        for bi in range(n_budget):
            dom_ba = np.full((n_dom, len(methods), B), np.nan, dtype=np.float64)
            for di, d in enumerate(domains):
                idx = dom_index[d]
                n_c = len(dom_keys[d])
                n0_ref = None
                n1_ref = None
                stats_mat = np.zeros((n_c, 2 + 2 * len(methods)), dtype=np.float32)
                for mi, m in enumerate(methods):
                    recs = payloads[m]["curves"][bi][split_key]
                    c0 = np.zeros(n_c, dtype=np.float32)
                    c1 = np.zeros(n_c, dtype=np.float32)
                    n0 = np.zeros(n_c, dtype=np.float32)
                    n1 = np.zeros(n_c, dtype=np.float32)
                    for rec in recs:
                        if int(rec["domain"]) != d:
                            continue
                        ci = idx[int(rec["cluster"])]
                        n0[ci] += float(rec["n0"])
                        n1[ci] += float(rec["n1"])
                        c0[ci] += float(rec["correct0"])
                        c1[ci] += float(rec["correct1"])
                    if n0_ref is None:
                        n0_ref, n1_ref = n0, n1
                    elif not (np.array_equal(n0, n0_ref) and np.array_equal(n1, n1_ref)):
                        raise RuntimeError(f"cluster n0/n1 mismatch in {setting} seed {seed} budget {bi}")
                    stats_mat[:, 0] = n0_ref
                    stats_mat[:, 1] = n1_ref
                    stats_mat[:, 2 + 2 * mi] = c0
                    stats_mat[:, 3 + 2 * mi] = c1
                prod = Ws[d] @ stats_mat
                D0 = prod[:, 0].astype(np.float64)
                D1 = prod[:, 1].astype(np.float64)
                for mi in range(len(methods)):
                    C0 = prod[:, 2 + 2 * mi].astype(np.float64)
                    C1 = prod[:, 3 + 2 * mi].astype(np.float64)
                    ba = 0.5 * (_safe_div(C0, D0) + _safe_div(C1, D1))
                    dom_ba[di, mi] = ba
            worst[bi] = np.nanmin(dom_ba, axis=0)
        fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
        auc = fn(worst, budgets, axis=0) / (budgets[-1] - budgets[0])
        auc_seed[si] = np.asarray(auc, dtype=np.float64)
    return auc_seed


def _write_table(name, columns, rows):
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    with open(TABLES_DIR / f"{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[c for c, _ in columns])
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c, _ in columns})
    with open(TABLES_DIR / f"{name}.md", "w") as f:
        f.write("| " + " | ".join(label for _, label in columns) + " |\n")
        f.write("| " + " | ".join("---" for _ in columns) + " |\n")
        for r in rows:
            vals = []
            for c, _ in columns:
                v = r.get(c, "")
                if isinstance(v, float):
                    vals.append(f"{v:.4f}" if not math.isnan(v) else "n/a")
                else:
                    vals.append(str(v))
            f.write("| " + " | ".join(vals) + " |\n")
    with open(TABLES_DIR / f"{name}.tex", "w") as f:
        f.write("\\begin{tabular}{" + "l" * len(columns) + "}\n\\toprule\n")
        f.write(" & ".join(label.replace("_", "\\_") for _, label in columns) + " \\\\\n\\midrule\n")
        for r in rows:
            vals = []
            for c, _ in columns:
                v = r.get(c, "")
                if isinstance(v, float):
                    vals.append(f"{v:.4f}" if not math.isnan(v) else "n/a")
                else:
                    vals.append(str(v).replace("_", "\\_"))
            f.write(" & ".join(vals) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")


def _save_figure(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=160)
    fig.savefig(FIGURES_DIR / f"{name}.pdf")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--evidence", default=str(DEFAULT_EVIDENCE))
    ap.add_argument("--report", default=str(DEFAULT_REPORT))
    ap.add_argument("--boot", type=int, default=B_BOOT)
    args = ap.parse_args(argv)

    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text())
    methods = list(cfg["methods"])
    seeds = [int(s) for s in cfg["seeds"]]
    settings = _settings(cfg)
    boot_B = int(args.boot)

    # Check completeness.
    missing = []
    for s in settings:
        for seed in seeds:
            for m in methods:
                base = _result_base(cfg, s, seed, m)
                if not base.with_suffix(".json").exists() or not base.with_suffix(".npz").exists():
                    missing.append(f"{base.name}")
    if missing:
        raise RuntimeError(f"incomplete sweep: {len(missing)} missing artifacts, first={missing[:5]}")

    obs = {}
    expected_n = len(settings) * len(seeds) * len(methods)
    for s in settings:
        obs[s] = {}
        for m in methods:
            obs[s][m] = {}
            for seed in seeds:
                payload, nzp = _load_result(cfg, s, seed, m)
                obs[s][m][seed] = _observed_summaries(cfg, s, seed, m, payload, nzp)

    # Bootstrap outer AULC for all methods, dev AULC for candidate + class methods.
    boot_outer = {}
    boot_dev = {}
    for s in settings:
        boot_outer[s] = _bootstrap_aulc(cfg, s, seeds, methods, "outer", boot_B)
        reps_needed = [CANDIDATE] + sorted(set(m for ms in CLASS_METHODS.values() for m in ms))
        boot_dev[s] = _bootstrap_aulc(cfg, s, seeds, reps_needed, "dev", boot_B)

    method_idx = {m: i for i, m in enumerate(methods)}

    summary = {}
    contrasts_rows = []
    contrasts_json = {}
    gate_rows = []
    gate_json = {}
    dataset_settings = {}
    for s in settings:
        ds = cfg["datasets"][s].get("base_dataset", s)
        dataset_settings.setdefault(ds, []).append(s)

    setting_gate1_pass = {}
    setting_gate3_dir = {}
    gate4_diag_setting = {}

    for s in settings:
        summary[s] = {}
        for m in methods:
            primary = [obs[s][m][seed]["observed"]["aulc_ba_worst"] for seed in seeds]
            mean_primary = _mean(primary)
            row = {
                "dataset": cfg["datasets"][s].get("base_dataset", s),
                "setting": s,
                "method": m,
                "aulc_ba_worst_mean": mean_primary,
                "aulc_ba_worst_sd": _sd(primary),
            }
            for key in [
                "aulc_ba_mean", "aulc_auroc_worst", "aulc_macro_f1_worst",
                "aulc_brier_worst", "aulc_ece_worst", "dev_aulc_ba_worst",
            ]:
                vals = [obs[s][m][seed]["observed"][key] for seed in seeds]
                row[f"{key}_mean"] = _mean(vals)
                row[f"{key}_sd"] = _sd(vals)
            for key in [
                "final_ba_worst", "final_ba_mean", "final_auroc_worst",
                "final_macro_f1_worst", "final_brier_worst", "final_ece_worst",
                "final_dev_ba_worst",
            ]:
                vals = [obs[s][m][seed]["final"][key] for seed in seeds]
                row[f"{key}_mean"] = _mean(vals)
            for key in [
                "cheap_cost_share", "expert_cost_share", "expert_queries",
                "cheap_queries", "expert_share_minority", "expert_share_shifted",
                "cheap_share_minority", "cheap_share_shifted", "cheap_acc_vs_label",
                "n_cal_pairs", "accounting_ok",
            ]:
                vals = [obs[s][m][seed]["allocation"][key] for seed in seeds]
                if key == "accounting_ok":
                    row["accounting_ok_mean"] = float(np.mean(vals))
                else:
                    row[f"{key}_mean"] = _mean([float(v) for v in vals])
            row["certified_steps_mean"] = float(np.mean([obs[s][m][seed]["certified_steps"] for seed in seeds]))
            row["fallback_steps_mean"] = float(np.mean([obs[s][m][seed]["fallback_steps"] for seed in seeds]))
            row["wall_seconds_mean"] = _mean([obs[s][m][seed]["wall_seconds"] for seed in seeds])
            row["peak_memory"] = "not_measured"
            summary[s][m] = row
        # ranks by primary
        ordered = sorted(methods, key=lambda m: -summary[s][m]["aulc_ba_worst_mean"])
        for rank, m in enumerate(ordered, 1):
            summary[s][m]["rank"] = rank

        # class representatives
        class_reps = {}
        for cls, ms in CLASS_METHODS.items():
            present = [m for m in ms if m in methods]
            class_reps[cls] = max(present, key=lambda m: summary[s][m]["aulc_ba_worst_mean"])
        best_overall = max(
            [m for ms in CLASS_METHODS.values() for m in ms if m in methods],
            key=lambda m: summary[s][m]["aulc_ba_worst_mean"],
        )

        def _contrast(base_method):
            cand_obs = np.array([obs[s][CANDIDATE][seed]["observed"]["aulc_ba_worst"] for seed in seeds])
            base_obs = np.array([obs[s][base_method][seed]["observed"]["aulc_ba_worst"] for seed in seeds])
            diffs = cand_obs - base_obs
            delta_mean = float(np.mean(diffs))
            delta_sd = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else float("nan")
            tcrit = float(sstats.t.ppf(0.975, len(diffs) - 1)) if len(diffs) > 1 else float("nan")
            se = delta_sd / math.sqrt(len(diffs)) if len(diffs) > 1 else float("nan")
            seed_ci_low = delta_mean - tcrit * se
            seed_ci_high = delta_mean + tcrit * se
            seed_p = float(sstats.ttest_rel(cand_obs, base_obs).pvalue) if len(diffs) > 1 else float("nan")
            ci = method_idx[CANDIDATE]
            bi = method_idx[base_method]
            cand_boot = boot_outer[s][:, ci, :]
            base_boot = boot_outer[s][:, bi, :]
            delta_boot = np.mean(cand_boot - base_boot, axis=0)
            ci_low = float(np.percentile(delta_boot, 2.5))
            ci_high = float(np.percentile(delta_boot, 97.5))
            p_boot = float(min(1.0, 2.0 * min(np.mean(delta_boot <= 0), np.mean(delta_boot >= 0))))
            return {
                "comparison": "class",
                "baseline": base_method,
                "candidate_mean_aulc": float(np.mean(cand_obs)),
                "baseline_mean_aulc": float(np.mean(base_obs)),
                "delta_mean": delta_mean,
                "delta_sd": delta_sd,
                "seed_t_ci_low": seed_ci_low,
                "seed_t_ci_high": seed_ci_high,
                "seed_t_p": seed_p,
                "boot_ci_low": ci_low,
                "boot_ci_high": ci_high,
                "boot_p": p_boot,
                "wins": int(np.sum(diffs > 0)),
                "ties": int(np.sum(diffs == 0)),
                "n": len(diffs),
            }

        class_contrasts = {}
        for cls in CLASS_METHODS:
            c = _contrast(class_reps[cls])
            c["class"] = cls
            class_contrasts[cls] = c
        pvals = [class_contrasts[cls]["boot_p"] for cls in CLASS_METHODS]
        hadj = _holm(pvals)
        for cls, padj in zip(CLASS_METHODS, hadj):
            class_contrasts[cls]["holm_p"] = float(padj)
            class_contrasts[cls]["gate1_pass"] = bool(
                class_contrasts[cls]["boot_ci_low"] > 0 and padj < 0.05
            )
        setting_gate1_pass[s] = bool(all(class_contrasts[cls]["gate1_pass"] for cls in CLASS_METHODS))
        setting_gate3_dir[s] = bool(all(class_contrasts[cls]["delta_mean"] >= 0 for cls in CLASS_METHODS))

        extras = {"best_overall_baseline": best_overall}
        for m in EXTRA_COMPARISONS:
            if m in methods:
                extras[m] = m
        extra_contrasts = {}
        for label, m in extras.items():
            c = _contrast(m)
            c["comparison"] = label
            c["class"] = label
            extra_contrasts[label] = c

        # Dev diagnostic contrasts (Gate 4): candidate vs class representatives.
        reps_needed = [CANDIDATE] + sorted(set(m for ms in CLASS_METHODS.values() for m in ms))
        ridx = {m: i for i, m in enumerate(reps_needed)}
        dev_diag = {}
        for cls, base_method in class_reps.items():
            cand_dev = boot_dev[s][:, ridx[CANDIDATE], :]
            base_dev = boot_dev[s][:, ridx[base_method], :]
            delta_boot = np.mean(cand_dev - base_dev, axis=0)
            ci_low = float(np.percentile(delta_boot, 2.5))
            ci_high = float(np.percentile(delta_boot, 97.5))
            p_boot = float(min(1.0, 2.0 * min(np.mean(delta_boot <= 0), np.mean(delta_boot >= 0))))
            obs_diff = [
                obs[s][CANDIDATE][seed]["observed"]["dev_aulc_ba_worst"]
                - obs[s][base_method][seed]["observed"]["dev_aulc_ba_worst"]
                for seed in seeds
            ]
            dev_diag[cls] = {
                "baseline": base_method,
                "dev_delta_mean": float(np.mean(obs_diff)),
                "dev_boot_ci_low": ci_low,
                "dev_boot_ci_high": ci_high,
                "dev_boot_p": p_boot,
                "significant_loss": bool(ci_high < 0),
            }
        gate4_diag_setting[s] = bool(not any(v["significant_loss"] for v in dev_diag.values()))

        contrasts_json[s] = {
            "class_reps": class_reps,
            "best_overall_baseline": best_overall,
            "class_contrasts": class_contrasts,
            "extra_contrasts": extra_contrasts,
            "gate1_pass": setting_gate1_pass[s],
            "gate3_direction_positive": setting_gate3_dir[s],
            "gate4_dev_diagnostic": dev_diag,
            "gate4_diagnostic_pass": gate4_diag_setting[s],
        }

        for label, cont in list(class_contrasts.items()) + [
            (k, v) for k, v in extra_contrasts.items() if k in ("bait_channel", "riva_br_mc", "riva", "riva_lap", "riva_br_cheap", "best_overall_baseline")
        ]:
            row = {
                "dataset": cfg["datasets"][s].get("base_dataset", s),
                "setting": s,
                "comparison": label,
                "baseline": cont["baseline"],
                "candidate_mean_aulc": cont["candidate_mean_aulc"],
                "baseline_mean_aulc": cont["baseline_mean_aulc"],
                "delta_mean": cont["delta_mean"],
                "delta_sd": cont["delta_sd"],
                "seed_t_ci_low": cont["seed_t_ci_low"],
                "seed_t_ci_high": cont["seed_t_ci_high"],
                "seed_t_p": cont["seed_t_p"],
                "boot_ci_low": cont["boot_ci_low"],
                "boot_ci_high": cont["boot_ci_high"],
                "boot_p": cont["boot_p"],
                "holm_p": cont.get("holm_p", ""),
                "wins": cont["wins"],
                "ties": cont["ties"],
                "n": cont["n"],
                "gate1_pass": cont.get("gate1_pass", ""),
            }
            contrasts_rows.append(row)

        for cls, cont in class_contrasts.items():
            gate_rows.append({
                "gate": "gate1",
                "dataset": cfg["datasets"][s].get("base_dataset", s),
                "setting": s,
                "comparison": cls,
                "baseline": cont["baseline"],
                "delta_mean": cont["delta_mean"],
                "boot_ci_low": cont["boot_ci_low"],
                "boot_ci_high": cont["boot_ci_high"],
                "boot_p": cont["boot_p"],
                "holm_p": cont["holm_p"],
                "pass": cont["gate1_pass"],
                "diagnostic_only": "",
            })
        for cls, cont in dev_diag.items():
            gate_rows.append({
                "gate": "gate4_dev_diagnostic",
                "dataset": cfg["datasets"][s].get("base_dataset", s),
                "setting": s,
                "comparison": cls,
                "baseline": cont["baseline"],
                "delta_mean": cont["dev_delta_mean"],
                "boot_ci_low": cont["dev_boot_ci_low"],
                "boot_ci_high": cont["dev_boot_ci_high"],
                "boot_p": cont["dev_boot_p"],
                "holm_p": "",
                "pass": not cont["significant_loss"],
                "diagnostic_only": "yes",
            })

    # Dataset-level gate logic.
    passed_datasets = sorted({
        cfg["datasets"][s].get("base_dataset", s)
        for s in settings if setting_gate1_pass[s]
    })
    gate2 = bool(
        len(passed_datasets) >= 2
        and "mhist" in passed_datasets
        and ("camelyon17" in passed_datasets or "midog25" in passed_datasets)
    )
    gate3_detail = {}
    for ds in sorted(dataset_settings):
        ss = dataset_settings[ds]
        gate3_detail[ds] = {
            "settings": ss,
            "both_ratios_positive_all_reps": bool(all(setting_gate3_dir[s] for s in ss)),
            "per_setting_positive_all_reps": {s: setting_gate3_dir[s] for s in ss},
        }
    gate3 = bool(all(
        gate3_detail[ds]["both_ratios_positive_all_reps"] for ds in passed_datasets
    )) if passed_datasets else False
    gate4_diag_all = bool(all(gate4_diag_setting.values()))
    gate1_any = bool(any(setting_gate1_pass.values()))
    gate1_all = bool(all(setting_gate1_pass.values()))
    overall_superior = bool(gate2 and gate3 and gate4_diag_all)
    gate_verdict = {
        "gate1_setting_passes": setting_gate1_pass,
        "gate1_any_setting": gate1_any,
        "gate1_all_settings": gate1_all,
        "passed_datasets": passed_datasets,
        "gate2_real_noise_and_domain_shift": gate2,
        "gate3_cost_ratio_robustness": gate3,
        "gate3_detail": gate3_detail,
        "gate4_source_degradation_diagnostic": gate4_diag_all,
        "gate4_detail": gate4_diag_setting,
        "overall_superiority_declared": overall_superior,
        "operationalization": "Gate1 pass at a setting requires all four class comparisons (best cheap-only, best expert-only, entropy_routed, active_lab) to have cluster-bootstrap 95% CI lower > 0 and Holm-adjusted bootstrap p < 0.05. Gate2 requires Gate1 passes in at least two distinct primary datasets including MHIST and either CAMELYON17 or MIDOG 2025. Gate3 requires mean delta >= 0 versus all four class representatives at both cost ratios of every dataset counted in Gate2. Gate4 is diagnostic on dev inner domains (no independent held-out source split exists) and requires no significant loss (CI upper >= 0).",
    }

    # Tables.
    aulc_rows = []
    for s in settings:
        for m in sorted(methods, key=lambda mm: summary[s][mm]["rank"]):
            r = dict(summary[s][m])
            aulc_rows.append(r)
    aulc_cols = [
        ("dataset", "Dataset"), ("setting", "Setting"), ("method", "Method"),
        ("rank", "Rank"), ("aulc_ba_worst_mean", "Outer worst BA AULC"),
        ("aulc_ba_worst_sd", "SD"), ("aulc_ba_mean_mean", "Outer mean BA AULC"),
        ("aulc_auroc_worst_mean", "Worst AUROC AULC"),
        ("aulc_macro_f1_worst_mean", "Worst macro-F1 AULC"),
        ("aulc_brier_worst_mean", "Worst Brier AULC"),
        ("aulc_ece_worst_mean", "Worst ECE AULC"),
        ("final_ba_worst_mean", "Final worst BA"),
        ("final_auroc_worst_mean", "Final worst AUROC"),
        ("final_macro_f1_worst_mean", "Final worst macro-F1"),
        ("final_brier_worst_mean", "Final worst Brier"),
        ("final_ece_worst_mean", "Final worst ECE"),
        ("dev_aulc_ba_worst_mean", "Dev worst BA AULC (diag)"),
    ]
    _write_table("riva_p4_mc_aulc", aulc_cols, aulc_rows)

    contrast_cols = [
        ("dataset", "Dataset"), ("setting", "Setting"), ("comparison", "Comparison"),
        ("baseline", "Baseline"), ("candidate_mean_aulc", "Candidate AULC"),
        ("baseline_mean_aulc", "Baseline AULC"), ("delta_mean", "Delta"),
        ("delta_sd", "Delta SD"), ("seed_t_ci_low", "Seed t CI low"),
        ("seed_t_ci_high", "Seed t CI high"), ("seed_t_p", "Seed t p"),
        ("boot_ci_low", "Boot CI low"), ("boot_ci_high", "Boot CI high"),
        ("boot_p", "Boot p"), ("holm_p", "Holm p"),
        ("wins", "Wins"), ("ties", "Ties"), ("n", "N"),
        ("gate1_pass", "Gate1 pass"),
    ]
    _write_table("riva_p4_mc_contrasts", contrast_cols, contrasts_rows)

    alloc_rows = []
    for s in settings:
        for m in methods:
            r = summary[s][m]
            alloc_rows.append({
                "dataset": r["dataset"], "setting": s, "method": m,
                "cheap_cost_share": r["cheap_cost_share_mean"],
                "expert_cost_share": r["expert_cost_share_mean"],
                "cheap_queries": r["cheap_queries_mean"],
                "expert_queries": r["expert_queries_mean"],
                "expert_share_minority": r["expert_share_minority_mean"],
                "expert_share_shifted": r["expert_share_shifted_mean"],
                "cheap_share_minority": r["cheap_share_minority_mean"],
                "cheap_share_shifted": r["cheap_share_shifted_mean"],
                "cheap_acc_vs_label": r["cheap_acc_vs_label_mean"],
                "n_cal_pairs": r["n_cal_pairs_mean"],
                "accounting_ok": r["accounting_ok_mean"],
                "certified_steps": r["certified_steps_mean"],
                "fallback_steps": r["fallback_steps_mean"],
                "wall_seconds": r["wall_seconds_mean"],
                "peak_memory": r["peak_memory"],
            })
    alloc_cols = [
        ("dataset", "Dataset"), ("setting", "Setting"), ("method", "Method"),
        ("cheap_cost_share", "Cheap cost share"),
        ("expert_cost_share", "Expert cost share"),
        ("cheap_queries", "Cheap queries"),
        ("expert_queries", "Expert queries"),
        ("expert_share_minority", "Expert on minority"),
        ("expert_share_shifted", "Expert on shifted"),
        ("cheap_share_minority", "Cheap on minority"),
        ("cheap_share_shifted", "Cheap on shifted"),
        ("cheap_acc_vs_label", "Cheap accuracy vs label"),
        ("n_cal_pairs", "Calibration pairs"),
        ("accounting_ok", "Budget accounting ok"),
        ("certified_steps", "Certified steps"),
        ("fallback_steps", "Fallback steps"),
        ("wall_seconds", "Wall seconds"),
        ("peak_memory", "Peak memory"),
    ]
    _write_table("riva_p4_mc_channel_allocation", alloc_cols, alloc_rows)

    c2t_rows = []
    for s in settings:
        for m in methods:
            for t in TARGETS:
                vals = [obs[s][m][seed]["cost_to_target"][t] for seed in seeds]
                reached = [v for v in vals if v is not None]
                c2t_rows.append({
                    "dataset": cfg["datasets"][s].get("base_dataset", s),
                    "setting": s, "method": m, "target": t,
                    "mean_cost": float(np.mean(reached)) if reached else "",
                    "reached_fraction": len(reached) / len(seeds),
                    "n_reached": len(reached),
                    "n_seeds": len(seeds),
                })
    _write_table("riva_p4_mc_cost_to_target", [
        ("dataset", "Dataset"), ("setting", "Setting"), ("method", "Method"),
        ("target", "Target worst BA"), ("mean_cost", "Mean cost"),
        ("reached_fraction", "Reached fraction"), ("n_reached", "Reached"),
        ("n_seeds", "Seeds"),
    ], c2t_rows)

    final_rows = []
    for s in settings:
        for m in methods:
            r = summary[s][m]
            final_rows.append({
                "dataset": r["dataset"], "setting": s, "method": m,
                "aulc_ba_worst_mean": r["aulc_ba_worst_mean"],
                "aulc_ba_mean_mean": r["aulc_ba_mean_mean"],
                "final_ba_worst_mean": r["final_ba_worst_mean"],
                "final_ba_mean_mean": r["final_ba_mean_mean"],
                "final_auroc_worst_mean": r["final_auroc_worst_mean"],
                "final_macro_f1_worst_mean": r["final_macro_f1_worst_mean"],
                "final_brier_worst_mean": r["final_brier_worst_mean"],
                "final_ece_worst_mean": r["final_ece_worst_mean"],
                "final_dev_ba_worst_mean": r["final_dev_ba_worst_mean"],
                "certified_steps_mean": r["certified_steps_mean"],
                "fallback_steps_mean": r["fallback_steps_mean"],
                "wall_seconds_mean": r["wall_seconds_mean"],
                "peak_memory": r["peak_memory"],
            })
    _write_table("riva_p4_mc_secondary", [
        ("dataset", "Dataset"), ("setting", "Setting"), ("method", "Method"),
        ("aulc_ba_worst_mean", "Worst BA AULC"),
        ("aulc_ba_mean_mean", "Mean BA AULC"),
        ("final_ba_worst_mean", "Final worst BA"),
        ("final_ba_mean_mean", "Final mean BA"),
        ("final_auroc_worst_mean", "Final worst AUROC"),
        ("final_macro_f1_worst_mean", "Final worst macro-F1"),
        ("final_brier_worst_mean", "Final worst Brier"),
        ("final_ece_worst_mean", "Final worst ECE"),
        ("final_dev_ba_worst_mean", "Final dev worst BA (diag)"),
        ("certified_steps_mean", "Certified steps"),
        ("fallback_steps_mean", "Fallback steps"),
        ("wall_seconds_mean", "Wall seconds"),
        ("peak_memory", "Peak memory"),
    ], final_rows)

    _write_table("riva_p4_mc_gate", [
        ("gate", "Gate"), ("dataset", "Dataset"), ("setting", "Setting"),
        ("comparison", "Comparison"), ("baseline", "Baseline"),
        ("delta_mean", "Delta"), ("boot_ci_low", "CI low"),
        ("boot_ci_high", "CI high"), ("boot_p", "Boot p"),
        ("holm_p", "Holm p"), ("pass", "Pass"),
        ("diagnostic_only", "Diagnostic only"),
    ], gate_rows)

    gate_summary_rows = [
        {"gate": "gate1_per_setting", "requirement": "all 4 baseline classes beaten (CI low > 0, Holm p < 0.05)", "status": str(setting_gate1_pass), "details": f"{sum(setting_gate1_pass.values())}/{len(settings)} settings pass"},
        {"gate": "gate2_real_noise_and_domain_shift", "requirement": ">=2 primary datasets incl. MHIST and CAMELYON17/MIDOG", "status": str(gate2), "details": f"passed datasets={passed_datasets}"},
        {"gate": "gate3_cost_ratio_robustness", "requirement": "mean delta >= 0 vs all 4 class reps at both ratios of counted datasets", "status": str(gate3), "details": json.dumps(gate3_detail)},
        {"gate": "gate4_source_degradation_diagnostic", "requirement": "no significant dev-source loss (diagnostic)", "status": str(gate4_diag_all), "details": json.dumps(gate4_diag_setting)},
        {"gate": "overall_superiority_declared", "requirement": "all gates hold (gate4 diagnostic)", "status": str(overall_superior), "details": ""},
    ]
    _write_table("riva_p4_mc_gate_summary", [
        ("gate", "Gate"), ("requirement", "Requirement"), ("status", "Status"), ("details", "Details"),
    ], gate_summary_rows)

    # Figures.
    sel_methods = [CANDIDATE, "riva_br_mc", "riva_br_cheap", "riva", "entropy_routed", "active_lab", "bait_channel"]
    fig, ax = plt.subplots(figsize=(12, 6))
    width = 0.8 / len(sel_methods)
    x = np.arange(len(settings))
    for i, m in enumerate(sel_methods):
        vals = [summary[s][m]["aulc_ba_worst_mean"] if m in summary[s] else np.nan for s in settings]
        ax.bar(x + (i - (len(sel_methods) - 1) / 2) * width, vals, width, label=METHOD_SHORT.get(m, m))
    ax.set_xticks(x)
    ax.set_xticklabels(settings, rotation=20)
    ax.set_ylabel("Outer worst-domain BA AULC")
    ax.set_title("Phase 4 multi-channel: outer worst-domain BA AULC")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(axis="y", alpha=0.3)
    _save_figure(fig, "riva_p4_mc_aulc")

    fig, ax = plt.subplots(figsize=(11, 6))
    cls_order = list(CLASS_METHODS.keys())
    width = 0.8 / len(cls_order)
    x = np.arange(len(settings))
    for i, cls in enumerate(cls_order):
        vals = [contrasts_json[s]["class_contrasts"][cls]["delta_mean"] for s in settings]
        lows = [contrasts_json[s]["class_contrasts"][cls]["boot_ci_low"] for s in settings]
        highs = [contrasts_json[s]["class_contrasts"][cls]["boot_ci_high"] for s in settings]
        err = np.array([[v - l for v, l in zip(vals, lows)], [h - v for v, h in zip(vals, highs)]])
        ax.bar(x + (i - (len(cls_order) - 1) / 2) * width, vals, width,
               yerr=np.abs(err), capsize=2, label=cls)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(settings, rotation=20)
    ax.set_ylabel("Delta AULC vs class representative")
    ax.set_title("RIVA-BR-CAL minus strongest baseline per class (95% cluster-bootstrap CI)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    _save_figure(fig, "riva_p4_mc_gap_to_best")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, s in zip(axes.ravel(), settings):
        budgets = np.array(obs[s][CANDIDATE][seeds[0]]["budgets"])
        for m in [CANDIDATE, "riva_br_mc", "riva_br_cheap", "entropy_routed", "active_lab"]:
            curves = np.array([[obs[s][m][seed]["outer_ba_curve"][i] for seed in seeds] for i in range(len(budgets))])
            ax.plot(budgets, curves.mean(axis=1), marker="o", label=METHOD_SHORT.get(m, m))
        ax.set_title(s)
        ax.set_xlabel("Total annotation cost")
        ax.set_ylabel("Outer worst-domain BA")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    _save_figure(fig, "riva_p4_mc_budget_curves")

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, s in zip(axes.ravel(), settings):
        budgets = [c["budget"] for c in obs[s][CANDIDATE][seeds[0]]["allocation"]["curve_alloc"]]
        for m in [CANDIDATE, "riva_br_mc", "entropy_routed", "active_lab", "bait_channel"]:
            curves = []
            for seed in seeds:
                curves.append([c["expert_cost_share"] for c in obs[s][m][seed]["allocation"]["curve_alloc"]])
            arr = np.array(curves)
            ax.plot(budgets, np.nanmean(arr, axis=0), marker="o", label=METHOD_SHORT.get(m, m))
        ax.set_title(s)
        ax.set_xlabel("Total annotation cost")
        ax.set_ylabel("Expert cost share")
        ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    _save_figure(fig, "riva_p4_mc_channel_allocation")

    # Evidence JSON.
    evidence = {
        "phase": "phase4_multichannel",
        "config": str(cfg_path.relative_to(ROOT)),
        "config_sha256": __import__("hashlib").sha256(cfg_path.read_bytes()).hexdigest(),
        "seeds": seeds,
        "settings": settings,
        "methods": methods,
        "candidate": CANDIDATE,
        "expected_cells": expected_n,
        "loaded_cells": expected_n,
        "boot_samples": boot_B,
        "boot_seed": BOOT_SEED,
        "class_methods": CLASS_METHODS,
        "class_reps": {s: contrasts_json[s]["class_reps"] for s in settings},
        "summary": summary,
        "contrasts": contrasts_json,
        "gate_verdict": gate_verdict,
        "gate_rows": gate_rows,
        "gate_summary_rows": gate_summary_rows,
        "cost_to_target": c2t_rows,
        "channel_allocation": alloc_rows,
        "final_metrics": final_rows,
        "tables": {
            "riva_p4_mc_aulc": str((TABLES_DIR / "riva_p4_mc_aulc.csv").relative_to(ROOT)),
            "riva_p4_mc_contrasts": str((TABLES_DIR / "riva_p4_mc_contrasts.csv").relative_to(ROOT)),
            "riva_p4_mc_channel_allocation": str((TABLES_DIR / "riva_p4_mc_channel_allocation.csv").relative_to(ROOT)),
            "riva_p4_mc_cost_to_target": str((TABLES_DIR / "riva_p4_mc_cost_to_target.csv").relative_to(ROOT)),
            "riva_p4_mc_secondary": str((TABLES_DIR / "riva_p4_mc_secondary.csv").relative_to(ROOT)),
            "riva_p4_mc_gate": str((TABLES_DIR / "riva_p4_mc_gate.csv").relative_to(ROOT)),
            "riva_p4_mc_gate_summary": str((TABLES_DIR / "riva_p4_mc_gate_summary.csv").relative_to(ROOT)),
        },
        "figures": {
            "riva_p4_mc_aulc": str((FIGURES_DIR / "riva_p4_mc_aulc.png").relative_to(ROOT)),
            "riva_p4_mc_gap_to_best": str((FIGURES_DIR / "riva_p4_mc_gap_to_best.png").relative_to(ROOT)),
            "riva_p4_mc_budget_curves": str((FIGURES_DIR / "riva_p4_mc_budget_curves.png").relative_to(ROOT)),
            "riva_p4_mc_channel_allocation": str((FIGURES_DIR / "riva_p4_mc_channel_allocation.png").relative_to(ROOT)),
        },
        "limitations": [
            "NuCLS unavailable (Dropbox content host blocked); MHIST is the sole real multi-rater dataset.",
            "MHIST and MIDOG 2025 evaluation labels derive from the same recorded rater panel as the cheap channel (panel-overlap limitation; no claim of strict rater independence).",
            "CAMELYON17 cheap noise is synthetic conditional (class/domain-dependent), evaluation labels are clean dataset labels.",
            "MIDOG shifted domain is domain 4 (single human inner domain); CAMELYON17 shifted domain is center 3.",
            "No independent held-out source split exists; Gate 4 is diagnostic on dev inner-domain metrics.",
            "Peak memory was not instrumented (reported as not_measured).",
            "wall_seconds was recorded under shared-host CPU contention during the sweep and is not a controlled timing comparison.",
        ],
    }
    ev_path = Path(args.evidence)
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    ev_path.write_text(json.dumps(evidence, indent=2, default=str))

    # Report markdown.
    lines = []
    lines.append("# RIVA Phase 4 Multi-Channel Results (Measured)")
    lines.append("")
    lines.append(f"Loaded {expected_n} result cells ({len(settings)} settings × {len(seeds)} seeds × {len(methods)} methods) from `{cfg['paths']['work']}/results/`.")
    lines.append(f"Locked config `{cfg_path.relative_to(ROOT)}` sha256 `{evidence['config_sha256']}`; bootstrap B={boot_B}, seed={BOOT_SEED}.")
    lines.append("")
    lines.append("## Gate verdict")
    lines.append("")
    lines.append(f"- Overall superiority declared: **{overall_superior}**")
    lines.append(f"- Gate 1 per setting: `{setting_gate1_pass}`")
    lines.append(f"- Gate 2 (real-noise + domain-shift, >=2 primary datasets incl. MHIST and CAMELYON17/MIDOG): **{gate2}**; passed datasets: `{passed_datasets}`")
    lines.append(f"- Gate 3 (cost-ratio robustness): **{gate3}**")
    lines.append(f"- Gate 4 (source degradation, diagnostic on dev): **{gate4_diag_all}**")
    lines.append("")
    lines.append(f"Operationalization: {gate_verdict['operationalization']}")
    lines.append("")
    lines.append("## Primary outer worst-domain balanced-accuracy AULC")
    lines.append("")
    lines.append("| Setting | Method | Rank | AULC (mean ± SD) | Final worst BA | Final worst macro-F1 | Final worst ECE | Dev worst BA AULC (diag) |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for s in settings:
        for m in sorted(methods, key=lambda mm: summary[s][mm]["rank"]):
            r = summary[s][m]
            lines.append(
                f"| {s} | {m} | {r['rank']} | {r['aulc_ba_worst_mean']:.4f} ± {r['aulc_ba_worst_sd']:.4f} | "
                f"{r['final_ba_worst_mean']:.4f} | {r['final_macro_f1_worst_mean']:.4f} | "
                f"{r['final_ece_worst_mean']:.4f} | {r['dev_aulc_ba_worst_mean']:.4f} |"
            )
    lines.append("")
    lines.append("## Paired contrasts vs baseline class representatives")
    lines.append("")
    lines.append("| Setting | Class | Representative | Delta AULC | Bootstrap 95% CI | Boot p | Holm p | Gate1 pass |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for s in settings:
        for cls in CLASS_METHODS:
            c = contrasts_json[s]["class_contrasts"][cls]
            lines.append(
                f"| {s} | {cls} | {c['baseline']} | {c['delta_mean']:.4f} | "
                f"[{c['boot_ci_low']:.4f}, {c['boot_ci_high']:.4f}] | {c['boot_p']:.3g} | "
                f"{c['holm_p']:.3g} | {c['gate1_pass']} |"
            )
    lines.append("")
    lines.append("## Channel allocation and empirical cheap-label accuracy")
    lines.append("")
    lines.append("| Setting | Method | Cheap cost share | Expert cost share | Expert queries | Expert on minority | Expert on shifted | Cheap accuracy vs label | Cal pairs | Cert/fallback |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for s in settings:
        for m in [CANDIDATE, "riva_br_mc", "riva_br_cheap", "entropy_routed", "active_lab", "bait_channel", "entropy_expert", "entropy_cheap"]:
            r = summary[s][m]
            lines.append(
                f"| {s} | {m} | {r['cheap_cost_share_mean']:.3f} | {r['expert_cost_share_mean']:.3f} | "
                f"{r['expert_queries_mean']:.1f} | {r['expert_share_minority_mean']:.3f} | "
                f"{r['expert_share_shifted_mean']:.3f} | {r['cheap_acc_vs_label_mean']:.3f} | "
                f"{r['n_cal_pairs_mean']:.1f} | {r['certified_steps_mean']:.1f}/{r['fallback_steps_mean']:.1f} |"
            )
    lines.append("")
    lines.append("## Source degradation diagnostic (dev inner domains)")
    lines.append("")
    lines.append("| Setting | Class | Representative | Dev delta AULC | Dev bootstrap 95% CI | Significant loss |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for s in settings:
        for cls, c in contrasts_json[s]["gate4_dev_diagnostic"].items():
            lines.append(
                f"| {s} | {cls} | {c['baseline']} | {c['dev_delta_mean']:.4f} | "
                f"[{c['dev_boot_ci_low']:.4f}, {c['dev_boot_ci_high']:.4f}] | {c['significant_loss']} |"
            )
    lines.append("")
    lines.append("## Deliverables and limitations")
    lines.append("")
    lines.append("- Protocol: `docs/RIVA_PHASE4_MULTICHANNEL_PROTOCOL.md`")
    lines.append("- Evidence: `docs/evidence/riva_phase4_multichannel.json`")
    lines.append("- Tables: `paper/tables/riva_p4_mc_*.{csv,md,tex}`")
    lines.append("- Figures: `paper/figures/riva_p4_mc_*.{png,pdf}`")
    lines.append("- Peak memory was not instrumented (`not_measured`); runtime is `wall_seconds` recorded under shared-host CPU contention and is not a controlled timing comparison.")
    lines.append("- NuCLS unavailable; MHIST is the sole real multi-rater dataset. MHIST and MIDOG labels derive from the same recorded rater panel as the cheap channel (panel-overlap limitation); CAMELYON17 cheap noise is synthetic conditional with clean evaluation labels.")
    lines.append("- No independent held-out source split exists; Gate 4 is diagnostic on dev inner-domain metrics.")
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    for lim in evidence["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    lines.append("![AULC](../paper/figures/riva_p4_mc_aulc.png)")
    lines.append("![Gap to best baseline](../paper/figures/riva_p4_mc_gap_to_best.png)")
    lines.append("![Budget curves](../paper/figures/riva_p4_mc_budget_curves.png)")
    lines.append("![Channel allocation](../paper/figures/riva_p4_mc_channel_allocation.png)")
    lines.append("")
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines))

    print(json.dumps({
        "cells": expected_n,
        "overall_superiority_declared": overall_superior,
        "gate2": gate2,
        "gate3": gate3,
        "gate4_diag": gate4_diag_all,
        "passed_datasets": passed_datasets,
        "evidence": str(ev_path),
        "report": str(report_path),
    }, indent=2))


if __name__ == "__main__":
    main()
