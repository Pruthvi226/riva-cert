"""Phase 3 Stage A audit and Stage C failure diagnosis from saved artifacts.

Reads the completed benchmark artifacts only; does not fit or retrain models and
never feeds outer-domain labels into any acquisition analysis. Writes
docs/evidence/riva_phase3_diagnosis.json and prints a compact summary.
"""
from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_riva_pathology as rp  # noqa: E402

RES_DIR = ROOT / "runs" / "riva_pathology" / "results"
CFG = json.loads((ROOT / "configs" / "riva_pathology.json").read_text())
PATHOLOGY_SETTINGS = [
    ("camelyon17", "phikon"),
    ("camelyon17", "dinov2"),
    ("camelyon17_expanded", "dinov2"),
    ("mhist", "phikon"),
    ("mhist", "dinov2"),
    ("pcam", "phikon"),
    ("pcam", "dinov2"),
    ("pcam_expanded", "dinov2"),
]
RESULTS = {
    "riva": "Original RIVA",
    "riva_lap": "RIVA-L",
    "riva_cbpi": "RIVA-CBPI",
    "riva_cbpi_nr": "RIVA-CBPI-NR",
    "riva_br": "RIVA-BR",
    "entropy": "Entropy",
    "active_lab": "ActiveLab",
    "badge": "BADGE",
    "bait": "BAIT",
    "epig": "EPIG",
    "robust_eer": "Robust EER",
    "random": "Random",
    "core_set": "Core-set",
}
_NAME = re.compile(r"^(?P<dataset>.+?)__(?P<encoder>.+?)__seed(?P<seed>\d+)__(?P<method>.+)$")


def aulc(payload, key="balanced_accuracy_worst", split="outer"):
    curves = payload["curves"]
    xs = np.array([float(c["budget"]) for c in curves])
    ys = np.array([float(c[split][key]) for c in curves])
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    return float(fn(ys, xs) / (xs[-1] - xs[0])) if len(xs) > 1 and xs[-1] > xs[0] else float("nan")


def load_all():
    data = defaultdict(lambda: defaultdict(dict))
    for path in sorted(RES_DIR.glob("*__seed*__*.json")):
        m = _NAME.match(path.stem)
        if not m:
            continue
        ds, enc, sd, meth = m.group("dataset"), m.group("encoder"), int(m.group("seed")), m.group("method")
        data[(ds, enc)][meth][sd] = json.loads(path.read_text())
    return data


def paired(diffs):
    a = np.asarray(list(diffs), float)
    n = len(a)
    if n == 0:
        return {"mean": None, "n": 0}
    mean = float(a.mean())
    sd = float(a.std(ddof=1)) if n > 1 else float("nan")
    if n > 1 and sd > 0:
        tcrit = float(stats.t.ppf(0.975, n - 1))
        half = tcrit * sd / math.sqrt(n)
        p = float(stats.ttest_1samp(a, 0).pvalue)
    else:
        half = p = float("nan")
    return {"mean": mean, "sd": sd, "ci_low": mean - half, "ci_high": mean + half,
            "p": p, "wins": int((a > 0).sum()), "n": int(n)}


def compute_inventory(data):
    inv = {
        "acquisition_files": len(list(RES_DIR.glob("*__seed*__*.json"))) - 1,
        "dl_mlp_files": len(list((RES_DIR / "dl_mlp").glob("*.json"))),
        "dl_cnn_files": len(list((RES_DIR / "dl_cnn").glob("*.json"))),
        "settings": {},
    }
    for key in PATHOLOGY_SETTINGS:
        d = data.get(key, {})
        inv["settings"][f"{key[0]}__{key[1]}"] = {
            meth: len(seeds) for meth, seeds in sorted(d.items())
        }
    return inv


def claim_reproduction(data):
    out = {}
    # RIVA-L vs Original RIVA and strong baselines on the 8 pathology settings x 10 seeds.
    settings = []
    for key in PATHOLOGY_SETTINGS:
        d = data.get(key, {})
        if "riva_lap" in d and "riva" in d:
            seeds = sorted(set(d["riva_lap"]) & set(d["riva"]))
            if not seeds:
                continue
            a = {s: aulc(d["riva_lap"][s]) for s in seeds}
            b = {s: aulc(d["riva"][s]) for s in seeds}
            settings.append((key, seeds, a, b))
    diffs_lap = [a[s] - b[s] for _, _, a, b in settings for s in a]
    out["riva_lap_minus_riva"] = paired(diffs_lap)
    for base in ("entropy", "badge", "active_lab", "entropy"):
        vals = []
        for key, seeds, a, b in settings:
            d = data.get(key, {})
            if base not in d:
                continue
            ss = sorted(set(seeds) & set(d[base]))
            vals += [a[s] - aulc(d[base][s]) for s in ss]
        out[f"riva_lap_minus_{base}"] = paired(vals)
    # "at or above the best non-RIVA baseline in 0/8 settings"
    non_riva = ["random", "domain_random", "entropy", "margin", "badge", "coreset",
                "bald_laplace", "robust_eer", "active_lab", "bait", "epig"]
    ge_best = 0
    per_setting = {}
    for key in PATHOLOGY_SETTINGS:
        d = data.get(key, {})
        if "riva_lap" not in d:
            continue
        seeds = sorted(d["riva_lap"])
        a = np.mean([aulc(d["riva_lap"][s]) for s in seeds])
        best = max(np.mean([aulc(d[m][s]) for s in d[m]]) for m in non_riva if m in d and len(d[m]) >= len(seeds))
        per_setting[f"{key[0]}__{key[1]}"] = {"riva_lap": a, "best_non_riva": best,
                                              "gap": a - best}
        if a >= best:
            ge_best += 1
    out["riva_lap_at_or_above_best_non_riva_settings"] = ge_best
    out["riva_lap_per_setting"] = per_setting
    # Recompute stored Phase 2 pooled contrasts.
    p2_path = ROOT / "docs" / "evidence" / "riva_phase2.json"
    if p2_path.exists():
        p2 = json.loads(p2_path.read_text())
        checks = {}
        target = p2["target"]
        for m, stored in p2["pooled_contrasts"].items():
            diffs = []
            for key in PATHOLOGY_SETTINGS:
                d = data.get(key, {})
                if target in d and m in d:
                    SS = sorted(set(d[target]) & set(d[m]))
                    diffs += [aulc(d[target][s]) - aulc(d[m][s]) for s in SS]
            rec = paired(diffs)
            st = stored.get("aulc_outer_balanced_accuracy_worst", {})
            checks[m] = {"stored_mean": st.get("mean"), "recomputed_mean": rec["mean"],
                         "abs_diff": None if rec["mean"] is None else abs(rec["mean"] - float(st.get("mean")))}
        out["phase2_contrasts_check"] = checks
    return out


def _certificate_stats(data):
    agg = defaultdict(lambda: {"certified": 0, "fallback": 0, "hessian": 0, "n_files": 0, "eps": []})
    for f in sorted(RES_DIR.glob("*__seed*__*.json")):
        if f.name == "summary.json":
            continue
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        cert = d.get("certificate", {})
        meth = d.get("method", f.stem.split("__")[-1])
        rec = agg[meth]
        rec["certified"] += int(cert.get("certified_steps") or 0)
        rec["fallback"] += int(cert.get("fallback_steps") or 0)
        rec["hessian"] += int(cert.get("hessian_steps") or 0)
        rec["n_files"] += 1
        eps = cert.get("eps") or []
        if eps:
            rec["eps"].append(float(np.mean(eps)))
    out = {}
    for meth, r in agg.items():
        out[meth] = {k: r[k] for k in ("certified", "fallback", "hessian", "n_files")}
        out[meth]["eps_median"] = float(np.median(r["eps"])) if r["eps"] else None
    return out


def trajectory_diagnostics(data):
    """Acquisition-trajectory decomposition for complete 10-seed settings."""
    methods = ["riva", "riva_lap", "riva_cbpi", "riva_cbpi_nr", "entropy", "badge",
               "active_lab", "bait", "epig", "robust_eer"]
    rows = []
    for key in PATHOLOGY_SETTINGS:
        ds, enc = key
        d = data.get(key, {})
        man = dict(np.load(ROOT / "runs" / "riva_pathology" / "data" / ds / "manifest.npz",
                           allow_pickle=True))
        pool_global = np.flatnonzero(man["role"] == 0)
        pool_domain = man["domain"][pool_global].astype(int)
        pool_label = man["label"][pool_global].astype(int)
        metadata = {}
        try:
            z = rp._load_experiment_features(CFG, ds, enc, man)
            x_pool = np.column_stack([z, np.ones(len(z))])[pool_global]
            cov = x_pool.T @ x_pool / len(x_pool)
            lever = np.einsum("ij,jk,ik->i", x_pool, np.linalg.inv(cov + 0.1 * np.eye(cov.shape[0])), x_pool)
            metadata["leverage"] = lever
            metadata["leverage_median"] = float(np.median(lever))
        except Exception as exc:  # pragma: no cover - diagnostics only
            metadata["feature_error"] = str(exc)
        for meth in methods:
            if meth not in d:
                continue
            seeds = sorted(d[meth])
            if len(seeds) < 10:
                continue
            for s in seeds:
                npz_path = RES_DIR / f"{ds}__{enc}__seed{s}__{meth}.npz"
                if not npz_path.exists():
                    continue
                acq = np.load(npz_path)
                items = acq["acq_items"].astype(int)
                channels = acq["acq_channels"].astype(int)
                costs = acq["acq_costs"].astype(float)
                n_init = len(d[meth][s].get("initial_items", []))
                items_q, channels_q, costs_q = items[n_init:], channels[n_init:], costs[n_init:]
                if len(items_q) == 0:
                    continue
                seen = set()
                repeat_cost = 0.0
                unique_items = []
                for i, c, cost in zip(items_q, channels_q, costs_q):
                    if c == 0 and int(i) in seen:
                        repeat_cost += cost
                    else:
                        seen.add(int(i))
                        unique_items.append(int(i))
                uniq = np.unique(items_q) if len(items_q) else np.array([], int)
                uniq_set = set(int(u) for u in uniq)
                pos_rate = float(np.mean([pool_label[i] for i in uniq])) if len(uniq) else float("nan")
                doms = pool_domain[uniq]
                domains = np.unique(pool_domain)
                p = np.array([np.mean(doms == dom) for dom in domains])
                p = p[p > 0]
                dom_ent = float(-(p * np.log(p)).sum() / math.log(len(domains))) if len(domains) > 1 else 1.0
                lev_ratio = None
                if "leverage" in metadata and len(uniq):
                    lev_ratio = float(np.mean(metadata["leverage"][uniq]) / metadata["leverage_median"])
                payload = d[meth][s]
                rows.append({
                    "setting": f"{ds}__{enc}", "method": meth, "seed": s,
                    "aulc_outer_bacc_worst": aulc(payload),
                    "aulc_outer_brier_robust": aulc(payload, "brier_robust"),
                    "aulc_dev_bacc_worst": aulc(payload, "balanced_accuracy_worst", "dev"),
                    "aulc_dev_brier_robust": aulc(payload, "brier_robust", "dev"),
                    "repeat_cost_share": repeat_cost / max(float(costs_q.sum()), 1e-12),
                    "unique_item_rate": len(uniq) / max(len(items_q), 1),
                    "positive_rate": pos_rate,
                    "inner_domain_entropy": dom_ent,
                    "inner_domain_min_share": float(p.min()) if len(p) else None,
                    "leverage_ratio": lev_ratio,
                    "n_queries": int(len(items_q)),
                    "n_reference": int((channels_q == 1).sum()),
                })
    return rows


def risk_alignment(data):
    """How well does dev robust-Brier reduction track outer worst balanced-accuracy gain?"""
    all_d = []
    per_method = defaultdict(list)
    for key in PATHOLOGY_SETTINGS:
        for meth, seeds in data.get(key, {}).items():
            for s, payload in seeds.items():
                curves = payload["curves"]
                for c0, c1 in zip(curves[:-1], curves[1:]):
                    dbrier = float(c0["dev"]["brier_robust"]) - float(c1["dev"]["brier_robust"])
                    dba_dev = float(c1["dev"]["balanced_accuracy_worst"]) - float(c0["dev"]["balanced_accuracy_worst"])
                    dba = float(c1["outer"]["balanced_accuracy_worst"]) - float(c0["outer"]["balanced_accuracy_worst"])
                    rec = (dbrier, dba, dba_dev, f"{key[0]}__{key[1]}", meth)
                    all_d.append(rec)
                    per_method[meth].append((dbrier, dba))
    def corrs(pairs):
        if len(pairs) < 3:
            return {"n": len(pairs)}
        a = np.asarray([p[0] for p in pairs]); b = np.asarray([p[1] for p in pairs])
        if a.std() == 0 or b.std() == 0:
            return {"n": len(pairs)}
        return {"n": len(pairs), "pearson": float(stats.pearsonr(a, b)[0]),
                "spearman": float(stats.spearmanr(a, b)[0])}
    out = {"all_increments_dev_robust_brier_vs_outer_worst_bacc": corrs([(r[0], r[1]) for r in all_d]),
           "all_increments_dev_worst_bacc_vs_outer_worst_bacc": corrs([(r[2], r[1]) for r in all_d]),
           "per_method_dev_brier_vs_outer_bacc": {m: corrs(v) for m, v in sorted(per_method.items())}}
    # AULC-level alignment across complete settings and methods.
    pairs_b = []; pairs_ba = []
    for key in PATHOLOGY_SETTINGS:
        for meth, seeds in data.get(key, {}).items():
            if len(seeds) < 10:
                continue
            vals = [aulc(dict(payload)) for payload in seeds.values()]
            vb = [aulc(dict(payload), "brier_robust") for payload in seeds.values()]
            vd = [aulc(dict(payload), "balanced_accuracy_worst", "dev") for payload in seeds.values()]
            pairs_b.append((float(np.mean(vb)), float(np.mean(vals))))
            pairs_ba.append((float(np.mean(vd)), float(np.mean(vals))))
    out["setting_method_aulc_outer_brier_vs_outer_bacc"] = corrs(pairs_b)
    out["setting_method_aulc_dev_bacc_vs_outer_bacc"] = corrs(pairs_ba)
    return out


def summarize_rows(rows):
    by_meth = defaultdict(list)
    for r in rows:
        by_meth[r["method"]].append(r)
    out = {}
    for m, rs in by_meth.items():
        def mean(k):
            v = [x[k] for x in rs if x[k] is not None]
            return float(np.mean(v)) if v else None
        out[m] = {k: mean(k) for k in ("aulc_outer_bacc_worst", "aulc_outer_brier_robust",
                                       "aulc_dev_bacc_worst", "aulc_dev_brier_robust",
                                       "repeat_cost_share", "unique_item_rate", "positive_rate",
                                       "inner_domain_entropy", "inner_domain_min_share",
                                       "leverage_ratio")}
        out[m]["n_cells"] = len(rs)
    return out


def main():
    data = load_all()
    inv = compute_inventory(data)
    claims = claim_reproduction(data)
    cert = _certificate_stats(data)
    rows = trajectory_diagnostics(data)
    align = risk_alignment(data)
    result = {"inventory": inv, "claim_reproduction": claims,
              "certificate": cert, "trajectory_summary": summarize_rows(rows),
              "risk_alignment": align}
    out_path = ROOT / "docs" / "evidence" / "riva_phase3_diagnosis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    print("wrote", out_path.relative_to(ROOT))
    print("inventory acq/dlmlp/dlcnn", inv["acquisition_files"], inv["dl_mlp_files"], inv["dl_cnn_files"])
    print("RIVA-L minus RIVA", {k: round(v, 4) if isinstance(v, float) else v for k, v in claims["riva_lap_minus_riva"].items()})
    for b in ("entropy", "badge", "active_lab"):
        print(f"RIVA-L minus {b}", {k: round(v, 4) if isinstance(v, float) else v for k, v in claims[f"riva_lap_minus_{b}"].items()})
    print("RIVA-L >= best non-RIVA settings:", claims["riva_lap_at_or_above_best_non_riva_settings"])
    if "phase2_contrasts_check" in claims:
        print("Phase2 stored vs recomputed:", {m: round(v["abs_diff"], 6) if v["abs_diff"] is not None else None
                                                for m, v in claims["phase2_contrasts_check"].items()})
    tot = {k: sum(v[k] for v in cert.values()) for k in ("certified", "fallback", "hessian", "n_files")}
    print("certificate totals", tot)
    print("risk alignment", json.dumps(align, indent=1))


if __name__ == "__main__":
    main()
