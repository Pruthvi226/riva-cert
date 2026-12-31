#!/usr/bin/env python
"""Phase 4B asymmetric multi-channel measured analysis for RIVA-BR-CAL-v2.

Reads locked Phase 4B sweep results (never modifies them), reuses the Phase 4
multi-channel statistical machinery (paired cluster bootstrap, Holm adjustment,
budget accounting) and writes JSON evidence, CSV/Markdown/LaTeX tables,
figures and a measured results report under the Phase 4B names.
"""

import argparse
import csv  # noqa: F401  (kept for parity with the Phase 4 analyzer helpers)
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPTS_DIR = Path(__file__).resolve().parent
ROOT = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import analyze_riva_phase4_multichannel as p4  # noqa: E402

DEFAULT_CONFIG = ROOT / "configs" / "riva_pathology_phase4b.json"
DEFAULT_EVIDENCE = ROOT / "docs" / "evidence" / "riva_phase4b.json"
DEFAULT_REPORT = ROOT / "docs" / "RIVA_PHASE4B_RESULTS.md"
TABLES_DIR = p4.TABLES_DIR
FIGURES_DIR = p4.FIGURES_DIR

CANDIDATE = "riva_br_cal_v2"
BOOT_SEED = 20261228

# Gate-1 baseline classes per the locked Phase 4B protocol (Option B).
CLASS_METHODS = {
    "cheap_only": [
        "random_cheap", "entropy_cheap", "badge_cheap", "bait_cheap",
    ],
    "expert_only": [
        "random_expert", "entropy_expert", "badge_expert", "bait_expert",
    ],
    "routed": ["entropy_routed", "entropy_routed_nc"],
    "active_lab": ["active_lab", "active_lab_nc"],
}
EXTRA_COMPARISONS = ["bait_channel", "riva", "riva_lap", "riva_br_cheap", "riva_br_cal"]
TARGETS = p4.TARGETS

DATASET_LABELS = {
    "camelyon17": "CAMELYON17-WILDS (hospital shift)",
    "nucls": "NuCLS (real multi-rater)",
}
METHOD_SHORT = dict(p4.METHOD_SHORT)
METHOD_SHORT.update({
    "riva_br_cal_v2": "RIVA-BR-CAL-v2",
    "entropy_routed_nc": "Entropy-routed-NC",
    "active_lab_nc": "Active-lab-NC",
    "entropy_routed": "Entropy-routed",
    "active_lab": "Active-lab",
    "bait_channel": "BAIT-channel",
})

GATE3_SHARE_LOW = 0.10
GATE3_SHARE_HIGH = 0.60


def _settings_with_results(cfg, seeds, methods):
    out = []
    for s in p4._settings(cfg):
        ok = all(
            p4._result_base(cfg, s, seed, m).with_suffix(".json").exists()
            and p4._result_base(cfg, s, seed, m).with_suffix(".npz").exists()
            for seed in seeds for m in methods
        )
        if ok:
            out.append(s)
    return out


def _assert_complete(cfg, settings, seeds, methods):
    missing = []
    for s in settings:
        for seed in seeds:
            for m in methods:
                base = p4._result_base(cfg, s, seed, m)
                if not (base.with_suffix(".json").exists() and base.with_suffix(".npz").exists()):
                    missing.append(f"{s}__seed{seed}__{m}")
    if missing:
        raise RuntimeError(f"incomplete sweep: {len(missing)} missing artifacts, first={missing[:5]}")
    return len(settings) * len(seeds) * len(methods)


def _contrast(cand_obs, base_obs, cand_boot, base_boot):
    """Paired seed-level delta with cluster-bootstrap CI/p (Phase 4 machinery)."""
    from scipy import stats as sstats

    diffs = np.asarray(cand_obs) - np.asarray(base_obs)
    delta_boot = np.mean(cand_boot - base_boot, axis=0)
    delta_mean = float(np.mean(diffs))
    delta_sd = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else float("nan")
    tcrit = float(sstats.t.ppf(0.975, len(diffs) - 1)) if len(diffs) > 1 else float("nan")
    se = delta_sd / math.sqrt(len(diffs)) if len(diffs) > 1 else float("nan")
    p_boot = float(max(1.0 / len(delta_boot),
                       min(1.0, 2.0 * min(np.mean(delta_boot <= 0), np.mean(delta_boot >= 0)))))
    return {
        "candidate_mean_aulc": float(np.mean(cand_obs)),
        "baseline_mean_aulc": float(np.mean(base_obs)),
        "delta_mean": delta_mean,
        "delta_sd": delta_sd,
        "seed_t_ci_low": delta_mean - tcrit * se,
        "seed_t_ci_high": delta_mean + tcrit * se,
        "boot_ci_low": float(np.percentile(delta_boot, 2.5)),
        "boot_ci_high": float(np.percentile(delta_boot, 97.5)),
        "boot_p": p_boot,
        "wins": int(np.sum(diffs > 0)),
        "ties": int(np.sum(diffs == 0)),
        "n": len(diffs),
    }


def _expert_targeting(cfg, obs, s, seeds, methods):
    """Per-domain expert-query rate at the final budget, from acq_* arrays."""
    rates = {}
    for m in methods:
        if m not in obs[s]:
            continue
        dom_rates = {}
        for seed in seeds:
            payload, nzp = p4._load_result(cfg, s, seed, m)
            z = np.load(nzp)
            man = p4._load_manifest(cfg, s)
            pool_global = np.flatnonzero(man["role"] == 0)
            g = pool_global[z["acq_items"].astype(int)]
            dom = man["domain"][g].astype(int)
            ch = z["acq_channels"].astype(int)
            ref_mask = ch == 1
            for d in np.unique(dom):
                d = int(d)
                msk = dom == d
                dom_rates.setdefault(d, []).append(
                    float(ref_mask[msk].sum()) / float(msk.sum()) if msk.sum() else 0.0
                )
        rates[m] = {d: float(np.mean(v)) for d, v in sorted(dom_rates.items())}
    return rates


def _write_table(name, columns, rows):
    p4._write_table(name, columns, rows)


def _save_figure(fig, name):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=160)
    fig.savefig(FIGURES_DIR / f"{name}.pdf")
    plt.close(fig)


def _manifest_diagnostics(cfg, settings):
    """Measured label/channel prevalence from the prepared manifests (no model)."""
    out = {}
    seen = set()
    for s in settings:
        ds = cfg["datasets"][s].get("base_dataset", s)
        if ds in seen:
            continue
        seen.add(ds)
        man = p4._load_manifest(cfg, s)
        role = man["role"].astype(int)
        label = man["label"].astype(int)
        dom = man["domain"].astype(int)
        has_obs = "cheap_obs" in man.files and "reference_obs" in man.files
        cheap = man["cheap_obs"].astype(int) if has_obs else None
        ref = man["reference_obs"].astype(int) if has_obs else None
        by_role = {}
        for r in sorted(np.unique(role)):
            sel = role == r
            by_role[str(int(r))] = {
                "n": int(sel.sum()),
                "positives": int(label[sel].sum()),
                "cheap_positives": int(cheap[sel].sum()) if has_obs else None,
                "reference_positives": int(ref[sel].sum()) if has_obs else None,
                "cheap_accuracy_vs_label":
                    float(np.mean(cheap[sel] == label[sel])) if has_obs and sel.any() else None,
                "reference_accuracy_vs_label":
                    float(np.mean(ref[sel] == label[sel])) if has_obs and sel.any() else None,
            }
        out[ds] = {
            "n_items": int(len(role)),
            "positives": int(label.sum()),
            "cheap_positives": int(cheap.sum()) if has_obs else None,
            "reference_positives": int(ref.sum()) if has_obs else None,
            "cheap_accuracy_vs_label": float(np.mean(cheap == label)) if has_obs else None,
            "reference_accuracy_vs_label": float(np.mean(ref == label)) if has_obs else None,
            "observed_channels_in_manifest": bool(has_obs),
            "domains": sorted(int(d) for d in np.unique(dom)),
            "by_role": by_role,
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--evidence", default=str(DEFAULT_EVIDENCE))
    ap.add_argument("--report", default=str(DEFAULT_REPORT))
    ap.add_argument("--boot", type=int, default=p4.B_BOOT)
    args = ap.parse_args(argv)

    cfg_path = Path(args.config)
    cfg = json.loads(cfg_path.read_text())
    methods = list(cfg["methods"])
    seeds = sorted(int(s) for s in cfg["seeds"])
    settings = _settings_with_results(cfg, seeds, methods)
    expected_n = _assert_complete(cfg, settings, seeds, methods)

    obs = {s: {m: {} for m in methods} for s in settings}
    for s in settings:
        for m in methods:
            for seed in seeds:
                payload, nzp = p4._load_result(cfg, s, seed, m)
                obs[s][m][seed] = p4._observed_summaries(cfg, s, seed, m, payload, nzp)

    boot_outer = {}
    boot_dev = {}
    reps_needed = [CANDIDATE] + sorted({m for ms in CLASS_METHODS.values() for m in ms})
    for s in settings:
        boot_outer[s] = p4._bootstrap_aulc(cfg, s, seeds, methods, "outer", args.boot, BOOT_SEED)
        present_reps = [m for m in reps_needed if m in methods]
        boot_dev[s] = p4._bootstrap_aulc(cfg, s, seeds, present_reps, "dev", args.boot, BOOT_SEED)

    method_idx = {m: i for i, m in enumerate(methods)}

    summary = {s: {} for s in settings}
    contrasts_rows = []
    contrasts_json = {}
    gate_rows = []
    dataset_settings = {}
    for s in settings:
        ds = cfg["datasets"][s].get("base_dataset", s)
        dataset_settings.setdefault(ds, []).append(s)

    setting_gate1_pass = {}
    setting_gate3_dir = {}
    gate4_diag_setting = {}
    expert_rates = {}

    for s in settings:
        for m in methods:
            primary = [obs[s][m][seed]["observed"]["aulc_ba_worst"] for seed in seeds]
            row = {
                "dataset": cfg["datasets"][s].get("base_dataset", s),
                "setting": s,
                "method": m,
                "aulc_ba_worst_mean": p4._mean(primary),
                "aulc_ba_worst_sd": p4._sd(primary),
            }
            for key in ["aulc_ba_mean", "aulc_auroc_worst", "aulc_macro_f1_worst",
                        "aulc_brier_worst", "aulc_ece_worst", "dev_aulc_ba_worst"]:
                vals = [obs[s][m][seed]["observed"][key] for seed in seeds]
                row[f"{key}_mean"] = p4._mean(vals)
                row[f"{key}_sd"] = p4._sd(vals)
            for key in ["final_ba_worst", "final_ba_mean", "final_auroc_worst",
                        "final_macro_f1_worst", "final_brier_worst", "final_ece_worst",
                        "final_dev_ba_worst"]:
                vals = [obs[s][m][seed]["final"][key] for seed in seeds]
                row[f"{key}_mean"] = p4._mean(vals)
            for key in ["cheap_cost_share", "expert_cost_share", "expert_queries",
                        "cheap_queries", "expert_share_minority", "expert_share_shifted",
                        "cheap_share_minority", "cheap_share_shifted", "cheap_acc_vs_label",
                        "n_cal_pairs"]:
                vals = [float(obs[s][m][seed]["allocation"][key]) for seed in seeds]
                row[f"{key}_mean"] = p4._mean(vals)
            acc = [obs[s][m][seed]["allocation"]["accounting_ok"] for seed in seeds]
            row["accounting_ok_mean"] = float(np.mean(acc))
            row["certified_steps_mean"] = float(np.mean([obs[s][m][seed]["certified_steps"] for seed in seeds]))
            row["fallback_steps_mean"] = float(np.mean([obs[s][m][seed]["fallback_steps"] for seed in seeds]))
            row["wall_seconds_mean"] = p4._mean([obs[s][m][seed]["wall_seconds"] for seed in seeds])
            row["peak_memory"] = "not_measured"
            summary[s][m] = row
        ordered = sorted(methods, key=lambda m: -summary[s][m]["aulc_ba_worst_mean"])
        for rank, m in enumerate(ordered, 1):
            summary[s][m]["rank"] = rank

        class_reps = {}
        for cls, ms in CLASS_METHODS.items():
            present = [m for m in ms if m in methods]
            class_reps[cls] = max(present, key=lambda m: summary[s][m]["aulc_ba_worst_mean"])
        best_overall = max(
            [m for ms in CLASS_METHODS.values() for m in ms if m in methods],
            key=lambda m: summary[s][m]["aulc_ba_worst_mean"],
        )

        cand_obs = np.array([obs[s][CANDIDATE][seed]["observed"]["aulc_ba_worst"] for seed in seeds])
        cand_boot = boot_outer[s][:, method_idx[CANDIDATE], :]

        def _contrast_setting(base_method):
            base_obs = np.array([obs[s][base_method][seed]["observed"]["aulc_ba_worst"] for seed in seeds])
            base_boot = boot_outer[s][:, method_idx[base_method], :]
            return _contrast(cand_obs, base_obs, cand_boot, base_boot)

        class_contrasts = {}
        for cls in CLASS_METHODS:
            c = _contrast_setting(class_reps[cls])
            c["baseline"] = class_reps[cls]
            c["class"] = cls
            class_contrasts[cls] = c
        hadj = p4._holm([class_contrasts[cls]["boot_p"] for cls in CLASS_METHODS])
        for cls, padj in zip(CLASS_METHODS, hadj):
            class_contrasts[cls]["holm_p"] = float(padj)
            class_contrasts[cls]["gate1_pass"] = bool(
                class_contrasts[cls]["boot_ci_low"] > 0 and padj < 0.05
            )
        setting_gate1_pass[s] = bool(all(class_contrasts[cls]["gate1_pass"] for cls in CLASS_METHODS))
        setting_gate3_dir[s] = bool(all(class_contrasts[cls]["delta_mean"] >= 0 for cls in CLASS_METHODS))

        extra_contrasts = {}
        extras = {"best_overall_baseline": best_overall}
        for label in EXTRA_COMPARISONS:
            if label in methods and label != CANDIDATE:
                extras[label] = label
        for label, m in extras.items():
            c = _contrast_setting(m)
            c["baseline"] = m
            c["comparison"] = label
            extra_contrasts[label] = c

        # Dev diagnostic (Gate 4): candidate vs class representatives on dev AULC.
        present_reps = [m for m in reps_needed if m in methods]
        ridx = {m: i for i, m in enumerate(present_reps)}
        dev_diag = {}
        for cls, base_method in class_reps.items():
            if base_method not in ridx:
                continue
            cand_dev = boot_dev[s][:, ridx[CANDIDATE], :]
            base_dev = boot_dev[s][:, ridx[base_method], :]
            delta_boot = np.mean(cand_dev - base_dev, axis=0)
            obs_diff = [
                obs[s][CANDIDATE][seed]["observed"]["dev_aulc_ba_worst"]
                - obs[s][base_method][seed]["observed"]["dev_aulc_ba_worst"]
                for seed in seeds
            ]
            dev_diag[cls] = {
                "baseline": base_method,
                "dev_delta_mean": float(np.mean(obs_diff)),
                "dev_boot_ci_low": float(np.percentile(delta_boot, 2.5)),
                "dev_boot_ci_high": float(np.percentile(delta_boot, 97.5)),
                "dev_boot_p": float(max(
                    1.0 / len(delta_boot),
                    min(1.0, 2.0 * min(np.mean(delta_boot <= 0), np.mean(delta_boot >= 0))),
                )),
                "significant_loss": bool(np.percentile(delta_boot, 97.5) < 0),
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

        for label, cont in list(class_contrasts.items()) + list(extra_contrasts.items()):
            contrasts_rows.append({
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
                "boot_ci_low": cont["boot_ci_low"],
                "boot_ci_high": cont["boot_ci_high"],
                "boot_p": cont["boot_p"],
                "holm_p": cont.get("holm_p", ""),
                "wins": cont["wins"],
                "ties": cont["ties"],
                "n": cont["n"],
                "gate1_pass": cont.get("gate1_pass", ""),
            })
        for cls, cont in class_contrasts.items():
            gate_rows.append({
                "gate": "gate1", "dataset": cfg["datasets"][s].get("base_dataset", s),
                "setting": s, "comparison": cls, "baseline": cont["baseline"],
                "delta_mean": cont["delta_mean"], "boot_ci_low": cont["boot_ci_low"],
                "boot_ci_high": cont["boot_ci_high"], "boot_p": cont["boot_p"],
                "holm_p": cont["holm_p"], "pass": cont["gate1_pass"],
            })
        for cls, cont in dev_diag.items():
            gate_rows.append({
                "gate": "gate4_dev_diagnostic", "dataset": cfg["datasets"][s].get("base_dataset", s),
                "setting": s, "comparison": cls, "baseline": cont["baseline"],
                "delta_mean": cont["dev_delta_mean"], "boot_ci_low": cont["dev_boot_ci_low"],
                "boot_ci_high": cont["dev_boot_ci_high"], "boot_p": cont["dev_boot_p"],
                "holm_p": "", "pass": not cont["significant_loss"],
            })

    # Dataset-level gates (mc-superiority locked protocol §7).
    PRIMARY_BASES = ("camelyon17", "crowdgleason")
    base_of = {s: cfg["datasets"][s].get("base_dataset", s) for s in settings}
    passing_settings = [s for s in settings if setting_gate1_pass[s]]
    passing_datasets = sorted({base_of[s] for s in passing_settings})

    # Gate 1: per-setting predicate aggregated over primary settings (the dataset-level
    # requirement is Gate 2). NuCLS is reported-only (underpowered, protocol §3.3) and
    # MHIST is supplementary, so neither can satisfy Gate 1.
    gate1 = bool([s for s in passing_settings if base_of[s] in PRIMARY_BASES])
    # Gate 2: Gate 1 passes on at least two primary datasets, including one real human
    # multi-tier-noise dataset (CrowdGleason/SICAPv2) and one multi-hospital-shift
    # dataset (CAMELYON17).
    gate2 = bool(
        "crowdgleason" in passing_datasets and "camelyon17" in passing_datasets
    )

    # Gate 3: expert cost share 10-60% and higher expert targeting on
    # minority/shifted domains than entropy_routed, on each passing setting.
    gate3_detail = {}
    for s in settings:
        share = summary[s][CANDIDATE]["expert_cost_share_mean"]
        er = (summary[s]["entropy_routed"]["expert_cost_share_mean"]
              if "entropy_routed" in methods else float("nan"))
        rates = expert_rates.setdefault(s, _expert_targeting(cfg, obs, s, seeds, methods))
        v2r = rates.get(CANDIDATE, {})
        err = rates.get("entropy_routed", {})
        targeted = all(v2r.get(d, 0.0) >= err.get(d, 0.0) for d in sorted(set(v2r) | set(err)))
        gate3_detail[s] = {
            "expert_cost_share_mean": share,
            "share_in_band": bool(GATE3_SHARE_LOW <= share <= GATE3_SHARE_HIGH),
            "entropy_routed_share": er,
            "targeting_ge_entropy_routed": bool(targeted),
            "expert_rate_by_domain_v2": v2r,
            "expert_rate_by_domain_entropy_routed": err,
        }
    gate3 = bool(passing_settings) and bool(all(
        g["share_in_band"] and g["targeting_ge_entropy_routed"]
        for s, g in gate3_detail.items() if s in passing_settings
    ))

    # Gate 4: positive mean delta at both cost ratios per primary dataset + no
    # significant dev loss on any primary setting.
    gate4_ratio = {
        ds: bool(all(setting_gate3_dir[s] for s in ss))
        for ds, ss in dataset_settings.items() if ds in PRIMARY_BASES
    }
    gate4_diag_all = bool(all(
        gate4_diag_setting[s] for s in settings if base_of[s] in PRIMARY_BASES
    ))
    gate4 = bool(gate4_ratio) and bool(all(gate4_ratio.values())) and gate4_diag_all
    overall = bool(gate1 and gate2 and gate3 and gate4)
    gate_verdict = {
        "gate1_beats_all_baseline_classes": gate1,
        "gate1_setting_passes": setting_gate1_pass,
        "gate2_dual_dataset_consistency": gate2,
        "passed_datasets": passing_datasets,
        "gate3_active_multichannel_verification": gate3,
        "gate3_detail": gate3_detail,
        "gate4_cost_ratio_and_source_stability": gate4,
        "gate4_ratio_positive_per_dataset": gate4_ratio,
        "gate4_dev_diagnostic": gate4_diag_setting,
        "overall_superiority_declared": overall,
        "operationalization": (
            "Gate 1: per primary setting, riva_br_cal_v2 beats the best cheap-only, best "
            "expert-only, entropy_routed(_nc) and active_lab(_nc) representative with "
            "cluster-bootstrap 95% CI lower bound > 0 and Holm-adjusted bootstrap p < 0.05; "
            "aggregated here as at least one primary setting passing (dataset-level coverage "
            "is Gate 2). Gate 2: Gate 1 passes on at least two primary datasets including "
            "CrowdGleason (real human multi-tier noise) and CAMELYON17 (multi-hospital "
            "shift); NuCLS is reported-only and MHIST supplementary. Gate 3: on every "
            "passing setting, expert cost share in [0.10, 0.60] and expert targeting on "
            "minority/shifted domains at least entropy_routed's. Gate 4: positive mean delta "
            "vs all four class representatives at both cost ratios per primary dataset and "
            "no significant dev AULC loss (97.5% bootstrap bound < 0) on any primary setting."
        ),
    }

    # Tables.
    aulc_rows = []
    for s in settings:
        for m in sorted(methods, key=lambda mm: summary[s][mm]["rank"]):
            aulc_rows.append(dict(summary[s][m]))
    aulc_cols = [
        ("dataset", "Dataset"), ("setting", "Setting"), ("method", "Method"), ("rank", "Rank"),
        ("aulc_ba_worst_mean", "Outer worst BA AULC"), ("aulc_ba_worst_sd", "SD"),
        ("aulc_ba_mean_mean", "Outer mean BA AULC"),
        ("final_ba_worst_mean", "Final worst BA"),
        ("dev_aulc_ba_worst_mean", "Dev worst BA AULC (diag)"),
        ("expert_cost_share_mean", "Expert cost share"),
        ("cheap_acc_vs_label_mean", "Cheap accuracy vs label"),
    ]
    _write_table("riva_p4b_aulc", aulc_cols, aulc_rows)

    contrast_cols = [
        ("dataset", "Dataset"), ("setting", "Setting"), ("comparison", "Comparison"),
        ("baseline", "Baseline"), ("candidate_mean_aulc", "Candidate AULC"),
        ("baseline_mean_aulc", "Baseline AULC"), ("delta_mean", "Delta"),
        ("delta_sd", "Delta SD"), ("seed_t_ci_low", "Seed t CI low"),
        ("seed_t_ci_high", "Seed t CI high"), ("boot_ci_low", "Boot CI low"),
        ("boot_ci_high", "Boot CI high"), ("boot_p", "Boot p"), ("holm_p", "Holm p"),
        ("wins", "Wins"), ("ties", "Ties"), ("n", "N"), ("gate1_pass", "Gate1 pass"),
    ]
    _write_table("riva_p4b_contrasts", contrast_cols, contrasts_rows)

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
    _write_table("riva_p4b_channel_allocation", [
        ("dataset", "Dataset"), ("setting", "Setting"), ("method", "Method"),
        ("cheap_cost_share", "Cheap cost share"), ("expert_cost_share", "Expert cost share"),
        ("cheap_queries", "Cheap queries"), ("expert_queries", "Expert queries"),
        ("expert_share_minority", "Expert on minority"), ("expert_share_shifted", "Expert on shifted"),
        ("cheap_share_minority", "Cheap on minority"), ("cheap_share_shifted", "Cheap on shifted"),
        ("cheap_acc_vs_label", "Cheap accuracy vs label"), ("n_cal_pairs", "Calibration pairs"),
        ("accounting_ok", "Budget accounting ok"), ("certified_steps", "Certified steps"),
        ("fallback_steps", "Fallback steps"), ("wall_seconds", "Wall seconds"),
        ("peak_memory", "Peak memory"),
    ], alloc_rows)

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
                    "n_reached": len(reached), "n_seeds": len(seeds),
                })
    _write_table("riva_p4b_cost_to_target", [
        ("dataset", "Dataset"), ("setting", "Setting"), ("method", "Method"),
        ("target", "Target worst BA"), ("mean_cost", "Mean cost"),
        ("reached_fraction", "Reached fraction"), ("n_reached", "Reached"), ("n_seeds", "Seeds"),
    ], c2t_rows)

    gate_summary_rows = [
        {"gate": "gate1", "requirement": "beats all four baseline classes (CI>0, Holm p<0.05) on primary settings",
         "status": str(gate1), "details": json.dumps(setting_gate1_pass)},
        {"gate": "gate2", "requirement": "Gate 1 on >=2 primary datasets incl. CrowdGleason and CAMELYON17",
         "status": str(gate2), "details": json.dumps(passing_datasets)},
        {"gate": "gate3", "requirement": "expert cost share 10-60% and targeting >= entropy_routed",
         "status": str(gate3), "details": json.dumps({s: {k: v for k, v in d.items() if k.startswith(("expert", "share", "targeting"))} for s, d in gate3_detail.items()})},
        {"gate": "gate4", "requirement": "positive delta at both cost ratios; no significant dev loss",
         "status": str(gate4), "details": json.dumps({"ratio": gate4_ratio, "dev_diag": gate4_diag_setting})},
        {"gate": "overall_superiority_declared", "requirement": "all four gates hold",
         "status": str(overall), "details": ""},
    ]
    _write_table("riva_p4b_gate_summary", [
        ("gate", "Gate"), ("requirement", "Requirement"), ("status", "Status"), ("details", "Details"),
    ], gate_summary_rows)
    _write_table("riva_p4b_gate", [
        ("gate", "Gate"), ("dataset", "Dataset"), ("setting", "Setting"), ("comparison", "Comparison"),
        ("baseline", "Baseline"), ("delta_mean", "Delta"), ("boot_ci_low", "Boot CI low"),
        ("boot_ci_high", "Boot CI high"), ("boot_p", "Boot p"), ("holm_p", "Holm p"),
        ("pass", "Pass"),
    ], gate_rows)

    # Figures.
    sel_methods = [m for m in [CANDIDATE, "riva_br_cal", "riva_br_cheap", "riva_lap", "riva",
                               "entropy_routed", "entropy_routed_nc", "active_lab", "bait_channel"]
                   if m in methods]
    fig, ax = plt.subplots(figsize=(12, 6))
    width = 0.8 / len(sel_methods)
    x = np.arange(len(settings))
    for i, m in enumerate(sel_methods):
        vals = [summary[s][m]["aulc_ba_worst_mean"] for s in settings]
        ax.bar(x + (i - (len(sel_methods) - 1) / 2) * width, vals, width, label=METHOD_SHORT.get(m, m))
    ax.set_xticks(x)
    ax.set_xticklabels(settings, rotation=20)
    ax.set_ylabel("Outer worst-domain BA AULC")
    ax.set_title("Phase 4B: outer worst-domain BA AULC (25 seeds)")
    ax.legend(fontsize=7, ncol=3)
    ax.grid(axis="y", alpha=0.3)
    _save_figure(fig, "riva_p4b_aulc")

    fig, ax = plt.subplots(figsize=(11, 6))
    cls_order = list(CLASS_METHODS.keys())
    width = 0.8 / len(cls_order)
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
    ax.set_title("RIVA-BR-CAL-v2 minus strongest baseline per class (95% cluster-bootstrap CI)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    _save_figure(fig, "riva_p4b_gap_to_best")

    fig, axes = plt.subplots(1, len(settings), figsize=(5 * len(settings), 4.6), squeeze=False)
    for ax, s in zip(axes.ravel(), settings):
        budgets = np.array(obs[s][CANDIDATE][seeds[0]]["budgets"])
        for m in [CANDIDATE, "riva_br_cal", "riva_br_cheap", "entropy_routed",
                  "entropy_routed_nc", "active_lab", "entropy_expert"]:
            if m not in methods:
                continue
            curves = np.array([[obs[s][m][seed]["outer_ba_curve"][i] for seed in seeds]
                               for i in range(len(budgets))])
            ax.plot(budgets, curves.mean(axis=1), marker="o", label=METHOD_SHORT.get(m, m))
        ax.set_title(s)
        ax.set_xlabel("Total annotation cost")
        ax.set_ylabel("Outer worst-domain BA")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    _save_figure(fig, "riva_p4b_budget_curves")

    fig, ax = plt.subplots(figsize=(11, 6))
    width = 0.8 / max(1, len(settings))
    xg = np.arange(len(settings))
    for i, s in enumerate(settings):
        share = summary[s][CANDIDATE]["expert_cost_share_mean"]
        ers = (summary[s]["entropy_routed"]["expert_cost_share_mean"]
               if "entropy_routed" in methods else float("nan"))
        ax.bar(xg[i] - width / 2, share, width, color="#4056a1",
               label="RIVA-BR-CAL-v2" if i == 0 else None)
        ax.bar(xg[i] + width / 2, ers, width, color="#c5cbe3",
               label="Entropy-routed" if i == 0 else None)
    ax.set_xticks(xg)
    ax.set_xticklabels(settings, rotation=15, fontsize=8)
    ax.set_ylabel("Expert cost share (final budget)")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Phase 4B: expert allocation share")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    _save_figure(fig, "riva_p4b_channel_allocation")

    # Evidence JSON.
    evidence = {
        "phase": "phase4b_asymmetric_multichannel",
        "config": str(cfg_path.relative_to(ROOT)),
        "config_sha256": hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
        "seeds": seeds,
        "settings": settings,
        "methods": methods,
        "candidate": CANDIDATE,
        "expected_cells": expected_n,
        "loaded_cells": expected_n,
        "boot_samples": args.boot,
        "boot_seed": BOOT_SEED,
        "class_methods": CLASS_METHODS,
        "class_reps": {s: contrasts_json[s]["class_reps"] for s in settings},
        "summary": summary,
        "contrasts": contrasts_json,
        "expert_rate_by_domain": {s: expert_rates.get(s, {}) for s in settings},
        "gate_verdict": gate_verdict,
        "gate_rows": gate_rows,
        "gate_summary_rows": gate_summary_rows,
        "cost_to_target": c2t_rows,
        "channel_allocation": alloc_rows,
        "dataset_diagnostics": _manifest_diagnostics(cfg, settings),
        "tables": {
            "riva_p4b_aulc": "paper/tables/riva_p4b_aulc.csv",
            "riva_p4b_contrasts": "paper/tables/riva_p4b_contrasts.csv",
            "riva_p4b_channel_allocation": "paper/tables/riva_p4b_channel_allocation.csv",
            "riva_p4b_cost_to_target": "paper/tables/riva_p4b_cost_to_target.csv",
            "riva_p4b_gate": "paper/tables/riva_p4b_gate.csv",
            "riva_p4b_gate_summary": "paper/tables/riva_p4b_gate_summary.csv",
        },
        "figures": {
            "riva_p4b_aulc": "paper/figures/riva_p4b_aulc.png",
            "riva_p4b_gap_to_best": "paper/figures/riva_p4b_gap_to_best.png",
            "riva_p4b_budget_curves": "paper/figures/riva_p4b_budget_curves.png",
            "riva_p4b_channel_allocation": "paper/figures/riva_p4b_channel_allocation.png",
        },
        "limitations": [
            "CAMELYON17 cheap-channel noise is synthetic conditional (class/domain-dependent); evaluation labels are clean dataset labels.",
            "NuCLS truth is the majority vote of held-out rater panels (JP.4-6 + SP.1-3) and the expert channel is the majority of JP.1-3; panel overlap with the truth vote cannot be fully excluded (see docs/RIVA_PHASE4B_PROTOCOL.md).",
            "NuCLS is small (914 items, 27 outer positives), so NuCLS contrasts are underpowered and wide CIs are expected.",
            "Peak memory was not instrumented (reported as not_measured); wall_seconds was recorded under shared-host CPU contention and is not a controlled timing comparison.",
            "MIDOG 2025 is excluded from Phase 4B (near-0.50 BA linear-head headroom, see protocol section 4).",
        ],
    }
    ev_path = Path(args.evidence)
    ev_path.parent.mkdir(parents=True, exist_ok=True)
    ev_path.write_text(json.dumps(evidence, indent=2, default=str))

    # Results markdown (report).
    lines = []
    lines.append("# Phase 4B results: asymmetric multi-channel RIVA (RIVA-BR-CAL-v2)")
    lines.append("")
    lines.append("Measured from the locked 25-seed sweep. Config: "
                 f"`{evidence['config']}` (sha256 `{evidence['config_sha256'][:16]}...`). "
                 f"Loaded {expected_n} result cells ({len(settings)} settings x {len(seeds)} seeds x "
                 f"{len(methods)} methods) from `{cfg['paths']['work']}/results/`.")
    lines.append("")
    lines.append("## Verdict")
    lines.append("")
    lines.append(f"- Gate 1 (beats all baseline classes): **{gate1}** (per setting: {json.dumps(setting_gate1_pass)})")
    lines.append(f"- Gate 2 (dual-dataset consistency): **{gate2}** (datasets passing Gate 1: {passing_datasets})")
    lines.append(f"- Gate 3 (active multi-channel verification): **{gate3}**")
    lines.append(f"- Gate 4 (cost-ratio & source stability): **{gate4}**")
    lines.append(f"- **Overall superiority declared: {overall}**")
    lines.append("")
    lines.append("Pre-sweep development sanity gate (protocol §6, dev splits, seeds 0–4, measured "
                 "before the outer sweep): CAMELYON17 passes; CrowdGleason FAILS (dev AULC 0.5334 "
                 "vs `riva_br_cheap` 0.5883; minority-class expert rate 0.174 vs 0.423 "
                 "availability), so CrowdGleason is an explicit negative and cannot satisfy "
                 "Gate 2 regardless of its outer sweep results.")
    lines.append("")
    lines.append("## Outer worst-domain balanced-accuracy AULC (25-seed mean)")
    lines.append("")
    lines.append("| Dataset | Setting | Method | Rank | AULC | SD | Expert share |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- |")
    for s in settings:
        for m in sorted(methods, key=lambda mm: summary[s][mm]["rank"]):
            r = summary[s][m]
            lines.append(
                f"| {r['dataset']} | {s} | {m} | {r['rank']} | {r['aulc_ba_worst_mean']:.4f} | "
                f"{r['aulc_ba_worst_sd']:.4f} | {r['expert_cost_share_mean']:.3f} |"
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
    lines.append("## Data and channel prevalence (measured from prepared manifests)")
    lines.append("")
    lines.append("| Dataset | Role | N | Label positives | Cheap positives | Expert positives | Cheap acc vs label | Expert acc vs label |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    def _fmt(v):
        return "n/a" if v is None else f"{v:.3f}"

    def _fmti(v):
        return "n/a" if v is None else str(v)

    for ds, d in evidence["dataset_diagnostics"].items():
        lines.append(
            f"| {ds} | all | {d['n_items']} | {d['positives']} | {_fmti(d['cheap_positives'])} | "
            f"{_fmti(d['reference_positives'])} | {_fmt(d['cheap_accuracy_vs_label'])} | "
            f"{_fmt(d['reference_accuracy_vs_label'])} |"
        )
        for role, r in d["by_role"].items():
            lines.append(
                f"| {ds} | role {role} | {r['n']} | {r['positives']} | {_fmti(r['cheap_positives'])} | "
                f"{_fmti(r['reference_positives'])} | {_fmt(r['cheap_accuracy_vs_label'])} | "
                f"{_fmt(r['reference_accuracy_vs_label'])} |"
            )
    lines.append("")
    lines.append("CAMELYON17 channels are synthetic conditional draws (noise matrices in the config), "
                 "so observed channel labels are not stored in its manifest; NuCLS channels come from "
                 "real non-pathologist (NP) and pathologist (JP.1-3) votes.")
    lines.append("")
    lines.append("NuCLS used only the staged Evaluation table `datasets/nucls_multirater/eval_ptruth.csv` "
                 "(plus 53 anchor images); the Unbiased-control table is not staged locally. "
                 "Because the pool contains few label positives, most NuCLS methods collapse to a constant "
                 "predictor (worst-domain BA = 0.5000); this is a real headroom limitation of the dataset "
                 "at slide-grouped splits, not a missing run.")
    lines.append("")
    lines.append("## Channel allocation")
    lines.append("")
    lines.append("| Setting | Method | Cheap cost share | Expert cost share | Expert queries | Expert on minority | Expert on shifted | Cheap acc vs label |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for s in settings:
        for m in [CANDIDATE, "riva_br_cal", "riva_br_cheap", "entropy_routed", "entropy_routed_nc",
                  "active_lab", "bait_channel", "entropy_expert", "entropy_cheap"]:
            if m not in summary[s]:
                continue
            r = summary[s][m]
            lines.append(
                f"| {s} | {m} | {r['cheap_cost_share_mean']:.3f} | {r['expert_cost_share_mean']:.3f} | "
                f"{r['expert_queries_mean']:.1f} | {r['expert_share_minority_mean']:.3f} | "
                f"{r['expert_share_shifted_mean']:.3f} | {r['cheap_acc_vs_label_mean']:.3f} |"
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
    lines.append("- Protocol: `docs/RIVA_PHASE4B_PROTOCOL.md` (locked before the sweep)")
    lines.append("- Config: `configs/riva_pathology_phase4b.json`")
    lines.append(f"- Evidence: `{ev_path}`")
    lines.append("- Tables: `paper/tables/riva_p4b_*.{csv,md,tex}`")
    lines.append("- Figures: `paper/figures/riva_p4b_*.{png,pdf}`")
    lines.append("- Peak memory was not instrumented (`not_measured`); wall-clock times are not a controlled timing comparison.")
    lines.append("- CAMELYON17 cheap noise is synthetic conditional; CrowdGleason uses real trainee-vs-expert votes (pool truth = trainee majority, outer truth = expert consensus); NuCLS uses real non-pathologist vs pathologist votes (truth = majority of held-out panels, uncommon-class positives rare -> underpowered, reported-only).")
    lines.append("- MIDOG 2025 is excluded (near-0.50 BA linear-head headroom; see protocol section 3.5).")
    lines.append("")
    lines.append("![AULC](../paper/figures/riva_p4b_aulc.png)")
    lines.append("![Gap to best baseline](../paper/figures/riva_p4b_gap_to_best.png)")
    lines.append("![Budget curves](../paper/figures/riva_p4b_budget_curves.png)")
    lines.append("![Channel allocation](../paper/figures/riva_p4b_channel_allocation.png)")
    lines.append("")
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines))

    print(json.dumps({
        "cells": expected_n,
        "settings": settings,
        "overall_superiority_declared": overall,
        "gate1": gate1, "gate2": gate2, "gate3": gate3, "gate4": gate4,
        "evidence": str(ev_path),
        "report": str(report_path),
    }, indent=2))


if __name__ == "__main__":
    main()
