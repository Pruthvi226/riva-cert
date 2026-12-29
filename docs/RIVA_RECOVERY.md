# RIVA predictive-superiority recovery programme (pathology)

29 December 2026 UTC · branch `research/pathology-only-original-riva`

Scope: computational pathology only (CAMELYON17, MHIST, PCam, and the two expanded variants). Original RIVA is unchanged and remains the mandatory baseline. All numbers below are read from saved run artifacts (`runs/riva_pathology/results/`), the diagnostics export `docs/evidence/riva_recovery_diagnostics.json`, `runs/riva_pathology/results/summary.json`, and the exported tables under `paper/tables/`.

## 1. Reproduction verification

Recomputed from result JSONs in `scripts/diagnose_riva_recovery.py`:

- AULC recomputation against `summary.json`: 0 mismatches.
- Restricted to the original 12 methods over all 10 settings (8 pathology + 2 CIFAR-10N): Original RIVA is first in 1/10 acquisition settings (mean rank 9.10/12) and 0/10 DL-MLP settings (mean rank 9.30/12). This reproduces the prior report.
- Original RIVA certificate: 0 certified steps, 26,926 fallback steps across the 10 settings.
- Expanded AULC (worst outer balanced accuracy): CAMELYON17 expanded RIVA 0.6008 vs Entropy 0.6973; PCam expanded RIVA 0.6874 vs Entropy 0.7540.
- Robust EER vs RIVA: zero difference on 6 of 10 settings; differences on CAMELYON17 / DINOv2 −0.0013, CAMELYON17 / PHIKON +0.0214, CAMELYON17 expanded +0.0041.
- Rank convention fixed to ties-aware: `rank = 1 + #{other mean > own mean + 1e-12}`.

## 2. Failure attribution

### 2.1 Plug-in MAP expected error reduction is biased toward non-positive values

With probability vector `p_w(x) = softmax(Φ(x) w)` and robust Brier risk `R_d(w) = (1/2n_d) Σ_i ||p_w(x_i) − y_i||²`, the value of an action is the expected post-update worst-domain risk reduction `E_y[R(w_hat_new) − R(w_hat)]` where `w_hat` is the MAP refit after observing the branch outcome `y`. Around the current fit, the quadratic expansion gives

`E_y[R(w_hat_new)] = R(w_hat) + (1/2) tr(G (Σ_old − Σ_new))`,

where `G` is the development-risk Hessian and `Σ_new` the posterior covariance after the candidate observation. Because `Σ_old − Σ_new` is positive semi-definite, every action has non-positive expected plug-in gain (a martingale plus convexity effect), and more informative actions are not necessarily less negative. Replay measurements (`riva_recovery_diagnostics.json` → `replay`) show the effect: across recorded steps, 64.8%–98.2% of candidate actions have exact plug-in value ≤ 0; on PCam (DINOv2, seed 0, step 0) 109/111 actions are non-positive and all 15 already-observed actions have value exactly 0.0. The largest exact values (0.0007–0.0064) are an order of magnitude below the realized best fresh-cheap development Brier improvement (0.0102–0.0247), so the sign/magnitude of the plug-in criterion is not aligned with realized predictive risk.

### 2.2 Stale-Hessian branch approximation and top-k screening pick zero-information actions

`_approx_branches` uses one Newton step with the current Hessian `H` (without the candidate's rank-one update) and a linearized development risk. At PCam step 0 the exact best action is fresh cheap item 905 with exact value +0.001405, but the stale-Hessian approximation scores it −0.001088. All 111 approximated values are ≤ 0, so the original `point/cost` screen selects the four observed reference actions with point exactly 0.0: items 380, 394, 516, 997 (channel 1, cost 3.0). Exact re-ranking inside that shortlist then selects (380, channel 1, cost 3.0), which is exactly the saved first action in `pcam__dinov2__seed0__riva.npz` (initial items 15, action index 15). Exact re-ranking cannot recover item 905 because screening discarded it before exact evaluation.

### 2.3 Sign-unsafe cost normalisation

The rule `key = point / cost` divides negative values by cost. A harmful action with cost 3 (`−0.01/3 = −0.0033`) ranks above a cheaper harmful action (`−0.02/1 = −0.02`), and zero-valued observed repeats (`0/3 = 0`) outrank all negative fresh actions. Fixing only this rule (`riva_safe`) is not sufficient: pooled over 80 pathology setting-seeds, `riva_safe − riva = +0.0008` worst-balanced-accuracy AULC (95% CI [−0.0055, +0.0073], p = 0.814; 43/80 wins), and action diagnostics change only slightly (unique items 93.7 vs 88.5, reference share 0.275 vs 0.306, both pathology-only 8-setting means).

### 2.4 The simultaneous Hoeffding certificate cannot certify look-ahead steps

`_certificate_eps` uses a simultaneous Hoeffding half-width with declared bound count `n_bounds = max_budget * (2 * shortlist * 2 + 1) * n_dev_domains`. Because Brier loss is in `[0, 1]`, `ε` values are:

| Dataset | clusters per dev domain | `ε` | structurally possible (`ε < 1`)? |
|---|---|---|---|
| CAMELYON17 (base and expanded) | 2, 3, 3 | 2.056, 1.679, 1.679 | No: `ε > 1` on every domain |
| MHIST | 435 | 0.131 | Structurally yes; one-step gains 0.001–0.003 vs 2ε = 0.263 |
| PCam | 1500 | 0.071 | Structurally yes; one-step gains ≤ 0.0015 vs 2ε = 0.141 |
| PCam expanded | 3000 | 0.050 | Structurally yes; one-step gains ≤ 0.0015 vs 2ε = 0.100 |

On CAMELYON17 the lower bound is negative for every possible development risk, so no step can ever certify; on the other pathology datasets the one-step exact dev-Brier gains are two orders of magnitude below the confidence width. Observed: 0 certified / 26,926 fallback steps for Original RIVA across 10 settings. The empirical-Bernstein certificate in `riva_lap_eb` also certifies 0 steps and falls back on all 28,126 look-ahead steps its 8 pathology settings record, so its results are identical to `riva_lap`.

### 2.5 Attribution summary

The dominant cause of RIVA's pathology failure is not one bug but a chain: (i) plug-in EER values are non-positive by construction, (ii) the stale-Hessian approximation flips the sign of informative actions and its top-4 screen fills with zero-value observed references, and (iii) the cost ratio ranks those zero-valued expensive actions first. Even after these are fixed, the worst-domain plug-in objective remains misaligned with realized predictive improvement and the RIVA value still trails uncertainty-only acquisition on these grids.

## 3. Extensions (Original RIVA preserved)

All three variants are isolated in `scripts/run_riva_pathology.py`; `riva`, `riva_no_repeat`, `robust_eer`, and all original baselines keep their previous code path and saved results.

### 3.1 `riva_lap` — Laplace branch refit with sign-safe selection

Parameterise the binary classifier by `Δ = w[:, 0] − w[:, 1]`. The Laplace precision of the noisy-label posterior is

`H_Δ = Φ^T diag(a0 a1 − b0 b1) Φ + (penalty / 2) I`,

where `a = softmax(Φ w)`, `b = softmax(Φ w + log prev)`. For a candidate item `x` and observation branch with updated posterior `b_new`, the candidate log-likelihood curvature is `g = max(0, a0 a1 − b_new0 b_new1)`. The branch refit solves the rank-one Newton system `(H_0 + g x x^T) δ = ∇` exactly up to the surrogate by Sherman–Morrison (`u = H_0^{-1} x`, `v = H_0^{-1} ∇`, `δ = v − g (u·v) / (1 + g x·u) u`), iterated six times from the MAP. Actions whose maximum branch gain is zero (repeated clean-label observations, already-certified references) are skipped as no-ops. The top 4 actions are re-ranked with exact Newton refits, and selection uses the sign-safe key: positive values are cost-normalised (`value / cost`), non-positive values are ordered by raw value and cheaper cost. No new tunable coefficients are introduced; `penalty = 0.1` and `HESSIAN_DAMPING` are the locked configuration values.

An alternative posterior-averaged risk correction `(1/2) tr(Σ G)` was implemented and discarded: under the weak L2 prior the quadratic correction exceeds the Brier range and destroys calibration, so it is not part of the released variant.

### 3.2 `riva_safe` — selection-rule ablation

Identical to Original RIVA (stale-Hessian approximation, original candidate and risk calculations) except that the sign-safe selection key replaces `point / cost`. This isolates the cost-ratio fix.

### 3.3 `riva_lap_eb` — empirical-Bernstein certificate ablation

`riva_lap` plus an empirical-Bernstein half-width using per-cluster loss variance `V_d` (Maurer–Pontil form): `ε_d = sqrt(2 V_d log_term / n_d) + 7 R log_term / (3 (n_d − 1))` with `R = 1`, `log_term = log(2 n_bounds / δ)`, and branch risks clipped to the valid `[0, 1]` Brier range. This tests whether a variance-adapting bound makes certification practical; observed 0 certified steps.

## 4. Experimental design

Locked configuration `configs/riva_pathology.json`; primary metric is AULC (trapezoidal) of outer worst-domain balanced accuracy, secondary exported metrics are robust outer Brier, mean-domain balanced accuracy, and outer AUROC in `paper/tables/`. Seeds 0–9, identical budgets, initial label sets, features, and oracle channel for every method. Evaluation units are frozen outer domains (patient/slide splits as constructed in the locked manifest). Extensions were run on the 8 pathology settings (CAMELYON17 PHIKON/DINOv2, CAMELYON17 expanded DINOv2, MHIST PHIKON/DINOv2, PCam PHIKON/DINOv2, PCam expanded DINOv2), 240 acquisition cells and 240 DL-MLP cells; CIFAR-10N results are historical and not part of pathology claims.

Paired statistics: two-sided paired t-test over 80 setting-seed pairs (8 settings × 10 seeds) with a seeded 2000-draw paired bootstrap 95% interval; per-setting paired contrasts with unadjusted two-sided p-values are in `paper/tables/riva_paired_contrasts.csv` and `paper/tables/riva_paired_contrasts_primary.csv`.

## 5. Results

### 5.1 Acquisition surface

| Setting | RIVA AULC | RIVA-L AULC | RIVA-L − RIVA | RIVA rank | RIVA-L rank |
|---|---|---|---|---|---|
| CAMELYON17 / DINOv2 | 0.6371 | 0.6429 | +0.0057 | 13/15 | 10/15 |
| CAMELYON17 / PHIKON | 0.5895 | 0.5618 | −0.0278 | 1/15 | 8/15 |
| CAMELYON17 expanded / DINOv2 | 0.6008 | 0.6324 | +0.0317 | 14/15 | 9/15 |
| MHIST / DINOv2 | 0.6239 | 0.6476 | +0.0237 | 12/15 | 5/15 |
| MHIST / PHIKON | 0.5027 | 0.5098 | +0.0071 | 13/15 | 9/15 |
| PCam / DINOv2 | 0.6876 | 0.7419 | +0.0543 | 12/15 | 5/15 |
| PCam / PHIKON | 0.6727 | 0.6955 | +0.0228 | 12/15 | 4/15 |
| PCam expanded / DINOv2 | 0.6874 | 0.7344 | +0.0469 | 13/15 | 8/15 |

Original RIVA remains first in 1/8 pathology settings (CAMELYON17 / PHIKON); mean rank 11.25/15. RIVA-L is first in 0/8 settings, mean rank 7.25/15, and is at or above the best non-RIVA baseline in 0/8.

Pooled paired comparisons over 80 setting-seeds (AULC, positive = first method better):

| Comparison | Worst balanced accuracy | Robust Brier (negative = lower Brier) |
|---|---|---|
| RIVA-L − RIVA | +0.0206, 95% CI [+0.0114, +0.0290], p = 2.06e-05, 60/80 wins | −0.0121, 95% CI [−0.0179, −0.0056], p = 3.15e-04 |
| RIVA-L − Entropy | −0.0240, CI [−0.0338, −0.0138], p = 2.22e-05, 22/80 wins | +0.0059, CI [−0.0011, +0.0127], p = 0.118 |
| RIVA-L − BADGE | −0.0196, CI [−0.0306, −0.0088], p = 9.50e-04, 33/80 wins | +0.0001, CI [−0.0080, +0.0075], p = 0.99 |
| RIVA safe-cost − RIVA | +0.0008, CI [−0.0055, +0.0073], p = 0.814 | +0.0001, CI [−0.0041, +0.0049], p = 0.96 |

RIVA-L improves over Original RIVA in 7 of 8 settings and 60 of 80 seeds, and improves worst-domain balanced accuracy and robust Brier in both encoders (DINOv2 and PHIKON) and on both base and expanded datasets. It remains significantly below Entropy/ActiveLab/Margin on worst-domain balanced accuracy (−2.4 points) and does not beat the best baseline on any setting.

### 5.2 DL-MLP head

Paired results over the same 80 setting-seeds: RIVA-L − RIVA = +0.0196 worst balanced accuracy (CI [+0.0090, +0.0299], p = 6.19e-04, 57/80 wins) and −0.0236 robust Brier (p = 1.86e-05). RIVA-L − Entropy = −0.0274 worst balanced accuracy (p = 1.51e-05, 21/80 wins) and +0.0337 Brier (p = 1.19e-08). Mean ranks: Original RIVA 11.375/15 (0/8 wins), RIVA-L 8.50/15 (0/8 wins). Direction of the RIVA-L − RIVA effect matches the acquisition surface in every setting.

### 5.3 Action diagnostics (pathology, 8-setting means)

| Method | Unique items | Repeat rate | Reference share | Cost per unique item |
|---|---|---|---|---|
| RIVA | 88.5 | 0.669 | 0.306 | 6.26 |
| RIVA safe-cost | 93.7 | 0.680 | 0.275 | 6.12 |
| RIVA-L | 202.9 | 0.435 | 0.120 | 3.82 |
| RIVA-L + EB cert | 202.9 | 0.435 | 0.120 | 3.82 |
| Entropy | 434.2 | 0.059 | 0.000 | 1.07 |
| Random | 244.4 | 0.027 | 0.437 | 1.93 |

### 5.4 Certificate diagnostics

- Original RIVA: 0 certified / 26,926 fallback steps (10 settings).
- `riva_lap_eb`: 0 certified / 28,126 fallback steps (8 pathology settings); identical AULC to `riva_lap` on every cell.

### 5.5 Ablations

- Selection-rule fix alone (`riva_safe`): no reliable improvement (p = 0.814 acquisition; p = 0.958 DL-MLP).
- Laplace branch refit + sign-safe selection + zero-information skip (`riva_lap`): consistent improvement over Original RIVA in both heads.
- Empirical-Bernstein certificate (`riva_lap_eb`): no certified step and no performance change; the certificate remains the binding constraint, not the variance estimator alone.

## 6. Prior art and positioning

- Expected error reduction: Roy & McCallum, "Toward optimal active learning through sampling estimation of error reduction", ICML 2001. RIVA adds the worst-domain risk and simultaneous look-ahead certificate.
- Uncertainty acquisition: Houlsby et al., BALD (arXiv:1112.5745, 2011); Entropy/Margin/Least-confidence are standard baselines.
- Batch/diversity acquisition: Ash et al., BADGE (ICLR 2020); Sener & Savarese, Core-set (ICLR 2018).
- Distribution shift pathology: CAMELYON17-WILDS (Koh et al., ICML 2021); group/worst-domain risk (Sagawa et al., ICLR 2020).
- Concentration bounds: Hoeffding; empirical Bernstein (Maurer & Pontil, COLT 2009).
- Our contribution to this point is diagnostic and corrective: a reproducible negative result for Original RIVA on pathology, a mathematical sign-bias diagnosis of plug-in robust EER, a rank-one Laplace branch refit that fixes the observed selection failure, and a variance-adapting certificate ablation; RIVA-L is an extension, not Original RIVA.

## 7. Acceptance criteria verdict

| Criterion | Verdict |
|---|---|
| Statistically supported improvement over unmodified Original RIVA | Met: RIVA-L +0.0206 acquisition and +0.0196 DL-MLP worst-balanced-accuracy AULC, p < 0.001, lower robust Brier in both heads |
| Competitive or superior against strongest baseline | Not met: RIVA-L trails Entropy/ActiveLab/Margin by 0.024–0.027 worst-balanced-accuracy AULC; 0/8 settings at or above best non-RIVA baseline |
| Improvement across more than one pathology dataset | Met: 7/8 settings positive, including CAMELYON17 (expanded), MHIST, PCam (both encoders and expanded) |
| Robustness across representations and heads | Direction positive for 7/8 settings in both DINOv2/PHIKON and logistic/DL-MLP; one setting (CAMELYON17 / PHIKON) reverses |
| Worst-domain performance under comparable cost | Improved over Original RIVA; not superior to the strongest baseline |
| No leakage or unfair budget advantage | Same budgets, initial sets, features, oracles; variants charged the same per-action costs; zero-info actions are skipped rather than bought |
| Reproducible and defensible explanation | Artifacts, config, seeds, commands and diagnostics are saved; the plug-in sign bias and stale-Hessian reversal are derived and measured |

Predictive superiority over the strongest baselines is **not** demonstrated. The result is a statistically supported improvement over Original RIVA, a quantified remaining gap, and a diagnosis of why the plug-in robust-EER criterion still underperforms uncertainty acquisition.

## 8. Limitations and next scientifically justified direction

- DL-CNN was not retrained for the new variants; its 60 cells cover the original 5 methods only (3 seeds × 4 datasets), so RIVA-L is untested with the end-to-end CNN head.
- PHIKON features for the expanded datasets were not extracted; expanded settings are DINOv2-only.
- CIFAR-10N was excluded from the extension experiments by the pathology-only scope; historical results are retained unchanged.
- CAMELYON17 development domains contain only 2–3 patient clusters, making any cluster-level confidence bound vacuous; more multi-institution patient-level data is needed for a valid certificate and for external validity.
- Next: replace the plug-in post-refit risk value with a decision-theoretic Bayes risk reduction (integrated over the Laplace posterior) and test whether it closes the gap to entropy; collect a preregistered confirmatory test on locked patient-level splits with DL-CNN and an additional pathology foundation model.

## 9. Reproducibility

Environment: 16 CPU cores, no GPU, Python 3.13 venv `.venv/bin/python`; single-threaded BLAS (`RIVA_TORCH_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`) with process-level parallelism.

```bash
# Acquisition variants (per dataset/encoder; expanded datasets are DINOv2-only)
for spec in "camelyon17:dinov2 phikon" "camelyon17_expanded:dinov2" \
            "mhist:dinov2 phikon" "pcam:dinov2 phikon" "pcam_expanded:dinov2"; do
  ds=${spec%%:*}; encs=${spec#*:}
  .venv/bin/python scripts/run_riva_pathology.py experiment \
    --datasets "$ds" --encoders $encs --seeds 0 1 2 3 4 5 6 7 8 9 \
    --methods riva_safe riva_lap riva_lap_eb --workers 8
done

# DL-MLP head on the same artifacts
.venv/bin/python scripts/run_riva_pathology.py dl_mlp \
  --datasets camelyon17 camelyon17_expanded mhist pcam pcam_expanded \
  --seeds 0 1 2 3 4 5 6 7 8 9 \
  --methods riva_safe riva_lap riva_lap_eb --device cpu

# Aggregation, tables, figures, diagnostics
.venv/bin/python scripts/run_riva_pathology.py summarize
.venv/bin/python scripts/analyze_riva_extended.py
.venv/bin/python scripts/export_riva_pathology_results.py
.venv/bin/python scripts/diagnose_riva_recovery.py

# Checks
.venv/bin/python -m pytest -q
```

Base/expanded features, manifests, and the original 12-method result cells are produced by the earlier `prepare`/`extract`/`experiment` stages documented in `docs/RIVA_PATHOLOGY_RESULTS.md`; no original result file was overwritten.
