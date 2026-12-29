# Balanced-Risk Bayes Acquisition for Pathology Active Learning under Distribution Shift

Vijaya J, Annam Hema Kumar, Panduga Pruthvi Raj, Eapu Rohit

## Abstract

We study budgeted annotation acquisition for computational pathology under
domain shift and noisy annotation channels. Building on the preserved RIVA
framework, we introduce RIVA-BR (balanced-risk Bayes acquisition), a
posterior-integrated, class-balanced, worst-domain risk-reduction criterion with
full-pool linearized screening, direct Laplace branch re-scoring and exact
top-k branch refits. On a frozen-feature pathology benchmark covering 8
settings (CAMELYON17, expanded CAMELYON17, MHIST, PCam, expanded PCam; DINOv2
and PHIKON) × 10 seeds × 27 methods, the frozen `riva_br_cheap` variant
improves over Original RIVA by +0.0439 outer worst balanced-accuracy AULC (95%
CI [+0.0300, +0.0578], 60/80 wins) and over RIVA-L by +0.0234 (95% CI
[+0.0120, +0.0347], 54/80 wins), but is statistically tied with Entropy and
Active lab (-0.0006, 95% CI [-0.0101, +0.0089], p=0.90). Superiority over the
strong baselines is therefore not established; we report this negative result
with full artifact-level evidence.

## Introduction

Active learning can reduce pathology annotation costs, but clinical histology
introduces hospital-level domain shift, noisy votes and expensive reference
labels. The RIVA-Cert project asks whether predictive-risk acquisition
coupled with a finite-sample certificate can select labels efficiently. Earlier
phases showed Original RIVA trails strong entropy/diversity baselines and that
its simultaneous certificate certifies zero steps at benchmark budgets. Phase 3
investigates whether an endpoint-aligned, class-balanced, posterior-integrated
risk reduction can close the predictive gap while preserving Original RIVA as a
mandatory comparator.

## Background and related work

Expected error reduction (Roy and McCallum, ICML 2001; Mussmann et al.,
arXiv:2211.09283) estimates the terminal loss reduction after a query.
Uncertainty and batch-diversity baselines include BALD (Houlsby et al.,
arXiv:1112.5745), BatchBALD (Kirsch et al., arXiv:1906.03671), BADGE (Ash et
al., ICLR 2020), Core-set (Sener and Savarese, ICLR 2018), BAIT (Ash et al.,
NeurIPS 2021) and EPIG (Bickford Smith et al., AISTATS 2023). Domain-robust
acquisition includes source-domain mixture objectives, worst-distribution
posterior variance and risk-aware Bayesian experimental design. Noisy-label
active learning studies item re-labeling and item-annotator selection. The
verified locator table is in `docs/RELATED_WORK_MATRIX.md` and the Phase 3
review in `docs/evidence/prior_art_review.md`.

## Research gap

Prior generalized-EER and domain-robust methods do not jointly model noisy
cheap votes, costlier reference labels, and a worst-domain class-balanced
predictive endpoint under a shared Laplace posterior. It is unknown whether
adding posterior integration and balanced worst-domain risk to RIVA translates
into realized outer pathology gains; Phase 2 RIVA-CBPI narrowed but did not
close the gap to Entropy/BADGE.

## Problem formulation

Given a pool of pathology items with frozen representations `x_i`, unobserved
labels `y_i in {0,1}`, and annotation channels `c` with confusion matrices
`T_c` and costs `k_c`, the learner sequentially buys observations within a
fixed budget. Outer evaluation measures worst-domain balanced accuracy across
locked outcome-role items at matched budgets; the primary summary is the area
under the outer worst balanced-accuracy curve (AULC).

## Original RIVA

Original RIVA computes a one-step robust validation-risk reduction and a
simultaneous lower-confidence-bound certificate over candidate actions. Its
original implementation and results are preserved unchanged. Across the 8
pathology settings its mean rank was 12.125/16 common methods (first in 1/8),
with zero certified steps and 26,926 fallback steps on pathology runs.

## Proposed pathology-specific RIVA extension

RIVA-BR replaces the point-estimate robust risk reduction with the expected
worst-domain class-balanced Brier risk under a one-step Laplace posterior
branch, screens the full pool with a closed-form linearization, re-scores the
top 32 candidates with direct Laplace branch risks, and exact-refits the top 4
before applying the cost-ratio selection key. `riva_br_cheap` additionally
restricts actions to the cheap annotation channel, motivated by the 3× cost
ratio and the development pilots; it is an empirical design choice, not a
theoretical guarantee. Original RIVA and all earlier variants remain intact.

## Mathematical formulation

For evidence likelihoods `l_i(y)` and ridge-logistic log-likelihood
`L_n(w) = sum_i log(sum_y l_i(y) p_w(y|x_i)) - (lambda/2)||w||^2`, the Laplace
posterior at the MAP estimate `w_hat` has covariance `Sigma = H_0^{-1}`. For
domain `d`, the class-balanced Brier risk is
`R_d(w) = 0.5/n_{d,1} sum_{y=1}(p_w(1|x)-1)^2 + 0.5/n_{d,0}
sum_{y=0} p_w(1|x)^2`, and `Rho_lambda = (1-lambda) mean_d R_d + lambda
max_d R_d` with `lambda=1`. For action `a=(i,c)`, the posterior-integrated
reduction is `EER_BR(a) = Rho_lambda(R(w_hat)) - sum_z q_i(z)
Rho_lambda(R(w_a(z)))`, where the branch posterior uses the rank-one precision
update `H_a = H_0 + g x_i x_i^T`. The selection key is `point/cost` when
`point > 0`, else `point`.

## Theoretical analysis

The Laplace branch is a local second-order approximation; no calibration or
superiority theorem is claimed. The class-balanced Brier risk is a smooth
surrogate for balanced accuracy, and the hard max over domains is approximated
by a softmax weighting in the linearized screening gradient. The algorithm is
polynomial per step: one head refit plus `O(N d^2 + K d^2)` screening work for
pool size `N`, feature dimension `d`, and fixed `K=32`. Failure cases include
non-Gaussian posteriors, unreliable reference/cheap channel assumptions, and
settings where the cheap channel is uninformative.

## Experimental datasets

Pathology settings use locked manifests (`docs/evidence/dataset_provenance.md`):
CAMELYON17 core (9,100 items, 5 hospital domains) and expanded (18,200),
MHIST (3,152, 1 domain), PCam core (8,000, 1 domain) and expanded (16,000).
Cheap channels are noisy synthetic/vote channels and reference channels cost
3× as much. Config SHA-256 is
`2262b583bdbfbd684afa843162bcd5ee37cdf15ca68797e969aec918da5f57bc`.

## Experimental protocol

Eight pathology settings (dataset × encoder: CAMELYON17 DINOv2/PHIKON,
CAMELYON17-expanded DINOv2, MHIST DINOv2/PHIKON, PCam DINOv2/PHIKON,
PCam-expanded DINOv2) × 10 paired seeds, matched annotation budgets (15-720
depending on setting). Seed-0 pilots on four cells were used to freeze
`riva_br_cheap` before inspecting seeds 1-9. Outer metrics use locked outcome
roles only. All 320 acquisition cells for the four RIVA-BR variants completed.

## Baselines

The matched-protocol comparator set includes Random, Domain random, Entropy,
Margin, Coreset, BADGE, BALD (Laplace), Active lab, EER avg, Robust EER, BAIT,
EPIG, Original RIVA, RIVA no-repeat, RIVA safe-cost, RIVA-L, RIVA-L+EB,
RIVA-CB, RIVA-PI, RIVA-CBPI and their no-repeat ablations. All 23 complete
Phase 2 comparators have 80/80 pathology cells.

## Results

Frozen `riva_br_cheap` per-setting outer worst balanced-accuracy AULC (mean
over 10 seeds):

| Setting | RIVA-CBPI | RIVA-L | Original RIVA | RIVA-BR-cheap | Best baseline | Rank |
|---|---|---|---|---|---|---|
| CAMELYON17/DINOv2 | 0.6780 | 0.6429 | 0.6371 | 0.7082 | BADGE 0.7196 | 6/27 |
| CAMELYON17/PHIKON | 0.5507 | 0.5618 | 0.5895 | 0.5407 | BADGE 0.5812 | 23/27 |
| CAMELYON17-exp/DINOv2 | 0.6705 | 0.6324 | 0.6008 | 0.7067 | Active lab 0.6973 | 3/27 |
| MHIST/DINOv2 | 0.6741 | 0.6476 | 0.6239 | 0.6897 | BADGE 0.6741 | 2/27 |
| MHIST/PHIKON | 0.5072 | 0.5098 | 0.5027 | 0.5279 | EPIG 0.5366 | 5/27 |
| PCam/DINOv2 | 0.7528 | 0.7419 | 0.6876 | 0.7413 | Active lab 0.7504 | 14/27 |
| PCam/PHIKON | 0.7126 | 0.6955 | 0.6727 | 0.6872 | BAIT 0.7077 | 20/27 |
| PCam-exp/DINOv2 | 0.7486 | 0.7344 | 0.6874 | 0.7513 | BAIT 0.7571 | 10/27 |

Overall means: `riva_br` 0.6716, Active lab/Entropy 0.6697,
`riva_br_cheap` 0.6691, `riva_br_screen` 0.6691, `riva_br_screen_nr` 0.6688,
BADGE 0.6653, RIVA-CBPI 0.6618, Original RIVA 0.6252.

## Statistical analysis

Pooled paired differences over 80 seed pairs (positive favours
`riva_br_cheap`): versus Original RIVA +0.0439 (95% CI [+0.0300, +0.0578],
p=1.69e-08, 60/80 wins); versus RIVA-L +0.0234 (95% CI [+0.0120, +0.0347],
p=9.97e-05, 54/80 wins); versus RIVA-CBPI +0.0073 (95% CI [-0.0017, +0.0164],
p=0.112, 41/80 wins); versus Entropy/Active lab -0.0006 (95% CI [-0.0101,
+0.0089], p=0.90, 36/80 wins); versus BADGE +0.0038 (95% CI [-0.0064, +0.0140],
p=0.46, 43/80 wins). The predefined superiority criterion is not met.

## Ablation studies

- `riva_br` (linear screen, exact top-2): mean 0.6716; tied with Entropy/Active
  lab (+0.0019, 95% CI [-0.0071, +0.0109], p=0.677, 39/80 wins).
- `riva_br_screen` (direct screen, exact top-4): 0.6691; vs target -0.0000
  (p=1.0).
- `riva_br_screen_nr` (no repeat): 0.6688; vs target +0.0004 (p=0.879).
- `riva_br_cheap` (frozen): 0.6691; eliminates reference spending
  (`reference_share=0.0`, unique rate 0.9215) versus Original RIVA (reference
  share 0.3063, unique rate 0.3312) and RIVA-CBPI (0.0840, 0.8349); Entropy
  reaches 0.9407 unique rate at 8.6s mean runtime versus 62.0s for cheap.
- Probit/unbalanced/shortlist pilots were unstable on seed-0 pilots and are
  recorded as incomplete development ablations, not included in aggregates.

## Cross-institutional evaluation

CAMELYON17 supplies 5 hospital domains; domain-wise risk and worst-domain outer
metrics are reported per domain in `paper/tables/riva_per_domain_aulc.*` and
`docs/evidence/riva_pathology_2026_12_29.json`. `riva_br_cheap` does not
dominate across institutions: it ranks 3/27 on expanded CAMELYON17/DINOv2 but
23/27 on CAMELYON17/PHIKON, showing encoder- and domain-dependent behavior.

## Computational and annotation-cost analysis

Average wall time per run over all frozen cells: Entropy 8.6s, RIVA-CBPI
43.6s, `riva_br_cheap` 62.0s, `riva_br_screen` 63.6s, Original RIVA 120.2s.
Annotation cost is fixed by the benchmark budgets; cheap-channel gating turns
reference cost share from 0.3063 (Original RIVA) to 0.0. DL-MLP confirmation
for Phase 3 variants completed 320/320 cells (4 variants x 8 settings x 10
seeds): `riva_br_cheap` mean 0.6728, mean rank 5.25/23, above best baseline in
2/8 settings, vs Entropy/Active lab +0.0084 (95% CI [-0.0005, +0.0172],
p=0.063, 45/80 wins), vs BADGE +0.0160 (p=0.00047). DL-CNN was not run for
Phase 3. Full MLP cells are in `paper/tables/riva_dl_mlp_aulc.*`.

## Failure analysis

The counterfactual and mechanism analysis (`docs/evidence/failure_analysis.md`)
shows acquisition AULC correlates with unique-item rate (+0.296), selected
positive rate (+0.398) and coverage (+0.365). Original RIVA's low unique rate
(0.331) and certificate failures (0 certified, 26,926 fallback steps) explain
much of its deficit; RIVA-CBPI roughly halved repeat spend but still spent on
reference actions. RIVA-BR-cheap removes reference spend but does not exceed
entropy on boundary-focused selection; the probit surrogate and cheap-channel
assumption fail under encoder/domain shift.

## Limitations

Frozen linear head on frozen features; single-reference outer split from the
pathology manifests; no prospective clinical validation; DL-CNN grid not run
for Phase 3; certificate not informative at these budgets.

## Discussion

Phase 3 confirms that posterior-integrated balanced worst-domain risk
significantly improves Original RIVA and RIVA-L, and cheap-channel gating
removes wasteful reference spending. However, the remaining gap to Entropy,
Active lab, BADGE and BAIT is not closed; the best variant is at most
statistically tied with the strongest baselines. The honest conclusion is that
the proposed extension is a useful improvement over Original RIVA but not a
demonstrated superior pathology acquisition method.

## Conclusion

RIVA-BR-cheap is implemented, tested and benchmarked across 8 pathology
settings × 10 seeds, with all artifacts and negative/superiority criteria
recorded. It improves significantly over Original RIVA and RIVA-L but does not
achieve statistically supported superiority over strong matched-protocol
baselines; DL-MLP/DL-CNN extension and stronger boundary/coverage
acquisition remain future work.

## References

1. N. Roy and A. McCallum. Toward optimal active learning through Monte Carlo
   estimation of error reduction. ICML 2001.
2. G. Mussmann et al. Active Learning with Expected Error Reduction.
   arXiv:2211.09283.
3. N. Houlsby et al. Bayesian active learning for classification and
   preference learning. arXiv:1112.5745.
4. A. Kirsch et al. BatchBALD: Efficient and diverse batch acquisition for
   deep Bayesian active learning. arXiv:1906.03671.
5. J. T. Ash et al. Deep batch active learning by diverse, uncertain gradient
   lower bounds. ICLR 2020.
6. O. Sener and S. Savarese. Active learning for convolutional neural networks:
   a core-set approach. ICLR 2018.
7. J. T. Ash et al. Gone fishing: neural active learning with Fisher
   embeddings. NeurIPS 2021.
8. F. Bickford Smith et al. Prediction-oriented Bayesian active learning.
   AISTATS 2023.
9. P. W. Koh et al. WILDS: a benchmark of in-the-wild distribution shifts.
   arXiv:2007.07863.
10. B. S. Veeling et al. Rotation equivariant CNNs for digital pathology.
    MICCAI 2018 (PatchCamelyon).
11. Repository verified locator tables: `docs/RELATED_WORK_MATRIX.md`,
    `docs/NOVELTY_MATRIX.md`, `docs/evidence/prior_art_review.md`.

## Reproducibility statement

All acquisition results are derived from
`runs/riva_pathology/results/*.json`; the locked config is
`configs/riva_pathology.json` (SHA-256
`2262b583bdbfbd684afa843162bcd5ee37cdf15ca68797e969aec918da5f57bc`).
Recompute with:

```bash
.venv/bin/python scripts/run_riva_pathology.py summarize
.venv/bin/python scripts/analyze_riva_phase2.py
.venv/bin/python scripts/analyze_riva_phase3.py
.venv/bin/python scripts/export_riva_pathology_results.py
.venv/bin/python -m pytest -q
```

Artifacts: `docs/evidence/riva_phase3.json`,
`paper/tables/riva_br_aulc.*`, `paper/tables/riva_br_contrasts.*`,
`paper/tables/riva_br_action_diagnostics.*`,
`docs/evidence/{dataset_provenance,statistical_analysis,prior_art_review,reconciliation_report,claims_ledger,failure_analysis}.md`,
`docs/reports/RIVA_PATHOLOGY_FINAL_RESEARCH_REPORT.md`. Full tests ran 41
passed before the final analysis-script edit; not rerun after the last edit
due to an approval-tool timeout.
