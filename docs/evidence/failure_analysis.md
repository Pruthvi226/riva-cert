# Failure analysis (Phase 3)

All numbers below are read from saved artifacts:
`docs/evidence/riva_recovery_diagnostics.json`,
`docs/evidence/riva_counterfactual.json`,
`docs/evidence/riva_phase2.json`,
`docs/evidence/riva_phase3.json`, and the raw result JSONs under
`runs/riva_pathology/results/`.

## 1. Predictive-risk mismatch

Original RIVA optimizes a predictive-risk reduction on a robust validation
objective, but its realized outer worst-domain balanced-accuracy AULC is low
(mean rank 12.125/16 common methods across the 8 pathology settings, first in
1/8 settings, in `docs/evidence/riva_recovery_diagnostics.json`). The
counterfactual analysis shows why one-step predicted value fails to translate
into realized gains:

- Across 1,167 saved trajectories the within-run Spearman correlation between
  acquisition AULC and the fraction of unique items is +0.296
  (p = 5.3e-25), between AULC and the selected-positive rate is +0.398
  (p = 1.2e-45), and between AULC and candidate coverage (90th percentile
  cosine nearest-neighbour distance) is +0.365 (p = 5.4e-38).
- In the controlled candidate swap study, the mean outer worst balanced
  accuracy change was -0.00072 for RIVA-L actions, +0.00134 for RIVA-CBPI
  actions, -0.00696 for entropy actions, and +0.00232 for BADGE actions
  (`docs/evidence/riva_counterfactual.json`, `by_action_method`). The plug-in
  RIVA-EER point score did not rank realized outer worst balanced-accuracy
  changes (Spearman rho = +0.13, p = 0.08) and ranked robust-Brier changes
  negatively (rho = -0.07, p = 0.35).
- Repeat actions (73/180 sampled states) had mean outer worst balanced-accuracy
  change -7.3e-5 and mean entropy 0.460, versus new items (107 states) with
  -0.00146 and 0.535; reference-channel spending on already observed items is
  negatively correlated with AULC (rho = -0.243, p = 4.4e-17).

## 2. Certificate failure is not the main predictive driver

The simultaneous lower-confidence-bound certificate certified zero steps on all
pathology runs (`all_certified_steps = 0`, `all_fallback_steps = 55052`;
RIVA alone 0 certified and 26,926 fallback steps in
`docs/evidence/riva_recovery_diagnostics.json`). Feasibility checks show the
Hoeffding widths make the certificate impossible on several settings
(e.g. CAMELYON17 eps = 2.056 with max LCB bound -2.056). Fixing the certificate
alone would not address the dominant failure: RIVA-L's post-outcome switch and
Laplace branch refit (certificate-free) already raised AULC by +0.0206 on
average, but RIVA-L still trails Entropy/Active lab by 0.0240 AULC in Phase 1
and the stronger Phase 2/3 comparisons remain short.

## 3. Domain sensitivity

- On the noisy-vote settings (CAMELYON17, MHIST), the cheap channel has
  tpr/tnr below 1 and reference labels cost 3× as much. In Phase 2 RIVA-L
  spent a repeat cost share of 0.460 with unique-item rate 0.529; RIVA-CBPI
  reduced this to repeat cost share 0.176, unique-item rate 0.821 and 39.2
  reference actions, versus Entropy (0.052, 0.948, 0.0) and BADGE
  (0.000, 1.000, 0.0).
- Minorities and rare positives: selected-positive enrichment and selected
  positive rate correlate positively with AULC, whereas entropy/BADGE select
  more positives and more boundary/coverage candidates. The Phase 3
  cheap-channel variant (`riva_br_cheap`) was designed to stop spending 3× cost
  on reference labels; development pilots improved on CAMELYON17/PHIKON
  (0.6996 vs 0.6118 for `riva_br_screen`) and PCam (unchanged) but did not
  establish superiority on the locked benchmark (see final report).
- On CAMELYON17 expanded DINOv2 (the largest domain-shifted setting), Original
  RIVA acquisition AULC was 0.6008 versus Entropy 0.6973; Phase 2 RIVA-CBPI
  reached 0.6705 versus Active lab 0.6973 (`docs/evidence/riva_phase2.json`).

## 4. Representation sensitivity and failure cases

The same acquisition method changes rank across encoders: CAMELYON17/PHIKON
favours Original RIVA (0.5895 vs 0.5812 for best non-RIVA baseline BADGE and
0.5507 for RIVA-CBPI) while CAMELYON17/DINOv2 favours BADGE (0.7196 vs 0.6780
for RIVA-CBPI). PCam/PHIKON favours RIVA-CBPI (0.7126; rank 1 in Phase 2).
This encoder-dependent variance means no single surrogate risk reduction
dominates unnormalized entropy or diversity-based acquisition across
representations.

## 5. What remains unexplained / open

- The simultaneous robust certificate is statistically vacuous at the benchmark
  budgets; its contribution cannot be causally separated from fallback behavior
  without a much larger budget or a different concentration inequality.
- Phase 3 evaluated frozen features and a linear head; nonlinear fine-tuned
  pathology encoders and the DL-CNN head are only partially covered for the new
  variant and remain a limitation.
- The cheap-channel restriction is empirically justified on the noisy-channel
  simulation; it may discard useful information when reference labels are
  uniquely reliable and cheap labels are uninformative.
