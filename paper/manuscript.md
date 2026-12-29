# Scoring-label expenditure in active learning under distribution shift

Development study · manuscript draft

The expanded development manuscript includes the complementary search derivation, real human and expert-vote studies, larger-budget OfficeHome controls, and the paired uncertainty analysis. This Markdown record preserves the original scoring-label study and its evidence. [Compiled expanded manuscript](manuscript.pdf) · [LaTeX source](manuscript.tex) · [Development results](../docs/CPS_DEVELOPMENT_RESULTS.md)

## Abstract

Expected error reduction (EER) can use purchased scoring labels to choose training examples. At a fixed annotation budget, those labels displace training examples. We study this trade-off with frozen image embeddings, explicit budget ledgers and development-only outcomes on OfficeHome and CAMELYON17-WILDS. We compare equal-training and equal-total-cost estimates and evaluate reusing previously purchased labels through cross-fitting. A separate solver study measures the accuracy, runtime and memory of counterfactual updates. The experimental scope is limited to the recorded development partitions and simulated annotation costs.

## Introduction

Deployment-Aware Annotation Planning (DAPA) posed the problem of allocating scarce annotation effort across heterogeneous image sources. This follow-up asks whether paying for risk estimates improves acquisition enough to offset the training labels forgone. The evidence from the former project remains historical where raw predictions, split definitions and code are missing. This study uses one-step generalized EER, with risks evaluated on each annotation outcome after refitting. The worst-domain objective wraps the terminal risk in a standard decision rule. [Prior-art review](../docs/NOVELTY_MATRIX.md)

## Methods

Let \(r_d(w)\) be normalized Brier loss in development domain \(d\) and \(\rho\) be the mean or maximum across domains. A candidate \(a\) receives the score \(\rho(r(w)) - \sum_y p_w(y\mid a)\rho(r(w_{a,y}))\), where \(w_{a,y}\) is the regularized head refit under hypothetical clean label \(y\). For the worst-domain score, the maximizing domain can change with \(y\). EER and robust EER buy their scoring labels before the first acquisition. A common scoring comparison attributes the full 24-unit allocation to methods that use it and lets controls spend those units on training.

For a baseline \(b\) and a scoring policy \(s\), let \(V\) denote the outcome where higher values are preferable, \(B\) be total available units, and \(c\) be scoring units. The paired difference at equal total cost decomposes into

\[
  V_s(B-c) - V_b(B) =
  [V_s(B-c) - V_b(B-c)] - [V_b(B)-V_b(B-c)] .
\]

\(V_s\) is indexed by training units and its score allocation is fixed at \(c\). The second term measures the change in control performance from additional training purchases. The decomposition is descriptive for the recorded histories and policies. Its components are not assumed monotone in the amount purchased.

An additional CAMELYON17 policy reuses its purchased random initial labels. It partitions them in two folds by hospital, fits a proxy excluding each fold's validation examples, and averages the branch risks over validation observations within each hospital before taking the worst hospital. It uses the deployed head's probabilities to weight candidate outcomes, then deploys a head trained on all purchased evidence. The fixed validation observations are used adaptively across rounds. This is a low-cost proxy for acquisition, and its score has no independent-audit coverage.

## Data and outcomes

- **OfficeHome.** Label-blind hash-based roles with one excluded domain per configuration. The recorded outcomes cover the three development domains. We report the minimum of domain-level balanced accuracies, class coverage and normalized area under the curve on the shared total-cost window. The same representation and candidate-shortlist rule are used within each cohort. [Author release](https://www.hemanthdv.org/officeHomeDataset.html)
- **CAMELYON17-WILDS.** The publisher-pinned patch archive is restricted to its official training split and hospitals 0, 3 and 4. We cap sampling at 128 patches per patient using metadata and assign whole patients to replay, scoring or outcome roles. Outcome loss is first averaged over patches per patient, then patients within hospital. We report the maximum of these three hospital means. [Official loader](https://raw.githubusercontent.com/p-lambda/wilds/main/wilds/datasets/camelyon17_dataset.py)
- **NuCLS.** An exploratory inventory of rater status, votes and independent patients from the public anchor table. The reference is expectation-maximization pathologist consensus. [Author release](https://sites.google.com/view/nucls/multi-rater)

## Numerical optimization

A matrix-free conjugate-gradient update uses the same multinomial Hessian as the dense Newton update, including regularization and damping. It applies the softmax covariance to projected directions and uses a diagonal preconditioner. Each benchmark computes every positive-probability branch of the same four OfficeHome candidates. Gradient and Newton rankings are also compared with exact branch refits. Runtime measurements apply to these implementations, feature widths and runtime.

## Development results

At 94 total units, OfficeHome mean worst-development balanced accuracy was 13.44% for random, 13.32% for entropy, 11.81% for EER and 11.99% for robust EER across 20 fold–seed pairs. Robust EER held a 0.38-point advantage over random and a 0.17-point advantage over entropy at an equal count of 70 training labels, but each control improved when its remaining 24 units bought additional training labels. [OfficeHome development results](../docs/EXPERIMENTAL_FINDINGS.md)

On CAMELYON17, over five seeds at 68 total units, the paid robust EER arm reached mean worst-hospital patient-macro Brier of 0.27131. Reusing initial scoring evidence through two-fold cross-fitting reduced this to 0.17775, while shortlist entropy reached 0.11279 and full-pool entropy reached 0.11512. The cross-fit proxy improved on paid robust EER in four seeds and on shortlist entropy in one. These results favor simple entropy acquisition in this setup. [Validation and results](../docs/EXPERIMENTAL_FINDINGS.md)

In the 9 December reproduction, the width-96 matrix-free solver used 3.84 seconds and 348 MiB peak process RSS for four candidates. The dense solver used 17.47 seconds and 941 MiB. At width 32, matrix-free took 2.14 seconds versus 1.25 seconds dense. The largest utility difference across widths was `1.91e-13`. The separate 5 December record reports 6.02 seconds and 349 MiB versus 26.24 seconds and 942 MiB at width 96. These timings refer to their respective runs. [Reproduced solver table](tables/newton_resources.md) · [Historical source and reproduced findings](../docs/EXPERIMENTAL_FINDINGS.md)

## Statistical scope

This draft reports paired descriptive development outcomes and exposes per-patient and per-seed data in the run reports. Seeds and overlapping folds are not independent observations about future domains. There are two outcome and two scoring patients in each CAMELYON17 development hospital. There are five NuCLS patients with one patient per site. Planned confirmatory analysis requires a practical effect threshold, independent evaluation units and supervisor authorization. Development scoring reuse precludes a fresh-audit certificate.

## Reproducibility

The 9 December reproduction matched the reported low-budget means after restoring the original dataset releases and rerunning the approved designs. Separate evidence records preserve the configuration fingerprints and all paired endpoints. [Reproducibility report](../docs/REPRODUCIBILITY_REPORT.md) · [Aggregate evidence](../docs/evidence/development_reproduction_2026_12_09.json)

The OfficeHome figure links each control's equal-training endpoint to its equal-total-cost endpoint, with robust EER held at its observed endpoint. The CAMELYON17 figure shows each seed as a circle and the mean as an outlined diamond. [OfficeHome figure](figures/officehome_cost_matching.pdf) · [CAMELYON17 figure](figures/camelyon17_development_brier.pdf) · [Experiment ledger](../docs/EXPERIMENT_LEDGER.csv)

The plotted learning curves use the intersection of spend checkpoints shared across the included policies and replicates. The CSV tables carry the experiment IDs and source digests. Published results under their original protocols are documented separately. [Learning curves](figures/matched_budget_learning_curves.pdf) · [Solver resources](figures/officehome_newton_resources.pdf) · [OfficeHome table](tables/officehome_matched_budget.md) · [CAMELYON17 table](tables/camelyon17_matched_budget.md) · [Hospital table](tables/camelyon17_hospital_brier.md) · [Published comparison](../docs/RELATED_WORK_MATRIX.md)

See the manuscript [claim source register](CLAIM_SOURCES.md) for the artifact and configuration behind each quantitative result.

## Pathology acquisition study

A pathology-only study evaluated Original RIVA against 14 acquisition methods across 10 settings (CAMELYON17, MHIST, PCam, CIFAR-10N and two expanded datasets). Original RIVA ranked first in 1 of 10 acquisition settings (mean rank 9.10/12) and 0 of 10 DL-MLP settings, and its simultaneous certificate certified 0 steps while falling back 26,926 times. A recovery programme kept Original RIVA unchanged and isolated three variants: a sign-safe cost rule (`riva_safe`), a rank-one Laplace branch refit with zero-information skip (`riva_lap`), and an empirical-Bernstein certificate (`riva_lap_eb`). RIVA-L improved over Original RIVA by +0.0206 worst-balanced-accuracy AULC in acquisition (p = 2.06e-05, 60/80 seeds) and +0.0196 with DL-MLP heads (p = 6.19e-04), but remained 0.0240 below Entropy (p = 2.22e-05) and reached or exceeded the best non-RIVA baseline in 0 of 8 pathology settings. The empirical-Bernstein certificate still certified 0 steps. Predictive superiority is therefore not established; the contribution is the sign-bias and screening diagnosis, the isolated correction, and the quantified remaining gap. [Recovery report](../docs/RIVA_RECOVERY.md) · [Acquisition table](tables/riva_acquisition_aulc.csv) · [Paired contrasts](tables/riva_paired_contrasts_primary.csv)

## Pathology Phase 2: posterior-balanced risk acquisition

A second stage kept Original RIVA and RIVA-L as mandatory comparators and diagnosed why RIVA-L trailed the strongest baselines: its repeat cost share was 0.460 (Entropy 0.052, BADGE 0.000), its unique-item rate 0.529 (0.948-1.000), and its selected-positive rate 0.352 (0.450-0.471). RIVA-CBPI adds class-balanced Brier risk per domain and integrates the post-refit risk over the rank-one Laplace posterior on the RIVA-L base. Across 8 pathology settings x 10 seeds it improved over Original RIVA by +0.0366 worst-balanced-accuracy AULC (95% CI [+0.0239, +0.0493], p = 1.73e-07, 62/80) and over RIVA-L by +0.0160 (CI [+0.0074, +0.0246], p = 3.76e-04, 56/80), improving mean rank to 5.5/16 and reaching first place in 3/8 settings. Against Entropy/Active lab (-0.0079, p = 0.112) and BADGE (-0.0035, p = 0.536) the difference is not significant, so predictive superiority remains unestablished; the gap to the best baseline narrowed from 0.0240 to 0.0079. [Phase 2 report](../docs/RIVA_PHASE2.md) · [CBPI table](tables/riva_cbpi_aulc.csv) · [Paired contrasts](tables/riva_cbpi_contrasts.csv)
