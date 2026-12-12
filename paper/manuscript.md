# Scoring-label expenditure in active learning under distribution shift

Development study · manuscript draft

The expanded development manuscript covers complementary search, human and expert-vote studies, larger-budget OfficeHome controls, paired uncertainty analysis, and the independent computational holdout. This Markdown record preserves the original scoring-label study and its evidence. [Compiled manuscript](manuscript.pdf) · [LaTeX source](manuscript.tex) · [Independent holdout](../docs/CPS_RELEASE_RESULTS.md)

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

## Decision identifiability under unknown annotation noise

An auxiliary analysis asks whether the preferred first-vote acquisition can be identified when the annotation channel cannot. With frozen response-specific refits and known first-vote probabilities, inverse-channel coordinates make the domain risks affine. Linear programming then gives sharp risk contrasts and worst-case regret over compatible binary channels. Two compatible worlds with the same observable first-vote law can still reverse the preferred query. Conversely, the synthetic shared-channel example identifies a decision from cross-stratum ordering without recovering either error rate. These are specializations of loss correction and partially identified decision theory. [Proof and assumptions](../docs/DECISION_IDENTIFIABILITY.md) · [Scientific priority](../docs/SCIENTIFIC_PRIORITY_REVIEW.md)

In the development replay, the conservative scoring-cohort bound covered all 96 checked immediate scoring regrets. No decision was certified as optimal, and using the paid scoring labels changed none of the 32 decisions paired with an audit-blind control. The matched-budget pilot did not establish predictive superiority or savings in reference purchases. [Experiments](../docs/DECISION_IDENTIFICATION_EXPERIMENTS.md) · [Scientific verdict](../docs/FINAL_SCIENTIFIC_VERDICT.md)

## Final matched pathology development study

The final cycle measured calibration, scoring information and the acquisition criterion using 144 factorial trajectories and 88 common-menu comparator trajectories. At 36 units, exposing already purchased scoring references reduced the risk rule's worst-domain Brier by 0.03012 in simulated CAMELYON17, while the same intervention increased it by 0.00086 in MIDOG with recorded votes. Against information acquisition that spent its additional budget entirely on training, the scoring arm was worse by 0.04810 in CAMELYON17 and better by only 0.00014 in MIDOG. These comparisons separate the use of scoring labels from purchase cost for one-step first-vote acquisition. [Controlled allocation](../docs/CONTROLLED_ALLOCATION_RESULTS.md) · [External comparison](../docs/FINAL_EXTERNAL_BASELINE_COMPARISON.md)

The strongest mathematical result is the posterior rank/support boundary with its arbitrary-cap three-domain construction. The paper also reports exact screening with workload-dependent savings and the observed divergence between information scores and predictive risk. The independent pathology test remains subject to protocol freezing and supervisor approval. [Proofs and prior art](../docs/FINAL_MATHEMATICAL_CONTRIBUTION.md) · [Validation scope](../docs/INDEPENDENT_VALIDATION_REPORT.md)

## Representation-level predictive limits

The full-reference logistic diagnostic raised CAMELYON17 development worst-hospital balanced accuracy from 0.809 with the legacy projection to 0.913 with native ResNet-50 features. On identical MIDOG crops, the full-reference DINOv2 PCA128 probe reached 0.514 worst-domain balanced accuracy. The selected representations improved all eight acquisition policies on CAMELYON17 and binary CIFAR-10N. With 16 new votes on MIDOG, RIVA achieved 0.1800 mean worst-domain Brier and 0.476 worst-domain balanced accuracy across two openings. Every estimable adjusted MIDOG interval included zero across final paired comparisons and representation interactions. No MIDOG trajectory achieved the frozen joint BA and recall target. [Supervised headroom](../docs/PREDICTIVE_HEADROOM_ANALYSIS.md) · [Matched acquisition and paired analysis](../docs/STRONG_MODEL_ACQUISITION_RESULTS.md)

On 12 full-width, 48-action three-vote profiles, median complete batch selection, verification and refit cost was 209 ms for exact branch-and-bound and 409 ms for the optional Frank–Wolfe backend. This complements the earlier smaller-width workload on which Frank–Wolfe was faster. The new fitted legacy screening profiles found no additional rank-specific deletion. The sharp posterior rank/support boundary remains a scoped mathematical characterization. The predictive experiments characterize its practical limitations and leave independent confirmation open. [Optimizer and screening results](../docs/FRANK_WOLFE_BACKEND.md) · [Priority review](../docs/SCIENTIFIC_PRIORITY_REVIEW.md)
## Predictable annotation headroom and joint refits

Six of 48 archived 16-candidate menus showed expected single-vote gain and a lead over the strongest published adaptation of at least .005. An exhaustive development diagnostic then evaluated 1,320 pairs under shared posterior response probabilities and a matched two-vote budget. The joint Newton scores closely matched exact refit scores, but their rankings transferred poorly to expected outcome improvement. The selected MIDOG pairs showed −.00384 mean interaction and −.00564 expected worst-domain balanced-accuracy gain relative to top-two singleton scoring. No cohort met the frozen continuation threshold. Independent evaluation remains subject to the existing authorization requirement. [Headroom](../docs/ACQUISITION_HEADROOM_ANALYSIS.md) · [Pair evidence](../docs/PREDICTIVE_COMPLEMENTARITY.md) · [Approximation and timing](../docs/JOINT_REFIT_APPROXIMATION.md)

## Additional paid opening labels

The final release verifies the existing policies with 64 and 256 opening votes on the same development roles. RIVA's worst-domain balanced-accuracy area rose from .40834 to .48008 in MIDOG, where BEMPS achieved .48642 at 256 votes. The larger opening did not yield a .01 advantage over the strongest matched control in any cohort. [Expanded training report](../docs/EXPANDED_DEVELOPMENT_SUPERVISION.md)
