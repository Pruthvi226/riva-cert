# Experimental findings

## Development reproduction · 9 December 2026 UTC

The original 5 December raw bundle was unavailable at the start of the session. The approved low-budget comparisons were reproduced from verified releases with source `d941369`, restored ResNet-50 features and new run IDs. All 20 OfficeHome fold–seed pairs and five CAMELYON17 seeds completed. The recorded means reproduced at the precision shown below. The brief's historical 2,880-patch CAMELYON17 study uses a different subset and still lacks its raw bundle. [Reproducibility report](REPRODUCIBILITY_REPORT.md) · [Aggregate evidence](evidence/development_reproduction_2026_12_09.json)

| Development endpoint | Random | Entropy | EER | Robust EER | Cross-fitted robust EER |
|---|---:|---:|---:|---:|---:|
| OfficeHome worst-domain balanced accuracy at 94 units | 13.44% | 13.32% | 11.81% | 11.99% | — |
| CAMELYON17 worst-hospital patient-macro Brier at 68 units | 0.24319 | 0.11279 | 0.26280 | 0.27131 | 0.17775 |

At 70 OfficeHome training labels, robust EER led random by 0.38 points and entropy by 0.17 points. At the same total cost of 94 units it trailed them by 1.45 and 1.33 points, respectively. On CAMELYON17, the cross-fitted policy beat paid robust EER in four paired seeds and shortlist entropy in one. Full-pool entropy reached 0.11512 mean Brier. These are descriptive outcomes from the same development data, using simulated annotation units. [OfficeHome cost comparison](../paper/figures/officehome_cost_matching.pdf) · [CAMELYON17 seed results](../paper/figures/camelyon17_development_brier.pdf)

In the reproduced exact-refit comparison, Newton achieved median Spearman correlation 0.80 and median top-three recall 1.00 across four first-round shortlists. Gradient achieved 0.40 and 0.67. Median speedups against exact were 7.53× for Newton and 104.17× for gradient. In the separate dense-versus-matrix-free comparison, timings were 1.25 versus 2.14 seconds at width 32, 6.29 versus 2.85 at width 64, and 17.47 versus 3.84 at width 96. The largest differences across the three widths were `2.48e-10` in branch weights and `1.91e-13` in utility. The timings apply to four candidates and one thread per fit on a shared Kaggle runtime. [Numerical evidence](evidence/development_reproduction_2026_12_09.json)

The existing 23 Python tests and both Chromium and API tests passed. The workbench loaded saved OfficeHome weights, matched the recorded outcome Brier scores across all three development domains, and exported updated reports after purchases under entropy and random policies. [Verification details](REPRODUCIBILITY_REPORT.md)

## Checkpoint recovery · 5 December 2026 UTC

The locally available checkpoint and the configured Git remote both resolve to `263846ea4de4ab18a3e9cdd5decfff8ea8c31843`. The checkpoint has a clean-channel OfficeHome runner, a development split builder, fixed-soft-target and noisy marginal-likelihood references, and conditional audit code. Git refs, history, ignored workspace paths and the Kaggle input mount did not contain the later runs described by the accompanying prompts, their report tool or a later source revision. The recovered checkout passed all 19 of its original tests. The new OfficeHome run independently reproduces the four reported low-budget averages at the published precision. The original WILDS numbers, real-data certificate frequencies, detailed timings and original test log remain historical reports.

The [decision log](DECISION_LOG.md) records Phase 0 review approval for an empirical matched-budget study using generalized EER as an established comparator. The [research protocol](RESEARCH_PROTOCOL.md) controls scientific choices. The separate outer evaluation lock remains closed pending preregistration and supervisor approval.

## Verified input recovery and controlled results

| Evidence | Result | Artifact |
|---|---|---|
| OfficeHome release | 15,588 decoded images, 65 classes and four domains. The author archive SHA-256 matched the registry. Seed-42 folds exclude 21 images in nine cross-domain exact-hash groups. | `artifacts/data_manifests/officehome_validation.json`, `artifacts/data_manifests/exploratory/officehome_loho.json` |
| OfficeHome embeddings | Frozen ImageNet ResNet-50 V2, 15,588 features in 31 shards. GPU extraction used Tesla T4 and PyTorch 2.11.0+cu130. Encoder revision and transform are recorded in the feature manifest. | `artifacts/officehome_resnet50/provenance.json` |
| NuCLS annotation inventory | The public inferred-P-truth anchor table contains 1,358 anchors in 54 fields of view, with five patients across five sites and one person per site. Across 38 rater columns, there are 20,380 class votes, 20,980 instances of an unannotated field of view, 8,806 undetected nuclei and 1,438 unlabeled entries. | `artifacts/nucls_anchor_inventory.json`, [inventory script](../scripts/audit_nucls_reference.py) |
| Fixed-loss audit simulation | In 1,000 trials per scenario at 512 clusters/domain, rectangular, paired and combined positive-bound rates were 0%, 100% and 100% under shared noise and 39.7%, 0% and 3.3% under domain switching. The three bounds covered in all simulated trials. The harmful scenario yielded no positive bound. | `artifacts/paired_audit/seed42_recheck_263846e.json` |
| Predictive and nuisance information | Exact arithmetic gives predictive variances of 1 initially, 2/3 with training alone, 1 with calibration alone and 3/5 jointly. A separate two-purchase example yields variance 26/43 for the optimal pair and 20/27 for greedy selection. | `artifacts/local_information/complementarity.json`, [exact check](../scripts/run_complementarity_check.py) |

The NuCLS inventory reads rater columns and identifiers only. Its P-truth reference is inferred by expectation maximization from pathologist annotations. Patient and site are confounded in this release, and field-of-view assignment, nondetection and unlabeled cells represent distinct mechanisms. The inventory supports exploratory agreement analysis. It cannot identify independent site reliability or establish a patient-level acquisition benefit. [NuCLS multi-rater release](https://sites.google.com/view/nucls/multi-rater)

## OfficeHome development design

The fresh recovery grid uses a fixed 32-dimensional seeded projection of the recovered encoder and four held-out-domain configurations. The held-out domain is excluded from every fit and outcome measurement in its corresponding run. Each arm receives the same label-blind draw of either 64 or 130 initial training labels. Exact EER and robust EER buy 24 clean replay scoring labels across the three development domains, then six training labels. The random and entropy controls spend those same 30 units on training labels. All policies select from the same size-four random shortlist rule, excluding previously acquired examples. EER scores by mean development Brier and robust EER scores by maximum development Brier. Balanced accuracy averages recalls over classes present in each offline development outcome partition. The regularized sum objective uses a fixed penalty of 0.1, so the effective regularization per training example changes with sample size.

Scoring labels are reused across rounds and are charged at the first recorded point. This design has no fresh statistical audit, re-annotation, or measured time per annotation. The `audit_cost` field is a legacy alias for `scoring_cost`. The evaluator holds a separate fixed outcome set for offline development measurement, outside the policy budget and unavailable to acquisition. Use the same curves to calculate paired differences at equal training labels and equal total spend. Their difference is the performance change from the control's additional training purchases. Shared domains and data across seeds and folds limit interpretation to descriptive development performance.

The run artifacts include initial and acquired observations, final head parameters, per-domain metrics, class coverage by purchase, feature and fold digests, and dependency versions. [Grid runner](../scripts/run_officehome_recovery_grid.py) · [Ledger validator and summarizer](../scripts/summarize_officehome_development.py)

### Measured results at 94 total units

| Policy | Training units | Mean classes seen out of 65 | Worst development balanced accuracy |
|---|---:|---:|---:|
| Random | 94 | 49.20 | 13.44% |
| Entropy | 94 | 49.85 | 13.32% |
| EER | 70 | 41.80 | 11.81% |
| Robust EER | 70 | 41.80 | 11.99% |

Across 20 fold–seed pairs, robust EER beat random by 0.38 percentage points and entropy by 0.17 at 70 training labels. The respective control gains from buying 24 more training labels were 1.82 and 1.50 points. Consequently robust EER trailed random by 1.45 points and entropy by 1.33 points at equal total cost. Normalized area on the shared 88–94 unit window was 13.12% for random, 13.12% for entropy, 11.61% for EER and 11.69% for robust EER. Increases in class coverage accompany the matched-cost performance gap. The comparison does not isolate class coverage from other effects of the additional purchased samples. `runs/recovery_officehome/low_summary.json`

## CAMELYON17 development design

The publisher SHA-256 matches the recovered 10,658,894,493-byte archive. Metadata sampling yielded 3,328 patches from 26 patients and 30 slides in official training hospitals 0, 3 and 4. Fourteen patients supply the replay pool, six supply scores and six supply offline outcome measurements. The scoring and outcome groups each have two patients per hospital. The model uses frozen ImageNet ResNet-50 V2 features with a fixed 64-dimensional projection and a regularized linear head. Each replay starts from the same 32 initial labels within seed. Paid-score EER uses 24 scoring units and 12 new training units. The remaining policies spend all 36 on training. An entropy arm uses the full pool and the other arms share the size-12 random-shortlist rule. [Subset source](../scripts/prepare_camelyon17_development.py) · [Replay source](../scripts/run_camelyon17_development.py)

Cross-fitted robust EER uses the randomly purchased initial labels to estimate scoring risk. It fits each proxy on evidence excluding its held-out initial fold and averages the predictions' losses by domain across both folds. The terminal risk is evaluated separately for each candidate outcome, and the deployed model supplies the observation probabilities. The fixed validation observations are reused adaptively. The scorer falls back to entropy if initial coverage cannot support two folds in every domain.

All comparisons use patient-macro Brier in each hospital and then report the maximum across hospitals. The held-out official hospitals and official ID validation roles remain excluded. With only two scoring patients per hospital, the protocol's Hoeffding radius at 25 candidate branch models and 5% failure probability would exceed one. The rectangular certificate would be vacuous even with fresh clusters of that size. The scoring set in these runs is reused.

### Measured results at 68 total units

| Policy | Training units | Scoring units | Mean worst-hospital patient-macro Brier |
|---|---:|---:|---:|
| Random | 68 | 0 | 0.24319 |
| Entropy | 68 | 0 | 0.11279 |
| Full-pool entropy | 68 | 0 | 0.11512 |
| EER | 44 | 24 | 0.26280 |
| Robust EER | 44 | 24 | 0.27131 |
| Cross-fitted robust EER | 68 | 0 | 0.17775 |

Cross-fitting lowered mean worst-hospital Brier by 0.09356 against paid robust EER and had lower loss in four of five paired seeds. It was 0.06496 worse than shortlist entropy on average and had lower loss in one seed. None of its 180 rounds used the entropy fallback. Paid robust EER trailed shortlist entropy by 0.13104 at equal training count and by 0.15852 at equal total cost. The extra 24 training purchases improved entropy's loss by 0.02748. Scoring overhead accounts for part of the gap on these patients. The [aggregator](../scripts/summarize_camelyon17_development.py) verifies each budget and recomputes the patient-macro endpoints. Complete paired and hospital-level results are in `runs/camelyon17_development/comparison.json` with SHA-256 `2d1534fa878ca3443a5f97fce3ab73041fa4e6f31cd501bf66b9b3856f830035`.

The seed-45 run initially stopped with an abnormal L-BFGS-B line-search status. The convex reference now re-evaluates objective and gradient when the optimizer reports an abnormal status and only uses the returned weights when the values are finite and the gradient meets the existing tolerance. The retry recorded gradient infinity-norms of approximately `7.47e-9` and `1.04e-9` for abnormal exits. Seeds 45 and 46 completed. Earlier completed seeds were retained. [Solver](../src/riva_cert/models/convex_reference.py) · `runs/camelyon17_development/retry_45_46.log`

## Numerical optimization and prototype

The four-candidate solver benchmark uses a single OfficeHome fold and seed, with one BLAS thread per process on the shared Kaggle runtime. Matrix-free conjugate gradient and dense Cholesky use the same damped Newton Hessian. The matrix-free path applies it as an operator and uses its diagonal as a preconditioner. Absolute peak process RSS includes model and feature loading.

| Projection width | Dense seconds | Matrix-free seconds | Dense peak RSS | Matrix-free peak RSS |
|---:|---:|---:|---:|---:|
| 32 | 2.26 | 3.63 | 375 MiB | 307 MiB |
| 64 | 10.58 | 4.61 | 593 MiB | 326 MiB |
| 96 | 26.24 | 6.02 | 942 MiB | 349 MiB |

The largest branch-weight difference was approximately `2.48e-10`, and the largest utility difference was approximately `1.91e-13`. The result establishes a crossover in the measured configurations and agreement between two implementations of one Newton step. Exact refit agreement is a separate question. [Benchmark](../scripts/benchmark_officehome_newton.py) · [Comparison script](../scripts/summarize_officehome_newton.py) · `runs/officehome_newton/comparison.json`

Across four seed-42 OfficeHome fold benchmarks, median Newton speedup against exact refits was 7.46× with Spearman 0.80 and median top-three recall 1.0. Median gradient speedup was 134.39× with Spearman 0.40 and top-three recall 0.67. The shortlist contained four candidates. The Newton median absolute utility error was 0.01485, versus 0.00089 for the gradient step. This demonstrates that close utility magnitude and close candidate ranking are distinct criteria. `runs/recovery_officehome/low_summary.json`

The FastAPI and React/TypeScript workbench loads the measured OfficeHome head and verified dataset. Chromium exercised two policy runs, label replay, refits, metric recomputation, budget limits and a downloadable report. The SQLite transaction prevents a repeated round request from spending twice. The workbench supports clean-channel development replay locally. Live multi-rater re-annotation and hosted deployment remain open. [UI setup](../README.md) · [Browser and API checks](../frontend/tests/workbench.spec.ts)

## Mathematical scope

In a local two-parameter information model with diagonal starting precision `diag(A, D)`, let a training observation add the outer product of `(a, b)` and calibration add the outer product of `(0, c)`. The predictive precision after both is `A + a² − a²b²/(D + b² + c²)`. Calibration alone leaves predictive precision constant. Its gain in predictive precision after training is `a²b²c² / ((D + b²)(D + b² + c²))`, strictly positive when all three action coordinates are nonzero. The covariance interpretation is exact for independent observations in the specified linear-Gaussian model. In noisy classification it would be a local information approximation and would need an identifiable observation model.

For repeated annotations on a common latent class, add conditional Fisher information using the observation-history score and its conditional expectation. The cross term between the accumulated score and the next conditional score vanishes because the next score has conditional mean zero under regular fixed support. Summing unconditional single-vote information would generally give the wrong joint experiment. Even with symmetric binary flips, an unrestricted predictive probability and an unknown flip probability enter a single marginal probability only through `q = η + (1 − 2η)p`. This admits multiple parameterizations and gives no joint identifiability by itself.

The [novelty matrix](NOVELTY_MATRIX.md) records the nearest design objectives. The controlled example demonstrates a failure of greedy selection for a specified information model. It provides no evidence of priority or improved classification risk.
