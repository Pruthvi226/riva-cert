# Adaptive predictive experiments

## Final multi-budget development study

At the larger opening and 36 added units, mean endpoint worst-domain Brier was as follows. Each cell averages four paired seeds. The noisy opening contains 64 first votes and four paid repeat-and-reference pairs. OfficeHome starts with 94 clean observations.

| Policy | OfficeHome | CAMELYON17 | CIFAR-10N | MIDOG |
|---|---:|---:|---:|---:|
| Random | 0.01527 | 0.49073 | 0.10981 | 0.21661 |
| Margin | 0.01582 | 0.45745 | 0.11184 | 0.21055 |
| Laplace BALD | 0.01531 | 0.46581 | 0.11015 | 0.21196 |
| Mean EER | 0.01571 | 0.49310 | 0.11199 | 0.21863 |
| Domain-weighted uncertainty | 0.01583 | 0.46248 | 0.11184 | 0.21138 |
| Adapted ActiveLab | — | — | 0.11021 | 0.20863 |
| Training-only RIVA | 0.01545 | 0.45588 | 0.10922 | 0.20991 |
| Adaptive information | 0.01545 | 0.34710 | 0.10815 | 0.21117 |
| One-step Brier | 0.01557 | 0.47618 | 0.12830 | 0.21604 |
| Two-step Brier | 0.01557 | 0.47385 | 0.12779 | 0.21599 |
| Paid two-step Brier | — | 0.34128 | — | 0.20763 |
| RIVA with matched scoring spend | — | 0.45845 | — | 0.21975 |

Two-step Brier is a two-unit receding-horizon approximation that compares an affordable reference with contingent sequences of two single-unit purchases. Results at both opening sizes do not meet the 0.005 effect threshold. Simulated CAMELYON17 paid results warrant an independent assessment, and the MIDOG margin against adaptive information is 0.00354. At 18 units the nonlinear head also failed to give Brier lookahead a consistent advantage. [All metrics and budgets](evidence/final_release/final_development_metrics.csv) · [Paired effects](FINAL_STATISTICAL_ANALYSIS.md) · [Nonlinear models](FINAL_TRAINING_REPORT.md) · [Costs](ANNOTATION_ALLOCATION_RESULTS.md)

## Earlier four-cohort comparison

Every trajectory purchases one feasible response, updates its ledger, refits the logistic head, and chooses again under the remaining budget. The frozen comparison uses four new shortlist seeds per policy with two assigned to each development role swap. OfficeHome starts with 94 clean observations. The noisy cohorts start with 64 first votes plus four paid repeat-and-reference pairs (76 units). All 260 trajectories spend 18 more units, for 4,680 additional units and 4,339 model-updating purchases. Paid scoring labels occupy part of the same budget. Raw evidence stores the model checkpoint hash, parameters counted, training and choice time, per-round expenditure, domain metrics and paired differences. There are 260 fitted final checkpoints in the ignored local run directory. [Adaptive evidence](evidence/information_risk_adaptive.json) · [Budget configuration](../configs/information_risk_protocol.json)

## Development cohorts and model scope

- CAMELYON17-WILDS uses 3,328 patches from 26 patients in the three official training hospitals. The label join uses full archive member identifiers and the recorded manifest. Metadata from the publisher-pinned archive prefix is fingerprinted and joined by patient, slide, hospital and role. Only the selected official training rows supply labels. The response channels are simulated. Each outcome assignment has two patients per hospital. [WILDS](https://wilds.stanford.edu/datasets/)
- MIDOG 2025 uses the exact public training release that matches the restored embedding cache. Original specimen separation is checked against the CSV. The two outcome assignments have 121 and 71 specimens across seven tumor groups. Expert one and two are recorded responses and the panel majority is the evaluation reference. [MIDOG training asset](https://doi.org/10.5281/zenodo.15188326)
- CIFAR-10N uses 8,000 cached original training images joined to the fingerprinted publisher annotation file. It uses two recorded noisy responses and the original binary reference classes derived from official training labels. The two outcome roles contain 2,000 and 1,200 independently indexed images. There is one evaluation domain. [Official CIFAR-N release](https://github.com/UCSC-REAL/cifar-10-100n)
- OfficeHome uses the recovered clean-label development fold. The independent scoring and outcome halves are formed before looking at outcome values, within each of its three domains. The same rare one-vs-rest class is fixed from the original paid observations. The outcome halves have 979 images each. [OfficeHome release](https://arxiv.org/abs/1706.07522)

All models use verified frozen representations. The clean head has 33 parameters and ridge penalty 1. Noisy heads use the same feature count with ridge 0.5 and plug-in channel estimates. Their local Fisher score controls classifier uncertainty conditional on fitted annotation rates. It is the RIVA information criterion in a common annotation model, with the native joint classifier-and-channel model checked separately. The evaluation outcome labels are unavailable to the planner. Patients and specimens do not cross roles. The locked outer evaluation has no role in the study.

## Final worst-domain Brier

Means of four prospectively assigned development trajectories per row. Lower is better. The training-only methods share a shortlist selection rule, observed states and initial costs. Policies diverge through their actual purchases.

| Policy | OfficeHome | CAMELYON17 | CIFAR-10N | MIDOG 2025 |
|---|---:|---:|---:|---:|
| RIVA information | 0.015633 | 0.424273 | 0.107941 | 0.203028 |
| Full-refit RIVA trace | 0.015874 | 0.440649 | 0.109379 | 0.208495 |
| Random | 0.016048 | 0.439881 | 0.113263 | 0.206139 |
| Entropy | 0.015977 | 0.429131 | 0.109696 | 0.202621 |
| Singleton BADGE | 0.015977 | 0.429131 | 0.110701 | 0.202621 |
| Singleton BAIT adaptation | 0.015731 | 0.406233 | 0.107149 | 0.208999 |
| Laplace EPIG | 0.015750 | 0.432361 | 0.111109 | 0.207607 |
| Fixed predictive-proxy expected loss | 0.016144 | 0.469983 | 0.122920 | 0.204617 |
| Proper Bayesian Brier lookahead | 0.015744 | 0.437473 | 0.113275 | 0.206518 |
| Robust self-risk EER | 0.015814 | 0.472410 | 0.109408 | 0.207297 |
| Matched DAPA | 0.016179 | 0.441845 | 0.110701 | 0.205386 |
| Priced scoring residual | 0.016248 | 0.427476 | 0.122139 | 0.201577 |
| RIVA with matched scoring expenditure | 0.015792 | 0.447442 | 0.108796 | 0.200755 |

BADGE uses the single-item pseudo-gradient norm. BAIT uses the mean predictive Fisher trace over the shared scoring groups. EPIG and proper Bayesian Brier use the same Laplace sampling design and observation probabilities, with mutual information and posterior predictive mean-square change respectively. The latter was added as a literature-grounded comparator after the alignment diagnostic and before the adaptive runs. Expected loss uses the old predicted labels as a fixed probability proxy. Robust EER uses future heads' own classification uncertainty after exact local refits and takes the worst scoring group separately for each branch. These are explicitly compatible adaptations on a fixed representation. The archived historical DAPA comparison is separate. [Matched DAPA](MATCHED_DAPA_RESULTS.md) · [Literature mapping](SCIENTIFIC_PRIORITY_REVIEW.md)

The full-refit trace's mean final worst Brier is higher than local RIVA in every cohort, including by 0.00547 on MIDOG. In that cohort the normalized learning-curve area also worsens from 0.201898 to 0.206174. The paired final MIDOG effects for refit minus RIVA are −0.006890, +0.011854, +0.011949 and +0.004954. Three are in the harmful direction. The two corrections do not meet the frozen 0.005 improvement target. The MIDOG paid residual's slight improvement over training-only RIVA disappears against the matched audit-expense control. In CIFAR-10N it is worse than that matched control in all four seeds. [Cost effects](ANNOTATION_OPPORTUNITY_COST.md) · [Study figures](evidence/information_risk_adaptive.svg)

The artifact includes average-domain Brier, balanced accuracy and macro-F1. For example, MIDOG mean Brier changes from 0.126739 under local RIVA to 0.125047 after full-refit selection while worst-domain Brier worsens. Balanced accuracy remains near 0.50 in both the MIDOG and OfficeHome setups. The Brier comparisons reflect probability quality and do not imply that these heads discriminate the minority class well at threshold 0.5. CIFAR-10N local RIVA has mean balanced accuracy 0.8614 and macro-F1 0.8680 in this binary task.

Median total MIDOG head-fit time is 49.2 ms for RIVA and 49.7 ms for the full-refit variant across the real learning trajectory. Acquisition computation increases from 76.0 to 1,354.4 ms because the latter refits many hypothetical models. The archived data and matched acquisition experiment were single-threaded. The artifacts separately log compilation-independent model time, acquisition and inclusive wall time. A formal equal-compute predictive comparison was not run.

## Statistical interpretation

The artifact reports each paired seed, each evaluation domain and differences under common unit weighting. It includes anonymized ordinal patient/specimen effects for the main paid correction comparison. Stratified paired bootstrap intervals resample evaluation units inside domains for a fixed fitted pair. They are conditional descriptive intervals, without adjustment across policies, folds or seeds. CAMELYON17 has only two patients per domain per assignment, so no bootstrap interval is reported there. MIDOG's adaptive-mix estimate favors mixing in three of four seeds, and its four paired conditional intervals all include zero. The two role assignments reuse the same acquisition pool. Four repeats do not estimate generalization across hospitals or benchmark replicates. There is no confirmatory power claim.

## Reproduction

Run from the repository root with the benchmark and experiment dependencies, and with the verified cached representations restored. The local source folder needs `midog25-train.csv`, `camelyon17-development-labels.csv` and `cifar10n-development-labels.npz`. The label-preparation commands use the publisher-pinned CAMELYON17 archive prefix and CIFAR-10N annotation file, with PyTorch available for the CIFAR join. The restore script and run evidence check the content fingerprints. [Archive recovery](ARTIFACT_RECOVERY.md) · [Development label preparation](../scripts/restore_alignment_labels.py)

```powershell
$v1 = 'checkpoints/recovered_replay_v1/restored'
$v2 = 'checkpoints/recovered_cps_v2/restored'
$sources = 'runs/information_risk_sources'
$data = @('--version-one', $v1, '--version-two', $v2, '--sources', $sources)
$replay = $data + @('--officehome', 'checkpoints/officehome_workbench')

python scripts/restore_alignment_labels.py camelyon17 --source "$sources/camelyon-head.part" --manifest "$v2/artifacts/camelyon17_development/manifest.parquet" --output "$sources/camelyon17-development-labels.csv"
python scripts/restore_alignment_labels.py cifar10n --source "$sources/CIFAR-10_human.pt" --manifest "$v2/artifacts/cifar10n_channel/features.npz" --output "$sources/cifar10n-development-labels.npz"

python scripts/benchmark_information_risk.py @replay --phase diagnostic --output docs/evidence/information_risk_diagnostic.json
python scripts/benchmark_information_risk.py @replay --phase mechanism --datasets midog25 --output docs/evidence/information_risk_controls.json
python scripts/benchmark_information_risk.py @replay --phase adaptive --output docs/evidence/information_risk_adaptive.json
python scripts/benchmark_information_risk_native.py @data --output docs/evidence/information_risk_native.json
python scripts/plot_information_risk.py
```

The native sensitivity runner checks the original joint head, which includes two nuisance parameters beyond the 33 classifier coefficients. The matched noisy-channel adaptive runner separately estimates the observation rates and records fitted classifier size. It writes checkpoints to `runs/information_risk_models` by default. Timings reflect the execution machine. [Native sensitivity](INFORMATION_RISK_GAP.md#sensitivity-to-the-original-joint-channel-head) · [Adaptive model and effect records](evidence/information_risk_adaptive.json)
