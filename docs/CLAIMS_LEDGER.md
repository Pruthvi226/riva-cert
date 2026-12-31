# Claims ledger

## RIVA Phase 4B asymmetric multi-channel pathology · 31 December 2026 UTC

| Claim | Status | Evidence |
|---|---|---|
| RIVA-BR-CAL-v2 (`riva_br_cal_v2`) demonstrates Option B predictive superiority across all four pre-registered gates | Unsupported (CAMELYON17 positive only) | 3600 locked cells (8 settings x 25 seeds x 18 methods). Gate 1 passes both CAMELYON17 cost ratios (`camelyon17_r3` rank 1/18, AULC 0.7451; `camelyon17_r4` rank 1/18, 0.7369) and fails the other six: NuCLS degenerate (rank 18/18, 0.4226 / 0.4269), MHIST rank 2/18 behind `active_lab_nc` (AULC 0.5514 / 0.5488), CrowdGleason rank 17/18 (0.4693) and 16/18 (0.4767); Gate 2 dual-dataset false (only CAMELYON17 passes); Gate 3 true on the Gate-1-passing settings (expert share 21.0-23.5% in the 10-60% band, domain targeting >= `entropy_routed`; CrowdGleason share 34.1%/25.8% also in band with targeting >= `entropy_routed`); Gate 4 false (CrowdGleason is a primary base and its deltas are negative at both ratios, and its dev diagnostic is negative). Overall superiority declared: **false**. [Protocol](RIVA_PHASE4B_PROTOCOL.md) · [Results](RIVA_PHASE4B_RESULTS.md) · [Evidence](evidence/riva_phase4b.json) · [Gate table](../paper/tables/riva_p4b_gate_summary.csv) |
| RIVA-BR-CAL-v2 beats all four baseline classes on CAMELYON17 (hospital shift, synthetic class/domain-dependent cheap noise) | Verified on locked outer splits | Vs best cheap-only: +0.1385 (r3) / +0.1304 (r4); vs best expert-only (`entropy_expert`): +0.0452 / +0.0578; vs best routed (`entropy_routed_nc`): +0.0522 / +0.0655; vs best active lab (`active_lab_nc`): +0.1345 / +0.1264; all 95% cluster-bootstrap CIs strictly > 0 and Holm-adjusted p = 0.002 (floor at 1/2000 bootstrap resolution). Expert cost share 21.0-23.5% with higher expert-query rate on shifted domain 3 than `entropy_routed` (0.190/0.129 vs 0.000). No significant dev AULC loss. [Contrasts](../paper/tables/riva_p4b_contrasts.csv) |
| RIVA-BR-CAL-v2 beats the cheap-only, expert-only and routed baseline classes on MHIST but not the active-lab class | Partly supported (mixed, preregistered Gate 1 fails) | MHIST r3/r5 (25 seeds): vs best cheap-only (`random_cheap`) +0.0196 / +0.0168; vs best expert-only (`random_expert`) +0.0063 / +0.0131; vs best routed (`entropy_routed_nc`) +0.0183 / +0.0191; all CIs > 0, Holm p <= 0.016. Vs `active_lab_nc`: -0.0092 / -0.0114 (95% CI [-0.0142,-0.0044] / [-0.0159,-0.0066], Holm p = 0.002); dev diagnostic loss not significant (p = 0.085 / 0.054). `active_lab_nc` is the best overall method in both MHIST settings. [Contrasts](../paper/tables/riva_p4b_contrasts.csv) · [AULC](../paper/tables/riva_p4b_aulc.csv) |
| RIVA-BR-CAL-v2 beats baselines on CrowdGleason (real multi-rater Gleason grading) | Unsupported (explicit negative, dev gate failed before the sweep) | Pre-sweep dev sanity gate FAIL per protocol section 6 (dev AULC 0.5334 vs `riva_br_cheap` 0.5883; minority expert rate 0.174 vs 0.423; expert share 34.8% passed); the sweep was run anyway and confirms the negative: delta vs best of every baseline class is negative at both ratios (cheap-only -0.0260 / -0.0183, expert-only -0.0196 / -0.0130, routed -0.0154 / -0.0162, active lab -0.0285 / -0.0220; all 95% CIs < 0, Holm p = 0.002). Expert share 34.1% / 25.8% in band with targeting >= `entropy_routed`, so the failure is acquisition quality, not budget mechanics. [Contrasts](../paper/tables/riva_p4b_contrasts.csv) · [Gate table](../paper/tables/riva_p4b_gate.csv) |
| RIVA-BR-CAL-v2 beats baselines on NuCLS real multi-rater data | Unsupported (dataset degenerate at slide-grouped splits) | NuCLS staged Evaluation table has 914 items (35 uncommon-class truth positives); slide-grouped split leaves pool 4/185 positives and dev 4/257; cheap NP votes mark 3/914 positives (accuracy 0.965) and queried pathologist votes mark 150/914 vs 35 truth (accuracy 0.822). Most methods collapse to constant predictors (AULC 0.5000); `riva_br_cal_v2` balanced decision rule yields 0.4226 (r3) / 0.4269 (r5), delta -0.0774 / -0.0731 vs every class representative, and significant dev loss (-0.055). Only `eval_ptruth.csv` + 53 anchors are staged; the Unbiased-control table is absent. [Results](RIVA_PHASE4B_RESULTS.md) · [Evidence](evidence/riva_phase4b.json) |
| Phase 4B sweep, analysis and budget accounting are complete and auditable | Verified | 3600/3600 result cells loaded by `scripts/analyze_riva_phase4b.py` (8 settings x 25 seeds x 18 methods; CrowdGleason cg_r3/cg_r5 finished after staged decode of 21,199 patches, manifest 21,079 rows with zero train/val-outer WSI overlap); every candidate cell reconciles acquisition cost exactly (`accounting_ok=1.0`); tables `paper/tables/riva_p4b_*`, figures `paper/figures/riva_p4b_*`, evidence `docs/evidence/riva_phase4b.json`. Original RIVA, RIVA-L, `riva_br_cheap` and Phase 4 artifacts/methods remain untouched controls; old audit-pair calibration path retained for non-noise-corrected methods. Peak memory not instrumented (`not_measured`); wall times not a controlled comparison. MIDOG 2025 excluded (near-0.50 BA headroom). |

## RIVA Phase 4 multi-channel pathology · 30 December 2026 UTC

| Claim | Status | Evidence |
|---|---|---|
| RIVA-BR-CAL demonstrates predictive superiority in multi-channel pathology annotation economics across all four pre-registered gates | Unsupported | 1320 cells complete (6 settings × 10 seeds × 22 methods). Candidate ranks: `midog25_r5` 18/22 (AULC 0.4853), `midog25_r10` 18/22 (0.4853), `camelyon17_r5` 5/22 (0.6694), `camelyon17_r10` 3/22 (0.6736), `mhist_r5` 3/22 (0.5291), `mhist_r7` 4/22 (0.5225). Gate 1 passes 0/6 settings; Gate 2/3/4 false; best overall baseline in every setting is a non-RIVA method. Significant individual wins only `camelyon17_r10` vs best expert-only (`bait_expert`, +0.0350, CI [+0.0160,+0.0463]) and `mhist_r5` vs expert-only/routed/active_lab. [Protocol](RIVA_PHASE4_MULTICHANNEL_PROTOCOL.md) · [Results](RIVA_PHASE4_MULTICHANNEL_RESULTS.md) · [Evidence](evidence/riva_phase4_multichannel.json) · [Gate table](../paper/tables/riva_p4_mc_gate.csv) |
| Online channel calibration in RIVA-BR-CAL improves over uncalibrated RIVA-BR-MC | Unsupported / negligible | Paired delta vs `riva_br_mc` is 0.0000 in 5/6 settings (identical cheap-only allocation) and +0.0011 (CI [-0.0023,+0.0034]) on `camelyon17_r5`. [Contrast table](../paper/tables/riva_p4_mc_contrasts.csv) |
| RIVA-BR-CAL outperforms preserved prior RIVA controls on multi-channel tasks | Observed vs Original RIVA; partial vs RIVA-L | Vs Original RIVA delta positive with bootstrap CI lower > 0 in all 6 settings (+0.0092 to +0.0656); vs RIVA-L positive CI in 5/6 settings (not significant on `midog25_r5`, +0.0052 CI [-0.0018,+0.0155]). [Contrast table](../paper/tables/riva_p4_mc_contrasts.csv) |
| RIVA-BR-CAL allocates most cost to cheap labels while retaining empirical cheap-label accuracy | Measured | Cheap cost share 0.976-1.000 and expert cost share 0.000-0.024 for candidate across settings; empirical cheap accuracy vs ground-truth label 0.809-0.954. Original RIVA expert cost share 0.410-0.827. All 1320 cells reconcile acquisition costs to the budget checkpoints exactly (`accounting_ok=1.0` for every method/setting). [Channel table](../paper/tables/riva_p4_mc_channel_allocation.csv) |
| Real multi-rater NuCLS data were included | Blocked | NuCLS content host (Dropbox) remains blocked; MHIST is the sole real multi-rater dataset. MHIST and MIDOG 2025 evaluation labels derive from the same recorded rater panel that supplies the cheap channel (panel-overlap limitation); CAMELYON17 cheap noise is synthetic conditional with clean labels. [Protocol](RIVA_PHASE4_MULTICHANNEL_PROTOCOL.md#6-documented-limitations--deviations) |
| Phase 4 multi-channel results are complete and pre-registered | Verified | Protocol locked before formal sweep; 1320 result cells loaded and analyzed by `scripts/analyze_riva_phase4_multichannel.py`, producing evidence JSON, 7 CSV/MD/TeX tables and 4 PNG/PDF figures. Peak memory not measured; wall-clock times were recorded under shared-host CPU contention and are not a controlled timing comparison. [Results](RIVA_PHASE4_MULTICHANNEL_RESULTS.md) |

## RIVA pathology benchmark · 29 December 2026 UTC

| Claim | Status | Evidence |
|---|---|---|
| RIVA shows predictive superiority over the baseline acquisition policies across pathology datasets | Unsupported | First in 1 of 10 acquisition settings (CAMELYON17 / PHIKON, 0.5895) with mean rank 9.10/12; first in 0 of 10 with DL-MLP heads (mean rank 9.30/12) and 1 of 4 with DL-CNN (mean rank 3.00/5). On the expanded datasets RIVA trails the best baseline by -0.0966 (CAMELYON17 expanded / DINOv2) and -0.0665 (PCam expanded / DINOv2) AULC. [Results](RIVA_PATHOLOGY_RESULTS.md) · [Evidence](evidence/riva_pathology_2026_12_29.json) |
| RIVA equals Robust EER when development and outer domains coincide | Observed on the single-domain settings including PCam (expanded) | Zero paired difference in balanced accuracy and robust Brier on MHIST, PCam, CIFAR-10N and PCam (expanded); on CAMELYON17 (expanded), which has two outer domains, the paired difference versus Robust EER is +0.0041 (2/10 wins, p=0.474). [Acquisition table](../paper/tables/riva_acquisition_aulc.csv) · [Paired contrasts](../paper/tables/riva_paired_contrasts.csv) |
| The simultaneous lower-confidence-bound certificate certifies RIVA look-ahead switch steps | Unsupported | Zero certified steps and 26926 fallback steps across 120 setting/method diagnostics; all RIVA look-ahead decisions used fallback. [Certificate table](../paper/tables/riva_certificate_diagnostics.csv) |
| The pathology benchmark grid and results export are complete | Verified | 1200 acquisition, 1200 DL-MLP and 60 DL-CNN result files across 10 settings summarized into `runs/riva_pathology/results/summary.json`; exported tables, figures, evidence JSON, extended estimates (337 per-domain rows, 120 action rows, 472 uncertainty rows) and report generated by `scripts/export_riva_pathology_results.py`. [Report](RIVA_PATHOLOGY_RESULTS.md) · [Extended evidence](evidence/riva_pathology_extended_2026_12_29.json) |
| Expanded pathology datasets improve RIVA's relative standing | Unsupported | CAMELYON17 expanded (18,200 items) RIVA acquisition AULC 0.6008 vs best baseline Entropy 0.6973 (rank 11/12) and DL-MLP 0.5956 vs 0.7032 (rank 11/12); PCam expanded (16,000 items) RIVA acquisition AULC 0.6874 vs Entropy 0.7540 (rank 10/12) and DL-MLP 0.6790 vs BALD 0.7573 (rank 10/12). [Acquisition table](../paper/tables/riva_acquisition_aulc.csv) |
| Remote Kaggle GPU outputs were downloaded and compared with the local DL-CNN run | Blocked by workspace network allowlist | Kaggle kernel `pruthvirajpanduga/riva-dl-kernel-v3` is complete under Vault-token authentication, but `www.kaggleusercontent.com` remains blocked; DL-CNN results are the local CPU rerun under the locked configuration. |

## RIVA pathology recovery programme · 29 December 2026 UTC

| Claim | Status | Evidence |
|---|---|---|
| Original RIVA's pathology deficit reproduces from saved artifacts | Verified | First in 1/10 acquisition settings (mean rank 9.10/12) and 0/10 DL-MLP settings (mean rank 9.30/12); 0 certified and 26,926 fallback steps across 10 settings. [Diagnostics](evidence/riva_recovery_diagnostics.json) |
| Plug-in MAP robust expected error reduction is biased toward non-positive values | Analytic and observed in replay | Convexity of post-refit risk implies non-positive plug-in gain; 64.8%-98.2% of replayed candidate actions are <= 0, and the largest exact values (0.0007-0.0064) are below realized fresh-cheap Brier improvements (0.0102-0.0247). [Recovery report](RIVA_RECOVERY.md) |
| Stale-Hessian top-k screening selects zero-information actions | Measured | On PCam / DINOv2 seed 0 step 0, the stale-Hessian approximation scores exact best fresh item 905 as -0.001088, and the top-4 screen selects observed references; the saved first action is item 380, channel 1. [Recovery report](RIVA_RECOVERY.md) |
| RIVA-L (Laplace branch refit, sign-safe selection, zero-information skip) improves over Original RIVA | Verified | +0.0206 worst-balanced-accuracy AULC (95% CI [+0.0114, +0.0290], p = 2.06e-05, 60/80 seeds, 7/8 settings) and -0.0121 robust Brier (p = 3.15e-04); DL-MLP +0.0196 (p = 6.19e-04, 57/80). [Recovery report](RIVA_RECOVERY.md) |
| The sign-safe cost rule alone explains the improvement | Unsupported | `riva_safe` changes AULC by +0.0008 (95% CI [-0.0055, +0.0073], p = 0.814, 43/80 wins). [Recovery report](RIVA_RECOVERY.md) |
| RIVA-L achieves predictive superiority over the strongest baselines | Unsupported | Trails Entropy by 0.0240 worst-balanced-accuracy AULC (p = 2.22e-05, 22/80 wins), BADGE by 0.0196 (p = 9.50e-04), and is at or above the best non-RIVA baseline in 0/8 settings; mean rank improves from 11.25/15 to 7.25/15. [Acquisition table](../paper/tables/riva_acquisition_aulc.csv) |
| An empirical-Bernstein certificate makes look-ahead certification practical | Unsupported | `riva_lap_eb` certifies 0 steps (28,126 fallback steps across 8 settings) and produces identical AULC to `riva_lap` on every cell. [Recovery report](RIVA_RECOVERY.md) |
| Original RIVA remains unchanged | Verified | Extensions are isolated as `riva_safe`, `riva_lap`, `riva_lap_eb`; original result files were not overwritten. [Recovery report](RIVA_RECOVERY.md) |

## Complementary partner screening · 9 December 2026 UTC

| Claim | Status | Evidence |
|---|---|---|
| Affordable zero-target partner retrieval optimizes the grouped residual in the fixed rank-one model | Analytic and verified on the tested domain | Exact score and inner-product ordering. [Derivation](MATHEMATICAL_DISTINCTIONS.md) |
| A grouped Cauchy lower bound can prune general partners while preserving the optimum | Analytic under stated assumptions and verified on the grid | The batched method reached 9.28 ms versus 22.33 ms dense at width 48 and 100,000 candidates. [Benchmark](../paper/tables/cps_search.csv) |
| Joint pair acquisition consistently improves prediction | Unsupported | At 130 units, simpler policies attained better mean Brier on each dataset. [Replay findings](CPS_DEVELOPMENT_RESULTS.md) |
| The MIDOG 2025 panel is independent of expert one's annotation | Unsupported | The released panel often incorporates that annotation and uses expert three selectively. [Publisher](https://zenodo.org/records/15188326) |
| Both completed development checkpoints have authenticated persistent copies | Verified | Versions 1 and 2 were downloaded by pinned versions and checked by manifest digests. [Recovery](ARTIFACT_RECOVERY.md) |

## Complementarity review · 9 December 2026 UTC

| Claim | Status | Evidence |
|---|---|---|
| Fixed one-group predictive covariance trace with nuisance adjustment is a different design objective from goal-oriented A-optimality | Equivalent under the stated linearized assumptions | The projection identity directly gives the goal covariance trace. [Mathematical distinctions](MATHEMATICAL_DISTINCTIONS.md) |
| A zero-direct-value rank-one action can amplify the contribution of a training query | Verified conditionally | The two-by-two Woodbury identity determines magnitude and sign. A group-level gain can leave worst-domain uncertainty unchanged. [Derivation and checks](MATHEMATICAL_DISTINCTIONS.md) |
| CrowdGleason supports independent expert calibration in its public development split | Unsupported | The inspected train and validation CSVs contain trainee votes and aggregations, without a trusted expert reference field. [Registry](DATASET_REGISTRY.md) |
| The approved replay has a verified persistent copy | Verified | Pinned private version 1 restored 117 files matching the original manifest, and the 25 role checks passed on those files. [Recovery](ARTIFACT_RECOVERY.md) |

## 9 December 2026 UTC · reproduction

| Claim | Status | Evidence |
|---|---|---|
| Scoring expenditure reverses the small robust-EER advantage on the recorded low-budget OfficeHome comparisons | Reproduced | At matched total cost, robust EER was 1.45 points behind random and 1.33 points behind entropy. [Aggregate evidence](evidence/development_reproduction_2026_12_09.json) |
| Cross-fitting reuses purchased initial labels to improve on paid robust EER in the CAMELYON17 design | Reproduced within the recorded development cohort | Cross-fitted robust EER beat paid robust EER in four paired seeds, and shortlist entropy in one. [Aggregate evidence](evidence/development_reproduction_2026_12_09.json) |
| The local workbench spends its bounded budget and recomputes development risk on restored inputs | Verified | Chromium and API tests exercised the reproduced OfficeHome head and exported their session reports. [Verification](REPRODUCIBILITY_REPORT.md) |

## 9 December 2026 UTC

| Claim | Status | Evidence |
|---|---|---|
| A pure nuisance measurement can yield greater predictive variance reduction after a coupled training measurement | Analytic under fixed additive information | Schur complement update and exact two-action variances. [Novelty matrix](NOVELTY_MATRIX.md) |
| Single noisy votes can identify a classifier intercept and an unconstrained binary annotation channel | Refuted by example | Two distinct parameter triples induce the same observable vote law. [Novelty matrix](NOVELTY_MATRIX.md) |
| RIVA-JOINT or RIVA-ACE provides a distinct method or outperforms the closest policies | Open | Existing experimental results predate the proposed extensions. [Decision log](DECISION_LOG.md) |

The 5 December reviews below refer to the artifacts available on that date. [Current artifact availability](EXPERIMENT_LEDGER.csv)

## 5 December 2026 UTC

| Claim | Status | Evidence |
|---|---|---|
| Charging 24 scoring labels reverses the small low-budget OfficeHome robust-EER advantage at equal training count | Reproduced on 20 fold–seed pairs in development | At 70 training labels robust EER was +0.38 points against random and +0.17 against entropy. At 94 total units the differences were −1.45 and −1.33 points. `runs/recovery_officehome/low_summary.json` and [analysis](EXPERIMENTAL_FINDINGS.md). |
| Reusing purchased labels improves on paid robust EER in CAMELYON17 development | Observed, with entropy ahead at equal total cost | At 68 total units, mean worst-hospital patient-macro Brier was 0.27131 for paid robust EER, 0.17775 for cross-fitted robust EER, and 0.11279 for entropy. `runs/camelyon17_development/comparison.json` and [analysis](EXPERIMENTAL_FINDINGS.md). |
| Matrix-free and dense Newton agree numerically while runtime changes with feature width | Measured for one four-candidate OfficeHome benchmark | At width 96, matrix-free used 6.02 s and 349 MiB versus 26.24 s and 942 MiB for dense. Matrix-free was slower at width 32. `runs/officehome_newton/comparison.json`. |
| A calibration acquisition can become beneficial after an observation couples predictive and nuisance parameters | Exact in the stated linear-Gaussian information model | `artifacts/local_information/complementarity.json` and [derivation](EXPERIMENTAL_FINDINGS.md). Acquisition priority and empirical annotation benefit remain open. |
| NuCLS evaluation anchors show sufficient independent variation for site-specific rater calibration | Unsupported | The recovered data have only five patients across five sites with one per site. `artifacts/nucls_anchor_inventory.json`. |
| Budgeted clean replay works in the local RIVA AI workbench | Verified in Chromium and at the API | [End-to-end checks](../frontend/tests/workbench.spec.ts) and [setup](../README.md). |
| Confirmatory predictive superiority, unseen-hospital robustness or practical audit certification | Unestablished | [Blockers](BLOCKERS.md) and [draft protocol](PREREGISTRATION_DRAFT.md). |

## 30 November historical snapshot

| Claim | Status | Evidence |
|---|---|---|
| Outcome ordering can reverse rankings | Analytic | NOVELTY_MATRIX.md |
| Point rule falls within generalized EER | Analytic | NOVELTY_MATRIX.md |
| Conditional simultaneous audit bound | Analytic under protocol assumptions | RESEARCH_PROTOCOL.md §6 and NOVELTY_MATRIX.md |
| Improved budget efficiency, real annotation savings or external robustness | Unevaluated | No runs |
| Historical DAPA results | Unverified | RESEARCH_PROTOCOL.md §2 |

| Claim | Status | Evidence |
|---|---|---|
| Paired empirical Bernstein branchwise lower bound | Proven under explicit sampling assumptions | PROOFS.md and audit tests |
| Joint switch-sensitive bound combining paired differences and baseline gaps | Proven on simultaneous rectangular and paired events | PROOFS.md and audit tests |
| Paired audit can improve sensitivity with strongly correlated cluster losses and fail under domain switching | Historical synthetic report, artifact unavailable in this session | Expected at artifacts/paired_audit/seed42_joint.json |
| Real acquisition performance or practical audit power | Unevaluated | BLOCKERS.md |

## RIVA Phase 2 · posterior-balanced risk acquisition · 29 December 2026 UTC

| Claim | Status | Evidence |
|---|---|---|
| RIVA-L's pathology deficit tracks repeated/reference spending and weak positive discovery | Measured | Repeat cost share 0.460 (Entropy 0.052, BADGE 0.000), unique-item rate 0.529 (0.948-1.000), selected positive rate 0.352 (0.450-0.471); AULC correlates with unique rate (Spearman +0.30) and selected positive rate (+0.40), n = 1,167. [Counterfactual evidence](evidence/riva_counterfactual.json) |
| RIVA-CBPI (class-balanced risk + Laplace-posterior-integrated risk on the RIVA-L base) improves over Original RIVA and RIVA-L | Verified | +0.0366 worst-balanced-accuracy AULC over Original RIVA (95% CI [+0.0239, +0.0493], p = 1.73e-07, 62/80) and +0.0160 over RIVA-L (CI [+0.0074, +0.0246], p = 3.76e-04, 56/80) across 8 settings x 10 seeds. [Phase 2 report](RIVA_PHASE2.md) · [Table](../paper/tables/riva_cbpi_contrasts.csv) |
| RIVA-CBPI achieves predictive superiority over the strongest baselines | Unsupported | Tied with Entropy/Active lab (-0.0079, p = 0.112, 34/80 wins) and BADGE (-0.0035, p = 0.536, 44/80); first in 3/8 settings and at or above the best non-RIVA baseline in 3/8; mean rank 5.5/16. [Phase 2 report](RIVA_PHASE2.md) |
| Original RIVA and RIVA-L remain unchanged | Verified | New variants are separate method ids; original and RIVA-L result files were not overwritten. [Phase 2 report](RIVA_PHASE2.md) |

## RIVA Phase 3 · balanced-risk Bayes acquisition (RIVA-BR) · 29 December 2026 UTC

| Claim | Status | Evidence |
|---|---|---|
| RIVA-BR (`riva_br_cheap`) improves over Original RIVA and RIVA-L | Verified | +0.0439 worst-balanced-accuracy AULC over Original RIVA (95% CI [+0.0300, +0.0578], p = 1.69e-08, 60/80 wins) and +0.0234 over RIVA-L (CI [+0.0120, +0.0347], p = 9.97e-05, 54/80 wins); tied with RIVA-CBPI (+0.0073, p = 0.112, 41/80 wins) across 8 pathology settings x 10 seeds. [Phase 3 evidence](evidence/riva_phase3.json) · [Contrasts](../paper/tables/riva_br_contrasts.csv) |
| RIVA-BR (`riva_br_cheap`) achieves predictive superiority over the strongest baselines | Unsupported | Mean AULC 0.6691, mean rank 10.375/27, at or above the best non-RIVA baseline in 2/8 settings; pooled contrast vs Entropy/Active lab -0.0006 (95% CI [-0.0101, +0.0089], p = 0.90, 36/80 wins) and vs BADGE +0.0038 (CI [-0.0064, +0.0140], p = 0.46, 43/80 wins). [Phase 3 evidence](evidence/riva_phase3.json) · [AULC table](../paper/tables/riva_br_aulc.csv) |
| Original RIVA and every earlier method remain unchanged | Verified | Phase 3 adds only new `riva_br*` method ids; earlier result JSONs and code paths are untouched. [Phase 3 report](RIVA_PHASE3.md) |
| RIVA-BR removes repeat/reference budget waste | Measured | `riva_br_cheap` mean final unique-item rate 0.9215 and reference cost share 0.0, vs Original RIVA 0.3312 and 0.3063; mean wall time 62.0 s vs 120.2 s. [Action diagnostics](../paper/tables/riva_br_action_diagnostics.csv) |
| RIVA-BR DL-MLP confirmatory evaluation | Completed, no superiority | 320/320 DL-MLP cells across 4 variants x 8 settings x 10 seeds; `riva_br_cheap` mean outer worst balanced-accuracy AULC 0.6728, mean rank 5.25/23, at or above the best baseline in 2/8 settings; vs Entropy/Active lab +0.0084 (95% CI [-0.0005, +0.0172], p = 0.063, 45/80 wins), vs BADGE +0.0160 (p = 0.00047, 51/80 wins), vs Original RIVA +0.0553 (p = 1.66e-13, 68/80 wins), vs RIVA-CBPI +0.0084 (p = 0.0468, 46/80 wins). [DL-MLP table](../paper/tables/riva_dl_mlp_aulc.csv) |
| RIVA-BR DL-CNN confirmatory evaluation | Not completed | 0 DL-CNN cells for Phase 3 variants; remains open. |
