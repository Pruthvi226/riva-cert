# Annotation efficiency under matched resources

Eighty development trajectories use the same four opening/role pairs per dataset, the same binary frozen-feature head and the same simulated or archived response oracle. The evaluation unit is a patient in CAMELYON17 and a specimen in MIDOG. Initial annotations and outcome partitions are shared. All methods use four fresh candidates per round except the information-width intervention, which uses a 64-item superset and an exact domain-exchange solve. Fresh menus are disjoint across rounds. No method had a repeat, calibration, or scoring-reference purchase in this particular replay. The prior final consolidation contains a separate comparison with a shared repeat option.

The comparator scores are the repository's published-method adaptations from the prior release. BADGE uses a singleton pseudo-gradient norm and BAIT uses a singleton Fisher trace. EPIG and BEMPS use predictive information and Bayesian Brier with the same Laplace approximation. EER obtains two response-conditioned refits. ActiveLab calls the official Cleanlab acquisition scorer with the new-item menu only. Cleanlab emitted warnings on some openings about an inferred consensus class being absent. All reported scores remained finite. The result does not reproduce the external methods' original neural or batching experiments. [Method mapping](FINAL_EXTERNAL_BASELINE_COMPARISON.md) · [ActiveLab](https://arxiv.org/abs/2301.11856)

## Resource comparisons

- Equal annotation budgets use every observed trajectory at 6, 12, or 18 added first votes.
- Equal computation uses the last fully completed update within 0.35 seconds of cumulative process CPU for acquisition plus refits, bounded by the 18-vote observation window.
- Joint caps use the same CPU cap and at most 12 votes.

The CPU comparisons cut the observed trajectories at measured completed updates. They estimate performance under a stopping rule. They do not assume a faster method can freely spend beyond the recorded trajectory, and no speculative extension is extrapolated. Shared opening fitting, feature extraction and outcome evaluation are outside the CPU cap, since the comparison times the post-opening active loop and outcome labels are evaluator-only. The recorded timing resolution is the host process CPU resolution.

The aggregate table includes worst-domain Brier, worst-domain balanced accuracy, mean domain macro-F1, mean domain minority recall, annotation cost, CPU and the normalized area under the worst-domain Brier curve for observed positive cost. A one-class domain makes classification metrics unavailable. The paired report evaluates the 18-vote Brier difference against every comparator and holds model fits fixed while resampling matched outcome specimens within a fold. Bonferroni intervals address the nine contrasts across both folds of a cohort. CAMELYON17 has fewer than five independent patients per outcome hospital, so its conditional intervals are suppressed. Shared specimens across seeds or folds do not create independent training or test replicates.

## Expenditure at target

Fixed development targets were worst-domain Brier at most 0.35 in CAMELYON17 and 0.20 in MIDOG, and worst-domain balanced accuracy at least 0.55 in both. The analysis reports first attainment, including zero added labels when the opening already achieved the target. Missing hits are right-censored at 18 units. Paired differences in annotation cost are recorded only where both methods reach the target on the same seed and fold. This conditioning can select easy trajectories. The full hit table is retained to expose it.

[Predictive table](evidence/competitive_release/predictive.csv) · [Target hits](evidence/competitive_release/target_hits.csv) · [Paired target costs](evidence/competitive_release/paired_target_costs.csv) · [Run records](evidence/competitive_release/run_summary.json)

## Corrected class-balanced factorial

The fixed target is at least .55 worst-domain balanced accuracy and .30 mean minority recall at the same observed checkpoint. The runner charges the matched opening and threshold audit before additional purchases. It records the first attainment, including attainment at the opening, and right-censors trajectories that stop without a hit. Total opening expenditure was 88 units for CAMELYON17, 180 for MIDOG, 92 for CIFAR-10N and 88 for OfficeHome. [All completed budgets and total costs](evidence/balanced_factorial/budget_results.csv)

Balanced RIVA and legacy RIVA both reached the target with 2 and 7 additional votes on the same two CAMELYON17 openings. EPIG used 5 and 7 votes. Entropy and CBAL each used 1 and 7. The other two Balanced RIVA openings did not reach the target in 16 votes. Under one second of post-opening CPU, Balanced RIVA made one purchase per CAMELYON17 opening and reached the target on none. CIFAR-10N met the target at all four openings. OfficeHome met it at two openings and the other two Balanced RIVA trajectories stayed below target. No MIDOG trajectory reached it. The comparison found no reliable annotation savings at matched performance. [Paired costs and censoring](evidence/balanced_factorial/paired_target_costs.csv)

Mean post-opening wall seconds for 16 votes were 11.66 versus 11.53 on CAMELYON17, .242 versus .232 on MIDOG, .196 versus .196 on CIFAR-10N and .078 versus .073 on OfficeHome for Balanced versus legacy RIVA. Across 272 trajectories the run measured 517.44 process CPU seconds and 524.46 summed wall seconds for scoring, purchase and refit over 4,352 additional votes. The budget ledger records shared representation preparation and opening wall time separately. Archive loading, earlier embedding extraction and evaluator instrumentation fall outside the resource cap. Some cohort processes overlapped in wall time, so process CPU supplies the matched cap. [Runtime figure](evidence/balanced_factorial/runtime.pdf) · [Per-step resource ledger](evidence/balanced_factorial/curves.csv)

## Direct decision diagnostic

All 256 realized candidate probes used isolated one-vote ledgers from the common paid openings. The fixed-state gate stopped the study before a repeated budget trajectory. The measured one-step results do not identify expenditure at matched predictive quality. [Posterior update diagnostic](POSTERIOR_UPDATE_DIAGNOSTIC.md)

## Refit and margin diagnostics

Each of 768 candidate probes uses an isolated one-vote ledger and shares its opening expenditure with all comparators. Conditional fits are diagnostic computations before selection and incur no simulated extra annotations. The measured one-step cost and wall clocks do not provide cumulative expenditure at matched performance. Both continuation gates failed. [Cost ledger](evidence/refit_approximation/resources.csv) · [Predictive verdict](FINAL_PREDICTIVE_SUPERIORITY.md)
