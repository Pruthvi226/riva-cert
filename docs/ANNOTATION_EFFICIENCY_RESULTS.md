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
