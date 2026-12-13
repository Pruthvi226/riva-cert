# Predictive superiority verdict

Neither prospective diagnostic met its continuation rule. The research stopped at the configured 48-state limit. The study used 124.13 CPU seconds of its 600-second ceiling. It stopped because the fixed-state allocation was exhausted and the evidence did not justify moving to adaptive experiments on the same evaluation units.

| New opening cohort | Newton hard worst regret | Best matched control, iteration 1 | Newton smoothed worst regret | Best matched control, iteration 2 |
|---|---:|---:|---:|---:|
| CAMELYON17 | .01546 | Fixed-reference RIVA, .00952 | .04168 | Weighted EPIG, .01180 |
| MIDOG 2025 | .00019 | EPIG, .00000 | .05855 | EPIG, .01045 |
| CIFAR-10N | .00678 | MEZL, .00026 | .00785 | Fixed-reference RIVA, .00083 |
| OfficeHome | .00000 | All tied at .00000 | .00000 | All tied at .00000 |

These are opening-level observed realized regret results. The strongest controls were allowed to vary by cohort, and the gate compared each primary variant with all measured controls on the same openings. The tests use the required .05 paired Spearman and .005 regret gains and require at least two qualifying cohorts including MIDOG. Neither successor qualified in any cohort.

The existing confirmatory target remains an absolute .01 improvement in normalized worst-domain balanced-accuracy learning-curve area. No adaptive curves were produced for these successors, and no superiority or annotation-efficiency decision can be made at that endpoint. The negative results support a study of the limitations of using model refit predictions to choose annotations. [Gate record](evidence/refit_approximation/verdict.json) · [Previous matched-budget learning curves](evidence/balanced_factorial/learning_curves.pdf)

## Final complete-pair diagnostic

The initial headroom audit found 6 of 48 singleton menus with both material expected gain and a material expected lead over the strongest archived comparator. The new study enumerated 1,320 pairs on 11 development openings. All four cohorts missed the frozen realized regret threshold. MIDOG Newton choices had −.00384 mean interaction, −.00564 expected gain relative to the two best singleton scores, and −.00029 realized BA relative to the strongest published batch adaptation. CAMELYON17 hit the cohort CPU stop before its third opening. No cohort passed the continuation criteria. Adaptive pair curves, paired independent uncertainty and annotation-efficiency estimates for the candidate therefore remain unavailable.

The earlier observed [learning curves](evidence/balanced_factorial/learning_curves.pdf) and [cost-level CSV](evidence/balanced_factorial/curves.csv) remain the relevant adaptive development evidence. The new fixed-state evidence answers the annotation headroom and approximation questions. The normalized worst-domain balanced-accuracy area, absolute .01 superiority target, outcome roles and independent authorization requirement remain the confirmatory protocol. [Opening-level paired differences](evidence/pair_complementarity/paired_results.csv) · [Gate record](evidence/pair_complementarity/report.json) · [Publication verdict](FINAL_PUBLICATION_VERDICT.md)

## Closure data-volume verification

The final replay added 192 first votes to each larger opening while holding common menus and outcome roles fixed. RIVA's expanded-opening area was .64226 on simulated CAMELYON17, .48008 on recorded MIDOG, .97800 on CIFAR-10N and .50000 on OfficeHome. Across the four cohorts the strongest matched controls achieved .66061, .48642, .97803 and .50000 respectively. The stable primary target is a .01 absolute area advantage. The expanded arms did not establish superiority or annotation savings. [Budget curves and paired statistics](EXPANDED_DEVELOPMENT_SUPERVISION.md)

## Original RIVA scaling verdict

The 470 matched development trajectories preserve the original minimax posterior trace and extend the paid horizon to 64 first votes. Expanded CAMELYON17 is the strongest positive signal. RIVA leads BAIT by .01608 on five fixed-menu seeds and leads batch EPIG by .00118. The two-seed full-pool signal is .04148 over BAIT and .01154 over BADGE. The full-pool arm excludes the more expensive batch EPIG and the cohorts reuse six outcome patients with simulated annotation responses. Expanded CIFAR-10N provides the strongest groups-based comparison. Its adjusted intervals exclude an advantage of .01 over BAIT or BEMPS in the fixed-menu lane. MIDOG remains near chance, and RIVA trails the strongest control on OfficeHome. The development cycle does not establish meaningful predictive superiority or annotation savings. Independent confirmation remains locked. [Budget curves and annotation costs](LONG_HORIZON_PREDICTIVE_RESULTS.md) · [Paired statistics](FINAL_STATISTICAL_ANALYSIS.md)

## Six-domain development verdict

The frozen DomainNet task has 4,032 development outcome groups distributed across six natural domains. With 128 additional benchmark labels, joint RIVA records .71045 and BAIT .73314 on the primary area. Their paired difference is −.02269 with adjusted conditional interval [−.03502, −.01323]. Simulated-noisy DomainNet likewise favors BAIT by .04580. In two full-pool runs with a shorter horizon, BAIT retains a small descriptive lead. The three continuity cohorts do not establish a material RIVA advantage. More scoring groups improve matrix estimation but do not imply better balanced accuracy. [Multi-domain results](MULTIDOMAIN_PREDICTIVE_RESULTS.md) · [Grouped analysis](CROSS_DATASET_STATISTICAL_ANALYSIS.md)
