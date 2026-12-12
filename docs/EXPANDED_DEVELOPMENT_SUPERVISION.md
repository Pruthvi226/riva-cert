# Predictive results with more paid development labels

The release replay compared 64 with 256 opening first votes on each of four existing development datasets. It completed 256 trajectories and 4,096 paid adaptive updates, with four predetermined seeds and eight policies. For each opening, the larger arm buys 192 additional distinct random first votes before fitting. Both sizes keep the original calibration tuples and share the same paid scoring-reference sample and 16 menus of width 32. This uses more training observations from the existing inventories while retaining the established outcome partitions, frozen representations, model architecture and acquisition rules. Within a cohort and opening size, every method pays the same total annotation cost and starts from the same fitted model. The outer evaluation was not accessed. [Frozen design](../configs/expanded_development_supervision.json)

| Cohort | Available development pool rows | Grouped outcome units | Opening paid units at 64 / 256 votes | RIVA area at 64 | RIVA area at 256 | Strongest 256-vote control and area | RIVA minus control |
|---|---:|---:|---:|---:|---:|---|---:|
| CAMELYON17 | 1,792 | 6 patients | 88 / 280 | .65007 | .64226 | BADGE and ActiveLab, .66061 | −.01835 |
| MIDOG25 | 7,161 | 121 specimens | 180 / 372 | .40834 | .48008 | BEMPS, .48642 | −.00634 |
| CIFAR-10N | 4,800 | 2,000 images | 92 / 284 | .97138 | .97800 | Entropy, .97803 | −.00003 |
| OfficeHome | 9,046 | 979 images | 88 / 280 | .50000 | .50000 | All tied, .50000 | .00000 |

Area is normalized worst-domain balanced accuracy across the fixed 0, 4, 8, 12 and 16 additional-vote stops. Larger values are better. Each opening cost includes the calibration and scoring charges, and the endpoint adds sixteen units. In the smaller CAMELYON17 arm, RIVA led BAIT by .01825 descriptively, using simulated votes and only two outcome patients per hospital. That difference did not persist at the larger opening, and no reliable clustered interval can be estimated for that cohort.

| Cohort | RIVA endpoint worst BA at 64 / 256 | Worst Brier at 64 / 256 | Minority recall at 64 / 256 | Macro-F1 at 64 / 256 |
|---|---:|---:|---:|---:|
| CAMELYON17 | .65414 / .64461 | .30247 / .26950 | .63803 / .62560 | .65816 / .66034 |
| MIDOG25 | .44017 / .47919 | .20727 / .21014 | .46108 / .21785 | .38547 / .40205 |
| CIFAR-10N | .97719 / .97925 | .04747 / .02612 | .97857 / .97760 | .97566 / .97852 |
| OfficeHome | .50000 / .50000 | .01932 / .01544 | .00000 / .00000 | .49741 / .49741 |

MIDOG gained .07174 in RIVA learning-curve area as supervision increased. The drop in endpoint minority recall and the lower area than BEMPS matter for interpretation. CIFAR-10N reached the predeclared joint BA/recall target at opening cost for every RIVA trajectory. CAMELYON17 reached the target in three of four openings at each opening size. MIDOG and OfficeHome never reached that target under RIVA. The measured costs provide no RIVA annotation savings over the strongest controls. The data-volume effect combines paid training evidence and threshold recalibration under the same scoring reference sample.

The adjusted conditional 95% interval for expanded RIVA minus entropy in CIFAR-10N is [−.00200, +.00212]. The paired bootstrap uses the same 4,000 within-domain cluster resamples for all policies and seed histories, with Bonferroni adjustment over the 56 planned cohort-by-size-by-comparator contrasts. CAMELYON17 lacks sufficient clusters. Class support dropped out in too many resamples for the intervals on MIDOG and OfficeHome, so those cohorts report observed paired differences only. The seed histories share outcome units. No independent patient performance inference follows. The four runs used 468.52 process CPU seconds in aggregate, including their evaluation and checkpoint overhead. [Learning curves](evidence/expanded_supervision/learning_curves.pdf) · [All budget rows](evidence/expanded_supervision/curves.csv) · [Paired results and support counts](evidence/expanded_supervision/paired_area.csv) · [Run hashes and metrics](evidence/expanded_supervision/report.json)

Replay labels, features and unit-level sufficient statistics stay local. Aggregate tables are public. Reproduce by running 'python scripts/benchmark_expanded_supervision.py DATASET' for each cohort after restoring the authorized development caches, followed by 'python scripts/summarize_expanded_supervision.py'. The selection code receives the paid opening and scoring features without outcome labels. The outcome loader supplies labels only to the benchmark evaluator.
