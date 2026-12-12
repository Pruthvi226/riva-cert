# Matched acquisition with development-selected representations

Each cohort used two frozen openings. Every method received the same 64 opening responses, paid scoring audit, sequence of 32-observation menus and unit cost for each subsequent vote. The scoring role selected the alternative representation among configurations compatible with a shared noisy-label linear predictor. All eight methods were run with the archived 32-dimensional features and the selected alternative. The fixed alternatives were ResNet-50 PCA128 for CAMELYON17 and CIFAR-10N, and DINOv2 PCA128 for MIDOG; that last change combines a backbone and width intervention. The protocol used existing posterior scores throughout. BADGE, BAIT, EPIG and BEMPS are compatible singleton adaptations with the shared predictor. ActiveLab used Cleanlab 2.9.0 with first-vote actions only. Its consensus omitted a rare class in some CAMELYON17 rounds, and those runs remain in the results. The OfficeHome analysis was supervised only. [Method adaptations](FINAL_EXTERNAL_BASELINE_COMPARISON.md) · [Configuration ledger](evidence/predictive_headroom/active_configurations.csv)

| Selected representation, 16 additional votes | CAMELYON17 worst BA / minority recall / Brier | MIDOG worst BA / minority recall / Brier | CIFAR-10N BA / minority recall / Brier |
|---|---|---|---|
| Random | .657 / .665 / .3481 | .443 / .316 / .1859 | .953 / .942 / .0662 |
| Entropy | .800 / .894 / .2774 | .462 / .170 / .1877 | .976 / .969 / .0644 |
| BADGE | .796 / .891 / .2989 | .462 / .170 / .1877 | .974 / .978 / .0649 |
| BAIT | .758 / .894 / .2969 | .444 / .403 / .1820 | .973 / .983 / .0576 |
| EPIG | .783 / .864 / .3012 | .422 / .345 / .1840 | .956 / .958 / .0670 |
| BEMPS | .776 / .882 / .2877 | .472 / .241 / .1875 | .964 / .971 / .0643 |
| ActiveLab | .796 / .891 / .2989 | .462 / .170 / .1877 | .974 / .978 / .0649 |
| RIVA | .757 / .869 / .2878 | .476 / .454 / .1800 | .972 / .977 / .0613 |

The table averages the two trajectories for each method. Every method improved worst-domain BA on the CAMELYON17 simulator and CIFAR-10N after the representation change. The magnitudes varied. For example, CAMELYON17 entropy increased by 24.8 points and RIVA by 22.8. RIVA did not lead on worst Brier or worst BA on either cohort. In MIDOG RIVA had the lowest descriptive mean Brier and highest descriptive mean BA at equal annotations, with lower BA on the DINOv2 arm than on the legacy arm. Neither MIDOG arm reached the joint target. The evidence gives no consistent disproportionate benefit for RIVA.

## Compute and annotation targets

All methods used an Intel Core i7-13620H, one numerical-library thread, and the same shared features and initial fitting within each arm. The one-second CPU budget applies to acquisition, purchase and refitting after the common opening. It counts actual completed updates. Feature extraction, representation fitting and outcome instrumentation are outside this post-opening cap. The aggregate ledger records acquisition, refit and complete time. The joint regime allows at most eight post-opening purchases under the same CPU cap. The optional three-vote Frank–Wolfe solver was evaluated separately from these singleton trajectories. [Budget results](evidence/predictive_headroom/budget_results.csv) · [Solver pilot](FRANK_WOLFE_BACKEND.md)

| Selected representation | RIVA mean completed updates within 1 second CPU | RIVA worst Brier under cap | Comparator under cap |
|---|---:|---:|---|
| CAMELYON17 | 4 | .3470 | Entropy, 16 updates and .2774 |
| MIDOG | 0.5 | .1875 | BAIT, 16 updates and .1820 |
| CIFAR-10N | 6 | .0697 | BAIT, 16 updates and .0576 |

The frozen target required at least .55 worst-domain BA and .30 mean minority recall. The opening expenditure was 88 units in CAMELYON17, 180 in MIDOG and 92 in CIFAR-10N. Both CIFAR-10N openings met the target before more purchases. No MIDOG trajectory reached it through 16 additional units. On CAMELYON17 with the selected representation, one opening met it immediately for every method. The other reached it at seven votes for RIVA, one for entropy, and one or two for the other methods. The CPU-capped RIVA trajectory had not reached the target on that opening by its last completed update. This cohort has simulated votes and two outcome patients per hospital. These results establish no savings at matched performance.

## Paired statistical evidence

The paired ledger covers worst-domain Brier and BA, mean macro-F1 and minority recall at the same 16-vote checkpoint. It includes RIVA-minus-comparator contrasts and the difference in that contrast when changing representation. Intervals resample specimens or images jointly across paired predictions within domain. Percentile intervals use 12,000 draws with Bonferroni adjustment over 168 contrasts per dataset. In MIDOG, all 42 estimable adjusted intervals included zero. The 126 remaining intervals had insufficient valid class support under resampling. CIFAR-10N showed statistically distinguishable conditional differences in both directions for Brier, including in the representation interactions. The datasets share outcome units across the two openings, so intervals are conditional on fitted trajectories and are reported separately by opening. CAMELYON17's two patients per outcome hospital are below the interval rule's minimum of five per domain. No population or independent domain claim follows. [Paired effects and intervals](evidence/predictive_headroom/paired_effects.csv)

![Measured learning curves across all three datasets and eight methods](evidence/predictive_headroom/learning_curves.png)

[Individual learning curves and clocks](evidence/predictive_headroom/learning_curves.csv)
