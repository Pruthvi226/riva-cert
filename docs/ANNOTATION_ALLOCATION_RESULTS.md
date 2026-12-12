# Annotation allocation results

At 36 added units with 64 opening votes, the budgets below sum across first votes, repeats and references. Initial noisy-channel calibration adds four paid repeat-and-reference pairs. Marginal prices are simulated resource units.

| Cohort and policy | First | Repeat | Reference | Worst Brier |
|---|---:|---:|---:|---:|
| CAMELYON17 adaptive information | 7.50 | 3.50 | 25.00 | 0.34710 |
| CAMELYON17 one-step Brier | 1.50 | 34.50 | 0.00 | 0.47618 |
| CAMELYON17 two-step Brier | 1.75 | 34.25 | 0.00 | 0.47385 |
| CIFAR-10N adaptive information | 32.00 | 1.50 | 2.50 | 0.10815 |
| CIFAR-10N two-step Brier | 0.00 | 31.00 | 5.00 | 0.12779 |
| MIDOG adaptive information | 25.50 | 2.50 | 8.00 | 0.21117 |
| MIDOG two-step Brier | 0.25 | 35.75 | 0.00 | 0.21599 |

The paid two-step policy was better in mean than RIVA with identical scoring spend at 36 units on simulated CAMELYON17 (0.34128 versus 0.45845, six scoring units) and MIDOG (0.20763 versus 0.21975, 14 scoring units). Its mean improvements over adaptive information with no scoring spend were 0.00582 and 0.00354 respectively. The CAMELYON17 comparison remains simulator-specific with two outcome patients per hospital and the paid arm is exploratory. The comparison with matching scoring expenditure changes both the proxy and the acquisition rule. It cannot isolate the incremental value of buying another label.

At repeat price two and reference price three, adaptive information had lower mean Brier than one-step Brier on CAMELYON17 (0.31457 versus 0.47186) and MIDOG (0.20610 versus 0.21611). Fixed reference and repeat-priority results are in the artifact. No active arm searched over whether to buy scoring labels after observing the current trajectory. [Allocation and time plot](evidence/final_release/release_allocation.png) · [Complete aggregate metrics](evidence/final_release/final_development_metrics.csv)
