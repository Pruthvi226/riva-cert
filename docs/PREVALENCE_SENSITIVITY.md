# Sensitivity to predicted prevalence

The primary estimator averages current model probabilities within scoring domains using the existing equal-specimen weighting. The fixed-opening estimator reuses opening probabilities throughout replay. The pooled estimator gives all domains the current equal-domain average. Half-odds and double-odds perturb each current domain estimate while preserving the open probability interval. The same purchased evidence, menus and thresholds apply to each comparison at the opening. Later differences reflect actual adaptive purchases. All estimates use permissible scoring features and model predictions. Oracle prevalence was unnecessary and was excluded from these replays.

| Cohort | Current domain | Fixed opening | Pooled | Half odds | Double odds |
|---|---:|---:|---:|---:|---:|
| CAMELYON17 | .53789 | .54224 | .54820 | .53757 | .54981 |
| MIDOG 2025 | .44678 | .44795 | .45312 | .45542 | .44206 |
| CIFAR-10N | .96875 | .96757 | .96875 | .96834 | .96808 |
| OfficeHome | .54793 | .54793 | .54793 | .54773 | .54120 |

The entries are the same normalized worst-domain BA curve area as the main analysis. In MIDOG, the pooled variant matched the primary selected item on 2 of 64 menus and half odds matched on 40. The area across MIDOG settings spanned .44206 to .45542. These contrasts show sensitivity to the estimate without identifying the true development prevalence from the planner. Estimates were perturbed before scoring and were never chosen from outcome results. Changes in the target weights can change both the within-domain ranking and the domain that drives minimax. No variant replaces the prespecified primary arm. [Per-round estimates and action agreement](evidence/balanced_factorial/prevalence.csv) · [Budget metrics for every sensitivity arm](evidence/balanced_factorial/budget_results.csv)
