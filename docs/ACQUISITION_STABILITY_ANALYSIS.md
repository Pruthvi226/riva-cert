# Stability and classification margins

The deterministic update removes the posterior draw count from the acquisition path. Identical menus, fits and cutoffs reproduce its scores up to floating-point effects. Full conditional refits still matter as a reference. In iteration 1 Newton matched the exact fixed-reference worst-domain top action in two of four new MIDOG openings and all four new CIFAR-10N openings. There can be near ties in exact predictive ranking even when the approximation error is small. [Refit results](REFIT_APPROXIMATION_BENCHMARK.md)

Iteration 2 replaced the hard indicator by \(\Phi((z-\operatorname{logit}t)/s)\), where \(s^2=x^\top H^{-1}x\) comes from the same opening Hessian and \(t\) is the common paid cutoff. This is Gaussian smoothing of the thresholded decision with a frozen plug-in clean-label probability. It is a local surrogate, with no approximation claim for a fully integrated joint label and decision posterior. Variance is derived from the fitted geometry and has no outcome-tuned bandwidth. [Gaussian posterior acquisition precedent](https://proceedings.mlr.press/v267/takeno25a.html) · [Frozen margin protocol](../configs/refit_margin_diagnostic.json)

| New iteration 2 MIDOG | Expected-refit Spearman | Realized regret |
|---|---:|---:|
| Newton hard worst | .030 | .06186 |
| Newton smoothed worst | .277 | .05855 |
| Exact-refit smoothed worst | .245 | .05855 |
| Weighted EPIG | .182 | .01880 |
| BAIT adaptation | .354 | .01213 |
| EPIG adaptation | See paired ledger | .01045 |

The smoothed Newton and exact-refit score selected votes with the same aggregate realized regret. The better full ranking against expected refits did not translate into strong top-action choices. The separate class-weighted log-loss control reached .05593 realized regret in MIDOG. No smoothing parameter, score mixture, or alternate endpoint was selected in response to those results. [Complete paired outcomes](evidence/refit_approximation/paired_actions.csv)
