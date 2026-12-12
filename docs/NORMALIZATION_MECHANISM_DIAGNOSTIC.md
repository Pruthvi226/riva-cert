# Matched normalization experiment

The prior 16 openings used the same menus, verified by SHA-256, and reproduced every realized and response-weighted full-refit improvement to absolute tolerance \(10^{-12}\). The additional 16 openings used four frozen seeds across four cohorts, the same opening, budget and candidate rules, and the same development outcome cohorts. These are new opening states. Shared patients and specimens limit independent scientific inference. The score used only the previously available evidence and labels charged for the common operating threshold. [Design](../configs/fixed_reference_decision.json) · [Runner](../scripts/benchmark_fixed_reference.py)

| Mean realized top-action regret | Variable mean | Fixed mean | Variable worst | Fixed worst |
|---|---:|---:|---:|---:|
| New CAMELYON17 | .00000 | .00000 | .00000 | .00000 |
| New MIDOG | .01780 | .01780 | .02003 | .02107 |
| New CIFAR-10N | .00292 | .00302 | .00292 | .00302 |
| New OfficeHome | .00000 | .00000 | .00000 | .00000 |
| Reused CAMELYON17 | .04981 | .00000 | .00387 | .00387 |
| Reused MIDOG | .01940 | .01820 | .00707 | .01762 |

All entries use common 1,024-draw scores and matched candidate menus. New CAMELYON17 and OfficeHome had no variation in realized BA gains within any opening, so their rank correlations were undefined. Fixed mean and variable mean selected equally effective votes on the new MIDOG menus. Fixed worst was worse than variable worst on both MIDOG sets. The old normalization counterexample is valid, but this experiment did not find a corresponding predictive benefit from removing it.

At 1,024 draws, 235 of 512 candidate probes left every target decision unchanged in both positive-mass branches. None of these had a nonzero variable-mean or fixed-mean score above \(10^{-12}\). The variable-worst score was also effectively zero on those probes. Fixed worst penalized all 235, and fixed maximum-of-expected assigned all 235 a zero score within tolerance. The table reports what occurred in these states. The discrepancy in the synthetic counterexample requires posterior movement in class masses and errors even when the decisions remain unchanged. [Paired metrics](evidence/fixed_reference/paired_results.csv) · [Decision and draw ledger](evidence/fixed_reference/sample_stability.csv)
