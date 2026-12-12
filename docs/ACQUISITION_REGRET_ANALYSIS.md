# Finite-pool acquisition regret

The reference-purchase review separates a fixed-inventory regret bound from the value of choosing an annotation after a scoring label. The first compares covered utility intervals for the selected and competing actions. The second must debit the lost training opportunity and compare feasible continuations at the same total budget. Both are applications of established statistical and decision-theoretic arguments. [Binary reference calculation](ADAPTIVE_REFERENCE_ACQUISITION.md) · [Paired utility and response-law error](UTILITY_ESTIMATION_THEOREM.md)

For each initial fitted state and shortlist, define `Δ(a)` as the reduction in worst-domain Brier after buying and fitting the actual response. The diagnostic oracle's best action is `argmax_a Δ(a)` over that fixed shortlist. A policy score selects one of the same actions independently of outcome labels. Its regret is the difference in these two gains. It is a paired finite-pool opportunity cost with hindsight, including states where every feasible refit is harmful. It estimates neither an unrestricted global optimum nor a policy's attainable adaptive gain.

| Cohort | Local information | Full-refit information | BAIT adaptation | Matched DAPA | Priced residual score |
|---|---:|---:|---:|---:|---:|
| OfficeHome | 0.000043 | 0.000036 | 0.000026 | 0.000046 | 0.000124 |
| CAMELYON17-WILDS, fitted channel | 0.010704 | 0.017002 | 0.018262 | 0.026321 | 0.021348 |
| CAMELYON17-WILDS, known response simulator | 0.011705 | 0.020678 | 0.016643 | 0.032302 | 0.024310 |
| CIFAR-10N | 0.002903 | 0.002125 | 0.002754 | 0.003497 | 0.005287 |
| MIDOG 2025 | 0.004264 | 0.003344 | 0.004150 | 0.003053 | 0.003356 |

Entries are the mean over fixed-state regrets. The full-refit score reduced observed MIDOG regret by roughly 0.00092 while the matched DAPA heuristic did better on that table. The same full-refit score worsened mean CAMELYON17 regret. Recomputing the trace in MIDOG also changed median rank correlation with **simulated expected gain** from +0.293 to −0.528. That reversal is important: an apparent improvement against realized responses need not transfer to expected or adaptive performance. Prices for labels used to compute the residual score are recorded in the diagnostic. The table evaluates action choice conditional on the supplied score sample. The adaptive study charges that cost against the budget. [Diagnostic evidence](evidence/information_risk_diagnostic.json) · [Adaptive evidence](FINAL_PREDICTIVE_EXPERIMENTS.md)
