# Matched-cost annotation allocation

The factorial ran 144 development trajectories across CAMELYON17 and MIDOG 2025. Each cohort used four fixed seeds, a shared paid opening of 64 first votes plus four calibration tuples, and budgets of 18 and 36 additional units. Information acquisition maximized the existing worst-domain local trace improvement. Risk acquisition used the existing one-step maximum-domain Brier objective with hypothetical refits. The factorial menu contained fresh votes only. Every seed and paid cost selected the same four candidates from a precommitted disjoint menu schedule. Simulated responses and archived expert votes were fixed across methods.

An additional calibration purchase cost four units for two trusted pool labels on already voted items. It could change both the fitted channel and the fitted predictor. An acquisition-scoring purchase cost six units for CAMELYON17 or 14 for MIDOG, for one labeled scoring row per domain. Scoring labels could enter the risk criterion while staying out of the training likelihood. Blinded arms bought the same references, used the same menus at the same cumulative costs, and withheld the purchased responses from the relevant rule. Training-only arms spent all additional units on training votes. Information acquisition was an audit-invariant control for scoring purchases.

| Difference at 36 units in worst-domain Brier | CAMELYON17, simulated votes | MIDOG, recorded votes |
| --- | ---: | ---: |
| Calibration cost and foregone votes, information rule (blinded purchase minus training only) | +0.027190 | −0.001172 |
| Scoring cost and foregone votes, risk rule (blinded purchase minus training only) | −0.008132 | −0.000166 |
| Using calibration at the same spend, information rule | +0.001025 | −0.001845 |
| Using calibration at the same spend, risk rule | +0.014710 | −0.002226 |
| Using scoring references at the same spend, risk rule | −0.030122 | +0.000859 |
| Switching to risk selection with training-only expenditure | +0.086356 | −0.000831 |
| Calibration-by-scoring interaction under the joint matched purchase | +0.001574 | +0.000018 |
| Risk with scoring references minus training-only information | +0.048103 | −0.000139 |

Negative differences favor the first named arm. The total last-row effect equals the sum of the scoring-cost effect, the scoring-use effect and the change of training rule on each cohort. The matched-spend scoring intervention changed 104 of 120 shared CAMELYON17 choices and 75 of 88 MIDOG choices. It affects predictions through the selected items. The CAMELYON17 scoring information helped the risk rule while its absolute endpoint remained worse than training-only information. The recorded-vote MIDOG estimate for using scoring information had the opposite sign and the total effect was below 0.005. Paying for calibration mixes direct likelihood changes with downstream candidate changes. These experiments do not isolate a separate causal contribution of calibrating the channel from the effect of entering those same labels as trusted training targets.

The earlier 0.00582 CAMELYON17 advantage concerned a two-step policy with a mixed annotation menu. This controlled result isolates the mechanism for the declared one-step fresh-vote lane. It cannot attribute the entire earlier mixed-menu difference to one factor. There is no support for generalized predictive superiority or for a new acquisition algorithm.

[Recorded endpoints](evidence/final_consolidation/endpoints.csv) · [Paired effects and ledgers](evidence/final_consolidation/report.json) · [Learning curves](evidence/final_consolidation/learning_curves.png) · [Factorial effects](evidence/final_consolidation/allocation_effects.png)

Reproduce from the repository root with the authorized restored development files. ActiveLab uses Cleanlab 2.7.1. Plotting uses Matplotlib.

```powershell
python scripts/run_final_consolidation.py camelyon17 runs/final_consolidation/camelyon17.json
python scripts/run_final_consolidation.py midog25 runs/final_consolidation/midog25.json
python scripts/summarize_final_consolidation.py
```
