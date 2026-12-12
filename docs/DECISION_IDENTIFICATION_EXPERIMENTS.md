# Decision-identification experiments

## Controlled experiments

The seeded run evaluated 120 repetitions in each of eight settings. Risks came from two explicit ridge refits per action. Each one-stratum test used 400 first responses for the scoring interval. The design supplied the marginal probability of the future acquisition response. The repeat setting sampled the multinomial first-and-second-vote law on the same 400 items at a cost of 400 additional units, using a union bound that permits the estimated moments to be dependent. The trusted setting adds 160 labels at cost two each. Two-stratum settings use 400 first responses per stratum and pair the shared and separate channel analyses on the same draws.

| Scenario | Decisions identified out of 120 | Contrast coverage out of 120 | Mean interval width | Mean actual regret | Mean upper regret |
| --- | ---: | ---: | ---: | ---: | ---: |
| Known channel | 13 | 119 | 0.05921 | 0.00067 | 0.01034 |
| Unknown asymmetric | 0 | 120 | 0.20000 | 0.01000 | 0.10000 |
| Symmetric uncertainty | 120 | 120 | 0.12698 | 0 | 0 |
| Weak channel | 0 | 120 | 0.19800 | 0.00990 | 0.09900 |
| Repeats, conservative moment relaxation | 0 | 120 | 0.20000 | 0.01000 | 0.10000 |
| Trusted references | 39 | 120 | 0.04681 | 0 | 0.00506 |
| Shared channel | 120 | 120 | 0.07837 | 0 | 0 |
| Separate channels allowed | 0 | 120 | 0.20000 | 0.03000 | 0.10000 |

The shared and separate families use the same generating channel. Allowing separate compatible channels destroys the ordering of clean prevalences across strata. In the shared model, the risk contrast uses the difference of prevalences, whose sign is the sign of the difference of observable vote probabilities. The channel parameters still vary over a nontrivial feasible set. The repeat result applies to the conservative covariance relaxation and does not rule out gains from modeling the full repeat distribution. Simulations include one missed contrast in the known-channel setting, consistent with a finite-sample confidence procedure that has nonzero failure probability.

The mathematical suite checks the exact two-world risks, closed-form sharp feasible endpoints, the interior worst-domain regret maximum, randomized optimal weights, and all binary scoring labels and vote choices on a small unrestricted-response fixture. It runs alongside the prior repository tests.

[Controlled table](evidence/decision_identification/controlled.csv) · [Figure](evidence/decision_identification/controlled.png) · [Trial records](evidence/decision_identification/controlled_trials.json)

## Development replay

CAMELYON17 used real frozen features with simulated noisy votes. MIDOG 2025 used recorded expert responses and majority consensus as the scoring target. CIFAR-10N used recorded human votes and the released clean label from the frozen binary task. OfficeHome used a clean binary-label control. The verified loaders used development roles and the archived feature scope. All results are descriptive across four configured seed and role combinations per cohort. The two role assignments reuse cohorts and cannot serve as independent external replications.

Every arm paid for the common opening, one initial pool vote and two steps on menus of five and four fresh candidates. The additional budget was 9 units for CAMELYON17, 17 for MIDOG, 5 for CIFAR-10N and 6 for OfficeHome. The audit arms spent the remainder on one scoring reference per domain. Extra-vote controls used that remainder on training votes. The audit-blind control paid for the identical scoring purchase and kept the same opening but chose without those labels. Counterfactual scoring labels and unbought menu votes were read solely by the evaluator to check realized immediate regret. The separate outcome split measured final predictive Brier.

| Cohort | Bound with references | Same bound with extra training votes | Plug-in with extra training votes | Best other observed control |
| --- | ---: | ---: | ---: | ---: |
| CAMELYON17 | 0.471378 | 0.480161 | 0.481982 | Plug-in with matched audit spend, 0.473320 |
| MIDOG 2025 | 0.214429 | 0.214131 | 0.213757 | Expected loss, 0.213724 |
| CIFAR-10N | 0.128377 | 0.127870 | 0.127817 | Random, 0.127013 |
| OfficeHome | 0.016588 | 0.016587 | 0.016618 | BAIT-style Fisher trace, 0.016568 |

Mean final worst-domain Brier is lower when performance is better. The bound with references and the audit-blind bound led to identical choices across the matched comparisons. No bound was violated in 96 scoring menu checks across the three bound arms, and none certified a zero-regret decision. Mean upper regret for the reference arm was 0.01972 to 0.03804 across cohorts, compared with realized mean immediate regret of 0.00002 to 0.00166. The CAMELYON17 outcome advantage over extra votes was also present in the audit-blind arm. Its cause cannot be attributed to using the scoring labels. The policy did not consistently improve predictive outcomes or demonstrate a reduction in reference expenditure at matched decision quality.

The tables report runtime for the shared selection harness, which computes several scores together, plus refits. Those timings cannot isolate the runtime of individual acquisition rules. The comparison documents which published methods the replay approximates and where the first-vote menu restricts comparison.

[Development table](evidence/decision_identification/development.csv) · [Figure](evidence/decision_identification/development.png) · [Run records](evidence/decision_identification/development_runs.json) · [Source digests](evidence/decision_identification/input_digests.json) · [Baseline mapping](PUBLISHED_METHOD_COMPARISON.md)

## Reproduction

From the repository root run the frozen experiment with the restored development bundles documented in [ARTIFACT_RECOVERY.md](ARTIFACT_RECOVERY.md). Plotting uses Matplotlib and recorded-vote runs can use Cleanlab 2.7.1 with its dependencies for the ActiveLab comparison.

```powershell
foreach ($dataset in 'synthetic', 'camelyon17', 'midog25', 'cifar10n', 'officehome') {
    python scripts/run_decision_identification.py $dataset "runs/decision_identification/$dataset.json"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
python scripts/summarize_decision_identification.py
```
