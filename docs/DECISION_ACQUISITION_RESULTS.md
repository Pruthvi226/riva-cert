# RIVA-Decision fixed-state results

The continuation gate required gains of at least .05 in paired within-opening Spearman correlation and .005 lower mean top-action regret in two cohorts including MIDOG. **No cohort passed.** The adaptive comparisons and learning curves were conditional on this gate. The study stopped after the fixed-state cycle.

| Cohort | Worst-domain decision regret | Shared-posterior MEZL regret | Best measured comparator minus decision regret | Worst paired Spearman gain |
|---|---:|---:|---:|---:|
| CAMELYON17 | .05932 | .02538 | −.03394 | Unavailable |
| MIDOG 2025 | .01027 | .00907 | −.00120 | +.17167 |
| CIFAR-10N | .00083 | .00055 | −.00029 | +.10384 |
| OfficeHome | .00112 | .00152 | +.00040 | +.07791 |

Lower regret is better. Outcome regret is the best realized worst-domain BA gain in that opening's candidate menu minus the gain of the selected candidate. Spearman differences use shared openings with nonconstant score and improvement vectors. CAMELYON17 had only one defined worst-domain decision correlation. MIDOG's ordinary MEZL ranking was flat on all four menus, so its regret is the real performance of the predeclared tie-broken selections. It does not imply informative ranking. The complete comparison includes entropy, singleton BAIT, legacy RIVA, Balanced RIVA and the mean-domain decision ablation.

In MIDOG, the worst-domain decision selected a first vote with a mean one-step BA gain of .00916, compared with .01037 for ordinary Bayesian EER and .00349 for mean-domain decision. Its selected votes improved minority recall by .01179 on average and decreased specificity by .01144. None of its four selected MIDOG votes worsened BA in this diagnostic. These observations concern one response at fixed openings. They do not establish a learning-curve improvement or savings at matched quality. [Paired opening-level results](evidence/decision_diagnostic/paired_fixed_states.csv) · [Gate calculation](evidence/decision_diagnostic/gate.json)

## Reproduction

```powershell
foreach ($dataset in 'camelyon17','cifar10n','midog25','officehome') {
  python scripts/benchmark_decision_diagnostic.py $dataset "runs/decision_diagnostic/$dataset.json"
}
python scripts/summarize_decision_diagnostic.py
```

The reconstruction uses the verified local feature caches and the same setup as the [balanced factorial](CLASS_BALANCED_RIVA.md). Candidate-level arrays stay in the ignored local run directory.
