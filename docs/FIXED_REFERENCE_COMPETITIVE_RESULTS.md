# Fixed-reference competitive diagnostic

The unchanged continuation gate requires a mean paired Spearman gain of .05 and a reduction in realized top-action regret of .005 against the strongest measured comparators, in at least two cohorts including MIDOG. No cohort passed. The study stops at the fixed-state diagnostic. The adaptive primary endpoint and .01 improvement target remain in the locked protocol. [Gate computation](evidence/fixed_reference/gate.json) · [Existing design](../configs/decision_diagnostic.json)

| Additional opening cohort | Fixed-worst realized regret | Strongest matched control regret | Fixed-worst expected-refit regret | Fixed-worst realized BA gain |
|---|---:|---:|---:|---:|
| CAMELYON17 | .00000 | .00000 | .00000 | .00000 |
| MIDOG 2025 | .02107 | .00454, Balanced RIVA | .01109 | −.00512 |
| CIFAR-10N | .00302 | .00116, BAIT, Legacy and Balanced RIVA | .00463 | +.00868 |
| OfficeHome | .00000 | .00000 | .00000 | .00000 |

On new MIDOG openings, fixed worst changed mean minority recall by −.01198 and specificity by +.00566. The compatible weighted EPIG comparator had regret .00749 and expected-refit regret .00478. On CIFAR-10N, the weakest paired Spearman advantage of fixed worst was +.055, meeting that component of the gate while its regret fell short. The opening samples reuse the same development outcome cohorts. They supply no independent validation, learning-curve result, or annotation-efficiency result. [All opening metrics](evidence/fixed_reference/paired_results.csv)

## Published comparator provenance

**Bayesian EER.** The diagnostic executes binary MEZL using Mussmann et al. §7.2 equations 17–19. It replaces the clean query likelihood with the shared observed-channel likelihood and uses the same target groups and Laplace particles. The terminal prediction is the ordinary 0–1 Bayes act. The public paper checklist states that author code was not provided. [MEZL paper and code disclosure](https://arxiv.org/html/2211.09283)

**Loss-Driven Bayesian Active Learning.** The diagnostic executes the weighted log-loss acquisition described by Huang et al., §3 and Appendix D.1. For fixed class weights \(w_1=1/(2\pi_d)\) and \(w_0=1/[2(1-\pi_d)]\), the optimal log-loss action at target probability \(p\) is \(s=w_1p/[w_1p+w_0(1-p)]\). The entropy term is \(-w_1p\log s-w_0(1-p)\log(1-s)\). It retains the total class-weight mass when averaging over responses and target contexts. This shares the RIVA head and channel and differs from the authors' end-to-end examples in dataset, posterior model and supplied class weights. The authors' public implementation is available. This experiment independently implements and tests the matched binary score. [Weighted acquisition derivation](https://arxiv.org/html/2604.11995) · [Official implementation](https://github.com/Zhuoyue-Huang/loss-driven-bayesian-active-learning)

The remaining matched controls are entropy of the observed response, singleton BAIT, legacy RIVA and Balanced RIVA. Decision-based variants preserve the same cutoff selected from the existing paid audit. Probability-score and information controls use their published objective or already documented adaptations. CAMELYON17 uses simulated votes. MIDOG and CIFAR-10N use recorded responses, and OfficeHome uses its clean oracle. [Prior baseline compatibility review](CSW_AL_COMPARISON.md)

## Reproduction

From the repository root, use the verified representation caches and prior local fixed-state results in `runs/decision_diagnostic`. The earlier diagnostic report includes commands to regenerate them.

```powershell
foreach ($dataset in 'camelyon17','cifar10n','midog25','officehome') {
  python scripts/benchmark_fixed_reference.py $dataset "runs/fixed_reference/$dataset.json"
}
python scripts/summarize_fixed_reference.py
```

[Previous diagnostic reproduction](DECISION_ACQUISITION_RESULTS.md) · [Fixed-reference configuration](../configs/fixed_reference_decision.json)
