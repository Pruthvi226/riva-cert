# Balanced RIVA development evaluation

Balanced RIVA changes the target curvature in the existing singleton posterior trace. It uses group-weighted model predictions to estimate each target domain's class prevalence, treats that estimate as fixed during scoring, and retains the same noisy-label likelihood and conditional information from each purchased response. Ordinary Fisher, balanced Fisher and the legacy squared-gradient objective are available through the same Cholesky-based scoring function. Mean aggregation takes the mean domain reduction. Minimax accounts for worst-domain switching by comparing the largest trace before the action with the largest after it.

| Arm | Coefficient | Aggregation |
|---|---|---|
| A, compatible singleton BAIT | \(p(1-p)\) | Mean |
| B | \(p(1-p)\) | Minimax |
| C | Balanced Bernoulli Fisher | Mean |
| D, Balanced RIVA | Balanced Bernoulli Fisher | Minimax |
| E, legacy RIVA | \([p(1-p)]^2\) | Minimax |

For a domain with all predicted probabilities exactly zero or one, the implementation returns zero local curvature. Mixed rows with extremely small probabilities use the unaltered positive ratio where defined. Direct-inversion tests verify all six target and aggregation combinations. Additional checks recover the existing legacy and mean Fisher results and equal-prior reduction. [Target derivation and attribution](BALANCED_TARGET_DERIVATION.md) · [Implementation](../src/riva_cert/risk/annotation_alignment.py) · [Tests](../tests/test_information_alignment.py)

The supplied attachment contained the request text. The project workspace and public exact-name search yielded no `RIVA_Balanced_Target_Prototype.zip`. The implementation uses the formula from the brief and the audited existing solver. The new study introduces no model parameters or additional annotation costs. Outcome labels are confined to evaluation. The only calibration labels are uniformly purchased using the same existing development procedure across the 17 trajectories within each opening. [Frozen development configuration](../configs/balanced_factorial.json) · [Replay](../scripts/benchmark_balanced_factorial.py)

Run the four datasets from the repository root with verified local checkpoint caches, the pinned MIDOG DINOv2 features from the prior cycle, and the experiment dependencies.

```powershell
python -m pip install -e ".[experiments,predictive-benchmark]"
foreach ($dataset in 'camelyon17','cifar10n','midog25','officehome') {
  python scripts/benchmark_balanced_factorial.py $dataset "runs/balanced_factorial/$dataset.json"
}
python scripts/summarize_balanced_factorial.py
```

The raw run files contain item-level evaluation records and belong in the ignored run directory. The released package contains aggregates and provenance hashes. [Aggregate evidence](evidence/balanced_factorial/manifest.json)
