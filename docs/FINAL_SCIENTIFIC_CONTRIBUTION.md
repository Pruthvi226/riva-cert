# Verified research contribution

## Final publication release

The strongest scoped contribution remains the posterior rank/support boundary and the certified adaptation to signed contrast support. The new equal-budget investigation shows that a two-unit continuation barely changes the repeat-heavy choices of the fixed-proxy Brier objective. Its improvement over one-step falls below the prespecified threshold across all cohorts and opening sizes. Separate paid observations can improve that proxy in the tested simulator. This is a development result under explicit grouping, prices and working observation laws. [Final completion](FINAL_PROJECT_COMPLETION.md) · [Allocation evidence](ANNOTATION_ALLOCATION_RESULTS.md)

## Information–risk alignment follow-up

The follow-up's clearest contribution is an empirical characterization of when the posterior information criterion disagrees with observed predictive risk. In the main MIDOG analysis, RIVA's median Kendall association is −0.458. The original joint head also shows negative realized Spearman (−0.206). A paired mechanism intervention separates the effect of re-estimating target gradients from the effect of recomputing precision. Only the former reverses the median ranking in the shared plug-in model, and the reversal does not lead to a better equal-budget adaptive policy. [Diagnostic](INFORMATION_RISK_GAP.md) · [Regret](ACQUISITION_REGRET_ANALYSIS.md)

The project rejoined all four development cohorts to verified labels, restored predictive evaluation on the three formerly unlabeled replay cohorts, checked 80 principal fitted states and 48 native sensitivity states, and ran 260 adaptive trajectories. It also completes the matched DAPA adapter and the paid calibration comparison. Additive scores, Brier variance, expected loss reduction and prediction-powered residual estimators have established precedents. The result is a mathematical and empirical failure characterization. Predictive and computational superiority remain unestablished. [Adaptive evidence](FINAL_PREDICTIVE_EXPERIMENTS.md) · [Final publication verdict](FINAL_PUBLICATION_VERDICT.md)

## Prior support and inventory verification

The strongest contribution is a theoretical and computational characterization of exact posterior-domain screening, with an empirical replication of its limits. Checked support compression recovers rank-based certificates that previously failed with nuisance coordinates. The same method works when only the contrasts have small support and preserves the absolute original objective. The experimental inventory bound further exploits the actual directions and prices of rank-one information items, with strict improvement in a constructed case. The MIDOG result confirms that one target is redundant for its actual 12-partner inventory even though a valid continuous rank-one action violates dominance. [Support theorem](EXACT_SUPPORT_COMPRESSION.md) · [Inventory theorem](INVENTORY_AWARE_THEOREMS.md) · [Originality audit](ORIGINALITY_AUDIT.md)

| Acceptance gate | Evidence-backed disposition |
|---|---|
| Mathematical correctness | Proved under the documented local posterior and structural support assumptions. Checked the compressed proof against rationally enclosed whitening error. |
| Strict improvement over a bound | Verified against the uncompressed verifier and against the isotropic cap in a constructed inventory case. |
| Scientific priority | Direct connections to Douglas factorization, goal-oriented A-optimal design, cumulative coherence, scenario sufficiency, and validated LP techniques are documented. The combined posterior-specific proof remains a project derivation of unresolved priority. |
| Practical superiority | No dominance over the best optimized exact baseline. Better coverage did not pay for support proof costs, and the inventory certificate did not add real-data deletions after joint screening. |
| Real-model usefulness | Verified finite versus continuous separation in MIDOG and exact score preservation on larger affordable batch spaces. No added real-model pruning was demonstrated. |
| Predictive superiority | Unsupported. Exact optimizers follow identical adaptive paths. The adapted BAIT baseline had lower mean OfficeHome worst-group Brier in this small development study. |
| Statistical validity | Paired descriptive development comparisons with recorded seeds. Domain-level generalization and confirmatory effects remain untested. |
| Reproducibility | Frozen protocol, executable runners, input scope, model-fit budgets, figures, test suite and aggregate evidence are provided. Reproducing archival cases requires authorized backups. |
| Publication significance | A defensible technical research result with explicit negative findings. A broad top-tier claim is unsupported without stronger originality and practical evidence. |

The study stops after support verification, inventory bounds and adaptive validation. The research results remain scoped to the local-information objective, authorized development datasets and modeled observation dependencies. [Comparative results](COMPETITIVE_EXPERIMENTS.md) · [Adaptive results](ADAPTIVE_LEARNING_RESULTS.md)

The final repository test run passed all 58 tests. The local attribution check found zero exact 12-word overlaps across nine notes and 23 available primary papers. The evidence supports these bounded results. [Source hashes and counts](evidence/cps_final_text_overlap.json)

Run the following from the repository with the installed project Python environment. Archive commands require the previously verified local development restores. Outputs record configuration hashes, raw counts, timing and aggregate evidence.

```powershell
$replay = @('--version-one', 'checkpoints/recovered_replay_v1/restored',
            '--version-two', 'checkpoints/recovered_cps_v2/restored',
            '--officehome', 'checkpoints/officehome_workbench')
python -m pytest tests -q
python scripts/benchmark_cps_support.py --output docs/evidence/cps_final_support.json
python scripts/benchmark_cps_final_batches.py @replay --output docs/evidence/cps_final_batches.json
python scripts/benchmark_cps_adaptive.py @replay --output docs/evidence/cps_final_adaptive.json
python scripts/benchmark_cps_supervised_budget.py --officehome checkpoints/officehome_workbench --output docs/evidence/cps_final_supervised_budget.json
python scripts/plot_cps_final.py
```
