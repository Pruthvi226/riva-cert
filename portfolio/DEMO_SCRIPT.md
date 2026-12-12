# Demonstrate the verified OfficeHome workbench

Use the reproduced Art fold head from `runs/reproduction_2026_12_09/officehome/low/art_42.json` and its matching feature cache and development roles. If this is a fresh session, restore private Kaggle version 1 and recreate the restricted OfficeHome label table from the authorized release. The workbench expects its conventional workspace layout. [Artifact recovery](../docs/ARTIFACT_RECOVERY.md) · [Workbench setup](../README.md) · [Verified workspace layout](../docs/RESUME.md)

1. Start the workbench on loopback using a fresh SQLite database. Open the dataset dashboard and identify the three development domains and the trained ResNet-50 head. The source run used 94 simulated training units.
2. Select entropy and allow one additional unit. Run one round and show the permitted replay label, ledger entry and recomputed Brier scores. Download the JSON report.
3. Start a new random-policy replay with one additional unit from the same source head. Run one round and inspect the domain scores in both reports.
4. Explain why the published comparison charges labels used for scoring. Show the existing OfficeHome figure and then report the CAMELYON17 patient counts and the limitations of simulated costs.

5. Open the calibration partner search. Choose the zero direct-target case and set the pair budget to one. The workbench reports that no calibration partner is affordable. Increase the budget to three and compare the dense and restricted solutions. Then allow direct target value and rerun the exact comparison.
6. Compare the controlled demonstration to the fixed-matrix evidence and the measured Brier outcomes. Explain why the retained computational optimizer and the predictive pair policy had different acceptance decisions.

The demonstration covers a verified local clean-label purchase and refit plus live controlled partner search. Live collection from human annotators and predictive CPS deployment remain open. [Browser capture](partner_workbench.png) · [Development findings](../docs/CPS_DEVELOPMENT_RESULTS.md)
## Windows search demonstration

Start the workbench with `--search-only` using the [Windows setup](../README.md#local-research-workbench). In Calibration partner search, enter a budget of 1 to see an infeasible pair, then enter 3 and compare the restricted result with dense exhaustive scoring. Switch the calibration action to Direct target and compare the general screened result. The [independent holdout figure](../paper/figures/cps_release_scaling.png) shows how timings changed with pool size, parameter width and the inclusion of setup.
